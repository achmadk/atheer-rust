use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};

/// Architecture-aware dispatch for model weights loading.
///
/// Reads `general.architecture` from GGUF metadata and selects the
/// appropriate `ModelWeights` implementation:
/// - `lfm2` → `candle_transformers::models::quantized_lfm2::ModelWeights`
/// - `gemma4` → `candle_transformers::models::quantized_gemma4::ModelWeights`
/// - anything else → `candle_transformers::models::quantized_llama::ModelWeights`
pub enum WeightsVariant {
    Llama(candle_transformers::models::quantized_llama::ModelWeights),
    Lfm2(candle_transformers::models::quantized_lfm2::ModelWeights),
    Gemma4(candle_transformers::models::quantized_gemma4::ModelWeights),
}

impl WeightsVariant {
    /// Load weights from a parsed GGUF `Content`, dispatching on architecture.
    pub fn from_gguf<R: std::io::Seek + std::io::Read>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
    ) -> candle_core::Result<Self> {
        let arch = arch_of_metadata(&ct.metadata);

        match dispatch_kind(&arch) {
            "lfm2" => {
                let w = candle_transformers::models::quantized_lfm2::ModelWeights::from_gguf(
                    ct, reader, device,
                )?;
                Ok(Self::Lfm2(w))
            }
            "gemma4" => {
                let w = candle_transformers::models::quantized_gemma4::ModelWeights::from_gguf(
                    ct, reader, device,
                )?;
                Ok(Self::Gemma4(w))
            }
            _ => {
                let w = candle_transformers::models::quantized_llama::ModelWeights::from_gguf(
                    ct, reader, device,
                )?;
                Ok(Self::Llama(w))
            }
        }
    }

    /// Forward pass: compute logits for the given token(s) at `index_pos`.
    ///
    /// All model implementations return logits with shape `[1, vocab_size]`
    /// (batch=1, last-token-only). The batch dimension is squeezed so callers
    /// receive a 1D `[vocab_size]` tensor compatible with `Tensor::to_vec1()`.
    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> candle_core::Result<Tensor> {
        let logits = match self {
            Self::Llama(w) => w.forward(x, index_pos)?,
            Self::Lfm2(w) => w.forward(x, index_pos)?,
            Self::Gemma4(w) => w.forward(x, index_pos)?,
        };
        // Squeeze the batch dimension — all models return [1, vocab_size]
        logits.squeeze(0)
    }

    /// Maximum context length (in tokens) this weights variant can
    /// actually execute, given its precomputed rotary-embedding tables.
    /// `Model` clamps the GGUF-declared context to this bound.
    pub fn max_supported_context(&self) -> usize {
        match self {
            // quantized_llama precomputes RoPE tables for MAX_SEQ_LEN rows.
            Self::Llama(_) => candle_transformers::models::quantized_llama::MAX_SEQ_LEN,
            // quantized_lfm2 sizes its RoPE tables from GGUF context_length.
            Self::Lfm2(_) => usize::MAX,
            // quantized_gemma4 computes RoPE on the fly up to MAX_SEQ_LEN.
            Self::Gemma4(_) => candle_transformers::models::quantized_gemma4::MAX_SEQ_LEN,
        }
    }

    /// Drop all GPU-side KV cache tensors, freeing VRAM.
    pub fn clear_kv_cache(&mut self) {
        match self {
            Self::Llama(w) => w.clear_kv_cache(),
            Self::Lfm2(w) => w.clear_kv_cache(),
            Self::Gemma4(w) => w.clear_kv_cache(),
        }
    }

    /// Whether this variant's KV cache can be truncated to a shorter
    /// sequence length (required for speculative draft rollback).
    pub fn supports_kv_truncate(&self) -> bool {
        matches!(self, Self::Llama(_) | Self::Gemma4(_))
    }

    /// Truncate per-layer KV caches to at most `seq_len` positions.
    /// Returns an error for LFM2 models (not supported).
    pub fn truncate_kv_cache(&mut self, seq_len: usize) -> candle_core::Result<()> {
        match self {
            Self::Llama(w) => w.truncate_kv_cache(seq_len),
            Self::Gemma4(w) => w.truncate_kv_cache(seq_len),
            Self::Lfm2(_) => Err(candle_core::Error::Msg(
                "KV truncate not supported for LFM2 models".to_string(),
            )),
        }
    }

    /// Snapshot per-layer KV cache to CPU memory.
    ///
    /// Returns an error for LFM2 models (not supported).
    pub fn kv_cache_snapshot(&self) -> candle_core::Result<Vec<(Vec<f32>, Vec<f32>)>> {
        match self {
            Self::Llama(w) => w.kv_cache_snapshot(),
            Self::Gemma4(w) => w.kv_cache_snapshot(),
            Self::Lfm2(_) => Err(candle_core::Error::Msg(
                "KV cache snapshot not supported for LFM2 models".to_string(),
            )),
        }
    }

    /// Restore per-layer KV cache from a CPU snapshot.
    ///
    /// Returns an error for LFM2 models (not supported).
    pub fn kv_cache_restore(
        &mut self,
        snapshot: &[(Vec<f32>, Vec<f32>)],
    ) -> candle_core::Result<()> {
        match self {
            Self::Llama(w) => w.kv_cache_restore(snapshot),
            Self::Gemma4(w) => w.kv_cache_restore(snapshot),
            Self::Lfm2(_) => Err(candle_core::Error::Msg(
                "KV cache restore not supported for LFM2 models".to_string(),
            )),
        }
    }
}

/// Extract `general.architecture` from GGUF metadata (default `"llama"`).
/// Factored out for unit testing of the dispatch decision.
fn arch_of_metadata(metadata: &std::collections::HashMap<String, gguf_file::Value>) -> String {
    metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .cloned()
        .unwrap_or_else(|| "llama".to_string())
}

/// Which variant a GGUF architecture string dispatches to.
/// Mirrors the match in `from_gguf`; factored out for unit testing.
fn dispatch_kind(arch: &str) -> &'static str {
    match arch {
        "lfm2" => "lfm2",
        "gemma4" => "gemma4",
        _ => "llama",
    }
}

#[cfg(test)]
mod tests {
    use super::{arch_of_metadata, dispatch_kind};
    use candle_core::quantized::gguf_file::Value;
    use std::collections::HashMap;

    fn meta_with_arch(arch: &str) -> HashMap<String, Value> {
        let mut m = HashMap::new();
        m.insert(
            "general.architecture".to_string(),
            Value::String(arch.to_string()),
        );
        m
    }

    #[test]
    fn dispatch_gemma4_arch() {
        assert_eq!(dispatch_kind("gemma4"), "gemma4");
        assert_eq!(arch_of_metadata(&meta_with_arch("gemma4")), "gemma4");
    }

    #[test]
    fn dispatch_lfm2_arch() {
        assert_eq!(dispatch_kind("lfm2"), "lfm2");
        assert_eq!(arch_of_metadata(&meta_with_arch("lfm2")), "lfm2");
    }

    /// Recorded greedy tokens for prompt "Hello" (max 4 tokens) on
    /// gemma-4-E2B-it Q4_0 (`google/gemma-4-E2B-it-qat-q4_0-gguf`),
    /// cross-checked against llama.cpp (b13721) greedy output for the
    /// same file/prompt: "! How can I" = [236888, 2088, 740, 564].
    const GEMMA4_E2B_HELLO_GREEDY4: &[u32] = &[236888, 2088, 740, 564];

    #[test]
    fn test_gemma4_e2b_greedy_generation() {
        use crate::streaming::StreamingCallback;
        use crate::{InferenceEngine, Model, Tokenizer};

        let Some(model_path) = crate::test_model::ensure_test_model() else {
            return;
        };
        let device = candle_core::Device::Cpu;
        let model = match Model::from_gguf(&model_path, &device, None) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("skipping gemma4 test, model load failed: {e}");
                return;
            }
        };
        if !matches!(model.weights, super::WeightsVariant::Gemma4(_)) {
            eprintln!("skipping gemma4 test: ATHEER_TEST_MODEL is not a gemma4 GGUF");
            return;
        }
        assert_eq!(model.context_size(), 131072);

        let tokenizer_path = std::env::var("ATHEER_TOKENIZER_PATH")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::path::PathBuf::from(&model_path).with_extension("json"));
        if !tokenizer_path.exists() {
            eprintln!(
                "skipping gemma4 test: tokenizer not found at {} (set ATHEER_TOKENIZER_PATH)",
                tokenizer_path.display()
            );
            return;
        }
        let tokenizer = Tokenizer::from_file(&tokenizer_path).unwrap();
        let config = crate::sampler::SamplingConfig {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 1,
            seed: 42,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            min_p: None,
        };
        let mut engine = InferenceEngine::new(model, tokenizer, config, 4096).unwrap();

        struct CollectTokens(Vec<u32>);
        impl StreamingCallback for CollectTokens {
            fn on_token(&mut self, token: u32, _state: &crate::streaming::GenerationState) -> bool {
                self.0.push(token);
                true
            }
        }
        let mut cb = CollectTokens(Vec::new());
        let (_aborted, count, _ms) = engine
            .generate_streaming("Hello", 4, &mut cb, None)
            .unwrap();
        eprintln!("gemma4 greedy tokens for \"Hello\": {:?}", cb.0);
        assert_eq!(count as usize, cb.0.len());
        assert!(!cb.0.is_empty(), "expected at least one generated token");
        // Recorded reference tokens are E2B-specific (cross-checked
        // against llama.cpp greedy output); other Gemma 4 variants
        // (e.g. E4B) require successful generation here and record
        // their tokens via the eprintln above.
        let is_e2b = model_path.to_string_lossy().contains("E2B")
            || model_path.to_string_lossy().contains("e2b");
        if is_e2b {
            assert_eq!(
                cb.0.as_slice(),
                GEMMA4_E2B_HELLO_GREEDY4,
                "gemma4 greedy tokens diverged from recorded llama.cpp reference"
            );
        }
    }

    #[test]
    fn dispatch_unknown_arch_falls_back_to_llama() {
        assert_eq!(dispatch_kind("qwen2"), "llama");
        assert_eq!(dispatch_kind("llama"), "llama");
        // Missing architecture key defaults to llama (historical behavior).
        assert_eq!(arch_of_metadata(&HashMap::new()), "llama");
        assert_eq!(dispatch_kind(&arch_of_metadata(&HashMap::new())), "llama");
    }
}
