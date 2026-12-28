//! Gemma 4 model implementation with quantization support.
//!
//! Adapted from `quantized_gemma3` for the Gemma 4 architecture
//! (GGUF `general.architecture = "gemma4"`), following llama.cpp's
//! `gemma4` graph semantics:
//! - Alternating sliding-window (SWA, head_dim 256, RoPE base 10000)
//!   and global-attention (head_dim 512, proportional RoPE from the
//!   `rope_freqs.weight` tensor) layers, selected per layer by the
//!   `attention.sliding_window_pattern` metadata array.
//! - Shared KV: layers at/after `n_layer - shared_kv_layers` have no
//!   K/V projections and reuse the KV cache of layer
//!   `n_kv_from_start - 2` (SWA) or `- 1` (global).
//! - Per-layer embeddings (PLE): `per_layer_token_embd` rows are
//!   projected per layer and injected after the FFN residual via
//!   `inp_gate` (GELU) × PLE input, `proj`, and a post norm.
//! - FFN activation is GELU; attention scale is 1.0 (Q/K norms only);
//!   V is RMS-normalized without a weight; final logit softcapping.
//! - Per-layer scalar output scale (`layer_output_scale`).

use crate::quantized_nn::RmsNorm;
use candle::quantized::gguf_file;
use candle::quantized::QTensor;
use candle::D;
use candle::{DType, Device, IndexOp, Result, Tensor};
use candle_nn::Module;
use std::sync::Arc;

pub const MAX_SEQ_LEN: usize = 131072; // Gemma 4 supports 128K context window

#[derive(Debug, Clone)]
struct QMatMul {
    inner: candle::quantized::QMatMul,
    span: tracing::Span,
}

impl QMatMul {
    fn from_qtensor(qtensor: QTensor) -> Result<Self> {
        let inner = candle::quantized::QMatMul::from_qtensor(qtensor)?;
        let span = tracing::span!(tracing::Level::TRACE, "qmatmul");
        Ok(Self { inner, span })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        self.inner.forward(xs)
    }

    fn embedding(&self, ids: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        self.inner.embedding(ids)
    }
}

#[derive(Debug, Clone)]
struct Mlp {
    feed_forward_gate: QMatMul,
    feed_forward_up: QMatMul,
    feed_forward_down: QMatMul,
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let gate = self.feed_forward_gate.forward(xs)?;
        let up = self.feed_forward_up.forward(xs)?;
        // Gemma 4 FFN activation is GELU (tanh approximation, matching
        // ggml_gelu / LLM_FFN_GELU in llama.cpp; not SiLU as in Gemma 3).
        let gated = gate.gelu()?;
        let gated = (gated * up)?;
        self.feed_forward_down.forward(&gated)
    }
}

/// Rotary embedding from an explicit frequency vector (one entry per
/// dimension pair). Cos/sin are computed on the fly for the positions
/// actually present in a forward call, avoiding large precomputed
/// tables for the 128K context.
#[derive(Debug, Clone)]
struct RotaryEmbedding {
    freqs: Tensor, // [head_dim/2]
}

impl RotaryEmbedding {
    fn from_freqs(freqs: &[f32], device: &Device) -> Result<Self> {
        Ok(Self {
            freqs: Tensor::new(freqs.to_vec(), device)?,
        })
    }

    fn standard(head_dim: usize, base: f32, device: &Device) -> Result<Self> {
        let freqs: Vec<f32> = (0..head_dim / 2)
            .map(|i| base.powf(-2.0 * i as f32 / head_dim as f32))
            .collect();
        Self::from_freqs(&freqs, device)
    }

    /// Gemma 4 global-layer proportional RoPE: the `rope_freqs.weight`
    /// tensor holds per-pair divisors applied to the standard base
    /// frequencies (llama.cpp passes it as `freq_factors` to ggml_rope,
    /// which computes `theta / ff`). Large factors (1e30) effectively
    /// disable rotation on those dimension pairs.
    fn proportional(head_dim: usize, base: f32, factors: &[f32], device: &Device) -> Result<Self> {
        let n = head_dim / 2;
        if factors.len() < n {
            candle::bail!(
                "rope_freqs has {} entries, need at least {n}",
                factors.len()
            );
        }
        let freqs: Vec<f32> = (0..n)
            .map(|i| base.powf(-2.0 * i as f32 / head_dim as f32) / factors[i])
            .collect();
        Self::from_freqs(&freqs, device)
    }

    fn apply_rotary_emb_qkv(
        &self,
        q: &Tensor,
        k: &Tensor,
        index_pos: usize,
    ) -> Result<(Tensor, Tensor)> {
        let seq_len = q.dims()[2];
        let (cos, sin) = self.cos_sin(seq_len, index_pos, q.device())?;
        let q_embed = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
        let k_embed = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
        Ok((q_embed, k_embed))
    }

    /// Apply RoPE to a single tensor (used for Q in shared-KV layers,
    /// whose K was already roped by the source layer).
    fn apply_rotary(&self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let seq_len = x.dims()[2];
        let (cos, sin) = self.cos_sin(seq_len, index_pos, x.device())?;
        candle_nn::rotary_emb::rope(&x.contiguous()?, &cos, &sin)
    }

    fn cos_sin(
        &self,
        seq_len: usize,
        index_pos: usize,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let pos = Tensor::arange(index_pos as u32, (index_pos + seq_len) as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((seq_len, 1))?;
        let theta = pos.matmul(&self.freqs.reshape((1, self.freqs.elem_count()))?)?;
        Ok((theta.cos()?, theta.sin()?))
    }
}

fn rms_norm_no_weight(x: &Tensor, ones: &Tensor, eps: f64) -> Result<Tensor> {
    candle_nn::ops::rms_norm(x, ones, eps as f32)
}

#[derive(Debug, Clone)]
struct LayerWeights {
    attention_wq: QMatMul,
    attention_wk: Option<QMatMul>,
    attention_wv: Option<QMatMul>,
    attention_wo: QMatMul,

    attention_q_norm: RmsNorm,
    attention_k_norm: Option<RmsNorm>,

    attention_norm: RmsNorm,
    post_attention_norm: RmsNorm,
    ffn_norm: RmsNorm,
    post_ffn_norm: RmsNorm,

    mlp: Mlp,

    // Per-layer embedding injection path.
    per_layer_inp_gate: QMatMul,
    per_layer_proj: QMatMul,
    per_layer_post_norm: RmsNorm,

    // Scalar multiplier applied to the layer output (1.0 when absent).
    out_scale: f32,

    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    q_dim: usize,

    sliding_window_size: Option<usize>,
    rms_eps: f64,
    // Ones tensor for weightless V RMSNorm, sized to head_dim.
    v_norm_ones: Tensor,

    rotary_embedding: Arc<RotaryEmbedding>,
    neg_inf: Tensor,

    // KV cache for layers that own K/V; always None for shared-KV layers.
    kv_cache: Option<(Tensor, Tensor)>,
    // For shared-KV layers: index of the source layer whose cache is read.
    kv_source: Option<usize>,

    span_attn: tracing::Span,
    span_mlp: tracing::Span,
}

impl LayerWeights {
    fn mask(
        &self,
        b_sz: usize,
        seq_len: usize,
        index_pos: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let mask: Vec<_> = if let Some(sliding_window_size) = self.sliding_window_size {
            (0..seq_len)
                .flat_map(|i| {
                    (0..seq_len).map(move |j| {
                        if i < j || j + sliding_window_size < i {
                            0u32
                        } else {
                            1u32
                        }
                    })
                })
                .collect()
        } else {
            (0..seq_len)
                .flat_map(|i| (0..seq_len).map(move |j| if i < j { 0u32 } else { 1u32 }))
                .collect()
        };
        let mask = Tensor::from_slice(&mask, (seq_len, seq_len), device)?;
        let mask = if index_pos > 0 {
            let mask0 = Tensor::zeros((seq_len, index_pos), DType::F32, device)?;
            Tensor::cat(&[&mask0, &mask], D::Minus1)?
        } else {
            mask
        };
        mask.expand((b_sz, 1, seq_len, seq_len + index_pos))?
            .to_dtype(dtype)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_attn(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
        shared_kv: Option<(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let _enter = self.span_attn.enter();
        let (b_sz, seq_len, _) = x.dims3()?;

        let q = self.attention_wq.forward(x)?;
        let q = q
            .reshape((b_sz, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?;
        let q = self.attention_q_norm.forward(&q.contiguous()?)?;

        let (q, k, v) = if let Some((k, v)) = shared_kv {
            // Shared-KV layer: K/V (including the current token) were
            // appended to the source layer's cache earlier in this
            // same forward pass, already roped by the source layer
            // with the same positions and matching freqs. Only Q
            // (computed above) still needs its own RoPE.
            let q = self.rotary_embedding.apply_rotary(&q, index_pos)?;
            (q, k, v)
        } else {
            let wk = self
                .attention_wk
                .as_ref()
                .expect("own-KV layer must have attn_k");
            let wv = self
                .attention_wv
                .as_ref()
                .expect("own-KV layer must have attn_v");
            let k = wk.forward(x)?;
            let v = wv.forward(x)?;
            let k = k
                .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
                .transpose(1, 2)?;
            let v = v
                .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
                .transpose(1, 2)?;
            let k_norm = self
                .attention_k_norm
                .as_ref()
                .expect("own-KV layer must have attn_k_norm");
            let k = k_norm.forward(&k.contiguous()?)?;
            let v = rms_norm_no_weight(&v.contiguous()?, &self.v_norm_ones, self.rms_eps)?;
            let (q, k) = self
                .rotary_embedding
                .apply_rotary_emb_qkv(&q, &k, index_pos)?;
            let (k, v) = match &self.kv_cache {
                None => (k, v),
                Some((k_cache, v_cache)) => {
                    if index_pos == 0 {
                        (k, v)
                    } else {
                        let k = Tensor::cat(&[k_cache, &k], 2)?;
                        let v = Tensor::cat(&[v_cache, &v], 2)?;
                        (k, v)
                    }
                }
            };
            self.kv_cache = Some((k.clone(), v.clone()));
            (q, k, v)
        };

        // Sliding-window layers attend only to the last `window` positions
        // during decode (mask is None when seq_len == 1).
        let (k, v) = if mask.is_none() {
            if let Some(w) = self.sliding_window_size {
                let cur_len = k.dims()[2];
                if cur_len > w {
                    let start = cur_len - w;
                    (k.narrow(2, start, w)?, v.narrow(2, start, w)?)
                } else {
                    (k, v)
                }
            } else {
                (k, v)
            }
        } else {
            (k, v)
        };

        let k = crate::utils::repeat_kv(k, self.n_head / self.n_kv_head)?;
        let v = crate::utils::repeat_kv(v, self.n_head / self.n_kv_head)?;

        // Gemma 4 attention scale is 1.0 (Q/K norms only, no 1/sqrt(d)).
        let mut attn_weights = q.matmul(&k.transpose(2, 3)?)?;

        if let Some(mask) = mask {
            let mask = mask.broadcast_as(attn_weights.shape())?;
            let neg_inf = self.neg_inf.broadcast_as(attn_weights.dims())?;
            attn_weights = mask.eq(0u32)?.where_cond(&neg_inf, &attn_weights)?;
        }

        let attn_weights = candle_nn::ops::softmax_last_dim(&attn_weights)?;
        let attn_output = attn_weights.matmul(&v)?;

        let attn_output = attn_output
            .transpose(1, 2)?
            .reshape((b_sz, seq_len, self.q_dim))?;

        self.attention_wo.forward(&attn_output)
    }
}

#[derive(Debug, Clone)]
pub struct ModelWeights {
    // Tied embedding / LM head (quantized lookup + shared projection).
    tok_embedding: QMatMul,
    embedding_length: usize,
    per_layer_tok_embedding: Option<QMatMul>,
    per_layer_model_proj: Option<QMatMul>,
    // per_layer_proj_norm weight pre-scaled by 1/sqrt(2); used with the
    // eps folded by embedding_length (see from_gguf / forward).
    per_layer_proj_norm_weight: Option<Tensor>,
    per_layer_input_dim: usize,
    rms_eps: f64,
    layers: Vec<LayerWeights>,
    norm: RmsNorm,
    output: QMatMul,
    final_logit_softcapping: Option<f32>,
    span: tracing::Span,
    span_output: tracing::Span,
}

impl ModelWeights {
    pub fn from_gguf<R: std::io::Seek + std::io::Read>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
    ) -> Result<Self> {
        // Detect architecture prefix by probing which keys exist in metadata.
        // This supports gemma4 (primary), gemma3, gemma2, gemma, gemma-embedding.
        let prefix = ["gemma4", "gemma3", "gemma2", "gemma", "gemma-embedding"]
            .iter()
            .find(|p| {
                ct.metadata
                    .contains_key(&format!("{}.attention.head_count", p))
            })
            .copied()
            .unwrap_or("gemma4");

        let md_get = |s: &str| {
            let key = format!("{prefix}.{s}");
            match ct.metadata.get(&key) {
                None => candle::bail!("cannot find {key} in metadata"),
                Some(v) => Ok(v),
            }
        };
        let md_opt_u32 = |s: &str| -> Option<u32> {
            ct.metadata
                .get(&format!("{prefix}.{s}"))
                .and_then(|v| v.to_u32().ok())
        };
        let md_opt_f32 = |s: &str| -> Option<f32> {
            ct.metadata
                .get(&format!("{prefix}.{s}"))
                .and_then(|v| v.to_f32().ok())
        };

        let head_count = md_get("attention.head_count")?.to_u32()? as usize;
        let head_count_kv = md_get("attention.head_count_kv")?.to_u32()? as usize;
        let block_count = md_get("block_count")?.to_u32()? as usize;
        let embedding_length = md_get("embedding_length")?.to_u32()? as usize;
        let key_length = md_get("attention.key_length")?.to_u32()? as usize;
        let key_length_swa =
            md_opt_u32("attention.key_length_swa").unwrap_or(key_length as u32) as usize;
        let rms_norm_eps = md_get("attention.layer_norm_rms_epsilon")?.to_f32()? as f64;
        let sliding_window_size = md_get("attention.sliding_window")?.to_u32()? as usize;
        let rope_freq_base = md_opt_f32("rope.freq_base").unwrap_or(1_000_000.0);
        let rope_freq_base_swa = md_opt_f32("rope.freq_base_swa").unwrap_or(rope_freq_base);
        let shared_kv_layers = md_opt_u32("attention.shared_kv_layers").unwrap_or(0) as usize;
        let per_layer_input_dim =
            md_opt_u32("embedding_length_per_layer_input").unwrap_or(0) as usize;
        let final_logit_softcapping = md_opt_f32("final_logit_softcapping");

        // Sliding-window pattern: bool[block_count] from metadata, defaulting
        // to the Gemma pattern of 4 SWA layers followed by 1 global layer.
        let sliding_pattern: Vec<bool> = match ct
            .metadata
            .get(&format!("{prefix}.attention.sliding_window_pattern"))
        {
            Some(v) => v
                .to_vec()?
                .iter()
                .map(|x| x.to_bool())
                .collect::<std::result::Result<Vec<bool>, _>>()?,
            None => (0..block_count).map(|i| i % 5 != 4).collect(),
        };

        let n_layer_kv_from_start = block_count.saturating_sub(shared_kv_layers);
        if shared_kv_layers > 0 && n_layer_kv_from_start < 2 {
            candle::bail!(
                "gemma4 shared KV requires at least 2 own-KV layers, got {}",
                n_layer_kv_from_start
            );
        }

        let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?;

        // Token embedding (tied LM head): kept quantized; lookup and
        // projection share the same underlying weights (loaded twice
        // from the file, as QTensor is not Clone — same pattern as
        // quantized_gemma3's tied output).
        let tok_embedding =
            QMatMul::from_qtensor(ct.tensor(reader, "token_embd.weight", device)?)?;
        let output = QMatMul::from_qtensor(ct.tensor(reader, "token_embd.weight", device)?)?;
        let norm = RmsNorm::from_qtensor(
            ct.tensor(reader, "output_norm.weight", device)?,
            rms_norm_eps,
        )?;

        // Per-layer embedding globals (present when per_layer_input_dim > 0).
        let (per_layer_tok_embedding, per_layer_model_proj, per_layer_proj_norm_weight) =
            if per_layer_input_dim > 0 {
                let ple_qt = ct.tensor(reader, "per_layer_token_embd.weight", device)?;
                let ple_embd = QMatMul::from_qtensor(ple_qt)?;
                let proj_qt = ct.tensor(reader, "per_layer_model_proj.weight", device)?;
                let proj = QMatMul::from_qtensor(proj_qt)?;
                let proj_norm_w = ct
                    .tensor(reader, "per_layer_proj_norm.weight", device)?
                    .dequantize(device)?;
                // Fold the 1/sqrt(2) input scale into the norm weight
                // (llama.cpp project_per_layer_inputs); the projection
                // scale 1/sqrt(embedding_length) is folded into eps in
                // forward() by multiplying eps by embedding_length.
                let proj_norm_w = (proj_norm_w * (1.0 / std::f64::consts::SQRT_2))?;
                (Some(ple_embd), Some(proj), Some(proj_norm_w))
            } else {
                (None, None, None)
            };

        // Global-layer proportional RoPE frequencies (shared tensor).
        let global_rope_freqs: Option<Vec<f32>> =
            match ct.tensor(reader, "rope_freqs.weight", device) {
                Ok(t) => Some(t.dequantize(device)?.to_vec1::<f32>()?),
                Err(_) => None,
            };
        let swa_rotary = Arc::new(RotaryEmbedding::standard(
            key_length_swa,
            rope_freq_base_swa,
            device,
        )?);
        let global_rotary = Arc::new(match &global_rope_freqs {
            Some(factors) => {
                RotaryEmbedding::proportional(key_length, rope_freq_base, factors, device)?
            }
            None => RotaryEmbedding::standard(key_length, rope_freq_base, device)?,
        });

        let mut layers = Vec::with_capacity(block_count);
        for layer_idx in 0..block_count {
            let prefix = format!("blk.{layer_idx}");
            let is_swa = sliding_pattern
                .get(layer_idx)
                .copied()
                .unwrap_or(layer_idx % 5 != 4);
            let head_dim = if is_swa { key_length_swa } else { key_length };
            let q_dim = head_count * head_dim;
            let has_kv = layer_idx < n_layer_kv_from_start;
            let kv_source = if has_kv {
                None
            } else {
                Some(n_layer_kv_from_start - if is_swa { 2 } else { 1 })
            };

            let attention_wq = ct.tensor(reader, &format!("{prefix}.attn_q.weight"), device)?;
            let attention_wo =
                ct.tensor(reader, &format!("{prefix}.attn_output.weight"), device)?;

            let (attention_wk, attention_wv, attention_k_norm) = if has_kv {
                let wk = ct.tensor(reader, &format!("{prefix}.attn_k.weight"), device)?;
                let wv = ct.tensor(reader, &format!("{prefix}.attn_v.weight"), device)?;
                let k_norm = RmsNorm::from_qtensor(
                    ct.tensor(reader, &format!("{prefix}.attn_k_norm.weight"), device)?,
                    rms_norm_eps,
                )?;
                (
                    Some(QMatMul::from_qtensor(wk)?),
                    Some(QMatMul::from_qtensor(wv)?),
                    Some(k_norm),
                )
            } else {
                (None, None, None)
            };

            let attention_q_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{prefix}.attn_q_norm.weight"), device)?,
                rms_norm_eps,
            )?;
            let attention_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{prefix}.attn_norm.weight"), device)?,
                rms_norm_eps,
            )?;
            let post_attention_norm = RmsNorm::from_qtensor(
                ct.tensor(
                    reader,
                    &format!("{prefix}.post_attention_norm.weight"),
                    device,
                )?,
                rms_norm_eps,
            )?;
            let ffn_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{prefix}.ffn_norm.weight"), device)?,
                rms_norm_eps,
            )?;
            let post_ffn_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{prefix}.post_ffw_norm.weight"), device)?,
                rms_norm_eps,
            )?;

            let feed_forward_gate =
                ct.tensor(reader, &format!("{prefix}.ffn_gate.weight"), device)?;
            let feed_forward_up = ct.tensor(reader, &format!("{prefix}.ffn_up.weight"), device)?;
            let feed_forward_down =
                ct.tensor(reader, &format!("{prefix}.ffn_down.weight"), device)?;
            let mlp = Mlp {
                feed_forward_gate: QMatMul::from_qtensor(feed_forward_gate)?,
                feed_forward_up: QMatMul::from_qtensor(feed_forward_up)?,
                feed_forward_down: QMatMul::from_qtensor(feed_forward_down)?,
            };

            let (per_layer_inp_gate, per_layer_proj, per_layer_post_norm) =
                if per_layer_input_dim > 0 {
                    let gate = ct.tensor(reader, &format!("{prefix}.inp_gate.weight"), device)?;
                    let proj = ct.tensor(reader, &format!("{prefix}.proj.weight"), device)?;
                    let post_norm = RmsNorm::from_qtensor(
                        ct.tensor(reader, &format!("{prefix}.post_norm.weight"), device)?,
                        rms_norm_eps,
                    )?;
                    (
                        QMatMul::from_qtensor(gate)?,
                        QMatMul::from_qtensor(proj)?,
                        post_norm,
                    )
                } else {
                    // Dummy projections keep the struct uniform; never
                    // called when PLE globals are absent. Reuse ffn_gate
                    // shape-compatible tensors is unsafe, so construct
                    // zero-sized quantized tensors via mlp weights clone.
                    (
                        mlp.feed_forward_gate.clone(),
                        mlp.feed_forward_gate.clone(),
                        ffn_norm.clone(),
                    )
                };

            let out_scale = match ct.tensor(
                reader,
                &format!("{prefix}.layer_output_scale.weight"),
                device,
            ) {
                Ok(t) => {
                    let v = t.dequantize(device)?.flatten_all()?.to_vec1::<f32>()?;
                    *v.first().unwrap_or(&1.0)
                }
                Err(_) => 1.0,
            };

            let sliding_window_size = if is_swa {
                Some(sliding_window_size)
            } else {
                None
            };
            let rotary_embedding = if is_swa {
                swa_rotary.clone()
            } else {
                global_rotary.clone()
            };
            let v_norm_ones = Tensor::ones((head_dim,), DType::F32, device)?;

            let span_attn = tracing::span!(tracing::Level::TRACE, "attn");
            let span_mlp = tracing::span!(tracing::Level::TRACE, "mlp");

            layers.push(LayerWeights {
                attention_wq: QMatMul::from_qtensor(attention_wq)?,
                attention_wk,
                attention_wv,
                attention_wo: QMatMul::from_qtensor(attention_wo)?,
                attention_q_norm,
                attention_k_norm,
                attention_norm,
                post_attention_norm,
                ffn_norm,
                post_ffn_norm,
                mlp,
                per_layer_inp_gate,
                per_layer_proj,
                per_layer_post_norm,
                out_scale,
                n_head: head_count,
                n_kv_head: head_count_kv,
                head_dim,
                q_dim,
                sliding_window_size,
                rms_eps: rms_norm_eps,
                v_norm_ones,
                rotary_embedding,
                neg_inf: neg_inf.clone(),
                kv_cache: None,
                kv_source,
                span_attn,
                span_mlp,
            })
        }

        let span = tracing::span!(tracing::Level::TRACE, "model");
        let span_output = tracing::span!(tracing::Level::TRACE, "output");

        Ok(Self {
            tok_embedding,
            embedding_length,
            per_layer_tok_embedding,
            per_layer_model_proj,
            per_layer_proj_norm_weight,
            per_layer_input_dim,
            rms_eps: rms_norm_eps,
            layers,
            norm,
            output,
            final_logit_softcapping,
            span,
            span_output,
        })
    }

    /// Clear the KV cache across all layers.
    pub fn clear_kv_cache(&mut self) {
        for layer in self.layers.iter_mut() {
            layer.kv_cache = None;
        }
    }

    /// Truncate per-layer KV caches to at most `seq_len` positions
    /// (dim 2). Shared-KV layers hold no cache of their own and are
    /// skipped. Used to roll back draft KV after speculative
    /// verification rejects trailing draft tokens.
    pub fn truncate_kv_cache(&mut self, seq_len: usize) -> Result<()> {
        for layer in self.layers.iter_mut() {
            if let Some((k, v)) = &layer.kv_cache {
                if k.dims()[2] > seq_len {
                    layer.kv_cache = Some((k.narrow(2, 0, seq_len)?, v.narrow(2, 0, seq_len)?));
                }
            }
        }
        Ok(())
    }

    /// Snapshot per-layer KV caches to flat CPU buffers (one entry per
    /// layer; shared-KV layers always report empty buffers).
    pub fn kv_cache_snapshot(&self) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        let mut result = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            match &layer.kv_cache {
                None => result.push((vec![], vec![])),
                Some((k, v)) => {
                    let k_cpu = k.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
                    let v_cpu = v.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
                    result.push((k_cpu, v_cpu));
                }
            }
        }
        Ok(result)
    }

    /// Restore per-layer KV caches from a flat CPU snapshot.
    pub fn kv_cache_restore(&mut self, snapshot: &[(Vec<f32>, Vec<f32>)]) -> Result<()> {
        if snapshot.len() != self.layers.len() {
            candle::bail!(
                "kv_cache_restore: expected {} layers, got {}",
                self.layers.len(),
                snapshot.len()
            );
        }
        for (layer, (k_data, v_data)) in self.layers.iter_mut().zip(snapshot.iter()) {
            if k_data.is_empty() || v_data.is_empty() {
                layer.kv_cache = None;
                continue;
            }
            let n_kv_head = layer.n_kv_head;
            let head_dim = layer.head_dim;
            if k_data.len() != v_data.len() {
                candle::bail!(
                    "kv_cache_restore: keys/vals length mismatch for layer: {} vs {}",
                    k_data.len(),
                    v_data.len()
                );
            }
            let kv_elem_stride = n_kv_head * head_dim;
            if k_data.len() % kv_elem_stride != 0 {
                candle::bail!(
                    "kv_cache_restore: keys length {} not divisible by n_kv_head({}) * head_dim({}) = {}",
                    k_data.len(),
                    n_kv_head,
                    head_dim,
                    kv_elem_stride,
                );
            }
            let seq_len = k_data.len() / kv_elem_stride;
            let device = layer.neg_inf.device();
            let k = Tensor::from_vec(k_data.clone(), (1, n_kv_head, seq_len, head_dim), device)?;
            let v = Tensor::from_vec(v_data.clone(), (1, n_kv_head, seq_len, head_dim), device)?;
            layer.kv_cache = Some((k, v));
        }
        Ok(())
    }

    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (b_sz, seq_len) = x.dims2()?;
        let _enter = self.span.enter();

        let mut layer_in = self.tok_embedding.embedding(x)?;
        layer_in = (layer_in * (self.embedding_length as f64).sqrt())?;

        // Per-layer inputs (PLE), computed once per forward:
        //   ple = proj_norm(model_proj(inp) reshaped) + ple_rows * sqrt(ple_dim)/sqrt(2)
        // The 1/sqrt(embedding_length) projection scale is folded into
        // the RMSNorm eps (eps * embedding_length); 1/sqrt(2) is folded
        // into per_layer_proj_norm_weight at load. Mirrors llama.cpp
        // project_per_layer_inputs.
        let ple_inputs: Option<Tensor> = if let (
            Some(ple_embd),
            Some(model_proj),
            Some(proj_norm_w),
        ) = (
            &self.per_layer_tok_embedding,
            &self.per_layer_model_proj,
            &self.per_layer_proj_norm_weight,
        ) {
            let ple_rows = ple_embd.embedding(x)?;
            let ple_scaled =
                (ple_rows * ((self.per_layer_input_dim as f64).sqrt() / std::f64::consts::SQRT_2))?;
            let proj = model_proj.forward(&layer_in)?;
            let proj =
                proj.reshape((b_sz, seq_len, self.layers.len(), self.per_layer_input_dim))?;
            let proj_eps = (self.rms_eps * self.embedding_length as f64) as f32;
            let proj = candle_nn::ops::rms_norm(&proj, proj_norm_w, proj_eps)?;
            let ple_full =
                ple_scaled.reshape((b_sz, seq_len, self.layers.len(), self.per_layer_input_dim))?;
            Some((proj + ple_full)?)
        } else {
            None
        };

        for il in 0..self.layers.len() {
            let mask = if seq_len == 1 {
                None
            } else {
                Some(self.layers[il].mask(b_sz, seq_len, index_pos, x.dtype(), x.device())?)
            };
            // Clone the source layer's KV cache handles before taking the
            // mutable borrow on this layer. Source layers run earlier in
            // this same forward pass, so their caches already include the
            // current token(s).
            let shared_kv = self.layers[il]
                .kv_source
                .and_then(|src| self.layers[src].kv_cache.clone());
            let layer = &mut self.layers[il];

            let residual = &layer_in;
            let cur = layer.attention_norm.forward(&layer_in)?;
            let x = layer.forward_attn(&cur, mask.as_ref(), index_pos, shared_kv)?;
            let x = layer.post_attention_norm.forward(&x)?;
            let x = (x + residual)?;

            // FFN block
            let _enter = layer.span_mlp.enter();
            let attn_out = x;
            let x = layer.ffn_norm.forward(&attn_out)?;
            let x = layer.mlp.forward(&x)?;
            let x = layer.post_ffn_norm.forward(&x)?;
            let mut cur = (x + attn_out)?;
            drop(_enter);

            // Per-layer embedding injection:
            //   cur += post_norm(proj(gelu(inp_gate(cur)) * ple_inputs[il]))
            if let Some(ple) = &ple_inputs {
                let pe_in = cur.clone();
                let mut g = layer.per_layer_inp_gate.forward(&cur)?;
                g = g.gelu()?;
                let ple_layer = ple.narrow(2, il, 1)?.squeeze(2)?;
                g = (g * ple_layer)?;
                g = layer.per_layer_proj.forward(&g)?;
                g = layer.per_layer_post_norm.forward(&g)?;
                cur = (pe_in + g)?;
            }

            cur = (cur * (layer.out_scale as f64))?;
            layer_in = cur;
        }

        let x = layer_in.i((.., seq_len - 1, ..))?;
        let x = self.norm.forward(&x)?;
        let _enter = self.span_output.enter();
        let mut logits = self.output.forward(&x)?;
        if let Some(cap) = self.final_logit_softcapping {
            let cap = cap as f64;
            logits = (logits / cap)?;
            logits = logits.tanh()?;
            logits = (logits * cap)?;
        }
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::{LayerWeights, ModelWeights, QMatMul, RotaryEmbedding};
    use crate::quantized_nn::RmsNorm;
    use candle::{Device, Tensor};
    use std::sync::Arc;

    fn tiny_qmatmul(device: &Device) -> QMatMul {
        let t = Tensor::rand(-1f32, 1f32, (64, 64), device).unwrap();
        let q =
            candle::quantized::QTensor::quantize(&t, candle::quantized::GgmlDType::Q4_0).unwrap();
        QMatMul::from_qtensor(q).unwrap()
    }

    fn tiny_layer(device: &Device, kv_source: Option<usize>) -> LayerWeights {
        let qw = tiny_qmatmul(device);
        let norm = RmsNorm::from_qtensor(
            candle::quantized::QTensor::quantize(
                &Tensor::rand(-1f32, 1f32, (64,), device).unwrap(),
                candle::quantized::GgmlDType::Q4_0,
            )
            .unwrap(),
            1e-6,
        )
        .unwrap();
        let own_kv = kv_source.is_none();
        crate::models::quantized_gemma4::LayerWeights {
            attention_wq: qw.clone(),
            attention_wk: own_kv.then(|| qw.clone()),
            attention_wv: own_kv.then(|| qw.clone()),
            attention_wo: qw.clone(),
            attention_q_norm: norm.clone(),
            attention_k_norm: own_kv.then(|| norm.clone()),
            attention_norm: norm.clone(),
            post_attention_norm: norm.clone(),
            ffn_norm: norm.clone(),
            post_ffn_norm: norm.clone(),
            mlp: super::Mlp {
                feed_forward_gate: qw.clone(),
                feed_forward_up: qw.clone(),
                feed_forward_down: qw.clone(),
            },
            per_layer_inp_gate: qw.clone(),
            per_layer_proj: qw.clone(),
            per_layer_post_norm: norm.clone(),
            out_scale: 1.0,
            n_head: 8,
            n_kv_head: 2,
            head_dim: 32,
            q_dim: 256,
            sliding_window_size: Some(512),
            rms_eps: 1e-6,
            v_norm_ones: Tensor::ones((32,), candle::DType::F32, device).unwrap(),
            rotary_embedding: Arc::new(
                RotaryEmbedding::from_freqs(&vec![0.01f32; 16], device).unwrap(),
            ),
            neg_inf: Tensor::new(f32::NEG_INFINITY, device).unwrap(),
            kv_cache: None,
            kv_source,
            span_attn: tracing::span!(tracing::Level::TRACE, "attn"),
            span_mlp: tracing::span!(tracing::Level::TRACE, "mlp"),
        }
    }

    fn tiny_model() -> ModelWeights {
        let device = Device::Cpu;
        let qw = tiny_qmatmul(&device);
        let norm = RmsNorm::from_qtensor(
            candle::quantized::QTensor::quantize(
                &Tensor::rand(-1f32, 1f32, (64,), &device).unwrap(),
                candle::quantized::GgmlDType::Q4_0,
            )
            .unwrap(),
            1e-6,
        )
        .unwrap();
        ModelWeights {
            tok_embedding: qw.clone(),
            embedding_length: 64,
            per_layer_tok_embedding: None,
            per_layer_model_proj: None,
            per_layer_proj_norm_weight: None,
            per_layer_input_dim: 0,
            rms_eps: 1e-6,
            layers: vec![tiny_layer(&device, None), tiny_layer(&device, Some(0))],
            norm,
            output: qw,
            final_logit_softcapping: Some(30.0),
            span: tracing::span!(tracing::Level::TRACE, "model"),
            span_output: tracing::span!(tracing::Level::TRACE, "out"),
        }
    }

    #[test]
    fn snapshot_on_empty_model_returns_empty_buffers() {
        let model = tiny_model();
        let snap = model.kv_cache_snapshot().unwrap();
        assert_eq!(snap, vec![(vec![], vec![]), (vec![], vec![])]);
    }

    #[test]
    fn restore_rejects_wrong_layer_count() {
        let mut model = tiny_model();
        assert!(model.kv_cache_restore(&[(vec![], vec![])]).is_err());
    }

    #[test]
    fn restore_rejects_length_mismatch() {
        let mut model = tiny_model();
        assert!(model
            .kv_cache_restore(&[(vec![1.0; 256], vec![2.0; 128]), (vec![], vec![])])
            .is_err());
    }

    #[test]
    fn restore_rejects_indivisible_length() {
        let mut model = tiny_model();
        assert!(model
            .kv_cache_restore(&[(vec![1.0; 250], vec![2.0; 250]), (vec![], vec![])])
            .is_err());
    }

    #[test]
    fn snapshot_restore_roundtrip_and_clear() {
        let mut model = tiny_model();
        // n_kv_head=2, head_dim=32 -> stride 64; 128 elems = seq_len 2.
        let snap_in = vec![(vec![1.0f32; 128], vec![2.0f32; 128]), (vec![], vec![])];
        model.kv_cache_restore(&snap_in).unwrap();
        let snap_out = model.kv_cache_snapshot().unwrap();
        assert_eq!(snap_out, snap_in);
        model.clear_kv_cache();
        let snap_cleared = model.kv_cache_snapshot().unwrap();
        assert_eq!(snap_cleared, vec![(vec![], vec![]), (vec![], vec![])]);
    }
}
