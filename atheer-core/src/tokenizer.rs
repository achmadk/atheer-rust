use crate::{AtheerCoreError, Result};

/// Wrapper around the Hugging Face `tokenizers` crate.
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    /// Optional BOS token from GGUF metadata. Some `tokenizer.json`
    /// files (e.g. Gemma 4) do not add BOS via their post-processor
    /// even though the model expects it; when set, `encode` with
    /// `add_special_tokens = true` prepends it unless already present.
    bos_token_id: Option<u32>,
}

impl Tokenizer {
    /// Load a tokenizer from a `tokenizer.json` file.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| AtheerCoreError::TokenizerLoadFailed(e.to_string()))?;
        Ok(Self {
            inner,
            bos_token_id: None,
        })
    }

    /// Configure the BOS token ID to prepend on `encode(..., true)`.
    pub fn with_bos_token_id(mut self, bos_token_id: u32) -> Self {
        self.bos_token_id = Some(bos_token_id);
        self
    }

    /// Encode text to token IDs.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Vec<u32> {
        let encoding = self
            .inner
            .encode(text, add_special_tokens)
            .unwrap_or_else(|_| self.inner.encode("", false).unwrap());
        let mut ids = encoding.get_ids().to_vec();
        if add_special_tokens {
            if let Some(bos) = self.bos_token_id {
                if ids.first() != Some(&bos) {
                    ids.insert(0, bos);
                }
            }
        }
        ids
    }

    /// Decode token IDs back to text.
    pub fn decode(&self, tokens: &[u32], skip_special_tokens: bool) -> String {
        self.inner
            .decode(tokens, skip_special_tokens)
            .unwrap_or_default()
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    /// Look up a token string and return its integer id, if defined in the vocabulary.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    pub fn clone_inner(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            bos_token_id: self.bos_token_id,
        }
    }
}
