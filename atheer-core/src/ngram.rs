//! NGram cache for prompt-lookup drafting during generation.
//!
//! Maps token n-gram prefixes to observed continuations. The
//! generation loop (`InferenceEngine`) uses continuations as draft
//! candidates and verifies them against the target model; the
//! orchestrator `EcoMode` wraps this cache for mode-level control.
//! Moved from atheer-orchestrator (which re-exports it) so the core
//! generator can use it without a dependency cycle.

use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone)]
pub struct NGramCache {
    ngrams: HashMap<Vec<u32>, Vec<u32>>,
    max_order: usize,
    max_entries: usize,
    access_order: VecDeque<Vec<u32>>,
}

impl NGramCache {
    pub fn new(max_order: usize, max_entries: usize) -> Self {
        Self {
            ngrams: HashMap::new(),
            max_order,
            max_entries,
            access_order: VecDeque::new(),
        }
    }

    pub fn insert(&mut self, prefix: &[u32], continuation: &[u32]) {
        if prefix.len() > self.max_order || continuation.is_empty() {
            return;
        }

        let prefix_key = prefix.to_vec();

        self.ngrams
            .entry(prefix_key.clone())
            .or_default()
            .extend(continuation.iter().take(10));

        if !self.access_order.contains(&prefix_key) {
            self.access_order.push_back(prefix_key);
            if self.access_order.len() > self.max_entries {
                if let Some(oldest) = self.access_order.pop_front() {
                    self.ngrams.remove(&oldest);
                }
            }
        }
    }

    pub fn get(&self, prefix: &[u32]) -> Option<&Vec<u32>> {
        self.ngrams.get(prefix)
    }

    pub fn lookup(&self, prefix: &[u32]) -> Option<u32> {
        self.ngrams.get(prefix)?.first().copied()
    }

    pub fn clear(&mut self) {
        self.ngrams.clear();
        self.access_order.clear();
    }

    pub fn size(&self) -> usize {
        self.ngrams.len()
    }

    pub fn max_order(&self) -> usize {
        self.max_order
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_and_get() {
        let mut cache = NGramCache::new(3, 100);
        cache.insert(&[1, 2, 3], &[4, 5]);
        assert!(cache.get(&[1, 2, 3]).is_some());
        assert_eq!(cache.get(&[1, 2, 3]).unwrap(), &[4, 5]);
    }

    #[test]
    fn lookup_returns_first_continuation() {
        let mut cache = NGramCache::new(3, 100);
        cache.insert(&[1, 2, 3], &[4, 5, 6]);
        assert_eq!(cache.lookup(&[1, 2, 3]), Some(4));
    }

    #[test]
    fn eviction_removes_oldest() {
        let mut cache = NGramCache::new(3, 3);
        cache.insert(&[1, 2, 3], &[4]);
        cache.insert(&[2, 3, 4], &[5]);
        cache.insert(&[3, 4, 5], &[6]);
        cache.insert(&[4, 5, 6], &[7]);
        assert!(cache.get(&[1, 2, 3]).is_none());
        assert!(cache.get(&[4, 5, 6]).is_some());
    }

    #[test]
    fn insert_rejects_overlong_prefix() {
        let mut cache = NGramCache::new(3, 100);
        cache.insert(&[1, 2, 3, 4], &[5]);
        assert!(cache.get(&[1, 2, 3, 4]).is_none());
        assert_eq!(cache.size(), 0);
    }
}
