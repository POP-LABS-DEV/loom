use std::collections::HashMap;

const NGRAM: usize = 3;
const MAX_BYTES: usize = 16 * 1024 * 1024;
const ENTRY_BYTES: usize = 64;

/// Bounded rolling-hash n-gram cache used when the NPU draft is unavailable.
#[derive(Clone, Debug, Default)]
pub struct NgramCache {
    table: HashMap<u64, i32>,
}

impl NgramCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn observe(&mut self, history: &[i32]) {
        if history.len() <= NGRAM {
            return;
        }
        for idx in 0..history.len() - NGRAM {
            self.insert(&history[idx..idx + NGRAM], history[idx + NGRAM]);
        }
    }

    pub fn propose(&self, history: &[i32], k: usize) -> Vec<i32> {
        if k == 0 || history.len() < NGRAM {
            return Vec::new();
        }
        let mut cursor = history.to_vec();
        let mut out = Vec::new();
        for _ in 0..k {
            let gram = &cursor[cursor.len() - NGRAM..];
            let Some(&token) = self.table.get(&hash_ngram(gram)) else {
                break;
            };
            out.push(token);
            cursor.push(token);
        }
        out
    }

    fn insert(&mut self, gram: &[i32], next: i32) {
        if self.table.len().saturating_mul(ENTRY_BYTES) >= MAX_BYTES
            && let Some(key) = self.table.keys().next().copied()
        {
            self.table.remove(&key);
        }
        self.table.insert(hash_ngram(gram), next);
    }
}

fn hash_ngram(tokens: &[i32]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for token in tokens {
        hash ^= *token as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proposes_continuation_from_prompt_ngrams() {
        let mut cache = NgramCache::new();
        let history = [1, 2, 3, 4, 5];
        cache.observe(&history);
        assert_eq!(cache.propose(&[1, 2, 3], 2), vec![4, 5]);
    }
}
