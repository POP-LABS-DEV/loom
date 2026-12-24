//! Rolling session hashes for stuck agent-loop detection.

use blake3::Hasher;
use std::collections::{HashMap, VecDeque};

/// Per-session rolling window of assistant and tool-error hashes.
#[derive(Debug, Default)]
pub struct StuckLoopDetector {
    sessions: HashMap<String, SessionLoop>,
}

#[derive(Debug, Default)]
struct SessionLoop {
    hashes: VecDeque<[u8; 32]>,
    fired: bool,
}

impl StuckLoopDetector {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record the latest assistant or tool-error turns for `session`.
    ///
    /// Returns true once when the last `matches` hashes are identical.
    /// A different hash resets the consecutive counter. `window` caps history.
    pub fn observe(
        &mut self,
        session: &str,
        turns: &[[u8; 32]],
        window: usize,
        matches: usize,
    ) -> bool {
        if session.is_empty() || matches == 0 {
            return false;
        }
        let state = self.sessions.entry(session.to_string()).or_default();
        state.hashes.clear();
        for hash in turns.iter().rev().take(window.max(matches)).rev() {
            state.hashes.push_back(*hash);
        }
        let consecutive = consecutive_tail(&state.hashes);
        if consecutive >= matches {
            if state.fired {
                return false;
            }
            state.fired = true;
            true
        } else {
            state.fired = false;
            false
        }
    }
}

/// Hash one assistant or tool-error turn.
pub fn hash_turn(role: &str, content: &str) -> [u8; 32] {
    let mut hasher = Hasher::new();
    hasher.update(role.as_bytes());
    hasher.update(&[0xff]);
    hasher.update(content.as_bytes());
    *hasher.finalize().as_bytes()
}

fn consecutive_tail(hashes: &VecDeque<[u8; 32]>) -> usize {
    let Some(last) = hashes.back() else {
        return 0;
    };
    hashes.iter().rev().take_while(|hash| *hash == last).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_matching_turns_fire_once_and_a_new_turn_resets() {
        let mut detector = StuckLoopDetector::new();
        let same = hash_turn("assistant", "retry the same edit");
        let other = hash_turn("assistant", "try a different edit");
        assert!(!detector.observe("s1", &[same, same], 6, 3));
        assert!(detector.observe("s1", &[same, same, same], 6, 3));
        assert!(!detector.observe("s1", &[same, same, same], 6, 3));
        assert!(!detector.observe("s1", &[same, same, other], 6, 3));
        assert!(detector.observe("s1", &[other, other, other], 6, 3));
    }

    #[test]
    fn pinned_timestamps_hash_to_the_same_turn() {
        let a = hash_turn("assistant", "Now <LOOM_TS> retry");
        let b = hash_turn("assistant", "Now <LOOM_TS> retry");
        assert_eq!(a, b);
    }
}
