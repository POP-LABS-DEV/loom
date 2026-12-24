use std::collections::HashMap;

#[derive(Clone, Debug)]
struct State {
    len: i32,
    link: i32,
    first_pos: i32,
    next: HashMap<i32, usize>,
}

/// Suffix automaton over token ids for prompt-lookup proposals.
#[derive(Clone, Debug)]
pub struct SuffixAutomaton {
    states: Vec<State>,
    last: usize,
    history: Vec<i32>,
}

impl SuffixAutomaton {
    pub fn new() -> Self {
        Self {
            states: vec![State {
                len: 0,
                link: -1,
                first_pos: -1,
                next: HashMap::new(),
            }],
            last: 0,
            history: Vec::new(),
        }
    }

    pub fn from_tokens(tokens: &[i32]) -> Self {
        let mut sam = Self::new();
        sam.extend_all(tokens);
        sam
    }

    pub fn extend_all(&mut self, tokens: &[i32]) {
        for token in tokens {
            self.extend(*token);
        }
    }

    pub fn extend(&mut self, token: i32) {
        let pos = self.history.len() as i32;
        self.history.push(token);

        let cur = self.states.len();
        self.states.push(State {
            len: self.states[self.last].len + 1,
            link: 0,
            first_pos: pos,
            next: HashMap::new(),
        });

        let mut p = self.last as i32;
        while p >= 0 && !self.states[p as usize].next.contains_key(&token) {
            self.states[p as usize].next.insert(token, cur);
            p = self.states[p as usize].link;
        }

        if p < 0 {
            self.states[cur].link = 0;
        } else {
            let q = self.states[p as usize].next[&token];
            if self.states[p as usize].len + 1 == self.states[q].len {
                self.states[cur].link = q as i32;
            } else {
                let clone = self.states.len();
                self.states.push(State {
                    len: self.states[p as usize].len + 1,
                    link: self.states[q].link,
                    first_pos: self.states[q].first_pos,
                    next: self.states[q].next.clone(),
                });
                while p >= 0 && self.states[p as usize].next.get(&token) == Some(&q) {
                    self.states[p as usize].next.insert(token, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q].link = clone as i32;
                self.states[cur].link = clone as i32;
            }
        }
        self.last = cur;
    }

    /// Propose up to `k` tokens that followed an earlier occurrence of a suffix.
    pub fn propose(&self, k: usize) -> Vec<i32> {
        if k == 0 || self.history.len() < 2 {
            return Vec::new();
        }
        let end = self.history.len() as i32 - 1;
        let mut v = self.last;
        while v != 0 {
            let first = self.states[v].first_pos;
            if first >= 0 && first < end {
                let start = (first + 1) as usize;
                return self.history[start..].iter().copied().take(k).collect();
            }
            v = self.states[v].link as usize;
        }
        Vec::new()
    }
}

impl Default for SuffixAutomaton {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proposes_tokens_after_repeated_suffix() {
        let mut sam = SuffixAutomaton::from_tokens(&[1, 2, 3, 4, 9]);
        sam.extend_all(&[1, 2, 3]);
        assert_eq!(sam.propose(2), vec![4, 9]);
    }

    #[test]
    fn empty_when_no_repeat() {
        let sam = SuffixAutomaton::from_tokens(&[7, 8, 9]);
        assert!(sam.propose(4).is_empty());
    }
}
