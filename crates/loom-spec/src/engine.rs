use crate::chat::ChatMessage;
use crate::error::SpecError;
use crate::verify::{VerifyOutcome, greedy_verify};

pub trait SpecEngine: Send {
    fn apply_chat(&mut self, messages: &[ChatMessage]) -> Result<String, SpecError>;
    fn tokenize(&mut self, text: &str) -> Result<Vec<i32>, SpecError>;
    fn detokenize(&mut self, tokens: &[i32]) -> Result<String, SpecError>;
    fn reset(&mut self) -> Result<(), SpecError>;
    fn prefill(&mut self, tokens: &[i32]) -> Result<(), SpecError>;
    fn prefill_target(&mut self, tokens: &[i32]) -> Result<(), SpecError> {
        self.prefill(tokens)
    }
    fn sync_draft(&mut self, tokens: &[i32]) -> Result<(), SpecError> {
        let _ = tokens;
        Ok(())
    }
    fn draft(&mut self, k: u32) -> Result<Vec<i32>, SpecError>;
    fn verify(&mut self, draft: &[i32]) -> Result<VerifyOutcome, SpecError>;
    fn greedy(&mut self) -> Result<i32, SpecError>;
    fn commit(&mut self, tokens: &[i32]) -> Result<(), SpecError>;
    fn is_eog(&self, token: i32) -> bool;
    fn unload(&mut self);
}

/// Deterministic stand-in used when `engine = "mock"`.
pub struct MockEngine {
    vocab: Vec<String>,
    generated: Vec<i32>,
    prompt: Vec<i32>,
}

impl MockEngine {
    pub fn new() -> Self {
        Self {
            vocab: vec![
                "<eog>".to_string(),
                "loom".to_string(),
                "spec".to_string(),
                "mock".to_string(),
            ],
            generated: Vec::new(),
            prompt: Vec::new(),
        }
    }

    fn intern(&mut self, piece: &str) -> i32 {
        if let Some(idx) = self.vocab.iter().position(|item| item == piece) {
            return idx as i32;
        }
        self.vocab.push(piece.to_string());
        (self.vocab.len() - 1) as i32
    }

    fn next_token(&self) -> i32 {
        match self.generated.len() {
            0 => 1,
            1 => 2,
            2 => 3,
            _ => 0,
        }
    }
}

impl Default for MockEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl SpecEngine for MockEngine {
    fn apply_chat(&mut self, messages: &[ChatMessage]) -> Result<String, SpecError> {
        Ok(messages
            .iter()
            .map(|msg| format!("{}: {}", msg.role, msg.content))
            .collect::<Vec<_>>()
            .join("\n"))
    }

    fn tokenize(&mut self, text: &str) -> Result<Vec<i32>, SpecError> {
        let mut tokens = Vec::new();
        for piece in text.split_whitespace() {
            tokens.push(self.intern(piece));
        }
        if tokens.is_empty() {
            tokens.push(self.intern("empty"));
        }
        Ok(tokens)
    }

    fn detokenize(&mut self, tokens: &[i32]) -> Result<String, SpecError> {
        Ok(tokens
            .iter()
            .filter_map(|token| self.vocab.get(*token as usize).cloned())
            .filter(|piece| piece != "<eog>")
            .collect::<Vec<_>>()
            .join(" "))
    }

    fn reset(&mut self) -> Result<(), SpecError> {
        self.generated.clear();
        self.prompt.clear();
        Ok(())
    }

    fn prefill(&mut self, tokens: &[i32]) -> Result<(), SpecError> {
        self.prompt = tokens.to_vec();
        self.generated.clear();
        Ok(())
    }

    fn draft(&mut self, k: u32) -> Result<Vec<i32>, SpecError> {
        let mut out = Vec::new();
        let mut generated = self.generated.clone();
        for _ in 0..k {
            let token = match generated.len() {
                0 => 1,
                1 => 2,
                2 => 3,
                _ => 0,
            };
            out.push(token);
            generated.push(token);
            if token == 0 {
                break;
            }
        }
        Ok(out)
    }

    fn verify(&mut self, draft: &[i32]) -> Result<VerifyOutcome, SpecError> {
        let mut target = Vec::new();
        let mut generated = self.generated.clone();
        for _ in 0..=draft.len() {
            let token = match generated.len() {
                0 => 1,
                1 => 2,
                2 => 3,
                _ => 0,
            };
            target.push(token);
            generated.push(token);
            if token == 0 {
                break;
            }
        }
        Ok(greedy_verify(draft, &target))
    }

    fn greedy(&mut self) -> Result<i32, SpecError> {
        Ok(self.next_token())
    }

    fn commit(&mut self, tokens: &[i32]) -> Result<(), SpecError> {
        self.generated.extend_from_slice(tokens);
        Ok(())
    }

    fn is_eog(&self, token: i32) -> bool {
        token == 0
    }

    fn unload(&mut self) {
        self.reset().ok();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_draft_matches_greedy() {
        let mut engine = MockEngine::new();
        engine.prefill(&[4]).unwrap();
        let draft = engine.draft(3).unwrap();
        let verified = engine.verify(&draft).unwrap();
        assert_eq!(verified.tokens, vec![1, 2, 3, 0]);
        assert_eq!(verified.n_accepted_draft, 3);
    }
}
