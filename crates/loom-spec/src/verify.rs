/// Greedy speculative verification.
///
/// `target` holds the target model's greedy tokens for each draft position,
/// plus one bonus token when every draft token matches.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VerifyOutcome {
    pub tokens: Vec<i32>,
    pub n_accepted_draft: u32,
}

pub fn greedy_verify(draft: &[i32], target: &[i32]) -> VerifyOutcome {
    let mut tokens = Vec::new();
    let mut n_accepted_draft = 0;
    for (i, drafted) in draft.iter().enumerate() {
        let Some(got) = target.get(i).copied() else {
            break;
        };
        if got == *drafted {
            tokens.push(got);
            n_accepted_draft += 1;
        } else {
            tokens.push(got);
            return VerifyOutcome {
                tokens,
                n_accepted_draft,
            };
        }
    }
    if target.len() > draft.len() {
        tokens.push(target[draft.len()]);
    }
    VerifyOutcome {
        tokens,
        n_accepted_draft,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_matching_prefix_and_emits_correction() {
        let out = greedy_verify(&[10, 11, 12], &[10, 99, 12, 13]);
        assert_eq!(out.tokens, vec![10, 99]);
        assert_eq!(out.n_accepted_draft, 1);
    }

    #[test]
    fn emits_bonus_when_all_draft_tokens_match() {
        let out = greedy_verify(&[1, 2], &[1, 2, 3]);
        assert_eq!(out.tokens, vec![1, 2, 3]);
        assert_eq!(out.n_accepted_draft, 2);
    }
}
