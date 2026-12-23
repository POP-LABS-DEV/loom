use blake3::Hasher;
use loom_core::{PREFIX_CHUNK_BYTES, PrefixKey};

/// Hash `system` and `messages` into 256-byte BLAKE3 chunks.
///
/// Parts are concatenated with a `0xff` separator so a system/messages split
/// cannot collide with a different split of the same bytes.
pub fn fingerprint(system: Option<&[u8]>, messages: Option<&[u8]>) -> PrefixKey {
    let mut buf = Vec::new();
    if let Some(system) = system {
        buf.extend_from_slice(system);
    }
    buf.push(0xff);
    if let Some(messages) = messages {
        buf.extend_from_slice(messages);
    }
    if buf.len() == 1 && system.is_none() && messages.is_none() {
        return PrefixKey::default();
    }

    let mut chunks = Vec::with_capacity(buf.len().div_ceil(PREFIX_CHUNK_BYTES));
    for chunk in buf.chunks(PREFIX_CHUNK_BYTES) {
        let hash = Hasher::new().update(chunk).finalize();
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&hash.as_bytes()[..8]);
        chunks.push(u64::from_le_bytes(bytes));
    }
    PrefixKey { chunks }
}

/// Tokenizer-free token estimate used for slot-class decisions.
pub fn estimate_tokens(system: Option<&[u8]>, messages: Option<&[u8]>) -> u32 {
    let bytes = system.map(<[u8]>::len).unwrap_or(0) + messages.map(<[u8]>::len).unwrap_or(0);
    u32::try_from(bytes.div_ceil(4)).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn growing_messages_share_a_long_prefix() {
        let system = br#""You are a coding agent.""#;
        let turn1 = br#"[{"role":"user","content":"fix the parser"}]"#;
        let turn2 = br#"[{"role":"user","content":"fix the parser"},{"role":"assistant","content":"ok"},{"role":"user","content":"add tests"}]"#;
        let a = fingerprint(Some(system), Some(turn1));
        let b = fingerprint(Some(system), Some(turn2));
        let lcp = a.lcp(&b);
        assert!(
            lcp + 1 >= a.chunks.len(),
            "lcp={lcp} turn1={}",
            a.chunks.len()
        );
        assert_ne!(a, b);
    }

    #[test]
    fn different_system_prompts_diverge() {
        let messages = br#"[{"role":"user","content":"hi"}]"#;
        let a = fingerprint(Some(br#""coding""#), Some(messages));
        let b = fingerprint(Some(br#""title""#), Some(messages));
        assert_eq!(a.lcp(&b), 0);
    }
}
