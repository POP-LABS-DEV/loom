use blake3::Hasher;
use loom_core::{PREFIX_CHUNK_BYTES, PrefixKey};

/// Hash `system`, `tools`, and `messages` into 256-byte BLAKE3 chunks.
///
/// Parts are concatenated with a `0xff` separator so a split cannot collide
/// with a different split of the same bytes.
pub fn fingerprint(system: Option<&[u8]>, messages: Option<&[u8]>) -> PrefixKey {
    fingerprint_with_tools(system, None, messages)
}

/// Hash the canonicalized prefix, including tool schemas when present.
pub fn fingerprint_with_tools(
    system: Option<&[u8]>,
    tools: Option<&[u8]>,
    messages: Option<&[u8]>,
) -> PrefixKey {
    let mut buf = Vec::new();
    if let Some(system) = system {
        buf.extend_from_slice(system);
    }
    buf.push(0xff);
    if let Some(tools) = tools {
        buf.extend_from_slice(tools);
    }
    buf.push(0xff);
    if let Some(messages) = messages {
        buf.extend_from_slice(messages);
    }
    if buf.len() == 2 && system.is_none() && tools.is_none() && messages.is_none() {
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

    #[test]
    fn canonical_tools_share_a_prefix() {
        let a = br#"{"system":"Now 2026-12-23T21:00:00Z","tools":[{"type":"function","function":{"name":"read"}}],"messages":[{"role":"user","content":"hi"}]}"#;
        let b = br#"{"system":"Now 2026-12-23T22:11:12Z","tools":[{"function":{"name":"read"},"type":"function"}],"messages":[{"role":"user","content":"hi"}]}"#;
        let mut ca = bytes::BytesMut::new();
        let mut cb = bytes::BytesMut::new();
        loom_wire::canonicalize(a, loom_wire::CanonicalizeOpts::default(), &mut ca).unwrap();
        loom_wire::canonicalize(b, loom_wire::CanonicalizeOpts::default(), &mut cb).unwrap();
        let sa = loom_wire::scan_request(&ca).unwrap();
        let sb = loom_wire::scan_request(&cb).unwrap();
        let ka = fingerprint_with_tools(
            sa.system.map(|span| span.slice(&ca)),
            sa.tools.map(|span| span.slice(&ca)),
            sa.messages.map(|span| span.slice(&ca)),
        );
        let kb = fingerprint_with_tools(
            sb.system.map(|span| span.slice(&cb)),
            sb.tools.map(|span| span.slice(&cb)),
            sb.messages.map(|span| span.slice(&cb)),
        );
        assert_eq!(ka, kb);
    }
}
