//! Slab-bounded tool-schema canonicalize and timestamp pins.
//!
//! Rewrites request JSON without building a `serde_json::Value` tree.

use crate::scan::{Cursor, ScanError};
use bytes::BytesMut;
use memchr::memchr;

const TS_PIN: &[u8] = b"<LOOM_TS>";

/// Options for the canonicalize rewrite.
#[derive(Clone, Copy, Debug)]
pub struct CanonicalizeOpts {
    pub pin_timestamps: bool,
    pub sort_tool_keys: bool,
}

impl Default for CanonicalizeOpts {
    fn default() -> Self {
        Self {
            pin_timestamps: true,
            sort_tool_keys: true,
        }
    }
}

/// Rewrite `body` into `out`. Returns `true` when the bytes changed.
pub fn canonicalize(
    body: &[u8],
    opts: CanonicalizeOpts,
    out: &mut BytesMut,
) -> Result<bool, ScanError> {
    out.clear();
    out.reserve(body.len().saturating_add(64));
    if !opts.pin_timestamps && !opts.sort_tool_keys {
        out.extend_from_slice(body);
        return Ok(false);
    }

    let mut cur = Cursor { body, pos: 0 };
    cur.skip_ws();
    if cur.peek() != Some(b'{') {
        return Err(ScanError::NotObject);
    }

    let mut fields = Vec::new();
    collect_object_fields(&mut cur, &mut fields)?;
    cur.skip_ws();

    let mut changed = false;
    out.extend_from_slice(b"{");
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            out.extend_from_slice(b",");
        }
        write_json_string(out, field.key);
        out.extend_from_slice(b":");
        let value = &body[field.value_start..field.value_end];
        match field.key {
            b"tools" if opts.sort_tool_keys => {
                let before = out.len();
                write_sorted_value(body, field.value_start, field.value_end, out)?;
                if &out[before..] != value {
                    changed = true;
                }
            }
            b"system" if opts.pin_timestamps => {
                if write_pinned_value(body, field.value_start, field.value_end, out)? {
                    changed = true;
                }
            }
            b"messages" if opts.pin_timestamps => {
                if messages_need_pin(value) {
                    if write_pinned_messages(body, field.value_start, field.value_end, out)? {
                        changed = true;
                    }
                } else {
                    out.extend_from_slice(value);
                }
            }
            _ => out.extend_from_slice(value),
        }
    }
    out.extend_from_slice(b"}");
    if !changed {
        out.clear();
        out.extend_from_slice(body);
    }
    Ok(changed)
}

struct Field<'a> {
    key: &'a [u8],
    value_start: usize,
    value_end: usize,
}

fn collect_object_fields<'a>(
    cur: &mut Cursor<'a>,
    fields: &mut Vec<Field<'a>>,
) -> Result<(), ScanError> {
    if cur.next() != Some(b'{') {
        return Err(ScanError::Invalid);
    }
    loop {
        cur.skip_ws();
        match cur.peek() {
            Some(b'}') => {
                cur.pos += 1;
                return Ok(());
            }
            Some(b'"') => {}
            Some(_) => return Err(ScanError::Invalid),
            None => return Err(ScanError::Truncated),
        }
        let key = cur.parse_string()?;
        cur.skip_ws();
        if cur.next() != Some(b':') {
            return Err(ScanError::Invalid);
        }
        cur.skip_ws();
        let value_start = cur.pos;
        cur.skip_value()?;
        fields.push(Field {
            key,
            value_start,
            value_end: cur.pos,
        });
        cur.skip_ws();
        match cur.peek() {
            Some(b',') => cur.pos += 1,
            Some(b'}') => {}
            Some(_) => return Err(ScanError::Invalid),
            None => return Err(ScanError::Truncated),
        }
    }
}

fn write_sorted_value(
    body: &[u8],
    start: usize,
    end: usize,
    out: &mut BytesMut,
) -> Result<(), ScanError> {
    let mut cur = Cursor { body, pos: start };
    cur.skip_ws();
    write_sorted_from_cursor(&mut cur, out)?;
    if cur.pos > end {
        return Err(ScanError::Invalid);
    }
    Ok(())
}

fn write_sorted_from_cursor(cur: &mut Cursor<'_>, out: &mut BytesMut) -> Result<(), ScanError> {
    cur.skip_ws();
    match cur.peek() {
        Some(b'{') => {
            let mut fields = Vec::new();
            collect_object_fields(cur, &mut fields)?;
            fields.sort_by(|a, b| a.key.cmp(b.key));
            out.extend_from_slice(b"{");
            for (i, field) in fields.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(b",");
                }
                write_json_string(out, field.key);
                out.extend_from_slice(b":");
                let mut nested = Cursor {
                    body: cur.body,
                    pos: field.value_start,
                };
                write_sorted_from_cursor(&mut nested, out)?;
            }
            out.extend_from_slice(b"}");
            Ok(())
        }
        Some(b'[') => {
            cur.pos += 1;
            out.extend_from_slice(b"[");
            let mut first = true;
            loop {
                cur.skip_ws();
                match cur.peek() {
                    Some(b']') => {
                        cur.pos += 1;
                        out.extend_from_slice(b"]");
                        return Ok(());
                    }
                    Some(_) => {
                        if !first {
                            out.extend_from_slice(b",");
                        }
                        first = false;
                        write_sorted_from_cursor(cur, out)?;
                    }
                    None => return Err(ScanError::Truncated),
                }
                cur.skip_ws();
                match cur.peek() {
                    Some(b',') => cur.pos += 1,
                    Some(b']') => {}
                    Some(_) => return Err(ScanError::Invalid),
                    None => return Err(ScanError::Truncated),
                }
            }
        }
        Some(_) => {
            let start = cur.pos;
            cur.skip_value()?;
            out.extend_from_slice(&cur.body[start..cur.pos]);
            Ok(())
        }
        None => Err(ScanError::Truncated),
    }
}

fn write_pinned_value(
    body: &[u8],
    start: usize,
    end: usize,
    out: &mut BytesMut,
) -> Result<bool, ScanError> {
    let raw = &body[start..end];
    if raw.first() == Some(&b'"') {
        return write_pinned_string(raw, out);
    }
    out.extend_from_slice(raw);
    Ok(false)
}

fn messages_need_pin(messages: &[u8]) -> bool {
    contains_bytes(messages, b"\"system\"") || contains_bytes(messages, b"\"developer\"")
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    let mut rest = haystack;
    while let Some(pos) = memchr(needle[0], rest) {
        if rest[pos..].starts_with(needle) {
            return true;
        }
        rest = &rest[pos + 1..];
    }
    false
}

fn write_pinned_messages(
    body: &[u8],
    start: usize,
    end: usize,
    out: &mut BytesMut,
) -> Result<bool, ScanError> {
    let mut cur = Cursor { body, pos: start };
    cur.skip_ws();
    if cur.next() != Some(b'[') {
        out.extend_from_slice(&body[start..end]);
        return Ok(false);
    }
    out.extend_from_slice(b"[");
    let mut changed = false;
    let mut first = true;
    loop {
        cur.skip_ws();
        match cur.peek() {
            Some(b']') => {
                out.extend_from_slice(b"]");
                return Ok(changed);
            }
            Some(b'{') => {
                if !first {
                    out.extend_from_slice(b",");
                }
                first = false;
                let msg_start = cur.pos;
                cur.skip_value()?;
                if write_pinned_message(body, msg_start, cur.pos, out)? {
                    changed = true;
                }
            }
            Some(_) => {
                if !first {
                    out.extend_from_slice(b",");
                }
                first = false;
                let value_start = cur.pos;
                cur.skip_value()?;
                out.extend_from_slice(&body[value_start..cur.pos]);
            }
            None => return Err(ScanError::Truncated),
        }
        cur.skip_ws();
        match cur.peek() {
            Some(b',') => cur.pos += 1,
            Some(b']') => {}
            Some(_) => return Err(ScanError::Invalid),
            None => return Err(ScanError::Truncated),
        }
    }
}

fn write_pinned_message(
    body: &[u8],
    start: usize,
    end: usize,
    out: &mut BytesMut,
) -> Result<bool, ScanError> {
    let mut cur = Cursor { body, pos: start };
    let mut fields = Vec::new();
    collect_object_fields(&mut cur, &mut fields)?;
    let role = fields
        .iter()
        .find(|field| field.key == b"role")
        .map(|field| unquote(&body[field.value_start..field.value_end]).unwrap_or(&[]));
    let pin = role == Some(b"system") || role == Some(b"developer");
    if !pin {
        out.extend_from_slice(&body[start..end]);
        return Ok(false);
    }
    out.extend_from_slice(b"{");
    let mut changed = false;
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            out.extend_from_slice(b",");
        }
        write_json_string(out, field.key);
        out.extend_from_slice(b":");
        if field.key == b"content" {
            if write_pinned_content(body, field.value_start, field.value_end, out)? {
                changed = true;
            }
        } else {
            out.extend_from_slice(&body[field.value_start..field.value_end]);
        }
    }
    out.extend_from_slice(b"}");
    Ok(changed)
}

fn write_pinned_content(
    body: &[u8],
    start: usize,
    end: usize,
    out: &mut BytesMut,
) -> Result<bool, ScanError> {
    let raw = &body[start..end];
    if raw.first() == Some(&b'"') {
        return write_pinned_string(raw, out);
    }
    if raw.first() != Some(&b'[') {
        out.extend_from_slice(raw);
        return Ok(false);
    }
    let mut cur = Cursor { body, pos: start };
    cur.pos += 1;
    out.extend_from_slice(b"[");
    let mut changed = false;
    let mut first = true;
    loop {
        cur.skip_ws();
        match cur.peek() {
            Some(b']') => {
                out.extend_from_slice(b"]");
                return Ok(changed);
            }
            Some(b'{') => {
                if !first {
                    out.extend_from_slice(b",");
                }
                first = false;
                let part_start = cur.pos;
                cur.skip_value()?;
                if write_pinned_text_part(body, part_start, cur.pos, out)? {
                    changed = true;
                }
            }
            Some(_) => {
                if !first {
                    out.extend_from_slice(b",");
                }
                first = false;
                let value_start = cur.pos;
                cur.skip_value()?;
                out.extend_from_slice(&body[value_start..cur.pos]);
            }
            None => return Err(ScanError::Truncated),
        }
        cur.skip_ws();
        match cur.peek() {
            Some(b',') => cur.pos += 1,
            Some(b']') => {}
            Some(_) => return Err(ScanError::Invalid),
            None => return Err(ScanError::Truncated),
        }
    }
}

fn write_pinned_text_part(
    body: &[u8],
    start: usize,
    _end: usize,
    out: &mut BytesMut,
) -> Result<bool, ScanError> {
    let mut cur = Cursor { body, pos: start };
    let mut fields = Vec::new();
    collect_object_fields(&mut cur, &mut fields)?;
    out.extend_from_slice(b"{");
    let mut changed = false;
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            out.extend_from_slice(b",");
        }
        write_json_string(out, field.key);
        out.extend_from_slice(b":");
        if field.key == b"text" {
            if write_pinned_value(body, field.value_start, field.value_end, out)? {
                changed = true;
            }
        } else {
            out.extend_from_slice(&body[field.value_start..field.value_end]);
        }
    }
    out.extend_from_slice(b"}");
    Ok(changed)
}

fn write_pinned_string(raw: &[u8], out: &mut BytesMut) -> Result<bool, ScanError> {
    let inner = unquote(raw).ok_or(ScanError::Invalid)?;
    let mut changed = false;
    out.extend_from_slice(b"\"");
    let mut i = 0;
    while i < inner.len() {
        if let Some(len) = timestamp_len(&inner[i..]) {
            out.extend_from_slice(TS_PIN);
            i += len;
            changed = true;
            continue;
        }
        out.extend_from_slice(&inner[i..i + 1]);
        i += 1;
    }
    out.extend_from_slice(b"\"");
    Ok(changed)
}

fn timestamp_len(bytes: &[u8]) -> Option<usize> {
    // YYYY-MM-DD[ T]HH:MM:SS(.frac)?(Z|±HH:MM)?
    if bytes.len() < 19 {
        return None;
    }
    if !(bytes[0].is_ascii_digit()
        && bytes[1].is_ascii_digit()
        && bytes[2].is_ascii_digit()
        && bytes[3].is_ascii_digit()
        && bytes[4] == b'-'
        && bytes[5].is_ascii_digit()
        && bytes[6].is_ascii_digit()
        && bytes[7] == b'-'
        && bytes[8].is_ascii_digit()
        && bytes[9].is_ascii_digit()
        && (bytes[10] == b'T' || bytes[10] == b' ')
        && bytes[11].is_ascii_digit()
        && bytes[12].is_ascii_digit()
        && bytes[13] == b':'
        && bytes[14].is_ascii_digit()
        && bytes[15].is_ascii_digit()
        && bytes[16] == b':'
        && bytes[17].is_ascii_digit()
        && bytes[18].is_ascii_digit())
    {
        return None;
    }
    let mut len = 19;
    if bytes.get(len) == Some(&b'.') {
        len += 1;
        let frac = len;
        while bytes.get(len).is_some_and(u8::is_ascii_digit) {
            len += 1;
        }
        if len == frac {
            return None;
        }
    }
    match bytes.get(len) {
        Some(b'Z' | b'z') => len += 1,
        Some(b'+' | b'-')
            if bytes.get(len + 1).is_some_and(u8::is_ascii_digit)
                && bytes.get(len + 2).is_some_and(u8::is_ascii_digit)
                && bytes.get(len + 3) == Some(&b':')
                && bytes.get(len + 4).is_some_and(u8::is_ascii_digit)
                && bytes.get(len + 5).is_some_and(u8::is_ascii_digit) =>
        {
            len += 6;
        }
        _ => {}
    }
    Some(len)
}

fn unquote(raw: &[u8]) -> Option<&[u8]> {
    if raw.len() >= 2 && raw[0] == b'"' && raw[raw.len() - 1] == b'"' {
        Some(&raw[1..raw.len() - 1])
    } else {
        None
    }
}

fn write_json_string(out: &mut BytesMut, key: &[u8]) {
    out.extend_from_slice(b"\"");
    out.extend_from_slice(key);
    out.extend_from_slice(b"\"");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan_request;
    use std::time::Instant;

    fn canon(body: &[u8]) -> Vec<u8> {
        let mut out = BytesMut::new();
        canonicalize(body, CanonicalizeOpts::default(), &mut out).unwrap();
        out.to_vec()
    }

    #[test]
    fn shuffled_tool_keys_and_timestamps_match() {
        let a = br#"{
            "model":"gemma",
            "system":"You are a coding agent. Now: 2026-12-23T21:00:00Z",
            "tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}],
            "messages":[{"role":"user","content":"hi"}]
        }"#;
        let b = br#"{
            "model":"gemma",
            "system":"You are a coding agent. Now: 2026-12-23T21:59:59-05:00",
            "tools":[{"function":{"parameters":{"properties":{"path":{"type":"string"}},"type":"object"},"name":"read"},"type":"function"}],
            "messages":[{"role":"user","content":"hi"}]
        }"#;
        let ca = canon(a);
        let cb = canon(b);
        let sa = scan_request(&ca).unwrap();
        let sb = scan_request(&cb).unwrap();
        assert_eq!(
            sa.system.map(|span| span.slice(&ca)),
            sb.system.map(|span| span.slice(&cb))
        );
        assert_eq!(
            sa.tools.map(|span| span.slice(&ca)),
            sb.tools.map(|span| span.slice(&cb))
        );
        assert_eq!(ca, cb);
        assert!(
            sa.system
                .unwrap()
                .slice(&ca)
                .windows(TS_PIN.len())
                .any(|w| w == TS_PIN)
        );
    }

    #[test]
    fn pins_system_role_message_timestamps() {
        let body = br#"{"messages":[{"role":"system","content":"stamp 2026-01-02T03:04:05Z"},{"role":"user","content":"keep 2026-01-02T03:04:05Z"}]}"#;
        let out = canon(body);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("<LOOM_TS>"));
        assert!(text.contains("keep 2026-01-02T03:04:05Z"));
    }

    #[test]
    fn timestamp_pins_stay_stable() {
        let body = br#"{"system":"Now 2026-12-23T21:00:00Z","messages":[{"role":"system","content":"Now 2026-12-23T21:00:00Z"}]}"#;
        let mut out = BytesMut::new();
        canonicalize(body, CanonicalizeOpts::default(), &mut out).unwrap();
        let text = String::from_utf8(out.to_vec()).unwrap();
        assert!(text.contains("<LOOM_TS>"));
        assert!(!text.contains("2026-12-23T21:00:00Z"));
    }

    #[test]
    fn canonicalize_50k_payload_under_200us_p99() {
        let filler = "x".repeat(200_000);
        let body = format!(
            "{{\"model\":\"gemma\",\"system\":\"Now 2026-12-23T21:00:00Z\",\"tools\":[{{\"function\":{{\"name\":\"read\",\"parameters\":{{\"type\":\"object\"}}}},\"type\":\"function\"}}],\"messages\":[{{\"role\":\"user\",\"content\":\"{filler}\"}}]}}"
        );
        let mut out = BytesMut::with_capacity(body.len() + 64);
        for _ in 0..8 {
            canonicalize(body.as_bytes(), CanonicalizeOpts::default(), &mut out).unwrap();
        }
        let mut samples = Vec::with_capacity(64);
        for _ in 0..64 {
            let start = Instant::now();
            canonicalize(body.as_bytes(), CanonicalizeOpts::default(), &mut out).unwrap();
            samples.push(start.elapsed().as_micros() as u64);
        }
        samples.sort_unstable();
        let p99 = samples[(samples.len() * 99) / 100];
        if cfg!(debug_assertions) {
            assert!(
                p99 < 10_000,
                "debug canonicalize_us p99={p99} exceeds 10 ms on a 50k-token payload"
            );
        } else {
            assert!(
                p99 < 200,
                "canonicalize_us p99={p99} exceeds 200 us on a 50k-token payload"
            );
        }
    }
}
