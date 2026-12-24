use blake3::Hasher;
use memchr::memchr;
use thiserror::Error;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub fn slice(self, body: &[u8]) -> &[u8] {
        &body[self.start..self.end]
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Scan {
    pub open_brace: Option<usize>,
    pub model: Option<Span>,
    pub stream: Option<bool>,
    pub cache_prompt: Option<bool>,
    pub max_tokens: Option<u32>,
    pub id_slot: Option<i32>,
    pub id_slot_value: Option<Span>,
    pub messages: Option<Span>,
    pub system: Option<Span>,
    pub tools: Option<Span>,
    pub prefix_hash: [u8; 32],
}

#[derive(Debug, Error, Eq, PartialEq)]
pub enum ScanError {
    #[error("request body is not a JSON object")]
    NotObject,
    #[error("truncated JSON")]
    Truncated,
    #[error("invalid JSON")]
    Invalid,
}

/// Scan a JSON request body without building a DOM.
///
/// Field spans point at raw value bytes. String spans exclude the surrounding quotes.
pub fn scan_request(body: &[u8]) -> Result<Scan, ScanError> {
    let mut cur = Cursor { body, pos: 0 };
    cur.skip_ws();
    let open = cur.pos;
    if cur.peek() != Some(b'{') {
        return Err(ScanError::NotObject);
    }
    cur.pos += 1;

    let mut scan = Scan {
        open_brace: Some(open),
        ..Scan::default()
    };
    let mut hasher = Hasher::new();

    loop {
        cur.skip_ws();
        match cur.peek() {
            Some(b'}') => {
                break;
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
        let value = Span {
            start: value_start,
            end: cur.pos,
        };

        match key {
            b"model" => scan.model = string_inner(body, value),
            b"stream" => scan.stream = parse_bool(value.slice(body)),
            b"cache_prompt" => scan.cache_prompt = parse_bool(value.slice(body)),
            b"max_tokens" => scan.max_tokens = parse_u32(value.slice(body)),
            b"id_slot" => {
                scan.id_slot = parse_i32(value.slice(body));
                scan.id_slot_value = Some(value);
            }
            b"messages" => {
                scan.messages = Some(value);
                hasher.update(value.slice(body));
            }
            b"system" => {
                scan.system = Some(value);
                hasher.update(value.slice(body));
            }
            b"tools" => {
                scan.tools = Some(value);
                hasher.update(value.slice(body));
            }
            _ => {}
        }

        cur.skip_ws();
        match cur.peek() {
            Some(b',') => cur.pos += 1,
            Some(b'}') => {}
            Some(_) => return Err(ScanError::Invalid),
            None => return Err(ScanError::Truncated),
        }
    }

    scan.prefix_hash = *hasher.finalize().as_bytes();
    Ok(scan)
}

/// System prompt bytes used for repo-prewarm restore matching.
///
/// Prefers a top-level `system` string, then the first `system` or `developer`
/// message content. Returned slices exclude surrounding quotes.
pub fn system_prompt_bytes<'a>(body: &'a [u8], scan: &Scan) -> Option<&'a [u8]> {
    if let Some(span) = scan.system {
        return Some(unquote(span.slice(body)));
    }
    scan.messages
        .and_then(|span| first_system_content(span.slice(body)))
}

/// Decode a JSON string so prewarm matching ignores encoder differences.
///
/// `serde_json` emits UTF-8 while some clients emit `\uXXXX`. The returned
/// bytes are the logical prompt text.
pub fn system_prompt_decoded(body: &[u8], scan: &Scan) -> Option<Vec<u8>> {
    system_prompt_bytes(body, scan).map(decode_json_string)
}

/// Unescape a JSON string body. Invalid escapes are kept literally.
pub fn decode_json_string(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] != b'\\' {
            out.push(raw[i]);
            i += 1;
            continue;
        }
        i += 1;
        let Some(&esc) = raw.get(i) else {
            out.push(b'\\');
            break;
        };
        match esc {
            b'"' | b'\\' | b'/' => out.push(esc),
            b'b' => out.push(0x08),
            b'f' => out.push(0x0c),
            b'n' => out.push(b'\n'),
            b'r' => out.push(b'\r'),
            b't' => out.push(b'\t'),
            b'u' => {
                if let Some((ch, consumed)) = parse_json_unicode(raw, i + 1) {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    i += consumed;
                } else {
                    out.extend_from_slice(b"\\u");
                }
            }
            other => {
                out.push(b'\\');
                out.push(other);
            }
        }
        i += 1;
    }
    out
}

fn parse_json_unicode(raw: &[u8], start: usize) -> Option<(char, usize)> {
    let unit = parse_hex4(raw.get(start..start + 4)?)?;
    if (0xD800..=0xDBFF).contains(&unit) {
        if raw.get(start + 4) == Some(&b'\\') && raw.get(start + 5) == Some(&b'u') {
            let low = parse_hex4(raw.get(start + 6..start + 10)?)?;
            if (0xDC00..=0xDFFF).contains(&low) {
                let cp = 0x10000 + (((unit - 0xD800) << 10) + (low - 0xDC00)) as u32;
                return char::from_u32(cp).map(|ch| (ch, 10));
            }
        }
        return None;
    }
    char::from_u32(unit as u32).map(|ch| (ch, 4))
}

fn parse_hex4(bytes: &[u8]) -> Option<u16> {
    if bytes.len() != 4 {
        return None;
    }
    let mut value = 0u16;
    for byte in bytes {
        value = value.checked_mul(16)?;
        value = value.checked_add(match byte {
            b'0'..=b'9' => u16::from(byte - b'0'),
            b'a'..=b'f' => u16::from(byte - b'a' + 10),
            b'A'..=b'F' => u16::from(byte - b'A' + 10),
            _ => return None,
        })?;
    }
    Some(value)
}

fn unquote(raw: &[u8]) -> &[u8] {
    if raw.len() >= 2 && raw[0] == b'"' && raw[raw.len() - 1] == b'"' {
        &raw[1..raw.len() - 1]
    } else {
        raw
    }
}

fn first_system_content(messages: &[u8]) -> Option<&[u8]> {
    let mut cur = Cursor {
        body: messages,
        pos: 0,
    };
    cur.skip_ws();
    if cur.next() != Some(b'[') {
        return None;
    }
    loop {
        cur.skip_ws();
        match cur.peek() {
            Some(b']') => return None,
            Some(b'{') => {}
            Some(b',') => {
                cur.pos += 1;
                continue;
            }
            _ => return None,
        }
        let start = cur.pos;
        cur.skip_value().ok()?;
        let object = &messages[start..cur.pos];
        if let Some(content) = system_content_in_object(object) {
            return Some(content);
        }
        cur.skip_ws();
        if cur.peek() == Some(b',') {
            cur.pos += 1;
        }
    }
}

fn system_content_in_object(object: &[u8]) -> Option<&[u8]> {
    let mut cur = Cursor {
        body: object,
        pos: 0,
    };
    cur.skip_ws();
    if cur.next() != Some(b'{') {
        return None;
    }
    let mut role = None;
    let mut content = None;
    loop {
        cur.skip_ws();
        match cur.peek() {
            Some(b'}') => break,
            Some(b'"') => {}
            Some(b',') => {
                cur.pos += 1;
                continue;
            }
            _ => return None,
        }
        let key = cur.parse_string().ok()?;
        cur.skip_ws();
        if cur.next() != Some(b':') {
            return None;
        }
        cur.skip_ws();
        let value_start = cur.pos;
        cur.skip_value().ok()?;
        let value = &object[value_start..cur.pos];
        match key {
            b"role" => role = Some(unquote(value)),
            b"content" => content = Some(unquote(value)),
            _ => {}
        }
        cur.skip_ws();
        if cur.peek() == Some(b',') {
            cur.pos += 1;
        }
    }
    match role {
        Some(b"system" | b"developer") => content,
        _ => None,
    }
}

fn string_inner(body: &[u8], value: Span) -> Option<Span> {
    let bytes = value.slice(body);
    if bytes.len() >= 2 && bytes[0] == b'"' && bytes[bytes.len() - 1] == b'"' {
        Some(Span {
            start: value.start + 1,
            end: value.end - 1,
        })
    } else {
        None
    }
}

fn parse_bool(raw: &[u8]) -> Option<bool> {
    match raw {
        b"true" => Some(true),
        b"false" => Some(false),
        _ => None,
    }
}

fn parse_u32(raw: &[u8]) -> Option<u32> {
    std::str::from_utf8(raw).ok()?.parse().ok()
}

fn parse_i32(raw: &[u8]) -> Option<i32> {
    std::str::from_utf8(raw).ok()?.parse().ok()
}

pub(crate) struct Cursor<'a> {
    pub(crate) body: &'a [u8],
    pub(crate) pos: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) fn peek(&self) -> Option<u8> {
        self.body.get(self.pos).copied()
    }

    pub(crate) fn next(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.pos += 1;
        Some(byte)
    }

    pub(crate) fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.pos += 1;
        }
    }

    pub(crate) fn parse_string(&mut self) -> Result<&'a [u8], ScanError> {
        if self.next() != Some(b'"') {
            return Err(ScanError::Invalid);
        }
        let start = self.pos;
        loop {
            let rest = &self.body[self.pos..];
            let Some(rel) = memchr(b'"', rest) else {
                return Err(ScanError::Truncated);
            };
            let quote = self.pos + rel;
            let mut escapes = 0;
            let mut i = quote;
            while i > start && self.body[i - 1] == b'\\' {
                escapes += 1;
                i -= 1;
            }
            if escapes % 2 == 0 {
                let key = &self.body[start..quote];
                self.pos = quote + 1;
                return Ok(key);
            }
            self.pos = quote + 1;
        }
    }

    pub(crate) fn skip_value(&mut self) -> Result<(), ScanError> {
        match self.peek() {
            Some(b'"') => {
                self.parse_string()?;
                Ok(())
            }
            Some(b'{') => self.skip_container(b'{', b'}'),
            Some(b'[') => self.skip_container(b'[', b']'),
            Some(b't') => self.skip_literal(b"true"),
            Some(b'f') => self.skip_literal(b"false"),
            Some(b'n') => self.skip_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => self.skip_number(),
            Some(_) => Err(ScanError::Invalid),
            None => Err(ScanError::Truncated),
        }
    }

    fn skip_literal(&mut self, lit: &[u8]) -> Result<(), ScanError> {
        if self.body[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else if self.pos + lit.len() > self.body.len() {
            Err(ScanError::Truncated)
        } else {
            Err(ScanError::Invalid)
        }
    }

    fn skip_number(&mut self) -> Result<(), ScanError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == digits_start {
            return Err(ScanError::Invalid);
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac {
                return Err(ScanError::Invalid);
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp {
                return Err(ScanError::Invalid);
            }
        }
        if self.pos == start {
            Err(ScanError::Invalid)
        } else {
            Ok(())
        }
    }

    fn skip_container(&mut self, open: u8, close: u8) -> Result<(), ScanError> {
        if self.next() != Some(open) {
            return Err(ScanError::Invalid);
        }
        loop {
            self.skip_ws();
            match self.peek() {
                Some(byte) if byte == close => {
                    self.pos += 1;
                    return Ok(());
                }
                Some(b'"') if open == b'{' => {
                    self.parse_string()?;
                    self.skip_ws();
                    if self.next() != Some(b':') {
                        return Err(ScanError::Invalid);
                    }
                    self.skip_ws();
                    self.skip_value()?;
                }
                Some(_) => self.skip_value()?,
                None => return Err(ScanError::Truncated),
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(byte) if byte == close => {}
                Some(_) => return Err(ScanError::Invalid),
                None => return Err(ScanError::Truncated),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_chat_fields_without_dom() {
        let body = br#"{
            "model": "qwen",
            "stream": true,
            "max_tokens": 128,
            "id_slot": 2,
            "messages": [{"role":"user","content":"hi \"there\""}]
        }"#;
        let scan = scan_request(body).unwrap();
        assert_eq!(scan.model.unwrap().slice(body), b"qwen");
        assert_eq!(scan.stream, Some(true));
        assert_eq!(scan.max_tokens, Some(128));
        assert_eq!(scan.id_slot, Some(2));
        assert!(scan.messages.is_some());
        assert_eq!(scan.open_brace, Some(0));
    }

    #[test]
    fn hashes_system_and_messages() {
        let a = scan_request(br#"{"system":"abc","messages":[]}"#).unwrap();
        let b = scan_request(br#"{"system":"abc","messages":[]}"#).unwrap();
        let c = scan_request(br#"{"system":"abd","messages":[]}"#).unwrap();
        assert_eq!(a.prefix_hash, b.prefix_hash);
        assert_ne!(a.prefix_hash, c.prefix_hash);
    }

    #[test]
    fn rejects_non_object() {
        assert_eq!(scan_request(br#"[]"#), Err(ScanError::NotObject));
    }

    #[test]
    fn reads_system_from_top_level_or_messages() {
        let top = br#"{"system":"repo-prefix","messages":[]}"#;
        let scan = scan_request(top).unwrap();
        assert_eq!(system_prompt_bytes(top, &scan), Some(&b"repo-prefix"[..]));
        let nested =
            br#"{"messages":[{"role":"system","content":"repo-prefix"},{"role":"user","content":"hi"}]}"#;
        let scan = scan_request(nested).unwrap();
        assert_eq!(
            system_prompt_bytes(nested, &scan),
            Some(&b"repo-prefix"[..])
        );
    }

    #[test]
    fn decoded_system_prompts_ignore_unicode_escapes() {
        let utf8 = "{\"system\":\"repo – prefix\",\"messages\":[]}".as_bytes();
        let escaped = br#"{"messages":[{"role":"system","content":"repo \u2013 prefix"}]}"#;
        let utf8_scan = scan_request(utf8).unwrap();
        let escaped_scan = scan_request(escaped).unwrap();
        assert_eq!(
            system_prompt_decoded(utf8, &utf8_scan),
            system_prompt_decoded(escaped, &escaped_scan)
        );
        assert_eq!(
            system_prompt_decoded(utf8, &utf8_scan).as_deref(),
            Some("repo – prefix".as_bytes())
        );
    }
}
