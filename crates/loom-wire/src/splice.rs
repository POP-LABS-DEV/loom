use crate::scan::Scan;
use bytes::Bytes;
use itoa::Buffer;

const PREFIX_CAP: usize = 64;

/// Stack-formatted `{"id_slot":N,"cache_prompt":true,` prefix.
#[derive(Clone, Copy, Debug)]
pub struct SlotPrefix {
    buf: [u8; PREFIX_CAP],
    len: usize,
}

impl SlotPrefix {
    pub fn new(slot: i32, cache_prompt: bool, trailing_comma: bool) -> Self {
        let mut buf = [0u8; PREFIX_CAP];
        let mut len = 0;
        len = push(&mut buf, len, b"{\"id_slot\":");
        let mut itoa = Buffer::new();
        len = push(&mut buf, len, itoa.format(slot).as_bytes());
        if cache_prompt {
            len = push(&mut buf, len, b",\"cache_prompt\":true");
        }
        if trailing_comma {
            len = push(&mut buf, len, b",");
        }
        Self { buf, len }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

fn push(buf: &mut [u8; PREFIX_CAP], len: usize, bytes: &[u8]) -> usize {
    buf[len..len + bytes.len()].copy_from_slice(bytes);
    len + bytes.len()
}

#[derive(Clone, Debug)]
pub enum SplicePlan {
    /// Forward the original body unchanged.
    Passthrough,
    /// Two-slice splice: prefix plus `&body[open_brace + 1..]`.
    Inject {
        prefix: SlotPrefix,
        rest_from: usize,
    },
}

/// Plan an `id_slot` splice.
///
/// M1 honors a client-supplied `id_slot`. Injection is used only when the caller
/// asks for a slot and the body does not already contain one.
pub fn plan_splice(body: &[u8], scan: &Scan, inject_slot: Option<i32>) -> SplicePlan {
    let Some(slot) = inject_slot else {
        return SplicePlan::Passthrough;
    };
    if scan.id_slot.is_some() {
        return SplicePlan::Passthrough;
    }
    let Some(open) = scan.open_brace else {
        return SplicePlan::Passthrough;
    };
    if open >= body.len() || body[open] != b'{' {
        return SplicePlan::Passthrough;
    }
    let rest = body[open + 1..]
        .iter()
        .copied()
        .find(|b| !b.is_ascii_whitespace());
    let trailing_comma = !matches!(rest, None | Some(b'}'));
    SplicePlan::Inject {
        prefix: SlotPrefix::new(slot, scan.cache_prompt.is_none(), trailing_comma),
        rest_from: open + 1,
    }
}

impl SplicePlan {
    pub fn materialize(&self, body: &Bytes) -> Bytes {
        match self {
            Self::Passthrough => body.clone(),
            Self::Inject { prefix, rest_from } => {
                let rest = &body[*rest_from..];
                let mut out = Vec::with_capacity(prefix.as_bytes().len() + rest.len());
                out.extend_from_slice(prefix.as_bytes());
                out.extend_from_slice(rest);
                Bytes::from(out)
            }
        }
    }

    pub fn slices<'a>(&'a self, body: &'a [u8]) -> [&'a [u8]; 2] {
        match self {
            Self::Passthrough => [body, &[]],
            Self::Inject { prefix, rest_from } => [prefix.as_bytes(), &body[*rest_from..]],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan_request;

    #[test]
    fn injects_slot_after_open_brace() {
        let body = br#"{"model":"qwen","messages":[]}"#;
        let scan = scan_request(body).unwrap();
        let plan = plan_splice(body, &scan, Some(2));
        let slices = plan.slices(body);
        let mut joined = Vec::new();
        joined.extend_from_slice(slices[0]);
        joined.extend_from_slice(slices[1]);
        assert_eq!(
            joined,
            br#"{"id_slot":2,"cache_prompt":true,"model":"qwen","messages":[]}"#
        );

        let empty = br#"{}"#;
        let empty_scan = scan_request(empty).unwrap();
        let empty_plan = plan_splice(empty, &empty_scan, Some(1));
        let empty_slices = empty_plan.slices(empty);
        let mut empty_joined = Vec::new();
        empty_joined.extend_from_slice(empty_slices[0]);
        empty_joined.extend_from_slice(empty_slices[1]);
        assert_eq!(empty_joined, br#"{"id_slot":1,"cache_prompt":true}"#);
    }

    #[test]
    fn honors_client_slot() {
        let body = br#"{"id_slot":1,"model":"qwen"}"#;
        let scan = scan_request(body).unwrap();
        assert!(matches!(
            plan_splice(body, &scan, Some(2)),
            SplicePlan::Passthrough
        ));
    }
}
