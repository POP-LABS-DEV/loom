use bytes::BytesMut;
use memchr::memchr;

/// Find the end of the next SSE event, including the blank-line terminator.
///
/// Accepts `\n\n` and `\r\n\r\n`.
pub fn find_event_boundary(buf: &[u8]) -> Option<usize> {
    let mut search = 0;
    while let Some(rel) = memchr(b'\n', &buf[search..]) {
        let nl = search + rel;
        if nl >= 1 && buf[nl - 1] == b'\n' {
            return Some(nl + 1);
        }
        if nl >= 3 && buf[nl - 1] == b'\r' && buf[nl - 2] == b'\n' && buf[nl - 3] == b'\r' {
            return Some(nl + 1);
        }
        search = nl + 1;
    }
    None
}

/// Incremental SSE framer that reuses a leftover buffer.
pub struct SseScanner {
    leftover: BytesMut,
}

impl SseScanner {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            leftover: BytesMut::with_capacity(cap),
        }
    }

    pub fn leftover(&self) -> &[u8] {
        &self.leftover
    }

    /// Feed one upstream chunk. Complete events are passed to `on_event`.
    ///
    /// After warmup, this does not allocate when leftover capacity is enough
    /// and events complete inside the provided buffers.
    pub fn push(&mut self, chunk: &[u8], mut on_event: impl FnMut(&[u8])) {
        if self.leftover.is_empty() {
            let mut rest = chunk;
            while let Some(end) = find_event_boundary(rest) {
                on_event(&rest[..end]);
                rest = &rest[end..];
            }
            if !rest.is_empty() {
                self.leftover.extend_from_slice(rest);
            }
            return;
        }

        self.leftover.extend_from_slice(chunk);
        let mut consumed = 0;
        while let Some(end) = find_event_boundary(&self.leftover[consumed..]) {
            let event_end = consumed + end;
            on_event(&self.leftover[consumed..event_end]);
            consumed = event_end;
        }
        if consumed > 0 {
            let remain = self.leftover.len() - consumed;
            self.leftover.copy_within(consumed.., 0);
            self.leftover.truncate(remain);
        }
    }
}

/// True when an SSE event looks like a final usage or timings frame.
pub fn is_metadata_event(event: &[u8]) -> bool {
    memchr::memmem::find(event, b"\"usage\"").is_some()
        || memchr::memmem::find(event, b"\"timings\"").is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_lf_and_crlf_boundaries() {
        assert_eq!(find_event_boundary(b"data: a\n\nrest"), Some(9));
        assert_eq!(find_event_boundary(b"data: a\r\n\r\nrest"), Some(11));
        assert_eq!(find_event_boundary(b"data: a\n"), None);
    }

    #[test]
    fn reassembles_split_events() {
        let mut scanner = SseScanner::with_capacity(128);
        let mut events = Vec::new();
        scanner.push(b"data: hel", |event| events.push(event.to_vec()));
        scanner.push(b"lo\n\ndata: world\n\n", |event| {
            events.push(event.to_vec())
        });
        assert_eq!(
            events,
            vec![b"data: hello\n\n".to_vec(), b"data: world\n\n".to_vec()]
        );
        assert!(scanner.leftover().is_empty());
    }
}
