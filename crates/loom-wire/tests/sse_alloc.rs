//! Counting-allocator check: forwarded SSE chunks must not heap-allocate after warmup.

use loom_wire::SseScanner;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAlloc;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::SeqCst);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::SeqCst);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn allocs() -> usize {
    ALLOCS.load(Ordering::SeqCst)
}

#[test]
fn sse_passthrough_is_zero_alloc_after_warmup() {
    let chunks: [&[u8]; 4] = [
        b"data: {\"choices\":[{\"delta\":{\"content\":\"hel",
        b"lo\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\" \"}}]}\n\n",
        b"data: {\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":2}}\n\n",
        b"data: [DONE]\n\n",
    ];

    let mut scanner = SseScanner::with_capacity(4096);
    let mut events = 0usize;
    let mut sink = [0u8; 512];

    let forward = |scanner: &mut SseScanner, events: &mut usize, sink: &mut [u8; 512]| {
        for chunk in chunks {
            scanner.push(chunk, |event| {
                let n = event.len().min(sink.len());
                sink[..n].copy_from_slice(&event[..n]);
                *events += 1;
            });
        }
    };

    forward(&mut scanner, &mut events, &mut sink);
    events = 0;

    let before = allocs();
    forward(&mut scanner, &mut events, &mut sink);
    let after = allocs();

    assert_eq!(events, 4);
    assert_eq!(
        after - before,
        0,
        "SSE passthrough allocated {} times after warmup",
        after - before
    );
}
