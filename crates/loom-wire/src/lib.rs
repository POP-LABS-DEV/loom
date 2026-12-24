//! Zero-allocation request scan, payload splice, SSE framing, and slab pool.

mod canonicalize;
mod scan;
mod slab;
mod splice;
mod sse;

pub use canonicalize::{CanonicalizeOpts, canonicalize};
pub use scan::{
    Scan, ScanError, Span, decode_json_string, scan_request, system_prompt_bytes,
    system_prompt_decoded,
};
pub use slab::SlabPool;
pub use splice::{SlotPrefix, SplicePlan, plan_splice};
pub use sse::{SseScanner, find_event_boundary, is_metadata_event};
