//! Zero-allocation request scan, payload splice, SSE framing, and slab pool.

mod scan;
mod slab;
mod splice;
mod sse;

pub use scan::{Scan, ScanError, Span, scan_request};
pub use slab::SlabPool;
pub use splice::{SlotPrefix, SplicePlan, plan_splice};
pub use sse::{SseScanner, find_event_boundary, is_metadata_event};
