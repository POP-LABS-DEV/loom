//! Compressed BLAKE3 prefix radix tree and protected-slot LRU.

mod fingerprint;
mod sched;
mod stuck;
mod tree;

pub use fingerprint::{estimate_tokens, fingerprint, fingerprint_with_tools};
pub use sched::{
    AssignRequest, SlotPlan, SlotScheduler, SpillSettings, SpilledSession, checkpoint_filename,
    classify,
};
pub use stuck::{StuckLoopDetector, hash_turn};
pub use tree::{RadixTree, SlotState};
