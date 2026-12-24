//! Shared loom types, configuration, and route matching.

mod config;
mod route;

pub use config::{
    AutorouterConfig, CanonicalizeConfig, ClassifyPolicy, CoalesceConfig, Config, ConfigError,
    DeviceClass, GroupConfig, HeaderConfig, KvAccounting, KvConfig, MemoryGuardConfig,
    NpuArbiterConfig, NpuPriority, PrewarmConfig, RadixConfig, RouteConfig, RouteProtocol,
    ServerConfig, SlotClass, SpecEngineKind, SpeculationProfile, SpillConfig, StuckLoopConfig,
    SupervisorConfig, WorkerConfig, WorkerKind, expand_home_str, parse_byte_size,
};
pub use route::{RouteDecision, RouteFacts, match_route};

pub const PREFIX_CHUNK_BYTES: usize = 256;
pub const PRIMARY_TOKEN_THRESHOLD: u32 = 8192;
pub const EPHEMERAL_MAX_TOKENS: u32 = 256;
pub const EPHEMERAL_TOKEN_CEILING: u32 = 2048;

/// Identifier of a configured worker.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct WorkerId(pub String);

/// `llama-server` slot index.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SlotId(pub u32);

/// Tokenizer-free prefix fingerprint: BLAKE3 hashes of 256-byte chunks.
#[derive(Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct PrefixKey {
    pub chunks: Vec<u64>,
}

impl PrefixKey {
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// Length of the shared leading chunk run.
    pub fn lcp(&self, other: &Self) -> usize {
        self.chunks
            .iter()
            .zip(other.chunks.iter())
            .take_while(|(a, b)| a == b)
            .count()
    }
}
