//! Adaptive-K speculative decoding, suffix-automaton prompt lookup, and the
//! in-process draft/verify worker.

mod adaptive;
mod chat;
mod engine;
mod error;
mod llama;
mod ngram;
mod suffix;
mod verify;
mod worker;

pub use adaptive::AdaptiveK;
pub use chat::{ChatRequest, parse_chat_request};
pub use engine::{MockEngine, SpecEngine};
pub use error::SpecError;
pub use ngram::NgramCache;
pub use suffix::SuffixAutomaton;
pub use verify::{VerifyOutcome, greedy_verify};
pub use worker::{GenerateEvent, GenerateResult, SpecWorker};
