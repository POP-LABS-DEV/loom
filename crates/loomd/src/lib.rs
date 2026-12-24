//! `loomd` HTTP daemon: config-driven routing, spill, arbiter, Anthropic, memguard, and local_spec_ffi.

mod anthropic;
mod coalesce;
mod memguard;
mod prewarm;
mod proxy;
mod server;
mod supervisor;

pub use server::{Daemon, serve, serve_from_path};
pub use supervisor::Supervisor;
