//! `loomd` HTTP daemon: config-driven routing, spill, arbiter, Anthropic, memguard.

mod anthropic;
mod memguard;
mod proxy;
mod server;

pub use server::{Daemon, serve};
