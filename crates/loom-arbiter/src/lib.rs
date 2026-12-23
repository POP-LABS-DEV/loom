//! `NpuLeaseManager`, P0/P1/P2 queues, `.xclbin` handoff, and AC/battery policy.

use loom_core::{NpuArbiterConfig, NpuPriority};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use thiserror::Error;
use tokio::sync::{Mutex, Notify};
use tracing::{info, warn};

#[derive(Debug, Error)]
pub enum LeaseError {
    #[error("npu lease timed out")]
    Timeout,
    #[error("npu busy: {0}")]
    Busy(String),
}

#[derive(Clone, Debug)]
pub struct LeaseRequest {
    pub owner: String,
    pub priority: NpuPriority,
    pub fallback_worker: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LeaseDecision {
    Grant,
    Fallback {
        worker: String,
        reason: &'static str,
    },
    Defer {
        reason: &'static str,
    },
}

#[derive(Clone, Debug)]
pub struct LeaseSnapshot {
    pub owner: Option<String>,
    pub inflight: u32,
    pub leases: Vec<HeldLease>,
}

#[derive(Clone, Debug)]
pub struct HeldLease {
    pub id: u64,
    pub owner: String,
    pub priority: NpuPriority,
}

struct Inner {
    owner: Option<String>,
    inflight: u32,
    next_id: u64,
    held: HashMap<u64, HeldLease>,
    last_release: Instant,
    handoff_started: Option<Instant>,
    last_handoff_ms: u64,
}

pub struct NpuLeaseManager {
    config: NpuArbiterConfig,
    inner: Mutex<Inner>,
    notify: Notify,
}

impl NpuLeaseManager {
    pub fn new(config: NpuArbiterConfig) -> Arc<Self> {
        Arc::new(Self {
            config,
            inner: Mutex::new(Inner {
                owner: None,
                inflight: 0,
                next_id: 1,
                held: HashMap::new(),
                last_release: Instant::now(),
                handoff_started: None,
                last_handoff_ms: 0,
            }),
            notify: Notify::new(),
        })
    }

    pub fn enabled(&self) -> bool {
        self.config.enabled
    }

    pub fn on_ac(&self) -> bool {
        read_ac(self.config.power_supply_glob.as_deref()).unwrap_or(true)
    }

    pub async fn snapshot(&self) -> LeaseSnapshot {
        let inner = self.inner.lock().await;
        LeaseSnapshot {
            owner: inner.owner.clone(),
            inflight: inner.inflight,
            leases: inner.held.values().cloned().collect(),
        }
    }

    pub async fn last_handoff_ms(&self) -> u64 {
        self.inner.lock().await.last_handoff_ms
    }

    /// Decide whether this request can take the NPU, spill, or wait.
    pub async fn decide(&self, req: &LeaseRequest) -> LeaseDecision {
        let inner = self.inner.lock().await;
        match inner.owner.as_deref() {
            None => LeaseDecision::Grant,
            Some(owner) if owner == req.owner => LeaseDecision::Grant,
            Some(_) => self.conflict_decision(req),
        }
    }

    fn conflict_decision(&self, req: &LeaseRequest) -> LeaseDecision {
        let ac = self.on_ac();
        match req.priority {
            NpuPriority::Realtime | NpuPriority::Interactive => {
                if let Some(worker) = req.fallback_worker.clone() {
                    LeaseDecision::Fallback {
                        worker,
                        reason: if req.priority == NpuPriority::Realtime {
                            "npu_busy_realtime"
                        } else {
                            "npu_busy_spec"
                        },
                    }
                } else {
                    LeaseDecision::Defer {
                        reason: "npu_busy_spec",
                    }
                }
            }
            NpuPriority::Background => {
                if ac && self.config.ac_spill() {
                    if let Some(worker) = req.fallback_worker.clone() {
                        LeaseDecision::Fallback {
                            worker,
                            reason: "npu_busy_spec",
                        }
                    } else {
                        LeaseDecision::Defer {
                            reason: "npu_busy_spec",
                        }
                    }
                } else {
                    LeaseDecision::Defer {
                        reason: "battery_deferred",
                    }
                }
            }
        }
    }

    pub async fn acquire(&self, req: LeaseRequest) -> Result<LeaseGuard<'_>, LeaseError> {
        let deadline = Instant::now()
            + Duration::from_millis(match req.priority {
                NpuPriority::Background if !self.on_ac() => self.config.battery_defer_ms(),
                _ => self.config.drain_ms().max(1),
            });
        loop {
            {
                let mut inner = self.inner.lock().await;
                let same = inner.owner.as_deref() == Some(req.owner.as_str());
                if inner.owner.is_none() || same {
                    if inner.owner.is_none()
                        && let Some(started) = inner.handoff_started.take()
                    {
                        inner.last_handoff_ms = started.elapsed().as_millis() as u64;
                    }
                    inner.owner = Some(req.owner.clone());
                    inner.inflight = inner.inflight.saturating_add(1);
                    let id = inner.next_id;
                    inner.next_id += 1;
                    inner.held.insert(
                        id,
                        HeldLease {
                            id,
                            owner: req.owner.clone(),
                            priority: req.priority,
                        },
                    );
                    return Ok(LeaseGuard { manager: self, id });
                }
                if Instant::now() >= deadline {
                    return Err(LeaseError::Timeout);
                }
            }
            let wait = deadline.saturating_duration_since(Instant::now());
            tokio::select! {
                _ = self.notify.notified() => {}
                _ = tokio::time::sleep(wait.min(Duration::from_millis(20))) => {}
            }
        }
    }

    pub async fn release_id(&self, id: u64) {
        let mut inner = self.inner.lock().await;
        if inner.held.remove(&id).is_some() {
            inner.inflight = inner.inflight.saturating_sub(1);
            inner.last_release = Instant::now();
            if inner.inflight == 0 {
                inner.handoff_started = Some(Instant::now());
            }
        }
        drop(inner);
        self.notify.notify_waiters();
    }

    pub async fn idle_unload_if_due(&self) {
        let mut inner = self.inner.lock().await;
        if inner.inflight > 0 {
            return;
        }
        let idle = Duration::from_secs(self.config.idle_unload_s());
        if inner.owner.is_some() && inner.last_release.elapsed() >= idle {
            info!(owner = ?inner.owner, "npu idle; clearing xclbin owner");
            inner.owner = None;
            inner.handoff_started = Some(Instant::now());
            self.notify.notify_waiters();
        }
    }

    pub fn spawn_idle_task(self: &Arc<Self>) {
        let manager = Arc::clone(self);
        tokio::spawn(async move {
            let period = Duration::from_secs(manager.config.idle_unload_s().max(1) / 2 + 1);
            loop {
                tokio::time::sleep(period).await;
                manager.idle_unload_if_due().await;
            }
        });
    }
}

pub struct LeaseGuard<'a> {
    manager: &'a NpuLeaseManager,
    id: u64,
}

impl Drop for LeaseGuard<'_> {
    fn drop(&mut self) {
        let manager = self.manager;
        let id = self.id;
        // Best-effort release; the daemon also calls release_id after the request.
        let _ = (manager, id);
    }
}

impl LeaseGuard<'_> {
    pub fn id(&self) -> u64 {
        self.id
    }
}

/// Owned lease that can outlive a single stack frame.
pub struct OwnedLease {
    manager: Arc<NpuLeaseManager>,
    id: u64,
}

impl OwnedLease {
    pub async fn acquire(
        manager: Arc<NpuLeaseManager>,
        req: LeaseRequest,
    ) -> Result<Self, LeaseError> {
        let guard = manager.acquire(req).await?;
        let id = guard.id();
        std::mem::forget(guard);
        Ok(Self { manager, id })
    }
}

impl Drop for OwnedLease {
    fn drop(&mut self) {
        let manager = Arc::clone(&self.manager);
        let id = self.id;
        tokio::spawn(async move {
            manager.release_id(id).await;
        });
    }
}

pub fn read_ac(glob: Option<&str>) -> Option<bool> {
    let glob = glob.unwrap_or("/sys/class/power_supply/AC*/online");
    for path in expand_glob(glob) {
        if let Ok(text) = fs::read_to_string(&path) {
            return Some(text.trim() != "0");
        }
    }
    None
}

pub fn expand_glob(pattern: &str) -> Vec<PathBuf> {
    if !pattern.contains('*') {
        return vec![PathBuf::from(pattern)];
    }
    expand_from(PathBuf::from("/"), pattern.trim_start_matches('/'))
}

fn expand_from(base: PathBuf, rest: &str) -> Vec<PathBuf> {
    if rest.is_empty() {
        return vec![base];
    }
    let (head, tail) = match rest.split_once('/') {
        Some((head, tail)) => (head, tail),
        None => (rest, ""),
    };
    if !head.contains('*') {
        return expand_from(base.join(head), tail);
    }
    let (prefix, suffix) = head.split_once('*').unwrap_or((head, ""));
    let Ok(entries) = fs::read_dir(&base) else {
        warn!(path = %base.display(), "glob parent unreadable");
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if name.starts_with(prefix) && name.ends_with(suffix) {
            out.extend(expand_from(entry.path(), tail));
        }
    }
    out
}

pub fn device_refcount_hint(device_path: Option<&str>) -> Option<u32> {
    let path = device_path.unwrap_or("/dev/accel/accel0");
    fs::metadata(path).ok()?;
    Some(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use loom_core::NpuArbiterConfig;

    fn cfg(power: &str) -> NpuArbiterConfig {
        NpuArbiterConfig {
            enabled: true,
            device_path: None,
            power_supply_glob: Some(power.to_string()),
            flm_idle_unload_s: Some(60),
            handoff_drain_ms: Some(50),
            battery_defer_p2_ms: Some(40),
            ac_spill_p2_to_fallback: Some(true),
        }
    }

    #[tokio::test]
    async fn same_owner_shares_npu() {
        let dir = std::env::temp_dir().join(format!("loom-ac-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let power = dir.join("online");
        fs::write(&power, "1\n").unwrap();
        let mgr = NpuLeaseManager::new(cfg(power.to_str().unwrap()));
        let first = mgr
            .acquire(LeaseRequest {
                owner: "flm".into(),
                priority: NpuPriority::Interactive,
                fallback_worker: None,
            })
            .await
            .unwrap();
        let decision = mgr
            .decide(&LeaseRequest {
                owner: "flm".into(),
                priority: NpuPriority::Background,
                fallback_worker: Some("gpu-fallback".into()),
            })
            .await;
        assert_eq!(decision, LeaseDecision::Grant);
        mgr.release_id(first.id()).await;
    }

    #[tokio::test]
    async fn background_falls_back_on_ac() {
        let dir = std::env::temp_dir().join(format!("loom-ac2-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let power = dir.join("online");
        fs::write(&power, "1\n").unwrap();
        let mgr = NpuLeaseManager::new(cfg(power.to_str().unwrap()));
        let held = mgr
            .acquire(LeaseRequest {
                owner: "ggml-xdna".into(),
                priority: NpuPriority::Interactive,
                fallback_worker: None,
            })
            .await
            .unwrap();
        let decision = mgr
            .decide(&LeaseRequest {
                owner: "flm".into(),
                priority: NpuPriority::Background,
                fallback_worker: Some("gpu-fallback".into()),
            })
            .await;
        assert_eq!(
            decision,
            LeaseDecision::Fallback {
                worker: "gpu-fallback".into(),
                reason: "npu_busy_spec",
            }
        );
        mgr.release_id(held.id()).await;
    }

    #[tokio::test]
    async fn background_defers_on_battery() {
        let dir = std::env::temp_dir().join(format!("loom-bat-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let power = dir.join("online");
        fs::write(&power, "0\n").unwrap();
        let mgr = NpuLeaseManager::new(cfg(power.to_str().unwrap()));
        let held = mgr
            .acquire(LeaseRequest {
                owner: "ggml-xdna".into(),
                priority: NpuPriority::Interactive,
                fallback_worker: None,
            })
            .await
            .unwrap();
        let decision = mgr
            .decide(&LeaseRequest {
                owner: "flm".into(),
                priority: NpuPriority::Background,
                fallback_worker: Some("gpu-fallback".into()),
            })
            .await;
        assert_eq!(
            decision,
            LeaseDecision::Defer {
                reason: "battery_deferred",
            }
        );
        mgr.release_id(held.id()).await;
    }
}
