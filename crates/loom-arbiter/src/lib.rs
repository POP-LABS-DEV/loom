//! `NpuLeaseManager`, P0/P1/P2 queues, `.xclbin` handoff, and AC/battery policy.

use loom_core::{NpuArbiterConfig, NpuPriority};
use std::collections::HashMap;
use std::fs;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};
use thiserror::Error;
use tokio::sync::{Mutex, Notify};
use tracing::{info, warn};

pub type ReleaseFuture = Pin<Box<dyn Future<Output = Result<(), String>> + Send>>;
pub type ReleaseHook = Arc<dyn Fn(String) -> ReleaseFuture + Send + Sync>;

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
    release: std::sync::Mutex<Option<ReleaseHook>>,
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
            release: std::sync::Mutex::new(None),
        })
    }

    pub fn set_release_hook(&self, hook: ReleaseHook) {
        *self.release.lock().expect("release hook") = Some(hook);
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
            Some(_) => self.conflict_decision(req, &inner),
        }
    }

    fn conflict_decision(&self, req: &LeaseRequest, inner: &Inner) -> LeaseDecision {
        // A leftover owner with no in-flight lease is idle. P1 and P2 can take
        // the NPU without waiting for flm_idle_unload_s; acquire() performs the
        // owner handoff.
        if inner.inflight == 0 {
            return LeaseDecision::Grant;
        }
        let ac = self.on_ac();
        match req.priority {
            NpuPriority::Realtime | NpuPriority::Interactive => {
                let holder_interactive = inner
                    .held
                    .values()
                    .any(|lease| lease.priority != NpuPriority::Background);
                if holder_interactive {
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
                } else {
                    LeaseDecision::Grant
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
            let handoff_owner = {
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
                if inner.inflight == 0 {
                    inner.handoff_started = Some(Instant::now());
                    inner.owner.clone()
                } else if Instant::now() >= deadline {
                    return Err(LeaseError::Timeout);
                } else {
                    None
                }
            };
            if let Some(outgoing) = handoff_owner {
                self.release_owner(&outgoing).await?;
                if self.device_busy() {
                    if Instant::now() >= deadline {
                        return Err(LeaseError::Busy(format!(
                            "{} still holds {}",
                            outgoing,
                            self.config
                                .device_path
                                .as_deref()
                                .unwrap_or("/dev/accel/accel0")
                        )));
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    continue;
                }
                let mut inner = self.inner.lock().await;
                if inner.inflight == 0 && inner.owner.as_deref() == Some(outgoing.as_str()) {
                    inner.owner = None;
                }
                drop(inner);
                self.notify.notify_waiters();
                continue;
            }
            let wait = deadline.saturating_duration_since(Instant::now());
            tokio::select! {
                _ = self.notify.notified() => {}
                _ = tokio::time::sleep(wait.min(Duration::from_millis(20))) => {}
            }
        }
    }

    async fn release_owner(&self, owner: &str) -> Result<(), LeaseError> {
        let hook = self.release.lock().expect("release hook").clone();
        if let Some(hook) = hook {
            hook(owner.to_string()).await.map_err(LeaseError::Busy)?;
        }
        Ok(())
    }

    fn device_busy(&self) -> bool {
        device_refcount_hint(self.config.device_path.as_deref()).is_some_and(|count| count > 0)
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
        let inner = self.inner.lock().await;
        if inner.inflight > 0 {
            return;
        }
        let idle = Duration::from_secs(self.config.idle_unload_s());
        if inner.owner.is_some() && inner.last_release.elapsed() >= idle {
            let outgoing = inner.owner.clone();
            drop(inner);
            if let Some(owner) = outgoing.as_deref() {
                info!(owner, "npu idle; releasing xclbin owner");
                if let Err(err) = self.release_owner(owner).await {
                    warn!(%err, owner, "npu idle release failed");
                    return;
                }
                if self.device_busy() {
                    warn!(owner, "npu idle release left the device busy");
                    return;
                }
            }
            let mut inner = self.inner.lock().await;
            if inner.inflight == 0 && inner.owner == outgoing {
                inner.owner = None;
                inner.handoff_started = Some(Instant::now());
                self.notify.notify_waiters();
            }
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
    Some(count_device_openers(path))
}

fn opener_holds_loom_context(pid: &str, self_pid: &str) -> bool {
    // GPU llama-server children open /dev/accel/accel0 through ROCm/HSA
    // without holding an XDNA xclbin. Count flm, plus loomd descendants
    // that actually map an xdna runtime.
    process_is_flm(pid) || (is_descendant_of(pid, self_pid) && process_maps_xdna(pid))
}

fn process_maps_xdna(pid: &str) -> bool {
    let Ok(maps) = fs::read_to_string(format!("/proc/{pid}/maps")) else {
        return false;
    };
    maps.lines().any(|line| {
        line.contains("libggml-xdna")
            || line.contains("libxdna-parakeet")
            || line.contains("libxdna.so")
    })
}

fn process_is_flm(pid: &str) -> bool {
    if let Ok(comm) = fs::read_to_string(format!("/proc/{pid}/comm"))
        && comm.trim() == "flm"
    {
        return true;
    }
    let Ok(cmd) = fs::read(format!("/proc/{pid}/cmdline")) else {
        return false;
    };
    let argv0 = cmd.split(|byte| *byte == 0).next().unwrap_or(&[]);
    let Ok(argv0) = std::str::from_utf8(argv0) else {
        return false;
    };
    argv0 == "flm" || argv0.ends_with("/flm")
}

fn is_descendant_of(pid: &str, ancestor: &str) -> bool {
    let mut current = pid.to_string();
    for _ in 0..32 {
        let Some(ppid) = read_ppid(&current) else {
            return false;
        };
        if ppid == ancestor {
            return true;
        }
        if ppid == "0" || ppid == "1" || ppid == current {
            return false;
        }
        current = ppid;
    }
    false
}

fn read_ppid(pid: &str) -> Option<String> {
    let status = fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("PPid:") {
            return Some(rest.trim().to_string());
        }
    }
    None
}

fn count_device_openers(device_path: &str) -> u32 {
    let Ok(proc) = fs::read_dir("/proc") else {
        return 0;
    };
    let self_pid = std::process::id().to_string();
    let mut count = 0u32;
    for entry in proc.flatten() {
        let name = entry.file_name();
        let Some(pid) = name.to_str() else {
            continue;
        };
        if !pid.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        // ggml-xdna keeps /dev/accel/accel0 open in loomd after the draft
        // model is unloaded. Those leftover fds are not an exclusive xclbin
        // owner; another process such as flm can still load.
        if pid == self_pid {
            continue;
        }
        // Unmanaged openers such as voxtype, and GPU llama-server children
        // that only probe accel0 through ROCm, do not hold a loom xclbin
        // context. Only flm and loomd descendants that map an xdna runtime
        // should block idle release or owner handoff.
        if !opener_holds_loom_context(pid, &self_pid) {
            continue;
        }
        let fd_dir = entry.path().join("fd");
        let Ok(fds) = fs::read_dir(fd_dir) else {
            continue;
        };
        for fd in fds.flatten() {
            if let Ok(target) = fs::read_link(fd.path())
                && target == std::path::Path::new(device_path)
            {
                count = count.saturating_add(1);
            }
        }
    }
    count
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

    #[tokio::test]
    async fn handoff_releases_idle_owner() {
        let dir = std::env::temp_dir().join(format!("loom-handoff-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let power = dir.join("online");
        fs::write(&power, "1\n").unwrap();
        let mut config = cfg(power.to_str().unwrap());
        config.device_path = Some(dir.join("missing-accel").to_string_lossy().into_owned());
        let mgr = NpuLeaseManager::new(config);
        let released = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = std::sync::Arc::clone(&released);
        mgr.set_release_hook(Arc::new(move |owner| {
            let seen = std::sync::Arc::clone(&seen);
            Box::pin(async move {
                seen.lock().unwrap().push(owner);
                Ok(())
            })
        }));
        let first = mgr
            .acquire(LeaseRequest {
                owner: "flm".into(),
                priority: NpuPriority::Background,
                fallback_worker: None,
            })
            .await
            .unwrap();
        mgr.release_id(first.id()).await;
        let second = mgr
            .acquire(LeaseRequest {
                owner: "ggml-xdna".into(),
                priority: NpuPriority::Interactive,
                fallback_worker: None,
            })
            .await
            .unwrap();
        assert_eq!(released.lock().unwrap().as_slice(), ["flm"]);
        assert_eq!(mgr.snapshot().await.owner.as_deref(), Some("ggml-xdna"));
        mgr.release_id(second.id()).await;
    }

    #[tokio::test]
    async fn interactive_handoff_grants_when_holder_is_background() {
        let dir = std::env::temp_dir().join(format!("loom-p1-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let power = dir.join("online");
        fs::write(&power, "1\n").unwrap();
        let mgr = NpuLeaseManager::new(cfg(power.to_str().unwrap()));
        let held = mgr
            .acquire(LeaseRequest {
                owner: "flm".into(),
                priority: NpuPriority::Background,
                fallback_worker: None,
            })
            .await
            .unwrap();
        let decision = mgr
            .decide(&LeaseRequest {
                owner: "ggml-xdna".into(),
                priority: NpuPriority::Interactive,
                fallback_worker: Some("gpu-primary".into()),
            })
            .await;
        assert_eq!(decision, LeaseDecision::Grant);
        mgr.release_id(held.id()).await;
    }

    #[tokio::test]
    async fn background_grants_when_foreign_owner_is_idle() {
        let dir = std::env::temp_dir().join(format!("loom-idle-p2-{}", std::process::id()));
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
        mgr.release_id(held.id()).await;
        let decision = mgr
            .decide(&LeaseRequest {
                owner: "flm".into(),
                priority: NpuPriority::Background,
                fallback_worker: Some("gpu-fallback".into()),
            })
            .await;
        assert_eq!(decision, LeaseDecision::Grant);
        let snap = mgr.snapshot().await;
        assert_eq!(snap.owner.as_deref(), Some("ggml-xdna"));
        assert_eq!(snap.inflight, 0);
    }

    #[tokio::test]
    async fn idle_unload_clears_owner_despite_gpu_descendant_opener() {
        let dir = std::env::temp_dir().join(format!("loom-idle-gpu-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let power = dir.join("online");
        fs::write(&power, "1\n").unwrap();
        let device = dir.join("accel");
        fs::write(&device, "").unwrap();
        let opener = GpuDescendantOpener::spawn(&device);
        let mut config = cfg(power.to_str().unwrap());
        config.device_path = Some(device.to_string_lossy().into_owned());
        config.flm_idle_unload_s = Some(0);
        let mgr = NpuLeaseManager::new(config);
        let held = mgr
            .acquire(LeaseRequest {
                owner: "ggml-xdna".into(),
                priority: NpuPriority::Interactive,
                fallback_worker: None,
            })
            .await
            .unwrap();
        mgr.release_id(held.id()).await;
        mgr.idle_unload_if_due().await;
        assert_eq!(mgr.snapshot().await.owner, None);
        drop(opener);
    }

    #[tokio::test]
    async fn idle_unload_clears_owner_despite_unmanaged_opener() {
        let dir = std::env::temp_dir().join(format!("loom-idle-fd-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let power = dir.join("online");
        fs::write(&power, "1\n").unwrap();
        let device = dir.join("accel");
        fs::write(&device, "").unwrap();
        let opener = UnmanagedOpener::spawn(&device);
        let mut config = cfg(power.to_str().unwrap());
        config.device_path = Some(device.to_string_lossy().into_owned());
        config.flm_idle_unload_s = Some(0);
        let mgr = NpuLeaseManager::new(config);
        let held = mgr
            .acquire(LeaseRequest {
                owner: "ggml-xdna".into(),
                priority: NpuPriority::Interactive,
                fallback_worker: None,
            })
            .await
            .unwrap();
        mgr.release_id(held.id()).await;
        mgr.idle_unload_if_due().await;
        assert_eq!(mgr.snapshot().await.owner, None);
        drop(opener);
    }

    #[tokio::test]
    async fn handoff_succeeds_despite_gpu_descendant_opener() {
        let dir = std::env::temp_dir().join(format!("loom-handoff-gpu-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let power = dir.join("online");
        fs::write(&power, "1\n").unwrap();
        let device = dir.join("accel");
        fs::write(&device, "").unwrap();
        let opener = GpuDescendantOpener::spawn(&device);
        let mut config = cfg(power.to_str().unwrap());
        config.device_path = Some(device.to_string_lossy().into_owned());
        let mgr = NpuLeaseManager::new(config);
        let first = mgr
            .acquire(LeaseRequest {
                owner: "ggml-xdna".into(),
                priority: NpuPriority::Interactive,
                fallback_worker: None,
            })
            .await
            .unwrap();
        mgr.release_id(first.id()).await;
        let second = mgr
            .acquire(LeaseRequest {
                owner: "flm".into(),
                priority: NpuPriority::Background,
                fallback_worker: None,
            })
            .await
            .unwrap();
        assert_eq!(mgr.snapshot().await.owner.as_deref(), Some("flm"));
        mgr.release_id(second.id()).await;
        drop(opener);
    }

    #[tokio::test]
    async fn handoff_succeeds_despite_unmanaged_opener() {
        let dir = std::env::temp_dir().join(format!("loom-handoff-fd-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let power = dir.join("online");
        fs::write(&power, "1\n").unwrap();
        let device = dir.join("accel");
        fs::write(&device, "").unwrap();
        let opener = UnmanagedOpener::spawn(&device);
        let mut config = cfg(power.to_str().unwrap());
        config.device_path = Some(device.to_string_lossy().into_owned());
        let mgr = NpuLeaseManager::new(config);
        let first = mgr
            .acquire(LeaseRequest {
                owner: "ggml-xdna".into(),
                priority: NpuPriority::Interactive,
                fallback_worker: None,
            })
            .await
            .unwrap();
        mgr.release_id(first.id()).await;
        let second = mgr
            .acquire(LeaseRequest {
                owner: "flm".into(),
                priority: NpuPriority::Background,
                fallback_worker: None,
            })
            .await
            .unwrap();
        assert_eq!(mgr.snapshot().await.owner.as_deref(), Some("flm"));
        mgr.release_id(second.id()).await;
        drop(opener);
    }

    struct GpuDescendantOpener {
        child: std::process::Child,
    }

    impl GpuDescendantOpener {
        fn spawn(path: &std::path::Path) -> Self {
            let child = std::process::Command::new("python3")
                .arg("-c")
                .arg(
                    r#"
import os, sys, time
fd = os.open(sys.argv[1], os.O_RDONLY)
time.sleep(60)
os.close(fd)
"#,
                )
                .arg(path)
                .spawn()
                .expect("spawn gpu descendant opener");
            std::thread::sleep(Duration::from_millis(50));
            Self { child }
        }
    }

    impl Drop for GpuDescendantOpener {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    struct UnmanagedOpener {
        pid: u32,
    }

    impl UnmanagedOpener {
        fn spawn(path: &std::path::Path) -> Self {
            let pidfile = path.with_extension("pid");
            let _ = fs::remove_file(&pidfile);
            let status = std::process::Command::new("python3")
                .arg("-c")
                .arg(
                    r#"
import os, sys, time
path, pidfile = sys.argv[1], sys.argv[2]
if os.fork() > 0:
    os._exit(0)
os.setsid()
if os.fork() > 0:
    os._exit(0)
fd = os.open(path, os.O_RDONLY)
open(pidfile, "w").write(str(os.getpid()))
time.sleep(60)
os.close(fd)
"#,
                )
                .arg(path)
                .arg(&pidfile)
                .status()
                .expect("spawn unmanaged opener");
            assert!(status.success(), "unmanaged opener launcher failed");
            let started = std::time::Instant::now();
            let pid = loop {
                if let Ok(text) = fs::read_to_string(&pidfile)
                    && let Ok(pid) = text.trim().parse::<u32>()
                {
                    break pid;
                }
                if started.elapsed() > Duration::from_secs(2) {
                    panic!("unmanaged opener did not publish pid");
                }
                std::thread::sleep(Duration::from_millis(20));
            };
            Self { pid }
        }

        fn stop(&mut self) {
            if self.pid == 0 {
                return;
            }
            let _ = std::process::Command::new("kill")
                .args(["-TERM", &self.pid.to_string()])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
            self.pid = 0;
        }
    }

    impl Drop for UnmanagedOpener {
        fn drop(&mut self) {
            self.stop();
        }
    }
}
