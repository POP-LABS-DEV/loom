//! Layer 3 memory shedding inside loomd.

use crate::supervisor::Supervisor;
use loom_backend::{HttpClient, post_path};
use loom_core::{Config, MemoryGuardConfig, WorkerKind};
use loom_metrics::Metrics;
use loom_radix::SlotScheduler;
use loom_spec::SpecWorker;
use loom_wire::SlabPool;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::Interest;
use tokio::io::unix::AsyncFd;
use tracing::{info, warn};

pub struct MemGuard {
    config: MemoryGuardConfig,
    spill_dir: Option<PathBuf>,
    stage: AtomicU8,
    forced_avail_gib: AtomicU64,
    reject_loads: AtomicBool,
    slabs: Arc<SlabPool>,
    metrics: Arc<Metrics>,
    client: HttpClient,
    daemon_config: Config,
    schedulers: Arc<Mutex<std::collections::HashMap<String, SlotScheduler>>>,
    spec_workers: Arc<std::collections::HashMap<String, Arc<SpecWorker>>>,
    supervisor: Arc<Supervisor>,
}

impl MemGuard {
    pub fn new(
        daemon_config: Config,
        slabs: Arc<SlabPool>,
        metrics: Arc<Metrics>,
        client: HttpClient,
        schedulers: Arc<Mutex<std::collections::HashMap<String, SlotScheduler>>>,
        spec_workers: Arc<std::collections::HashMap<String, Arc<SpecWorker>>>,
        supervisor: Arc<Supervisor>,
    ) -> Option<Arc<Self>> {
        let config = daemon_config.memory_guard.clone()?;
        if !config.enabled {
            return None;
        }
        Some(Arc::new(Self {
            spill_dir: daemon_config
                .spill
                .as_ref()
                .map(|spill| PathBuf::from(&spill.dir)),
            config,
            stage: AtomicU8::new(0),
            forced_avail_gib: AtomicU64::new(0),
            reject_loads: AtomicBool::new(false),
            slabs,
            metrics,
            client,
            daemon_config,
            schedulers,
            spec_workers,
            supervisor,
        }))
    }

    pub fn stage(&self) -> u8 {
        self.stage.load(Ordering::Relaxed)
    }

    pub fn reject_loads(&self) -> bool {
        self.reject_loads.load(Ordering::Relaxed)
    }

    pub fn spawn(self: &Arc<Self>) {
        let guard = Arc::clone(self);
        tokio::spawn(async move {
            let trigger = arm_psi_trigger(&guard.config.psi_trigger).and_then(|file| {
                // SAFETY: the PSI fd stays owned by this AsyncFd for the life of the watcher.
                unsafe {
                    AsyncFd::register_with_interest(file, Interest::PRIORITY | Interest::READABLE)
                        .ok()
                }
            });
            loop {
                let fired = if let Some(fd) = trigger.as_ref() {
                    wait_psi(fd, Duration::from_millis(500)).await
                } else {
                    tokio::time::sleep(Duration::from_millis(500)).await;
                    false
                };
                guard.sample_and_shed(fired).await;
            }
        });
    }

    pub async fn notify_budget(&self, body: &[u8]) {
        if let Some(avail) = parse_budget_gib(body) {
            self.forced_avail_gib.store(avail, Ordering::Relaxed);
        }
        self.sample_and_shed(false).await;
    }

    async fn sample_and_shed(&self, trigger_fired: bool) {
        let sampled = mem_available_gib().unwrap_or(64);
        let forced = self.forced_avail_gib.load(Ordering::Relaxed);
        let mut avail = if forced == 0 {
            sampled
        } else {
            sampled.min(forced)
        };
        if forced == 0
            && let (Some(total), Some(gtt)) = (mem_total_gib(), gtt_used_gib())
        {
            avail = avail.min(total.saturating_sub(gtt));
        }
        let psi = psi_avg10("some").unwrap_or(0.0);
        let psi_full = psi_avg10("full").unwrap_or(0.0);
        let slice_headroom = if forced == 0 {
            slice_headroom_gib()
        } else {
            None
        };
        let trigger_pct = parse_psi_trigger(&self.config.psi_trigger)
            .map(|trigger| trigger.percent())
            .unwrap_or(15.0);
        let stage = choose_stage(
            avail,
            psi,
            psi_full,
            slice_headroom,
            trigger_fired,
            trigger_pct,
            &self.config,
        );
        let prev = self.stage.swap(stage, Ordering::Relaxed);
        self.metrics.set_memory_stage(stage);
        self.reject_loads.store(stage >= 2, Ordering::Relaxed);
        if stage == prev && stage == 0 {
            return;
        }
        if stage >= 1 {
            self.stage1(stage != prev);
        }
        if stage >= 2 {
            self.stage2().await;
        }
        if stage >= 3 {
            self.stage3().await;
        }
    }

    fn stage1(&self, announce: bool) {
        self.slabs.shrink_to_base();
        let Some(dir) = self.spill_dir.as_ref() else {
            return;
        };
        if self.config.nvme_spill_enabled
            && let Some(fallback) = self.config.nvme_spill_fallback_dir.as_ref()
        {
            let _ = fs::create_dir_all(fallback);
            let mut moved = Vec::new();
            if let Ok(entries) = fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let dest = Path::new(fallback).join(entry.file_name());
                    if fs::rename(entry.path(), dest).is_ok()
                        && let Some(name) = entry.file_name().to_str()
                    {
                        moved.push(name.to_string());
                    }
                }
            }
            forget_spilled_files(&self.schedulers, &moved);
            if announce {
                info!("memguard stage 1: demoted spill files to nvme");
            }
            return;
        }
        let removed = evict_lru(dir, 0);
        forget_spilled_files(&self.schedulers, &removed);
        if announce {
            info!("memguard stage 1: evicted tmpfs spill files");
        }
    }

    async fn stage2(&self) {
        self.supervisor.unload_all().await;
        for worker in &self.daemon_config.worker {
            if worker.kind == WorkerKind::LocalSpecFfi {
                if let Some(spec) = self.spec_workers.get(&worker.id) {
                    spec.unload();
                }
                continue;
            }
            if worker.supervised() {
                continue;
            }
            let Some(path) = worker.unload_path.as_deref() else {
                continue;
            };
            if worker
                .models
                .as_ref()
                .is_some_and(|models| models.iter().any(|model| model.contains("600m")))
            {
                continue;
            }
            match post_path(&self.client, worker, path, bytes::Bytes::from_static(b"{}")).await {
                Ok((status, _)) => info!(worker = %worker.id, %status, "memguard unload"),
                Err(err) => warn!(worker = %worker.id, %err, "memguard unload failed"),
            }
        }
    }

    async fn stage3(&self) {
        if let Some(spill) = self.daemon_config.spill.as_ref() {
            let workers: Vec<_> = self
                .daemon_config
                .worker
                .iter()
                .filter(|worker| worker.pins_slots())
                .cloned()
                .collect();
            for worker in workers {
                let slots = {
                    let map = self.schedulers.lock().expect("schedulers");
                    map.get(&worker.id)
                        .map(|sched| sched.primary_occupied())
                        .unwrap_or_default()
                };
                for slot in slots {
                    let filename = format!("stage3-{}-{}.bin", worker.id, slot.0);
                    let _ = loom_backend::save_slot(&self.client, &worker, slot.0, &filename).await;
                }
            }
            let _ = spill;
        }
        if self.config.notify_on_stage3 {
            warn!("loomd yielded GPU model pressure to protect desktop RAM");
        }
        self.stage2().await;
    }
}

pub fn evict_lru(dir: &Path, keep_bytes: u64) -> Vec<String> {
    let mut files = Vec::new();
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("bin") {
                continue;
            }
            let meta = match entry.metadata() {
                Ok(meta) => meta,
                Err(_) => continue,
            };
            total += meta.len();
            let mtime = meta
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            files.push((mtime, meta.len(), path));
        }
    }
    files.sort_by_key(|(mtime, _, _)| *mtime);
    let mut removed = Vec::new();
    for (_, len, path) in files {
        if total <= keep_bytes {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(len);
            if let Some(name) = path.file_name().and_then(|name| name.to_str()) {
                removed.push(name.to_string());
            }
        }
    }
    removed
}

pub fn forget_spilled_files(
    schedulers: &Mutex<std::collections::HashMap<String, SlotScheduler>>,
    names: &[String],
) {
    if names.is_empty() {
        return;
    }
    let mut map = schedulers.lock().expect("schedulers");
    for sched in map.values_mut() {
        for name in names {
            sched.drop_spilled_file(name);
        }
    }
}

pub fn spill_listing(dir: &Path) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("bin") {
                continue;
            }
            let len = entry.metadata().map(|meta| meta.len()).unwrap_or(0);
            if let Some(name) = path.file_name().and_then(|name| name.to_str()) {
                out.push((name.to_string(), len));
            }
        }
    }
    out.sort();
    out
}

fn parse_budget_gib(body: &[u8]) -> Option<u64> {
    if body.is_empty() {
        return None;
    }
    let value: serde_json::Value = serde_json::from_slice(body).ok()?;
    if let Some(gib) = value
        .get("available_gib")
        .or_else(|| value.get("mem_available_gib"))
        .and_then(serde_json::Value::as_u64)
    {
        return Some(gib);
    }
    let bytes = value
        .get("budget_bytes")
        .or_else(|| value.get("available_bytes"))
        .and_then(serde_json::Value::as_u64)?;
    Some(bytes / (1024 * 1024 * 1024))
}

fn mem_available_gib() -> Option<u64> {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024 / 1024);
        }
    }
    None
}

fn psi_avg10(kind: &str) -> Option<f64> {
    let text = fs::read_to_string("/proc/pressure/memory").ok()?;
    let prefix = format!("{kind} ");
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(&prefix) {
            for part in rest.split_whitespace() {
                if let Some(value) = part.strip_prefix("avg10=") {
                    return value.parse().ok();
                }
            }
        }
    }
    None
}

#[derive(Clone, Copy, Debug)]
struct PsiTrigger {
    stall_us: u64,
    window_us: u64,
}

impl PsiTrigger {
    fn percent(self) -> f64 {
        (self.stall_us as f64) * 100.0 / (self.window_us as f64)
    }
}

fn parse_psi_trigger(text: &str) -> Option<PsiTrigger> {
    let mut parts = text.split_whitespace();
    let kind = parts.next()?;
    if kind != "some" && kind != "full" {
        return None;
    }
    let stall_us = parts.next()?.parse().ok()?;
    let window_us: u64 = parts.next()?.parse().ok()?;
    if window_us == 0 {
        return None;
    }
    Some(PsiTrigger {
        stall_us,
        window_us,
    })
}

fn choose_stage(
    avail: u64,
    psi_some: f64,
    psi_full: f64,
    slice_headroom: Option<u64>,
    trigger_fired: bool,
    trigger_pct: f64,
    config: &MemoryGuardConfig,
) -> u8 {
    let tight = |limit: u64| slice_headroom.is_some_and(|headroom| headroom < limit);
    if avail < config.sys_mem_emergency_gib || psi_full >= 15.0 || tight(1) {
        3
    } else if avail < config.sys_mem_idle_shed_gib || psi_some >= 30.0 || tight(2) {
        2
    } else if avail < config.sys_mem_soft_gib
        || psi_some >= trigger_pct
        || trigger_fired
        || tight(4)
    {
        1
    } else {
        0
    }
}

fn mem_total_gib() -> Option<u64> {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024 / 1024);
        }
    }
    None
}

fn gtt_used_gib() -> Option<u64> {
    let mut total = 0u64;
    let mut found = false;
    let entries = fs::read_dir("/sys/class/drm").ok()?;
    for entry in entries.flatten() {
        let path = entry.path().join("device/mem_info_gtt_used");
        if let Ok(text) = fs::read_to_string(path)
            && let Ok(bytes) = text.trim().parse::<u64>()
        {
            total = total.saturating_add(bytes);
            found = true;
        }
    }
    found.then_some(total / (1024 * 1024 * 1024))
}

fn slice_headroom_gib() -> Option<u64> {
    let dir = inference_slice_dir()?;
    let high = fs::read_to_string(dir.join("memory.high")).ok()?;
    let high = high.trim();
    if high == "max" {
        return None;
    }
    let high: u64 = high.parse().ok()?;
    let current: u64 = fs::read_to_string(dir.join("memory.current"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    Some(high.saturating_sub(current) / (1024 * 1024 * 1024))
}

fn inference_slice_dir() -> Option<PathBuf> {
    let uid = current_uid();
    [
        PathBuf::from("/sys/fs/cgroup/ai-inference.slice"),
        PathBuf::from(format!(
            "/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/ai.slice/ai-inference.slice"
        )),
        PathBuf::from(format!(
            "/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/ai-inference.slice"
        )),
    ]
    .into_iter()
    .find(|path| path.join("memory.high").exists())
}

fn current_uid() -> u32 {
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|text| {
            text.lines().find_map(|line| {
                line.strip_prefix("Uid:")
                    .and_then(|rest| rest.split_whitespace().next())
                    .and_then(|uid| uid.parse().ok())
            })
        })
        .unwrap_or(1000)
}

fn arm_psi_trigger(spec: &str) -> Option<File> {
    parse_psi_trigger(spec)?;
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open("/proc/pressure/memory")
        .ok()?;
    writeln!(file, "{spec}").ok()?;
    Some(file)
}

async fn wait_psi(fd: &AsyncFd<File>, timeout: Duration) -> bool {
    match tokio::time::timeout(timeout, fd.ready(Interest::PRIORITY | Interest::READABLE)).await {
        Ok(Ok(mut guard)) => {
            guard.clear_ready();
            true
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guard_config() -> MemoryGuardConfig {
        MemoryGuardConfig {
            enabled: true,
            psi_trigger: "some 150000 1000000".into(),
            sys_mem_soft_gib: 20,
            sys_mem_idle_shed_gib: 14,
            sys_mem_emergency_gib: 10,
            nvme_spill_fallback_dir: None,
            nvme_spill_enabled: false,
            notify_on_stage3: false,
        }
    }

    #[test]
    fn parses_configured_psi_trigger() {
        let trigger = parse_psi_trigger("some 150000 1000000").unwrap();
        assert!((trigger.percent() - 15.0).abs() < f64::EPSILON);
        assert!(parse_psi_trigger("bogus").is_none());
    }

    #[test]
    fn stage_uses_psi_trigger_slice_and_budget() {
        let config = guard_config();
        assert_eq!(
            choose_stage(32, 0.0, 0.0, Some(16), false, 15.0, &config),
            0
        );
        assert_eq!(choose_stage(32, 0.0, 0.0, Some(16), true, 15.0, &config), 1);
        assert_eq!(
            choose_stage(32, 16.0, 0.0, Some(16), false, 15.0, &config),
            1
        );
        assert_eq!(choose_stage(32, 0.0, 0.0, Some(1), false, 15.0, &config), 2);
        assert_eq!(choose_stage(9, 0.0, 0.0, Some(16), false, 15.0, &config), 3);
        assert_eq!(
            choose_stage(32, 0.0, 16.0, Some(16), false, 15.0, &config),
            3
        );
    }
}
