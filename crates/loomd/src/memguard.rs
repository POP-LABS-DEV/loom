//! Layer 3 memory shedding inside loomd.

use crate::supervisor::Supervisor;
use loom_backend::{HttpClient, post_path};
use loom_core::{Config, MemoryGuardConfig, WorkerKind};
use loom_metrics::Metrics;
use loom_radix::SlotScheduler;
use loom_spec::SpecWorker;
use loom_wire::SlabPool;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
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
            loop {
                guard.sample_and_shed().await;
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        });
    }

    pub async fn notify_budget(&self, body: &[u8]) {
        if let Some(avail) = parse_budget_gib(body) {
            self.forced_avail_gib.store(avail, Ordering::Relaxed);
        }
        self.sample_and_shed().await;
    }

    async fn sample_and_shed(&self) {
        let sampled = mem_available_gib().unwrap_or(64);
        let forced = self.forced_avail_gib.load(Ordering::Relaxed);
        let avail = if forced == 0 {
            sampled
        } else {
            sampled.min(forced)
        };
        let psi = psi_some_avg10().unwrap_or(0.0);
        let stage = if avail < self.config.sys_mem_emergency_gib || psi >= 15.0 && avail < 12 {
            3
        } else if avail < self.config.sys_mem_idle_shed_gib || psi >= 30.0 {
            2
        } else if avail < self.config.sys_mem_soft_gib || psi >= 15.0 {
            1
        } else {
            0
        };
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
            if let Ok(entries) = fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let dest = Path::new(fallback).join(entry.file_name());
                    let _ = fs::rename(entry.path(), dest);
                }
            }
            if announce {
                info!("memguard stage 1: demoted spill files to nvme");
            }
            return;
        }
        evict_lru(dir, 0);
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

pub fn evict_lru(dir: &Path, keep_bytes: u64) {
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
    for (_, len, path) in files {
        if total <= keep_bytes {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(len);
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

fn psi_some_avg10() -> Option<f64> {
    let text = fs::read_to_string("/proc/pressure/memory").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("some ") {
            for part in rest.split_whitespace() {
                if let Some(value) = part.strip_prefix("avg10=") {
                    return value.parse().ok();
                }
            }
        }
    }
    None
}
