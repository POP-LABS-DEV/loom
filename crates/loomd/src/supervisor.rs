//! Start, swap, health-wait, and idle-unload supervised backends.

use loom_backend::{HttpClient, join_uri};
use loom_core::{Config, WorkerConfig, WorkerKind};
use loom_spec::SpecWorker;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::process::{Child, Command};
use tracing::{info, warn};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkerRunState {
    Stopped,
    Starting,
    Ready,
}

impl WorkerRunState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stopped => "stopped",
            Self::Starting => "starting",
            Self::Ready => "ready",
        }
    }
}

#[derive(Clone, Debug)]
pub struct RunningWorker {
    pub worker_id: String,
    pub model: String,
    pub state: WorkerRunState,
    pub proxy: Option<String>,
    pub ttl_s: Option<u64>,
}

#[derive(Debug)]
pub enum SupervisorError {
    NotLoadable { worker: String, model: String },
    UnknownWorker(String),
    Start(String),
    HealthTimeout { worker: String, endpoint: String },
}

impl std::fmt::Display for SupervisorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotLoadable { worker, model } => {
                write!(f, "worker {worker} cannot load {model}: loadable=false")
            }
            Self::UnknownWorker(id) => write!(f, "unknown worker {id}"),
            Self::Start(msg) => write!(f, "{msg}"),
            Self::HealthTimeout { worker, endpoint } => {
                write!(f, "worker {worker} did not become healthy at {endpoint}")
            }
        }
    }
}

impl std::error::Error for SupervisorError {}

struct Slot {
    state: WorkerRunState,
    child: Option<Child>,
    last_used: Instant,
    inflight: u32,
}

impl Slot {
    fn stopped() -> Self {
        Self {
            state: WorkerRunState::Stopped,
            child: None,
            last_used: Instant::now(),
            inflight: 0,
        }
    }
}

struct Inner {
    config: Config,
    slots: HashMap<String, Slot>,
}

pub struct Supervisor {
    inner: Mutex<Inner>,
    start_lock: tokio::sync::Mutex<()>,
    http: HttpClient,
    spec_workers: Arc<HashMap<String, Arc<SpecWorker>>>,
}

pub struct InflightGuard {
    supervisor: Arc<Supervisor>,
    worker_id: String,
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.supervisor.release(&self.worker_id);
    }
}

impl Supervisor {
    pub fn new(
        config: Config,
        http: HttpClient,
        spec_workers: Arc<HashMap<String, Arc<SpecWorker>>>,
    ) -> Self {
        let mut slots = HashMap::new();
        for worker in &config.worker {
            slots.insert(worker.id.clone(), Slot::stopped());
        }
        Self {
            inner: Mutex::new(Inner { config, slots }),
            start_lock: tokio::sync::Mutex::new(()),
            http,
            spec_workers,
        }
    }

    pub fn replace_config(&self, config: Config) {
        let mut inner = self.inner.lock().expect("supervisor");
        for worker in &config.worker {
            inner
                .slots
                .entry(worker.id.clone())
                .or_insert_with(Slot::stopped);
        }
        inner.config = config;
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().expect("supervisor")
    }

    pub async fn ensure_ready(
        self: &Arc<Self>,
        worker_id: &str,
        model: Option<&str>,
    ) -> Result<InflightGuard, SupervisorError> {
        let _start = self.start_lock.lock().await;
        let worker = {
            let inner = self.lock();
            inner
                .config
                .worker(worker_id)
                .map_err(|_| SupervisorError::UnknownWorker(worker_id.to_string()))?
                .clone()
        };
        if !worker.is_loadable() {
            return Err(SupervisorError::NotLoadable {
                worker: worker.id.clone(),
                model: model.unwrap_or(worker.id.as_str()).to_string(),
            });
        }
        if self.is_ready(&worker).await {
            self.mark_used(worker_id, true);
            return Ok(InflightGuard {
                supervisor: Arc::clone(self),
                worker_id: worker_id.to_string(),
            });
        }
        self.swap_exclusive(&worker).await?;
        self.set_state(worker_id, WorkerRunState::Starting);
        let started = self.start_worker(&worker).await;
        if let Err(err) = started {
            let _ = self.stop_worker(worker_id).await;
            return Err(err);
        }
        self.mark_ready(worker_id);
        self.mark_used(worker_id, true);
        Ok(InflightGuard {
            supervisor: Arc::clone(self),
            worker_id: worker_id.to_string(),
        })
    }

    pub fn release(&self, worker_id: &str) {
        let mut inner = self.lock();
        if let Some(slot) = inner.slots.get_mut(worker_id) {
            slot.inflight = slot.inflight.saturating_sub(1);
            slot.last_used = Instant::now();
        }
    }

    pub async fn unload(&self, worker_id: &str) -> Result<(), SupervisorError> {
        let _start = self.start_lock.lock().await;
        self.stop_worker(worker_id).await
    }

    pub async fn unload_all(&self) {
        let _start = self.start_lock.lock().await;
        let ids: Vec<String> = {
            let inner = self.lock();
            inner.slots.keys().cloned().collect()
        };
        for id in ids {
            let _ = self.stop_worker(&id).await;
        }
    }

    pub async fn unload_model(&self, model: &str) -> Result<(), SupervisorError> {
        let worker_id = {
            let inner = self.lock();
            inner
                .config
                .worker_for_model(model)
                .map(|worker| worker.id.clone())
                .or_else(|| {
                    inner
                        .config
                        .worker
                        .iter()
                        .find(|worker| worker.id == model)
                        .map(|worker| worker.id.clone())
                })
        };
        let Some(worker_id) = worker_id else {
            return Err(SupervisorError::UnknownWorker(model.to_string()));
        };
        self.unload(&worker_id).await
    }

    pub fn is_loaded(&self, worker_id: &str) -> bool {
        let inner = self.lock();
        inner
            .slots
            .get(worker_id)
            .is_some_and(|slot| slot.state == WorkerRunState::Ready)
            || inner
                .config
                .worker(worker_id)
                .ok()
                .filter(|worker| worker.kind == WorkerKind::LocalSpecFfi)
                .and_then(|_| self.spec_workers.get(worker_id))
                .is_some_and(|spec| spec.loaded())
    }

    pub fn snapshot(&self) -> Vec<RunningWorker> {
        let inner = self.lock();
        let mut out = Vec::new();
        for worker in &inner.config.worker {
            let slot = inner.slots.get(&worker.id);
            let mut state = slot
                .map(|slot| slot.state)
                .unwrap_or(WorkerRunState::Stopped);
            if worker.kind == WorkerKind::LocalSpecFfi
                && self
                    .spec_workers
                    .get(&worker.id)
                    .is_some_and(|spec| spec.loaded())
            {
                state = WorkerRunState::Ready;
            }
            if state == WorkerRunState::Stopped {
                continue;
            }
            let model = worker
                .models
                .as_ref()
                .and_then(|models| models.first())
                .cloned()
                .unwrap_or_else(|| worker.id.clone());
            out.push(RunningWorker {
                worker_id: worker.id.clone(),
                model,
                state,
                proxy: worker.endpoint.clone(),
                ttl_s: worker.idle_ttl_s(inner.config.supervisor.default_ttl_s),
            });
        }
        out
    }

    pub fn spawn_ttl_task(self: &Arc<Self>) {
        let supervisor = Arc::clone(self);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(1)).await;
                supervisor.reap_idle().await;
            }
        });
    }

    async fn reap_idle(&self) {
        let due: Vec<String> = {
            let inner = self.lock();
            let now = Instant::now();
            inner
                .config
                .worker
                .iter()
                .filter_map(|worker| {
                    let ttl = worker.idle_ttl_s(inner.config.supervisor.default_ttl_s)?;
                    let slot = inner.slots.get(&worker.id)?;
                    if slot.state != WorkerRunState::Ready || slot.inflight > 0 {
                        return None;
                    }
                    if now.duration_since(slot.last_used) >= Duration::from_secs(ttl) {
                        Some(worker.id.clone())
                    } else {
                        None
                    }
                })
                .collect()
        };
        for id in due {
            info!(worker = %id, "idle ttl unload");
            let _ = self.unload(&id).await;
        }
    }

    async fn is_ready(&self, worker: &WorkerConfig) -> bool {
        if worker.kind == WorkerKind::LocalSpecFfi {
            return self
                .spec_workers
                .get(&worker.id)
                .is_some_and(|spec| spec.loaded());
        }
        let marked_ready = {
            let inner = self.lock();
            inner
                .slots
                .get(&worker.id)
                .is_some_and(|slot| slot.state == WorkerRunState::Ready)
        };
        if marked_ready && (worker.command.is_empty() || self.health_ok(worker).await) {
            return true;
        }
        if worker.command.is_empty() {
            return self.health_ok(worker).await || self.endpoint_up(worker).await;
        }
        self.health_ok(worker).await
    }

    async fn swap_exclusive(&self, worker: &WorkerConfig) -> Result<(), SupervisorError> {
        let Some(group) = worker.group.as_deref() else {
            return Ok(());
        };
        let exclusive = {
            let inner = self.lock();
            inner.config.group_exclusive(group)
        };
        if !exclusive {
            return Ok(());
        }
        let others: Vec<String> = {
            let inner = self.lock();
            inner
                .config
                .workers_in_group(group)
                .filter(|other| other.id != worker.id)
                .map(|other| other.id.clone())
                .collect()
        };
        for other in others {
            self.stop_worker(&other).await?;
        }
        Ok(())
    }

    async fn start_worker(&self, worker: &WorkerConfig) -> Result<(), SupervisorError> {
        if worker.kind == WorkerKind::LocalSpecFfi {
            let Some(spec) = self.spec_workers.get(&worker.id).cloned() else {
                return Err(SupervisorError::Start(format!(
                    "no local_spec_ffi worker {}",
                    worker.id
                )));
            };
            tokio::task::spawn_blocking(move || spec.load())
                .await
                .map_err(|err| SupervisorError::Start(err.to_string()))?
                .map_err(|err| SupervisorError::Start(err.to_string()))?;
            info!(worker = %worker.id, "loaded local_spec_ffi");
            return Ok(());
        }
        if worker.command.is_empty() {
            return Ok(());
        }
        if self.health_ok(worker).await {
            info!(worker = %worker.id, "adopted already healthy backend");
            return Ok(());
        }
        let mut command = Command::new(&worker.command[0]);
        command.args(&worker.command[1..]);
        command.envs(&worker.env);
        command.stdin(Stdio::null());
        command.stdout(Stdio::inherit());
        command.stderr(Stdio::inherit());
        command.kill_on_drop(true);
        let child = command.spawn().map_err(|err| {
            SupervisorError::Start(format!("failed to start {}: {err}", worker.id))
        })?;
        {
            let mut inner = self.lock();
            if let Some(slot) = inner.slots.get_mut(&worker.id) {
                slot.child = Some(child);
            }
        }
        info!(worker = %worker.id, "started supervised backend");
        self.wait_health(worker).await
    }

    async fn wait_health(&self, worker: &WorkerConfig) -> Result<(), SupervisorError> {
        let timeout = {
            let inner = self.lock();
            Duration::from_secs(inner.config.supervisor.health_timeout_s.max(1))
        };
        let started = Instant::now();
        loop {
            if self.health_ok(worker).await {
                return Ok(());
            }
            if started.elapsed() >= timeout {
                let endpoint = worker.endpoint.clone().unwrap_or_default();
                return Err(SupervisorError::HealthTimeout {
                    worker: worker.id.clone(),
                    endpoint,
                });
            }
            {
                let mut inner = self.lock();
                if let Some(slot) = inner.slots.get_mut(&worker.id)
                    && let Some(child) = slot.child.as_mut()
                    && let Ok(Some(status)) = child.try_wait()
                {
                    return Err(SupervisorError::Start(format!(
                        "worker {} exited before health: {status}",
                        worker.id
                    )));
                }
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    async fn health_ok(&self, worker: &WorkerConfig) -> bool {
        let Some(endpoint) = worker.endpoint.as_deref() else {
            return false;
        };
        match probe(&self.http, endpoint, worker.health_path()).await {
            Probe::Ready => true,
            Probe::Loading | Probe::Down => false,
        }
    }

    async fn endpoint_up(&self, worker: &WorkerConfig) -> bool {
        let Some(endpoint) = worker.endpoint.as_deref() else {
            return false;
        };
        !matches!(
            probe(&self.http, endpoint, worker.health_path()).await,
            Probe::Down
        )
    }

    async fn stop_worker(&self, worker_id: &str) -> Result<(), SupervisorError> {
        let worker = {
            let inner = self.lock();
            inner.config.worker(worker_id).ok().cloned()
        };
        if let Some(worker) = worker.as_ref()
            && worker.kind == WorkerKind::LocalSpecFfi
            && let Some(spec) = self.spec_workers.get(worker_id)
        {
            spec.unload();
        }
        let child = {
            let mut inner = self.lock();
            inner
                .slots
                .get_mut(worker_id)
                .and_then(|slot| slot.child.take())
        };
        if let Some(mut child) = child {
            let _ = child.kill().await;
            let _ = child.wait().await;
            info!(worker = %worker_id, "stopped supervised backend");
        } else if let Some(worker) = worker.as_ref()
            && worker.supervised()
            && worker.kind != WorkerKind::LocalSpecFfi
            && self.health_ok(worker).await
        {
            if stop_adopted_backend(worker).await {
                info!(worker = %worker_id, "stopped adopted backend");
            } else {
                warn!(
                    worker = %worker_id,
                    "unload requested for adopted backend with no child handle"
                );
            }
        }
        let mut inner = self.lock();
        if let Some(slot) = inner.slots.get_mut(worker_id) {
            *slot = Slot::stopped();
        }
        Ok(())
    }

    fn set_state(&self, worker_id: &str, state: WorkerRunState) {
        let mut inner = self.lock();
        if let Some(slot) = inner.slots.get_mut(worker_id) {
            slot.state = state;
        }
    }

    fn mark_ready(&self, worker_id: &str) {
        let mut inner = self.lock();
        if let Some(slot) = inner.slots.get_mut(worker_id) {
            slot.state = WorkerRunState::Ready;
            slot.last_used = Instant::now();
        }
    }

    pub fn inflight(&self, worker_id: &str) -> u32 {
        self.lock()
            .slots
            .get(worker_id)
            .map(|slot| slot.inflight)
            .unwrap_or(0)
    }

    fn mark_used(&self, worker_id: &str, inflight: bool) {
        let mut inner = self.lock();
        if let Some(slot) = inner.slots.get_mut(worker_id) {
            slot.last_used = Instant::now();
            if inflight {
                slot.inflight = slot.inflight.saturating_add(1);
            }
            if slot.state != WorkerRunState::Ready {
                slot.state = WorkerRunState::Ready;
            }
        }
    }
}

enum Probe {
    Ready,
    Loading,
    Down,
}

async fn probe(client: &HttpClient, endpoint: &str, path: &str) -> Probe {
    let Ok(uri) = join_uri(endpoint, path) else {
        return Probe::Down;
    };
    let request = match http::Request::builder()
        .method(http::Method::GET)
        .uri(uri)
        .body(http_body_util::Full::new(bytes::Bytes::new()))
    {
        Ok(request) => request,
        Err(_) => return Probe::Down,
    };
    match client.request(request).await {
        Ok(response) => {
            let status = response.status();
            if status.as_u16() == 503 {
                Probe::Loading
            } else {
                Probe::Ready
            }
        }
        Err(_) => Probe::Down,
    }
}

async fn stop_adopted_backend(worker: &WorkerConfig) -> bool {
    let Some(port) = endpoint_port(worker.endpoint.as_deref()) else {
        return false;
    };
    let pids = listener_pids(port);
    if pids.is_empty() {
        return false;
    }
    let binary = worker
        .command
        .first()
        .and_then(|cmd| Path::new(cmd).file_name())
        .and_then(|name| name.to_str())
        .unwrap_or("");
    let mut stopped = false;
    for pid in pids {
        if !pid_matches_worker(pid, binary, worker.kind) {
            continue;
        }
        let _ = std::process::Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status();
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if !Path::new(&format!("/proc/{pid}")).exists() {
                stopped = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        if Path::new(&format!("/proc/{pid}")).exists() {
            let _ = std::process::Command::new("kill")
                .args(["-KILL", &pid.to_string()])
                .status();
            stopped = true;
        }
    }
    stopped
}

fn endpoint_port(endpoint: Option<&str>) -> Option<u16> {
    let endpoint = endpoint?;
    let rest = endpoint
        .strip_prefix("http://")
        .or_else(|| endpoint.strip_prefix("https://"))?;
    let hostport = rest.split('/').next()?;
    hostport.rsplit_once(':')?.1.parse().ok()
}

fn listener_pids(port: u16) -> Vec<u32> {
    let mut inodes = Vec::new();
    for table in ["/proc/net/tcp", "/proc/net/tcp6"] {
        let Ok(text) = fs::read_to_string(table) else {
            continue;
        };
        for line in text.lines().skip(1) {
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() < 10 {
                continue;
            }
            let Some((_, port_hex)) = cols[1].rsplit_once(':') else {
                continue;
            };
            let Ok(found) = u16::from_str_radix(port_hex, 16) else {
                continue;
            };
            if found == port && cols[3] == "0A" {
                inodes.push(cols[9].to_string());
            }
        }
    }
    let mut pids = Vec::new();
    let Ok(proc) = fs::read_dir("/proc") else {
        return pids;
    };
    for entry in proc.flatten() {
        let name = entry.file_name();
        let Some(pid) = name.to_str().and_then(|text| text.parse::<u32>().ok()) else {
            continue;
        };
        let fd_dir = entry.path().join("fd");
        let Ok(fds) = fs::read_dir(fd_dir) else {
            continue;
        };
        for fd in fds.flatten() {
            let Ok(target) = fs::read_link(fd.path()) else {
                continue;
            };
            let target = target.to_string_lossy();
            if inodes
                .iter()
                .any(|inode| target == format!("socket:[{inode}]"))
            {
                pids.push(pid);
                break;
            }
        }
    }
    pids
}

fn pid_matches_worker(pid: u32, binary: &str, kind: loom_core::WorkerKind) -> bool {
    let Ok(cmd) = fs::read(format!("/proc/{pid}/cmdline")) else {
        return false;
    };
    let text = String::from_utf8_lossy(&cmd).replace('\0', " ");
    if !binary.is_empty() && text.contains(binary) {
        return true;
    }
    matches!(kind, loom_core::WorkerKind::FlmSystemoneHttp) && text.contains("flm")
}
