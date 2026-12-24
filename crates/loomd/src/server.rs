use crate::memguard::{MemGuard, evict_lru, forget_spilled_files, spill_listing};
use crate::proxy::{Proxy, ResponseBody, bytes_response, text_response};
use crate::supervisor::Supervisor;
use anyhow::Context;
use bytes::Bytes;
use http::{Request, Response, StatusCode};
use http_body_util::BodyExt;
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder;
use loom_arbiter::{LeaseRequest, NpuLeaseManager};
use loom_backend::{client, post_path};
use loom_core::{Config, NpuPriority, WorkerKind};
use loom_metrics::Metrics;
use loom_radix::SlotScheduler;
use loom_spec::SpecWorker;
use loom_wire::SlabPool;
use std::collections::HashMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::RwLock;
use std::time::Duration;
use tokio::net::{TcpListener, UnixListener};
use tracing::{error, info, warn};

pub struct Daemon {
    config: Arc<RwLock<Config>>,
    config_path: Option<PathBuf>,
    proxy: Proxy,
}

pub async fn serve(config: Config) -> anyhow::Result<()> {
    serve_from_path(config, None).await
}

pub async fn serve_from_path(config: Config, config_path: Option<PathBuf>) -> anyhow::Result<()> {
    let daemon = Arc::new(Daemon::with_path(config, config_path)?);
    daemon.run().await
}

impl Daemon {
    pub fn new(config: Config) -> anyhow::Result<Self> {
        Self::with_path(config, None)
    }

    pub fn with_path(config: Config, config_path: Option<PathBuf>) -> anyhow::Result<Self> {
        config.validate()?;
        let slabs = Arc::new(SlabPool::new(
            config.server.slab_pool_mb,
            config.server.slab_bytes,
        ));
        let mut schedulers = HashMap::new();
        for worker in &config.worker {
            if worker.pins_slots() {
                schedulers.insert(
                    worker.id.clone(),
                    SlotScheduler::from_worker(
                        &worker.id,
                        worker.slots_total,
                        worker.primary_slots.as_deref(),
                        worker.ephemeral_slots.as_deref(),
                    ),
                );
            }
        }
        let schedulers = Arc::new(Mutex::new(schedulers));
        let mut spec_workers = HashMap::new();
        for worker in &config.worker {
            if worker.kind == WorkerKind::LocalSpecFfi {
                spec_workers.insert(worker.id.clone(), Arc::new(SpecWorker::new(worker.clone())));
            }
        }
        let spec_workers = Arc::new(spec_workers);
        let metrics = Arc::new(Metrics::new());
        let http = client();
        let supervisor = Arc::new(Supervisor::new(
            config.clone(),
            http.clone(),
            Arc::clone(&spec_workers),
        ));
        supervisor.spawn_ttl_task();
        let arbiter = config
            .npu_arbiter
            .clone()
            .filter(|cfg| cfg.enabled)
            .map(NpuLeaseManager::new);
        if let Some(arbiter) = arbiter.as_ref() {
            let specs = Arc::clone(&spec_workers);
            let hook_config = config.clone();
            let hook_http = http.clone();
            let hook_supervisor = Arc::clone(&supervisor);
            arbiter.set_release_hook(Arc::new(move |owner| {
                let specs = Arc::clone(&specs);
                let hook_config = hook_config.clone();
                let hook_http = hook_http.clone();
                let hook_supervisor = Arc::clone(&hook_supervisor);
                Box::pin(async move {
                    for worker in &hook_config.worker {
                        if worker.owner() != owner {
                            continue;
                        }
                        if worker.kind == WorkerKind::LocalSpecFfi {
                            if let Some(spec) = specs.get(&worker.id) {
                                spec.unload();
                            }
                            hook_supervisor
                                .unload(&worker.id)
                                .await
                                .map_err(|err| err.to_string())?;
                        } else if worker.supervised() {
                            hook_supervisor
                                .unload(&worker.id)
                                .await
                                .map_err(|err| err.to_string())?;
                        } else if let Some(path) = worker.unload_path.as_deref() {
                            post_path(&hook_http, worker, path, Bytes::from_static(b"{}"))
                                .await
                                .map_err(|err| err.to_string())?;
                        }
                    }
                    Ok(())
                })
            }));
            arbiter.spawn_idle_task();
        }
        let memguard = MemGuard::new(
            config.clone(),
            Arc::clone(&slabs),
            Arc::clone(&metrics),
            http.clone(),
            Arc::clone(&schedulers),
            Arc::clone(&spec_workers),
            Arc::clone(&supervisor),
        );
        if let Some(guard) = memguard.as_ref() {
            guard.spawn();
        }
        if let Some(spill) = config.spill.as_ref() {
            let _ = std::fs::create_dir_all(&spill.dir);
            spawn_spill_janitor(
                spill.dir.clone(),
                spill.max_bytes().unwrap_or(u64::MAX),
                Arc::clone(&schedulers),
            );
        }
        let policy = config.classify_policy();
        let config = Arc::new(RwLock::new(config));
        Ok(Self {
            proxy: Proxy {
                client: http.clone(),
                slabs,
                metrics,
                schedulers,
                policy,
                arbiter,
                memguard,
                spec_workers,
                supervisor,
                stuck_loops: Arc::new(Mutex::new(loom_radix::StuckLoopDetector::new())),
                coalescer: Arc::new(crate::coalesce::Coalescer::new(http.clone())),
                config: Arc::clone(&config),
            },
            config,
            config_path,
        })
    }

    fn config(&self) -> Config {
        self.config.read().expect("config").clone()
    }

    pub fn reload_from_path(&self) -> anyhow::Result<()> {
        let Some(path) = self.config_path.as_ref() else {
            anyhow::bail!("no config path");
        };
        let next = Config::load(path)?;
        self.apply_config(next);
        Ok(())
    }

    fn apply_config(&self, next: Config) {
        self.proxy.supervisor.replace_config(next.clone());
        *self.config.write().expect("config") = next.clone();
        *self.proxy.config.write().expect("config") = next;
    }

    pub async fn run(self: Arc<Self>) -> anyhow::Result<()> {
        let config = self.config();
        let tcp_addr: SocketAddr = config
            .server
            .listen_tcp
            .parse()
            .with_context(|| format!("listen_tcp {}", config.server.listen_tcp))?;
        let tcp = TcpListener::bind(tcp_addr)
            .await
            .with_context(|| format!("bind {tcp_addr}"))?;
        info!(%tcp_addr, "loomd listening");

        let metrics_addr: SocketAddr = config
            .server
            .metrics_addr
            .parse()
            .with_context(|| format!("metrics_addr {}", config.server.metrics_addr))?;
        let metrics_listener = TcpListener::bind(metrics_addr)
            .await
            .with_context(|| format!("bind metrics {metrics_addr}"))?;

        let uds = self.bind_uds().await;

        let tcp_daemon = Arc::clone(&self);
        let mut tcp_task = tokio::spawn(async move { tcp_daemon.accept_tcp(tcp).await });
        let metrics_daemon = Arc::clone(&self);
        let mut metrics_task =
            tokio::spawn(async move { metrics_daemon.accept_metrics(metrics_listener).await });
        let uds_task = uds.map(|listener| {
            let uds_daemon = Arc::clone(&self);
            tokio::spawn(async move { uds_daemon.accept_uds(listener).await })
        });

        #[cfg(unix)]
        let mut hangup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup())?;
        loop {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    info!("shutting down");
                    break;
                }
                _ = hangup.recv(), if cfg!(unix) => {
                    match self.reload_from_path() {
                        Ok(()) => info!("reloaded config"),
                        Err(err) => warn!(%err, "config reload failed; keeping previous config"),
                    }
                }
                result = &mut tcp_task => {
                    result??;
                    break;
                }
                result = &mut metrics_task => {
                    result??;
                    break;
                }
            }
        }
        self.proxy.supervisor.unload_all().await;
        drop(uds_task);
        Ok(())
    }

    async fn bind_uds(&self) -> Option<UnixListener> {
        let configured = self
            .config()
            .server
            .listen_uds
            .clone()
            .filter(|path| !path.is_empty())?;
        match bind_unix(&configured).await {
            Ok(listener) => {
                info!(path = %configured, "loomd unix socket");
                Some(listener)
            }
            Err(err) => {
                warn!(path = %configured, %err, "unix socket bind failed");
                let fallback = fallback_uds_path();
                match bind_unix(&fallback).await {
                    Ok(listener) => {
                        info!(path = %fallback.display(), "loomd unix socket fallback");
                        Some(listener)
                    }
                    Err(fallback_err) => {
                        warn!(path = %fallback.display(), %fallback_err, "unix fallback failed");
                        None
                    }
                }
            }
        }
    }

    async fn accept_tcp(self: Arc<Self>, listener: TcpListener) -> anyhow::Result<()> {
        loop {
            let (stream, _) = listener.accept().await?;
            let daemon = Arc::clone(&self);
            tokio::spawn(async move {
                let io = TokioIo::new(stream);
                let service = service_fn(move |req| {
                    let daemon = Arc::clone(&daemon);
                    async move { Ok::<_, Infallible>(daemon.handle(req).await) }
                });
                if let Err(err) = Builder::new(TokioExecutor::new())
                    .serve_connection(io, service)
                    .await
                {
                    error!(%err, "tcp connection");
                }
            });
        }
    }

    async fn accept_uds(self: Arc<Self>, listener: UnixListener) -> anyhow::Result<()> {
        loop {
            let (stream, _) = listener.accept().await?;
            let daemon = Arc::clone(&self);
            tokio::spawn(async move {
                let io = TokioIo::new(stream);
                let service = service_fn(move |req| {
                    let daemon = Arc::clone(&daemon);
                    async move { Ok::<_, Infallible>(daemon.handle(req).await) }
                });
                if let Err(err) = Builder::new(TokioExecutor::new())
                    .serve_connection(io, service)
                    .await
                {
                    error!(%err, "uds connection");
                }
            });
        }
    }

    async fn accept_metrics(self: Arc<Self>, listener: TcpListener) -> anyhow::Result<()> {
        loop {
            let (stream, _) = listener.accept().await?;
            let daemon = Arc::clone(&self);
            tokio::spawn(async move {
                let io = TokioIo::new(stream);
                let service = service_fn(move |_req: Request<Incoming>| {
                    let daemon = Arc::clone(&daemon);
                    async move {
                        let body = daemon.proxy.metrics.prometheus();
                        Ok::<_, Infallible>(bytes_response(
                            StatusCode::OK,
                            "text/plain; version=0.0.4",
                            Bytes::from(body),
                        ))
                    }
                });
                if let Err(err) = Builder::new(TokioExecutor::new())
                    .serve_connection(io, service)
                    .await
                {
                    error!(%err, "metrics connection");
                }
            });
        }
    }

    async fn handle(&self, req: Request<Incoming>) -> Response<ResponseBody> {
        let path = req.uri().path().to_string();
        if path == "/health" || path == "/v1/health" {
            return text_response(StatusCode::OK, "ok");
        }
        if path == "/metrics" {
            return bytes_response(
                StatusCode::OK,
                "text/plain; version=0.0.4",
                Bytes::from(self.proxy.metrics.prometheus()),
            );
        }
        if path == "/v1/admin/slots" {
            return self.admin_slots();
        }
        if path == "/v1/admin/spill" {
            return self.admin_spill();
        }
        if path == "/v1/admin/spill/evict" {
            return self.admin_evict();
        }
        if path == "/v1/admin/prewarm" {
            return self.admin_prewarm(req).await;
        }
        if path == "/v1/npu" || path == "/v1/npu/leases" {
            return self.admin_npu().await;
        }
        if path == "/v1/npu/lease" {
            return self.admin_lease(req).await;
        }
        if path == "/v1/models" || path.starts_with("/v1/models/") {
            return self.list_models(&path);
        }
        if path == "/running" {
            return self.running_models();
        }
        if path == "/unload" || path == "/api/models/unload" {
            self.proxy.supervisor.unload_all().await;
            return text_response(StatusCode::OK, "unloaded");
        }
        if let Some(model) = path.strip_prefix("/api/models/unload/") {
            return match self.proxy.supervisor.unload_model(model).await {
                Ok(()) => text_response(StatusCode::OK, format!("unloaded {model}")),
                Err(err) => text_response(StatusCode::NOT_FOUND, err.to_string()),
            };
        }
        if path == "/v1/admin/memory-budget" {
            let body = match req.into_body().collect().await {
                Ok(buf) => buf.to_bytes(),
                Err(err) => return text_response(StatusCode::BAD_REQUEST, err.to_string()),
            };
            if let Some(guard) = self.proxy.memguard.as_ref() {
                guard.notify_budget(&body).await;
                return text_response(StatusCode::OK, format!("stage={}", guard.stage()));
            }
            return text_response(StatusCode::OK, "memory_guard disabled");
        }

        self.proxy.dispatch(req).await
    }

    fn list_models(&self, path: &str) -> Response<ResponseBody> {
        let config = self.config();
        let names = config.catalog_models();
        if let Some(wanted) = path.strip_prefix("/v1/models/") {
            if names.iter().any(|name| name == wanted) {
                let loaded = config
                    .worker_for_model(wanted)
                    .is_some_and(|worker| self.proxy.supervisor.is_loaded(&worker.id));
                let body = serde_json::json!({
                    "id": wanted,
                    "object": "model",
                    "owned_by": "loom",
                    "loaded": loaded,
                    "status": { "value": if loaded { "loaded" } else { "unloaded" } },
                });
                return bytes_response(
                    StatusCode::OK,
                    "application/json",
                    Bytes::from(body.to_string()),
                );
            }
            return text_response(StatusCode::NOT_FOUND, format!("unknown model {wanted}"));
        }
        let data: Vec<_> = names
            .into_iter()
            .map(|id| {
                let loaded = config
                    .worker_for_model(&id)
                    .is_some_and(|worker| self.proxy.supervisor.is_loaded(&worker.id));
                serde_json::json!({
                    "id": id,
                    "object": "model",
                    "owned_by": "loom",
                    "loaded": loaded,
                    "status": { "value": if loaded { "loaded" } else { "unloaded" } },
                })
            })
            .collect();
        let body = serde_json::json!({
            "object": "list",
            "data": data,
        });
        bytes_response(
            StatusCode::OK,
            "application/json",
            Bytes::from(body.to_string()),
        )
    }

    fn running_models(&self) -> Response<ResponseBody> {
        let running: Vec<_> = self
            .proxy
            .supervisor
            .snapshot()
            .into_iter()
            .map(|item| {
                serde_json::json!({
                    "model": item.model,
                    "worker": item.worker_id,
                    "state": item.state.as_str(),
                    "proxy": item.proxy,
                    "ttl": item.ttl_s,
                })
            })
            .collect();
        let body = serde_json::json!({ "running": running });
        bytes_response(
            StatusCode::OK,
            "application/json",
            Bytes::from(body.to_string()),
        )
    }

    fn admin_slots(&self) -> Response<ResponseBody> {
        let config = self.config();
        let map = self.proxy.schedulers.lock().expect("schedulers");
        let mut lines = Vec::new();
        for (worker, sched) in map.iter() {
            for slot in sched.slots() {
                lines.push(format!(
                    "{worker} slot={} class={:?} occupied={} tokens={}",
                    slot.slot_id.0, slot.class, slot.occupied, slot.est_tokens
                ));
            }
            for spilled in sched.spilled() {
                lines.push(format!(
                    "{worker} spilled {} tokens={}",
                    spilled.filename, spilled.est_tokens
                ));
            }
            if let Ok(cfg_worker) = config.worker(worker) {
                let kv = config.kv_accounting(cfg_worker);
                lines.push(format!(
                    "{worker} kv_pool={} pool_tokens={} slots={} booked_tokens={} cache_idle_slots={}",
                    if kv.unified { "shared" } else { "private" },
                    kv.pool_tokens,
                    kv.slots,
                    kv.booked_tokens,
                    kv.cache_idle_slots
                ));
            }
        }
        text_response(StatusCode::OK, lines.join("\n"))
    }

    fn admin_spill(&self) -> Response<ResponseBody> {
        let config = self.config();
        let Some(spill) = config.spill.as_ref() else {
            return text_response(StatusCode::OK, "spill disabled");
        };
        let listing = spill_listing(Path::new(&spill.dir));
        let body = listing
            .into_iter()
            .map(|(name, len)| format!("{name} {len}"))
            .collect::<Vec<_>>()
            .join("\n");
        text_response(StatusCode::OK, body)
    }

    fn admin_evict(&self) -> Response<ResponseBody> {
        let config = self.config();
        let Some(spill) = config.spill.as_ref() else {
            return text_response(StatusCode::OK, "spill disabled");
        };
        let removed = evict_lru(Path::new(&spill.dir), 0);
        forget_spilled_files(&self.proxy.schedulers, &removed);
        text_response(StatusCode::OK, "evicted")
    }

    async fn admin_prewarm(&self, req: Request<Incoming>) -> Response<ResponseBody> {
        let body = match req.into_body().collect().await {
            Ok(buf) => buf.to_bytes(),
            Err(err) => return text_response(StatusCode::BAD_REQUEST, err.to_string()),
        };
        let repo = serde_json::from_slice::<serde_json::Value>(&body)
            .ok()
            .and_then(|value| {
                value
                    .get("repo")
                    .and_then(|repo| repo.as_str())
                    .map(str::to_string)
            })
            .filter(|repo| !repo.is_empty());
        let Some(repo) = repo else {
            return text_response(StatusCode::BAD_REQUEST, "prewarm needs {\"repo\":\"...\"}");
        };
        match crate::prewarm::run_prewarm(&self.proxy, Path::new(&repo)).await {
            Ok(result) => {
                let payload = serde_json::json!({
                    "filename": result.filename,
                    "repo": result.repo,
                    "system": result.system,
                });
                bytes_response(
                    StatusCode::OK,
                    "application/json",
                    Bytes::from(payload.to_string()),
                )
            }
            Err(err) => {
                let status = if err.contains("AC-only")
                    || err.contains("stage 2")
                    || err.contains("interactive")
                    || err.contains("disabled")
                {
                    StatusCode::SERVICE_UNAVAILABLE
                } else {
                    StatusCode::BAD_REQUEST
                };
                text_response(status, err)
            }
        }
    }

    async fn admin_npu(&self) -> Response<ResponseBody> {
        let Some(arbiter) = self.proxy.arbiter.as_ref() else {
            return text_response(StatusCode::OK, "arbiter disabled");
        };
        let snap = arbiter.snapshot().await;
        let mut body = format!(
            "owner={} inflight={} ac={}\n",
            snap.owner.unwrap_or_else(|| "none".to_string()),
            snap.inflight,
            arbiter.on_ac()
        );
        for lease in snap.leases {
            body.push_str(&format!(
                "lease id={} owner={} priority={}\n",
                lease.id,
                lease.owner,
                lease.priority.as_str()
            ));
        }
        text_response(StatusCode::OK, body)
    }

    async fn admin_lease(&self, req: Request<Incoming>) -> Response<ResponseBody> {
        let Some(arbiter) = self.proxy.arbiter.as_ref() else {
            return text_response(StatusCode::BAD_REQUEST, "arbiter disabled");
        };
        let body = match req.into_body().collect().await {
            Ok(buf) => buf.to_bytes(),
            Err(err) => return text_response(StatusCode::BAD_REQUEST, err.to_string()),
        };
        let value: serde_json::Value =
            serde_json::from_slice(&body).unwrap_or(serde_json::json!({}));
        if value.get("release").and_then(|v| v.as_u64()).is_some() {
            if let Some(id) = value.get("release").and_then(|v| v.as_u64()) {
                arbiter.release_id(id).await;
            }
            return text_response(StatusCode::OK, "released");
        }
        let owner = value
            .get("owner")
            .and_then(|v| v.as_str())
            .unwrap_or("external")
            .to_string();
        let priority = value
            .get("priority")
            .and_then(|v| v.as_str())
            .map(NpuPriority::parse_header)
            .unwrap_or(NpuPriority::Interactive);
        match arbiter
            .acquire(LeaseRequest {
                owner,
                priority,
                fallback_worker: None,
            })
            .await
        {
            Ok(guard) => {
                let id = guard.id();
                std::mem::forget(guard);
                text_response(StatusCode::OK, format!("lease_id={id}"))
            }
            Err(err) => text_response(StatusCode::SERVICE_UNAVAILABLE, err.to_string()),
        }
    }
}

fn spawn_spill_janitor(
    dir: String,
    max_bytes: u64,
    schedulers: Arc<Mutex<HashMap<String, SlotScheduler>>>,
) {
    tokio::spawn(async move {
        loop {
            let removed = evict_lru(Path::new(&dir), max_bytes);
            forget_spilled_files(&schedulers, &removed);
            tokio::time::sleep(Duration::from_secs(30)).await;
        }
    });
}

async fn bind_unix(path: impl AsRef<Path>) -> std::io::Result<UnixListener> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    match tokio::fs::remove_file(path).await {
        Ok(()) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(err),
    }
    UnixListener::bind(path)
}

fn fallback_uds_path() -> PathBuf {
    let runtime = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(runtime).join("loom").join("loom.sock")
}
