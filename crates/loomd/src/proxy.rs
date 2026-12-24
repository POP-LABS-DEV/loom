use crate::anthropic::{AnthropicSseTranslator, request_to_openai, response_to_anthropic};
use crate::coalesce::{CoalesceKind, Coalescer};
use crate::memguard::MemGuard;
use crate::supervisor::{InflightGuard, Supervisor, SupervisorError};
use bytes::Bytes;
use http::{HeaderMap, Request, Response, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use loom_arbiter::{LeaseDecision, LeaseRequest, NpuLeaseManager, OwnedLease};
use loom_backend::{
    BackendError, HttpClient, erase_slot, forward, post_path, restore_slot, save_slot,
    stamp_loom_headers,
};
use loom_core::{
    ClassifyPolicy, Config, NpuPriority, RouteDecision, RouteFacts, RouteProtocol, SlotClass,
    WorkerConfig, WorkerKind, match_route,
};
use loom_metrics::Metrics;
use loom_radix::{
    AssignRequest, SlotPlan, SlotScheduler, SpillSettings, StuckLoopDetector, estimate_tokens,
    hash_turn,
};
use loom_spec::SpecWorker;
use loom_wire::{
    CanonicalizeOpts, SlabPool, SseScanner, canonicalize, plan_splice, scan_request,
    system_prompt_decoded,
};
use std::collections::HashMap;
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::{Arc, Mutex, RwLock};
use std::task::{Context, Poll};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tracing::warn;

pub type BoxError = Box<dyn std::error::Error + Send + Sync>;
pub type ResponseBody = http_body_util::combinators::BoxBody<Bytes, BoxError>;

struct SpecReply<'a> {
    protocol: RouteProtocol,
    anthropic_stream: bool,
    model: &'a str,
    fallback: &'a str,
    lease: Option<OwnedLease>,
    inflight: InflightGuard,
}

pub struct Proxy {
    pub client: HttpClient,
    pub slabs: Arc<SlabPool>,
    pub metrics: Arc<Metrics>,
    pub schedulers: Arc<Mutex<HashMap<String, SlotScheduler>>>,
    pub config: Arc<RwLock<Config>>,
    pub policy: ClassifyPolicy,
    pub arbiter: Option<Arc<NpuLeaseManager>>,
    pub memguard: Option<Arc<MemGuard>>,
    pub spec_workers: Arc<HashMap<String, Arc<SpecWorker>>>,
    pub supervisor: Arc<Supervisor>,
    pub stuck_loops: Arc<Mutex<StuckLoopDetector>>,
    pub coalescer: Arc<Coalescer>,
}

impl Proxy {
    fn config(&self) -> Config {
        self.config.read().expect("config").clone()
    }

    fn maybe_canonicalize(&self, body: Bytes) -> Bytes {
        let config = self.config();
        if !config.canonicalize.enabled || body.is_empty() {
            return body;
        }
        let start = self.metrics.now();
        let mut slab = self.slabs.checkout();
        let rewritten = canonicalize(
            &body,
            CanonicalizeOpts {
                pin_timestamps: config.canonicalize.pin_timestamps,
                sort_tool_keys: config.canonicalize.sort_tool_keys,
            },
            &mut slab,
        );
        self.metrics.record_canonicalize_us(start);
        match rewritten {
            Ok(_) => {
                let out = slab.split().freeze();
                self.slabs.checkin(slab);
                out
            }
            Err(_) => {
                self.slabs.checkin(slab);
                body
            }
        }
    }

    pub async fn dispatch(&self, req: Request<Incoming>) -> Response<ResponseBody> {
        let config = self.config();
        let method = req.method().clone();
        let path = req.uri().path().to_string();
        let path_and_query = req
            .uri()
            .path_and_query()
            .map(|pq| pq.as_str().to_string())
            .unwrap_or_else(|| path.clone());
        let headers = req.headers().clone();
        let body = match read_body(req.into_body(), &self.slabs).await {
            Ok(body) => body,
            Err(err) => return text_response(StatusCode::BAD_REQUEST, err.to_string()),
        };
        let session = header_str(&headers, &config.headers.session);
        let mut body = self.maybe_canonicalize(body);

        if self
            .memguard
            .as_ref()
            .is_some_and(|guard| guard.reject_loads())
            && (path.contains("/models/load") || body.len() > 512 * 1024)
        {
            let mut response =
                text_response(StatusCode::SERVICE_UNAVAILABLE, "memory pressure: stage2");
            response.headers_mut().insert(
                http::HeaderName::from_static("x-loom-memory-pressure"),
                http::HeaderValue::from_static("stage2"),
            );
            return response;
        }

        let start = self.metrics.now();
        let mut stuck_event = None;
        if config.stuck_loop.enabled
            && let Some(session) = session
            && matches!(
                path.as_str(),
                "/v1/chat/completions" | "/v1/messages" | "/v1/completions"
            )
        {
            let turns = loop_turns(&body);
            let fired = self.stuck_loops.lock().expect("stuck loops").observe(
                session,
                &turns,
                config.stuck_loop.window,
                config.stuck_loop.matches,
            );
            if fired {
                self.metrics.record_stuck_loop();
                stuck_event = Some(config.stuck_loop.policy.clone());
                match config.stuck_loop.policy.as_str() {
                    "hint" => body = inject_loop_hint(&body),
                    "notify" => notify_stuck_loop(session),
                    _ => {}
                }
            }
        }
        let scan = if !body.is_empty() {
            scan_request(&body).ok()
        } else {
            None
        };
        let model = scan.as_ref().and_then(|scan| {
            scan.model
                .map(|span| std::str::from_utf8(span.slice(&body)).unwrap_or(""))
        });
        let header_pairs = header_pairs(&headers);
        let header_refs: Vec<(&str, &str)> = header_pairs
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .collect();
        let est_tokens = scan
            .as_ref()
            .map(|scan| {
                estimate_tokens(
                    scan.system.map(|span| span.slice(&body)),
                    scan.messages.map(|span| span.slice(&body)),
                )
            })
            .unwrap_or(0);
        let facts = RouteFacts {
            path: &path,
            headers: &header_refs,
            model,
            max_tokens: scan.as_ref().and_then(|scan| scan.max_tokens),
            est_tokens,
        };
        if missing_ai_bus_route(&config, &path) {
            return text_response(
                StatusCode::NOT_IMPLEMENTED,
                format!("no worker configured for {path}"),
            );
        }
        let Some(mut decision) = match_route(&config, &facts) else {
            return text_response(StatusCode::BAD_GATEWAY, "no matching route");
        };

        if config.has_model_catalog()
            && let Some(model) = model.filter(|name| !name.is_empty())
        {
            let lane_route = config
                .route
                .iter()
                .find(|route| route.name == decision.route_name)
                .is_some_and(|route| route.match_header.is_some());
            if decision.protocol == RouteProtocol::Systemone || !lane_route {
                match config.worker_for_model(model) {
                    Some(owner) => decision.target_worker = owner.id.clone(),
                    None => {
                        return text_response(
                            StatusCode::NOT_FOUND,
                            format!("unknown model {model}"),
                        );
                    }
                }
            }
        }

        if model.is_some_and(|name| config.autorouter.is_alias(name)) {
            let started = self.metrics.now();
            let tier = self.classify_autorouter(&body).await;
            self.metrics.record_autorouter_ms(started);
            let worker_id = match tier {
                AutorouterTier::Trivial => config.autorouter.trivial_worker.clone(),
                AutorouterTier::High if !config.autorouter.cloud_worker.is_empty() => {
                    config.autorouter.cloud_worker.clone()
                }
                AutorouterTier::Standard | AutorouterTier::High => {
                    config.autorouter.standard_worker.clone()
                }
            };
            if !worker_id.is_empty() {
                decision.target_worker = worker_id;
            }
            decision.slot_class = Some(if tier == AutorouterTier::Trivial {
                SlotClass::Ephemeral
            } else {
                SlotClass::Primary
            });
        } else if decision.systemone_classify
            && let Some(switched) = self.classify_with_systemone(&body).await
        {
            decision.target_worker = switched;
        }

        if stuck_event.as_deref() == Some("escalate")
            && !config.stuck_loop.escalate_worker.is_empty()
        {
            decision.target_worker = config.stuck_loop.escalate_worker.clone();
        }

        let mut fallback_reason = "none";
        let mut worker_id = decision.target_worker.clone();
        let worker = match config.worker(&worker_id) {
            Ok(worker) => worker.clone(),
            Err(err) => return text_response(StatusCode::BAD_GATEWAY, err.to_string()),
        };

        let mut lease = None;
        if worker.needs_npu()
            && let Some(arbiter) = self.arbiter.as_ref()
            && arbiter.enabled()
        {
            let priority = if decision.respect_priority_header {
                header_str(&headers, &config.headers.priority)
                    .map(NpuPriority::parse_header)
                    .unwrap_or_else(|| worker.lease_priority())
            } else {
                worker.lease_priority()
            };
            let lease_req = LeaseRequest {
                owner: worker.owner().to_string(),
                priority,
                fallback_worker: decision.fallback_worker.clone(),
            };
            match arbiter.decide(&lease_req).await {
                LeaseDecision::Grant => {
                    match OwnedLease::acquire(Arc::clone(arbiter), lease_req).await {
                        Ok(held) => lease = Some(held),
                        Err(_) => {
                            if let Some(fallback) = decision.fallback_worker.clone() {
                                worker_id = fallback;
                                fallback_reason = "npu_busy_spec";
                            } else {
                                return text_response(
                                    StatusCode::SERVICE_UNAVAILABLE,
                                    "npu lease timeout",
                                );
                            }
                        }
                    }
                }
                LeaseDecision::Fallback {
                    worker: fallback,
                    reason,
                } => {
                    worker_id = fallback;
                    fallback_reason = reason;
                }
                LeaseDecision::Defer { reason } => {
                    match OwnedLease::acquire(Arc::clone(arbiter), lease_req).await {
                        Ok(held) => lease = Some(held),
                        Err(_) => {
                            return stamped_text(
                                StatusCode::SERVICE_UNAVAILABLE,
                                "npu deferred",
                                worker.device_header(),
                                reason,
                            );
                        }
                    }
                }
            }
            let handoff = arbiter.last_handoff_ms().await;
            if handoff > 0 {
                self.metrics.record_npu_handoff_ms(handoff);
            }
        }

        let worker = match config.worker(&worker_id) {
            Ok(worker) => worker.clone(),
            Err(err) => return text_response(StatusCode::BAD_GATEWAY, err.to_string()),
        };

        if matches!(
            worker.kind,
            WorkerKind::SystemoneHttp | WorkerKind::FlmSystemoneHttp
        ) && decision.protocol != RouteProtocol::Systemone
        {
            return text_response(
                StatusCode::NOT_IMPLEMENTED,
                format!(
                    "{} is a decision model; use POST /v1/systemone",
                    model.unwrap_or(worker.id.as_str())
                ),
            );
        }

        let inflight = match self.supervisor.ensure_ready(&worker.id, model).await {
            Ok(guard) => guard,
            Err(err) => return supervisor_error(err),
        };

        let mut upstream_body = body.clone();
        let mut upstream_path = path_and_query.clone();
        let mut anthropic_stream = false;
        let model_name = model.unwrap_or("loom").to_string();
        if decision.protocol == RouteProtocol::Anthropic {
            match request_to_openai(&body) {
                Ok((translated, stream)) => {
                    upstream_body = self.maybe_canonicalize(translated);
                    upstream_path = "/v1/chat/completions".to_string();
                    anthropic_stream = stream;
                }
                Err(err) => return text_response(StatusCode::BAD_REQUEST, err),
            }
        }

        let pin_scan = if decision.protocol == RouteProtocol::Anthropic {
            scan_request(&upstream_body).ok()
        } else {
            scan.clone()
        };

        if worker.pins_slots()
            && !is_ai_bus_path(&path)
            && matches!(
                decision.protocol,
                RouteProtocol::Openai | RouteProtocol::Anthropic
            )
            && method == http::Method::POST
            && let Some(scan) = pin_scan.as_ref()
        {
            match self
                .pin_slots(&worker, &decision, &headers, &upstream_body, scan)
                .await
            {
                Ok(slot) => {
                    let plan = plan_splice(&upstream_body, scan, Some(slot as i32));
                    upstream_body = plan.materialize(&upstream_body);
                }
                Err(err) => {
                    warn!(%err, "slot pin failed; forwarding original body");
                }
            }
        }

        if model.is_some_and(|name| config.autorouter.is_alias(name))
            && let Some(upstream_model) = worker.models.as_ref().and_then(|models| models.first())
        {
            upstream_body = rewrite_model(&upstream_body, upstream_model);
        }

        if decision.protocol == RouteProtocol::Systemone {
            self.metrics.record_systemone_route(start);
        }
        self.metrics.record_ingress(start);

        if let Some(kind) = coalesce_kind(&path, decision.protocol) {
            let window = match kind {
                CoalesceKind::Embeddings => config.coalesce.embeddings_ms,
                CoalesceKind::Systemone => config.coalesce.systemone_ms,
            };
            return match self
                .coalescer
                .submit(
                    kind,
                    window,
                    worker.clone(),
                    upstream_path.clone(),
                    upstream_body,
                )
                .await
            {
                Ok(bytes) => {
                    let mut response = bytes_response(StatusCode::OK, "application/json", bytes);
                    stamp_loom_headers(
                        response.headers_mut(),
                        worker.device_header(),
                        fallback_reason,
                    );
                    response
                }
                Err(err) => text_response(StatusCode::BAD_GATEWAY, err),
            };
        }

        if worker.kind == WorkerKind::LocalSpecFfi {
            return self
                .serve_spec(
                    &worker,
                    &upstream_body,
                    SpecReply {
                        protocol: decision.protocol,
                        anthropic_stream,
                        model: &model_name,
                        fallback: fallback_reason,
                        lease,
                        inflight,
                    },
                )
                .await;
        }

        match forward(
            &self.client,
            &worker,
            method,
            &upstream_path,
            &headers,
            upstream_body,
        )
        .await
        {
            Ok(upstream) => {
                let mut response = if decision.protocol == RouteProtocol::Anthropic {
                    self.wrap_anthropic(
                        upstream,
                        worker.device_header(),
                        SpecReply {
                            protocol: decision.protocol,
                            anthropic_stream,
                            model: &model_name,
                            fallback: fallback_reason,
                            lease,
                            inflight,
                        },
                    )
                    .await
                } else {
                    self.wrap_upstream(
                        upstream,
                        true,
                        worker.device_header(),
                        fallback_reason,
                        lease,
                        inflight,
                    )
                };
                if let Some(policy) = stuck_event.as_deref() {
                    stamp_stuck_loop(&mut response, policy);
                }
                response
            }
            Err(err) => backend_error(err),
        }
    }

    async fn classify_with_systemone(&self, body: &Bytes) -> Option<String> {
        match self.classify_autorouter(body).await {
            AutorouterTier::Trivial => self
                .config()
                .route
                .iter()
                .find(|route| route.systemone_classify.unwrap_or(false))
                .and_then(|route| route.fallback_worker.clone()),
            AutorouterTier::Standard | AutorouterTier::High => None,
        }
    }

    async fn classify_autorouter(&self, body: &Bytes) -> AutorouterTier {
        let config = self.config();
        let Ok(worker) = config.systemone_worker() else {
            return AutorouterTier::Standard;
        };
        let _ = self.supervisor.ensure_ready(&worker.id, None).await;
        let state = latest_turn(body);
        let payload = serde_json::json!({
            "state": state,
            "questions": {
                "tier": {
                    "type": "choice",
                    "instructions": "Classify the latest user turn for local routing.",
                    "criteria": {
                        "trivial": "titles, commit messages, formatting, tiny subagent chores",
                        "standard": "ordinary code edits and debugging",
                        "high": "architecture or hard debugging"
                    }
                },
                "complexity": {
                    "type": "score",
                    "instructions": "Score how complex the latest turn is.",
                    "criteria": "0 is trivial formatting; 1 is architecture or hard debugging"
                }
            }
        });
        let Ok(bytes) = serde_json::to_vec(&payload) else {
            return AutorouterTier::Standard;
        };
        let classified = tokio::time::timeout(
            std::time::Duration::from_millis(250),
            post_path(&self.client, worker, "/v1/systemone", Bytes::from(bytes)),
        )
        .await;
        let Ok(Ok((_status, response))) = classified else {
            return AutorouterTier::Standard;
        };
        parse_autorouter_tier(&response)
    }

    async fn pin_slots(
        &self,
        worker: &WorkerConfig,
        decision: &RouteDecision,
        headers: &HeaderMap,
        body: &Bytes,
        scan: &loom_wire::Scan,
    ) -> Result<u32, String> {
        let config = self.config();
        let session = header_str(headers, &config.headers.session).map(str::to_string);
        let lane = header_str(headers, &config.headers.lane).map(str::to_string);
        let spill = config.spill.as_ref().map(|cfg| SpillSettings {
            min_tokens_to_spill: cfg.min_tokens_to_spill,
        });
        if let Some(dir) = worker.save_path(config.spill.as_ref()) {
            let _ = std::fs::create_dir_all(dir);
        }
        let prewarm_system = system_prompt_decoded(body, scan);
        for _ in 0..6 {
            let plan = {
                let mut map = self.schedulers.lock().expect("schedulers");
                let sched = map
                    .get_mut(&worker.id)
                    .ok_or_else(|| format!("no scheduler for {}", worker.id))?;
                sched.plan(
                    AssignRequest {
                        system: scan.system.map(|span| span.slice(body)),
                        tools: scan.tools.map(|span| span.slice(body)),
                        messages: scan.messages.map(|span| span.slice(body)),
                        max_tokens: scan.max_tokens,
                        client_slot: scan.id_slot,
                        session: session.as_deref(),
                        lane: lane.as_deref(),
                        default_class: decision.slot_class.unwrap_or(SlotClass::Primary),
                        route_class: decision.slot_class,
                        policy: self.policy.clone(),
                        checkpoint_name: None,
                        prewarm_system: prewarm_system.as_deref(),
                        now_ns: now_ns(),
                    },
                    spill.as_ref(),
                )
            };
            match plan {
                SlotPlan::Assigned { slot, .. } => return Ok(slot.0),
                SlotPlan::Spill { victim, filename } => {
                    save_slot(&self.client, worker, victim.0, &filename)
                        .await
                        .map_err(|err| err.to_string())?;
                    let _ = erase_slot(&self.client, worker, victim.0).await;
                    let mut map = self.schedulers.lock().expect("schedulers");
                    if let Some(sched) = map.get_mut(&worker.id) {
                        sched.mark_spilled(victim, filename, now_ns());
                    }
                }
                SlotPlan::Evict { victim } => {
                    let _ = erase_slot(&self.client, worker, victim.0).await;
                    let mut map = self.schedulers.lock().expect("schedulers");
                    if let Some(sched) = map.get_mut(&worker.id) {
                        sched.mark_free(victim);
                    }
                }
                SlotPlan::Restore { slot, filename } => {
                    let missing = worker
                        .save_path(config.spill.as_ref())
                        .map(|dir| !std::path::Path::new(dir).join(&filename).exists())
                        .unwrap_or(false);
                    if missing {
                        let mut map = self.schedulers.lock().expect("schedulers");
                        if let Some(sched) = map.get_mut(&worker.id) {
                            sched.drop_spilled_file(&filename);
                        }
                        continue;
                    }
                    let started = self.metrics.now();
                    match restore_slot(&self.client, worker, slot.0, &filename).await {
                        Ok(_) => {
                            if filename.starts_with(&config.prewarm.checkpoint_prefix) {
                                self.metrics.record_prewarm_restore_ms(started);
                            } else {
                                self.metrics.record_spill_restore_ms(started);
                            }
                            let mut map = self.schedulers.lock().expect("schedulers");
                            if let Some(sched) = map.get_mut(&worker.id) {
                                sched.mark_restored(
                                    slot,
                                    &filename,
                                    decision.slot_class.unwrap_or(SlotClass::Primary),
                                    session.as_deref(),
                                    now_ns(),
                                );
                            }
                            return Ok(slot.0);
                        }
                        Err(err) => {
                            warn!(%err, filename, "spill restore failed; dropping checkpoint");
                            let mut map = self.schedulers.lock().expect("schedulers");
                            if let Some(sched) = map.get_mut(&worker.id) {
                                sched.drop_spilled_file(&filename);
                            }
                        }
                    }
                }
            }
        }
        Err("slot plan did not settle".to_string())
    }

    async fn serve_spec(
        &self,
        worker: &WorkerConfig,
        body: &Bytes,
        reply: SpecReply<'_>,
    ) -> Response<ResponseBody> {
        let SpecReply {
            protocol,
            anthropic_stream,
            model,
            fallback,
            lease,
            inflight,
        } = reply;
        let Some(spec) = self.spec_workers.get(&worker.id).cloned() else {
            return text_response(
                StatusCode::BAD_GATEWAY,
                format!("no local_spec_ffi worker {}", worker.id),
            );
        };
        let stream = if protocol == RouteProtocol::Anthropic {
            anthropic_stream
        } else {
            scan_request(body)
                .ok()
                .and_then(|scan| scan.stream)
                .unwrap_or(false)
        };
        if stream {
            let (tx, rx) = mpsc::channel::<Bytes>(16);
            let body = body.clone();
            tokio::task::spawn_blocking(move || {
                let result = spec.stream_sse(&body, |chunk| {
                    let _ = tx.blocking_send(Bytes::from(chunk));
                });
                if let Err(err) = result {
                    let _ = tx.blocking_send(Bytes::from(format!(
                        "data: {{\"error\":\"{}\"}}\n\n",
                        err.to_string().replace('"', "'")
                    )));
                }
            });
            let spec_body = SpecStreamBody {
                rx,
                _lease: lease,
                _inflight: inflight,
            }
            .boxed();
            let body = if protocol == RouteProtocol::Anthropic {
                AnthropicTranslateBody {
                    inner: spec_body,
                    translator: AnthropicSseTranslator::new(model),
                    pending: std::collections::VecDeque::new(),
                    inner_done: false,
                }
                .boxed()
            } else {
                spec_body
            };
            let mut response = Response::builder()
                .status(StatusCode::OK)
                .header(http::header::CONTENT_TYPE, "text/event-stream")
                .body(body)
                .expect("spec stream");
            stamp_loom_headers(response.headers_mut(), worker.device_header(), fallback);
            response
        } else {
            let _lease = lease;
            let _inflight = inflight;
            let body = body.clone();
            match tokio::task::spawn_blocking(move || spec.complete_json(&body)).await {
                Ok(Ok(json)) => {
                    let payload = if protocol == RouteProtocol::Anthropic {
                        crate::anthropic::response_to_anthropic(&json, model)
                    } else {
                        Bytes::from(json)
                    };
                    let mut response = bytes_response(StatusCode::OK, "application/json", payload);
                    stamp_loom_headers(response.headers_mut(), worker.device_header(), fallback);
                    response
                }
                Ok(Err(err)) => text_response(StatusCode::BAD_GATEWAY, err.to_string()),
                Err(err) => text_response(StatusCode::BAD_GATEWAY, err.to_string()),
            }
        }
    }

    fn wrap_upstream(
        &self,
        upstream: Response<Incoming>,
        stamp_device: bool,
        device: &str,
        fallback: &str,
        lease: Option<OwnedLease>,
        inflight: InflightGuard,
    ) -> Response<ResponseBody> {
        let (mut parts, body) = upstream.into_parts();
        if stamp_device {
            stamp_loom_headers(&mut parts.headers, device, fallback);
        }
        let observe = SseObserveBody {
            inner: body,
            scanner: SseScanner::with_capacity(8192),
            metrics: Arc::clone(&self.metrics),
            _lease: lease,
            _inflight: inflight,
        };
        Response::from_parts(parts, observe.boxed())
    }

    async fn wrap_anthropic(
        &self,
        upstream: Response<Incoming>,
        device: &str,
        reply: SpecReply<'_>,
    ) -> Response<ResponseBody> {
        let SpecReply {
            anthropic_stream: stream,
            model,
            fallback,
            lease,
            inflight,
            ..
        } = reply;
        let (mut parts, body) = upstream.into_parts();
        stamp_loom_headers(&mut parts.headers, device, fallback);
        parts.headers.remove(http::header::CONTENT_LENGTH);
        parts.headers.remove(http::header::TRANSFER_ENCODING);
        if stream {
            parts.headers.insert(
                http::header::CONTENT_TYPE,
                http::HeaderValue::from_static("text/event-stream"),
            );
            let translated = AnthropicTranslateBody {
                inner: body,
                translator: AnthropicSseTranslator::new(model),
                pending: std::collections::VecDeque::new(),
                inner_done: false,
            };
            let held = HoldGuardsBody {
                inner: translated,
                _lease: lease,
                _inflight: inflight,
            };
            return Response::from_parts(parts, held.boxed());
        }
        let _lease = lease;
        let _inflight = inflight;
        let collected = match body.collect().await {
            Ok(buf) => buf.to_bytes(),
            Err(err) => return backend_error(BackendError::Request(err.to_string())),
        };
        let translated = response_to_anthropic(&collected, model);
        parts.headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("application/json"),
        );
        bytes_response_from(parts, translated)
    }
}

struct AnthropicTranslateBody<B> {
    inner: B,
    translator: AnthropicSseTranslator,
    pending: std::collections::VecDeque<Bytes>,
    inner_done: bool,
}

impl<B> hyper::body::Body for AnthropicTranslateBody<B>
where
    B: hyper::body::Body<Data = Bytes> + Unpin,
    B::Error: Into<BoxError>,
{
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<hyper::body::Frame<Self::Data>, Self::Error>>> {
        loop {
            if let Some(chunk) = self.pending.pop_front() {
                return Poll::Ready(Some(Ok(hyper::body::Frame::data(chunk))));
            }
            if self.inner_done {
                return Poll::Ready(None);
            }
            match Pin::new(&mut self.inner).poll_frame(cx) {
                Poll::Ready(Some(Ok(frame))) => {
                    if let Some(data) = frame.data_ref() {
                        let translated = self.translator.push(data);
                        if !translated.is_empty() {
                            self.pending.push_back(Bytes::from(translated));
                        }
                    }
                }
                Poll::Ready(Some(Err(err))) => return Poll::Ready(Some(Err(err.into()))),
                Poll::Ready(None) => {
                    let translated = self.translator.finish();
                    self.inner_done = true;
                    if !translated.is_empty() {
                        self.pending.push_back(Bytes::from(translated));
                    }
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

struct HoldGuardsBody<B> {
    inner: B,
    _lease: Option<OwnedLease>,
    _inflight: InflightGuard,
}

impl<B> hyper::body::Body for HoldGuardsBody<B>
where
    B: hyper::body::Body<Data = Bytes, Error = BoxError> + Unpin,
{
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<hyper::body::Frame<Self::Data>, Self::Error>>> {
        Pin::new(&mut self.inner).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        self.inner.size_hint()
    }
}

struct SseObserveBody {
    inner: Incoming,
    scanner: SseScanner,
    metrics: Arc<Metrics>,
    _lease: Option<OwnedLease>,
    _inflight: InflightGuard,
}

impl hyper::body::Body for SseObserveBody {
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<hyper::body::Frame<Self::Data>, Self::Error>>> {
        let start = self.metrics.now();
        match Pin::new(&mut self.inner).poll_frame(cx) {
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    self.scanner.push(data, |_| {});
                    self.metrics.observe_cache_bytes(data);
                    self.metrics.record_sse_chunk(start);
                }
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Ready(Some(Err(err))) => Poll::Ready(Some(Err(Box::new(err)))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        self.inner.size_hint()
    }
}

async fn read_body(mut body: Incoming, slabs: &SlabPool) -> Result<Bytes, BackendError> {
    let mut slab = slabs.checkout();
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(|err| BackendError::Request(err.to_string()))?;
        if let Some(data) = frame.data_ref() {
            slab.extend_from_slice(data);
        }
    }
    let out = slab.split().freeze();
    slabs.checkin(slab);
    Ok(out)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AutorouterTier {
    Trivial,
    Standard,
    High,
}

fn latest_turn(body: &[u8]) -> String {
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(body) else {
        return String::from_utf8_lossy(&body[..body.len().min(512)]).into_owned();
    };
    if let Some(messages) = value
        .get("messages")
        .and_then(|messages| messages.as_array())
    {
        for message in messages.iter().rev() {
            if message.get("role").and_then(|role| role.as_str()) == Some("user")
                && let Some(content) = message.get("content").and_then(|content| content.as_str())
            {
                return content.chars().take(512).collect();
            }
        }
    }
    String::from_utf8_lossy(&body[..body.len().min(512)]).into_owned()
}

fn parse_autorouter_tier(response: &[u8]) -> AutorouterTier {
    let text = String::from_utf8_lossy(response).to_ascii_lowercase();
    if let Ok(value) = serde_json::from_slice::<serde_json::Value>(response) {
        let choice = value
            .pointer("/answers/tier/choice")
            .or_else(|| value.pointer("/answers/tier"))
            .or_else(|| value.pointer("/tier"))
            .and_then(|item| {
                item.as_str().map(str::to_string).or_else(|| {
                    item.get("choice")
                        .and_then(|choice| choice.as_str())
                        .map(str::to_string)
                })
            })
            .unwrap_or_default()
            .to_ascii_lowercase();
        let score = value
            .pointer("/answers/complexity/score")
            .or_else(|| value.pointer("/answers/complexity"))
            .and_then(|item| {
                item.as_f64()
                    .or_else(|| item.get("score").and_then(|score| score.as_f64()))
            });
        if choice.contains("trivial") {
            return AutorouterTier::Trivial;
        }
        if choice.contains("high") || score.is_some_and(|score| score >= 0.75) {
            return AutorouterTier::High;
        }
        if choice.contains("standard") {
            return AutorouterTier::Standard;
        }
    }
    if text.contains("trivial") {
        AutorouterTier::Trivial
    } else if text.contains("high") {
        AutorouterTier::High
    } else {
        AutorouterTier::Standard
    }
}

fn loop_turns(body: &[u8]) -> Vec<[u8; 32]> {
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(body) else {
        return Vec::new();
    };
    let Some(messages) = value
        .get("messages")
        .and_then(|messages| messages.as_array())
    else {
        return Vec::new();
    };
    let mut turns = Vec::new();
    for message in messages {
        let role = message
            .get("role")
            .and_then(|role| role.as_str())
            .unwrap_or("");
        let content = message
            .get("content")
            .and_then(|content| content.as_str())
            .unwrap_or("");
        let tool_error = role == "tool"
            && (content.contains("error")
                || content.contains("Error")
                || message.get("is_error").and_then(|flag| flag.as_bool()) == Some(true));
        if role == "assistant" || tool_error {
            turns.push(hash_turn(role, content));
        }
    }
    turns
}

fn inject_loop_hint(body: &Bytes) -> Bytes {
    let Ok(mut value) = serde_json::from_slice::<serde_json::Value>(body) else {
        return body.clone();
    };
    let hint = serde_json::json!({
        "role": "system",
        "content": "loom stuck-loop: the last turns repeated. Change approach and do not retry the same tool call."
    });
    if let Some(messages) = value
        .get_mut("messages")
        .and_then(|messages| messages.as_array_mut())
    {
        messages.insert(0, hint);
    }
    serde_json::to_vec(&value)
        .map(Bytes::from)
        .unwrap_or_else(|_| body.clone())
}

fn notify_stuck_loop(session: &str) {
    let text = format!("loom stuck loop on session {session}");
    let _ = std::process::Command::new("hyprctl")
        .args(["notify", "1", "3000", "0", &text])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

fn coalesce_kind(path: &str, protocol: RouteProtocol) -> Option<CoalesceKind> {
    if path == "/v1/embeddings" {
        Some(CoalesceKind::Embeddings)
    } else if protocol == RouteProtocol::Systemone || path == "/v1/systemone" {
        Some(CoalesceKind::Systemone)
    } else {
        None
    }
}

fn is_ai_bus_path(path: &str) -> bool {
    matches!(
        path,
        "/v1/embeddings" | "/v1/rerank" | "/v1/audio/transcriptions"
    )
}

fn missing_ai_bus_route(config: &Config, path: &str) -> bool {
    if !matches!(path, "/v1/rerank" | "/v1/audio/transcriptions") {
        return false;
    }
    !config.route.iter().any(|route| {
        route.match_path.as_deref() == Some(path)
            || route
                .match_path_prefix
                .as_deref()
                .is_some_and(|prefix| path.starts_with(prefix))
    })
}

fn stamp_stuck_loop(response: &mut Response<ResponseBody>, policy: &str) {
    if let Ok(value) = http::HeaderValue::from_str(policy) {
        response
            .headers_mut()
            .insert(http::HeaderName::from_static("x-loom-stuck-loop"), value);
    }
}

fn rewrite_model(body: &Bytes, model: &str) -> Bytes {
    let Ok(scan) = scan_request(body) else {
        return body.clone();
    };
    let Some(span) = scan.model else {
        return body.clone();
    };
    let mut out = Vec::with_capacity(body.len() + model.len());
    out.extend_from_slice(&body[..span.start]);
    out.extend_from_slice(model.as_bytes());
    out.extend_from_slice(&body[span.end..]);
    Bytes::from(out)
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|value| value.to_str().ok())
}

fn header_pairs(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|value| (name.as_str().to_string(), value.to_string()))
        })
        .collect()
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

pub fn text_response(status: StatusCode, body: impl Into<String>) -> Response<ResponseBody> {
    let body = Full::new(Bytes::from(body.into()))
        .map_err(|never: Infallible| match never {})
        .boxed();
    Response::builder()
        .status(status)
        .header(http::header::CONTENT_TYPE, "text/plain; charset=utf-8")
        .body(body)
        .expect("response")
}

fn stamped_text(
    status: StatusCode,
    body: &str,
    device: &str,
    fallback: &str,
) -> Response<ResponseBody> {
    let mut response = text_response(status, body);
    stamp_loom_headers(response.headers_mut(), device, fallback);
    response
}

pub fn bytes_response(
    status: StatusCode,
    content_type: &'static str,
    body: Bytes,
) -> Response<ResponseBody> {
    let body = Full::new(body)
        .map_err(|never: Infallible| match never {})
        .boxed();
    Response::builder()
        .status(status)
        .header(http::header::CONTENT_TYPE, content_type)
        .body(body)
        .expect("response")
}

fn bytes_response_from(parts: http::response::Parts, body: Bytes) -> Response<ResponseBody> {
    let body = Full::new(body)
        .map_err(|never: Infallible| match never {})
        .boxed();
    Response::from_parts(parts, body)
}

fn backend_error(err: BackendError) -> Response<ResponseBody> {
    text_response(StatusCode::BAD_GATEWAY, err.to_string())
}

fn supervisor_error(err: SupervisorError) -> Response<ResponseBody> {
    let status = match err {
        SupervisorError::NotLoadable { .. } => StatusCode::SERVICE_UNAVAILABLE,
        SupervisorError::UnknownWorker(_) => StatusCode::NOT_FOUND,
        SupervisorError::Start(_) | SupervisorError::HealthTimeout { .. } => {
            StatusCode::BAD_GATEWAY
        }
    };
    text_response(status, err.to_string())
}

struct SpecStreamBody {
    rx: mpsc::Receiver<Bytes>,
    _lease: Option<OwnedLease>,
    _inflight: InflightGuard,
}

impl hyper::body::Body for SpecStreamBody {
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<hyper::body::Frame<Self::Data>, Self::Error>>> {
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(chunk)) => Poll::Ready(Some(Ok(hyper::body::Frame::data(chunk)))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}
