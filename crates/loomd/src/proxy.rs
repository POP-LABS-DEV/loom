use crate::anthropic::{openai_sse_to_anthropic, request_to_openai, response_to_anthropic};
use crate::memguard::MemGuard;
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
    WorkerConfig, match_route,
};
use loom_metrics::Metrics;
use loom_radix::{AssignRequest, SlotPlan, SlotScheduler, SpillSettings, estimate_tokens};
use loom_wire::{SlabPool, SseScanner, plan_splice, scan_request};
use std::collections::HashMap;
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{SystemTime, UNIX_EPOCH};
use tracing::warn;

pub type BoxError = Box<dyn std::error::Error + Send + Sync>;
pub type ResponseBody = http_body_util::combinators::BoxBody<Bytes, BoxError>;

pub struct Proxy {
    pub client: HttpClient,
    pub slabs: Arc<SlabPool>,
    pub metrics: Arc<Metrics>,
    pub schedulers: Arc<Mutex<HashMap<String, SlotScheduler>>>,
    pub config: Config,
    pub policy: ClassifyPolicy,
    pub arbiter: Option<Arc<NpuLeaseManager>>,
    pub memguard: Option<Arc<MemGuard>>,
}

impl Proxy {
    pub async fn dispatch(&self, req: Request<Incoming>) -> Response<ResponseBody> {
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
        let Some(mut decision) = match_route(&self.config, &facts) else {
            return text_response(StatusCode::BAD_GATEWAY, "no matching route");
        };

        if decision.systemone_classify
            && let Some(switched) = self.classify_with_systemone(&body).await
        {
            decision.target_worker = switched;
        }

        let mut fallback_reason = "none";
        let mut worker_id = decision.target_worker.clone();
        let worker = match self.config.worker(&worker_id) {
            Ok(worker) => worker.clone(),
            Err(err) => return text_response(StatusCode::BAD_GATEWAY, err.to_string()),
        };

        let mut lease = None;
        if worker.needs_npu()
            && let Some(arbiter) = self.arbiter.as_ref()
            && arbiter.enabled()
        {
            let priority = if decision.respect_priority_header {
                header_str(&headers, &self.config.headers.priority)
                    .map(NpuPriority::parse_header)
                    .unwrap_or(NpuPriority::Interactive)
            } else {
                NpuPriority::Interactive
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

        let worker = match self.config.worker(&worker_id) {
            Ok(worker) => worker.clone(),
            Err(err) => return text_response(StatusCode::BAD_GATEWAY, err.to_string()),
        };

        let mut upstream_body = body.clone();
        let mut upstream_path = path_and_query.clone();
        let mut anthropic_stream = false;
        let model_name = model.unwrap_or("loom").to_string();
        if decision.protocol == RouteProtocol::Anthropic {
            match request_to_openai(&body) {
                Ok((translated, stream)) => {
                    upstream_body = translated;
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

        if decision.protocol == RouteProtocol::Systemone {
            self.metrics.record_systemone_route(start);
        }
        self.metrics.record_ingress(start);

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
                if decision.protocol == RouteProtocol::Anthropic {
                    self.wrap_anthropic(
                        upstream,
                        worker.device_header(),
                        fallback_reason,
                        anthropic_stream,
                        &model_name,
                        lease,
                    )
                    .await
                } else {
                    self.wrap_upstream(
                        upstream,
                        true,
                        worker.device_header(),
                        fallback_reason,
                        lease,
                    )
                }
            }
            Err(err) => backend_error(err),
        }
    }

    async fn classify_with_systemone(&self, body: &Bytes) -> Option<String> {
        let worker = self.config.systemone_worker().ok()?;
        let snippet = String::from_utf8_lossy(&body[..body.len().min(512)]);
        let payload = serde_json::json!({
            "state": snippet,
            "questions": {
                "route": {
                    "type": "noul",
                    "instructions": "trivial_subagent vs standard_code vs deep_reasoning"
                }
            }
        });
        let bytes = serde_json::to_vec(&payload).ok()?;
        let (_status, response) =
            post_path(&self.client, worker, "/v1/systemone", Bytes::from(bytes))
                .await
                .ok()?;
        let text = String::from_utf8_lossy(&response);
        if text.contains("trivial_subagent") {
            self.config
                .route
                .iter()
                .find(|route| route.systemone_classify.unwrap_or(false))
                .and_then(|route| route.fallback_worker.clone())
        } else {
            None
        }
    }

    async fn pin_slots(
        &self,
        worker: &WorkerConfig,
        decision: &RouteDecision,
        headers: &HeaderMap,
        body: &Bytes,
        scan: &loom_wire::Scan,
    ) -> Result<u32, String> {
        let session = header_str(headers, &self.config.headers.session).map(str::to_string);
        let lane = header_str(headers, &self.config.headers.lane).map(str::to_string);
        let spill = self.config.spill.as_ref().map(|cfg| SpillSettings {
            min_tokens_to_spill: cfg.min_tokens_to_spill,
        });
        if let Some(dir) = worker.save_path(self.config.spill.as_ref()) {
            let _ = std::fs::create_dir_all(dir);
        }
        for _ in 0..6 {
            let plan = {
                let mut map = self.schedulers.lock().expect("schedulers");
                let sched = map
                    .get_mut(&worker.id)
                    .ok_or_else(|| format!("no scheduler for {}", worker.id))?;
                sched.plan(
                    AssignRequest {
                        system: scan.system.map(|span| span.slice(body)),
                        messages: scan.messages.map(|span| span.slice(body)),
                        max_tokens: scan.max_tokens,
                        client_slot: scan.id_slot,
                        session: session.as_deref(),
                        lane: lane.as_deref(),
                        default_class: decision.slot_class.unwrap_or(SlotClass::Primary),
                        route_class: decision.slot_class,
                        policy: self.policy.clone(),
                        checkpoint_name: None,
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
                SlotPlan::Restore { slot, filename } => {
                    let started = self.metrics.now();
                    restore_slot(&self.client, worker, slot.0, &filename)
                        .await
                        .map_err(|err| err.to_string())?;
                    self.metrics.record_spill_restore_ms(started);
                    let mut map = self.schedulers.lock().expect("schedulers");
                    if let Some(sched) = map.get_mut(&worker.id) {
                        sched.mark_restored(
                            slot,
                            &filename,
                            decision.slot_class.unwrap_or(SlotClass::Primary),
                            now_ns(),
                        );
                    }
                }
            }
        }
        Err("slot plan did not settle".to_string())
    }

    fn wrap_upstream(
        &self,
        upstream: Response<Incoming>,
        stamp_device: bool,
        device: &str,
        fallback: &str,
        lease: Option<OwnedLease>,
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
        };
        Response::from_parts(parts, observe.boxed())
    }

    async fn wrap_anthropic(
        &self,
        upstream: Response<Incoming>,
        device: &str,
        fallback: &str,
        stream: bool,
        model: &str,
        _lease: Option<OwnedLease>,
    ) -> Response<ResponseBody> {
        let (mut parts, body) = upstream.into_parts();
        stamp_loom_headers(&mut parts.headers, device, fallback);
        parts.headers.remove(http::header::CONTENT_LENGTH);
        parts.headers.remove(http::header::TRANSFER_ENCODING);
        let collected = match body.collect().await {
            Ok(buf) => buf.to_bytes(),
            Err(err) => return backend_error(BackendError::Request(err.to_string())),
        };
        if stream {
            let translated = openai_sse_to_anthropic(&collected, model);
            parts.headers.insert(
                http::header::CONTENT_TYPE,
                http::HeaderValue::from_static("text/event-stream"),
            );
            bytes_response_from(parts, translated)
        } else {
            let translated = response_to_anthropic(&collected, model);
            parts.headers.insert(
                http::header::CONTENT_TYPE,
                http::HeaderValue::from_static("application/json"),
            );
            bytes_response_from(parts, translated)
        }
    }
}

struct SseObserveBody {
    inner: Incoming,
    scanner: SseScanner,
    metrics: Arc<Metrics>,
    _lease: Option<OwnedLease>,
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
