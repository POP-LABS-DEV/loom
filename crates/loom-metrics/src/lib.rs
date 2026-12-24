//! In-process metrics for the router hot path.

use hdrhistogram::Histogram;
use quanta::Clock;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

pub struct Metrics {
    clock: Clock,
    requests: AtomicU64,
    sse_chunks: AtomicU64,
    systemone: AtomicU64,
    stuck_loop: AtomicU64,
    ingress_us: Mutex<Histogram<u64>>,
    sse_us: Mutex<Histogram<u64>>,
    systemone_us: Mutex<Histogram<u64>>,
    spill_restore_ms: Mutex<Histogram<u64>>,
    prewarm_restore_ms: Mutex<Histogram<u64>>,
    autorouter_ms: Mutex<Histogram<u64>>,
    npu_handoff_ms: Mutex<Histogram<u64>>,
    canonicalize_us: Mutex<Histogram<u64>>,
    prompt_tokens: AtomicU64,
    cached_tokens: AtomicU64,
    memory_stage: AtomicU8,
}

impl Metrics {
    pub fn new() -> Self {
        Self {
            clock: Clock::new(),
            requests: AtomicU64::new(0),
            sse_chunks: AtomicU64::new(0),
            systemone: AtomicU64::new(0),
            stuck_loop: AtomicU64::new(0),
            ingress_us: Mutex::new(Histogram::new(3).expect("ingress histogram")),
            sse_us: Mutex::new(Histogram::new(3).expect("sse histogram")),
            systemone_us: Mutex::new(Histogram::new(3).expect("systemone histogram")),
            spill_restore_ms: Mutex::new(Histogram::new(3).expect("spill histogram")),
            prewarm_restore_ms: Mutex::new(Histogram::new(3).expect("prewarm histogram")),
            autorouter_ms: Mutex::new(Histogram::new(3).expect("autorouter histogram")),
            npu_handoff_ms: Mutex::new(Histogram::new(3).expect("handoff histogram")),
            canonicalize_us: Mutex::new(Histogram::new(3).expect("canonicalize histogram")),
            prompt_tokens: AtomicU64::new(0),
            cached_tokens: AtomicU64::new(0),
            memory_stage: AtomicU8::new(0),
        }
    }

    pub fn now(&self) -> u64 {
        self.clock.raw()
    }

    pub fn record_ingress(&self, start_raw: u64) {
        self.requests.fetch_add(1, Ordering::Relaxed);
        let us = self.clock.delta(start_raw, self.clock.raw()).as_micros() as u64;
        let _ = self
            .ingress_us
            .lock()
            .expect("ingress histogram")
            .record(us.max(1));
    }

    pub fn record_sse_chunk(&self, start_raw: u64) {
        self.sse_chunks.fetch_add(1, Ordering::Relaxed);
        let us = self.clock.delta(start_raw, self.clock.raw()).as_micros() as u64;
        let _ = self.sse_us.lock().expect("sse histogram").record(us.max(1));
    }

    pub fn record_systemone(&self) {
        self.systemone.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_systemone_route(&self, start_raw: u64) {
        self.record_systemone();
        let us = self.clock.delta(start_raw, self.clock.raw()).as_micros() as u64;
        let _ = self
            .systemone_us
            .lock()
            .expect("systemone histogram")
            .record(us.max(1));
    }

    pub fn record_spill_restore_ms(&self, start_raw: u64) {
        let ms = self.clock.delta(start_raw, self.clock.raw()).as_millis() as u64;
        let _ = self
            .spill_restore_ms
            .lock()
            .expect("spill histogram")
            .record(ms.max(1));
    }

    pub fn record_prewarm_restore_ms(&self, start_raw: u64) {
        let ms = self.clock.delta(start_raw, self.clock.raw()).as_millis() as u64;
        let _ = self
            .prewarm_restore_ms
            .lock()
            .expect("prewarm histogram")
            .record(ms.max(1));
    }

    pub fn record_stuck_loop(&self) {
        self.stuck_loop.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_autorouter_ms(&self, start_raw: u64) {
        let ms = self.clock.delta(start_raw, self.clock.raw()).as_millis() as u64;
        let _ = self
            .autorouter_ms
            .lock()
            .expect("autorouter histogram")
            .record(ms.max(1));
    }

    pub fn record_canonicalize_us(&self, start_raw: u64) {
        let us = self.clock.delta(start_raw, self.clock.raw()).as_micros() as u64;
        let _ = self
            .canonicalize_us
            .lock()
            .expect("canonicalize histogram")
            .record(us.max(1));
    }

    pub fn record_npu_handoff_ms(&self, ms: u64) {
        let _ = self
            .npu_handoff_ms
            .lock()
            .expect("handoff histogram")
            .record(ms.max(1));
    }

    pub fn set_memory_stage(&self, stage: u8) {
        self.memory_stage.store(stage, Ordering::Relaxed);
    }

    pub fn memory_stage(&self) -> u8 {
        self.memory_stage.load(Ordering::Relaxed)
    }

    pub fn observe_cache_bytes(&self, buf: &[u8]) {
        if let Some((cached, prompt)) = parse_cache_stats(buf) {
            self.cached_tokens.fetch_add(cached, Ordering::Relaxed);
            self.prompt_tokens.fetch_add(prompt, Ordering::Relaxed);
        }
    }

    pub fn kv_cache_hit_ratio(&self) -> f64 {
        let prompt = self.prompt_tokens.load(Ordering::Relaxed);
        if prompt == 0 {
            0.0
        } else {
            self.cached_tokens.load(Ordering::Relaxed) as f64 / prompt as f64
        }
    }

    pub fn prometheus(&self) -> String {
        let ingress = self.ingress_us.lock().expect("ingress histogram");
        let sse = self.sse_us.lock().expect("sse histogram");
        let systemone = self.systemone_us.lock().expect("systemone histogram");
        let spill = self.spill_restore_ms.lock().expect("spill histogram");
        let prewarm = self.prewarm_restore_ms.lock().expect("prewarm histogram");
        let autorouter = self.autorouter_ms.lock().expect("autorouter histogram");
        let handoff = self.npu_handoff_ms.lock().expect("handoff histogram");
        let canonicalize = self.canonicalize_us.lock().expect("canonicalize histogram");
        format!(
            "\
# TYPE loom_requests_total counter
loom_requests_total {}
# TYPE loom_sse_chunks_total counter
loom_sse_chunks_total {}
# TYPE loom_systemone_requests_total counter
loom_systemone_requests_total {}
# TYPE loom_stuck_loop_total counter
loom_stuck_loop_total {}
# TYPE router_ingress_us summary
router_ingress_us{{quantile=\"0.99\"}} {}
router_ingress_us_sum {}
router_ingress_us_count {}
# TYPE sse_passthrough_us summary
sse_passthrough_us{{quantile=\"0.99\"}} {}
sse_passthrough_us_sum {}
sse_passthrough_us_count {}
# TYPE systemone_route_us summary
systemone_route_us{{quantile=\"0.99\"}} {}
# TYPE spill_restore_ms summary
spill_restore_ms{{quantile=\"0.99\"}} {}
# TYPE prewarm_restore_ms summary
prewarm_restore_ms{{quantile=\"0.99\"}} {}
# TYPE autorouter_ms summary
autorouter_ms{{quantile=\"0.99\"}} {}
# TYPE npu_lease_handoff_ms summary
npu_lease_handoff_ms{{quantile=\"0.99\"}} {}
# TYPE canonicalize_us summary
canonicalize_us{{quantile=\"0.99\"}} {}
# TYPE kv_cache_hit_ratio gauge
kv_cache_hit_ratio {}
# TYPE loom_prompt_tokens_total counter
loom_prompt_tokens_total {}
# TYPE loom_cached_tokens_total counter
loom_cached_tokens_total {}
# TYPE loom_memory_pressure_stage gauge
loom_memory_pressure_stage {}
",
            self.requests.load(Ordering::Relaxed),
            self.sse_chunks.load(Ordering::Relaxed),
            self.systemone.load(Ordering::Relaxed),
            self.stuck_loop.load(Ordering::Relaxed),
            ingress.value_at_quantile(0.99),
            ingress.mean() * ingress.len() as f64,
            ingress.len(),
            sse.value_at_quantile(0.99),
            sse.mean() * sse.len() as f64,
            sse.len(),
            systemone.value_at_quantile(0.99),
            spill.value_at_quantile(0.99),
            prewarm.value_at_quantile(0.99),
            autorouter.value_at_quantile(0.99),
            handoff.value_at_quantile(0.99),
            canonicalize.value_at_quantile(0.99),
            self.kv_cache_hit_ratio(),
            self.prompt_tokens.load(Ordering::Relaxed),
            self.cached_tokens.load(Ordering::Relaxed),
            self.memory_stage.load(Ordering::Relaxed),
        )
    }
}

fn parse_cache_stats(buf: &[u8]) -> Option<(u64, u64)> {
    let cache_n = find_u64_field(buf, b"\"cache_n\":")?;
    let prompt_n = find_u64_field(buf, b"\"prompt_n\":")?;
    Some((cache_n, cache_n.saturating_add(prompt_n)))
}

fn find_u64_field(buf: &[u8], key: &[u8]) -> Option<u64> {
    let pos = buf.windows(key.len()).position(|window| window == key)?;
    let mut idx = pos + key.len();
    while idx < buf.len() && buf[idx].is_ascii_whitespace() {
        idx += 1;
    }
    let start = idx;
    while idx < buf.len() && buf[idx].is_ascii_digit() {
        idx += 1;
    }
    if start == idx {
        return None;
    }
    std::str::from_utf8(&buf[start..idx]).ok()?.parse().ok()
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}
