# `loom` — Zero-Alloc Prefix-Aware Rust Inference Router & NPU Arbiter

`loom` is a stripped-down, zero-allocation Rust inference router and local NPU arbitrator designed for AI coding and desktop automation workflows on heterogeneous unified-memory hardware (such as a Strix Halo Ryzen AI MAX+ 395 with XDNA 2 NPU $+$ Radeon 8060S iGPU $+$ $128\text{ GB}$ RAM). It sits on `127.0.0.1:8080` and `/run/loom/loom.sock` between local consumers—coding agents (`agy` / Antigravity CLI, `OpenCode CLI`, Cursor, Claude-compatible harnesses, MCP tools) and always-on desktop daemons (`fs-guard`, `file-golem`, Voxtype)—and local inference backends (`llama-server`, in-process `libllama` $+$ `libggml-xdna.so` speculative workers, and `flm serve` SystemOne sidecars).

---

## 1. Problem Statement & Daily Workflow Pain

Local agentic coding and desktop automation hammer heterogeneous NPU $+$ iGPU hardware with three competing, asymmetric workloads:

1. **Primary coding session:** Holds a massive **$40\text{k}\text{--}100\text{k}$ token** KV cache representing the system prompt, repo context, tool definitions, and multi-turn edit history.
2. **Ephemeral subagents:** Background bursts (`explore`, `title`, `summary`, `compaction`, commit-message generation, embeddings) with different system prompts or truncated prefixes.
3. **Concurrent NPU consumers:** Always-on SystemOne daemons (`file-golem`, `fs-guard` pre-tool command checks, screenshot routing) running `d1-omni` on `flm serve` compete for `/dev/accel/accel0` against `libggml-xdna.so` speculative drafting and Voxtype Whisper encoding.

### Why Default `llama-server` & Existing Proxies Fall Short

* **KV-cache thrashing:** `llama-server`'s built-in Longest Common Prefix (LCP) slot allocator frequently assigns a subagent or branched turn onto the primary session's slot, evicting $50\text{k}+$ tokens of KV state and forcing **two full re-prefills** when control returns to the main loop.
* **Lifecycle proxies are blind to KV locality:** Tools like `llama-swap` handle loading/unloading model processes well, but do not perform prefix-radix slot pinning, protected slot classes, automatic NVMe/`tmpfs` `/slots` cold-spill checkpointing, or cross-device speculative draft/verify orchestration.
* **XRT `/dev/accel/accel0` context contention:** Under Linux `amdxdna` $+$ XRT `2.25.0`, two processes can share the $6 \times 8$ AIE2P tile array only when loading the **same `.xclbin` UUID**. Loading a different `.xclbin` (e.g., `libggml-xdna.so` starting a speculative draft while `flm serve` holds an active `d1-omni` context) fails with `-EBUSY`. Without a central lease arbiter, background daemons and interactive coding constantly collide.
* **DOM allocation tax:** Typical HTTP LLM proxies deserialize an entire $60\text{k}$-token JSON request into a `serde_json::Value` tree just to inspect `"model"` or inject routing metadata, and re-serialize every incoming SSE token chunk—adding avoidable allocator jitter and tail latency.

---

## 2. System Architecture

```text
  Coding Agents (agy, OpenCode, IDE)     Desktop & Security Daemons
  - OpenAI /v1/chat/completions          - fs-guard (P3.3 pre-tool firewall)
  - OpenAI /v1/responses                 - file-golem (P3.5 FS organizer)
  - Anthropic /v1/messages               - Voxtype / Screenshot router
                 |                                      |
                 +------------------+-------------------+
                                    | (127.0.0.1:8080 or /run/loom/loom.sock)
                                    v
  +------------------------------------------------------------------------+
  |                           loomd (Rust Daemon)                          |
  |                                                                        |
  |  +------------------+   +--------------------+   +------------------+  |
  |  | loom-wire        |-->| loom-radix         |-->| Policy & Slot    |  |
  |  | Zero-DOM scan +  |   | BLAKE3 chunk tree  |   | Scheduler        |  |
  |  | writev splice    |   | + protected leases |   | (LCP + spill)    |  |
  |  +--------+---------+   +--------------------+   +--------+---------+  |
  |           |                                               |            |
  |           | (/v1/systemone & XDNA0 leases)                |            |
  |           v                                               v            |
  |  +---------------------------------+   +----------------------------+  |
  |  | loom-arbiter (NpuLeaseManager)  |   | Zero-Alloc SSE Passthrough |  |
  |  | - P0 realtime / P1 interactive  |   | Pooled BytesMut slabs +    |  |
  |  |   / P2 background priority Q    |   | memchr2 frame scanner      |  |
  |  | - XRT .xclbin release & handoff |   +-------------+--------------+  |
  |  | - AC/Battery fallback policy    |                 |                 |
  |  +--------+-------------------+----+                 |                 |
  +-----------|-------------------|----------------------|-----------------+
              |                   |                      |
              v                   v                      v
  +-------------------+ +--------------------+ +-------------------------+
  | SystemOne Pool    | | In-Process Hybrid  | | Primary GPU Pool        |
  | - flm serve       | | Speculative Worker | | llama-server            |
  |   (XDNA0 d1-omni) | | (libllama FFI:     | | (ROCm0 / Vulkan0)       |
  | - Vulkan0 / remote| |  XDNA0 draft +     | | --parallel N, /slots    |
  |   burst fallback  | |  ROCm0/Vulkan0     | | (31B-70B models)        |
  |   (kev-4b / d1)   | |  target verify)    | |                         |
  +-------------------+ +--------------------+ +-------------------------+
```

---

## 3. Core Subsystems

### 3.1 Prefix-Cache Affinity & Deterministic Slot Pinning (`loom-radix`)

* **Tokenizer-Free Chunk Fingerprinting:** Running BPE tokenization inside the router couples the proxy to model vocabularies and wastes CPU. Instead, `loom` hashes normalized 256-byte chunks over the request's `system` prompt and `messages[0..k]` using SIMD-accelerated **BLAKE3** ($> 4\text{ GB/s}$ on Zen 5), producing a compact sequence of `u64` chunk hashes (`PrefixKey`) in microseconds.
* **Compressed Radix Tree:** Maps `PrefixKey` sequences to `SlotState { worker_id, slot_id, class, last_used_ns, est_tokens, checkpoint_path }`.
* **Protected Slot Reservation Classes:** Partitions `llama-server`'s `--parallel N` slots into explicit pools:
  * **Protected Primary Pool (e.g., Slots `0..1`):** Exclusively holds long-context interactive sessions ($> 8\text{k}$ estimated tokens or matching an explicit `X-Loom-Session` header). Ephemeral subagents are **never** allowed to evict a primary slot.
  * **Ephemeral Burst Pool (e.g., Slots `2..N-1`):** Serves short subagent calls, linting, and one-shot queries with aggressive LRU reuse.
* **Explicit `llama-server` Injection:** Injects `"id_slot": <int>` and `"cache_prompt": true` directly into the upstream JSON payload so `llama-server` deterministically binds the request to the chosen KV slot.
* **Bounded-Load Consistent Hashing (Multi-Worker):** When fanning out across multiple backends (e.g., local PX13 $+$ always-on personal-cloud VM / Dell T630), hashes the leading system/repo prefix onto a 128-vnode consistent ring with a bounded-load ceiling of $c = 1.25 \times \text{mean load}$ so hot prefixes stay sticky without starving burst queues.

### 3.2 Automatic NVMe / `tmpfs` Cold-Spill Slot Checkpointing

When all protected primary slots are occupied and a new long-context session arrives:

1. `loom` selects the LRU idle primary slot $s$ and issues `POST /slots/{s}?action=save` to `llama-server`, saving its KV cache to `/run/loom/slots/<prefix_hash>.bin` (backed by `tmpfs` within your $128\text{ GB}$ RAM or Gen4 NVMe when RAM is tight).
2. `loom-radix` updates that prefix leaf from `Resident(s)` to `Spilled(path)` and assigns the newly freed slot to the incoming session.
3. When the evicted session resumes on its next turn, `loom` issues `POST /slots/{s}?action=restore` before forwarding the completion—recovering $50\text{k}+$ tokens of KV cache in $\sim 100\text{--}400\text{ ms}$ instead of burning seconds on a full re-prefill.
4. Background janitor enforces a configurable byte budget (`max_spill_bytes`) using LRU eviction on checkpoint files.

### 3.3 Speculative Draft/Verify Orchestration (`loom-spec`)

Two tiers unified behind a single `Backend` trait, coordinated with `loom-arbiter` whenever `XDNA0` is required:

1. **Tier A — In-Process Tight Coupling (`loom-spec-worker`, Rust FFI over `libllama` $+$ `libggml-xdna.so`):**

   * Acquires a **`P1 interactive` NPU lease** from `loom-arbiter` before opening its `xrt::hw_context` on `XDNA0`, ensuring any idle `flm serve` context has released `/dev/accel/accel0`.
   * Loads the **draft model** ($1.7\text{B}\text{--}4\text{B}$ quantized) on `XDNA0` and the **target model** ($31\text{B}\text{--}70\text{B}$) on `ROCm0` (`hipBLASLt`) or `Vulkan0` inside a single process, sharing unified memory with zero HTTP serialization and full access to raw logits/logprobs for exact rejection sampling.
   * **Adaptive Speculation Depth $K \in [1, 16]$:** Tracks an exponentially weighted moving average (EWMA) of token acceptance rate $\alpha$ per session:

     $$
     \alpha_t = (1 - \lambda)\alpha_{t-1} + \lambda \cdot \frac{n_{\text{accepted}}}{K}
     $$

     Dynamically raises $K$ on high-predictability code edits and drops to $K = 1$ (or bypasses drafting) on high-entropy prose.
   * **Hybrid Prompt-Lookup $+$ NPU Drafting:** Pairs NPU drafts with an in-memory **suffix automaton** built over the active request's code/context buffer. For refactoring and diff edits where $60\%\text{--}80\%$ of output tokens already appear verbatim in the prompt, suffix-automaton proposals cost microseconds and zero NPU cycles.
   * Streams verified tokens over a lock-free SPSC ring directly into `loom-wire`'s HTTP SSE responder.

2. **Tier B — Heterogeneous Subagent Offload (Out-of-Process HTTP / UDS):**

   * Intercepts low-complexity agent requests (matched by model alias, `X-Loom-Lane: eco`, system-prompt/low-`max_tokens` rules, or an optional internal SystemOne complexity classifier) and dispatches them to a resident `XDNA0` sidecar or tiny model worker—leaving the 40-CU GPU's KV cache and compute queues $100\%$ untouched.
   * Manages on-demand model loading/unloading via `llama-server`'s native `/models/load` & `/models/unload` router API (or supervised process pool with a strict memory budget).

### 3.4 Zero-Allocation Streaming Hot Path (`loom-wire`)

`loom` forbids full JSON DOM parsing (`serde_json::Value`) on the hot path:

* **Request Path (Zero-Copy Scan $+$ Vectored Splice):**
  1. Read incoming HTTP body into a pooled, reusable `BytesMut` slab preallocated at startup.
  2. Run a streaming, zero-allocation byte scanner (`memchr` $+$ minimal JSON lexer state machine) to locate byte spans for `"model"`, `"stream"`, `"max_tokens"`, `"id_slot"`, and `"messages"` slices, feeding the message spans directly into `blake3::Hasher`.
  3. **Scatter-Gather (`writev`) Prefix Splice:** Locate the opening `{` of the JSON object and transmit two zero-copy `Bytes` slices upstream:
     * Slice 0 (stack-formatted via `itoa`): `{"id_slot":2,"cache_prompt":true,`
     * Slice 1 (zero-copy `Bytes::slice`): `&raw_body[open_brace + 1..]` *(If the client already specified `"id_slot"`, overwrite in-place or honor client override per policy.)*
* **Response Path (Zero-Alloc SSE Passthrough):**
  * Forward upstream `Bytes` chunks straight to the downstream socket while scanning only for `\n\n` event boundaries (`memchr2`) and final `usage` / `timings` metadata frames to update radix token counts and Prometheus counters.
* **CI Enforcement:** A dedicated integration test installs a counting `#[global_allocator]` and asserts **$0$ heap allocations per forwarded SSE chunk** after connection and slab warmup.

### 3.5 SystemOne Gateway (`/v1/systemone`) & NPU Lease Arbitration (`loom-arbiter`)

`loom` exposes a first-class `POST /v1/systemone` endpoint so desktop daemons (`file-golem`, `fs-guard`, screenshot routers) and internal prompt routing share `/dev/accel/accel0` safely alongside `libggml-xdna.so` without ever hardcoding `flm` ports or colliding on XRT hardware contexts.

#### Priority Lease Classes (`X-Loom-Priority`)

All NPU consumers declare a priority class (or acquire an explicit lease via `POST /v1/npu/lease` over `/run/loom/loom.sock`):

| Priority | Class | Typical Consumers | Arbitration & Fallback Policy |
| :--- | :--- | :--- | :--- |
| **P0** | `realtime` | Voxtype Whisper encoder (`libxdna`), voice command trigger | Preempts P2 immediately; runs on `XDNA0` or falls back to `Vulkan0` (`RADV`, $< 5\text{ ms}$ init) if P1 is mid-decode burst. |
| **P1** | `interactive` | `loom-spec` drafting (`XDNA0`), `fs-guard` pre-tool firewall (`/v1/systemone`) | Holds `XDNA0` during active coding turns. When `XDNA0` is drafting a $32\text{B}\text{--}70\text{B}$ session, concurrent `fs-guard` `/v1/systemone` calls transparently route to a warm `Vulkan0` or remote `kev-4b` fallback so zero NPU context swap occurs. |
| **P2** | `background` | `file-golem` (P3.5), screenshot router, notification triage, doc reranking | Runs on `XDNA0` (`flm serve` `d1-omni`) whenever P0/P1 are idle. When P0/P1 holds the lease, `loom-arbiter` either queues P2 (up to `max_queue_wait_ms`) or spills to `Vulkan0` on AC power. |

#### Clean XRT Context Handoff & Power-Source Policy

1. **Exclusive `.xclbin` Ownership:** `NpuLeaseManager` tracks the currently active `xclbin_owner` (`FlmSystemOne` vs. `GgmlXdnaSpec` vs. `IronWhisper`). Before transitioning owners:
   * Drain in-flight requests on the outgoing owner (bounded by `handoff_drain_ms`, default $500\text{ ms}$).
   * Trigger explicit context release (e.g., `flm` unload API / idle-TTL expiry or `ggml-xdna` context release) and verify `/dev/accel/accel0` refcount drops before granting the incoming lease.
2. **Power-Aware Fallback (`/sys/class/power_supply/AC*/online`):**
   * **On Battery (`AC == 0`):** Prefer deferring `P2 background` `/v1/systemone` jobs until `XDNA0` is free rather than waking the 8060S GPU rail ($50\text{--}65\text{ W}$ vs. $\sim 2\text{--}6\text{ W}$ on NPU).
   * **On AC Power (`AC == 1`):** Immediately spill overflowing `/v1/systemone` requests to a separate `Vulkan0` (`RADV`) worker or secondary server (`kev-4b` on ROCm) so background queues never stall.
   * **Dual-Stack Hygiene:** Never run `Vulkan0` and `ROCm0` inside the same worker process; keep lightweight SystemOne GPU fallback isolated in its own `Vulkan0` worker process (zero KFD startup overhead).
3. **Observability Headers:** Every `/v1/systemone` (and `/v1/chat/completions`) response is stamped with:
   * `X-Loom-Device: XDNA0 | Vulkan0 | ROCm0 | Remote | CPU`
   * `X-Loom-Fallback-Reason: none | npu_busy_spec | npu_busy_realtime | backend_timeout | battery_deferred`
4. **Optional System 1 $\to$ System 2 Auto-Routing:** When a chat route enables `systemone_classify = true`, `loom` can perform a single-pass `/v1/systemone` check (`trivial_subagent` vs. `standard_code` vs. `deep_reasoning`) in $\sim 50\text{--}100\text{ ms}$ to keep low-value subagent calls off the primary $70\text{B}$ GPU pool.

---

## 4. Configuration Example (`loom.toml`)

```toml
[server]
listen_tcp = "127.0.0.1:8080"
listen_uds = "/run/loom/loom.sock"
metrics_addr = "127.0.0.1:9108"
slab_pool_mb = 256

[spill]
dir = "/run/loom/slots"          # tmpfs or NVMe path
max_bytes = "16 GiB"
min_tokens_to_spill = 8192

[npu_arbiter]
enabled = true
device_path = "/dev/accel/accel0"
power_supply_glob = "/sys/class/power_supply/AC*/online"
flm_idle_unload_s = 60           # Release XRT hw_context cleanly when idle
handoff_drain_ms = 500
battery_defer_p2_ms = 30000      # Queue file-golem on battery instead of waking 8060S
ac_spill_p2_to_fallback = true   # Spill P2 SystemOne to Vulkan0/remote on AC

[[worker]]
id = "gpu-primary"
kind = "llama_server_http"
endpoint = "http://127.0.0.1:8081"
slots_total = 4
primary_slots = [0, 1]           # Protected from ephemeral subagents
ephemeral_slots = [2, 3]
models = ["qwen3-coder-32b", "deepseek-r1-70b"]

[[worker]]
id = "npu-systemone"
kind = "flm_systemone_http"
endpoint = "http://127.0.0.1:52625"
device_class = "XDNA0"
xclbin_owner = "flm"
models = ["d1-omni:600m", "d1-omni:2b", "d1:2b", "d3:0.8b"]

[[worker]]
id = "gpu-systemone-fallback"
kind = "systemone_http"
endpoint = "http://127.0.0.1:8083" # Lightweight RADV Vulkan0 or remote kev-4b server
device_class = "Vulkan0"
models = ["d1-omni:600m", "kev-4b"]

[[worker]]
id = "npu-resident"
kind = "llama_server_http"
endpoint = "http://127.0.0.1:8082"
device_class = "XDNA0"
slots_total = 2
models = ["qwen3-4b-npu", "bge-m3-embed"]

[[worker]]
id = "hybrid-spec"
kind = "local_spec_ffi"
target_model = "/models/qwen3-70b-q4.gguf"
target_device = "ROCm0"
draft_model = "/models/qwen3-4b-q4.gguf"
draft_device = "XDNA0"
xclbin_owner = "ggml-xdna"
npu_priority = "interactive"
k_min = 1
k_max = 12
enable_prompt_lookup = true

[[route]]
name = "systemone-gateway"
match_path = "/v1/systemone"
target_worker = "npu-systemone"
fallback_worker = "gpu-systemone-fallback"
respect_priority_header = true   # Uses X-Loom-Priority: realtime|interactive|background

[[route]]
name = "subagent-title-summary"
match_header = { "X-Loom-Lane" = "eco" }
max_tokens_lte = 256
target_worker = "npu-resident"
slot_class = "ephemeral"

[[route]]
name = "primary-coding"
default = true
target_worker = "gpu-primary"
slot_class = "primary"
```

---

## 5. Cargo Workspace Layout

| Crate | Responsibility | Purity / Hot-Path |
| :--- | :--- | :--- |
| `loom-core` | `PrefixKey`, `SlotId`, `WorkerId`, `SlotClass`, `NpuPriority`, `RouteDecision`, `Clock` trait | Pure |
| `loom-radix` | Compressed BLAKE3 prefix radix tree, protected-slot LRU, bounded-load consistent ring | Pure |
| `loom-wire` | Zero-alloc JSON field scanner, `writev` payload splicer, `memchr2` SSE framer, slab pool | Pure ($0$-alloc tested) |
| `loom-arbiter` | `NpuLeaseManager`, P0/P1/P2 priority queues, `.xclbin` owner handoff, AC/battery power policy | Core scheduler |
| `loom-spec` | Adaptive-$K$ speculative state machine, suffix-automaton prompt lookup, `libllama` FFI bridge | Hot-path |
| `loom-backend` | `Backend` trait: `LlamaServerHttp` (UDS/TCP $+$ `/slots` checkpointing), `FlmSystemOne`, `LocalSpecWorker`, `XdnaSidecar` | I/O |
| `loom-metrics` | `quanta` TSC timers, HDR histograms, Prometheus `/metrics` exporter | Observability |
| `loomd` | `hyper` 1.x HTTP/1.1 $+$ HTTP/2 server, OpenAI, Anthropic, `/v1/systemone`, `/v1/npu/lease`, SIGHUP reload | Binary |
| `loomctl` | CLI: `status`, `slots`, `spill-list`, `evict`, `npu`, `leases`, `replay-trace`, `bench` | Binary |

---

## 6. Observability, Benchmarks & Acceptance Targets

Every metric uses `quanta` TSC timestamps and in-process HDR histograms (3 significant digits):

| Metric | Definition | Target |
| :--- | :--- | :--- |
| `router_ingress_us` | Request body buffered $\to$ radix lookup $+$ slot selected $+$ upstream `writev` issued ($50\text{k}$-token JSON) | $< 150\ \mu\text{s}$ p99 |
| `sse_passthrough_us` | Upstream SSE chunk read $\to$ client socket write flushed | $< 20\ \mu\text{s}$ p99, $0$ heap allocs |
| `systemone_route_us` | `/v1/systemone` ingress $\to$ `loom-arbiter` lease check $\to$ upstream forward | $< 100\ \mu\text{s}$ p99 |
| `npu_lease_handoff_ms` | `flm` context release $\to$ `ggml-xdna` `xrt::hw_context` ready (and vice versa) | $< 500\text{ ms}$, $0$ `-EBUSY` errors |
| `kv_cache_hit_ratio` | Reused prompt tokens / total prompt tokens on recorded 20-turn `OpenCode` $+$ subagent trace | $> 92\%$ (vs. $< 40\%$ unrouted) |
| `ttft_p99_speedup` | Time-to-first-token on interleaved main\$+\$subagent trace vs. raw `llama-server` | $5\times\text{--}20\times$ reduction on primary turns |
| `spill_restore_ms` | `/slots?action=restore` latency for $50\text{k}$-token KV cache on `tmpfs` / NVMe | $< 400\text{ ms}$ (vs. $> 4\text{ s}$ re-prefill) |
| `spec_decode_tok_s` | Verified tok/s on $31\text{B}\text{--}70\text{B}$ target (`ROCm0`/`Vulkan0`) $+$ $1.7\text{B}\text{--}4\text{B}$ draft (`XDNA0`) | $\ge 1.3\times\text{--}2.2\times$ on code-edit bench |

---

## 7. Phased Roadmap & Upstream PR Targets

| Milestone | Scope | Acceptance Gate |
| :--- | :--- | :--- |
| **M1 (Weekend 1)** | `loom-wire` zero-alloc scanner $+$ `writev` splicer $+$ `loomd` OpenAI passthrough $+$ thin `/v1/systemone` passthrough to `flm serve` (with `X-Loom-Device` header) $+$ counting-allocator SSE test | $0$ heap allocations per SSE chunk; `router_ingress_us` $< 150\ \mu\text{s}$ p99 on $50\text{k}$-token payload; **`file-golem` and `fs-guard` unblocked immediately via `/v1/systemone`** |
| **M2 (Weekend 2)** | `loom-radix` BLAKE3 radix tree $+$ protected primary vs. ephemeral slots $+$ `id_slot` pinning $+$ `OpenCode` trace replay bench | $> 92\%$ KV cache reuse on recorded interleaved coding $+$ subagent trace |
| **M3 (Weekend 3)** | `tmpfs`/NVMe `/slots` cold-spill checkpointing $+$ `loom-arbiter` (`NpuLeaseManager`, P0/P1/P2 queues, AC/battery fallback, `loomctl npu`) $+$ Anthropic `/v1/messages` translation | Seamless spill/restore of $50\text{k}$-token session; concurrent `file-golem` $+$ `fs-guard` $+$ `flm` fallback runs with $0$ XRT `-EBUSY` failures |
| **M4 (Coupled to `ggml-xdna` P3b)** | `loom-spec` in-process FFI worker (`XDNA0` draft $+$ `ROCm0`/`Vulkan0` target) wired into `loom-arbiter` handoff $+$ adaptive $K$ $+$ suffix-automaton lookup | Measurable wall-clock tok/s speedup with greedy-match output parity while `file-golem` cleanly defers on battery or spills to `Vulkan0` on AC |

**Upstream PR Targets:** `llama.cpp` (`/slots` save/restore edge cases, `id_slot` interaction with `/v1/chat/completions`, `ggml-xdna` dynamic backend hooks), `hyper` / `bytes` zero-copy buffer ergonomics, `FastFlowLM` clean XRT hardware-context release API.