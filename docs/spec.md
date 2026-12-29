# `loom` — Zero-Alloc Prefix-Aware Rust Inference Router & NPU Arbiter

`loom` is a stripped-down, zero-allocation Rust inference router and local NPU arbitrator designed for AI coding and desktop automation workflows on heterogeneous unified-memory hardware (such as a Strix Halo Ryzen AI MAX+ 395 with XDNA 2 NPU $+$ Radeon 8060S iGPU $+$ $128\text{ GB}$ RAM). It sits on `127.0.0.1:8080` and `/run/loom/loom.sock` between local consumers—coding agents (`agy` / Antigravity CLI, `OpenCode CLI`, Cursor, Claude-compatible harnesses, MCP tools) and always-on desktop daemons (`fs-guard`, `file-golem`, Voxtype)—and local inference backends (`llama-server`, in-process `libllama` $+$ `libggml-xdna.so` speculative workers, and `flm serve` SystemOne sidecars). M6 may also send a configured remote-worker or cloud frontier request after the matching trust, scrub, and budget checks.

---

## 1. Problem Statement & Daily Workflow Pain

Local agentic coding and desktop automation hammer heterogeneous NPU $+$ iGPU hardware with three competing, asymmetric workloads:

1. **Primary coding session:** Holds a massive **$40\text{k}\text{--}100\text{k}$ token** KV cache representing the system prompt, repo context, tool definitions, and multi-turn edit history.
2. **Ephemeral subagents:** Background bursts (`explore`, `title`, `summary`, `compaction`, commit-message generation, embeddings) with different system prompts or truncated prefixes.
3. **Concurrent NPU consumers:** Always-on SystemOne daemons (`file-golem`, `fs-guard` pre-tool command checks, screenshot routing) running `d1-omni` on `flm serve` compete for `/dev/accel/accel0` against `libggml-xdna.so` speculative drafting and Voxtype Parakeet encoding.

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
  | - mammoth-1 when  | |  XDNA0 draft +     | | --parallel N, /slots    |
  |   a client names  | |  ROCm0/Vulkan0     | | (31B-70B models)        |
  |   that GPU model  | |  target verify)    | |                         |
  +-------------------+ +--------------------+ +-------------------------+
```

M1–M4 keep that layout. Later tracks add the boxes below without changing the M1/M2 hot path:

```text
  M5: canonicalize + timestamp pin (loom-wire)
      auto / auto-code local cascade (/v1/systemone + loom-arbiter)
      embeddings / rerank / audio bus + 15-25 ms coalesce
      repo prewarm snapshots + unified KV accounting
      pluggable loom-spec profiles, including standalone ngram-cache

  M6: loom-scrub + Anthropic cache_control on cloud egress only
      NetworkManager metered detect + daily cloud budget
      UPower / amdgpu hwmon / config-driven remote workers
      exact BLAKE3 response cache (+ opt-in semantic tier)
      flight-recorder ring -> SQLite/Parquet; loomctl replay

  M7: batch adapters for Colab-style credit runtimes
      submit / poll / fetch; interactive chat stays off this lane

  Always: loom-memguard inside loomd; Non-Goals keep agent loops,
          RAG, vector DBs, and MCP tool execution outside loomd.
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
| **P0** | `realtime` | Voxtype Parakeet encoder (`libxdna-parakeet`), voice command trigger | Preempts P2 immediately; runs on `XDNA0` or falls back to the ONNX encoder if P1 is mid-decode burst. Voxtype takes `POST /v1/npu/lease` as `owner=voxtype` for each live encode window. |
| **P1** | `interactive` | `loom-spec` drafting (`XDNA0`), `fs-guard` pre-tool firewall (`/v1/systemone`) | Holds `XDNA0` during active coding turns. When `XDNA0` is busy, concurrent `/v1/systemone` calls wait for the lease. Production SystemOne routes omit `fallback_worker`, so a wait that expires returns `503`. |
| **P2** | `background` | `file-golem` (P3.5), screenshot router, notification triage, doc reranking | Runs on `XDNA0` (`flm serve` `d1-omni`) whenever P0/P1 are idle, including a leftover owner with `inflight=0`. When P0/P1 holds the lease, P2 on battery defers. On AC, P2 waits for the lease and then returns `503` when no fallback is configured. |

#### Clean XRT Context Handoff & Power-Source Policy

1. **Exclusive `.xclbin` Ownership:** `NpuLeaseManager` tracks the currently active `xclbin_owner` (`FlmSystemOne` vs. `GgmlXdnaSpec` vs. `voxtype`). Before transitioning owners:
   * Drain in-flight requests on the outgoing owner (bounded by `handoff_drain_ms`, default $500\text{ ms}$).
   * Trigger explicit context release (e.g., `flm` unload API / idle-TTL expiry or `ggml-xdna` context release) and verify loom-managed `/dev/accel/accel0` holders have released before granting the incoming lease. GPU `llama-server` children that only probe the device through ROCm do not keep a leftover loom owner pinned. An idle leftover owner with `inflight=0` yields to P1 or P2 without waiting for `flm_idle_unload_s`.
2. **Power-Aware Fallback (`/sys/class/power_supply/AC*/online`):**
   * **On Battery (`AC == 0`):** Prefer deferring `P2 background` `/v1/systemone` jobs until `XDNA0` is free rather than waking the 8060S GPU rail ($50\text{--}65\text{ W}$ vs. $\sim 2\text{--}6\text{ W}$ on NPU).
   * **On AC Power (`AC == 1`):** With no `fallback_worker`, a busy NPU waits for the lease and then returns `503`. `mammoth-1` stays available when a client names it. It is not the automatic fallback.
   * **Dual-Stack Hygiene:** Never run `Vulkan0` and `ROCm0` inside the same worker process.
3. **Observability Headers:** Every `/v1/systemone` (and `/v1/chat/completions`) response is stamped with:
   * `X-Loom-Device: XDNA0 | Vulkan0 | ROCm0 | Remote | CPU`
   * `X-Loom-Fallback-Reason: none | npu_busy_spec | npu_busy_realtime | backend_timeout | battery_deferred | remote_unreachable | metered_network | cloud_budget`
4. **Optional System 1 $\to$ System 2 Auto-Routing:** When a chat route enables `systemone_classify = true`, `loom` can perform a single-pass `/v1/systemone` check (`trivial_subagent` vs. `standard_code` vs. `deep_reasoning`) in $\sim 50\text{--}100\text{ ms}$ to keep low-value subagent calls off the primary $70\text{B}$ GPU pool.

### 3.6 Unified-memory shedding (`loom-memguard`)

`loom-arbiter` is specified in §3.5. Layer 3 `loom-memguard` lives inside `loomd`, not as a separate crate. It watches PSI, `MemAvailable`, GTT usage, `/run/loom/slots`, and `ai-inference.slice` `memory.high`, then sheds on the four-stage ladder from the `px13-mem` sibling spec. `POST /v1/admin/memory-budget` is the `ram-profile` hook. OS slice policy stays in `px13-mem`. M1 and M2 do not take a memguard dependency. Later tracks that load extra models, keep response caches, or prewarm repo snapshots must honor the same stage 2 reject and unload path.

### 3.7 KV-cache force multipliers

These stay off the M1/M2 hot path. They reuse `loom-wire` slabs and `loom-radix` fingerprints.

* **Zero-alloc prompt and tool-schema canonicalization (`loom-wire`).** Before radix hashing, `loomd` rewrites tool-definition objects into a deterministic key order and replaces volatile top-of-prompt timestamps with a session-stable pin. The rewrite lands in a pooled slab. It does not build a `serde_json::Value` tree, and it does not allocate per forwarded SSE chunk. Clients and MCP servers that reshuffle tool keys or stamp `now` into the system prompt must not bust `loom-radix` prefixes.
* **Pre-warmed repo KV snapshots (`loomctl prewarm`).** An idle, AC-only job compiles a repository `AGENTS.md`, a shallow directory map, and core headers into `/run/loom/slots/repo-<hash>.bin`. A cold session that matches that repo prefix restores the snapshot instead of prefilling from scratch. The job yields to interactive traffic, memguard stage 2, and battery policy.
* **`llama-server` unified KV coordination.** When a worker sets `--kv-unified` or `--cache-idle-slots`, `loom-radix` and `/slots` spill account for one shared KV pool. Loom does not also reserve a full private cache per slot. Slot pinning, protected classes, and restore stay in force. The spill byte budget is the unified pool plus checkpoint files, not the sum of isolated slot caches. After that accounting lands, `--kv-unified` is the intended default.

### 3.8 SystemOne semantic auto-router and stuck-loop circuit breaker

* **Virtual `auto` and `auto-code` aliases.** A request that names `auto` or `auto-code` runs one `/v1/systemone` `choice` plus `score` pass on the latest turn, budgeted at about 100 ms. The cascade is config-driven:
  * trivial tasks (titles, commit messages, formatting) go to the NPU or a tiny local model
  * standard code edits and debugging go to a local 31B–72B worker on the 8060S
  * high-complexity architecture or debugging stays on the strongest configured local worker while `[autorouter].cloud_worker` is empty
* The aliases live in `loom.toml`. Daemon logic does not hard-code model names. The classify pass may call live `/v1/systemone`. Cloud cascade stays disabled: no real cloud frontier worker is configured, and tests mock any cloud path so a request cannot spend money. git-guard keeps `[llm] enabled = false`.
* **Stuck-loop detector.** `loom-radix` keeps a rolling BLAKE3 hash of the last $N$ assistant and tool-error turns per `X-Loom-Session`. Three consecutive loop matches fire a configured policy: escalate one turn to a stronger local or cloud tier, inject a short circuit-breaker hint, or emit a Hyprland desktop notification. The detector records the event. It does not execute tools or continue the agent loop.

### 3.9 Cloud egress boundary, reversible streaming redaction, and cost guardrails

Local-only traffic never enters this path. The M1/M2 0-alloc SSE guarantee stays on local passthrough.

* **`loom-scrub`.** Outbound Anthropic, OpenAI, and Gemini calls run a compiled Aho-Corasick plus regex pass. Sentinel is unimplemented, so the first rule source is a local fixture policy shipped with loom tests. Later, Sentinel and `fs-policy.toml` can replace that fixture. API keys, SSH keys, internal hostnames such as `internal.example`, LAN IPs, and sensitive paths become deterministic session tokens such as `<LOOM_SECRET_01>`. Return SSE chunks are rewritten in a bounded pooled buffer so diffs still apply and raw secrets do not reappear. Redacted cloud streams may use those pooled buffers. Local streams stay 0-alloc. Cloud egress itself stays off until a real cloud worker is chosen.
* **Cloud prompt-cache breakpoints.** `loom-wire` splices Anthropic `cache_control: {"type": "ephemeral"}` into long system prompts and tool arrays on outbound cloud requests.
* **Metered network and budget degrade.** `loomd` watches NetworkManager over D-Bus for hotspot or metered links and enforces a daily cloud spend budget. The starting budget is `daily_budget_usd = 0`. Custom or advanced budget policy comes later. Non-essential cloud calls fall back to a local model or are blocked. The response stamps `X-Loom-Fallback-Reason` with `metered_network` or `cloud_budget`.

### 3.10 Next-gen speculative strategies and the local AI bus

* **Pluggable speculation profiles (`loom-spec`).** Each `local_spec_ffi` worker names a profile in `loom.toml`: native MTP (`draft-mtp`), EAGLE-3 (`draft-eagle3`), block-diffusion drafts (`DFlash2` / `DSpark` / `LiliCorr`), `XDNA0` draft plus suffix-automaton prompt lookup, or a ~16 MB rolling-hash `ngram-cache`. The n-gram cache can combine with a draft model, or run alone when Voxtype or `file-golem` holds the NPU lease. Profiles that need `XDNA0` still take a `loom-arbiter` lease. A profile whose backend is missing fails closed with a clear error.
* **Full local AI bus.** `loomd` routes `/v1/embeddings`, `/v1/rerank`, `/v1/audio/transcriptions`, and `/v1/systemone` under the same arbiter leases and memguard stages as chat. Audio classification is a two-step client flow: `POST /v1/audio/transcriptions` with Qwen3-ASR-0.6B, then `POST /v1/systemone` with the transcript as `state` and a `choice` or `noul` question for `d1-omni:2b`. Loom has no dedicated audio-classifier model. SenseVoice emotion and event tokens stay unused.
* **Micro-batch coalescing.** A configurable 15–25 ms window packs bursty `/v1/embeddings` and `/v1/systemone` calls, such as `file-golem` triage or repo indexing, into dense batches.

### 3.11 Power, thermal, and fleet routing plus response caching

* **Policy inputs.** Subscribe to UPower over D-Bus and read `amdgpu` `hwmon` junction temperature and wattage. AC plus cool keeps full 8060S (`ROCm0` / `Vulkan0`) plus `XDNA0` drafting. Battery or thermal throttle uses an eco quant on this laptop, or a reachable configured remote worker. GPU race-to-idle is the measured prefill policy; `XDNA0` stays on draft, encoder, and resident INT8 work.
* **Remote workers.** Fleet spill is not T630-specific. Any configured server can receive requests through `kind = "remote_http"`: a home bare-metal box such as the Dell T630, a personal-cloud VM, or a cloud-hosted GPU machine that speaks OpenAI-compatible HTTP. The same `loomd` binary can run on that server as the remote worker, supervising that machine's backends the way laptop `loomd` already does. Laptop `loomd` stays the client-facing router. Endpoints, auth env vars, and trust class live in `loom.toml`. No host is hardcoded.
* **Trust classes.** `trust = "lan"` or `"wireguard"` is a private path and does not use cloud frontier APIs. `trust = "hosted"` leaves the machine for a third-party GPU host, so TLS, auth, and the cloud budget apply. Unreachable remotes fall back to the local eco path and stamp `X-Loom-Fallback-Reason: remote_unreachable`. `[power].spill_workers` lists the remote worker ids to try. An empty list keeps work on this laptop.
* **Frontier APIs stay separate.** Anthropic, OpenAI, and Gemini remain the M6 cloud egress path with scrub and `daily_budget_usd = 0`. A rented GPU box running `llama-server` or `loomd` is a remote worker, not a frontier API.
* **Response cache.** An in-memory or LMDB exact BLAKE3 cache serves 0 ms hits for deterministic calls such as repeated `fs-guard` command checks, duplicate `file-golem` probes, and linting. An optional semantic tier is opt-in and stays off for code edits and tool-call traffic. Cache memory counts against memguard.

### 3.13 Batch lane for Colab-style runtimes

Colab and similar credit notebooks are batch workers, not interactive spill targets. They are ephemeral, start slowly, and spend credits. M7 adds a batch adapter that can submit a job, poll it, and fetch the result. Interactive chat, tool-call turns, and `/v1/systemone` stay off this lane. `[batch].enabled` defaults to false and `credit_budget` starts at 0 so Colab credits are not spent by accident. The adapter does not become an agent runtime or notebook IDE.

### 3.12 Flight recorder, energy telemetry, and shadow trace replay

* **Flight recorder.** `loom-wire` pushes compact fixed-size telemetry structs into an async lock-free ring. A background task flushes SQLite or Parquet in a WarTable-compatible schema: client app (`agy`, `OpenCode`, `hypr-agentd`, `file-golem`, `fs-guard`, Voxtype), model, TTFT, tok/s, KV cache hit %, local joules from RAPL plus `amdgpu` power sysfs, and estimated cloud dollars saved. The SSE hot path does not allocate for this record.
* **Shadow / A-B replay (`loomctl replay`).** Recorded production traces replay offline across backends (`ROCm0` vs `Vulkan0`), quantizations, speculation profiles, and eviction policies. The report includes TTFT, KV reuse, and draft acceptance. This is distinct from the M2 `loomctl replay-trace` KV gate.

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
id = "gpu-mammoth"
kind = "systemone_http"
endpoint = "http://127.0.0.1:8083" # Explicit GPU decision model; named by the client
device_class = "ROCm0"
models = ["mammoth-1"]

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

Later tracks add these tables. They are absent from the M1–M4 example on purpose:

```toml
[canonicalize]
enabled = true
pin_timestamps = true
sort_tool_keys = true

[prewarm]
enabled = true
ac_only = true
idle_only = true
checkpoint_prefix = "repo-"

[kv]
unified = true                  # default after spill accounting lands
cache_idle_slots = true

[autorouter]
enabled = true                  # live /v1/systemone classify is signed off
aliases = ["auto", "auto-code"]
trivial_worker = "npu-systemone"
standard_worker = "gpu-primary"
cloud_worker = ""               # empty disables the cloud tier; tests mock cloud

[stuck_loop]
window = 6
matches = 3
policy = "hint"                 # hint | escalate | notify

[cloud]
enabled = false
daily_budget_usd = 0            # custom budget policy comes later
metered_policy = "local"        # local | block

[scrub]
enabled = true
policy_path = "loom-scrub.fixture.toml"  # Sentinel is unimplemented

[coalesce]
embeddings_ms = 20
systemone_ms = 20

[power]
upower = true
hwmon = true
spill_workers = []              # remote worker ids; empty stays local

# Example remote worker. The same loomd binary can run on that server.
# [[worker]]
# id = "remote-t630"
# kind = "remote_http"
# endpoint = "http://t630.example:8080"
# trust = "lan"                   # lan | wireguard | hosted
# auth_env = "LOOM_REMOTE_T630_TOKEN"
# health_path = "/health"
# models = ["gemma"]

[response_cache]
exact = true
semantic = false

[flight_recorder]
enabled = true
sink = "sqlite"

[batch]
enabled = false
credit_budget = 0
```

A speculative worker may set `speculation_profile = "xdna-suffix"`, `"mtp"`, `"eagle3"`, `"dflash2"`, `"dspark"`, `"lilicorr"`, or `"ngram-cache"`.

---

## 5. Cargo Workspace Layout

| Crate | Responsibility | Purity / Hot-Path |
| :--- | :--- | :--- |
| `loom-core` | `PrefixKey`, `SlotId`, `WorkerId`, `SlotClass`, `NpuPriority`, `RouteDecision`, `Clock` trait | Pure |
| `loom-radix` | Compressed BLAKE3 prefix radix tree, protected-slot LRU, bounded-load consistent ring, M5 stuck-loop hashes | Pure |
| `loom-wire` | Zero-alloc JSON field scanner, `writev` payload splicer, `memchr2` SSE framer, slab pool, M5 canonicalize, M6 cloud `cache_control` splice | Pure ($0$-alloc tested) |
| `loom-arbiter` | `NpuLeaseManager`, P0/P1/P2 priority queues, `.xclbin` owner handoff, AC/battery power policy | Core scheduler |
| `loom-spec` | Adaptive-$K$ speculative state machine, suffix-automaton prompt lookup, `libllama` FFI bridge, M5 speculation profiles | Hot-path |
| `loom-backend` | `Backend` trait: `LlamaServerHttp` (UDS/TCP $+$ `/slots` checkpointing), `FlmSystemOne`, `LocalSpecWorker`, `XdnaSidecar`, `RemoteHttp`, M7 batch adapters | I/O |
| `loom-metrics` | `quanta` TSC timers, HDR histograms, Prometheus `/metrics` exporter, M6 flight-recorder flush | Observability |
| `loom-scrub` | Compiled Aho-Corasick plus regex redaction, session token map, bounded reverse SSE rewrite | Cloud path only |
| `loomd` | `hyper` 1.x HTTP/1.1 $+$ HTTP/2 server, OpenAI, Anthropic, `/v1/systemone`, `/v1/embeddings`, `/v1/rerank`, `/v1/audio/transcriptions`, `/v1/npu/lease`, SIGHUP reload | Binary |
| `loomctl` | CLI: `status`, `slots`, `spill-list`, `evict`, `npu`, `leases`, `replay-trace`, `prewarm`, `replay`, `bench` | Binary |

`loom-memguard` stays inside `loomd`. It is not a workspace crate.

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
| `canonicalize_us` | Tool-key sort plus timestamp pin on a 50k-token request | $< 200\ \mu\text{s}$ p99, slab-bounded |
| `prewarm_restore_ms` | Cold session restore from `repo-<hash>.bin` | $< 1\text{ s}$ |
| `autorouter_ms` | One SystemOne `choice` plus `score` on the latest turn | $\sim 100\text{ ms}$ |
| `scrub_roundtrip` | Secret replaced outbound and restored inbound | exact match on the local fixture |
| `coalesce_batch` | Burst of embedding or SystemOne calls inside the window | one upstream batch |
| `response_cache_hit_us` | Exact BLAKE3 hit on a deterministic call | $0$ model tokens, $< 1\text{ ms}$ |
| `flight_record_allocs` | Hot-path telemetry push | $0$ heap allocs on the SSE path |
| `cloud_fallback_header` | Metered or budget degrade | `X-Loom-Fallback-Reason` set |

---

## 7. Phased Roadmap & Upstream PR Targets

| Milestone | Scope | Acceptance Gate |
| :--- | :--- | :--- |
| **M1 (Weekend 1)** | `loom-wire` zero-alloc scanner $+$ `writev` splicer $+$ `loomd` OpenAI passthrough $+$ thin `/v1/systemone` passthrough to `flm serve` (with `X-Loom-Device` header) $+$ counting-allocator SSE test | $0$ heap allocations per SSE chunk; `router_ingress_us` $< 150\ \mu\text{s}$ p99 on $50\text{k}$-token payload; **`file-golem` and `fs-guard` unblocked immediately via `/v1/systemone`** |
| **M2 (Weekend 2)** | `loom-radix` BLAKE3 radix tree $+$ protected primary vs. ephemeral slots $+$ `id_slot` pinning $+$ `OpenCode` trace replay bench | $> 92\%$ KV cache reuse on recorded interleaved coding $+$ subagent trace |
| **M3 (Weekend 3)** | `tmpfs`/NVMe `/slots` cold-spill checkpointing $+$ `loom-arbiter` (`NpuLeaseManager`, P0/P1/P2 queues, AC/battery fallback, `loomctl npu`) $+$ Anthropic `/v1/messages` translation | Seamless spill/restore of $50\text{k}$-token session; concurrent `file-golem` $+$ `fs-guard` $+$ `flm` fallback runs with $0$ XRT `-EBUSY` failures |
| **M4 (Coupled to `ggml-xdna` P3b)** | `loom-spec` in-process FFI worker (`XDNA0` draft $+$ `ROCm0`/`Vulkan0` target) wired into `loom-arbiter` handoff $+$ adaptive $K$ $+$ suffix-automaton lookup | Measurable wall-clock tok/s speedup on the code-edit bench while `file-golem` cleanly defers on battery or spills to `Vulkan0` on AC. Exact greedy-match is recorded when it happens; remaining hairline-tie splits stay in llama.cpp `bd-ywc` |
| **M5** | KV canonicalization, repo prewarm, unified-KV coordination, `auto` / `auto-code` local cascade, stuck-loop breaker, local AI bus, micro-batch coalescing, pluggable speculation profiles | Canonicalize stays slab-bounded; prewarm restore $< 1\text{ s}$; `auto` local cascade stays config-driven; embeddings and SystemOne share arbiter plus memguard; missing speculation backends fail closed |
| **M6** | `loom-scrub`, Anthropic `cache_control` splice, metered/budget degrade, power/thermal policy, config-driven remote workers, exact plus optional semantic cache, flight recorder, `loomctl replay` | Local SSE path stays 0-alloc; cloud round-trip redaction restores exactly; an unreachable remote falls back locally; replay reads the flight-recorder schema |
| **M7** | Batch adapters for Colab-style credit runtimes: submit, poll, fetch | Interactive chat stays off the batch lane; batch stays disabled and `credit_budget` stays 0 until opted in |

M1 and M2 stay the original tight deliverables. `loom-arbiter` and `loom-memguard` remain M3 prerequisites for later tracks. They are not M1/M2 scope. Finish the deferred M3 follow-ups and live M2/M3 gates before starting M5.

**Upstream PR Targets:** `llama.cpp` (`/slots` save/restore edge cases, `id_slot` interaction with `/v1/chat/completions`, `ggml-xdna` dynamic backend hooks, `--kv-unified` / `--cache-idle-slots` interaction with `/slots`), `hyper` / `bytes` zero-copy buffer ergonomics, `FastFlowLM` clean XRT hardware-context release API.

---

## 8. Non-Goals

`loomd` routes inference. It does not absorb:

* vector databases or embedding indexes
* RAG chunking or document stores
* agent execution loops
* MCP tool execution

Those stay in WarTable, `hypr-agentd`, and the coding clients. Loom may fingerprint prompts, pin slots, redact cloud egress, forward to a configured remote worker, submit a batch job, and record telemetry. It does not become the agent runtime or a notebook IDE.