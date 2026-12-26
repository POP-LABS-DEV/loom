# Configuration example (`loom.toml`)

This is the example configuration from the source spec. Implementation should treat these keys and values as the intended defaults unless a later spec revision changes them.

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

## Later addition from the memory-governance spec

The Strix Halo unified-memory spec adds a `[memory_guard]` table and `POST /v1/admin/memory-budget` over `/run/loom/loom.sock`. That work belongs to Layer 3 `loom-memguard` inside `loomd`. `~/Engineering/px13-mem` owns the OS slices and `ram-profile` that call this endpoint. See [siblings.md](siblings.md).

```toml
[memory_guard]
enabled = true
psi_trigger = "some 150000 1000000"
sys_mem_soft_gib = 20
sys_mem_idle_shed_gib = 14
sys_mem_emergency_gib = 10
nvme_spill_fallback_dir = "/var/tmp/loom-slots"  # Optional cold tier off tmpfs
nvme_spill_enabled = false
notify_on_stage3 = true
```

Slot-class thresholds and header names are also config:

```toml
[radix]
primary_token_threshold = 8192
ephemeral_max_tokens = 256
ephemeral_token_ceiling = 2048

[headers]
session = "X-Loom-Session"
lane = "X-Loom-Lane"
priority = "X-Loom-Priority"
eco_lane_value = "eco"
```

`[[route]]` matchers are `match_path`, `match_path_prefix`, `match_header`, `match_model`, `max_tokens_lte`, and `min_tokens_gte`. `protocol` is `openai`, `anthropic`, or `systemone`. A llama worker can set `slot_save_path` and `unload_path`. A worker can list `models` and `aliases`. `GET /v1/models` returns that catalog plus loaded state. A request `model` selects the worker that owns the name, unless a header route already matched.

Supervisor keys live on each worker: `command` argv, `health_path`, `ttl_s`, `group`, `resident`, `loadable`, and `env`. `$HOME` and `${HOME}` expand when the config loads, so committed TOML does not store a home directory. `[supervisor]` sets `default_ttl_s` and `health_timeout_s`. `[[group]]` marks exclusive swap sets. `loomd` starts the matching backend, waits for `/health`, swaps exclusive group members, and unloads idle non-resident workers. `loadable = false` keeps a catalog name and refuses the load. `GET /running` lists live workers. `POST /api/models/unload` stops them. SIGHUP reloads a parseable config without dropping the listener.

SystemOne workers use `kind = "flm_systemone_http"` or `kind = "systemone_http"` and answer `POST /v1/systemone`. Production SystemOne routes omit `fallback_worker`. A busy NPU waits for the lease and then returns `503`. `mammoth-1` runs when a client names it. See [systemone.md](systemone.md).

A `local_spec_ffi` worker reads `target_model`, `draft_model`, `target_device`, `draft_device`, `k_min`, `k_max`, `enable_prompt_lookup`, and `npu_priority`. `engine` is `llama` or `mock`. The llama engine also needs `llama_lib_dir`, and can take `ggml_backend_dir`, `xdna_backend`, `n_ctx`, and `n_gpu_layers`. The supervisor loads that worker in process on the first request. The default chat route stays on the configured GPU worker until a client names a speculative catalog model.

`loom-memguard` arms the configured `psi_trigger` on `/proc/pressure/memory` when the kernel accepts it, then samples `MemAvailable`, PSI, GPU GTT usage, and `ai-inference.slice` `memory.high`. Stage 1 drains tmpfs spill. Stage 2 rejects large loads and unloads supervised workers, plus any unsupervised worker that sets `unload_path`. Stage 2 and stage 3 update Prometheus `loom_memory_pressure_stage`. Supervised daily workers unload by stopping the process; `unload_path` is the hook for an already-running HTTP backend. OS slice policy stays in `px13-mem`.

The loom source spec itself does not define `[memory_guard]`. The table above is recorded here so the sibling contract is visible from this repo.

M5 tables are live in `loom.toml`. M6 tables stay absent until that milestone starts. `auto` and `auto-code` are catalog aliases, not hardcoded daemon routes. Live `/v1/systemone` classify is signed off. `cloud_worker` stays empty, cloud tests use a mock, and `daily_budget_usd` stays `0`. Remote spill uses configured `remote_http` workers and `[power].spill_workers`. An empty list stays local. M7 batch stays disabled with `credit_budget = 0`. Sentinel is unimplemented, so scrub starts from a local fixture policy. See [spec.md](spec.md).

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
unified = true
cache_idle_slots = true

[autorouter]
enabled = true
aliases = ["auto", "auto-code"]
trivial_worker = "npu-systemone"
standard_worker = "gpu-primary"
cloud_worker = ""

[stuck_loop]
window = 6
matches = 3
policy = "hint"

[cloud]
enabled = false
daily_budget_usd = 0
metered_policy = "local"

[scrub]
enabled = true
policy_path = "loom-scrub.fixture.toml"

[coalesce]
embeddings_ms = 20
systemone_ms = 20

[power]
upower = true
hwmon = true
spill_workers = []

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

A `local_spec_ffi` worker may set `speculation_profile = "xdna-suffix"`, `"mtp"`, `"eagle3"`, `"dflash2"`, `"dspark"`, `"lilicorr"`, or `"ngram-cache"`. `mtp`, `eagle3`, `dflash2`, `dspark`, and `lilicorr` run when the matching draft GGUF is configured and fail closed if that draft is missing or incompatible with the target. Those profiles can draft on `ROCm0` or CPU and do not require `XDNA0` unless a configured device is `XDNA0`. `/v1/rerank` and `/v1/audio/transcriptions` route to dedicated `llama_server_http` workers. The rerank worker starts `llama-server` with `--rerank`. The audio worker starts `llama-server` with `--mmproj`. Audio classification is transcription, then `/v1/systemone` on the transcript. A remote server uses `kind = "remote_http"` with `endpoint`, `trust`, `auth_env`, and `health_path`. The same `loomd` binary can run on that server as the worker.
