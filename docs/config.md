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

`[[route]]` matchers are `match_path`, `match_path_prefix`, `match_header`, `match_model`, `max_tokens_lte`, and `min_tokens_gte`. `protocol` is `openai`, `anthropic`, or `systemone`. A llama worker can set `slot_save_path` and `unload_path`.

The loom source spec itself does not define `[memory_guard]`. The table above is recorded here so the sibling contract is visible from this repo.
