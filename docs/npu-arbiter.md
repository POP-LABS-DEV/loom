# SystemOne gateway and NPU lease arbitration

`loom` exposes a first-class `POST /v1/systemone` endpoint so desktop daemons (`file-golem`, `fs-guard`, screenshot routers) and internal prompt routing share `/dev/accel/accel0` safely alongside `libggml-xdna.so`. Consumers never hardcode `flm` ports, and they never collide on XRT hardware contexts.

## Priority lease classes (`X-Loom-Priority`)

All NPU consumers declare a priority class, or acquire an explicit lease via `POST /v1/npu/lease` over `/run/loom/loom.sock`.

| Priority | Class | Typical consumers | Arbitration and fallback policy |
| --- | --- | --- | --- |
| **P0** | `realtime` | Voxtype Parakeet encoder (`libxdna-parakeet`), voice command trigger | Preempts P2 immediately; runs on `XDNA0` or falls back to the ONNX encoder if P1 is mid-decode burst. Voxtype takes `POST /v1/npu/lease` as `owner=voxtype` for each live encode window. |
| **P1** | `interactive` | `loom-spec` drafting (`XDNA0`), `fs-guard` pre-tool firewall (`/v1/systemone`) | Holds `XDNA0` during active coding turns. When `XDNA0` is drafting a 32B–70B session, concurrent `fs-guard` `/v1/systemone` calls transparently route to a warm `Vulkan0` or remote `kev-4b` fallback so zero NPU context swap occurs. |
| **P2** | `background` | `file-golem` (P3.5), screenshot router, notification triage, doc reranking | Runs on `XDNA0` (`flm serve` `d1-omni`) whenever P0/P1 are idle, including when a previous owner string is still recorded with `inflight=0`. When P0/P1 holds an in-flight lease, `loom-arbiter` either queues P2 (up to `max_queue_wait_ms`) or spills to `Vulkan0` on AC power. |

## Clean XRT context handoff

`NpuLeaseManager` tracks the currently active `xclbin_owner` (`FlmSystemOne` vs. `GgmlXdnaSpec` vs. `voxtype`). Before transitioning owners:

1. Drain in-flight requests on the outgoing owner, bounded by `handoff_drain_ms` (default 500 ms).
2. Trigger explicit context release (for example the `flm` unload API, idle-TTL expiry, or `ggml-xdna` context release).
3. Verify loom-managed `/dev/accel/accel0` holders have released before granting the incoming lease. Unmanaged openers such as voxtype, and GPU `llama-server` children that only probe the device through ROCm, do not keep a leftover loom owner pinned.

If the current owner is idle, a different owner can take the device without waiting for `flm_idle_unload_s`. The arbiter drains in-flight work, runs the release hook, and refuses the new lease while a loom-managed process such as `flm` still holds the device. After `flm_idle_unload_s`, idle release clears the owner even if an unmanaged process still has `/dev/accel/accel0` open.

Exclusive `.xclbin` ownership is required because two processes can share the 6×8 AIE2P tile array only when they load the same `.xclbin` UUID. A different UUID fails with `-EBUSY`.

## Power-source policy

Read `/sys/class/power_supply/AC*/online`.

- **On battery (`AC == 0`).** Prefer deferring P2 background `/v1/systemone` jobs until `XDNA0` is free rather than waking the 8060S GPU rail (50–65 W versus about 2–6 W on the NPU).
- **On AC power (`AC == 1`).** Immediately spill overflowing `/v1/systemone` requests to a separate `Vulkan0` (`RADV`) worker or a secondary server (`kev-4b` on ROCm) so background queues never stall.
- **Dual-stack hygiene.** Never run `Vulkan0` and `ROCm0` inside the same worker process. Keep the lightweight SystemOne GPU fallback isolated in its own `Vulkan0` worker process, with zero KFD startup overhead.

The example `[npu_arbiter]` table sets `flm_idle_unload_s = 60`, `handoff_drain_ms = 500`, `battery_defer_p2_ms = 30000`, and `ac_spill_p2_to_fallback = true`.

## Observability headers

Every `/v1/systemone` and `/v1/chat/completions` response is stamped with:

- `X-Loom-Device: XDNA0 | Vulkan0 | ROCm0 | Remote | CPU`
- `X-Loom-Fallback-Reason: none | npu_busy_spec | npu_busy_realtime | backend_timeout | battery_deferred | remote_unreachable | metered_network | cloud_budget`

## Optional System 1 → System 2 auto-routing

When a chat route enables `systemone_classify = true`, `loom` can perform a single-pass `/v1/systemone` check (`trivial_subagent` vs. `standard_code` vs. `deep_reasoning`) in about 50–100 ms. Low-value subagent calls stay off the primary 70B GPU pool.

M5 names that cascade with the catalog aliases `auto` and `auto-code`. The classify pass may call live `/v1/systemone`. The local tiers are NPU or tiny model, then 31B–72B on the 8060S. The cloud tier stays off: `cloud_worker` is empty and tests mock any cloud path. Fallback reasons later include `metered_network` and `cloud_budget`.

## Example SystemOne route

```toml
[[route]]
name = "systemone-gateway"
match_path = "/v1/systemone"
target_worker = "npu-systemone"
fallback_worker = "gpu-systemone-fallback"
respect_priority_header = true   # Uses X-Loom-Priority: realtime|interactive|background
```

The `npu-systemone` worker is `flm_systemone_http` at `http://127.0.0.1:52625` with `xclbin_owner = "flm"`. The fallback worker is `systemone_http`. On this laptop that fallback is `gpu-kev` on `8086`, and that worker stays `loadable = false` until kev is enabled. A busy NPU therefore selects the configured fallback and then refuses the load. `mammoth-1` is a separate GPU decision worker on `8083`. See [systemone.md](systemone.md).
