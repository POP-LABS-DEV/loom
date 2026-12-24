# Observability, benchmarks, and acceptance targets

Every metric uses `quanta` TSC timestamps and in-process HDR histograms (3 significant digits). The Prometheus exporter listens on the example `metrics_addr` of `127.0.0.1:9108`.

| Metric | Definition | Target |
| --- | --- | --- |
| `router_ingress_us` | Request body buffered → radix lookup + slot selected + upstream `writev` issued (50k-token JSON) | < 150 µs p99 |
| `sse_passthrough_us` | Upstream SSE chunk read → client socket write flushed | < 20 µs p99, 0 heap allocs |
| `systemone_route_us` | `/v1/systemone` ingress → `loom-arbiter` lease check → upstream forward | < 100 µs p99 |
| `npu_lease_handoff_ms` | `flm` context release → `ggml-xdna` `xrt::hw_context` ready (and vice versa) | < 500 ms, 0 `-EBUSY` errors |
| `kv_cache_hit_ratio` | Reused prompt tokens / total prompt tokens on recorded 20-turn `OpenCode` + subagent trace | > 92% (vs. < 40% unrouted) |
| `ttft_p99_speedup` | Time-to-first-token on interleaved main+subagent trace vs. raw `llama-server` | 5×–20× reduction on primary turns |
| `spill_restore_ms` | `/slots?action=restore` latency for 50k-token KV cache on `tmpfs` / NVMe | < 400 ms (vs. > 4 s re-prefill) |
| `spec_decode_tok_s` | Verified tok/s on 31B–70B target (`ROCm0`/`Vulkan0`) + 1.7B–4B draft (`XDNA0`) | ≥ 1.3×–2.2× on code-edit bench |
| `canonicalize_us` | Tool-key sort plus timestamp pin on a 50k-token request | < 200 µs p99, slab-bounded |
| `prewarm_restore_ms` | Cold session restore from `repo-<hash>.bin` | < 1 s |
| `autorouter_ms` | One SystemOne `choice` plus `score` on the latest turn | about 100 ms |
| `scrub_roundtrip` | Secret replaced outbound and restored inbound | exact match on the local fixture |
| `coalesce_batch` | Burst of embedding or SystemOne calls inside the window | one upstream batch |
| `response_cache_hit_us` | Exact BLAKE3 hit on a deterministic call | 0 model tokens, < 1 ms |
| `flight_record_allocs` | Hot-path telemetry push | 0 heap allocs on the SSE path |
| `cloud_fallback_header` | Metered or budget degrade | `X-Loom-Fallback-Reason` set |

`loomctl` commands named by the spec are `status`, `slots`, `spill-list`, `evict`, `npu`, `leases`, `replay-trace`, `prewarm`, `replay`, and `bench`.

Response headers `X-Loom-Device` and `X-Loom-Fallback-Reason` are part of the same observability contract. Later fallback reasons include `remote_unreachable`, `metered_network`, and `cloud_budget`. See [npu-arbiter.md](npu-arbiter.md).

When Layer 3 `loom-memguard` lands, the memory-governance spec also requires Prometheus `loom_memory_pressure_stage` and HTTP `503` plus `X-Loom-Memory-Pressure: stage2` on rejected large model loads. Those signals are owned by `loomd` and consumed by `px13-mem` profiles.
