# Implementation roadmap

This plan follows the source spec milestones and makes them operational. This repository is still spec only. The commands below are the first checks and acceptance probes for each phase, to run when implementation starts.

## Sibling dependencies

| Sibling | What `loom` needs from it | When |
| --- | --- | --- |
| `~/Engineering/xdna` | P0 tile proof, then `libxdna` / `flm` SystemOne, then `libggml-xdna.so` P3b | M1 can passthrough to `flm`; M3 needs a real NPU device; M4 needs P3b |
| `~/Engineering/llama.cpp` | `llama-server` with `--parallel`, `/slots` save/restore, `/models/load` and `/models/unload` | M1 passthrough; M2 slot pinning; M3 spill |
| FastFlowLM (`flm serve`) | SystemOne HTTP on the configured port (example `52625`) | M1 `/v1/systemone` |
| `~/Engineering/px13-mem` | `ai-inference.slice`, `LimitMEMLOCK=infinity`, later `ram-profile` calling `/v1/admin/memory-budget` | Slice placement can precede M1; memguard is coupled to M3 |
| `file-golem`, `fs-guard` | Consumers of `/v1/systemone` | Unblocked by M1 |

## M1 — Weekend 1: wire, passthrough, SystemOne gateway

**Build**

- `loom-wire` zero-alloc scanner and `writev` splicer
- `loomd` OpenAI passthrough
- Thin `/v1/systemone` passthrough to `flm serve`, stamping `X-Loom-Device`
- Counting-allocator SSE test under `tests/`

**First commands**

```sh
just status
# After code exists:
# start flm serve, llama-server on 8081, then loomd
curl -sS -D- http://127.0.0.1:8080/v1/systemone -o /dev/null
```

**Acceptance gate**

- 0 heap allocations per SSE chunk
- `router_ingress_us` < 150 µs p99 on a 50k-token payload
- `file-golem` and `fs-guard` unblocked immediately via `/v1/systemone`

## M2 — Weekend 2: radix pinning

**Build**

- `loom-radix` BLAKE3 radix tree
- Protected primary vs. ephemeral slots
- `id_slot` pinning
- `OpenCode` trace replay bench (`loomctl replay-trace`)

**Acceptance gate**

- Greater than 92% KV cache reuse on a recorded interleaved coding plus subagent trace

## M3 — Weekend 3: spill, arbiter, Anthropic

**Build**

- `tmpfs`/NVMe `/slots` cold-spill checkpointing
- `loom-arbiter`: `NpuLeaseManager`, P0/P1/P2 queues, AC/battery fallback, `loomctl npu`
- Anthropic `/v1/messages` translation
- Layer 3 `loom-memguard` is coupled here from the `px13-mem` spec: PSI `epoll` watcher, four-stage shedding, and `/v1/admin/memory-budget`

**First commands**

```sh
# Confirm the NPU device and power source before arbiter work
ls -l /dev/accel/accel0
cat /sys/class/power_supply/AC*/online
```

**Acceptance gate**

- Seamless spill/restore of a 50k-token session
- Concurrent `file-golem` + `fs-guard` + `flm` fallback runs with 0 XRT `-EBUSY` failures
- `npu_lease_handoff_ms` < 500 ms
- From `px13-mem` Phase 4: load a 70B model plus 12 GiB `tmpfs` spill in `ai-inference.slice`, then run `ram-profile build` or allocate 50 GB in `work-builds.slice`. `loomd` drains `tmpfs` (Stage 1) and unloads cleanly (Stage 2/3) before `systemd-oomd` fires a single `SIGKILL`

## M4 — Coupled to `ggml-xdna` P3b

**Build**

- `loom-spec` in-process FFI worker (`XDNA0` draft + `ROCm0`/`Vulkan0` target)
- Wire the worker into `loom-arbiter` handoff
- Adaptive `K` and suffix-automaton lookup

**Dependency**

Wait for `~/Engineering/xdna` P3b: subgraph fusion, chained `xrt::runlist` replay, and speculative decoding live on both `ROCm0 + XDNA0` and `Vulkan0 + XDNA0`.

**Acceptance gate**

- Measurable wall-clock tok/s speedup with greedy-match output parity
- `file-golem` cleanly defers on battery or spills to `Vulkan0` on AC
- Spec target: ≥ 1.3×–2.2× on the code-edit bench

## Upstream PR targets

- `llama.cpp`: `/slots` save/restore edge cases, `id_slot` interaction with `/v1/chat/completions`, `ggml-xdna` dynamic backend hooks
- `hyper` / `bytes`: zero-copy buffer ergonomics
- FastFlowLM: clean XRT hardware-context release API
