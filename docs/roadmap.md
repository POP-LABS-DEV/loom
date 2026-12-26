# Implementation roadmap

This plan follows the source spec milestones and makes them operational. M1–M4 are the original tight deliverables. M5–M7 add the later tracks without widening M1 or M2. Finish the deferred M3 follow-ups and live M2/M3 gates before starting M5.

## Sibling dependencies

| Sibling | What `loom` needs from it | When |
| --- | --- | --- |
| `~/Engineering/xdna` | P0 tile proof, then `libxdna` / `flm` SystemOne, then `libggml-xdna.so` P3b, then P4 Parakeet Voxtype | M1 can passthrough to `flm`; M3 needs a real NPU device; M4 needs P3b; P4 is complete |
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

`~/Engineering/xdna` P3b is complete. The in-process worker has a live code-edit bench: 1.31x on `ROCm0` + `XDNA0` with the 72B + 1.5B pair.

**Acceptance gate**

- Measurable wall-clock tok/s speedup. Exact greedy-match is recorded when it happens; remaining hairline-tie splits stay in llama.cpp `bd-ywc`
- `file-golem` cleanly defers on battery or spills to `Vulkan0` on AC
- Spec target: ≥ 1.3×–2.2× on the code-edit bench. Measured 1.31x on 2026-12-23

## M5 — KV multipliers, auto-router, local AI bus

**Build**

- `loom-wire` tool-schema canonicalization and timestamp pins
- `loomctl prewarm` repo KV snapshots
- `llama-server` `--kv-unified` / `--cache-idle-slots` coordination with spill
- Config-driven `auto` / `auto-code` local cascade through live `/v1/systemone` classify
- Stuck-loop detector in `loom-radix`
- `/v1/embeddings`, `/v1/rerank`, `/v1/audio/transcriptions` on the same arbiter and memguard path
- 15–25 ms coalescing for embedding and SystemOne bursts
- Pluggable `loom-spec` profiles, including standalone `ngram-cache` when the NPU is leased

**Acceptance gate**

- Canonicalize stays slab-bounded and does not allocate per SSE chunk
- Prewarm restore of a matching repo prefix is under 1 s
- `auto` routing is declared in `loom.toml` and may run a live SystemOne classify
- A missing speculation backend fails closed
- Cloud cascade stays off; `cloud_worker` is empty and tests mock cloud

## M6 — Cloud egress, fleet policy, flight recorder

**Build**

- `loom-scrub` reversible streaming redaction from a local fixture policy until Sentinel exists
- Anthropic `cache_control` splice in `loom-wire`
- NetworkManager metered detection and a daily cloud budget that starts at `0`
- UPower plus `amdgpu` hwmon policy
- Config-driven `remote_http` workers for bare metal, LAN/WireGuard, and hosted OpenAI-compatible servers; the remote side can run the same `loomd` binary
- Exact BLAKE3 response cache; semantic cache remains opt-in
- Flight recorder ring buffer
- `loomctl replay` shadow / A-B traces

**Acceptance gate**

- Local-only SSE traffic stays 0-alloc
- A fixture secret round-trips to the original inbound text
- Metered or budget degrade sets `X-Loom-Fallback-Reason`
- Replay reads the flight-recorder schema and reports TTFT, KV reuse, and acceptance
- An empty `spill_workers` list never leaves the laptop; an unreachable remote falls back locally

## M7 — Batch lane for Colab-style runtimes

**Build**

- Batch adapter that submits, polls, and fetches a job on a credit runtime such as Colab
- `[batch].enabled = false` and `credit_budget = 0` until opted in

**Acceptance gate**

- Interactive chat, tool-call turns, and `/v1/systemone` stay off the batch lane
- A disabled batch config never spends Colab or similar credits
- The adapter does not become an agent runtime or notebook IDE

## Upstream PR targets

- `llama.cpp`: `/slots` save/restore edge cases, `id_slot` interaction with `/v1/chat/completions`, `ggml-xdna` dynamic backend hooks, `--kv-unified` / `--cache-idle-slots` interaction with `/slots`
- `hyper` / `bytes`: zero-copy buffer ergonomics
- FastFlowLM: clean XRT hardware-context release API
