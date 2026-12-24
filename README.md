# loom

`loom` is a zero-allocation Rust inference router and local NPU arbiter for AI coding and desktop automation on Strix Halo. It listens on `127.0.0.1:8080` and `/run/loom/loom.sock`, then routes coding agents and always-on desktop daemons to local backends: `llama-server`, in-process `libllama` plus `libggml-xdna.so` speculative workers, and `flm serve` SystemOne sidecars.

Status: `loomd` is the daily router on `127.0.0.1:8080` and starts, swaps, and unloads backends from `loom.toml`. Default chat stays gemma. The 72B + 1.5B hybrid-spec worker is a named catalog model (`qwen2.5-72b-spec`). Routing, slot class, spill, NPU leases, Anthropic `/v1/messages`, memguard, and `local_spec_ffi` come from `loom.toml`. `GET /v1/models` lists worker `models` and `aliases` with loaded state. `GET /running` and `POST /api/models/unload` report and drop loaded models. SIGHUP reloads config without dropping the listener. On the 72B + 1.5B code-edit bench, `ROCm0` target plus `XDNA0` draft reached 1.31x wall-clock tok/s. Exact greedy text can still split on the llama.cpp speculative-verify hairline ties tracked as `bd-ywc`.

## Docs

| Doc | What it covers |
| --- | --- |
| [docs/spec.md](docs/spec.md) | Full source specification |
| [docs/architecture.md](docs/architecture.md) | Problem statement, daily workloads, and the `loomd` layout |
| [docs/radix-and-spill.md](docs/radix-and-spill.md) | Prefix-cache affinity, protected slots, and KV cold-spill |
| [docs/speculative.md](docs/speculative.md) | Speculative draft/verify tiers and subagent offload |
| [docs/wire.md](docs/wire.md) | Zero-allocation request scan, `writev` splice, and SSE passthrough |
| [docs/npu-arbiter.md](docs/npu-arbiter.md) | `/v1/systemone`, NPU leases, XRT handoff, and power policy |
| [docs/systemone.md](docs/systemone.md) | SystemOne workers, kev fallback, and mammoth |
| [docs/config.md](docs/config.md) | Example `loom.toml` |
| [docs/workspace.md](docs/workspace.md) | Intended Cargo workspace crates |
| [docs/observability.md](docs/observability.md) | Metrics, histograms, and acceptance targets |
| [docs/roadmap.md](docs/roadmap.md) | M1–M7 implementation plan, gates, and sibling dependencies |
| [docs/siblings.md](docs/siblings.md) | Boundary with `xdna`, `px13-mem`, and desktop consumers |

## Layout

The Cargo workspace lives under `crates/`. M1 implements `loom-wire`, `loomd` OpenAI passthrough, and a thin `/v1/systemone` gateway. M2 implements `loom-radix` prefix pinning and `loomctl replay-trace`. M3 implements config-driven routing, slot spill, `loom-arbiter`, Anthropic translation, and memguard. M4 implements `loom-spec` adaptive K, suffix lookup, greedy verify, and an in-process worker that `loomd` can call. M5 implements canonicalize, unified KV accounting, `loomctl prewarm`, the local `auto` / `auto-code` cascade, stuck-loop detection, the embeddings bus, coalescing, and speculation profiles including `ngram-cache`. Cloud cascade stays off. M6–M7 are specified and not implemented: cloud scrub, config-driven remote workers, the flight recorder, and a later Colab-style batch lane.

```text
loom/
├── crates/
│   ├── loom-core/
│   ├── loom-radix/
│   ├── loom-wire/
│   ├── loom-arbiter/
│   ├── loom-spec/
│   ├── loom-backend/
│   ├── loom-metrics/
│   ├── loom-scrub/          # specified for M6; crate not created yet
│   ├── loomd/
│   └── loomctl/
├── docs/
├── loom.toml
└── Cargo.toml
```

Local bring-up. `loomd` starts the requested backend from `loom.toml`; the old per-model units can stay stopped.

```sh
just run            # loomd on 127.0.0.1:8080, starts gemma on the first chat request
just replay         # interleaved prefix-cache bench against loomd on 18080
```
