# loom

`loom` is a zero-allocation Rust inference router and local NPU arbiter for AI coding and desktop automation on Strix Halo. It listens on `127.0.0.1:8080` and `/run/loom/loom.sock`, then routes coding agents and always-on desktop daemons to local backends: `llama-server`, in-process `libllama` plus `libggml-xdna.so` speculative workers, and `flm serve` SystemOne sidecars.

Status: M3. Routing, slot class, spill, NPU leases, Anthropic `/v1/messages`, and memguard come from `loom.toml`. Lab `loomd` still listens on `18080` so `llama-swap` can keep `8080`.

## Docs

| Doc | What it covers |
| --- | --- |
| [docs/spec.md](docs/spec.md) | Full source specification |
| [docs/architecture.md](docs/architecture.md) | Problem statement, daily workloads, and the `loomd` layout |
| [docs/radix-and-spill.md](docs/radix-and-spill.md) | Prefix-cache affinity, protected slots, and KV cold-spill |
| [docs/speculative.md](docs/speculative.md) | Speculative draft/verify tiers and subagent offload |
| [docs/wire.md](docs/wire.md) | Zero-allocation request scan, `writev` splice, and SSE passthrough |
| [docs/npu-arbiter.md](docs/npu-arbiter.md) | `/v1/systemone`, NPU leases, XRT handoff, and power policy |
| [docs/config.md](docs/config.md) | Example `loom.toml` |
| [docs/workspace.md](docs/workspace.md) | Intended Cargo workspace crates |
| [docs/observability.md](docs/observability.md) | Metrics, histograms, and acceptance targets |
| [docs/roadmap.md](docs/roadmap.md) | M1–M4 implementation plan, gates, and sibling dependencies |
| [docs/siblings.md](docs/siblings.md) | Boundary with `xdna`, `px13-mem`, and desktop consumers |

## Layout

The Cargo workspace lives under `crates/`. M1 implements `loom-wire`, `loomd` OpenAI passthrough, and a thin `/v1/systemone` gateway. M2 implements `loom-radix` prefix pinning and `loomctl replay-trace`. M3 implements config-driven routing, slot spill, `loom-arbiter`, Anthropic translation, and memguard. `loom-spec` remains an M4 stub.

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
│   ├── loomd/
│   └── loomctl/
├── docs/
├── loom.toml
└── Cargo.toml
```

Local bring-up, without taking `8080` from `llama-swap` yet:

```sh
just llama-smoke    # multi-slot llama-server on 127.0.0.1:8081
just flm            # flm serve --decision d1-omni:2b on 52625
# edit listen_tcp if 8080 is still occupied, then:
just run
just replay         # interleaved prefix-cache bench against loomd on 18080
```
