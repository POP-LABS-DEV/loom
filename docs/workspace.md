# Cargo workspace layout

The source spec defines this workspace. Empty crate directories already exist under `crates/`. There is no `Cargo.toml` and no source yet.

| Crate | Responsibility | Purity / hot-path |
| --- | --- | --- |
| `loom-core` | `PrefixKey`, `SlotId`, `WorkerId`, `SlotClass`, `NpuPriority`, `RouteDecision`, `Clock` trait | Pure |
| `loom-radix` | Compressed BLAKE3 prefix radix tree, protected-slot LRU, bounded-load consistent ring | Pure |
| `loom-wire` | Zero-alloc JSON field scanner, `writev` payload splicer, `memchr2` SSE framer, slab pool | Pure (0-alloc tested) |
| `loom-arbiter` | `NpuLeaseManager`, P0/P1/P2 priority queues, `.xclbin` owner handoff, AC/battery power policy | Core scheduler |
| `loom-spec` | Adaptive-K speculative state machine, suffix-automaton prompt lookup, `libllama` FFI bridge | Hot-path |
| `loom-backend` | `Backend` trait: `LlamaServerHttp` (UDS/TCP plus `/slots` checkpointing), `FlmSystemOne`, `LocalSpecWorker`, `XdnaSidecar` | I/O |
| `loom-metrics` | `quanta` TSC timers, HDR histograms, Prometheus `/metrics` exporter | Observability |
| `loomd` | `hyper` 1.x HTTP/1.1 plus HTTP/2 server, OpenAI, Anthropic, `/v1/systemone`, `/v1/npu/lease`, SIGHUP reload | Binary |
| `loomctl` | CLI: `status`, `slots`, `spill-list`, `evict`, `npu`, `leases`, `replay-trace`, `bench` | Binary |

`tests/` is reserved for the counting-allocator SSE integration test named in the wire spec.

Layer 3 `loom-memguard` is specified by `~/Engineering/px13-mem` as a background task inside `loomd`. It is not a separate crate in the loom workspace table. When that work starts, keep it inside `loomd` and leave OS slice policy in `px13-mem`.
