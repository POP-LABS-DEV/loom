# Cargo workspace layout

The source spec defines this workspace. The crates below are the intended layout. M1–M4 crates already exist in this tree. `loom-scrub` is an M6 crate.

| Crate | Responsibility | Purity / hot-path |
| --- | --- | --- |
| `loom-core` | `PrefixKey`, `SlotId`, `WorkerId`, `SlotClass`, `NpuPriority`, `RouteDecision`, `Clock` trait | Pure |
| `loom-radix` | Compressed BLAKE3 prefix radix tree, protected-slot LRU, bounded-load consistent ring, M5 stuck-loop hashes | Pure |
| `loom-wire` | Zero-alloc JSON field scanner, `writev` payload splicer, `memchr2` SSE framer, slab pool, M5 canonicalize, M6 cloud `cache_control` splice | Pure (0-alloc tested) |
| `loom-arbiter` | `NpuLeaseManager`, P0/P1/P2 priority queues, `.xclbin` owner handoff, AC/battery power policy | Core scheduler |
| `loom-spec` | Adaptive-K speculative state machine, suffix-automaton prompt lookup, `libllama` FFI bridge, M5 speculation profiles | Hot-path |
| `loom-backend` | `Backend` trait: `LlamaServerHttp` (UDS/TCP plus `/slots` checkpointing), `FlmSystemOne`, `LocalSpecWorker`, `XdnaSidecar`, `RemoteHttp`, M7 batch adapters | I/O |
| `loom-metrics` | `quanta` TSC timers, HDR histograms, Prometheus `/metrics` exporter, M6 flight-recorder flush | Observability |
| `loom-scrub` | Cloud-path secret and PII redaction, session tokens, bounded reverse SSE rewrite | Cloud path only |
| `loomd` | `hyper` 1.x HTTP/1.1 plus HTTP/2 server, OpenAI, Anthropic, `/v1/systemone`, `/v1/embeddings`, `/v1/rerank`, `/v1/audio/transcriptions`, `/v1/npu/lease`, SIGHUP reload | Binary |
| `loomctl` | CLI: `status`, `slots`, `spill-list`, `evict`, `npu`, `leases`, `replay-trace`, `prewarm`, `replay`, `bench` | Binary |

`tests/` is reserved for the counting-allocator SSE integration test named in the wire spec.

Layer 3 `loom-memguard` is specified by `~/Engineering/px13-mem` as a background task inside `loomd`. It is not a separate crate in the loom workspace table. When that work starts, keep it inside `loomd` and leave OS slice policy in `px13-mem`.
