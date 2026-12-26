# Architecture

`loom` is a stripped-down, zero-allocation Rust inference router and local NPU arbitrator for heterogeneous unified-memory hardware such as a Strix Halo Ryzen AI MAX+ 395 with an XDNA 2 NPU, a Radeon 8060S iGPU, and 128 GB of RAM. It sits on `127.0.0.1:8080` and `/run/loom/loom.sock` between local consumers and local inference backends.

Consumers include coding agents (`agy` / Antigravity CLI, `OpenCode CLI`, Cursor, Claude-compatible harnesses, MCP tools) and always-on desktop daemons (`fs-guard`, `file-golem`, Voxtype). Backends include `llama-server`, in-process `libllama` plus `libggml-xdna.so` speculative workers, and `flm serve` SystemOne sidecars.

## Daily workloads

Local agentic coding and desktop automation hammer heterogeneous NPU plus iGPU hardware with three competing, asymmetric workloads:

1. **Primary coding session.** Holds a 40k–100k token KV cache for the system prompt, repo context, tool definitions, and multi-turn edit history.
2. **Ephemeral subagents.** Background bursts (`explore`, `title`, `summary`, `compaction`, commit-message generation, embeddings) with different system prompts or truncated prefixes.
3. **Concurrent NPU consumers.** Always-on SystemOne daemons (`file-golem`, `fs-guard` pre-tool command checks, screenshot routing) running `d1-omni` on `flm serve` compete for `/dev/accel/accel0` against `libggml-xdna.so` speculative drafting and Voxtype Parakeet encoding.

## Why default `llama-server` and existing proxies fall short

- **KV-cache thrashing.** `llama-server`'s built-in Longest Common Prefix (LCP) slot allocator frequently assigns a subagent or branched turn onto the primary session's slot, evicting 50k+ tokens of KV state and forcing two full re-prefills when control returns to the main loop.
- **Lifecycle proxies are blind to KV locality.** Tools like `llama-swap` handle loading and unloading model processes, and they do not perform prefix-radix slot pinning, protected slot classes, automatic NVMe/`tmpfs` `/slots` cold-spill checkpointing, or cross-device speculative draft/verify orchestration.
- **XRT `/dev/accel/accel0` context contention.** Under Linux `amdxdna` plus XRT `2.25.0`, two processes can share the 6×8 AIE2P tile array only when loading the same `.xclbin` UUID. Loading a different `.xclbin` (for example `libggml-xdna.so` starting a speculative draft while `flm serve` holds an active `d1-omni` context) fails with `-EBUSY`. Without a central lease arbiter, background daemons and interactive coding constantly collide.
- **DOM allocation tax.** Typical HTTP LLM proxies deserialize an entire 60k-token JSON request into a `serde_json::Value` tree just to inspect `"model"` or inject routing metadata, and re-serialize every incoming SSE token chunk. That adds allocator jitter and tail latency.

## System layout

```text
  Coding Agents (agy, OpenCode, IDE)     Desktop & Security Daemons
  - OpenAI /v1/chat/completions          - fs-guard (P3.3 pre-tool firewall)
  - OpenAI /v1/responses                 - file-golem (P3.5 FS organizer)
  - Anthropic /v1/messages               - Voxtype / Screenshot router
                 |                                      |
                 +------------------+-------------------+
                                    | (127.0.0.1:8080 or /run/loom/loom.sock)
                                    v
  +------------------------------------------------------------------------+
  |                           loomd (Rust Daemon)                          |
  |                                                                        |
  |  +------------------+   +--------------------+   +------------------+  |
  |  | loom-wire        |-->| loom-radix         |-->| Policy & Slot    |  |
  |  | Zero-DOM scan +  |   | BLAKE3 chunk tree  |   | Scheduler        |  |
  |  | writev splice    |   | + protected leases |   | (LCP + spill)    |  |
  |  +--------+---------+   +--------------------+   +--------+---------+  |
  |           |                                               |            |
  |           | (/v1/systemone & XDNA0 leases)                |            |
  |           v                                               v            |
  |  +---------------------------------+   +----------------------------+  |
  |  | loom-arbiter (NpuLeaseManager)  |   | Zero-Alloc SSE Passthrough |  |
  |  | - P0 realtime / P1 interactive  |   | Pooled BytesMut slabs +    |  |
  |  |   / P2 background priority Q    |   | memchr2 frame scanner      |  |
  |  | - XRT .xclbin release & handoff |   +-------------+--------------+  |
  |  | - AC/Battery fallback policy    |                 |                 |
  |  +--------+-------------------+----+                 |                 |
  +-----------|-------------------|----------------------|-----------------+
              |                   |                      |
              v                   v                      v
  +-------------------+ +--------------------+ +-------------------------+
  | SystemOne Pool    | | In-Process Hybrid  | | Primary GPU Pool        |
  | - flm serve       | | Speculative Worker | | llama-server            |
  |   (XDNA0 d1-omni) | | (libllama FFI:     | | (ROCm0 / Vulkan0)       |
  | - Vulkan0 / remote| |  XDNA0 draft +     | | --parallel N, /slots    |
  |   burst fallback  | |  ROCm0/Vulkan0     | | (31B-70B models)        |
  |   (kev-4b / d1)   | |  target verify)    | |                         |
  +-------------------+ +--------------------+ +-------------------------+
```

## Core subsystems

| Subsystem | Role |
| --- | --- |
| `loom-wire` | Zero-DOM JSON scan, `writev` splice, and SSE passthrough |
| `loom-radix` | BLAKE3 prefix tree, protected slot leases, LCP plus spill scheduling |
| `loom-arbiter` | `NpuLeaseManager`, P0/P1/P2 queues, `.xclbin` handoff, AC/battery policy |
| `loom-spec` | Adaptive-K speculative decoding and suffix-automaton prompt lookup |
| SystemOne pool | `flm serve` on `XDNA0`, with Vulkan or remote burst fallback |
| Hybrid speculative worker | In-process `XDNA0` draft plus `ROCm0`/`Vulkan0` target verify |
| Primary GPU pool | `llama-server` with `--parallel N` and `/slots` for 31B–70B models |
| `loom-memguard` | PSI and unified-memory shedding inside `loomd` |
| M5 canonicalize / auto-router / local AI bus | Tool-schema pins, `auto` cascade, embeddings, rerank, audio, coalescing |
| M6 `loom-scrub` / fleet / flight recorder | Cloud redaction from a local fixture, laptop power policy, config-driven remote workers, response cache, trace replay |
| M7 batch lane | Colab-style submit/poll/fetch; interactive chat stays local or on a remote HTTP worker |

Later tracks add `loom-scrub` on the cloud egress path, a local AI bus for embeddings, rerank, and audio, remote workers, and a flight recorder. Those stay behind M5–M7. `loomd` does not become a vector database, RAG chunker, agent loop, MCP tool runner, or notebook IDE. See the Non-Goals section in [spec.md](spec.md).

The remaining docs cover each subsystem in full. The complete source text is in [spec.md](spec.md).
