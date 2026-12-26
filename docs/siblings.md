# Sibling repos and the memory-governance boundary

`loom` is the inference router and NPU lease arbiter. It is a sibling of the other local spec repos under `~/Engineering`.

## `~/Engineering/xdna`

`xdna` is the NPU runtime: `libxdna`, `registry.toml`, `libggml-xdna.so`, and `libxdna-parakeet.so`. `px13-face` already points at that path. `loom` M4 needs `ggml-xdna` P3b for the in-process speculative worker. P4 runs the live Voxtype Parakeet encoder on `XDNA0`. `loom` M1 can start with a thin `/v1/systemone` passthrough to `flm serve` before `libggml-xdna.so` exists.

The multitenancy research in `~/Engineering/xdna/docs/multitenancy.md` assigns `/dev/accel/accel0` arbitration to `loom`. Desktop consumers call `loom` rather than `flm` ports.

## `~/Engineering/px13-mem`

`px13-mem` is the RAM and unified-memory governor and slice scheduler. It owns:

- Layer 1: boot TTM/GTT ceiling, `zram`, sysctl, and kernel accounting patches
- Layer 2: `uwsm` plus systemd slice topology and `systemd-oomd`
- Layer 4: the `ram-profile` CLI and Waybar status

Layer 3 `loom-memguard` runs inside `loomd`. It watches kernel PSI, `MemAvailable`, GTT usage, `/run/loom/slots`, and `ai-inference.slice` `memory.high`. It sheds AI memory on a four-stage ladder and exposes `POST /v1/admin/memory-budget`. `ram-profile` calls that endpoint after it mutates live cgroup limits.

Compositor protection must survive a `loomd` crash. That is why Layers 1, 2, and 4 stay in `px13-mem`. The full shedding ladder and `[memory_guard]` keys are specified in `~/Engineering/px13-mem/docs/spec.md` and summarized in [config.md](config.md).

`px13-mem` Phase 4 is coupled to `loom` M3.

## Desktop consumers

- `file-golem` (P3.5) and `fs-guard` (P3.3) should call `POST /v1/systemone` on `loom` as soon as M1 lands.
- Voxtype Parakeet encoding is a P0 realtime NPU consumer. It takes a loom lease for each live encode window.
- `bastion` is the coding-agent sandbox on Track A of the xdna multitenancy research. It does not sit on the `loom` request path.
- Sentinel is unimplemented. `loom-scrub` starts from a local fixture policy; Sentinel and `fs-policy.toml` can supply rules later. WarTable consumes the flight-recorder schema. `hypr-agentd` remains the desktop agent runtime. Any configured `remote_http` worker can receive spill, including the Dell T630, a personal-cloud VM, or a hosted GPU box. Colab-style runtimes are an M7 batch lane, not interactive spill.
- Loom does not own vector search, RAG chunking, agent loops, or MCP tool execution.

## Upstream PR targets

The loom spec names these upstreams: `llama.cpp` (`/slots` save/restore edge cases, `id_slot` interaction with `/v1/chat/completions`, `ggml-xdna` dynamic backend hooks), `hyper` / `bytes` zero-copy buffer ergonomics, and FastFlowLM clean XRT hardware-context release API.

Local trees already present on this machine include `~/Engineering/llama.cpp`. FastFlowLM (`flm`) is the SystemOne sidecar behind `http://127.0.0.1:52625` in the example config.
