# SystemOne layout

SystemOne models answer typed questions on `POST /v1/systemone`. They are not chat models. A chat request that names one of them gets `501` and is told to use `/v1/systemone`.

## Workers

| Worker | Kind | Role | Example port |
| --- | --- | --- | --- |
| `npu-systemone` | `flm_systemone_http` | Primary. `flm serve --decision d1-omni:2b` on XDNA0 | `52625` |
| `gpu-kev` | `systemone_http` | GPU fallback. `kev-4b` | `8086` |
| `gpu-mammoth` | `systemone_http` | Larger GPU decision model. `mammoth-1` | `8083` |

A request `model` selects the worker that owns that name or alias. A `/v1/systemone` request with no model uses `npu-systemone`, and the route `fallback_worker` is `gpu-kev`.

`kev-4b` is a GPU GGUF today. It is the SystemOne fallback, not a chat model. git-guard keeps `[llm] enabled = false` until kev runs on the NPU.

On this laptop `gpu-kev` stays `loadable = false`. A busy NPU still selects that fallback worker, and `loomd` then refuses the load. An idle leftover `ggml-xdna` owner with no in-flight work does not count as busy: background SystemOne hands off to `npu-systemone`. Fallback stays configured and documented; it does not serve kev until that worker is enabled. A down `flm` process does not fall back to kev.

## Chat and embeddings

Chat stays on `gpu-primary` and the named `hybrid-spec` worker. `gpu-qwen` stays in the catalog with `loadable = false`. Embeddings stay on `gpu-embed-8b` and `gpu-embed-4b`. Rerank stays on `gpu-rerank`. Audio transcription stays on `gpu-asr`. Those workers are separate from the SystemOne table.

M5 names the SystemOne classify cascade with catalog aliases `auto` and `auto-code`. That cascade may run a live `/v1/systemone` classify. The local tiers stay config-driven. The cloud tier stays off, and cloud tests use a mock. M5 also puts `/v1/embeddings`, `/v1/rerank`, and `/v1/audio/transcriptions` on the same arbiter and memguard path as `/v1/systemone`.

`loomd` starts a SystemOne backend when a request needs it, waits until it answers, and unloads it after the idle TTL. `gpu-kev` stays configured with `loadable = false`.
