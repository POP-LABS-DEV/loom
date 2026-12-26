# SystemOne layout

SystemOne models answer typed questions on `POST /v1/systemone`. They are not chat models. A chat request that names one of them gets `501` and is told to use `/v1/systemone`.

## Workers

| Worker | Kind | Role | Example port |
| --- | --- | --- | --- |
| `npu-systemone` | `flm_systemone_http` | Primary. `flm serve --decision d1-omni:2b` on XDNA0 | `52625` |
| `gpu-mammoth` | `systemone_http` | GPU decision model. `mammoth-1` when a client names it | `8083` |

A request `model` selects the worker that owns that name or alias. A `/v1/systemone` request with no model uses `npu-systemone`. The SystemOne routes omit `fallback_worker`.

`mammoth-1` is an explicit GPU decision model. Naming `mammoth-1`, `mammoth`, `decider`, or `systemone` routes to `gpu-mammoth`. It is not an automatic fallback when the NPU is busy. `gpu-mammoth` shares the exclusive `local-llm` group with gemma, so loading mammoth unloads gemma.

On this laptop a busy NPU has no GPU SystemOne fallback. P2 on battery still defers. With no fallback, a busy NPU waits for the lease and then returns `503`. Gemma stays loaded. An idle leftover `ggml-xdna` owner with no in-flight work does not count as busy: background SystemOne hands off to `npu-systemone`. A down `flm` process does not start a GPU worker.

## Chat and embeddings

Chat stays on `gpu-primary`. `gpu-qwen` stays in the catalog with `loadable = false`. Embeddings stay on `gpu-embed-8b` and `gpu-embed-4b`. Rerank stays on `gpu-rerank`. Audio transcription stays on `gpu-asr`. Those workers are separate from the SystemOne table.

M5 names the SystemOne classify cascade with catalog aliases `auto` and `auto-code`. That cascade may run a live `/v1/systemone` classify. The local tiers stay config-driven. The cloud tier stays off, and cloud tests use a mock. M5 also puts `/v1/embeddings`, `/v1/rerank`, and `/v1/audio/transcriptions` on the same arbiter and memguard path as `/v1/systemone`.

`loomd` starts a SystemOne backend when a request needs it, waits until it answers, and unloads it after the idle TTL.

## Audio classification

Loom has no dedicated audio-classifier model. Classification of a clip is a two-step client flow:

1. `POST /v1/audio/transcriptions` with Qwen3-ASR-0.6B
2. `POST /v1/systemone` with the transcript as `state` and a `choice` or `noul` question for `d1-omni:2b`

SenseVoice emotion and event tokens stay unused.
