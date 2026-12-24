# Speculative draft/verify orchestration (`loom-spec`)

Two tiers sit behind a single `Backend` trait. Both coordinate with `loom-arbiter` whenever `XDNA0` is required.

## Tier A — in-process tight coupling (`loom-spec-worker`)

This worker is Rust FFI over `libllama` plus `libggml-xdna.so`.

- It acquires a **P1 interactive** NPU lease from `loom-arbiter` before opening its `xrt::hw_context` on `XDNA0`, so any idle `flm serve` context has released `/dev/accel/accel0`.
- It loads the draft model (1.7B–4B quantized) on `XDNA0` and the target model (31B–70B) on `ROCm0` (`hipBLASLt`) or `Vulkan0` inside a single process. Unified memory is shared with zero HTTP serialization, and the worker has full access to raw logits and logprobs for exact rejection sampling.

### Adaptive speculation depth

`K` ranges over `[1, 16]`. The worker tracks an exponentially weighted moving average of token acceptance rate `α` per session:

```text
α_t = (1 - λ) α_{t-1} + λ · (n_accepted / K)
```

It raises `K` on high-predictability code edits and drops to `K = 1` (or bypasses drafting) on high-entropy prose. The example worker in `loom.toml` uses `k_min = 1` and `k_max = 12`.

### Hybrid prompt-lookup plus NPU drafting

NPU drafts pair with an in-memory suffix automaton built over the active request's code and context buffer. For refactoring and diff edits where 60%–80% of output tokens already appear verbatim in the prompt, suffix-automaton proposals cost microseconds and zero NPU cycles.

Verified tokens stream over a lock-free SPSC ring directly into `loom-wire`'s HTTP SSE responder.

## Tier B — heterogeneous subagent offload (out-of-process HTTP / UDS)

`loom` intercepts low-complexity agent requests and dispatches them to a resident `XDNA0` sidecar or tiny model worker. Match keys are a model alias, `X-Loom-Lane: eco`, system-prompt or low-`max_tokens` rules, or an optional internal SystemOne complexity classifier. The 40-CU GPU's KV cache and compute queues stay untouched.

On-demand model loading and unloading uses `llama-server`'s native `/models/load` and `/models/unload` router API, or a supervised process pool with a strict memory budget.

The example routes in [config.md](config.md) send `X-Loom-Lane: eco` requests with `max_tokens_lte = 256` to `npu-resident` on the ephemeral slot class, and send the default primary coding route to `gpu-primary` on the primary slot class.

M5 adds per-worker `speculation_profile` values: `xdna-suffix`, `mtp`, `eagle3`, `dflash2`, `dspark`, `lilicorr`, and `ngram-cache`. The n-gram cache can run with a draft model or alone when Voxtype or `file-golem` holds the NPU. `mtp`, `eagle3`, `dflash2`, `dspark`, and `lilicorr` wrap llama.cpp `draft-mtp`, `draft-eagle3`, `draft-dflash2`, `draft-dspark`, and `draft-lilicorr` and run when the matching draft GGUF is configured. Those GPU drafts do not take an NPU lease unless `draft_device` or `target_device` is `XDNA0`. A missing, unloadable, or incompatible draft fails closed and does not fall back to `xdna-suffix`.

## Coupling to `ggml-xdna`

Milestone M4 is coupled to `ggml-xdna` P3b. The in-process FFI worker needs `libggml-xdna.so` from `~/Engineering/xdna` before NPU drafting can run. See [roadmap.md](roadmap.md) and [siblings.md](siblings.md).

`loom-spec` now contains the adaptive-K loop, suffix-automaton lookup, greedy verify, a mock engine, and a lazy `libllama` FFI path. `loomd` sends `local_spec_ffi` chat to that worker instead of HTTP-forwarding it. The arbiter drains an idle owner and runs the configured unload hook before a different owner opens the NPU.

On 2026-12-23 the live code-edit bench used Qwen2.5-72B-Instruct Q4_K_M on `ROCm0` and Qwen2.5-1.5B-Instruct Q4_K_M on `XDNA0`, 256 generated tokens, after an untimed warmup. Target-only greedy was 4.313 tok/s in 59.36 s. Speculative decode was 5.653 tok/s in 45.29 s, a 1.31x wall-clock speedup. That run exact-matched the greedy text. A later split can still come from the llama.cpp width-1 versus batched-verify hairline ties tracked as `bd-ywc`. A CPU draft can be faster than the `XDNA0` draft because the CPU has more memory bandwidth; the M4 path still drafts on `XDNA0`.
