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

## Coupling to `ggml-xdna`

Milestone M4 is coupled to `ggml-xdna` P3b. The in-process FFI worker needs `libggml-xdna.so` from `~/Engineering/xdna` before NPU drafting can run. See [roadmap.md](roadmap.md) and [siblings.md](siblings.md).
