# Prefix-cache affinity, slot pinning, and cold-spill

## Tokenizer-free chunk fingerprinting (`loom-radix`)

Running BPE tokenization inside the router couples the proxy to model vocabularies and wastes CPU. Instead, `loom` hashes normalized 256-byte chunks over the request's `system` prompt and `messages[0..k]` using SIMD-accelerated BLAKE3 (greater than 4 GB/s on Zen 5). The result is a compact sequence of `u64` chunk hashes (`PrefixKey`) produced in microseconds.

## Compressed radix tree

The tree maps `PrefixKey` sequences to:

```text
SlotState { worker_id, slot_id, class, last_used_ns, est_tokens, checkpoint_path }
```

## Protected slot reservation classes

`llama-server`'s `--parallel N` slots are partitioned into explicit pools:

- **Protected Primary Pool** (for example slots `0..1`). Exclusively holds long-context interactive sessions (more than 8k estimated tokens, or matching an explicit `X-Loom-Session` header). Ephemeral subagents never evict a primary slot.
- **Ephemeral Burst Pool** (for example slots `2..N-1`). Serves short subagent calls, linting, and one-shot queries with aggressive LRU reuse.

## Explicit `llama-server` injection

`loom` injects `"id_slot": <int>` and `"cache_prompt": true` directly into the upstream JSON payload so `llama-server` deterministically binds the request to the chosen KV slot.

## Bounded-load consistent hashing (multi-worker)

When fanning out across multiple backends (for example local PX13 plus any configured `remote_http` worker), `loom` hashes the leading system/repo prefix onto a 128-vnode consistent ring with a bounded-load ceiling of `c = 1.25 × mean load`. Hot prefixes stay sticky, and burst queues still receive work.

## Automatic NVMe / `tmpfs` cold-spill slot checkpointing

When all protected primary slots are occupied and a new long-context session arrives:

1. `loom` selects the LRU idle primary slot `s` and issues `POST /slots/{s}?action=save` to `llama-server`, saving its KV cache to `/run/loom/slots/<prefix_hash>.bin`. That directory is backed by `tmpfs` within the 128 GB RAM, or by Gen4 NVMe when RAM is tight.
2. `loom-radix` updates that prefix leaf from `Resident(s)` to `Spilled(path)` and assigns the newly freed slot to the incoming session.
3. When the evicted session resumes on its next turn, `loom` issues `POST /slots/{s}?action=restore` before forwarding the completion. A 50k+ token KV cache recovers in about 100–400 ms instead of burning seconds on a full re-prefill.
4. A background janitor enforces a configurable byte budget (`max_spill_bytes`) using LRU eviction on checkpoint files.

Spill configuration lives in `[spill]` in [config.md](config.md): `dir`, `max_bytes`, and `min_tokens_to_spill`.

M5 fingerprints the canonicalized prompt, not the raw client key order. `loomctl prewarm` writes `/run/loom/slots/repo-<hash>.bin` for an idle AC restore. After unified-KV spill accounting lands, `--kv-unified` is the intended default and spill uses the shared pool rather than a private cache per slot. The stuck-loop detector stores a rolling BLAKE3 of recent assistant and tool-error turns on the session leaf.
