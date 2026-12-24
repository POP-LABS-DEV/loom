# Zero-allocation streaming hot path (`loom-wire`)

`loom` forbids full JSON DOM parsing (`serde_json::Value`) on the hot path.

## Request path (zero-copy scan plus vectored splice)

1. Read the incoming HTTP body into a pooled, reusable `BytesMut` slab preallocated at startup. The example config sets `slab_pool_mb = 256`.
2. Run a streaming, zero-allocation byte scanner (`memchr` plus a minimal JSON lexer state machine) to locate byte spans for `"model"`, `"stream"`, `"max_tokens"`, `"id_slot"`, and `"messages"` slices. Feed the message spans directly into `blake3::Hasher`.
3. **Scatter-gather (`writev`) prefix splice.** Locate the opening `{` of the JSON object and transmit two zero-copy `Bytes` slices upstream:
   - Slice 0 (stack-formatted via `itoa`): `{"id_slot":2,"cache_prompt":true,`
   - Slice 1 (zero-copy `Bytes::slice`): `&raw_body[open_brace + 1..]`

If the client already specified `"id_slot"`, overwrite in place or honor the client override per policy.

## Response path (zero-alloc SSE passthrough)

Forward upstream `Bytes` chunks straight to the downstream socket. Scan only for `\n\n` event boundaries (`memchr2`) and for final `usage` / `timings` metadata frames. Those frames update radix token counts and Prometheus counters.

## CI enforcement

A dedicated integration test installs a counting `#[global_allocator]` and asserts **0 heap allocations per forwarded SSE chunk** after connection and slab warmup.

Acceptance targets for this path are in [observability.md](observability.md): `router_ingress_us` under 150 µs p99 on a 50k-token payload, and `sse_passthrough_us` under 20 µs p99 with 0 heap allocations.

M5 adds a slab-bounded canonicalize pass before radix hashing: deterministic tool-definition key order, and session-stable pins for volatile top-of-prompt timestamps. M6 may splice Anthropic `cache_control` breakpoints on outbound cloud requests. Neither change relaxes the 0-alloc SSE rule on local passthrough. Cloud redaction uses bounded pooled buffers on the `loom-scrub` path only.
