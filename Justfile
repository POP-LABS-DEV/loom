home := env_var("HOME")
llama_server := home / "Engineering/llama.cpp/build/bin/llama-server"
coding_model := home / "Models/LLMs/qwen3.8-flash-next-uncensored/Qwen3.8-Flash-Next-Uncensored-Q4_K_M-00001-of-00003.gguf"
smoke_model := home / "Models/LLMs/gemma-4-31b-heretic/gemma-4-31B-it-uncensored-heretic-Q6_K.gguf"

default:
    @just --list

status:
    @cargo run -q -p loomctl -- status || echo "loomd is not running"

build:
    cargo build --workspace

check:
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets -- -D warnings
    cargo test --workspace

test:
    cargo test --workspace

fmt:
    cargo fmt --all

# Dedicated llama-server for loom. Does not start llama-swap.
# The 120 GiB Qwen shards can trip earlyoom on this laptop; use llama-smoke for a live check.
spill_dir := "/tmp/loom-slots"

llama:
    mkdir -p {{spill_dir}}
    {{llama_server}} --host 127.0.0.1 --port 8081 \
      -m {{coding_model}} \
      -ngl 999 -fa on -c 65536 --parallel 4 --jinja \
      --cache-prompt --slots --slot-save-path {{spill_dir}}

llama-smoke:
    mkdir -p {{spill_dir}}
    {{llama_server}} --host 127.0.0.1 --port 8081 \
      -m {{smoke_model}} \
      -ngl 999 -fa on -c 16384 --parallel 4 --jinja \
      --cache-prompt --slots --slot-save-path {{spill_dir}}

replay:
    cargo run -q -p loomctl -- --addr 127.0.0.1:18080 replay-trace tests/fixtures/opencode-interleaved.jsonl --require-gate

# SystemOne sidecar on the NPU. Pull first with: flm pull d1-omni:2b
flm:
    flm serve --decision d1-omni:2b --host 127.0.0.1 --port 52625

# loomd binds 8080.
run:
    cargo run -p loomd -- --config loom.toml

# Live greedy/spec bench. Set LOOM_SPEC_TARGET and LOOM_SPEC_DRAFT to local GGUFs.
spec_target := env_var_or_default("LOOM_SPEC_TARGET", "")
spec_draft := env_var_or_default("LOOM_SPEC_DRAFT", "")
llama_lib_dir := home / "Engineering/llama.cpp/build/bin"
xdna_backend := home / "Engineering/xdna/build/libggml-xdna.so"

spec-bench:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ -z "{{spec_target}}" || -z "{{spec_draft}}" ]]; then
      echo "set LOOM_SPEC_TARGET and LOOM_SPEC_DRAFT to local GGUF paths" >&2
      exit 1
    fi
    LD_LIBRARY_PATH={{llama_lib_dir}}:{{home}}/Engineering/xdna/build \
    cargo run -q -p loom-spec --bin loom-spec-bench --release -- \
      --target-model {{spec_target}} \
      --draft-model {{spec_draft}} \
      --llama-lib-dir {{llama_lib_dir}} \
      --xdna-backend {{xdna_backend}} \
      --target-device ROCm0 \
      --draft-device XDNA0 \
      --n-ctx 2048 \
      --max-tokens 256 \
      --prompt "Rewrite this Rust file so parsing never panics. Every function must return Result, reject empty input and port 0, and the file must include unit tests for success and failure. Return only the updated Rust code.\n\nuse std::net::SocketAddr;\n\npub fn parse_port(text: &str) -> u16 {\n    text.parse().unwrap()\n}\n\npub fn parse_ports(text: &str) -> Vec<u16> {\n    text.split(',').map(|part| parse_port(part.trim())).collect()\n}\n\npub fn parse_bind(text: &str) -> SocketAddr {\n    text.parse().unwrap()\n}"
