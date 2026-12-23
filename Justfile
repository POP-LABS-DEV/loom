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

# loomd binds 8080. Stop llama-swap first: systemctl --user stop llama-swap
run:
    cargo run -p loomd -- --config loom.toml
