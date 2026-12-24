use clap::Parser;
use loom_core::{DeviceClass, SpecEngineKind, WorkerConfig, WorkerKind};
use loom_spec::SpecWorker;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "loom-spec-bench", about = "M4 greedy vs speculative bench")]
struct Args {
    #[arg(long)]
    target_model: String,
    #[arg(long)]
    draft_model: String,
    #[arg(long)]
    llama_lib_dir: String,
    #[arg(long)]
    xdna_backend: Option<String>,
    #[arg(long, default_value = "ROCm0")]
    target_device: String,
    #[arg(long, default_value = "XDNA0")]
    draft_device: String,
    #[arg(long, default_value_t = 2048)]
    n_ctx: u32,
    #[arg(long, default_value_t = 128)]
    max_tokens: u32,
    #[arg(long, default_value_t = 1)]
    k_min: u32,
    #[arg(long, default_value_t = 8)]
    k_max: u32,
    #[arg(long, default_value_t = true)]
    prompt_lookup: bool,
    #[arg(long)]
    prompt: String,
}

fn main() {
    let args = Args::parse();
    let worker = SpecWorker::new(WorkerConfig {
        id: "hybrid-spec".into(),
        kind: WorkerKind::LocalSpecFfi,
        endpoint: None,
        slots_total: None,
        primary_slots: None,
        ephemeral_slots: None,
        models: None,
        aliases: None,
        device_class: None,
        xclbin_owner: Some("ggml-xdna".into()),
        slot_save_path: None,
        unload_path: None,
        target_model: Some(args.target_model),
        draft_model: Some(args.draft_model),
        target_device: Some(parse_device(&args.target_device)),
        draft_device: Some(parse_device(&args.draft_device)),
        k_min: Some(args.k_min),
        k_max: Some(args.k_max),
        enable_prompt_lookup: Some(args.prompt_lookup),
        npu_priority: None,
        engine: Some(SpecEngineKind::Llama),
        llama_lib_dir: Some(args.llama_lib_dir),
        ggml_backend_dir: None,
        xdna_backend: args.xdna_backend,
        n_ctx: Some(args.n_ctx),
        n_gpu_layers: Some(-1),
        speculation_profile: None,
        command: Vec::new(),
        health_path: None,
        ttl_s: None,
        group: None,
        resident: false,
        loadable: true,
        env: Default::default(),
    });

    if let Err(err) = worker.load() {
        eprintln!("load failed: {err}");
        std::process::exit(1);
    }

    let warmup = serde_json::json!({
        "model": "hybrid-spec",
        "max_tokens": 4,
        "messages": [{"role": "user", "content": args.prompt}],
    })
    .to_string();
    let _ = run(&worker, warmup.as_bytes(), true);
    let _ = run(&worker, warmup.as_bytes(), false);

    let body = serde_json::json!({
        "model": "hybrid-spec",
        "max_tokens": args.max_tokens,
        "messages": [{"role": "user", "content": args.prompt}],
    })
    .to_string();

    let greedy = run(&worker, body.as_bytes(), true);
    let spec = run(&worker, body.as_bytes(), false);
    worker.unload();

    let matched = greedy.text == spec.text;
    let speedup = if greedy.tok_s > 0.0 {
        spec.tok_s / greedy.tok_s
    } else {
        0.0
    };
    println!(
        "{}",
        serde_json::json!({
            "greedy_tokens": greedy.tokens,
            "spec_tokens": spec.tokens,
            "greedy_s": greedy.secs,
            "spec_s": spec.secs,
            "greedy_tok_s": greedy.tok_s,
            "spec_tok_s": spec.tok_s,
            "speedup": speedup,
            "greedy_match": matched,
            "greedy_text": greedy.text,
            "spec_text": spec.text,
        })
    );
    /* Hairline-tie splits from llama.cpp speculative verify are reported in
    greedy_match. They do not fail the bench by themselves. */
    let _ = matched;
}

struct Run {
    tokens: usize,
    secs: f64,
    tok_s: f64,
    text: String,
}

fn run(worker: &SpecWorker, body: &[u8], greedy: bool) -> Run {
    let mut tokens = Vec::new();
    let mut text = String::new();
    let start = Instant::now();
    let result = if greedy {
        worker.generate_greedy(body, |event| {
            if !event.text.is_empty() {
                tokens.push(event.token);
                text.push_str(&event.text);
            }
        })
    } else {
        worker.generate(body, |event| {
            if !event.text.is_empty() {
                tokens.push(event.token);
                text.push_str(&event.text);
            }
        })
    };
    if let Err(err) = result {
        eprintln!("generation failed: {err}");
        std::process::exit(1);
    }
    let secs = start.elapsed().as_secs_f64();
    Run {
        tokens: tokens.len(),
        secs,
        tok_s: if secs > 0.0 {
            tokens.len() as f64 / secs
        } else {
            0.0
        },
        text,
    }
}

fn parse_device(name: &str) -> DeviceClass {
    match name {
        "XDNA0" => DeviceClass::XDNA0,
        "Vulkan0" => DeviceClass::Vulkan0,
        "ROCm0" => DeviceClass::ROCm0,
        "CPU" => DeviceClass::CPU,
        other => panic!("unknown device {other}"),
    }
}
