use anyhow::{Context, bail};
use clap::{Parser, Subcommand};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

#[derive(Parser, Debug)]
#[command(name = "loomctl", about = "loom control CLI")]
struct Args {
    #[arg(long, default_value = "127.0.0.1:8080")]
    addr: String,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Check that loomd is accepting HTTP.
    Status,
    /// Replay an interleaved coding plus subagent trace and report KV reuse.
    ReplayTrace {
        /// JSONL trace of primary turns and subagent bursts.
        trace: PathBuf,
        /// Fail if kv_cache_hit_ratio is below the M2 gate of 0.92.
        #[arg(long)]
        require_gate: bool,
    },
    /// Show pinned and spilled slots.
    Slots,
    /// List checkpoint files in the spill directory.
    SpillList,
    /// Evict spill checkpoint files.
    Evict,
    /// Show NPU owner, power source, and inflight leases.
    Npu,
    /// List held NPU leases.
    Leases,
    /// Compile a repo prefix snapshot for cold session restore.
    Prewarm {
        /// Repository root. `$HOME` is expanded by loomd.
        #[arg(long)]
        repo: PathBuf,
    },
}

#[derive(Debug, Deserialize)]
struct TraceEvent {
    kind: String,
    session: String,
    system: String,
    user: String,
    max_tokens: Option<u32>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    match args.command {
        Command::Status => status(&args.addr).await,
        Command::ReplayTrace {
            trace,
            require_gate,
        } => replay_trace(&args.addr, &trace, require_gate).await,
        Command::Slots => get_text(&args.addr, "/v1/admin/slots").await,
        Command::SpillList => get_text(&args.addr, "/v1/admin/spill").await,
        Command::Evict => post_text(&args.addr, "/v1/admin/spill/evict", "").await,
        Command::Npu => get_text(&args.addr, "/v1/npu").await,
        Command::Leases => get_text(&args.addr, "/v1/npu/leases").await,
        Command::Prewarm { repo } => {
            let body = serde_json::json!({ "repo": repo }).to_string();
            post_json(&args.addr, "/v1/admin/prewarm", &body).await
        }
    }
}

async fn get_text(addr: &str, path: &str) -> anyhow::Result<()> {
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    let text = http_exchange(addr, req.as_bytes()).await?;
    print!("{text}");
    Ok(())
}

async fn post_text(addr: &str, path: &str, body: &str) -> anyhow::Result<()> {
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let text = http_exchange(addr, req.as_bytes()).await?;
    print!("{text}");
    Ok(())
}

async fn post_json(addr: &str, path: &str, body: &str) -> anyhow::Result<()> {
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let text = http_exchange(addr, req.as_bytes()).await?;
    print!("{text}");
    if text.contains("200") {
        Ok(())
    } else {
        bail!("prewarm failed");
    }
}

async fn status(addr: &str) -> anyhow::Result<()> {
    let text = http_exchange(
        addr,
        b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await?;
    print!("{text}");
    if text.contains("200") && text.contains("ok") {
        Ok(())
    } else {
        bail!("loomd health check failed");
    }
}

async fn replay_trace(addr: &str, path: &PathBuf, require_gate: bool) -> anyhow::Result<()> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let mut sessions: HashMap<String, Vec<Value>> = HashMap::new();
    let mut prompt_tokens = 0u64;
    let mut cached_tokens = 0u64;
    let mut requests = 0u64;

    for (lineno, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let event: TraceEvent = serde_json::from_str(line)
            .with_context(|| format!("{}:{}", path.display(), lineno + 1))?;
        let history = sessions.entry(event.session.clone()).or_default();
        history.push(json!({"role": "user", "content": event.user}));

        let lane_eco = event.kind == "subagent";
        let body = json!({
            "model": "loom",
            "stream": false,
            "max_tokens": event.max_tokens.unwrap_or(if lane_eco { 16 } else { 32 }),
            "temperature": 0,
            "messages": std::iter::once(json!({"role": "system", "content": event.system}))
                .chain(history.iter().cloned())
                .collect::<Vec<_>>(),
        });
        let payload = serde_json::to_vec(&body)?;
        let mut req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nX-Loom-Session: {}\r\nConnection: close\r\n",
            payload.len(),
            event.session
        );
        if lane_eco {
            req.push_str("X-Loom-Lane: eco\r\n");
        }
        req.push_str("\r\n");
        let mut raw = req.into_bytes();
        raw.extend_from_slice(&payload);

        let response = http_exchange_bytes(addr, &raw).await?;
        let response_text = String::from_utf8_lossy(&response);
        if !response_text.contains("200") {
            bail!(
                "trace line {} failed:\n{}",
                lineno + 1,
                response_text.chars().take(500).collect::<String>()
            );
        }
        let json_body = response_text
            .split("\r\n\r\n")
            .nth(1)
            .context("missing HTTP body")?;
        let value: Value = serde_json::from_str(json_body.trim()).context("parse completion")?;
        let cache_n = value
            .pointer("/timings/cache_n")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let prompt_n = value
            .pointer("/timings/prompt_n")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        cached_tokens += cache_n;
        prompt_tokens += cache_n + prompt_n;
        requests += 1;

        if event.kind == "primary" {
            let content = value
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            history.push(json!({"role": "assistant", "content": content}));
        } else {
            sessions.remove(&event.session);
        }
    }

    let ratio = if prompt_tokens == 0 {
        0.0
    } else {
        cached_tokens as f64 / prompt_tokens as f64
    };
    println!("requests={requests}");
    println!("prompt_tokens={prompt_tokens}");
    println!("cached_tokens={cached_tokens}");
    println!("kv_cache_hit_ratio={ratio:.4}");
    if require_gate && ratio < 0.92 {
        bail!("kv_cache_hit_ratio {ratio:.4} is below the M2 gate of 0.92");
    }
    Ok(())
}

async fn http_exchange(addr: &str, req: &[u8]) -> anyhow::Result<String> {
    let bytes = http_exchange_bytes(addr, req).await?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

async fn http_exchange_bytes(addr: &str, req: &[u8]) -> anyhow::Result<Vec<u8>> {
    let mut stream = TcpStream::connect(addr)
        .await
        .with_context(|| format!("connect {addr}"))?;
    stream.write_all(req).await?;
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await?;
    Ok(buf)
}
