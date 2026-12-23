use loom_core::Config;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{Duration, sleep};

#[tokio::test]
async fn routes_by_header_and_anthropic_protocol() {
    let chat_body = Arc::new(std::sync::Mutex::new(String::new()));
    let chat = spawn_mock("chat", true, Some(Arc::clone(&chat_body))).await;
    let eco = spawn_mock("eco", false, None).await;
    let loom_addr = free_addr().await;
    let metrics_addr = free_addr().await;
    let cfg = format!(
        r#"
        [server]
        listen_tcp = "{loom_addr}"
        listen_uds = ""
        metrics_addr = "{metrics_addr}"
        slab_pool_mb = 8
        slab_bytes = 65536

        [[worker]]
        id = "gpu-primary"
        kind = "llama_server_http"
        endpoint = "http://{chat}"
        slots_total = 4
        primary_slots = [0, 1]
        ephemeral_slots = [2, 3]

        [[worker]]
        id = "eco-worker"
        kind = "llama_server_http"
        endpoint = "http://{eco}"
        slots_total = 1
        primary_slots = [0]

        [[route]]
        name = "eco-subagent"
        match_header = {{ "X-Loom-Lane" = "eco" }}
        max_tokens_lte = 256
        target_worker = "eco-worker"
        slot_class = "ephemeral"

        [[route]]
        name = "anthropic-messages"
        match_path = "/v1/messages"
        protocol = "anthropic"
        target_worker = "gpu-primary"
        slot_class = "primary"

        [[route]]
        name = "primary-coding"
        default = true
        target_worker = "gpu-primary"
        "#
    );
    let config = Config::from_toml_str(&cfg).unwrap();
    let daemon = Arc::new(loomd::Daemon::new(config).unwrap());
    tokio::spawn({
        let daemon = Arc::clone(&daemon);
        async move {
            let _ = daemon.run().await;
        }
    });
    wait_health(loom_addr).await;

    let eco_resp = http_post_headers(
        loom_addr,
        "/v1/chat/completions",
        r#"{"model":"qwen","max_tokens":16,"messages":[{"role":"user","content":"title"}]}"#,
        "X-Loom-Lane: eco\r\n",
    )
    .await;
    assert!(eco_resp.contains("200"), "{eco_resp}");
    assert!(eco_resp.contains("eco"), "{eco_resp}");

    let anthropic = http_post(
        loom_addr,
        "/v1/messages",
        r#"{"model":"qwen","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert!(anthropic.contains("200"), "{anthropic}");
    assert!(
        anthropic.contains("\"type\":\"message\"") || anthropic.contains("content_block_delta"),
        "{anthropic}"
    );
    let forwarded = chat_body.lock().unwrap().clone();
    assert!(
        forwarded.contains("\"id_slot\":"),
        "expected slot pin in upstream body: {forwarded}"
    );
}

#[tokio::test]
async fn spill_save_restore_against_mock_slots() {
    let slots = spawn_slot_mock().await;
    let loom_addr = free_addr().await;
    let metrics_addr = free_addr().await;
    let spill_dir = std::env::temp_dir().join(format!("loom-spill-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&spill_dir);
    let cfg = format!(
        r#"
        [server]
        listen_tcp = "{loom_addr}"
        listen_uds = ""
        metrics_addr = "{metrics_addr}"
        slab_pool_mb = 8
        slab_bytes = 65536

        [spill]
        dir = "{spill}"
        max_bytes = "1 MiB"
        min_tokens_to_spill = 1

        [[worker]]
        id = "gpu-primary"
        kind = "llama_server_http"
        endpoint = "http://{slots}"
        slots_total = 2
        primary_slots = [0, 1]
        ephemeral_slots = []
        slot_save_path = "{spill}"

        [[route]]
        name = "primary-coding"
        default = true
        target_worker = "gpu-primary"
        slot_class = "primary"
        "#,
        spill = spill_dir.display()
    );
    let config = Config::from_toml_str(&cfg).unwrap();
    let daemon = Arc::new(loomd::Daemon::new(config).unwrap());
    tokio::spawn({
        let daemon = Arc::clone(&daemon);
        async move {
            let _ = daemon.run().await;
        }
    });
    wait_health(loom_addr).await;

    let long = "token ".repeat(32);
    for session in ["s1", "s2", "s3"] {
        let body = format!(
            r#"{{"model":"qwen","max_tokens":32,"messages":[{{"role":"user","content":"{long}{session}"}}]}}"#
        );
        let resp = http_post_headers(
            loom_addr,
            "/v1/chat/completions",
            &body,
            &format!("X-Loom-Session: {session}\r\n"),
        )
        .await;
        assert!(resp.contains("200"), "{session} {resp}");
    }
    let again = http_post_headers(
        loom_addr,
        "/v1/chat/completions",
        &format!(
            r#"{{"model":"qwen","max_tokens":32,"messages":[{{"role":"user","content":"{long}s1"}}]}}"#
        ),
        "X-Loom-Session: s1\r\n",
    )
    .await;
    assert!(again.contains("200"), "{again}");
}

#[tokio::test]
async fn systemone_falls_back_when_npu_held() {
    let npu = spawn_mock("npu", false, None).await;
    let fallback = spawn_mock("fallback", false, None).await;
    let loom_addr = free_addr().await;
    let metrics_addr = free_addr().await;
    let power = std::env::temp_dir().join(format!("loom-ac-m3-{}", std::process::id()));
    std::fs::write(&power, "1\n").unwrap();
    let cfg = format!(
        r#"
        [server]
        listen_tcp = "{loom_addr}"
        listen_uds = ""
        metrics_addr = "{metrics_addr}"
        slab_pool_mb = 8
        slab_bytes = 65536

        [npu_arbiter]
        enabled = true
        power_supply_glob = "{power}"
        handoff_drain_ms = 50
        ac_spill_p2_to_fallback = true

        [[worker]]
        id = "gpu-primary"
        kind = "llama_server_http"
        endpoint = "http://{npu}"
        slots_total = 1

        [[worker]]
        id = "npu-systemone"
        kind = "flm_systemone_http"
        endpoint = "http://{npu}"
        device_class = "XDNA0"
        xclbin_owner = "flm"

        [[worker]]
        id = "gpu-systemone-fallback"
        kind = "systemone_http"
        endpoint = "http://{fallback}"
        device_class = "Vulkan0"

        [[route]]
        name = "systemone-gateway"
        match_path = "/v1/systemone"
        protocol = "systemone"
        target_worker = "npu-systemone"
        fallback_worker = "gpu-systemone-fallback"
        respect_priority_header = true

        [[route]]
        name = "primary-coding"
        default = true
        target_worker = "gpu-primary"
        "#,
        power = power.display()
    );
    let config = Config::from_toml_str(&cfg).unwrap();
    let daemon = Arc::new(loomd::Daemon::new(config).unwrap());
    tokio::spawn({
        let daemon = Arc::clone(&daemon);
        async move {
            let _ = daemon.run().await;
        }
    });
    wait_health(loom_addr).await;

    let lease = http_post(
        loom_addr,
        "/v1/npu/lease",
        r#"{"owner":"ggml-xdna","priority":"interactive"}"#,
    )
    .await;
    assert!(lease.contains("lease_id="), "{lease}");

    let resp = http_post_headers(
        loom_addr,
        "/v1/systemone",
        r#"{"state":"x"}"#,
        "X-Loom-Priority: background\r\n",
    )
    .await;
    assert!(resp.contains("200"), "{resp}");
    assert!(resp.contains("fallback"), "{resp}");
    assert!(
        resp.to_ascii_lowercase()
            .contains("x-loom-fallback-reason: npu_busy_spec"),
        "{resp}"
    );
}

#[tokio::test]
async fn memory_budget_endpoint_answers() {
    let chat = spawn_mock("chat", false, None).await;
    let loom_addr = free_addr().await;
    let metrics_addr = free_addr().await;
    let spill_dir = std::env::temp_dir().join(format!("loom-memguard-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&spill_dir);
    let cfg = format!(
        r#"
        [server]
        listen_tcp = "{loom_addr}"
        listen_uds = ""
        metrics_addr = "{metrics_addr}"
        slab_pool_mb = 8
        slab_bytes = 65536

        [spill]
        dir = "{spill}"
        max_bytes = "1 MiB"
        min_tokens_to_spill = 1

        [memory_guard]
        enabled = true
        sys_mem_soft_gib = 20
        sys_mem_idle_shed_gib = 14
        sys_mem_emergency_gib = 10
        nvme_spill_enabled = false

        [[worker]]
        id = "gpu-primary"
        kind = "llama_server_http"
        endpoint = "http://{chat}"
        slots_total = 1

        [[route]]
        name = "primary-coding"
        default = true
        target_worker = "gpu-primary"
        "#,
        spill = spill_dir.display()
    );
    let config = Config::from_toml_str(&cfg).unwrap();
    let daemon = Arc::new(loomd::Daemon::new(config).unwrap());
    tokio::spawn({
        let daemon = Arc::clone(&daemon);
        async move {
            let _ = daemon.run().await;
        }
    });
    wait_health(loom_addr).await;
    std::fs::write(spill_dir.join("cold.bin"), b"checkpoint").unwrap();
    let resp = http_post(
        loom_addr,
        "/v1/admin/memory-budget",
        r#"{"available_gib":16}"#,
    )
    .await;
    assert!(resp.contains("200"), "{resp}");
    assert!(resp.contains("stage=1"), "{resp}");
    assert!(
        !spill_dir.join("cold.bin").exists(),
        "stage 1 should drain tmpfs spill files"
    );
    let _ = std::fs::remove_dir_all(&spill_dir);
}

async fn spawn_mock(
    label: &'static str,
    sse: bool,
    captured: Option<Arc<std::sync::Mutex<String>>>,
) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let captured = captured.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                if let Some(captured) = captured {
                    *captured.lock().unwrap() = String::from_utf8_lossy(&buf[..n]).into_owned();
                }
                let body = if sse {
                    format!(
                        "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{label}\"}}}}]}}\n\ndata: [DONE]\n\n"
                    )
                } else {
                    format!(
                        "{{\"ok\":\"{label}\",\"choices\":[{{\"message\":{{\"content\":\"{label}\"}}}}]}}"
                    )
                };
                let content_type = if sse {
                    "text/event-stream"
                } else {
                    "application/json"
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            });
        }
    });
    addr
}

async fn spawn_slot_mock() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let body = if req.contains("/slots/") {
                    "{\"ok\":true}"
                } else {
                    "{\"choices\":[{\"message\":{\"content\":\"ok\"}}]}"
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            });
        }
    });
    addr
}

async fn free_addr() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    listener.local_addr().unwrap()
}

async fn wait_health(addr: SocketAddr) {
    for _ in 0..50 {
        if let Ok(mut stream) = TcpStream::connect(addr).await {
            let _ = stream
                .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                .await;
            let mut buf = vec![0u8; 1024];
            if stream.read(&mut buf).await.ok().is_some_and(|n| n > 0) {
                return;
            }
        }
        sleep(Duration::from_millis(20)).await;
    }
    panic!("loomd did not become healthy");
}

async fn http_post(addr: SocketAddr, path: &str, body: &str) -> String {
    http_post_headers(addr, path, body, "").await
}

async fn http_post_headers(addr: SocketAddr, path: &str, body: &str, extra: &str) -> String {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra}Connection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.unwrap();
    String::from_utf8_lossy(&buf).into_owned()
}
