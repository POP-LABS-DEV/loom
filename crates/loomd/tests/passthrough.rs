use loom_core::Config;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{Duration, sleep};

#[tokio::test]
async fn openai_and_systemone_passthrough() {
    let chat_body = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
    let chat = spawn_mock("chat", true, Some(std::sync::Arc::clone(&chat_body))).await;
    let systemone = spawn_mock("systemone", false, None).await;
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
        id = "npu-systemone"
        kind = "flm_systemone_http"
        endpoint = "http://{systemone}"
        device_class = "XDNA0"

        [[route]]
        name = "systemone-gateway"
        match_path = "/v1/systemone"
        target_worker = "npu-systemone"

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

    let chat_resp = http_post(
        loom_addr,
        "/v1/chat/completions",
        r#"{"model":"qwen","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert!(chat_resp.contains("200"), "{chat_resp}");
    assert!(
        chat_resp.contains("X-Loom-Device: ROCm0")
            || chat_resp
                .to_ascii_lowercase()
                .contains("x-loom-device: rocm0"),
        "{chat_resp}"
    );
    assert!(chat_resp.contains("data: chat"), "{chat_resp}");
    let forwarded = chat_body.lock().unwrap().clone();
    assert!(
        forwarded.contains("\"id_slot\":"),
        "expected slot pin in upstream body: {forwarded}"
    );
    assert!(
        forwarded.contains("\"cache_prompt\":true"),
        "expected cache_prompt splice: {forwarded}"
    );

    let sys_resp = http_post(
        loom_addr,
        "/v1/systemone",
        r#"{"state":"x","questions":{"q":{"type":"noul","instructions":"yes?"}}}"#,
    )
    .await;
    assert!(sys_resp.contains("200"), "{sys_resp}");
    assert!(
        sys_resp
            .to_ascii_lowercase()
            .contains("x-loom-device: xdna0"),
        "{sys_resp}"
    );
    assert!(sys_resp.contains("systemone"), "{sys_resp}");
}

async fn spawn_mock(
    label: &'static str,
    sse: bool,
    captured: Option<std::sync::Arc<std::sync::Mutex<String>>>,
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
                let mut buf = vec![0u8; 8192];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                if let Some(captured) = captured {
                    *captured.lock().unwrap() = String::from_utf8_lossy(&buf[..n]).into_owned();
                }
                let body = if sse {
                    format!("data: {label}\n\ndata: [DONE]\n\n")
                } else {
                    format!("{{\"ok\":\"{label}\"}}")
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
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.unwrap();
    String::from_utf8_lossy(&buf).into_owned()
}
