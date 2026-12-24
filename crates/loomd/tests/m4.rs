use loom_core::Config;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{Duration, sleep};

#[tokio::test]
async fn local_spec_ffi_mock_chat_streams_tokens() {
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
        endpoint = "http://127.0.0.1:9"

        [[worker]]
        id = "hybrid-spec"
        kind = "local_spec_ffi"
        engine = "mock"
        target_device = "CPU"
        draft_device = "CPU"
        k_min = 1
        k_max = 4
        enable_prompt_lookup = true

        [[route]]
        name = "spec-coding"
        match_header = {{ "X-Loom-Lane" = "spec" }}
        target_worker = "hybrid-spec"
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

    let resp = http_post_headers(
        loom_addr,
        "/v1/chat/completions",
        r#"{"model":"mock","stream":true,"max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
        "X-Loom-Lane: spec\r\n",
    )
    .await;
    assert!(resp.contains("200"), "{resp}");
    assert!(
        resp.to_ascii_lowercase().contains("x-loom-device: cpu"),
        "{resp}"
    );
    assert!(resp.contains("loom"), "{resp}");
    assert!(resp.contains("[DONE]"), "{resp}");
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
