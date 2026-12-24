use loom_core::Config;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{Duration, sleep};

#[tokio::test]
async fn unified_kv_reports_one_shared_pool_and_restore_pins_slot() {
    let spill_dir = std::env::temp_dir().join(format!("loom-m5-kv-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&spill_dir);
    let slots = spawn_slot_mock(spill_dir.clone()).await;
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

        [spill]
        dir = "{spill}"
        max_bytes = "1 MiB"
        min_tokens_to_spill = 1

        [kv]
        unified = true
        cache_idle_slots = true

        [[worker]]
        id = "gpu-primary"
        kind = "llama_server_http"
        endpoint = "http://{slots}"
        slots_total = 2
        primary_slots = [0, 1]
        ephemeral_slots = []
        slot_save_path = "{spill}"
        command = ["llama-server", "-c", "8192", "--parallel", "2", "--kv-unified"]

        [[route]]
        name = "primary-coding"
        default = true
        target_worker = "gpu-primary"
        slot_class = "primary"
        "#,
        spill = spill_dir.display()
    );
    let config = Config::from_toml_str(&cfg).unwrap();
    let kv = config.kv_accounting(config.worker("gpu-primary").unwrap());
    assert!(kv.unified);
    assert_eq!(kv.booked_tokens, 8192);
    assert_ne!(kv.booked_tokens, 8192 * 2);

    let daemon = Arc::new(loomd::Daemon::new(config).unwrap());
    tokio::spawn({
        let daemon = Arc::clone(&daemon);
        async move {
            let _ = daemon.run().await;
        }
    });
    wait_health(loom_addr).await;

    let listing = http_get(loom_addr, "/v1/admin/slots").await;
    assert!(listing.contains("kv_pool=shared"), "{listing}");
    assert!(listing.contains("booked_tokens=8192"), "{listing}");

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
    let slots_after = http_get(loom_addr, "/v1/admin/slots").await;
    assert!(
        slots_after.contains("class=Primary") && slots_after.contains("occupied=true"),
        "{slots_after}"
    );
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
    let _ = std::fs::remove_dir_all(&spill_dir);
}

async fn spawn_slot_mock(spill_dir: std::path::PathBuf) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let spill_dir = spill_dir.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                if req.contains("action=save")
                    && let Some(name) = req
                        .split("\"filename\":\"")
                        .nth(1)
                        .and_then(|rest| rest.split('"').next())
                {
                    let _ = std::fs::write(spill_dir.join(name), b"checkpoint");
                }
                let body = if req.contains("/slots/") {
                    "{\"ok\":true}".to_string()
                } else {
                    "{\"choices\":[{\"message\":{\"content\":\"ok\"}}]}".to_string()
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

async fn http_get(addr: SocketAddr, path: &str) -> String {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.unwrap();
    String::from_utf8_lossy(&buf).into_owned()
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
