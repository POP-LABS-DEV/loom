use loom_core::Config;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::OnceLock;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{Duration, sleep};

const FAKE_SERVER: &str = r#"
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[1])
label = sys.argv[2]
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"ok"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(n)
        body = ('{"ok":"%s"}' % label).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass
HTTPServer(("127.0.0.1", port), H).serve_forever()
"#;

#[tokio::test]
async fn starts_backend_on_demand_and_unloads() {
    let backend = free_addr().await;
    let loom_addr = free_addr().await;
    let metrics_addr = free_addr().await;
    let cfg = supervised_config(loom_addr, metrics_addr, backend, backend, 30, true);
    let daemon = start_daemon(&cfg).await;
    wait_health(loom_addr).await;

    let before = http_get(loom_addr, "/running").await;
    assert!(before.contains("200"), "{before}");
    assert!(!before.contains("alpha"), "{before}");

    let chat = http_post(
        loom_addr,
        "/v1/chat/completions",
        r#"{"model":"alpha","messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert!(chat.contains("200"), "{chat}");
    assert!(chat.contains("alpha"), "{chat}");

    let running = http_get(loom_addr, "/running").await;
    assert!(running.contains("alpha"), "{running}");
    assert!(running.contains("ready"), "{running}");

    let models = http_get(loom_addr, "/v1/models").await;
    assert!(
        models.contains("\"loaded\":true") || models.contains("\"loaded\": true"),
        "{models}"
    );

    let unload = http_post(loom_addr, "/api/models/unload", "").await;
    assert!(unload.contains("200"), "{unload}");
    wait_port_free(backend).await;
    let after = http_get(loom_addr, "/running").await;
    assert!(
        !after.contains("\"state\":\"ready\"") && !after.contains("\"state\": \"ready\""),
        "{after}"
    );
    let _ = daemon;
}

#[tokio::test]
async fn exclusive_group_swaps_members() {
    let alpha = free_addr().await;
    let beta = free_addr().await;
    let loom_addr = free_addr().await;
    let metrics_addr = free_addr().await;
    let cfg = supervised_config(loom_addr, metrics_addr, alpha, beta, 30, true);
    let _daemon = start_daemon(&cfg).await;
    wait_health(loom_addr).await;

    let first = http_post(
        loom_addr,
        "/v1/chat/completions",
        r#"{"model":"alpha","messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert!(first.contains("alpha"), "{first}");
    assert!(port_open(alpha).await);

    let second = http_post(
        loom_addr,
        "/v1/chat/completions",
        r#"{"model":"beta","messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert!(second.contains("beta"), "{second}");
    wait_port_free(alpha).await;
    assert!(port_open(beta).await);

    let _ = http_post(loom_addr, "/api/models/unload", "").await;
}

#[tokio::test]
async fn idle_ttl_unloads_backend() {
    let backend = free_addr().await;
    let loom_addr = free_addr().await;
    let metrics_addr = free_addr().await;
    let cfg = supervised_config(loom_addr, metrics_addr, backend, backend, 1, false);
    let _daemon = start_daemon(&cfg).await;
    wait_health(loom_addr).await;

    let chat = http_post(
        loom_addr,
        "/v1/chat/completions",
        r#"{"model":"alpha","messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert!(chat.contains("200"), "{chat}");
    assert!(port_open(backend).await);
    sleep(Duration::from_secs(3)).await;
    wait_port_free(backend).await;
}

#[tokio::test]
async fn unloadable_qwen_is_refused() {
    let backend = free_addr().await;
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

        [supervisor]
        health_timeout_s = 5

        [[worker]]
        id = "gpu-primary"
        kind = "llama_server_http"
        endpoint = "http://{backend}"
        models = ["alpha"]
        command = ["python3", "{script}", "{port}", "alpha"]

        [[worker]]
        id = "gpu-qwen"
        kind = "llama_server_http"
        endpoint = "http://127.0.0.1:9"
        loadable = false
        models = ["qwen"]
        command = ["python3", "{script}", "9", "qwen"]

        [[route]]
        name = "primary-coding"
        default = true
        target_worker = "gpu-primary"
        "#,
        script = fake_script().display(),
        port = backend.port(),
    );
    let _daemon = start_daemon(&cfg).await;
    wait_health(loom_addr).await;
    let resp = http_post(
        loom_addr,
        "/v1/chat/completions",
        r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert!(resp.contains("503"), "{resp}");
    assert!(resp.contains("loadable=false"), "{resp}");
    assert!(!port_open(backend).await);
}

fn supervised_config(
    loom_addr: SocketAddr,
    metrics_addr: SocketAddr,
    alpha: SocketAddr,
    beta: SocketAddr,
    ttl_s: u64,
    exclusive: bool,
) -> String {
    let beta_worker = if exclusive {
        format!(
            r#"
        [[worker]]
        id = "gpu-beta"
        kind = "llama_server_http"
        endpoint = "http://{beta}"
        group = "local-llm"
        ttl_s = {ttl_s}
        models = ["beta"]
        command = ["python3", "{script}", "{port}", "beta"]
            "#,
            script = fake_script().display(),
            port = beta.port(),
        )
    } else {
        String::new()
    };
    format!(
        r#"
        [server]
        listen_tcp = "{loom_addr}"
        listen_uds = ""
        metrics_addr = "{metrics_addr}"
        slab_pool_mb = 8
        slab_bytes = 65536

        [supervisor]
        default_ttl_s = {ttl_s}
        health_timeout_s = 5

        [[group]]
        id = "local-llm"
        exclusive = {exclusive}

        [[worker]]
        id = "gpu-primary"
        kind = "llama_server_http"
        endpoint = "http://{alpha}"
        group = "local-llm"
        ttl_s = {ttl_s}
        models = ["alpha"]
        command = ["python3", "{script}", "{alpha_port}", "alpha"]
        {beta_worker}

        [[route]]
        name = "primary-coding"
        default = true
        target_worker = "gpu-primary"
        "#,
        script = fake_script().display(),
        alpha_port = alpha.port(),
    )
}

fn fake_script() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| {
        let path = std::env::temp_dir().join("loom-supervisor-fake-backend.py");
        std::fs::write(&path, FAKE_SERVER).expect("write fake backend");
        path
    })
    .clone()
}

async fn start_daemon(cfg: &str) -> Arc<loomd::Daemon> {
    let config = Config::from_toml_str(cfg).unwrap();
    let daemon = Arc::new(loomd::Daemon::new(config).unwrap());
    tokio::spawn({
        let daemon = Arc::clone(&daemon);
        async move {
            let _ = daemon.run().await;
        }
    });
    daemon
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

async fn wait_port_free(addr: SocketAddr) {
    for _ in 0..50 {
        if !port_open(addr).await {
            return;
        }
        sleep(Duration::from_millis(50)).await;
    }
    panic!("port {addr} stayed open");
}

async fn port_open(addr: SocketAddr) -> bool {
    TcpStream::connect(addr).await.is_ok()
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

async fn http_get(addr: SocketAddr, path: &str) -> String {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.unwrap();
    String::from_utf8_lossy(&buf).into_owned()
}
