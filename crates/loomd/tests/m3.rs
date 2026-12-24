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
async fn anthropic_tools_survive_translation() {
    let chat_body = Arc::new(std::sync::Mutex::new(String::new()));
    let chat = spawn_tool_mock(Arc::clone(&chat_body)).await;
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
        slots_total = 1
        primary_slots = [0]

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

    let anthropic = http_post(
        loom_addr,
        "/v1/messages",
        r#"{"model":"qwen","max_tokens":16,"tools":[{"name":"lookup","description":"find","input_schema":{"type":"object"}}],"tool_choice":{"type":"auto"},"messages":[{"role":"user","content":"find loom"}]}"#,
    )
    .await;
    assert!(anthropic.contains("200"), "{anthropic}");
    assert!(anthropic.contains("\"type\":\"tool_use\""), "{anthropic}");
    assert!(anthropic.contains("lookup"), "{anthropic}");
    let forwarded = chat_body.lock().unwrap().clone();
    assert!(
        forwarded.contains("\"tools\""),
        "expected tools in upstream body: {forwarded}"
    );
    assert!(
        forwarded.contains("\"name\":\"lookup\"") || forwarded.contains("\"name\": \"lookup\""),
        "expected lookup tool in upstream body: {forwarded}"
    );
}

#[tokio::test]
async fn anthropic_stream_emits_before_upstream_finishes() {
    let finished = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let chat = spawn_delayed_sse_mock(Arc::clone(&finished)).await;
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
        slots_total = 1
        primary_slots = [0]

        [[route]]
        name = "anthropic-messages"
        match_path = "/v1/messages"
        protocol = "anthropic"
        target_worker = "gpu-primary"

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

    let mut stream = TcpStream::connect(loom_addr).await.unwrap();
    let body = r#"{"model":"qwen","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    let req = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut seen = String::new();
    let deadline = tokio::time::Instant::now() + Duration::from_millis(250);
    while tokio::time::Instant::now() < deadline {
        let mut buf = vec![0u8; 1024];
        match tokio::time::timeout(Duration::from_millis(50), stream.read(&mut buf)).await {
            Ok(Ok(0)) => break,
            Ok(Ok(n)) => {
                seen.push_str(&String::from_utf8_lossy(&buf[..n]));
                if seen.contains("text_delta") || seen.contains("content_block_delta") {
                    break;
                }
            }
            Ok(Err(_)) => break,
            Err(_) => {}
        }
    }
    assert!(
        seen.contains("text_delta") || seen.contains("content_block_delta"),
        "expected an Anthropic token event before the upstream body ended: {seen}"
    );
    assert!(
        !finished.load(std::sync::atomic::Ordering::Relaxed),
        "daemon waited for the full upstream body before emitting Anthropic events: {seen}"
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
async fn spill_evict_drops_scheduler_entries() {
    let slots = spawn_slot_mock().await;
    let loom_addr = free_addr().await;
    let metrics_addr = free_addr().await;
    let spill_dir = std::env::temp_dir().join(format!("loom-spill-evict-{}", std::process::id()));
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
    let listed = http_get(loom_addr, "/v1/admin/slots").await;
    assert!(listed.contains("spilled"), "{listed}");
    for line in listed.lines() {
        if let Some(rest) = line.split("spilled ").nth(1) {
            let name = rest.split_whitespace().next().unwrap_or("");
            if !name.is_empty() {
                std::fs::write(spill_dir.join(name), b"checkpoint").unwrap();
            }
        }
    }
    let evicted = http_post(loom_addr, "/v1/admin/spill/evict", "").await;
    assert!(evicted.contains("200"), "{evicted}");
    let after = http_get(loom_addr, "/v1/admin/slots").await;
    assert!(
        !after.contains("spilled"),
        "scheduler still tracks evicted spill files: {after}"
    );
    let resume = http_post_headers(
        loom_addr,
        "/v1/chat/completions",
        &format!(
            r#"{{"model":"qwen","max_tokens":32,"messages":[{{"role":"user","content":"{long}s1"}}]}}"#
        ),
        "X-Loom-Session: s1\r\n",
    )
    .await;
    assert!(resume.contains("200"), "{resume}");
    let _ = std::fs::remove_dir_all(&spill_dir);
}

#[tokio::test]
async fn memory_stage2_unloads_and_exports_metrics() {
    let unloaded = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let chat = spawn_unload_mock(Arc::clone(&unloaded)).await;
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

        [memory_guard]
        enabled = true
        psi_trigger = "some 150000 1000000"
        sys_mem_soft_gib = 20
        sys_mem_idle_shed_gib = 14
        sys_mem_emergency_gib = 10
        nvme_spill_enabled = false

        [[worker]]
        id = "gpu-primary"
        kind = "llama_server_http"
        endpoint = "http://{chat}"
        slots_total = 1
        unload_path = "/models/unload"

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
    let resp = http_post(
        loom_addr,
        "/v1/admin/memory-budget",
        r#"{"available_gib":12}"#,
    )
    .await;
    assert!(resp.contains("200"), "{resp}");
    assert!(resp.contains("stage=2"), "{resp}");
    for _ in 0..25 {
        if unloaded.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }
        sleep(Duration::from_millis(20)).await;
    }
    assert!(
        unloaded.load(std::sync::atomic::Ordering::Relaxed),
        "stage 2 should POST unload_path"
    );
    let metrics = http_get(metrics_addr, "/metrics").await;
    assert!(
        metrics.contains("loom_memory_pressure_stage 2"),
        "{metrics}"
    );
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
async fn idle_ggml_xdna_yields_background_systemone() {
    let npu = spawn_mock("npu", false, None).await;
    let fallback = spawn_mock("fallback", false, None).await;
    let loom_addr = free_addr().await;
    let metrics_addr = free_addr().await;
    let dir = std::env::temp_dir().join(format!("loom-idle-xdna-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let power = dir.join("online");
    std::fs::write(&power, "1\n").unwrap();
    let device = dir.join("accel");
    std::fs::write(&device, "").unwrap();
    let pidfile = dir.join("opener.pid");
    let _ = std::fs::remove_file(&pidfile);
    let status = std::process::Command::new("python3")
        .arg("-c")
        .arg(
            r#"
import os, sys, time
path, pidfile = sys.argv[1], sys.argv[2]
if os.fork() > 0:
    os._exit(0)
os.setsid()
if os.fork() > 0:
    os._exit(0)
fd = os.open(path, os.O_RDONLY)
open(pidfile, "w").write(str(os.getpid()))
time.sleep(60)
os.close(fd)
"#,
        )
        .arg(&device)
        .arg(&pidfile)
        .status()
        .unwrap();
    assert!(status.success());
    let started = std::time::Instant::now();
    let opener_pid = loop {
        if let Ok(text) = std::fs::read_to_string(&pidfile)
            && let Ok(pid) = text.trim().parse::<u32>()
        {
            break pid;
        }
        if started.elapsed() > std::time::Duration::from_secs(2) {
            panic!("unmanaged opener did not publish pid");
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    };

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
        device_path = "{device}"
        power_supply_glob = "{power}"
        flm_idle_unload_s = 1
        handoff_drain_ms = 50
        ac_spill_p2_to_fallback = true

        [[worker]]
        id = "gpu-primary"
        kind = "llama_server_http"
        endpoint = "http://127.0.0.1:9"

        [[worker]]
        id = "hybrid-spec"
        kind = "local_spec_ffi"
        engine = "mock"
        speculation_profile = "xdna-suffix"
        target_device = "CPU"
        draft_device = "XDNA0"
        xclbin_owner = "ggml-xdna"
        npu_priority = "interactive"
        models = ["hybrid-spec"]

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
        device = device.display(),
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

    let chat = http_post(
        loom_addr,
        "/v1/chat/completions",
        r#"{"model":"hybrid-spec","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert!(chat.contains("200"), "{chat}");
    let npu_state = http_get(loom_addr, "/v1/npu").await;
    assert!(npu_state.contains("owner=ggml-xdna"), "{npu_state}");
    assert!(npu_state.contains("inflight=0"), "{npu_state}");

    let resp = http_post_headers(
        loom_addr,
        "/v1/systemone",
        r#"{"state":"x"}"#,
        "X-Loom-Priority: background\r\n",
    )
    .await;
    assert!(resp.contains("200"), "{resp}");
    assert!(resp.contains("npu"), "{resp}");
    assert!(
        !resp
            .to_ascii_lowercase()
            .contains("x-loom-fallback-reason: npu_busy_spec"),
        "{resp}"
    );

    sleep(Duration::from_millis(2500)).await;
    let idle = http_get(loom_addr, "/v1/npu").await;
    assert!(idle.contains("owner=none"), "{idle}");
    let _ = std::process::Command::new("kill")
        .arg(opener_pid.to_string())
        .status();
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

async fn spawn_unload_mock(unloaded: Arc<std::sync::atomic::AtomicBool>) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let unloaded = Arc::clone(&unloaded);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                if req.contains("/models/unload") {
                    unloaded.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                let body = "{\"ok\":true}";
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

async fn spawn_tool_mock(captured: Arc<std::sync::Mutex<String>>) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let captured = Arc::clone(&captured);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                *captured.lock().unwrap() = String::from_utf8_lossy(&buf[..n]).into_owned();
                let body = r#"{"id":"chat","choices":[{"finish_reason":"tool_calls","message":{"content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"q\":\"loom\"}"}}]}}]}"#;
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

async fn spawn_delayed_sse_mock(finished: Arc<std::sync::atomic::AtomicBool>) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let finished = Arc::clone(&finished);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let _ = stream.read(&mut buf).await;
                let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                let _ = stream.write_all(headers.as_bytes()).await;
                let first = "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n";
                let chunk = format!("{:x}\r\n{first}\r\n", first.len());
                let _ = stream.write_all(chunk.as_bytes()).await;
                let _ = stream.flush().await;
                sleep(Duration::from_millis(400)).await;
                let rest =
                    "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\ndata: [DONE]\n\n";
                let chunk = format!("{:x}\r\n{rest}\r\n0\r\n\r\n", rest.len());
                let _ = stream.write_all(chunk.as_bytes()).await;
                finished.store(true, std::sync::atomic::Ordering::Relaxed);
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

async fn http_get(addr: SocketAddr, path: &str) -> String {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.unwrap();
    String::from_utf8_lossy(&buf).into_owned()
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
