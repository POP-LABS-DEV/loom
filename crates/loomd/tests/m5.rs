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

#[tokio::test]
async fn prewarm_writes_repo_snapshot_and_cold_session_restores() {
    let spill_dir = std::env::temp_dir().join(format!("loom-m5-prewarm-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&spill_dir);
    std::fs::create_dir_all(&spill_dir).unwrap();
    let slots = spawn_slot_mock(spill_dir.clone()).await;
    let loom_addr = free_addr().await;
    let metrics_addr = free_addr().await;
    let repo = write_fixture_repo("ok");
    let ac = spill_dir.join("ac-online");
    std::fs::write(&ac, "1\n").unwrap();
    let cfg = prewarm_config(loom_addr, metrics_addr, slots, &spill_dir, &ac, true);
    let config = Config::from_toml_str(&cfg).unwrap();
    let daemon = Arc::new(loomd::Daemon::new(config).unwrap());
    tokio::spawn({
        let daemon = Arc::clone(&daemon);
        async move {
            let _ = daemon.run().await;
        }
    });
    wait_health(loom_addr).await;

    let warmed = http_post(
        loom_addr,
        "/v1/admin/prewarm",
        &format!(r#"{{"repo":"{}"}}"#, repo.display()),
    )
    .await;
    assert!(warmed.contains("200"), "{warmed}");
    assert!(warmed.contains("repo-"), "{warmed}");
    let filename = warmed
        .split("\"filename\":\"")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .unwrap_or("")
        .to_string();
    assert!(
        spill_dir.join(&filename).exists(),
        "missing {filename} in {}",
        spill_dir.display()
    );
    let prompt = fixture_prompt(&repo);
    let restore = http_post_headers(
        loom_addr,
        "/v1/chat/completions",
        &chat_body(&prompt),
        "X-Loom-Session: cold-repo\r\n",
    )
    .await;
    assert!(restore.contains("200"), "{restore}");
    let metrics = http_get(metrics_addr, "/metrics").await;
    assert!(
        metrics.contains("prewarm_restore_ms"),
        "restore should record prewarm_restore_ms: {metrics}"
    );
    let listed = http_get(loom_addr, "/v1/admin/slots").await;
    assert!(
        !listed.contains(&format!("spilled {filename}")),
        "cold restore should consume the snapshot: {listed}"
    );
    let _ = std::fs::remove_dir_all(&spill_dir);
    let _ = std::fs::remove_dir_all(&repo);
}

#[tokio::test]
async fn prewarm_restore_evicts_short_occupied_primary_slots() {
    let spill_dir =
        std::env::temp_dir().join(format!("loom-m5-prewarm-busy-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&spill_dir);
    std::fs::create_dir_all(&spill_dir).unwrap();
    let slots = spawn_slot_mock(spill_dir.clone()).await;
    let loom_addr = free_addr().await;
    let metrics_addr = free_addr().await;
    let repo = write_fixture_repo("busy");
    let ac = spill_dir.join("ac-online");
    std::fs::write(&ac, "1\n").unwrap();
    let cfg = prewarm_config(loom_addr, metrics_addr, slots, &spill_dir, &ac, true);
    let config = Config::from_toml_str(&cfg).unwrap();
    let daemon = Arc::new(loomd::Daemon::new(config).unwrap());
    tokio::spawn({
        let daemon = Arc::clone(&daemon);
        async move {
            let _ = daemon.run().await;
        }
    });
    wait_health(loom_addr).await;

    for session in ["occupy-a", "occupy-b"] {
        let body = format!(
            r#"{{"model":"gemma","max_tokens":8,"messages":[{{"role":"user","content":"{session}"}}]}}"#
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
    let occupied = http_get(loom_addr, "/v1/admin/slots").await;
    assert!(
        occupied.contains("slot=0 class=Primary occupied=true")
            && occupied.contains("slot=1 class=Primary occupied=true"),
        "{occupied}"
    );

    let warmed = http_post(
        loom_addr,
        "/v1/admin/prewarm",
        &format!(r#"{{"repo":"{}"}}"#, repo.display()),
    )
    .await;
    assert!(warmed.contains("200"), "{warmed}");
    let filename = warmed
        .split("\"filename\":\"")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .unwrap_or("")
        .to_string();
    let prompt = fixture_prompt(&repo);
    let restore = http_post_headers(
        loom_addr,
        "/v1/chat/completions",
        &format!(
            r#"{{"model":"gemma","max_tokens":8,"messages":[{{"role":"system","content":"{}"}},{{"role":"user","content":"continue"}}]}}"#,
            prompt
                .replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('\n', "\\n")
                .replace('–', "\\u2013")
        ),
        "X-Loom-Session: cold-repo\r\n",
    )
    .await;
    assert!(restore.contains("200"), "{restore}");
    let listed = http_get(loom_addr, "/v1/admin/slots").await;
    assert!(
        !listed.contains(&format!("spilled {filename}")),
        "occupied short slots should still restore the snapshot: {listed}"
    );
    let _ = std::fs::remove_dir_all(&spill_dir);
    let _ = std::fs::remove_dir_all(&repo);
}

#[tokio::test]
async fn prewarm_refuses_battery_and_memguard_stage2() {
    let spill_dir =
        std::env::temp_dir().join(format!("loom-m5-prewarm-deny-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&spill_dir);
    std::fs::create_dir_all(&spill_dir).unwrap();
    let slots = spawn_slot_mock(spill_dir.clone()).await;
    let loom_addr = free_addr().await;
    let metrics_addr = free_addr().await;
    let repo = write_fixture_repo("deny");
    let ac = spill_dir.join("ac-online");
    std::fs::write(&ac, "0\n").unwrap();
    let cfg = prewarm_config(loom_addr, metrics_addr, slots, &spill_dir, &ac, true);
    let config = Config::from_toml_str(&cfg).unwrap();
    let daemon = Arc::new(loomd::Daemon::new(config).unwrap());
    tokio::spawn({
        let daemon = Arc::clone(&daemon);
        async move {
            let _ = daemon.run().await;
        }
    });
    wait_health(loom_addr).await;
    let battery = http_post(
        loom_addr,
        "/v1/admin/prewarm",
        &format!(r#"{{"repo":"{}"}}"#, repo.display()),
    )
    .await;
    assert!(battery.contains("503"), "{battery}");
    assert!(battery.contains("AC-only"), "{battery}");

    std::fs::write(&ac, "1\n").unwrap();
    let stage2 = http_post(
        loom_addr,
        "/v1/admin/memory-budget",
        r#"{"available_gib":12}"#,
    )
    .await;
    assert!(stage2.contains("stage=2"), "{stage2}");
    let refused = http_post(
        loom_addr,
        "/v1/admin/prewarm",
        &format!(r#"{{"repo":"{}"}}"#, repo.display()),
    )
    .await;
    assert!(refused.contains("503"), "{refused}");
    assert!(refused.contains("stage 2"), "{refused}");
    let _ = std::fs::remove_dir_all(&spill_dir);
    let _ = std::fs::remove_dir_all(&repo);
}

fn prewarm_config(
    loom_addr: SocketAddr,
    metrics_addr: SocketAddr,
    slots: SocketAddr,
    spill_dir: &std::path::Path,
    ac: &std::path::Path,
    memory_guard: bool,
) -> String {
    let guard = if memory_guard {
        r#"
        [memory_guard]
        enabled = true
        sys_mem_soft_gib = 20
        sys_mem_idle_shed_gib = 14
        sys_mem_emergency_gib = 10
        nvme_spill_enabled = false
        "#
    } else {
        ""
    };
    format!(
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
        min_tokens_to_spill = 8192

        [npu_arbiter]
        enabled = false
        power_supply_glob = "{ac}"

        [prewarm]
        enabled = true
        ac_only = true
        idle_only = true
        checkpoint_prefix = "repo-"

        {guard}

        [[worker]]
        id = "gpu-primary"
        kind = "llama_server_http"
        endpoint = "http://{slots}"
        slots_total = 2
        primary_slots = [0, 1]
        ephemeral_slots = []
        slot_save_path = "{spill}"
        models = ["gemma"]

        [[route]]
        name = "primary-coding"
        default = true
        target_worker = "gpu-primary"
        slot_class = "primary"
        "#,
        spill = spill_dir.display(),
        ac = ac.display()
    )
}

fn write_fixture_repo(tag: &str) -> std::path::PathBuf {
    let repo = std::env::temp_dir().join(format!("loom-m5-repo-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&repo);
    std::fs::create_dir_all(repo.join("src")).unwrap();
    std::fs::write(repo.join("AGENTS.md"), "Keep edits small – fixture.\n").unwrap();
    std::fs::write(repo.join("README.md"), "fixture repo\n").unwrap();
    std::fs::write(repo.join("src/lib.rs"), "pub fn fixture() {}\n").unwrap();
    repo
}

fn chat_body(prompt: &str) -> String {
    let system = prompt
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    format!(
        r#"{{"model":"gemma","max_tokens":8,"system":"{system}","messages":[{{"role":"system","content":"{system}"}},{{"role":"user","content":"cold start"}}]}}"#
    )
}

fn fixture_prompt(repo: &std::path::Path) -> String {
    let mut out = String::new();
    out.push_str("AGENTS.md\nKeep edits small – fixture.\n\n");
    out.push_str("DIR\nAGENTS.md\nREADME.md\nsrc\n");
    out.push_str("HEADERS\n");
    out.push_str(&repo.join("README.md").display().to_string());
    out.push('\n');
    out.push_str("fixture repo\n\n");
    out.push_str(&repo.join("src/lib.rs").display().to_string());
    out.push('\n');
    out.push_str("pub fn fixture() {}\n\n");
    out
}

#[tokio::test]
async fn auto_alias_classifies_and_keeps_local_workers() {
    let chat_body = Arc::new(std::sync::Mutex::new(String::new()));
    let chat = spawn_recording_mock(Arc::clone(&chat_body)).await;
    let systemone = spawn_classify_mock().await;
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

        [autorouter]
        enabled = true
        aliases = ["auto", "auto-code"]
        trivial_worker = "gpu-primary"
        standard_worker = "gpu-primary"
        cloud_worker = ""

        [[worker]]
        id = "gpu-primary"
        kind = "llama_server_http"
        endpoint = "http://{chat}"
        slots_total = 4
        primary_slots = [0, 1]
        ephemeral_slots = [2, 3]
        models = ["gemma"]
        aliases = ["auto", "auto-code"]

        [[worker]]
        id = "npu-systemone"
        kind = "flm_systemone_http"
        endpoint = "http://{systemone}"

        [[route]]
        name = "systemone-gateway"
        match_path = "/v1/systemone"
        protocol = "systemone"
        target_worker = "npu-systemone"

        [[route]]
        name = "primary-coding"
        default = true
        target_worker = "gpu-primary"
        slot_class = "primary"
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

    let trivial = http_post(
        loom_addr,
        "/v1/chat/completions",
        r#"{"model":"auto","max_tokens":16,"messages":[{"role":"user","content":"write a title"}]}"#,
    )
    .await;
    assert!(trivial.contains("200"), "{trivial}");
    let trivial_body = chat_body.lock().unwrap().clone();
    assert!(
        trivial_body.contains("\"model\":\"gemma\""),
        "{trivial_body}"
    );
    assert!(
        trivial_body.contains("\"id_slot\":2") || trivial_body.contains("\"id_slot\":3"),
        "trivial auto should use an ephemeral slot: {trivial_body}"
    );

    let standard = http_post(
        loom_addr,
        "/v1/chat/completions",
        r#"{"model":"auto-code","max_tokens":64,"messages":[{"role":"user","content":"fix the parser"}]}"#,
    )
    .await;
    assert!(standard.contains("200"), "{standard}");
    let standard_body = chat_body.lock().unwrap().clone();
    assert!(
        standard_body.contains("\"id_slot\":0") || standard_body.contains("\"id_slot\":1"),
        "standard auto-code should stay on a primary slot: {standard_body}"
    );

    let named = http_post(
        loom_addr,
        "/v1/chat/completions",
        r#"{"model":"gemma","max_tokens":16,"messages":[{"role":"user","content":"hello"}]}"#,
    )
    .await;
    assert!(named.contains("200"), "{named}");
    let metrics = http_get(metrics_addr, "/metrics").await;
    assert!(metrics.contains("autorouter_ms"), "{metrics}");
}

#[tokio::test]
async fn stuck_loop_hints_after_three_matching_turns() {
    let chat_body = Arc::new(std::sync::Mutex::new(String::new()));
    let chat = spawn_recording_mock(Arc::clone(&chat_body)).await;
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

        [stuck_loop]
        enabled = true
        window = 6
        matches = 3
        policy = "hint"

        [[worker]]
        id = "gpu-primary"
        kind = "llama_server_http"
        endpoint = "http://{chat}"
        models = ["gemma"]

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

    let repeated = r#"{"model":"gemma","messages":[{"role":"user","content":"edit"},{"role":"assistant","content":"same patch"},{"role":"user","content":"again"},{"role":"assistant","content":"same patch"},{"role":"user","content":"again"},{"role":"assistant","content":"same patch"}]}"#;
    let third = http_post_headers(
        loom_addr,
        "/v1/chat/completions",
        repeated,
        "X-Loom-Session: loop-1\r\n",
    )
    .await;
    assert!(third.contains("200"), "{third}");
    assert!(
        third
            .to_ascii_lowercase()
            .contains("x-loom-stuck-loop: hint"),
        "{third}"
    );
    let hinted = chat_body.lock().unwrap().clone();
    assert!(hinted.contains("loom stuck-loop"), "{hinted}");

    let again = http_post_headers(
        loom_addr,
        "/v1/chat/completions",
        repeated,
        "X-Loom-Session: loop-1\r\n",
    )
    .await;
    assert!(
        !again
            .to_ascii_lowercase()
            .contains("x-loom-stuck-loop: hint"),
        "policy should fire once: {again}"
    );

    let reset = http_post_headers(
        loom_addr,
        "/v1/chat/completions",
        r#"{"model":"gemma","messages":[{"role":"assistant","content":"same patch"},{"role":"assistant","content":"same patch"},{"role":"assistant","content":"different patch"}]}"#,
        "X-Loom-Session: loop-1\r\n",
    )
    .await;
    assert!(reset.contains("200"), "{reset}");
    let metrics = http_get(metrics_addr, "/metrics").await;
    assert!(metrics.contains("loom_stuck_loop_total 1"), "{metrics}");
}

#[tokio::test]
async fn ai_bus_routes_embeddings_and_rejects_missing_rerank() {
    let chat = spawn_labeled_mock("chat").await;
    let embed = spawn_labeled_mock("embed").await;
    let rerank = spawn_labeled_mock("rerank").await;
    let audio = spawn_labeled_mock("audio").await;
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
        sys_mem_soft_gib = 20
        sys_mem_idle_shed_gib = 14
        sys_mem_emergency_gib = 10
        nvme_spill_enabled = false

        [[worker]]
        id = "gpu-primary"
        kind = "llama_server_http"
        endpoint = "http://{chat}"
        slots_total = 2
        primary_slots = [0, 1]
        models = ["gemma"]

        [[worker]]
        id = "gpu-embed-8b"
        kind = "llama_server_http"
        endpoint = "http://{embed}"
        models = ["qwen3-embedding-8b"]
        aliases = ["embed"]

        [[worker]]
        id = "mock-rerank"
        kind = "llama_server_http"
        endpoint = "http://{rerank}"
        models = ["rerank"]

        [[worker]]
        id = "mock-audio"
        kind = "llama_server_http"
        endpoint = "http://{audio}"
        device_class = "XDNA0"
        models = ["whisper"]

        [[route]]
        name = "embeddings"
        match_path = "/v1/embeddings"
        target_worker = "gpu-embed-8b"

        [[route]]
        name = "rerank"
        match_path = "/v1/rerank"
        target_worker = "mock-rerank"

        [[route]]
        name = "audio"
        match_path = "/v1/audio/transcriptions"
        target_worker = "mock-audio"

        [[route]]
        name = "primary-coding"
        default = true
        target_worker = "gpu-primary"
        slot_class = "primary"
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

    let embedded = http_post(
        loom_addr,
        "/v1/embeddings",
        r#"{"model":"embed","input":"hello"}"#,
    )
    .await;
    assert!(embedded.contains("200"), "{embedded}");
    assert!(embedded.contains("embed"), "{embedded}");
    assert!(
        !embedded.contains("id_slot"),
        "embeddings must skip chat slot pinning: {embedded}"
    );

    let chat_resp = http_post(
        loom_addr,
        "/v1/chat/completions",
        r#"{"model":"gemma","messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert!(chat_resp.contains("chat"), "{chat_resp}");

    let ranked = http_post(
        loom_addr,
        "/v1/rerank",
        r#"{"model":"rerank","query":"q","documents":["a"]}"#,
    )
    .await;
    assert!(ranked.contains("rerank"), "{ranked}");

    let heard = http_post(
        loom_addr,
        "/v1/audio/transcriptions",
        r#"{"model":"whisper"}"#,
    )
    .await;
    assert!(heard.contains("audio"), "{heard}");

    let stage2 = http_post(
        loom_addr,
        "/v1/admin/memory-budget",
        r#"{"available_gib":12}"#,
    )
    .await;
    assert!(stage2.contains("stage=2"), "{stage2}");
    let big = format!(r#"{{"model":"embed","input":"{}"}}"#, "x".repeat(600_000));
    let pressured = http_post(loom_addr, "/v1/embeddings", &big).await;
    assert!(pressured.contains("503"), "{pressured}");
    assert!(
        pressured
            .to_ascii_lowercase()
            .contains("x-loom-memory-pressure: stage2"),
        "{pressured}"
    );
}

#[tokio::test]
async fn missing_rerank_worker_returns_clear_error() {
    let chat = spawn_labeled_mock("chat").await;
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
        models = ["gemma"]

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
    let missing = http_post(loom_addr, "/v1/rerank", r#"{"query":"q"}"#).await;
    assert!(missing.contains("501"), "{missing}");
    assert!(
        missing.contains("no worker configured for /v1/rerank"),
        "{missing}"
    );
}

#[tokio::test]
async fn coalesce_bursts_embeddings_without_holding_chat() {
    let embed_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let embed = spawn_embed_batch_mock(Arc::clone(&embed_hits)).await;
    let chat = spawn_labeled_mock("chat").await;
    let loom_addr = free_addr().await;
    let metrics_addr = free_addr().await;
    let window_ms = 80u64;
    let cfg = format!(
        r#"
        [server]
        listen_tcp = "{loom_addr}"
        listen_uds = ""
        metrics_addr = "{metrics_addr}"
        slab_pool_mb = 8
        slab_bytes = 65536

        [coalesce]
        embeddings_ms = {window_ms}
        systemone_ms = {window_ms}

        [[worker]]
        id = "gpu-primary"
        kind = "llama_server_http"
        endpoint = "http://{chat}"
        models = ["gemma"]

        [[worker]]
        id = "gpu-embed-8b"
        kind = "llama_server_http"
        endpoint = "http://{embed}"
        models = ["embed"]

        [[route]]
        name = "embeddings"
        match_path = "/v1/embeddings"
        target_worker = "gpu-embed-8b"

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

    let chat_fut = async {
        let started = std::time::Instant::now();
        let resp = http_post(
            loom_addr,
            "/v1/chat/completions",
            r#"{"model":"gemma","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        (resp, started.elapsed())
    };
    let embed_fut = |input: &'static str| async move {
        let started = std::time::Instant::now();
        let resp = http_post(
            loom_addr,
            "/v1/embeddings",
            &format!(r#"{{"model":"embed","input":"{input}"}}"#),
        )
        .await;
        (resp, started.elapsed())
    };
    let ((chat_resp, chat_elapsed), (ra, ea), (rb, eb), (rc, ec)) = tokio::join!(
        chat_fut,
        embed_fut("one"),
        embed_fut("two"),
        embed_fut("three")
    );
    let chat_ms = chat_elapsed.as_millis();
    assert!(chat_resp.contains("chat"), "{chat_resp}");
    assert!(
        chat_ms < u128::from(window_ms),
        "chat should not wait out the embeddings coalesce window: {chat_ms} ms"
    );
    assert!(ra.contains("200"), "{ra}");
    assert!(rb.contains("200"), "{rb}");
    assert!(rc.contains("200"), "{rc}");
    for (label, elapsed) in [("one", ea), ("two", eb), ("three", ec)] {
        assert!(
            elapsed.as_millis() >= u128::from(window_ms.saturating_sub(15)),
            "embedding {label} should wait out the coalesce window: {} ms",
            elapsed.as_millis()
        );
    }
    let hits = embed_hits.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        hits, 1,
        "burst should become one upstream embeddings batch; hits={hits} a={ra} b={rb} c={rc}"
    );
}

#[tokio::test]
async fn coalesce_lone_embedding_waits_no_longer_than_window() {
    let embed_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let embed = spawn_embed_batch_mock(Arc::clone(&embed_hits)).await;
    let chat = spawn_labeled_mock("chat").await;
    let loom_addr = free_addr().await;
    let metrics_addr = free_addr().await;
    let window_ms = 60u64;
    let cfg = format!(
        r#"
        [server]
        listen_tcp = "{loom_addr}"
        listen_uds = ""
        metrics_addr = "{metrics_addr}"
        slab_pool_mb = 8
        slab_bytes = 65536

        [coalesce]
        embeddings_ms = {window_ms}
        systemone_ms = {window_ms}

        [[worker]]
        id = "gpu-primary"
        kind = "llama_server_http"
        endpoint = "http://{chat}"
        models = ["gemma"]

        [[worker]]
        id = "gpu-embed-8b"
        kind = "llama_server_http"
        endpoint = "http://{embed}"
        models = ["embed"]

        [[route]]
        name = "embeddings"
        match_path = "/v1/embeddings"
        target_worker = "gpu-embed-8b"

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

    let started = std::time::Instant::now();
    let resp = http_post(
        loom_addr,
        "/v1/embeddings",
        r#"{"model":"embed","input":"solo"}"#,
    )
    .await;
    let elapsed = started.elapsed().as_millis();
    assert!(resp.contains("200"), "{resp}");
    assert!(
        elapsed >= u128::from(window_ms.saturating_sub(15)),
        "lone embedding returned before the window: {elapsed} ms"
    );
    assert!(
        elapsed < u128::from(window_ms) + 120,
        "lone embedding waited longer than the window: {elapsed} ms"
    );
    assert_eq!(embed_hits.load(std::sync::atomic::Ordering::Relaxed), 1);
}

#[tokio::test]
async fn coalesce_bursts_systemone_into_one_batch() {
    let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let systemone = spawn_systemone_batch_mock(Arc::clone(&hits)).await;
    let chat = spawn_labeled_mock("chat").await;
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

        [coalesce]
        embeddings_ms = 50
        systemone_ms = 50

        [[worker]]
        id = "gpu-primary"
        kind = "llama_server_http"
        endpoint = "http://{chat}"
        models = ["gemma"]

        [[worker]]
        id = "npu-systemone"
        kind = "flm_systemone_http"
        endpoint = "http://{systemone}"

        [[route]]
        name = "systemone-gateway"
        match_path = "/v1/systemone"
        protocol = "systemone"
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

    let a = http_post(loom_addr, "/v1/systemone", r#"{"state":"one"}"#);
    let b = http_post(loom_addr, "/v1/systemone", r#"{"state":"two"}"#);
    let c = http_post(loom_addr, "/v1/systemone", r#"{"state":"three"}"#);
    let (ra, rb, rc) = tokio::join!(a, b, c);
    assert!(ra.contains("200"), "{ra}");
    assert!(rb.contains("200"), "{rb}");
    assert!(rc.contains("200"), "{rc}");
    assert!(ra.contains("one"), "{ra}");
    assert!(rb.contains("two"), "{rb}");
    assert!(rc.contains("three"), "{rc}");
    assert_eq!(
        hits.load(std::sync::atomic::Ordering::Relaxed),
        1,
        "systemone burst should become one upstream batch"
    );
}

async fn spawn_embed_batch_mock(hits: Arc<std::sync::atomic::AtomicUsize>) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let hits = Arc::clone(&hits);
            tokio::spawn(async move {
                let req = read_http_request(&mut stream).await;
                if req.starts_with("POST ") {
                    hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                let body_text = req.split("\r\n\r\n").nth(1).unwrap_or("{}");
                let parsed: serde_json::Value =
                    serde_json::from_str(body_text).unwrap_or(serde_json::json!({}));
                let count = match parsed.get("input") {
                    Some(serde_json::Value::Array(items)) => items.len(),
                    Some(_) => 1,
                    None => 0,
                };
                let data: Vec<_> = (0..count)
                    .map(|idx| {
                        let label = match parsed.get("input") {
                            Some(serde_json::Value::Array(items)) => items.get(idx).cloned(),
                            Some(other) => Some(other.clone()),
                            None => None,
                        };
                        serde_json::json!({"object":"embedding","index": idx, "embedding":[0.1], "label": label})
                    })
                    .collect();
                let body = serde_json::json!({"object":"list","data": data}).to_string();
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

async fn spawn_systemone_batch_mock(hits: Arc<std::sync::atomic::AtomicUsize>) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let hits = Arc::clone(&hits);
            tokio::spawn(async move {
                let req = read_http_request(&mut stream).await;
                if req.starts_with("POST ") {
                    hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                let body_text = req.split("\r\n\r\n").nth(1).unwrap_or("{}");
                let parsed: serde_json::Value =
                    serde_json::from_str(body_text).unwrap_or(serde_json::json!({}));
                let body = if let Some(requests) =
                    parsed.get("requests").and_then(|item| item.as_array())
                {
                    let responses: Vec<_> = requests
                        .iter()
                        .map(|item| {
                            serde_json::json!({
                                "answer": item.get("state").cloned().unwrap_or(serde_json::json!("ok"))
                            })
                        })
                        .collect();
                    serde_json::json!({ "responses": responses }).to_string()
                } else {
                    serde_json::json!({
                        "answer": parsed.get("state").cloned().unwrap_or(serde_json::json!("ok"))
                    })
                    .to_string()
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

async fn read_http_request(stream: &mut TcpStream) -> String {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    loop {
        let n = stream.read(&mut tmp).await.unwrap_or(0);
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(header_end) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
            let headers = String::from_utf8_lossy(&buf[..header_end]);
            let content_length = headers
                .lines()
                .find_map(|line| {
                    line.to_ascii_lowercase()
                        .strip_prefix("content-length:")
                        .and_then(|value| value.trim().parse::<usize>().ok())
                })
                .unwrap_or(0);
            if buf.len() >= header_end + 4 + content_length {
                break;
            }
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

#[tokio::test]
async fn ngram_cache_serves_while_npu_lease_is_held() {
    let loom_addr = free_addr().await;
    let metrics_addr = free_addr().await;
    let power = std::env::temp_dir().join(format!("loom-ac-m5-ngram-{}", std::process::id()));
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

        [[worker]]
        id = "gpu-primary"
        kind = "llama_server_http"
        endpoint = "http://127.0.0.1:9"

        [[worker]]
        id = "hybrid-spec"
        kind = "local_spec_ffi"
        engine = "mock"
        speculation_profile = "ngram-cache"
        target_device = "CPU"
        draft_device = "XDNA0"
        xclbin_owner = "ggml-xdna"
        models = ["ngram"]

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
        r#"{"owner":"file-golem","priority":"interactive"}"#,
    )
    .await;
    assert!(lease.contains("lease_id="), "{lease}");

    let resp = http_post(
        loom_addr,
        "/v1/chat/completions",
        r#"{"model":"ngram","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert!(resp.contains("200"), "{resp}");
    assert!(resp.contains("loom"), "{resp}");
    let _ = std::fs::remove_file(&power);
}

#[tokio::test]
async fn mock_speculation_profiles_generate() {
    for (profile, model) in [
        ("mtp", "mtp-spec"),
        ("eagle3", "eagle-spec"),
        ("dflash2", "dflash-spec"),
        ("dspark", "dspark-spec"),
        ("lilicorr", "lilicorr-spec"),
    ] {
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
        speculation_profile = "{profile}"
        models = ["{model}"]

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
            "/v1/chat/completions",
            &format!(
                r#"{{"model":"{model}","max_tokens":8,"messages":[{{"role":"user","content":"hi"}}]}}"#
            ),
        )
        .await;
        assert!(resp.contains("200"), "{profile} {resp}");
        assert!(resp.contains("loom"), "{profile} {resp}");
        assert!(!resp.contains("not available"), "{profile} {resp}");
    }
}

#[tokio::test]
async fn missing_speculation_draft_fails_closed() {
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
        engine = "llama"
        speculation_profile = "mtp"
        target_model = "/tmp/loom-missing-target.gguf"
        draft_model = "/tmp/loom-missing-mtp-draft.gguf"
        llama_lib_dir = "/tmp/loom-missing-llama"
        target_device = "ROCm0"
        draft_device = "ROCm0"
        models = ["mtp-spec"]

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
        "/v1/chat/completions",
        r#"{"model":"mtp-spec","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert!(
        resp.contains("502")
            || resp.contains("missing")
            || resp.contains("failed")
            || resp.contains("draft"),
        "{resp}"
    );
    assert!(!resp.contains("\"content\":\"loom"), "{resp}");
    assert!(!resp.contains("xdna-suffix"), "{resp}");
}

async fn spawn_labeled_mock(label: &'static str) -> SocketAddr {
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
                let body = format!(
                    "{{\"id\":\"{label}\",\"echo\":{}}}",
                    serde_json_escape(req.split("\r\n\r\n").nth(1).unwrap_or(""))
                );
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

fn serde_json_escape(text: &str) -> String {
    format!(
        "\"{}\"",
        text.replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n")
    )
}

async fn spawn_recording_mock(last: Arc<std::sync::Mutex<String>>) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let last = Arc::clone(&last);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).into_owned();
                if let Some(body) = req.split("\r\n\r\n").nth(1) {
                    *last.lock().unwrap() = body.to_string();
                }
                let body = "{\"choices\":[{\"message\":{\"content\":\"ok\"}}]}";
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

async fn spawn_classify_mock() -> SocketAddr {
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
                let body = if req.contains("write a title") {
                    r#"{"answers":{"tier":{"choice":"trivial"},"complexity":{"score":0.1}}}"#
                } else {
                    r#"{"answers":{"tier":{"choice":"standard"},"complexity":{"score":0.4}}}"#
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
