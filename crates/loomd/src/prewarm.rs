//! Idle AC repo KV snapshots for cold session restore.

use crate::proxy::Proxy;
use loom_backend::{erase_slot, post_path, save_slot};
use loom_core::{Config, SlotClass, SlotId};
use loom_radix::{estimate_tokens, fingerprint};
use loom_wire::{CanonicalizeOpts, canonicalize, scan_request, system_prompt_bytes};
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub struct PrewarmResult {
    pub filename: String,
    pub repo: String,
    pub system: String,
}

pub async fn run_prewarm(proxy: &Proxy, repo: &Path) -> Result<PrewarmResult, String> {
    let config = proxy.config.read().expect("config").clone();
    if !config.prewarm.enabled {
        return Err("prewarm disabled".to_string());
    }
    if config.prewarm.ac_only && !on_ac(&config) {
        return Err("prewarm is AC-only".to_string());
    }
    if proxy
        .memguard
        .as_ref()
        .is_some_and(|guard| guard.stage() >= 2)
    {
        return Err("prewarm refused during memguard stage 2".to_string());
    }
    let worker = config
        .default_chat_worker()
        .map_err(|err| err.to_string())?
        .clone();
    if config.prewarm.idle_only && proxy.supervisor.inflight(&worker.id) > 0 {
        return Err("prewarm yields to interactive traffic".to_string());
    }
    let repo = expand_repo(repo);
    if !repo.is_dir() {
        return Err(format!("repo {} is not a directory", repo.display()));
    }
    let prompt = compile_repo_prompt(&repo)?;
    let hash = repo_hash(&repo, &prompt);
    let filename = format!("{}{hash}.bin", config.prewarm.checkpoint_prefix);
    let model = worker
        .models
        .as_ref()
        .and_then(|models| models.first())
        .cloned()
        .unwrap_or_else(|| "loom".to_string());
    let body = json!({
        "model": model,
        "max_tokens": 1,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": "prewarm"}
        ]
    });
    let _guard = proxy
        .supervisor
        .ensure_ready(&worker.id, None)
        .await
        .map_err(|err| err.to_string())?;
    let slot = {
        let map = proxy.schedulers.lock().expect("schedulers");
        map.get(&worker.id)
            .map(|sched| sched.idle_slot(SlotClass::Primary).0)
            .unwrap_or(0)
    };
    let mut pinned = body;
    pinned["id_slot"] = json!(slot);
    pinned["cache_prompt"] = json!(true);
    let raw = serde_json::to_vec(&pinned).map_err(|err| err.to_string())?;
    let bytes = canonicalize_body(proxy, &config, &raw);
    let scan = scan_request(&bytes).map_err(|err| err.to_string())?;
    let system = system_prompt_bytes(&bytes, &scan)
        .map(|bytes| bytes.to_vec())
        .ok_or_else(|| "prewarm body has no system prompt".to_string())?;
    let key = fingerprint(Some(&system), None);
    let est = estimate_tokens(Some(&system), scan.messages.map(|span| span.slice(&bytes)));
    let (status, _) = post_path(
        &proxy.client,
        &worker,
        "/v1/chat/completions",
        bytes.clone().into(),
    )
    .await
    .map_err(|err| err.to_string())?;
    if !status.is_success() {
        return Err(format!("prewarm completion failed: {status}"));
    }
    if let Some(dir) = worker.save_path(config.spill.as_ref()) {
        let _ = fs::create_dir_all(dir);
    }
    save_slot(&proxy.client, &worker, slot, &filename)
        .await
        .map_err(|err| err.to_string())?;
    let _ = erase_slot(&proxy.client, &worker, slot).await;
    let mut map = proxy.schedulers.lock().expect("schedulers");
    if let Some(sched) = map.get_mut(&worker.id) {
        sched.mark_free(SlotId(slot));
        sched.register_prewarm(key, filename.clone(), est, now_ns());
    }
    Ok(PrewarmResult {
        filename,
        repo: repo.display().to_string(),
        system: prompt,
    })
}

fn canonicalize_body(proxy: &Proxy, config: &Config, body: &[u8]) -> Vec<u8> {
    if !config.canonicalize.enabled {
        return body.to_vec();
    }
    let mut slab = proxy.slabs.checkout();
    let rewritten = canonicalize(
        body,
        CanonicalizeOpts {
            pin_timestamps: config.canonicalize.pin_timestamps,
            sort_tool_keys: config.canonicalize.sort_tool_keys,
        },
        &mut slab,
    );
    let out = if rewritten.is_ok() {
        slab.split().freeze().to_vec()
    } else {
        body.to_vec()
    };
    proxy.slabs.checkin(slab);
    out
}

pub fn compile_repo_prompt(repo: &Path) -> Result<String, String> {
    let mut out = String::new();
    let agents = repo.join("AGENTS.md");
    if agents.is_file() {
        out.push_str("AGENTS.md\n");
        out.push_str(&read_limited(&agents, 16_384)?);
        out.push('\n');
    }
    out.push_str("DIR\n");
    out.push_str(&dir_map(repo)?);
    out.push_str("HEADERS\n");
    for path in core_headers(repo) {
        out.push_str(&path.display().to_string());
        out.push('\n');
        out.push_str(&read_limited(&path, 4_096)?);
        out.push('\n');
    }
    if out.trim().is_empty() {
        return Err("repo has no AGENTS.md, directory map, or headers".to_string());
    }
    Ok(out)
}

fn dir_map(repo: &Path) -> Result<String, String> {
    let mut names = Vec::new();
    let entries = fs::read_dir(repo).map_err(|err| err.to_string())?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        names.push(name);
    }
    names.sort();
    Ok(names.join("\n") + "\n")
}

fn core_headers(repo: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for candidate in [
        "README.md",
        "src/lib.rs",
        "src/main.rs",
        "crates/loom-core/src/lib.rs",
    ] {
        let path = repo.join(candidate);
        if path.is_file() {
            out.push(path);
        }
    }
    out
}

fn read_limited(path: &Path, max: usize) -> Result<String, String> {
    let text = fs::read_to_string(path).map_err(|err| err.to_string())?;
    Ok(text.chars().take(max).collect())
}

fn repo_hash(repo: &Path, prompt: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(repo.display().to_string().as_bytes());
    hasher.update(&[0xff]);
    hasher.update(prompt.as_bytes());
    hasher.finalize().to_hex().chars().take(16).collect()
}

fn expand_repo(repo: &Path) -> PathBuf {
    let text = repo.to_string_lossy();
    PathBuf::from(loom_core::expand_home_str(&text))
}

fn on_ac(config: &Config) -> bool {
    let glob = config
        .npu_arbiter
        .as_ref()
        .and_then(|cfg| cfg.power_supply_glob.as_deref())
        .unwrap_or("/sys/class/power_supply/AC*/online");
    read_ac(glob).unwrap_or(true)
}

fn read_ac(glob: &str) -> Option<bool> {
    let candidates = if glob.contains('*') {
        fs::read_dir("/sys/class/power_supply")
            .ok()?
            .flatten()
            .map(|entry| entry.path().join("online"))
            .filter(|path| {
                path.parent()
                    .and_then(|parent| parent.file_name())
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("AC"))
            })
            .collect::<Vec<_>>()
    } else {
        vec![PathBuf::from(glob)]
    };
    for candidate in candidates {
        if let Ok(text) = fs::read_to_string(candidate) {
            return Some(text.trim() == "1");
        }
    }
    None
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}
