use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use thiserror::Error;

use crate::{EPHEMERAL_MAX_TOKENS, EPHEMERAL_TOKEN_CEILING, PRIMARY_TOKEN_THRESHOLD};

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read {path}: {source}")]
    Read {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("failed to parse {path}: {source}")]
    Parse {
        path: PathBuf,
        source: toml::de::Error,
    },
    #[error("config has no worker named {0}")]
    MissingWorker(String),
    #[error("config has no default chat route and no gpu-primary worker")]
    MissingDefaultRoute,
    #[error("config has no /v1/systemone route and no npu-systemone worker")]
    MissingSystemOneRoute,
    #[error("{0}")]
    Invalid(String),
}

#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub server: ServerConfig,
    #[serde(default)]
    pub spill: Option<SpillConfig>,
    #[serde(default)]
    pub npu_arbiter: Option<NpuArbiterConfig>,
    #[serde(default)]
    pub memory_guard: Option<MemoryGuardConfig>,
    #[serde(default)]
    pub radix: RadixConfig,
    #[serde(default)]
    pub headers: HeaderConfig,
    #[serde(default)]
    pub worker: Vec<WorkerConfig>,
    #[serde(default)]
    pub route: Vec<RouteConfig>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ServerConfig {
    #[serde(default = "default_listen_tcp")]
    pub listen_tcp: String,
    #[serde(default = "default_listen_uds")]
    pub listen_uds: Option<String>,
    #[serde(default = "default_metrics_addr")]
    pub metrics_addr: String,
    #[serde(default = "default_slab_pool_mb")]
    pub slab_pool_mb: usize,
    #[serde(default = "default_slab_bytes")]
    pub slab_bytes: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct SpillConfig {
    pub dir: String,
    pub max_bytes: String,
    pub min_tokens_to_spill: u32,
}

impl SpillConfig {
    pub fn max_bytes(&self) -> Result<u64, ConfigError> {
        parse_byte_size(&self.max_bytes)
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct NpuArbiterConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub device_path: Option<String>,
    pub power_supply_glob: Option<String>,
    pub flm_idle_unload_s: Option<u64>,
    pub handoff_drain_ms: Option<u64>,
    pub battery_defer_p2_ms: Option<u64>,
    pub ac_spill_p2_to_fallback: Option<bool>,
}

impl NpuArbiterConfig {
    pub fn idle_unload_s(&self) -> u64 {
        self.flm_idle_unload_s.unwrap_or(60)
    }

    pub fn drain_ms(&self) -> u64 {
        self.handoff_drain_ms.unwrap_or(500)
    }

    pub fn battery_defer_ms(&self) -> u64 {
        self.battery_defer_p2_ms.unwrap_or(30_000)
    }

    pub fn ac_spill(&self) -> bool {
        self.ac_spill_p2_to_fallback.unwrap_or(true)
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct MemoryGuardConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_psi_trigger")]
    pub psi_trigger: String,
    #[serde(default = "default_soft_gib")]
    pub sys_mem_soft_gib: u64,
    #[serde(default = "default_idle_shed_gib")]
    pub sys_mem_idle_shed_gib: u64,
    #[serde(default = "default_emergency_gib")]
    pub sys_mem_emergency_gib: u64,
    pub nvme_spill_fallback_dir: Option<String>,
    #[serde(default)]
    pub nvme_spill_enabled: bool,
    #[serde(default)]
    pub notify_on_stage3: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RadixConfig {
    #[serde(default = "default_primary_threshold")]
    pub primary_token_threshold: u32,
    #[serde(default = "default_ephemeral_max")]
    pub ephemeral_max_tokens: u32,
    #[serde(default = "default_ephemeral_ceiling")]
    pub ephemeral_token_ceiling: u32,
}

impl Default for RadixConfig {
    fn default() -> Self {
        Self {
            primary_token_threshold: PRIMARY_TOKEN_THRESHOLD,
            ephemeral_max_tokens: EPHEMERAL_MAX_TOKENS,
            ephemeral_token_ceiling: EPHEMERAL_TOKEN_CEILING,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct HeaderConfig {
    #[serde(default = "default_session_header")]
    pub session: String,
    #[serde(default = "default_lane_header")]
    pub lane: String,
    #[serde(default = "default_priority_header")]
    pub priority: String,
    #[serde(default = "default_eco_value")]
    pub eco_lane_value: String,
}

impl Default for HeaderConfig {
    fn default() -> Self {
        Self {
            session: default_session_header(),
            lane: default_lane_header(),
            priority: default_priority_header(),
            eco_lane_value: default_eco_value(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ClassifyPolicy {
    pub primary_token_threshold: u32,
    pub ephemeral_max_tokens: u32,
    pub ephemeral_token_ceiling: u32,
    pub eco_lane_value: String,
}

impl ClassifyPolicy {
    pub fn from_config(config: &Config) -> Self {
        Self {
            primary_token_threshold: config.radix.primary_token_threshold,
            ephemeral_max_tokens: config.radix.ephemeral_max_tokens,
            ephemeral_token_ceiling: config.radix.ephemeral_token_ceiling,
            eco_lane_value: config.headers.eco_lane_value.clone(),
        }
    }
}

impl Default for ClassifyPolicy {
    fn default() -> Self {
        Self {
            primary_token_threshold: PRIMARY_TOKEN_THRESHOLD,
            ephemeral_max_tokens: EPHEMERAL_MAX_TOKENS,
            ephemeral_token_ceiling: EPHEMERAL_TOKEN_CEILING,
            eco_lane_value: "eco".to_string(),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct WorkerConfig {
    pub id: String,
    pub kind: WorkerKind,
    pub endpoint: Option<String>,
    pub slots_total: Option<u32>,
    pub primary_slots: Option<Vec<u32>>,
    pub ephemeral_slots: Option<Vec<u32>>,
    pub models: Option<Vec<String>>,
    pub device_class: Option<DeviceClass>,
    pub xclbin_owner: Option<String>,
    pub slot_save_path: Option<String>,
    pub unload_path: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum WorkerKind {
    LlamaServerHttp,
    FlmSystemoneHttp,
    SystemoneHttp,
    LocalSpecFfi,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
pub enum DeviceClass {
    XDNA0,
    Vulkan0,
    ROCm0,
    Remote,
    CPU,
}

impl DeviceClass {
    pub fn as_header(self) -> &'static str {
        match self {
            Self::XDNA0 => "XDNA0",
            Self::Vulkan0 => "Vulkan0",
            Self::ROCm0 => "ROCm0",
            Self::Remote => "Remote",
            Self::CPU => "CPU",
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum SlotClass {
    Primary,
    Ephemeral,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum NpuPriority {
    Realtime,
    Interactive,
    Background,
}

impl NpuPriority {
    pub fn parse_header(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "realtime" | "p0" => Self::Realtime,
            "background" | "p2" => Self::Background,
            _ => Self::Interactive,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Realtime => "realtime",
            Self::Interactive => "interactive",
            Self::Background => "background",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum RouteProtocol {
    #[default]
    Openai,
    Anthropic,
    Systemone,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RouteConfig {
    pub name: String,
    pub match_path: Option<String>,
    pub match_path_prefix: Option<String>,
    pub match_header: Option<HashMap<String, String>>,
    pub match_model: Option<String>,
    pub max_tokens_lte: Option<u32>,
    pub min_tokens_gte: Option<u32>,
    pub target_worker: Option<String>,
    pub fallback_worker: Option<String>,
    pub respect_priority_header: Option<bool>,
    pub systemone_classify: Option<bool>,
    pub slot_class: Option<SlotClass>,
    pub protocol: Option<RouteProtocol>,
    #[serde(default)]
    pub default: bool,
}

impl Config {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|source| ConfigError::Read {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_toml_str(&text).map_err(|err| match err {
            ConfigError::Parse { source, .. } => ConfigError::Parse {
                path: path.to_path_buf(),
                source,
            },
            other => other,
        })
    }

    pub fn from_toml_str(text: &str) -> Result<Self, ConfigError> {
        let config: Self = toml::from_str(text).map_err(|source| ConfigError::Parse {
            path: PathBuf::from("<toml>"),
            source,
        })?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        let mut ids = HashSet::new();
        for worker in &self.worker {
            if !ids.insert(worker.id.as_str()) {
                return Err(ConfigError::Invalid(format!(
                    "duplicate worker id {}",
                    worker.id
                )));
            }
            if worker.kind != WorkerKind::LocalSpecFfi && worker.endpoint.is_none() {
                return Err(ConfigError::Invalid(format!(
                    "worker {} needs an endpoint",
                    worker.id
                )));
            }
            if let Some(total) = worker.slots_total {
                for slot in worker
                    .primary_slots
                    .iter()
                    .flatten()
                    .chain(worker.ephemeral_slots.iter().flatten())
                {
                    if *slot >= total {
                        return Err(ConfigError::Invalid(format!(
                            "worker {} slot {slot} is outside slots_total {total}",
                            worker.id
                        )));
                    }
                }
            }
            if let (Some(primary), Some(ephemeral)) =
                (&worker.primary_slots, &worker.ephemeral_slots)
            {
                for slot in primary {
                    if ephemeral.contains(slot) {
                        return Err(ConfigError::Invalid(format!(
                            "worker {} slot {slot} is in both primary and ephemeral pools",
                            worker.id
                        )));
                    }
                }
            }
        }

        if self.route.is_empty() {
            return Err(ConfigError::Invalid(
                "config needs at least one [[route]]".to_string(),
            ));
        }
        let defaults = self.route.iter().filter(|route| route.default).count();
        if defaults != 1 {
            return Err(ConfigError::Invalid(format!(
                "config needs exactly one default route, found {defaults}"
            )));
        }
        let mut names = HashSet::new();
        for route in &self.route {
            if !names.insert(route.name.as_str()) {
                return Err(ConfigError::Invalid(format!(
                    "duplicate route name {}",
                    route.name
                )));
            }
            let Some(target) = route.target_worker.as_deref() else {
                return Err(ConfigError::Invalid(format!(
                    "route {} needs target_worker",
                    route.name
                )));
            };
            self.worker(target)?;
            if let Some(fallback) = route.fallback_worker.as_deref() {
                self.worker(fallback)?;
            }
        }
        if let Some(spill) = &self.spill {
            if spill.dir.is_empty() {
                return Err(ConfigError::Invalid("spill.dir is empty".to_string()));
            }
            spill.max_bytes()?;
        }
        Ok(())
    }

    pub fn worker(&self, id: &str) -> Result<&WorkerConfig, ConfigError> {
        self.worker
            .iter()
            .find(|worker| worker.id == id)
            .ok_or_else(|| ConfigError::MissingWorker(id.to_string()))
    }

    pub fn default_chat_worker(&self) -> Result<&WorkerConfig, ConfigError> {
        if let Some(route) = self.route.iter().find(|route| route.default)
            && let Some(id) = route.target_worker.as_deref()
        {
            return self.worker(id);
        }
        self.worker
            .iter()
            .find(|worker| worker.kind == WorkerKind::LlamaServerHttp)
            .ok_or(ConfigError::MissingDefaultRoute)
    }

    pub fn default_chat_slot_class(&self) -> SlotClass {
        self.route
            .iter()
            .find(|route| route.default)
            .and_then(|route| route.slot_class)
            .unwrap_or(SlotClass::Primary)
    }

    pub fn systemone_worker(&self) -> Result<&WorkerConfig, ConfigError> {
        if let Some(route) = self.route.iter().find(|route| {
            route
                .match_path
                .as_deref()
                .is_some_and(|path| path == "/v1/systemone")
        }) && let Some(id) = route.target_worker.as_deref()
        {
            return self.worker(id);
        }
        self.worker
            .iter()
            .find(|worker| worker.kind == WorkerKind::FlmSystemoneHttp)
            .ok_or(ConfigError::MissingSystemOneRoute)
    }

    pub fn classify_policy(&self) -> ClassifyPolicy {
        ClassifyPolicy::from_config(self)
    }

    pub fn arbiter_enabled(&self) -> bool {
        self.npu_arbiter
            .as_ref()
            .map(|cfg| cfg.enabled)
            .unwrap_or(false)
    }
}

impl WorkerConfig {
    pub fn endpoint(&self) -> Result<&str, ConfigError> {
        self.endpoint
            .as_deref()
            .ok_or_else(|| ConfigError::MissingWorker(self.id.clone()))
    }

    pub fn device_header(&self) -> &'static str {
        self.device_class
            .unwrap_or(match self.kind {
                WorkerKind::FlmSystemoneHttp => DeviceClass::XDNA0,
                WorkerKind::LlamaServerHttp => DeviceClass::ROCm0,
                WorkerKind::SystemoneHttp => DeviceClass::Vulkan0,
                WorkerKind::LocalSpecFfi => DeviceClass::ROCm0,
            })
            .as_header()
    }

    pub fn pins_slots(&self) -> bool {
        self.kind == WorkerKind::LlamaServerHttp
            && (self.slots_total.is_some()
                || self.primary_slots.is_some()
                || self.ephemeral_slots.is_some())
    }

    pub fn needs_npu(&self) -> bool {
        self.device_class == Some(DeviceClass::XDNA0)
            || self.kind == WorkerKind::FlmSystemoneHttp
            || self.xclbin_owner.is_some()
    }

    pub fn owner(&self) -> &str {
        self.xclbin_owner.as_deref().unwrap_or(self.id.as_str())
    }

    pub fn save_path<'a>(&'a self, spill: Option<&'a SpillConfig>) -> Option<&'a str> {
        self.slot_save_path
            .as_deref()
            .or_else(|| spill.map(|cfg| cfg.dir.as_str()))
    }
}

/// Parse sizes such as `16 GiB`, `512MiB`, or a raw byte count.
pub fn parse_byte_size(text: &str) -> Result<u64, ConfigError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(ConfigError::Invalid("empty byte size".to_string()));
    }
    let split = trimmed
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(trimmed.len());
    let (number, unit) = trimmed.split_at(split);
    let value: f64 = number
        .trim()
        .parse()
        .map_err(|_| ConfigError::Invalid(format!("invalid byte size {text}")))?;
    let multiplier = match unit.trim().to_ascii_lowercase().as_str() {
        "" | "b" => 1.0,
        "k" | "kb" | "kib" => 1024.0,
        "m" | "mb" | "mib" => 1024.0 * 1024.0,
        "g" | "gb" | "gib" => 1024.0 * 1024.0 * 1024.0,
        "t" | "tb" | "tib" => 1024.0 * 1024.0 * 1024.0 * 1024.0,
        other => {
            return Err(ConfigError::Invalid(format!(
                "unknown byte size unit {other}"
            )));
        }
    };
    Ok((value * multiplier) as u64)
}

fn default_listen_tcp() -> String {
    "127.0.0.1:8080".to_string()
}

fn default_listen_uds() -> Option<String> {
    Some("/run/loom/loom.sock".to_string())
}

fn default_metrics_addr() -> String {
    "127.0.0.1:9108".to_string()
}

fn default_slab_pool_mb() -> usize {
    256
}

fn default_slab_bytes() -> usize {
    2 * 1024 * 1024
}

fn default_true() -> bool {
    true
}

fn default_primary_threshold() -> u32 {
    PRIMARY_TOKEN_THRESHOLD
}

fn default_ephemeral_max() -> u32 {
    EPHEMERAL_MAX_TOKENS
}

fn default_ephemeral_ceiling() -> u32 {
    EPHEMERAL_TOKEN_CEILING
}

fn default_session_header() -> String {
    "X-Loom-Session".to_string()
}

fn default_lane_header() -> String {
    "X-Loom-Lane".to_string()
}

fn default_priority_header() -> String {
    "X-Loom-Priority".to_string()
}

fn default_eco_value() -> String {
    "eco".to_string()
}

fn default_psi_trigger() -> String {
    "some 150000 1000000".to_string()
}

fn default_soft_gib() -> u64 {
    20
}

fn default_idle_shed_gib() -> u64 {
    14
}

fn default_emergency_gib() -> u64 {
    10
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_example_workers() {
        let cfg = Config::from_toml_str(
            r#"
            [server]
            listen_tcp = "127.0.0.1:8080"

            [[worker]]
            id = "gpu-primary"
            kind = "llama_server_http"
            endpoint = "http://127.0.0.1:8081"

            [[worker]]
            id = "npu-systemone"
            kind = "flm_systemone_http"
            endpoint = "http://127.0.0.1:52625"
            device_class = "XDNA0"

            [[route]]
            name = "systemone-gateway"
            match_path = "/v1/systemone"
            target_worker = "npu-systemone"

            [[route]]
            name = "primary-coding"
            default = true
            target_worker = "gpu-primary"
            "#,
        )
        .unwrap();

        assert_eq!(
            cfg.default_chat_worker().unwrap().endpoint().unwrap(),
            "http://127.0.0.1:8081"
        );
        assert_eq!(cfg.systemone_worker().unwrap().device_header(), "XDNA0");
    }

    #[test]
    fn parses_spec_example_routes() {
        let cfg = Config::from_toml_str(
            r#"
            [server]
            listen_tcp = "127.0.0.1:8080"

            [spill]
            dir = "/run/loom/slots"
            max_bytes = "16 GiB"
            min_tokens_to_spill = 8192

            [npu_arbiter]
            enabled = true
            device_path = "/dev/accel/accel0"

            [radix]
            primary_token_threshold = 4096

            [[worker]]
            id = "gpu-primary"
            kind = "llama_server_http"
            endpoint = "http://127.0.0.1:8081"
            slots_total = 4
            primary_slots = [0, 1]
            ephemeral_slots = [2, 3]

            [[worker]]
            id = "npu-systemone"
            kind = "flm_systemone_http"
            endpoint = "http://127.0.0.1:52625"
            device_class = "XDNA0"
            xclbin_owner = "flm"

            [[worker]]
            id = "gpu-systemone-fallback"
            kind = "systemone_http"
            endpoint = "http://127.0.0.1:8083"
            device_class = "Vulkan0"

            [[worker]]
            id = "npu-resident"
            kind = "llama_server_http"
            endpoint = "http://127.0.0.1:8082"
            device_class = "XDNA0"
            slots_total = 2

            [[worker]]
            id = "hybrid-spec"
            kind = "local_spec_ffi"
            xclbin_owner = "ggml-xdna"

            [[route]]
            name = "systemone-gateway"
            match_path = "/v1/systemone"
            target_worker = "npu-systemone"
            fallback_worker = "gpu-systemone-fallback"
            respect_priority_header = true

            [[route]]
            name = "subagent-title-summary"
            match_header = { "X-Loom-Lane" = "eco" }
            max_tokens_lte = 256
            target_worker = "npu-resident"
            slot_class = "ephemeral"

            [[route]]
            name = "primary-coding"
            default = true
            target_worker = "gpu-primary"
            slot_class = "primary"
            "#,
        )
        .unwrap();
        assert_eq!(cfg.radix.primary_token_threshold, 4096);
        assert_eq!(cfg.spill.as_ref().unwrap().max_bytes().unwrap(), 16 << 30);
        assert_eq!(
            cfg.route[1].match_header.as_ref().unwrap()["X-Loom-Lane"],
            "eco"
        );
    }

    #[test]
    fn unknown_worker_fails_validate() {
        let err = Config::from_toml_str(
            r#"
            [server]
            listen_tcp = "127.0.0.1:8080"

            [[worker]]
            id = "gpu-primary"
            kind = "llama_server_http"
            endpoint = "http://127.0.0.1:8081"

            [[route]]
            name = "primary-coding"
            default = true
            target_worker = "missing"
            "#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("missing"));
    }

    #[test]
    fn parse_byte_size_units() {
        assert_eq!(parse_byte_size("16 GiB").unwrap(), 16 << 30);
        assert_eq!(parse_byte_size("512").unwrap(), 512);
    }
}
