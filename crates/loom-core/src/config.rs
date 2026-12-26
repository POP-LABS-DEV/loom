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
    #[serde(default)]
    pub supervisor: SupervisorConfig,
    #[serde(default)]
    pub group: Vec<GroupConfig>,
    #[serde(default)]
    pub canonicalize: CanonicalizeConfig,
    #[serde(default)]
    pub kv: KvConfig,
    #[serde(default)]
    pub prewarm: PrewarmConfig,
    #[serde(default)]
    pub autorouter: AutorouterConfig,
    #[serde(default)]
    pub stuck_loop: StuckLoopConfig,
    #[serde(default)]
    pub coalesce: CoalesceConfig,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CoalesceConfig {
    #[serde(default = "default_coalesce_ms")]
    pub embeddings_ms: u64,
    #[serde(default = "default_coalesce_ms")]
    pub systemone_ms: u64,
}

impl Default for CoalesceConfig {
    fn default() -> Self {
        Self {
            embeddings_ms: default_coalesce_ms(),
            systemone_ms: default_coalesce_ms(),
        }
    }
}

fn default_coalesce_ms() -> u64 {
    20
}

#[derive(Clone, Debug, Deserialize)]
pub struct StuckLoopConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_stuck_window")]
    pub window: usize,
    #[serde(default = "default_stuck_matches")]
    pub matches: usize,
    #[serde(default = "default_stuck_policy")]
    pub policy: String,
    #[serde(default)]
    pub escalate_worker: String,
}

impl Default for StuckLoopConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            window: default_stuck_window(),
            matches: default_stuck_matches(),
            policy: default_stuck_policy(),
            escalate_worker: String::new(),
        }
    }
}

fn default_stuck_window() -> usize {
    6
}

fn default_stuck_matches() -> usize {
    3
}

fn default_stuck_policy() -> String {
    "hint".to_string()
}

#[derive(Clone, Debug, Deserialize)]
pub struct AutorouterConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_autorouter_aliases")]
    pub aliases: Vec<String>,
    #[serde(default = "default_autorouter_worker")]
    pub trivial_worker: String,
    #[serde(default = "default_autorouter_worker")]
    pub standard_worker: String,
    #[serde(default)]
    pub cloud_worker: String,
}

impl Default for AutorouterConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            aliases: default_autorouter_aliases(),
            trivial_worker: default_autorouter_worker(),
            standard_worker: default_autorouter_worker(),
            cloud_worker: String::new(),
        }
    }
}

impl AutorouterConfig {
    pub fn is_alias(&self, model: &str) -> bool {
        self.enabled && self.aliases.iter().any(|alias| alias == model)
    }
}

fn default_autorouter_aliases() -> Vec<String> {
    vec!["auto".to_string(), "auto-code".to_string()]
}

fn default_autorouter_worker() -> String {
    "gpu-primary".to_string()
}

#[derive(Clone, Debug, Deserialize)]
pub struct PrewarmConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub ac_only: bool,
    #[serde(default = "default_true")]
    pub idle_only: bool,
    #[serde(default = "default_prewarm_prefix")]
    pub checkpoint_prefix: String,
}

impl Default for PrewarmConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            ac_only: true,
            idle_only: true,
            checkpoint_prefix: default_prewarm_prefix(),
        }
    }
}

fn default_prewarm_prefix() -> String {
    "repo-".to_string()
}

#[derive(Clone, Debug, Deserialize)]
pub struct KvConfig {
    #[serde(default = "default_true")]
    pub unified: bool,
    #[serde(default = "default_true")]
    pub cache_idle_slots: bool,
}

impl Default for KvConfig {
    fn default() -> Self {
        Self {
            unified: true,
            cache_idle_slots: true,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KvAccounting {
    pub unified: bool,
    pub cache_idle_slots: bool,
    pub slots: u32,
    pub pool_tokens: u32,
    pub booked_tokens: u32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CanonicalizeConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub pin_timestamps: bool,
    #[serde(default = "default_true")]
    pub sort_tool_keys: bool,
}

impl Default for CanonicalizeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            pin_timestamps: true,
            sort_tool_keys: true,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct SupervisorConfig {
    #[serde(default = "default_ttl_s")]
    pub default_ttl_s: u64,
    #[serde(default = "default_health_timeout_s")]
    pub health_timeout_s: u64,
}

impl Default for SupervisorConfig {
    fn default() -> Self {
        Self {
            default_ttl_s: default_ttl_s(),
            health_timeout_s: default_health_timeout_s(),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct GroupConfig {
    pub id: String,
    #[serde(default)]
    pub exclusive: bool,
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
    pub aliases: Option<Vec<String>>,
    pub device_class: Option<DeviceClass>,
    pub xclbin_owner: Option<String>,
    pub slot_save_path: Option<String>,
    pub unload_path: Option<String>,
    pub target_model: Option<String>,
    pub draft_model: Option<String>,
    pub target_device: Option<DeviceClass>,
    pub draft_device: Option<DeviceClass>,
    pub k_min: Option<u32>,
    pub k_max: Option<u32>,
    pub enable_prompt_lookup: Option<bool>,
    pub npu_priority: Option<NpuPriority>,
    pub engine: Option<SpecEngineKind>,
    pub llama_lib_dir: Option<String>,
    pub ggml_backend_dir: Option<String>,
    pub xdna_backend: Option<String>,
    pub n_ctx: Option<u32>,
    pub n_gpu_layers: Option<i32>,
    #[serde(default)]
    pub speculation_profile: Option<SpeculationProfile>,
    #[serde(default)]
    pub command: Vec<String>,
    pub health_path: Option<String>,
    pub ttl_s: Option<u64>,
    pub group: Option<String>,
    #[serde(default)]
    pub resident: bool,
    #[serde(default = "default_true")]
    pub loadable: bool,
    #[serde(default)]
    pub env: HashMap<String, String>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum WorkerKind {
    LlamaServerHttp,
    FlmSystemoneHttp,
    SystemoneHttp,
    LocalSpecFfi,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum SpecEngineKind {
    #[default]
    Llama,
    Mock,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "kebab-case")]
pub enum SpeculationProfile {
    #[default]
    XdnaSuffix,
    Mtp,
    Eagle3,
    Dflash2,
    Dspark,
    Lilicorr,
    NgramCache,
}

impl SpeculationProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::XdnaSuffix => "xdna-suffix",
            Self::Mtp => "mtp",
            Self::Eagle3 => "eagle3",
            Self::Dflash2 => "dflash2",
            Self::Dspark => "dspark",
            Self::Lilicorr => "lilicorr",
            Self::NgramCache => "ngram-cache",
        }
    }

    pub fn is_available(self) -> bool {
        matches!(
            self,
            Self::XdnaSuffix
                | Self::Mtp
                | Self::Eagle3
                | Self::Dflash2
                | Self::Dspark
                | Self::Lilicorr
                | Self::NgramCache
        )
    }

    pub fn uses_llama_draft(self) -> bool {
        matches!(
            self,
            Self::Mtp | Self::Eagle3 | Self::Dflash2 | Self::Dspark | Self::Lilicorr
        )
    }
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
        let mut config: Self = toml::from_str(text).map_err(|source| ConfigError::Parse {
            path: PathBuf::from("<toml>"),
            source,
        })?;
        config.expand_home();
        config.validate()?;
        Ok(config)
    }

    fn expand_home(&mut self) {
        expand_opt(&mut self.server.listen_uds);
        if let Some(spill) = self.spill.as_mut() {
            spill.dir = expand_home_str(&spill.dir);
        }
        if let Some(arbiter) = self.npu_arbiter.as_mut() {
            expand_opt(&mut arbiter.device_path);
            expand_opt(&mut arbiter.power_supply_glob);
        }
        if let Some(guard) = self.memory_guard.as_mut() {
            expand_opt(&mut guard.nvme_spill_fallback_dir);
        }
        for worker in &mut self.worker {
            worker.expand_home();
        }
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        let mut ids = HashSet::new();
        let mut groups = HashSet::new();
        for group in &self.group {
            if group.id.is_empty() {
                return Err(ConfigError::Invalid("group id is empty".to_string()));
            }
            if !groups.insert(group.id.as_str()) {
                return Err(ConfigError::Invalid(format!(
                    "duplicate group id {}",
                    group.id
                )));
            }
        }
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
            if worker.kind == WorkerKind::LocalSpecFfi {
                worker.validate_spec()?;
            }
            if let Some(group) = worker.group.as_deref()
                && !self.group.is_empty()
                && !groups.contains(group)
            {
                return Err(ConfigError::Invalid(format!(
                    "worker {} names unknown group {group}",
                    worker.id
                )));
            }
            if !worker.command.is_empty() && worker.command[0].is_empty() {
                return Err(ConfigError::Invalid(format!(
                    "worker {} command is empty",
                    worker.id
                )));
            }
        }
        let mut model_owner = HashMap::new();
        for worker in &self.worker {
            for name in worker.model_names() {
                if let Some(other) = model_owner.insert(name.to_string(), worker.id.as_str()) {
                    return Err(ConfigError::Invalid(format!(
                        "model {name} is listed on both {other} and {}",
                        worker.id
                    )));
                }
            }
        }
        for worker in &self.worker {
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
        if self.autorouter.enabled {
            if !self.autorouter.trivial_worker.is_empty() {
                self.worker(&self.autorouter.trivial_worker)?;
            }
            if !self.autorouter.standard_worker.is_empty() {
                self.worker(&self.autorouter.standard_worker)?;
            }
            if !self.autorouter.cloud_worker.is_empty() {
                self.worker(&self.autorouter.cloud_worker)?;
            }
        }
        if self.stuck_loop.enabled && !self.stuck_loop.escalate_worker.is_empty() {
            self.worker(&self.stuck_loop.escalate_worker)?;
        }
        if self.stuck_loop.enabled
            && !matches!(
                self.stuck_loop.policy.as_str(),
                "hint" | "escalate" | "notify"
            )
        {
            return Err(ConfigError::Invalid(format!(
                "stuck_loop.policy must be hint, escalate, or notify, got {}",
                self.stuck_loop.policy
            )));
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

    pub fn kv_accounting(&self, worker: &WorkerConfig) -> KvAccounting {
        worker.kv_accounting(&self.kv)
    }

    pub fn arbiter_enabled(&self) -> bool {
        self.npu_arbiter
            .as_ref()
            .map(|cfg| cfg.enabled)
            .unwrap_or(false)
    }

    pub fn has_model_catalog(&self) -> bool {
        self.worker
            .iter()
            .any(|worker| worker.model_names().next().is_some())
    }

    pub fn worker_for_model(&self, model: &str) -> Option<&WorkerConfig> {
        self.worker.iter().find(|worker| worker.owns_model(model))
    }

    pub fn catalog_models(&self) -> Vec<String> {
        let mut names = Vec::new();
        for worker in &self.worker {
            for name in worker.model_names() {
                names.push(name.to_string());
            }
        }
        names
    }

    pub fn group_exclusive(&self, id: &str) -> bool {
        self.group
            .iter()
            .find(|group| group.id == id)
            .map(|group| group.exclusive)
            .unwrap_or(id == "local-llm")
    }

    pub fn workers_in_group<'a>(&'a self, id: &'a str) -> impl Iterator<Item = &'a WorkerConfig> {
        self.worker
            .iter()
            .filter(move |worker| worker.group.as_deref() == Some(id))
    }
}

impl WorkerConfig {
    pub fn endpoint(&self) -> Result<&str, ConfigError> {
        self.endpoint
            .as_deref()
            .ok_or_else(|| ConfigError::MissingWorker(self.id.clone()))
    }

    pub fn model_names(&self) -> impl Iterator<Item = &str> {
        self.models
            .iter()
            .flatten()
            .chain(self.aliases.iter().flatten())
            .map(String::as_str)
    }

    pub fn owns_model(&self, model: &str) -> bool {
        self.model_names().any(|name| name == model)
    }

    pub fn device_header(&self) -> &'static str {
        self.target_device
            .or(self.device_class)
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

    pub fn command_has_flag(&self, flag: &str) -> bool {
        self.command.iter().any(|arg| arg == flag)
    }

    pub fn ctx_tokens(&self) -> u32 {
        if let Some(n_ctx) = self.n_ctx {
            return n_ctx;
        }
        command_flag_u32(&self.command, "-c")
            .or_else(|| command_flag_u32(&self.command, "--ctx-size"))
            .unwrap_or(4096)
    }

    pub fn kv_accounting(&self, kv: &KvConfig) -> KvAccounting {
        let slots = self.slots_total.unwrap_or(1).max(1);
        let pool_tokens = self.ctx_tokens();
        let unified = if self.command_has_flag("--no-kv-unified") {
            false
        } else if self.command_has_flag("--kv-unified") || self.command_has_flag("-kvu") {
            true
        } else {
            kv.unified
        };
        let cache_idle_slots = if self.command_has_flag("--no-cache-idle-slots") {
            false
        } else if self.command_has_flag("--cache-idle-slots") {
            true
        } else {
            kv.cache_idle_slots
        };
        let booked_tokens = if unified {
            pool_tokens
        } else {
            pool_tokens.saturating_mul(slots)
        };
        KvAccounting {
            unified,
            cache_idle_slots,
            slots,
            pool_tokens,
            booked_tokens,
        }
    }

    pub fn needs_npu(&self) -> bool {
        if self.kind == WorkerKind::LocalSpecFfi
            && self.speculation_profile() == SpeculationProfile::NgramCache
        {
            return self.device_class == Some(DeviceClass::XDNA0)
                || self.target_device == Some(DeviceClass::XDNA0);
        }
        if self.kind == WorkerKind::LocalSpecFfi && self.speculation_profile().uses_llama_draft() {
            return self.device_class == Some(DeviceClass::XDNA0)
                || self.target_device == Some(DeviceClass::XDNA0)
                || self.draft_device == Some(DeviceClass::XDNA0);
        }
        self.device_class == Some(DeviceClass::XDNA0)
            || self.draft_device == Some(DeviceClass::XDNA0)
            || self.kind == WorkerKind::FlmSystemoneHttp
            || self.xclbin_owner.is_some()
    }

    pub fn speculation_profile(&self) -> SpeculationProfile {
        self.speculation_profile.unwrap_or_default()
    }

    pub fn uses_draft_model(&self) -> bool {
        self.kind == WorkerKind::LocalSpecFfi
            && self.speculation_profile() != SpeculationProfile::NgramCache
    }

    pub fn spec_engine(&self) -> SpecEngineKind {
        self.engine.unwrap_or_default()
    }

    pub fn spec_k_min(&self) -> u32 {
        self.k_min.unwrap_or(1).clamp(1, 16)
    }

    pub fn spec_k_max(&self) -> u32 {
        self.k_max.unwrap_or(12).clamp(self.spec_k_min(), 16)
    }

    pub fn prompt_lookup(&self) -> bool {
        self.enable_prompt_lookup.unwrap_or(true)
    }

    pub fn lease_priority(&self) -> NpuPriority {
        self.npu_priority.unwrap_or(NpuPriority::Interactive)
    }

    fn validate_spec(&self) -> Result<(), ConfigError> {
        let k_min = self.k_min.unwrap_or(1);
        let k_max = self.k_max.unwrap_or(12);
        if !(1..=16).contains(&k_min) || !(1..=16).contains(&k_max) || k_min > k_max {
            return Err(ConfigError::Invalid(format!(
                "worker {} needs k_min and k_max in [1, 16] with k_min <= k_max",
                self.id
            )));
        }
        if self.spec_engine() == SpecEngineKind::Mock {
            return Ok(());
        }
        if self
            .target_model
            .as_deref()
            .is_none_or(|path| path.is_empty())
        {
            return Err(ConfigError::Invalid(format!(
                "worker {} needs target_model",
                self.id
            )));
        }
        if self.uses_draft_model()
            && self
                .draft_model
                .as_deref()
                .is_none_or(|path| path.is_empty())
        {
            return Err(ConfigError::Invalid(format!(
                "worker {} needs target_model and draft_model",
                self.id
            )));
        }
        Ok(())
    }

    pub fn owner(&self) -> &str {
        self.xclbin_owner.as_deref().unwrap_or(self.id.as_str())
    }

    pub fn save_path<'a>(&'a self, spill: Option<&'a SpillConfig>) -> Option<&'a str> {
        self.slot_save_path
            .as_deref()
            .or_else(|| spill.map(|cfg| cfg.dir.as_str()))
    }

    pub fn health_path(&self) -> &str {
        self.health_path.as_deref().unwrap_or("/health")
    }

    pub fn is_loadable(&self) -> bool {
        self.loadable
    }

    pub fn is_resident(&self) -> bool {
        self.resident
    }

    pub fn idle_ttl_s(&self, default_ttl_s: u64) -> Option<u64> {
        if self.resident {
            return None;
        }
        match self.ttl_s {
            Some(0) => None,
            Some(ttl) => Some(ttl),
            None => Some(default_ttl_s),
        }
    }

    pub fn supervised(&self) -> bool {
        self.kind == WorkerKind::LocalSpecFfi || !self.command.is_empty()
    }

    fn expand_home(&mut self) {
        expand_opt(&mut self.endpoint);
        expand_opt(&mut self.slot_save_path);
        expand_opt(&mut self.unload_path);
        expand_opt(&mut self.target_model);
        expand_opt(&mut self.draft_model);
        expand_opt(&mut self.llama_lib_dir);
        expand_opt(&mut self.ggml_backend_dir);
        expand_opt(&mut self.xdna_backend);
        expand_opt(&mut self.health_path);
        for arg in &mut self.command {
            *arg = expand_home_str(arg);
        }
        for value in self.env.values_mut() {
            *value = expand_home_str(value);
        }
        if let Some(models) = self.models.as_mut() {
            for name in models {
                *name = expand_home_str(name);
            }
        }
        if let Some(aliases) = self.aliases.as_mut() {
            for name in aliases {
                *name = expand_home_str(name);
            }
        }
    }
}

/// Expand `$HOME` and `${HOME}` using the process environment.
pub fn expand_home_str(text: &str) -> String {
    let home = std::env::var("HOME").unwrap_or_default();
    text.replace("${HOME}", &home).replace("$HOME", &home)
}

fn expand_opt(value: &mut Option<String>) {
    if let Some(text) = value.as_mut() {
        *text = expand_home_str(text);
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

fn command_flag_u32(command: &[String], flag: &str) -> Option<u32> {
    command
        .windows(2)
        .find(|pair| pair[0] == flag)
        .and_then(|pair| pair[1].parse().ok())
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

fn default_ttl_s() -> u64 {
    1800
}

fn default_health_timeout_s() -> u64 {
    180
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
            engine = "mock"
            xclbin_owner = "ggml-xdna"
            target_device = "ROCm0"
            draft_device = "XDNA0"
            k_min = 1
            k_max = 12
            enable_prompt_lookup = true
            npu_priority = "interactive"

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
        let spec = cfg.worker("hybrid-spec").unwrap();
        assert_eq!(spec.spec_engine(), SpecEngineKind::Mock);
        assert_eq!(spec.spec_k_max(), 12);
        assert!(spec.needs_npu());
        assert_eq!(spec.device_header(), "ROCm0");
    }

    #[test]
    fn parses_hybrid_spec_models() {
        let cfg = Config::from_toml_str(
            r#"
            [server]
            listen_tcp = "127.0.0.1:8080"

            [[worker]]
            id = "gpu-primary"
            kind = "llama_server_http"
            endpoint = "http://127.0.0.1:8081"

            [[worker]]
            id = "hybrid-spec"
            kind = "local_spec_ffi"
            target_model = "/models/qwen3-70b-q4.gguf"
            target_device = "ROCm0"
            draft_model = "/models/qwen3-4b-q4.gguf"
            draft_device = "XDNA0"
            xclbin_owner = "ggml-xdna"
            npu_priority = "interactive"
            k_min = 1
            k_max = 12
            enable_prompt_lookup = true
            llama_lib_dir = "/opt/llama/lib"
            xdna_backend = "/opt/xdna/libggml-xdna.so"

            [[route]]
            name = "primary-coding"
            default = true
            target_worker = "gpu-primary"
            "#,
        )
        .unwrap();
        let spec = cfg.worker("hybrid-spec").unwrap();
        assert_eq!(
            spec.target_model.as_deref(),
            Some("/models/qwen3-70b-q4.gguf")
        );
        assert_eq!(spec.draft_device, Some(DeviceClass::XDNA0));
        assert_eq!(spec.lease_priority(), NpuPriority::Interactive);
        assert!(spec.prompt_lookup());
    }

    #[test]
    fn llama_spec_without_models_fails() {
        let err = Config::from_toml_str(
            r#"
            [server]
            listen_tcp = "127.0.0.1:8080"

            [[worker]]
            id = "gpu-primary"
            kind = "llama_server_http"
            endpoint = "http://127.0.0.1:8081"

            [[worker]]
            id = "hybrid-spec"
            kind = "local_spec_ffi"

            [[route]]
            name = "primary-coding"
            default = true
            target_worker = "gpu-primary"
            "#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("target_model"));
    }

    #[test]
    fn worker_aliases_select_the_owner() {
        let cfg = Config::from_toml_str(
            r#"
            [server]
            listen_tcp = "127.0.0.1:8080"

            [[worker]]
            id = "gpu-primary"
            kind = "llama_server_http"
            endpoint = "http://127.0.0.1:8081"
            models = ["gemma-4-31b-heretic"]
            aliases = ["gemma", "general"]

            [[route]]
            name = "primary-coding"
            default = true
            target_worker = "gpu-primary"
            "#,
        )
        .unwrap();
        assert!(cfg.has_model_catalog());
        assert_eq!(
            cfg.worker_for_model("gemma")
                .map(|worker| worker.id.as_str()),
            Some("gpu-primary")
        );
        assert_eq!(
            cfg.catalog_models(),
            vec![
                "gemma-4-31b-heretic".to_string(),
                "gemma".to_string(),
                "general".to_string()
            ]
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

    #[test]
    fn expands_home_and_parses_supervisor_fields() {
        let home = std::env::var("HOME").unwrap_or_default();
        let cfg = Config::from_toml_str(
            r#"
            [server]
            listen_tcp = "127.0.0.1:8080"

            [supervisor]
            default_ttl_s = 1800
            health_timeout_s = 30

            [[group]]
            id = "local-llm"
            exclusive = true

            [[group]]
            id = "resident"
            exclusive = false

            [[worker]]
            id = "gpu-primary"
            kind = "llama_server_http"
            endpoint = "http://127.0.0.1:8081"
            group = "local-llm"
            ttl_s = 1800
            command = ["$HOME/bin/llama-server", "-m", "${HOME}/models/gemma.gguf"]
            env = { LD_LIBRARY_PATH = "$HOME/lib" }
            models = ["gemma"]

            [[worker]]
            id = "gpu-qwen"
            kind = "llama_server_http"
            endpoint = "http://127.0.0.1:8085"
            group = "local-llm"
            loadable = false
            models = ["qwen"]

            [[worker]]
            id = "gpu-embed-8b"
            kind = "llama_server_http"
            endpoint = "http://127.0.0.1:8082"
            group = "resident"
            resident = true
            models = ["embed"]

            [[route]]
            name = "primary-coding"
            default = true
            target_worker = "gpu-primary"
            "#,
        )
        .unwrap();
        let gemma = cfg.worker("gpu-primary").unwrap();
        assert_eq!(gemma.command[0], format!("{home}/bin/llama-server"));
        assert_eq!(gemma.command[2], format!("{home}/models/gemma.gguf"));
        let lib_path = format!("{home}/lib");
        assert_eq!(
            gemma.env.get("LD_LIBRARY_PATH").map(String::as_str),
            Some(lib_path.as_str())
        );
        assert_eq!(gemma.idle_ttl_s(cfg.supervisor.default_ttl_s), Some(1800));
        assert!(cfg.group_exclusive("local-llm"));
        assert!(!cfg.group_exclusive("resident"));
        let qwen = cfg.worker("gpu-qwen").unwrap();
        assert!(!qwen.is_loadable());
        let embed = cfg.worker("gpu-embed-8b").unwrap();
        let kv = cfg.kv_accounting(gemma);
        assert!(kv.unified);
        assert_eq!(kv.booked_tokens, kv.pool_tokens);
        assert!(embed.is_resident());
        assert_eq!(embed.idle_ttl_s(1800), None);
        assert_eq!(cfg.supervisor.health_timeout_s, 30);
    }

    #[test]
    fn production_systemone_routes_have_no_gpu_fallback() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../loom.toml");
        let cfg = Config::load(path).unwrap();
        assert!(cfg.worker("gpu-kev").is_err());
        assert!(cfg.worker_for_model("kev").is_none());
        assert!(cfg.worker_for_model("kev-4b").is_none());
        assert!(cfg.worker_for_model("mammoth-1").is_some());
        assert_eq!(
            cfg.worker_for_model("mammoth")
                .map(|worker| worker.id.as_str()),
            Some("gpu-mammoth")
        );
        for name in [
            "systemone-gateway",
            "systemone-models",
            "systemone-decisions",
        ] {
            let route = cfg
                .route
                .iter()
                .find(|route| route.name == name)
                .unwrap_or_else(|| panic!("{name}"));
            assert_eq!(route.target_worker.as_deref(), Some("npu-systemone"));
            assert!(route.fallback_worker.is_none());
        }
        let gemma = cfg.worker("gpu-primary").unwrap();
        assert!(gemma.command.iter().any(|arg| arg == "--kv-unified"));
        let kv = cfg.kv_accounting(gemma);
        assert!(kv.unified);
        assert_eq!(kv.pool_tokens, 32768);
        assert_eq!(kv.booked_tokens, 32768);
        assert_eq!(kv.slots, 4);
        assert!(cfg.autorouter.is_alias("auto"));
        assert!(cfg.autorouter.is_alias("auto-code"));
        assert_eq!(cfg.autorouter.trivial_worker, "gpu-primary");
        assert_eq!(cfg.autorouter.standard_worker, "gpu-primary");
        assert!(cfg.autorouter.cloud_worker.is_empty());
        assert_eq!(
            cfg.worker_for_model("auto")
                .map(|worker| worker.id.as_str()),
            Some("gpu-primary")
        );
        let embeddings = cfg
            .route
            .iter()
            .find(|route| route.name == "embeddings")
            .expect("embeddings");
        assert_eq!(embeddings.target_worker.as_deref(), Some("gpu-embed-8b"));
        let rerank = cfg
            .route
            .iter()
            .find(|route| route.name == "rerank")
            .expect("rerank");
        assert_eq!(rerank.target_worker.as_deref(), Some("gpu-rerank"));
        assert_eq!(rerank.match_path.as_deref(), Some("/v1/rerank"));
        let audio = cfg
            .route
            .iter()
            .find(|route| route.name == "audio-transcriptions")
            .expect("audio-transcriptions");
        assert_eq!(audio.target_worker.as_deref(), Some("gpu-asr"));
        assert_eq!(
            audio.match_path.as_deref(),
            Some("/v1/audio/transcriptions")
        );
        assert!(cfg.worker("hybrid-spec").is_err());
        assert!(cfg.worker_for_model("qwen2.5-72b").is_none());
        assert!(cfg.worker_for_model("hybrid-spec").is_none());
    }

    #[test]
    fn speculation_profile_names_parse() {
        for (name, profile) in [
            ("xdna-suffix", SpeculationProfile::XdnaSuffix),
            ("mtp", SpeculationProfile::Mtp),
            ("eagle3", SpeculationProfile::Eagle3),
            ("dflash2", SpeculationProfile::Dflash2),
            ("dspark", SpeculationProfile::Dspark),
            ("lilicorr", SpeculationProfile::Lilicorr),
            ("ngram-cache", SpeculationProfile::NgramCache),
        ] {
            let cfg = Config::from_toml_str(&format!(
                r#"
                [server]
                listen_tcp = "127.0.0.1:8080"

                [[worker]]
                id = "gpu-primary"
                kind = "llama_server_http"
                endpoint = "http://127.0.0.1:8081"

                [[worker]]
                id = "hybrid-spec"
                kind = "local_spec_ffi"
                engine = "mock"
                speculation_profile = "{name}"

                [[route]]
                name = "primary-coding"
                default = true
                target_worker = "gpu-primary"
                "#
            ))
            .unwrap();
            assert_eq!(
                cfg.worker("hybrid-spec").unwrap().speculation_profile(),
                profile
            );
        }
        let gpu_draft = Config::from_toml_str(
            r#"
            [server]
            listen_tcp = "127.0.0.1:8080"

            [[worker]]
            id = "gpu-primary"
            kind = "llama_server_http"
            endpoint = "http://127.0.0.1:8081"

            [[worker]]
            id = "hybrid-spec"
            kind = "local_spec_ffi"
            engine = "mock"
            speculation_profile = "mtp"
            target_device = "ROCm0"
            draft_device = "ROCm0"
            xclbin_owner = "ggml-xdna"

            [[route]]
            name = "primary-coding"
            default = true
            target_worker = "gpu-primary"
            "#,
        )
        .unwrap();
        assert!(!gpu_draft.worker("hybrid-spec").unwrap().needs_npu());

        let err = Config::from_toml_str(
            r#"
            [server]
            listen_tcp = "127.0.0.1:8080"

            [[worker]]
            id = "gpu-primary"
            kind = "llama_server_http"
            endpoint = "http://127.0.0.1:8081"

            [[worker]]
            id = "hybrid-spec"
            kind = "local_spec_ffi"
            engine = "mock"
            speculation_profile = "not-a-profile"

            [[route]]
            name = "primary-coding"
            default = true
            target_worker = "gpu-primary"
            "#,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("speculation_profile")
                || err.to_string().contains("unknown variant"),
            "{err}"
        );
    }

    #[test]
    fn private_kv_books_a_cache_per_slot() {
        let cfg = Config::from_toml_str(
            r#"
            [server]
            listen_tcp = "127.0.0.1:8080"

            [kv]
            unified = false
            cache_idle_slots = false

            [[worker]]
            id = "gpu-primary"
            kind = "llama_server_http"
            endpoint = "http://127.0.0.1:8081"
            slots_total = 4
            command = ["llama-server", "-c", "8192", "--parallel", "4"]

            [[route]]
            name = "primary-coding"
            default = true
            target_worker = "gpu-primary"
            "#,
        )
        .unwrap();
        let worker = cfg.worker("gpu-primary").unwrap();
        let kv = cfg.kv_accounting(worker);
        assert!(!kv.unified);
        assert_eq!(kv.pool_tokens, 8192);
        assert_eq!(kv.booked_tokens, 32768);
    }

    #[test]
    fn unified_kv_books_one_shared_pool() {
        let cfg = Config::from_toml_str(
            r#"
            [server]
            listen_tcp = "127.0.0.1:8080"

            [kv]
            unified = true

            [[worker]]
            id = "gpu-primary"
            kind = "llama_server_http"
            endpoint = "http://127.0.0.1:8081"
            slots_total = 4
            command = ["llama-server", "-c", "8192", "--parallel", "4", "--kv-unified"]

            [[route]]
            name = "primary-coding"
            default = true
            target_worker = "gpu-primary"
            "#,
        )
        .unwrap();
        let worker = cfg.worker("gpu-primary").unwrap();
        let kv = cfg.kv_accounting(worker);
        assert!(kv.unified);
        assert_eq!(kv.booked_tokens, 8192);
        assert_ne!(kv.booked_tokens, 8192 * 4);
    }

    #[test]
    fn unknown_group_fails_validate() {
        let err = Config::from_toml_str(
            r#"
            [server]
            listen_tcp = "127.0.0.1:8080"

            [[group]]
            id = "local-llm"
            exclusive = true

            [[worker]]
            id = "gpu-primary"
            kind = "llama_server_http"
            endpoint = "http://127.0.0.1:8081"
            group = "missing"

            [[route]]
            name = "primary-coding"
            default = true
            target_worker = "gpu-primary"
            "#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("unknown group"));
    }
}
