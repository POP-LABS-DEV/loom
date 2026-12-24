use crate::adaptive::AdaptiveK;
use crate::chat::{
    ChatRequest, completion_json, parse_chat_request, sse_content_chunk, sse_done, sse_role_chunk,
    sse_stop_chunk,
};
use crate::engine::{MockEngine, SpecEngine};
use crate::error::SpecError;
use crate::llama::LlamaEngine;
use crate::ngram::NgramCache;
use crate::suffix::SuffixAutomaton;
use loom_core::{SpecEngineKind, SpeculationProfile, WorkerConfig};
use std::sync::Mutex;

pub struct SpecWorker {
    config: WorkerConfig,
    engine: Mutex<Option<Box<dyn SpecEngine>>>,
    ngrams: Mutex<NgramCache>,
}

#[derive(Clone, Debug)]
pub struct GenerateEvent {
    pub text: String,
    pub token: i32,
}

impl SpecWorker {
    pub fn new(config: WorkerConfig) -> Self {
        Self {
            config,
            engine: Mutex::new(None),
            ngrams: Mutex::new(NgramCache::new()),
        }
    }

    pub fn id(&self) -> &str {
        &self.config.id
    }

    pub fn unload(&self) {
        if let Ok(mut slot) = self.engine.lock()
            && let Some(engine) = slot.as_mut()
        {
            engine.unload();
            *slot = None;
        }
        if let Ok(mut cache) = self.ngrams.lock() {
            *cache = NgramCache::new();
        }
    }

    pub fn loaded(&self) -> bool {
        self.engine.lock().ok().is_some_and(|slot| slot.is_some())
    }

    pub fn load(&self) -> Result<(), SpecError> {
        ensure_profile_available(&self.config)?;
        let mut slot = self
            .engine
            .lock()
            .map_err(|_| SpecError::msg("spec worker lock poisoned"))?;
        if slot.is_none() {
            *slot = Some(open_engine(&self.config)?);
        }
        Ok(())
    }

    pub fn generate(
        &self,
        body: &[u8],
        mut on_token: impl FnMut(&GenerateEvent),
    ) -> Result<GenerateResult, SpecError> {
        let request = parse_chat_request(body)?;
        ensure_profile_available(&self.config)?;
        let mut slot = self
            .engine
            .lock()
            .map_err(|_| SpecError::msg("spec worker lock poisoned"))?;
        if slot.is_none() {
            *slot = Some(open_engine(&self.config)?);
        }
        let engine = slot.as_mut().expect("engine");
        let mut ngrams = self
            .ngrams
            .lock()
            .map_err(|_| SpecError::msg("ngram cache lock poisoned"))?;
        generate_with(
            engine.as_mut(),
            &self.config,
            &request,
            GenerateMode::Speculative,
            &mut ngrams,
            &mut on_token,
        )
    }

    pub fn generate_greedy(
        &self,
        body: &[u8],
        mut on_token: impl FnMut(&GenerateEvent),
    ) -> Result<GenerateResult, SpecError> {
        let request = parse_chat_request(body)?;
        ensure_profile_available(&self.config)?;
        let mut slot = self
            .engine
            .lock()
            .map_err(|_| SpecError::msg("spec worker lock poisoned"))?;
        if slot.is_none() {
            *slot = Some(open_engine(&self.config)?);
        }
        let engine = slot.as_mut().expect("engine");
        let mut ngrams = self
            .ngrams
            .lock()
            .map_err(|_| SpecError::msg("ngram cache lock poisoned"))?;
        generate_with(
            engine.as_mut(),
            &self.config,
            &request,
            GenerateMode::Greedy,
            &mut ngrams,
            &mut on_token,
        )
    }

    pub fn complete_json(&self, body: &[u8]) -> Result<Vec<u8>, SpecError> {
        let mut tokens = Vec::new();
        let result = self.generate(body, |event| {
            if !event.text.is_empty() {
                tokens.push(event.token);
            }
        })?;
        let mut slot = self
            .engine
            .lock()
            .map_err(|_| SpecError::msg("spec worker lock poisoned"))?;
        let engine = slot.as_mut().ok_or(SpecError::NotLoaded)?;
        let text = engine.detokenize(&tokens)?;
        Ok(completion_json(&result.model, &text, result.finish))
    }

    pub fn stream_sse(&self, body: &[u8], mut emit: impl FnMut(Vec<u8>)) -> Result<(), SpecError> {
        let request = parse_chat_request(body)?;
        emit(sse_role_chunk(&request.model));
        let result = self.generate(body, |event| {
            if !event.text.is_empty() {
                emit(sse_content_chunk(&request.model, &event.text));
            }
        })?;
        emit(sse_stop_chunk(&request.model, result.finish));
        emit(sse_done());
        Ok(())
    }
}

pub struct GenerateResult {
    pub model: String,
    pub finish: &'static str,
}

fn ensure_profile_available(config: &WorkerConfig) -> Result<(), SpecError> {
    let profile = config.speculation_profile();
    if profile.is_available() {
        Ok(())
    } else {
        Err(SpecError::msg(format!(
            "speculation profile {} is not available",
            profile.as_str()
        )))
    }
}

fn open_engine(config: &WorkerConfig) -> Result<Box<dyn SpecEngine>, SpecError> {
    ensure_profile_available(config)?;
    match config.spec_engine() {
        SpecEngineKind::Mock => Ok(Box::new(MockEngine::new())),
        SpecEngineKind::Llama => Ok(Box::new(LlamaEngine::open(config)?)),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GenerateMode {
    Speculative,
    Greedy,
}

fn generate_with(
    engine: &mut dyn SpecEngine,
    config: &WorkerConfig,
    request: &ChatRequest,
    mode: GenerateMode,
    ngrams: &mut NgramCache,
    on_token: &mut impl FnMut(&GenerateEvent),
) -> Result<GenerateResult, SpecError> {
    engine.reset()?;
    let prompt = engine.apply_chat(&request.messages)?;
    let prompt_tokens = engine.tokenize(&prompt)?;
    let trace = std::env::var_os("LOOM_SPEC_TRACE").is_some();
    let profile = config.speculation_profile();
    let ngram_only = profile == SpeculationProfile::NgramCache;
    let prefill_started = std::time::Instant::now();
    if mode == GenerateMode::Greedy || ngram_only {
        engine.prefill_target(&prompt_tokens)?;
    } else {
        engine.prefill(&prompt_tokens)?;
    }
    let prefill_ms = prefill_started.elapsed().as_secs_f64() * 1000.0;

    let mut history = prompt_tokens;
    ngrams.observe(&history);
    let mut sam = SuffixAutomaton::from_tokens(&history);
    let mut adaptive = AdaptiveK::new(config.spec_k_min(), config.spec_k_max());
    let mut produced = 0u32;
    let mut finish = "stop";
    let mut lookup_steps = 0u32;
    let mut draft_steps = 0u32;
    let mut drafted = 0u32;
    let mut accepted = 0u32;
    let mut draft_ms = 0.0;
    let mut verify_ms = 0.0;
    let mut sync_ms = 0.0;
    let decode_started = std::time::Instant::now();

    while produced < request.max_tokens {
        let mut emitted = Vec::new();
        if mode == GenerateMode::Greedy || adaptive.bypass_draft() {
            let token = engine.greedy()?;
            emitted.push(token);
        } else {
            let k = adaptive.k();
            let mut draft = if ngram_only {
                ngrams.propose(&history, k as usize)
            } else if config.prompt_lookup() {
                sam.propose(k as usize)
            } else {
                Vec::new()
            };
            if !draft.is_empty() {
                lookup_steps += 1;
            }
            if draft.is_empty() && !ngram_only {
                let started = std::time::Instant::now();
                let sync_started = std::time::Instant::now();
                engine.sync_draft(&history)?;
                sync_ms += sync_started.elapsed().as_secs_f64() * 1000.0;
                draft = engine.draft(k)?;
                draft_ms += started.elapsed().as_secs_f64() * 1000.0;
                draft_steps += 1;
            }
            if draft.is_empty() {
                emitted.push(engine.greedy()?);
            } else {
                drafted += draft.len() as u32;
                let started = std::time::Instant::now();
                let verified = engine.verify(&draft)?;
                verify_ms += started.elapsed().as_secs_f64() * 1000.0;
                accepted += verified.n_accepted_draft;
                adaptive.observe(verified.n_accepted_draft, draft.len() as u32);
                if trace {
                    eprintln!(
                        "loom-spec draft hist={} k={} n={} accepted={} draft={:?} verified={:?}",
                        history.len(),
                        k,
                        draft.len(),
                        verified.n_accepted_draft,
                        draft,
                        verified.tokens
                    );
                }
                emitted = verified.tokens;
            }
        }

        if emitted.is_empty() {
            break;
        }
        engine.commit(&emitted)?;
        let mut stop = false;
        for token in emitted {
            let eog = engine.is_eog(token);
            let piece = engine.detokenize(&[token])?;
            history.push(token);
            sam.extend(token);
            ngrams.observe(&history);
            produced += 1;
            on_token(&GenerateEvent { text: piece, token });
            if eog {
                stop = true;
                break;
            }
            if produced >= request.max_tokens {
                finish = "length";
                stop = true;
                break;
            }
        }
        if stop {
            break;
        }
        if mode == GenerateMode::Speculative && !ngram_only {
            let sync_started = std::time::Instant::now();
            engine.sync_draft(&history)?;
            sync_ms += sync_started.elapsed().as_secs_f64() * 1000.0;
        }
    }

    if trace {
        eprintln!(
            "loom-spec trace mode={} prefill_ms={:.1} decode_ms={:.1} lookup_steps={} draft_steps={} drafted={} accepted={} draft_ms={:.1} verify_ms={:.1} sync_ms={:.1}",
            if mode == GenerateMode::Greedy {
                "greedy"
            } else {
                "spec"
            },
            prefill_ms,
            decode_started.elapsed().as_secs_f64() * 1000.0,
            lookup_steps,
            draft_steps,
            drafted,
            accepted,
            draft_ms,
            verify_ms,
            sync_ms
        );
    }

    Ok(GenerateResult {
        model: request.model.clone(),
        finish,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use loom_core::WorkerKind;

    fn mock_config() -> WorkerConfig {
        WorkerConfig {
            id: "hybrid-spec".into(),
            kind: WorkerKind::LocalSpecFfi,
            endpoint: None,
            slots_total: None,
            primary_slots: None,
            ephemeral_slots: None,
            models: None,
            aliases: None,
            device_class: None,
            xclbin_owner: None,
            slot_save_path: None,
            unload_path: None,
            target_model: None,
            draft_model: None,
            target_device: None,
            draft_device: None,
            k_min: Some(1),
            k_max: Some(4),
            enable_prompt_lookup: Some(true),
            npu_priority: None,
            engine: Some(SpecEngineKind::Mock),
            llama_lib_dir: None,
            ggml_backend_dir: None,
            xdna_backend: None,
            n_ctx: None,
            n_gpu_layers: None,
            speculation_profile: None,
            command: Vec::new(),
            health_path: None,
            ttl_s: None,
            group: None,
            resident: false,
            loadable: true,
            env: Default::default(),
        }
    }

    fn mock_worker() -> SpecWorker {
        SpecWorker::new(mock_config())
    }

    #[test]
    fn mock_worker_emits_deterministic_tokens() {
        let worker = mock_worker();
        let json = worker
            .complete_json(
                br#"{"model":"mock","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        let text = String::from_utf8(json).unwrap();
        assert!(
            text.contains("loom") && text.contains("spec") && text.contains("mock"),
            "{text}"
        );
        worker.unload();
        assert!(!worker.loaded());
    }

    #[test]
    fn mock_greedy_matches_speculative() {
        let worker = mock_worker();
        let body =
            br#"{"model":"mock","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#;
        let mut greedy = Vec::new();
        worker
            .generate_greedy(body, |event| greedy.push(event.token))
            .unwrap();
        let mut spec = Vec::new();
        worker
            .generate(body, |event| spec.push(event.token))
            .unwrap();
        assert_eq!(greedy, spec);
    }

    #[test]
    fn ngram_cache_mock_generates_without_draft_model() {
        let mut config = mock_config();
        config.speculation_profile = Some(SpeculationProfile::NgramCache);
        config.draft_model = None;
        config.draft_device = None;
        let worker = SpecWorker::new(config);
        let json = worker
            .complete_json(
                br#"{"model":"mock","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap();
        let text = String::from_utf8(json).unwrap();
        assert!(text.contains("loom"), "{text}");
    }

    #[test]
    fn mock_mtp_eagle3_dflash2_dspark_and_lilicorr_generate() {
        for profile in [
            SpeculationProfile::Mtp,
            SpeculationProfile::Eagle3,
            SpeculationProfile::Dflash2,
            SpeculationProfile::Dspark,
            SpeculationProfile::Lilicorr,
        ] {
            let mut config = mock_config();
            config.speculation_profile = Some(profile);
            let worker = SpecWorker::new(config);
            let json = worker
                .complete_json(
                    br#"{"model":"mock","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
                )
                .unwrap();
            let text = String::from_utf8(json).unwrap();
            assert!(text.contains("loom"), "{profile:?} {text}");
        }
    }

    #[test]
    fn missing_llama_draft_fails_closed() {
        let mut config = mock_config();
        config.engine = Some(SpecEngineKind::Llama);
        config.speculation_profile = Some(SpeculationProfile::Mtp);
        config.target_model = Some("/tmp/loom-missing-target.gguf".into());
        config.draft_model = Some("/tmp/loom-missing-mtp-draft.gguf".into());
        config.llama_lib_dir = Some("/tmp/loom-missing-llama".into());
        let worker = SpecWorker::new(config);
        let err = worker
            .complete_json(
                br#"{"model":"mock","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
            )
            .unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("missing")
                || message.contains("failed")
                || message.contains("draft")
                || message.contains("llama"),
            "{message}"
        );
        assert!(!message.contains("not available"), "{message}");
        assert!(!worker.loaded());
    }
}
