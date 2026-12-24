use crate::chat::ChatMessage;
use crate::engine::SpecEngine;
use crate::error::SpecError;
use crate::verify::VerifyOutcome;
use loom_core::{SpeculationProfile, WorkerConfig};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::ptr;

#[repr(C)]
struct LoomLlamaConfig {
    llama_lib_dir: *const c_char,
    ggml_backend_dir: *const c_char,
    xdna_backend: *const c_char,
    target_model: *const c_char,
    draft_model: *const c_char,
    target_device: *const c_char,
    draft_device: *const c_char,
    n_ctx: u32,
    n_gpu_layers: i32,
}

#[repr(C)]
struct LoomLlama {
    _private: [u8; 0],
}

#[repr(C)]
struct LoomSpeculativeConfig {
    llama_lib_dir: *const c_char,
    ggml_backend_dir: *const c_char,
    target_model: *const c_char,
    draft_model: *const c_char,
    target_device: *const c_char,
    draft_device: *const c_char,
    profile: *const c_char,
    n_ctx: u32,
    n_gpu_layers: i32,
    n_draft_max: i32,
}

#[repr(C)]
struct LoomSpeculative {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn loom_llama_open(
        cfg: *const LoomLlamaConfig,
        err: *mut c_char,
        err_len: usize,
    ) -> *mut LoomLlama;
    fn loom_llama_close(ctx: *mut LoomLlama);
    fn loom_llama_tokenize(
        ctx: *mut LoomLlama,
        text: *const c_char,
        tokens: *mut i32,
        max_tokens: i32,
        add_special: i32,
    ) -> i32;
    fn loom_llama_detokenize(
        ctx: *mut LoomLlama,
        tokens: *const i32,
        n_tokens: i32,
        text: *mut c_char,
        text_len: i32,
    ) -> i32;
    fn loom_llama_apply_chat(
        ctx: *mut LoomLlama,
        roles: *const *const c_char,
        contents: *const *const c_char,
        n_msg: i32,
        buf: *mut c_char,
        buf_len: i32,
    ) -> i32;
    fn loom_llama_reset(ctx: *mut LoomLlama) -> i32;
    fn loom_llama_prefill(
        ctx: *mut LoomLlama,
        tokens: *const i32,
        n_tokens: i32,
        with_draft: i32,
    ) -> i32;
    fn loom_llama_sync_draft(ctx: *mut LoomLlama, tokens: *const i32, n_tokens: i32) -> i32;
    fn loom_llama_draft(ctx: *mut LoomLlama, k: i32, out: *mut i32, max_out: i32) -> i32;
    fn loom_llama_verify(
        ctx: *mut LoomLlama,
        draft: *const i32,
        n_draft: i32,
        accepted: *mut i32,
        max_accepted: i32,
        n_accepted_draft: *mut i32,
    ) -> i32;
    fn loom_llama_greedy(ctx: *mut LoomLlama, token: *mut i32) -> i32;
    fn loom_llama_is_eog(ctx: *mut LoomLlama, token: i32) -> i32;
    fn loom_llama_commit(ctx: *mut LoomLlama, tokens: *const i32, n_tokens: i32) -> i32;

    fn loom_speculative_open(
        cfg: *const LoomSpeculativeConfig,
        err: *mut c_char,
        err_len: usize,
    ) -> *mut LoomSpeculative;
    fn loom_speculative_close(ctx: *mut LoomSpeculative);
    fn loom_speculative_tokenize(
        ctx: *mut LoomSpeculative,
        text: *const c_char,
        tokens: *mut i32,
        max_tokens: i32,
        add_special: i32,
    ) -> i32;
    fn loom_speculative_detokenize(
        ctx: *mut LoomSpeculative,
        tokens: *const i32,
        n_tokens: i32,
        text: *mut c_char,
        text_len: i32,
    ) -> i32;
    fn loom_speculative_apply_chat(
        ctx: *mut LoomSpeculative,
        roles: *const *const c_char,
        contents: *const *const c_char,
        n_msg: i32,
        buf: *mut c_char,
        buf_len: i32,
    ) -> i32;
    fn loom_speculative_reset(ctx: *mut LoomSpeculative) -> i32;
    fn loom_speculative_prefill(
        ctx: *mut LoomSpeculative,
        tokens: *const i32,
        n_tokens: i32,
        with_draft: i32,
    ) -> i32;
    fn loom_speculative_sync_draft(
        ctx: *mut LoomSpeculative,
        tokens: *const i32,
        n_tokens: i32,
    ) -> i32;
    fn loom_speculative_draft(
        ctx: *mut LoomSpeculative,
        k: i32,
        out: *mut i32,
        max_out: i32,
    ) -> i32;
    fn loom_speculative_verify(
        ctx: *mut LoomSpeculative,
        draft: *const i32,
        n_draft: i32,
        accepted: *mut i32,
        max_accepted: i32,
        n_accepted_draft: *mut i32,
    ) -> i32;
    fn loom_speculative_greedy(ctx: *mut LoomSpeculative, token: *mut i32) -> i32;
    fn loom_speculative_is_eog(ctx: *mut LoomSpeculative, token: i32) -> i32;
    fn loom_speculative_commit(ctx: *mut LoomSpeculative, tokens: *const i32, n_tokens: i32)
    -> i32;
}

enum LlamaBackend {
    Suffix(*mut LoomLlama),
    Draft(*mut LoomSpeculative),
}

pub struct LlamaEngine {
    backend: LlamaBackend,
}

unsafe impl Send for LlamaEngine {}

impl LlamaEngine {
    pub fn open(worker: &WorkerConfig) -> Result<Self, SpecError> {
        let llama_lib_dir = c_opt(worker.llama_lib_dir.as_deref())?;
        let ggml_backend_dir = c_opt(
            worker
                .ggml_backend_dir
                .as_deref()
                .or(worker.llama_lib_dir.as_deref()),
        )?;
        let xdna_backend = c_opt(worker.xdna_backend.as_deref())?;
        let target_model = c_req(worker.target_model.as_deref(), "target_model")?;
        let profile = worker.speculation_profile();
        let draft_model = if profile == SpeculationProfile::NgramCache {
            None
        } else {
            Some(c_req(worker.draft_model.as_deref(), "draft_model")?)
        };
        let target_device = CString::new(worker.device_header()).map_err(cstr_err)?;
        let draft_default = if uses_llama_draft(profile) {
            worker.device_header()
        } else {
            "XDNA0"
        };
        let draft_device = CString::new(
            worker
                .draft_device
                .map(|device| device.as_header())
                .unwrap_or(draft_default),
        )
        .map_err(cstr_err)?;

        if uses_llama_draft(profile) {
            let profile_name = CString::new(profile.as_str()).map_err(cstr_err)?;
            let cfg = LoomSpeculativeConfig {
                llama_lib_dir: opt_ptr(&llama_lib_dir),
                ggml_backend_dir: opt_ptr(&ggml_backend_dir),
                target_model: target_model.as_ptr(),
                draft_model: draft_model
                    .as_ref()
                    .map(|value| value.as_ptr())
                    .unwrap_or(ptr::null()),
                target_device: target_device.as_ptr(),
                draft_device: draft_device.as_ptr(),
                profile: profile_name.as_ptr(),
                n_ctx: worker.n_ctx.unwrap_or(4096),
                n_gpu_layers: worker.n_gpu_layers.unwrap_or(-1),
                n_draft_max: worker.spec_k_max() as i32,
            };
            let mut err = vec![0 as c_char; 512];
            let raw = unsafe { loom_speculative_open(&cfg, err.as_mut_ptr(), err.len()) };
            if raw.is_null() {
                return Err(open_error(
                    &err,
                    "failed to open llama.cpp speculative engine",
                ));
            }
            return Ok(Self {
                backend: LlamaBackend::Draft(raw),
            });
        }

        let cfg = LoomLlamaConfig {
            llama_lib_dir: opt_ptr(&llama_lib_dir),
            ggml_backend_dir: opt_ptr(&ggml_backend_dir),
            xdna_backend: opt_ptr(&xdna_backend),
            target_model: target_model.as_ptr(),
            draft_model: draft_model
                .as_ref()
                .map(|value| value.as_ptr())
                .unwrap_or(ptr::null()),
            target_device: target_device.as_ptr(),
            draft_device: draft_device.as_ptr(),
            n_ctx: worker.n_ctx.unwrap_or(4096),
            n_gpu_layers: worker.n_gpu_layers.unwrap_or(-1),
        };
        let mut err = vec![0 as c_char; 512];
        let raw = unsafe { loom_llama_open(&cfg, err.as_mut_ptr(), err.len()) };
        if raw.is_null() {
            return Err(open_error(&err, "failed to open llama speculative engine"));
        }
        Ok(Self {
            backend: LlamaBackend::Suffix(raw),
        })
    }

    fn close(&mut self) {
        match self.backend {
            LlamaBackend::Suffix(raw) if !raw.is_null() => {
                unsafe { loom_llama_close(raw) };
                self.backend = LlamaBackend::Suffix(ptr::null_mut());
            }
            LlamaBackend::Draft(raw) if !raw.is_null() => {
                unsafe { loom_speculative_close(raw) };
                self.backend = LlamaBackend::Draft(ptr::null_mut());
            }
            _ => {}
        }
    }
}

impl Drop for LlamaEngine {
    fn drop(&mut self) {
        self.close();
    }
}

impl SpecEngine for LlamaEngine {
    fn apply_chat(&mut self, messages: &[ChatMessage]) -> Result<String, SpecError> {
        let roles: Result<Vec<CString>, _> = messages
            .iter()
            .map(|msg| CString::new(msg.role.as_str()).map_err(cstr_err))
            .collect();
        let contents: Result<Vec<CString>, _> = messages
            .iter()
            .map(|msg| CString::new(msg.content.as_str()).map_err(cstr_err))
            .collect();
        let roles = roles?;
        let contents = contents?;
        let role_ptrs: Vec<*const c_char> = roles.iter().map(|s| s.as_ptr()).collect();
        let content_ptrs: Vec<*const c_char> = contents.iter().map(|s| s.as_ptr()).collect();
        let mut buf = vec![0 as c_char; 64 * 1024];
        let n = match self.backend {
            LlamaBackend::Suffix(raw) => unsafe {
                loom_llama_apply_chat(
                    raw,
                    role_ptrs.as_ptr(),
                    content_ptrs.as_ptr(),
                    messages.len() as i32,
                    buf.as_mut_ptr(),
                    buf.len() as i32,
                )
            },
            LlamaBackend::Draft(raw) => unsafe {
                loom_speculative_apply_chat(
                    raw,
                    role_ptrs.as_ptr(),
                    content_ptrs.as_ptr(),
                    messages.len() as i32,
                    buf.as_mut_ptr(),
                    buf.len() as i32,
                )
            },
        };
        if n < 0 {
            return Err(SpecError::msg("chat template failed"));
        }
        let text = unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Ok(text)
    }

    fn tokenize(&mut self, text: &str) -> Result<Vec<i32>, SpecError> {
        let text = CString::new(text).map_err(cstr_err)?;
        let mut tokens = vec![0i32; 8192];
        let n = self.tokenize_into(&text, &mut tokens, 1)?;
        if n < 0 {
            let needed = (-n) as usize;
            tokens.resize(needed.max(1), 0);
            let n = self.tokenize_into(&text, &mut tokens, 1)?;
            if n < 0 {
                return Err(SpecError::msg("tokenize failed"));
            }
            tokens.truncate(n as usize);
            return Ok(tokens);
        }
        tokens.truncate(n as usize);
        Ok(tokens)
    }

    fn detokenize(&mut self, tokens: &[i32]) -> Result<String, SpecError> {
        let mut buf = vec![0 as c_char; (tokens.len() * 16).max(64)];
        let n = self.detokenize_into(tokens, &mut buf)?;
        if n < 0 {
            buf.resize(((-n) as usize).saturating_add(1), 0);
            let n = self.detokenize_into(tokens, &mut buf)?;
            if n < 0 {
                return Err(SpecError::msg("detokenize failed"));
            }
        }
        Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned())
    }

    fn reset(&mut self) -> Result<(), SpecError> {
        let code = match self.backend {
            LlamaBackend::Suffix(raw) => unsafe { loom_llama_reset(raw) },
            LlamaBackend::Draft(raw) => unsafe { loom_speculative_reset(raw) },
        };
        check(code, "reset")
    }

    fn prefill(&mut self, tokens: &[i32]) -> Result<(), SpecError> {
        self.prefill_inner(tokens, 1)
    }

    fn prefill_target(&mut self, tokens: &[i32]) -> Result<(), SpecError> {
        self.prefill_inner(tokens, 0)
    }

    fn sync_draft(&mut self, tokens: &[i32]) -> Result<(), SpecError> {
        let code = match self.backend {
            LlamaBackend::Suffix(raw) => unsafe {
                loom_llama_sync_draft(raw, tokens.as_ptr(), tokens.len() as i32)
            },
            LlamaBackend::Draft(raw) => unsafe {
                loom_speculative_sync_draft(raw, tokens.as_ptr(), tokens.len() as i32)
            },
        };
        check(code, "sync_draft")
    }

    fn draft(&mut self, k: u32) -> Result<Vec<i32>, SpecError> {
        let mut out = vec![0i32; k as usize];
        let n = match self.backend {
            LlamaBackend::Suffix(raw) => unsafe {
                loom_llama_draft(raw, k as i32, out.as_mut_ptr(), out.len() as i32)
            },
            LlamaBackend::Draft(raw) => unsafe {
                loom_speculative_draft(raw, k as i32, out.as_mut_ptr(), out.len() as i32)
            },
        };
        if n < 0 {
            return Err(SpecError::msg("draft failed"));
        }
        out.truncate(n as usize);
        Ok(out)
    }

    fn verify(&mut self, draft: &[i32]) -> Result<VerifyOutcome, SpecError> {
        let mut accepted = vec![0i32; draft.len() + 1];
        let mut n_accepted_draft = 0i32;
        let n = match self.backend {
            LlamaBackend::Suffix(raw) => unsafe {
                loom_llama_verify(
                    raw,
                    draft.as_ptr(),
                    draft.len() as i32,
                    accepted.as_mut_ptr(),
                    accepted.len() as i32,
                    &mut n_accepted_draft,
                )
            },
            LlamaBackend::Draft(raw) => unsafe {
                loom_speculative_verify(
                    raw,
                    draft.as_ptr(),
                    draft.len() as i32,
                    accepted.as_mut_ptr(),
                    accepted.len() as i32,
                    &mut n_accepted_draft,
                )
            },
        };
        if n < 0 {
            return Err(SpecError::msg("verify failed"));
        }
        accepted.truncate(n as usize);
        Ok(VerifyOutcome {
            tokens: accepted,
            n_accepted_draft: n_accepted_draft.max(0) as u32,
        })
    }

    fn greedy(&mut self) -> Result<i32, SpecError> {
        let mut token = 0i32;
        let code = match self.backend {
            LlamaBackend::Suffix(raw) => unsafe { loom_llama_greedy(raw, &mut token) },
            LlamaBackend::Draft(raw) => unsafe { loom_speculative_greedy(raw, &mut token) },
        };
        check(code, "greedy")?;
        Ok(token)
    }

    fn commit(&mut self, tokens: &[i32]) -> Result<(), SpecError> {
        let code = match self.backend {
            LlamaBackend::Suffix(raw) => unsafe {
                loom_llama_commit(raw, tokens.as_ptr(), tokens.len() as i32)
            },
            LlamaBackend::Draft(raw) => unsafe {
                loom_speculative_commit(raw, tokens.as_ptr(), tokens.len() as i32)
            },
        };
        check(code, "commit")
    }

    fn is_eog(&self, token: i32) -> bool {
        match self.backend {
            LlamaBackend::Suffix(raw) => unsafe { loom_llama_is_eog(raw, token) != 0 },
            LlamaBackend::Draft(raw) => unsafe { loom_speculative_is_eog(raw, token) != 0 },
        }
    }

    fn unload(&mut self) {
        self.close();
    }
}

impl LlamaEngine {
    fn tokenize_into(
        &mut self,
        text: &CString,
        tokens: &mut [i32],
        add_special: i32,
    ) -> Result<i32, SpecError> {
        Ok(match self.backend {
            LlamaBackend::Suffix(raw) => unsafe {
                loom_llama_tokenize(
                    raw,
                    text.as_ptr(),
                    tokens.as_mut_ptr(),
                    tokens.len() as i32,
                    add_special,
                )
            },
            LlamaBackend::Draft(raw) => unsafe {
                loom_speculative_tokenize(
                    raw,
                    text.as_ptr(),
                    tokens.as_mut_ptr(),
                    tokens.len() as i32,
                    add_special,
                )
            },
        })
    }

    fn detokenize_into(&mut self, tokens: &[i32], buf: &mut [c_char]) -> Result<i32, SpecError> {
        Ok(match self.backend {
            LlamaBackend::Suffix(raw) => unsafe {
                loom_llama_detokenize(
                    raw,
                    tokens.as_ptr(),
                    tokens.len() as i32,
                    buf.as_mut_ptr(),
                    buf.len() as i32,
                )
            },
            LlamaBackend::Draft(raw) => unsafe {
                loom_speculative_detokenize(
                    raw,
                    tokens.as_ptr(),
                    tokens.len() as i32,
                    buf.as_mut_ptr(),
                    buf.len() as i32,
                )
            },
        })
    }

    fn prefill_inner(&mut self, tokens: &[i32], with_draft: i32) -> Result<(), SpecError> {
        let code = match self.backend {
            LlamaBackend::Suffix(raw) => unsafe {
                loom_llama_prefill(raw, tokens.as_ptr(), tokens.len() as i32, with_draft)
            },
            LlamaBackend::Draft(raw) => unsafe {
                loom_speculative_prefill(raw, tokens.as_ptr(), tokens.len() as i32, with_draft)
            },
        };
        check(code, "prefill")
    }
}

fn uses_llama_draft(profile: SpeculationProfile) -> bool {
    matches!(
        profile,
        SpeculationProfile::Mtp
            | SpeculationProfile::Eagle3
            | SpeculationProfile::Dflash2
            | SpeculationProfile::Dspark
            | SpeculationProfile::Lilicorr
    )
}

fn open_error(err: &[c_char], fallback: &str) -> SpecError {
    let message = unsafe { CStr::from_ptr(err.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    SpecError::msg(if message.is_empty() {
        fallback.to_string()
    } else {
        message
    })
}

fn check(code: c_int, what: &str) -> Result<(), SpecError> {
    if code == 0 {
        Ok(())
    } else {
        Err(SpecError::msg(format!("{what} failed ({code})")))
    }
}

fn c_opt(value: Option<&str>) -> Result<Option<CString>, SpecError> {
    value
        .filter(|text| !text.is_empty())
        .map(|text| CString::new(text).map_err(cstr_err))
        .transpose()
}

fn c_req(value: Option<&str>, name: &str) -> Result<CString, SpecError> {
    let value = value.filter(|text| !text.is_empty()).ok_or_else(|| {
        SpecError::msg(format!(
            "{name} is required for the llama speculative engine"
        ))
    })?;
    CString::new(value).map_err(cstr_err)
}

fn opt_ptr(value: &Option<CString>) -> *const c_char {
    value
        .as_ref()
        .map(|text| text.as_ptr())
        .unwrap_or(ptr::null())
}

fn cstr_err(err: std::ffi::NulError) -> SpecError {
    SpecError::msg(err.to_string())
}
