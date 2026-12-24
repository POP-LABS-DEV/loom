#include "loom_speculative.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <exception>
#include <string>
#include <vector>

#ifdef LOOM_HAVE_LLAMA
#include "chat.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"
#endif

struct loom_speculative {
#ifdef LOOM_HAVE_LLAMA
    common_params params;
    common_init_result_ptr llama_init;
    common_speculative_init_result_ptr spec_init;
    common_chat_templates_ptr chat_tmpls;
    common_speculative * spec = nullptr;
    common_sampler * smpl = nullptr;
    llama_model * model_tgt = nullptr;
    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;
    llama_tokens prompt_tgt;
    llama_token id_last = 0;
    int32_t n_past = 0;
    bool use_ckpt_tgt = false;
    bool use_ckpt_dft = false;
    bool ready = false;
#else
    int unused = 0;
#endif
};

static void set_err(char * err, size_t err_len, const char * msg) {
    if (!err || err_len == 0) {
        return;
    }
    snprintf(err, err_len, "%s", msg ? msg : "speculative error");
}

#ifndef LOOM_HAVE_LLAMA

loom_speculative * loom_speculative_open(const loom_speculative_config * cfg, char * err, size_t err_len) {
    (void) cfg;
    set_err(err, err_len, "llama.cpp headers were not available when loom-spec was built");
    return NULL;
}

void loom_speculative_close(loom_speculative * ctx) {
    free(ctx);
}

int32_t loom_speculative_tokenize(loom_speculative * ctx, const char * text, int32_t * tokens, int32_t max_tokens, int32_t add_special) {
    (void) ctx; (void) text; (void) tokens; (void) max_tokens; (void) add_special;
    return -1;
}

int32_t loom_speculative_detokenize(loom_speculative * ctx, const int32_t * tokens, int32_t n_tokens, char * text, int32_t text_len) {
    (void) ctx; (void) tokens; (void) n_tokens; (void) text; (void) text_len;
    return -1;
}

int32_t loom_speculative_apply_chat(loom_speculative * ctx, const char ** roles, const char ** contents, int32_t n_msg, char * buf, int32_t buf_len) {
    (void) ctx; (void) roles; (void) contents; (void) n_msg; (void) buf; (void) buf_len;
    return -1;
}

int32_t loom_speculative_reset(loom_speculative * ctx) { (void) ctx; return -1; }
int32_t loom_speculative_prefill(loom_speculative * ctx, const int32_t * tokens, int32_t n_tokens, int32_t with_draft) {
    (void) ctx; (void) tokens; (void) n_tokens; (void) with_draft;
    return -1;
}
int32_t loom_speculative_sync_draft(loom_speculative * ctx, const int32_t * tokens, int32_t n_tokens) {
    (void) ctx; (void) tokens; (void) n_tokens;
    return -1;
}
int32_t loom_speculative_draft(loom_speculative * ctx, int32_t k, int32_t * out, int32_t max_out) {
    (void) ctx; (void) k; (void) out; (void) max_out;
    return -1;
}
int32_t loom_speculative_verify(
    loom_speculative * ctx,
    const int32_t * draft,
    int32_t n_draft,
    int32_t * accepted,
    int32_t max_accepted,
    int32_t * n_accepted_draft)
{
    (void) ctx; (void) draft; (void) n_draft; (void) accepted; (void) max_accepted; (void) n_accepted_draft;
    return -1;
}
int32_t loom_speculative_greedy(loom_speculative * ctx, int32_t * token) { (void) ctx; (void) token; return -1; }
int32_t loom_speculative_is_eog(loom_speculative * ctx, int32_t token) { (void) ctx; (void) token; return 1; }
int32_t loom_speculative_commit(loom_speculative * ctx, const int32_t * tokens, int32_t n_tokens) {
    (void) ctx; (void) tokens; (void) n_tokens;
    return -1;
}

#else

static int g_backend_ready = 0;

static int load_lib(const char * dir, const char * name) {
    char path[1024];
    void * handle;
    if (dir && dir[0]) {
        snprintf(path, sizeof(path), "%s/%s", dir, name);
        handle = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    } else {
        handle = dlopen(name, RTLD_NOW | RTLD_GLOBAL);
    }
    return handle ? 0 : -1;
}

static int load_backends(const loom_speculative_config * cfg, char * err, size_t err_len) {
    const char * dir = cfg->llama_lib_dir;
    if (load_lib(dir, "libggml-base.so") != 0
        || load_lib(dir, "libggml-cpu.so") != 0
        || load_lib(dir, "libggml.so") != 0
        || load_lib(dir, "libllama.so") != 0
        || load_lib(dir, "libllama-common.so") != 0) {
        set_err(err, err_len, "failed to load llama.cpp libraries");
        return -1;
    }
    load_lib(dir, "libggml-hip.so");
    llama_backend_init();
    if (cfg->ggml_backend_dir && cfg->ggml_backend_dir[0]) {
        ggml_backend_load_all_from_path(cfg->ggml_backend_dir);
    } else {
        ggml_backend_load_all();
    }
    g_backend_ready = 1;
    return 0;
}

static bool fill_device(const char * name, std::vector<ggml_backend_dev_t> & devices, char * err, size_t err_len) {
    devices.clear();
    if (!name || !name[0] || strcmp(name, "CPU") == 0) {
        return true;
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(name);
    if (!dev) {
        if (err && err_len) {
            snprintf(err, err_len, "ggml device %s is not available", name);
        }
        return false;
    }
    devices.push_back(dev);
    devices.push_back(nullptr);
    return true;
}

static const char * spec_type_name(const char * profile) {
    if (!profile) {
        return nullptr;
    }
    if (strcmp(profile, "mtp") == 0) {
        return "draft-mtp";
    }
    if (strcmp(profile, "eagle3") == 0) {
        return "draft-eagle3";
    }
    if (strcmp(profile, "dflash2") == 0) {
        return "draft-dflash2";
    }
    if (strcmp(profile, "dspark") == 0) {
        return "draft-dspark";
    }
    if (strcmp(profile, "lilicorr") == 0) {
        return "draft-lilicorr";
    }
    return nullptr;
}

static bool file_exists(const char * path) {
    if (!path || !path[0]) {
        return false;
    }
    FILE * f = fopen(path, "rb");
    if (!f) {
        return false;
    }
    fclose(f);
    return true;
}

static bool draft_tokens_match_target(const llama_model * model_tgt, const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);
    const int32_t n_tgt = llama_vocab_n_tokens(vocab_tgt);
    const int32_t n_dft = llama_vocab_n_tokens(vocab_dft);
    if (n_tgt <= 0 || n_dft <= 0) {
        return false;
    }
    /* EAGLE-3 conversion can stamp tokenizer.ggml.model=llama even when the
       token ids and strings were copied from the Gemma target. Compare the
       overlapping token text instead of llama.cpp's vocab-type check. */
    const int32_t n = std::min(n_tgt, n_dft);
    for (int32_t i = 0; i < n; ++i) {
        const char * tgt = llama_vocab_get_text(vocab_tgt, i);
        const char * dft = llama_vocab_get_text(vocab_dft, i);
        if (!tgt || !dft || strcmp(tgt, dft) != 0) {
            return false;
        }
    }
    return true;
}

static int decode_tokens(
    llama_context * ctx,
    const llama_tokens & tokens,
    int32_t pos0,
    bool logits_all)
{
    if (tokens.empty()) {
        return 0;
    }
    common_batch batch(ctx);
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.add(tokens[i], pos0 + (int32_t) i, 0, logits_all || i + 1 == tokens.size());
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
}

static int process_tokens(loom_speculative * ctx, const llama_tokens & tokens, int32_t pos0, bool logits_all) {
    if (tokens.empty()) {
        return 0;
    }
    const int32_t n_batch = std::max(1, (int32_t) llama_n_batch(ctx->ctx_tgt));
    int32_t offset = 0;
    while (offset < (int32_t) tokens.size()) {
        const int32_t n = std::min(n_batch, (int32_t) tokens.size() - offset);
        common_batch batch(ctx->ctx_tgt);
        for (int32_t i = 0; i < n; ++i) {
            const bool output = logits_all || (offset + i + 1 == (int32_t) tokens.size());
            batch.add(tokens[(size_t) offset + (size_t) i], pos0 + offset + i, 0, output);
        }
        if (llama_process(ctx->ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            return -1;
        }
        if (ctx->spec && !common_speculative_process(ctx->spec, batch)) {
            return -1;
        }
        offset += n;
    }
    return 0;
}

static void clear_memory(loom_speculative * ctx) {
    if (ctx->ctx_tgt) {
        llama_memory_clear(llama_get_memory(ctx->ctx_tgt), true);
    }
    if (ctx->ctx_dft) {
        llama_memory_clear(llama_get_memory(ctx->ctx_dft), true);
    }
    if (ctx->smpl) {
        common_sampler_reset(ctx->smpl);
    }
    ctx->prompt_tgt.clear();
    ctx->id_last = 0;
    ctx->n_past = 0;
    ctx->ready = false;
}

static int apply_accepted(loom_speculative * ctx, const llama_tokens & ids) {
    if (ids.empty()) {
        return -1;
    }
    common_speculative_accept(ctx->spec, 0, (uint16_t) (ids.size() - 1));
    /* speculative-simple increments n_past once for id_last, then by ids.size()-1.
       This wrapper evaluates id_last without bumping n_past, so commit ids.size(). */
    ctx->n_past += (int32_t) ids.size();
    for (llama_token id : ids) {
        ctx->prompt_tgt.push_back(ctx->id_last);
        ctx->id_last = id;
        if (loom_speculative_is_eog(ctx, id)) {
            break;
        }
    }
    llama_memory_seq_rm(llama_get_memory(ctx->ctx_tgt), 0, ctx->n_past, -1);
    if (ctx->ctx_dft) {
        llama_memory_seq_rm(llama_get_memory(ctx->ctx_dft), 0, ctx->n_past, -1);
    }
    ctx->ready = true;
    return 0;
}

loom_speculative * loom_speculative_open(const loom_speculative_config * cfg, char * err, size_t err_len) {
    if (!cfg || !cfg->target_model || !cfg->target_model[0]) {
        set_err(err, err_len, "target_model is required");
        return NULL;
    }
    if (!cfg->draft_model || !cfg->draft_model[0]) {
        set_err(err, err_len, "draft_model is required");
        return NULL;
    }
    if (!file_exists(cfg->target_model)) {
        set_err(err, err_len, "target_model is missing");
        return NULL;
    }
    if (!file_exists(cfg->draft_model)) {
        set_err(err, err_len, "draft_model is missing");
        return NULL;
    }
    const char * type_name = spec_type_name(cfg->profile);
    if (!type_name) {
        set_err(err, err_len, "unsupported speculative profile");
        return NULL;
    }
    if (!cfg->llama_lib_dir || !cfg->llama_lib_dir[0]) {
        set_err(err, err_len, "llama_lib_dir is required to load libllama");
        return NULL;
    }
    if (!g_backend_ready && load_backends(cfg, err, err_len) != 0) {
        return NULL;
    }

    auto * ctx = new loom_speculative();
    try {
        common_init();
        ctx->params = common_params{};
        ctx->params.model.path = cfg->target_model;
        ctx->params.n_ctx = cfg->n_ctx ? (int32_t) cfg->n_ctx : 4096;
        ctx->params.n_batch = ctx->params.n_ctx;
        ctx->params.n_ubatch = std::min(512, ctx->params.n_batch);
        ctx->params.n_parallel = 1;
        ctx->params.n_gpu_layers = cfg->n_gpu_layers;
        ctx->params.fit_params = false;
        ctx->params.warmup = false;
        ctx->params.sampling.temp = 0.0f;
        ctx->params.sampling.top_k = 1;
        ctx->params.speculative.types = { common_speculative_type_from_name(type_name) };
        ctx->params.speculative.draft.mparams.path = cfg->draft_model;
        ctx->params.speculative.draft.n_max = cfg->n_draft_max > 0 ? cfg->n_draft_max : 8;
        ctx->params.speculative.draft.n_gpu_layers = cfg->n_gpu_layers;
        if (!fill_device(cfg->target_device, ctx->params.devices, err, err_len)
            || !fill_device(cfg->draft_device, ctx->params.speculative.draft.devices, err, err_len)) {
            loom_speculative_close(ctx);
            return NULL;
        }

        /* common_params_parse() resolves n_threads = -1. Skipping that leaves
           ggml_threadpool_new allocating SIZE_MAX worker slots. */
        postprocess_cpu_params(ctx->params.cpuparams, nullptr);
        postprocess_cpu_params(ctx->params.cpuparams_batch, &ctx->params.cpuparams);
        postprocess_cpu_params(ctx->params.speculative.draft.cpuparams, &ctx->params.cpuparams);
        postprocess_cpu_params(
            ctx->params.speculative.draft.cpuparams_batch, &ctx->params.cpuparams_batch);

        const auto inferred = common_speculative_types_from_gguf(cfg->draft_model);
        if (!inferred.empty()) {
            const auto wanted = ctx->params.speculative.types.front();
            const bool dflash_family = inferred.front() == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH
                && (wanted == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH
                    || wanted == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2
                    || wanted == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK
                    || wanted == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR);
            if (inferred.front() != wanted && !dflash_family) {
                set_err(err, err_len, "draft GGUF type does not match speculation_profile");
                loom_speculative_close(ctx);
                return NULL;
            }
        }

        const auto limits = common_speculative_get_output_limits(
            ctx->params.n_batch,
            ctx->params.n_parallel,
            common_speculative_n_max(&ctx->params.speculative));
        ctx->params.n_outputs_max = limits.total;
        ctx->params.n_outputs_max_per_seq = limits.per_seq;

        ctx->llama_init = common_init_from_params(ctx->params);
        ctx->model_tgt = ctx->llama_init ? ctx->llama_init->model() : nullptr;
        ctx->ctx_tgt = ctx->llama_init ? ctx->llama_init->context() : nullptr;
        if (!ctx->model_tgt || !ctx->ctx_tgt) {
            set_err(err, err_len, "failed to load target model");
            loom_speculative_close(ctx);
            return NULL;
        }

        common_params params_dft = common_base_params_to_speculative(ctx->params);
        ctx->spec_init = common_speculative_init_from_params(params_dft, ctx->model_tgt, ctx->ctx_tgt);
        llama_model * model_dft = ctx->spec_init ? ctx->spec_init->model() : nullptr;
        ctx->ctx_dft = ctx->spec_init ? ctx->spec_init->context() : nullptr;
        if (!model_dft || !ctx->ctx_dft) {
            set_err(err, err_len, "failed to load draft model");
            loom_speculative_close(ctx);
            return NULL;
        }
        if (!draft_tokens_match_target(ctx->model_tgt, model_dft)) {
            set_err(err, err_len, "draft tokenizer does not match the target");
            loom_speculative_close(ctx);
            return NULL;
        }
        if (strcmp(cfg->profile, "mtp") == 0
            && llama_model_n_embd_out(model_dft) != llama_model_n_embd_out(ctx->model_tgt)) {
            set_err(err, err_len, "MTP draft hidden size does not match the target");
            loom_speculative_close(ctx);
            return NULL;
        }
        if (strcmp(cfg->profile, "mtp") != 0
            && llama_model_n_embd(model_dft) != llama_model_n_embd(ctx->model_tgt)) {
            set_err(err, err_len, "draft hidden size does not match the target");
            loom_speculative_close(ctx);
            return NULL;
        }

        ctx->params.speculative.draft.ctx_tgt = ctx->ctx_tgt;
        ctx->params.speculative.draft.ctx_dft = ctx->ctx_dft;
        ctx->spec = common_speculative_init(ctx->params.speculative, 1);
        if (!ctx->spec) {
            set_err(err, err_len, "failed to initialize speculative decoding");
            loom_speculative_close(ctx);
            return NULL;
        }
        ctx->smpl = common_sampler_init(ctx->model_tgt, ctx->params.sampling);
        if (!ctx->smpl) {
            set_err(err, err_len, "failed to create target sampler");
            loom_speculative_close(ctx);
            return NULL;
        }
        ctx->chat_tmpls = common_chat_templates_init(ctx->model_tgt, "");
        ctx->use_ckpt_tgt = common_context_can_seq_rm(ctx->ctx_tgt) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
        ctx->use_ckpt_dft = common_context_can_seq_rm(ctx->ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
        clear_memory(ctx);
        return ctx;
    } catch (const std::exception & e) {
        set_err(err, err_len, e.what());
        loom_speculative_close(ctx);
        return NULL;
    }
}

void loom_speculative_close(loom_speculative * ctx) {
    if (!ctx) {
        return;
    }
    if (ctx->spec) {
        common_speculative_free(ctx->spec);
        ctx->spec = nullptr;
    }
    if (ctx->smpl) {
        common_sampler_free(ctx->smpl);
        ctx->smpl = nullptr;
    }
    ctx->chat_tmpls.reset();
    ctx->spec_init.reset();
    ctx->llama_init.reset();
    delete ctx;
}

int32_t loom_speculative_tokenize(loom_speculative * ctx, const char * text, int32_t * tokens, int32_t max_tokens, int32_t add_special) {
    if (!ctx || !ctx->model_tgt || !text || !tokens) {
        return -1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(ctx->model_tgt);
    return llama_tokenize(vocab, text, (int32_t) strlen(text), tokens, max_tokens, add_special != 0, true);
}

int32_t loom_speculative_detokenize(loom_speculative * ctx, const int32_t * tokens, int32_t n_tokens, char * text, int32_t text_len) {
    if (!ctx || !ctx->model_tgt || !tokens || !text) {
        return -1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(ctx->model_tgt);
    return llama_detokenize(vocab, tokens, n_tokens, text, text_len, true, false);
}

int32_t loom_speculative_apply_chat(loom_speculative * ctx, const char ** roles, const char ** contents, int32_t n_msg, char * buf, int32_t buf_len) {
    if (!ctx || !ctx->model_tgt || !buf || buf_len <= 0) {
        return -1;
    }
    if (!ctx->chat_tmpls) {
        int32_t used = 0;
        buf[0] = 0;
        for (int32_t i = 0; i < n_msg; ++i) {
            int wrote = snprintf(buf + used, (size_t) (buf_len - used), "%s: %s\n",
                roles && roles[i] ? roles[i] : "user",
                contents && contents[i] ? contents[i] : "");
            if (wrote < 0 || used + wrote >= buf_len) {
                return -1;
            }
            used += wrote;
        }
        return used;
    }
    try {
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.add_generation_prompt = true;
        inputs.messages.resize((size_t) n_msg);
        for (int32_t i = 0; i < n_msg; ++i) {
            inputs.messages[(size_t) i].role = roles && roles[i] ? roles[i] : "user";
            inputs.messages[(size_t) i].content = contents && contents[i] ? contents[i] : "";
        }
        const std::string formatted = common_chat_templates_apply(ctx->chat_tmpls.get(), inputs).prompt.str();
        if (formatted.empty()) {
            return -1;
        }
        if ((int32_t) formatted.size() >= buf_len) {
            return -(int32_t) formatted.size();
        }
        memcpy(buf, formatted.c_str(), formatted.size());
        buf[formatted.size()] = 0;
        return (int32_t) formatted.size();
    } catch (const std::exception &) {
        return -1;
    }
}

int32_t loom_speculative_reset(loom_speculative * ctx) {
    if (!ctx || !ctx->ctx_tgt) {
        return -1;
    }
    clear_memory(ctx);
    return 0;
}

int32_t loom_speculative_prefill(loom_speculative * ctx, const int32_t * tokens, int32_t n_tokens, int32_t with_draft) {
    (void) with_draft;
    if (!ctx || !tokens || n_tokens <= 0) {
        return -1;
    }
    if (loom_speculative_reset(ctx) != 0) {
        return -1;
    }
    llama_tokens prompt(tokens, tokens + n_tokens);
    if ((int32_t) prompt.size() > (int32_t) llama_n_ctx(ctx->ctx_tgt)) {
        return -1;
    }
    ctx->prompt_tgt.assign(prompt.begin(), prompt.end() - 1);
    ctx->id_last = prompt.back();
    ctx->n_past = (int32_t) ctx->prompt_tgt.size();
    if (process_tokens(ctx, ctx->prompt_tgt, 0, false) != 0) {
        return -1;
    }
    common_speculative_begin(ctx->spec, 0, ctx->prompt_tgt);
    ctx->ready = true;
    return 0;
}

int32_t loom_speculative_sync_draft(loom_speculative * ctx, const int32_t * tokens, int32_t n_tokens) {
    if (!ctx || !tokens || n_tokens <= 0) {
        return -1;
    }
    llama_tokens history(tokens, tokens + n_tokens);
    llama_tokens current = ctx->prompt_tgt;
    if (ctx->ready) {
        current.push_back(ctx->id_last);
    }
    if (current == history) {
        return 0;
    }
    return loom_speculative_prefill(ctx, tokens, n_tokens, 1);
}

int32_t loom_speculative_draft(loom_speculative * ctx, int32_t k, int32_t * out, int32_t max_out) {
    if (!ctx || !out || k <= 0 || max_out <= 0 || !ctx->ready || !ctx->spec) {
        return -1;
    }
    common_prompt_checkpoint ckpt;
    ckpt.update_pos(
        ctx->prompt_tgt.size(),
        llama_memory_seq_pos_min(llama_get_memory(ctx->ctx_tgt), 0),
        llama_memory_seq_pos_max(llama_get_memory(ctx->ctx_tgt), 0));
    if (ctx->use_ckpt_dft && ctx->ctx_dft) {
        ckpt.update_dft(ctx->ctx_dft, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    }

    llama_tokens draft;
    common_speculative_get_draft_params(ctx->spec, 0) = {
        /* .drafting = */ true,
        /* .n_max    = */ std::min(k, max_out),
        /* .pos0     = */ ctx->n_past,
        /* .id_last  = */ ctx->id_last,
        /* .prompt   = */ &ctx->prompt_tgt,
        /* .result   = */ &draft,
    };
    try {
        common_speculative_draft(ctx->spec);
    } catch (const std::exception &) {
        return -1;
    }
    if (ctx->ctx_dft) {
        if (ctx->use_ckpt_dft && !ckpt.load_dft(ctx->ctx_dft, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
            return -1;
        }
        llama_memory_seq_rm(llama_get_memory(ctx->ctx_dft), 0, ckpt.pos_max + 1, -1);
    }
    const int32_t n = (int32_t) std::min(draft.size(), (size_t) max_out);
    for (int32_t i = 0; i < n; ++i) {
        out[i] = draft[(size_t) i];
    }
    return n;
}

int32_t loom_speculative_verify(
    loom_speculative * ctx,
    const int32_t * draft,
    int32_t n_draft,
    int32_t * accepted,
    int32_t max_accepted,
    int32_t * n_accepted_draft)
{
    if (!ctx || !draft || n_draft <= 0 || !accepted || max_accepted <= 0 || !ctx->ready) {
        return -1;
    }
    llama_tokens draft_tok(draft, draft + n_draft);
    common_prompt_checkpoint ckpt;
    if (ctx->use_ckpt_tgt) {
        ckpt.update_pos(
            ctx->prompt_tgt.size(),
            llama_memory_seq_pos_min(llama_get_memory(ctx->ctx_tgt), 0),
            llama_memory_seq_pos_max(llama_get_memory(ctx->ctx_tgt), 0));
        ckpt.update_tgt(ctx->ctx_tgt, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (ctx->use_ckpt_dft && ctx->ctx_dft) {
            ckpt.update_dft(ctx->ctx_dft, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        }
    }

    llama_tokens eval;
    eval.push_back(ctx->id_last);
    eval.insert(eval.end(), draft_tok.begin(), draft_tok.end());
    if (process_tokens(ctx, eval, ctx->n_past, true) != 0) {
        return -1;
    }

    llama_tokens ids = common_sampler_sample_and_accept_n(ctx->smpl, ctx->ctx_tgt, draft_tok);
    if (ids.empty()) {
        return -1;
    }

    if (ctx->use_ckpt_tgt && ids.size() - 1 < draft_tok.size()) {
        if (!ckpt.load_tgt(ctx->ctx_tgt, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
            return -1;
        }
        llama_memory_seq_rm(llama_get_memory(ctx->ctx_tgt), 0, ckpt.pos_max + 1, -1);
        if (ctx->ctx_dft) {
            if (ctx->use_ckpt_dft && !ckpt.load_dft(ctx->ctx_dft, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                return -1;
            }
            llama_memory_seq_rm(llama_get_memory(ctx->ctx_dft), 0, ckpt.pos_max + 1, -1);
        }
        llama_tokens replay;
        replay.push_back(ctx->id_last);
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            replay.push_back(ids[i]);
        }
        if (process_tokens(ctx, replay, ctx->n_past, true) != 0) {
            return -1;
        }
    }

    if (apply_accepted(ctx, ids) != 0) {
        return -1;
    }

    int32_t n_out = 0;
    int32_t matched = 0;
    for (size_t i = 0; i < ids.size() && n_out < max_accepted; ++i) {
        accepted[n_out++] = ids[i];
        if (i < draft_tok.size() && ids[i] == draft_tok[i]) {
            matched++;
        } else if (i < draft_tok.size()) {
            break;
        }
    }
    if (n_accepted_draft) {
        *n_accepted_draft = matched;
    }
    return n_out;
}

int32_t loom_speculative_greedy(loom_speculative * ctx, int32_t * token) {
    if (!ctx || !token || !ctx->ready) {
        return -1;
    }
    llama_tokens eval{ctx->id_last};
    if (process_tokens(ctx, eval, ctx->n_past, true) != 0) {
        return -1;
    }
    const llama_token sampled = common_sampler_sample(ctx->smpl, ctx->ctx_tgt, 0);
    common_sampler_accept(ctx->smpl, sampled, true);
    ctx->prompt_tgt.push_back(ctx->id_last);
    ctx->id_last = sampled;
    ctx->n_past += 1;
    if (ctx->spec) {
        common_speculative_accept(ctx->spec, 0, 0);
    }
    *token = sampled;
    return 0;
}

int32_t loom_speculative_is_eog(loom_speculative * ctx, int32_t token) {
    if (!ctx || !ctx->model_tgt) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(ctx->model_tgt);
    return llama_vocab_is_eog(vocab, token) ? 1 : 0;
}

int32_t loom_speculative_commit(loom_speculative * ctx, const int32_t * tokens, int32_t n_tokens) {
    (void) tokens;
    (void) n_tokens;
    return ctx ? 0 : -1;
}

#endif
