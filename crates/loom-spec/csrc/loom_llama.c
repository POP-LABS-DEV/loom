#define _GNU_SOURCE
#include "loom_llama.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef LOOM_HAVE_LLAMA
#include "ggml-backend.h"
#include "llama.h"
#endif

struct loom_llama {
#ifdef LOOM_HAVE_LLAMA
    struct llama_model * target_model;
    struct llama_model * draft_model;
    struct llama_context * target_ctx;
    struct llama_context * draft_ctx;
    struct llama_sampler * target_smpl;
    struct llama_sampler * draft_smpl;
    struct llama_batch_ext * target_batch;
    struct llama_batch_ext * draft_batch;
    int32_t n_past_target;
    int32_t n_past_draft;
    int32_t last_token;
    int32_t draft_last_token;
    int ready_logits;
    double verify_target_ms;
    double align_ms;
    ggml_backend_dev_t tgt_devs[2];
    ggml_backend_dev_t dft_devs[2];
    pthread_t draft_thread;
    int draft_thread_live;
    int draft_thread_rc;
    int32_t * draft_prefill_tokens;
    int32_t draft_prefill_n;
    pthread_t sync_thread;
    int sync_thread_live;
    int sync_thread_rc;
    int32_t * sync_tokens;
    int32_t sync_n;
#else
    int unused;
#endif
};

static void set_err(char * err, size_t err_len, const char * msg) {
    if (!err || err_len == 0) {
        return;
    }
    snprintf(err, err_len, "%s", msg ? msg : "llama error");
}

#ifndef LOOM_HAVE_LLAMA

loom_llama * loom_llama_open(const loom_llama_config * cfg, char * err, size_t err_len) {
    (void) cfg;
    set_err(err, err_len, "llama.cpp headers were not available when loom-spec was built");
    return NULL;
}

void loom_llama_close(loom_llama * ctx) {
    free(ctx);
}

int32_t loom_llama_tokenize(loom_llama * ctx, const char * text, int32_t * tokens, int32_t max_tokens, int32_t add_special) {
    (void) ctx; (void) text; (void) tokens; (void) max_tokens; (void) add_special;
    return -1;
}

int32_t loom_llama_detokenize(loom_llama * ctx, const int32_t * tokens, int32_t n_tokens, char * text, int32_t text_len) {
    (void) ctx; (void) tokens; (void) n_tokens; (void) text; (void) text_len;
    return -1;
}

int32_t loom_llama_apply_chat(loom_llama * ctx, const char ** roles, const char ** contents, int32_t n_msg, char * buf, int32_t buf_len) {
    (void) ctx; (void) roles; (void) contents; (void) n_msg; (void) buf; (void) buf_len;
    return -1;
}

int32_t loom_llama_reset(loom_llama * ctx) { (void) ctx; return -1; }
int32_t loom_llama_prefill(loom_llama * ctx, const int32_t * tokens, int32_t n_tokens, int32_t with_draft) { (void) ctx; (void) tokens; (void) n_tokens; (void) with_draft; return -1; }
int32_t loom_llama_sync_draft(loom_llama * ctx, const int32_t * tokens, int32_t n_tokens) { (void) ctx; (void) tokens; (void) n_tokens; return -1; }
int32_t loom_llama_draft(loom_llama * ctx, int32_t k, int32_t * out, int32_t max_out) { (void) ctx; (void) k; (void) out; (void) max_out; return -1; }
int32_t loom_llama_verify(loom_llama * ctx, const int32_t * draft, int32_t n_draft, int32_t * accepted, int32_t max_accepted, int32_t * n_accepted_draft) {
    (void) ctx; (void) draft; (void) n_draft; (void) accepted; (void) max_accepted; (void) n_accepted_draft;
    return -1;
}
int32_t loom_llama_greedy(loom_llama * ctx, int32_t * token) { (void) ctx; (void) token; return -1; }
int32_t loom_llama_is_eog(loom_llama * ctx, int32_t token) { (void) ctx; (void) token; return 1; }
int32_t loom_llama_commit(loom_llama * ctx, const int32_t * tokens, int32_t n_tokens) { (void) ctx; (void) tokens; (void) n_tokens; return -1; }

#else

static void * g_handles[8];
static int g_n_handles = 0;
static int g_backend_ready = 0;

static int load_lib(const char * dir, const char * name, char * err, size_t err_len) {
    char path[1024];
    void * handle;
    if (dir && dir[0]) {
        snprintf(path, sizeof(path), "%s/%s", dir, name);
        handle = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    } else {
        handle = dlopen(name, RTLD_NOW | RTLD_GLOBAL);
    }
    if (!handle) {
        if (err && err_len) {
            snprintf(err, err_len, "dlopen %s failed: %s", name, dlerror());
        }
        return -1;
    }
    if (g_n_handles < 8) {
        g_handles[g_n_handles++] = handle;
    }
    return 0;
}

static int load_backends(const loom_llama_config * cfg, char * err, size_t err_len) {
    const char * dir = cfg->llama_lib_dir;
    if (load_lib(dir, "libggml-base.so", err, err_len) != 0) return -1;
    if (load_lib(dir, "libggml-cpu.so", err, err_len) != 0) return -1;
    /* HIP is optional; ignore failure so a CPU/Vulkan dir can still load. */
    load_lib(dir, "libggml-hip.so", NULL, 0);
    if (load_lib(dir, "libggml.so", err, err_len) != 0) return -1;
    if (load_lib(dir, "libllama.so", err, err_len) != 0) return -1;

    llama_backend_init();
    if (cfg->ggml_backend_dir && cfg->ggml_backend_dir[0]) {
        ggml_backend_load_all_from_path(cfg->ggml_backend_dir);
    } else {
        ggml_backend_load_all();
    }
    if (cfg->xdna_backend && cfg->xdna_backend[0]) {
        if (!ggml_backend_load(cfg->xdna_backend)) {
            set_err(err, err_len, "failed to load xdna backend");
            return -1;
        }
    }
    g_backend_ready = 1;
    return 0;
}

static int fill_devices(const char * name, ggml_backend_dev_t * devices, char * err, size_t err_len) {
    ggml_backend_dev_t dev;
    if (!name || !name[0]) {
        devices[0] = NULL;
        return 0;
    }
    dev = ggml_backend_dev_by_name(name);
    if (!dev) {
        if (err && err_len) {
            snprintf(err, err_len, "ggml device %s is not available", name);
        }
        return -1;
    }
    devices[0] = dev;
    devices[1] = NULL;
    return 0;
}

static int decode_tokens(
    struct llama_context * ctx,
    struct llama_batch_ext * batch,
    const int32_t * tokens,
    int32_t n_tokens,
    int32_t pos0,
    int logits_all)
{
    int32_t i;
    llama_batch_ext_clear(batch);
    for (i = 0; i < n_tokens; ++i) {
        int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        llama_pos pos = pos0 + i;
        if (idx < 0) {
            return -1;
        }
        llama_batch_ext_set_pos(batch, idx, &pos);
        if (logits_all || i == n_tokens - 1) {
            llama_batch_ext_set_output_logits(batch, idx, true);
        }
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
}

static void * draft_prefill_main(void * arg) {
    loom_llama * ctx = arg;
    ctx->draft_thread_rc = decode_tokens(
        ctx->draft_ctx,
        ctx->draft_batch,
        ctx->draft_prefill_tokens,
        ctx->draft_prefill_n,
        0,
        0);
    return NULL;
}

static int32_t sync_draft_now(loom_llama * ctx, const int32_t * tokens, int32_t n_tokens);

static int wait_draft_sync(loom_llama * ctx) {
    if (!ctx->sync_thread_live) {
        return 0;
    }
    pthread_join(ctx->sync_thread, NULL);
    ctx->sync_thread_live = 0;
    free(ctx->sync_tokens);
    ctx->sync_tokens = NULL;
    ctx->sync_n = 0;
    return ctx->sync_thread_rc == 0 ? 0 : -1;
}

static void * draft_sync_main(void * arg) {
    loom_llama * ctx = arg;
    ctx->sync_thread_rc = sync_draft_now(ctx, ctx->sync_tokens, ctx->sync_n);
    return NULL;
}

static int wait_draft_prefill(loom_llama * ctx) {
    if (!ctx->draft_thread_live) {
        return 0;
    }
    pthread_join(ctx->draft_thread, NULL);
    ctx->draft_thread_live = 0;
    if (ctx->draft_thread_rc != 0) {
        free(ctx->draft_prefill_tokens);
        ctx->draft_prefill_tokens = NULL;
        ctx->draft_prefill_n = 0;
        return -1;
    }
    ctx->n_past_draft = ctx->draft_prefill_n;
    if (ctx->draft_prefill_n > 0) {
        ctx->draft_last_token = ctx->draft_prefill_tokens[ctx->draft_prefill_n - 1];
    }
    free(ctx->draft_prefill_tokens);
    ctx->draft_prefill_tokens = NULL;
    ctx->draft_prefill_n = 0;
    return 0;
}

static void rollback(struct llama_context * ctx, int32_t keep) {
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_seq_rm(mem, 0, keep, -1);
}

loom_llama * loom_llama_open(const loom_llama_config * cfg, char * err, size_t err_len) {
    loom_llama * ctx;
    struct llama_model_params mparams_tgt;
    struct llama_model_params mparams_dft;
    struct llama_context_params cparams;

    if (!cfg || !cfg->target_model || !cfg->target_model[0]) {
        set_err(err, err_len, "target_model is required");
        return NULL;
    }
    if (!cfg->llama_lib_dir || !cfg->llama_lib_dir[0]) {
        set_err(err, err_len, "llama_lib_dir is required to load libllama");
        return NULL;
    }
    if (!g_backend_ready && load_backends(cfg, err, err_len) != 0) {
        return NULL;
    }
    ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        set_err(err, err_len, "out of memory");
        return NULL;
    }
    if (fill_devices(cfg->target_device, ctx->tgt_devs, err, err_len) != 0) {
        loom_llama_close(ctx);
        return NULL;
    }
    if (cfg->draft_model && cfg->draft_model[0]
        && fill_devices(cfg->draft_device, ctx->dft_devs, err, err_len) != 0) {
        loom_llama_close(ctx);
        return NULL;
    }

    mparams_tgt = llama_model_default_params();
    mparams_dft = llama_model_default_params();
    mparams_tgt.n_gpu_layers = cfg->n_gpu_layers;
    mparams_dft.n_gpu_layers = cfg->n_gpu_layers;
    if (ctx->tgt_devs[0]) {
        mparams_tgt.devices = ctx->tgt_devs;
    }
    if (ctx->dft_devs[0]) {
        mparams_dft.devices = ctx->dft_devs;
    }

    ctx->target_model = llama_model_load_from_file(cfg->target_model, mparams_tgt);
    if (!ctx->target_model) {
        set_err(err, err_len, "failed to load target model");
        loom_llama_close(ctx);
        return NULL;
    }
    if (cfg->draft_model && cfg->draft_model[0]) {
        ctx->draft_model = llama_model_load_from_file(cfg->draft_model, mparams_dft);
        if (!ctx->draft_model) {
            set_err(err, err_len, "failed to load draft model");
            loom_llama_close(ctx);
            return NULL;
        }
    }

    cparams = llama_context_default_params();
    cparams.n_ctx = cfg->n_ctx ? cfg->n_ctx : 4096;
    cparams.n_batch = cparams.n_ctx;
    /* Batched verify needs logits for every draft token in one target pass.
       Adaptive K tops out at 16, plus the bonus token. The draft model only
       samples one token at a time, matching llama.cpp draft-simple. */
    cparams.n_outputs_max = 32;
    cparams.n_outputs_max_per_seq = 32;
    ctx->target_ctx = llama_init_from_model(ctx->target_model, cparams);
    if (ctx->draft_model) {
        cparams.n_outputs_max = 1;
        cparams.n_outputs_max_per_seq = 1;
        ctx->draft_ctx = llama_init_from_model(ctx->draft_model, cparams);
    }
    if (!ctx->target_ctx || (ctx->draft_model && !ctx->draft_ctx)) {
        set_err(err, err_len, "failed to create llama contexts");
        loom_llama_close(ctx);
        return NULL;
    }

    ctx->target_smpl = llama_sampler_init_greedy();
    ctx->target_batch = llama_batch_ext_init(ctx->target_ctx);
    if (ctx->draft_ctx) {
        ctx->draft_smpl = llama_sampler_init_greedy();
        ctx->draft_batch = llama_batch_ext_init(ctx->draft_ctx);
    }
    return ctx;
}

void loom_llama_close(loom_llama * ctx) {
    if (!ctx) {
        return;
    }
    wait_draft_sync(ctx);
    wait_draft_prefill(ctx);
    if (ctx->target_batch) llama_batch_ext_free(ctx->target_batch);
    if (ctx->draft_batch) llama_batch_ext_free(ctx->draft_batch);
    if (ctx->target_smpl) llama_sampler_free(ctx->target_smpl);
    if (ctx->draft_smpl) llama_sampler_free(ctx->draft_smpl);
    if (ctx->target_ctx) llama_free(ctx->target_ctx);
    if (ctx->draft_ctx) llama_free(ctx->draft_ctx);
    if (ctx->target_model) llama_model_free(ctx->target_model);
    if (ctx->draft_model) llama_model_free(ctx->draft_model);
    if (getenv("LOOM_SPEC_TRACE") && (ctx->verify_target_ms > 0.0 || ctx->align_ms > 0.0)) {
        fprintf(stderr, "loom-spec ffi verify_target_ms=%.1f align_ms=%.1f\n", ctx->verify_target_ms, ctx->align_ms);
    }
    free(ctx);
}

int32_t loom_llama_tokenize(loom_llama * ctx, const char * text, int32_t * tokens, int32_t max_tokens, int32_t add_special) {
    const struct llama_vocab * vocab;
    if (!ctx || !ctx->target_model || !text || !tokens) {
        return -1;
    }
    vocab = llama_model_get_vocab(ctx->target_model);
    return llama_tokenize(vocab, text, (int32_t) strlen(text), tokens, max_tokens, add_special != 0, true);
}

int32_t loom_llama_detokenize(loom_llama * ctx, const int32_t * tokens, int32_t n_tokens, char * text, int32_t text_len) {
    const struct llama_vocab * vocab;
    if (!ctx || !ctx->target_model || !tokens || !text) {
        return -1;
    }
    vocab = llama_model_get_vocab(ctx->target_model);
    return llama_detokenize(vocab, tokens, n_tokens, text, text_len, true, false);
}

int32_t loom_llama_apply_chat(loom_llama * ctx, const char ** roles, const char ** contents, int32_t n_msg, char * buf, int32_t buf_len) {
    struct llama_chat_message * chat;
    const char * tmpl;
    int32_t n;
    int32_t i;
    if (!ctx || !ctx->target_model || !buf || buf_len <= 0) {
        return -1;
    }
    tmpl = llama_model_chat_template(ctx->target_model, NULL);
    if (!tmpl) {
        /* Fall back to a plain concatenation when the GGUF has no template. */
        int32_t used = 0;
        buf[0] = 0;
        for (i = 0; i < n_msg; ++i) {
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
    chat = calloc((size_t) n_msg, sizeof(*chat));
    if (!chat) {
        return -1;
    }
    for (i = 0; i < n_msg; ++i) {
        chat[i].role = roles && roles[i] ? roles[i] : "user";
        chat[i].content = contents && contents[i] ? contents[i] : "";
    }
    n = llama_chat_apply_template(tmpl, chat, (size_t) n_msg, true, buf, buf_len);
    free(chat);
    if (n < 0) {
        return n;
    }
    if (n >= buf_len) {
        return -n;
    }
    buf[n] = 0;
    return n;
}

int32_t loom_llama_reset(loom_llama * ctx) {
    if (!ctx || !ctx->target_ctx) {
        return -1;
    }
    if (wait_draft_sync(ctx) != 0) {
        return -1;
    }
    if (wait_draft_prefill(ctx) != 0) {
        return -1;
    }
    if (getenv("LOOM_SPEC_TRACE") && (ctx->verify_target_ms > 0.0 || ctx->align_ms > 0.0)) {
        fprintf(stderr, "loom-spec ffi verify_target_ms=%.1f align_ms=%.1f\n", ctx->verify_target_ms, ctx->align_ms);
    }
    llama_memory_clear(llama_get_memory(ctx->target_ctx), true);
    if (ctx->draft_ctx) {
        llama_memory_clear(llama_get_memory(ctx->draft_ctx), true);
    }
    ctx->n_past_target = 0;
    ctx->n_past_draft = 0;
    ctx->draft_last_token = -1;
    ctx->ready_logits = 0;
    ctx->verify_target_ms = 0.0;
    ctx->align_ms = 0.0;
    return 0;
}

int32_t loom_llama_prefill(loom_llama * ctx, const int32_t * tokens, int32_t n_tokens, int32_t with_draft) {
    if (!ctx || !tokens || n_tokens <= 0) {
        return -1;
    }
    if (loom_llama_reset(ctx) != 0) {
        return -1;
    }
    if (with_draft && ctx->draft_ctx) {
        /* Start draft prefill first so it overlaps the target prompt pass. */
        free(ctx->draft_prefill_tokens);
        ctx->draft_prefill_tokens = malloc((size_t) n_tokens * sizeof(int32_t));
        if (!ctx->draft_prefill_tokens) {
            return -1;
        }
        memcpy(ctx->draft_prefill_tokens, tokens, (size_t) n_tokens * sizeof(int32_t));
        ctx->draft_prefill_n = n_tokens;
        ctx->draft_thread_rc = -1;
        ctx->n_past_draft = 0;
        ctx->draft_last_token = -1;
        if (pthread_create(&ctx->draft_thread, NULL, draft_prefill_main, ctx) != 0) {
            free(ctx->draft_prefill_tokens);
            ctx->draft_prefill_tokens = NULL;
            ctx->draft_prefill_n = 0;
            return -1;
        }
        ctx->draft_thread_live = 1;
    }
    if (decode_tokens(ctx->target_ctx, ctx->target_batch, tokens, n_tokens, 0, 0) != 0) {
        return -1;
    }
    ctx->n_past_target = n_tokens;
    ctx->last_token = tokens[n_tokens - 1];
    ctx->ready_logits = 1;
    return 0;
}

static int refresh_last(loom_llama * ctx, struct llama_context * llama_ctx, struct llama_batch_ext * batch, int32_t token, int32_t * n_past) {
    if (*n_past <= 0) {
        return -1;
    }
    rollback(llama_ctx, *n_past - 1);
    if (decode_tokens(llama_ctx, batch, &token, 1, *n_past - 1, 0) != 0) {
        return -1;
    }
    ctx->draft_last_token = token;
    return 0;
}

static int32_t sync_draft_now(loom_llama * ctx, const int32_t * tokens, int32_t n_tokens) {
    if (!ctx || !tokens || n_tokens <= 0) {
        return -1;
    }
    if (ctx->n_past_draft > n_tokens) {
        rollback(ctx->draft_ctx, n_tokens);
        ctx->n_past_draft = n_tokens;
    }
    if (ctx->n_past_draft <= 0) {
        if (decode_tokens(ctx->draft_ctx, ctx->draft_batch, tokens, n_tokens, 0, 0) != 0) {
            return -1;
        }
        ctx->n_past_draft = n_tokens;
        ctx->draft_last_token = tokens[n_tokens - 1];
        return 0;
    }
    /* Refresh only when verify replaced the kept last token. */
    if (ctx->draft_last_token != tokens[ctx->n_past_draft - 1]) {
        if (refresh_last(ctx, ctx->draft_ctx, ctx->draft_batch, tokens[ctx->n_past_draft - 1], &ctx->n_past_draft) != 0) {
            return -1;
        }
    }
    while (ctx->n_past_draft < n_tokens) {
        int32_t token = tokens[ctx->n_past_draft];
        if (decode_tokens(ctx->draft_ctx, ctx->draft_batch, &token, 1, ctx->n_past_draft, 0) != 0) {
            return -1;
        }
        ctx->n_past_draft += 1;
        ctx->draft_last_token = token;
    }
    return 0;
}

int32_t loom_llama_sync_draft(loom_llama * ctx, const int32_t * tokens, int32_t n_tokens) {
    if (!ctx || !tokens || n_tokens <= 0) {
        return -1;
    }
    if (!ctx->draft_ctx) {
        return 0;
    }
    if (wait_draft_sync(ctx) != 0) {
        return -1;
    }
    if (wait_draft_prefill(ctx) != 0) {
        return -1;
    }
    free(ctx->sync_tokens);
    ctx->sync_tokens = malloc((size_t) n_tokens * sizeof(int32_t));
    if (!ctx->sync_tokens) {
        return -1;
    }
    memcpy(ctx->sync_tokens, tokens, (size_t) n_tokens * sizeof(int32_t));
    ctx->sync_n = n_tokens;
    ctx->sync_thread_rc = -1;
    if (pthread_create(&ctx->sync_thread, NULL, draft_sync_main, ctx) != 0) {
        free(ctx->sync_tokens);
        ctx->sync_tokens = NULL;
        ctx->sync_n = 0;
        return -1;
    }
    ctx->sync_thread_live = 1;
    return 0;
}

int32_t loom_llama_draft(loom_llama * ctx, int32_t k, int32_t * out, int32_t max_out) {
    int32_t i;
    int32_t n = 0;
    if (!ctx || !out || k <= 0 || max_out <= 0 || !ctx->ready_logits) {
        return -1;
    }
    if (!ctx->draft_ctx) {
        return 0;
    }
    if (wait_draft_sync(ctx) != 0) {
        return -1;
    }
    if (wait_draft_prefill(ctx) != 0) {
        return -1;
    }
    if (k > max_out) {
        k = max_out;
    }
    for (i = 0; i < k; ++i) {
        llama_token token = llama_sampler_sample(ctx->draft_smpl, ctx->draft_ctx, -1);
        out[n++] = token;
        if (decode_tokens(ctx->draft_ctx, ctx->draft_batch, &token, 1, ctx->n_past_draft, 0) != 0) {
            return -1;
        }
        ctx->n_past_draft += 1;
        ctx->last_token = token;
        ctx->draft_last_token = token;
        if (loom_llama_is_eog(ctx, token)) {
            break;
        }
    }
    return n;
}

int32_t loom_llama_verify(
    loom_llama * ctx,
    const int32_t * draft,
    int32_t n_draft,
    int32_t * accepted,
    int32_t max_accepted,
    int32_t * n_accepted_draft)
{
    int32_t i;
    int32_t n_out = 0;
    int32_t matched = 0;
    int32_t n_past0;
    llama_token greedy;
    if (!ctx || !draft || n_draft <= 0 || !accepted || max_accepted <= 0 || !ctx->ready_logits) {
        return -1;
    }

    n_past0 = ctx->n_past_target;
    struct timespec verify_t0, verify_t1;
    clock_gettime(CLOCK_MONOTONIC, &verify_t0);
    greedy = llama_sampler_sample(ctx->target_smpl, ctx->target_ctx, -1);
    if (greedy != draft[0] || n_draft == 1) {
        accepted[n_out++] = greedy;
        if (greedy == draft[0]) {
            matched = 1;
        }
        if (decode_tokens(ctx->target_ctx, ctx->target_batch, &greedy, 1, ctx->n_past_target, 0) != 0) {
            return -1;
        }
        ctx->n_past_target += 1;
        ctx->last_token = greedy;
        if (matched == 1 && n_draft == 1 && n_out < max_accepted && !loom_llama_is_eog(ctx, greedy)) {
            greedy = llama_sampler_sample(ctx->target_smpl, ctx->target_ctx, -1);
            accepted[n_out++] = greedy;
            if (decode_tokens(ctx->target_ctx, ctx->target_batch, &greedy, 1, ctx->n_past_target, 0) != 0) {
                return -1;
            }
            ctx->n_past_target += 1;
            ctx->last_token = greedy;
        }
    } else {
        /* Decode the whole draft in one target pass, then keep the greedy prefix. */
        if (decode_tokens(ctx->target_ctx, ctx->target_batch, draft, n_draft, n_past0, 1) != 0) {
            return -1;
        }
        ctx->n_past_target = n_past0 + n_draft;
        accepted[n_out++] = greedy;
        matched = 1;
        ctx->last_token = greedy;
        if (loom_llama_is_eog(ctx, greedy)) {
            rollback(ctx->target_ctx, n_past0 + 1);
            ctx->n_past_target = n_past0 + 1;
        } else {
            for (i = 1; i < n_draft; ++i) {
                greedy = llama_sampler_sample(ctx->target_smpl, ctx->target_ctx, i - 1);
                if (greedy == draft[i]) {
                    if (n_out >= max_accepted) {
                        break;
                    }
                    accepted[n_out++] = greedy;
                    matched++;
                    ctx->last_token = greedy;
                    if (loom_llama_is_eog(ctx, greedy)) {
                        rollback(ctx->target_ctx, n_past0 + i + 1);
                        ctx->n_past_target = n_past0 + i + 1;
                        break;
                    }
                } else {
                    if (n_out < max_accepted) {
                        accepted[n_out++] = greedy;
                    }
                    rollback(ctx->target_ctx, n_past0 + i);
                    ctx->n_past_target = n_past0 + i;
                    if (decode_tokens(ctx->target_ctx, ctx->target_batch, &greedy, 1, ctx->n_past_target, 0) != 0) {
                        return -1;
                    }
                    ctx->n_past_target += 1;
                    ctx->last_token = greedy;
                    break;
                }
            }
            if (matched == n_draft && n_out < max_accepted && !loom_llama_is_eog(ctx, accepted[n_out - 1])) {
                greedy = llama_sampler_sample(ctx->target_smpl, ctx->target_ctx, n_draft - 1);
                accepted[n_out++] = greedy;
                if (decode_tokens(ctx->target_ctx, ctx->target_batch, &greedy, 1, ctx->n_past_target, 0) != 0) {
                    return -1;
                }
                ctx->n_past_target += 1;
                ctx->last_token = greedy;
            }
        }
    }

    if (n_accepted_draft) {
        *n_accepted_draft = matched;
    }
    clock_gettime(CLOCK_MONOTONIC, &verify_t1);
    ctx->verify_target_ms += (verify_t1.tv_sec - verify_t0.tv_sec) * 1000.0 + (verify_t1.tv_nsec - verify_t0.tv_nsec) / 1e6;
    ctx->ready_logits = 1;
    return n_out;
}

int32_t loom_llama_greedy(loom_llama * ctx, int32_t * token) {
    llama_token sampled;
    if (!ctx || !token || !ctx->ready_logits) {
        return -1;
    }
    sampled = llama_sampler_sample(ctx->target_smpl, ctx->target_ctx, -1);
    *token = sampled;
    if (decode_tokens(ctx->target_ctx, ctx->target_batch, &sampled, 1, ctx->n_past_target, 0) != 0) {
        return -1;
    }
    ctx->n_past_target += 1;
    ctx->last_token = sampled;
    return 0;
}

int32_t loom_llama_is_eog(loom_llama * ctx, int32_t token) {
    const struct llama_vocab * vocab;
    if (!ctx || !ctx->target_model) {
        return 1;
    }
    vocab = llama_model_get_vocab(ctx->target_model);
    return llama_vocab_is_eog(vocab, token) ? 1 : 0;
}

int32_t loom_llama_commit(loom_llama * ctx, const int32_t * tokens, int32_t n_tokens) {
    /* verify/greedy already advanced KV; commit is a no-op for the llama engine. */
    (void) ctx;
    (void) tokens;
    (void) n_tokens;
    return ctx ? 0 : -1;
}

#endif
