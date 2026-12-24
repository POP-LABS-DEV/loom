#ifndef LOOM_LLAMA_H
#define LOOM_LLAMA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_llama loom_llama;

typedef struct loom_llama_config {
    const char * llama_lib_dir;
    const char * ggml_backend_dir;
    const char * xdna_backend;
    const char * target_model;
    const char * draft_model;
    const char * target_device;
    const char * draft_device;
    uint32_t n_ctx;
    int32_t n_gpu_layers;
} loom_llama_config;

loom_llama * loom_llama_open(const loom_llama_config * cfg, char * err, size_t err_len);
void loom_llama_close(loom_llama * ctx);

int32_t loom_llama_tokenize(
    loom_llama * ctx,
    const char * text,
    int32_t * tokens,
    int32_t max_tokens,
    int32_t add_special);

int32_t loom_llama_detokenize(
    loom_llama * ctx,
    const int32_t * tokens,
    int32_t n_tokens,
    char * text,
    int32_t text_len);

int32_t loom_llama_apply_chat(
    loom_llama * ctx,
    const char ** roles,
    const char ** contents,
    int32_t n_msg,
    char * buf,
    int32_t buf_len);

int32_t loom_llama_reset(loom_llama * ctx);
int32_t loom_llama_prefill(loom_llama * ctx, const int32_t * tokens, int32_t n_tokens, int32_t with_draft);
int32_t loom_llama_sync_draft(loom_llama * ctx, const int32_t * tokens, int32_t n_tokens);
int32_t loom_llama_draft(loom_llama * ctx, int32_t k, int32_t * out, int32_t max_out);
int32_t loom_llama_verify(
    loom_llama * ctx,
    const int32_t * draft,
    int32_t n_draft,
    int32_t * accepted,
    int32_t max_accepted,
    int32_t * n_accepted_draft);
int32_t loom_llama_greedy(loom_llama * ctx, int32_t * token);
int32_t loom_llama_is_eog(loom_llama * ctx, int32_t token);
int32_t loom_llama_commit(loom_llama * ctx, const int32_t * tokens, int32_t n_tokens);

#ifdef __cplusplus
}
#endif

#endif
