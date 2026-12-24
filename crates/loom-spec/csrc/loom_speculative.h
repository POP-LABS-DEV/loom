#ifndef LOOM_SPECULATIVE_H
#define LOOM_SPECULATIVE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_speculative loom_speculative;

typedef struct loom_speculative_config {
    const char * llama_lib_dir;
    const char * ggml_backend_dir;
    const char * target_model;
    const char * draft_model;
    const char * target_device;
    const char * draft_device;
    const char * profile;
    uint32_t n_ctx;
    int32_t n_gpu_layers;
    int32_t n_draft_max;
} loom_speculative_config;

loom_speculative * loom_speculative_open(const loom_speculative_config * cfg, char * err, size_t err_len);
void loom_speculative_close(loom_speculative * ctx);

int32_t loom_speculative_tokenize(
    loom_speculative * ctx,
    const char * text,
    int32_t * tokens,
    int32_t max_tokens,
    int32_t add_special);

int32_t loom_speculative_detokenize(
    loom_speculative * ctx,
    const int32_t * tokens,
    int32_t n_tokens,
    char * text,
    int32_t text_len);

int32_t loom_speculative_apply_chat(
    loom_speculative * ctx,
    const char ** roles,
    const char ** contents,
    int32_t n_msg,
    char * buf,
    int32_t buf_len);

int32_t loom_speculative_reset(loom_speculative * ctx);
int32_t loom_speculative_prefill(loom_speculative * ctx, const int32_t * tokens, int32_t n_tokens, int32_t with_draft);
int32_t loom_speculative_sync_draft(loom_speculative * ctx, const int32_t * tokens, int32_t n_tokens);
int32_t loom_speculative_draft(loom_speculative * ctx, int32_t k, int32_t * out, int32_t max_out);
int32_t loom_speculative_verify(
    loom_speculative * ctx,
    const int32_t * draft,
    int32_t n_draft,
    int32_t * accepted,
    int32_t max_accepted,
    int32_t * n_accepted_draft);
int32_t loom_speculative_greedy(loom_speculative * ctx, int32_t * token);
int32_t loom_speculative_is_eog(loom_speculative * ctx, int32_t token);
int32_t loom_speculative_commit(loom_speculative * ctx, const int32_t * tokens, int32_t n_tokens);

#ifdef __cplusplus
}
#endif

#endif
