// SPDX-License-Identifier: AGPL-3.0-only
// Run in fresh processes with LLAMA_Q35_ORDER=0 and =1. Compare the binary files.
// Usage: test-q35-order tiny-q35.gguf output.bin [none|masked|unmasked]
#include "llama.h"
#include "llama-ext.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int hits;
static void log_cb(ggml_log_level level, const char * msg, void *) {
    if (std::strstr(msg, "Qwen35 output-free prompt")) {
        ++hits;
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(msg, stderr);
    }
}

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 4) {
        return 2;
    }
    llama_log_set(log_cb, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    GGML_ASSERT(model);
    auto p = llama_context_default_params();
    p.n_threads = p.n_threads_batch = 1;
    p.n_ctx = 512;
    p.n_batch = 128;
    p.n_ubatch = 64;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = llama_init_from_model(model, p);
    GGML_ASSERT(ctx);
    const char * mode = argc == 4 ? argv[3] : "none";
    const bool masked = std::strcmp(mode, "masked") == 0;
    const bool all = std::strcmp(mode, "unmasked") == 0;
    GGML_ASSERT(masked || all || std::strcmp(mode, "none") == 0);
    llama_set_embeddings_nextn(ctx, masked || all, masked);
    auto * f = std::fopen(argv[2], "wb");
    GGML_ASSERT(f);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    GGML_ASSERT(vocab >= 16);
    auto * b = llama_batch_ext_init(ctx);
    GGML_ASSERT(b);
    int pos = 0;
    for (int n : {128, 65, 1, 1}) {
        llama_batch_ext_clear(b);
        for (int i = 0; i < n; ++i, ++pos) {
            GGML_ASSERT(llama_batch_ext_add_token(b, 0, 3 + (pos*7 + 5) % (vocab - 3)) == i);
            GGML_ASSERT(llama_batch_ext_set_pos(b, i, &pos));
            GGML_ASSERT(llama_batch_ext_set_output_logits(b, i, n != 128 && i == n - 1));
        }
        GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
        llama_synchronize(ctx);
        const size_t size = llama_state_seq_get_size(ctx, 0);
        std::vector<uint8_t> state(size);
        GGML_ASSERT(size > 0 && llama_state_seq_get_data(ctx, state.data(), size, 0) == size);
        GGML_ASSERT(std::fwrite(state.data(), 1, size, f) == size);
        if (n == 128) {
            llama_memory_clear(llama_get_memory(ctx), true);
            GGML_ASSERT(llama_state_seq_set_data(ctx, state.data(), size, 0) == size);
        } else {
            float * logits = llama_get_logits_ith(ctx, -1);
            GGML_ASSERT(logits);
            for (int j = 0; j < vocab; ++j) {
                GGML_ASSERT(std::isfinite(logits[j]));
            }
            GGML_ASSERT(std::fwrite(logits, sizeof(float), vocab, f) == size_t(vocab));
        }
    }
    GGML_ASSERT(std::fclose(f) == 0);
    const char * env = std::getenv("LLAMA_Q35_ORDER");
    const bool enabled = env && std::strcmp(env, "1") == 0 && !all && !masked;
    std::fprintf(stderr, "%s hits=%d\n", mode, hits);
    GGML_ASSERT(enabled ? hits > 0 : hits == 0);
    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
