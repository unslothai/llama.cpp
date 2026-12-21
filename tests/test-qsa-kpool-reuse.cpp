// SPDX-License-Identifier: AGPL-3.0-only
//
// Decodes a fixed token schedule on a k-pool (qwen4exp QSA / glm5-next) model and prints one hash over every logit.
// Run it with LLAMA_QSA_KPOOL_REUSE unset (on), =0 (off) and =1 (on): the hashes must match (tests/test-qsa-kpool-reuse.sh).
// The schedule covers what the reused k-pool tags see in llama-server: a multi-ubatch prompt, one-token decodes,
// 2-3 token verify batches, a tail removal (pools re-marked from the edited position) and a full clear with a new prompt.
//
// usage: test-qsa-kpool-reuse <model.gguf> [n_steps]

#include "llama.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint64_t fnv(uint64_t h, const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct runner {
    llama_context * ctx;
    int32_t n_vocab;
    llama_batch batch;
    llama_pos pos = 0;
    uint64_t hash = 1469598103934665603ull;
    int n_decode = 0;

    // decodes toks at pos.., hashes the logits of every row, returns the argmax of the last row or -1 on failure
    int32_t decode(const std::vector<llama_token> & toks) {
        batch.n_tokens = 0;
        for (size_t i = 0; i < toks.size(); ++i) {
            const int j = batch.n_tokens++;
            batch.token[j]     = toks[i];
            batch.pos[j]       = pos + (llama_pos) i;
            batch.n_seq_id[j]  = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j]    = 1;
        }
        if (llama_decode(ctx, batch) != 0) {
            return -1;
        }
        n_decode++;
        pos += (llama_pos) toks.size();
        int32_t best = 0;
        for (int j = 0; j < batch.n_tokens; ++j) {
            const float * l = llama_get_logits_ith(ctx, j);
            hash = fnv(hash, l, sizeof(float)*n_vocab);
            best = 0;
            for (int32_t t = 1; t < n_vocab; ++t) {
                if (l[t] > l[best]) {
                    best = t;
                }
            }
        }
        return best;
    }
};

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [n_steps]\n", argv[0]);
        return 2;
    }
    const int n_steps = argc > 2 ? atoi(argv[2]) : 60;

    llama_backend_init();

    // a top-k of 8 keys (2 pools) instead of the tiny model's 131072, so the selection really depends on the pooled keys
    std::vector<llama_model_kv_override> kvo(2);
    snprintf(kvo[0].key, sizeof(kvo[0].key), "qwen4exp.attention.indexer.top_k");
    kvo[0].tag     = LLAMA_KV_OVERRIDE_TYPE_INT;
    kvo[0].val_i64 = 8;
    kvo[1].key[0]  = 0;

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    if (getenv("KPOOL_TEST_NO_OVERRIDE") == nullptr) {
        mp.kv_overrides = kvo.data();
    }
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 256;
    cp.n_batch         = 128;
    cp.n_ubatch        = 32; // the 90-token prompt runs as 3 ubatches of one batch context
    cp.n_seq_max       = 1;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "failed to create the context\n");
        return 1;
    }

    runner r { ctx, llama_vocab_n_tokens(llama_model_get_vocab(model)), llama_batch_init(128, 0, 1) };

    uint32_t rng = 12345;
    auto next_rand = [&]() { rng = rng*1664525u + 1013904223u; return (llama_token) ((rng >> 8) % (uint32_t) r.n_vocab); };

    for (int round = 0; round < 2; ++round) {
        std::vector<llama_token> prompt(round == 0 ? 90 : 37);
        for (auto & t : prompt) {
            t = next_rand();
        }
        llama_token tok = r.decode(prompt);
        if (tok < 0) {
            fprintf(stderr, "prompt decode failed\n");
            return 1;
        }
        for (int s = 0; s < n_steps; ++s) {
            std::vector<llama_token> toks = { tok };
            // a verify batch every 4th step: the greedy token plus 1-2 fixed guesses
            if (s % 4 == 3) {
                toks.push_back(next_rand());
                if (s % 8 == 7) {
                    toks.push_back(next_rand());
                }
            }
            tok = r.decode(toks);
            if (tok < 0) {
                fprintf(stderr, "decode failed at step %d\n", s);
                return 1;
            }
            // drop the last token of some verify batches, re-pooling from the edited position on the next decode
            if (s % 8 == 3 && llama_memory_seq_rm(llama_get_memory(ctx), 0, r.pos - 1, -1)) {
                r.pos -= 1;
            }
        }
        // a new conversation on the same context: every pool goes stale
        llama_memory_clear(llama_get_memory(ctx), true);
        r.pos = 0;
    }

    printf("kpool-reuse-test: n_decode=%d hash=%016" PRIx64 "\n", r.n_decode, r.hash);

    llama_batch_free(r.batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
