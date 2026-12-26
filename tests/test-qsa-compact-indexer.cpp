// SPDX-License-Identifier: AGPL-3.0-only
//
// Decodes a fixed token schedule on a qwen4exp (QSA) model and prints one hash over the logits of every token.
// Run it with LLAMA_QSA_COMPACT_INDEXER unset (off) and =1 (on): the hashes must match (tests/test-qsa-compact-indexer.sh).
// The schedule is long enough that, with the switch on, the indexer scoring runs in chunks (the I32 pool range mask, the
// chunked score / top-k / selection and their concat), first for one sequence, then for two sequences of a unified
// cache in the same ubatches (each token's visible pool range starts at its own sequence's first pool).
//
// usage: test-qsa-compact-indexer <model.gguf> [n_prompt]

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
    uint64_t hash = 1469598103934665603ull;
    int n_decode = 0;
    std::vector<int> last = {}; // batch row of the last token of each sequence

    // one batch: n tokens of each listed sequence from pos[s]; hashes the logits of every token
    bool decode(const std::vector<int> & seqs, std::vector<llama_pos> & pos, const std::vector<std::vector<llama_token>> & toks) {
        batch.n_tokens = 0;
        last.assign(seqs.size(), 0);
        for (size_t k = 0; k < seqs.size(); ++k) {
            for (size_t i = 0; i < toks[k].size(); ++i) {
                const int j = batch.n_tokens++;
                batch.token[j]     = toks[k][i];
                batch.pos[j]       = pos[k] + (llama_pos) i;
                batch.n_seq_id[j]  = 1;
                batch.seq_id[j][0] = seqs[k];
                batch.logits[j]    = 1;
                last[k] = j;
            }
        }
        if (llama_decode(ctx, batch) != 0) {
            return false;
        }
        n_decode++;
        for (size_t k = 0; k < seqs.size(); ++k) {
            pos[k] += (llama_pos) toks[k].size();
        }
        for (int j = 0; j < batch.n_tokens; ++j) {
            hash = fnv(hash, llama_get_logits_ith(ctx, j), sizeof(float)*n_vocab);
        }
        return true;
    }

    llama_token argmax(int j) const {
        const float * l = llama_get_logits_ith(ctx, j);
        llama_token best = 0;
        for (int32_t t = 1; t < n_vocab; ++t) {
            if (l[t] > l[best]) {
                best = t;
            }
        }
        return best;
    }
};

static uint32_t case_n_ubatch = 0; // 0: the default of run_case

static bool run_case(llama_model * model, int n_seq, int n_prompt, uint64_t & hash, int & n_decode) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 16384;
    cp.n_batch         = 2048;
    cp.n_ubatch        = 2048;
    if (case_n_ubatch) {
        cp.n_ubatch = case_n_ubatch;
    }
    cp.n_seq_max       = n_seq;
    cp.kv_unified      = true;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "failed to create the context\n");
        return false;
    }

    runner r { ctx, llama_vocab_n_tokens(llama_model_get_vocab(model)), llama_batch_init(cp.n_batch, 0, 1) };
    r.hash = hash;

    uint32_t rng = 12345u + (uint32_t) n_seq;
    auto next_rand = [&]() { rng = rng*1664525u + 1013904223u; return (llama_token) ((rng >> 8) % (uint32_t) r.n_vocab); };

    std::vector<int>       seqs(n_seq);
    std::vector<llama_pos> pos(n_seq, 0);
    for (int s = 0; s < n_seq; ++s) {
        seqs[s] = s;
    }

    // the prompts in batches of n_batch tokens, the sequences side by side in every batch
    const int per_batch = cp.n_batch / n_seq;
    for (int done = 0; done < n_prompt; done += per_batch) {
        const int n = std::min(per_batch, n_prompt - done);
        std::vector<std::vector<llama_token>> toks(n_seq, std::vector<llama_token>(n));
        for (auto & t : toks) {
            for (auto & x : t) {
                x = next_rand();
            }
        }
        if (!r.decode(seqs, pos, toks)) {
            fprintf(stderr, "prompt decode failed at %d\n", done);
            return false;
        }
    }

    // greedy decode, one token per sequence per batch
    for (int step = 0; step < 16; ++step) {
        std::vector<std::vector<llama_token>> toks(n_seq);
        for (int s = 0; s < n_seq; ++s) {
            toks[s] = { r.argmax(r.last[s]) };
        }
        if (!r.decode(seqs, pos, toks)) {
            fprintf(stderr, "decode failed at step %d\n", step);
            return false;
        }
    }

    hash      = r.hash;
    n_decode += r.n_decode;

    llama_batch_free(r.batch);
    llama_free(ctx);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [n_prompt]\n", argv[0]);
        return 2;
    }
    const int n_prompt = argc > 2 ? atoi(argv[2]) : 12288;

    llama_backend_init();

    // a top-k of 32 keys instead of the tiny model's default, so the selection really depends on the scores
    std::vector<llama_model_kv_override> kvo(2);
    snprintf(kvo[0].key, sizeof(kvo[0].key), "qwen4exp.attention.indexer.top_k");
    kvo[0].tag     = LLAMA_KV_OVERRIDE_TYPE_INT;
    kvo[0].val_i64 = 32;
    kvo[1].key[0]  = 0;

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.kv_overrides = kvo.data();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }

    uint64_t hash     = 1469598103934665603ull;
    int      n_decode = 0;
    // one sequence with the whole prompt, then two sequences sharing every ubatch of a unified cache
    if (!run_case(model, 1, n_prompt, hash, n_decode) || !run_case(model, 2, n_prompt / 2, hash, n_decode)) {
        return 1;
    }

    // all-fit case: with the GGUF's own top-k every visible block fits, so a short prompt and its decode take the QSA all-fit
    // bypass (LLAMA_QSA_ALLFIT_BYPASS, default on). LLAMA_QSA_COMPACT_INDEXER=1 must keep that graph: the scored graph rounds
    // differently, which changed the greedy text on a 4090
    {
        llama_model_params mp_fit = llama_model_default_params();
        // on a GPU build the whole model is offloaded, so the device all-fit graph runs; 16-token ubatches keep every
        // prompt ubatch under LLAMA_QSA_ALLFIT_MAX_TOKENS (32), so the prompt takes all-fit too, not only the decode
        mp_fit.n_gpu_layers = llama_supports_gpu_offload() ? 999 : 0;
        llama_model * model_fit = llama_model_load_from_file(argv[1], mp_fit);
        case_n_ubatch = 16;
        if (!model_fit || !run_case(model_fit, 1, 256, hash, n_decode)) {
            return 1;
        }
        case_n_ubatch = 0;
        llama_model_free(model_fit);
    }

    printf("qsa-compact-indexer-test: n_decode=%d hash=%016" PRIx64 "\n", n_decode, hash);

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
