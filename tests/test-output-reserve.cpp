// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

// The host output buffers with backend samplers attached, for the batches of a server that drafts:
//  - a sampler that returns only its token (the device argmax of llama-server) needs no rows for logits, probabilities and
//    candidates, and the first verified draft does not allocate anything
//  - a sampler that returns logits and candidates gets them, with the values of the raw logits
// With "off" (LLAMA_OUTPUT_LAZY=0 LLAMA_OUTPUT_RESERVE_SEQ=0) the values are the same and the buffer grows at the draft.

#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-context.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

static int g_fail = 0;

static void check(bool ok, const char * what) {
    printf("%-90s %s\n", what, ok ? "OK" : "FAIL");
    g_fail += !ok;
}

// greedy on the device, only the token goes back (as common_gpu_argmax_init, which refuses the CPU)
static llama_sampler_i g_token_only_i;

static llama_sampler * token_only_init() {
    llama_sampler * greedy = llama_sampler_init_greedy();
    static const llama_sampler_i * base = greedy->iface;
    g_token_only_i = *base;
    g_token_only_i.clone = nullptr;
    g_token_only_i.backend_apply = [](llama_sampler * smpl, ggml_context * ctx, ggml_cgraph * gf, llama_sampler_data * data) {
        base->backend_apply(smpl, ctx, gf, data);
        data->logits = nullptr;
    };
    greedy->iface = &g_token_only_i;
    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, greedy);
    return chain;
}

static llama_context_ptr make_ctx(llama_model * model, uint32_t n_draft) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx                 = 1024;
    cp.n_batch               = 512;
    cp.n_ubatch              = 512;
    cp.n_seq_max             = 4;
    cp.n_threads             = 2;
    cp.n_threads_batch       = 2;
    cp.n_outputs_max         = 4*(1 + n_draft);
    cp.n_outputs_max_per_seq = 1 + n_draft;
    return llama_context_ptr(llama_init_from_model(model, cp));
}

// n tokens at pos0, the last n_out of them with outputs
static bool decode(llama_context * ctx, int32_t pos0, int32_t n, int32_t n_out) {
    llama_batch batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    for (int32_t i = 0; i < n; ++i) {
        batch.token[i]     = (7*(pos0 + i) + 3) % n_vocab;
        batch.pos[i]       = pos0 + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = i >= n - n_out;
    }
    const int ret = llama_decode(ctx, batch);
    llama_synchronize(ctx);
    llama_batch_free(batch);
    return ret == 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.gguf [off]\n", argv[0]);
        return 1;
    }
    const bool on = argc < 3 || strcmp(argv[2], "off") != 0;

    const int32_t n_draft = 64;
    const int32_t n_rows  = n_draft + 1;

    llama_backend_init();
    llama_model_ptr model(llama_model_load_from_file(argv[1], llama_model_default_params()));
    if (!model) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }
    const size_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    // reference: no sampler
    std::vector<float> ref;
    {
        llama_context_ptr ctx = make_ctx(model.get(), n_draft);
        uint32_t n0 = 0, n1 = 0;
        check(decode(ctx.get(), 0, 8, 1), "no sampler: prompt");
        ctx->output_buf_size(&n0);
        check(decode(ctx.get(), 8, n_rows, n_rows), "no sampler: draft");
        ctx->output_buf_size(&n1);
        check((n1 == n0) == on, "no sampler: the draft allocates nothing (off: it grows the buffer)");
        const float * l = llama_get_logits(ctx.get());
        ref.assign(l, l + n_rows*n_vocab);
    }

    std::vector<llama_token> best(n_rows);
    for (int32_t i = 0; i < n_rows; ++i) {
        const float * row = ref.data() + i*n_vocab;
        for (size_t t = 1; t < n_vocab; ++t) {
            if (row[t] > row[best[i]]) {
                best[i] = (llama_token) t;
            }
        }
    }

    // the token-only sampler, active and parked
    for (const bool parked : { false, true }) {
        std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> smpl(token_only_init(), llama_sampler_free);
        llama_context_ptr ctx = make_ctx(model.get(), n_draft);
        check(llama_set_sampler(ctx.get(), 0, smpl.get()), "token only: attached");
        if (parked) {
            check(llama_set_sampler_parked(ctx.get(), 0, true), "token only: parked");
        }
        uint32_t n0 = 0, n1 = 0;
        check(decode(ctx.get(), 0, 8, 1), "token only: prompt");
        ctx->output_buf_size(&n0);
        check(decode(ctx.get(), 8, n_rows, n_rows), "token only: draft");
        const size_t size = ctx->output_buf_size(&n1);
        const size_t want = n_rows*(n_vocab*sizeof(float) + 2*sizeof(llama_token)) + 4096;
        printf("parked %d: buffers %.2f MiB, one row set %.2f MiB, allocations %u -> %u\n",
                parked, size/1024.0/1024.0, want/1024.0/1024.0, n0, n1);
        check((n1 == n0)      == on, "token only: the draft allocates nothing (off: it grows the buffer)");
        check((size <= want) == on, "token only: no rows for logits, probabilities, candidates (off: allocated)");

        bool ok = true;
        for (int32_t i = 0; i < n_rows; ++i) {
            if (parked) {
                ok = ok && llama_get_sampled_token_ith(ctx.get(), i) == LLAMA_TOKEN_NULL &&
                    memcmp(llama_get_logits_ith(ctx.get(), i), ref.data() + i*n_vocab, n_vocab*sizeof(float)) == 0;
            } else {
                const llama_token id = llama_get_sampled_token_ith(ctx.get(), i);
                ok = ok && id >= 0 && ref[i*n_vocab + id] == ref[i*n_vocab + best[i]];
            }
            ok = ok && llama_get_sampled_logits_ith(ctx.get(), i) == nullptr && llama_get_sampled_probs_ith(ctx.get(), i) == nullptr &&
                llama_get_sampled_logits_count_ith(ctx.get(), i) == 0 && llama_get_sampled_probs_count_ith(ctx.get(), i) == 0 &&
                llama_get_sampled_candidates_count_ith(ctx.get(), i) == 0;
        }
        check(ok, parked ? "parked: raw logits of every row" : "active: token of every row");
        llama_set_sampler(ctx.get(), 0, nullptr);
    }

    // a sampler that returns logits and candidates, for one output and then for a draft
    {
        const int32_t k = 5;
        std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> smpl(
                llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
        llama_sampler_chain_add(smpl.get(), llama_sampler_init_top_k(k));
        llama_sampler_chain_add(smpl.get(), llama_sampler_init_dist(1));
        llama_context_ptr ctx = make_ctx(model.get(), n_draft);
        check(llama_set_sampler(ctx.get(), 0, smpl.get()), "top-k + dist: attached");
        check(decode(ctx.get(), 0, 8, 1), "top-k + dist: prompt");
        check(llama_get_sampled_logits_count_ith(ctx.get(), -1) == (uint32_t) k, "top-k + dist: logits of one output");
        check(decode(ctx.get(), 8, n_rows, n_rows), "top-k + dist: draft");
        bool ok = true;
        for (int32_t i = 0; i < n_rows; ++i) {
            const float       * l = llama_get_sampled_logits_ith    (ctx.get(), i);
            const llama_token * c = llama_get_sampled_candidates_ith(ctx.get(), i);
            ok = ok && l && c && llama_get_sampled_logits_count_ith(ctx.get(), i) == (uint32_t) k &&
                llama_get_sampled_candidates_count_ith(ctx.get(), i) == (uint32_t) k;
            for (int32_t j = 0; ok && j < k; ++j) {
                ok = c[j] >= 0 && (size_t) c[j] < n_vocab && l[j] == ref[i*n_vocab + c[j]];
            }
            ok = ok && llama_get_sampled_probs_ith(ctx.get(), i) != nullptr && llama_get_sampled_token_ith(ctx.get(), i) >= 0;
        }
        check(ok, "top-k + dist: logits, candidates, probabilities and token of every row");
        llama_set_sampler(ctx.get(), 0, nullptr);
    }

    printf(g_fail ? "FAIL\n" : "OK\n");
    return g_fail ? 1 : 0;
}
