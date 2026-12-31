// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

// the argmax path of common_sampler_sample picks the chain's token and leaves the logits row unchanged; LLAMA_SAMPLE_GREEDY_FAST / _PENALTY=0 are honoured

#include "common.h"
#include "sampling.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static llama_model   * g_model   = nullptr;
static llama_context * g_ctx     = nullptr;
static int32_t         g_n_vocab = 0;
static int             g_fail    = 0;
static int             g_n_fast  = 0;

static bool g_env_fast = true;
static bool g_env_guard = true; // LLAMA_SERVER_NONFINITE_GUARD: the greedy argmax marks NaN rows
static bool g_env_pen  = true;

static bool env_on(const char * name) {
    const char * e = getenv(name);
    return e == nullptr || atoi(e) != 0;
}

static bool expect_fast(bool penalized) {
    return g_env_fast && (!penalized || g_env_pen);
}

static void check(const char * name, bool ok) {
    printf("%-70s %s\n", name, ok ? "OK" : "FAIL");
    if (!ok) {
        g_fail = 1;
    }
}

// one decode per context; the row stays valid until the next decode, and every case overwrites it
static float * decode_row(llama_context * ctx) {
    static llama_context * decoded = nullptr;
    if (ctx == decoded) {
        return llama_get_logits_ith(ctx, -1);
    }
    decoded = ctx;
    llama_memory_clear(llama_get_memory(ctx), true);
    common_batch batch = common_batch_get_one(ctx, llama_tokens{ 0 });
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        fprintf(stderr, "decode failed\n");
        exit(1);
    }
    return llama_get_logits_ith(ctx, -1);
}

static float * decode_row() {
    return decode_row(g_ctx);
}

static llama_token chain_token(common_sampler * s, const float * lg) {
    std::vector<llama_token_data> cur(g_n_vocab);
    for (llama_token i = 0; i < g_n_vocab; ++i) {
        cur[i] = llama_token_data{i, lg[i], 0.0f};
    }
    llama_token_data_array arr = { cur.data(), cur.size(), -1, false };
    llama_sampler_apply(common_sampler_get(s), &arr);
    return arr.data[arr.selected].id;
}

static bool took_argmax(common_sampler * s, uint64_t n_before) {
    return common_sampler_n_argmax(s) != n_before;
}

static bool sample_and_compare(common_sampler * s, float * lg, bool exp_fast, llama_token * out = nullptr, llama_context * ctx = nullptr) {
    ctx = ctx ? ctx : g_ctx;
    std::vector<float> saved(lg, lg + g_n_vocab);
    const llama_token ref = chain_token(s, lg);
    const uint64_t n_before = common_sampler_n_argmax(s);
    const llama_token got = common_sampler_sample(s, ctx, -1);
    const bool fast = took_argmax(s, n_before);
    const bool same_row = memcmp(saved.data(), llama_get_logits_ith(ctx, -1), g_n_vocab*sizeof(float)) == 0;
    g_n_fast += fast ? 1 : 0;
    if (out) {
        *out = got;
    }
    if (got != ref || !same_row || fast != exp_fast) {
        printf("  mismatch: got %d chain %d row %s fast %d (expected %d)\n", got, ref, same_row ? "same" : "changed", fast, exp_fast);
        return false;
    }
    return true;
}

static void fill(float * lg, std::vector<std::pair<llama_token, float>> vals) {
    for (int32_t i = 0; i < g_n_vocab; ++i) {
        lg[i] = -20.0f;
    }
    for (const auto & v : vals) {
        lg[v.first] = v.second;
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]);
        return 1;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    g_env_fast = env_on("LLAMA_SAMPLE_GREEDY_FAST");
    g_env_pen  = env_on("LLAMA_SAMPLE_GREEDY_PENALTY");
    g_env_guard = env_on("LLAMA_SERVER_NONFINITE_GUARD");
    printf("LLAMA_SAMPLE_GREEDY_FAST=%d LLAMA_SAMPLE_GREEDY_PENALTY=%d\n", g_env_fast, g_env_pen);
    printf("LLAMA_SERVER_NONFINITE_GUARD=%d\n", g_env_guard);

    llama_backend_init();
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    g_model = llama_model_load_from_file(argv[1], mparams);
    if (g_model == nullptr) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }
    auto cparams = llama_context_default_params();
    cparams.n_ctx   = 64;
    cparams.n_batch = 64;
    g_ctx = llama_init_from_model(g_model, cparams);
    const llama_vocab * vocab = llama_model_get_vocab(g_model);
    g_n_vocab = llama_vocab_n_tokens(vocab);
    if (g_ctx == nullptr || g_n_vocab < 100) {
        fprintf(stderr, "need a context and a vocabulary of at least 100 tokens\n");
        return 1;
    }

    const llama_token A = 50;
    const llama_token B = 70;

    {
        common_params_sampling sp;
        sp.temp = 0.0f;
        common_sampler * s = common_sampler_init(g_model, sp);
        float * lg = decode_row();
        fill(lg, {{A, 3.0f}, {B, 8.0f}});
        llama_token t = -1;
        check("greedy, default chain", sample_and_compare(s, lg, expect_fast(false), &t) && t == B);
        common_sampler_free(s);

        common_params_sampling sk;
        sk.temp     = 0.7f;
        sk.top_k    = 1;
        sk.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE, COMMON_SAMPLER_TYPE_TOP_K };
        s = common_sampler_init(g_model, sk);
        lg = decode_row();
        fill(lg, {{A, 9.0f}, {B, 8.0f}});
        check("greedy, top_k = 1 last", sample_and_compare(s, lg, expect_fast(false), &t) && t == A);
        common_sampler_free(s);
    }

    {
        common_params_sampling sp;
        sp.temp     = 0.0f;
        sp.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
        common_sampler * s = common_sampler_init(g_model, sp);
        float * lg = decode_row();
        fill(lg, {{B, 5.0f}, {A, 5.0f}});
        llama_token t = -1;
        check("tie between raw logits", sample_and_compare(s, lg, expect_fast(false), &t) && t == A);
        common_sampler_free(s);

        common_params_sampling sb;
        sb.temp     = 0.0f;
        sb.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
        sb.logit_bias.push_back({B, 2.0f});
        s = common_sampler_init(g_model, sb);
        lg = decode_row();
        fill(lg, {{A, 5.0f}, {B, 3.0f}, {A + 1, 5.0f}});
        check("tie between a raw and a biased logit", sample_and_compare(s, lg, expect_fast(false), &t) && t == A);
        fill(lg, {{A, 4.0f}, {B, 3.0f}});
        check("biased token above the raw maximum", sample_and_compare(s, lg, expect_fast(false), &t) && t == B);
        common_sampler_free(s);
    }

    {
        const llama_token eos = llama_vocab_eos(vocab);
        if (eos >= 0 && eos < g_n_vocab) {
            common_params_sampling sp;
            sp.temp = 0.0f;
            sp.logit_bias.push_back({eos, -INFINITY});
            common_sampler * s = common_sampler_init(g_model, sp);
            float * lg = decode_row();
            fill(lg, {{eos, 50.0f}, {A, 1.0f}});
            llama_token t = -1;
            check("ignore_eos style ban of the EOS token", sample_and_compare(s, lg, expect_fast(false), &t) && t == A);
            common_sampler_free(s);
        } else {
            printf("no EOS token in the vocabulary, ignore_eos case skipped\n");
        }
    }

    {
        common_params_sampling sp;
        sp.temp           = 0.0f;
        sp.penalty_repeat = 2.0f;
        sp.penalty_last_n = 64;
        sp.logit_bias.push_back({A, 10.0f});
        common_sampler * s = common_sampler_init(g_model, sp);
        common_sampler_accept(s, A, false);
        float * lg = decode_row();
        fill(lg, {{A, 10.0f}, {B, 8.0f}});
        llama_token t1 = -1, t2 = -1;
        const bool ok1 = sample_and_compare(s, lg, expect_fast(true), &t1);
        const bool ok2 = sample_and_compare(s, lg, expect_fast(true), &t2);
        check("biased token in the penalties window", ok1 && ok2 && t1 == A && t2 == A);
        common_sampler_free(s);
    }

    {
        bool ok = true;
        for (int tr = 0; tr < 64; ++tr) {
            common_params_sampling sp;
            sp.temp           = 0.0f;
            sp.penalty_repeat = 1.1f;
            sp.penalty_last_n = 64;
            const llama_token E = 1 + tr % 40;
            sp.logit_bias.push_back({E, -INFINITY});
            common_sampler * s = common_sampler_init(g_model, sp);
            unsigned x = 12345u + 977u*tr;
            for (int k = 0; k < 64; ++k) {
                x = x*1103515245u + 12345u;
                common_sampler_accept(s, k == tr ? E : (llama_token) (42 + (x >> 8) % 58), false);
            }
            float * lg = decode_row();
            fill(lg, {{E, 9.0f}, {B, 4.5f}});
            llama_token t = -1;
            ok = sample_and_compare(s, lg, expect_fast(true), &t) && t != E && ok;
            common_sampler_free(s);
        }
        check("-inf biased token in the penalties window", ok);
    }

    {
        common_params_sampling sp;
        sp.temp           = 0.0f;
        sp.penalty_repeat = 1.1f;
        sp.penalty_last_n = 64;
        for (int k = 0; k < 20; ++k) {
            sp.logit_bias.push_back({80 + k, -INFINITY});
        }
        common_sampler * s = common_sampler_init(g_model, sp);
        for (int k = 0; k < 20; ++k) {
            common_sampler_accept(s, 80 + k, false);
        }
        float * lg = decode_row();
        fill(lg, {{85, 9.0f}, {B, 4.5f}});
        llama_token t = -1;
        check("banned tokens in the penalties window", sample_and_compare(s, lg, expect_fast(true), &t) && t == B);
        common_sampler_free(s);
    }

    // common_sampler_reset clears the penalties window of the argmax with the chain's: 10 / 2 = 5 < 8 before, 10 > 8 after
    {
        common_params_sampling sp;
        sp.temp           = 0.0f;
        sp.penalty_repeat = 2.0f;
        sp.penalty_last_n = 64;
        common_sampler * s = common_sampler_init(g_model, sp);
        common_sampler_accept(s, A, true);
        float * lg = decode_row();
        fill(lg, {{A, 10.0f}, {B, 8.0f}});
        llama_token t1 = -1, t2 = -1;
        const bool ok1 = sample_and_compare(s, lg, expect_fast(true), &t1);
        common_sampler_reset(s);
        const bool ok2 = sample_and_compare(s, lg, expect_fast(true), &t2);
        check("penalties window after common_sampler_reset", ok1 && ok2 && t1 == B && t2 == A);
        common_sampler_free(s);
    }

    {
        common_params params;
        params.model.path             = argv[1];
        params.n_gpu_layers           = 0;
        params.n_ctx                  = 64;
        params.n_batch                = 64;
        params.warmup                 = false;
        params.cpuparams.n_threads       = 2;
        params.cpuparams_batch.n_threads = 2;
        params.sampling.temp          = 0.0f;
        params.sampling.penalty_repeat = 2.0f;
        params.sampling.penalty_last_n = 64;
        common_init_result_ptr res = common_init_from_params(params);
        if (res == nullptr || res->context() == nullptr || res->sampler(0) == nullptr) {
            check("common_init_from_params", false);
        } else {
            common_sampler * s = res->sampler(0);
            common_sampler_accept(s, A, true);
            res->reset_samplers();
            float * lg = decode_row(res->context());
            fill(lg, {{A, 10.0f}, {B, 8.0f}});
            llama_token t = -1;
            check("penalties window after reset_samplers", sample_and_compare(s, lg, expect_fast(true), &t, res->context()) && t == A);
        }
    }

    {
        common_params_sampling sp;
        sp.temp           = 0.0f;
        sp.penalty_repeat = 2.0f;
        sp.penalty_last_n = 64;
        sp.samplers       = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };
        common_sampler * s = common_sampler_init(g_model, sp);
        common_sampler_accept(s, A, false);
        float * lg = decode_row();
        fill(lg, {{A, 10.0f}, {B, 8.0f}});
        llama_token t = -1;
        check("penalty parameters without a penalties stage", sample_and_compare(s, lg, expect_fast(false), &t) && t == A);
        common_sampler_free(s);
    }

    // temperature before the penalties: the chain subtracts the penalty from logit / T, so the full chain runs
    {
        common_params_sampling sp;
        sp.temp           = 0.5f;
        sp.top_k          = 1;
        sp.penalty_freq   = 3.0f;
        sp.penalty_last_n = 64;
        sp.samplers       = { COMMON_SAMPLER_TYPE_TEMPERATURE, COMMON_SAMPLER_TYPE_PENALTIES, COMMON_SAMPLER_TYPE_TOP_K };
        common_sampler * s = common_sampler_init(g_model, sp);
        common_sampler_accept(s, A, false);
        float * lg = decode_row();
        fill(lg, {{A, 10.0f}, {B, 8.0f}});
        llama_token t = -1;
        check("temperature before the penalties stage", sample_and_compare(s, lg, false, &t) && t == A);
        common_sampler_free(s);
    }

    // two penalties stages apply twice, so the full chain runs: 10 - 2*1.5 = 7 < 8
    {
        common_params_sampling sp;
        sp.temp            = 0.0f;
        sp.penalty_present = 1.5f;
        sp.penalty_last_n  = 64;
        sp.samplers        = { COMMON_SAMPLER_TYPE_PENALTIES, COMMON_SAMPLER_TYPE_PENALTIES, COMMON_SAMPLER_TYPE_TEMPERATURE };
        common_sampler * s = common_sampler_init(g_model, sp);
        common_sampler_accept(s, A, false);
        float * lg = decode_row();
        fill(lg, {{A, 10.0f}, {B, 8.0f}});
        llama_token t = -1;
        check("two penalties stages", sample_and_compare(s, lg, false, &t) && t == B);
        common_sampler_free(s);
    }

    // not greedy, or a sampler that can drop the highest logit: the full chain runs
    {
        common_params_sampling sp;
        sp.temp = 0.8f;
        common_sampler * s = common_sampler_init(g_model, sp);
        float * lg = decode_row();
        fill(lg, {{A, 10.0f}, {B, 8.0f}});
        common_sampler_sample(s, g_ctx, -1);
        check("sampling at temperature 0.8 runs the chain", common_sampler_n_argmax(s) == 0);
        common_sampler_free(s);

        common_params_sampling sx;
        sx.temp            = 0.0f;
        sx.xtc_probability = 0.5f;
        s = common_sampler_init(g_model, sx);
        lg = decode_row();
        fill(lg, {{A, 10.0f}, {B, 8.0f}});
        common_sampler_sample(s, g_ctx, -1);
        check("an active XTC stage runs the chain", common_sampler_n_argmax(s) == 0);
        common_sampler_free(s);
    }

    // random rows, biases (duplicates, out of range ids, -inf) and penalty windows, in the default chain and others
    {
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 3.0f);
        const std::vector<std::vector<common_sampler_type>> orders = {
            common_params_sampling().samplers,
            { COMMON_SAMPLER_TYPE_PENALTIES, COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_TEMPERATURE },
            { COMMON_SAMPLER_TYPE_TEMPERATURE },
            { COMMON_SAMPLER_TYPE_MIN_P, COMMON_SAMPLER_TYPE_TEMPERATURE },
        };
        int n_cases = 0;
        bool ok = true;
        for (int it = 0; it < 400; ++it) {
            common_params_sampling sp;
            sp.temp            = 0.0f;
            sp.samplers        = orders[it % orders.size()];
            sp.penalty_last_n  = 1 + (int) (rng() % 64);
            sp.penalty_repeat  = (it / 4) % 3 == 0 ? 1.0f : 1.0f + 0.05f * (float) (rng() % 20);
            sp.penalty_freq    = (it / 4) % 5 == 1 ? 0.1f * (float) (rng() % 10) : 0.0f;
            sp.penalty_present = (it / 4) % 7 == 2 ? 0.25f * (float) (rng() % 8) : 0.0f;
            const int n_bias = (int) (rng() % 12);
            for (int k = 0; k < n_bias; ++k) {
                const llama_token t = (llama_token) (rng() % (g_n_vocab + 8)) - 4; // a few ids outside the vocabulary
                const float b = rng() % 5 == 0 ? -INFINITY : nd(rng);
                sp.logit_bias.push_back({t, b});
                if (rng() % 4 == 0) {
                    sp.logit_bias.push_back({t, nd(rng)}); // a second bias on the same token
                }
            }
            const bool has_pen_stage = std::find(sp.samplers.begin(), sp.samplers.end(), COMMON_SAMPLER_TYPE_PENALTIES) != sp.samplers.end();
            const bool penalized = has_pen_stage && (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
            common_sampler * s = common_sampler_init(g_model, sp);
            const int n_acc = (int) (rng() % 100);
            for (int k = 0; k < n_acc; ++k) {
                common_sampler_accept(s, (llama_token) (rng() % 64), false);
            }
            float * lg = decode_row();
            for (int32_t i = 0; i < g_n_vocab; ++i) {
                lg[i] = nd(rng);
            }
            // the penalized tokens near the top, so that the penalties and biases decide
            for (int k = 0; k < 8; ++k) {
                lg[rng() % 64] = 12.0f + nd(rng) * 0.1f;
            }
            ok = sample_and_compare(s, lg, expect_fast(penalized)) && ok;
            n_cases++;
            common_sampler_free(s);
        }
        printf("  %d random cases\n", n_cases);
        check("random rows, biases and penalty windows", ok);
    }

    // a NaN logit among finite ones (a broken forward pass): the argmax skips it and returns the finite maximum, and the
    // chosen candidate carries a NaN logit so that the caller (llama-server) can tell; a huge but finite logit is valid
    // (LLAMA_SAMPLE_GREEDY_FAST=0: the chain runs, and its truncating stages may drop the NaN from the candidates)
    {
        // the argmax path marks the row unless LLAMA_SERVER_NONFINITE_GUARD=0; the chain (LLAMA_SAMPLE_GREEDY_FAST=0) may drop the NaN
        const auto marked_ok = [](bool has) { return !g_env_fast || has == g_env_guard; };
        const auto cand_has_nan = [](common_sampler * s) {
            const llama_token_data_array * c = common_sampler_get_candidates(s, false);
            for (size_t i = 0; c && i < c->size; ++i) {
                if (std::isnan(c->data[i].logit)) {
                    return true;
                }
            }
            return false;
        };
        common_params_sampling sp;
        sp.temp = 0.0f;
        common_sampler * s = common_sampler_init(g_model, sp);
        float * lg = decode_row();
        fill(lg, {{A, 3.0f}, {B, 8.0f}});
        lg[7] = NAN;               // in the first 16-lane block
        lg[g_n_vocab - 1] = NAN;   // in the scalar tail of the last block
        llama_token t = common_sampler_sample(s, g_ctx, -1);
        check("greedy over a row with NaN logits picks the finite maximum", t == B);
        check("greedy over a row with NaN logits marks the chosen candidate", marked_ok(cand_has_nan(s)));

        lg = decode_row();
        fill(lg, {{A, 3.0f}, {B, 8.0f}});
        lg[g_n_vocab/2 + 3] = NAN; // only one NaN, in the middle
        t = common_sampler_sample(s, g_ctx, -1);
        check("one NaN logit is seen", t == B && marked_ok(cand_has_nan(s)));

        lg = decode_row();
        fill(lg, {{A, 3e38f}, {B, 8.0f}});
        t = common_sampler_sample(s, g_ctx, -1);
        check("a huge finite logit is a valid maximum", t == A && !cand_has_nan(s));
        common_sampler_free(s);

        // the penalties / biases path: a NaN on a penalized token is seen as well
        common_params_sampling sb;
        sb.temp = 0.0f;
        sb.logit_bias.push_back({A, 1.0f});
        s = common_sampler_init(g_model, sb);
        lg = decode_row();
        fill(lg, {{B, 8.0f}});
        lg[A] = NAN;
        t = common_sampler_sample(s, g_ctx, -1);
        check("a NaN logit on a biased token is seen", t == B && marked_ok(cand_has_nan(s)));
        common_sampler_free(s);
    }

    // engagement: the argmax path ran (and did not with LLAMA_SAMPLE_GREEDY_FAST=0)
    printf("argmax path taken for %d samples\n", g_n_fast);
    check("argmax path engagement", g_env_fast ? g_n_fast > 0 : g_n_fast == 0);

    llama_free(g_ctx);
    llama_model_free(g_model);
    llama_backend_free();
    return g_fail;
}
