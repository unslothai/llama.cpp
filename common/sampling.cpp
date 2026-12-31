// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "sampling.h"

#include "common.h"
#include "fit.h"
#include "log.h"
#include "sampling-penalty.h"
#include "reasoning-budget.h"
#include "sampling-nucleus.h"
#include "sampling-grammar-tiles.h"

#include "ggml.h"
#include "../src/llama-ext.h"

#include <atomic>
#include <cstdlib>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>

// the ring buffer works similarly to std::deque, but with a fixed capacity
// TODO: deduplicate with llama-impl.h
template<typename T>
struct ring_buffer {
    ring_buffer(size_t cap) : capacity(cap), data(cap) {}

    T & front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    const T & front() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    T & back() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    const T & back() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    void push_back(const T & value) {
        if (sz == capacity) {
            // advance the start when buffer is full
            first = (first + 1) % capacity;
        } else {
            sz++;
        }
        data[pos] = value;
        pos = (pos + 1) % capacity;
    }

    T pop_front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        T value = data[first];
        first = (first + 1) % capacity;
        sz--;
        return value;
    }

    const T & rat(size_t i) const {
        if (i >= sz) {
            throw std::runtime_error("ring buffer: index out of bounds");
        }
        return data[(first + sz - i - 1) % capacity];
    }

    std::vector<T> to_vector() const {
        std::vector<T> result;
        result.reserve(sz);
        for (size_t i = 0; i < sz; i++) {
            result.push_back(data[(first + i) % capacity]);
        }
        return result;
    }

    void clear() {
        // here only reset the status of the buffer
        sz = 0;
        first = 0;
        pos = 0;
    }

    bool empty() const {
        return sz == 0;
    }

    size_t size() const {
        return sz;
    }

    size_t capacity = 0;
    size_t sz = 0;
    size_t first = 0;
    size_t pos = 0;
    std::vector<T> data;
};

// top-k scan: when the first sampler that changes anything is top_k(k), the full vocabulary path writes one
// llama_token_data per token (n_vocab x 12 bytes) and partial-sorts it, only to keep k entries. Reading the k best logits
// straight from the logits row gives the same array, as long as that array is unambiguous: the k + 1 best values must be
// strictly decreasing (no tie that partial_sort could order differently) and no logit may be NaN. Otherwise the caller
// takes the full path. LLAMA_SAMPLER_TOPK_SCAN=0 disables it.
static bool common_sampler_topk_scan_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_SAMPLER_TOPK_SCAN");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

static std::atomic<uint64_t> g_topk_scan_n_fast{0};
static std::atomic<uint64_t> g_topk_scan_n_full{0};

// fills out with the k best candidates of logits in descending order, as top_k leaves them after the full path;
// tokens with a -INFINITY logit bias (user biases, model suppress tokens) are skipped, the full path never keeps them either
static bool common_sampler_topk_scan(const float * logits, int32_t n_vocab, int32_t k, const std::vector<llama_logit_bias> & bias,
                                     const llama_vocab * vocab, std::vector<llama_token_data> & out) {
    constexpr int32_t K1_MAX = 129;
    const int32_t k1 = k + 1;
    if (k < 1 || k1 > K1_MAX || n_vocab < 2*k1) {
        return false;
    }

    int32_t n_sup = 0;
    const llama_token * sup = llama_vocab_get_suppress_tokens(vocab, &n_sup);
    auto masked = [&](llama_token id) {
        for (const auto & b : bias) {
            if (b.token == id) {
                return true;
            }
        }
        for (int32_t i = 0; i < n_sup; ++i) {
            if (sup[i] == id) {
                return true;
            }
        }
        return false;
    };

    float       v[K1_MAX];
    llama_token t[K1_MAX];
    int32_t     n   = 0;
    float       thr = -INFINITY; // admission threshold: the smallest kept value once k1 values are kept

    auto insert = [&](llama_token id, float x) {
        int32_t j = n < k1 ? n++ : k1 - 1;
        while (j > 0 && v[j - 1] < x) {
            v[j] = v[j - 1];
            t[j] = t[j - 1];
            --j;
        }
        v[j] = x;
        t[j] = id;
        if (n == k1) {
            thr = v[k1 - 1];
        }
    };

    // blocks of 32: !(x <= th) holds for x > th and for NaN, one vectorizable compare per logit; only a block that
    // holds a candidate (or a NaN) is looked at one logit at a time
    constexpr int32_t B = 32;
    int32_t i = 0;
    for (; i + B <= n_vocab; i += B) {
        const float * x  = logits + i;
        const float   th = thr;
        int hit = 0;
        for (int32_t j = 0; j < B; ++j) {
            hit |= !(x[j] <= th);
        }
        if (hit) {
            for (int32_t j = 0; j < B; ++j) {
                if (x[j] != x[j]) {
                    return false;
                }
                if (x[j] > thr && !masked(i + j)) {
                    insert(i + j, x[j]);
                }
            }
        }
    }
    for (; i < n_vocab; ++i) {
        if (logits[i] != logits[i]) {
            return false;
        }
        if (logits[i] > thr && !masked(i)) {
            insert(i, logits[i]);
        }
    }

    if (n < k1) {
        return false;
    }
    for (int32_t j = 1; j < k1; ++j) {
        if (!(v[j - 1] > v[j])) {
            return false;
        }
    }

    out.resize(k);
    for (int32_t j = 0; j < k; ++j) {
        out[j] = llama_token_data{t[j], v[j], 0.0f};
    }
    return true;
}

struct common_sampler;
static bool grammar_should_apply(struct common_sampler * gsmpl);

// k when the chain may start from the top-k scan: no mirostat, every sampler before top_k a no-op for these params,
// and only -INFINITY logit biases (those tokens are skipped by the scan); 0 otherwise
static int32_t common_sampler_topk_scan_k(const common_params_sampling & p) {
    if (!common_sampler_topk_scan_enabled() || p.mirostat != 0 || p.top_k < 1 || p.top_k > 128) {
        return 0;
    }
    for (const auto & b : p.logit_bias) {
        if (b.bias != -INFINITY) {
            return 0;
        }
    }
    for (const auto t : p.samplers) {
        switch (t) {
            case COMMON_SAMPLER_TYPE_TOP_K:
                return p.top_k;
            case COMMON_SAMPLER_TYPE_PENALTIES:
                if (p.penalty_last_n == 0 || (p.penalty_repeat == 1.0f && p.penalty_freq == 0.0f && p.penalty_present == 0.0f)) {
                    break;
                }
                return 0;
            case COMMON_SAMPLER_TYPE_DRY:
                if (p.dry_multiplier == 0.0f || p.dry_base < 1.0f || p.dry_penalty_last_n == 0) {
                    break;
                }
                return 0;
            case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                if (p.top_n_sigma <= 0.0f) {
                    break;
                }
                return 0;
            default:
                return 0;
        }
    }
    return 0;
}

struct common_sampler {
    common_params_sampling params;

    struct llama_sampler * grmr;
    struct llama_sampler * rbudget;
    struct llama_sampler * chain;

    ring_buffer<llama_token> prev;

    std::vector<llama_token_data> cur;

    llama_token_data_array cur_p;

    // for rejection sampling; independent of the draft, or the target distribution is not preserved
    std::mt19937 rng;

    // set when the chain only picks the highest logit after the biases (and penalties): then sampled from the logits row, not the candidates
    struct greedy_argmax_state {
        bool     on        = false;
        bool     penalties = false;
        uint64_t n_sampled = 0;

        std::vector<llama_logit_bias> bias; // in-vocabulary biases sorted by token id (stable: each token's biases keep chain order)

        std::vector<std::pair<llama_token, float>> special;
        std::vector<llama_token>                   window;
    } greedy;

    // k of the chain's top-k when every sampler before it is a no-op, else 0
    int32_t k_first = 0;

    // Borrowed for a single verify call. Clones and checkpoints do not carry observers.
    const std::function<void(llama_token)> * on_accept = nullptr;

    void reset() {
        prev.clear();

        llama_sampler_reset(chain);
    }

    // llama_set_logits_topk: the k for a chain that may start from the device top-k candidates instead of the full row:
    // no mirostat, top_k in [1, 128], every sampler before top_k a no-op for these params, only -INFINITY logit biases
    static int32_t dev_topk_k(const common_params_sampling & p) {
        if (p.mirostat != 0 || p.top_k < 1 || p.top_k > 128) {
            return 0;
        }
        for (const auto & b : p.logit_bias) {
            if (b.bias != -INFINITY) {
                return 0;
            }
        }
        for (const auto t : p.samplers) {
            switch (t) {
                case COMMON_SAMPLER_TYPE_TOP_K:
                    return p.top_k;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    if (p.penalty_last_n == 0 || (p.penalty_repeat == 1.0f && p.penalty_freq == 0.0f && p.penalty_present == 0.0f)) {
                        break;
                    }
                    return 0;
                case COMMON_SAMPLER_TYPE_DRY:
                    if (p.dry_multiplier == 0.0f || p.dry_base < 1.0f || p.dry_penalty_last_n == 0) {
                        break;
                    }
                    return 0;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    if (p.top_n_sigma <= 0.0f) {
                        break;
                    }
                    return 0;
                default:
                    return 0;
            }
        }
        return 0;
    }

    // llama_set_logits_topk: when the decode kept the row on the device, fill cur with the k best candidates from the
    // device top-k, the same array top_k leaves after the full row, as long as that array is unambiguous: k + 1 unmasked
    // candidates strictly decreasing (the device top-k is the K largest of the row, so nothing outside it can be larger,
    // and a finite row sum rules out NaNs). No grammar and no forced reasoning-budget token either.
    bool set_logits_dev_topk(struct llama_context * ctx, int idx) {
        // any grammar keeps the full row (its resampling path needs it)
        const int32_t k = dev_topk_k(params);
        if (k == 0 || grmr != nullptr) {
            return false;
        }

        const llama_token * ids  = nullptr;
        const float       * vals = nullptr;
        const int32_t n = llama_get_logits_topk_ith(ctx, idx, &ids, &vals);
        if (n < k + 1) {
            return false;
        }

        if (rbudget) {
            // a forcing budget sets every candidate but the forced token to -inf: probe it with two tokens
            llama_token_data probe[2] = { { 0, 0.0f, 0.0f }, { 1, 0.0f, 0.0f } };
            llama_token_data_array probe_p = { probe, 2, -1, false };
            llama_sampler_apply(rbudget, &probe_p);
            if (probe[0].logit != 0.0f || probe[1].logit != 0.0f) {
                return false;
            }
        }

        const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
        int32_t n_sup = 0;
        const llama_token * sup = llama_vocab_get_suppress_tokens(vocab, &n_sup);
        auto masked = [&](llama_token id) {
            for (const auto & b : params.logit_bias) {
                if (b.token == id) {
                    return true;
                }
            }
            for (int32_t i = 0; i < n_sup; ++i) {
                if (sup[i] == id) {
                    return true;
                }
            }
            return false;
        };

        cur.clear();
        for (int32_t i = 0; i < n; ++i) {
            if (!masked(ids[i])) {
                cur.push_back(llama_token_data{ids[i], vals[i], 0.0f});
            }
        }
        if ((int32_t) cur.size() < k + 1) {
            return false;
        }
        std::partial_sort(cur.begin(), cur.begin() + k + 1, cur.end(), [](const llama_token_data & a, const llama_token_data & b) {
            return a.logit > b.logit;
        });
        for (int32_t i = 1; i <= k; ++i) {
            if (!(cur[i - 1].logit > cur[i].logit)) {
                return false;
            }
        }
        cur.resize(k);
        cur_p = { cur.data(), cur.size(), -1, true };
        return true;
    }

    // top_k > 0: the first sampler that changes the candidates is a top-k with this k, so the logits it drops can be left out
    void set_logits(struct llama_context * ctx, int idx, int32_t top_k) {
        chain_start_idx = 0;

        if (set_logits_dev_topk(ctx, idx)) {
            return;
        }
        if (common_nucleus_set_logits_dev_topk(ctx, idx, params, chain, grmr, rbudget, cur, cur_p, chain_start_idx)) {
            return;
        }

        const float *       sampled_probs  = llama_get_sampled_probs_ith     (ctx, idx);
        const float *       sampled_logits = llama_get_sampled_logits_ith    (ctx, idx);
        const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx, idx);

        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);

        const int n_vocab = llama_vocab_n_tokens(vocab);

        if (sampled_probs) {
            const uint32_t sampled_probs_count = llama_get_sampled_probs_count_ith(ctx, idx);
            cur.resize(sampled_probs_count);
            for (uint32_t i = 0; i < sampled_probs_count; ++i) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], sampled_probs[i]};
            }
        } else if (sampled_logits) {
            const uint32_t sampled_logits_count = llama_get_sampled_logits_count_ith(ctx, idx);
            cur.resize(sampled_logits_count);
            for (uint32_t i = 0; i < sampled_logits_count; i++) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], 0.0f};
            }
        } else {
            const auto * logits = llama_get_logits_ith(ctx, idx);
            GGML_ASSERT(logits != nullptr);
            // the scan stands in for the samplers before the chain only while they leave the logits as they are: no grammar
            // to apply (that also keeps the grammar resampling path on the full vocabulary) and no forced reasoning-budget token
            const int32_t topk = common_sampler_topk_scan_k(params);
            if (topk > 0 && !grammar_should_apply(this) && !common_reasoning_budget_is_forcing(rbudget)) {
                if (common_sampler_topk_scan(logits, n_vocab, topk, params.logit_bias, vocab, cur)) {
                    g_topk_scan_n_fast.fetch_add(1, std::memory_order_relaxed);
                    cur_p = { cur.data(), cur.size(), -1, true };
                    return;
                }
                g_topk_scan_n_full.fetch_add(1, std::memory_order_relaxed);
            }
            if (common_nucleus_mode() != 0 && !grammar_should_apply(this) && !common_reasoning_budget_is_forcing(rbudget) &&
                    llama_get_sampled_token_ith(ctx, idx) == LLAMA_TOKEN_NULL) {
                if (common_nucleus_scan_host(logits, n_vocab, params, chain, vocab, cur, cur_p, chain_start_idx)) {
                    return;
                }
            }
            if (common_sampler_top_k_logits(logits, n_vocab, top_k, cur)) {
                cur_p = { cur.data(), cur.size(), -1, false };
                return;
            }
            cur.resize(n_vocab);
            if (common_penalty_scan_enabled() && !grmr && !params.backend_sampling &&
                    (!rbudget || common_reasoning_budget_get_state(rbudget) != REASONING_BUDGET_FORCING) &&
                    llama_get_sampled_token_ith(ctx, idx) == LLAMA_TOKEN_NULL) {
                if (common_penalty_scan(params, chain, logits, n_vocab, cur.data())) {
                    g_penalty_scan_n_fast.fetch_add(1, std::memory_order_relaxed);
                    cur_p = { cur.data(), size_t(params.top_k), -1, false };
                    return;
                }
                g_penalty_scan_n_full.fetch_add(1, std::memory_order_relaxed);
            }
            for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
                cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
            }
        }

        cur_p = { cur.data(), cur.size(), -1, false };
    }

    common_time_meas tm() {
        return common_time_meas(t_total_us, params.no_perf);
    }

    mutable int64_t t_total_us = 0;

    // greedy chains without biases or penalties may read the token from a device argmax (common_gpu_argmax_init)
    bool     gpu_argmax_eligible = false;
    bool     gpu_argmax_on       = false; // the device argmax of this sampler's sequence is attached and live
    uint64_t n_gpu_argmax        = 0;

    int32_t  chain_start_idx     = 0;

    void apply_chain() {
        if (chain_start_idx <= 0) {
            llama_sampler_apply(chain, &cur_p);
            return;
        }
        const int32_t n_chain = llama_sampler_chain_n(chain);
        for (int32_t si = chain_start_idx; si < n_chain; ++si) {
            llama_sampler_apply(llama_sampler_chain_get(chain, si), &cur_p);
        }
    }
};

std::string common_params_sampling::print() const {
    char result[1024];

    snprintf(result, sizeof(result),
            "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
            "\tdry_multiplier = %.3f, dry_base = %.3f, dry_allowed_length = %d, dry_penalty_last_n = %d\n"
            "\ttop_k = %d, top_p = %.3f, min_p = %.3f, xtc_probability = %.3f, xtc_threshold = %.3f, typical_p = %.3f, top_n_sigma = %.3f, temp = %.3f\n"
            "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f, adaptive_target = %.3f, adaptive_decay = %.3f",
            penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
            dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n,
            top_k, top_p, min_p, xtc_probability, xtc_threshold, typ_p, top_n_sigma, temp,
            mirostat, mirostat_eta, mirostat_tau, adaptive_target, adaptive_decay);

    return std::string(result);
}

// LLAMA_SAMPLE_GREEDY_FAST=0: greedy chains run the full candidate array as before
static bool common_sampler_greedy_fast_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_SAMPLE_GREEDY_FAST");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

// LLAMA_SAMPLE_GREEDY_PENALTY=0: greedy chains with active penalties run the full candidate array as before
static bool common_sampler_greedy_penalty_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_SAMPLE_GREEDY_PENALTY");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

// penalties on the argmax only if no earlier stage truncates or rescales the logits
static bool common_sampler_penalties_argmax(const common_params_sampling & params) {
    if (!common_sampler_greedy_penalty_enabled()) {
        return false;
    }
    if (params.penalty_last_n <= 0 || params.penalty_last_n > std::max(32, params.n_prev)) {
        return false;
    }
    if (std::count(params.samplers.begin(), params.samplers.end(), COMMON_SAMPLER_TYPE_PENALTIES) != 1) {
        return false;
    }
    for (const auto & t : params.samplers) {
        switch (t) {
            case COMMON_SAMPLER_TYPE_PENALTIES:
                return true;
            case COMMON_SAMPLER_TYPE_TEMPERATURE:
                if (params.temp != 1.0f || params.dynatemp_range != 0.0f) {
                    return false;
                }
                break;
            case COMMON_SAMPLER_TYPE_DRY:
            case COMMON_SAMPLER_TYPE_TYPICAL_P:
            case COMMON_SAMPLER_TYPE_XTC:
                break; // inactive, checked by the caller
            default:
                return false;
        }
    }
    return false;
}

static bool common_sampler_can_argmax(const common_params_sampling & params, const llama_sampler * grmr, const llama_sampler * rbudget, bool & penalties) {
    penalties = false;
    if (!common_sampler_greedy_fast_enabled()) {
        return false;
    }
    if (grmr != nullptr || rbudget != nullptr || params.mirostat != 0 || params.n_probs != 0 || params.samplers.empty()) {
        return false;
    }
    const bool greedy =
        (params.samplers.back() == COMMON_SAMPLER_TYPE_TEMPERATURE && params.temp == 0.0f && params.dynatemp_range == 0.0f) ||
        (params.samplers.back() == COMMON_SAMPLER_TYPE_TOP_K && params.top_k == 1);
    if (!greedy) {
        return false;
    }
    for (const auto & t : params.samplers) {
        switch (t) {
            case COMMON_SAMPLER_TYPE_TOP_K:
            case COMMON_SAMPLER_TYPE_TOP_P:
            case COMMON_SAMPLER_TYPE_MIN_P:
            case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                break;
            case COMMON_SAMPLER_TYPE_TEMPERATURE:
                // a fixed temperature keeps the order of the logits (0 keeps only the highest)
                if (params.dynatemp_range != 0.0f) {
                    return false;
                }
                break;
            case COMMON_SAMPLER_TYPE_PENALTIES:
                if (params.penalty_last_n != 0 && (params.penalty_repeat != 1.0f || params.penalty_freq != 0.0f || params.penalty_present != 0.0f)) {
                    if (!common_sampler_penalties_argmax(params)) {
                        return false;
                    }
                    penalties = true;
                }
                break;
            case COMMON_SAMPLER_TYPE_DRY:
                if (params.dry_multiplier != 0.0f && params.dry_base >= 1.0f && params.dry_penalty_last_n != 0) {
                    return false;
                }
                break;
            case COMMON_SAMPLER_TYPE_TYPICAL_P:
                if (params.typ_p < 1.0f) {
                    return false;
                }
                break;
            case COMMON_SAMPLER_TYPE_XTC:
                if (params.xtc_probability > 0.0f) {
                    return false;
                }
                break;
            default:
                return false;
        }
    }
    return true;
}

// GGML_DISABLE_AUTO_GPU_SAMPLE=1: greedy chains copy the logits row to the host and take the argmax there
static bool common_sampler_gpu_argmax_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_DISABLE_AUTO_GPU_SAMPLE");
        return e == nullptr || atoi(e) == 0;
    }();
    return on;
}

bool common_gpu_argmax_enabled() {
    return common_sampler_gpu_argmax_enabled();
}

// the greedy sampler on the backend, minus the logits row it would otherwise return with the token
struct common_gpu_argmax_ctx {
    llama_sampler * greedy;
    bool            ok; // the backend runs it (set by its backend_init)
};

static const char * common_gpu_argmax_name(const struct llama_sampler * /*smpl*/) {
    return "gpu-argmax";
}

static void common_gpu_argmax_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    llama_sampler_apply(((common_gpu_argmax_ctx *) smpl->ctx)->greedy, cur_p);
}

static struct llama_sampler * common_gpu_argmax_clone(const struct llama_sampler * /*smpl*/) {
    return common_gpu_argmax_init();
}

static void common_gpu_argmax_free(struct llama_sampler * smpl) {
    auto * sctx = (common_gpu_argmax_ctx *) smpl->ctx;
    llama_sampler_free(sctx->greedy);
    delete sctx;
}

// the CUDA argmax (also built for HIP and MUSA) gives an exact tie to the lowest token id, as common_sampler_sample_argmax does;
// other backends break ties their own way (the CPU takes the highest id), and gain no copy on a host buffer
static bool common_gpu_argmax_backend_ok(ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr || ggml_backend_buft_is_host(buft)) {
        return false;
    }
    const char * name = ggml_backend_reg_name(reg);
    return strcmp(name, "CUDA") == 0 || strcmp(name, "ROCm") == 0 || strcmp(name, "MUSA") == 0;
}

static bool common_gpu_argmax_backend_init(struct llama_sampler * smpl, ggml_backend_buffer_type_t buft, uint32_t n_outputs_max_per_seq) {
    auto * sctx = (common_gpu_argmax_ctx *) smpl->ctx;
    sctx->ok = common_gpu_argmax_backend_ok(buft) && sctx->greedy->iface->backend_init(sctx->greedy, buft, n_outputs_max_per_seq);
    return sctx->ok;
}

// LLAMA_SERVER_NONFINITE_GUARD=0 (the switch of llama-server's non-finite logits guard): the device argmax and its
// LLAMA_TOKEN_NULL result are as before
static bool common_gpu_argmax_nonfinite_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_SERVER_NONFINITE_GUARD");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

static void common_gpu_argmax_backend_apply(struct llama_sampler * smpl, struct ggml_context * ctx, struct ggml_cgraph * gf, struct llama_sampler_data * data) {
    auto * sctx = (common_gpu_argmax_ctx *) smpl->ctx;
    sctx->greedy->iface->backend_apply(sctx->greedy, ctx, gf, data);
    // a row with a NaN logit gives LLAMA_TOKEN_NULL instead of a token, and common_sampler_sample reports the row as
    // non-finite (the argmax comparisons skip NaN, so a partly NaN row would otherwise give a normal looking token)
    if (common_gpu_argmax_nonfinite_enabled() && data->sampled != nullptr && data->sampled->op == GGML_OP_ARGMAX) {
        ggml_argmax_set_nan_null(data->sampled, true);
    }
    // only the token goes back to the host
    data->logits = nullptr;
}

static struct llama_sampler_i common_gpu_argmax_i = {
    /* .name              = */ common_gpu_argmax_name,
    /* .accept            = */ nullptr,
    /* .apply             = */ common_gpu_argmax_apply,
    /* .reset             = */ nullptr,
    /* .clone             = */ common_gpu_argmax_clone,
    /* .free              = */ common_gpu_argmax_free,
    /* .backend_init      = */ common_gpu_argmax_backend_init,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ common_gpu_argmax_backend_apply,
    /* .backend_set_input = */ nullptr,
    /* .backend_reset     = */ nullptr,
    /* .copy_state        = */ nullptr,
};

// a chain, as llama_set_sampler takes only chains
struct llama_sampler * common_gpu_argmax_init() {
    llama_sampler * greedy = llama_sampler_init_greedy();
    if (greedy == nullptr || greedy->iface->backend_init == nullptr || greedy->iface->backend_apply == nullptr) {
        llama_sampler_free(greedy);
        return nullptr;
    }

    auto sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;

    llama_sampler * chain = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(chain, llama_sampler_init(&common_gpu_argmax_i, new common_gpu_argmax_ctx { greedy, false }));

    return chain;
}

bool common_gpu_argmax_ok(const struct llama_sampler * chain) {
    const llama_sampler * smpl = chain && llama_sampler_chain_n(chain) > 0 ? llama_sampler_chain_get(const_cast<llama_sampler *>(chain), 0) : nullptr;
    return smpl && smpl->iface == &common_gpu_argmax_i && ((const common_gpu_argmax_ctx *) smpl->ctx)->ok;
}

struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params) {
    if (!std::isfinite(params.penalty_repeat) ||
        params.penalty_repeat <= 0.0f ||
        !std::isfinite(1.0f/params.penalty_repeat)) {
        throw std::invalid_argument("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(params.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(params.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (!common_grammar_value(params.grammar).empty()) {
        for (const auto & b : params.logit_bias) {
            if (b.bias == -INFINITY && llama_vocab_is_eog(vocab, b.token)) {
                throw std::invalid_argument("EOG tokens cannot be banned when a grammar is set");
            }
        }
    }
    llama_sampler_chain_params lparams = llama_sampler_chain_default_params();

    lparams.no_perf = params.no_perf;

    llama_sampler * grmr = nullptr;
    llama_sampler * rbudget = nullptr;
    llama_sampler * chain = llama_sampler_chain_init(lparams);

    std::vector<llama_sampler *> samplers;
    std::vector<llama_logit_bias> merged_bias;
    llama_sampler * smpl_top_k = nullptr;

    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
#ifdef LLAMA_USE_LLGUIDANCE
        grmr = llama_sampler_init_llg(vocab, "lark", grammar_str.c_str());
#else
        throw std::runtime_error("failed to parse grammar: llguidance is not enabled");
#endif // LLAMA_USE_LLGUIDANCE
    } else {
        std::vector<std::string> trigger_patterns;
        std::vector<llama_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                {
                    const auto & word = trigger.value;
                    trigger_patterns.push_back(regex_escape(word));
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                {
                    trigger_patterns.push_back(trigger.value);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                {
                    const auto & pattern = trigger.value;
                    std::string anchored = "^$";
                    if (!pattern.empty()) {
                        anchored = (pattern.front() != '^' ? "^" : "")
                            + pattern
                            + (pattern.back() != '$' ? "$" : "");
                    }
                    trigger_patterns.push_back(anchored);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                {
                    const auto token = trigger.token;
                    trigger_tokens.push_back(token);
                    break;
                }
                default:
                    throw std::runtime_error(
                        "unknown grammar trigger type: " + std::to_string(trigger.type));
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
             if (params.grammar_lazy) {
                 grmr = llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                         trigger_patterns_c.data(), trigger_patterns_c.size(),
                         trigger_tokens.data(), trigger_tokens.size());
             } else {
                 grmr = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
             }
        }
    }
    if (!grmr && !grammar_str.empty()) {
        throw std::runtime_error("failed to parse grammar");
    }

    // Compute prefill tokens from the generation prompt
    std::vector<llama_token> prefill_tokens;
    if (!params.generation_prompt.empty()) {
        GGML_ASSERT(vocab != nullptr);
        auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && std::isspace(piece[0]) && !std::isspace(params.generation_prompt[0])) {
                // Some tokenizers will add a space before the first special token, need to exclude
                continue;
            }
            LOG_DBG("%s: prefill token: %d = %s\n", __func__, tokens[i], piece.c_str());
            prefill_tokens.push_back(tokens[i]);
        }
    }

    // Feed generation prompt tokens to the grammar sampler so it advances past
    // tokens the template already placed in the prompt.
    // Only applies to output-format and tool-call grammars; user-supplied grammars must not be prefilled.
    if (grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar)) {
        try {
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(grmr, token);
                LOG_DBG("%s: grammar accepted prefill token (%d)\n", __func__, token);
            }
        } catch (std::exception &e) {
            LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n", __func__,
                common_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw e;
        }
    }

    // reasoning budget sampler (skip when budget is unlimited unless a lazy grammar is active, which needs rbudget for thinking-block suppression)
    if (!params.reasoning_budget_start.empty() && !params.reasoning_budget_end.empty() && (params.grammar_lazy || params.reasoning_budget_tokens >= 0 || params.reasoning_control)) {
        rbudget = common_reasoning_budget_init(
            vocab,
            {params.reasoning_budget_start},
            params.reasoning_budget_end,
            params.reasoning_budget_forced,
            params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);

        for (const auto & token : prefill_tokens) {
            llama_sampler_accept(rbudget, token);
            LOG_DBG("%s: reasoning-budget accepted prefill token (%d)\n", __func__, token);
        }
    }

    // logit bias: user biases + model suppress tokens (-INFINITY)
    {
        std::vector<llama_logit_bias> merged = params.logit_bias;

        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) {
            merged.push_back({ suppress[i], -INFINITY });
        }

        if (!merged.empty()) {
            samplers.push_back(llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), merged.size(), merged.data()));
        }
        merged_bias = std::move(merged);
    }

    if (params.mirostat == 0) {

        bool use_adaptive_p = false; // see below

        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_DRY:
                    {
                        std::vector<const char *> c_breakers;
                        c_breakers.reserve(params.dry_sequence_breakers.size());
                        for (const auto & str : params.dry_sequence_breakers) {
                            c_breakers.push_back(str.c_str());
                        }
                        samplers.push_back(llama_sampler_init_dry(vocab, params.dry_multiplier, params.dry_base, params.dry_allowed_length, params.dry_penalty_last_n, c_breakers.data(), c_breakers.size()));
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    samplers.push_back(llama_sampler_init_top_k(params.top_k));
                    smpl_top_k = samplers.back();
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    samplers.push_back(llama_sampler_init_top_p(params.top_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    samplers.push_back(llama_sampler_init_top_n_sigma(params.top_n_sigma));
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    samplers.push_back(llama_sampler_init_min_p(params.min_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_XTC:
                    {
                        // XTC draws a float and dist draws a double. With the same seed a later
                        // XTC gate can reuse a word that already selected an earlier token.
                        static const bool separate = [] {
                            const char * env = std::getenv("LLAMA_XTC_SEPARATE_SEED");
                            return !env || std::strcmp(env, "0") != 0;
                        }();
                        uint32_t seed = params.seed;
                        if (separate && seed != LLAMA_DEFAULT_SEED && params.temp > 0.0f &&
                                params.xtc_probability > 0.0f && params.xtc_probability < 1.0f && params.xtc_threshold <= 0.5f) {
                            // Rotate only the explicit seeds. Never turn one into the random-seed sentinel.
                            seed = uint32_t((uint64_t(seed) + 0x40000000u) % LLAMA_DEFAULT_SEED);
                        }
                        samplers.push_back(llama_sampler_init_xtc(params.xtc_probability, params.xtc_threshold, params.min_keep, seed));
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    samplers.push_back(llama_sampler_init_typical(params.typ_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    samplers.push_back(llama_sampler_init_temp_ext(params.temp, params.dynatemp_range, params.dynatemp_exponent));
                    break;
                case COMMON_SAMPLER_TYPE_INFILL:
                    samplers.push_back(llama_sampler_init_infill(vocab));
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    samplers.push_back(llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), params.penalty_last_n, params.penalty_repeat, params.penalty_freq, params.penalty_present));
                    break;
                case COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                    // the `adaptive-p` sampler is like `dist` and `mirostat` in that it selects
                    // a single token, so we will add `dist` at the end of the chain by default,
                    // unless the user specifically included `adaptive-p`. we set this flag here
                    // so we know to add the sampler at the very end.
                    use_adaptive_p = true;
                    break;
                default:
                    GGML_ASSERT(false && "unknown sampler type");
            }
        }
        if (use_adaptive_p) {
            // only if user explicitly included adaptive-p sampler
            samplers.push_back(llama_sampler_init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.seed));
        } else {
            // Keep distribution sampling when callers request probabilities.
            const bool greedy = params.n_probs == 0 && !params.samplers.empty() &&
                ((params.samplers.back() == COMMON_SAMPLER_TYPE_TEMPERATURE && params.temp == 0.0f && params.dynatemp_range == 0.0f) ||
                 (params.samplers.back() == COMMON_SAMPLER_TYPE_TOP_K && params.top_k == 1));
            samplers.push_back(greedy ? llama_sampler_init_greedy() : llama_sampler_init_dist(params.seed));
        }
    } else if (params.mirostat == 1) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat(llama_vocab_n_tokens(vocab), params.seed, params.mirostat_tau, params.mirostat_eta, 100));
    } else if (params.mirostat == 2) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat_v2(params.seed, params.mirostat_tau, params.mirostat_eta));
    } else {
        GGML_ASSERT(false && "unknown mirostat version");
    }

    for (auto * smpl : samplers) {
        llama_sampler_chain_add(chain, smpl);
    }

    if (grmr && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with grammar, disabling\n", __func__);

        params.backend_sampling = false;
    }

    if (rbudget && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with reasoning budget, disabling\n", __func__);

        params.backend_sampling = false;
    }

    // "?"-named samplers come from llama_sampler_init_empty and do not change the candidates
    int32_t k_first = 0;
    if (smpl_top_k && params.top_k > 0 && !params.backend_sampling) {
        for (const auto * smpl : samplers) {
            if (smpl == smpl_top_k) {
                k_first = params.top_k;
                break;
            }
            if (llama_sampler_name(smpl)[0] != '?') {
                break;
            }
        }
    }

    auto * result = new common_sampler {
        /* .params  = */ params,
        /* .grmr    = */ grmr,
        /* .rbudget = */ rbudget,
        /* .chain   = */ chain,
        /* .prev    = */ ring_buffer<llama_token>(std::max(32, params.n_prev)),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        // mix it, the chain and the draft are seeded from this one too
        /* .rng     = */ std::mt19937(llama_sampler_get_seed(chain) ^ 0x9e3779b9u),
        /* .greedy  = */ {},
        /* .k_first = */ k_first,
    };

    result->greedy.on = common_sampler_can_argmax(params, grmr, rbudget, result->greedy.penalties);
    if (result->greedy.on) {
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        for (const auto & lb : merged_bias) {
            if (lb.token >= 0 && lb.token < n_vocab) {
                result->greedy.bias.push_back(lb);
            }
        }
        std::stable_sort(result->greedy.bias.begin(), result->greedy.bias.end(), [](const llama_logit_bias & a, const llama_logit_bias & b) {
            return a.token < b.token;
        });
    }

    // the argmax of the raw logits is the token: no bias or penalty changes a logit first
    result->gpu_argmax_eligible = result->greedy.on && !result->greedy.penalties && result->greedy.bias.empty() && common_sampler_gpu_argmax_enabled();

    return result;
}

void common_sampler_free(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    if (getenv("LLAMA_PENALTY_SCAN_STATS")) {
        LOG_INF("%s: penalty scan: %llu rows shortlisted, %llu declined\n", __func__,
                (unsigned long long) g_penalty_scan_n_fast.load(), (unsigned long long) g_penalty_scan_n_full.load());
    }

    llama_sampler_free(gsmpl->grmr);
    llama_sampler_free(gsmpl->rbudget);
    llama_sampler_free(gsmpl->chain);

    if (getenv("LLAMA_SAMPLER_TOPK_SCAN_STATS")) {
        LOG_INF("%s: top-k scan: %llu rows from the scan, %llu fell back to the full vocabulary\n", __func__,
                (unsigned long long) g_topk_scan_n_fast.load(), (unsigned long long) g_topk_scan_n_full.load());
    }
    if (common_nucleus_mode() == 2 || getenv("LLAMA_DEV_TOPK_NUCLEUS_STATS")) {
        LOG_INF("%s: nucleus shortlist: %llu dev_topk, %llu host_scan, %llu full fallback\n", __func__,
                (unsigned long long) g_nucleus_n_dev_topk.load(),
                (unsigned long long) g_nucleus_n_host_scan.load(),
                (unsigned long long) g_nucleus_n_full.load());
    }

    delete gsmpl;
}

static bool grammar_should_apply(struct common_sampler * gsmpl) {
    if (!gsmpl->grmr) {
        return false;
    }
    if (!gsmpl->rbudget) {
        return true;
    }
    if (gsmpl->params.grammar_lazy) {
        // if grammar is lazy, only apply when reasoning budget is not active
        const auto state = common_reasoning_budget_get_state(gsmpl->rbudget);
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return true;
}

common_sampler_accept_scope::common_sampler_accept_scope(common_sampler * smpl, std::function<void(llama_token)> fn)
    : smpl(smpl), fn(std::move(fn)), prev(smpl->on_accept) {
    smpl->on_accept = &this->fn;
}

common_sampler_accept_scope::~common_sampler_accept_scope() {
    smpl->on_accept = prev;
}

void common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated) {
    if (!gsmpl) {
        return;
    }

    const auto tm = gsmpl->tm();

    // grammar_should_apply() checks the reasoning budget state, so calculate this before we accept
    const auto accept_grammar = is_generated && grammar_should_apply(gsmpl);

    if (gsmpl->rbudget && is_generated) {
        llama_sampler_accept(gsmpl->rbudget, token);

        // if done, replay end sequence which may contain a grammar trigger
        const bool is_done = common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_DONE;
        if (gsmpl->grmr && !accept_grammar && is_done) {
            const llama_tokens * end_seq = common_reasoning_budget_get_end_match(gsmpl->rbudget);
            if (end_seq) {
                for (const llama_token end_token : *end_seq) {
                    llama_sampler_accept(gsmpl->grmr, end_token);
                }
            }
        }
    }

    if (gsmpl->grmr && accept_grammar) {
        llama_sampler_accept(gsmpl->grmr, token);
    }

    llama_sampler_accept(gsmpl->chain, token);

    gsmpl->prev.push_back(token);
    if (gsmpl->on_accept) {
        (*gsmpl->on_accept)(token);
    }
}

void common_sampler_reset(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    gsmpl->reset();
}

struct common_sampler * common_sampler_clone(common_sampler * gsmpl) {
    auto * result = new common_sampler {
        /* .params  = */ gsmpl->params,
        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),
        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),
        /* .chain   = */ llama_sampler_clone(gsmpl->chain),
        /* .prev    = */ gsmpl->prev,
        /* .cur     = */ gsmpl->cur,
        /* .cur_p   = */ gsmpl->cur_p,
        /* .rng     = */ gsmpl->rng,
        /* .greedy  = */ gsmpl->greedy,
        /* .k_first = */ gsmpl->k_first,
    };
    result->gpu_argmax_eligible = gsmpl->gpu_argmax_eligible;
    result->gpu_argmax_on       = gsmpl->gpu_argmax_on;
    return result;
}

void common_sampler_copy(const common_sampler * src, common_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }

    GGML_ASSERT((src->grmr == nullptr) == (dst->grmr == nullptr));
    GGML_ASSERT((src->rbudget == nullptr) == (dst->rbudget == nullptr));

    llama_sampler_copy(src->grmr,    dst->grmr);
    llama_sampler_copy(src->rbudget, dst->rbudget);
    llama_sampler_copy(src->chain,   dst->chain);

    dst->params     = src->params;
    dst->prev       = src->prev;
    dst->cur        = src->cur;
    dst->cur_p      = src->cur_p;
    dst->cur_p.data = src->cur_p.data ? dst->cur.data() : nullptr; // re-point to dst's buffer
    dst->rng        = src->rng;
    dst->k_first    = src->k_first;
    dst->t_total_us = src->t_total_us;
    dst->greedy     = src->greedy;
}

bool common_sampler_copy_keep_rng(const common_sampler * src, common_sampler * dst) {
    if (!src || !dst || src == dst) {
        return false;
    }

    const std::mt19937 rng = dst->rng;
    const bool moved = rng != src->rng;

    common_sampler_copy(src, dst);

    dst->rng = rng;

    return moved;
}

void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl) {
    // TODO: measure grammar performance

    const double t_sampling_ms = gsmpl ? 1e-3*gsmpl->t_total_us : 0;

    llama_perf_sampler_data data_smpl;
    llama_perf_context_data data_ctx;

    memset(&data_smpl, 0, sizeof(data_smpl));
    memset(&data_ctx,  0, sizeof(data_ctx));

    if (gsmpl) {
        auto & data = data_smpl;

        data = llama_perf_sampler(gsmpl->chain);

        // note: the sampling time includes the samplers time + extra time spent in common/sampling
        LOG_INF("%s:    sampling time = %10.2f ms\n", __func__, t_sampling_ms);
        LOG_INF("%s:    samplers time = %10.2f ms / %5d tokens\n", __func__, data.t_sample_ms, data.n_sample);
    }

    if (ctx) {
        auto & data = data_ctx;

        data = llama_perf_context(ctx);

        const double t_end_ms = 1e-3 * ggml_time_us();

        const double t_total_ms = t_end_ms - data.t_start_ms;
        const double t_unacc_ms = t_total_ms - (t_sampling_ms + data.t_p_eval_ms + data.t_eval_ms);
        const double t_unacc_pc = 100.0 * t_unacc_ms /  t_total_ms;

        LOG_INF("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
        LOG_INF("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
        LOG_INF("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
        LOG_INF("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
        LOG_INF("%s: unaccounted time = %10.2f ms / %5.1f %%      (total - sampling - prompt eval - eval) / (total)\n", __func__, t_unacc_ms, t_unacc_pc);
        LOG_INF("%s:    graphs reused = %10d\n", __func__, data.n_reused);
        LOG_INF("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);

        common_memory_breakdown_print(ctx);
    }
}

struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }

    return gsmpl->chain;
}

// set while a caller that reads only the sampled token is on this thread (common_sampler_ids_only_scope)
static thread_local int common_sampler_ids_only_depth = 0;

common_sampler_ids_only_scope::common_sampler_ids_only_scope() {
    common_sampler_ids_only_depth++;
}

common_sampler_ids_only_scope::~common_sampler_ids_only_scope() {
    common_sampler_ids_only_depth--;
}

// LLAMA_SAMPLER_RAW_DRAW (no grammar) / LLAMA_SAMPLER_RAW_GRAMMAR (grammar): unset or 1 on, 0 off,
// "trace" on + log every draw. LLAMA_SAMPLER_DISABLE_FAST_DIST turns both off.
static int common_sampler_raw_mode(bool grammar) {
    auto read = [](const char * key) {
        if (std::getenv("LLAMA_SAMPLER_DISABLE_FAST_DIST")) {
            return 0;
        }
        const char * e = std::getenv(key);
        if (!e || *e == '\0') {
            return 1;
        }
        return std::strcmp(e, "trace") == 0 ? 2 : int(std::strcmp(e, "0") != 0);
    };
    static const int plain = read("LLAMA_SAMPLER_RAW_DRAW");
    static const int ruled = read("LLAMA_SAMPLER_RAW_GRAMMAR");
    return grammar ? ruled : plain;
}

uint64_t common_sampler_n_argmax(const struct common_sampler * gsmpl) {
    return gsmpl ? gsmpl->greedy.n_sampled : 0;
}

bool common_sampler_gpu_argmax_eligible(const struct common_sampler * gsmpl) {
    return gsmpl && gsmpl->gpu_argmax_eligible;
}

void common_sampler_set_gpu_argmax(struct common_sampler * gsmpl, bool on) {
    if (gsmpl) {
        gsmpl->gpu_argmax_on = on && gsmpl->gpu_argmax_eligible;
    }
}

uint64_t common_sampler_n_gpu_argmax(const struct common_sampler * gsmpl) {
    return gsmpl ? gsmpl->n_gpu_argmax : 0;
}

// LLAMA_SERVER_NONFINITE_GUARD=0 (the switch of llama-server's non-finite logits guard): the greedy argmax does not mark NaN rows
static bool common_sampler_nonfinite_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_SERVER_NONFINITE_GUARD");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

// set by common_sampler_max when its range holds a NaN, which its comparisons skip (noted in the same pass: one compare
// per element); cleared and read by common_sampler_sample_argmax
static thread_local bool g_common_sampler_max_nan = false;

// the largest of x[i0, i1), kept in 16 independent lanes (a single running max is one dependency chain as long as the range)
static float common_sampler_max(const float * x, int32_t i0, int32_t i1) {
    float lane[16];
    int   nan_lane[16];
    for (int j = 0; j < 16; ++j) {
        lane[j] = -INFINITY;
        nan_lane[j] = 0;
    }
    int32_t i = i0;
    for (; i + 16 <= i1; i += 16) {
        for (int j = 0; j < 16; ++j) {
            lane[j] = x[i + j] > lane[j] ? x[i + j] : lane[j];
            nan_lane[j] |= x[i + j] != x[i + j];
        }
    }
    float res = -INFINITY;
    int   nan = 0;
    for (int j = 0; j < 16; ++j) {
        res = lane[j] > res ? lane[j] : res;
        nan |= nan_lane[j];
    }
    for (; i < i1; ++i) {
        res = x[i] > res ? x[i] : res;
        nan |= x[i] != x[i];
    }
    g_common_sampler_max_nan = g_common_sampler_max_nan || nan != 0;
    return res;
}

// the argmax of the biased and penalized logits; an exact tie goes to the lowest id (a sorting stage such as top-k may order ties differently)
static llama_token common_sampler_sample_argmax(struct common_sampler * gsmpl, const float * logits, int32_t n_vocab) {
    auto & special = gsmpl->greedy.special;
    special.clear();

    const auto & bias = gsmpl->greedy.bias;
    for (size_t k = 0; k < bias.size();) {
        const llama_token t = bias[k].token;
        float v = logits[t];
        for (; k < bias.size() && bias[k].token == t; ++k) {
            v += bias[k].bias;
        }
        special.emplace_back(t, v);
    }

    if (gsmpl->greedy.penalties) {
        const auto & params = gsmpl->params;
        auto & window = gsmpl->greedy.window;
        window.clear();
        const size_t n_win = std::min<size_t>(params.penalty_last_n, gsmpl->prev.size());
        for (size_t i = 0; i < n_win; ++i) {
            const llama_token t = gsmpl->prev.rat(i);
            if (t >= 0 && t < n_vocab) {
                window.push_back(t);
            }
        }
        std::sort(window.begin(), window.end());

        const size_t n_bias = special.size();
        size_t       ib     = 0;
        for (size_t k = 0; k < window.size();) {
            const llama_token t = window[k];
            int count = 0;
            for (; k < window.size() && window[k] == t; ++k) {
                count++;
            }
            while (ib < n_bias && special[ib].first < t) {
                ib++;
            }
            const bool biased = ib < n_bias && special[ib].first == t;
            float v = biased ? special[ib].second : logits[t];

            // as llama_sampler_penalties_apply
            if (v <= 0) {
                v *= params.penalty_repeat;
            } else {
                v /= params.penalty_repeat;
            }
            v -= float(count) * params.penalty_freq + float(count > 0) * params.penalty_present;

            if (biased) {
                special[ib].second = v;
            } else {
                special.emplace_back(t, v);
            }
        }
        std::sort(special.begin(), special.end(), [](const std::pair<llama_token, float> & a, const std::pair<llama_token, float> & b) {
            return a.first < b.first;
        });
    }

    llama_token best   = 0;
    float       best_v = -INFINITY;
    g_common_sampler_max_nan = false;
    bool        has_nan = false; // a NaN among the biased and penalized tokens
    int32_t     r0 = -1;
    int32_t     r1 = -1;
    int32_t     i0 = 0;
    for (size_t k = 0; k <= special.size(); ++k) {
        const int32_t i1 = k < special.size() ? special[k].first : n_vocab;
        // in blocks, so that only the block holding the maximum is searched again for its id
        for (int32_t c0 = i0; c0 < i1; c0 += 2048) {
            const int32_t c1 = std::min(c0 + 2048, i1);
            const float   m  = common_sampler_max(logits, c0, c1);
            if (m > best_v) {
                best_v = m;
                r0     = c0;
                r1     = c1;
            }
        }
        if (k < special.size()) {
            has_nan = has_nan || std::isnan(special[k].second);
            if (special[k].second > best_v) {
                best_v = special[k].second;
                best   = special[k].first;
                r0     = -1;
            }
            i0 = i1 + 1;
        }
    }
    if (r0 >= 0) {
        for (int32_t i = r0; i < r1; ++i) {
            if (logits[i] == best_v) {
                best = i;
                break;
            }
        }
    }

    gsmpl->cur.resize(1);
    gsmpl->cur[0] = llama_token_data{best, best_v, 1.0f};
    // a healthy model gives no NaN logit: one means a broken forward pass. The argmax skips it, so the chosen token
    // carries a NaN logit for the caller to see (llama-server ends such a task, as for a NaN row on the sampler chain)
    if ((has_nan || g_common_sampler_max_nan) && common_sampler_nonfinite_enabled()) {
        gsmpl->cur[0].logit = NAN;
    }
    gsmpl->cur_p  = { gsmpl->cur.data(), 1, 0, true };
    gsmpl->greedy.n_sampled++;

    return best;
}

// LLAMA_LOGITS_BSUM=1 (default off, read once): draw the token of a plain dist chain from the device's block sums of the row
// (llama_get_logits_bsum_ith) instead of copying the row; the same token and RNG use as llama_sampler_chain_draw_raw, see
// llama_sampler_chain_draw_raw_bsum. LLAMA_LOGITS_BSUM_STATS=1 logs how the draws were decided.
// 2^-12 of the row total covers the device expf (CUDA fast-math __expf is within ~2^-16 relative on [-88, 0]) and the float
// block sums (2^-18) with margin; a draw that close to a running sum reads the row.
static constexpr double COMMON_LOGITS_BSUM_REL_ERR = 0x1p-12;

static bool common_logits_bsum_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_LOGITS_BSUM");
        return e != nullptr && atoi(e) == 1;
    }();
    return on;
}

struct common_logits_bsum_ud {
    llama_context * ctx;
    int             idx;
};

static bool common_logits_bsum_part(void * ud, int32_t j0, int32_t n, float * dst) {
    auto * d = (common_logits_bsum_ud *) ud;
    return llama_get_logits_part_ith(d->ctx, d->idx, j0, n, dst);
}

static const float * common_logits_bsum_row(void * ud) {
    auto * d = (common_logits_bsum_ud *) ud;
    return llama_get_logits_ith(d->ctx, d->idx);
}

static llama_token common_sampler_draw_bsum(llama_sampler * chain, llama_context * ctx, int idx, int n) {
    if (!common_logits_bsum_enabled()) {
        return LLAMA_TOKEN_NULL;
    }
    float hi = 0.0f;
    const float * bsum = nullptr;
    const int32_t nb = llama_get_logits_bsum_ith(ctx, idx, &hi, &bsum);
    if (nb <= 0) {
        return LLAMA_TOKEN_NULL;
    }
    common_logits_bsum_ud ud = { ctx, idx };
    int32_t path = 0;
    const llama_token tok = llama_sampler_chain_draw_raw_bsum(chain, n, hi, bsum, nb, COMMON_LOGITS_BSUM_REL_ERR,
            common_logits_bsum_part, common_logits_bsum_row, &ud, &path);
    static std::atomic<uint64_t> n_path[3] = {};
    const uint64_t count = 1 + n_path[path].fetch_add(1, std::memory_order_relaxed);
    static const bool stats = getenv("LLAMA_LOGITS_BSUM_STATS") != nullptr;
    if ((count & (count - 1)) == 0 && (path != 1 || stats || count == 1)) {
        LOG_INF("logits bsum draw: %llu from the block sums, %llu from the row, %llu declined\n",
                (unsigned long long) n_path[1].load(), (unsigned long long) n_path[2].load(), (unsigned long long) n_path[0].load());
    }
    return tok;
}

// LLAMA_LOGITS_BSUM=1: the static half of the raw-draw test in common_sampler_sample (what a request fixes when its chain is
// set up); the dynamic half (grammar_first, a reasoning budget that forces, a token sampled in the graph) only sends a draw
// to the row, never to a wrong token
bool common_sampler_attach_logits_bsum(const struct common_sampler * gsmpl, struct llama_context * ctx, llama_seq_id seq_id) {
    if (!common_logits_bsum_enabled() || !ctx) {
        return false;
    }
    bool want = gsmpl != nullptr && common_sampler_raw_mode(gsmpl->grmr != nullptr) != 0;
    if (want) {
        const auto & p = gsmpl->params;
        want = !p.backend_sampling && !p.n_probs && !p.mirostat &&
               p.temp == 1.0f && p.top_k <= 0 && p.top_p == 1.0f && p.min_p == 0.0f &&
               (!gsmpl->grmr || std::strcmp(llama_sampler_name(gsmpl->grmr), "grammar") == 0) &&
               llama_sampler_chain_draw_raw_ok(gsmpl->chain);
    }
    llama_set_logits_bsum_seq(ctx, seq_id, want);
    return want;
}

llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {
    llama_synchronize(ctx);

    // start measuring sampling time after the llama_context synchronization in order to not measure any ongoing async operations
    const auto tm = gsmpl->tm();

    // token-only draw straight from the logits row for a plain temp 1 dist chain (opt-in, see sampling.h)
    const int raw_mode = common_sampler_ids_only_depth > 0 && !grammar_first ? common_sampler_raw_mode(gsmpl->grmr != nullptr) : 0;
    if (raw_mode) {
        const auto & p = gsmpl->params;
        if (!p.backend_sampling && !p.n_probs && !p.mirostat &&
                p.temp == 1.0f && p.top_k <= 0 && p.top_p == 1.0f && p.min_p == 0.0f &&
                (!gsmpl->grmr || std::strcmp(llama_sampler_name(gsmpl->grmr), "grammar") == 0) &&
                (!gsmpl->rbudget || common_reasoning_budget_get_state(gsmpl->rbudget) != REASONING_BUDGET_FORCING) &&
                llama_get_sampled_token_ith(ctx, idx) == LLAMA_TOKEN_NULL &&
                !llama_get_sampled_probs_ith(ctx, idx) && !llama_get_sampled_logits_ith(ctx, idx)) {
            const int n = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
            // LLAMA_LOGITS_BSUM=1: the same draw from the device block sums and one block of the row, when the decode has them
            const auto draw_row = [&] {
                const llama_token tok = llama_sampler_chain_draw_raw(gsmpl->chain, llama_get_logits_ith(ctx, idx), n);
                return tok;
            };
            llama_token tok = common_sampler_draw_bsum(gsmpl->chain, ctx, idx, n);
            if (tok == LLAMA_TOKEN_NULL) {
                tok = draw_row();
            }
            if (tok != LLAMA_TOKEN_NULL) {
                // Match the usual draw-then-check path. Accept still runs only in the caller.
                llama_token_data one = { tok, 1.0f, 0.0f };
                llama_token_data_array trial = { &one, 1, -1, false };
                if (grammar_should_apply(gsmpl)) {
                    llama_sampler_apply(gsmpl->grmr, &trial);
                }
                const bool valid = trial.data[0].logit != -INFINITY;
                static std::atomic<uint64_t> hits[2] = {};
                const auto count = 1 + hits[gsmpl->grmr != nullptr].fetch_add(1, std::memory_order_relaxed);
                if (raw_mode == 2 || (count & (count - 1)) == 0) {
                    LOG_INF("raw dist draw: count=%llu grammar=%d valid=%d row=%d vocab=%d\n",
                            (unsigned long long) count, int(gsmpl->grmr != nullptr), int(valid), idx, n);
                }
                if (valid) {
                    gsmpl->cur_p = { nullptr, 0, -1, true };
                    return tok;
                }
                // The first draw already advanced the real RNG. Retry once with the full mask.
                grammar_first = true;
            }
        }
    }

    llama_token id = LLAMA_TOKEN_NULL;

    auto & grmr  = gsmpl->grmr;
    auto & rbudget = gsmpl->rbudget;
    auto & chain = gsmpl->chain;
    auto & cur_p = gsmpl->cur_p; // initialized by set_logits

    // the argmax ran on the backend and returned only the token
    if (gsmpl->greedy.on && gsmpl->gpu_argmax_on && llama_get_sampled_probs_ith(ctx, idx) == nullptr && llama_get_sampled_logits_ith(ctx, idx) == nullptr) {
        const llama_token id_dev = llama_get_sampled_token_ith(ctx, idx);
        if (id_dev != LLAMA_TOKEN_NULL) {
            gsmpl->cur.resize(1);
            gsmpl->cur[0] = llama_token_data{id_dev, 0.0f, 1.0f};
            gsmpl->cur_p  = { gsmpl->cur.data(), 1, 0, true };
            gsmpl->n_gpu_argmax++;

            return id_dev;
        }
        // no token: the row holds a NaN logit (or has no finite maximum). Its logits stay on the device when every output
        // of the batch is sampled there, so the host cannot take the argmax: report the row with a NaN logit, which
        // llama-server ends the task on
        if (common_gpu_argmax_nonfinite_enabled()) {
            gsmpl->cur.resize(1);
            gsmpl->cur[0] = llama_token_data{0, NAN, 1.0f};
            gsmpl->cur_p  = { gsmpl->cur.data(), 1, 0, true };
            gsmpl->n_gpu_argmax++;

            return 0;
        }
    }

    if (gsmpl->greedy.on && llama_get_sampled_token_ith(ctx, idx) == LLAMA_TOKEN_NULL &&
            llama_get_sampled_probs_ith(ctx, idx) == nullptr && llama_get_sampled_logits_ith(ctx, idx) == nullptr) {
        const float * logits = llama_get_logits_ith(ctx, idx);
        GGML_ASSERT(logits != nullptr);
        return common_sampler_sample_argmax(gsmpl, logits, llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx))));
    }

    common_grammar_tiles tiles;
    const bool ranked = grmr && !grammar_first && common_grammar_tiles::enabled() &&
        grammar_should_apply(gsmpl) && std::strcmp(llama_sampler_name(grmr), "grammar") == 0 &&
        (!rbudget || common_reasoning_budget_get_state(rbudget) != REASONING_BUDGET_FORCING) &&
        tiles.eligible(gsmpl->params, chain) &&
        llama_get_sampled_token_ith(ctx, idx) == LLAMA_TOKEN_NULL &&
        !llama_get_sampled_probs_ith(ctx, idx) && !llama_get_sampled_logits_ith(ctx, idx) &&
        tiles.init(llama_get_logits_ith(ctx, idx), llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx))));
    gsmpl->chain_start_idx = 0;
    // the reasoning budget changes logits only while forcing, the grammar only when applied first
    const bool use_top_k = common_reasoning_budget_get_state(rbudget) != REASONING_BUDGET_FORCING &&
                           !(grammar_first && grammar_should_apply(gsmpl));

    if (!ranked || !tiles.select(chain, nullptr, gsmpl->cur, cur_p)) {
        gsmpl->set_logits(ctx, idx, use_top_k ? gsmpl->k_first : 0);
    }

    // Check if a backend sampler has already sampled a token in which case we
    // return that token id directly.
    {
        id = llama_get_sampled_token_ith(ctx, idx);

        if (id != LLAMA_TOKEN_NULL) {
            LOG_DBG("%s: Backend sampler selected token: '%d'. Will not run any CPU samplers\n", __func__, id);

            GGML_ASSERT(!gsmpl->grmr    && "using grammar in combination with backend sampling is not supported");
            GGML_ASSERT(!gsmpl->rbudget && "using reasoning budget in combination with backend sampling is not supported");

            for (size_t i = 0; i < cur_p.size; ++i) {
                if (cur_p.data[i].id == id) {
                    cur_p.selected = i;
                    break;
                }
            }

            return id;
        }
    }

    // apply reasoning budget first
    llama_sampler_apply(rbudget, &cur_p);

    if (grammar_first && grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr, &cur_p);
    }

    gsmpl->apply_chain();

    id = cur_p.data[cur_p.selected].id;

    if (grammar_first || !grammar_should_apply(gsmpl)) {
        return id;
    }

    // check if it the sampled token fits the grammar (grammar-based rejection sampling)
    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

        llama_sampler_apply(grmr, &single_token_data_array);

        const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
        if (is_valid) {
            return id;
        }
    }

    // resampling:
    // if the token is not valid, sample again, but first apply the grammar sampler and then the sampling chain
    // the grammar changes the logits before the chain, so it needs all of them
    if (!ranked || !tiles.select(chain, grmr, gsmpl->cur, cur_p)) {
        gsmpl->set_logits(ctx, idx, 0);
    }

    llama_sampler_apply(rbudget,  &cur_p);

    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr,  &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");

    id = cur_p.data[cur_p.selected].id;

    return id;
}

// true if the last sampling of smpl ran on non-finite logits
// a non-finite hidden state makes the whole logits row NaN; the samplers carry the NaN into the candidates (logit or p),
// and an argmax over a NaN row selects a token with logit -INFINITY, so the candidates are enough to tell, whichever
// path filled them (host row, device top-k, backend sampling); the scan stops after the first 1024 of a full-vocab array
// a device argmax can also leave a one-entry NaN sentinel
bool common_sampler_sampled_nonfinite(common_sampler * smpl) {
    const llama_token_data_array * cur_p = common_sampler_get_candidates(smpl, false);
    if (cur_p == nullptr || cur_p->data == nullptr || cur_p->size == 0) {
        return false;
    }
    const size_t n = std::min<size_t>(cur_p->size, 1024);
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(cur_p->data[i].logit) || std::isnan(cur_p->data[i].p)) {
            return true;
        }
    }
    if (cur_p->selected < 0 || (size_t) cur_p->selected >= cur_p->size) {
        return false;
    }
    const llama_token_data & sel = cur_p->data[cur_p->selected];
    return std::isnan(sel.logit) || std::isnan(sel.p) || sel.logit == -INFINITY;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {
    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first, false);
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first, bool check_nonfinite) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
        if (check_nonfinite && common_sampler_sampled_nonfinite(gsmpl)) {
            return {};
        }

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        // do not accept draft tokens after an EOG - they are not output but would stay in the context
        // on replay the last token is from the target and can be EOG, so a trailing EOG is still accepted
        if (draft[i] != id || (llama_vocab_is_eog(vocab, id) && i + 1 < draft.size())) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
        if (check_nonfinite && common_sampler_sampled_nonfinite(gsmpl)) {
            return {};
        }

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

static float prob_of(const llama_token_data * data, size_t n, llama_token id) {
    for (size_t k = 0; k < n; ++k) {
        if (data[k].id == id) {
            return data[k].p;
        }
    }
    return 0.0f;
}

bool common_sampler_draw_has_history(const common_params_sampling & params) {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_SPEC_STATEFUL_MATCH");
        return env == nullptr || std::strcmp(env, "0") != 0;
    }();
    // Mirostat moves its surprise limit when it draws. Adaptive-p counts a token only if it is the one it drew, and does not
    // report its seed, so the uniforms of the rejection test would be the same ones in every reply.
    // All others keep nothing (dist and xtc: only their stream, one draw per token whatever the token is) or change in accept,
    // with the emitted token (penalties, dry, grammar, reasoning budget). tests/test-sampler-draw-history.cpp checks this list
    return enabled && (params.mirostat != 0 ||
            std::find(params.samplers.begin(), params.samplers.end(), COMMON_SAMPLER_TYPE_ADAPTIVE_P) != params.samplers.end());
}

// one position of the rejection test, see common_sampler_sample_and_accept_n_rejection(): the token is returned, not accepted
static llama_token common_sampler_sample_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, llama_token draft, const std::vector<llama_token_data> & draft_q, bool grammar_first, bool & accepted) {
    accepted = false;

    // draws come from the sampler's own stream, so they stay independent of what was drafted
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<llama_token_data> residual;
    std::vector<float>            q_by_id;

    std::vector<llama_token_data> cand; // candidate array masked by the grammar, if there is one

    // leaves the target distribution in the candidate array
    const llama_token id_tgt = common_sampler_sample(gsmpl, ctx, idx, grammar_first);

    // the test only reads p per candidate: sorting the whole vocabulary here cost about 10 ms per position
    const auto * cur_p = common_sampler_get_candidates(gsmpl, false);
    const auto & q     = draft_q;

    const bool masked = !grammar_first && grammar_should_apply(gsmpl);
    if (masked) {
        cand.assign(cur_p->data, cur_p->data + cur_p->size);
        llama_token_data_array arr = { cand.data(), cand.size(), -1, false };
        llama_sampler_apply(gsmpl->grmr, &arr);
    }

    // a candidate the grammar rejects carries no probability, whatever the target thinks
    auto p_raw = [&](size_t k) {
        return masked && cand[k].logit == -INFINITY ? 0.0f : cur_p->data[k].p;
    };

    // masking drops probability mass, so rescale what is left or the residual is over-weighted
    float p_sum = 0.0f;
    if (masked) {
        for (size_t k = 0; k < cur_p->size; ++k) {
            p_sum += p_raw(k);
        }
    }

    const float p_norm = masked && p_sum > 0.0f ? 1.0f/p_sum : 1.0f;

    auto p_of = [&](size_t k) {
        return p_raw(k)*p_norm;
    };

    // q_x is never 0 for a token the draft produced, but guard the divide
    const float q_x = prob_of(q.data(), q.size(), draft);

    // a failed softmax of the draft gives NaN for its whole list: the residual below would drop every token on it, valid
    // or not. Keep the token the target has drawn (LLAMA_SERVER_NONFINITE_GUARD=0: as before)
    if (!std::isfinite(q_x) && common_sampler_nonfinite_enabled()) {
        return id_tgt;
    }

    float p_x = 0.0f;
    for (size_t k = 0; k < cur_p->size; ++k) {
        if (cur_p->data[k].id == draft) {
            p_x = p_of(k);
            break;
        }
    }

    if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
        accepted = true;
        return draft;
    }

    // rejected: tokens outside q's support keep all of p
    // q indexed by token id (a sparse q, e.g. top-k candidates, would otherwise be scanned once per candidate)
    const size_t n_vocab = (size_t) llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    bool dense = q.size() == n_vocab;
    for (size_t k = 0; dense && k < q.size(); ++k) {
        dense = q[k].id == (llama_token) k;
    }
    if (!dense) {
        q_by_id.assign(n_vocab, 0.0f);
        for (const auto & e : q) {
            if (e.id >= 0 && (size_t) e.id < n_vocab) {
                q_by_id[e.id] = e.p;
            }
        }
    }
    residual.clear();
    float sum = 0.0f;
    for (size_t k = 0; k < cur_p->size; ++k) {
        const llama_token id = cur_p->data[k].id;
        const float q_id = id < 0 || (size_t) id >= n_vocab ? 0.0f : dense ? q[id].p : q_by_id[id];
        const float r = p_of(k) - q_id;
        if (r > 0.0f) {
            residual.push_back({ cur_p->data[k].id, 0.0f, r });
            sum += r;
        }
    }

    llama_token id = id_tgt;
    if (sum > 0.0f) {
        float u = uni(gsmpl->rng) * sum;
        id = residual.back().id;
        for (const auto & e : residual) {
            u -= e.p;
            if (u <= 0.0f) {
                id = e.id;
                break;
            }
        }
    }

    return id;
}

// Accept a drafted token with probability min(1, p/q), else draw from norm(max(0, p - q)).
// Preserves the target distribution exactly, and accepts more often than matching does when the
// draft samples instead of taking its argmax.
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first) {
    return common_sampler_sample_and_accept_n_rejection(gsmpl, ctx, idxs, draft, draft_q, grammar_first, false);
}

std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first, bool check_nonfinite) {
    GGML_ASSERT(idxs.size()    == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    GGML_ASSERT(draft_q.size() == draft.size() && "draft_q must have one entry per draft token");

    if (common_sampler_draw_has_history(gsmpl->params)) {
        return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first, check_nonfinite);
    }

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    size_t i = 0;
    for (; i < draft.size(); i++) {
        bool accepted;
        const llama_token id = common_sampler_sample_rejection(gsmpl, ctx, idxs[i], draft[i], draft_q[i], grammar_first, accepted);
        if (check_nonfinite && common_sampler_sampled_nonfinite(gsmpl)) {
            return {};
        }

        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);

        if (!accepted) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
        if (check_nonfinite && common_sampler_sampled_nonfinite(gsmpl)) {
            return {};
        }

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

float common_sampler_entropy(const struct common_sampler * gsmpl) {
    const auto & cur_p = gsmpl->cur_p;

    float res = 0.0f;
    for (size_t k = 0; k < std::min<size_t>(cur_p.size, 256); ++k) {
        const float p = cur_p.data[k].p;
        res -= p > 0.0f ? p*std::log(p) : 0.0f;
    }
    return res;
}

// Based on glimmer-turbo (MIT License, Copyright (c) 2026 The glimmer-turbo authors), see licenses/LICENSE-glimmer-turbo.
std::vector<llama_token> common_sampler_sample_and_accept_tree(struct common_sampler * gsmpl, struct llama_context * ctx, int idx0, const common_draft_tree & tree, std::vector<int32_t> & path, std::vector<float> * entropy, bool grammar_first, bool check_nonfinite) {
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    std::vector<llama_token> result;
    path.clear();

    for (int32_t v = 0; v >= 0;) {
        path.push_back(v);

        const auto & node = tree.nodes[v];

        // a drawn child is tested by rejection, the other children only match what the target takes itself
        llama_token id;
        bool accepted;
        if (node.drawn >= 0) {
            id = common_sampler_sample_rejection(gsmpl, ctx, idx0 + v, tree.nodes[node.drawn].id, node.q, grammar_first, accepted);
        } else {
            id = common_sampler_sample(gsmpl, ctx, idx0 + v, grammar_first);
        }
        if (check_nonfinite && common_sampler_sampled_nonfinite(gsmpl)) {
            return {};
        }

        if (entropy) {
            entropy->push_back(common_sampler_entropy(gsmpl));
        }

        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);

        v = llama_vocab_is_eog(vocab, id) ? -1 : tree.find(v, id);
    }

    return result;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl) {
    return llama_sampler_get_seed(gsmpl->chain);
}

bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return false;
    }

    return common_reasoning_budget_force(gsmpl->rbudget);
}

// helpers

llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort) {
    const auto tm = gsmpl->tm();

    auto * res = &gsmpl->cur_p;

    if (do_sort && !res->sorted) {
        // remember the selected token before sorting
        const llama_token id = res->data[res->selected].id;

        std::sort(res->data, res->data + res->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.p > b.p;
        });

        // restore the selected token after sorting
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }

        res->sorted = true;
    }

    return res;
}

llama_token common_sampler_last(const struct common_sampler * gsmpl) {
    return gsmpl->prev.rat(0);
}

bool common_sampler_top_k_logits(const float * logits, int32_t n_vocab, int32_t k, std::vector<llama_token_data> & out) {
    constexpr int32_t k_max = 128;

    // an insertion moves up to k values, so a large k is left to llama_sampler_top_k
    if (k < 1 || k > k_max || k >= n_vocab) {
        return false;
    }

    // the k largest logits so far, in descending order
    float top[k_max];

    out.clear();

    // insert into the sorted top[0, n), top[n] is overwritten
    const auto insert = [&](int32_t n, int32_t id, float v) {
        int32_t j = n;
        for (; j > 0 && top[j - 1] < v; --j) {
            top[j] = top[j - 1];
        }
        top[j] = v;
        out.push_back({ id, v, 0.0f });
    };

    for (int32_t i = 0; i < k; ++i) {
        if (std::isnan(logits[i])) {
            return false;
        }
        insert(i, i, logits[i]);
    }

    // std::partial_sort in llama_sampler_top_k skips each logit that is not above the k-th largest before it, so leave those out
    float thr = top[k - 1];

    // most blocks have no logit above thr: check a whole block before the per-element loop
    constexpr int32_t nb = 64;

    for (int32_t i = k; i < n_vocab; i += nb) {
        const int32_t ie = std::min(i + nb, n_vocab);

        int hit = 0;
        for (int32_t j = i; j < ie; ++j) {
            hit |= !(logits[j] <= thr);
        }
        if (!hit) {
            continue;
        }

        for (int32_t j = i; j < ie; ++j) {
            const float v = logits[j];
            if (std::isnan(v)) {
                return false;
            }
            if (v > thr) {
                insert(k - 1, j, v);
                thr = top[k - 1];
            }
        }
    }

    return true;
}

std::string common_sampler_print(const struct common_sampler * gsmpl) {
    std::string result = "logits ";

    for (int i = 0; i < llama_sampler_chain_n(gsmpl->chain); i++) {
        const auto * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        result += std::string("-> ");
        result += std::string(llama_sampler_name(smpl)) + " ";
    }

    return result;
}

std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx_main, int n) {
    n = std::min(n, (int) gsmpl->prev.size());

    if (n <= 0) {
        return "";
    }

    std::string result;
    result.reserve(8*n); // 8 is the average length of a token [citation needed], TODO: compute this from the vocab

    for (int i = n - 1; i >= 0; i--) {
        const llama_token id = gsmpl->prev.rat(i);

        GGML_ASSERT(id != LLAMA_TOKEN_NULL && "null token in the sampling history - should not happen");

        result += common_token_to_piece(ctx_main, id);
    }

    return result;
}

char common_sampler_type_to_chr(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return 'd';
        case COMMON_SAMPLER_TYPE_TOP_K:       return 'k';
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return 'y';
        case COMMON_SAMPLER_TYPE_TOP_P:       return 'p';
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return 's';
        case COMMON_SAMPLER_TYPE_MIN_P:       return 'm';
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return 't';
        case COMMON_SAMPLER_TYPE_XTC:         return 'x';
        case COMMON_SAMPLER_TYPE_INFILL:      return 'i';
        case COMMON_SAMPLER_TYPE_PENALTIES:   return 'e';
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return 'a';
        default : return '?';
    }
}

std::string common_sampler_type_to_str(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return "dry";
        case COMMON_SAMPLER_TYPE_TOP_K:       return "top_k";
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return "typ_p";
        case COMMON_SAMPLER_TYPE_TOP_P:       return "top_p";
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return "top_n_sigma";
        case COMMON_SAMPLER_TYPE_MIN_P:       return "min_p";
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return "temperature";
        case COMMON_SAMPLER_TYPE_XTC:         return "xtc";
        case COMMON_SAMPLER_TYPE_INFILL:      return "infill";
        case COMMON_SAMPLER_TYPE_PENALTIES:   return "penalties";
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return "adaptive_p";
        default : return "";
    }
}

std::vector<common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names) {
    // sampler names can be written multiple ways; generate aliases from canonical names
    static const auto sampler_name_map = []{
        // canonical sampler name mapping
        std::unordered_map<std::string, common_sampler_type> canonical_name_map {
            { "dry",         COMMON_SAMPLER_TYPE_DRY         },
            { "top_k",       COMMON_SAMPLER_TYPE_TOP_K       },
            { "top_p",       COMMON_SAMPLER_TYPE_TOP_P       },
            { "top_n_sigma", COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
            { "typ_p",       COMMON_SAMPLER_TYPE_TYPICAL_P   },
            { "min_p",       COMMON_SAMPLER_TYPE_MIN_P       },
            { "temperature", COMMON_SAMPLER_TYPE_TEMPERATURE },
            { "xtc",         COMMON_SAMPLER_TYPE_XTC         },
            { "infill",      COMMON_SAMPLER_TYPE_INFILL      },
            { "penalties",   COMMON_SAMPLER_TYPE_PENALTIES   },
            { "adaptive_p",  COMMON_SAMPLER_TYPE_ADAPTIVE_P  }
        };
        std::unordered_map<std::string, common_sampler_type> alias_name_map;
        for (const auto & entry : canonical_name_map) {
            const std::string & canonical = entry.first;
            if (canonical.find('_') == std::string::npos) {
                continue;
            }
            // kebab-case: "top-k", "min-p", etc.
            {
                std::string kebab_case = canonical;
                std::replace(kebab_case.begin(), kebab_case.end(), '_', '-');
                alias_name_map.insert({kebab_case, entry.second});
            }
            // no dash: "topk", "minp", etc.
            {
                std::string no_dash = canonical;
                no_dash.erase(std::remove(no_dash.begin(), no_dash.end(), '_'), no_dash.end());
                alias_name_map.insert({no_dash, entry.second});
            }
        }
        // misc. aliases
        alias_name_map.insert({"nucleus", COMMON_SAMPLER_TYPE_TOP_P});
        alias_name_map.insert({"temp",    COMMON_SAMPLER_TYPE_TEMPERATURE});
        alias_name_map.insert({"typ",     COMMON_SAMPLER_TYPE_TYPICAL_P});
        // include aliases + canonical names in the complete mapping
        alias_name_map.merge(canonical_name_map);
        return alias_name_map;
    }();

    std::vector<common_sampler_type> samplers;
    samplers.reserve(names.size());

    for (const auto & name : names) {
        std::string name_lower = name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        auto sampler = sampler_name_map.find(name_lower);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
            continue;
        }
        LOG_WRN("%s: unable to match sampler by name '%s'\n", __func__, name_lower.c_str());
    }

    return samplers;
}

std::vector<common_sampler_type> common_sampler_types_from_chars(const std::string & chars) {
    std::unordered_map<char, common_sampler_type> sampler_name_map = {
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_DRY),         COMMON_SAMPLER_TYPE_DRY },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_K),       COMMON_SAMPLER_TYPE_TOP_K },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TYPICAL_P),   COMMON_SAMPLER_TYPE_TYPICAL_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_P),       COMMON_SAMPLER_TYPE_TOP_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_N_SIGMA), COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_MIN_P),       COMMON_SAMPLER_TYPE_MIN_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TEMPERATURE), COMMON_SAMPLER_TYPE_TEMPERATURE },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_XTC),         COMMON_SAMPLER_TYPE_XTC },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_INFILL),      COMMON_SAMPLER_TYPE_INFILL },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_PENALTIES),   COMMON_SAMPLER_TYPE_PENALTIES },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_ADAPTIVE_P),  COMMON_SAMPLER_TYPE_ADAPTIVE_P },
    };

    std::vector<common_sampler_type> samplers;
    samplers.reserve(chars.size());

    for (const auto & c : chars) {
        const auto sampler = sampler_name_map.find(c);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
        } else {
            LOG_WRN("%s: unable to match sampler by char '%c'\n", __func__, c);
        }
    }

    return samplers;
}

void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens) {
    GGML_ASSERT(vocab != nullptr);
    for (const auto & t : tokens) {
        auto ids = common_tokenize(vocab, t, false, true);
        if (ids.size() == 1) {
            sampling.preserved_tokens.insert(ids[0]);
        }
    }
}

void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers) {
    GGML_ASSERT(vocab != nullptr);
    for (auto & trigger : triggers) {
        if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
            const auto & word = trigger.value;
            auto ids = common_tokenize(vocab, word, false, true);
            if (ids.size() == 1) {
                auto token = ids[0];
                if (std::find(sampling.preserved_tokens.begin(), sampling.preserved_tokens.end(), (llama_token) token) == sampling.preserved_tokens.end()) {
                    throw std::runtime_error("Grammar trigger word should be marked as preserved token: " + word);
                }
                common_grammar_trigger token_trigger;
                token_trigger.type  = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                token_trigger.value = word;
                token_trigger.token = token;
                sampling.grammar_triggers.push_back(std::move(token_trigger));
            } else {
                sampling.grammar_triggers.push_back({COMMON_GRAMMAR_TRIGGER_TYPE_WORD, word});
            }
        } else {
            sampling.grammar_triggers.push_back(std::move(trigger));
        }
    }
    if (sampling.grammar_lazy && sampling.grammar_triggers.empty()) {
        throw std::runtime_error("Error: no triggers set for lazy grammar!");
    }
}
