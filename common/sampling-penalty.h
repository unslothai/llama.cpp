// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include <atomic>
#include <cstdint>

// On by default. LLAMA_PENALTY_SCAN=0 restores the full-vocabulary fill for every row.
static inline bool common_penalty_scan_enabled() {
    static const char * env = std::getenv("LLAMA_PENALTY_SCAN");
    static const bool on = !(env && std::strcmp(env, "0") == 0);
    return on;
}

// rows the scan shortlisted / rows it declined (they took the full fill); printed with LLAMA_PENALTY_SCAN_STATS set
static std::atomic<uint64_t> g_penalty_scan_n_fast{0};
static std::atomic<uint64_t> g_penalty_scan_n_full{0};

// Only the built-in CPU chain with a non-increasing, pointwise prefix can use raw logits as bounds.
// Probe the actual history without accepting tokens. No random sampler runs until the normal chain.
static inline bool common_penalty_scan(const common_params_sampling & p, llama_sampler * chain,
                                      const float * logits, int n, llama_token_data * out) {
    const int k = p.top_k;
    if (n < 4096 || p.backend_sampling || p.mirostat || k < 1 || k > 128 || p.penalty_last_n <= 0 ||
        !(p.penalty_repeat >= 1 && std::isfinite(p.penalty_repeat)) ||
        !(p.penalty_freq >= 0 && std::isfinite(p.penalty_freq)) ||
        !(p.penalty_present >= 0 && std::isfinite(p.penalty_present)) ||
        (p.penalty_repeat == 1 && p.penalty_freq == 0 && p.penalty_present == 0)) {
        return false;
    }
    for (const auto & b : p.logit_bias) {
        if (b.bias != -INFINITY) {
            return false;
        }
    }

    // common_sampler_init prepends one optional bias sampler (including model suppressions).
    int pos = 0;
    auto named = [&](const char * name) {
        auto * s = llama_sampler_chain_get(chain, pos);
        return s && std::strcmp(llama_sampler_name(s), name) == 0;
    };
    auto * mask = named("logit-bias") ? llama_sampler_chain_get(chain, pos++) : nullptr;
    if (!named("penalties") || p.samplers.empty() || p.samplers.front() != COMMON_SAMPLER_TYPE_PENALTIES) {
        return false;
    }
    auto * penalties = llama_sampler_chain_get(chain, pos++);
    if (named("?dry")) {
        ++pos;
    }
    if (named("?top-n-sigma")) {
        ++pos;
    }
    if (!named("top-k")) {
        return false;
    }

    constexpr int block = 32;
    llama_token_data buf[512 + block];
    int kept = 0, used = 0;
    float cutoff = -INFINITY;
    auto better = [](const llama_token_data & a, const llama_token_data & b) { return a.logit > b.logit; };
    auto score = [&]() {
        if (used > kept) {
            llama_token_data_array tail = { buf + kept, size_t(used - kept), -1, false };
            llama_sampler_apply(mask, &tail);
            llama_sampler_apply(penalties, &tail);
        }
    };
    for (int i = 0; i < n; ) {
        const int len = std::min(block, n - i);
        int hit = len != block;
        if (!hit) {
            for (int j = 0; j < block; ++j) {
                hit |= !(logits[i + j] <= cutoff);
            }
        }
        if (hit) {
            for (int j = i; j < i + len; ++j) {
                const float x = logits[j];
                if (!(x < INFINITY)) {
                    return false;
                }
                if (x > cutoff) {
                    buf[used++] = { j, x, 0.0f };
                }
            }
        }
        i += len;
        if (used >= 512) {
            score();
            // Keep an extra witness for ties. A skipped logit cannot exceed the adjusted (k+1)st.
            std::nth_element(buf, buf + k, buf + used, better);
            cutoff = buf[k].logit;
            used = kept = k + 1;
        }
    }
    if (used <= k) {
        return false;
    }
    score();
    std::partial_sort(buf, buf + k + 1, buf + used, better);
    for (int i = 0; i < k; ++i) {
        if (!(buf[i].logit > buf[i + 1].logit)) {
            return false;
        }
    }
    // Replay the original prefix on raw winners. Preserve every downstream sampler and RNG draw.
    for (int i = 0; i < k; ++i) {
        const llama_token id = buf[i].id;
        out[i] = { id, logits[id], 0.0f };
    }
    return true;
}
