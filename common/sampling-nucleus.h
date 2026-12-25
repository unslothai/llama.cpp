// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) && defined(__GLIBC__) && (defined(__GNUC__) || defined(__clang__))
#include <cfenv>
#include <immintrin.h>
#define LLAMA_NUCLEUS_EXPF4 1
#endif

// Opt-in switch: LLAMA_DEV_TOPK_NUCLEUS=1 enables zero-D2H device top-k settlement and zero-alloc host nucleus
// shortlisting for top_k <= 0 chains with active min_p and/or top_p ("trace" also prints summary stats on free).
static inline int common_nucleus_mode() {
    static const int mode = [] {
        const char * e = std::getenv("LLAMA_DEV_TOPK_NUCLEUS");
        if (!e || *e == '\0' || std::strcmp(e, "0") == 0) {
            return 0;
        }
        if (std::strcmp(e, "trace") == 0) {
            return 2;
        }
        return std::atoi(e) != 0 ? 1 : 0;
    }();
    return mode;
}

static std::atomic<uint64_t> g_nucleus_n_dev_topk{0};
static std::atomic<uint64_t> g_nucleus_n_host_scan{0};
static std::atomic<uint64_t> g_nucleus_n_full{0};

static inline void common_nucleus_log_engaged_once(
        const char * tier, const char * kind, int32_t n_vocab, float top_p, float min_p, size_t kept) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        LOG_WRN("common_sampler: LLAMA_DEV_TOPK_NUCLEUS engaged (%s, %s, n_vocab=%d, top_p=%.3f, min_p=%.3f, kept=%zu)\n",
                tier, kind, n_vocab, top_p, min_p, kept);
    }
}

enum common_nucleus_kind {
    COMMON_NUCLEUS_NONE  = 0,
    COMMON_NUCLEUS_MIN_P = 1,
    COMMON_NUCLEUS_TOP_P = 2,
};

struct common_nucleus_plan {
    common_nucleus_kind kind                = COMMON_NUCLEUS_NONE;
    int32_t             pos_after_top_p     = 0;
    int32_t             pos_after_min_p     = 0;
    bool                has_following_min_p = false;
};

static inline common_nucleus_plan common_nucleus_inspect_chain(
        const common_params_sampling & p, struct llama_sampler * chain) {
    common_nucleus_plan plan;
    if (common_nucleus_mode() == 0 || !chain || p.mirostat != 0 || p.top_k > 0 || !(p.temp > 0.0f)) {
        return plan;
    }
    for (const auto & b : p.logit_bias) {
        if (b.bias != -INFINITY) {
            return plan;
        }
    }

    const int32_t n_chain = llama_sampler_chain_n(chain);
    if (n_chain < 2) {
        return plan;
    }
    struct llama_sampler * s_last = llama_sampler_chain_get(chain, n_chain - 1);
    if (!s_last || std::strcmp(llama_sampler_name(s_last), "dist") != 0) {
        return plan;
    }

    int32_t pos = 0;
    {
        struct llama_sampler * s0 = llama_sampler_chain_get(chain, 0);
        const char * n0 = s0 ? llama_sampler_name(s0) : "";
        if (std::strcmp(n0, "logit-bias") == 0) {
            pos = 1;
        }
    }

    for (; pos < n_chain - 1; ++pos) {
        struct llama_sampler * s = llama_sampler_chain_get(chain, pos);
        const char * name = s ? llama_sampler_name(s) : "";
        if (name[0] == '?') {
            continue;
        }
        if (std::strcmp(name, "min-p") == 0) {
            if (!(p.min_p > 0.0f && p.min_p <= 1.0f && std::isfinite(p.min_p))) {
                return {};
            }
            plan.kind            = COMMON_NUCLEUS_MIN_P;
            plan.pos_after_min_p = pos + 1;
            return plan;
        }
        if (std::strcmp(name, "top-p") == 0) {
            if (!(p.top_p > 0.0f && p.top_p < 1.0f && std::isfinite(p.top_p))) {
                return {};
            }
            plan.kind            = COMMON_NUCLEUS_TOP_P;
            plan.pos_after_top_p = pos + 1;

            bool seen_other = false;
            for (int32_t r = pos + 1; r < n_chain - 1; ++r) {
                struct llama_sampler * sr = llama_sampler_chain_get(chain, r);
                const char * rname = sr ? llama_sampler_name(sr) : "";
                if (rname[0] == '?') {
                    continue;
                }
                if (!seen_other && !plan.has_following_min_p && std::strcmp(rname, "min-p") == 0) {
                    if (!(p.min_p > 0.0f && p.min_p <= 1.0f && std::isfinite(p.min_p))) {
                        return {};
                    }
                    plan.has_following_min_p = true;
                    plan.pos_after_min_p     = r + 1;
                    continue;
                }
                if (std::strcmp(rname, "min-p") == 0 ||
                        std::strcmp(rname, "typical") == 0 ||
                        std::strcmp(rname, "temp-ext") == 0 ||
                        std::strcmp(rname, "temp") == 0) {
                    seen_other = true;
                    continue;
                }
                return {};
            }
            return plan;
        }
        return {};
    }
    return {};
}

struct common_nucleus_mask {
    static constexpr int32_t STACK_CAP = 64;
    llama_token              stack_ids[STACK_CAP];
    std::vector<llama_token> heap_ids;
    const llama_token *      ids = nullptr;
    int32_t                  n   = 0;

    void init(const std::vector<llama_logit_bias> & bias, const llama_vocab * vocab, int32_t n_vocab) {
        int32_t n_sup = 0;
        const llama_token * sup = llama_vocab_get_suppress_tokens(vocab, &n_sup);
        const size_t total = bias.size() + (size_t) std::max<int32_t>(0, n_sup);
        if (total == 0) {
            ids = stack_ids;
            n   = 0;
            return;
        }
        llama_token * dst = stack_ids;
        if (total > (size_t) STACK_CAP) {
            heap_ids.resize(total);
            dst = heap_ids.data();
        }
        int32_t k = 0;
        for (const auto & b : bias) {
            if (b.token >= 0 && b.token < n_vocab) {
                dst[k++] = b.token;
            }
        }
        for (int32_t i = 0; i < n_sup; ++i) {
            if (sup[i] >= 0 && sup[i] < n_vocab) {
                dst[k++] = sup[i];
            }
        }
        std::sort(dst, dst + k);
        n   = (int32_t) (std::unique(dst, dst + k) - dst);
        ids = dst;
    }

    inline bool contains(llama_token id) const {
        if (n == 0) {
            return false;
        }
        if (n <= 8) {
            for (int32_t i = 0; i < n; ++i) {
                if (ids[i] == id) {
                    return true;
                }
            }
            return false;
        }
        return std::binary_search(ids, ids + n, id);
    }
};

#ifdef LLAMA_NUCLEUS_EXPF4
// Bit-exact 4-wide AVX2+FMA equivalent of glibc's FMA expf (same polynomial/table and runtime self-probe as llama-sampler.cpp).
static const uint64_t common_nucleus_exp2f_tab[32] = {
    0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
    0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
    0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL,
    0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
    0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
    0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
    0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL,
};

__attribute__((target("avx2,fma")))
static inline __m128 common_nucleus_expf4(__m128 x, int & special) {
    const __m128i abstop = _mm_and_si128(_mm_srli_epi32(_mm_castps_si128(x), 20), _mm_set1_epi32(0x7ff));
    const __m128 smask = _mm_castsi128_ps(_mm_cmpgt_epi32(abstop, _mm_set1_epi32(0x42a)));
    special = _mm_movemask_ps(smask);
    x = _mm_blendv_ps(x, _mm_setzero_ps(), smask);

    const __m256d xd  = _mm256_cvtps_pd(x);
    const __m256d inv = _mm256_set1_pd(0x1.71547652b82fep+5);
    const __m256d sh  = _mm256_set1_pd(0x1.8p+52);
    __m256d kd = _mm256_fmadd_pd(inv, xd, sh);
    const __m256i ki = _mm256_castpd_si256(kd);
    kd = _mm256_sub_pd(kd, sh);
    const __m256d r = _mm256_fmsub_pd(inv, xd, kd);
    __m256i t = _mm256_i64gather_epi64((const long long *) common_nucleus_exp2f_tab, _mm256_and_si256(ki, _mm256_set1_epi64x(31)), 8);
    t = _mm256_add_epi64(t, _mm256_slli_epi64(ki, 47));
    const __m256d z  = _mm256_fmadd_pd(r, _mm256_set1_pd(0x1.c6af84b912394p-20), _mm256_set1_pd(0x1.ebfce50fac4f3p-13));
    const __m256d r2 = _mm256_mul_pd(r, r);
    __m256d y = _mm256_fmadd_pd(r, _mm256_set1_pd(0x1.62e42ff0c52d6p-6), _mm256_set1_pd(1.0));
    y = _mm256_fmadd_pd(z, r2, y);
    y = _mm256_mul_pd(y, _mm256_castsi256_pd(t));
    return _mm256_cvtpd_ps(y);
}

__attribute__((target("avx2,fma")))
static float common_nucleus_sum_exp_avx2(
        const float * logits, int32_t n_vocab, float max_l, const common_nucleus_mask & mask) {
    const __m128 m = _mm_set1_ps(max_l);
    float cum_sum = 0.0f;
    int32_t mask_pos = 0;
    int32_t i = 0;
    for (; i + 4 <= n_vocab; i += 4) {
        while (mask_pos < mask.n && mask.ids[mask_pos] < i) {
            ++mask_pos;
        }
        float x0 = logits[i + 0];
        float x1 = logits[i + 1];
        float x2 = logits[i + 2];
        float x3 = logits[i + 3];
        if (mask_pos < mask.n && mask.ids[mask_pos] < i + 4) {
            for (int32_t mp = mask_pos; mp < mask.n && mask.ids[mp] < i + 4; ++mp) {
                const int32_t lane = mask.ids[mp] - i;
                if (lane == 0) { x0 = -INFINITY; }
                if (lane == 1) { x1 = -INFINITY; }
                if (lane == 2) { x2 = -INFINITY; }
                if (lane == 3) { x3 = -INFINITY; }
            }
        }
        const __m128 xv = _mm_sub_ps(_mm_setr_ps(x0, x1, x2, x3), m);
        int special = 0;
        alignas(16) float pv[4];
        _mm_store_ps(pv, common_nucleus_expf4(xv, special));
        if (special) {
            alignas(16) float xs[4];
            _mm_store_ps(xs, xv);
            for (int j = 0; j < 4; ++j) {
                if (special & (1 << j)) {
                    pv[j] = expf(xs[j]);
                }
            }
        }
        cum_sum += pv[0];
        cum_sum += pv[1];
        cum_sum += pv[2];
        cum_sum += pv[3];
    }
    for (; i < n_vocab; ++i) {
        const float v = mask.contains(i) ? -INFINITY : logits[i];
        cum_sum += expf(v - max_l);
    }
    return cum_sum;
}

__attribute__((noinline, target("avx2,fma")))
static bool common_nucleus_expf4_probe() {
    std::vector<float> xs;
    xs.reserve(32000);
    for (uint32_t u = 0x80000000u; u <= 0xc2d00000u; u += 2053) {
        float x;
        std::memcpy(&x, &u, sizeof(x));
        xs.push_back(x);
    }
    for (float x : { 0.0f, -0.0f, -87.99f, -88.0f, -88.72f, -103.0f, -103.97f, -104.0f, -1e-30f, -INFINITY }) {
        xs.push_back(x);
    }
    while (xs.size() % 4 != 0) {
        xs.push_back(0.0f);
    }
    fenv_t env;
    feholdexcept(&env);
    bool match = true;
    for (size_t i = 0; i < xs.size(); i += 4) {
        const __m128 xv = _mm_loadu_ps(xs.data() + i);
        int special = 0;
        alignas(16) float got[4];
        _mm_store_ps(got, common_nucleus_expf4(xv, special));
        if (special) {
            for (int j = 0; j < 4; ++j) {
                if (special & (1 << j)) {
                    got[j] = expf(xs[i + j]);
                }
            }
        }
        float ref[4];
        for (int j = 0; j < 4; ++j) {
            ref[j] = expf(xs[i + j]);
        }
        if (std::memcmp(got, ref, sizeof(ref)) != 0) {
            match = false;
            break;
        }
    }
    fesetenv(&env);
    return match;
}

static inline bool common_nucleus_expf4_ok() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && common_nucleus_expf4_probe();
    return ok;
}
#endif // LLAMA_NUCLEUS_EXPF4

// Settle a descending-sorted unmasked top-p shortlist without reading the excluded vocabulary tail when either:
//  (Case I)  following min-p provably dominates top-p using the lower bound on Z_full alone (no tail bound needed), or
//  (Case II) the sandwich [Z_lo, Z_hi] from floor_val agrees on the exact top-p cutoff index with strict tie separation.
static inline bool common_nucleus_try_settle_top_p(
        const common_params_sampling & params,
        const common_nucleus_plan    & plan,
        std::vector<llama_token_data> & cur,
        float                          floor_val,
        int32_t                        n_examined_raw,
        int32_t                        n_vocab,
        llama_token_data_array       & cur_p,
        int32_t                      & chain_start_idx) {
    const int32_t m = (int32_t) cur.size();
    if (m < 2 || n_vocab <= 0) {
        return false;
    }
    const double gamma = (double) n_vocab * (double) FLT_EPSILON;
    if (!(gamma < 0.25)) {
        return false;
    }
    const float max_l = cur[0].logit;
    if (!std::isfinite(max_l)) {
        return false;
    }

    float  e_buf[2052];
    float * e = m <= 2052 ? e_buf : nullptr;
    std::vector<float> e_vec;
    if (!e) {
        e_vec.resize(m);
        e = e_vec.data();
    }

    double z_head = 0.0;
    for (int32_t j = 0; j < m; ++j) {
        e[j] = expf(cur[j].logit - max_l);
        z_head += (double) e[j];
    }
    if (!(z_head > 0.0) || !std::isfinite(z_head)) {
        return false;
    }

    const double  z_lo     = z_head * (1.0 - gamma);
    const int32_t min_keep = (int32_t) std::max<size_t>(1, params.min_keep);
    const double  eps_sum  = 4096.0 * (double) FLT_EPSILON;

    // Case I: top-p immediately followed by min-p, and min-p's threshold lies strictly above floor_val and cuts at or
    // before the earliest index top-p could possibly reach on the full vocabulary.
    if (plan.has_following_min_p) {
        const float min_logit = max_l + logf(params.min_p);
        if (floor_val < min_logit) {
            int32_t k_mp = 0;
            while (k_mp < m && cur[k_mp].logit >= min_logit) {
                ++k_mp;
            }
            if (k_mp >= min_keep) {
                bool dom = (k_mp == 1);
                if (!dom && k_mp >= 2) {
                    if (k_mp - 1 < min_keep) {
                        dom = true;
                    } else {
                        double pref = 0.0;
                        for (int32_t j = 0; j <= k_mp - 2; ++j) {
                            pref += (double) e[j];
                        }
                        const double s_hi = (pref / z_lo) * (1.0 + eps_sum);
                        dom = s_hi < (double) params.top_p;
                    }
                }
                if (dom) {
                    bool strict_ok = true;
                    for (int32_t j = 1; j < k_mp; ++j) {
                        if (!(cur[j - 1].logit > cur[j].logit)) {
                            strict_ok = false;
                            break;
                        }
                    }
                    if (strict_ok) {
                        cur.resize(k_mp);
                        cur_p           = { cur.data(), cur.size(), -1, true };
                        chain_start_idx = plan.pos_after_min_p;
                        return true;
                    }
                }
            }
        }
    }

    // Case II: [Z_lo, Z_hi] sandwich settles the exact top-p cutoff index directly.
    const int64_t n_tail  = std::max<int64_t>(0, (int64_t) n_vocab - (int64_t) n_examined_raw);
    const double  e_floor = floor_val > -INFINITY ? (double) expf(floor_val - max_l) : 0.0;
    const double  z_hi    = (z_head + (double) n_tail * e_floor) * (1.0 + gamma);
    if (!std::isfinite(z_hi) || !(z_hi > 0.0)) {
        return false;
    }

    double pref = 0.0;
    for (int32_t i = 0; i < m - 1; ++i) {
        const double pref_prev = pref;
        pref += (double) e[i];
        if (i + 1 < min_keep) {
            continue;
        }
        const double s_lo = (pref / z_hi) * (1.0 - eps_sum);
        if (s_lo >= (double) params.top_p) {
            if (i >= min_keep) {
                const double s_hi_prev = (pref_prev / z_lo) * (1.0 + eps_sum);
                if (!(s_hi_prev < (double) params.top_p)) {
                    return false;
                }
            }
            for (int32_t j = 1; j <= i + 1; ++j) {
                if (!(cur[j - 1].logit > cur[j].logit)) {
                    return false;
                }
            }
            cur.resize(i + 1);
            cur_p           = { cur.data(), cur.size(), -1, true };
            chain_start_idx = plan.pos_after_top_p;
            return true;
        }
    }
    return false;
}

// Tier 1: settle min_p / top_p directly from the retained device top-k (zero full-row PCIe D2H).
static inline bool common_nucleus_set_logits_dev_topk(
        struct llama_context          * ctx,
        int                             idx,
        const common_params_sampling  & params,
        struct llama_sampler          * chain,
        struct llama_sampler          * grmr,
        struct llama_sampler          * rbudget,
        std::vector<llama_token_data> & cur,
        llama_token_data_array        & cur_p,
        int32_t                       & chain_start_idx) {
    if (grmr != nullptr) {
        return false;
    }
    const common_nucleus_plan plan = common_nucleus_inspect_chain(params, chain);
    if (plan.kind == COMMON_NUCLEUS_NONE) {
        return false;
    }

    const llama_token * ids  = nullptr;
    const float       * vals = nullptr;
    const int32_t n = llama_get_logits_topk_ith(ctx, idx, &ids, &vals);
    if (n < 2) {
        return false;
    }

    if (rbudget) {
        llama_token_data probe[2] = { { 0, 0.0f, 0.0f }, { 1, 0.0f, 0.0f } };
        llama_token_data_array probe_p = { probe, 2, -1, false };
        llama_sampler_apply(rbudget, &probe_p);
        if (probe[0].logit != 0.0f || probe[1].logit != 0.0f) {
            return false;
        }
    }

    const llama_vocab * vocab   = llama_model_get_vocab(llama_get_model(ctx));
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);

    common_nucleus_mask mask;
    mask.init(params.logit_bias, vocab, n_vocab);

    float floor_val = vals[0];
    cur.clear();
    for (int32_t i = 0; i < n; ++i) {
        if (!std::isfinite(vals[i])) {
            return false;
        }
        floor_val = std::min(floor_val, vals[i]);
        if (ids[i] >= 0 && ids[i] < n_vocab && !mask.contains(ids[i])) {
            cur.push_back(llama_token_data{ ids[i], vals[i], 0.0f });
        }
    }
    if (cur.empty()) {
        return false;
    }

    if (plan.kind == COMMON_NUCLEUS_MIN_P) {
        float max_l = cur[0].logit;
        for (size_t i = 1; i < cur.size(); ++i) {
            max_l = std::max(max_l, cur[i].logit);
        }
        const float min_logit = max_l + logf(params.min_p);
        if (!(floor_val < min_logit)) {
            return false;
        }
        size_t w = 0;
        for (size_t i = 0; i < cur.size(); ++i) {
            if (cur[i].logit >= min_logit) {
                cur[w++] = cur[i];
            }
        }
        const size_t min_keep = std::max<size_t>(1, params.min_keep);
        if (w < min_keep) {
            return false;
        }
        cur.resize(w);
        std::sort(cur.begin(), cur.end(), [](const llama_token_data & a, const llama_token_data & b) {
            return a.id < b.id;
        });
        cur_p           = { cur.data(), cur.size(), -1, false };
        chain_start_idx = 0;
        g_nucleus_n_dev_topk.fetch_add(1, std::memory_order_relaxed);
        common_nucleus_log_engaged_once("dev_topk", "min_p", n_vocab, params.top_p, params.min_p, cur.size());
        return true;
    }

    std::sort(cur.begin(), cur.end(), [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit;
    });
    if (common_nucleus_try_settle_top_p(params, plan, cur, floor_val, n, n_vocab, cur_p, chain_start_idx)) {
        g_nucleus_n_dev_topk.fetch_add(1, std::memory_order_relaxed);
        common_nucleus_log_engaged_once("dev_topk", "top_p", n_vocab, params.top_p, params.min_p, cur.size());
        return true;
    }
    return false;
}

// Tier 2: zero-alloc host logits scan for min_p / top_p when logits are already on host or Tier 1 declined.
static inline bool common_nucleus_scan_host(
        const float                   * logits,
        int32_t                         n_vocab,
        const common_params_sampling  & params,
        struct llama_sampler          * chain,
        const llama_vocab             * vocab,
        std::vector<llama_token_data> & cur,
        llama_token_data_array        & cur_p,
        int32_t                       & chain_start_idx) {
    if (n_vocab < 512 || params.backend_sampling) {
        return false;
    }
    const common_nucleus_plan plan = common_nucleus_inspect_chain(params, chain);
    if (plan.kind == COMMON_NUCLEUS_NONE) {
        return false;
    }

    common_nucleus_mask mask;
    mask.init(params.logit_bias, vocab, n_vocab);
    const size_t min_keep = std::max<size_t>(1, params.min_keep);

    if (plan.kind == COMMON_NUCLEUS_MIN_P) {
        float max_l = -INFINITY;
        int32_t mask_pos = 0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            const float x = logits[i];
            if (x != x || x == INFINITY) {
                g_nucleus_n_full.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            if (mask_pos < mask.n && mask.ids[mask_pos] == i) {
                ++mask_pos;
                continue;
            }
            if (x > max_l) {
                max_l = x;
            }
        }
        if (!(max_l > -INFINITY)) {
            g_nucleus_n_full.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        const float min_logit = max_l + logf(params.min_p);
        cur.clear();
        constexpr int32_t B = 32;
        int32_t i = 0;
        for (; i + B <= n_vocab; i += B) {
            const float * x = logits + i;
            int hit = 0;
            for (int32_t j = 0; j < B; ++j) {
                hit |= !(x[j] < min_logit);
            }
            if (hit) {
                for (int32_t j = 0; j < B; ++j) {
                    if (x[j] >= min_logit && !mask.contains(i + j)) {
                        cur.push_back(llama_token_data{ i + j, x[j], 0.0f });
                    }
                }
            }
        }
        for (; i < n_vocab; ++i) {
            if (logits[i] >= min_logit && !mask.contains(i)) {
                cur.push_back(llama_token_data{ i, logits[i], 0.0f });
            }
        }
        if (cur.size() < min_keep) {
            g_nucleus_n_full.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        cur_p           = { cur.data(), cur.size(), -1, false };
        chain_start_idx = 0;
        g_nucleus_n_host_scan.fetch_add(1, std::memory_order_relaxed);
        common_nucleus_log_engaged_once("host_scan", "min_p", n_vocab, params.top_p, params.min_p, cur.size());
        return true;
    }

    // COMMON_NUCLEUS_TOP_P: Pass 1 extracts max_l and top K_CAP = 256 unmasked candidates via min-heap threshold filter.
    constexpr int32_t K_CAP = 256;
    llama_token_data heap[K_CAP];
    int32_t n_heap = 0;
    float   thr    = -INFINITY;
    float   max_l  = -INFINITY;

    auto heap_gt = [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit; // min-heap comparator for std::make_heap / push_heap / pop_heap
    };

    auto consider = [&](llama_token id, float x) {
        if (x > max_l) {
            max_l = x;
        }
        if (n_heap < K_CAP) {
            heap[n_heap++] = llama_token_data{ id, x, 0.0f };
            if (n_heap == K_CAP) {
                std::make_heap(heap, heap + K_CAP, heap_gt);
                thr = heap[0].logit;
            }
        } else if (x > thr) {
            std::pop_heap(heap, heap + K_CAP, heap_gt);
            heap[K_CAP - 1] = llama_token_data{ id, x, 0.0f };
            std::push_heap(heap, heap + K_CAP, heap_gt);
            thr = heap[0].logit;
        }
    };

    constexpr int32_t B = 32;
    int32_t i = 0;
    for (; i + B <= n_vocab; i += B) {
        const float * x = logits + i;
        const float th  = thr;
        int hit = 0;
        for (int32_t j = 0; j < B; ++j) {
            hit |= !(x[j] <= th);
        }
        if (hit) {
            for (int32_t j = 0; j < B; ++j) {
                const float v = x[j];
                if (v != v || v == INFINITY) {
                    g_nucleus_n_full.fetch_add(1, std::memory_order_relaxed);
                    return false;
                }
                if ((n_heap < K_CAP || v > thr) && !mask.contains(i + j)) {
                    consider(i + j, v);
                }
            }
        }
    }
    for (; i < n_vocab; ++i) {
        const float v = logits[i];
        if (v != v || v == INFINITY) {
            g_nucleus_n_full.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        if ((n_heap < K_CAP || v > thr) && !mask.contains(i)) {
            consider(i, v);
        }
    }

    if (n_heap < 2 || !(max_l > -INFINITY)) {
        g_nucleus_n_full.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    const float floor_val = (n_heap == K_CAP) ? heap[0].logit : -INFINITY;
    cur.assign(heap, heap + n_heap);
    std::sort(cur.begin(), cur.end(), [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit;
    });

    // Try settling after Pass 1 alone (skips the full-vocab expf pass whenever min_p dominates or the 256th logit gap suffices).
    if (common_nucleus_try_settle_top_p(
            params, plan, cur, floor_val, (n_heap == K_CAP ? K_CAP : n_vocab), n_vocab, cur_p, chain_start_idx)) {
        g_nucleus_n_host_scan.fetch_add(1, std::memory_order_relaxed);
        common_nucleus_log_engaged_once("host_scan_1pass", "top_p", n_vocab, params.top_p, params.min_p, cur.size());
        return true;
    }

    // Pass 2: compute exact 0-ULP sequential float cum_sum matching llama_sampler_softmax_impl, then divide <= 255 top candidates.
    float cum_sum = 0.0f;
#ifdef LLAMA_NUCLEUS_EXPF4
    if (common_nucleus_expf4_ok()) {
        cum_sum = common_nucleus_sum_exp_avx2(logits, n_vocab, max_l, mask);
    } else
#endif
    {
        for (int32_t id = 0; id < n_vocab; ++id) {
            const float v = mask.contains(id) ? -INFINITY : logits[id];
            cum_sum += expf(v - max_l);
        }
    }

    if (!std::isfinite(cum_sum) || !(cum_sum > 0.0f)) {
        g_nucleus_n_full.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    float   run_sum  = 0.0f;
    int32_t last_idx = -1;
    for (int32_t k = 0; k < n_heap - 1; ++k) {
        const float pk = expf(cur[k].logit - max_l) / cum_sum;
        cur[k].p = pk;
        run_sum += pk;
        if (run_sum >= params.top_p && (size_t) (k + 1) >= min_keep) {
            last_idx = k + 1;
            break;
        }
    }
    if (last_idx < 1 && n_vocab > K_CAP) {
        // Rare high-entropy row (> 255 tokens needed for top_p): widen shortlist to 2048 so we avoid stock top_p's
        // full-vocab 262K sort (~25 ms) while keeping the 256-heap fast path on the >90% common case.
        constexpr int32_t K_WIDE = 2048;
        std::vector<llama_token_data> wheap;
        wheap.reserve(K_WIDE);
        float wthr = -INFINITY;
        int32_t wi = 0;
        for (; wi + B <= n_vocab; wi += B) {
            const float * x = logits + wi;
            const float th  = wthr;
            int hit = 0;
            for (int32_t j = 0; j < B; ++j) {
                hit |= !(x[j] <= th);
            }
            if (hit) {
                for (int32_t j = 0; j < B; ++j) {
                    const float v = x[j];
                    if (((int32_t) wheap.size() < K_WIDE || v > wthr) && !mask.contains(wi + j)) {
                        if ((int32_t) wheap.size() < K_WIDE) {
                            wheap.push_back(llama_token_data{ wi + j, v, 0.0f });
                            if ((int32_t) wheap.size() == K_WIDE) {
                                std::make_heap(wheap.begin(), wheap.end(), heap_gt);
                                wthr = wheap[0].logit;
                            }
                        } else {
                            std::pop_heap(wheap.begin(), wheap.end(), heap_gt);
                            wheap[K_WIDE - 1] = llama_token_data{ wi + j, v, 0.0f };
                            std::push_heap(wheap.begin(), wheap.end(), heap_gt);
                            wthr = wheap[0].logit;
                        }
                    }
                }
            }
        }
        for (; wi < n_vocab; ++wi) {
            const float v = logits[wi];
            if (((int32_t) wheap.size() < K_WIDE || v > wthr) && !mask.contains(wi)) {
                if ((int32_t) wheap.size() < K_WIDE) {
                    wheap.push_back(llama_token_data{ wi, v, 0.0f });
                    if ((int32_t) wheap.size() == K_WIDE) {
                        std::make_heap(wheap.begin(), wheap.end(), heap_gt);
                        wthr = wheap[0].logit;
                    }
                } else {
                    std::pop_heap(wheap.begin(), wheap.end(), heap_gt);
                    wheap[K_WIDE - 1] = llama_token_data{ wi, v, 0.0f };
                    std::push_heap(wheap.begin(), wheap.end(), heap_gt);
                    wthr = wheap[0].logit;
                }
            }
        }
        cur = std::move(wheap);
        std::sort(cur.begin(), cur.end(), [](const llama_token_data & a, const llama_token_data & b) {
            return a.logit > b.logit;
        });
        run_sum = 0.0f;
        const int32_t nw = (int32_t) cur.size();
        for (int32_t k = 0; k < nw - 1; ++k) {
            const float pk = expf(cur[k].logit - max_l) / cum_sum;
            cur[k].p = pk;
            run_sum += pk;
            if (run_sum >= params.top_p && (size_t) (k + 1) >= min_keep) {
                last_idx = k + 1;
                break;
            }
        }
    }
    if (last_idx < 1) {
        g_nucleus_n_full.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    for (int32_t j = 1; j <= last_idx; ++j) {
        if (!(cur[j - 1].logit > cur[j].logit)) {
            g_nucleus_n_full.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
    }

    cur.resize(last_idx);
    cur_p           = { cur.data(), cur.size(), -1, true };
    chain_start_idx = plan.pos_after_top_p;
    g_nucleus_n_host_scan.fetch_add(1, std::memory_order_relaxed);
    common_nucleus_log_engaged_once("host_scan_2pass", "top_p", n_vocab, params.top_p, params.min_p, cur.size());
    return true;
}
