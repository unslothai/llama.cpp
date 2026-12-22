// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// Scope and diagnostic switches of the early-resident MoE cache lookup (LLAMA_MOE_CACHE_EARLY_RESIDENT=1, default off).
//
// The early lookup splits each cached MUL_MAT_ID into two passes (Pass A over the cached experts right after the router,
// Pass B over the misses). It is bit-exact with the stock single pass on 1-token ubatches and on models without looped
// layers (Gemma-4 MTP, Inkling ngram-mod decode). On looped models with multi-token ubatches (Inkling with a DSpark
// drafter, about 2.2 tokens per lookup) the two-pass graph rounds differently from the single pass on CUDA, so the long
// greedy text drifts. This is not a race or stale cache state: the result does not change with any of the switches below,
// and the verify checks find no mismatch. So the default (safe) scope keeps the stock single pass for
//   - contexts that export layer inputs to a DFlash / DSpark drafter (cparams.embeddings_layer_inp[_dev]), and
//   - multi-token ubatches of cache groups with looped visits (a layer that reads the expert weights of an earlier layer).
//
// LLAMA_MOE_CACHE_EARLY_SCOPE=all lifts both limits. It is NOT exact on looped models with multi-token ubatches (output
// differs from the stock path); use it only for experiments.
//
// Diagnostic switches, only read with the early lookup on (all read once per process, each is one branch when unset):
//   LLAMA_MOE_CACHE_EARLY_NO_SKIP=1   always run Pass B (no zero-miss split offset)
//   LLAMA_MOE_CACHE_EARLY_NO_DMA=1    upload the misses on the compute stream (no copy queue, no event joins)
//   LLAMA_MOE_CACHE_EARLY_SYNC_IDS=1  read the selected experts with a full synchronize (no early readback)
//   LLAMA_MOE_CACHE_EARLY_VERIFY=1    per lookup, check the host shadow row against the LRU before the plan (no sync)
//   LLAMA_MOE_CACHE_EARLY_VERIFY=2    also read the device map row back (synchronizes) and check what Pass A consumed

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

struct llama_moe_early_opts {
    bool scope_all = false;
    bool no_skip   = false;
    bool no_dma    = false;
    bool sync_ids  = false;
    int  verify    = 0;
};

static inline bool llama_moe_early_flag(const char * v) {
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

static inline llama_moe_early_opts llama_moe_early_opts_parse(const char * scope, const char * no_skip, const char * no_dma,
                                                              const char * sync_ids, const char * verify) {
    llama_moe_early_opts o;
    o.scope_all = scope != nullptr && std::strcmp(scope, "all") == 0;
    o.no_skip   = llama_moe_early_flag(no_skip);
    o.no_dma    = llama_moe_early_flag(no_dma);
    o.sync_ids  = llama_moe_early_flag(sync_ids);
    if (verify != nullptr) {
        const int v = std::atoi(verify);
        o.verify = v < 0 ? 0 : (v > 2 ? 2 : v);
    }
    return o;
}

static inline const llama_moe_early_opts & llama_moe_early_opts_get() {
    static const llama_moe_early_opts o = llama_moe_early_opts_parse(
        std::getenv("LLAMA_MOE_CACHE_EARLY_SCOPE"),
        std::getenv("LLAMA_MOE_CACHE_EARLY_NO_SKIP"),
        std::getenv("LLAMA_MOE_CACHE_EARLY_NO_DMA"),
        std::getenv("LLAMA_MOE_CACHE_EARLY_SYNC_IDS"),
        std::getenv("LLAMA_MOE_CACHE_EARLY_VERIFY"));
    return o;
}

// true if the early two-pass lookup may serve a ubatch of n_tokens tokens
//   exports_layer_inp: the context writes layer inputs for a DFlash / DSpark drafter
//   looped:            the cache group has a layer that reads the expert weights of another layer
static inline bool llama_moe_early_scope_ok(bool scope_all, bool exports_layer_inp, bool looped, int64_t n_tokens) {
    if (scope_all) {
        return true;
    }
    if (exports_layer_inp) {
        return false;
    }
    if (looped && n_tokens > 1) {
        return false;
    }
    return true;
}

// LLAMA_MOE_CACHE_EARLY_MAX_TOKENS=N (1..32, default 32): the early two-pass lookup only for ubatches of at most N tokens. N = 8 keeps
// it on the CUDA MMVQ MUL_MAT_ID path (decode / MTP / DSpark verify), whose rows do not depend on the column count; above 8 tokens MMQ
// stream-k splits K by the column count, so Pass A + Pass B can differ in the last bits from the stock single pass
static inline int64_t llama_moe_early_max_tokens() {
    static const int64_t n = [] {
        const char * e = getenv("LLAMA_MOE_CACHE_EARLY_MAX_TOKENS");
        return e != nullptr ? std::clamp<int64_t>(atoll(e), 1, 32) : (int64_t) 32;
    }();
    return n;
}
