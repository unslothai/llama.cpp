// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

// The CPU share (1/65536) of a device lookup with the CPU expert pool (ggml_internal_moe_cache_lookup_cpu) once the cache is full: the
// device copies the first (65536 - share)/65536 of the misses and leaves the others to the CPU (see moe-cache.cu).
// LLAMA_MOE_CPU_MISS's promotion (LLAMA_MOE_CPU_POOL_PROMOTE, a CRF threshold) exists only in the lookup within the graph
// (ggml_internal_cache_assign). A device lookup (HIP with GGML_HIP_CPU_EXPERTS=1; CUDA groups that the lookup within the graph rejects,
// e.g. memory-mapped experts) with the switch's default share of 1 would never copy a miss once the cache is full, so the cache would
// freeze. With the switch's share and a promotion the share there is dev_share_env (LLAMA_MOE_CPU_MISS_DEV_SHARE, default 0.75: about one
// miss in four is copied, an admission that favours the experts that recur); =1 keeps the share of 1. Otherwise cpu_share_q is kept.
static inline uint32_t llama_moe_cache_dev_share_q(uint32_t cpu_share_q, bool cpu_miss_share, float pool_promote, const char * dev_share_env) {
    if (!(cpu_miss_share && pool_promote > 0.0f)) {
        return std::min<uint32_t>(cpu_share_q, 65536);
    }
    double v = dev_share_env != nullptr && *dev_share_env != '\0' ? atof(dev_share_env) : 0.75;
    if (!(v == v)) {
        v = 0.75; // NaN
    }
    v = std::clamp(v, 0.0, 1.0);
    return (uint32_t) std::lround(v*65536.0);
}
