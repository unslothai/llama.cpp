// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstdint>
#include <cstdlib>
#include <functional>

// Fine overflow step of the MoE fit, between LAYER_FRACTION_UP and LAYER_FRACTION_ATTN for the one extra layer.
// When attention + up of that layer misses the target by a little, the ATTN fallback moves the whole up tensor of the
// layer (hundreds of MiB for a large MoE) off the device. This step keeps UP and instead moves the small dense FFN
// tensors (shared experts, router) of the next k partial layers of the same device off as well (their pattern goes from
// MOE to ATTN), with the smallest k that fits. It is meant for a small miss: it is taken only if what it moves off is at
// most a quarter of what UP adds over the fallback, as those dense tensors are read for every token.
// Nothing changes when UP fits. LLAMA_FIT_FINE_OVERFLOW=0: off.

static inline bool common_fit_fine_overflow_enabled() {
    const char * env = std::getenv("LLAMA_FIT_FINE_OVERFLOW");
    return env == nullptr || std::atoi(env) != 0;
}

// target:   the device's maximum memory use, a placement fits if its use is below it (as for the other steps)
// mem_up:   measured use with the UP overflow
// mem_base: use of the placement taken without this step (ATTN if it fit, else the placement before the extra layer)
// k_max:    partial layers after the first one on the device
// measure:  measured use with the UP overflow and k more layers on the ATTN pattern, INT64_MAX if another device overflows
// returns k, or 0 if the step is not taken; mem_out is the use measured for k
static inline uint32_t common_fit_fine_overflow(int64_t target, int64_t mem_up, int64_t mem_base, uint32_t k_max,
        const std::function<int64_t(uint32_t)> & measure, int64_t & mem_out, uint32_t max_probes = 4) {
    if (mem_up < target || mem_up <= mem_base || k_max == 0) {
        return 0;
    }

    const int64_t max_moved = (mem_up - mem_base) / 4;

    uint32_t k_prev   = 0;
    int64_t  mem_prev = mem_up;
    uint32_t k        = 1;
    for (uint32_t probe = 0; probe < max_probes; probe++) {
        const int64_t mem_k = measure(k);
        if (mem_k == INT64_MAX || mem_up - mem_k > max_moved) {
            return 0; // more layers on the ATTN pattern only move more off
        }
        if (mem_k < target) {
            mem_out = mem_k;
            return k;
        }

        // the layers are alike: extrapolate the saving per layer to the k that fits
        const int64_t saved = (mem_prev - mem_k) / int64_t(k - k_prev);
        if (saved <= 0 || k == k_max) {
            return 0;
        }
        const int64_t k_next = int64_t(k) + (mem_k - target) / saved + 1;
        if (mem_up - (mem_k - saved * (k_next - int64_t(k))) > max_moved) {
            return 0; // the miss is too large for this step
        }
        k_prev   = k;
        mem_prev = mem_k;
        k        = uint32_t(k_next < int64_t(k_max) ? k_next : int64_t(k_max));
    }
    return 0;
}
