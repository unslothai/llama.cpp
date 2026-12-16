// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <algorithm>
#include <cstdint>

// the n_batch a layer-major MoE cache prompt window grows to (common_fit_apply_lm_batch), separate so it can be tested on its own
//   - target: LLAMA_MOE_LAYER_MAJOR_BATCH (default 4096, 0 keeps n_batch), clamped by n_ctx when n_ctx > 0
//   - n_ubatch divides n_batch_old: the largest multiple of n_batch_old up to the target (ubatch boundaries stay, outputs identical)
//   - n_ubatch does not divide it: the target itself, only when resplit_ok and n_ubatch <= n_batch_old < 2*n_ubatch
//     (below n_ubatch, n_batch caps the ubatch and the compute buffers; at 2*n_ubatch or above a batch already holds two ubatches)
//   - no growth when the result is <= n_batch_old or < 2*n_ubatch
// returns the new n_batch, or n_batch_old when it stays
static inline int32_t common_lm_batch_target(int32_t n_batch_old, int32_t n_ubatch, int32_t target, int64_t n_ctx, bool resplit_ok) {
    int32_t n_batch = target;
    if (n_ctx > 0) {
        n_batch = (int32_t) std::min<int64_t>(n_batch, n_ctx);
    }
    if (n_batch_old <= 0 || n_ubatch <= 0) {
        return n_batch_old;
    }
    if (n_batch_old % n_ubatch != 0) {
        if (!resplit_ok || n_batch_old < n_ubatch || n_batch_old >= 2*n_ubatch) {
            return n_batch_old;
        }
    } else {
        n_batch -= n_batch % n_batch_old;
    }
    if (n_batch <= n_batch_old || n_batch < 2*n_ubatch) {
        return n_batch_old;
    }
    return n_batch;
}
