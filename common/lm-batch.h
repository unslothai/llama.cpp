// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstdint>

struct common_params;
struct llama_context_params;

// the n_batch a layer-major MoE cache prompt window grows to (common_fit_apply_lm_batch, common.cpp); returns params.n_batch
// when it stays
//   - n_batch: the target, LLAMA_MOE_LAYER_MAJOR_BATCH (default 4096, 0 keeps n_batch), clamped by cparams.n_ctx when > 0
//   - n_ubatch divides params.n_batch: the largest multiple of it up to the target (ubatch boundaries stay, outputs identical)
//   - it does not: the target itself, only when resplit_ok (LLAMA_MOE_LAYER_MAJOR_RESPLIT, default on) and
//     n_ubatch <= params.n_batch < 2*n_ubatch
//   - no growth when the result is <= params.n_batch or < 2*n_ubatch
int32_t common_lm_batch_target(const common_params & params, const llama_context_params & cparams, int32_t n_batch, bool resplit_ok);
