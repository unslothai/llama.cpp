// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common-context.cuh"
#include "ggml-impl.h"

#ifdef GGML_USE_HIP
// w: gate projection [256, 4*n_embd], z: [256, n_tokens], x: [n_embd, 4, n_tokens], inv_rms: [4, n_tokens], dst: the gated DSV4_HC_PRE; false: nothing launched
bool ggml_cuda_hc_upmix_try(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * z, const ggml_tensor * x,
        const ggml_tensor * w_norm, const float * inv_rms, ggml_tensor * dst);
#endif // GGML_USE_HIP
