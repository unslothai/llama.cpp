// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common-context.cuh"
#include "ggml-impl.h"

#ifndef GGML_USE_HIP
// GGML_CUDA_HC_UPMIX (default off): the gate projection w [256*n, 4*n_embd] of a prompt hyper-connection read and the read itself in one launch.
// z: [w->ne[0], n_tokens], x: [n_embd, 4, n_tokens], inv_rms: [4, n_tokens], dst: the gated DSV4_HC_PRE. false: nothing was launched
bool ggml_cuda_hc_upmix_pipe_try(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * z, const ggml_tensor * x,
        const ggml_tensor * w_norm, const float * inv_rms, ggml_tensor * dst);
#endif // GGML_USE_HIP
