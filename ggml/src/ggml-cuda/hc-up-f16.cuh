// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common-context.cuh"
#include "ggml-impl.h"

// The gate projection of a hyper-connection read (MUL_MAT of w [256, 4*n_embd] with activations in F16, see ggml_cuda_src1_f16_enabled) and the
// read itself (the gated DSV4_HC_PRE) in one launch: the gate tensor, 4*n_embd floats per token, is neither written nor read.
// GGML_CUDA_HC_UP_FUSE=0 runs the two one after the other, with the same activations.

// i: index of the MUL_MAT. Returns the number of nodes to skip after i, 0: nothing was launched
int ggml_cuda_try_fuse_hc_up_f16(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i);

// z: [256, n_tokens]. w_norm and inv_rms both null: x [n_embd, 4, n_tokens] is normalized, else x is multiplied with inv_rms [4, n_tokens] and
// w_norm [n_embd] or [n_embd, 4]. false: nothing was launched
bool ggml_cuda_hc_up_f16_try(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * z, const ggml_tensor * x,
        const ggml_tensor * w_norm, const float * inv_rms, ggml_tensor * dst);
