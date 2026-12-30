// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "common-context.cuh"
#include "ggml-impl.h"

struct ggml_cuda_moe_ffn_wmma {
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * up   = nullptr;
    const ggml_tensor * down = nullptr;
    int                 next = 0; // index of the node after down, the weighted sum has to start there
    bool                situ = false; // Inkling 2: gate == up is one product with the rows of gate, then those of up, and the activation below
    float               s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float               b[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
};

// node i starts a routed SwiGLU block that the RDNA4 kernels can take (GGML_HIP_MOE_FFN_WMMA=1), see moe-ffn-wmma.cu
bool ggml_cuda_moe_ffn_wmma_match(const ggml_cgraph * cgraph, int i, ggml_cuda_moe_ffn_wmma & m);

// weights: [1, n_used, n_tokens] router weights, dst: [n_embd, n_tokens]
void ggml_cuda_op_moe_ffn_wmma(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_ffn_wmma & m, const ggml_tensor * weights, ggml_tensor * dst);
