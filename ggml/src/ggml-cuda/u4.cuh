// SPDX-License-Identifier: AGPL-3.0-only
// Based on glimmer-turbo (MIT License, Copyright (c) 2026 The glimmer-turbo authors; https://github.com/NevermindNilas/glimmer-turbo),
// see licenses/LICENSE-glimmer-turbo.
#pragma once

#include "common-context.cuh"

// MUL_MAT with GGML_TYPE_Q4_U weights (layout: see ggml.h) for any number of columns, see u4-kernels.cuh. sm_80 to sm_89.
// GGML_CUDA_U4_BITS: bits of the activations, 12 (default) or 16. GGML_CUDA_U4_REF=1: slow FP32 reference (with GGML_CUDA_U4_FUSION=0)

bool ggml_cuda_u4_supported(int device, const ggml_tensor * op);

void ggml_cuda_u4_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Fusions: up + gate + SwiGLU, matrix + rank-1 LoRA, and neighboring matrices with the same activations.
// Returns the number of nodes to skip. Off with GGML_CUDA_U4_FUSION=0.
int ggml_cuda_u4_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// called from graph_optimize: moves matmuls with the same activations next to each other
void ggml_cuda_u4_gather(ggml_cgraph * cgraph);
