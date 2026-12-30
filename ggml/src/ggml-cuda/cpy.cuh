// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-context.cuh"

#define CUDA_CPY_BLOCK_SIZE 64

void ggml_cuda_cpy(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * src1);

void ggml_cuda_dup(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// device to device cudaMemcpy2DAsync that is captured into a CUDA graph as a kernel node,
// so a graph update can change its extent (GGML_CUDA_CPY_GRAPH_KERNEL=0 to disable)
void ggml_cuda_memcpy_2d_d2d(void * dst, size_t dpitch, const void * src, size_t spitch,
        size_t width, size_t height, cudaStream_t stream);
