// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-context.cuh"

// the most rows one batched argmax launch takes
#define GGML_CUDA_ARGMAX_ROWS_MAX 16

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// whether dst is a single-row ARGMAX that ggml_cuda_argmax_rows can take
bool ggml_cuda_argmax_rows_supported(const ggml_tensor * dst);

// n independent single-row ARGMAX nodes of the same row length in one batched launch
void ggml_cuda_argmax_rows(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);

// batch the ARGMAX at node i with the single-row ARGMAX nodes after it; returns the number of nodes to skip
int ggml_cuda_try_fuse_argmax_rows(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);
