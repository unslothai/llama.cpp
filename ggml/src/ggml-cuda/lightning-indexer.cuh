// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-context.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);

// true when the f16 / bf16 -> f32 GET_ROWS at node i can be skipped because its only reader, a lightning_indexer on the vector
// kernel, reads the rows through the same ids (exact). GGML_CUDA_LI_GATHER_FUSE=0 disables it
bool ggml_cuda_lightning_indexer_gather_skip(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
