// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#pragma once

#include "common-context.cuh"

#define CUDA_SET_ROWS_BLOCK_SIZE 256

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// SET_ROWS of an F32 src0 clamped to [-clamp_lim, clamp_lim] into an F32/F16/BF16 dst: the fused CLAMP -> VIEW -> SET_ROWS
void ggml_cuda_op_set_rows_clamp(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float clamp_lim);
