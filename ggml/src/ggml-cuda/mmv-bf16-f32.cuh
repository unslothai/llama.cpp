// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common.cuh"

// One-column MUL_MAT of BF16 weights with F32 activations, F64 sums, sm_100 only. Kill switch: GGML_CUDA_DISABLE_MMV_BF16_F32.
bool ggml_cuda_should_use_mmv_bf16_f32(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_bf16_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
