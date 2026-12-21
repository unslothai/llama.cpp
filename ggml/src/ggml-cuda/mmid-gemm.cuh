// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common-context.cuh"

// grouped F16/BF16 MUL_MAT_ID GEMM, fully on the device (no stream sync, CUDA graph safe)

bool ggml_cuda_should_use_mmid_gemm(const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_id_gemm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
