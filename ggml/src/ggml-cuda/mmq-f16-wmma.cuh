// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "mmid.cuh"

// fp16 WMMA for prompts, only on RDNA3 / RDNA3.5 and with GGML_HIP_MMQ_F16_WMMA=1 (default off).
// Both return false without touching dst if the op, the device or the build does not fit, the caller then uses MMQ.

// Q8_0 weights x f32 rows
bool ggml_cuda_mul_mat_q8_0_f16_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

// Q8_0 / Q4_K / Q5_K / Q6_K experts of a GGML_OP_MUL_MAT_ID, RDNA3.5 only
bool ggml_cuda_mul_mat_id_f16_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst);
