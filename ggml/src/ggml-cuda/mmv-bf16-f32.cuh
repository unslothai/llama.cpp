#pragma once

#include "common.cuh"

// One-column MUL_MAT of BF16 weights with F32 activations. A row is split over 32, 64 or 128 threads with 16-byte loads,
// several rows share a block, and the weight loads are issued before the PDL wait. Products are summed in F64 and
// rounded to F32 once. Taken for contiguous 2D operands, K % 8 == 0, K <= 8192, sm_100 only.
// Kill switch: GGML_CUDA_DISABLE_MMV_BF16_F32.
bool ggml_cuda_should_use_mmv_bf16_f32(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_bf16_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
