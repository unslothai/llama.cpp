// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// GGML_CUDA_MOE_SCALE_REDUCE (default off): the per-expert weight scale of a MUL_MAT_ID (src[3], e.g. Gemma 4's
// ffn_down_exps_s) is normally applied by a separate in-place pass (mul_mat_scale_id) over the whole
// [n_embd, n_expert_used, n_tokens] expert output before the expert reduction reads it again. The function below is
// one output element of the expert reduction with that scale applied while the row is read, in exactly the order of
//   mul_mat_scale_id:            e = experts[row] * scale[id]     (unchanged when id < 0)
//   moe_weighted_reduction_col:  sum = e_0 * w_0;  sum += e_k * w_k   (no expert_scale)
// so the fused and the two-pass paths give the same bits. Strides as in ggml_cuda_op_mul_mat_scale (bytes for the
// scale, elements for the ids). Plain C++, so the CPU test (tests/test-moe-scale-reduce.cpp) runs the same code.

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GGML_MOE_SCALE_REDUCE_FN __host__ __device__ __forceinline__
#else
#define GGML_MOE_SCALE_REDUCE_FN inline
#endif

GGML_MOE_SCALE_REDUCE_FN float ggml_moe_scale_reduce_col(
        const float * experts, const char * scale, const int32_t * ids, const float * weights,
        const int64_t n_embd, const int n_expert_used, const int64_t ids_s0, const int64_t ids_s1,
        const size_t channel_stride, const size_t expert_stride, const int64_t token, const int64_t col) {
    const uint64_t first_row = (uint64_t) token * n_expert_used;

    float e0 = experts[first_row * n_embd + col];
    const int64_t id0 = ids[token * ids_s1];
    if (id0 >= 0) {
        e0 *= *(const float *) (scale + col * channel_stride + id0 * expert_stride);
    }
    float sum = e0 * weights[first_row];

    for (int k = 1; k < n_expert_used; ++k) {
        const uint64_t row = first_row + k;
        float e = experts[row * n_embd + col];
        const int64_t id = ids[k * ids_s0 + token * ids_s1];
        if (id >= 0) {
            e *= *(const float *) (scale + col * channel_stride + id * expert_stride);
        }
        sum += e * weights[row];
    }
    return sum;
}
