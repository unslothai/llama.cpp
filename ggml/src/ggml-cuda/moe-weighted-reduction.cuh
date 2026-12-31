// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-context.cuh"
#include "convert.cuh"

// one output element of the expert reduction: sum over the experts in order of (expert * scale) * router weight
// (shared by moe_weighted_reduction_f32 and the fused MoE tail, so both round alike)
template <typename T>
static __device__ __forceinline__ float moe_weighted_reduction_col(const T *     GGML_CUDA_RESTRICT experts,
                                                                   const float * GGML_CUDA_RESTRICT expert_scale,
                                                                   const float * GGML_CUDA_RESTRICT weights,
                                                                   const int64_t n_embd, const int n_expert_used,
                                                                   const int64_t token, const int64_t col) {
    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (ggml_cuda_cast<float>(experts[first_row * n_embd + col]) * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (ggml_cuda_cast<float>(experts[row * n_embd + col]) * scale) * weights[row];
    }
    return sum;
}

// GGML_CUDA_MOE_SCALE_REDUCE (default off, see moe-scale-reduce.cuh): the expert reduction of a MUL_MAT_ID output whose
// weight scale was not applied yet; scale/ids/strides as in ggml_cuda_op_mul_mat_scale (scale strides in bytes).
// dst_data overrides dst->data when not null (the verify mode writes the fused result to a scratch buffer).
void ggml_cuda_op_moe_weighted_reduction_id_scale(ggml_backend_cuda_context & ctx,
                                                  const ggml_tensor *         experts,
                                                  const ggml_tensor *         scale,
                                                  const ggml_tensor *         ids,
                                                  size_t                      channel_stride,
                                                  size_t                      expert_stride,
                                                  const ggml_tensor *         weights,
                                                  ggml_tensor *               dst,
                                                  float *                     dst_data);

// number of the n floats of a and b (device) whose bits differ; synchronizes the stream (verify mode only)
int64_t ggml_cuda_moe_scale_reduce_count_diff(ggml_backend_cuda_context & ctx, const float * a, const float * b, int64_t n);

// defined in ggml-cuda.cu: the MUL_MAT_ID dispatch (returns true when the kernel already applied the weight scale)
// and the separate weight-scale pass that the fusion replaces
bool ggml_cuda_moe_scale_reduce_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_moe_scale_reduce_apply_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst);

// Fused MoE tail (GGML_CUDA_MOE_TAIL_FUSION, default on): the expert reduction above, plus a sigmoid-gated shared expert,
//   dst = reduce(experts) + shexp * sigmoid(dot(gate_w, x))
// in one launch. Every block recomputes the 1-row gate dot product of its token in the order of the 1-row
// mul_mat_vec_f kernel, so the output has the bits of MOE_REDUCE + MMVF + gate_mul_add.

// the MMVF block size for a row of ncols F32 values on device (see launch_mul_mat_vec_f_cuda),
// 0 if the fused tail has no kernel with that block size
int ggml_cuda_moe_tail_block_size(int device, int64_t ncols);

// experts [n_embd, n_expert_used, n_tokens], expert_scale (may be null) and weights [1, n_expert_used, n_tokens],
// gate_w [n_embd, 1], x and shexp and dst [n_embd, n_tokens], all F32 and contiguous
void ggml_cuda_op_moe_tail(ggml_backend_cuda_context & ctx,
                           const ggml_tensor *         experts,
                           const ggml_tensor *         expert_scale,
                           const ggml_tensor *         weights,
                           const ggml_tensor *         gate_w,
                           const ggml_tensor *         x,
                           const ggml_tensor *         shexp,
                           ggml_tensor *               dst,
                           const ggml_tensor *         misses = nullptr); // the experts are experts + misses (two passes of the MoE cache)

// the same with a gate value [1, n_tokens] that is ready: dst = reduce(hits [+ misses]) + shexp * sigmoid(gate)
void ggml_cuda_op_moe_tail_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * hits, const ggml_tensor * misses, const ggml_tensor * expert_scale,
                                const ggml_tensor * weights, const ggml_tensor * gate, const ggml_tensor * shexp, ggml_tensor * dst);
