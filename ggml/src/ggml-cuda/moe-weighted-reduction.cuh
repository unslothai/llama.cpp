// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-context.cuh"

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
