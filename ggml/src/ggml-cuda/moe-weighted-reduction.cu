// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-context.cuh"
#include "moe-weighted-reduction.cuh"
#include "moe-scale-reduce.cuh"
#include "convert.cuh"
#include "common-launch.cuh"

// T: type of the experts and of dst (float or nv_bfloat16), the sum is F32
template <typename T>
static __global__ void moe_weighted_reduction(const T *     __restrict__ experts,
                                              const float * __restrict__ expert_scale,
                                              const float * __restrict__ weights,
                                              T *           __restrict__ dst,
                                              const int64_t n_embd,
                                              const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (ggml_cuda_cast<float>(experts[first_row * n_embd + col]) * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (ggml_cuda_cast<float>(experts[row * n_embd + col]) * scale) * weights[row];
    }
    dst[token * n_embd + col] = ggml_cuda_cast<T>(sum);
}

template <typename T>
static void launch_moe_weighted_reduction(const T *     experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          T *           dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction<T>
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
// GGML_CUDA_MOE_SCALE_REDUCE: same grid and launch as moe_weighted_reduction_f32, the weight scale read per (token, expert)
static __global__ void moe_weighted_reduction_id_scale_f32(const float *   experts,
                                                           const char *    scale,
                                                           const int32_t * ids,
                                                           const float *   weights,
                                                           float *         dst,
                                                           const int64_t   n_embd,
                                                           const int       n_expert_used,
                                                           const int64_t   ids_s0,
                                                           const int64_t   ids_s1,
                                                           const size_t    channel_stride,
                                                           const size_t    expert_stride) {
    ggml_cuda_pdl_lc();
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    ggml_cuda_pdl_sync();
    if (col >= n_embd) {
        return;
    }

    dst[token * n_embd + col] = ggml_moe_scale_reduce_col(experts, scale, ids, weights, n_embd, n_expert_used,
                                                          ids_s0, ids_s1, channel_stride, expert_stride, token, col);
}

void ggml_cuda_op_moe_weighted_reduction_id_scale(ggml_backend_cuda_context & ctx,
                                                  const ggml_tensor *         experts,
                                                  const ggml_tensor *         scale,
                                                  const ggml_tensor *         ids,
                                                  const size_t                channel_stride,
                                                  const size_t                expert_stride,
                                                  const ggml_tensor *         weights,
                                                  ggml_tensor *               dst,
                                                  float *                     dst_data) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32 && ggml_is_contiguous(experts));
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32 && ggml_is_contiguous(weights));
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    GGML_ASSERT(ids->ne[0] >= n_expert_used && ids->ne[1] == experts->ne[2] && experts->ne[3] == 1);

    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(moe_weighted_reduction_id_scale_f32, launch_params,
                            (const float *) experts->data, (const char *) scale->data, (const int32_t *) ids->data,
                            (const float *) weights->data, dst_data ? dst_data : (float *) dst->data,
                            n_embd, (int) n_expert_used,
                            (int64_t) (ids->nb[0] / sizeof(int32_t)), (int64_t) (ids->nb[1] / sizeof(int32_t)),
                            channel_stride, expert_stride);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void moe_scale_reduce_count_diff_f32(const uint32_t * a, const uint32_t * b, const int64_t n,
                                                       unsigned long long * count) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && a[i] != b[i]) {
        atomicAdd(count, 1ull);
    }
}

int64_t ggml_cuda_moe_scale_reduce_count_diff(ggml_backend_cuda_context & ctx, const float * a, const float * b, const int64_t n) {
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<unsigned long long> count(ctx.pool(), 1);
    CUDA_CHECK(cudaMemsetAsync(count.get(), 0, sizeof(unsigned long long), stream));
    const int64_t blocks = (n + 255) / 256;
    moe_scale_reduce_count_diff_f32<<<blocks, 256, 0, stream>>>((const uint32_t *) a, (const uint32_t *) b, n, count.get());
    CUDA_CHECK(cudaGetLastError());
    unsigned long long host = 0;
    CUDA_CHECK(cudaMemcpyAsync(&host, count.get(), sizeof(host), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return (int64_t) host;
}
// SPDX-SnippetEnd

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32 || experts->type == GGML_TYPE_BF16);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == experts->type);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    const float * expert_scale_d = expert_scale ? (const float *) expert_scale->data : nullptr;
    if (experts->type == GGML_TYPE_BF16) {
        launch_moe_weighted_reduction((const nv_bfloat16 *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (nv_bfloat16 *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    } else {
        launch_moe_weighted_reduction((const float *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}
