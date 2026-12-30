// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-context.cuh"
#include "moe-weighted-reduction.cuh"
#include "convert.cuh"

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

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <type_traits>

// GGML_CUDA_MOE_REDUCE_COL_GRID (default 0 = off, the stock grid): launch the MoE expert reduction column-block-major.
// The stock grid (n_tokens, ceil(n_embd/256)) puts the token on blockIdx.x, and workgroups are dispatched x-fastest, so the
// blocks in flight each read one 256-column (1 KiB) piece of every expert row of hundreds of different tokens, 64 KiB
// apart for n_embd 2048 and k 8, and come back for the neighbouring piece only n_tokens blocks later. With x = column
// block the n_embd/256 blocks of a token run together and read its span end to end. Each element is summed in the same
// order as moe_weighted_reduction_f32 ((e_0*s_0)*w_0, then += (e_k*s_k)*w_k), so the output is bit-identical.
// The switch is read once per process.
static int ggml_cuda_moe_reduce_col_grid_mode() {
    static const int mode = [] {
        const char * env = getenv("GGML_CUDA_MOE_REDUCE_COL_GRID");
        return env != nullptr && atoi(env) == 1 ? 1 : 0;
    }();
    return mode;
}

// one WARN line for the first engaged launch and one for the first prompt-sized (>= 64 tokens) engaged launch
static void ggml_cuda_moe_reduce_col_grid_log(const int64_t n_embd, const int n_expert_used, const int64_t n_tokens) {
    static std::atomic<bool> logged_any{false};
    static std::atomic<bool> logged_prompt{false};
    const bool first_any    = !logged_any.exchange(true);
    const bool first_prompt = n_tokens >= 64 && !logged_prompt.exchange(true);
    if (first_any || first_prompt) {
        GGML_LOG_WARN("ggml_cuda: GGML_CUDA_MOE_REDUCE_COL_GRID=1 engaged: reduce n_embd=%" PRId64 " n_expert_used=%d "
                      "n_tokens=%" PRId64 " (column-block-major grid)\n", n_embd, n_expert_used, n_tokens);
    }
}

// x = column block, y = token (up to 65535, the kernels loop over the rest)
static dim3 ggml_cuda_moe_reduce_col_grid_dims(const int64_t n_cols, const int64_t n_tokens, const int threads) {
    const int64_t ny = std::max<int64_t>(1, std::min<int64_t>(n_tokens, 65535));
    return dim3((unsigned) ((n_cols + threads - 1) / threads), (unsigned) ny, 1);
}

template <typename T>
static __global__ void moe_weighted_reduction_cg(const T * __restrict__ experts,
                                                 const float * __restrict__ expert_scale,
                                                 const float * __restrict__ weights,
                                                 T * __restrict__ dst,
                                                 const int64_t n_embd,
                                                 const int64_t n_tokens,
                                                 const int     n_expert_used) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    for (int64_t token = blockIdx.y; token < n_tokens; token += gridDim.y) {
        const uint64_t first_row   = (uint64_t) token * n_expert_used;
        const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
        float          sum         = (ggml_cuda_cast<float>(experts[first_row * n_embd + col]) * first_scale) * weights[first_row];

        for (int expert = 1; expert < n_expert_used; ++expert) {
            const uint64_t row   = first_row + expert;
            const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
            sum += (ggml_cuda_cast<float>(experts[row * n_embd + col]) * scale) * weights[row];
        }
        dst[token * n_embd + col] = ggml_cuda_cast<T>(sum);
    }
}

// the same grid with 4 adjacent columns per thread (float4 loads and stores; n_embd % 4 == 0, 16-byte aligned experts and
// dst), every column summed in the order above
static __global__ void moe_weighted_reduction_cg4_f32(const float * __restrict__ experts,
                                                      const float * __restrict__ expert_scale,
                                                      const float * __restrict__ weights,
                                                      float * __restrict__ dst,
                                                      const int64_t n_embd,
                                                      const int64_t n_tokens,
                                                      const int     n_expert_used) {
    const int64_t n_embd4 = n_embd / 4;
    const int64_t col4    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col4 >= n_embd4) {
        return;
    }

    const float4 * experts4 = (const float4 *) experts;
    float4 *       dst4     = (float4 *) dst;

    for (int64_t token = blockIdx.y; token < n_tokens; token += gridDim.y) {
        const uint64_t first_row   = (uint64_t) token * n_expert_used;
        const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
        const float    first_w     = weights[first_row];
        const float4   e0          = experts4[first_row * n_embd4 + col4];
        float4 sum;
        sum.x = (e0.x * first_scale) * first_w;
        sum.y = (e0.y * first_scale) * first_w;
        sum.z = (e0.z * first_scale) * first_w;
        sum.w = (e0.w * first_scale) * first_w;

        for (int expert = 1; expert < n_expert_used; ++expert) {
            const uint64_t row   = first_row + expert;
            const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
            const float    w     = weights[row];
            const float4   e     = experts4[row * n_embd4 + col4];
            sum.x += (e.x * scale) * w;
            sum.y += (e.y * scale) * w;
            sum.z += (e.z * scale) * w;
            sum.w += (e.w * scale) * w;
        }
        dst4[token * n_embd4 + col4] = sum;
    }
}

template <typename T>
static void launch_moe_weighted_reduction_cg(const T *     experts,
                                             const float * expert_scale,
                                             const float * weights,
                                             T *           dst,
                                             int64_t       n_embd,
                                             int64_t       n_tokens,
                                             int           n_expert_used,
                                             cudaStream_t  stream) {
    constexpr int threads = 256;
    [[maybe_unused]] const bool vec4 = n_embd % 4 == 0 && (uintptr_t) experts % 16 == 0 && (uintptr_t) dst % 16 == 0;
    if constexpr (std::is_same_v<T, float>) {
        if (vec4) {
            const dim3 blocks = ggml_cuda_moe_reduce_col_grid_dims(n_embd / 4, n_tokens, threads);
            moe_weighted_reduction_cg4_f32
                <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_tokens, n_expert_used);
            return;
        }
    }
    const dim3 blocks = ggml_cuda_moe_reduce_col_grid_dims(n_embd, n_tokens, threads);
    moe_weighted_reduction_cg<T>
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_tokens, n_expert_used);
}
// SPDX-SnippetEnd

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
    if (ggml_cuda_moe_reduce_col_grid_mode() == 1) {
        ggml_cuda_moe_reduce_col_grid_log(n_embd, (int) n_expert_used, n_tokens);
        if (experts->type == GGML_TYPE_BF16) {
            launch_moe_weighted_reduction_cg((const nv_bfloat16 *) experts->data, expert_scale_d, (const float *) weights->data,
                                             (nv_bfloat16 *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
        } else {
            launch_moe_weighted_reduction_cg((const float *) experts->data, expert_scale_d, (const float *) weights->data,
                                             (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (experts->type == GGML_TYPE_BF16) {
        launch_moe_weighted_reduction((const nv_bfloat16 *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (nv_bfloat16 *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    } else {
        launch_moe_weighted_reduction((const float *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}
