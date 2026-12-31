// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "moe-weighted-reduction.cuh"
#include "moe-scale-reduce.cuh"
#include "convert.cuh"
#include "common-launch.cuh"

// T: type of the experts and of dst (float or nv_bfloat16), the sum is F32
template <typename T>
static __global__ void moe_weighted_reduction(const T *     experts_ptr,
                                              const float * expert_scale_ptr,
                                              const float * weights_ptr,
                                              T *           dst_ptr,
                                              const int64_t n_embd,
                                              const int     n_expert_used) {
    ggml_cuda_pdl_lc();
    const T     * GGML_CUDA_RESTRICT experts      = experts_ptr;
    const float * GGML_CUDA_RESTRICT expert_scale = expert_scale_ptr;
    const float * GGML_CUDA_RESTRICT weights      = weights_ptr;
    T           * GGML_CUDA_RESTRICT dst          = dst_ptr;

    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    ggml_cuda_pdl_sync();
    if (col >= n_embd) {
        return;
    }

    const float sum = moe_weighted_reduction_col(experts, expert_scale, weights, n_embd, n_expert_used, token, col);
    dst[token * n_embd + col] = ggml_cuda_cast<T>(sum);
}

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
    const ggml_cuda_kernel_launch_params launch_params(blocks, threads, 0, stream);
    ggml_cuda_kernel_launch(moe_weighted_reduction<T>, launch_params, experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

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

int ggml_cuda_moe_tail_block_size(const int device, const int64_t ncols) {
    // the block size choice of launch_mul_mat_vec_f_cuda
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
    int64_t max_block_size  = 256;
    if (cc > GGML_CUDA_CC_OFFSET_AMD && cc < GGML_CUDA_CC_RDNA1) {
        max_block_size = 128;
    }
    for (int64_t block_size = 2*warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }
    // a single-warp MMVF block packs several rows, the tail only mirrors the multi-warp reduction
    if ((block_size_best != 128 && block_size_best != 256) || block_size_best <= warp_size) {
        return 0;
    }
    return (int) block_size_best;
}

// moe_weighted_reduction_col with the experts of the two passes of the MoE cache: hits + misses is rounded first, like the separate ADD.
// The first expert stays outside of the loop, as there: with `expert == 0 ? p : sum + p` in the loop the product p has two uses, nvcc then
// rounds it before the sum for every 4th expert (FMUL + FADD instead of FFMA) and the bits differ.
template <bool two_pass>
static __device__ __forceinline__ float moe_weighted_reduction_col_2(const float * GGML_CUDA_RESTRICT hits,
                                                                     const float * GGML_CUDA_RESTRICT misses,
                                                                     const float * GGML_CUDA_RESTRICT expert_scale,
                                                                     const float * GGML_CUDA_RESTRICT weights,
                                                                     const int64_t n_embd, const int n_expert_used,
                                                                     const int64_t token, const int64_t col) {
    if constexpr (!two_pass) {
        return moe_weighted_reduction_col(hits, expert_scale, weights, n_embd, n_expert_used, token, col);
    } else {
        const uint64_t first_row   = (uint64_t) token * n_expert_used;
        const uint64_t first       = first_row * n_embd + col;
        const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
        float          sum         = (__fadd_rn(hits[first], misses[first]) * first_scale) * weights[first_row];

        for (int expert = 1; expert < n_expert_used; ++expert) {
            const uint64_t row   = first_row + expert;
            const uint64_t i     = row * n_embd + col;
            const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
            sum += (__fadd_rn(hits[i], misses[i]) * scale) * weights[row];
        }
        return sum;
    }
}

// GGML_CUDA_MOE_STEP_TAIL: the tail of a small step whose gate value is ready, because the 1-row product of the gate ran with the shared expert.
// Every value has the expressions and roundings of the kernels it replaces ([ADD,] moe_weighted_reduction_f32, gate_mul_add_f32), so the same bits.
// grid (n_tokens, ceil(n_embd/256)), 256 threads
template <bool two_pass>
static __global__ void moe_tail_gate_f32(const float * hits, const float * misses, const float * expert_scale, const float * weights,
                                         const float * gate, const float * shexp, float * dst, const int64_t n_embd, const int n_expert_used) {
    ggml_cuda_pdl_lc();
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    ggml_cuda_pdl_sync();
    if (col >= n_embd) {
        return;
    }
    const float s   = 1.0f / (1.0f + expf(-gate[token]));
    const float sum = moe_weighted_reduction_col_2<two_pass>(hits, misses, expert_scale, weights, n_embd, n_expert_used, token, col);
    dst[token*n_embd + col] = __fadd_rn(sum, __fmul_rn(shexp[token*n_embd + col], s));
}

void ggml_cuda_op_moe_tail_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * hits, const ggml_tensor * misses, const ggml_tensor * expert_scale,
                                const ggml_tensor * weights, const ggml_tensor * gate, const ggml_tensor * shexp, ggml_tensor * dst) {
    const int64_t n_embd        = hits->ne[0];
    const int64_t n_expert_used = hits->ne[1];
    const int64_t n_tokens      = hits->ne[2] * hits->ne[3];
    GGML_ASSERT(shexp->ne[0] == n_embd && dst->ne[0] == n_embd && ggml_nelements(gate) == n_tokens && ggml_nrows(shexp) == n_tokens && ggml_nrows(dst) == n_tokens);

    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(misses != nullptr ? moe_tail_gate_f32<true> : moe_tail_gate_f32<false>, launch_params,
                            (const float *) hits->data, misses ? (const float *) misses->data : nullptr, expert_scale ? (const float *) expert_scale->data : nullptr,
                            (const float *) weights->data, (const float *) gate->data, (const float *) shexp->data, (float *) dst->data, n_embd, (int) n_expert_used);
    CUDA_CHECK(cudaGetLastError());
}

// grid (n_tokens, ceil(n_embd/block_size)), block_size threads
// two_pass: the experts are experts + misses, the two passes of the MoE cache
template <int block_size, bool single_token, bool two_pass>
static __global__ void moe_tail_f32(const float * experts_ptr,
                                    const float * expert_scale_ptr,
                                    const float * weights_ptr,
                                    const float * gate_w_ptr,
                                    const float * x_ptr,
                                    const float * shexp_ptr,
                                    float *       dst_ptr,
                                    const int64_t n_embd,
                                    const int     n_expert_used,
                                    const float * misses) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(block_size > warp_size && block_size % warp_size == 0 && block_size / warp_size <= warp_size,
                  "the gate dot product needs a multi-warp block");

    const float * GGML_CUDA_RESTRICT experts      = experts_ptr;
    const float * GGML_CUDA_RESTRICT expert_scale = expert_scale_ptr;
    const float * GGML_CUDA_RESTRICT weights      = weights_ptr;
    const float * GGML_CUDA_RESTRICT shexp        = shexp_ptr;
    float       * GGML_CUDA_RESTRICT dst          = dst_ptr;

    const int64_t token = blockIdx.x;
    const int     tid   = threadIdx.x;

    __shared__ float buf_iw[warp_size];
    __shared__ float gate_sum;

    ggml_cuda_pdl_sync();

    // the gate: mul_mat_vec_f<float, float, ncols_dst, block_size> for one row, column `token` (same order and reductions)
    if (tid < warp_size) {
        buf_iw[tid] = 0.0f;
    }
    __syncthreads();

    const float2 * x2 = (const float2 *) gate_w_ptr;
    const float2 * y2 = (const float2 *) (x_ptr + token*n_embd);
    const int ncols2 = (int) (n_embd/2);

    float sumf = 0.0f;
    for (int col2 = tid; col2 < ncols2; col2 += block_size) {
        const float2 tmpx = x2[col2];
        const float2 tmpy = y2[col2];
        ggml_cuda_mad(sumf, tmpx.x, tmpy.x);
        ggml_cuda_mad(sumf, tmpx.y, tmpy.y);
    }

    ggml_cuda_pdl_lc();

    sumf = warp_reduce_sum<warp_size, true>(sumf);
    if (tid % warp_size == 0) {
        buf_iw[tid/warp_size] = sumf;
    }
    __syncthreads();
    if (tid < warp_size) {
        sumf = buf_iw[tid];
        // MMVF only asks for an all-lanes result with more than one src1 column; every lane then holds lane 0's value
        sumf = warp_reduce_sum<warp_size, single_token>(sumf);
        if (tid == 0) {
            gate_sum = sumf;
        }
    }
    __syncthreads();

    const int64_t col = (int64_t) blockIdx.y * block_size + tid;
    if (col >= n_embd) {
        return;
    }

    // gate_mul_add_f32: sigmoid, then a product and a sum rounded like the separate MUL and ADD
    const float gv  = gate_sum;
    const float s   = 1.0f / (1.0f + expf(-gv));
    const float sum = moe_weighted_reduction_col_2<two_pass>(experts, misses, expert_scale, weights, n_embd, n_expert_used, token, col);
    dst[token*n_embd + col] = __fadd_rn(sum, __fmul_rn(shexp[token*n_embd + col], s));
}

template <int block_size, bool two_pass>
static void launch_moe_tail(const float * experts, const float * misses, const float * expert_scale, const float * weights, const float * gate_w,
                            const float * x, const float * shexp, float * dst, const int64_t n_embd, const int64_t n_tokens,
                            const int n_expert_used, cudaStream_t stream) {
    const dim3 blocks(n_tokens, (n_embd + block_size - 1) / block_size, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks, block_size, 0, stream);
    if (n_tokens == 1) {
        ggml_cuda_kernel_launch(moe_tail_f32<block_size, true, two_pass>, launch_params,
                                experts, expert_scale, weights, gate_w, x, shexp, dst, n_embd, n_expert_used, misses);
    } else {
        ggml_cuda_kernel_launch(moe_tail_f32<block_size, false, two_pass>, launch_params,
                                experts, expert_scale, weights, gate_w, x, shexp, dst, n_embd, n_expert_used, misses);
    }
}

void ggml_cuda_op_moe_tail(ggml_backend_cuda_context & ctx,
                           const ggml_tensor *         experts,
                           const ggml_tensor *         expert_scale,
                           const ggml_tensor *         weights,
                           const ggml_tensor *         gate_w,
                           const ggml_tensor *         x,
                           const ggml_tensor *         shexp,
                           ggml_tensor *               dst,
                           const ggml_tensor *         misses) {
    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    GGML_ASSERT(n_embd % 2 == 0);
    GGML_ASSERT(gate_w->ne[0] == n_embd && x->ne[0] == n_embd && shexp->ne[0] == n_embd && dst->ne[0] == n_embd);
    GGML_ASSERT(ggml_nrows(x) == n_tokens && ggml_nrows(shexp) == n_tokens && ggml_nrows(dst) == n_tokens);

    const int    block_size = ggml_cuda_moe_tail_block_size(ctx.device, n_embd);
    cudaStream_t stream     = ctx.stream();

    const float * e  = (const float *) experts->data;
    const float * es = expert_scale ? (const float *) expert_scale->data : nullptr;
    const float * w  = (const float *) weights->data;
    const float * g  = (const float *) gate_w->data;
    const float * xx = (const float *) x->data;
    const float * sh = (const float *) shexp->data;
    float *       d  = (float *) dst->data;
    const float * m  = misses ? (const float *) misses->data : nullptr;
    switch (block_size) {
        case 128:
            if (m != nullptr) {
                launch_moe_tail<128, true >(e, m, es, w, g, xx, sh, d, n_embd, n_tokens, (int) n_expert_used, stream);
            } else {
                launch_moe_tail<128, false>(e, m, es, w, g, xx, sh, d, n_embd, n_tokens, (int) n_expert_used, stream);
            }
            break;
        case 256:
            if (m != nullptr) {
                launch_moe_tail<256, true >(e, m, es, w, g, xx, sh, d, n_embd, n_tokens, (int) n_expert_used, stream);
            } else {
                launch_moe_tail<256, false>(e, m, es, w, g, xx, sh, d, n_embd, n_tokens, (int) n_expert_used, stream);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}
