// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include <algorithm>
#include <cstdint>

#include "argmax.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "sum.cuh"

#include <cstdlib>

// GGML_DISABLE_AUTO_GPU_SAMPLE=1: every argmax runs the single-block kernel, one launch per node, as before
static bool ggml_cuda_argmax_fast_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_DISABLE_AUTO_GPU_SAMPLE");
        return e == nullptr || atoi(e) == 0;
    }();
    return on;
}

static __global__ void argmax_f32(
        const float * __restrict__ x, int32_t * __restrict__ dst,
        const int32_t ncols, const int64_t s00, const int64_t s01) {
    const int64_t row = blockIdx.x;

    float maxval = -INFINITY;
    int   argmax = -1;
    const float * rowx = x + row * s01;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col * s00];
        if (val > maxval || (argmax < 0 && val == maxval)) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

// an exact tie goes to the lowest column, as in the CPU argmax
static __device__ __forceinline__ void argmax_update(float & maxval, int & argmax, const float val, const int col) {
    if (val > maxval || (val == maxval && col >= 0 && (argmax < 0 || col < argmax))) {
        maxval = val;
        argmax = col;
    }
}

struct argmax_rows_strided {
    const float * x;
    int32_t     * dst;
    int64_t       ncols;
    bool          nan_null = false; // ggml_argmax_set_nan_null: a row that holds a NaN gives -1

    __device__ const float * src_row(const int64_t row) const { return x + row * ncols; }
    __device__ int32_t     * dst_row(const int64_t row) const { return dst + row; }
    __device__ bool     nan_null_row(const int64_t row) const { GGML_UNUSED(row); return nan_null; }
};

static_assert(GGML_CUDA_ARGMAX_ROWS_MAX <= 32, "nan_null_mask holds one bit per row");

struct argmax_rows_list {
    const float * x[GGML_CUDA_ARGMAX_ROWS_MAX];
    int32_t     * dst[GGML_CUDA_ARGMAX_ROWS_MAX];
    uint32_t      nan_null_mask = 0; // bit r: row r gives -1 when it holds a NaN (ggml_argmax_set_nan_null)

    __device__ const float * src_row(const int64_t row) const { return x[row]; }
    __device__ int32_t     * dst_row(const int64_t row) const { return dst[row]; }
    __device__ bool     nan_null_row(const int64_t row) const { return (nan_null_mask >> row) & 1u; }
};

template <typename rows_t>
static __global__ void argmax_f32_stage1(
        const rows_t rows,
        float * part_val,
        int32_t * part_idx,
        const int64_t ncols,
        const int blocks_per_row) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const int64_t row = blockIdx.y;
    const int blk     = blockIdx.x;
    const int tid     = threadIdx.x;

    const float * rowx   = rows.src_row(row);
    const int64_t stride = (int64_t) blocks_per_row * blockDim.x;

    float maxval = -INFINITY;
    int   argmax = -1;
    bool  nan    = false; // argmax_update skips NaN, so it is noted on the side

    if ((((uintptr_t) rowx) & 15u) == 0 && (ncols & 3) == 0) {
        const float4 * rowx4 = (const float4 *) rowx;
        const int64_t ncols4 = ncols >> 2;
        for (int64_t c4 = (int64_t) blk * blockDim.x + tid; c4 < ncols4; c4 += stride) {
            const float4 v = rowx4[c4];
            const int base = (int) (c4 << 2);
            nan |= (v.x != v.x) | (v.y != v.y) | (v.z != v.z) | (v.w != v.w);
            argmax_update(maxval, argmax, v.x, base + 0);
            argmax_update(maxval, argmax, v.y, base + 1);
            argmax_update(maxval, argmax, v.z, base + 2);
            argmax_update(maxval, argmax, v.w, base + 3);
        }
    } else {
        for (int64_t col = (int64_t) blk * blockDim.x + tid; col < ncols; col += stride) {
            nan |= rowx[col] != rowx[col];
            argmax_update(maxval, argmax, rowx[col], (int) col);
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        argmax_update(maxval, argmax, val, col);
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_id = tid / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }
        __syncthreads();
        if (warp_id == 0) {
            maxval = lane_id < n_warps ? shared_maxval[lane_id] : -INFINITY;
            argmax = lane_id < n_warps ? shared_argmax[lane_id] : -1;
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                argmax_update(maxval, argmax, val, col);
            }
        }
    }

    // a part that saw a NaN reports a NaN maximum, which argmax_update never produces otherwise
    if (rows.nan_null_row(row) && __syncthreads_or(nan)) {
        maxval = NAN;
    }

    if (warp_id == 0 && lane_id == 0) {
        part_val[row * blocks_per_row + blk] = maxval;
        part_idx[row * blocks_per_row + blk] = argmax;
    }
}

template <typename rows_t>
static __global__ void argmax_f32_stage2(
        const rows_t rows,
        const float * part_val,
        const int32_t * part_idx,
        const int blocks_per_row) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const int64_t row = blockIdx.x;
    const int tid     = threadIdx.x;

    float maxval = tid < blocks_per_row ? part_val[row * blocks_per_row + tid] : -INFINITY;
    int   argmax = tid < blocks_per_row ? part_idx[row * blocks_per_row + tid] : -1;
    const bool nan = maxval != maxval; // set only by a stage-1 part of a nan_null row

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        argmax_update(maxval, argmax, val, col);
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    const int warp_id = tid / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }
        __syncthreads();
        if (warp_id == 0) {
            maxval = lane_id < n_warps ? shared_maxval[lane_id] : -INFINITY;
            argmax = lane_id < n_warps ? shared_argmax[lane_id] : -1;
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                argmax_update(maxval, argmax, val, col);
            }
        }
    }

    const bool row_nan = rows.nan_null_row(row) && __syncthreads_or(nan);

    if (warp_id == 0 && lane_id == 0) {
        *rows.dst_row(row) = argmax >= 0 ? argmax : 0;
        if (row_nan) {
            *rows.dst_row(row) = -1;
        }
    }
}

template <typename rows_t>
static void argmax_f32_two_stage(ggml_backend_cuda_context & ctx, const rows_t & rows, const int64_t ncols, const int64_t nrows) {
    cudaStream_t stream = ctx.stream();

    const int blocks_per_row = (int) std::min<int64_t>(128, (ncols + 2047) / 2048);
    ggml_cuda_pool_alloc<float>   part_val(ctx.pool(), (size_t) nrows * blocks_per_row);
    ggml_cuda_pool_alloc<int32_t> part_idx(ctx.pool(), (size_t) nrows * blocks_per_row);

    const dim3 grid1(blocks_per_row, (unsigned int) nrows, 1);
    const dim3 block1(256, 1, 1);
    ggml_cuda_kernel_launch(argmax_f32_stage1<rows_t>, {grid1, block1, 0, stream}, rows, part_val.get(), part_idx.get(), ncols, blocks_per_row);

    const int block2_x = ((blocks_per_row + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE;
    ggml_cuda_kernel_launch(argmax_f32_stage2<rows_t>, {dim3((unsigned int) nrows), dim3(block2_x), 0, stream}, rows, part_val.get(), part_idx.get(), blocks_per_row);
}

bool ggml_cuda_argmax_rows_supported(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    return ggml_cuda_argmax_fast_enabled() && dst->op == GGML_OP_ARGMAX && src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32 &&
        ggml_is_contiguous(src0) && ggml_nrows(src0) == 1 && src0->ne[0] >= 4096;
}

void ggml_cuda_argmax_rows(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_ASSERT(n > 0 && n <= GGML_CUDA_ARGMAX_ROWS_MAX);
    argmax_rows_list rows = {};
    for (int r = 0; r < n; ++r) {
        GGML_ASSERT(ggml_cuda_argmax_rows_supported(dsts[r]) && dsts[r]->src[0]->ne[0] == dsts[0]->src[0]->ne[0]);
        rows.x[r]   = (const float *) dsts[r]->src[0]->data;
        rows.dst[r] = (int32_t *) dsts[r]->data;
        rows.nan_null_mask |= (ggml_get_op_params_i32(dsts[r], 0) != 0 ? 1u : 0u) << r;
    }
    argmax_f32_two_stage(ctx, rows, dsts[0]->src[0]->ne[0], n);
}

int ggml_cuda_try_fuse_argmax_rows(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (!ggml_cuda_argmax_rows_supported(node)) {
        return 0;
    }

    // the ARGMAX nodes that follow, with only views and nodes that do not run in between
    // (the sampled rows of a ubatch, one per output; the chains of inactive rows are in the graph but not computed)
    ggml_tensor * dsts[GGML_CUDA_ARGMAX_ROWS_MAX];
    int n    = 0;
    int last = i;
    for (int j = i; j < cgraph->n_nodes && n < GGML_CUDA_ARGMAX_ROWS_MAX; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (ggml_cuda_argmax_rows_supported(t) && t->src[0]->ne[0] == node->src[0]->ne[0]) {
            dsts[n++] = t;
            last      = j;
        } else if (!ggml_cuda_is_view_or_noop(t)) {
            break;
        }
    }
    if (n < 2) {
        return 0;
    }

    ggml_cuda_argmax_rows(*ctx, dsts, n);
    return last - i;
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_matrix(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    // ggml_argmax_set_nan_null (the sampled vocabulary rows of the device greedy argmax): the two-stage kernel, whatever
    // the shape, so that the single-block kernel stays as it is
    if (ggml_get_op_params_i32(dst, 0) != 0) {
        argmax_rows_strided rows_nan{src0_d, dst_d, ne00};
        rows_nan.nan_null = true;
        argmax_f32_two_stage(ctx, rows_nan, ne00, nrows);
        return;
    }

    // a few long rows (sampled vocabulary rows): split each row over several blocks
    if (ggml_cuda_argmax_fast_enabled() && ggml_is_contiguous(src0) && nrows <= GGML_CUDA_ARGMAX_ROWS_MAX && ne00 >= 4096) {
        argmax_f32_two_stage(ctx, argmax_rows_strided{src0_d, dst_d, ne00}, ne00, nrows);
        return;
    }

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    GGML_ASSERT(ne00 <= INT32_MAX - num_threads);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(
        src0_d, dst_d, ne00, src0->nb[0] / sizeof(float), src0->nb[1] / sizeof(float));
}
