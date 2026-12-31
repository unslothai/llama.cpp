// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "top-k-mask.cuh"
#include "convert.cuh"
#include "qsa-topk-sparse.cuh"

#define CUDA_TOP_K_MASK_BLOCK_SIZE 512

// one block per row (or per column range of a long row): fill the row with -inf, then copy the mask cells of the live picks and the extra cells
template <typename T>
static __global__ void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    constexpr int64_t nv16 = sizeof(int4)/sizeof(T);
    const int64_t n_unit = vec ? nv16 : 1;
    const int64_t c0 = n_unit*((int64_t) blockIdx.y*(n_kv/n_unit)/gridDim.y);
    const int64_t c1 = blockIdx.y + 1 == gridDim.y ? n_kv : n_unit*((int64_t) (blockIdx.y + 1)*(n_kv/n_unit)/gridDim.y);
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const T       * mask_row  = mask  + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = c0/nv + threadIdx.x; i < c1/nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    // one thread per pick or extra cell; cells kept twice get the same value
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= c0 && c < c1) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p >= c0 && p < c1) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + p*sb1];
            if (c >= c0 && c < c1) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

template <typename T>
static void top_k_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv = mask->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores need every dst row aligned
    const bool vec = (n_kv*sizeof(T)) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    // a long row is split over blocks that each fill and scatter into their own range of columns, in 16-byte units
    // (GGML_CUDA_TOP_K_MASK_SPLIT=0: one block per row; HIP and MUSA keep one block per row, the split was not run there)
    static const bool split = [] {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
        return false;
#else
        const char * e = getenv("GGML_CUDA_TOP_K_MASK_SPLIT");
        return e == nullptr || atoi(e) != 0;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    }();
    const int64_t n_split = vec && split ? std::max<int64_t>(1, std::min<int64_t>(n_kv/4096, 64)) : 1;
    const dim3 grid_dims(ggml_nrows(dst), n_split, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_mask_kernel<T>, launch_params,
            (const T *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_kv, dst->ne[1], dst->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/sizeof(T), mask->nb[2]/sizeof(T), mask->nb[3]/sizeof(T),
            dst->nb[1]/sizeof(T),  dst->nb[2]/sizeof(T),  dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            vec);
}

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
#ifdef GGML_USE_HIP
// one bit per cell instead of one fp16 value: one block per row clears its words, then sets the bits of the live picks and the extra cells
static __global__ void top_k_mask_bits_kernel(
        const int32_t * __restrict__ top_k, const float * __restrict__ score, const int32_t * __restrict__ blocks, const int32_t * __restrict__ extra,
        uint32_t * __restrict__ dst, const int n_words, const int n_top, const int n_pick, const int n_blk, const int n_extra,
        const int64_t sk1, const int64_t ss1, const int64_t sb1, const int64_t se1) {
    const int64_t ir = blockIdx.x;
    uint32_t * row = dst + ir*n_words;
    for (int i = threadIdx.x; i < n_words; i += blockDim.x) {
        row[i] = 0;
    }
    __syncthreads();

    const int32_t n_kv = 32*n_words;
    // cells of one pick are neighbors: join the bits of one word before the atomic
    int      w    = -1;
    uint32_t bits = 0;
    const auto set = [&](const int32_t c) {
        if (c < 0 || c >= n_kv) {
            return;
        }
        if (c/32 != w) {
            if (bits) {
                atomicOr(row + w, bits);
            }
            w    = c/32;
            bits = 0;
        }
        bits |= 1u << (c % 32);
    };
    for (int i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            set(extra[ir*se1 + i - n_top]);
            continue;
        }
        const int32_t p = top_k[ir*sk1 + i];
        if (p < 0 || p >= n_pick || !(score[ir*ss1 + p] > -INFINITY)) {
            continue;
        }
        for (int k = 0; k < n_blk; ++k) {
            set(blocks[p*sb1 + k]);
        }
    }
    if (bits) {
        atomicOr(row + w, bits);
    }
}

static bool top_k_mask_bits_flat(const ggml_tensor * t) {
    return t->nb[0] == ggml_element_size(t) && t->nb[1] % t->nb[0] == 0 && t->ne[2] == 1 && t->ne[3] == 1;
}

static void top_k_mask_bits_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];
    GGML_ASSERT(ggml_is_contiguous(dst) && top_k_mask_bits_flat(dst) && top_k_mask_bits_flat(top_k) && top_k_mask_bits_flat(score) &&
        top_k_mask_bits_flat(blocks) && top_k_mask_bits_flat(extra));

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dim3(dst->ne[1], 1, 1), dim3(256, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(top_k_mask_bits_kernel, launch_params,
        (const int32_t *) top_k->data, (const float *) score->data, (const int32_t *) blocks->data, (const int32_t *) extra->data, (uint32_t *) dst->data,
        (int) dst->ne[0], (int) top_k->ne[0], (int) blocks->ne[1], (int) blocks->ne[0], (int) extra->ne[0],
        (int64_t) (top_k->nb[1]/4), (int64_t) (score->nb[1]/4), (int64_t) (blocks->nb[1]/4), (int64_t) (extra->nb[1]/4));
}
#endif // GGML_USE_HIP
// SPDX-SnippetEnd

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_cuda_qsa_topk_sparse_skip(dst)) {
        return;
    }
    ggml_cuda_top_k_mask_run(ctx, dst);
}

void ggml_cuda_top_k_mask_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_cuda<float>(ctx, dst);
            break;
#ifdef GGML_USE_HIP
        case GGML_TYPE_I32:
            top_k_mask_bits_cuda(ctx, dst);
            break;
#endif // GGML_USE_HIP
        default:
            GGML_ABORT("unsupported type");
    }
}

// one thread per list entry, blockIdx.x is the row: the cell of a live pick or an extra cell, else -1
// the picks are listed in pick order, as in the grouped kernel: the order of top_k is unspecified and the list order
// is the order of the attention sums
template <typename T>
static __global__ void top_k_rows_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_res, const int64_t ne1, const int64_t ne2, const int32_t n_kv,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    // the picks of the row, to rank each pick among them
    extern __shared__ int32_t picks[];
    for (int64_t j = threadIdx.x; j < n_top; j += blockDim.x) {
        picks[j] = top_k_row[j*sk0];
    }
    __syncthreads();

    const int64_t e = int64_t(blockIdx.y)*blockDim.x + threadIdx.x;
    if (e < n_res) {
        int32_t c = -1;
        int64_t d = e;
        if (e < n_top*n_blk) {
            const int64_t k = e / n_blk;
            const int32_t p = picks[k];
            int64_t r = 0;
            for (int64_t j = 0; j < n_top; ++j) {
                r += picks[j] < p || (picks[j] == p && j < k);
            }
            d = r*n_blk + e % n_blk;
            bool live = p >= 0 && p < n_pick;
            if (live && score) {
                live = score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
            }
            if (live) {
                c = blocks ? blocks[(e % n_blk)*sb0 + p*sb1] : p;
            }
        } else if (e < n_top*n_blk + n_extra) {
            c = extra[(e - n_top*n_blk)*se0 + i1*se1 + i2*se2 + i3*se3];
        }
        if (c < 0 || c >= n_kv) {
            c = -1;
        }

        if constexpr (std::is_same_v<T, int32_t>) {
            dst_row[d] = c;
        } else {
            dst_row[d] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
        }
    }
}

// one block per row, the same list as top_k_rows_kernel without its loop over all picks for every list entry: a counting sort of
// the picks over the n_pick cells in shared memory. A list entry depends only on the cell of its pick, so picks of the same cell
// need no order among them; the picks below 0 come first and the picks at or past n_pick last, as in the sorted CPU list
template <typename T, int block_size>
static __global__ void top_k_rows_count_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_res, const int64_t ne1, const int64_t ne2, const int32_t n_kv,
        const int n_top, const int n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    // count[n_pick]: picks per cell, then the list position of the cell's first pick; cells[n_top]: the cell of each list
    // position in sorted order, -1 where the pick is not live
    extern __shared__ int32_t smem_count[];
    int32_t * count = smem_count;
    int32_t * cells = smem_count + n_pick;
    __shared__ int32_t part[block_size/32];
    __shared__ int32_t n_lo;
    __shared__ int32_t n_hi;

    for (int v = threadIdx.x; v < n_pick; v += block_size) {
        count[v] = 0;
    }
    if (threadIdx.x == 0) {
        n_lo = 0;
        n_hi = 0;
    }
    __syncthreads();

    ggml_cuda_pdl_sync();

    for (int j = threadIdx.x; j < n_top; j += block_size) {
        const int32_t p = top_k_row[j*sk0];
        if (p < 0) {
            atomicAdd(&n_lo, 1);
        } else if (p >= n_pick) {
            atomicAdd(&n_hi, 1);
        } else {
            atomicAdd(count + p, 1);
        }
    }
    __syncthreads();

    // exclusive scan of the counts: each thread owns a contiguous range of cells
    const int chunk = (n_pick + block_size - 1)/block_size;
    const int v0    = min(n_pick, (int) threadIdx.x*chunk);
    const int v1    = min(n_pick, v0 + chunk);
    int sum = 0;
    for (int v = v0; v < v1; ++v) {
        sum += count[v];
    }
    // inclusive scan of the range sums within each warp, then over the warp totals
    constexpr int warp_size = 32;
    constexpr int n_warps   = block_size/warp_size;
    static_assert(n_warps <= warp_size, "one warp scans the warp totals");
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    int incl = sum;
#pragma unroll
    for (int off = 1; off < warp_size; off <<= 1) {
        const int add = ggml_cuda_shfl_up(incl, off, warp_size);
        incl += lane >= off ? add : 0;
    }
    if (lane == warp_size - 1) {
        part[warp] = incl;
    }
    __syncthreads();
    if (warp == 0) {
        int t = lane < n_warps ? part[lane] : 0;
#pragma unroll
        for (int off = 1; off < warp_size; off <<= 1) {
            const int add = ggml_cuda_shfl_up(t, off, warp_size);
            t += lane >= off ? add : 0;
        }
        if (lane < n_warps) {
            part[lane] = t;
        }
    }
    __syncthreads();

    int pos = n_lo + (warp > 0 ? part[warp - 1] : 0) + incl - sum;
    for (int v = v0; v < v1; ++v) {
        const int c = count[v];
        if (c == 0) {
            continue;
        }
        const bool live = !score || score[v*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
        for (int i = 0; i < c; ++i) {
            cells[pos + i] = live ? v : -1;
        }
        pos += c;
    }
    for (int r = threadIdx.x; r < n_lo; r += block_size) {
        cells[r] = -1;
    }
    for (int r = n_top - n_hi + threadIdx.x; r < n_top; r += block_size) {
        cells[r] = -1;
    }
    __syncthreads();

    // list entry d = r*n_blk + b holds block b of the pick of rank r, then come the extra cells and the padding
    const int64_t n_list = (int64_t) n_top*n_blk;
    for (int64_t d = threadIdx.x; d < n_res; d += block_size) {
        int32_t c = -1;
        if (d < n_list) {
            const int32_t v = cells[d / n_blk];
            if (v >= 0) {
                c = blocks ? blocks[(d % n_blk)*sb0 + v*sb1] : v;
            }
        } else if (d < n_list + n_extra) {
            c = extra[(d - n_list)*se0 + i1*se1 + i2*se2 + i3*se3];
        }
        if (c < 0 || c >= n_kv) {
            c = -1;
        }

        if constexpr (std::is_same_v<T, int32_t>) {
            dst_row[d] = c;
        } else {
            dst_row[d] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
        }
    }
}

// one block per group of n_group rows: mark the rows in which each pick is live, then list the marked picks in pick order
// the rows past ne1 that complete the last group have no picks and no extra cells
template <typename T, int block_size>
static __global__ void top_k_rows_grouped_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst, uint32_t * rows_of_all,
        const int64_t n_res, const int64_t ne1, const int64_t n_grp1, const int64_t ne2, const int32_t n_kv, const int n_group,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ig = blockIdx.x;
    const int64_t g  = ig % n_grp1;
    const int64_t i2 = (ig / n_grp1) % ne2;
    const int64_t i3 = ig / (n_grp1*ne2);

    uint32_t * rows_of = rows_of_all + ig*n_pick;

    // the list stores the cell once, the mask stores each row's visibility of it
    auto emit = [&](const int64_t e, int32_t c, const uint32_t rows) {
        c = c >= 0 && c < n_kv ? c : -1;
        if constexpr (std::is_same_v<T, int32_t>) {
            dst[g*sd1 + i2*sd2 + i3*sd3 + e] = c;
        } else {
            for (int j = 0; j < n_group; ++j) {
                dst[(g*n_group + j)*sd1 + i2*sd2 + i3*sd3 + e] = ggml_cuda_cast<T>(c >= 0 && ((rows >> j) & 1) ? 0.0f : -INFINITY);
            }
        }
    };

    ggml_cuda_pdl_sync();

    for (int64_t p = threadIdx.x; p < n_pick; p += block_size) {
        rows_of[p] = 0;
    }
    __syncthreads();

    for (int64_t k = threadIdx.x; k < n_group*n_top; k += block_size) {
        const int     j  = k / n_top;
        const int64_t i1 = g*n_group + j;
        if (i1 >= ne1) {
            break;
        }
        const int32_t p  = top_k[(k % n_top)*sk0 + i1*sk1 + i2*sk2 + i3*sk3];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        atomicOr(rows_of + p, 1u << j);
    }
    __syncthreads();

    // compact the marked picks: block-wide exclusive count per chunk of block_size picks
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps   = block_size / warp_size;
    __shared__ int warp_count[n_warps];
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;

    int64_t n_listed = 0;
    for (int64_t p0 = 0; p0 < n_pick; p0 += block_size) {
        const int64_t  p    = p0 + threadIdx.x;
        const uint32_t rows = p < n_pick ? rows_of[p] : 0;

        const ggml_cuda_thread_mask_t ballot = ggml_cuda_ballot(rows != 0);
        if (lane == 0) {
            warp_count[warp] = ggml_cuda_popc(ballot);
        }
        __syncthreads();
        int before = 0;
        int total  = 0;
        for (int w = 0; w < n_warps; ++w) {
            before += w < warp ? warp_count[w] : 0;
            total  += warp_count[w];
        }
        __syncthreads();

        if (rows != 0) {
            const int64_t e0 = (n_listed + before + ggml_cuda_popc(ballot & (((ggml_cuda_thread_mask_t) 1 << lane) - 1)))*n_blk;
            for (int64_t i = 0; i < n_blk; ++i) {
                emit(e0 + i, blocks ? blocks[i*sb0 + p*sb1] : (int32_t) p, rows);
            }
        }
        n_listed += total;
    }

    // each row's own extra cells, then the padding
    const int64_t e_extra = n_listed*n_blk;
    for (int64_t k = threadIdx.x; k < n_group*n_extra; k += block_size) {
        const int     j  = k / n_extra;
        const int64_t i1 = g*n_group + j;
        emit(e_extra + k, i1 < ne1 ? extra[(k % n_extra)*se0 + i1*se1 + i2*se2 + i3*se3] : -1, 1u << j);
    }
    for (int64_t e = e_extra + n_group*n_extra + threadIdx.x; e < n_res; e += block_size) {
        emit(e, -1, 0);
    }
}

template <typename T>
static void top_k_rows_grouped_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int32_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int     n_group = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_res   = dst->ne[0];
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_grp1  = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t n_groups = n_grp1*top_k->ne[2]*top_k->ne[3];

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(n_groups <= INT_MAX);

    ggml_cuda_pool_alloc<uint32_t> rows_of(ctx.pool(), n_groups*n_pick);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(n_groups, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_grouped_kernel<T, CUDA_TOP_K_MASK_BLOCK_SIZE>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data, rows_of.get(),
            n_res, top_k->ne[1], n_grp1, top_k->ne[2], n_kv, n_group,
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

template <typename T>
static void top_k_rows_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        top_k_rows_grouped_cuda<T>(ctx, dst);
        return;
    }

    const int32_t n_kv  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res = dst->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T));

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    // one block per row with a counting sort of the picks while the counts fit in shared memory, before Ada Lovelace: there the
    // rank loop takes about twice as long (Ampere, 512 picks: 14.6 -> 7.9 us per row list), on Blackwell both take about 9 us
    // (GGML_CUDA_TOP_K_ROWS_COUNT=0: always the loop, 1: the counting sort on every device; HIP and MUSA keep the loop, the
    // counting sort was not run there)
    static const int count_env = [] {
        const char * e = getenv("GGML_CUDA_TOP_K_ROWS_COUNT");
        return e == nullptr ? -1 : atoi(e);
    }();
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    const bool count_sort = false;
    GGML_UNUSED(count_env);
#else
    const bool count_sort = count_env < 0 ? ggml_cuda_info().devices[ctx.device].cc < GGML_CUDA_CC_ADA_LOVELACE : count_env != 0;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    constexpr int count_block_size = 512;
    constexpr int count_max        = 8192; // n_pick + n_top ints, 32 KiB
    const int64_t n_top = top_k->ne[0];
    if (count_sort && n_top >= 1 && n_pick >= 1 && n_pick + n_top <= count_max && ggml_nrows(dst) <= INT_MAX) {
        const dim3 block_dims(count_block_size, 1, 1);
        const dim3 grid_dims(ggml_nrows(dst), 1, 1);
        const size_t smem = (n_pick + n_top)*sizeof(int32_t);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, smem, ctx.stream());

        ggml_cuda_kernel_launch(top_k_rows_count_kernel<T, count_block_size>, launch_params,
                (const int32_t *) top_k->data,
                score  ? (const float   *) score->data  : nullptr,
                blocks ? (const int32_t *) blocks->data : nullptr,
                extra  ? (const int32_t *) extra->data  : nullptr,
                (T *) dst->data,
                n_res, dst->ne[1], dst->ne[2], n_kv,
                (int) n_top, (int) n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
                dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
                top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
                score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
                blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
                extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
        return;
    }

    const int block_size = 256;

    GGML_ASSERT((n_res + block_size - 1)/block_size <= 65535);
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), (n_res + block_size - 1)/block_size, 1);
    const size_t smem = top_k->ne[0]*sizeof(int32_t);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, smem, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_kernel<T>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_res, dst->ne[1], dst->ne[2], n_kv,
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_I32:
            top_k_rows_cuda<int32_t>(ctx, dst);
            break;
        case GGML_TYPE_F16:
            top_k_rows_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_rows_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}
