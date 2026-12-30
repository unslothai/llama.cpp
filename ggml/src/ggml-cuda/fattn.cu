// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#if defined(FLASH_ATTN_AVAILABLE) && GGML_CUDA_FA_Q8_0_Q8_0 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "fattn-verify6.cuh"
#endif
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn-wmma512.cuh"
#include "fattn.cuh"
#include "qsa-topk-sparse.cuh"

#include <atomic>
#include <cinttypes>

template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_to_KV_max(
        const half2 * mask_ptr, int * KV_max_ptr, const int ne30, const int64_t s31, const uint3 ne33, const int64_t s33) {
    const half2 * GGML_CUDA_RESTRICT mask   = mask_ptr;
    int         * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;

    mask += fastmodulo(sequence, ne33)*s33 + jt*ncols1*s31;

    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 1;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    int KV_max_sj = (ne30 - 1) * FATTN_KQ_STRIDE;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        int all_inf = 1;

#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
            const float2 tmp = __half22float2(mask[j*s31 + KV_max_sj/2 + tid]);
            all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
        }

        all_inf = warp_reduce_all(all_inf);
        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = all_inf;
        }
        __syncthreads();
        all_inf = buf_iw[tid % WARP_SIZE];
        __syncthreads();
        all_inf = warp_reduce_all(all_inf);

        if (!all_inf) {
            break;
        }
    }

    // If the break in the loop was not triggered, KV_max_sj is now -FATTN_KQ_STRIDE.
    // If the break was triggered it's the lower edge of the tile with the first non-masked values.
    // In either case, walk back the decrementation by FATTN_KQ_STRIDE.
    KV_max_sj += FATTN_KQ_STRIDE;

    if (threadIdx.x != 0) {
        return;
    }

    KV_max[sequence*ne31 + jt] = KV_max_sj;
}

template <int ncols1>
void launch_fattn_mask_to_KV_max(const ggml_cuda_kernel_launch_params & params, const half2 * mask, int * KV_max, int iter_k, int64_t s31, uint3 ne33, int64_t s33) {
    ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, params, mask, KV_max, iter_k, s31, ne33, s33);
}

#define DECL_FATTN_MASK(ncols1) \
    template void launch_fattn_mask_to_KV_max<ncols1>(const ggml_cuda_kernel_launch_params &, const half2 *, int *, int, int64_t, uint3, int64_t)

DECL_FATTN_MASK(1);
DECL_FATTN_MASK(2);
DECL_FATTN_MASK(4);
DECL_FATTN_MASK(8);
DECL_FATTN_MASK(16);
DECL_FATTN_MASK(32);
DECL_FATTN_MASK(64);

#undef DECL_FATTN_MASK

template<int D> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_combine_results(
        const float  * VKQ_parts_ptr,
        const float2 * VKQ_meta_ptr,
        float * dst_ptr,
        const int parallel_blocks) {
    ggml_cuda_pdl_lc();
    const float  * GGML_CUDA_RESTRICT VKQ_parts = VKQ_parts_ptr;
    const float2 * GGML_CUDA_RESTRICT VKQ_meta  = VKQ_meta_ptr;
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    // Dimension 0: threadIdx.x
    // Dimension 1: blockIdx.x
    // Dimension 2: blockIdx.y
    // Dimension 3: blockIdx.z
    // Memory layout is permuted with [0, 2, 1, 3]

    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int j_dst_unrolled = (sequence*ne01 + col)*ne02 + head;

    VKQ_parts += j_dst_unrolled * parallel_blocks*D;
    VKQ_meta  += j_dst_unrolled * parallel_blocks;
    dst       += j_dst_unrolled *                 D;

    const int tid = threadIdx.x;
    __builtin_assume(tid < D);

    extern __shared__ float2 meta[];
    ggml_cuda_pdl_sync();
    for (int i = tid; i < 2*parallel_blocks; i += D) {
        ((float *) meta)[i] = ((const float *)VKQ_meta) [i];
    }

    __syncthreads();

    float kqmax = meta[0].x;
    for (int l = 1; l < parallel_blocks; ++l) {
        kqmax = max(kqmax, meta[l].x);
    }

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
#if defined(GCN) || defined(CDNA)
    // compute the scales once in shared memory, the unrolled loop then needs few registers and keeps the occupancy
    __syncthreads();
    for (int l = tid; l < parallel_blocks; l += D) {
        meta[l].x = expf(meta[l].x - kqmax);
    }
    __syncthreads();
#pragma unroll 4
    for (int l = 0; l < parallel_blocks; ++l) {
        VKQ_denominator += meta[l].x * meta[l].y;
    }
#pragma unroll 8
    for (int l = 0; l < parallel_blocks; ++l) {
        VKQ_numerator += meta[l].x * VKQ_parts[(int64_t) l*D + tid];
    }
#else
#ifdef GGML_USE_HIP
#pragma unroll 8
#endif // GGML_USE_HIP
    for (int l = 0; l < parallel_blocks; ++l) {
        const float KQ_max_scale = expf(meta[l].x - kqmax);

        VKQ_numerator   += KQ_max_scale * VKQ_parts[l*D + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }
#endif // defined(GCN) || defined(CDNA)

    dst[tid] = fattn_normalize(VKQ_numerator, VKQ_denominator);
}

template <int DV>
void launch_fattn_combine_results(const ggml_cuda_kernel_launch_params & params, const float * parts, const float2 * meta, float * dst, int parallel_blocks) {
    ggml_cuda_kernel_launch(flash_attn_combine_results<DV>, params, parts, meta, dst, parallel_blocks);
}

#define DECL_FATTN_COMBINE(DV) \
    template void launch_fattn_combine_results<DV>(const ggml_cuda_kernel_launch_params &, const float *, const float2 *, float *, int)

DECL_FATTN_COMBINE(40);
DECL_FATTN_COMBINE(64);
DECL_FATTN_COMBINE(72);
DECL_FATTN_COMBINE(80);
DECL_FATTN_COMBINE(96);
DECL_FATTN_COMBINE(112);
DECL_FATTN_COMBINE(128);
DECL_FATTN_COMBINE(256);
DECL_FATTN_COMBINE(512);

#undef DECL_FATTN_COMBINE

#if !defined(GGML_USE_MUSA)

// columns per thread and pass of flash_attn_mask_to_sparse_indices, fewer for 8 queries to limit the registers for the loads
static constexpr __host__ __device__ int flash_attn_mask_to_sparse_indices_cpt(const int ncols1) {
    return ncols1 == 1 ? 64 : 16;
}

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
// coalesced loads of 8 columns, a thread then compacts cpt contiguous columns
// aligned: ne30, s31, s33 are multiples of 8 and the mask is 16 byte aligned, else the 8 columns are loaded one by one
template <int ncols1, bool oob, bool aligned, int nthreads>
__launch_bounds__(nthreads, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = nthreads/warp_size;
    constexpr int cpt       = flash_attn_mask_to_sparse_indices_cpt(ncols1);
    constexpr int nload     = cpt/8;
    using sel_t = std::conditional_t<nload == 8, uint64_t, std::conditional_t<nload == 4, uint32_t, uint16_t>>;
    static_assert(nload == 8 || nload == 4 || nload == 2, "bad nload");

    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_counts[nwarps];
    // one byte per 8 columns: bit e is set if column 8*c + e is selected
    __shared__ __align__(8) uint8_t sel_lds[nthreads*nload];

    int row_count = 0;
    for (int i0 = 0; i0 < ne30; i0 += nthreads*cpt) {
        // -inf has all exponent bits set, as does any other non-finite value
        int4 tmp[ncols1][nload];
#pragma unroll
        for (int q = 0; q < ncols1; ++q) {
#pragma unroll
            for (int l = 0; l < nload; ++l) {
                const int i = i0 + 8*(l*nthreads + tid);
                tmp[q][l] = make_int4(0x7c007c00, 0x7c007c00, 0x7c007c00, 0x7c007c00);
                if (oob && q >= q1 - q0) {
                    continue;
                }
                if constexpr (aligned) {
                    if (i < ne30) {
                        ggml_cuda_memcpy_1<16>(&tmp[q][l], mask + q*s31 + i);
                    }
                } else {
                    __align__(16) half h[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        h[e] = i + e < ne30 ? mask[q*s31 + i + e] : __ushort_as_half(0x7c00);
                    }
                    ggml_cuda_memcpy_1<16>(&tmp[q][l], h);
                }
            }
        }
#pragma unroll
        for (int l = 0; l < nload; ++l) {
            // A half is non-finite iff all 5 exponent bits (0x7c00) are set, so a column is
            // selected by at least one query iff the bitwise AND across queries clears at least
            // one exponent bit. Folding across queries first also avoids a ptxas 12.x bug that
            // miscompiles multi-query bit-OR packing into P2R.B1 (dropping q=1 lanes 0 and 1).
            uint32_t w[4] = {0x7c007c00u, 0x7c007c00u, 0x7c007c00u, 0x7c007c00u};
#pragma unroll
            for (int q = 0; q < ncols1; ++q) {
                w[0] &= (uint32_t) tmp[q][l].x;
                w[1] &= (uint32_t) tmp[q][l].y;
                w[2] &= (uint32_t) tmp[q][l].z;
                w[3] &= (uint32_t) tmp[q][l].w;
            }
            uint32_t sel_l = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                sel_l |= uint32_t((w[k] & 0x00007c00u) != 0x00007c00u) << (2*k + 0);
                sel_l |= uint32_t((w[k] & 0x7c000000u) != 0x7c000000u) << (2*k + 1);
            }
            sel_lds[l*nthreads + tid] = sel_l;
        }
        __syncthreads();

        const int i_t = i0 + tid*cpt;
        sel_t sel_bits;
        memcpy(&sel_bits, sel_lds + tid*nload, sizeof(sel_bits));
        uint64_t sel = sel_bits;

        const int cnt  = __popcll(sel);
        const int incl = warp_prefix_inclusive_sum<int, warp_size>(cnt);
        if (lane == warp_size - 1) {
            warp_counts[warp] = incl;
        }
        __syncthreads();

        int dst   = row_count + incl - cnt;
        int total = 0;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            const int c = warp_counts[w];
            dst   += w < warp ? c : 0;
            total += c;
        }
        while (sel != 0 && dst < n_kv_max) {
            indices[dst++] = i_t + __ffsll((unsigned long long) sel) - 1;
            sel &= sel - 1;
        }
        row_count += total;
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += nthreads) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}

template <bool aligned, int nthreads>
static void launch_mask_to_sparse_indices(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, const int32_t n_queries, const int32_t ncols1, const int32_t n_kv_max,
        const int64_t s31, const int64_t s33, const dim3 blocks_num, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, dim3(nthreads, 1, 1), 0, stream);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false, aligned, nthreads> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true,  aligned, nthreads> :
                                             flash_attn_mask_to_sparse_indices<8, false, aligned, nthreads>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
}

template <bool aligned>
static void launch_mask_to_sparse_indices(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, const int32_t n_queries, const int32_t ncols1, const int32_t n_kv_max,
        const int64_t s31, const int64_t s33, const dim3 blocks_num, cudaStream_t stream) {
    // the smallest block that scans the row in one pass
    const int64_t cpt = flash_attn_mask_to_sparse_indices_cpt(ncols1);
    if (mask->ne[0] <= 256*cpt) {
        launch_mask_to_sparse_indices<aligned, 256>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else if (mask->ne[0] <= 512*cpt) {
        launch_mask_to_sparse_indices<aligned, 512>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else {
        launch_mask_to_sparse_indices<aligned, 1024>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    }
}

static __device__ __forceinline__ bool fattn_half_bits_is_finite(const uint16_t bits) {
    // IEEE 754 binary16: the exponent bits are all set only for +/-inf and NaN
    return (bits & 0x7C00u) != 0x7C00u;
}

// bit k is set if the k-th of the eight halfs in v is finite. The halfs are taken from the 32-bit words of v with 32-bit
// compares: with per-half 16-bit compares (a uint16_t view of the int4) ptxas 12.8 packs the bits of the second and later
// mask rows into bits 8-9 instead of 0-1 (P2R.B1) on sm_75 to sm_90, so the count and compact kernels listed wrong cells.
static __device__ __forceinline__ uint32_t fattn_int4_finite_bits(const int4 v) {
    const uint32_t w[4] = {(uint32_t) v.x, (uint32_t) v.y, (uint32_t) v.z, (uint32_t) v.w};
    uint32_t bits = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        bits |= uint32_t(fattn_half_bits_is_finite(uint16_t(w[k/2] >> (16*(k%2))))) << k;
    }
    return bits;
}

// The multi-block compaction for long masks: the single-block kernel above walks the whole row in one block, which at 64k
// cells and 8 queries per list costs over 100 us per layer. Pass 1 counts the selected cells of each chunk, pass 2 prefix sums
// the chunk counts and writes the indices of its chunk. The lists, counts and -1 padding are the ones the single-block kernel
// writes (ascending, the first n_kv_max selected cells). GGML_CUDA_FA_COMPACT_CHUNKS=0: off.
// Pass 1 of multi-block sparse mask compaction: count selected columns per chunk in parallel across SMs.
template <int ncols1, bool oob, bool vec>
__launch_bounds__(256, 2)
static __global__ void flash_attn_mask_count_chunks(
        const half * mask_ptr, int32_t * chunk_counts_ptr, const int ne30, const int n_queries,
        const int chunk_size, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int chunk    = blockIdx.x;
    const int group    = blockIdx.y;
    const int sequence = blockIdx.z;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);
    const int nq = q1 - q0;

    const int c_beg = chunk * chunk_size;
    const int c_end = min(c_beg + chunk_size, ne30);

    const uint16_t * mask = (const uint16_t *) (mask_ptr + sequence*s33 + q0*s31);

    int thread_count = 0;
    if constexpr (vec) {
        for (int i = c_beg + 8*tid; i < c_end; i += 8*256) {
            if (i + 8 > c_end) {
                for (int ii = i; ii < c_end; ++ii) {
                    bool selected = false;
#pragma unroll
                    for (int q = 0; q < ncols1; ++q) {
                        if (!oob || q < nq) {
                            selected |= fattn_half_bits_is_finite(mask[q*s31 + ii]);
                        }
                    }
                    thread_count += (int) selected;
                }
                break;
            }
            int4 v[ncols1];
#pragma unroll
            for (int q = 0; q < ncols1; ++q) {
                v[q] = !oob || q < nq ? *(const int4 *) (mask + q*s31 + i) : make_int4(-1, -1, -1, -1);
            }
            uint32_t selected = 0;
#pragma unroll
            for (int q = 0; q < ncols1; ++q) {
                selected |= fattn_int4_finite_bits(v[q]);
            }
            thread_count += __popc(selected);
        }
    } else {
        for (int i = c_beg + tid; i < c_end; i += 256) {
            bool selected = false;
#pragma unroll
            for (int q = 0; q < ncols1; ++q) {
                if (!oob || q < nq) {
                    selected |= fattn_half_bits_is_finite(mask[q*s31 + i]);
                }
            }
            thread_count += (int) selected;
        }
    }

    int warp_sum = warp_reduce_sum(thread_count);
    __shared__ int warp_sums[256/warp_size];
    if (lane == 0) {
        warp_sums[warp] = warp_sum;
    }
    __syncthreads();

    if (tid == 0) {
        int total = 0;
#pragma unroll
        for (int iw = 0; iw < 256/warp_size; ++iw) {
            total += warp_sums[iw];
        }
        const int64_t list_idx = int64_t(sequence)*gridDim.y + group;
        chunk_counts_ptr[list_idx*gridDim.x + chunk] = total;
    }
    __syncthreads();
    ggml_cuda_pdl_lc();
}

// Pass 2 of multi-block sparse mask compaction: prefix-sum chunk counts and scatter selected indices in ascending order.
template <int ncols1, bool oob, bool vec>
__launch_bounds__(256, 2)
static __global__ void flash_attn_mask_compact_chunks(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int32_t * chunk_counts_ptr,
        const int ne30, const int n_queries, const int n_kv_max, const int chunk_size, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;
    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int chunk    = blockIdx.x;
    const int n_chunks = gridDim.x;
    const int group    = blockIdx.y;
    const int sequence = blockIdx.z;
    const int64_t list_idx = int64_t(sequence)*gridDim.y + group;

    static_assert(FATTN_COMPACT_MASK_MAX_CHUNKS <= 256, "one chunk count per thread");
    __shared__ int warp_offsets[256/warp_size];
    __shared__ int warp_before[256/warp_size];
    __shared__ int warp_total[256/warp_size];
    __shared__ int row_count;
    __shared__ int chunk_count;
    __shared__ int my_count_s;
    __shared__ int total_count_s;

    {
        const int cnt    = tid < n_chunks ? chunk_counts_ptr[list_idx*n_chunks + tid] : 0;
        const int before = warp_reduce_sum(tid < chunk ? cnt : 0);
        const int total  = warp_reduce_sum(cnt);
        if (tid == chunk) {
            my_count_s = cnt;
        }
        if (lane == 0) {
            warp_before[warp] = before;
            warp_total[warp]  = total;
        }
        __syncthreads();
        if (tid == 0) {
            int my_off = 0;
            int off    = 0;
#pragma unroll
            for (int iw = 0; iw < 256/warp_size; ++iw) {
                my_off += warp_before[iw];
                off    += warp_total[iw];
            }
            row_count     = my_off;
            total_count_s = off;
        }
        __syncthreads();
    }

    int32_t * indices = indices_ptr + list_idx*n_kv_max;
    const int count = min(total_count_s, n_kv_max);
    if (chunk == 0 && tid == 0) {
        counts_ptr[list_idx] = count;
    }
    // Distribute trailing -1 padding across all chunks instead of bottlenecking chunk 0.
    for (int i = count + chunk * blockDim.x + tid; i < n_kv_max; i += n_chunks * blockDim.x) {
        indices[i] = -1;
    }

    // Empty chunks (most chunks for sparse masks) and chunks past n_kv_max exit without touching mask memory.
    if (my_count_s == 0 || row_count >= n_kv_max) {
        __syncthreads();
        ggml_cuda_pdl_lc();
        return;
    }

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);
    const int nq = q1 - q0;

    const int c_beg = chunk * chunk_size;
    const int c_end = min(c_beg + chunk_size, ne30);

    const uint16_t * mask = (const uint16_t *) (mask_ptr + sequence*s33 + q0*s31);

    if constexpr (vec) {
        for (int i0 = c_beg; i0 < c_end; i0 += 256*8) {
            if (row_count >= n_kv_max) {
                break;
            }
            const int col0 = i0 + 8*tid;
            uint32_t sel_bits = 0;
            if (col0 + 8 <= c_end) {
                int4 v[ncols1];
#pragma unroll
                for (int q = 0; q < ncols1; ++q) {
                    v[q] = !oob || q < nq ? *(const int4 *) (mask + q*s31 + col0) : make_int4(-1, -1, -1, -1);
                }
#pragma unroll
                for (int q = 0; q < ncols1; ++q) {
                    sel_bits |= fattn_int4_finite_bits(v[q]);
                }
            } else if (col0 < c_end) {
                for (int k = 0; k < c_end - col0; ++k) {
                    bool selected = false;
#pragma unroll
                    for (int q = 0; q < ncols1; ++q) {
                        if (!oob || q < nq) {
                            selected |= fattn_half_bits_is_finite(mask[q*s31 + col0 + k]);
                        }
                    }
                    sel_bits |= uint32_t(selected) << k;
                }
            }

            const int cnt = __popc(sel_bits);
            int warp_incl = cnt;
#pragma unroll
            for (int off = 1; off < warp_size; off <<= 1) {
                const int other = ggml_cuda_shfl_up(warp_incl, off, warp_size);
                if (lane >= off) {
                    warp_incl += other;
                }
            }
            const int lane_excl = warp_incl - cnt;
            if (lane == warp_size - 1) {
                warp_offsets[warp] = warp_incl;
            }
            __syncthreads();

            if (tid == 0) {
                int offset = 0;
#pragma unroll
                for (int iw = 0; iw < 256/warp_size; ++iw) {
                    const int c = warp_offsets[iw];
                    warp_offsets[iw] = offset;
                    offset += c;
                }
                chunk_count = offset;
            }
            __syncthreads();

            if (chunk_count > 0) {
                int dst = row_count + warp_offsets[warp] + lane_excl;
                while (sel_bits) {
                    const int b = __ffs(sel_bits) - 1;
                    sel_bits &= sel_bits - 1;
                    if (dst < n_kv_max) {
                        indices[dst] = col0 + b;
                    }
                    ++dst;
                }
                if (i0 + 256*8 < c_end) {
                    __syncthreads();
                    if (tid == 0) {
                        row_count += chunk_count;
                    }
                    __syncthreads();
                }
            }
        }
    } else {
        const ggml_cuda_thread_mask_t lane_mask = lane == 0 ? 0 : ((ggml_cuda_thread_mask_t)1 << lane) - 1;

        for (int i0 = c_beg; i0 < c_end; i0 += blockDim.x*values_per_lane) {
            if (row_count >= n_kv_max) {
                break;
            }
            ggml_cuda_thread_mask_t selected_warp[values_per_lane];
            int warp_count = 0;
#pragma unroll
            for (int item = 0; item < values_per_lane; ++item) {
                const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
                bool selected = false;
                if (i < c_end) {
#pragma unroll
                    for (int q = 0; q < ncols1; ++q) {
                        if (!oob || q < nq) {
                            selected |= fattn_half_bits_is_finite(mask[q*s31 + i]);
                        }
                    }
                }
                selected_warp[item] = ggml_cuda_ballot((int) selected);
                warp_count += ggml_cuda_popc(selected_warp[item]);
            }

            if (lane == 0) {
                warp_offsets[warp] = warp_count;
            }
            __syncthreads();

            if (tid == 0) {
                int offset = 0;
#pragma unroll
                for (int iw = 0; iw < 256/warp_size; ++iw) {
                    const int count_w = warp_offsets[iw];
                    warp_offsets[iw] = offset;
                    offset += count_w;
                }
                chunk_count = offset;
            }
            __syncthreads();

            if (chunk_count > 0) {
                int warp_item_offset = 0;
#pragma unroll
                for (int item = 0; item < values_per_lane; ++item) {
                    const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
                    const int dst = row_count + warp_offsets[warp] + warp_item_offset + ggml_cuda_popc(selected_warp[item] & lane_mask);
                    if ((selected_warp[item] & ((ggml_cuda_thread_mask_t)1 << lane)) && dst < n_kv_max) {
                        indices[dst] = i;
                    }
                    warp_item_offset += ggml_cuda_popc(selected_warp[item]);
                }
                __syncthreads();

                if (tid == 0) {
                    row_count += chunk_count;
                }
                __syncthreads();
            }
        }
    }

    __syncthreads();
    ggml_cuda_pdl_lc();
}
#endif // !defined(GGML_USE_MUSA)

// NVIDIA only: HIP and MUSA keep the single-block compaction, the chunked one was not run there
bool ggml_cuda_fattn_compact_chunks_enabled() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false;
#else
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_FA_COMPACT_CHUNKS");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream,
        int32_t * chunk_counts) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream, chunk_counts);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    if (ggml_cuda_qsa_topk_sparse_compact(mask, indices, counts, n_queries, ncols1, n_kv_max, stream)) {
        return;
    }
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);

    const int ne30 = int(mask->ne[0]);
    if (chunk_counts != nullptr && ne30 >= FATTN_COMPACT_MASK_MIN_NE && ggml_cuda_fattn_compact_chunks_enabled()) {
        const int n_groups   = (n_queries + ncols1 - 1)/ncols1;
        const int chunk_size = (((ne30 + FATTN_COMPACT_MASK_MAX_CHUNKS - 1) / FATTN_COMPACT_MASK_MAX_CHUNKS) + 255) & ~255;
        const int n_chunks   = (ne30 + chunk_size - 1) / chunk_size;
        const ggml_cuda_kernel_launch_params launch_params(dim3(n_chunks, n_groups, mask->ne[3]), dim3(256, 1, 1), 0, stream);

        const bool vec = s31 % 8 == 0 && s33 % 8 == 0 && (uintptr_t) mask->data % sizeof(int4) == 0;
        const auto count_kernel = ncols1 == 1        ? (vec ? flash_attn_mask_count_chunks<1, false, true> : flash_attn_mask_count_chunks<1, false, false>) :
                                  n_queries % 8 != 0 ? (vec ? flash_attn_mask_count_chunks<8, true,  true> : flash_attn_mask_count_chunks<8, true,  false>) :
                                                       (vec ? flash_attn_mask_count_chunks<8, false, true> : flash_attn_mask_count_chunks<8, false, false>);
        ggml_cuda_kernel_launch(count_kernel, launch_params,
            (const half *) mask->data, chunk_counts, ne30, n_queries, chunk_size, s31, s33);

        const auto compact_kernel = ncols1 == 1        ? (vec ? flash_attn_mask_compact_chunks<1, false, true> : flash_attn_mask_compact_chunks<1, false, false>) :
                                    n_queries % 8 != 0 ? (vec ? flash_attn_mask_compact_chunks<8, true,  true> : flash_attn_mask_compact_chunks<8, true,  false>) :
                                                         (vec ? flash_attn_mask_compact_chunks<8, false, true> : flash_attn_mask_compact_chunks<8, false, false>);
        ggml_cuda_kernel_launch(compact_kernel, launch_params,
            (const half *) mask->data, indices, counts, chunk_counts, ne30, n_queries, n_kv_max, chunk_size, s31, s33);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);

    if (mask->ne[0] % 8 == 0 && s31 % 8 == 0 && s33 % 8 == 0 && (uintptr_t) mask->data % 16 == 0) {
        launch_mask_to_sparse_indices<true>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else {
        launch_mask_to_sparse_indices<false>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    }
#endif // !defined(GGML_USE_MUSA)
}

#ifdef GGML_USE_HIP
bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv = K->ne[1];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // the sparse tile variants are compiled without logit softcap, see ggml_cuda_flash_attn_ext_tile_may_use_sparse
    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || dst->src[5] || n_kv_max <= 0 || max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    // CDNA and RDNA: the cost of the sparse kernel grows with the number of gathered rows nq*n_kv_max,
    // the break even depends on the fraction of selected positions n_kv_max/n_kv. Tuned on gfx908, gfx1100 and gfx1201.
    const int64_t n_gather = Q->ne[1]*int64_t(n_kv_max);
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (4*int64_t(n_kv_max) > n_kv) {
            return 2*n_gather <= n_kv;
        }
        return n_gather <= (8*int64_t(n_kv_max) > n_kv ? 4 : 8)*n_kv;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3(cc)) {
        if (2*int64_t(n_kv_max) > n_kv) {
            return false;
        }
        return 4*int64_t(n_kv_max) > n_kv ? n_gather <= 4*n_kv : true;
    }
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        if (2*int64_t(n_kv_max) > n_kv) {
            return false;
        }
        if (4*int64_t(n_kv_max) > n_kv) {
            return n_gather <= n_kv;
        }
        return 8*int64_t(n_kv_max) > n_kv ? n_gather <= 2*n_kv : true;
    }

    if (GGML_CUDA_CC_IS_GCN(cc)) {
        // Sparse compaction is not beneficial when the selected positions exceed 25% of the KV cache.
        if (n_kv_max > n_kv/4) {
            return false;
        }

        const int gqa_ratio = Q->ne[2] / K->ne[2];

        if (DKQ == 72 && DV == 72) {
            return n_kv >= 8192;
        }
        if (DKQ == 80 && DV == 80) {
            return n_kv >= 16384;
        }
        if (DKQ == 96 && DV == 96) {
            return n_kv >= 16384;
        }
        if (DKQ == 112 && DV == 112) {
            return n_kv >= 16384;
        }
        if (DKQ == 128 && DV == 128) {
            return n_kv >= 8192;
        }
        if (DKQ == 192 && DV == 128) {
            return n_kv >= 16384;
        }
        if (DKQ == 256 && DV == 256) {
            if (gqa_ratio == 2) {
                return (n_kv_max <= DKQ && n_kv >= 16384) ||
                       (n_kv >= 32768 && (Q->ne[1] == 1 || n_kv_max <= 2*DKQ));
            }
            return n_kv >= 4096 && (Q->ne[1] == 1 || n_kv_max < n_kv/8);
        }
        if (DKQ == 320 && DV == 256) {
            return n_kv >= 65536 && gqa_ratio >= 64;
        }
        if (DKQ == 512 && DV == 512) {
            return n_kv >= 16384 && gqa_ratio >= 16;
        }
        if (DKQ == 576 && DV == 512) {
            return n_kv >= 32768 && gqa_ratio >= 32;
        }
    }

    return false;
}
#endif // GGML_USE_HIP

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    // NVIDIA: the dense pass must read twice the gathered rows before the per-query gather wins for one query.
    // For a speculative verify batch (2-4 queries, D 256) the gather wins from the 4096-cell floor on: the dense
    // small-batch tile reads the whole cache, the gather only the picks. Qwen4-35B-A3B (GQA 8, 2051 picks) with
    // 3 MTP drafts decodes 2-9% faster on an RTX 5090 and 1-3% faster on an RTX 3090 at 6K-16K cells.
    // GGML_CUDA_FA_SPARSE_BATCH=0 keeps the 2x rule for these batches.
    static const bool sparse_batch = [] {
        const char * env = getenv("GGML_CUDA_FA_SPARSE_BATCH");
        return env == nullptr || atoi(env) != 0;
    }();
    // measured with an f16 cache only: a quantized K/V keeps the 2x rule
    const bool    kv_f16       = (K->type == GGML_TYPE_F16 || K->type == GGML_TYPE_BF16) &&
                                 (V->type == GGML_TYPE_F16 || V->type == GGML_TYPE_BF16);
    const bool    verify_batch = sparse_batch && kv_f16 && ncols1 == 1 && Q->ne[0] == 256 && Q->ne[1] >= 2 && Q->ne[1] <= 4;
    const int64_t n_dense_min  = verify_batch ? 0 : 2*n_gather;

    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)) && dst->src[5] == nullptr &&
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? n_dense_min : 2LL*n_kv_max);
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        // Turing builds never take the wide tile below, so a q8_0 / q4_0 cache keeps the per-query gather there
        const bool wide_dense_only = GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING &&
            ggml_cuda_fattn_sparse_qkv_enabled() && ggml_cuda_fattn_sparse_qkv_types(dst);
        if (!(has_wide_sparse && Q->ne[1] > 32/ncols2 && !wide_dense_only) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2, type_K, type_V>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
}

static constexpr int ggml_cuda_flash_attn_ext_mma_f16_ncols2_max(const int dkq) {
    switch (dkq) {
        case  40: return  1;
        case  72: return  1;
        case  96: return  2;
        case 112: return  1;
        case 192: return 16;
        case 320: return 32;
        case 576: return 16;
        default:  return  8;
    }
}

static int ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head, an indexed bias is read per Q head (grouping it is slower on RDNA3)
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0 &&
        !(ggml_flash_attn_ext_bias_is_indexed(dst) && GGML_CUDA_CC_IS_RDNA3(cc));
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }
    // on Ampere and newer the bias bins of grouped Q heads are staged in shared memory with 16 byte copies
    if (ggml_flash_attn_ext_bias_is_indexed(dst) && cp_async_available(cc) && ((uintptr_t) dst->src[7]->data) % 16 != 0) {
        use_gqa_opt = false;
    }

    if (!use_gqa_opt) {
        return 1;
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    const int ncols2_max = ggml_cuda_flash_attn_ext_mma_f16_ncols2_max(int(Q->ne[0]));

    // On Volta and RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask:
    int ncols2 = 1;
    if (cc == GGML_CUDA_CC_VOLTA || (amd_wmma_available(cc) && gqa_ratio % 2 == 0)) {
        while (gqa_ratio % (2*ncols2) == 0 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
    } else {
        while (gqa_ratio > ncols2 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
    }
    if (Q->ne[0] == 80 && ncols2 == 2) { // Gap in the compiled ncols2 values.
        return 1;
    }
    return ncols2;
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    switch (ncols2) {
        case 8:
            if constexpr (DKQ == 64 || DKQ == 80 || DKQ == 128 || DKQ == 256 || DKQ == 512) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        case 4:
            if constexpr (DKQ == 64 || DKQ == 80 || DKQ == 128 || DKQ == 256 || DKQ == 512) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        case 2:
            if constexpr (DKQ == 64 || DKQ == 96 || DKQ == 128 || DKQ == 256 || DKQ == 512) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        case 1:
            if constexpr (DKQ <= 256) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40, type_K, type_V>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64, type_K, type_V>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72, type_K, type_V>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80, type_K, type_V>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96, type_K, type_V>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112, type_K, type_V>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, type_K, type_V>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16, type_K, type_V>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8, type_K, type_V>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, type_K, type_V>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32, type_K, type_V>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512, type_K, type_V>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4, type_K, type_V>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "kv-resident.cuh"

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

static bool ggml_cuda_kv_resident_gather_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_KV_RESIDENT_GATHER");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    return enabled;
}

// K/V laid out like the KV cache: one stream, each cell one contiguous row of ne[0]*ne[2] elements (all heads)
static bool ggml_cuda_kv_resident_is_cell_rows(const ggml_tensor * t) {
    return t->ne[3] == 1 && ggml_is_contiguously_allocated(t) &&
        t->nb[2]*ggml_blck_size(t->type) == t->ne[0]*ggml_type_size(t->type) && t->nb[1] == t->ne[2]*t->nb[2];
}

static bool ggml_cuda_tensor_is_kv_resident(const ggml_tensor * t) {
    const ggml_backend_buffer_t buf = t->buffer ? t->buffer : (t->view_src ? t->view_src->buffer : nullptr);
    if (buf == nullptr) {
        return false;
    }
    const ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    return buft != nullptr && ggml_backend_buft_is_cuda_kv_resident(buft);
}

// Pass 1: deduplicate positive cell ids in kv_rows into dense slots [1 .. n_unique], reserving slot 0 for cell 0
// so negative (-1) padding clamped via max(row, 0) reads real cell 0 identically to the ungathered path.
static __global__ void fattn_kv_resident_dedup_mark(
        const int32_t * __restrict__ kv_rows,
        int32_t       * __restrict__ cell_slot,
        int32_t       * __restrict__ unique_cells,
        int32_t       * __restrict__ n_unique,
        const int64_t n_entries,
        const int32_t n_kv) {
    const int64_t k = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_entries) {
        return;
    }
    if (k == 0) {
        cell_slot[0]    = 1;
        unique_cells[0] = 0;
    }
    const int32_t c = kv_rows[k];
    if (c > 0 && c < n_kv) {
        if (atomicCAS(&cell_slot[c], 0, -1) == 0) {
            const int32_t slot = 1 + atomicAdd(n_unique, 1);
            cell_slot[c]       = slot + 1;
            unique_cells[slot] = c;
        }
    }
}

// Pass 2: rewrite kv_rows from full-cache cell ids to compact VRAM staging slot ids (preserving negative padding).
static __global__ void fattn_kv_resident_remap_rows(
        const int32_t * __restrict__ kv_rows_in,
        const int32_t * __restrict__ cell_slot,
        int32_t       * __restrict__ kv_rows_out,
        const int64_t n_entries,
        const int32_t n_kv) {
    const int64_t k = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_entries) {
        return;
    }
    const int32_t c = kv_rows_in[k];
    if (c < 0) {
        kv_rows_out[k] = c;
    } else if (c == 0 || c >= n_kv) {
        kv_rows_out[k] = 0;
    } else {
        kv_rows_out[k] = cell_slot[c] - 1;
    }
}

static __device__ __forceinline__ void fattn_kv_resident_copy_row_warp(
        char * __restrict__ dst, const char * __restrict__ src, const size_t row_bytes, const int lane) {
    if (((row_bytes | (uintptr_t) src | (uintptr_t) dst) & 15) == 0) {
        const int4 * s4 = (const int4 *) src;
        int4       * d4 = (int4 *) dst;
        const size_t n4 = row_bytes >> 4;
        for (size_t i = (size_t) lane; i < n4; i += WARP_SIZE) {
            d4[i] = s4[i];
        }
    } else {
        for (size_t i = (size_t) lane; i < row_bytes; i += WARP_SIZE) {
            dst[i] = src[i];
        }
    }
}

// Pass 3: one warp per unique cell copies K[c] (and V[c] if distinct) once from the VMM buffer into VRAM staging.
static __global__ void fattn_kv_resident_gather_rows(
        const int32_t * __restrict__ unique_cells,
        const int32_t * __restrict__ n_unique,
        const char    * __restrict__ K_src,
        char          * __restrict__ K_dst,
        const size_t                 K_row_bytes,
        const char    * __restrict__ V_src,
        char          * __restrict__ V_dst,
        const size_t                 V_row_bytes,
        const int32_t                n_stage_cap) {
    const int32_t total_unique = 1 + *n_unique;
    const int32_t slot = (int32_t) (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE);
    if (slot >= total_unique || slot >= n_stage_cap) {
        return;
    }
    const int lane = threadIdx.x & (WARP_SIZE - 1);
    const int32_t c = unique_cells[slot];
    fattn_kv_resident_copy_row_warp(K_dst + (size_t) slot * K_row_bytes, K_src + (size_t) c * K_row_bytes, K_row_bytes, lane);
    if (V_dst != nullptr) {
        fattn_kv_resident_copy_row_warp(V_dst + (size_t) slot * V_row_bytes, V_src + (size_t) c * V_row_bytes, V_row_bytes, lane);
    }
}

// Called first by the vec and mma launchers. The staged K/V carry no buffer, so the launcher called below does not
// gather again.
static bool ggml_cuda_fattn_kv_resident_gather_dispatch(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool use_vec) {
    if (!ggml_cuda_kv_resident_gather_enabled()) {
        return false;
    }
    if (dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * kv_rows = dst->src[5];
    if (!K || !V || !kv_rows || kv_rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(kv_rows)) {
        return false;
    }
    if (!ggml_cuda_tensor_is_kv_resident(K) && !ggml_cuda_tensor_is_kv_resident(V)) {
        return false;
    }
    if (!ggml_cuda_kv_resident_is_cell_rows(K) || !ggml_cuda_kv_resident_is_cell_rows(V) ||
            K->ne[1] != V->ne[1] || K->ne[1] <= 0 || K->ne[1] > INT32_MAX) {
        return false;
    }

    const int64_t n_entries = ggml_nelements(kv_rows);
    const int64_t n_kv      = K->ne[1];
    if (n_entries <= 0) {
        return false;
    }
    const int64_t n_stage_cap = std::min<int64_t>(n_kv, n_entries + 1);
    if (n_stage_cap > 65536) {
        return false;
    }

    const bool   V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
    const size_t K_row_bytes = K->nb[1];
    const size_t V_row_bytes = V->nb[1];
    const size_t stage_bytes = (size_t) n_stage_cap * (K_row_bytes + (V_is_K_view ? 0 : V_row_bytes));
    if (stage_bytes > (64ULL << 20)) {
        return false;
    }

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("CUDA: kv-resident QSA GPU gather active (GGML_CUDA_KV_RESIDENT_GATHER=1, n_kv=%lld, n_stage_cap=%lld, stage_mib=%.2f)\n",
            (long long) n_kv, (long long) n_stage_cap, (double) stage_bytes / (1024.0 * 1024.0));
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    ggml_cuda_pool_alloc<char>    K_stage(pool, (size_t) n_stage_cap * K_row_bytes);
    ggml_cuda_pool_alloc<char>    V_stage(pool);
    if (!V_is_K_view) {
        V_stage.alloc((size_t) n_stage_cap * V_row_bytes);
    }
    ggml_cuda_pool_alloc<int32_t> kv_rows_stage(pool, (size_t) n_entries);

    {
        // Dedup scratch freed in LIFO order before FA kernel allocates its own pool scratch.
        ggml_cuda_pool_alloc<int32_t> cell_slot_and_cnt(pool, (size_t) n_kv + 1);
        ggml_cuda_pool_alloc<int32_t> unique_cells(pool, (size_t) n_stage_cap);

        CUDA_CHECK(cudaMemsetAsync(cell_slot_and_cnt.ptr, 0, ((size_t) n_kv + 1) * sizeof(int32_t), stream));

        constexpr int threads = 256;
        const int blocks_entries = (int) ((n_entries + threads - 1) / threads);
        fattn_kv_resident_dedup_mark<<<blocks_entries, threads, 0, stream>>>(
            (const int32_t *) kv_rows->data, cell_slot_and_cnt.ptr, unique_cells.ptr,
            cell_slot_and_cnt.ptr + n_kv, n_entries, (int32_t) n_kv);
        CUDA_CHECK(cudaGetLastError());

        fattn_kv_resident_remap_rows<<<blocks_entries, threads, 0, stream>>>(
            (const int32_t *) kv_rows->data, cell_slot_and_cnt.ptr, kv_rows_stage.ptr, n_entries, (int32_t) n_kv);
        CUDA_CHECK(cudaGetLastError());

        constexpr int warps_per_block = threads / WARP_SIZE;
        const int blocks_gather = (int) ((n_stage_cap + warps_per_block - 1) / warps_per_block);
        fattn_kv_resident_gather_rows<<<blocks_gather, threads, 0, stream>>>(
            unique_cells.ptr, cell_slot_and_cnt.ptr + n_kv,
            (const char *) K->data, K_stage.ptr, K_row_bytes,
            V_is_K_view ? nullptr : (const char *) V->data, V_is_K_view ? nullptr : V_stage.ptr, V_row_bytes,
            (int32_t) n_stage_cap);
        CUDA_CHECK(cudaGetLastError());
    }

    ggml_tensor K_tmp       = *K;
    ggml_tensor V_tmp       = *V;
    ggml_tensor kv_rows_tmp = *kv_rows;
    ggml_tensor dst_tmp     = *dst;

    K_tmp.buffer    = nullptr;
    K_tmp.data      = K_stage.ptr;
    K_tmp.ne[1]     = n_stage_cap;
    K_tmp.nb[3]     = (size_t) n_stage_cap * K_tmp.nb[1];
    K_tmp.view_src  = nullptr;
    K_tmp.view_offs = 0;

    V_tmp.buffer    = nullptr;
    V_tmp.data      = V_is_K_view ? K_stage.ptr : V_stage.ptr;
    V_tmp.ne[1]     = n_stage_cap;
    V_tmp.nb[3]     = (size_t) n_stage_cap * V_tmp.nb[1];
    V_tmp.view_src  = V_is_K_view ? &K_tmp : nullptr;
    V_tmp.view_offs = 0;

    kv_rows_tmp.data      = kv_rows_stage.ptr;
    kv_rows_tmp.view_src  = nullptr;
    kv_rows_tmp.view_offs = 0;

    dst_tmp.src[1] = &K_tmp;
    dst_tmp.src[2] = &V_tmp;
    dst_tmp.src[5] = &kv_rows_tmp;

    if (use_vec) {
        ggml_cuda_flash_attn_ext_vec(ctx, &dst_tmp);
    } else {
        ggml_cuda_flash_attn_ext_mma_f16(ctx, &dst_tmp);
    }
    return true;
}
#endif

#if defined(FLASH_ATTN_AVAILABLE) && GGML_CUDA_FA_Q8_0_Q8_0 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Only reached after the normal MMA selection. Keep its allocation so fit,
// graph reuse and other kernels see the original amount of workspace.
static bool fattn_gemma_q8_decode(int device, const ggml_tensor * dst) {
    const auto * q = dst->src[0];
    if (q->ne[0] != 512 || q->ne[1] < 1 || q->ne[1] > 3 || q->ne[2] != 16 || q->ne[3] != 1) {
        return false;
    }
    static const bool enabled = [] {
        const char * s = getenv("GGML_CUDA_FA_Q8_INLINE");
        return s && strcmp(s, "1") == 0;
    }();
    if (!enabled || dst->op != GGML_OP_FLASH_ATTN_EXT || q->type != GGML_TYPE_F32) {
        return false;
    }
    const auto & info = ggml_cuda_info();
    if (info.device_count != 1 || info.physical_device_count != 1 || device != 0 ||
            !turing_mma_available(info.devices[device].cc)) {
        return false;
    }
    const int64_t nk = dst->src[1]->ne[1];
    const auto * m = dst->src[3];
    if (nk < 4096 || nk > 262144 || nk % FATTN_KQ_STRIDE || !m || m->type != GGML_TYPE_F16 ||
            m->ne[0] != nk || m->ne[1] < q->ne[1] || m->ne[2] != 1 || m->ne[3] != 1 ||
            ggml_get_op_params_i32(dst, 1) || ggml_get_op_params_i32(dst, 2) || ggml_get_op_params_i32(dst, 4)) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i]) {
            return false;
        }
    }
    for (const auto * t : {dst->src[1], dst->src[2]}) {
        if (t->type != GGML_TYPE_Q8_0 || t->ne[0] != 512 || t->ne[1] != nk || t->ne[2] != 2 || t->ne[3] != 1 ||
                t->nb[0] != sizeof(block_q8_0) || t->nb[1] != 1088 || t->nb[2] != 544 ||
                t->nb[3] % sizeof(block_q8_0) || (uintptr_t) t->data % 4) {
            return false;
        }
    }
    return true;
}
#endif

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (ggml_cuda_fattn_kv_resident_gather_dispatch(ctx, dst, false)) {
        return;
    }
#endif
#if defined(FLASH_ATTN_AVAILABLE) && GGML_CUDA_FA_Q8_0_Q8_0 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (fattn_gemma_q8_decode(ctx.device, dst)) {
        const int64_t n = dst->src[0]->ne[1];
        if (n == 1) {
            ggml_cuda_flash_attn_ext_mma_f16_case<512, 512, 1, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst);
        } else if (n == 2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<512, 512, 2, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst);
        } else {
            ggml_cuda_flash_attn_ext_mma_f16_case<512, 512, 4, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst);
        }
        return;
    }
#endif
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)

    return nullptr;
}

// nullptr if the vec kernel cannot read the K/V of dst in place, then it runs on an f16 copy
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const ggml_tensor * dst) {
    const ggml_type type_K = dst->src[1]->type;
    const ggml_type type_V = dst->src[2]->type;
    if (dst->src[8]) {
        return nullptr; // two types are read in place by fattn-vec-hot.cu only
    }
    return ggml_cuda_get_fattn_vec_case(dst->src[0]->ne[0], type_K, type_V);
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (ggml_cuda_fattn_kv_resident_gather_dispatch(ctx, dst, true)) {
        return;
    }
#endif
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if (ggml_cuda_fattn_vec_hot_supported(dst)) {
        ggml_cuda_fattn_vec_hot(ctx, dst);
        return;
    }

    if (ggml_cuda_fattn_vec_q_supported(ctx.device, dst)) {
        ggml_cuda_fattn_vec_q(ctx, dst);
        return;
    }

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(dst);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned && !dst->src[8]) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Reuse one K/V conversion for each GQA group in turn. Keep room for the ordinary
// path through 32K even when sizing a longer graph. Fit has no device addresses.
static size_t fattn_serial_kv_size(int device, const ggml_tensor * dst) {
    static const bool enabled = [] {
        const char * s = getenv("GGML_CUDA_FA_SERIAL_KV");
        return s && strcmp(s, "1") == 0;
    }();
    if (!enabled || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return 0;
    }
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    constexpr int64_t limit = 32768;
    if (q->type != GGML_TYPE_F32 || q->ne[0] != 512 || q->ne[1] < 1 || q->ne[1] > 2048 ||
            q->ne[2] != 16 || q->ne[3] != 1 || q->nb[0] != 4 || q->nb[1] != 32768 || q->nb[2] != 2048 ||
            k->ne[1] <= limit || k->ne[1] > 262144 || k->ne[1] % 256 ||
            !mask || mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask) || mask->ne[0] != k->ne[1] ||
            mask->ne[1] < q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[0] != 512 ||
            dst->ne[1] != 16 || dst->ne[2] != q->ne[1] || dst->ne[3] != 1 ||
            ggml_get_op_params_i32(dst, 1) || ggml_get_op_params_i32(dst, 2) || ggml_get_op_params_i32(dst, 4)) {
        return 0;
    }
    // If V aliases K the ordinary conversion already needs only one array.
    if (v == k || (v->view_src && (v->view_src == k || (v->view_src == k->view_src && v->view_offs == k->view_offs)))) {
        return 0;
    }
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i]) {
            return 0;
        }
    }
    for (const auto * t : {k, v}) {
        if (t->type != GGML_TYPE_Q8_0 || t->ne[0] != 512 || t->ne[1] != k->ne[1] || t->ne[2] != 2 ||
                t->ne[3] != 1 || t->nb[0] != sizeof(block_q8_0) || t->nb[1] != 1088 || t->nb[2] != 544) {
            return 0;
        }
    }
    const auto & info = ggml_cuda_info();
    if (device != 0 || info.device_count != 1 || info.physical_device_count != 1 ||
            !ampere_mma_available(info.devices[device].cc)) {
        return 0;
    }
    // Output, packed output of eight heads, then two [512, n_kv] half arrays.
    // All offsets are multiples of 128. Split-D can still run first for 1-3 rows.
    static_assert(3*16*256*(512*sizeof(float) + sizeof(float2)) <= 4096*limit, "split-D scratch");
    const size_t out = ggml_nbytes(dst);
    return out + std::max(size_t(4096)*limit, out/2 + size_t(2048)*k->ne[1]);
}

static __global__ void fattn_store_kv_group(const float * src, float * dst, int group) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    dst[(i/4096*2 + group)*4096 + i%4096] = src[i];
}

static void fattn_serial_kv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // Keep the original token pitch. The non-contiguous Q8 converter reads
    // every other head and writes a dense half array for the existing MMA op.
    for (int group = 0; group < 2; ++group) {
        ggml_tensor q = *dst->src[0], k = *dst->src[1], v = *dst->src[2], part = *dst;
        for (auto * t : {&q, &k, &v}) {
            t->ne[2] /= 2;
            t->data = (char *) t->data + group*t->ne[2]*t->nb[2];
        }
        part.src[0] = &q;
        part.src[1] = &k;
        part.src[2] = &v;
        part.ne[1] /= 2;
        part.nb[2] /= 2;
        part.nb[3] /= 2;
        part.data = (char *) dst->data + ggml_nbytes(dst);
        ggml_cuda_flash_attn_ext_mma_f16(ctx, &part);
        // A group is 4096 floats per query, exactly 16 blocks of 256.
        fattn_store_kv_group<<<16*q.ne[1], 256, 0, ctx.stream()>>>((const float *) part.data, (float *) dst->data, group);
        CUDA_CHECK(cudaGetLastError());
    }
}
#endif

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// GGML_HIP_FA_WMMA_512: HIP head-512 prompt tiles on the WMMA kernel (fattn-wmma512.cuh).
// Off by default (tile kernel). "1": on for RDNA3 and RDNA4.
// The variable is read once per process.
static bool ggml_cuda_fattn_wmma512_enabled() {
    static const int mode = [] {
        const char * env = getenv("GGML_HIP_FA_WMMA_512");
        if (env == nullptr) {
            return 0;
        }
        const bool on = strcmp(env, "1") == 0;
        if (on) {
            GGML_LOG_INFO("%s: GGML_HIP_FA_WMMA_512=1: head-512 prompt attention (n_q > 8, 8+ query heads per K/V head) uses WMMA on RDNA3/RDNA4\n", __func__);
        }
        return on ? 1 : 0;
    }();
    return mode == 1;
}

// Runtime engagement count (launches, not reserve or support queries), logged at 1, 2, 4, 8, ...
static void ggml_cuda_fattn_wmma512_note_launch(const ggml_tensor * dst) {
    static std::atomic<int64_t> n_launch{0};
    const int64_t n = ++n_launch;
    if ((n & (n - 1)) == 0) {
        const ggml_tensor * Q = dst->src[0];
        const ggml_tensor * K = dst->src[1];
        GGML_LOG_INFO("%s: GGML_HIP_FA_WMMA_512 launch %" PRId64 " (n_q=%" PRId64 ", heads=%" PRId64 ", kv_heads=%" PRId64 ", n_kv=%" PRId64 ")\n",
            __func__, n, Q->ne[1], Q->ne[2], K->ne[2], K->ne[1]);
    }
}

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

bool ggml_cuda_flash_attn_ext_banded_use_mma(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    // with GGML_CUDA_FA=OFF there is no MMA kernel to delegate to, use the standalone banded kernel
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return false;
#endif // FLASH_ATTN_AVAILABLE

    if (dst->op != GGML_OP_FLASH_ATTN_EXT_BANDED) {
        return false;
    }

    const ggml_tensor * Q   = dst->src[0];
    const ggml_tensor * K   = dst->src[1];
    const ggml_tensor * V   = dst->src[2];
    const ggml_tensor * rel = dst->src[6];

    if (!Q || !K || !V || !rel) {
        return false;
    }

    if (ggml_cuda_banded_mma_disabled()) {
        return false;
    }

    // the MMA kernel passes rel in the sinks slot, and indexes it by cell distance only
    if (dst->src[4] || dst->src[7]) {
        return false;
    }

    // flash attention masks with the mask tensor only
    if (ggml_flash_attn_ext_banded_is_causal(dst)) {
        return false;
    }

    // flash attention reads a contiguous mask
    if (dst->src[3] && !ggml_is_contiguous(dst->src[3])) {
        return false;
    }

    // the MMA ABI indexes rel linearly and by Q's batch
    if (rel->type != GGML_TYPE_F32 || !ggml_is_contiguous(rel) ||
        rel->ne[3] != Q->ne[3] || rel->ne[0] > (1 << 20)) {
        return false;
    }

    if (K->type == GGML_TYPE_F32 || V->type == GGML_TYPE_F32) {
        return false;
    }

    // F16 K/V are read in place with 16-byte loads, the banded kernels read other rows
    for (const ggml_tensor * t : {K, V}) {
        if (t->type == GGML_TYPE_F16 &&
                ((uintptr_t) t->data % 16 != 0 || t->nb[1] % 16 != 0 || t->nb[2] % 16 != 0 || t->nb[3] % 16 != 0)) {
            return false;
        }
    }

    if ((Q->ne[0] != 64 && Q->ne[0] != 128) || V->ne[0] != Q->ne[0]) {
        return false;
    }

    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    if (ggml_flash_attn_ext_has_bias(dst) && !ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    if (dst->op == GGML_OP_FLASH_ATTN_EXT && dst->src[8] && !ggml_cuda_fattn_hot_supported(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

#ifdef GGML_USE_HIP
    const bool bit_mask = !kv_rows && ggml_flash_attn_ext_mask_is_bits(mask, K);
    const bool pos_mask = mask && mask->type == GGML_TYPE_I32 && !bit_mask;
#else
    const bool pos_mask = mask && mask->type == GGML_TYPE_I32;
#endif // GGML_USE_HIP
    if (pos_mask && kv_rows) {
        // over kv_rows: one block of row keys then query keys per slice
        if (mask->ne[3] != Q->ne[3] || mask->ne[0] < n_kv + Q->ne[1] || ggml_flash_attn_ext_has_bias(dst) ||
                ggml_get_op_params_i32(dst, 4) != 0 || max_bias != 0.0f || !ggml_is_contiguous(mask) || mask->ne[1] != 1 ||
                mask->ne[2] != 1 || K->ne[1] > INT32_MAX) {
            return BEST_FATTN_KERNEL_NONE;
        }
    } else if (pos_mask) {
        if (kv_rows || ggml_flash_attn_ext_has_bias(dst) || ggml_get_op_params_i32(dst, 4) != 0 ||
                max_bias != 0.0f || Q->ne[3] != 1 || !ggml_is_contiguous(mask) ||
                mask->ne[1] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1 ||
                mask->ne[0] < K->ne[1] + Q->ne[1] || K->ne[1] > INT32_MAX) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type) || (t == mask && pos_mask)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    if (ggml_cuda_flash_attn_ext_banded_use_mma(device, dst)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    // The kernels with a logit softcap are compiled for these head sizes only. The others have no device code and stop the GPU.
    {
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256 && Q->ne[0] != 512) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // Before Turing and on AMD no kernel reads a prompt through kv_rows, except with an indexed bias. A list that works for single
    // tokens only must be refused as well, for every kernel below (hot pool, vec_q): llama_context asks with one token and would then
    // run every prompt on the CPU.
    if (kv_rows && !ggml_flash_attn_ext_bias_is_indexed(dst) && !(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc))) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // no kernel reads the window through a bit mask
    if (dst->src[8] && ggml_flash_attn_ext_mask_is_bits(mask, K)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    if (dst->src[8] && ggml_cuda_fattn_vec_hot_supported(dst)) {
        return BEST_FATTN_KERNEL_VEC;
    }

    // a few visible cells per query out of many: the sparse kernels gather them
    if (ggml_cuda_fattn_vec_q_supported(device, dst) && !(gqa_opt_applies && gqa_ratio > 4 &&
            ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
            ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8))) {
        return BEST_FATTN_KERNEL_VEC;
    }

#ifdef GGML_USE_HIP
    // only the WMMA kernel with grouped Q heads and the RDNA4 prompt kernel read a bit mask. Over long caches the first is slower than
    // the row list kernel of the fp16 mask: there the bit mask needs the second.
    if (bit_mask) {
        const bool ok = amd_wmma_available(cc) && gqa_opt_applies && Q->ne[3] == 1 && K->ne[3] == 1 && Q->ne[0] <= 256 && Q->ne[0] != 40 &&
            Q->ne[0] != 72 && !ggml_flash_attn_ext_has_bias(dst) && ggml_is_contiguous(mask) && mask->ne[1] >= Q->ne[1] &&
            Q->ne[1]*ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst) > 16 &&
            (K->ne[1] <= 8192 || ggml_cuda_flash_attn_ext_rdna4_256_applies(device, dst));
        return ok ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }
#endif // GGML_USE_HIP

    const bool bias_indexed = ggml_flash_attn_ext_bias_is_indexed(dst);
    if (bias_indexed) {
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (Q->ne[0] != 128 && !(Q->ne[0] == 64 && logit_softcap == 0.0f)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (logit_softcap == 0.0f && Q->ne[1] == 1 && n_kv % FATTN_KQ_STRIDE == 0 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        // before Turing and on AMD the mma kernel does not read K/V through kv_rows
        if (kv_rows && !turing_mma_available(cc)) {
            return BEST_FATTN_KERNEL_TILE;
        }
        // tensor cores are only faster for sufficiently large matrices, from 64 columns, grouped Q heads count as columns
        if (volta_mma_available(cc) || turing_mma_available(cc)) {
            return Q->ne[1]*ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst) >= 64 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_TILE;
        }
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // the MMA kernel for DKQ=576 (MLA) reads V from the K data, a separate V needs the tile kernel,
    // which has only the ncols2 = 4 and 16 variants for DKQ=576 and does not read K/V through kv_rows
    if (K->ne[0] == 576 && !V_is_K_view) {
        return kv_rows || gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;
    }

    // without a bias only the MMA and vec kernels read K/V through kv_rows
    if (kv_rows) {
        if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
        // only for K/V pairs with a compiled vec kernel, the f16 fallback of the vec kernel also converts the whole cache
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (pos_mask) {
            // the position mask over kv_rows has no kv_rows vec path
        } else if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    // On RDNA4 and RDNA3 the tile kernel is used for q4_0 and q8_0 K/V with GQA and few Q columns, its configs were tuned on RDNA4.
    if ((GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3(cc)) && ggml_cuda_flash_attn_ext_tile_shall_use_quant(cc, dst)) {
        return BEST_FATTN_KERNEL_TILE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    // the vec kernel cases with an indexed bias are selected above
    const bool can_use_vector_kernel = !pos_mask && !bias_indexed && Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        // B200-measured: vector kernel beats MMA up to 4 rows with a mask per head (no GQA packing); loses at 8.
        static const bool dc_tuning_disabled = getenv("GGML_CUDA_DISABLE_BLACKWELL_DC_DECODE_TUNING") != nullptr;
        if (!dc_tuning_disabled && GGML_CUDA_CC_HAS_SMALL_BATCH_TUNING(cc) && can_use_vector_kernel && !gqa_opt_applies &&
                Q->ne[1] <= 4 && !ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (can_use_vector_kernel) {
            const bool quantized = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);

            // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4, a quantized K/V needs a row converter
            const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                (!quantized || (ggml_cuda_fattn_get_to_fp16_rows(K->type) && ggml_cuda_fattn_get_to_fp16_rows(V->type))) &&
                ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
            if (!quantized) {
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else if (!sparse_decode) {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    // the tile kernel for DKQ=576 only has the ncols2 = 4 and 16 variants, the one for DKQ=512 only even ones
    const best_fattn_kernel tile_kernel = (Q->ne[0] == 576 && gqa_ratio % 4 != 0) || (Q->ne[0] == 512 && gqa_ratio % 2 != 0) ?
        BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * ncols2 <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * ncols2 <= 16) {
            return tile_kernel; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

#ifdef GGML_USE_HIP
    // the sparse tile kernel needs ncols2 > 1, it also handles quantized K/V by converting them to f16
    // the conversion of all of K/V is slower than the vector kernel at small batch sizes unless the GQA ratio is large,
    // K/V are contiguous (fast conversion) and, on RDNA, the context is long
    const bool quantized_kv = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);
    const bool fast_convert = ggml_is_contiguously_allocated(K) && ggml_is_contiguously_allocated(V) &&
        (!GGML_CUDA_CC_IS_RDNA(cc) || n_kv >= 8192);
    if (tile_kernel != BEST_FATTN_KERNEL_NONE &&
            gqa_opt_applies && gqa_ratio % 2 == 0 && (!quantized_kv || Q->ne[1] > 2 || (gqa_ratio >= 12 && fast_convert)) &&
            ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, Q->ne[0], V->ne[0])) {
        return BEST_FATTN_KERNEL_TILE;
    }
#endif // GGML_USE_HIP

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * ncols2 > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * ncols2 > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * ncols2 > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * ncols2 > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

#ifdef GGML_USE_HIP
    // Inkling 2 on RDNA4 writes with 3 and 4 tokens per step in the kernel that can leave out masked cells, the WMMA kernel reads them all
    if (bias_indexed && !kv_rows && Q->ne[0] == 128 && Q->ne[1] <= 4 && ggml_hip_fa_skip_masked()) {
        return BEST_FATTN_KERNEL_TILE;
    }
#endif // GGML_USE_HIP

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * ncols2 > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Head 512 prompt tiles on WMMA (fattn-wmma512.cuh): off by default, GGML_HIP_FA_WMMA_512=1 turns it on for RDNA3 and RDNA4.
    // Decode and MTP verify (n_q <= 8) keep the tile kernel, so their logits are unchanged.
    if (ggml_fa_wmma512_dispatch(ggml_cuda_fattn_wmma512_enabled(), GGML_CUDA_CC_IS_RDNA3(cc),
            GGML_CUDA_CC_IS_RDNA4(cc), Q->ne[0], V->ne[0], Q->ne[1], gqa_opt_applies, ncols2)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Mask-less attention with many queries (e.g. vision encoders) cannot use the GQA tiles above.
    // The WMMA kernel is still much faster than the tile kernel for this case:
    if (amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return tile_kernel;
}

// Only the split-D pin consumes the compressed cache at this shape. A build
// without that implementation must always reserve both F16 conversions.
#if defined(FLASH_ATTN_AVAILABLE) && GGML_CUDA_FA_Q8_0_Q8_0 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __has_include("fattn-split-d.cuh")
#include "fattn-split-d.cuh"
#define GGML_CUDA_SPLIT_D_RESERVE

// Keep room for the normal MMA path at every depth below the split-D cutoff.
// At longer depths a single query uses at most 16 * 256 partials and metadata.
static constexpr size_t split_d_reserve = 2ull*16384*2*512*sizeof(half);
static_assert(16ull*256*(512*sizeof(float) + sizeof(float2)) <= split_d_reserve, "split-D scratch");

static bool compact_split_d(int device, const ggml_tensor * dst) {
    static const bool enabled = [] {
        const char * s = getenv("GGML_CUDA_FA_Q8_COMPACT_RESERVE");
        const char * d = getenv("GGML_CUDA_FA_Q8_SPLIT_D");
        return s && strcmp(s, "1") == 0 && d && strcmp(d, "1") == 0;
    }();
    if (!enabled || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    // Strict subset of fattn_split_d::try_launch. Only fixed, zero-offset
    // cache views. During --fit the aligned CUDA storage has no address yet.
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    if (q->type != GGML_TYPE_F32 || q->ne[0] != 512 || q->ne[1] != 1 || q->ne[2] != 16 || q->ne[3] != 1 ||
            q->nb[0] != 4 || q->nb[1] != 32768 || q->nb[2] != 2048 ||
            k->ne[1] <= 16384 || k->ne[1] > 262144 || k->ne[1] % 256 ||
            !mask || mask->op != GGML_OP_NONE || mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask) ||
            mask->ne[0] != k->ne[1] || mask->ne[1] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || k->view_src == v->view_src) {
        return false;
    }
    const auto & info = ggml_cuda_info();
    if (info.device_count != 1 || info.physical_device_count != 1 || device != 0 ||
            !ampere_mma_available(info.devices[device].cc) || info.devices[device].nsm < 1) {
        return false;
    }
    if (ggml_get_op_params_i32(dst, 1) || ggml_get_op_params_i32(dst, 2) || ggml_get_op_params_i32(dst, 4)) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i]) {
            return false;
        }
    }
    for (const auto * t : {k, v}) {
        if (!t->view_src || t->view_offs ||
                t->type != GGML_TYPE_Q8_0 || t->ne[0] != 512 || t->ne[1] != k->ne[1] || t->ne[2] != 2 ||
                t->ne[3] != 1 || t->nb[0] != sizeof(block_q8_0) || t->nb[1] != 1088 || t->nb[2] != 544) {
            return false;
        }
    }
    return true;
}
#endif

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT || dst->op == GGML_OP_FLASH_ATTN_EXT_BANDED);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    // the banded kernels read or convert K/V themselves; only the delegated FA kernel uses the F16 extra
    if (dst->op == GGML_OP_FLASH_ATTN_EXT_BANDED && !ggml_cuda_flash_attn_ext_banded_use_mma(device, dst)) {
        return ggml_nbytes(dst);
    }

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

#ifdef GGML_CUDA_SPLIT_D_RESERVE
    if (kernel == BEST_FATTN_KERNEL_MMA_F16 && compact_split_d(device, dst)) {
        static const bool logged = [] {
            GGML_LOG_INFO("CUDA: compact Q8 split-D reserve active (64 MiB)\n");
            return true;
        }();
        (void) logged;
        return GGML_PAD(ggml_nbytes(dst), 128) + split_d_reserve;
    }
#endif

#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (kernel == BEST_FATTN_KERNEL_MMA_F16) {
        const size_t bytes = fattn_serial_kv_size(device, dst);
        if (bytes) {
            return bytes;
        }
    }
#endif

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:
            need_f16_K = !ggml_cuda_flash_attn_ext_tile_can_use_quant(ggml_cuda_info().devices[device].cc, dst);
            need_f16_V = need_f16_K;
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = !ggml_cuda_fattn_vec_hot_supported(dst) && !ggml_cuda_fattn_vec_q_supported(device, dst) && ggml_cuda_get_fattn_vec_case(dst) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "kv-resident-dsa.cuh"
#endif // LLAMA_KV_RESIDENT_DSA

#if defined(FLASH_ATTN_AVAILABLE) && GGML_CUDA_FA_Q8_0_Q8_0 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "fattn-split-d.cuh"
#endif

#if defined(FLASH_ATTN_AVAILABLE) && GGML_CUDA_FA_Q8_0_Q8_0 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "fattn-verify6-list.cuh"
#endif

#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// one warp per listed cell: its row as q8_0, from the pool or widened from q4_0. Both types have one scale per 32 values, so
// a q4_0 row is copied exactly: the same scale and the same integers
static __global__ void fattn_hot_gather_rows(
        const int32_t * __restrict__ unique_cells, const int32_t * __restrict__ n_unique, const int32_t * __restrict__ map,
        const char * __restrict__ K_src, const char * __restrict__ K_hot, block_q8_0 * __restrict__ K_dst, const int n_blck_K,
        const char * __restrict__ V_src, const char * __restrict__ V_hot, block_q8_0 * __restrict__ V_dst, const int n_blck_V,
        const int32_t n_stage_cap) {
    const int32_t slot = (int32_t) (((int64_t) blockIdx.x*blockDim.x + threadIdx.x)/WARP_SIZE);
    if (slot >= 1 + *n_unique || slot >= n_stage_cap) {
        return;
    }
    const int     lane = threadIdx.x & (WARP_SIZE - 1);
    const int32_t c    = unique_cells[slot];
    const int32_t pool = map[c/GGML_FA_HOT_BLOCK];
    const int64_t row  = int64_t(pool)*GGML_FA_HOT_BLOCK + c % GGML_FA_HOT_BLOCK;

    for (int part = 0; part < (V_dst ? 2 : 1); ++part) {
        const int    n   = part ? n_blck_V : n_blck_K;
        block_q8_0 * dst = (part ? V_dst : K_dst) + int64_t(slot)*n;
        if (pool >= 0) {
            const block_q8_0 * src = (const block_q8_0 *) (part ? V_hot : K_hot) + row*n;
            for (int i = lane; i < n; i += WARP_SIZE) {
                dst[i].d = src[i].d;
                for (int j = 0; j < 32; j += 2) {
                    *(int16_t *) (dst[i].qs + j) = *(const int16_t *) (src[i].qs + j);
                }
            }
        } else {
            const block_q4_0 * src = (const block_q4_0 *) (part ? V_src : K_src) + int64_t(c)*n;
            for (int i = lane; i < n; i += WARP_SIZE) {
                dst[i].d = src[i].d;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t q = src[i].qs[j];
                    dst[i].qs[j]      = (int8_t) (int(q & 0xF) - 8);
                    dst[i].qs[j + 16] = (int8_t) (int(q >>  4) - 8);
                }
            }
        }
    }
}

// K/V in two types (ggml-fa-hot.h) read through a list of any cells, for example those a sparse attention selects: the listed
// rows are gathered as q8_0 and the kernels for one type do the rest. false: the list is long, K/V are staged to f16
static bool ggml_cuda_fattn_hot_gather_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * kv_rows = dst->src[5];
    if (dst->op != GGML_OP_FLASH_ATTN_EXT || !dst->src[8] || !kv_rows || !ggml_is_contiguous(kv_rows)) {
        return false;
    }
    const ggml_fa_hot hot = ggml_flash_attn_ext_get_hot(dst);
    if (hot.block_rows || hot.type != GGML_TYPE_Q8_0 || K->type != GGML_TYPE_Q4_0 || V->type != GGML_TYPE_Q4_0 ||
            K->ne[3] != 1 || V->ne[3] != 1 || K->ne[1] != V->ne[1] || K->ne[1] > INT32_MAX) {
        return false;
    }
    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
    for (const ggml_tensor * t : { K, V }) {
        const size_t nb2 = ggml_row_size(t->type, (V_is_K_view ? K : t)->ne[0]);
        if (t->ne[0] % 32 != 0 || t->nb[2] != nb2 || t->nb[1] != nb2*t->ne[2]) {
            return false;
        }
    }
    const int64_t n_entries   = ggml_nelements(kv_rows);
    const int64_t n_kv        = K->ne[1];
    const int64_t n_stage_cap = std::min<int64_t>(n_kv, n_entries + 1);
    const int64_t n_blck_K    = K->ne[0]*K->ne[2]/32;
    const int64_t n_blck_V    = V_is_K_view ? 0 : V->ne[0]*V->ne[2]/32;
    const size_t  stage_bytes = size_t(n_stage_cap)*(n_blck_K + n_blck_V)*sizeof(block_q8_0);
    if (n_entries <= 0 || n_stage_cap > 65536 || stage_bytes > (64ULL << 20)) {
        return false;
    }

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("CUDA: KV window: listed cells are gathered as q8_0 (n_kv = %lld, at most %lld cells, %.2f MiB)\n",
            (long long) n_kv, (long long) n_stage_cap, stage_bytes/1024.0/1024.0);
    }

    cudaStream_t     stream = ctx.stream();
    ggml_cuda_pool & pool   = ctx.pool();
    ggml_cuda_pool_alloc<block_q8_0> K_stage(pool, size_t(n_stage_cap)*n_blck_K);
    ggml_cuda_pool_alloc<block_q8_0> V_stage(pool);
    if (!V_is_K_view) {
        V_stage.alloc(size_t(n_stage_cap)*n_blck_V);
    }
    ggml_cuda_pool_alloc<int32_t> kv_rows_stage(pool, size_t(n_entries));
    {
        ggml_cuda_pool_alloc<int32_t> cell_slot_and_cnt(pool, size_t(n_kv) + 1);
        ggml_cuda_pool_alloc<int32_t> unique_cells(pool, size_t(n_stage_cap));
        CUDA_CHECK(cudaMemsetAsync(cell_slot_and_cnt.ptr, 0, (size_t(n_kv) + 1)*sizeof(int32_t), stream));

        constexpr int threads = 256;
        const int blocks_entries = int((n_entries + threads - 1)/threads);
        fattn_kv_resident_dedup_mark<<<blocks_entries, threads, 0, stream>>>(
            (const int32_t *) kv_rows->data, cell_slot_and_cnt.ptr, unique_cells.ptr, cell_slot_and_cnt.ptr + n_kv, n_entries, int32_t(n_kv));
        CUDA_CHECK(cudaGetLastError());
        fattn_kv_resident_remap_rows<<<blocks_entries, threads, 0, stream>>>(
            (const int32_t *) kv_rows->data, cell_slot_and_cnt.ptr, kv_rows_stage.ptr, n_entries, int32_t(n_kv));
        CUDA_CHECK(cudaGetLastError());

        constexpr int warps_per_block = threads/WARP_SIZE;
        fattn_hot_gather_rows<<<int((n_stage_cap + warps_per_block - 1)/warps_per_block), threads, 0, stream>>>(
            unique_cells.ptr, cell_slot_and_cnt.ptr + n_kv, hot.map,
            (const char *) K->data, hot.k, K_stage.ptr, int(n_blck_K),
            (const char *) V->data, hot.v, V_is_K_view ? nullptr : V_stage.ptr, int(n_blck_V), int32_t(n_stage_cap));
        CUDA_CHECK(cudaGetLastError());
    }

    const auto staged = [&](const ggml_tensor * t, block_q8_0 * data, int64_t n_head_embd) {
        ggml_tensor res = *t;
        res.type      = GGML_TYPE_Q8_0;
        res.buffer    = nullptr;
        res.data      = data;
        res.ne[1]     = n_stage_cap;
        res.nb[0]     = sizeof(block_q8_0);
        res.nb[2]     = ggml_row_size(GGML_TYPE_Q8_0, n_head_embd);
        res.nb[1]     = res.nb[2]*res.ne[2];
        res.nb[3]     = res.nb[1]*n_stage_cap;
        res.view_src  = nullptr;
        res.view_offs = 0;
        return res;
    };
    ggml_tensor K_tmp = staged(K, K_stage.ptr, K->ne[0]);
    ggml_tensor V_tmp = staged(V, V_is_K_view ? K_stage.ptr : V_stage.ptr, V_is_K_view ? K->ne[0] : V->ne[0]);
    if (V_is_K_view) {
        V_tmp.view_src = &K_tmp;
    }
    ggml_tensor rows_tmp = *kv_rows;
    rows_tmp.data      = kv_rows_stage.ptr;
    rows_tmp.view_src  = nullptr;
    rows_tmp.view_offs = 0;

    ggml_tensor dst_tmp = *dst;
    dst_tmp.src[1] = &K_tmp;
    dst_tmp.src[2] = &V_tmp;
    dst_tmp.src[5] = &rows_tmp;
    dst_tmp.src[8] = nullptr;
    dst_tmp.src[9] = nullptr;
    // the workspace behind dst was sized for f16 copies of all cells
    GGML_ASSERT(ggml_cuda_flash_attn_ext_get_alloc_size(ctx.device, &dst_tmp) <= ggml_cuda_flash_attn_ext_get_alloc_size(ctx.device, dst));
    ggml_cuda_flash_attn_ext(ctx, &dst_tmp);
    return true;
}
#endif

#ifdef GGML_USE_HIP
// Prompts with heads of 512 and more copy all cells to f16, a plain q8_0 cache is read in place there. Prompts of Gemma-4-12B against q8_0:
// R9700 (RDNA4, 256 bit) at most 0.5% slower, RX 9060 XT (RDNA4, 128 bit) 1.5% at 32K and 5% at 100K, W6800 (RDNA2) 2 to 4%.
// So only RDNA4 with a wide memory bus keeps the window, chips that were not measured do without it
static bool ggml_cuda_fattn_hot_copy_is_fast() {
    static const bool res = [] {
        const ggml_cuda_device_info & info = ggml_cuda_info();
        bool fast = info.device_count > 0;
        for (int i = 0; i < info.device_count; ++i) {
            fast = fast && GGML_CUDA_CC_IS_RDNA4(info.devices[i].cc) && info.devices[i].type == GGML_BACKEND_DEVICE_TYPE_GPU;
        }
        for (int i = 0; fast && i < info.physical_device_count; ++i) {
            cudaDeviceProp prop;
            CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
            fast = prop.memoryBusWidth >= 256;
        }
        if (!fast) {
            GGML_LOG_INFO("%s: no KV window for heads of 512 and more on this GPU, prompts would be slower\n", __func__);
        }
        return fast;
    }();
    return res;
}
#endif // GGML_USE_HIP

bool ggml_cuda_fattn_hot_in_place(const ggml_tensor * dst) {
#ifdef GGML_USE_HIP
    if (dst->src[1]->ne[0] >= 512 && !ggml_cuda_fattn_hot_copy_is_fast()) {
        return false;
    }
#endif // GGML_USE_HIP
    if (ggml_cuda_fattn_vec_hot_supported(dst)) {
        return true;
    }
    // no worse than the cache in the better type alone, if that one is copied for every token too
    ggml_tensor plain = *dst;
    ggml_tensor kv[2] = { *dst->src[1], *dst->src[2] };
    for (int i = 0; i < 2; ++i) {
        ggml_tensor & t = kv[i];
        t.type  = dst->src[8]->type;
        t.nb[0] = ggml_type_size(t.type);
        t.nb[2] = ggml_row_size(t.type, t.ne[0]);
        t.nb[1] = t.nb[2]*t.ne[2];
        t.nb[3] = t.nb[1]*t.ne[1];
        plain.src[1 + i] = &t;
    }
    plain.src[8] = nullptr;
    plain.src[9] = nullptr;
    const int device = ggml_cuda_get_device();
    return ggml_cuda_flash_attn_ext_supported(device, &plain) && ggml_cuda_flash_attn_ext_get_alloc_size(device, &plain) > ggml_nbytes(&plain);
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (dst->src[8] && dst->src[5] && ggml_cuda_fattn_hot_gather_dispatch(ctx, dst)) {
        return;
    }
#endif
#if defined(FLASH_ATTN_AVAILABLE) && GGML_CUDA_FA_Q8_0_Q8_0 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (dst->src[0]->ne[1] == 3 && !dst->src[8] && fattn_verify6_list::try_launch(ctx, dst)) {
        return;
    }
#endif
    ggml_cuda_set_device(ctx.device);
    const auto kernel = ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst);
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (kv_resident_dsa::try_launch(ctx, dst, kernel)) {
        return;
    }
#endif
#ifdef GGML_CUDA_SPLIT_D_RESERVE
    if (kernel == BEST_FATTN_KERNEL_MMA_F16 && compact_split_d(ctx.device, dst)) {
        // Never fall through to a full conversion on a shortened allocation.
        const bool launched = fattn_split_d::try_launch(ctx, dst);
        GGML_ASSERT(launched);
        return;
    }
#endif
#if defined(FLASH_ATTN_AVAILABLE) && GGML_CUDA_FA_Q8_0_Q8_0 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (kernel == BEST_FATTN_KERNEL_MMA_F16 && dst->src[0]->ne[1] == 3 && fattn_verify6::try_launch(ctx, dst)) {
        return;
    }
#endif
    switch (kernel) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
#ifdef GGML_USE_HIP
            if (ggml_cuda_flash_attn_ext_rdna4_512(ctx, dst)) {
                break;
            }
#endif // GGML_USE_HIP
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
#ifdef GGML_USE_HIP
            if (ggml_cuda_flash_attn_ext_rdna4_256(ctx, dst)) {
                break;
            }
#endif // GGML_USE_HIP
            // by default head 512 never reaches the MMA kernel on AMD WMMA: every such launch is the opt-in
            if (dst->src[0]->ne[0] == 512 && amd_wmma_available(ggml_cuda_info().devices[ctx.device].cc)) {
                ggml_cuda_fattn_wmma512_note_launch(dst);
            }
#if defined(FLASH_ATTN_AVAILABLE) && GGML_CUDA_FA_Q8_0_Q8_0 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (fattn_split_d::try_launch(ctx, dst)) {
                break;
            }
#endif
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (fattn_serial_kv_size(ctx.device, dst)) {
                fattn_serial_kv(ctx, dst);
                break;
            }
#endif
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}
