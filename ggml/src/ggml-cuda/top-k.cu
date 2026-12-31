// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "cpy.cuh"
#include "top-k.cuh"
#include "top-k-indexer.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

// one launch per row up to this many columns (GGML_CUDA_TOPK_ONEBLOCK_MAX_NCOLS=0: off)
#ifndef GGML_CUDA_TOP_K_ONE_BLOCK_MAX_NCOLS
#    define GGML_CUDA_TOP_K_ONE_BLOCK_MAX_NCOLS 32768
#endif // GGML_CUDA_TOP_K_ONE_BLOCK_MAX_NCOLS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

struct top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k};
    }
}

// LAST: block_greater gets the number of keys of the block above all keys that this pass counts
template<int BLOCK_SIZE, int RADIX_BITS, bool LAST>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int * __restrict__ block_greater,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];
    __shared__ int warp_greater[BLOCK_SIZE / warp_size];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    int greater = 0;
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
        if constexpr (LAST) {
            greater += (key & state.prefix_mask) > state.prefix;
        }
    }
    if constexpr (LAST) {
        greater = warp_reduce_sum<warp_size>(greater);
        if (tid % warp_size == 0) {
            warp_greater[tid / warp_size] = greater;
        }
    }
    __syncthreads();

    const size_t block = (size_t) row * blocks_per_row + row_block;
    block_histograms[block * NBINS + tid] = histogram[tid];

    if constexpr (LAST) {
        if (tid == 0) {
            for (int w = 1; w < BLOCK_SIZE / warp_size; ++w) {
                greater += warp_greater[w];
            }
            block_greater[block] = greater;
        }
    }
}

// LAST: turns block_greater into the number of keys above the threshold in the blocks before each block
template<int BLOCK_SIZE, int RADIX_BITS, bool LAST>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        int * __restrict__ block_greater,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];
    __shared__ int threshold_bin;

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
        threshold_bin = bin;
    }

    if constexpr (LAST) {
        __syncthreads();
        const int bin = threshold_bin;
        __syncthreads();
        // each warp sums the bins of its own blocks
        constexpr int nwarps    = BLOCK_SIZE / warp_size;
        constexpr int lane_bins = NBINS / warp_size;
        const int first_bin = tid % warp_size * lane_bins;
        for (int row_block = tid / warp_size; row_block < blocks_per_row; row_block += nwarps) {
            const int * hist = block_histograms + ((size_t) row * blocks_per_row + row_block) * NBINS + first_bin;
            int greater = 0;
#pragma unroll
            for (int i = 0; i < lane_bins; ++i) {
                greater += first_bin + i > bin ? hist[i] : 0;
            }
            greater = warp_reduce_sum<warp_size>(greater);
            if (tid % warp_size == 0) {
                histogram[row_block] = greater;
            }
        }
        __syncthreads();
        if (tid == 0) {
            int before = 0;
            for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
                int & greater = block_greater[(size_t) row * blocks_per_row + row_block];
                const int count = greater + histogram[row_block];
                greater = before;
                before += count;
            }
        }
    }
}

// the keys above the threshold in column order, then the first rank ties in column order: the same input always gives the same output,
// and a kernel that reads the selection, such as a sum over the selected cells, rounds the same way in each run
template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        const int * __restrict__ block_greater,
        const top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_greater[nwarps];
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    const uint32_t threshold = states[row].prefix;
    const int rank = states[row].rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    // The keys above the threshold and the ties of each tile (one key per lane) as bit masks. One block reads at most 4 tiles per warp
    // up to 65536 columns, longer rows are read a second time
    constexpr int kept_tiles = 4;
    ggml_cuda_thread_mask_t kept_greater[kept_tiles] = {};
    ggml_cuda_thread_mask_t kept_ties[kept_tiles] = {};
    const auto read_tile = [&](const int64_t tile, ggml_cuda_thread_mask_t & greater, ggml_cuda_thread_mask_t & ties) {
        const int64_t  col   = tile + lane;
        const uint32_t key   = col < warp_end ? top_k_float_to_ordered(row_src[col]) : 0;
        greater = ggml_cuda_ballot(col < warp_end && key > threshold);
        ties    = ggml_cuda_ballot(col < warp_end && key == threshold);
    };
    const bool keep = warp_cols <= kept_tiles * warp_size;
    int ngreater = 0;
    int nties = 0;
    if (keep) {
#pragma unroll
        for (int t = 0; t < kept_tiles; ++t) {
            if (t * warp_size < warp_cols) {
                read_tile(warp_begin + t * warp_size, kept_greater[t], kept_ties[t]);
                ngreater += ggml_cuda_popc(kept_greater[t]);
                nties    += ggml_cuda_popc(kept_ties[t]);
            }
        }
    } else {
        for (int64_t tile = warp_begin; tile < warp_end; tile += warp_size) {
            ggml_cuda_thread_mask_t greater, ties;
            read_tile(tile, greater, ties);
            ngreater += ggml_cuda_popc(greater);
            nties    += ggml_cuda_popc(ties);
        }
    }
    if (lane == 0) {
        warp_greater[warp] = ngreater;
        warp_ties[warp]    = nties;
    }

    // the histograms of the last pass count the ties of each block in the bin of the threshold
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos_tie = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos_tie += block_ties[b * NBINS];
    }
    pos_tie = warp_reduce_sum<warp_size>(pos_tie);
    int pos = block_greater[(size_t) row * blocks_per_row + row_block];
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos     += warp_greater[w];
        pos_tie += warp_ties[w];
    }

    // the positions are the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = pos + ngreater;
    const int tie_end = min(pos_tie + nties, rank);
    const ggml_cuda_thread_mask_t self  = (ggml_cuda_thread_mask_t) 1 << lane;
    const auto write_tile = [&](const int64_t tile, const ggml_cuda_thread_mask_t greater, const ggml_cuda_thread_mask_t ties) {
        if (greater & self) {
            row_dst[pos + ggml_cuda_popc(greater & (self - 1))] = tile + lane;
        } else if (ties & self) {
            const int tie_pos = pos_tie + ggml_cuda_popc(ties & (self - 1));
            if (tie_pos < tie_end) {
                row_dst[k - rank + tie_pos] = tile + lane;
            }
        }
        pos     += ggml_cuda_popc(greater);
        pos_tie += ggml_cuda_popc(ties);
    };
    if (keep) {
#pragma unroll
        for (int t = 0; t < kept_tiles; ++t) {
            write_tile(warp_begin + t * warp_size, kept_greater[t], kept_ties[t]);
        }
    } else {
        for (int64_t tile = warp_begin; tile < warp_end && (pos < pos_end || pos_tie < tie_end); tile += warp_size) {
            ggml_cuda_thread_mask_t greater, ties;
            read_tile(tile, greater, ties);
            write_tile(tile, greater, ties);
        }
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * (NBINS + 1));
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();
    int * greater    = histograms + (size_t) chunk_nrows * blocks_per_row * NBINS;

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift > 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS, false>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, nullptr, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS, false>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, nullptr, states, blocks_per_row, shift);
        }
        top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS, true>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, states, histograms, greater, ncols, block_cols, blocks_per_row, 0);
        top_k_radix_select<BLOCK_SIZE, RADIX_BITS, true>
            <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, greater, states, blocks_per_row, 0);

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, greater, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// one block per row: the same histograms, threshold and kept ties as top_k_radix_cuda, so the same indices in the same order
template<int BLOCK_SIZE, int IPT>
static __global__ void __launch_bounds__(BLOCK_SIZE, 1) top_k_radix_one_block(
        const float * __restrict__ src, int * __restrict__ dst, const int ncols, const int k) {
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS      = 1 << RADIX_BITS;
    constexpr int NWARPS     = BLOCK_SIZE / WARP_SIZE;
    constexpr int CHUNK      = BLOCK_SIZE * IPT;
    static_assert(BLOCK_SIZE >= NBINS && BLOCK_SIZE % WARP_SIZE == 0, "one thread per bin");
    static_assert(CHUNK < (1 << 15), "two 16 bit counters per int");
    static_assert(IPT % 4 == 0, "float4 loads");

    const int tid  = threadIdx.x;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const float * row_src = src + (size_t) blockIdx.x * ncols;
    int *         row_dst = dst + (size_t) blockIdx.x * k;
    const bool    vec     = ((uintptr_t) row_src % 16) == 0;

    __shared__ int      histogram[NBINS];
    __shared__ int      warp_counts[NWARPS];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rank;

    const auto load = [&](const int c, float (&v)[IPT]) {
        if (vec && c + IPT <= ncols) {
#pragma unroll
            for (int j = 0; j < IPT; j += 4) {
                const float4 t = *(const float4 *) (row_src + c + j);
                v[j + 0] = t.x; v[j + 1] = t.y; v[j + 2] = t.z; v[j + 3] = t.w;
            }
        } else {
#pragma unroll
            for (int j = 0; j < IPT; ++j) {
                v[j] = c + j < ncols ? row_src[c + j] : 0.0f;
            }
        }
    };

    uint32_t prefix      = 0;
    uint32_t prefix_mask = 0;
    int      rank        = k;
    for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
        if (tid < NBINS) {
            histogram[tid] = 0;
        }
        __syncthreads();
        for (int col0 = 0; col0 < ncols; col0 += CHUNK) {
            const int c = col0 + tid*IPT;
            float v[IPT];
            load(c, v);
#pragma unroll
            for (int j = 0; j < IPT; ++j) {
                const uint32_t key   = top_k_float_to_ordered(v[j]);
                const bool     match = c + j < ncols && (key & prefix_mask) == prefix;
                const int      bin   = (key >> shift) & (NBINS - 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
                // most keys share their top byte: one atomic per distinct bin of the warp
                const unsigned active = __ballot_sync(0xffffffff, match);
                if (match) {
                    const unsigned peers = __match_any_sync(active, bin);
                    if (lane == __ffs(peers) - 1) {
                        atomicAdd(&histogram[bin], __popc(peers));
                    }
                }
#else
                if (match) {
                    atomicAdd(&histogram[bin], 1);
                }
#endif
            }
        }
        __syncthreads();

        // the bin top_k_radix_select picks: the highest b whose count of keys in bins >= b reaches rank (else bin 0)
        const int bin = NBINS - 1 - tid;
        const int h   = tid < NBINS ? histogram[bin] : 0;
        int incl = warp_prefix_inclusive_sum<int>(h);
        if (lane == WARP_SIZE - 1) {
            warp_counts[warp] = incl;
        }
        __syncthreads();
        if (tid < NBINS) {
            for (int w = 0; w < warp; ++w) {
                incl += warp_counts[w];
            }
            const int excl = incl - h;
            if (excl < rank && (incl >= rank || bin == 0)) {
                s_prefix = prefix | ((uint32_t) bin << shift);
                s_rank   = rank - excl;
            }
        }
        __syncthreads();
        prefix       = s_prefix;
        rank         = s_rank;
        prefix_mask |= (uint32_t) (NBINS - 1) << shift;
    }

    // keys above the threshold in column order, then the first rank ties in column order, as top_k_radix_gather keeps them
    const int n_equal   = rank;
    const int n_greater = k - n_equal;
    int pos_greater = 0;
    int pos_equal   = 0;
    for (int col0 = 0; col0 < ncols; col0 += CHUNK) {
        if (pos_greater >= n_greater && pos_equal >= n_equal) {
            break;
        }
        const int c = col0 + tid*IPT;
        float v[IPT];
        load(c, v);
        int n_g = 0;
        int n_e = 0;
#pragma unroll
        for (int j = 0; j < IPT; ++j) {
            const uint32_t key = top_k_float_to_ordered(v[j]);
            n_g += c + j < ncols && key >  prefix;
            n_e += c + j < ncols && key == prefix;
        }

        const int flags     = n_g | (n_e << 16);
        const int inclusive = warp_prefix_inclusive_sum<int>(flags);
        if (lane == WARP_SIZE - 1) {
            warp_counts[warp] = inclusive;
        }
        __syncthreads();

        int before = 0;
        int total  = 0;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            const int cw = warp_counts[w];
            before += w < warp ? cw : 0;
            total  += cw;
        }
        const int exclusive = before + inclusive - flags;

        if (n_g | n_e) {
            int og = pos_greater + (exclusive & 0xFFFF);
            int oe = pos_equal   + (exclusive >> 16);
#pragma unroll
            for (int j = 0; j < IPT; ++j) {
                const uint32_t key = top_k_float_to_ordered(v[j]);
                if (c + j < ncols && key > prefix) {
                    row_dst[og++] = c + j;
                } else if (c + j < ncols && key == prefix) {
                    if (oe < n_equal) {
                        row_dst[n_greater + oe] = c + j;
                    }
                    oe++;
                }
            }
        }
        pos_greater += total & 0xFFFF;
        pos_equal   += total >> 16;
        __syncthreads();
    }
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// rows a one-block launch takes instead of the multi-kernel radix select: one wave of rows of at most max_ncols columns
static bool top_k_use_one_block(const int ncols, const int64_t nrows, const int device) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ncols, nrows, device);
    return false;
#else
    static const int max_ncols = [] {
        const char * e = getenv("GGML_CUDA_TOPK_ONEBLOCK_MAX_NCOLS");
        return e != nullptr ? atoi(e) : GGML_CUDA_TOP_K_ONE_BLOCK_MAX_NCOLS;
    }();
    const int cc = ggml_cuda_info().devices[device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA && ncols <= max_ncols &&
           nrows <= ggml_cuda_info().devices[device].nsm;
#endif
}

static void top_k_radix_or_one_block_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, int device, cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (top_k_use_one_block(ncols, nrows, device)) {
        top_k_radix_one_block<1024, 8><<<(unsigned int) nrows, 1024, 0, stream>>>(src, dst, ncols, k);
        return;
    }
#endif
    top_k_radix_cuda(pool, src, dst, ncols, nrows, k, stream);
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        ggml_cuda_memcpy_2d_d2d(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows, stream);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_cuda_top_k_indexer(ctx, dst)) {
        return;
    }

    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

    // the attention over the picks of the lightning indexer (QSA, DSA) rounds in the order of the picks, so a request repeats to the bit
    // only if each run gives the same order. cub::DeviceTopK does not promise one, so these rows take our own kernels
    const bool same_order = src0->op == GGML_OP_LIGHTNING_INDEXER;

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = (nrows > 1 || same_order) && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD || same_order) {
        top_k_radix_or_one_block_cuda(pool, src0_d, dst_d, ncols, nrows, k, device, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_or_one_block_cuda(pool, src0_d, dst_d, ncols, nrows, k, device, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_or_one_block_cuda(pool, src0_d, dst_d, ncols, nrows, k, device, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
