// SPDX-License-Identifier: AGPL-3.0-only
// Parts from top-k.cu of llama.cpp (MIT license)
#include "top-k-indexer.cuh"
#include "common-arch.cuh"
#include "common-reduce.cuh"

#include <algorithm>
#include <climits>
#include <cstdlib>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// the same key order as top-k.cu: larger floats map to larger keys, -0 == +0 is not special-cased (the bits decide)
static __device__ __forceinline__ uint32_t top_k_indexer_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

struct top_k_indexer_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
};

// The radix select of top_k_radix_cuda (top-k.cu) in five launches: each pass first selects the digit of the pass before it from the
// histograms of all blocks of the row (every block redundantly, so no select launch), then builds its own histogram; the gather
// selects the last digit itself. The same threshold and the same kept ties, so the same indices in the same order as top_k_radix_cuda
// and top_k_radix_one_block: the keys above the threshold in column order, then the ties in column order.
// the digit of the previous pass, every block of the row selects it from the histograms of all blocks of the row.
// count_before: the keys in the bin of the thread in the blocks of the row before this one
template<int BLOCK_SIZE, int RADIX_BITS>
static __device__ __forceinline__ top_k_indexer_state top_k_radix_select_block(
        const int * __restrict__ block_histograms, const top_k_indexer_state & state, int blocks_per_row, int shift, int row,
        int * count_before = nullptr, int row_block = 0) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    static_assert(BLOCK_SIZE == NBINS && warp_size == 32, "one bin per thread");

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    constexpr int load_batch = 32;
    const int * hist = block_histograms + (size_t) row * blocks_per_row * NBINS + tid;
    int count = 0;
    int before = 0;
    for (int row_block0 = 0; row_block0 < blocks_per_row; row_block0 += load_batch) {
        int counts[load_batch];
#pragma unroll
        for (int i = 0; i < load_batch; ++i) {
            counts[i] = row_block0 + i < blocks_per_row ? hist[(row_block0 + i) * NBINS] : 0;
        }
#pragma unroll
        for (int i = 0; i < load_batch; ++i) {
            count  += counts[i];
            before += row_block0 + i < row_block ? counts[i] : 0;
        }
    }
    if (count_before) {
        *count_before = before;
    }

    // Inclusive reverse prefix sum within warp (sum of lanes [lane .. 31]).
    int val = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_down_sync(0xffffffff, val, offset);
        if (lane + offset < 32) {
            val += other;
        }
    }
    __shared__ int warp_totals[nwarps];
    __shared__ top_k_indexer_state selected;
    if (lane == 0) {
        warp_totals[warp] = val;
    }
    __syncthreads();

    int hi = 0;
#pragma unroll
    for (int ow = 0; ow < nwarps; ++ow) {
        if (ow > warp) {
            hi += warp_totals[ow];
        }
    }
    const int suffix_incl = val + hi;
    const int suffix_excl = suffix_incl - count;

    if (suffix_excl < state.rank && (suffix_incl >= state.rank || tid == 0)) {
        selected = {state.prefix | (uint32_t) tid << shift, state.prefix_mask | (uint32_t) (NBINS - 1) << shift,
            state.rank - suffix_excl};
    }
    __syncthreads();
    return selected;
}

// one radix pass: the select of the previous pass, then the histogram of this one.
// LAST: block_greater gets the number of keys of the block above all keys that this pass counts
template<int BLOCK_SIZE, int RADIX_BITS, bool LAST>
static __global__ void top_k_radix_pass(
        const float * __restrict__ src,
        const int * __restrict__ hist_prev,
        int * __restrict__ hist,
        int * __restrict__ block_greater,
        const top_k_indexer_state * __restrict__ state_prev,
        top_k_indexer_state * __restrict__ state,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int k,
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

    top_k_indexer_state cur = {0, 0, k};
    if (hist_prev) {
        if (state_prev) {
            cur = state_prev[row];
        }
        cur = top_k_radix_select_block<BLOCK_SIZE, RADIX_BITS>(hist_prev, cur, blocks_per_row, shift + RADIX_BITS, row);
        if (row_block == 0 && tid == 0) {
            state[row] = cur;
        }
    }

    histogram[tid] = 0;
    __syncthreads();

    int greater = 0;
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_indexer_ordered(row_src[col]);
        if ((key & cur.prefix_mask) == cur.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
        if constexpr (LAST) {
            greater += (key & cur.prefix_mask) > cur.prefix;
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
    hist[block * NBINS + tid] = histogram[tid];

    if constexpr (LAST) {
        if (tid == 0) {
            for (int w = 1; w < BLOCK_SIZE / warp_size; ++w) {
                greater += warp_greater[w];
            }
            block_greater[block] = greater;
        }
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather_sel(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        const int * __restrict__ block_greater,
        const top_k_indexer_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_before[nwarps];
    __shared__ int warp_greater[nwarps];
    __shared__ int warp_ties[nwarps];
    __shared__ int ties_before;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    int before;
    const top_k_indexer_state last = top_k_radix_select_block<BLOCK_SIZE, RADIX_BITS>(
            block_histograms, states[row], blocks_per_row, 0, row, &before, row_block);
    const uint32_t threshold = last.prefix;
    const int rank = last.rank;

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
        const uint32_t key   = col < warp_end ? top_k_indexer_ordered(row_src[col]) : 0;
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

    // the keys above the threshold in the blocks before this one: those above the prefix of the last pass (block_greater) and those in
    // the higher bins of the last pass. blocks_per_row is at most BLOCK_SIZE
    static_assert(BLOCK_SIZE == NBINS, "one bin per thread");
    const int bin = threshold & (NBINS - 1);
    if (tid == bin) {
        ties_before = before;
    }
    int greater_before = tid > bin ? before : 0;
    if (tid < row_block) {
        greater_before += block_greater[(size_t) row * blocks_per_row + tid];
    }
    greater_before = warp_reduce_sum<warp_size>(greater_before);
    if (lane == 0) {
        warp_before[warp]  = greater_before;
        warp_greater[warp] = ngreater;
        warp_ties[warp]    = nties;
    }
    __syncthreads();
    int pos     = 0;
    int pos_tie = ties_before;
#pragma unroll
    for (int w = 0; w < nwarps; ++w) {
        pos     += warp_before[w] + (w < warp ? warp_greater[w] : 0);
        pos_tie += w < warp ? warp_ties[w] : 0;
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

static void top_k_radix_fused_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = std::max<int64_t>(1, std::min<int64_t>(nrows, (int64_t) ((64u << 20) / ((size_t) blocks_per_row * NBINS * sizeof(int)))));

    // ping-pong buffers: a pass reads the histograms and the state of the pass before it while it writes its own
    ggml_cuda_pool_alloc<top_k_indexer_state> states_alloc(pool, 2 * chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * (2 * NBINS + 1));
    top_k_indexer_state * states[2] = { states_alloc.get(), states_alloc.get() + chunk_nrows };
    int * histograms[2] = { histograms_alloc.get(), histograms_alloc.get() + (size_t) chunk_nrows * blocks_per_row * NBINS };
    int * greater = histograms_alloc.get() + 2 * (size_t) chunk_nrows * blocks_per_row * NBINS;

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        int pass = 0;
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS, ++pass) {
            const int * hist_prev = pass > 0 ? histograms[(pass - 1) & 1] : nullptr;
            const top_k_indexer_state * state_prev = pass > 1 ? states[pass & 1] : nullptr;
            if (shift > 0) {
                top_k_radix_pass<BLOCK_SIZE, RADIX_BITS, false>
                    <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                        src, hist_prev, histograms[pass & 1], nullptr, state_prev, states[(pass - 1) & 1],
                        ncols, block_cols, blocks_per_row, k, shift);
            } else {
                top_k_radix_pass<BLOCK_SIZE, RADIX_BITS, true>
                    <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                        src, hist_prev, histograms[pass & 1], greater, state_prev, states[(pass - 1) & 1],
                        ncols, block_cols, blocks_per_row, k, shift);
            }
        }

        // the last pass wrote the state of the pass before it, the gather selects the last digit itself
        top_k_radix_gather_sel<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms[(pass - 1) & 1], greater, states[pass & 1], ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// rows the lightning indexer scored (QSA / DSA selection, read as an unordered set) longer than this take the multi-block
// radix select in five launches instead of the one-block kernel, whose single block walks the whole row four times
// (GGML_CUDA_TOPK_INDEXER_ONEBLOCK_MAX: the length threshold; GGML_CUDA_TOPK_INDEXER_FUSED=0: off)
bool ggml_cuda_top_k_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_TOPK_INDEXER_FUSED");
        return e == nullptr || atoi(e) != 0;
    }();
    static const int max_one_block = [] {
        const char * e = getenv("GGML_CUDA_TOPK_INDEXER_ONEBLOCK_MAX");
        return e != nullptr ? atoi(e) : 2048;
    }();
    const ggml_tensor * src0 = dst->src[0];
    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);
    const int64_t k     = dst->ne[0];
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!enabled || src0->op != GGML_OP_LIGHTNING_INDEXER || src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(src0) || !GGML_CUDA_CC_IS_NVIDIA(cc) || ncols <= max_one_block || ncols > INT_MAX || k >= ncols) {
        return false;
    }
    top_k_radix_fused_cuda(ctx.pool(), (const float *) src0->data, (int *) dst->data, (int) ncols, nrows, (int) k, ctx.stream());
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: indexer top-k: multi-block radix select in five launches (%lld rows of %lld; GGML_CUDA_TOPK_INDEXER_FUSED=0: off)\n",
                __func__, (long long) nrows, (long long) ncols);
    }
    return true;
}

#else

bool ggml_cuda_top_k_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
