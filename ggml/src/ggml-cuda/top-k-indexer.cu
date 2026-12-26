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

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_indexer_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

// The radix select of top_k_radix_cuda (top-k.cu) in five launches: each pass first selects the digit of the pass before it from the
// histograms of all blocks of the row (every block redundantly, so no select launch), then builds its own histogram; the gather
// selects the last digit itself. The same threshold, the same kept ties and so the same index set as top_k_radix_cuda and
// top_k_radix_one_block (the keys above the threshold land in atomic order, as in top_k_radix_cuda).
// the digit of the previous pass, every block of the row selects it from the histograms of all blocks of the row
template<int BLOCK_SIZE, int RADIX_BITS>
static __device__ __forceinline__ top_k_indexer_state top_k_radix_select_block(
        const int * __restrict__ block_histograms, const top_k_indexer_state & state, int blocks_per_row, int shift, int row) {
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
    for (int row_block0 = 0; row_block0 < blocks_per_row; row_block0 += load_batch) {
        int counts[load_batch];
#pragma unroll
        for (int i = 0; i < load_batch; ++i) {
            counts[i] = row_block0 + i < blocks_per_row ? hist[(row_block0 + i) * NBINS] : 0;
        }
#pragma unroll
        for (int i = 0; i < load_batch; ++i) {
            count += counts[i];
        }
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
            state.rank - suffix_excl, 0};
    }
    __syncthreads();
    return selected;
}

// one radix pass: the select of the previous pass, then the histogram of this one
template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_pass(
        const float * __restrict__ src,
        const int * __restrict__ hist_prev,
        int * __restrict__ hist,
        const top_k_indexer_state * __restrict__ state_prev,
        top_k_indexer_state * __restrict__ state,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int k,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    top_k_indexer_state cur = {0, 0, k, 0};
    if (hist_prev) {
        if (state_prev) {
            cur = {state_prev[row].prefix, state_prev[row].prefix_mask, state_prev[row].rank, 0};
        }
        cur = top_k_radix_select_block<BLOCK_SIZE, RADIX_BITS>(hist_prev, cur, blocks_per_row, shift + RADIX_BITS, row);
        if (row_block == 0 && tid == 0) {
            state[row] = cur;
        }
    }

    histogram[tid] = 0;
    __syncthreads();

    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_indexer_ordered(row_src[col]);
        if ((key & cur.prefix_mask) == cur.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    hist[((size_t) row * blocks_per_row + row_block) * NBINS + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather_sel(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_indexer_state * states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_indexer_state * state = &states[row];
    const top_k_indexer_state prev = {state->prefix, state->prefix_mask, state->rank, 0};
    const top_k_indexer_state last = top_k_radix_select_block<BLOCK_SIZE, RADIX_BITS>(block_histograms, prev, blocks_per_row, 0, row);
    const uint32_t threshold = last.prefix;
    const int rank = last.rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_indexer_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_indexer_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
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
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, 2 * (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_indexer_state * states[2] = { states_alloc.get(), states_alloc.get() + chunk_nrows };
    int * histograms[2] = { histograms_alloc.get(), histograms_alloc.get() + (size_t) chunk_nrows * blocks_per_row * NBINS };

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        int pass = 0;
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS, ++pass) {
            top_k_radix_pass<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, pass > 0 ? histograms[(pass - 1) & 1] : nullptr, histograms[pass & 1],
                    pass > 1 ? states[pass & 1] : nullptr, states[(pass - 1) & 1],
                    ncols, block_cols, blocks_per_row, k, shift);
        }

        // the last pass wrote the state of the pass before it, the gather selects the last digit itself
        top_k_radix_gather_sel<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms[(pass - 1) & 1], states[pass & 1], ncols, block_cols, k, blocks_per_row);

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
