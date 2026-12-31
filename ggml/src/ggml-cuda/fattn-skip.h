// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

// GGML_HIP_FA_STEP_SKIP=1 (default off): on Radeon the attention of a step of 1 to 4 tokens leaves out the K/V tiles in which every query
// of the block masks every cell. A sliding window cache for several slots has room for one window per slot and a micro-batch: 5120 to 5376 cells
// for 4 slots, of which a chat sees 1024. After a long prompt all of them are in use, and without the switch each step reads them all.
// A masked cell has the weight 0 and leaves the maximum as it is, so a tile of masked cells changes no sum: the results are the same to the bit.
// The number of blocks is taken from the kernel without the switch, so that both cut the cells into the same parts.
#if defined(_MSC_VER) && defined(__CUDACC__) && !defined(__clang__) // the CUDA compiler on Windows does not know the attribute
#define FATTN_SKIP_FN static __host__ __device__ __forceinline__
#elif defined(__CUDACC__) || defined(__HIPCC__) || defined(__CUDA__)
#define FATTN_SKIP_FN static __host__ __device__ inline __attribute__((always_inline))
#else
#define FATTN_SKIP_FN static inline
#endif
static constexpr int FATTN_SKIP_MAX_TILES = 64; // of a block, the ones after them are always read

// the kernels that have the variant (fattn-skip.cu): Inkling 2 (heads of 128, bias by index) and Gemma 3 / Gemma 4 (heads of 256, grouped queries)
static constexpr bool fattn_skip_compiled(const int D_k, const int D_v, const int ncols1, const int ncols2, const bool softcap, const bool bias_indexed,
        const bool kv_rows, const bool sparse) {
    return ncols1 <= 4 && !softcap && !kv_rows && !sparse && D_k == D_v &&
        ((D_k == 128 && ncols1 > 1 && ncols2 == 1 && bias_indexed) || (D_k == 256 && ncols2 > 1 && !bias_indexed));
}

// one token of Inkling 2: the vector kernel with a bias by index (its form without a bias always skips)
static constexpr bool fattn_skip_compiled_vec(const int D, const int ncols1, const int ncols2, const bool softcap) {
    return D == 128 && ncols1 == 1 && ncols2 == 1 && !softcap;
}

// Longer caches are those of the layers that see the whole chat: there is nothing to skip, only the look at the mask to pay.
static inline bool fattn_skip_wanted(const int64_t n_q, const int64_t n_kv, const bool mask_f16, const int64_t mask_ne0, const int64_t mask_ne2,
        const size_t mask_addr, const size_t mask_nb1, const size_t mask_nb3, const float max_bias) {
    return mask_f16 && n_q >= 1 && n_q <= 4 && n_kv > 1024 && n_kv <= 8192 && n_kv % 256 == 0 && mask_ne0 >= n_kv && mask_ne2 == 1 &&
        mask_addr % 8 == 0 && mask_nb1 % 8 == 0 && mask_nb3 % 8 == 0 && max_bias == 0.0f;
}

static inline bool ggml_hip_fa_skip_masked() {
#if defined(GGML_USE_HIP)
    static const bool on = [] {
        const char * env = getenv("GGML_HIP_FA_STEP_SKIP");
        return env != nullptr && atoi(env) != 0;
    }();
    return on;
#else
    return false;
#endif // defined(GGML_USE_HIP)
}

// The tiles of a block start at the cells k0, k0 + k_step, ... and hold tile cells each. Bit i of the result: thread tid of nthreads found a cell of the
// i-th tile that one of the queries q0 to min(q0 + ncols1, n_q) - 1 does not mask. The bits of all threads together are the tiles to read.
// Each thread looks at 4 cells of a query at a time. The loads of 8 tiles do not depend on each other.
template <int ncols1, int tile, int nthreads>
FATTN_SKIP_FN uint64_t fattn_skip_live(const uint16_t * mask, const int64_t stride_mask, const int k0, const int k_step, const int n_kv,
        const int q0, const int n_q, const int tid) {
    static_assert(tile % 4 == 0, "bad tile");
    constexpr int      n_quads = ncols1*tile/4;
    constexpr uint64_t masked  = 0xfc00fc00fc00fc00ull; // 4 times -inf
    uint64_t live = 0;
    if (tid >= n_quads) {
        return live;
    }
    for (int i0 = 0; i0 < FATTN_SKIP_MAX_TILES && k0 + i0*k_step < n_kv; i0 += 8) {
        for (int e = tid; e < n_quads; e += nthreads) {
            // a block with fewer queries looks at its last one again
            const int q = q0 + e/(tile/4) < n_q ? q0 + e/(tile/4) : n_q - 1;
            const uint64_t * row = (const uint64_t *) (mask + q*stride_mask);
            uint64_t v[8];
#if defined(__clang__)
#pragma unroll
#endif
            for (int i = 0; i < 8; ++i) {
                // past the end: the last cells, such a tile is never read
                const int k = k0 + (i0 + i)*k_step + 4*(e % (tile/4));
                v[i] = row[(k < n_kv ? k : n_kv - 4)/4];
            }
#if defined(__clang__)
#pragma unroll
#endif
            for (int i = 0; i < 8; ++i) {
                live |= uint64_t(v[i] != masked) << (i0 + i);
            }
        }
    }
    return live;
}
