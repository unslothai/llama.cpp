// SPDX-License-Identifier: AGPL-3.0-only
// Kernels of wmma-f32.cu: small fp32 products of prompts with fp16 cooperative matrix factors and fp32 sums (RDNA4).
#pragma once

#include "wmma-weights.cuh"

#define WF32_NT 256 // 8 waves: one tile of 16 rows and all WF32_BT tiles of 16 columns each
#define WF32_BM 128 // rows of the first factor per block
#define WF32_BN 128 // rows of the second factor per block
#define WF32_BT (WF32_BN/16)

#ifdef MOE_FFN_WMMA_DEVICE
template <typename T> static __device__ __forceinline__ uint4 wf32_load8(const T * p, const float s) {
    if constexpr (sizeof(T) == 2) {
        return *(const uint4 *) p; // fp16 already
    } else {
        const float4 a = ((const float4 *) p)[0], b = ((const float4 *) p)[1];
        return make_uint4(moe_pack(moe_clamp16(a.x*s), moe_clamp16(a.y*s)), moe_pack(moe_clamp16(a.z*s), moe_clamp16(a.w*s)),
                          moe_pack(moe_clamp16(b.x*s), moe_clamp16(b.y*s)), moe_pack(moe_clamp16(b.z*s), moe_clamp16(b.w*s)));
    }
}

// acc[c][v] = sum_k A[16*wave + 8*hi + v][k] * B[16*c + l16][k]. rowa(r) / rowb(r): address of a row, nullptr: zeros
template <typename TA, typename TB, typename FA, typename FB>
static __device__ __forceinline__ void wf32_product(const int K, const float sa, const FA & rowa, const FB & rowb, moe_f8 (&acc)[WF32_BT]) {
    __shared__ __align__(16) _Float16 at[WF32_BM][64];
    __shared__ __align__(16) _Float16 bt[WF32_BN][64];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    // staging per 64 values of k: a thread brings 32 values of one row of A and as many of one row of B
    const int  ra = tid & 127, ka = 32*(tid >> 7), rb = tid & 127, kb = 32*(tid >> 7);
    const TA * pa = rowa(ra);
    const TB * pb = rowb(rb);
#pragma unroll
    for (int c = 0; c < WF32_BT; ++c) {
        acc[c] = moe_f8{0, 0, 0, 0, 0, 0, 0, 0};
    }
#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 64) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            *(uint4 *) &at[ra][((ka/8 + i) ^ (ra & 7))*8] = pa ? wf32_load8(pa + k0 + ka + 8*i, sa) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            *(uint4 *) &bt[rb][((kb/8 + i) ^ (rb & 7))*8] = pb ? wf32_load8(pb + k0 + kb + 8*i, 1.0f) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const moe_adr xa = moe_chunk(0, 2*k, moe_row(l16) & 7, hi), xb = moe_chunk(0, 2*k, l16 & 7, hi);
            const moe_hv  A  = moe_ldk(at[16*wave + moe_row(l16)], xa);
#pragma unroll
            for (int c = 0; c < WF32_BT; ++c) {
                acc[c] = moe_wmma(A, moe_ldk(bt[16*c + l16], xb), acc[c]);
            }
        }
        __syncthreads();
    }
}
#endif // MOE_FFN_WMMA_DEVICE

// dst[r, t] = sum_k a[k, r]*b[k, t]: blockIdx.x: group of 128 rows, blockIdx.y: group of 128 tokens
template <typename TA>
static __global__ void __launch_bounds__(WF32_NT, 3) mm_f32_wmma_kernel(
        const char * __restrict__ a, const char * __restrict__ b, char * __restrict__ dst,
        const size_t nba, const size_t nbb, const size_t nbd, const int K, const int M, const int N) {
#ifdef MOE_FFN_WMMA_DEVICE
    const int    m0 = blockIdx.x*WF32_BM, n0 = blockIdx.y*WF32_BN;
    const float  s  = sizeof(TA) == 2 ? 1.0f : MOE_FFN_WSCALE;
    moe_f8 acc[WF32_BT];
    wf32_product<TA, float>(K, s,
        [&](const int r) { return m0 + r < M ? (const TA    *) (a + (m0 + r)*nba) : nullptr; },
        [&](const int r) { return n0 + r < N ? (const float *) (b + (n0 + r)*nbb) : nullptr; }, acc);
    const int m = m0 + 16*(threadIdx.x >> 5) + 8*((threadIdx.x & 31) >> 4);
#pragma unroll
    for (int c = 0; c < WF32_BT; ++c) {
        const int n = n0 + 16*c + (threadIdx.x & 15);
        if (n < N) {
            float * d = (float *) (dst + n*nbd) + m;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                if (m + v < M) {
                    d[v] = acc[c][v]*(1.0f/s);
                }
            }
        }
    }
#else
    (void) a; (void) b; (void) dst; (void) nba; (void) nbb; (void) nbd; (void) K; (void) M; (void) N;
#endif
}

// the scores of 128 keys (blockIdx.x) and 32 tokens (blockIdx.y) with 4 heads of 128 values: a wave holds the 4 heads of its keys and tokens
template <typename TK>
static __global__ void __launch_bounds__(WF32_NT, 3) li_wmma_kernel(
        const char * __restrict__ q, const char * __restrict__ k, const char * __restrict__ w, const char * __restrict__ mask, const bool m_range, char * __restrict__ dst,
        const int n_kv, const int n_batch, const size_t nb1, const size_t nbq1, const size_t nbq2, const size_t nbk2, const size_t nbw1, const size_t nbm1) {
#ifdef MOE_FFN_WMMA_DEVICE
    const int k0 = blockIdx.x*WF32_BM, t0 = blockIdx.y*32;
    moe_f8 acc[WF32_BT]; // tile 2*head + half of the tokens
    wf32_product<TK, float>(128, 1.0f,
        [&](const int r) { return k0 + r < n_kv ? (const TK *) (k + (k0 + r)*nbk2) : nullptr; },
        [&](const int r) { return t0 + (r & 31) < n_batch ? (const float *) (q + (t0 + (r & 31))*nbq2 + (r >> 5)*nbq1) : nullptr; }, acc);
    const int i = k0 + 16*(threadIdx.x >> 5) + 8*((threadIdx.x & 31) >> 4);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int t = t0 + 16*c + (threadIdx.x & 15);
        if (t >= n_batch) {
            continue;
        }
        const float4 wh = *(const float4 *) (w + t*nbw1);
        const char * mr = mask + t*nbm1;
        float      * d  = (float *) (dst + t*nb1) + i;
        const int    lo = m_range ? ((const int32_t *) mr)[0] : 0, up = m_range ? ((const int32_t *) mr)[1] : 0;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            if (i + v < n_kv) {
                const float s = fmaxf(acc[c][v], 0.0f)*wh.x + fmaxf(acc[2 + c][v], 0.0f)*wh.y + fmaxf(acc[4 + c][v], 0.0f)*wh.z + fmaxf(acc[6 + c][v], 0.0f)*wh.w;
                const float m = m_range ? (i + v >= lo && i + v < up ? 0.0f : -INFINITY) : (float) ((const _Float16 *) mr)[i + v];
                d[v] = s + m;
            }
        }
    }
#else
    (void) q; (void) k; (void) w; (void) mask; (void) m_range; (void) dst; (void) n_kv; (void) n_batch; (void) nb1; (void) nbq1; (void) nbq2; (void) nbk2; (void) nbw1; (void) nbm1;
#endif
}
