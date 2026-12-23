// SPDX-License-Identifier: AGPL-3.0-only
// Kernel of hc-upmix.cu: the up projection of a gated hyper-connection read and the read itself in one launch.
#pragma once

#include "wmma-weights.cuh"

#define HC_UPMIX_NT 256
#define HC_UPMIX_HC 4
#define HC_UPMIX_BM 64  // output values per block (x 4 streams = 256 weight rows)
#define HC_UPMIX_BN 64  // tokens per block
#define HC_UPMIX_K  256 // rank of the gate projection

// dst[i, t] = scale * sum over the streams h of x[i, h, t]*inv_rms[t, h]*w_norm[i, h] * sigmoid(sum_k W[k, h*n_embd + i]*z[k, t])
// blockIdx.x: group of 64 output values, blockIdx.y: group of 64 tokens. A thread holds the gates of all 4 streams for its values, so the
// sum over the streams needs no memory and the [4*n_embd, n_tokens] gate tensor is never written.
template <ggml_type T>
static __global__ void __launch_bounds__(HC_UPMIX_NT, 3) hc_upmix_kernel(
        const uint8_t * __restrict__ w, const float * __restrict__ z, const float * __restrict__ x, const float * __restrict__ inv_rms,
        const float * __restrict__ w_norm, float * __restrict__ dst, const int64_t row_bytes, const int n_embd, const int nt,
        const bool w_norm_has_hc, const float scale) {
#ifdef MOE_FFN_WMMA_DEVICE
    __shared__ __align__(16) _Float16 wt[HC_UPMIX_HC*HC_UPMIX_BM][64];
    __shared__ __align__(16) _Float16 bt[HC_UPMIX_BN][64];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wi = wave & 3, wn = wave >> 2;
    const int i0 = blockIdx.x*HC_UPMIX_BM, t0 = blockIdx.y*HC_UPMIX_BN;
    // staging: a thread decodes 64 values of one weight row and brings 16 values of one token
    const int     r    = tid;
    const uint8_t * wrow = w + (int64_t(r >> 6)*n_embd + i0 + (r & 63))*row_bytes;
    const int     bt_t = tid & 63, bt_k = 16*(tid >> 6);
    const float * zrow = z + int64_t(min(t0 + bt_t, nt - 1))*HC_UPMIX_K + bt_k;

    moe_f8 acc[HC_UPMIX_HC][2];
#pragma unroll
    for (int h = 0; h < HC_UPMIX_HC; ++h) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[h][j] = moe_f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

#pragma unroll 1
    for (int s = 0; s < HC_UPMIX_K/64; ++s) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            moe_unit<T> un;
            un.load(wrow, 2*s + u);
            uint32_t o[16];
            un.decode(2*s + u, o);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                *(uint4 *) &wt[r][((4*u + i) ^ (r & 7))*8] = make_uint4(o[4*i], o[4*i + 1], o[4*i + 2], o[4*i + 3]);
            }
        }
        {
            const float4 * p = (const float4 *) (zrow + 64*s);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float4 a = p[2*i], b = p[2*i + 1];
                *(uint4 *) &bt[bt_t][((bt_k/8 + i) ^ (bt_t & 7))*8] = make_uint4(
                    moe_pack(moe_clamp16(a.x), moe_clamp16(a.y)), moe_pack(moe_clamp16(a.z), moe_clamp16(a.w)),
                    moe_pack(moe_clamp16(b.x), moe_clamp16(b.y)), moe_pack(moe_clamp16(b.z), moe_clamp16(b.w)));
            }
        }
        __syncthreads();
        const int ar = 16*wi + moe_row(l16), br = 32*wn + l16;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const moe_hv B0 = moe_ldk(bt[br],      2*k, l16 & 7, hi);
            const moe_hv B1 = moe_ldk(bt[br + 16], 2*k, l16 & 7, hi);
#pragma unroll
            for (int h = 0; h < HC_UPMIX_HC; ++h) {
                const moe_hv A = moe_ldk(wt[HC_UPMIX_BM*h + ar], 2*k, ar & 7, hi);
                acc[h][0] = moe_wmma(A, B0, acc[h][0]);
                acc[h][1] = moe_wmma(A, B1, acc[h][1]);
            }
        }
        __syncthreads();
    }

    // acc[h][j][v]: value i0 + 16*wi + 8*hi + v of stream h, token t0 + 32*wn + 16*j + l16
    const int c0 = i0 + 16*wi + 8*hi;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int t = t0 + 32*wn + 16*j + l16;
        if (t >= nt) {
            continue;
        }
        float o[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
        for (int h = 0; h < HC_UPMIX_HC; ++h) {
            const float4 * xp = (const float4 *) (x + (int64_t(t)*HC_UPMIX_HC + h)*n_embd + c0);
            const float4 * wp = (const float4 *) (w_norm + (w_norm_has_hc ? h*n_embd : 0) + c0);
            const float4 xa = xp[0], xb = xp[1], wa = wp[0], wb = wp[1];
            const float  xv[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
            const float  wv[8] = { wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w };
            const float  ir = inv_rms[t*HC_UPMIX_HC + h];
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                o[v] += (xv[v]*ir)*wv[v] * (1.0f/(1.0f + expf(acc[h][j][v]*(-1.0f/MOE_FFN_WSCALE))));
            }
        }
        float4 * d = (float4 *) (dst + int64_t(t)*n_embd + c0);
        d[0] = make_float4(scale*o[0], scale*o[1], scale*o[2], scale*o[3]);
        d[1] = make_float4(scale*o[4], scale*o[5], scale*o[6], scale*o[7]);
    }
#else
    (void) w; (void) z; (void) x; (void) inv_rms; (void) w_norm; (void) dst; (void) row_bytes; (void) n_embd; (void) nt; (void) w_norm_has_hc; (void) scale;
#endif // MOE_FFN_WMMA_DEVICE
}
