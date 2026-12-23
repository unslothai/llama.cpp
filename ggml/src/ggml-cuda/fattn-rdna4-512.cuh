// SPDX-License-Identifier: AGPL-3.0-only
// RDNA4: prompt attention for heads of size 512 (global layers of Gemma 4), F16 K/V, fp16 matrix instructions, every sum in fp32.
//
// One block owns 128 Q columns of one K/V head, so 128 columns share one read of K and V. The 32 waves are 8 groups of 16 columns x 4:
//   K*Q:  each wave has 16 of the 32 cells and half of the head (Q: 64 registers), the two halves are added through shared memory,
//   V*KQ: each wave has all 32 cells and a quarter of the head (fp32 sum: 64 registers).
#pragma once

#include "wmma-weights.cuh"

#define FA512_NT  1024 // threads per block
#define FA512_NC  128  // Q columns per block
#define FA512_NB  32   // cells per tile
#define FA512_D   512

typedef _Float16 fa512_h8 __attribute__((ext_vector_type(8)));
typedef float    fa512_f8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ fa512_h8 fa512_ld8(const _Float16 * p) {
    const uint4 v = *(const uint4 *) p;
    return __builtin_bit_cast(fa512_h8, v);
}

// RDNA3 needs moe_here() to stay within its registers; on RDNA4 this kernel was about 5% slower with it
template <typename V> static __device__ __forceinline__ V fa512_here(const V v) {
#ifdef MOE_FFN_WMMA_GFX11
    return moe_here(v);
#else
    return v;
#endif
}

// q: [512, n_q, n_head] f32, k and v: [512, n_kv, n_head_kv] f16, mask: [n_kv, n_q] f16 or null, dst: [512, n_head, n_q] f32; strides in values
// blockIdx.x: group of FA512_NC/gqa queries, blockIdx.y: K/V head
static __global__ void __launch_bounds__(FA512_NT, 1) fa512_kernel(
        const float * __restrict__ q, const _Float16 * __restrict__ k, const _Float16 * __restrict__ v, const _Float16 * __restrict__ mask,
        float * __restrict__ dst, const int n_q, const int n_kv, const int gqa, const int n_head, const float scale,
        const int64_t sq1, const int64_t sq2, const int64_t sk1, const int64_t sk2, const int64_t sv1, const int64_t sv2, const int64_t sm1) {
#ifdef MOE_FFN_WMMA_DEVICE
    __shared__ __align__(16) _Float16 tile[FA512_NB*FA512_D];             // K: [cell][dim], V: [dim][cell]
    __shared__ __align__(16) float    part[32][32][4];                    // K*Q halves [wave][lane], then the weights
    __shared__ __align__(16) float    red [FA512_NC][8];
    _Float16 * wgt = (_Float16 *) part;                                    // [column][cell]

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int cg = wave & 7, s = wave >> 3, dh = s & 1, ch = s >> 1;
    const int col = 16*cg + l16;
    const int iq = blockIdx.x*(FA512_NC/gqa) + col/gqa, ih = blockIdx.y*gqa + col % gqa;
    const bool on = iq < n_q;
    const _Float16 * kh = k + blockIdx.y*sk2, * vh = v + blockIdx.y*sv2;
    const _Float16 * mrow = mask ? mask + (on ? iq : 0)*sm1 : nullptr;

    // addresses in the tile. The chunks of 8 values are mixed so that the lanes of one access hit different banks: K by the cell, V by the dim
    const int ra = moe_row(l16), kc = 16*ch + ra;
    moe_adr ka[4], va[4];
    int     vs[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        ka[i] = moe_chunk(kc*FA512_D + 256*dh, 2*i, kc & 7, hi);
        va[i] = moe_chunk((128*s + ra)*FA512_NB, 0, i ^ ((ra >> 1) & 3), hi);
    }
    // K/V tile loads: a wave has 8 cells x 64 dims, a thread 16 dims
    const int lc = 8*(wave & 3) + (lane & 7), ld = 64*(wave >> 2) + 16*(lane >> 3);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vs[i] = ld*FA512_NB + ((lc >> 3) ^ i ^ ((ld >> 4) & 3))*8 + (lc & 7);
    }

    moe_h8 Q[16]; // values 8*hi .. 8*hi + 7 of each group of 16: the other half comes from the other half of the wave at each use
    {
        const float * qp = q + ih*sq2 + (on ? iq : 0)*sq1 + 256*dh + 8*hi;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 a = ((const float4 *) (qp + 16*i))[0], b = ((const float4 *) (qp + 16*i))[1];
            Q[i] = fa512_h8{ (_Float16) (a.x*scale), (_Float16) (a.y*scale), (_Float16) (a.z*scale), (_Float16) (a.w*scale),
                             (_Float16) (b.x*scale), (_Float16) (b.y*scale), (_Float16) (b.z*scale), (_Float16) (b.w*scale) };
        }
    }
    fa512_f8 acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = fa512_f8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    float kq_max = -1e30f, sum = 0.0f;

    uint4 k0 = ((const uint4 *) (kh + lc*sk1 + ld))[0], k1 = ((const uint4 *) (kh + lc*sk1 + ld))[1];
#pragma unroll 1
    for (int c0 = 0; c0 < n_kv; c0 += FA512_NB) {
        // K: chunks of 8 values, the chunk index is mixed with the cell so that the lanes of one load hit different banks
        *(uint4 *) &tile[lc*FA512_D + (((ld >> 3) + 0) ^ (lc & 7))*8] = k0;
        *(uint4 *) &tile[lc*FA512_D + (((ld >> 3) + 1) ^ (lc & 7))*8] = k1;
        const uint4 v0 = ((const uint4 *) (vh + (c0 + lc)*sv1 + ld))[0], v1 = ((const uint4 *) (vh + (c0 + lc)*sv1 + ld))[1];
        fa512_h8 m = fa512_h8{0, 0, 0, 0, 0, 0, 0, 0};
        if (mrow) {
            m = fa512_ld8(mrow + c0 + 16*ch + 8*hi);
        }
        __syncthreads();

        fa512_f8 d = fa512_f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            d = fa512_here(moe_wmma(moe_ldk(&tile[64*(i >> 2)], ka[i & 3]), moe_from_halves(fa512_here(Q[i]), hi), d));
        }
        // d[c]: cell 16*ch + 8*hi + c. This wave finishes 4 of them, the wave with the other half of the head the other 4
        *(float4 *) part[wave][lane] = dh ? make_float4(d[0], d[1], d[2], d[3]) : make_float4(d[4], d[5], d[6], d[7]);
        __syncthreads();

        {   // V, transposed: [dim][cell]
            const uint32_t w[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                ((uint16_t *) tile)[vs[(i >> 1) & 3] + i*FA512_NB] = (uint16_t) (w[i >> 1] >> (16*(i & 1)));
            }
        }
        const float4 o = *(const float4 *) part[wave ^ 8][lane];
        float x[4];
        x[0] = (dh ? d[4] : d[0]) + o.x + (float) (dh ? m[4] : m[0]);
        x[1] = (dh ? d[5] : d[1]) + o.y + (float) (dh ? m[5] : m[1]);
        x[2] = (dh ? d[6] : d[2]) + o.z + (float) (dh ? m[6] : m[2]);
        x[3] = (dh ? d[7] : d[3]) + o.w + (float) (dh ? m[7] : m[3]);
        red[col][2*s + hi] = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
        __syncthreads();

        const float4 r0 = ((const float4 *) red[col])[0], r1 = ((const float4 *) red[col])[1];
        const float mx = fmaxf(kq_max, fmaxf(fmaxf(fmaxf(r0.x, r0.y), fmaxf(r0.z, r0.w)), fmaxf(fmaxf(r1.x, r1.y), fmaxf(r1.z, r1.w))));
        if (mx != kq_max) {
            const float f = expf(kq_max - mx);
            kq_max = mx;
            sum *= f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] *= f;
            }
        }
        // weights up to 2^14: the normal range of fp16 then reaches down to 2^-28 of the largest one
        _Float16 wh[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wh[i] = (_Float16) (expf(x[i] - kq_max)*16384.0f);
            sum += (float) wh[i];
        }
        const int wc = 16*ch + 8*hi + 4*dh;
        const int swz = (col >> 1) & 3;
        *(uint2 *) &wgt[col*FA512_NB + ((wc >> 3) ^ swz)*8 + (wc & 7)] = *(const uint2 *) wh;
        __syncthreads();

        const moe_hv B0 = moe_ldk(&wgt[col*FA512_NB], 0, swz, hi);
        const moe_hv B1 = moe_ldk(&wgt[col*FA512_NB], 2, swz, hi);
        if (c0 + FA512_NB < n_kv) {
            k0 = ((const uint4 *) (kh + (c0 + FA512_NB + lc)*sk1 + ld))[0];
            k1 = ((const uint4 *) (kh + (c0 + FA512_NB + lc)*sk1 + ld))[1];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fa512_here(moe_wmma(moe_ldk(&tile[16*FA512_NB*i], va[i & 3]), B0, acc[i]));
            acc[i] = fa512_here(moe_wmma(moe_ldk(&tile[16*FA512_NB*i], va[(i & 3) ^ 2]), B1, acc[i]));
        }
        __syncthreads();
    }

    red[col][2*s + hi] = sum;
    __syncthreads();
    const float4 r0 = ((const float4 *) red[col])[0], r1 = ((const float4 *) red[col])[1];
    const float f = 1.0f/(r0.x + r0.y + r0.z + r0.w + r1.x + r1.y + r1.z + r1.w);
    if (on) {
        float * o = dst + (int64_t(iq)*n_head + ih)*FA512_D + 128*s + 8*hi;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const fa512_f8 a = acc[i]*f;
            ((float4 *) (o + 16*i))[0] = make_float4(a[0], a[1], a[2], a[3]);
            ((float4 *) (o + 16*i))[1] = make_float4(a[4], a[5], a[6], a[7]);
        }
    }
#else
    (void) q; (void) k; (void) v; (void) mask; (void) dst; (void) n_q; (void) n_kv; (void) gqa; (void) n_head; (void) scale;
    (void) sq1; (void) sq2; (void) sk1; (void) sk2; (void) sv1; (void) sv2; (void) sm1;
#endif // MOE_FFN_WMMA_DEVICE
}
