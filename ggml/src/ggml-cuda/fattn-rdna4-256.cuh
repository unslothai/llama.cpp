// SPDX-License-Identifier: AGPL-3.0-only
// RDNA4: prompt attention for heads of size 256, F16 or Q8_0 K/V, fp16 matrix instructions, every sum in fp32.
//
// One block owns 128 Q columns (all heads of one K/V head x 128/heads queries). It first collects the cells that at least one of its queries
// may read, 4096 cells of the cache at a time, and then works on tiles of 32 collected cells: with a sparse selection (Qwen4) the work follows
// the number of selected cells, not the length of the cache. 16 waves = 8 groups of 16 columns x 2:
//   K*Q:  each wave has 16 of the 32 cells and the whole head (Q: 64 registers),
//   V*KQ: each wave has all 32 cells and half of the head (fp32 sum: 64 registers).
// Q8_0: only the collected cells are read, and their values become fp16 on the way into the tile, code * scale rounded once: the same numbers
// as in the F16 copy of the cache that the generic kernels make first.
#pragma once

#include "wmma-weights.cuh"

#define FA256_NT  512  // threads per block
#define FA256_NC  128  // Q columns per block
#define FA256_NB  32   // cells per tile
#define FA256_D   256
#define FA256_SEG 4096 // cells of the cache per list
#define FA256_NQ  16   // most queries per block

typedef _Float16 fa256_h8 __attribute__((ext_vector_type(8)));
typedef float    fa256_f8 __attribute__((ext_vector_type(8)));

enum fa256_mask { FA256_MASK_NONE = 0, FA256_MASK_F16 = 1, FA256_MASK_BITS = 2 };

// 16 values of a row, 8 per uint4. p: first byte of the row, i: first value, a multiple of 16
template <bool Q8>
static __device__ __forceinline__ void fa256_load(const char * p, const int i, uint4 & a, uint4 & b) {
    if constexpr (Q8) {
        const char * bl = p + (i >> 5)*34; // 2-byte aligned: the scale, then 32 codes
        uint32_t c[4];
        memcpy(c, bl + 2 + (i & 16), 16);
        const _Float16 d = __builtin_bit_cast(_Float16, *(const uint16_t *) bl);
        const moe_h2 s = { d, d }, z = { (_Float16) 0.0f, (_Float16) 0.0f }, off = { (_Float16) -1152.0f, (_Float16) -1152.0f };
        uint32_t o[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            moe_codes(c[j] ^ 0x80808080u, off, s, z, o[2*j], o[2*j + 1]);
        }
        a = make_uint4(o[0], o[1], o[2], o[3]);
        b = make_uint4(o[4], o[5], o[6], o[7]);
    } else {
        a = ((const uint4 *) (p + 2*i))[0];
        b = ((const uint4 *) (p + 2*i))[1];
    }
}

// q: [256, n_q, n_head] f32, k and v: [256, n_kv, n_head_kv] f16 or q8_0, dst: [256, n_head, n_q] f32
// mask: [n_kv, n_q] f16, or bits [n_kv/32, n_q] u32 (bit set: the query reads the cell)
// strides in values (bits: in words, k and v: in bytes)
// blockIdx.x: group of FA256_NC/gqa queries, blockIdx.y: K/V head
template <int MM, bool Q8>
static __global__ void __launch_bounds__(FA256_NT, 2) fa256_kernel(
        const float * __restrict__ q, const char * __restrict__ k, const char * __restrict__ v, const void * __restrict__ mask,
        float * __restrict__ dst, const int n_q, const int n_kv, const int gqa, const int n_head, const float scale,
        const int64_t sq1, const int64_t sq2, const int64_t sk1, const int64_t sk2, const int64_t sv1, const int64_t sv2, const int64_t sm1) {
#ifdef MOE_FFN_WMMA_DEVICE
    __shared__ __align__(16) _Float16 tk[FA256_NB*FA256_D];               // [cell][dim]
    __shared__ __align__(16) _Float16 tv[FA256_NB*FA256_D];               // [dim][cell]
    __shared__ __align__(16) _Float16 wgt[FA256_NC*FA256_NB];             // [column][cell]
    __shared__ __align__(16) float    red[FA256_NC][4];
    __shared__ __align__(16) uint32_t bits[FA256_NQ][FA256_SEG/32];       // cells of the segment that a query reads
    __shared__ __align__(16) uint16_t list[FA256_SEG];                    // collected cells of the segment
    __shared__ uint32_t any[FA256_SEG/32];
    __shared__ int      n_list;

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int cg = wave & 7, s = wave >> 3;
    const int col = 16*cg + l16, nqb = FA256_NC/gqa, jq = col/gqa;
    const int iq0 = blockIdx.x*nqb, iq = iq0 + jq, ih = blockIdx.y*gqa + col % gqa;
    const bool on = iq < n_q;
    const char * kh = k + blockIdx.y*sk2, * vh = v + blockIdx.y*sv2;

    // addresses in the tiles. The chunks of 8 values are mixed so that the lanes of one access hit different banks: K by the cell, V by the dim
    const int ra = moe_row(l16), kc = 16*s + ra, swz = (col >> 1) & 3;
    moe_adr ka[4], va[4];
    int     vs[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        ka[i] = moe_chunk(kc*FA256_D, 2*i, kc & 7, hi);
        va[i] = moe_chunk((128*s + ra)*FA256_NB, 0, i ^ ((ra >> 1) & 3), hi);
    }
    // K/V tile loads: a wave has 8 cells x 64 dims, a thread 16 dims
    const int lc = 8*(wave & 3) + (lane & 7), ld = 64*(wave >> 2) + 16*(lane >> 3);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vs[i] = ld*FA256_NB + ((lc >> 3) ^ i ^ ((ld >> 4) & 3))*8 + (lc & 7);
    }
    const int ks = lc*FA256_D;

    moe_h8 Q[16]; // values 8*hi .. 8*hi + 7 of each group of 16: the other half comes from the other half of the wave at each use
    {
        const float * qp = q + ih*sq2 + (on ? iq : iq0)*sq1 + 8*hi;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 a = ((const float4 *) (qp + 16*i))[0], b = ((const float4 *) (qp + 16*i))[1];
            Q[i] = fa256_h8{ (_Float16) (a.x*scale), (_Float16) (a.y*scale), (_Float16) (a.z*scale), (_Float16) (a.w*scale),
                             (_Float16) (b.x*scale), (_Float16) (b.y*scale), (_Float16) (b.z*scale), (_Float16) (b.w*scale) };
        }
    }
    fa256_f8 acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = fa256_f8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    float kq_max = -1e30f, sum = 0.0f;

#pragma unroll 1
    for (int seg = 0; seg < n_kv; seg += FA256_SEG) {
        const int n_seg = min(FA256_SEG, n_kv - seg), nw = n_seg/32;
        {   // the cells of this segment that a query of the block reads
            const int w = tid & 127, g = tid >> 7;
            uint32_t o = 0;
#pragma unroll
            for (int j = 0; j < FA256_NQ/4; ++j) {
                const int r = 4*g + j;
                uint32_t b = 0;
                if (r < nqb && iq0 + r < n_q && w < nw) {
                    if constexpr (MM == FA256_MASK_NONE) {
                        b = 0xFFFFFFFFu;
                    } else if constexpr (MM == FA256_MASK_BITS) {
                        b = ((const uint32_t *) mask)[(iq0 + r)*sm1 + seg/32 + w];
                    } else {
                        const uint4 * m = (const uint4 *) ((const _Float16 *) mask + (iq0 + r)*sm1 + seg + 32*w);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint4 x = m[i];
                            const uint32_t y[4] = { x.x, x.y, x.z, x.w };
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                b |= (uint32_t) ((y[c] & 0xFFFFu) != 0xFC00u) << (8*i + 2*c);
                                b |= (uint32_t) ((y[c] >> 16)     != 0xFC00u) << (8*i + 2*c + 1);
                            }
                        }
                    }
                }
                bits[r][w] = b;
                o |= b;
            }
            red[w][g] = __builtin_bit_cast(float, o);
        }
        __syncthreads();
        if (tid < 128) {
            const uint4 o = *(const uint4 *) red[tid];
            any[tid] = o.x | o.y | o.z | o.w;
        }
        __syncthreads();
        if (tid < 128) {
            uint32_t b = any[tid];
            int n = 0;
            for (int i = 0; i < tid; ++i) {
                n += __popc(any[i]);
            }
            while (b) {
                list[n++] = (uint16_t) (32*tid + __ffs(b) - 1);
                b &= b - 1;
            }
            if (tid == 127) {
                n_list = n;
            }
        }
        __syncthreads();
        const int nl = n_list;
        if (nl == 0) {
            __syncthreads();
            continue;
        }
        const auto cell = [&](const int i) { return seg + (int) list[i < nl ? i : 0]; };

        uint4 k0, k1;
        fa256_load<Q8>(kh + cell(lc)*sk1, ld, k0, k1);
        *(uint4 *) &tk[ks + (((ld >> 3) + 0) ^ (lc & 7))*8] = k0;
        *(uint4 *) &tk[ks + (((ld >> 3) + 1) ^ (lc & 7))*8] = k1;
#pragma unroll 1
        for (int t = 0; t < nl; t += FA256_NB) {
            uint4 v0, v1;
            fa256_load<Q8>(vh + cell(t + lc)*sv1, ld, v0, v1);
            const bool next = t + FA256_NB < nl;
            if (next) {
                fa256_load<Q8>(kh + cell(t + FA256_NB + lc)*sk1, ld, k0, k1);
            }
            __syncthreads(); // tk is this tile, tv is free

            fa256_f8 d = fa256_f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                d = moe_here(moe_wmma(moe_ldk(&tk[64*(i >> 2)], ka[i & 3]), moe_from_halves(moe_here(Q[i]), hi), d));
            }
            // d[c]: collected cell t + 16*s + 8*hi + c
            const int c0 = t + 16*s + 8*hi;
            float mx = -INFINITY;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                bool live = false;
                if (c0 + c < nl) {
                    const int e = list[c0 + c];
                    live = (bits[jq][e >> 5] >> (e & 31)) & 1;
                    if constexpr (MM == FA256_MASK_F16) {
                        if (live) {
                            d[c] += (float) ((const _Float16 *) mask)[iq*sm1 + seg + e];
                        }
                    }
                }
                d[c] = live ? d[c] : -INFINITY;
                mx = fmaxf(mx, d[c]);
            }
            red[col][2*s + hi] = mx;
            {   // V, transposed: [dim][cell]
                const uint32_t w[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    ((uint16_t *) tv)[vs[(i >> 1) & 3] + i*FA256_NB] = (uint16_t) (w[i >> 1] >> (16*(i & 1)));
                }
            }
            __syncthreads();

            const float4 r = *(const float4 *) red[col];
            mx = fmaxf(kq_max, fmaxf(fmaxf(r.x, r.y), fmaxf(r.z, r.w)));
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
            fa256_h8 wh;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                wh[c] = (_Float16) (expf(d[c] - kq_max)*16384.0f);
                sum += (float) wh[c];
            }
            *(uint4 *) &wgt[col*FA256_NB + ((2*s + hi) ^ swz)*8] = __builtin_bit_cast(uint4, wh);
            if (next) {
                *(uint4 *) &tk[ks + (((ld >> 3) + 0) ^ (lc & 7))*8] = k0;
                *(uint4 *) &tk[ks + (((ld >> 3) + 1) ^ (lc & 7))*8] = k1;
            }
            __syncthreads();

            const moe_hv B0 = moe_ldk(&wgt[col*FA256_NB], 0, swz, hi);
            const moe_hv B1 = moe_ldk(&wgt[col*FA256_NB], 2, swz, hi);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = moe_here(moe_wmma(moe_ldk(&tv[16*FA256_NB*i], va[i & 3]), B0, acc[i]));
                acc[i] = moe_here(moe_wmma(moe_ldk(&tv[16*FA256_NB*i], va[(i & 3) ^ 2]), B1, acc[i]));
            }
        }
        __syncthreads();
    }

    red[col][2*s + hi] = sum;
    __syncthreads();
    const float4 r = *(const float4 *) red[col];
    const float f = 1.0f/(r.x + r.y + r.z + r.w);
    if (on) {
        float * o = dst + (int64_t(iq)*n_head + ih)*FA256_D + 128*s + 8*hi;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const fa256_f8 a = acc[i]*f;
            ((float4 *) (o + 16*i))[0] = make_float4(a[0], a[1], a[2], a[3]);
            ((float4 *) (o + 16*i))[1] = make_float4(a[4], a[5], a[6], a[7]);
        }
    }
#else
    (void) q; (void) k; (void) v; (void) mask; (void) dst; (void) n_q; (void) n_kv; (void) gqa; (void) n_head; (void) scale;
    (void) sq1; (void) sq2; (void) sk1; (void) sk2; (void) sv1; (void) sv2; (void) sm1;
#endif // MOE_FFN_WMMA_DEVICE
}
