// SPDX-License-Identifier: AGPL-3.0-only
// RDNA3, RDNA3.5 and RDNA4: prompt attention with a relative bias (GGML_OP_FLASH_ATTN_EXT_BANDED), heads of size 128, F16 K/V, fp16 matrix
// instructions, every sum in fp32.
//
// One block owns up to 128 Q columns: one Q head x 128 queries, or all Q heads of one K/V head x 128/heads queries. It works on tiles of 64 cells and skips the tiles that
// none of its queries reads, so a sliding window costs its own length and not the length of the cache. Tiles that every query reads and that
// are past the bias of every query need neither the mask nor the bias (fa128_map finds both kinds).
// 16 waves = 8 groups of 16 columns x 2:
//   K*Q:  each wave has 32 of the 64 cells and the whole head (Q: 32 registers),
//   V*KQ: each wave has all 64 cells and half of the head (fp32 sum: 32 registers).
#pragma once

#include "wmma-weights.cuh"

#define FA128_NT 512  // threads per block
#define FA128_NC 128  // Q columns per block
#define FA128_NB 64   // cells per tile
#define FA128_D  128
#define FA128_MW 512  // most words of the tile map: 32 tiles each, 1M cells
#define FA128_ONE 16384.0f // 2^14, the weight of the largest value: the normal range of fp16 then reaches down to 2^-28 of it

// at most 192 vector registers: two blocks (32 waves) then fit on the 4 x 1,536 registers of a workgroup processor
#ifdef __AMDGCN__
#define FA128_VGPRS __attribute__((amdgpu_num_vgpr(192)))
#else
#define FA128_VGPRS
#endif

struct fa128_args {
    const float    * q;     // [128, n_q, n_head]
    const _Float16 * k;     // [128, n_kv, n_head_kv]
    const _Float16 * v;
    const _Float16 * mask;  // [n_kv, n_q] or null
    const float    * rel;   // [extent, n_head, n_q]: bias of query q at distance d
    const float    * sinks; // [n_head, n_q] or null: logit of an entry with the value 0
    const int32_t  * k_pos; // [n_kv, rows] or null: position of each cell, negative = none
    const int32_t  * q_pos; // [n_q]
    const int32_t  * q_seq; // [n_q] or null: row of k_pos of each query
    const uint4    * map;   // [nw, blocks of queries], see fa128_map
    float          * dst;   // [128, n_head, n_q]
    int     n_q, n_kv, gqa, n_head, extent, causal, nw;
    float   scale;     // gqa: Q heads per K/V head, a block computes all of them
    int64_t sq1, sq2, sk1, sk2, sv1, sv2, sm1, sr1, sr2, ss1, sp1; // strides in values
};

// distance of query iq to cell c, -1 for a cell without a position
template <bool POS>
static __device__ __forceinline__ int fa128_dist(const fa128_args & a, const int32_t * kp, const int qp, const int iq, const int c) {
    if constexpr (POS) {
        const int key = kp[c];
        return key < 0 ? -1 : qp - key;
    } else {
        return iq + a.n_kv - a.n_q - c;
    }
}

// The tiles of each block of queries, one bit per tile:
//   x: some query reads a cell of it
//   y: it needs the mask or the bias: some query does not read all of its cells, or is within the extent of the bias
//   z: it is read cell by cell: past the end of the cache, or the distance does not fall by one from cell to cell
// blockIdx.x: word (32 tiles), blockIdx.y: block of queries; a thread has 8 cells
template <bool MASK, bool POS>
static __global__ void __launch_bounds__(256) fa128_map(const fa128_args a, uint4 * __restrict__ map) {
    __shared__ uint32_t bits[3];
    const int tid = threadIdx.x, c0 = 32*FA128_NB*blockIdx.x + 8*tid, c1 = c0 & ~(FA128_NB - 1);
    const int nqb = FA128_NC/a.gqa, iq0 = blockIdx.y*nqb, n = min(nqb, a.n_q - iq0);
    if (tid < 3) {
        bits[tid] = 0;
    }
    __syncthreads();
    bool x = false, y = c0 + 8 > a.n_kv, z = y;
    for (int i = 0; i < n && c0 < a.n_kv; ++i) {
        const int iq = iq0 + i;
        const int32_t * kp = POS ? a.k_pos + (a.q_seq ? a.q_seq[iq]*a.sp1 : 0) : nullptr;
        const int       qp = POS ? a.q_pos[iq] : 0;
        const int     d0 = fa128_dist<POS>(a, kp, qp, iq, c1) - (c0 - c1);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c0 + c < a.n_kv) {
                const int dist = fa128_dist<POS>(a, kp, qp, iq, c0 + c);
                const uint16_t h = MASK ? ((const uint16_t *) a.mask)[iq*a.sm1 + c0 + c] : 0;
                const bool vis = MASK ? h != 0xFC00 : !a.causal || dist >= 0;
                x |= vis;
                y |= !vis || h != 0 || (dist >= 0 && dist < a.extent);
                z |= dist != d0 - c;
            }
        }
    }
    if (x) {
        atomicOr(&bits[0], 1u << (tid >> 3));
    }
    if (y) {
        atomicOr(&bits[1], 1u << (tid >> 3));
    }
    if (z) {
        atomicOr(&bits[2], 1u << (tid >> 3));
    }
    __syncthreads();
    if (tid == 0) {
        map[(int64_t) blockIdx.y*a.nw + blockIdx.x] = make_uint4(bits[0], bits[1], bits[2], 0);
    }
}

#ifdef MOE_FFN_WMMA_DEVICE
// low 3 bits of the lane that holds row r of a tile: the chunks of 8 values of a row are mixed with it, so that the lanes of one access hit
// different banks
static __device__ __forceinline__ constexpr int fa128_swz(const int r) {
#ifdef MOE_FFN_WMMA_GFX11
    return (((r & 7) << 1) | (r >> 3)) & 7;
#else
    return r & 7;
#endif
}
static __device__ __forceinline__ float fa128_exp2(const float x) { return __builtin_amdgcn_exp2f(x); } // 0 for -inf
// sum + the 8 values
static __device__ __forceinline__ float fa128_sum(const moe_h8 v, float sum) {
    const uint4 p = __builtin_bit_cast(uint4, v);
    const uint32_t w[4] = { p.x, p.y, p.z, p.w };
    const moe_h2 one = { (_Float16) 1.0f, (_Float16) 1.0f };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sum = __builtin_amdgcn_fdot2(__builtin_bit_cast(moe_h2, w[i]), one, sum, false);
    }
    return sum;
}
#endif // MOE_FFN_WMMA_DEVICE

// blockIdx.x: block of queries, blockIdx.y: group of Q heads
template <bool MASK, bool POS>
static __global__ void __launch_bounds__(FA128_NT, 2) FA128_VGPRS fa128_kernel(const fa128_args a) {
#ifdef MOE_FFN_WMMA_DEVICE
    __shared__ __align__(16) _Float16 tk[FA128_NB*FA128_D];   // [cell][dim]
    __shared__ __align__(16) _Float16 tv[FA128_D*FA128_NB];   // [dim][cell]
    __shared__ __align__(16) _Float16 wgt[FA128_NC*FA128_NB]; // [column][cell]
    __shared__ __align__(16) float    red[FA128_NC][4];
    __shared__ __align__(16) uint4    map[FA128_MW];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int cg = wave & 7, s = wave >> 3;
    const int col = 16*cg + l16, nqb = FA128_NC/a.gqa, jq = col/a.gqa;
    const int iq0 = blockIdx.x*nqb, ih = blockIdx.y*a.gqa + col % a.gqa, ihk = blockIdx.y;
    const bool on = jq < nqb && iq0 + jq < a.n_q;
    const int iq = on ? iq0 + jq : iq0;
    const _Float16 * kh = a.k + ihk*a.sk2, * vh = a.v + ihk*a.sv2;
    const float    * rp = a.rel + ih*a.sr1 + iq*a.sr2;
    const int32_t  * kp = POS ? a.k_pos + (a.q_seq ? a.q_seq[iq]*a.sp1 : 0) : nullptr;
    const int        qp = POS ? a.q_pos[iq] : 0;
    const int n_kt = (a.n_kv + FA128_NB - 1)/FA128_NB;

    // addresses in the tiles
    const int ra = moe_row(l16), rs = fa128_swz(ra), cs = l16 & 7;
    moe_adr ka[4], va[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        ka[i] = moe_chunk((32*s + ra)*FA128_D,  2*i, rs, hi);
        va[i] = moe_chunk((64*s + ra)*FA128_NB, 2*i, rs, hi);
    }
    // K/V tile loads: a wave has 8 cells x 64 dims, a thread 16 dims
    const int lc = 8*(wave & 7) + (lane & 7), ld = 64*(wave >> 3) + 16*(lane >> 3), ks = fa128_swz(lc & 15);
    const auto load = [&](const _Float16 * h, const int64_t s1, const int t, uint4 & x0, uint4 & x1) {
        const _Float16 * p = h + min(t*FA128_NB + lc, a.n_kv - 1)*s1 + ld;
        x0 = ((const uint4 *) p)[0];
        x1 = ((const uint4 *) p)[1];
    };
    const auto store_k = [&](const uint4 x0, const uint4 x1) {
        *(uint4 *) &tk[lc*FA128_D + (((ld >> 3) + 0) ^ ks)*8] = x0;
        *(uint4 *) &tk[lc*FA128_D + (((ld >> 3) + 1) ^ ks)*8] = x1;
    };

    moe_h8 Q[8]; // values 8*hi .. 8*hi + 7 of each group of 16: the other half comes from the other half of the wave at each use
    {
        const float * p = a.q + ih*a.sq2 + iq*a.sq1 + 8*hi;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 x = ((const float4 *) (p + 16*i))[0], y = ((const float4 *) (p + 16*i))[1];
            Q[i] = moe_h8{ (_Float16) (x.x*a.scale), (_Float16) (x.y*a.scale), (_Float16) (x.z*a.scale), (_Float16) (x.w*a.scale),
                           (_Float16) (y.x*a.scale), (_Float16) (y.y*a.scale), (_Float16) (y.z*a.scale), (_Float16) (y.w*a.scale) };
        }
    }
    moe_f8 acc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[i] = moe_f8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    // the sink has the value 0: it only counts in the sum of the weights
    float kq_max = a.sinks ? a.sinks[iq*a.ss1 + ih] : -1e30f;
    float sum    = a.sinks && s == 0 && hi == 0 ? FA128_ONE : 0.0f;

    for (int i = tid; i < a.nw; i += FA128_NT) {
        map[i] = a.map[(int64_t) blockIdx.x*a.nw + i];
    }
    __syncthreads();
    const auto next = [&](int t) { // the first tile from t on that a query of the block reads
        while (t < n_kt) {
            const uint32_t b = map[t >> 5].x >> (t & 31);
            if (b) {
                return t + __ffs(b) - 1;
            }
            t = (t | 31) + 1;
        }
        return n_kt;
    };

    int t = next(0);
    uint4 k0 = make_uint4(0, 0, 0, 0), k1 = k0;
    if (t < n_kt) {
        load(kh, a.sk1, t, k0, k1);
        store_k(k0, k1);
    }
#pragma unroll 1
    while (t < n_kt) {
        const int tn = next(t + 1);
        uint4 v0, v1;
        load(vh, a.sv1, t, v0, v1);
        if (tn < n_kt) {
            load(kh, a.sk1, tn, k0, k1);
        }
        __syncthreads(); // tk is this tile, tv is free

        moe_f8 d[2] = { {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0} };
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const moe_hv b = moe_from_halves(moe_here(Q[i]), hi);
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                d[g] = moe_here(moe_wmma(moe_ldk(&tk[16*g*FA128_D + 64*(i >> 2)], ka[i & 3]), b, d[g]));
            }
        }
        // d[g][c]: cell 32*s + 16*g + 8*hi + c of the tile
        const uint32_t tb = 1u << (t & 31);
        if (map[t >> 5].z & tb & map[t >> 5].y) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int g = j >> 3, c = j & 7, cell = t*FA128_NB + 32*s + 16*g + 8*hi + c;
                float x = -INFINITY;
                if (cell < a.n_kv) {
                    const int dist = fa128_dist<POS>(a, kp, qp, iq, cell);
                    x = MASK ? (float) a.mask[iq*a.sm1 + cell] : a.causal && dist < 0 ? -INFINITY : 0.0f;
                    if (dist >= 0 && dist < a.extent) {
                        x += rp[dist];
                    }
                }
                d[g][c] = moe_here(d[g][c] + x);
            }
        } else if (map[t >> 5].y & tb) {
            const int d0 = fa128_dist<POS>(a, kp, qp, iq, t*FA128_NB) - 32*s - 8*hi;
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int dg = d0 - 16*g; // distance of c = 0
                if (dg >= 7 && dg < a.extent) {
                    float r[8];
                    memcpy(r, rp + dg - 7, sizeof(r));
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        d[g][c] += r[7 - c];
                    }
                } else if (dg >= 0 && dg < a.extent + 7) {
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        if (dg - c >= 0 && dg - c < a.extent) {
                            d[g][c] += rp[dg - c];
                        }
                    }
                }
                if constexpr (MASK) {
                    const moe_h8 m = moe_ld8(a.mask + iq*a.sm1 + t*FA128_NB + 32*s + 16*g + 8*hi);
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        d[g][c] += (float) m[c];
                    }
                } else if (a.causal) {
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        d[g][c] = c <= dg ? d[g][c] : -INFINITY;
                    }
                }
            }
        }
        float mx = -INFINITY;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            mx = fmaxf(mx, fmaxf(d[0][c], d[1][c]));
        }
        red[col][2*s + hi] = mx;
        {   // V, transposed: [dim][cell]
            const uint32_t w[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                ((uint16_t *) tv)[(ld + i)*FA128_NB + ((lc >> 3) ^ fa128_swz(i))*8 + (lc & 7)] = (uint16_t) (w[i >> 1] >> (16*(i & 1)));
            }
        }
        __syncthreads();

        const float4 r = *(const float4 *) red[col];
        mx = fmaxf(kq_max, fmaxf(fmaxf(r.x, r.y), fmaxf(r.z, r.w)));
        if (mx != kq_max) {
            const float f = fa128_exp2((kq_max - mx)*1.44269504f);
            kq_max = mx;
            sum *= f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i] *= f;
            }
        }
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            moe_h8 wh;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                wh[c] = (_Float16) fa128_exp2((d[g][c] - kq_max)*1.44269504f + 14.0f);
            }
            sum = fa128_sum(wh, sum);
            *(uint4 *) &wgt[col*FA128_NB + ((4*s + 2*g + hi) ^ cs)*8] = __builtin_bit_cast(uint4, wh);
        }
        if (tn < n_kt) {
            store_k(k0, k1);
        }
        __syncthreads();

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const moe_hv b = moe_here(moe_ldk(&wgt[col*FA128_NB], 2*j, cs, hi));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i] = moe_here(moe_wmma(moe_ldk(&tv[16*FA128_NB*i], va[j]), b, acc[i]));
            }
        }
        t = tn;
    }

    red[col][2*s + hi] = sum;
    __syncthreads();
    const float4 r = *(const float4 *) red[col];
    const float  n = r.x + r.y + r.z + r.w, f = n > 0.0f ? 1.0f/n : 0.0f;
    if (on) {
        float * o = a.dst + ((int64_t) iq*a.n_head + ih)*FA128_D + 64*s + 8*hi;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const moe_f8 x = acc[i]*f;
            ((float4 *) (o + 16*i))[0] = make_float4(x[0], x[1], x[2], x[3]);
            ((float4 *) (o + 16*i))[1] = make_float4(x[4], x[5], x[6], x[7]);
        }
    }
#else
    (void) a;
#endif // MOE_FFN_WMMA_DEVICE
}
