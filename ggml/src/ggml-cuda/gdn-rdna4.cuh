// SPDX-License-Identifier: AGPL-3.0-only
// Kernels of gdn-rdna4.cu: the gated delta net recurrence of prompts in chunks of 16 tokens on RDNA4 (head size 128, one gate per head).
//
// The method (a prep kernel that solves each chunk's triangular system, then a scan of the chunks with fp16 matrix instructions and an
// fp32 state, each head split over several blocks) follows Strata, https://github.com/Niko1221/Strata,
// engine/src/prefill/gdn_wmma12.inc (gdn_w12_prep_r9700_kernel, gdn_w12_scan_split_r9700_kernel) at commit 4258c7b21:
//
//   MIT License
//   Copyright (c) 2026 Niko1221 and the Strata contributors
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all
//   copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//   SOFTWARE.
#pragma once

#include "wmma-weights.cuh"

#define GDN12_CK 16   // tokens per chunk
#define GDN12_S  128  // head size
#define GDN12_KP (GDN12_S + 8)  // padded rows in shared memory: the lanes of one access hit different banks
#define GDN12_TP (GDN12_CK + 8)

#ifndef GDN12_NBLK
#define GDN12_NBLK 1 // blocks per head: each has GDN12_S/GDN12_NBLK columns of the state
#endif
#define GDN12_NT (GDN12_S/16/GDN12_NBLK*32)

struct gdn12_args {
    const float * q, * k, * v, * g, * beta;
    int64_t sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3; // head, token, sequence strides in floats
    int H, H_k, T, rq3;
    float scale;
};

static __device__ __forceinline__ moe_h8 gdn12_h8(const float4 a, const float4 b) {
    return moe_h8{ (_Float16) a.x, (_Float16) a.y, (_Float16) a.z, (_Float16) a.w, (_Float16) b.x, (_Float16) b.y, (_Float16) b.z, (_Float16) b.w };
}
static __device__ __forceinline__ moe_h8 gdn12_ld_f32(const float * p) {
    return gdn12_h8(((const float4 *) p)[0], ((const float4 *) p)[1]);
}
// the result of a product is the second operand of the next one: only a conversion
#ifdef MOE_FFN_WMMA_DEVICE
static __device__ __forceinline__ moe_hv gdn12_b(const moe_f8 x, const int hi) {
    moe_h8 r;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        r[i] = (_Float16) x[i];
    }
    return moe_from_halves(r, hi);
}
// 16 values of k from shared memory
static __device__ __forceinline__ moe_hv gdn12_ldk(const _Float16 * p, const int hi) { return moe_ldk(p, 0, 0, hi); }
#endif

// tp[seq][chunk][head]: T = (I + A)^-1 with A[t][i] = beta_t exp(g_i+1 + .. + g_t) k_t.k_i (i < t), and P[t][i] = exp(..) q_t.k_i (i <= t)
// blockIdx.x: k head, blockIdx.y: 4 chunks (one per wave), blockIdx.z: sequence
static __global__ void __launch_bounds__(128) gdn12_prep_kernel(const gdn12_args a, _Float16 * __restrict__ tp) {
#ifdef MOE_FFN_WMMA_DEVICE
    __shared__ float sa[4][GDN12_CK*GDN12_CK], sg[4][GDN12_CK], sb[4][GDN12_CK];
    const int qh = blockIdx.x, sq = blockIdx.z, w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int nch = (a.T + GDN12_CK - 1)/GDN12_CK, ch = blockIdx.y*4 + w, t0 = ch*GDN12_CK;
    const bool live = ch < nch, ok = live && t0 + c < a.T;
    const int64_t row = (sq/a.rq3)*a.sq3 + (ok ? t0 + c : 0)*a.sq2 + qh*a.sq1;
    moe_f8 kk = { 0, 0, 0, 0, 0, 0, 0, 0 }, qk = kk;
    const moe_h8 zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
    for (int j = 0; j < GDN12_S/16; ++j) {
        const moe_hv ka = moe_from_halves(ok ? gdn12_ld_f32(a.k + row + 16*j + 8*hi) : zero, hi);
        const moe_hv qa = moe_from_halves(ok ? gdn12_ld_f32(a.q + row + 16*j + 8*hi) : zero, hi);
        kk = moe_wmma(ka, ka, kk);
        qk = moe_wmma(qa, ka, qk);
    }
    for (int vh = qh; vh < a.H; vh += a.H_k) {
        if (l < GDN12_CK) {
            const int64_t gb = sq*a.sb3 + (ok ? t0 + l : 0)*a.sb2 + vh*a.sb1;
            float g = ok ? a.g[gb] : 0.0f;
#pragma unroll
            for (int o = 1; o < GDN12_CK; o <<= 1) {
                const float u = __shfl_up(g, o, GDN12_CK);
                if (l >= o) {
                    g += u;
                }
            }
            sg[w][l] = g;
            sb[w][l] = ok ? a.beta[gb] : 0.0f;
        }
        __syncthreads();
        _Float16 * out = tp + ((int64_t(sq)*nch + (live ? ch : 0))*a.H + vh)*(2*GDN12_CK*GDN12_CK);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int   t  = moe_result_row(v, hi); // lane c holds row c of A here
            const float eg = expf(sg[w][t] - sg[w][c]);
            sa[w][t*GDN12_CK + c] = c < t ? sb[w][t]*eg*kk[v] : 0.0f;
            if (live) {
                out[GDN12_CK*GDN12_CK + t*GDN12_CK + c] = (_Float16) (c <= t ? eg*qk[v] : 0.0f);
            }
        }
        __syncthreads();
        if (l < GDN12_CK) { // column c of T by forward substitution
            float tc[GDN12_CK];
#pragma unroll
            for (int t = 0; t < GDN12_CK; ++t) {
                float x = t == c ? 1.0f : 0.0f;
#pragma unroll
                for (int k = 0; k < t; ++k) {
                    x -= sa[w][t*GDN12_CK + k]*tc[k];
                }
                tc[t] = x;
                if (live) {
                    out[t*GDN12_CK + c] = (_Float16) x;
                }
            }
        }
        __syncthreads();
    }
#else
    (void) a; (void) tp;
#endif // MOE_FFN_WMMA_DEVICE
}

// state: [row, column, head, sequence]; dst: [column, head, token, sequence]
// blockIdx.x: head, blockIdx.y: group of columns, blockIdx.z: sequence
static __global__ void __launch_bounds__(GDN12_NT, 2) gdn12_scan_kernel(
        const gdn12_args a, const _Float16 * __restrict__ tp, const float * state_in, float * state_out, float * __restrict__ dst) {
#ifdef MOE_FFN_WMMA_DEVICE
    constexpr int COLS = GDN12_S/GDN12_NBLK;
    constexpr int NR   = GDN12_CK*GDN12_S/8/GDN12_NT; // groups of 8 values of k and of q per thread
    constexpr int NV   = GDN12_CK*COLS/4/GDN12_NT;    // groups of 4 values of v per thread
    static_assert(NR*GDN12_NT*8 == GDN12_CK*GDN12_S && NV*GDN12_NT*4 == GDN12_CK*COLS, "bad split");
    // two sets: a chunk is staged while the waves of the block still read the one before it, one barrier per chunk
    struct stage {
        _Float16 k[GDN12_CK*GDN12_KP], q[GDN12_CK*GDN12_KP], kt[GDN12_S*GDN12_TP], tp[2*GDN12_CK*GDN12_CK];
        float    v[GDN12_CK*(COLS + 4)], eg[GDN12_CK], de[GDN12_CK], b[GDN12_CK];
    };
    __shared__ __align__(16) stage st[2];

    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, c = l & 15, hi = l >> 4, ca = moe_row(c);
    const int vh = blockIdx.x, qh = vh % a.H_k, sq = blockIdx.z, col0 = blockIdx.y*COLS, lcol = 16*w + c, col = col0 + lcol;
    const int nch = (a.T + GDN12_CK - 1)/GDN12_CK;
    const int64_t off_s = ((int64_t(sq)*a.H + vh)*GDN12_S + col)*GDN12_S;

    moe_f8 s[GDN12_S/16];
#pragma unroll
    for (int j = 0; j < GDN12_S/16; ++j) {
        const float4 x = ((const float4 *) (state_in + off_s + 16*j + 8*hi))[0], y = ((const float4 *) (state_in + off_s + 16*j + 8*hi))[1];
        s[j] = moe_f8{ x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w };
    }

    const float * qp = a.q + (sq/a.rq3)*a.sq3 + qh*a.sq1, * kp = a.k + (sq/a.rq3)*a.sq3 + qh*a.sq1;
    const float * vp = a.v + sq*a.sv3 + vh*a.sv1 + col0;
    moe_h8 nk[NR], nq[NR];
    float4 nv[NV];
    uint32_t ntp[256/GDN12_NT > 0 ? 256/GDN12_NT : 1];
    constexpr int NTP = 256/GDN12_NT; // pairs of T and P per thread
    float ng = 0.0f, nb = 0.0f;
    const auto load = [&](const int t0) {
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int i = tid + r*GDN12_NT, t = min(t0 + (i >> 4), a.T - 1), o = (i & 15)*8;
            nk[r] = gdn12_ld_f32(kp + t*a.sq2 + o);
            nq[r] = gdn12_ld_f32(qp + t*a.sq2 + o);
        }
#pragma unroll
        for (int r = 0; r < NV; ++r) {
            const int i = tid + r*GDN12_NT, t = min(t0 + i/(COLS/4), a.T - 1), o = (i % (COLS/4))*4;
            nv[r] = *(const float4 *) (vp + t*a.sv2 + o);
        }
        const uint32_t * p = (const uint32_t *) (tp + ((int64_t(sq)*nch + t0/GDN12_CK)*a.H + vh)*(2*GDN12_CK*GDN12_CK));
#pragma unroll
        for (int r = 0; r < NTP; ++r) {
            ntp[r] = p[tid + r*GDN12_NT];
        }
        if (tid < GDN12_CK) {
            const bool    ok = t0 + tid < a.T;
            const int64_t gb = sq*a.sb3 + (ok ? t0 + tid : 0)*a.sb2 + vh*a.sb1;
            ng = ok ? a.g[gb] : 0.0f; // past the end: gate 0, beta 0
            nb = ok ? a.beta[gb] : 0.0f;
        }
    };
    const auto put = [&](stage & x) {
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int i = tid + r*GDN12_NT, t = i >> 4, o = (i & 15)*8;
            *(uint4 *) &x.k[t*GDN12_KP + o] = __builtin_bit_cast(uint4, nk[r]);
            *(uint4 *) &x.q[t*GDN12_KP + o] = __builtin_bit_cast(uint4, nq[r]);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                x.kt[(o + e)*GDN12_TP + t] = nk[r][e];
            }
        }
#pragma unroll
        for (int r = 0; r < NV; ++r) {
            const int i = tid + r*GDN12_NT;
            *(float4 *) &x.v[(i/(COLS/4))*(COLS + 4) + (i % (COLS/4))*4] = nv[r];
        }
#pragma unroll
        for (int r = 0; r < NTP; ++r) {
            ((uint32_t *) x.tp)[tid + r*GDN12_NT] = ntp[r];
        }
        if (tid < GDN12_CK) {
            float g = ng;
#pragma unroll
            for (int o = 1; o < GDN12_CK; o <<= 1) {
                const float u = __shfl_up(g, o, GDN12_CK);
                if (l >= o) {
                    g += u;
                }
            }
            const float gl = __shfl(g, GDN12_CK - 1, GDN12_CK);
            x.eg[tid] = expf(g);
            x.de[tid] = expf(gl - g);
            x.b [tid] = nb;
        }
    };

    load(0);
#pragma unroll 1
    for (int ch = 0; ch < nch; ++ch) {
        const int t0 = ch*GDN12_CK;
        stage & x = st[ch & 1];
        put(x);
        if (ch + 1 < nch) {
            load(t0 + GDN12_CK);
        }
        __syncthreads();

        moe_f8 xs = { 0, 0, 0, 0, 0, 0, 0, 0 }, qs = xs, y, o, dd; // K S0 and Q S0: rows = tokens, columns of this wave
#pragma unroll
        for (int j = 0; j < GDN12_S/16; ++j) {
            const moe_hv b = gdn12_b(s[j], hi);
            xs = moe_wmma(gdn12_ldk(&x.k[ca*GDN12_KP + 16*j], hi), b, xs);
            qs = moe_wmma(gdn12_ldk(&x.q[ca*GDN12_KP + 16*j], hi), b, qs);
        }
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 8*hi + v;
            y[v] = x.b[t]*(x.v[t*(COLS + 4) + lcol] - x.eg[t]*xs[v]);
            o[v] = x.eg[t]*qs[v];
        }
        const moe_f8 zero = { 0, 0, 0, 0, 0, 0, 0, 0 };
        const moe_f8 d = moe_wmma(gdn12_ldk(&x.tp[ca*GDN12_CK], hi), gdn12_b(y, hi), zero);
        o = moe_wmma(gdn12_ldk(&x.tp[GDN12_CK*GDN12_CK + ca*GDN12_CK], hi), gdn12_b(d, hi), o);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 8*hi + v;
            dd[v] = x.de[t]*d[v];
            if (t0 + t < a.T) {
                dst[((int64_t(sq)*a.T + t0 + t)*a.H + vh)*GDN12_S + col] = o[v]*a.scale;
            }
        }
        const moe_hv db = gdn12_b(dd, hi);
        const float  eg = x.eg[GDN12_CK - 1];
#pragma unroll
        for (int j = 0; j < GDN12_S/16; ++j) {
            s[j] = moe_wmma(gdn12_ldk(&x.kt[(16*j + ca)*GDN12_TP], hi), db, s[j]*eg);
        }
    }

    // the input state may be the output state: every thread has read its values before
#pragma unroll
    for (int j = 0; j < GDN12_S/16; ++j) {
        float4 * p = (float4 *) (state_out + off_s + 16*j + 8*hi);
        p[0] = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
        p[1] = make_float4(s[j][4], s[j][5], s[j][6], s[j][7]);
    }
#else
    (void) a; (void) tp; (void) state_in; (void) state_out; (void) dst;
#endif // MOE_FFN_WMMA_DEVICE
}
