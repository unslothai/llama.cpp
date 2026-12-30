// SPDX-License-Identifier: AGPL-3.0-only
// Kernels of moe-ffn-wmma.cu: the routed feed-forward block of a MoE model on RDNA4 with fp16 cooperative matrix instructions.
//
// The tile layout (128 weight rows x 128 token rows, 64 values of K per stage, activations staged in halves, swizzled shared memory,
// gate and up rows interleaved so that one block has both factors of the SwiGLU product) follows Strata,
// https://github.com/Niko1221/Strata, engine/src/prefill/moe_h12p_r9700.inc (native_h12p_bk32_kernel) at commit 4258c7b21:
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

#define MOE_FFN_BM 128 // weight rows per block
#define MOE_FFN_BN 128 // token rows per block
#define MOE_FFN_NTHREADS 256

// the block of Inkling 2 (GGML_HIP_MOE_FFN_SITU): the activation is (s1*tanh(s0*gate + b0) + b1)*sigmoid(gate)*(s3*tanh(s2*up + b2) + b3)
struct moe_ffn_situ {
    const float * w_scale; // one factor per expert or null
    float s[4], b[4];
};

// One block: up to 128 token rows of one expert x 128 weight rows.
// GU: gate and up at once, 64 output columns, out[row][64*blockIdx.x + c] = silu(gate)*up; else down, 128 output columns.
// SITU: one moe_ffn_situ or nothing. Without it the kernel has no argument and no instruction more (the registers of these kernels are few).
// act: fp16 [K] rows, read through rows_in (GU) or in the compact order of the tiles (down); out: fp16 [M] rows in the compact order.
template <ggml_type T, bool GU, typename... SITU>
static __global__ void __launch_bounds__(MOE_FFN_NTHREADS, 2) moe_ffn_wmma_kernel(
        const uint8_t * __restrict__ w0, const uint8_t * __restrict__ w1, const int64_t expert_bytes, const int64_t row_bytes,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tiles, const int32_t * __restrict__ rows_in,
        const _Float16 * __restrict__ act, _Float16 * __restrict__ out, const int K, const int M, const SITU... situ) {
#ifdef MOE_FFN_WMMA_DEVICE
    __shared__ __align__(16) _Float16 wt[MOE_FFN_BM][64];
    __shared__ __align__(16) _Float16 bt[MOE_FFN_BN][32];

    const ggml_cuda_mm_id_tile_spec tile = tiles[blockIdx.y];
    const int nrows = tile.col_high - tile.col_low;
    if (tile.expert < 0 || nrows <= 0) {
        return;
    }

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    const int r = tid >> 1, uj = tid & 1; // row of this thread in both tiles, half of a stage
    const int fb = blockIdx.x;
    const uint8_t * wrow = GU ?
        ((r & 1) ? w1 : w0) + tile.expert*expert_bytes + int64_t(fb*(MOE_FFN_BM/2) + (r >> 1))*row_bytes :
        w0 + tile.expert*expert_bytes + int64_t(fb*MOE_FFN_BM + r)*row_bytes;
    const bool b_on = r < nrows;
    const uint4 * b_src = (const uint4 *) (act + int64_t(!b_on ? 0 : GU ? rows_in[tile.col_low + r] : tile.col_low + r)*K) + 2*uj;

    const int swz_w = r & 7, swz_b = (r >> 1) & 3, swz_wl = moe_row(l16) & 7, swz_bl = (l16 >> 1) & 3;
    const int ar = 32*wm + moe_row(l16), br = 64*wn + l16;
    const int n_nt = min(4, max(0, (nrows - 64*wn + 15) >> 4)); // token tiles of 16 rows that this wave has to compute

    moe_f8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = moe_f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const auto put_w = [&](const moe_unit<T> & u, const int b) {
        uint32_t o[16];
        u.decode(b, o);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            *(uint4 *) &wt[r][((4*uj + i) ^ swz_w)*8] = make_uint4(o[4*i], o[4*i + 1], o[4*i + 2], o[4*i + 3]);
        }
    };
    const auto put_b = [&](const uint4 a, const uint4 b) {
        *(uint4 *) &bt[r][((2*uj + 0) ^ swz_b)*8] = a;
        *(uint4 *) &bt[r][((2*uj + 1) ^ swz_b)*8] = b;
    };
    const auto half_stage = [&](const int h) {
        if (n_nt == 0) {
            return;
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const moe_hv A0 = moe_ldk(wt[ar],      4*h + 2*q, swz_wl, hi);
            const moe_hv A1 = moe_ldk(wt[ar + 16], 4*h + 2*q, swz_wl, hi);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < n_nt) {
                    const moe_hv B = moe_ldk(bt[br + 16*j], 2*q, swz_bl, hi);
                    acc[0][j] = moe_wmma(A0, B, acc[0][j]);
                    acc[1][j] = moe_wmma(A1, B, acc[1][j]);
                }
            }
        }
    };

    const int ns = K/64;
    moe_unit<T> u;
    u.load(wrow, uj);
    const uint4 zero = make_uint4(0, 0, 0, 0);
    uint4 b0 = b_on ? b_src[0] : zero, b1 = b_on ? b_src[1] : zero;
    put_w(u, uj);
    put_b(b0, b1);
    if (ns > 1) {
        u.load(wrow, 2 + uj);
    }
#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        const uint4 b2 = b_on ? b_src[8*s + 4] : zero, b3 = b_on ? b_src[8*s + 5] : zero;
        __syncthreads();
        half_stage(0);
        __syncthreads();
        put_b(b2, b3);
        const bool next = s + 1 < ns;
        if (next && b_on) {
            b0 = b_src[8*(s + 1)];
            b1 = b_src[8*(s + 1) + 1];
        }
        __syncthreads();
        half_stage(1);
        if (next) {
            __syncthreads();
            put_w(u, 2*(s + 1) + uj);
            put_b(b0, b1);
            if (s + 2 < ns) {
                u.load(wrow, 2*(s + 2) + uj);
            }
        }
    }

    float f_out = 1.0f/(T == GGML_TYPE_NVFP4 ? MOE_FFN_WSCALE_FP4 : MOE_FFN_WSCALE);
    if constexpr (sizeof...(SITU) > 0) {
        const float * w_scale = (situ, ...).w_scale;
        f_out *= w_scale ? w_scale[tile.expert] : 1.0f;
    }
    // acc[i][j][v]: weight row 32*wm + 16*i + 8*hi + v, token row 64*wn + 16*j + l16
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = 64*wn + 16*j + l16;
            if (j >= n_nt || t >= nrows) {
                continue;
            }
            const moe_f8 a = acc[i][j] * f_out;
            _Float16 * o = out + int64_t(tile.col_low + t)*M;
            if constexpr (GU) {
                float v[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if constexpr (sizeof...(SITU) > 0) {
                        const moe_ffn_situ & p = (situ, ...);
                        const float g = (p.s[1]*tanhf(p.s[0]*a[2*c] + p.b[0]) + p.b[1])/(1.0f + expf(-a[2*c]));
                        v[c] = moe_clamp16(g*(p.s[3]*tanhf(p.s[2]*a[2*c + 1] + p.b[2]) + p.b[3]));
                    } else {
                        v[c] = moe_clamp16(a[2*c]/(1.0f + expf(-a[2*c]))*a[2*c + 1]);
                    }
                }
                *(uint2 *) (o + 64*fb + 16*wm + 8*i + 4*hi) = make_uint2(moe_pack(v[0], v[1]), moe_pack(v[2], v[3]));
            } else {
                *(uint4 *) (o + 128*fb + 32*wm + 16*i + 8*hi) = make_uint4(
                    moe_pack(moe_clamp16(a[0]), moe_clamp16(a[1])), moe_pack(moe_clamp16(a[2]), moe_clamp16(a[3])),
                    moe_pack(moe_clamp16(a[4]), moe_clamp16(a[5])), moe_pack(moe_clamp16(a[6]), moe_clamp16(a[7])));
            }
        }
    }
#else
    (void) w0; (void) w1; (void) expert_bytes; (void) row_bytes; (void) tiles; (void) rows_in; (void) act; (void) out; (void) K; (void) M;
    ((void) situ, ...);
#endif // MOE_FFN_WMMA_DEVICE
}

// f32 rows -> fp16 rows, packed
static __global__ void moe_ffn_f16_kernel(const float * __restrict__ x, _Float16 * __restrict__ y, const int64_t n4) {
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x; i < n4; i += int64_t(gridDim.x)*blockDim.x) {
        const float4 v = ((const float4 *) x)[i];
        ((uint2 *) y)[i] = make_uint2(moe_pack(moe_clamp16(v.x), moe_clamp16(v.y)), moe_pack(moe_clamp16(v.z), moe_clamp16(v.w)));
    }
}

// dst[token] = sum over the used experts of weight * row of the down product; inv: token slot -> compact row (negative: skipped slot)
static __global__ void moe_ffn_sum_kernel(
        const _Float16 * __restrict__ d, const int32_t * __restrict__ inv, const float * __restrict__ w, float * __restrict__ dst,
        const int M, const int n_used, const int64_t dst_stride) {
    const int64_t t = blockIdx.x;
    const int     c = threadIdx.x*4 + blockIdx.y*blockDim.x*4;
    if (c >= M) {
        return;
    }
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < n_used; ++k) {
        const int32_t i = inv[t*n_used + k];
        if (i < 0) {
            continue;
        }
        const float   f = w[t*n_used + k];
        const uint2   v = *(const uint2 *) (d + int64_t(i)*M + c);
        const moe_h2  a = __builtin_bit_cast(moe_h2, v.x), b = __builtin_bit_cast(moe_h2, v.y);
        s.x += (float) a.x*f;
        s.y += (float) a.y*f;
        s.z += (float) b.x*f;
        s.w += (float) b.y*f;
    }
    *(float4 *) (dst + t*dst_stride + c) = s;
}

// token slot -> compact row; a skipped slot (id -1) gets -1
static __global__ void moe_ffn_inv_kernel(const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ ids, int32_t * __restrict__ inv,
        const int n, const int n_used, const int si1) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int32_t s = ids_dst[i];
    if (s >= 0 && s < n) {
        inv[s] = ids[int64_t(s/n_used)*si1 + s % n_used] >= 0 ? i : -1;
    }
}
