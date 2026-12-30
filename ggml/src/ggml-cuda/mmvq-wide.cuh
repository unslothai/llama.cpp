// SPDX-License-Identifier: AGPL-3.0-only
// Mat-vec for 1 to 8 columns on AMD wave32 GPUs with int8 dot products: each lane owns the 32 values of one sub-block, so a wave decodes
// 1,024 weights per step with one scale per lane and column, where mul_mat_vec_q decodes 256 weights with a scale per 8 values.
// The dot products are summed as int32 over the 32 values, the reduction order therefore differs from mul_mat_vec_q.
#pragma once

#include "common-context.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"

#include <type_traits>

typedef int mmvq_wide_int4 __attribute__((vector_size(16), aligned(2))); // one 16 byte load, RDNA takes any alignment
typedef int mmvq_wide_int2 __attribute__((vector_size(8),  aligned(2)));

static constexpr __host__ __device__ bool mmvq_wide_type(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

// four 4-bit indices, one per byte -> kvalues_iq4nl
static __device__ __forceinline__ uint32_t mmvq_wide_iq4_nl(const uint32_t idx) {
    // -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    const uint32_t i    = idx & 0x07070707u;
    const uint32_t hi   = (idx >> 3) & 0x01010101u;
    const uint32_t mask = (hi << 8) - hi;
    const uint32_t v0   = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, i);
    const uint32_t v1   = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, i);
    return (v1 & mask) | (v0 & ~mask);
}

// the 32 weights of sub-block s of the 256 values k of a row
template <ggml_type type>
struct mmvq_wide_x {
    int   q[8];
    float d[2]; // Q6_K: a scale per 16 values
    float m;    // Q4_K, Q5_K: min

    __device__ __forceinline__ void load(const char * row, const int k, const int s) {
        if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
            using block_t = std::conditional_t<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
            const block_t * b = (const block_t *) row + k;

            const mmvq_wide_int4   hdr = *(const mmvq_wide_int4 *) b; // dm and the 12 scale bytes
            const mmvq_wide_int4 * qs  = (const mmvq_wide_int4 *) (b->qs + 32*(s/2));
            const mmvq_wide_int4   ql[2] = {qs[0], qs[1]};
            mmvq_wide_int4         qh[2] = {};
            if constexpr (type == GGML_TYPE_Q5_K) {
                qh[0] = ((const mmvq_wide_int4 *) b->qh)[0];
                qh[1] = ((const mmvq_wide_int4 *) b->qh)[1];
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t v = (uint32_t(ql[i/4][i%4]) >> (4*(s%2))) & 0x0F0F0F0Fu;
                if constexpr (type == GGML_TYPE_Q5_K) {
                    v |= ((uint32_t(qh[i/4][i%4]) >> s) & 0x01010101u) << 4;
                }
                q[i] = v;
            }

            const uint32_t shift = 8*(s%4);
            const uint32_t s0 = (uint32_t(hdr[1]) >> shift) & 0xFF;
            const uint32_t s1 = (uint32_t(hdr[2]) >> shift) & 0xFF;
            const uint32_t s2 = (uint32_t(hdr[3]) >> shift) & 0xFF;
            const uint32_t ls = s < 4 ? (s0 & 63) : ((s2 & 15) | ((s0 >> 6) << 4));
            const uint32_t lm = s < 4 ? (s1 & 63) : ((s2 >> 4) | ((s1 >> 6) << 4));

            const int    dm_i = hdr[0];
            const float2 dm   = __half22float2(*(const half2 *) &dm_i);
            d[0] = dm.x*float(ls);
            m    = dm.y*float(lm);
        } else if constexpr (type == GGML_TYPE_Q6_K) {
            const block_q6_K * b = (const block_q6_K *) row + k;

            const mmvq_wide_int4 * qs = (const mmvq_wide_int4 *) (b->ql + 64*(s/4) + 32*(s%2));
            const mmvq_wide_int4 * qt = (const mmvq_wide_int4 *) (b->qh + 32*(s/4));
            const mmvq_wide_int4   ql[2] = {qs[0], qs[1]};
            const mmvq_wide_int4   qh[2] = {qt[0], qt[1]};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t v = ((uint32_t(ql[i/4][i%4]) >> (4*((s%4)/2))) & 0x0F0F0F0Fu) |
                                  (((uint32_t(qh[i/4][i%4]) >> (2*(s%4)))     & 0x03030303u) << 4);
                q[i] = ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u; // v - 32 per byte
            }
            const float dx = __half2float(b->d);
            d[0] = dx*float((int8_t) b->scales[2*s + 0]);
            d[1] = dx*float((int8_t) b->scales[2*s + 1]);
        } else if constexpr (type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ4_NL) {
            mmvq_wide_int4 ql;
            if constexpr (type == GGML_TYPE_IQ4_XS) {
                const block_iq4_xs * b = (const block_iq4_xs *) row + k;
                ql = *(const mmvq_wide_int4 *) (b->qs + 16*s);
                const mmvq_wide_int2 hdr = *(const mmvq_wide_int2 *) b; // d, scales_h, scales_l
                const uint32_t h0 = hdr[0];
                const uint32_t h1 = hdr[1];
                const int      ls = int(((h1 >> (4*s)) & 15) | (((h0 >> (16 + 2*s)) & 3) << 4)) - 32;
                d[0] = __low2float(*(const half2 *) &h0)*float(ls);
            } else {
                const block_iq4_nl * b = (const block_iq4_nl *) row + 8*k + s;
                ql   = *(const mmvq_wide_int4 *) b->qs;
                d[0] = __half2float(b->d);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                q[i + 0] = mmvq_wide_iq4_nl( uint32_t(ql[i])       & 0x0F0F0F0Fu);
                q[i + 4] = mmvq_wide_iq4_nl((uint32_t(ql[i]) >> 4) & 0x0F0F0F0Fu);
            }
        } else {
            static_assert(type == GGML_TYPE_Q8_0, "unsupported type");
            const block_q8_0 *     b     = (const block_q8_0 *) row + 8*k + s;
            const mmvq_wide_int4 * qs    = (const mmvq_wide_int4 *) b->qs;
            const mmvq_wide_int4   ql[2] = {qs[0], qs[1]};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = ql[i/4][i%4];
            }
            d[0] = __half2float(b->d);
        }
    }
};

static constexpr int MMVQ_WIDE_MULTI_MAX = 4;

// up to 4 matrices of one type and row length over the same src1
struct mmvq_wide_args {
    const char * x[MMVQ_WIDE_MULTI_MAX];
    float *      dst[MMVQ_WIDE_MULTI_MAX];
    int          nrows[MMVQ_WIDE_MULTI_MAX];
    int          stride_col_dst[MMVQ_WIDE_MULTI_MAX];
    int          block0[MMVQ_WIDE_MULTI_MAX]; // first block of each matrix, INT32_MAX if unused
};

template <ggml_type type, int ncols_dst, int rows_per_block>
static __launch_bounds__(32, 1) __global__ void mul_mat_vec_q_wide(
        const mmvq_wide_args args, const block_q8_1 * y, const int ncols_x, const int64_t stride_row_x, const int stride_col_y) {
    constexpr bool has_min = type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K;

    const int s      = threadIdx.x % 8;
    const int nk     = ncols_x / QK_K;

    // constant indices only: a runtime index into the parameter arrays copies them to local memory
    static_assert(MMVQ_WIDE_MULTI_MAX == 4, "matrix select below");
    const int bx = blockIdx.x;
    const int m  = bx >= args.block0[3] ? 3 : bx >= args.block0[2] ? 2 : bx >= args.block0[1] ? 1 : 0;
    const char * x        = m == 3 ? args.x[3]              : m == 2 ? args.x[2]              : m == 1 ? args.x[1]              : args.x[0];
    float * dst           = m == 3 ? args.dst[3]            : m == 2 ? args.dst[2]            : m == 1 ? args.dst[1]            : args.dst[0];
    const int nrows       = m == 3 ? args.nrows[3]          : m == 2 ? args.nrows[2]          : m == 1 ? args.nrows[1]          : args.nrows[0];
    const int stride_col_dst = m == 3 ? args.stride_col_dst[3] : m == 2 ? args.stride_col_dst[2] : m == 1 ? args.stride_col_dst[1] : args.stride_col_dst[0];
    const int block0      = m == 3 ? args.block0[3]         : m == 2 ? args.block0[2]         : m == 1 ? args.block0[1]         : 0;

    const int row0   = rows_per_block*(bx - block0);
    const int i_last = min(rows_per_block, nrows - row0) - 1; // rows of a partial last block re-read the last row, their sums are not stored

    x += int64_t(row0)*stride_row_x;

    float sum[ncols_dst][rows_per_block] = {{0.0f}};
    for (int k = threadIdx.x / 8; k < nk; k += 4) {
        mmvq_wide_x<type> xk[rows_per_block];
#pragma unroll
        for (int i = 0; i < rows_per_block; ++i) {
            xk[i].load(x + min(i, i_last)*stride_row_x, k, s);
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const block_q8_1 *     b     = &y[j*stride_col_y + 8*k + s];
            const mmvq_wide_int4 * qs    = (const mmvq_wide_int4 *) b->qs;
            const mmvq_wide_int4   qy[2] = {qs[0], qs[1]};
            const float            dy    = __low2float(b->ds);

            int sumy = 0;
            if constexpr (has_min) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    sumy = ggml_cuda_dp4a(0x01010101, qy[l/4][l%4], sumy);
                }
            }
#pragma unroll
            for (int i = 0; i < rows_per_block; ++i) {
                int sumi[2] = {0, 0};
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    int & acc = sumi[type == GGML_TYPE_Q6_K ? l/4 : 0];
                    acc = ggml_cuda_dp4a(xk[i].q[l], qy[l/4][l%4], acc);
                }
                float v = xk[i].d[0]*float(sumi[0]);
                if constexpr (type == GGML_TYPE_Q6_K) {
                    v += xk[i].d[1]*float(sumi[1]);
                }
                if constexpr (has_min) {
                    v -= xk[i].m*float(sumy);
                }
                sum[j][i] += dy*v;
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_block; ++i) {
            const float v = warp_reduce_sum<32>(sum[j][i]);
            if (threadIdx.x == i && row0 + i < nrows) {
                dst[j*stride_col_dst + row0 + i] = v;
            }
        }
    }
}
