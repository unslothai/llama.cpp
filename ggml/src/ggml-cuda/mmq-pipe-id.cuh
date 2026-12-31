// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// mmq-pipe-id: a pipelined int8 tensor-core MUL_MAT_ID (MoE expert) product of Q4_K / Q5_K / Q6_K / IQ4_XS / IQ4_NL (and, with
// GGML_CUDA_MMQ_PIPE_ID_IQ3=1, IQ3_XXS / IQ3_S and, with GGML_CUDA_MMQ_PIPE_ID_IQ2=1, IQ2_XXS / IQ2_XS / IQ2_S) weights and the
// gathered q8_1_mmq activations, on NVIDIA sm_80+ (GGML_CUDA_MMQ_PIPE_ID, default on; =0 restores MMQ).
//
// It consumes MMQ's own MUL_MAT_ID plan (the tile_spec list of (expert, column range) and ids_dst) and keeps MMQ's
// arithmetic per output element and per K block, in K order:
//   Q4_K / Q5_K (ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma): per 32 values
//       sum = fma(dmA.x*dsB.x, (float) dot, sum); sum = fma(dmA.y, dsB.y, sum)
//     with dmA = (d, -dmin) * (sc, m) in half2 as MMQ's tile loader computes it;
//   Q6_K (ggml_cuda_mmq_vec_dot_q6_K_q8_1_mma): per 128 values tmp = 0, per 32 values
//       tmp = fma((float) (dot_lo*sc_lo + dot_hi*sc_hi), dB, tmp), then sum = fma(tmp, d, sum);
//   IQ4_XS / IQ4_NL / IQ3_x / IQ2_x (ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma): per 32 values sum = fma((float) dot * dA, dB, sum).
// MMQ runs MUL_MAT_ID tiles without stream-k, so the result has MMQ's bits.
//
// What differs is the schedule: MMQ moves a 128-row tile global -> registers -> shared between two barriers per K
// step at one block per SM (225-255 registers), so the weight stream (the whole cost at 16-64 tokens per expert)
// stalls on every load. Here the raw super-blocks and the tile's activation blocks go to shared memory by cp.async
// into a ring of stages, the int8 fragments are unpacked straight from the raw blocks (no int8 staging pass), and a
// 64-row tile runs at ~100 registers, so several CTAs per SM keep the weight stream going.

#include "mmq-pipe.cuh"

namespace mmqp {

enum class kq { q4_K, q5_K, q6_K, iq4_xs, iq4_nl, iq3_xxs, iq3_s, iq2_xxs, iq2_xs, iq2_s };

template <kq T> struct kq_traits;
template <> struct kq_traits<kq::q4_K> { static constexpr int SB = 144; static constexpr int XS = 144; static constexpr bool aligned = true;  };
template <> struct kq_traits<kq::q5_K> { static constexpr int SB = 176; static constexpr int XS = 176; static constexpr bool aligned = true;  };
// Q6_K super-blocks (210 bytes) start 2-byte aligned: copy the 16-byte aligned superset (15 copies) per row.
template <> struct kq_traits<kq::q6_K> { static constexpr int SB = 210; static constexpr int XS = 240; static constexpr bool aligned = false; };
// IQ4_XS super-blocks (136 bytes) start 8-byte aligned: 11 copies; IQ4_NL: 8 blocks of 18 bytes per 256 values.
template <> struct kq_traits<kq::iq4_xs> { static constexpr int SB = 136; static constexpr int XS = 176; static constexpr bool aligned = false; };
template <> struct kq_traits<kq::iq4_nl> { static constexpr int SB = 144; static constexpr int XS = 144; static constexpr bool aligned = true;  };

// IQ3_XXS (98 bytes) and IQ3_S (110 bytes) super-blocks start 2-byte aligned: 7 / 8 copies cover them. The IQ3_S rows are 9 x 16 bytes apart,
// a stride of 128 bytes would put the reads of all rows on the same banks. TAB: the codebook, in shared memory.
template <> struct kq_traits<kq::iq3_xxs> { static constexpr int SB =  98; static constexpr int XS = 112; static constexpr bool aligned = false; };
template <> struct kq_traits<kq::iq3_s>   { static constexpr int SB = 110; static constexpr int XS = 144; static constexpr bool aligned = false; };
// IQ2_XXS (66 bytes), IQ2_XS (74) and IQ2_S (82) are 2-byte aligned too: 5 / 6 / 6 copies
template <> struct kq_traits<kq::iq2_xxs> { static constexpr int SB =  66; static constexpr int XS =  80; static constexpr bool aligned = false; };
template <> struct kq_traits<kq::iq2_xs>  { static constexpr int SB =  74; static constexpr int XS =  96; static constexpr bool aligned = false; };
template <> struct kq_traits<kq::iq2_s>   { static constexpr int SB =  82; static constexpr int XS =  96; static constexpr bool aligned = false; };
template <kq T> static constexpr int kq_copies = T == kq::iq3_s ? 8 : kq_traits<T>::XS/16;
template <kq T> static constexpr int kq_table  = T == kq::iq3_xxs ? 256*4 : T == kq::iq3_s ? 512*4 :
    T == kq::iq2_xxs ? 256*8 : T == kq::iq2_xs ? 512*8 : T == kq::iq2_s ? 1024*8 : 0;
template <kq T> static constexpr bool kq_is_iq2 = T == kq::iq2_xxs || T == kq::iq2_xs || T == kq::iq2_s;

template <kq T_, int BM_, int J_, int WM_, int ST_, int WN_ = 1>
struct idcfg {
    static constexpr kq  T  = T_;
    static constexpr int BM = BM_, J = J_, WM = WM_, WN = WN_;
    static constexpr int NT    = WM*WN*32;
    static constexpr int WTM   = BM/WM;
    static constexpr int WTN   = J/WN;
    static constexpr int MT    = WTM/16;
    static constexpr int NTL   = WTN/8;
    static constexpr int XS    = kq_traits<T>::XS;
    static constexpr int STAGE = BM*XS + 2*J*YB;  // weights + the two q8_1_mmq blocks of a 256-value super-block
    static constexpr int TAB   = kq_table<T>;     // bytes of the codebook at the start of shared memory
    static constexpr int ST_MAX = (99*1024 - TAB)/STAGE;
    static constexpr int ST    = ST_ > 0 ? ST_ : (ST_MAX < 4 ? ST_MAX : 4);  // 0: as many as fit, at most 4
    static_assert(ST >= 2, "stages");
    static constexpr int SMEM  = TAB + ST*STAGE;
    static_assert(WTM % 16 == 0 && WTN % 16 == 0, "tile");
    static_assert(SMEM <= 99*1024, "shared memory");
};

struct id_tile_spec {
    int32_t expert;
    int32_t col_low;
    int32_t col_high;
    int32_t padding;
};

// MUL_MAT_ID: tile_spec / ids_dst from MMQ's plan. Dense MUL_MAT: both nullptr, one weight matrix, columns in tiles of J.
struct id_args {
    const char         * x;               // expert-major weights, 16-byte aligned
    const char         * y;               // block_q8_1_mmq [K/128][ncols_y], gathered by expert
    const int32_t      * ids_dst;         // compact column -> dst column (nullptr: identity)
    const id_tile_spec * tile_spec;       // nullptr: dense
    float              * dst;             // dst[ids_dst[c]*stride_col_dst + i]
    int64_t              stride_row_x;    // bytes
    int64_t              stride_expert_x; // bytes
    int64_t              stride_col_dst;  // floats
    int                  nrows;           // multiple of BM
    int                  ncols_y;
    int                  K;               // multiple of 256
    int                  ntj;             // tile specs (dense: column tiles)
    int                  ncols;           // dense: columns computed and written
};

static __device__ __forceinline__ void mma_s8_k16(int (&c)[4], const uint32_t a0, const uint32_t a1, const uint32_t b0) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
#else
    (void) c; (void) a0; (void) a1; (void) b0;
#endif
}

// MMQ's Q4_K / Q5_K scale unpacking (unpack_scales_q45_K)
static __device__ __forceinline__ int id_unpack_scales_q45_K(const int * scales, const int ksc) {
    return ((scales[(ksc%2) + (ksc!=0)] >> (4 * (ksc & (ksc/2)))) & 0x0F0F0F0F) |
           ((scales[ksc/2]              >> (2 * (ksc % 2)))       & 0x30303030);
}

// 4-byte word at a 2-byte aligned shared offset
static __device__ __forceinline__ uint32_t id_word_u(const char * base, const int off) {
    const uint32_t * w = (const uint32_t *) (base + (off & ~3));
    return __funnelshift_r(w[0], w[1], (off & 3)*8);
}

template <typename C>
static __device__ __forceinline__ void id_load_stage(const id_args & p, char * smem, const int s, const int kt,
        const char * xr0, const int64_t row_bytes, const int col_low, const int ncols_tile) {
    constexpr int SB = kq_traits<C::T>::SB;
    char * sx = smem + s*C::STAGE;
    char * sy = sx + C::BM*C::XS;

    constexpr int XCH = kq_copies<C::T>;
#pragma unroll
    for (int c0 = 0; c0 < C::BM*XCH; c0 += C::NT) {
        const int c = c0 + threadIdx.x;
        if (C::BM*XCH % C::NT == 0 || c < C::BM*XCH) {
            const int r  = c / XCH;
            const int ch = c - r*XCH;
            const char * xrow = xr0 + (int64_t) r*p.stride_row_x;
            if constexpr (kq_traits<C::T>::aligned) {
                cp_async_16(sx + r*C::XS + ch*16, xrow + (int64_t) kt*SB + ch*16, 16);
            } else {
                const char * a16  = (const char *) ((uintptr_t) (xrow + (int64_t) kt*SB) & ~(uintptr_t) 15);
                const char * src  = a16 + ch*16;
                const int64_t left = (xrow + row_bytes) - src;
                cp_async_16(sx + r*C::XS + ch*16, left > 0 ? src : xrow, left >= 16 ? 16 : (left > 0 ? (int) left : 0));
            }
        }
    }

    constexpr int YCH = YB/16;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const char * yg = p.y + ((int64_t) (2*kt + h)*p.ncols_y + col_low)*YB;
#pragma unroll
        for (int c0 = 0; c0 < C::J*YCH; c0 += C::NT) {
            const int c = c0 + threadIdx.x;
            if (C::J*YCH % C::NT == 0 || c < C::J*YCH) {
                const bool ok = c/YCH < ncols_tile;
                cp_async_16(sy + h*C::J*YB + c*16, ok ? yg + (int64_t) c*16 : p.y, ok ? 16 : 0);
            }
        }
    }
}

// One super-block (256 values) of Q4_K / Q5_K for the warp's rows and all J columns.
template <typename C>
static __device__ __forceinline__ void id_compute_q45(const char * sx, const char * sy, const int wr0, const int wn0,
        float (&acc)[C::MT][C::NTL][4]) {
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    constexpr bool q5  = C::T == kq::q5_K;
    constexpr int  QS0 = q5 ? 48 : 16;  // offset of qs in the block

    // dmA per row (g, g + 8) and sub-block, as MMQ's tile loader computes it
    half2 dmh[C::MT][2][8];
    uint32_t qh[C::MT][2][2];
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const char * row = sx + (wr0 + mt*16 + g + 8*rr)*C::XS;
            const int * scales = (const int *) (row + 4);
            const half2 dm = *(const half2 *) row * make_half2(1.0f, -1.0f);
#pragma unroll
            for (int ksc = 0; ksc < 2; ++ksc) {
                const int sc32 = id_unpack_scales_q45_K(scales, ksc + 0);
                const int  m32 = id_unpack_scales_q45_K(scales, ksc + 2);
                const uint8_t * sc8 = (const uint8_t *) &sc32;
                const uint8_t *  m8 = (const uint8_t *)  &m32;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    dmh[mt][rr][4*ksc + l] = dm*make_half2(sc8[l], m8[l]);
                }
            }
            if constexpr (q5) {
                qh[mt][rr][0] = *(const uint32_t *) (row + 16 + 4*t);
                qh[mt][rr][1] = *(const uint32_t *) (row + 16 + 4*t + 16);
            }
        }
    }

    const int lrow = (lane & 7) + ((lane >> 4) << 3);
    const int lcol = ((lane >> 3) & 1) * 16;

#pragma unroll
    for (int pr = 0; pr < 4; ++pr) {
        uint32_t w[C::MT][2][2];  // raw qs words of the pair of sub-blocks (2pr, 2pr + 1): [mt][row g / g+8][k lo / hi]
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const char * row = sx + (wr0 + mt*16 + g + 8*rr)*C::XS + QS0 + 32*pr;
                w[mt][rr][0] = *(const uint32_t *) (row + 4*t);
                w[mt][rr][1] = *(const uint32_t *) (row + 4*t + 16);
            }
        }
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int sbk = 2*pr + hh;  // sub-block (32 values)
            uint32_t a[C::MT][4];
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        uint32_t v = (w[mt][rr][kk] >> (4*hh)) & 0x0F0F0F0F;
                        if constexpr (q5) {
                            v |= ((qh[mt][rr][kk] >> sbk) << 4) & 0x10101010;
                        }
                        a[mt][2*kk + rr] = v;
                    }
                }
            }
            const char * syb = sy + (sbk/4)*C::J*YB;
#pragma unroll
            for (int np = 0; np < C::NTL/2; ++np) {
                uint32_t b[4];
                ldsm_x4(b[0], b[1], b[2], b[3], smem_u32(syb + (wn0 + np*16 + lrow)*YB + 16 + (sbk%4)*32 + lcol));
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int nt = 2*np + h;
                    const float2 dsB0 = __half22float2(*(const half2 *) (syb + (wn0 + nt*8 + 2*t + 0)*YB + (sbk%4)*4));
                    const float2 dsB1 = __half22float2(*(const half2 *) (syb + (wn0 + nt*8 + 2*t + 1)*YB + (sbk%4)*4));
#pragma unroll
                    for (int mt = 0; mt < C::MT; ++mt) {
                        int c[4] = {0, 0, 0, 0};
                        mma_s8(c, a[mt], b[2*h + 0], b[2*h + 1]);
                        const float2 dA0 = __half22float2(dmh[mt][0][sbk]);
                        const float2 dA1 = __half22float2(dmh[mt][1][sbk]);
                        acc[mt][nt][0] = __fmaf_rn(__fmul_rn(dA0.x, dsB0.x), (float) c[0], acc[mt][nt][0]);
                        acc[mt][nt][0] = __fmaf_rn(dA0.y, dsB0.y, acc[mt][nt][0]);
                        acc[mt][nt][1] = __fmaf_rn(__fmul_rn(dA0.x, dsB1.x), (float) c[1], acc[mt][nt][1]);
                        acc[mt][nt][1] = __fmaf_rn(dA0.y, dsB1.y, acc[mt][nt][1]);
                        acc[mt][nt][2] = __fmaf_rn(__fmul_rn(dA1.x, dsB0.x), (float) c[2], acc[mt][nt][2]);
                        acc[mt][nt][2] = __fmaf_rn(dA1.y, dsB0.y, acc[mt][nt][2]);
                        acc[mt][nt][3] = __fmaf_rn(__fmul_rn(dA1.x, dsB1.x), (float) c[3], acc[mt][nt][3]);
                        acc[mt][nt][3] = __fmaf_rn(dA1.y, dsB1.y, acc[mt][nt][3]);
                    }
                }
            }
        }
    }
}

// One super-block of Q6_K. sx points at the stage's row 0; each row's raw block starts at its own shift.
template <typename C>
static __device__ __forceinline__ void id_compute_q6(const char * sx, const char * sy, const int wr0, const int wn0, const int (&shift)[C::MT][2],
        float (&acc)[C::MT][C::NTL][4]) {
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    float dA[C::MT][2];
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const char * row = sx + (wr0 + mt*16 + g + 8*rr)*C::XS + shift[mt][rr];
            dA[mt][rr] = __half2float(*(const half *) (row + 208));
        }
    }

    const int lrow = (lane & 7) + ((lane >> 4) << 3);
    const int lcol = ((lane >> 3) & 1) * 16;

#pragma unroll
    for (int n = 0; n < 2; ++n) {  // 128-value half: MMQ's k00 step, tmp restarts
        float tmp[C::MT][C::NTL][4];
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
            for (int nt = 0; nt < C::NTL; ++nt) {
                tmp[mt][nt][0] = tmp[mt][nt][1] = tmp[mt][nt][2] = tmp[mt][nt][3] = 0.0f;
            }
        }
        uint32_t qh[C::MT][2][2];
        int8_t   sc[C::MT][2][8];
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const char * row = sx + (wr0 + mt*16 + g + 8*rr)*C::XS;
                const int    sh  = shift[mt][rr];
                qh[mt][rr][0] = id_word_u(row, sh + 128 + 32*n + 4*t);
                qh[mt][rr][1] = id_word_u(row, sh + 128 + 32*n + 4*t + 16);
                const uint32_t s0 = id_word_u(row, sh + 192 + 8*n);
                const uint32_t s1 = id_word_u(row, sh + 192 + 8*n + 4);
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    sc[mt][rr][l]     = (int8_t) (s0 >> (8*l));
                    sc[mt][rr][4 + l] = (int8_t) (s1 >> (8*l));
                }
            }
        }
        // ql words: bytes 64n + 32*q1 hold the low nibbles of q = q1 and the high nibbles of q = q1 + 2
        uint32_t w[2][C::MT][2][2];
#pragma unroll
        for (int q1 = 0; q1 < 2; ++q1) {
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const char * row = sx + (wr0 + mt*16 + g + 8*rr)*C::XS;
                    const int    sh  = shift[mt][rr];
                    w[q1][mt][rr][0] = id_word_u(row, sh + 64*n + 32*q1 + 4*t);
                    w[q1][mt][rr][1] = id_word_u(row, sh + 64*n + 32*q1 + 4*t + 16);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {  // MMQ's K order: tmp accumulates the 32-value blocks 0, 1, 2, 3
            {
                const int q1 = q & 1;
                const int q2 = q >> 1;
                uint32_t a[C::MT][4];
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
                    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
                        for (int rr = 0; rr < 2; ++rr) {
                            const uint32_t lo = (w[q1][mt][rr][kk] >> (4*q2)) & 0x0F0F0F0F;
                            const uint32_t hi = ((qh[mt][rr][kk] >> (2*q)) & 0x03030303) << 4;
                            a[mt][2*kk + rr] = __vsub4(lo | hi, 0x20202020);
                        }
                    }
                }
                const char * syb = sy + n*C::J*YB;
#pragma unroll
                for (int np = 0; np < C::NTL/2; ++np) {
                    uint32_t b[4];
                    ldsm_x4(b[0], b[1], b[2], b[3], smem_u32(syb + (wn0 + np*16 + lrow)*YB + 16 + q*32 + lcol));
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int nt = 2*np + h;
                        const float dB0 = *(const float *) (syb + (wn0 + nt*8 + 2*t + 0)*YB + q*4);
                        const float dB1 = *(const float *) (syb + (wn0 + nt*8 + 2*t + 1)*YB + q*4);
#pragma unroll
                        for (int mt = 0; mt < C::MT; ++mt) {
                            int c0[4] = {0, 0, 0, 0};
                            int c1[4] = {0, 0, 0, 0};
                            mma_s8_k16(c0, a[mt][0], a[mt][1], b[2*h + 0]);
                            mma_s8_k16(c1, a[mt][2], a[mt][3], b[2*h + 1]);
#pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                const int rr = l/2;
                                const int v  = c0[l]*sc[mt][rr][2*q] + c1[l]*sc[mt][rr][2*q + 1];
                                tmp[mt][nt][l] = __fmaf_rn((float) v, l%2 ? dB1 : dB0, tmp[mt][nt][l]);
                            }
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
            for (int nt = 0; nt < C::NTL; ++nt) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    acc[mt][nt][l] = __fmaf_rn(tmp[mt][nt][l], dA[mt][l/2], acc[mt][nt][l]);
                }
            }
        }
    }
}

// kvalues_iq4nl lookup of the 8 nibbles of q4: (values of the low nibbles, values of the high nibbles), as get_int_from_table_16
static __device__ __forceinline__ int2 id_iq4nl_lookup(const uint32_t q4) {
    constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16*i;
        const uint32_t lo = __byte_perm(t0, t1, q4 >> shift);
        const uint32_t hi = __byte_perm(t2, t3, q4 >> shift);
        tmp[i] = __byte_perm(lo, hi, sel >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// One 256-value K step of IQ4_XS (one super-block) or IQ4_NL (8 blocks), MMQ's Q8_0-style arithmetic per 32 values:
// sum = fma((float) dot * dA, dB, sum), dA = d * (ls - 32) (IQ4_XS) or d (IQ4_NL).
template <typename C>
static __device__ __forceinline__ void id_compute_iq4(const char * sx, const char * sy, const int wr0, const int wn0, const int (&shift)[C::MT][2],
        float (&acc)[C::MT][C::NTL][4]) {
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    constexpr bool xs = C::T == kq::iq4_xs;

    float d[C::MT][2];
    uint32_t sch[C::MT][2], scl[C::MT][2];
    if constexpr (xs) {
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const char * row = sx + (wr0 + mt*16 + g + 8*rr)*C::XS + shift[mt][rr];
                d[mt][rr]   = __half2float(*(const half *) row);
                sch[mt][rr] = *(const uint16_t *) (row + 2);
                scl[mt][rr] = *(const uint32_t *) (row + 4);
            }
        }
    }

    const int lrow = (lane & 7) + ((lane >> 4) << 3);
    const int lcol = ((lane >> 3) & 1) * 16;

#pragma unroll
    for (int sbk = 0; sbk < 8; ++sbk) {
        uint32_t a[C::MT][4];
        float    dA[C::MT][2];
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const char * row = sx + (wr0 + mt*16 + g + 8*rr)*C::XS;
                uint32_t q4;
                if constexpr (xs) {
                    q4 = *(const uint32_t *) (row + shift[mt][rr] + 8 + 16*sbk + 4*t);
                    const int ls = ((scl[mt][rr] >> (8*(sbk/2) + 4*(sbk%2))) & 0x0F) | (((sch[mt][rr] >> (2*sbk)) & 0x03) << 4);
                    dA[mt][rr] = d[mt][rr] * (ls - 32);
                } else {
                    q4 = id_word_u(row, 18*sbk + 2 + 4*t);
                    dA[mt][rr] = __half2float(*(const half *) (row + 18*sbk));
                }
                const int2 v = id_iq4nl_lookup(q4);
                a[mt][rr]     = v.x;  // k 4t..4t+3
                a[mt][2 + rr] = v.y;  // k 16+4t..16+4t+3
            }
        }
        const char * syb = sy + (sbk/4)*C::J*YB;
#pragma unroll
        for (int np = 0; np < C::NTL/2; ++np) {
            uint32_t b[4];
            ldsm_x4(b[0], b[1], b[2], b[3], smem_u32(syb + (wn0 + np*16 + lrow)*YB + 16 + (sbk%4)*32 + lcol));
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int nt = 2*np + h;
                const float dB0 = *(const float *) (syb + (wn0 + nt*8 + 2*t + 0)*YB + (sbk%4)*4);
                const float dB1 = *(const float *) (syb + (wn0 + nt*8 + 2*t + 1)*YB + (sbk%4)*4);
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt) {
                    int c[4] = {0, 0, 0, 0};
                    mma_s8(c, a[mt], b[2*h + 0], b[2*h + 1]);
                    acc[mt][nt][0] = __fmaf_rn(__fmul_rn((float) c[0], dA[mt][0]), dB0, acc[mt][nt][0]);
                    acc[mt][nt][1] = __fmaf_rn(__fmul_rn((float) c[1], dA[mt][0]), dB1, acc[mt][nt][1]);
                    acc[mt][nt][2] = __fmaf_rn(__fmul_rn((float) c[2], dA[mt][1]), dB0, acc[mt][nt][2]);
                    acc[mt][nt][3] = __fmaf_rn(__fmul_rn((float) c[3], dA[mt][1]), dB1, acc[mt][nt][3]);
                }
            }
        }
    }
}

// 0xFF for the bytes whose sign bit in the low nibble of n is set
static __device__ __forceinline__ uint32_t id_sign_mask(const uint32_t n) {
    return __vcmpne4(((n & 0x03) << 7) | ((n & 0x0C) << 21), 0);
}
// the 8 signs of 7 stored bits, the 8th is their parity; h = 0 / 1: the mask of the lower / upper 4
static __device__ __forceinline__ uint32_t id_ksign_mask(const uint32_t s7, const int h) {
    const uint32_t s = s7 & 0x7F;
    return id_sign_mask(((s | ((__popc(s) & 1) << 7)) >> (4*h)) & 0x0F);
}

// 4 weights (values 4e .. 4e + 3, e < 8 in er[0] and er[1]) of the 32-value block sbk of an IQ2 row, and its scale dA, as MMQ's tile loaders make them.
// A codebook entry is 8 values; IQ2_XS and IQ2_S bring the two scales of a block to the larger one (see ggml_cuda_mmq_load_tiles_iq2_xs).
template <kq T>
static __device__ __forceinline__ float id_iq2_words(const uint32_t * grid, const char * row, const int sh, const float d, const int sbk, const int (&er)[2], uint32_t (&a)[2]) {
    const uint8_t * b = (const uint8_t *) row + sh;
    if constexpr (T == kq::iq2_xxs) {
        const uint32_t aux = id_word_u(row, sh + 6 + 8*sbk);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int e = er[k];
            const uint32_t neg = id_ksign_mask(aux >> (7*(e/2)), e%2);
            a[k] = __vsub4(grid[2*b[2 + 8*sbk + e/2] + e%2] ^ neg, neg);
        }
        const int ls = aux >> 27 | 1;
        return d * ls / 8;
    } else {
        const int ls = b[(T == kq::iq2_xs ? 66 : 74) + sbk];
        const int s0 = 2*(ls & 0x0F) + 1;
        const int s1 = 2*(ls >>   4) + 1;
        const bool  s0_is_max = s0 >= s1;
        const int   s_max = s0_is_max ? s0 : s1;
        const float r     = (float) (s0_is_max ? s1 : s0) / (float) s_max;
        const uint32_t q0 = __float2int_rn(16.0f * r);
        const uint32_t q1 = __float2int_rn(50.0f * r);
        const uint32_t q2 = __float2int_rn(86.0f * r);
        const uint32_t lut_min = q0 | (q1 << 8) | (q2 << 16);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int e = er[k];
            const int l = e/2; // codebook entry
            uint32_t idx, neg;
            if constexpr (T == kq::iq2_xs) {
                const uint32_t v = *(const uint16_t *) (b + 2 + 8*sbk + 2*l);
                idx = v & 0x1FF;
                neg = id_ksign_mask(v >> 9, e%2);
            } else {
                idx = b[2 + 4*sbk + l] | (((uint32_t) b[66 + sbk] << (8 - 2*l)) & 0x300);
                neg = id_sign_mask((b[34 + 4*sbk + l] >> (4*(e%2))) & 0x0F);
            }
            const uint32_t g   = (grid[2*idx + e%2] >> 4) & 0x03030303u; // 8, 25, 43 -> 0, 1, 2
            const uint32_t sel = __byte_perm(g | (g >> 4), 0, 0x0020);
            const uint32_t v   = __byte_perm((l < 2) == s0_is_max ? 0x00563210u : lut_min, 0, sel);
            a[k] = __vsub4(v ^ neg, neg);
        }
        return d * (float) s_max * (1.0f / 16.0f);
    }
}

// One super-block (256 values) of an IQ3 or IQ2 type, MMQ's Q8_0-style arithmetic per 32 values: sum = fma((float) dot * dA, dB, sum) with the
// dA of MMQ's tile loaders. A codebook entry is 4 values, exactly the A fragment word of a lane; the signs are applied as the loaders do.
template <typename C>
static __device__ __forceinline__ void id_compute_iq3(const uint32_t * grid, const char * sx, const char * sy, const int wr0, const int wn0,
        const int (&shift)[C::MT][2], float (&acc)[C::MT][C::NTL][4]) {
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    constexpr bool xxs = C::T == kq::iq3_xxs;

    float d[C::MT][2];
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            d[mt][rr] = __half2float(*(const half *) (sx + (wr0 + mt*16 + g + 8*rr)*C::XS + shift[mt][rr]));
        }
    }

    const int lrow = (lane & 7) + ((lane >> 4) << 3);
    const int lcol = ((lane >> 3) & 1) * 16;

#pragma unroll
    for (int sbk = 0; sbk < 8; ++sbk) {
        uint32_t a[C::MT][4];
        float    dA[C::MT][2];
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const char    * row = sx + (wr0 + mt*16 + g + 8*rr)*C::XS;
                const int       sh  = shift[mt][rr];
                [[maybe_unused]] const uint8_t * qs = (const uint8_t *) row + sh + 2 + 8*sbk + t; // IQ3: entries t (k 4t) and 4 + t (k 16+4t) of the 32 values
                if constexpr (kq_is_iq2<C::T>) {
                    const int er[2] = {t, 4 + t};
                    uint32_t  w[2];
                    dA[mt][rr]    = id_iq2_words<C::T>(grid, row, sh, d[mt][rr], sbk, er, w);
                    a[mt][rr]     = w[0];
                    a[mt][2 + rr] = w[1];
                } else if constexpr (xxs) {
                    const uint32_t aux = id_word_u(row, sh + 66 + 4*sbk); // 4 x 7 sign bits (the 8th is their parity) and the 4-bit scale
#pragma unroll
                    for (int kk = 0; kk < 2; ++kk) {
                        const uint32_t neg = id_ksign_mask(aux >> (7*(2*kk + t/2)), t%2);
                        a[mt][2*kk + rr]   = __vsub4(grid[qs[4*kk]] ^ neg, neg);
                    }
                    const int   ls = aux >> 28;
                    const float dr = d[mt][rr];
                    dA[mt][rr] = (ls*dr + dr/2)/2;
                } else {
                    const uint32_t qh = *((const uint8_t *) row + sh + 66 + sbk);
                    const uint32_t sg = id_word_u(row, sh + 74 + 4*sbk);
#pragma unroll
                    for (int kk = 0; kk < 2; ++kk) {
                        const int      e   = 4*kk + t;
                        const uint32_t neg = id_sign_mask((sg >> (4*e)) & 0x0F);
                        a[mt][2*kk + rr]   = __vsub4(grid[qs[4*kk] | ((qh << (8 - e)) & 0x100)] ^ neg, neg);
                    }
                    const int ls = 1 + 2*((*((const uint8_t *) row + sh + 106 + sbk/2) >> (4*(sbk%2))) & 0x0F);
                    dA[mt][rr] = ls*d[mt][rr];
                }
            }
        }
        const char * syb = sy + (sbk/4)*C::J*YB;
#pragma unroll
        for (int np = 0; np < C::NTL/2; ++np) {
            uint32_t b[4];
            ldsm_x4(b[0], b[1], b[2], b[3], smem_u32(syb + (wn0 + np*16 + lrow)*YB + 16 + (sbk%4)*32 + lcol));
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int nt = 2*np + h;
                const float dB0 = *(const float *) (syb + (wn0 + nt*8 + 2*t + 0)*YB + (sbk%4)*4);
                const float dB1 = *(const float *) (syb + (wn0 + nt*8 + 2*t + 1)*YB + (sbk%4)*4);
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt) {
                    int c[4] = {0, 0, 0, 0};
                    mma_s8(c, a[mt], b[2*h + 0], b[2*h + 1]);
                    acc[mt][nt][0] = __fmaf_rn(__fmul_rn((float) c[0], dA[mt][0]), dB0, acc[mt][nt][0]);
                    acc[mt][nt][1] = __fmaf_rn(__fmul_rn((float) c[1], dA[mt][0]), dB1, acc[mt][nt][1]);
                    acc[mt][nt][2] = __fmaf_rn(__fmul_rn((float) c[2], dA[mt][1]), dB0, acc[mt][nt][2]);
                    acc[mt][nt][3] = __fmaf_rn(__fmul_rn((float) c[3], dA[mt][1]), dB1, acc[mt][nt][3]);
                }
            }
        }
    }
}

template <typename C, int MINB>
__launch_bounds__(C::NT, MINB)
static __global__ void mul_mat_id_kq_pipe(const id_args p) {
#if __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) char smem_base[];
    char * smem = smem_base + C::TAB;

    const int nrt = p.nrows / C::BM;
    int it, jt;
    id_tile_spec ts;
    if (p.tile_spec) {
        it = blockIdx.x % nrt;  // MoE: row tiles fastest
        jt = blockIdx.x / nrt;
        ts = p.tile_spec[jt];
        if (ts.col_low >= ts.col_high) {
            return;
        }
    } else {
        jt = blockIdx.x % p.ntj; // dense: column tiles fastest, the CTAs in flight share weight rows
        it = blockIdx.x / p.ntj;
        ts.expert   = 0;
        ts.col_low  = jt*C::J;
        ts.col_high = min(ts.col_low + C::J, p.ncols);
    }
    const int ncols_tile = min(ts.col_high - ts.col_low, C::J);

    constexpr int SB = kq_traits<C::T>::SB;
    const int64_t row_bytes = (int64_t) (p.K/256)*SB;
    const char * xr0 = p.x + (int64_t) ts.expert*p.stride_expert_x + (int64_t) it*C::BM*p.stride_row_x;

    const int warp = threadIdx.x >> 5;
    const int wr0  = (warp / C::WN)*C::WTM;
    const int wn0  = (warp % C::WN)*C::WTN;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    float acc[C::MT][C::NTL][4];
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < C::NTL; ++nt) {
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
        }
    }

    if constexpr (C::TAB > 0) { // read after the first barrier of the K loop
        for (int i = threadIdx.x; i < C::TAB/4; i += C::NT) {
            const uint32_t * src = C::T == kq::iq3_xxs ? iq3xxs_grid : C::T == kq::iq3_s ? iq3s_grid :
                C::T == kq::iq2_xxs ? (const uint32_t *) iq2xxs_grid : C::T == kq::iq2_xs ? (const uint32_t *) iq2xs_grid : (const uint32_t *) iq2s_grid;
            ((uint32_t *) smem_base)[i] = src[i];
        }
    }

    const int nk = p.K / 256;
#pragma unroll
    for (int s = 0; s < C::ST - 1; ++s) {
        if (s < nk) {
            id_load_stage<C>(p, smem, s, s, xr0, row_bytes, ts.col_low, ncols_tile);
        }
        cp_async_commit();
    }

    for (int kt = 0; kt < nk; ++kt) {
        cp_async_wait<C::ST - 2>();
        __syncthreads();
        const int kn = kt + C::ST - 1;
        if (kn < nk) {
            id_load_stage<C>(p, smem, kn % C::ST, kn, xr0, row_bytes, ts.col_low, ncols_tile);
        }
        cp_async_commit();
        const char * sx = smem + (kt % C::ST)*C::STAGE;
        const char * sy = sx + C::BM*C::XS;
        int shift[C::MT][2] = {};
        if constexpr (!kq_traits<C::T>::aligned) {
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int r = wr0 + mt*16 + g + 8*rr;
                    shift[mt][rr] = (int) ((uintptr_t) (xr0 + (int64_t) r*p.stride_row_x + (int64_t) kt*SB) & 15);
                }
            }
        }
        if constexpr (C::T == kq::q6_K) {
            id_compute_q6<C>(sx, sy, wr0, wn0, shift, acc);
        } else if constexpr (C::T == kq::iq4_xs || C::T == kq::iq4_nl) {
            id_compute_iq4<C>(sx, sy, wr0, wn0, shift, acc);
        } else if constexpr (C::T == kq::iq3_xxs || C::T == kq::iq3_s || kq_is_iq2<C::T>) {
            id_compute_iq3<C>((const uint32_t *) smem_base, sx, sy, wr0, wn0, shift, acc);
        } else {
            id_compute_q45<C>(sx, sy, wr0, wn0, acc);
        }
    }
    cp_async_wait<0>();

#pragma unroll
    for (int nt = 0; nt < C::NTL; ++nt) {
#pragma unroll
        for (int l2 = 0; l2 < 2; ++l2) {
            const int j = wn0 + nt*8 + 2*t + l2;
            if (j < ncols_tile) {
                const int64_t col = p.ids_dst ? (int64_t) p.ids_dst[ts.col_low + j] : (int64_t) ts.col_low + j;
                float * d = p.dst + col*p.stride_col_dst + (int64_t) it*C::BM + wr0 + g;
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt) {
                    d[mt*16]     = acc[mt][nt][l2];
                    d[mt*16 + 8] = acc[mt][nt][2 + l2];
                }
            }
        }
    }
#else
    (void) p;
#endif
}

} // namespace mmqp
