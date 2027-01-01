// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common.h"
#include "dequantize.h"

#ifdef GGML_METAL_HAS_TENSOR

constant bool    FC_mul_mm_bc_inp       [[function_constant(FC_MUL_MM + 0)]];
constant bool    FC_mul_mm_bc_out       [[function_constant(FC_MUL_MM + 1)]];
constant short   FC_mul_mm_ne12         [[function_constant(FC_MUL_MM + 2)]];
constant short   FC_mul_mm_ne13         [[function_constant(FC_MUL_MM + 3)]];
constant short   FC_mul_mm_r2           [[function_constant(FC_MUL_MM + 4)]];
constant short   FC_mul_mm_r3           [[function_constant(FC_MUL_MM + 5)]];
constant int32_t FC_mul_mm_id_map0_ne02 [[function_constant(FC_MUL_MM + 7)]];

// GGML_METAL_MM_F16_ACT: converts the f32 activations of a mul_mm to contiguous f16 rows, so that the tensor kernels
// take half operands; values saturate to the half range, as the simdgroup kernels' rounding to half does
// (port of LXD-8/llama.cpp metal-m5 c48088c32, MIT)
kernel void kernel_mul_mm_cvt_f32_f16(
        constant ggml_metal_kargs_mul_mm_cvt & args,
        device const char * src1,
        device       half * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tpitg [[thread_index_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const int i1 = tgpig.x;
    const int i2 = tgpig.y;
    const int i3 = tgpig.z;

    device const float4 * s = (device const float4 *) (src1 + i1*args.nb11 + i2*args.nb12 + i3*args.nb13);
    device       half4  * d = (device       half4  *) (dst + (((uint64_t) i3*args.ne12 + i2)*args.ne11 + i1)*args.ne10);

    for (int i = tpitg; i < args.ne10/4; i += ntg.x) {
        d[i] = (half4) clamp(s[i], -65504.0f, 65504.0f);
    }
}

#ifdef GGML_METAL_HAS_TENSOR
#if __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ >= 260200
// the NAX kernels (nax_mma) need the cooperative tensor layout of OS 26.2+: the host uses them only if this kernel exists
kernel void kernel_nax_ok() {}
#endif

// GGML_METAL_MM_NAX (port of LXD-8/llama.cpp metal-m5 54c5f594e, MIT)
// dequantizes a whole src0 matrix to contiguous f16 rows, one threadgroup per row
template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread half4x4 &)>
kernel void kernel_mul_mm_dq_f16(
        constant ggml_metal_kargs_mul_mm_dq & args,
        device const char * src0,
        device       half * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tpitg [[thread_index_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const int i01 = tgpig.x;

    device const block_q * x = (device const block_q *) (src0 + i01*args.nb01);
    device       half4x4 * d = (device       half4x4 *) (dst + (uint64_t) i01*args.ne00);

    for (int i = tpitg; i < args.ne00/16; i += ntg.x) {
        half4x4 t;
        dequantize_func(x + i/nl, i%nl, t);
        d[i] = t;
    }
}

// the quantized weight types of the NAX mat-mat paths (name, block, nl, dequantize)
#define NAX_QTYPES(X) \
    X(q4_0,    block_q4_0,    2,     dequantize_q4_0) \
    X(q4_1,    block_q4_1,    2,     dequantize_q4_1) \
    X(q5_0,    block_q5_0,    2,     dequantize_q5_0) \
    X(q5_1,    block_q5_1,    2,     dequantize_q5_1) \
    X(q8_0,    block_q8_0,    2,     dequantize_q8_0) \
    X(q4_K,    block_q4_K,    QK_NL, dequantize_q4_K) \
    X(q5_K,    block_q5_K,    QK_NL, dequantize_q5_K) \
    X(q6_K,    block_q6_K,    QK_NL, dequantize_q6_K) \
    X(q1_0,    block_q1_0,    8,     dequantize_q1_0) \
    X(q2_0,    block_q2_0,    4,     dequantize_q2_0) \
    X(mxfp4,   block_mxfp4,   2,     dequantize_mxfp4) \
    X(q2_K,    block_q2_K,    QK_NL, dequantize_q2_K) \
    X(q3_K,    block_q3_K,    QK_NL, dequantize_q3_K) \
    X(iq2_xxs, block_iq2_xxs, QK_NL, dequantize_iq2_xxs) \
    X(iq2_xs,  block_iq2_xs,  QK_NL, dequantize_iq2_xs) \
    X(iq2_s,   block_iq2_s,   QK_NL, dequantize_iq2_s) \
    X(iq3_xxs, block_iq3_xxs, QK_NL, dequantize_iq3_xxs) \
    X(iq3_s,   block_iq3_s,   QK_NL, dequantize_iq3_s) \
    X(iq1_s,   block_iq1_s,   QK_NL, dequantize_iq1_s) \
    X(iq1_m,   block_iq1_m,   QK_NL, dequantize_iq1_m) \
    X(iq4_nl,  block_iq4_nl,  2,     dequantize_iq4_nl) \
    X(iq4_xs,  block_iq4_xs,  QK_NL, dequantize_iq4_xs) \
    X(tq2_0,   block_tq2_0,   QK_NL, dequantize_tq2_0)

typedef decltype(kernel_mul_mm_dq_f16<block_q4_K, QK_NL, dequantize_q4_K>) mul_mm_dq_t;

#define DQ_F16_INSTANCE(name, block_q, nl, deq) \
template [[host_name("kernel_mul_mm_dq_" #name "_f16")]] kernel mul_mm_dq_t kernel_mul_mm_dq_f16<block_q, nl, deq>;

NAX_QTYPES(DQ_F16_INSTANCE)

// dst[m][n] = sum_k src1[m][k] * src0[n][k] with f16 operands loaded straight into registers, no threadgroup memory
// T1 = float: the activations are rounded to T in the load
template<typename T, short BM, short BN, short WM, short WN, typename T1 = T>
static inline void kernel_mul_mm_nax_impl(
        constant ggml_metal_kargs_mul_mm_nax & args,
        device const T     * src0,
        device const T1    * src1,
        device       float * dst,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    constexpr short SM = BM/WM;
    constexpr short SN = BN/WN;
    constexpr short TM = SM/16;
    constexpr short TN = SN/16;
    constexpr short TK = 2;      // 16-wide K fragments per step
    constexpr short SK = TK*16;

    static_assert(TN % 2 == 0, "src0 fragments are consumed in pairs");

    const int tile_m = (tgpig.y << args.swz) + (tgpig.x & ((1 << args.swz) - 1));
    const int tile_n = tgpig.x >> args.swz;

    if (tile_m >= args.tiles_m || tile_n >= args.tiles_n) {
        return;
    }

    const int m0 = tile_m*BM + SM*(sgitg/WN);
    const int n0 = tile_n*BN + SN*(sgitg%WN);

    const short2 sc = nax_coord(tiisg);

    // per-lane row pointers, clamped to the last row - rows past the end are computed but never stored
    device const T1 * pa[TM][2];
    device const T * pb[TN][2];

    FOR_UNROLL (short mm = 0; mm < TM; ++mm) {
        FOR_UNROLL (short i = 0; i < 2; ++i) {
            const int r = min(m0 + mm*16 + sc.y + i*8, args.M - 1);
            pa[mm][i] = src1 + (uint64_t) r*args.lda + sc.x;
        }
    }
    FOR_UNROLL (short nn = 0; nn < TN; ++nn) {
        FOR_UNROLL (short i = 0; i < 2; ++i) {
            const int r = min(n0 + nn*16 + sc.y + i*8, args.N - 1);
            pb[nn][i] = src0 + (uint64_t) r*args.ldb + sc.x;
        }
    }

    vec<float, 8> c[TM][TN];
    FOR_UNROLL (short mm = 0; mm < TM; ++mm) {
        FOR_UNROLL (short nn = 0; nn < TN; ++nn) {
            c[mm][nn] = 0.0f;
        }
    }

    const int BK = args.bk;

    #pragma clang loop unroll(disable)
    for (int k0 = args.k_beg; k0 < args.k_end; k0 += BK) {
        // keep the simdgroups of the threadgroup close together so that they hit the same cache lines
        threadgroup_barrier(mem_flags::mem_none);

        const int k1 = min(args.k_end, k0 + BK);

        #pragma clang loop unroll(disable)
        for (int k = k0; k < k1; k += SK) {
            volatile int compiler_barrier;

            vec<T, 8> a[TM][TK];
            vec<T, 8> b[TN][TK];

            FOR_UNROLL (short mm = 0; mm < TM; ++mm) {
                FOR_UNROLL (short kk = 0; kk < TK; ++kk) {
                    FOR_UNROLL (short i = 0; i < 2; ++i) {
                        const vec<T, 4> v = vec<T, 4>(*((device const vec<T1, 4> *) (pa[mm][i] + k + kk*16)));
                        a[mm][kk][i*4 + 0] = v[0];
                        a[mm][kk][i*4 + 1] = v[1];
                        a[mm][kk][i*4 + 2] = v[2];
                        a[mm][kk][i*4 + 3] = v[3];
                    }
                }
            }
            FOR_UNROLL (short nn = 0; nn < TN; ++nn) {
                FOR_UNROLL (short kk = 0; kk < TK; ++kk) {
                    FOR_UNROLL (short i = 0; i < 2; ++i) {
                        const vec<T, 4> v = *((device const vec<T, 4> *) (pb[nn][i] + k + kk*16));
                        b[nn][kk][i*4 + 0] = v[0];
                        b[nn][kk][i*4 + 1] = v[1];
                        b[nn][kk][i*4 + 2] = v[2];
                        b[nn][kk][i*4 + 3] = v[3];
                    }
                }
            }

            FOR_UNROLL (short mm = 0; mm < TM; ++mm) {
                FOR_UNROLL (short nn = 0; nn < TN; nn += 2) {
                    FOR_UNROLL (short kk = 0; kk < TK; ++kk) {
                        nax_mma<float, T, T, true>(c[mm][nn], c[mm][nn + 1], a[mm][kk], b[nn][kk], b[nn + 1][kk]);
                    }
                }
            }

            (void) compiler_barrier;
        }

    }

    FOR_UNROLL (short mm = 0; mm < TM; ++mm) {
        FOR_UNROLL (short i = 0; i < 2; ++i) {
            const int r = m0 + mm*16 + sc.y + i*8;
            if (r >= args.M) {
                continue;
            }
            device float * d = dst + (uint64_t) r*args.ldd;
            FOR_UNROLL (short nn = 0; nn < TN; ++nn) {
                const int col = n0 + nn*16 + sc.x;
                const float4 v = float4(c[mm][nn][i*4 + 0], c[mm][nn][i*4 + 1], c[mm][nn][i*4 + 2], c[mm][nn][i*4 + 3]);
                if (col + 3 < args.N) {
                    if (args.accum) {
                        *((device float4 *) (d + col)) += v;
                    } else {
                        *((device float4 *) (d + col)) = v;
                    }
                } else {
                    for (short j = 0; j < 4; ++j) {
                        if (col + j < args.N) {
                            d[col + j] = args.accum ? d[col + j] + v[j] : v[j];
                        }
                    }
                }
            }
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(OP_MUL_MM_NAX_WM*OP_MUL_MM_NAX_WN*32)]]
void kernel_mul_mm_nax_f16(
        constant ggml_metal_kargs_mul_mm_nax & args,
        device const half  * src0,
        device const half  * src1,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mm_nax_impl<half, OP_MUL_MM_NAX_BM, OP_MUL_MM_NAX_BN, OP_MUL_MM_NAX_WM, OP_MUL_MM_NAX_WN>(
            args, src0, src1, dst, tgpig, tiisg, sgitg);
}

[[kernel, max_total_threads_per_threadgroup(OP_MUL_MM_NAX_WM*OP_MUL_MM_NAX_WN*32)]]
void kernel_mul_mm_nax_f16_f32(
        constant ggml_metal_kargs_mul_mm_nax & args,
        device const half  * src0,
        device const float * src1,
        device       float * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mm_nax_impl<half, OP_MUL_MM_NAX_BM, OP_MUL_MM_NAX_BN, OP_MUL_MM_NAX_WM, OP_MUL_MM_NAX_WN, float>(
            args, src0, src1, dst, tgpig, tiisg, sgitg);
}

// GGML_METAL_HC_BRANCH: the up product of a hyper-connection branch, with its gate and the mean over the streams in registers
// dst[m][n] = scale * sum_s sigmoid(sum_k lo[m][k] * up[s*N + n][k]) * x[m][s*N + n]
[[kernel, max_total_threads_per_threadgroup(OP_MUL_MM_NAX_WM*OP_MUL_MM_NAX_WN*32)]]
void kernel_hc_up_mix_f16(
        constant ggml_metal_kargs_hc_up_mix & args,
        device const half  * up,
        device const half  * lo,
        device const float * x,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short SM = OP_MUL_MM_NAX_BM/OP_MUL_MM_NAX_WM;
    constexpr short SN = OP_MUL_MM_NAX_BN/OP_MUL_MM_NAX_WN;
    constexpr short TM = SM/16;
    constexpr short TN = SN/16;

    static_assert(TN == 2, "the up fragments are consumed as one pair");

    const int tile_m = (tgpig.y << args.swz) + (tgpig.x & ((1 << args.swz) - 1));
    const int tile_n = tgpig.x >> args.swz;

    if (tile_m >= args.tiles_m || tile_n >= args.tiles_n) {
        return;
    }

    const int m0 = tile_m*OP_MUL_MM_NAX_BM + SM*(sgitg/OP_MUL_MM_NAX_WN);
    const int n0 = tile_n*OP_MUL_MM_NAX_BN + SN*(sgitg%OP_MUL_MM_NAX_WN);

    const short2 sc = nax_coord(tiisg);

    // rows and columns past the end are computed from the last ones but never stored
    int rm[TM][2];
    int rn[TN][2];
    int cn[TN];

    FOR_UNROLL (short i = 0; i < 2; ++i) {
        FOR_UNROLL (short mm = 0; mm < TM; ++mm) {
            rm[mm][i] = min(m0 + mm*16 + sc.y + i*8, args.M - 1);
        }
        FOR_UNROLL (short nn = 0; nn < TN; ++nn) {
            rn[nn][i] = min(n0 + nn*16 + sc.y + i*8, args.N - 1);
        }
    }
    FOR_UNROLL (short nn = 0; nn < TN; ++nn) {
        cn[nn] = min(n0 + nn*16 + sc.x, args.N - 4);
    }

    float4 acc[TM][TN][2];
    FOR_UNROLL (short mm = 0; mm < TM; ++mm) {
        FOR_UNROLL (short nn = 0; nn < TN; ++nn) {
            FOR_UNROLL (short i = 0; i < 2; ++i) {
                acc[mm][nn][i] = float4(0.0f);
            }
        }
    }

    #pragma clang loop unroll(disable)
    for (int s = 0; s < args.n_hc; ++s) {
        device const half * ups = up + (uint64_t) s*args.N*args.K;

        vec<float, 8> c[TM][TN];
        FOR_UNROLL (short mm = 0; mm < TM; ++mm) {
            FOR_UNROLL (short nn = 0; nn < TN; ++nn) {
                c[mm][nn] = 0.0f;
            }
        }

        #pragma clang loop unroll(disable)
        for (int k = 0; k < args.K; k += 16) {
            volatile int compiler_barrier;

            vec<half, 8> a[TM];
            vec<half, 8> b[TN];

            FOR_UNROLL (short i = 0; i < 2; ++i) {
                FOR_UNROLL (short mm = 0; mm < TM; ++mm) {
                    const half4 v = *((device const half4 *) (lo + (uint64_t) rm[mm][i]*args.K + k + sc.x));
                    a[mm][i*4 + 0] = v[0];
                    a[mm][i*4 + 1] = v[1];
                    a[mm][i*4 + 2] = v[2];
                    a[mm][i*4 + 3] = v[3];
                }
                FOR_UNROLL (short nn = 0; nn < TN; ++nn) {
                    const half4 v = *((device const half4 *) (ups + (uint64_t) rn[nn][i]*args.K + k + sc.x));
                    b[nn][i*4 + 0] = v[0];
                    b[nn][i*4 + 1] = v[1];
                    b[nn][i*4 + 2] = v[2];
                    b[nn][i*4 + 3] = v[3];
                }
            }

            FOR_UNROLL (short mm = 0; mm < TM; ++mm) {
                nax_mma<float, half, half, true>(c[mm][0], c[mm][1], a[mm], b[0], b[1]);
            }

            (void) compiler_barrier;
        }

        FOR_UNROLL (short mm = 0; mm < TM; ++mm) {
            FOR_UNROLL (short i = 0; i < 2; ++i) {
                device const float * xr = x + ((uint64_t) rm[mm][i]*args.n_hc + s)*args.N;

                FOR_UNROLL (short nn = 0; nn < TN; ++nn) {
                    const float4 g = float4(c[mm][nn][i*4 + 0], c[mm][nn][i*4 + 1], c[mm][nn][i*4 + 2], c[mm][nn][i*4 + 3]);

                    // the expressions and the order of kernel_dsv4_hc_pre_gated_f32
                    acc[mm][nn][i] = fma(*((device const float4 *) (xr + cn[nn])), 1.0f/(1.0f + exp(-g)), acc[mm][nn][i]);
                }
            }
        }
    }

    FOR_UNROLL (short mm = 0; mm < TM; ++mm) {
        FOR_UNROLL (short i = 0; i < 2; ++i) {
            const int r = m0 + mm*16 + sc.y + i*8;
            if (r >= args.M) {
                continue;
            }

            device float * d = (device float *) (dst + (uint64_t) r*args.nb_d1);

            FOR_UNROLL (short nn = 0; nn < TN; ++nn) {
                const int col = n0 + nn*16 + sc.x;
                if (col < args.N) {
                    *((device float4 *) (d + col)) = args.scale*acc[mm][nn][i];
                }
            }
        }
    }
}

// the low-rank rows between the two products: dst = the scaled f32 rows, silu = silu of their first n_silu columns in f16
kernel void kernel_hc_lo_f16(
        constant ggml_metal_kargs_hc_lo & args,
        device const char * src,
        device       char * dst,
        device       half * silu,
        uint3   tgpig [[threadgroup_position_in_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort3   ntg [[threads_per_threadgroup]]) {
    device const float4 * s = (device const float4 *) (src + tgpig.x*args.nb_s1);
    device       float4 * d = (device       float4 *) (dst + tgpig.x*args.nb_d1);
    device       half4  * u = (device       half4  *) (silu + (uint64_t) tgpig.x*args.n_silu);

    for (int i = tpitg.x; i < args.ne0/4; i += ntg.x) {
        const float4 v = args.scale*s[i] + args.bias;

        d[i] = v;

        if (i < args.n_silu/4) {
            u[i] = half4(v/(1.0f + exp(-v)));
        }
    }
}
#endif // GGML_METAL_HAS_TENSOR

// each block_q contains 16*nl weights
template<
    typename SA, typename block_q, short nl,
    void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<SA>::type &),
    typename T0, typename T1>
struct mul_mm_tensor_dequant {
    static inline void apply(device const block_q * x, short il, thread typename value_type_4x4<SA>::type & reg, threadgroup const SA * lut) {
        dequantize_func(x, il, reg);
    }
};

template<typename SA, short nl, void (*dequantize_func)(device const block_f8_e4m3 *, short, thread typename value_type_4x4<SA>::type &), typename T0, typename T1>
struct mul_mm_tensor_dequant<SA, block_f8_e4m3, nl, dequantize_func, T0, T1> {
    static inline void apply(device const block_f8_e4m3 * x, short il, thread typename value_type_4x4<SA>::type & reg, threadgroup const SA * lut) {
        device const uint8_t * q = x->qs + 16*il;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                reg[i][j] = lut[q[4*i + j]];
            }
        }
    }
};

template<
    typename SA, typename SB,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<SA>::type &),
    typename T0, typename T1,
    int NRB = SZ_SIMDGROUP * N_MM_BLOCK_X * N_MM_SIMD_GROUP_X>
kernel void kernel_mul_mm_tensor(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    using SA_4x4 = typename value_type_4x4<SA>::type;
    using SA_8x8 = typename value_type_8x8<SA>::type;
    using SB_2x4 = typename value_type_2x4<SB>::type;
    using SB_8x8 = typename value_type_8x8<SB>::type;
    using T0_4x4 = typename value_type_4x4<T0>::type;
    using T1_2x4 = typename value_type_2x4<T1>::type;

    (void) sgitg;

    // Matrix dimensions: A(M,K) x B(K,N) -> C(M,N)
    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;

    // Batch dimension handling
    const int im = tgpig.z;
    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;

    // Batch offsets for srcA and srcB
    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;

    // Tile dimensions
    constexpr int NRA = SZ_SIMDGROUP * N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y;

    // Tile offsets in output matrix
    const int ra = tgpig.y * NRA;
    const int rb = tgpig.x * NRB;

    // Threadgroup memory for dequantized A tile only
    threadgroup SA * sa = (threadgroup SA *)(shmem);

    // Work-item count for A loading
    constexpr int A_WORK_ITEMS = NRA * N_MM_NK;
    constexpr int NUM_THREADS = N_SIMDWIDTH * N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y;

#if defined(GGML_METAL_HAS_BF16)
    constexpr bool use_lut = is_same<block_q, block_f8_e4m3>::value && (is_same<SA, half>::value || is_same<SA, bfloat>::value);
#else
    constexpr bool use_lut = is_same<SA, half>::value && is_same<block_q, block_f8_e4m3>::value;
#endif

    threadgroup SA * lut = (threadgroup SA *)(shmem + NRA*N_MM_NK_TOTAL*sizeof(SA));
    if (use_lut) {
        for (int i = tiitg; i < 256; i += NUM_THREADS) {
            lut[i] = (SA) f8_e4m3_to_fp32(i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // tA wraps threadgroup memory
    auto tA = tensor(sa, dextents<int32_t, 2>(N_MM_NK_TOTAL, NRA));

    // tB wraps device memory directly
    device T1 * ptrB = (device T1 *)(srcB + args.nb12*i12 + args.nb13*i13);
    const int strideB = args.nb11 / sizeof(T1);
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, strideB}));

    // Configure matmul operation
    // note: K is dynamic_extent (clamped to the valid range in PHASE 2), since a static
    //       N_MM_NK_TOTAL K tile would read src1 out of bounds when K % N_MM_NK_TOTAL != 0
    // ref: https://github.com/ggml-org/llama.cpp/pull/27064
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    // Accumulate partial results over K dimension
    for (int loop_k = 0; loop_k < K; loop_k += N_MM_NK_TOTAL) {
        // === PHASE 1: Dequantization of A into threadgroup memory ===
        for (int work = tiitg; work < A_WORK_ITEMS; work += NUM_THREADS) {
            const int row = work / N_MM_NK;
            const int k_chunk = work % N_MM_NK;
            const int k_pos = loop_k + k_chunk * 16;
            const short k_base = k_chunk * 16;

            // Bounds check: skip device read if row is out of matrix bounds
            if (ra + row < M) {
                if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
                    // Element-wise reads when K is not aligned (nb01 not aligned for half4x4/float4x4).
                    // MSL spec Table 2.5: half4x4 requires 8-byte alignment. When K is odd,
                    // nb01 = K*2 is not 8-byte aligned, so odd-row pointers are misaligned.
                    // Mirrors the legacy kernel's existing guard.
                    device const T0 * row_ptr = (device const T0 *)(srcA + args.nb01 * (ra + row) + offset0);

                    FOR_UNROLL (short i = 0; i < 16; i++) {
                        sa[row * N_MM_NK_TOTAL + (k_base + i)] = (k_pos + i < K) ? (SA) row_ptr[k_pos + i] : (SA)0;
                    }
                } else {
                    const int block_idx = k_pos / (16 * nl);
                    const short il = (k_pos / 16) % nl;

                    device const block_q * row_ptr = (device const block_q *)(srcA + args.nb01 * (ra + row) + offset0);

                    SA_4x4 temp_a;
                    mul_mm_tensor_dequant<SA, block_q, nl, dequantize_func, T0, T1>::apply(row_ptr + block_idx, il, temp_a, lut);

                    FOR_UNROLL (short i = 0; i < 16; i++) {
                        // Zero-pad A for K positions beyond valid range (handles partial K iterations)
                        sa[row * N_MM_NK_TOTAL + (k_base + i)] = (k_pos + i < K) ? temp_a[i/4][i%4] : (SA)0;
                    }
                }
            } else {
                // Zero-pad rows beyond matrix bounds
                FOR_UNROLL (short i = 0; i < 16; i++) {
                    sa[row * N_MM_NK_TOTAL + (k_base + i)] = (SA)0;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // === PHASE 2: Tensor matmul ===
        // Clamp the K extent of both operand tensors to the remaining valid K range so
        // the dynamic-K op never reads past the K extent of src1 (or the staged A tile).
        const int kExt = min(N_MM_NK_TOTAL, K - loop_k);

        auto tAv = tensor(sa, dextents<int32_t, 2>(kExt, NRA), array<int, 2>({1, N_MM_NK_TOTAL}));
        auto tBv = tensor(ptrB + loop_k + rb * strideB, dextents<int32_t, 2>(kExt, N - rb), array<int, 2>({1, strideB}));

        mm.run(tBv, tAv, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store result tile to output matrix (with batch offset)
    // a slice is not used because its byte offset is int32 and wraps at 2 GiB
    // ref: https://github.com/ggml-org/llama.cpp/pull/28748
    const int tileM = min(NRA, M - ra);
    const int tileN = min(NRB, N - rb);

    device float * dstTile = (device float *)dst + (uint64_t) im * N * M + (uint64_t) rb * M + ra;

    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

// whole sub-blocks: a thread unpacks 32 weights and reads their scales once, and a K step takes 64 weights
// same values as dequantize_*, sb = number of the 32 weights within the row
static inline void mul_mm_tensor_unpack(device const block_q4_K * x, int sb, threadgroup half4 * out) {
    const short p  = (sb % 8) / 2;
    const short hi = (sb % 8) & 1;

    x += sb / 8;

    const uchar2 sc = get_scale_min_k4_just2(2*p, hi, x->scales);
    const float  dl = float(x->d)    * sc[0];
    const float  ml = float(x->dmin) * sc[1];

    device const uint * q = (device const uint *) (x->qs + 32*p);

    FOR_UNROLL (short i = 0; i < 8; i++) {
        const uint v = (hi ? q[i] >> 4 : q[i]) & 0x0F0F0F0F;
        out[i] = half4(dl * float4(as_type<uchar4>(v)) - ml);
    }
}

static inline void mul_mm_tensor_unpack(device const block_q5_K * x, int sb, threadgroup half4 * out) {
    const short n  = sb % 8;
    const short p  = n / 2;
    const short hi = n & 1;

    x += sb / 8;

    const uchar2 sc = get_scale_min_k4_just2(2*p, hi, x->scales);
    const float  dl = float(x->d)    * sc[0];
    const float  ml = float(x->dmin) * sc[1];

    device const uint * q  = (device const uint *) (x->qs + 32*p);
    device const uint * qh = (device const uint *) (x->qh);

    FOR_UNROLL (short i = 0; i < 8; i++) {
        const uint v = ((hi ? q[i] >> 4 : q[i]) & 0x0F0F0F0F) | (((qh[i] >> n) & 0x01010101) << 4);
        out[i] = half4(dl * float4(as_type<uchar4>(v)) - ml);
    }
}

static inline void mul_mm_tensor_unpack(device const block_q6_K * x, int sb, threadgroup half4 * out) {
    const short n = sb % 8;
    const short g = n / 4;
    const short r = n % 4;

    x += sb / 8;

    // the block is only aligned to 2 bytes
    device const packed_uchar4 * ql = (device const packed_uchar4 *) (x->ql + 64*g + 32*(r & 1));
    device const packed_uchar4 * qh = (device const packed_uchar4 *) (x->qh + 32*g);

    const float2 dl = float(x->d) * float2(x->scales[2*n], x->scales[2*n + 1]);

    FOR_UNROLL (short i = 0; i < 8; i++) {
        const uint l = as_type<uint>(uchar4(ql[i]));
        const uint h = as_type<uint>(uchar4(qh[i]));
        const uint v = ((r > 1 ? l >> 4 : l) & 0x0F0F0F0F) | (((h >> (2*r)) & 0x03030303) << 4);
        const float d = dl[i/4];
        out[i] = half4(d * float4(as_type<uchar4>(v)) - d*32.0f);
    }
}

template<typename block_q, int NRB, typename T1 = float>
kernel void kernel_mul_mm_tensor_sub(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        threadgroup  half * sa [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;

    const int im  = tgpig.z;
    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;

    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;

    constexpr int NRA = 64;
    constexpr int NK  = 64; // the 128 threads unpack 32 weights each, K is a multiple of 256

    const int ra = tgpig.y * NRA;
    const int rb = tgpig.x * NRB;

    device T1 * ptrB = (device T1 *)(srcB + args.nb12*i12 + args.nb13*i13);
    const int strideB = args.nb11 / sizeof(T1);

    auto tA = tensor(sa,   dextents<int32_t, 2>(NK, NRA));
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, strideB}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    const int row = tiitg / 2;
    const int sbk = tiitg % 2;

    const bool valid = ra + row < M;

    device const block_q * x = (device const block_q *)(srcA + args.nb01 * (uint64_t) (valid ? ra + row : ra) + offset0);

    threadgroup half4 * out = (threadgroup half4 *) (sa + tiitg*32);

    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        if (valid) {
            mul_mm_tensor_unpack(x, loop_k/32 + sbk, out);
        } else if (loop_k == 0) {
            FOR_UNROLL (short i = 0; i < 8; i++) {
                out[i] = half4(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tAv = tensor(sa, dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, NK}));
        auto tBv = tensor(ptrB + loop_k + rb * strideB, dextents<int32_t, 2>(NK, N - rb), array<int, 2>({1, strideB}));

        mm.run(tBv, tAv, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int tileM = min(NRA, M - ra);
    const int tileN = min(NRB, N - rb);

    device float * dstTile = (device float *)dst + (uint64_t) im * N * M + (uint64_t) rb * M + ra;

    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

typedef decltype(kernel_mul_mm_tensor_sub<block_q4_K, 128>) mul_mm_tensor_sub_t;

// src1 rows per tile
template [[host_name("kernel_mul_mm_tensor_sub_q4_K_nr32")]]  kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q4_K, 32>;
template [[host_name("kernel_mul_mm_tensor_sub_q4_K_nr64")]]  kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q4_K, 64>;
template [[host_name("kernel_mul_mm_tensor_sub_q4_K_nr128")]] kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q4_K, 128>;
template [[host_name("kernel_mul_mm_tensor_sub_q5_K_nr32")]]  kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q5_K, 32>;
template [[host_name("kernel_mul_mm_tensor_sub_q5_K_nr64")]]  kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q5_K, 64>;
template [[host_name("kernel_mul_mm_tensor_sub_q5_K_nr128")]] kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q5_K, 128>;
template [[host_name("kernel_mul_mm_tensor_sub_q6_K_nr32")]]  kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q6_K, 32>;
template [[host_name("kernel_mul_mm_tensor_sub_q6_K_nr64")]]  kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q6_K, 64>;
template [[host_name("kernel_mul_mm_tensor_sub_q6_K_nr128")]] kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q6_K, 128>;

// src1 converted to 16 bit beforehand (GGML_METAL_MM_F16_ACT)
template [[host_name("kernel_mul_mm_tensor_sub_q4_K_nr32_f16")]]  kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q4_K, 32, half>;
template [[host_name("kernel_mul_mm_tensor_sub_q4_K_nr64_f16")]]  kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q4_K, 64, half>;
template [[host_name("kernel_mul_mm_tensor_sub_q4_K_nr128_f16")]] kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q4_K, 128, half>;
template [[host_name("kernel_mul_mm_tensor_sub_q5_K_nr32_f16")]]  kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q5_K, 32, half>;
template [[host_name("kernel_mul_mm_tensor_sub_q5_K_nr64_f16")]]  kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q5_K, 64, half>;
template [[host_name("kernel_mul_mm_tensor_sub_q5_K_nr128_f16")]] kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q5_K, 128, half>;
template [[host_name("kernel_mul_mm_tensor_sub_q6_K_nr32_f16")]]  kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q6_K, 32, half>;
template [[host_name("kernel_mul_mm_tensor_sub_q6_K_nr64_f16")]]  kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q6_K, 64, half>;
template [[host_name("kernel_mul_mm_tensor_sub_q6_K_nr128_f16")]] kernel mul_mm_tensor_sub_t kernel_mul_mm_tensor_sub<block_q6_K, 128, half>;

// src0 is already stored in the operand type, so the A operand can wrap device memory directly
template<typename SA, typename T1>
kernel void kernel_mul_mm_tensor_direct(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]]) {
    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;

    const int im  = tgpig.z;
    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;

    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;

    constexpr int NRB = SZ_SIMDGROUP * N_MM_BLOCK_X * N_MM_SIMD_GROUP_X;
    constexpr int NRA = SZ_SIMDGROUP * N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y;

    const int ra = tgpig.y * NRA;
    const int rb = tgpig.x * NRB;

    // clamp the tiles so that the device reads stay in bounds
    const int tileM = min(NRA, M - ra);
    const int tileN = min(NRB, N - rb);

    const int strideA = args.nb01 / sizeof(SA);
    const int strideB = args.nb11 / sizeof(T1);

    auto tA = tensor((device SA *)(srcA + offset0 + (uint64_t) ra * args.nb01),
                     dextents<int32_t, 2>(K, tileM), array<int, 2>({1, strideA}));

    auto tB = tensor((device T1 *)(srcB + args.nb12*i12 + args.nb13*i13 + (uint64_t) rb * args.nb11),
                     dextents<int32_t, 2>(K, tileN), array<int, 2>({1, strideB}));

    // note: K is dynamic_extent, the op reads it from the operand extents
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    mm.run(tB, tA, cT);

    // a slice is not used because its byte offset is int32 and wraps at 2 GiB
    // ref: https://github.com/ggml-org/llama.cpp/pull/28748
    device float * dstTile = (device float *)dst + (uint64_t) im * N * M + (uint64_t) rb * M + ra;

    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

template<typename S0, typename S1, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S0>::type &), typename T0, typename T1>
kernel void kernel_mul_mm_id_tensor(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using S0_4x4 = typename value_type_4x4<S0>::type;
    using S0_8x8 = typename value_type_8x8<S0>::type;
    using S1_2x4 = typename value_type_2x4<S1>::type;
    using S1_8x8 = typename value_type_8x8<S1>::type;
    using T0_4x4 = typename value_type_4x4<T0>::type;
    using T1_2x4 = typename value_type_2x4<T1>::type;

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + NR0*NK*sizeof(S0));

    threadgroup float * sc = (threadgroup float *)(shmem);

#if defined(GGML_METAL_HAS_BF16)
    constexpr bool use_lut = is_same<block_q, block_f8_e4m3>::value && (is_same<S0, half>::value || is_same<S0, bfloat>::value);
#else
    constexpr bool use_lut = is_same<S0, half>::value && is_same<block_q, block_f8_e4m3>::value;
#endif

    threadgroup S0 * lut = (threadgroup S0 *)(shmem + NR0*NK*sizeof(S0) + NR1*NK*sizeof(S1));
    if (use_lut) {
        for (int i = tiitg; i < 256; i += N_SIMDWIDTH*4) {
            lut[i] = (S0) f8_e4m3_to_fp32(i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int tile = tgpig.x; // entry tile, described by the prepass
    const int r0   = tgpig.y*NR0;

    device const uint32_t * tpe_u32 = (device const uint32_t *) (htpe);
    device const int32_t  * ids_i32 = (device const int32_t  *) (hids);

    // the prepass emits one (expert, first entry, valid rows) descriptor per tile that has
    // work - the grid is sized by a static upper bound, so the tail early exits
    if (tile >= (int) tpe_u32[0]) {
        return;
    }

    const int im  = tpe_u32[1 + 3*tile];     // expert
    const int idb = tpe_u32[1 + 3*tile + 1]; // first entry of this tile in hids

    // number of entries in this tile, always <= NR1
    const short nr1 = (short) ((tpe_u32[1 + 3*tile + 2] < NR1) ? tpe_u32[1 + 3*tile + 2] : NR1);

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63

    const short il0 = (tiitg % NL0);

    const short i13 = 0;

    const uint64_t offset0 = im*args.nb02 + i13*args.nb03;
    const short    offset1 = il0/nl;

    const short iy = 8*(tiitg % NL1);

    // skip the upper half of the token tile when the expert did not fill it
    constexpr short NR1H = NR1/2;

    auto tA  = tensor<threadgroup S0, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));

    // sb is [NR1][NK] row-major
    auto tB0 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb,             dextents<int32_t, 2>(NK, NR1H));
    auto tB1 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb + NR1H*NK,   dextents<int32_t, 2>(NK, NR1H));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NR1H, NR0, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;


    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    short il = il0;

    const int id = ids_i32[idb + lr1];

    const short i11 = (id % args.ne20) % args.ne11;
    const int   i12 = (id / args.ne20);

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*i11
        + args.nb10*iy);

    const bool has_hi = nr1 > NR1H;

    auto cT0 = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tA), float>();
    auto cT1 = mm.get_destination_cooperative_tensor<decltype(tB1), decltype(tA), float>();

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = i%8;
                const short ly = (tiitg/NL0)%8;
                //const short lx = (tiitg/NL0)%8;
                //const short ly = i%8;

                *(sa + NK*(8*sy + ly) + 8*sx + lx) = loop_k + 16*il + i < args.ne00 ? (S0) *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            mul_mm_tensor_dequant<S0, block_q, nl, dequantize_func, T0, T1>::apply(x, il, temp_a, lut);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = i%8;
                const short ly = (tiitg/NL0)%8;
                //const short lx = (tiitg/NL0)%8;
                //const short ly = i%8;

                *(sa + NK*(8*sy + ly) + 8*sx + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;
                //const short lx = (tiitg/NL1)%8;
                //const short ly = i;

                *(sb + NK*(8*sy + ly) + 8*sx + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

            //const short lx = i;
            const short ly = (tiitg/NL1)%8;
            //const short lx = (tiitg/NL1)%8;
            //const short ly = i;

            *(threadgroup S1_2x4 *)(sb + NK*(8*sy + ly) + 8*sx) = (S1_2x4)(*((device T1_2x4 *) y));
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA  = tA.slice(0, 0);
        auto sB0 = tB0.slice(0, 0);

        mm.run(sB0, sA, cT0);

        if (has_hi) {
            auto sB1 = tB1.slice(0, 0);

            mm.run(sB1, sA, cT1);
        }
    }

    // block is smaller than 64x32, we should avoid writing data outside of the matrix
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tC0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc,             dextents<int32_t, 2>(NR0, NR1H));
    cT0.store(tC0);

    if (has_hi) {
        auto tC1 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + NR1H*NR0, dextents<int32_t, 2>(NR0, NR1H));
        cT1.store(tC1);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short j = sgitg; j < nr1; j += 4) {
        const int id = ids_i32[idb + j];

        const short ide = id % args.ne20;
        const int   idt = id / args.ne20;

        device float  * D  = (device float  *) dst + r0 + (uint64_t) ide*args.ne0 + (uint64_t) idt*args.ne1*args.ne0;
        device float4 * D4 = (device float4 *) D;

        threadgroup float  * C  = (threadgroup float  *) shmem + j*NR0;
        threadgroup float4 * C4 = (threadgroup float4 *) C;

        int i = tiisg;
        for (; i < nr0/4; i += 32) {
            *(D4 + i) = *(C4 + i);
        }

        i = (4*(nr0/4)) + tiisg;
        for (; i < nr0; i += 32) {
            *(D + i) = *(C + i);
        }
    }
}

// up to 64 entries of an expert per tile: the weights are unpacked once for all of them, whole sub-blocks per thread
// the products are those of kernel_mul_mm_id_tensor in the same order, 16 entries and 32 weights of K at a time
template<typename block_q>
kernel void kernel_mul_mm_id_tensor_sub(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const uint32_t * htpe,
        device const  int32_t * hids,
        device       char * dst,
        threadgroup  half * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64;
    constexpr int NR1 = 64;
    constexpr int NRF = 16; // entries per product
    constexpr int NK  = 64; // the 128 threads unpack 32 weights each, K is a multiple of 256
    constexpr int NKF = 32; // K per product

    // the grid is sized by a static upper bound, so the tail early exits
    const int tile = tgpig.x;
    if (tile >= (int) htpe[0]) {
        return;
    }

    const int im  = htpe[1 + 3*tile];     // expert
    const int idb = htpe[1 + 3*tile + 1]; // first entry of this tile in hids

    const short nr1 = (short) min(htpe[1 + 3*tile + 2], (uint32_t) NR1);
    const short nf  = (nr1 + NRF - 1)/NRF;

    const int   r0  = tgpig.y*NR0;
    const short nr0 = min(args.ne0 - r0, NR0);

    threadgroup half * sa = shmem;
    threadgroup half * sb = shmem + NR0*NK;

    const short row = tiitg/2;
    const short sbk = tiitg%2;

    // rows outside of the matrix repeat its last row and are not stored
    device const block_q * x = (device const block_q *) (src0 + args.nb01*(r0 + min(row, (short) (nr0 - 1))) + im*args.nb02);

    const bool has_y = row < nf*NRF;

    const int id = hids[idb + min(row, (short) (nr1 - 1))];

    device const float4 * y = (device const float4 *) (src1
        + args.nb12*(id / args.ne20)
        + args.nb11*((id % args.ne20) % args.ne11)) + 8*sbk;

    threadgroup half4 * outa = (threadgroup half4 *) (sa + tiitg*32);
    threadgroup half4 * outb = (threadgroup half4 *) (sb + tiitg*32);

    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));

    auto tB0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb + 0*NRF*NK, dextents<int32_t, 2>(NK, NRF));
    auto tB1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb + 1*NRF*NK, dextents<int32_t, 2>(NK, NRF));
    auto tB2 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb + 2*NRF*NK, dextents<int32_t, 2>(NK, NRF));
    auto tB3 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sb + 3*NRF*NK, dextents<int32_t, 2>(NK, NRF));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NRF, NR0, NKF, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT0 = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tA), float>();
    auto cT1 = mm.get_destination_cooperative_tensor<decltype(tB1), decltype(tA), float>();
    auto cT2 = mm.get_destination_cooperative_tensor<decltype(tB2), decltype(tA), float>();
    auto cT3 = mm.get_destination_cooperative_tensor<decltype(tB3), decltype(tA), float>();

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        mul_mm_tensor_unpack(x, loop_k/32 + sbk, outa);

        if (has_y) {
            FOR_UNROLL (short i = 0; i < 8; i++) {
                outb[i] = half4(y[loop_k/4 + i]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short kf = 0; kf < NK; kf += NKF) {
            auto sA = tA.slice(kf, 0);

            auto sB0 = tB0.slice(kf, 0);
            mm.run(sB0, sA, cT0);

            if (nf > 1) {
                auto sB1 = tB1.slice(kf, 0);
                mm.run(sB1, sA, cT1);
            }

            if (nf > 2) {
                auto sB2 = tB2.slice(kf, 0);
                mm.run(sB2, sA, cT2);
            }

            if (nf > 3) {
                auto sB3 = tB3.slice(kf, 0);
                mm.run(sB3, sA, cT3);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // stage the 64x64 floats, a tile can be smaller than that
    threadgroup float * sc = (threadgroup float *) shmem;

    auto tC0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + 0*NRF*NR0, dextents<int32_t, 2>(NR0, NRF));
    cT0.store(tC0);

    if (nf > 1) {
        auto tC1 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + 1*NRF*NR0, dextents<int32_t, 2>(NR0, NRF));
        cT1.store(tC1);
    }

    if (nf > 2) {
        auto tC2 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + 2*NRF*NR0, dextents<int32_t, 2>(NR0, NRF));
        cT2.store(tC2);
    }

    if (nf > 3) {
        auto tC3 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + 3*NRF*NR0, dextents<int32_t, 2>(NR0, NRF));
        cT3.store(tC3);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short j = sgitg; j < nr1; j += 4) {
        const int ident = hids[idb + j];

        device float * D = (device float *) dst + r0
            + (uint64_t) (ident % args.ne20)*args.ne0
            + (uint64_t) (ident / args.ne20)*args.ne1*args.ne0;

        threadgroup const float * C = sc + j*NR0;

        for (int i = tiisg; i < nr0; i += 32) {
            D[i] = C[i];
        }
    }
}

#if defined(GGML_METAL_HAS_OS_26_2) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ >= 260200
// scale and minimum of the two halves of sub-block n (32 weights), and four of its weights: the values of mul_mm_tensor_unpack
static inline void nax_sub_scale(device const block_q4_K * x, short n, thread float * dl, thread float * ml) {
    const uchar2 sc = get_scale_min_k4_just2(2*(n/2), n & 1, x->scales);
    dl[0] = dl[1] = float(x->d)    * sc[0];
    ml[0] = ml[1] = float(x->dmin) * sc[1];
}

static inline void nax_sub_scale(device const block_q5_K * x, short n, thread float * dl, thread float * ml) {
    const uchar2 sc = get_scale_min_k4_just2(2*(n/2), n & 1, x->scales);
    dl[0] = dl[1] = float(x->d)    * sc[0];
    ml[0] = ml[1] = float(x->dmin) * sc[1];
}

static inline void nax_sub_scale(device const block_q6_K * x, short n, thread float * dl, thread float * ml) {
    FOR_UNROLL (short i = 0; i < 2; i++) {
        dl[i] = float(x->d) * x->scales[2*n + i];
        ml[i] = dl[i]*32.0f;
    }
}

static inline uint nax_sub_bits(device const block_q4_K * x, short n, short i) {
    const uint q = ((device const uint *) (x->qs + 32*(n/2)))[i];
    return ((n & 1) ? q >> 4 : q) & 0x0F0F0F0F;
}

static inline uint nax_sub_bits(device const block_q5_K * x, short n, short i) {
    const uint q = ((device const uint *) (x->qs + 32*(n/2)))[i];
    const uint h = ((device const uint *) (x->qh))[i];
    return (((n & 1) ? q >> 4 : q) & 0x0F0F0F0F) | (((h >> n) & 0x01010101) << 4);
}

static inline uint nax_sub_bits(device const block_q6_K * x, short n, short i) {
    const short g = n/4;
    const short r = n%4;
    const uint  l = as_type<uint>(uchar4(((device const packed_uchar4 *) (x->ql + 64*g + 32*(r & 1)))[i]));
    const uint  h = as_type<uint>(uchar4(((device const packed_uchar4 *) (x->qh + 32*g))[i]));
    return ((r > 1 ? l >> 4 : l) & 0x0F0F0F0F) | (((h >> (2*r)) & 0x03030303) << 4);
}

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
// weights il*4 to il*4 + 3 of the 32 weights of sub-block n, for one row of the weights
template<typename block_q>
static inline void nax_sub_load(device const block_q * xb, int kb, short n, short q, thread half4 (& v)[2]) {
    device const block_q * x = xb + kb;

    float dl[2];
    float ml[2];
    nax_sub_scale(x, n, dl, ml);

    FOR_UNROLL (short kk = 0; kk < 2; ++kk) {
        v[kk] = half4(dl[kk]*float4(as_type<uchar4>(nax_sub_bits(x, n, kk*4 + q))) - ml[kk]);
    }
}

// the 4-bit floats of MXFP4 and NVFP4 in the low nibbles of w, times 2^-14: exponent and mantissa in the low bits of a half
static inline float4 nax_e2m1(uint w) {
    const ushort4 c = ushort4(as_type<uchar4>(w & 0x0F0F0F0F));
    return float4(as_type<half4>(((c & 7) << 9) | ((c & 8) << 12)));
}

// a block has 64 weights with 4 scales. the 16 weights of a scale are the low nibbles of its 8 bytes, then the high nibbles
static inline void nax_sub_load(device const block_nvfp4 * xb, int kb, short n, short q, thread half4 (& v)[2]) {
    device const block_nvfp4 & x = xb[kb*4 + n/2];

    FOR_UNROLL (short kk = 0; kk < 2; ++kk) {
        const short s = (n & 1)*2 + kk;
        const uint  w = ((device const uint *) x.qs)[s*2 + (q & 1)];

        v[kk] = half4(ue4m3_to_fp32(x.d[s])*16384.0f*nax_e2m1(q > 1 ? w >> 4 : w));
    }
}

// a block has 32 weights with one scale, the low nibbles of its 16 bytes are the first half
static inline void nax_sub_load(device const block_mxfp4 * xb, int kb, short n, short q, thread half4 (& v)[2]) {
    device const block_mxfp4 & x = xb[kb*8 + n];

    const float d = e8m0_to_fp32(x.e)*16384.0f;
    const uint  w = as_type<uint>(uchar4(((device const packed_uchar4 *) x.qs)[q]));

    v[0] = half4(d*nax_e2m1(w));
    v[1] = half4(d*nax_e2m1(w >> 4));
}

// sub-blocks of 32 weights in group kb of 256 weights: always 8 for the K types, NVFP4 and MXFP4 rows can end inside a group
template<typename block_q>
static inline short nax_sub_count(device const block_q *, int, int) {
    return 8;
}

static inline short nax_sub_count(device const block_nvfp4 *, int ne00, int kb) {
    return (short) min(8, ne00/32 - kb*8);
}

static inline short nax_sub_count(device const block_mxfp4 *, int ne00, int kb) {
    return (short) min(8, ne00/32 - kb*8);
}
// SPDX-SnippetEnd

// GGML_METAL_MM_ID_NAX: the products of kernel_mul_mm_id_tensor_sub without threadgroup memory. Each simdgroup takes 32 rows of the
// weights and up to 16*TM entries of the expert, unpacks into registers and multiplies there, so no thread waits for another one
template<typename block_q, short TM>
[[kernel, max_total_threads_per_threadgroup(OP_MUL_MM_ID_NAX_SG*32)]]
void kernel_mul_mm_id_nax(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const uint32_t * htpe,
        device const  int32_t * hids,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short TN = 2; // 16 rows of the weights each

    // the grid is sized by a static upper bound, so the tail early exits
    const int tile = tgpig.y;
    if (tile >= (int) htpe[0]) {
        return;
    }

    const int im  = htpe[1 + 3*tile];     // expert
    const int idb = htpe[1 + 3*tile + 1]; // first entry of this tile in hids

    const short nr1 = (short) min(htpe[1 + 3*tile + 2], (uint32_t) (16*TM));
    const short nf  = (nr1 + 15)/16;

    // a simdgroup past the last row repeats the last ones: all of them have to reach the barriers
    const int n0 = min((int) (tgpig.x*OP_MUL_MM_ID_NAX_SG + sgitg)*(16*TN), args.ne0 - 16*TN);

    const short2 sc = nax_coord(tiisg);

    device const float   * pa[TM][2];
    device const block_q * pb[TN][2];

    // entries past the end repeat the last one and are not stored
    FOR_UNROLL (short mm = 0; mm < TM; ++mm) {
        FOR_UNROLL (short i = 0; i < 2; ++i) {
            const int id = hids[idb + min((short) (mm*16 + sc.y + i*8), (short) (nr1 - 1))];

            pa[mm][i] = (device const float *) (src1
                + args.nb12*(id / args.ne20)
                + args.nb11*((id % args.ne20) % args.ne11)) + sc.x;
        }
    }
    FOR_UNROLL (short nn = 0; nn < TN; ++nn) {
        FOR_UNROLL (short i = 0; i < 2; ++i) {
            pb[nn][i] = (device const block_q *) (src0 + args.nb02*im + args.nb01*(n0 + nn*16 + sc.y + i*8));
        }
    }

    vec<float, 8> c[TM][TN];
    FOR_UNROLL (short mm = 0; mm < TM; ++mm) {
        FOR_UNROLL (short nn = 0; nn < TN; ++nn) {
            c[mm][nn] = 0.0f;
        }
    }

    #pragma clang loop unroll(disable)
    for (int kb = 0; kb < (args.ne00 + 255)/256; ++kb) {
        const short ns = nax_sub_count(pb[0][0], args.ne00, kb);

        // keep the simdgroups of the threadgroup close together so that they hit the same cache lines
        threadgroup_barrier(mem_flags::mem_none);

        #pragma clang loop unroll(disable)
        for (short n = 0; n < ns; ++n) {
            volatile int compiler_barrier;

            vec<half, 8> b[TN][2];

            FOR_UNROLL (short nn = 0; nn < TN; ++nn) {
                FOR_UNROLL (short i = 0; i < 2; ++i) {
                    half4 v[2];
                    nax_sub_load(pb[nn][i], kb, n, sc.x/4, v);

                    FOR_UNROLL (short kk = 0; kk < 2; ++kk) {
                        b[nn][kk][i*4 + 0] = v[kk][0];
                        b[nn][kk][i*4 + 1] = v[kk][1];
                        b[nn][kk][i*4 + 2] = v[kk][2];
                        b[nn][kk][i*4 + 3] = v[kk][3];
                    }
                }
            }

            FOR_UNROLL (short mm = 0; mm < TM; ++mm) {
                if (mm < nf) {
                    vec<half, 8> a[2];

                    FOR_UNROLL (short i = 0; i < 2; ++i) {
                        FOR_UNROLL (short kk = 0; kk < 2; ++kk) {
                            const half4 v = half4(*((device const float4 *) (pa[mm][i] + kb*256 + n*32 + kk*16)));
                            a[kk][i*4 + 0] = v[0];
                            a[kk][i*4 + 1] = v[1];
                            a[kk][i*4 + 2] = v[2];
                            a[kk][i*4 + 3] = v[3];
                        }
                    }

                    FOR_UNROLL (short kk = 0; kk < 2; ++kk) {
                        nax_mma<float, half, half, true>(c[mm][0], c[mm][1], a[kk], b[0][kk], b[1][kk]);
                    }
                }
            }

            (void) compiler_barrier;
        }
    }

    FOR_UNROLL (short mm = 0; mm < TM; ++mm) {
        FOR_UNROLL (short i = 0; i < 2; ++i) {
            const short r = mm*16 + sc.y + i*8;
            if (r >= nr1) {
                continue;
            }

            const int id = hids[idb + r];

            device float * d = (device float *) dst + n0 + sc.x
                + (uint64_t) (id % args.ne20)*args.ne0
                + (uint64_t) (id / args.ne20)*args.ne1*args.ne0;

            FOR_UNROLL (short nn = 0; nn < TN; ++nn) {
                *((device float4 *) (d + nn*16)) = float4(c[mm][nn][i*4 + 0], c[mm][nn][i*4 + 1], c[mm][nn][i*4 + 2], c[mm][nn][i*4 + 3]);
            }
        }
    }
}

constant bool FC_indexer_nax_w_const [[function_constant(FC_LIGHTNING_INDEXER + 1)]]; // head weights = args.w_val
constant bool FC_indexer_nax_gather  [[function_constant(FC_LIGHTNING_INDEXER + 2)]]; // key i is the k row kcells[i]

// GGML_METAL_QSA_SCORES: kernel_lightning_indexer for 4 heads on the matrix units, no threadgroup memory and no barriers. Each simdgroup scores
// 8 queries (32 rows of heads) against 32 keys. Both operands are rounded to half as in kernel_lightning_indexer
template<typename TK>
kernel void kernel_lightning_indexer_nax(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        device const int32_t * kcells,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int i_kv    = (tgpig.x*OP_LIGHTNING_INDEXER_NAX_SG + sgitg)*32;
    const int i_batch = tgpig.y*8;
    const int i_s     = tgpig.z;

    // the grid covers whole threadgroups
    if (i_kv >= args.n_kv) {
        return;
    }

    const short2 sc = nax_coord(tiisg);

    // rows past the end repeat the last one and are not stored
    device const float * pq[2][2];
    device const TK    * pk[2][2];

    FOR_UNROLL (short mm = 0; mm < 2; ++mm) {
        FOR_UNROLL (short i = 0; i < 2; ++i) {
            const short r = mm*16 + i*8 + sc.y;

            const int ib = min(i_batch + r/4, args.n_batch - 1);
            const int ik = min(i_kv + r,      args.n_kv    - 1);

            pq[mm][i] = (device const float *) (q + (r%4)*args.nbq1 + ib*args.nbq2 + i_s*args.nbq3) + sc.x;
            pk[mm][i] = (device const TK    *) (k + (FC_indexer_nax_gather ? (int64_t) kcells[ik] : (int64_t) ik)*args.nbk2 + i_s*args.nbk3) + sc.x;
        }
    }

    vec<float, 8> c[2][2];
    FOR_UNROLL (short mm = 0; mm < 2; ++mm) {
        FOR_UNROLL (short nn = 0; nn < 2; ++nn) {
            c[mm][nn] = 0.0f;
        }
    }

    #pragma clang loop unroll(disable)
    for (short d = 0; d < OP_LIGHTNING_INDEXER_DK; d += 16) {
        volatile int compiler_barrier;

        vec<half, 8> a[2];
        vec<half, 8> b[2];

        FOR_UNROLL (short mm = 0; mm < 2; ++mm) {
            FOR_UNROLL (short i = 0; i < 2; ++i) {
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    a[mm][i*4 + j] = (half) pq[mm][i][d + j];
                    b[mm][i*4 + j] = (half) pk[mm][i][d + j];
                }
            }
        }

        FOR_UNROLL (short mm = 0; mm < 2; ++mm) {
            nax_mma<float, half, half, true>(c[mm][0], c[mm][1], a[mm], b[0], b[1]);
        }

        (void) compiler_barrier;
    }

    FOR_UNROLL (short mm = 0; mm < 2; ++mm) {
        FOR_UNROLL (short i = 0; i < 2; ++i) {
            const short r = mm*16 + i*8 + sc.y;

            const int  ib  = i_batch + r/4;
            const bool own = r%4 == 0 && ib < args.n_batch;

            const float wh = FC_indexer_nax_w_const ? args.w_val :
                ((device const float *) (w + min(ib, args.n_batch - 1)*args.nbw1 + i_s*args.nbw3))[r%4];

            device const half  * pm = (device const half  *) (m   + min(ib, args.n_batch - 1)*args.nbm1 + (i_s % args.mask_ne3)*args.nbm3);
            device       float * pd = (device       float *) (dst + min(ib, args.n_batch - 1)*args.nb1  + i_s*args.nb3);

            FOR_UNROLL (short nn = 0; nn < 2; ++nn) {
                // the 4 heads of a query lie in 4 lanes with the same columns
                float4 v = max(float4(c[mm][nn][i*4 + 0], c[mm][nn][i*4 + 1], c[mm][nn][i*4 + 2], c[mm][nn][i*4 + 3]), 0.0f)*wh;

                v += simd_shuffle_xor(v, 2);
                v += simd_shuffle_xor(v, 4);

                if (!own) {
                    continue;
                }

                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    const int ik = i_kv + nn*16 + sc.x + j;

                    if (ik < args.n_kv) {
                        if (args.m_range) {
                            device const int * pr = (device const int *) pm;

                            pd[ik] = ik >= pr[0] && ik < pr[1] ? v[j] : -INFINITY;
                        } else {
                            pd[ik] = v[j] + (float) pm[ik];
                        }
                    }
                }
            }
        }
    }
}

typedef decltype(kernel_lightning_indexer_nax<half>) lightning_indexer_nax_t;

template [[host_name("kernel_lightning_indexer_nax_f16")]] kernel lightning_indexer_nax_t kernel_lightning_indexer_nax<half>;
template [[host_name("kernel_lightning_indexer_nax_f32")]] kernel lightning_indexer_nax_t kernel_lightning_indexer_nax<float>;

typedef decltype(kernel_mul_mm_id_nax<block_q4_K, 4>) mul_mm_id_nax_t;

template [[host_name("kernel_mul_mm_id_nax_q4_K_nr64")]] kernel mul_mm_id_nax_t kernel_mul_mm_id_nax<block_q4_K, 4>;
template [[host_name("kernel_mul_mm_id_nax_q5_K_nr64")]] kernel mul_mm_id_nax_t kernel_mul_mm_id_nax<block_q5_K, 4>;
template [[host_name("kernel_mul_mm_id_nax_q6_K_nr64")]] kernel mul_mm_id_nax_t kernel_mul_mm_id_nax<block_q6_K, 4>;
template [[host_name("kernel_mul_mm_id_nax_nvfp4_nr64")]] kernel mul_mm_id_nax_t kernel_mul_mm_id_nax<block_nvfp4, 4>;
template [[host_name("kernel_mul_mm_id_nax_mxfp4_nr64")]] kernel mul_mm_id_nax_t kernel_mul_mm_id_nax<block_mxfp4, 4>;
template [[host_name("kernel_mul_mm_id_nax_q4_K_nr32")]] kernel mul_mm_id_nax_t kernel_mul_mm_id_nax<block_q4_K, 2>;
template [[host_name("kernel_mul_mm_id_nax_q5_K_nr32")]] kernel mul_mm_id_nax_t kernel_mul_mm_id_nax<block_q5_K, 2>;
template [[host_name("kernel_mul_mm_id_nax_q6_K_nr32")]] kernel mul_mm_id_nax_t kernel_mul_mm_id_nax<block_q6_K, 2>;
template [[host_name("kernel_mul_mm_id_nax_nvfp4_nr32")]] kernel mul_mm_id_nax_t kernel_mul_mm_id_nax<block_nvfp4, 2>;
template [[host_name("kernel_mul_mm_id_nax_mxfp4_nr32")]] kernel mul_mm_id_nax_t kernel_mul_mm_id_nax<block_mxfp4, 2>;
#endif

typedef decltype(kernel_mul_mm_id_tensor_sub<block_q4_K>) mul_mm_id_tensor_sub_t;

template [[host_name("kernel_mul_mm_id_tensor_sub_q4_K")]] kernel mul_mm_id_tensor_sub_t kernel_mul_mm_id_tensor_sub<block_q4_K>;
template [[host_name("kernel_mul_mm_id_tensor_sub_q5_K")]] kernel mul_mm_id_tensor_sub_t kernel_mul_mm_id_tensor_sub<block_q5_K>;
template [[host_name("kernel_mul_mm_id_tensor_sub_q6_K")]] kernel mul_mm_id_tensor_sub_t kernel_mul_mm_id_tensor_sub<block_q6_K>;

// matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm_tensor<half, half, float4x4, 1, dequantize_f32, float, float>) mul_mm_tensor_t;

template [[host_name("kernel_mul_mm_tensor_f32_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, float4x4, 1, dequantize_f32, float, float>;
template [[host_name("kernel_mul_mm_tensor_f16_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, half4x4,  1, dequantize_f16, half,  float>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_tensor_f32_f32_prec_bf16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<bfloat, bfloat, float4x4, 1, dequantize_f32, float, float>;
#endif


#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_tensor_bf16_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<bfloat, bfloat, bfloat4x4, 1, dequantize_bf16, bfloat, float>;
template [[host_name("kernel_mul_mm_tensor_bf16_bf16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<bfloat, bfloat, bfloat4x4, 1, dequantize_bf16, bfloat, bfloat>;
template [[host_name("kernel_mul_mm_tensor_f8_e4m3_bf16")]]kernel mul_mm_tensor_t kernel_mul_mm_tensor<bfloat, bfloat, block_f8_e4m3, 2, dequantize_f8_e4m3, float, bfloat>;
#endif
template [[host_name("kernel_mul_mm_tensor_q1_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q1_0,    8,     dequantize_q1_0,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q2_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q2_0,    4,     dequantize_q2_0,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q4_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_0,    2,     dequantize_q4_0,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q4_1_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_1,    2,     dequantize_q4_1,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q5_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_0,    2,     dequantize_q5_0,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q5_1_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_1,    2,     dequantize_q5_1,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q8_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q8_0,    2,     dequantize_q8_0,    float, float>;
template [[host_name("kernel_mul_mm_tensor_f8_e4m3_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_f8_e4m3, 2,     dequantize_f8_e4m3, float, float>;
template [[host_name("kernel_mul_mm_tensor_mxfp4_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_mxfp4,   2,     dequantize_mxfp4,   float, float>;
template [[host_name("kernel_mul_mm_tensor_nvfp4_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_nvfp4,   4,     dequantize_nvfp4,   float, float>;
template [[host_name("kernel_mul_mm_tensor_q2_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q3_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q4_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q5_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q6_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_tensor_iq2_xxs_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_tensor_iq2_xs_f32")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_tensor_iq3_xxs_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_tensor_iq3_s_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_tensor_iq2_s_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_tensor_iq1_s_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_tensor_iq1_m_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_tensor_iq4_nl_f32")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_tensor_iq4_xs_f32")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_tensor_tq2_0_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;
template [[host_name("kernel_mul_mm_tensor_tq1_0_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_tq1_0,   QK_NL, dequantize_tq1_0,   float, float>;

// tiles of 32 src1 rows for small batches: a tile of 128 rows costs the same for 17 rows as for 128
template [[host_name("kernel_mul_mm_tensor_nr32_q1_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q1_0,    8,     dequantize_q1_0,    float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_q2_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q2_0,    4,     dequantize_q2_0,    float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_q4_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_0,    2,     dequantize_q4_0,    float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_q4_1_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_1,    2,     dequantize_q4_1,    float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_q5_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_0,    2,     dequantize_q5_0,    float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_q5_1_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_1,    2,     dequantize_q5_1,    float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_q8_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q8_0,    2,     dequantize_q8_0,    float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_mxfp4_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_mxfp4,   2,     dequantize_mxfp4,   float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_nvfp4_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_nvfp4,   4,     dequantize_nvfp4,   float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_q2_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_q3_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_q4_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_q5_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_q6_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_iq2_xxs_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_iq2_xs_f32")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_iq3_xxs_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_iq3_s_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_iq2_s_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_iq1_s_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_iq1_m_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_iq4_nl_f32")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_iq4_xs_f32")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_tq2_0_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float, 32>;
template [[host_name("kernel_mul_mm_tensor_nr32_tq1_0_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_tq1_0,   QK_NL, dequantize_tq1_0,   float, float, 32>;

template [[host_name("kernel_mul_mm_tensor_f32_f16")]]     kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, float4x4,      1,     dequantize_f32,     float, half>;
template [[host_name("kernel_mul_mm_tensor_f16_f16")]]     kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, half4x4,       1,     dequantize_f16,     half,  half>;
template [[host_name("kernel_mul_mm_tensor_q1_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q1_0,    8,     dequantize_q1_0,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q2_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q2_0,    4,     dequantize_q2_0,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q4_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_0,    2,     dequantize_q4_0,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q4_1_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_1,    2,     dequantize_q4_1,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q5_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_0,    2,     dequantize_q5_0,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q5_1_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_1,    2,     dequantize_q5_1,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q8_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q8_0,    2,     dequantize_q8_0,    float, half>;
template [[host_name("kernel_mul_mm_tensor_f8_e4m3_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_f8_e4m3, 2,     dequantize_f8_e4m3, float, half>;
template [[host_name("kernel_mul_mm_tensor_mxfp4_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_mxfp4,   2,     dequantize_mxfp4,   float, half>;
template [[host_name("kernel_mul_mm_tensor_nvfp4_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_nvfp4,   4,     dequantize_nvfp4,   float, half>;
template [[host_name("kernel_mul_mm_tensor_q2_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q3_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q4_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q5_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q6_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, half>;
template [[host_name("kernel_mul_mm_tensor_iq2_xxs_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, half>;
template [[host_name("kernel_mul_mm_tensor_iq2_xs_f16")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, half>;
template [[host_name("kernel_mul_mm_tensor_iq3_xxs_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, half>;
template [[host_name("kernel_mul_mm_tensor_iq3_s_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, half>;
template [[host_name("kernel_mul_mm_tensor_iq2_s_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, half>;
template [[host_name("kernel_mul_mm_tensor_iq1_s_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, half>;
template [[host_name("kernel_mul_mm_tensor_iq1_m_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, half>;
template [[host_name("kernel_mul_mm_tensor_iq4_nl_f16")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, half>;
template [[host_name("kernel_mul_mm_tensor_iq4_xs_f16")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, half>;
template [[host_name("kernel_mul_mm_tensor_tq2_0_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, half>;
template [[host_name("kernel_mul_mm_tensor_tq1_0_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_tq1_0,   QK_NL, dequantize_tq1_0,   float, half>;

//
// direct matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm_tensor_direct<half,   float>) mul_mm_tensor_direct_f16_f32_t;
typedef decltype(kernel_mul_mm_tensor_direct<half,   half>)  mul_mm_tensor_direct_f16_f16_t;

template [[host_name("kernel_mul_mm_tensor_direct_f16_f32")]] kernel mul_mm_tensor_direct_f16_f32_t kernel_mul_mm_tensor_direct<half,   float>;
template [[host_name("kernel_mul_mm_tensor_direct_f16_f16")]] kernel mul_mm_tensor_direct_f16_f16_t kernel_mul_mm_tensor_direct<half,   half>;

#if defined(GGML_METAL_HAS_BF16)
typedef decltype(kernel_mul_mm_tensor_direct<bfloat, float>)  mul_mm_tensor_direct_bf16_f32_t;
typedef decltype(kernel_mul_mm_tensor_direct<bfloat, bfloat>) mul_mm_tensor_direct_bf16_bf16_t;

template [[host_name("kernel_mul_mm_tensor_direct_bf16_f32")]] kernel mul_mm_tensor_direct_bf16_f32_t kernel_mul_mm_tensor_direct<bfloat, float>;
template [[host_name("kernel_mul_mm_tensor_direct_bf16_bf16")]] kernel mul_mm_tensor_direct_bf16_bf16_t kernel_mul_mm_tensor_direct<bfloat, bfloat>;
#endif

//
// indirect matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm_id_tensor<half, half, float4x4, 1, dequantize_f32, float, float>) mul_mm_id_tensor_t;

template [[host_name("kernel_mul_mm_id_tensor_f32_f32")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, float4x4, 1, dequantize_f32, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_f16_f32")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, half4x4,  1, dequantize_f16, half,  float>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_bf16_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, bfloat4x4, 1, dequantize_bf16, bfloat, float>;
#endif
template [[host_name("kernel_mul_mm_id_tensor_q1_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q1_0, 8, dequantize_q1_0, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q2_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q2_0, 4, dequantize_q2_0, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_0, 2, dequantize_q4_0, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_1_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_1, 2, dequantize_q4_1, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_0, 2, dequantize_q5_0, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_1_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_1, 2, dequantize_q5_1, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q8_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q8_0, 2, dequantize_q8_0, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_f8_e4m3_f32")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_f8_e4m3, 2, dequantize_f8_e4m3, float, float>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_mxfp4_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, block_mxfp4, 2, dequantize_mxfp4, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_nvfp4_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, block_nvfp4, 4, dequantize_nvfp4, float, float>;
#else
template [[host_name("kernel_mul_mm_id_tensor_mxfp4_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_mxfp4, 2, dequantize_mxfp4, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_nvfp4_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_nvfp4, 4, dequantize_nvfp4, float, float>;
#endif
template [[host_name("kernel_mul_mm_id_tensor_q2_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q3_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q6_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xxs_f32")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xs_f32")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_xxs_f32")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_s_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_s_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_s_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_m_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_nl_f32")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_xs_f32")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_tq2_0_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_tq1_0_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_tq1_0,   QK_NL, dequantize_tq1_0,   float, float>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_f32_f32_prec_bf16")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, float4x4, 1, dequantize_f32, float, float>;
#endif

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_f16_f32_prec_bf16")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, half4x4,       1,     dequantize_f16,     half,  float>;
template [[host_name("kernel_mul_mm_id_tensor_q1_0_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q1_0,    8,     dequantize_q1_0,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q2_0_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q2_0,    4,     dequantize_q2_0,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_0_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q4_0,    2,     dequantize_q4_0,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_1_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q4_1,    2,     dequantize_q4_1,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_0_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q5_0,    2,     dequantize_q5_0,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_1_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q5_1,    2,     dequantize_q5_1,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q8_0_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q8_0,    2,     dequantize_q8_0,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q2_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q3_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q6_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xxs_f32_prec_bf16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xs_f32_prec_bf16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_xxs_f32_prec_bf16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_s_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_s_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_s_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_m_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_nl_f32_prec_bf16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_xs_f32_prec_bf16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_tq2_0_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_tq1_0_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_tq1_0,   QK_NL, dequantize_tq1_0,   float, float>;
#endif

template [[host_name("kernel_mul_mm_id_tensor_f32_f16")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, float4x4,   1, dequantize_f32,  float, half>;
template [[host_name("kernel_mul_mm_id_tensor_f16_f16")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, half4x4,    1, dequantize_f16,  half,  half>;
template [[host_name("kernel_mul_mm_id_tensor_q1_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q1_0, 8, dequantize_q1_0, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q2_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q2_0, 4, dequantize_q2_0, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q4_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_0, 2, dequantize_q4_0, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q4_1_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_1, 2, dequantize_q4_1, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q5_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_0, 2, dequantize_q5_0, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q5_1_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_1, 2, dequantize_q5_1, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q8_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q8_0, 2, dequantize_q8_0, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_f8_e4m3_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_f8_e4m3, 2, dequantize_f8_e4m3, float, half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_mxfp4_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, block_mxfp4, 2, dequantize_mxfp4, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_nvfp4_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, block_nvfp4, 4, dequantize_nvfp4, float, half>;
#else
template [[host_name("kernel_mul_mm_id_tensor_mxfp4_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_mxfp4, 2, dequantize_mxfp4, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_nvfp4_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_nvfp4, 4, dequantize_nvfp4, float, half>;
#endif
template [[host_name("kernel_mul_mm_id_tensor_q2_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q3_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q4_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q5_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q6_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xxs_f16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xs_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_xxs_f16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_s_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_s_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_s_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_m_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_nl_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_xs_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, half>;
template [[host_name("kernel_mul_mm_id_tensor_tq2_0_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_tq1_0_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_tq1_0,   QK_NL, dequantize_tq1_0,   float, half>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_f8_e4m3_bf16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, block_f8_e4m3, 2, dequantize_f8_e4m3, float, bfloat>;
#endif

#endif // GGML_METAL_HAS_TENSOR
