// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common.h"
#include "dequantize.h"

#ifdef GGML_METAL_HAS_TENSOR

constant bool FC_flash_attn_ext_tensor_has_mask  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 0)]];
constant bool FC_flash_attn_ext_tensor_has_sinks [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 1)]];
constant bool FC_flash_attn_ext_tensor_has_bias  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 2)]];
constant bool FC_flash_attn_ext_tensor_has_scap  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 3)]];
constant bool FC_flash_attn_ext_tensor_has_rel   [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 4)]];
constant bool FC_flash_attn_ext_tensor_has_kvpad [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 5)]];

constant int32_t FC_flash_attn_ext_tensor_rel_type [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 6)]];
// indexed bias: rel is the F32 table [n_bins, n_head, ne01*ne03], ib the bins [ne11, ne01*ne03]
constant bool    FC_flash_attn_ext_tensor_has_ib   [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 7)]];
constant int32_t FC_flash_attn_ext_tensor_gqa_fold [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 8)]];
constant int32_t FC_flash_attn_ext_tensor_nwg      [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 9)]];
constant bool    FC_flash_attn_ext_tensor_has_rows [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 10)]];

static inline float flash_attn_ext_tensor_rel_load(device const char * rel, int32_t i) {
    if (FC_flash_attn_ext_tensor_rel_type == 2) {
        // BF16 by bit shift: exact, and independent of GGML_METAL_HAS_BF16, which a precompiled library or Metal < 3.1 lacks
        return as_type<float>(((uint) ((device const ushort *) rel)[i]) << 16);
    }
    if (FC_flash_attn_ext_tensor_rel_type == 1) {
        return ((device const half *) rel)[i];
    }
    return ((device const float *) rel)[i];
}

// ref: https://arxiv.org/pdf/2307.08691.pdf
template<
    typename T,                                 // Q, K, V and P types
    short DK,                                   // K head size
    short DV,                                   // V head size
    short Q   = OP_FLASH_ATTN_EXT_TENSOR_NQPSG, // queries per threadgroup
    short C   = OP_FLASH_ATTN_EXT_TENSOR_NCPSG, // cache items per threadgroup
    short NSG = OP_FLASH_ATTN_EXT_TENSOR_NSG>   // number of simd groups
kernel void kernel_flash_attn_ext_tensor(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * blk,
        device       char * dst,
        device const char * pad,
        device const char * rel,
        device const char * ib,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NT = NW*NSG;
    constexpr short NQ = Q/NSG;
    constexpr short NC = C/NW; // columns per thread

    static_assert(DK % 4 == 0,  "DK must be divisible by 4");
    static_assert(Q % NSG == 0, "Q must be divisible by NSG");
    static_assert(C % NW == 0,  "C must be divisible by NW");
    static_assert(C == OP_FLASH_ATTN_EXT_TENSOR_NCPSG, "the pad pass fills chunks of OP_FLASH_ATTN_EXT_TENSOR_NCPSG");

    const int F   = FC_flash_attn_ext_tensor_gqa_fold > 1 ? FC_flash_attn_ext_tensor_gqa_fold : 1;
    // the KV chunks can be split over NWG workgroups, each writes a partial result like the vec kernel
    const int NWG = FC_flash_attn_ext_tensor_nwg > 1 ? FC_flash_attn_ext_tensor_nwg : 1;
    const int iwg = NWG > 1 ? tgpig[2]%NWG : 0;
    const int iq3 = NWG > 1 ? tgpig[2]/NWG : tgpig[2];
    const int iq2 = tgpig[1]*F;
    const int iq1 = tgpig[0]*Q;

    const short tiitg = sgitg*NW + tiisg;

    threadgroup T     * sq = (threadgroup T     *) shmem;       // [Q, DK] queries
    threadgroup float * ss = (threadgroup float *) (sq + Q*DK); // [Q, C]  scores
    threadgroup T     * sp = (threadgroup T     *) (ss + Q*C);  // [Q, C]  probabilities
    threadgroup float * sr = (threadgroup float *) (sp + Q*C);  // [Q]     per-row scale of O
    threadgroup int   * sf = (threadgroup int   *) (sr + Q);    // [1]     last iteration (ic0 + 1) that rescaled O

    q += iq2*args.nb02 + iq3*args.nb03;

    {
        const int ikv2 = iq2/(args.ne02/args.ne_12_2);
        const int ikv3 = iq3/(args.ne03/args.ne_12_3);

        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }

    // with softcap the scale is small (scale/softcap), so it is applied to the scores to keep the precision of Q
    const float qscale = FC_flash_attn_ext_tensor_has_scap ? 1.0f : args.scale;

    // load the queries, with the scale folded in
    for (int i = tiitg; i < Q*DK/4; i += NT) {
        const int j = i/(DK/4);
        const int qf = iq1 + j;
        const int it = F > 1 ? (qf / F) : qf;
        const int fh = F > 1 ? (qf % F) : 0;

        float4 q4 = 0.0f;
        if (it < args.ne01) {
            q4 = ((device const float4 *) (q + it*args.nb01 + fh*args.nb02))[i%(DK/4)];
        }

        ((threadgroup T4 *) sq)[i] = (T4) (q4*qscale);
    }

    device const half * pm[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;
        const int qf = iq1 + j;
        const int it = F > 1 ? (qf / F) : qf;
        const int ih = F > 1 ? (iq2 + (qf % F)) : iq2;

        pm[jj] = (device const half *) (mask + it*args.nb31 + (ih%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);
    }

    {
        const int qt    = Q / F;
        const int nblk1 = (args.ne01 + qt - 1)/qt;
        const int nblk0 = (args.ne11 + C - 1)/C;

        blk += (((iq3%args.ne33)*args.ne32 + (iq2%args.ne32))*nblk1 + (int) tgpig[0])*nblk0;
    }

    float M[NQ];
    float S[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        M[jj] = -FLT_MAX/2;
        S[jj] = 0.0f;
    }

    float slope = 1.0f;

    // ALiBi
    if (FC_flash_attn_ext_tensor_has_bias) {
        const short h = iq2;

        const float base = h < args.n_head_log2 ? args.m0 : args.m1;
        const short exph = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

        slope = pow(base, exph);
    }

    const int sk = args.ns10;
    const int sv = args.ns20;

    auto tq = tensor(sq, dextents<int32_t, 2>(DK, Q));
    auto ts = tensor(ss, dextents<int32_t, 2>(C,  Q));
    auto tp = tensor(sp, dextents<int32_t, 2>(C,  Q));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, C, DK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, DV, C, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    auto tv0 = tensor((device T *) v, dextents<int32_t, 2>(DV, C), array<int, 2>({1, sv}));

    // the O matrix from the paper
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] = 0.0f;
        }
    }

    if (tiitg == 0) {
        sf[0] = 0;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the host guarantees ne11 % C == 0, unless has_kvpad
    for (int ic0 = iwg, ic = iwg*C; ic < args.ne11; ic0 += NWG, ic += NWG*C) {
        const bool is_pad = FC_flash_attn_ext_tensor_has_kvpad && ic + C > args.ne11;
        const int  icr    = is_pad ? 0 : ic;

        if (is_pad) {
            k    = pad;
            v    = k + args.nb11*C*args.ne_12_2*args.ne_12_3;
            mask = v + args.nb21*C*args.ne_12_2*args.ne_12_3;

            const int ikv2 = iq2/(args.ne02/args.ne_12_2);
            const int ikv3 = iq3/(args.ne03/args.ne_12_3);

            k += (ikv2 + ikv3*args.ne_12_2)*args.nb11*C;
            v += (ikv2 + ikv3*args.ne_12_2)*args.nb21*C;

            FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
                const short j = jj*NSG + sgitg;
                const int qf = iq1 + j;
                const int it = F > 1 ? (qf / F) : qf;
                const int ih = F > 1 ? (iq2 + (qf % F)) : iq2;

                pm[jj] = (device const half *) mask + (iq1 + j)*C + (iq2%args.ne32)*(C*args.ne31) + (iq3%args.ne33)*(C*args.ne31*args.ne32);
                if (F > 1) {
                    pm[jj] = (device const half *) mask + it*C + (ih%args.ne32)*(C*args.ne31) + (iq3%args.ne33)*(C*args.ne31*args.ne32);
                }
            }
        }

        char blk_cur = 1;

        if (FC_flash_attn_ext_tensor_has_mask) {
            blk_cur = blk[ic0];

            if (blk_cur == 0) {
                continue;
            }
        }

        // K and V of this chunk, with row lists only
        device const char * kc = k;
        device const char * vc = v;

        // K/V row lists: from the cache at the first row of the run, or from the rows gathered by kernel_flash_attn_ext_rows_chunk
        // they are bound in place of the indexed bias, the two never meet
        if (FC_flash_attn_ext_tensor_has_rows) {
            device const char * rows = ib;

            const int32_t nc = args.ne11/C;
            const int32_t r0 = ((device const int *) rows)[iq3*nc + ic0];

            if (r0 >= 0) {
                kc = k + (int64_t) r0*args.nb11;
                vc = v + (int64_t) r0*args.nb21;
            } else {
                const int64_t k_off = ((int64_t) nc*args.ne03*sizeof(int32_t) + 15) & ~(int64_t) 15;
                const int64_t ikv2  = iq2/(args.ne02/args.ne_12_2);
                const int64_t il    = (int64_t) iq3*args.ne11 + ic0*C;

                kc = rows + k_off + il*args.nb11 + ikv2*args.nb12;
                vc = rows + k_off + (int64_t) args.ne11*args.ne03*args.nb11 + il*args.nb21 + ikv2*args.nb22;
            }
        }

        // Q*K^T
        if (FC_flash_attn_ext_tensor_has_rows) {
            auto tk = tensor((device T *) kc, dextents<int32_t, 2>(DK, C), array<int, 2>({1, sk}));

            mm_qk.run(tq, tk, ts);
        } else {
            auto tk = tensor((device T *) (k + (uint64_t) icr*args.nb11), dextents<int32_t, 2>(DK, C), array<int, 2>({1, sk}));

            mm_qk.run(tq, tk, ts);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online softmax
        FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
            const short j = jj*NSG + sgitg;
            const int qf = iq1 + j;
            const int it = F > 1 ? (qf / F) : qf;

            float s[NC];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                s[ii] = ss[j*C + ii*NW + tiisg];
            }

            if (FC_flash_attn_ext_tensor_has_scap) {
                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    s[ii] = args.logit_softcap*precise::tanh(s[ii]*args.scale);
                }
            }

            // add rel before the row max, else exp(s - M) can overflow
            if (FC_flash_attn_ext_tensor_has_rel) {
                const int dmax = iq1 + j + args.q_off - ic;

                if (iq1 + j < args.ne01 && dmax >= 0 && dmax - (C - 1) < args.ne_r0) {
                    device const char * pr = rel + iq2*args.nb_r1 + (iq1 + j)*args.nb_r2 + iq3*args.nb_r3;

                    FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                        const int d = dmax - ii*NW - tiisg;

                        if (d >= 0 && d < args.ne_r0) {
                            s[ii] += flash_attn_ext_tensor_rel_load(pr, d);
                        }
                    }
                }
            }

            // indexed bias: column ic + ii*NW + tiisg, before the row max like rel
            if (FC_flash_attn_ext_tensor_has_ib && iq1 + j < args.ne01) {
                device const float   * pr = (device const float   *) (rel + iq2*args.nb_r1 + (iq1 + j)*args.nb_r2 + iq3*args.nb_r3);
                device const int32_t * pb = (device const int32_t *) (ib + (iq1 + j)*args.nb_i1 + iq3*args.nb_i3);

                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    const int ik = ic + ii*NW + tiisg;

                    if (ik < args.ne11) {
                        const int32_t b = pb[ik];
                        if ((uint) b < (uint) args.ne_r0) {
                            s[ii] += pr[b];
                        }
                    }
                }
            }

            if (FC_flash_attn_ext_tensor_has_mask && blk_cur != 2 && it < args.ne31) {
                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    s[ii] += slope*(float) pm[jj][icr + ii*NW + tiisg];
                }
            }

            // the pad rows of K are zero - mask the columns past ne11 (the blk value does not cover them)
            if (is_pad) {
                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    if (ic + ii*NW + tiisg >= args.ne11) {
                        s[ii] = -FLT_MAX/2;
                    }
                }
            }

            float m = M[jj];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                m = max(m, s[ii]);
            }

            m = simd_max(m);

            // lazy rescaling: move the running max only when it grows by more than 8 (e^8 fits in half)
            float ms = 1.0f;

            if (m > M[jj] + 8.0f) {
                ms    = exp(M[jj] - m);
                M[jj] = m;

                if (tiisg == 0) {
                    sf[0] = ic0 + 1;
                }
            }

            float sum = 0.0f;

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                // the sum uses the same rounded values as P*V
                const T p = (T) exp(s[ii] - M[jj]);

                sp[j*C + ii*NW + tiisg] = p;

                sum += (float) p;
            }

            S[jj] = S[jj]*ms + simd_sum(sum);

            if (tiisg == 0) {
                sr[j] = ms;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(ms)*O + P*V
        if (sf[0] == ic0 + 1) {
            FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
        }

        if (FC_flash_attn_ext_tensor_has_rows) {
            auto tv = tensor((device T *) vc, dextents<int32_t, 2>(DV, C), array<int, 2>({1, sv}));

            mm_pv.run(tp, tv, co);
        } else {
            auto tv = tensor((device T *) (v + (uint64_t) icr*args.nb21), dextents<int32_t, 2>(DV, C), array<int, 2>({1, sv}));

            mm_pv.run(tp, tv, co);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;
        const int qf = iq1 + j;
        const int it = F > 1 ? (qf / F) : qf;
        const int ih = F > 1 ? (iq2 + (qf % F)) : iq2;

        // the sink only adds to the denominator - its rescale of O is folded into the final scale
        float ms = 1.0f;

        if (FC_flash_attn_ext_tensor_has_sinks && iwg == 0) {
            // per-query sinks (banded only); plain FA keeps the per-head load
            const int jq = min(iq1 + j, args.ne01 - 1);
            const float s = FC_flash_attn_ext_tensor_has_rel
                ? *((device const float *) (sinks + iq2*sizeof(float) + jq*args.nb_s1 + iq3*args.nb_s2))
                : ((device const float *) sinks)[iq2];
            const float sh = F > 1 ? ((device const float *) sinks)[ih] : s;
            const float m = max(M[jj], sh);

            ms = exp(M[jj] - m);

            S[jj] = S[jj]*ms + exp(sh - m);

            if (NWG > 1) {
                M[jj] = m;
            }
        }

        if (tiisg == 0) {
            sr[j] = NWG > 1 ? ms : (S[jj] == 0.0f ? 0.0f : ms/S[jj]);

            if (NWG > 1 && it < args.ne01) {
                const uint64_t rid = (uint64_t) iq3*args.ne2*args.ne1 + (uint64_t) it*args.ne1 + ih;

                device float * tmp1 = (device float *) dst + (uint64_t) args.ne03*args.ne01*args.ne02*DV*NWG + rid*(2*NWG);

                tmp1[2*iwg + 0] = S[jj];
                tmp1[2*iwg + 1] = M[jj];
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
    }

    if (F > 1 || NWG > 1) {
        device float * dst_f32 = (device float *) dst;
        FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
            if (co.is_valid_element(i)) {
                const auto idx = co.get_multidimensional_index(i);
                const int  d   = idx[0];
                const int  qf  = iq1 + (int) idx[1];
                const int  it  = qf / F;
                const int  ih  = iq2 + (qf % F);
                if (it < args.ne01 && d < DV) {
                    const uint64_t rid = (uint64_t) iq3*args.ne2*args.ne1 + (uint64_t) it*args.ne1 + ih;

                    if (NWG > 1) {
                        dst_f32[rid*DV*NWG + 4*(NWG*(d/4) + iwg) + d%4] = co[i];
                    } else {
                        dst_f32[rid*DV + d] = co[i];
                    }
                }
            }
        }
    } else {
        // store to global memory - rows past ne01 are clipped by the tensor extents
        device float * pdst = (device float *) dst + ((uint64_t) iq3*args.ne2*args.ne1 + iq2 + (uint64_t) iq1*args.ne1)*DV;

        auto td = tensor(pdst, dextents<int32_t, 2>(DV, args.ne01 - iq1), array<int, 2>({1, args.ne1*DV}));

        co.store(td);
    }
}

typedef decltype(kernel_flash_attn_ext_tensor<half, 64, 64>) flash_attn_ext_tensor_t;

template [[host_name("kernel_flash_attn_ext_tensor_f16_dk64_dv64"  )]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, 64,  64>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk128_dv128")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk192_dv128")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, 192, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk256_dv256")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk512_dv512")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, 512, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk576_dv512")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, 576, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk64_dv64"  )]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 64,  64>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk128_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk192_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 192, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk256_dv256")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk512_dv512")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 512, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk576_dv512")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 576, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;
#endif

// the layout of the cooperative tensors below is that of OS 26.2 and later: the host uses the kernels only if they exist
#if defined(GGML_METAL_HAS_OS_26_2) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ >= 260200

// GGML_METAL_FA_SPARSE_TENSOR: one row of a K or V cache, element by element or four at a time
template<typename block_t>
struct fa_sel_row;

template<>
struct fa_sel_row<half> {
    static inline half  at (device const char * x, int i) { return ((device const half  *) x)[i]; }
    static inline half4 at4(device const char * x, int i) { return ((device const half4 *) x)[i/4]; }
};

template<>
struct fa_sel_row<block_q8_0> {
    static inline half at(device const char * x, int i) {
        device const block_q8_0 * b = (device const block_q8_0 *) x + i/32;
        return (half) ((float) b->qs[i%32]*(float) b->d);
    }
    static inline half4 at4(device const char * x, int i) {
        device const block_q8_0 * b = (device const block_q8_0 *) x + i/32;
        return half4(float4(((device const packed_char4 *) b->qs)[(i%32)/4])*(float) b->d);
    }
};

// sparse path with matrix units: one threadgroup does all heads of one query row that share a K/V head. The cells come from the
// list of kernel_flash_attn_ext_vec_idx, C at a time. Simdgroup s owns the dimensions s*KD to s*KD + KD - 1 of K and of V,
// the rows of the cache go straight into the operand registers
template<typename block_t, short DK, short H, short C = 64, short NSG = 4>
kernel void kernel_flash_attn_ext_sel_tensor(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const int  * idx,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NT = NW*NSG;
    constexpr short KD = DK/NSG;
    constexpr short NQ = H/NSG;

    static_assert(KD % 32 == 0 && C % 32 == 0, "the products run over 32 dimensions or cells");
    static_assert(H % NSG == 0, "H must be divisible by NSG");

    const short tiitg = sgitg*NW + tiisg;

    threadgroup half  * sq = (threadgroup half  *) shmem;         // [H, DK]     queries
    threadgroup float * ss = (threadgroup float *) (sq + H*DK);   // [NSG, H, C] scores, one part per simdgroup
    threadgroup half  * sp = (threadgroup half  *) (ss + NSG*H*C); // [H, C]     probabilities
    threadgroup float * sm = (threadgroup float *) (sp + H*C);    // [C]         mask
    threadgroup int   * si = (threadgroup int   *) (sm + C);      // [C]         cells
    threadgroup float * sr = (threadgroup float *) (si + C);      // [H]         scale of O per head
    threadgroup int   * sf = (threadgroup int   *) (sr + H);      // [1]         last step that changed the scale

    const int iq1 = tgpig[0];
    const int ikv = tgpig[1];
    const int iq3 = tgpig[2];

    const int nh  = args.ne02/args.ne_12_2; // heads per K/V head
    const int ikv3 = iq3/(args.ne03/args.ne_12_3);

    q += iq1*args.nb01 + (ikv*nh)*args.nb02 + iq3*args.nb03;
    k += ikv*args.nb12 + ikv3*args.nb13;
    v += ikv*args.nb22 + ikv3*args.nb23;

    device const half * pm   = (device const half *) (mask + iq1*args.nb31 + (iq3%args.ne33)*args.nb33);
    device const int  * pidx = idx + ((int64_t) (iq3%args.ne33)*args.ne32*args.ne31 + iq1)*args.n_kv_max_padded;

    // the queries, with the scale folded in. heads that do not exist are zero and not stored
    for (int i = tiitg; i < H*DK/4; i += NT) {
        const int ih = i/(DK/4);

        float4 q4 = 0.0f;
        if (ih < nh) {
            q4 = ((device const float4 *) (q + ih*args.nb02))[i%(DK/4)];
        }

        ((threadgroup half4 *) sq)[i] = half4(q4*args.scale);
    }

    if (tiitg == 0) {
        sf[0] = -1;
    }

    constexpr auto dqk = matmul2d_descriptor(H, C,  32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dpv = matmul2d_descriptor(H, KD, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<dqk, execution_simdgroup> mm_qk;
    matmul2d<dpv, execution_simdgroup> mm_pv;

    auto tq = tensor(sq, dextents<int32_t, 2>(DK, H));
    auto tp = tensor(sp, dextents<int32_t, 2>(C,  H));

    auto rk = mm_qk.template get_right_input_cooperative_tensor<half, half, float>(); // [C,  32] cells, dimensions
    auto rv = mm_pv.template get_right_input_cooperative_tensor<half, half, float>(); // [KD, 32] dimensions, cells

    auto cs = mm_qk.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tq)>, remove_addrspace_t<decltype(rk)>, float>();
    auto co = mm_pv.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tp)>, remove_addrspace_t<decltype(rv)>, float>();

    FOR_UNROLL (uint16_t i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] = 0.0f;
        }
    }

    float M[NQ];
    float S[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        M[jj] = -FLT_MAX/2;
        S[jj] = 0.0f;
    }

    const int d0 = sgitg*KD;

    for (int ic = 0; ic < args.n_kv_max_padded; ic += C) {
        // the list is in order and ends with -1
        if (pidx[ic] < 0) {
            break;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiitg < C) {
            const int i11 = ic + tiitg < args.n_kv_max_padded ? pidx[ic + tiitg] : -1;

            si[tiitg] = i11;
            sm[tiitg] = i11 >= 0 ? (float) pm[i11] : -FLT_MAX/2;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Q*K^T, the part of this simdgroup's dimensions
        FOR_UNROLL (uint16_t i = 0; i < cs.get_capacity(); ++i) {
            if (cs.is_valid_element(i)) {
                cs[i] = 0.0f;
            }
        }

        FOR_UNROLL (short d = 0; d < KD; d += 32) {
            // M5: a thread holds runs of 4 consecutive dimensions of one cell
            FOR_UNROLL (uint16_t i = 0; i < rk.get_capacity(); i += 4) {
                const auto ix = rk.get_multidimensional_index(i);
                const int i11 = si[ix[1]];

                half4 x = half4(0.0h);
                if (i11 >= 0) {
                    x = fa_sel_row<block_t>::at4(k + i11*args.nb11, d0 + d + ix[0]);
                }

                rk[i] = x.x; rk[i + 1] = x.y; rk[i + 2] = x.z; rk[i + 3] = x.w;
            }

            auto tqd = tensor(sq + d0 + d, dextents<int32_t, 2>(32, H), array<int, 2>({1, DK}));

            mm_qk.run(tqd, rk, cs);
        }

        {
            auto ts = tensor(ss + sgitg*H*C, dextents<int32_t, 2>(C, H));

            cs.store(ts);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online softmax, as in kernel_flash_attn_ext_tensor
        FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
            const short j = jj*NSG + sgitg;

            float s[C/NW];

            float m = M[jj];

            FOR_UNROLL (short ii = 0; ii < C/NW; ++ii) {
                const short c = ii*NW + tiisg;

                s[ii] = sm[c];

                FOR_UNROLL (short g = 0; g < NSG; ++g) {
                    s[ii] += ss[g*H*C + j*C + c];
                }

                m = max(m, s[ii]);
            }

            m = simd_max(m);

            float ms = 1.0f;

            if (m > M[jj] + 8.0f) {
                ms    = exp(M[jj] - m);
                M[jj] = m;

                if (tiisg == 0) {
                    sf[0] = ic;
                }
            }

            float sum = 0.0f;

            FOR_UNROLL (short ii = 0; ii < C/NW; ++ii) {
                const half p = (half) exp(s[ii] - M[jj]);

                sp[j*C + ii*NW + tiisg] = p;

                sum += (float) p;
            }

            S[jj] = S[jj]*ms + simd_sum(sum);

            if (tiisg == 0) {
                sr[j] = ms;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(ms)*O + P*V
        if (sf[0] == ic) {
            FOR_UNROLL (uint16_t i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
        }

        FOR_UNROLL (short c = 0; c < C; c += 32) {
            FOR_UNROLL (uint16_t i = 0; i < rv.get_capacity(); ++i) {
                const auto ix = rv.get_multidimensional_index(i);
                const int i11 = si[c + ix[0]];

                rv[i] = i11 >= 0 ? fa_sel_row<block_t>::at(v + i11*args.nb21, d0 + ix[1]) : 0.0h;
            }

            auto tpc = tensor(sp + c, dextents<int32_t, 2>(32, H), array<int, 2>({1, C}));

            mm_pv.run(tpc, rv, co);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
            sr[jj*NSG + sgitg] = S[jj] == 0.0f ? 0.0f : 1.0f/S[jj];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (uint16_t i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
    }

    device float * pd = (device float *) dst + ((uint64_t) iq3*args.ne2*args.ne1 + (uint64_t) iq1*args.ne1 + ikv*nh)*DK + d0;

    auto td = tensor(pd, dextents<int32_t, 2>(KD, nh), array<int, 2>({1, DK}));

    co.store(td);
}

typedef decltype(kernel_flash_attn_ext_sel_tensor<half, 256, 8>) flash_attn_ext_sel_tensor_t;

template [[host_name("kernel_flash_attn_ext_sel_tensor_f16_dk128_h8"  )]] kernel flash_attn_ext_sel_tensor_t kernel_flash_attn_ext_sel_tensor<half,       128, 8>;
template [[host_name("kernel_flash_attn_ext_sel_tensor_f16_dk128_h16" )]] kernel flash_attn_ext_sel_tensor_t kernel_flash_attn_ext_sel_tensor<half,       128, 16>;
template [[host_name("kernel_flash_attn_ext_sel_tensor_f16_dk256_h8"  )]] kernel flash_attn_ext_sel_tensor_t kernel_flash_attn_ext_sel_tensor<half,       256, 8>;
template [[host_name("kernel_flash_attn_ext_sel_tensor_f16_dk256_h16" )]] kernel flash_attn_ext_sel_tensor_t kernel_flash_attn_ext_sel_tensor<half,       256, 16>;
template [[host_name("kernel_flash_attn_ext_sel_tensor_q8_0_dk128_h8" )]] kernel flash_attn_ext_sel_tensor_t kernel_flash_attn_ext_sel_tensor<block_q8_0, 128, 8>;
template [[host_name("kernel_flash_attn_ext_sel_tensor_q8_0_dk128_h16")]] kernel flash_attn_ext_sel_tensor_t kernel_flash_attn_ext_sel_tensor<block_q8_0, 128, 16>;
template [[host_name("kernel_flash_attn_ext_sel_tensor_q8_0_dk256_h8" )]] kernel flash_attn_ext_sel_tensor_t kernel_flash_attn_ext_sel_tensor<block_q8_0, 256, 8>;
template [[host_name("kernel_flash_attn_ext_sel_tensor_q8_0_dk256_h16")]] kernel flash_attn_ext_sel_tensor_t kernel_flash_attn_ext_sel_tensor<block_q8_0, 256, 16>;

// the same for GT neighbouring query rows at once: they share one list, the union of their cells (kernel_flash_attn_ext_sel_idx).
// A row does not see the cells that its own mask leaves out. 32 rows of the product = GT query rows times HG heads.
// Simdgroup s scores C/NSG cells of a step over all dimensions, then sums the dimensions s*KD to s*KD + KD - 1 of V
template<typename block_t, short DK, short HG, short C = 64, short NSG = 4>
kernel void kernel_flash_attn_ext_sel4_tensor(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const int  * idx,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NT = NW*NSG;
    constexpr short H  = 32;     // rows of the products, one per lane
    constexpr short GT = H/HG;   // query rows
    constexpr short KD = DK/NSG;
    constexpr short CS = C/NSG;  // cells per simdgroup and step

    static_assert(KD % 32 == 0 && C % 32 == 0 && H == NW, "the products run over 32 dimensions or cells");

    const short tiitg = sgitg*NW + tiisg;

    threadgroup half  * sq = (threadgroup half  *) shmem;        // [H, DK]      queries
    threadgroup float * ss = (threadgroup float *) (sq + H*DK);  // [NSG, H, CS] scores
    threadgroup half  * sp = (threadgroup half  *) (ss + H*C);   // [H, C]       probabilities
    threadgroup int   * si = (threadgroup int   *) (sp + H*C);   // [C]          cells
    threadgroup float * sh = (threadgroup float *) (si + C);     // [NSG, H]     largest score, at the end the sums
    threadgroup float * sr = (threadgroup float *) (sh + NSG*H); // [H]          scale of O per row
    threadgroup int   * sf = (threadgroup int   *) (sr + H);     // [1]          last step that changed the scale

    const int iq1 = tgpig[0]*GT;
    const int ikv = tgpig[1];
    const int iq3 = tgpig[2];

    const int nh   = args.ne02/args.ne_12_2; // heads per K/V head
    const int ikv3 = iq3/(args.ne03/args.ne_12_3);
    const int nmax = GT*args.n_kv_max_padded;

    q += iq1*args.nb01 + (ikv*nh)*args.nb02 + iq3*args.nb03;
    k += ikv*args.nb12 + ikv3*args.nb13;
    v += ikv*args.nb22 + ikv3*args.nb23;

    mask += iq1*args.nb31 + (iq3%args.ne33)*args.nb33;

    device const int * pidx = idx + ((int64_t) (iq3%args.ne33)*((args.ne31 + GT - 1)/GT) + tgpig[0])*nmax;

    // the queries, with the scale folded in. rows that do not exist are zero and not stored
    for (int i = tiitg; i < H*DK/4; i += NT) {
        const int j  = i/(DK/4);
        const int it = j/HG;
        const int ih = j%HG;

        float4 q4 = 0.0f;
        if (ih < nh && iq1 + it < args.ne01) {
            q4 = ((device const float4 *) (q + it*args.nb01 + ih*args.nb02))[i%(DK/4)];
        }

        ((threadgroup half4 *) sq)[i] = half4(q4*args.scale);
    }

    if (tiitg == 0) {
        sf[0] = -1;
    }

    // this lane's row: the softmax of its CS cells per step
    const bool row_ok = tiisg%HG < nh && iq1 + tiisg/HG < args.ne01;

    device const half * pm = (device const half *) (mask + (row_ok ? tiisg/HG : 0)*args.nb31);

    constexpr auto dqk = matmul2d_descriptor(H, CS, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dpv = matmul2d_descriptor(H, KD, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<dqk, execution_simdgroup> mm_qk;
    matmul2d<dpv, execution_simdgroup> mm_pv;

    auto tq = tensor(sq, dextents<int32_t, 2>(DK, H));
    auto tp = tensor(sp, dextents<int32_t, 2>(C,  H));

    auto rk = mm_qk.template get_right_input_cooperative_tensor<half, half, float>(); // [CS, 32] cells, dimensions
    auto rv = mm_pv.template get_right_input_cooperative_tensor<half, half, float>(); // [KD, 32] dimensions, cells

    auto cs = mm_qk.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tq)>, remove_addrspace_t<decltype(rk)>, float>();
    auto co = mm_pv.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tp)>, remove_addrspace_t<decltype(rv)>, float>();

    FOR_UNROLL (uint16_t i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] = 0.0f;
        }
    }

    float M = -FLT_MAX/2;
    float S = 0.0f;

    const int d0 = sgitg*KD;

    for (int ic = 0; ic < nmax; ic += C) {
        // the list is in order and ends with -1
        if (pidx[ic] < 0) {
            break;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiitg < C) {
            si[tiitg] = ic + tiitg < nmax ? pidx[ic + tiitg] : -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const int * sc = si + sgitg*CS;

        // Q*K^T of this simdgroup's cells
        FOR_UNROLL (uint16_t i = 0; i < cs.get_capacity(); ++i) {
            if (cs.is_valid_element(i)) {
                cs[i] = 0.0f;
            }
        }

        #pragma clang loop unroll(disable)
        for (short d = 0; d < DK; d += 32) {
            // M5: a thread holds runs of 4 consecutive dimensions of one cell
            FOR_UNROLL (uint16_t i = 0; i < rk.get_capacity(); i += 4) {
                const auto ix = rk.get_multidimensional_index(i);
                const int i11 = sc[ix[1]];

                half4 x = half4(0.0h);
                if (i11 >= 0) {
                    x = fa_sel_row<block_t>::at4(k + i11*args.nb11, d + ix[0]);
                }

                rk[i] = x.x; rk[i + 1] = x.y; rk[i + 2] = x.z; rk[i + 3] = x.w;
            }

            auto tqd = tensor(sq + d, dextents<int32_t, 2>(32, H), array<int, 2>({1, DK}));

            mm_qk.run(tqd, rk, cs);
        }

        threadgroup float * sl = ss + sgitg*H*CS;

        {
            auto ts = tensor(sl, dextents<int32_t, 2>(CS, H));

            cs.store(ts);
        }

        simdgroup_barrier(mem_flags::mem_threadgroup);

        float s[CS];
        float m = -FLT_MAX/2;

        FOR_UNROLL (short c = 0; c < CS; ++c) {
            const int i11 = sc[c];

            s[c] = row_ok && i11 >= 0 ? sl[tiisg*CS + c] + (float) pm[i11] : -INFINITY;

            m = max(m, s[c]);
        }

        sh[sgitg*H + tiisg] = m;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short g = 0; g < NSG; ++g) {
            m = max(m, sh[g*H + tiisg]);
        }

        // online softmax, as in kernel_flash_attn_ext_tensor
        float ms = 1.0f;

        if (m > M + 8.0f) {
            ms = exp(M - m);
            M  = m;

            if (sgitg == 0) {
                sf[0] = ic;
            }
        }

        if (sgitg == 0) {
            sr[tiisg] = ms;
        }

        S *= ms;

        FOR_UNROLL (short c = 0; c < CS; ++c) {
            const half p = (half) exp(s[c] - M);

            sp[tiisg*C + sgitg*CS + c] = p;

            S += (float) p;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(ms)*O + P*V
        if (sf[0] == ic) {
            FOR_UNROLL (uint16_t i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
        }

        FOR_UNROLL (short c = 0; c < C; c += 32) {
            FOR_UNROLL (uint16_t i = 0; i < rv.get_capacity(); ++i) {
                const auto ix = rv.get_multidimensional_index(i);
                const int i11 = si[c + ix[0]];

                rv[i] = i11 >= 0 ? fa_sel_row<block_t>::at(v + i11*args.nb21, d0 + ix[1]) : 0.0h;
            }

            auto tpc = tensor(sp + c, dextents<int32_t, 2>(32, H), array<int, 2>({1, C}));

            mm_pv.run(tpc, rv, co);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sh[sgitg*H + tiisg] = S;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        S = 0.0f;
        FOR_UNROLL (short g = 0; g < NSG; ++g) {
            S += sh[g*H + tiisg];
        }

        sr[tiisg] = S == 0.0f ? 0.0f : 1.0f/S;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float * pd = (device float *) dst + ((uint64_t) iq3*args.ne2*args.ne1 + (uint64_t) iq1*args.ne1 + ikv*nh)*DK + d0;

    FOR_UNROLL (uint16_t i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            const auto ix = co.get_multidimensional_index(i);
            const int it = ix[1]/HG;
            const int ih = ix[1]%HG;

            if (ih < nh && iq1 + it < args.ne01) {
                pd[((uint64_t) it*args.ne1 + ih)*DK + ix[0]] = co[i]*sr[ix[1]];
            }
        }
    }
}

typedef decltype(kernel_flash_attn_ext_sel4_tensor<half, 256, 8>) flash_attn_ext_sel4_tensor_t;

template [[host_name("kernel_flash_attn_ext_sel4_tensor_f16_dk128_h8"  )]] kernel flash_attn_ext_sel4_tensor_t kernel_flash_attn_ext_sel4_tensor<half,       128, 8>;
template [[host_name("kernel_flash_attn_ext_sel4_tensor_f16_dk128_h16" )]] kernel flash_attn_ext_sel4_tensor_t kernel_flash_attn_ext_sel4_tensor<half,       128, 16>;
template [[host_name("kernel_flash_attn_ext_sel4_tensor_f16_dk256_h8"  )]] kernel flash_attn_ext_sel4_tensor_t kernel_flash_attn_ext_sel4_tensor<half,       256, 8>;
template [[host_name("kernel_flash_attn_ext_sel4_tensor_f16_dk256_h16" )]] kernel flash_attn_ext_sel4_tensor_t kernel_flash_attn_ext_sel4_tensor<half,       256, 16>;
template [[host_name("kernel_flash_attn_ext_sel4_tensor_q8_0_dk128_h8" )]] kernel flash_attn_ext_sel4_tensor_t kernel_flash_attn_ext_sel4_tensor<block_q8_0, 128, 8>;
template [[host_name("kernel_flash_attn_ext_sel4_tensor_q8_0_dk128_h16")]] kernel flash_attn_ext_sel4_tensor_t kernel_flash_attn_ext_sel4_tensor<block_q8_0, 128, 16>;
template [[host_name("kernel_flash_attn_ext_sel4_tensor_q8_0_dk256_h8" )]] kernel flash_attn_ext_sel4_tensor_t kernel_flash_attn_ext_sel4_tensor<block_q8_0, 256, 8>;
template [[host_name("kernel_flash_attn_ext_sel4_tensor_q8_0_dk256_h16")]] kernel flash_attn_ext_sel4_tensor_t kernel_flash_attn_ext_sel4_tensor<block_q8_0, 256, 16>;

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
// The same product as kernel_flash_attn_ext_sel4_tensor with twice the simdgroups and cells per step and about a quarter of the threadgroup
// memory, so that more threadgroups run at a time. The lists (kernel_flash_attn_ext_sel_runs) name runs of 4 neighbouring cells
// with one bit per cell and query row, the mask itself is read again only if it holds values other than 0 and -INF.
// Every lane keeps its scores in registers. The weights of a row are relative to a score M that stays until a score exceeds it
// by more than 8, so a step needs no exchange between the simdgroups.
// Simdgroup s scores 16 of the C cells of a step over all dimensions, then sums the dimensions 32*s to 32*s + 31 of V.
// QDEV: the queries lie behind the result in the buffer of the op as half, else in the threadgroup memory
template<typename block_t, short DK, short HG, bool QDEV>
kernel void kernel_flash_attn_ext_sel8_tensor(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const uint * idx,
        device       char * dst,
        device       half * qh,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;

    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NSG = DK/32;
    constexpr short NT  = NW*NSG;
    constexpr short H   = 32;     // rows of the products
    constexpr short GT  = H/HG;   // query rows
    constexpr short CS  = 16;     // cells per simdgroup and step
    constexpr short C   = CS*NSG;
    constexpr short R   = C/4;    // runs per step
    constexpr short NE  = H*CS/NW; // scores per lane
    constexpr short NP  = NE/4;

    static_assert(DK % 128 == 0, "a simdgroup sums 32 dimensions of V, a step has whole products of 32 cells");

    const short tiitg = sgitg*NW + tiisg;

    threadgroup half        * sp = (threadgroup half        *) shmem;       // [H, C]          weights, relative to exp(M)
    threadgroup float       * sx = (threadgroup float       *) shmem;       // [H, NSG, CS/4]  in the same place: largest scores, at the end the sums
    threadgroup uint        * se = (threadgroup uint        *) (sp + H*C);  // [2, R]          runs of this and of the next step
    threadgroup float       * sm = (threadgroup float       *) (se + 2*R);  // [H]             M
    threadgroup float       * sr = (threadgroup float       *) (sm + H);    // [H]             scale of O per row
    threadgroup atomic_uint * sf = (threadgroup atomic_uint *) (sr + H);    // [1]             a score exceeds its M by more than 8
    threadgroup half        * sq = (threadgroup half        *) (sf + 4);    // [H, DK]         queries, not with QDEV

    const int iq1 = tgpig[0]*GT;
    const int ikv = tgpig[1];
    const int iq3 = tgpig[2];

    const int nh   = args.ne02/args.ne_12_2; // heads per K/V head
    const int ikv3 = iq3/(args.ne03/args.ne_12_3);
    const int ng   = (args.ne31 + GT - 1)/GT;

    q += iq1*args.nb01 + (ikv*nh)*args.nb02 + iq3*args.nb03;
    k += ikv*args.nb12 + ikv3*args.nb13;
    v += ikv*args.nb22 + ikv3*args.nb23;

    mask += iq1*args.nb31 + (iq3%args.ne33)*args.nb33;

    idx += ((int64_t) (iq3%args.ne33)*ng + tgpig[0])*(GT*args.n_kv_max_padded + 1);
    qh  += (((int64_t) iq3*args.ne_12_2 + ikv)*ng + tgpig[0])*(H*DK);

    const bool soft = idx[0] & 1;       // the mask holds other values than 0 and -INF
    const int  nrun = (int) (idx[0] >> 1);

    device const uint * pidx = idx + 1;

    // the queries, with the scale folded in. rows that do not exist are zero and not stored
    for (int i = tiitg; i < H*DK/4; i += NT) {
        const int j  = i/(DK/4);
        const int it = j/HG;
        const int ih = j%HG;

        float4 q4 = 0.0f;
        if (ih < nh && iq1 + it < args.ne01) {
            q4 = ((device const float4 *) (q + it*args.nb01 + ih*args.nb02))[i%(DK/4)];
        }

        if (QDEV) {
            ((device half4 *) qh)[i] = half4(q4*args.scale);
        } else {
            ((threadgroup half4 *) sq)[i] = half4(q4*args.scale);
        }
    }

    if (tiitg < H) {
        sm[tiitg] = -FLT_MAX/2;
    }

    if (tiitg < R) {
        se[tiitg] = tiitg < nrun ? pidx[tiitg] : 0;
    }

    if (tiitg == 0) {
        atomic_store_explicit(sf, 0u, memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    constexpr auto dqk = matmul2d_descriptor(H, CS, 32, false, true,  false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dpv = matmul2d_descriptor(H, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<dqk, execution_simdgroup> mm_qk;
    matmul2d<dpv, execution_simdgroup> mm_pv;

    auto tp = tensor(sp, dextents<int32_t, 2>(C, H));

    auto rk = mm_qk.template get_right_input_cooperative_tensor<half, half, float>(); // [CS, 32] cells, dimensions
    auto rv = mm_pv.template get_right_input_cooperative_tensor<half, half, float>(); // [32, 32] cells, dimensions

    auto cs = mm_qk.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tp)>, remove_addrspace_t<decltype(rk)>, float>();
    auto co = mm_pv.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(tp)>, remove_addrspace_t<decltype(rv)>, float>();

    FOR_UNROLL (uint16_t i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] = 0.0f;
        }
    }

    // sums of the weights: 4 neighbouring scores of a lane belong to one row
    float S[NP];

    FOR_UNROLL (short i = 0; i < NP; ++i) {
        S[i] = 0.0f;
    }

    bool raise = true;

    short is = 0; // which half of se holds this step

    for (int ir = 0; ir < nrun; ir += R) {
        threadgroup const uint * sc = se + is*R + sgitg*(CS/4);

        // Q*K^T of this simdgroup's cells
        FOR_UNROLL (uint16_t i = 0; i < cs.get_capacity(); ++i) {
            if (cs.is_valid_element(i)) {
                cs[i] = 0.0f;
            }
        }

        #pragma clang loop unroll(disable)
        for (short d = 0; d < DK; d += 32) {
            // M5: a thread holds runs of 4 consecutive dimensions of one cell
            FOR_UNROLL (uint16_t i = 0; i < rk.get_capacity(); i += 4) {
                const auto ix = rk.get_multidimensional_index(i);
                const uint e = sc[ix[1]/4];

                half4 x = half4(0.0h);
                if (e & (0x1111u << (ix[1]%4))) {
                    x = fa_sel_row<block_t>::at4(k + (uint64_t) ((e >> 16)*4 + ix[1]%4)*args.nb11, d + ix[0]);
                }

                rk[i] = x.x; rk[i + 1] = x.y; rk[i + 2] = x.z; rk[i + 3] = x.w;
            }

            if (QDEV) {
                auto tqd = tensor(qh + d, dextents<int32_t, 2>(32, H), array<int, 2>({1, DK}));

                mm_qk.run(tqd, rk, cs);
            } else {
                auto tqd = tensor(sq + d, dextents<int32_t, 2>(32, H), array<int, 2>({1, DK}));

                mm_qk.run(tqd, rk, cs);
            }
        }

        // -INF for cells that the row does not see
        float s[NE];

        FOR_UNROLL (short i = 0; i < NE; ++i) {
            const auto ix = cs.get_multidimensional_index(i);
            const short it = ix[1]/HG;
            const short c  = ix[0]%4;
            const uint  e  = sc[ix[0]/4];

            const bool seen = ix[1]%HG < nh && ((e >> (it*4 + c)) & 1u);

            s[i] = seen ? (float) cs[i] : -INFINITY;

            if (soft && seen) {
                s[i] += (float) ((device const half *) (mask + it*args.nb31))[(e >> 16)*4 + c];
            }
        }

        // the first step and those with a score far above M
        while (true) {
            if (raise) {
                FOR_UNROLL (short i = 0; i < NP; ++i) {
                    const auto ix = cs.get_multidimensional_index(i*4);

                    sx[(ix[1]*NSG + sgitg)*(CS/4) + ix[0]/4] = max(max(s[i*4], s[i*4 + 1]), max(s[i*4 + 2], s[i*4 + 3]));
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tiitg < H) {
                    float m = -INFINITY;
                    FOR_UNROLL (short i = 0; i < R; ++i) {
                        m = max(m, sx[tiitg*R + i]);
                    }

                    float ms = 1.0f;
                    if (m > sm[tiitg] + 8.0f) {
                        ms = exp(sm[tiitg] - m);
                        sm[tiitg] = m;
                    }

                    sr[tiitg] = ms;
                }

                if (tiitg == 0) {
                    atomic_store_explicit(sf, 0u, memory_order_relaxed);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                // O = diag(ms)*O
                FOR_UNROLL (uint16_t i = 0; i < co.get_capacity(); ++i) {
                    if (co.is_valid_element(i)) {
                        co[i] *= sr[co.get_multidimensional_index(i)[1]];
                    }
                }

                FOR_UNROLL (short i = 0; i < NP; ++i) {
                    S[i] *= sr[cs.get_multidimensional_index(i*4)[1]];
                }
            }

            float add[NP];
            bool  over = false;

            FOR_UNROLL (short i = 0; i < NP; ++i) {
                const auto ix = cs.get_multidimensional_index(i*4);
                const float M = sm[ix[1]];

                const float4 x = float4(s[i*4], s[i*4 + 1], s[i*4 + 2], s[i*4 + 3]) - M;
                const float4 p = float4(half4(exp(x)));

                over   = over || max(max(x.x, x.y), max(x.z, x.w)) > 8.0f;
                add[i] = p.x + p.y + p.z + p.w;

                ((threadgroup half4 *) (sp + ix[1]*C + sgitg*CS))[ix[0]/4] = half4(p);
            }

            if (over && !raise) {
                atomic_store_explicit(sf, 1u, memory_order_relaxed);
            }

            // the runs of the next step
            if (tiitg < R) {
                se[(1 - is)*R + tiitg] = ir + R + tiitg < nrun ? pidx[ir + R + tiitg] : 0;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (!raise && atomic_load_explicit(sf, memory_order_relaxed) != 0) {
                raise = true;

                // no lane writes the shared memory before all have read the flag
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }

            FOR_UNROLL (short i = 0; i < NP; ++i) {
                S[i] += add[i];
            }

            raise = false;
            break;
        }

        // O += P*V
        #pragma clang loop unroll(disable)
        for (short c = 0; c < C; c += 32) {
            if (ir + c/4 >= nrun) {
                break;
            }

            // M5: a thread holds runs of 4 consecutive dimensions of one cell
            FOR_UNROLL (uint16_t i = 0; i < rv.get_capacity(); i += 4) {
                const auto ix = rv.get_multidimensional_index(i);
                const uint e = se[is*R + (c + ix[1])/4];

                half4 x = half4(0.0h);
                if (e & (0x1111u << (ix[1]%4))) {
                    x = fa_sel_row<block_t>::at4(v + (uint64_t) ((e >> 16)*4 + ix[1]%4)*args.nb21, sgitg*32 + ix[0]);
                }

                rv[i] = x.x; rv[i + 1] = x.y; rv[i + 2] = x.z; rv[i + 3] = x.w;
            }

            auto tpc = tensor(sp + c, dextents<int32_t, 2>(32, H), array<int, 2>({1, C}));

            mm_pv.run(tpc, rv, co);
        }

        // the next step overwrites the weights and the runs
        threadgroup_barrier(mem_flags::mem_threadgroup);

        is = 1 - is;
    }

    FOR_UNROLL (short i = 0; i < NP; ++i) {
        const auto ix = cs.get_multidimensional_index(i*4);

        sx[(ix[1]*NSG + sgitg)*(CS/4) + ix[0]/4] = S[i];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiitg < H) {
        float sum = 0.0f;
        FOR_UNROLL (short i = 0; i < R; ++i) {
            sum += sx[tiitg*R + i];
        }

        sr[tiitg] = sum == 0.0f ? 0.0f : 1.0f/sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float * pd = (device float *) dst + ((uint64_t) iq3*args.ne2*args.ne1 + (uint64_t) iq1*args.ne1 + ikv*nh)*DK + sgitg*32;

    FOR_UNROLL (uint16_t i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            const auto ix = co.get_multidimensional_index(i);
            const int it = ix[1]/HG;
            const int ih = ix[1]%HG;

            if (ih < nh && iq1 + it < args.ne01) {
                pd[((uint64_t) it*args.ne1 + ih)*DK + ix[0]] = co[i]*sr[ix[1]];
            }
        }
    }
}

typedef decltype(kernel_flash_attn_ext_sel8_tensor<half, 256, 8, true>) flash_attn_ext_sel8_tensor_t;

template [[host_name("kernel_flash_attn_ext_sel8q_tensor_f16_dk128_h8")]]            kernel flash_attn_ext_sel8_tensor_t kernel_flash_attn_ext_sel8_tensor<half, 128, 8, true>;
template [[host_name("kernel_flash_attn_ext_sel8q_tensor_f16_dk128_h16")]]           kernel flash_attn_ext_sel8_tensor_t kernel_flash_attn_ext_sel8_tensor<half, 128, 16, true>;
template [[host_name("kernel_flash_attn_ext_sel8q_tensor_f16_dk256_h8")]]            kernel flash_attn_ext_sel8_tensor_t kernel_flash_attn_ext_sel8_tensor<half, 256, 8, true>;
template [[host_name("kernel_flash_attn_ext_sel8q_tensor_f16_dk256_h16")]]           kernel flash_attn_ext_sel8_tensor_t kernel_flash_attn_ext_sel8_tensor<half, 256, 16, true>;
template [[host_name("kernel_flash_attn_ext_sel8q_tensor_q8_0_dk128_h8")]]           kernel flash_attn_ext_sel8_tensor_t kernel_flash_attn_ext_sel8_tensor<block_q8_0, 128, 8, true>;
template [[host_name("kernel_flash_attn_ext_sel8q_tensor_q8_0_dk128_h16")]]          kernel flash_attn_ext_sel8_tensor_t kernel_flash_attn_ext_sel8_tensor<block_q8_0, 128, 16, true>;
template [[host_name("kernel_flash_attn_ext_sel8q_tensor_q8_0_dk256_h8")]]           kernel flash_attn_ext_sel8_tensor_t kernel_flash_attn_ext_sel8_tensor<block_q8_0, 256, 8, true>;
template [[host_name("kernel_flash_attn_ext_sel8q_tensor_q8_0_dk256_h16")]]          kernel flash_attn_ext_sel8_tensor_t kernel_flash_attn_ext_sel8_tensor<block_q8_0, 256, 16, true>;
template [[host_name("kernel_flash_attn_ext_sel8_tensor_f16_dk128_h8")]]             kernel flash_attn_ext_sel8_tensor_t kernel_flash_attn_ext_sel8_tensor<half, 128, 8, false>;
template [[host_name("kernel_flash_attn_ext_sel8_tensor_f16_dk128_h16")]]            kernel flash_attn_ext_sel8_tensor_t kernel_flash_attn_ext_sel8_tensor<half, 128, 16, false>;
template [[host_name("kernel_flash_attn_ext_sel8_tensor_f16_dk256_h8")]]             kernel flash_attn_ext_sel8_tensor_t kernel_flash_attn_ext_sel8_tensor<half, 256, 8, false>;
template [[host_name("kernel_flash_attn_ext_sel8_tensor_f16_dk256_h16")]]            kernel flash_attn_ext_sel8_tensor_t kernel_flash_attn_ext_sel8_tensor<half, 256, 16, false>;
template [[host_name("kernel_flash_attn_ext_sel8_tensor_q8_0_dk128_h8")]]            kernel flash_attn_ext_sel8_tensor_t kernel_flash_attn_ext_sel8_tensor<block_q8_0, 128, 8, false>;
template [[host_name("kernel_flash_attn_ext_sel8_tensor_q8_0_dk128_h16")]]           kernel flash_attn_ext_sel8_tensor_t kernel_flash_attn_ext_sel8_tensor<block_q8_0, 128, 16, false>;
template [[host_name("kernel_flash_attn_ext_sel8_tensor_q8_0_dk256_h8")]]            kernel flash_attn_ext_sel8_tensor_t kernel_flash_attn_ext_sel8_tensor<block_q8_0, 256, 8, false>;
template [[host_name("kernel_flash_attn_ext_sel8_tensor_q8_0_dk256_h16")]]           kernel flash_attn_ext_sel8_tensor_t kernel_flash_attn_ext_sel8_tensor<block_q8_0, 256, 16, false>;
// SPDX-SnippetEnd

#endif // OS 26.2

#endif // GGML_METAL_HAS_TENSOR
