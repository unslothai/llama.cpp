// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common.h"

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

template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk64_dv64"  )]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 64,  64>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk128_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk192_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 192, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk256_dv256")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk512_dv512")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 512, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk576_dv512")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 576, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;

#endif // GGML_METAL_HAS_TENSOR
