// SPDX-License-Identifier: AGPL-3.0-only
#include "common.h"
#include "dequantize.h"
#include "fa_vec_common.metal"

// Flash attention for small batches over a K/V cache with blocks of 256 cells in two types (ggml-fa-hot.h): q4_0 or
// q8_0 in the cache and in the pool. Both are read in place. The same work split, accumulators and output layout as
// kernel_flash_attn_ext_vec with one query per threadgroup. A chunk of C cells lies in one block, so its type is
// looked up once per chunk. There is no pad buffer: cells after the end repeat the last one with a probability of 0.
// Two types: one loop per type (split), so that no loop holds the code for both.

constant bool FC_flash_attn_ext_vec_hot_cache_q8 [[function_constant(FC_FLASH_ATTN_EXT_VEC + 25)]];
constant bool FC_flash_attn_ext_vec_hot_pool_q8  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 26)]];
// the cells come from a list per stream: entries [256*b, 256*(b + 1)) are all cells of one block in order, or -1
constant bool FC_flash_attn_ext_vec_hot_has_rows [[function_constant(FC_FLASH_ATTN_EXT_VEC + 27)]];
// the number of cells is not a multiple of the chunk size
constant bool FC_flash_attn_ext_vec_hot_has_tail [[function_constant(FC_FLASH_ATTN_EXT_VEC + 28)]];
// first the chunks of the cache, then those of the pool
constant bool FC_flash_attn_ext_vec_hot_split    [[function_constant(FC_FLASH_ATTN_EXT_VEC + 29)]];

static inline int fa_vec_hot_cell(int cell, int i_max) {
    return FC_flash_attn_ext_vec_hot_has_tail ? min(cell, i_max) : cell;
}

template <typename block_q, void (*deq_t4)(device const block_q *, short, thread half4 &), short DK4, short NL, short NE, short C>
static inline void fa_vec_hot_scores(
        device const char * k,
        int                 nb1, // bytes between two cells
        int                 i_max, // last cell of the chunk that exists
        threadgroup const half4 * q4,
        short               tx,
        short               ty,
        thread float      * mqk) {
    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
        device const block_q * pk = (device const block_q *) (k + fa_vec_hot_cell(NE*cc + ty, i_max)*nb1);

        float sum = 0.0f;
        FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
            const short i = ii*NL + tx;

            half4 mk;
            deq_t4(pk + i/8, i%8, mk);

            sum += dot((float4) mk, (float4) q4[i]);
        }
        mqk[cc] = sum;
    }
}

template <typename block_q, void (*deq_t4)(device const block_q *, short, thread half4 &), short DV4, short NL, short NE, short C>
static inline void fa_vec_hot_values(
        device const char * v,
        int                 nb1, // bytes between two cells
        int                 i_max,
        threadgroup const float * ss,
        short               tx,
        short               ty,
        thread float4     * lo) {
    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
        device const block_q * pv = (device const block_q *) (v + fa_vec_hot_cell(NE*cc + ty, i_max)*nb1);

        const float p = ss[NE*cc + ty];

        FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
            const short i = ii*NL + tx;

            half4 mv;
            deq_t4(pv + i/8, i%8, mv);

            lo[ii] += float4(mv)*p;
        }
    }
}

template<short DK, short DV, short NE>
kernel void kernel_flash_attn_ext_vec_hot(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device       char * dst,
        device const char * rel,
        device const char * ib,
        constant ggml_metal_kargs_flash_attn_ext_hot & args_hot,
        device const char    * hk,
        device const char    * hv,
        device const int32_t * map,
        device const int32_t * rows,
        threadgroup  half * shmem_f16 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short C   = OP_FLASH_ATTN_EXT_VEC_NCPSG;
    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NL  = NW/NE;
    constexpr short DK4 = DK/4;
    constexpr short DV4 = DV/4;
    constexpr short PK  = PAD2(DK, 128);
    constexpr short PV  = PAD2(DV, 128);
    constexpr short PV4 = PV/4;
    constexpr short SH  = 4*C;

    static_assert(C == NW, "one cell per thread");
    static_assert(DK % 32 == 0 && DV % 32 == 0, "whole quantized blocks");
    static_assert(DK4 % NL == 0 && DV4 % NL == 0, "DK4 and DV4 must be divisible by NL");

    const short NWG = FC_flash_attn_ext_vec_nwg;
    const short NSG = FC_flash_attn_ext_vec_nsg;

    const short  iwg = tgpig[2]%NWG;
    const ushort iq3 = tgpig[2]/NWG;
    const ushort iq2 = tgpig[1];
    const ushort iq1 = tgpig[0];

    const int SMEM_Q = NSG*PK;
    const int SMEM_S = NSG*SH;

    threadgroup half4  * sq4 = (threadgroup half4  *) shmem_f16;
    threadgroup float  * ss  = (threadgroup float  *) (shmem_f16 + SMEM_Q + sgitg*SH);
    threadgroup float4 * so4 = (threadgroup float4 *) (shmem_f16 + SMEM_Q + SMEM_S + 2*sgitg*PV);

    so4 += tiisg;

    const short ikv2 = iq2/(args.ne02/args.ne_12_2);
    const short ikv3 = FC_flash_attn_ext_vec_hot_has_rows ? 0 : iq3/(args.ne03/args.ne_12_3); // the lists read one cache

    q  += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;
    k  += ikv2*args.nb12 + ikv3*args.nb13;
    v  += ikv2*args.nb22 + ikv3*args.nb23;
    hk += ikv2*args_hot.nbk2;
    hv += ikv2*args_hot.nbv2;
    map += ikv3*args_hot.n_map;
    rows += iq3*args.ne11;

    {
        device const float4 * q4 = (device const float4 *) q;
        for (short i = tiisg; i < DK4; i += NW) {
            sq4[i] = (half4) q4[i];
        }
    }

    // the threads that hold a part of the result
    const bool has_o = (DV4/NL % NW == 0) || tiisg < NL;

    if (has_o) {
        for (short i = 0; i < DV4/NL; ++i) {
            so4[i*NL] = 0.0f;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float S = 0.0f;
    float M = -FLT_MAX/2;

    {
        const short tx = tiisg%NL;
        const short ty = tiisg/NL;

        device const half * pm = (device const half *) (mask + iq1*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);

        float slope = 1.0f;

        // ALiBi
        if (FC_flash_attn_ext_vec_has_bias) {
            const short h = iq2;

            const float base = h < args.n_head_log2 ? args.m0 : args.m1;
            const short exph = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

            slope = pow(base, exph);
        }

        FOR_UNROLL (short pass = 0; pass < 2; ++pass) {
        if (pass == 1 && !FC_flash_attn_ext_vec_hot_split) {
            continue;
        }

        for (int ic0 = iwg*NSG + sgitg; ic0*C < args.ne11; ic0 += NWG*NSG) {
            const int  ic    = ic0*C;
            const int  i_max = args.ne11 - 1 - ic;
            const bool live  = !FC_flash_attn_ext_vec_hot_has_tail || tiisg <= i_max;

            const int  cell0 = FC_flash_attn_ext_vec_hot_has_rows ? rows[ic] : ic;
            if (FC_flash_attn_ext_vec_hot_has_rows && cell0 < 0) {
                continue; // the end of a list, all of it is masked
            }
            const int  slot = map[cell0/GGML_METAL_FA_HOT_BLOCK];
            if (FC_flash_attn_ext_vec_hot_split && (slot >= 0) != (pass == 1)) {
                continue;
            }
            const bool hot  = FC_flash_attn_ext_vec_hot_split ? pass == 1 : slot >= 0;

            float m = 0.0f;
            if (FC_flash_attn_ext_vec_has_mask && live) {
                m = pm[ic + tiisg];
            }

            if (simd_max(live ? m : -INFINITY) <= -MAXHALF) {
                continue;
            }

            const int  row  = hot ? slot*GGML_METAL_FA_HOT_BLOCK + cell0%GGML_METAL_FA_HOT_BLOCK : cell0;
            const bool is_q8 = hot ? FC_flash_attn_ext_vec_hot_pool_q8 : FC_flash_attn_ext_vec_hot_cache_q8;

            const int nbk = (int) (hot ? args_hot.nbk1 : args.nb11);
            const int nbv = (int) (hot ? args_hot.nbv1 : args.nb21);

            device const char * k_tile = (hot ? hk : k) + (int64_t) row*nbk;
            device const char * v_tile = (hot ? hv : v) + (int64_t) row*nbv;

            // Q*K^T
            float mqk[C/NE];
            if (is_q8) {
                fa_vec_hot_scores<block_q8_0, dequantize_q8_0_t4, DK4, NL, NE, C>(k_tile, nbk, i_max, sq4, tx, ty, mqk);
            } else {
                fa_vec_hot_scores<block_q4_0, dequantize_q4_0_t4, DK4, NL, NE, C>(k_tile, nbk, i_max, sq4, tx, ty, mqk);
            }

            FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                if (NE == 1) {
                    mqk[cc] = simd_sum(mqk[cc]);
                } else {
                    // the sum over the NL threads of a cell, in its first thread
                    if (NE <= 1) {
                        mqk[cc] += simd_shuffle_down(mqk[cc], 16);
                    }
                    if (NE <= 2) {
                        mqk[cc] += simd_shuffle_down(mqk[cc],  8);
                    }
                    if (NE <= 4) {
                        mqk[cc] += simd_shuffle_down(mqk[cc],  4);
                    }
                    if (NE <= 8) {
                        mqk[cc] += simd_shuffle_down(mqk[cc],  2);
                    }
                    if (NE <= 16) {
                        mqk[cc] += simd_shuffle_down(mqk[cc],  1);
                    }

                    // broadcast
                    mqk[cc] = simd_shuffle(mqk[cc], NL*ty);
                }
            }

            // thread i of the simdgroup takes cell NE*tx + ty
            {
                const int cell = NE*tx + ty;
                const bool ok  = !FC_flash_attn_ext_vec_hot_has_tail || cell <= i_max;

                float s = mqk[tx]*args.scale;

                if (FC_flash_attn_ext_vec_has_scap) {
                    s = args.logit_softcap*precise::tanh(s);
                }

                if (FC_flash_attn_ext_vec_has_ib && ok) {
                    const int32_t b = ((device const int32_t *) (ib + iq1*args.nb_i1 + iq3*args.nb_i3))[ic + cell];

                    if ((uint) b < (uint) args.ne_r0) {
                        s += ((device const float *) (rel + iq2*args.nb_r1 + iq1*args.nb_r2 + iq3*args.nb_r3))[b];
                    }
                }

                if (FC_flash_attn_ext_vec_has_mask && ok) {
                    const float mc = pm[ic + cell];
                    s += FC_flash_attn_ext_vec_has_bias ? mc*slope : mc;
                }

                ss[cell] = ok ? s : -FLT_MAX/2;
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            // online softmax
            {
                const float m_old = M;
                const float s     = ss[tiisg];

                M = simd_max(max(M, s));

                const float ms = exp(m_old - M);
                const float vs = live ? exp(s - M) : 0.0f;

                S = S*ms + simd_sum(vs);

                ss[tiisg] = vs;

                if (has_o) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        so4[ii*NL] *= ms;
                    }
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            // O = O + (Q*K^T)*V
            {
                float4 lo[DV4/NL];
                FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                    lo[ii] = 0.0f;
                }

                if (is_q8) {
                    fa_vec_hot_values<block_q8_0, dequantize_q8_0_t4, DV4, NL, NE, C>(v_tile, nbv, i_max, ss, tx, ty, lo);
                } else {
                    fa_vec_hot_values<block_q4_0, dequantize_q4_0_t4, DV4, NL, NE, C>(v_tile, nbv, i_max, ss, tx, ty, lo);
                }

                FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                    if (NE > 1) {
                        lo[ii] += simd_shuffle_down(lo[ii], 16);
                    }
                    if (NE > 2) {
                        lo[ii] += simd_shuffle_down(lo[ii],  8);
                    }
                    if (NE > 4) {
                        lo[ii] += simd_shuffle_down(lo[ii],  4);
                    }
                }

                if (has_o) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        so4[ii*NL] += lo[ii];
                    }
                }
            }
        }
        } // pass

        if (FC_flash_attn_ext_vec_has_sinks && sgitg == 0 && iwg == 0) {
            const float m_old = M;
            const float s     = ((device const float *) sinks)[iq2];

            // M and S are the same in all threads
            M = max(M, s);

            const float ms = exp(m_old - M);

            S = S*ms + exp(s - M);

            if (has_o) {
                FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                    so4[ii*NL] *= ms;
                }
            }
        }

        if (tiisg == 0) {
            ss[0] = S;
            ss[1] = M;
        }
    }

    so4 -= tiisg;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // combine the simdgroups
    for (short r = NSG/2; r > 0; r >>= 1) {
        if (sgitg < r) {
            const float S0 = ss[0];
            const float S1 = ss[r*(SH/2) + 0];

            const float M0 = ss[1];
            const float M1 = ss[r*(SH/2) + 1];

            const float Mx  = max(M0, M1);

            const float ms0 = exp(M0 - Mx);
            const float ms1 = exp(M1 - Mx);

            // the other threads of the simdgroup read the old values
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (tiisg == 0) {
                ss[0] = S0*ms0 + S1*ms1;
                ss[1] = Mx;
            }

            for (short i = tiisg; i < DV4; i += NW) {
                so4[i] = so4[i]*ms0 + so4[i + r*PV4]*ms1;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // the layout of kernel_flash_attn_ext_vec: interleaved by workgroup, S and M after the results
    if (sgitg == 0) {
        const int64_t nrows = args.ne3*args.ne2*args.ne1;
        const int64_t rid   = iq3*args.ne2*args.ne1 + iq2 + iq1*args.ne1;

        device float4 * dst4 = (device float4 *) dst;
        device float  * dst1 = (device float  *) dst + nrows*DV*NWG;

        const float Sval = NWG == 1 ? (ss[0] == 0.0f ? 0.0f : 1.0f/ss[0]) : 1.0f;

        for (short i = tiisg; i < DV4; i += NW) {
            dst4[rid*DV4*NWG + NWG*i + iwg] = so4[i]*Sval;
        }

        if (NWG > 1 && tiisg == 0) {
            dst1[rid*(2*NWG) + 2*iwg + 0] = ss[0];
            dst1[rid*(2*NWG) + 2*iwg + 1] = ss[1];
        }
    }
}

typedef decltype(kernel_flash_attn_ext_vec_hot<64, 64, 2>) flash_attn_ext_vec_hot_t;

#define FA_VEC_HOT(dk, dv, ne) \
template [[host_name("kernel_flash_attn_ext_vec_hot_dk" #dk "_dv" #dv "_ne" #ne)]] kernel flash_attn_ext_vec_hot_t kernel_flash_attn_ext_vec_hot<dk, dv, ne>;

FA_VEC_HOT( 32,  32, 4)
FA_VEC_HOT( 64,  64, 2)
FA_VEC_HOT( 64,  64, 4)
FA_VEC_HOT( 96,  64, 4)
FA_VEC_HOT( 96,  96, 4)
FA_VEC_HOT(128,  96, 4)
FA_VEC_HOT(128, 128, 1)
FA_VEC_HOT(128, 128, 2)
FA_VEC_HOT(128, 128, 4)
FA_VEC_HOT(192, 128, 2)
FA_VEC_HOT(192, 128, 4)
FA_VEC_HOT(192, 192, 2)
FA_VEC_HOT(192, 192, 4)
FA_VEC_HOT(256, 256, 1)
FA_VEC_HOT(256, 256, 2)
FA_VEC_HOT(256, 256, 4)
FA_VEC_HOT(320, 256, 2)
FA_VEC_HOT(320, 256, 4)
FA_VEC_HOT(512, 512, 1)
FA_VEC_HOT(512, 512, 2)
FA_VEC_HOT(512, 512, 4)
FA_VEC_HOT(576, 512, 2)
FA_VEC_HOT(576, 512, 4)

// F16 copy of the whole cache for larger batches: every block of cells from the cache or the pool
kernel void kernel_flash_attn_ext_kv_hot_f16(
        constant ggml_metal_kargs_flash_attn_ext_kv_f16 & args,
        device const char    * x,
        device       half    * x_dst,
        constant ggml_metal_kargs_flash_attn_ext_hot & args_hot, // nbk1, nbk2: strides of the rows in the pool
        device const char    * x_hot,
        device const int32_t * map,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= (uint) args.nblocks) {
        return;
    }

    const uint nb = args.ne0/32;
    const uint i0 = gid%nb;
    uint i        = gid/nb;
    const uint i1 = i%args.ne1;
    i /= args.ne1;
    const uint i2 = i%args.ne2;
    const uint i3 = i/args.ne2;

    const int slot = map[i3*args_hot.n_map + i1/GGML_METAL_FA_HOT_BLOCK];

    device half4 * dst = (device half4 *) x_dst + 8*gid;

    const bool hot   = slot >= 0;
    const bool is_q8 = (hot ? args_hot.pool_q8 : args_hot.cache_q8) != 0;

    device const char * row = hot ?
        x_hot + ((uint64_t) slot*GGML_METAL_FA_HOT_BLOCK + i1%GGML_METAL_FA_HOT_BLOCK)*args_hot.nbk1 + i2*args_hot.nbk2 :
        x + i1*args.nb1 + i2*args.nb2 + i3*args.nb3;

    if (is_q8) {
        device const block_q8_0 * src = (device const block_q8_0 *) row + i0;
        FOR_UNROLL (short j = 0; j < 8; ++j) {
            half4 r;
            dequantize_q8_0_t4(src, j, r);
            dst[j] = r;
        }
    } else {
        device const block_q4_0 * src = (device const block_q4_0 *) row + i0;
        FOR_UNROLL (short j = 0; j < 8; ++j) {
            half4 r;
            dequantize_q4_0_t4(src, j, r);
            dst[j] = r;
        }
    }
}

// GET_ROWS of single heads of a K/V cache with a window (ggml_get_rows_set_hot): row r is head r % n_head of cell r / n_head
kernel void kernel_get_rows_hot(
        constant ggml_metal_kargs_get_rows & args,
        device const char    * src0,
        device const char    * src1,
        device       char    * dst,
        constant ggml_metal_kargs_get_rows_hot & args_hot,
        device const char    * hot,
        device const int32_t * map,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {
    const int32_t ind = (tgpig.x/args.ne10)*ntg.x + tiitg; // 16 values
    const int32_t i10 = tgpig.x%args.ne10;
    const int32_t i11 = tgpig.y;

    if (ind >= args.ne00t) {
        return;
    }

    const int32_t r    = *((device const int32_t *) (src1 + i11*args.nb11 + i10*args.nb10));
    const int32_t cell = r/args_hot.n_head;
    const int32_t slot = map[i11*args_hot.n_map + cell/GGML_METAL_FA_HOT_BLOCK];

    device const char * row = slot >= 0 ?
        hot + ((uint64_t) slot*GGML_METAL_FA_HOT_BLOCK + cell%GGML_METAL_FA_HOT_BLOCK)*args_hot.nbh1 + (r%args_hot.n_head)*args_hot.nbh0 :
        src0 + r*args.nb01 + i11*args.nb02;

    float4x4 temp;
    if ((slot >= 0 ? args_hot.pool_q8 : args_hot.cache_q8) != 0) {
        dequantize_q8_0((device const block_q8_0 *) row + ind/2, ind%2, temp);
    } else {
        dequantize_q4_0((device const block_q4_0 *) row + ind/2, ind%2, temp);
    }
    ((device float4x4 *) (dst + i11*args.nb2 + i10*args.nb1))[ind] = temp;
}
