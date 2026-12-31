// SPDX-License-Identifier: AGPL-3.0-only
#include "common.h"
#include "dequantize.h"
#include "fa_common.metal"

// K/V in blocks of 256 cells of two types: q8_0 or q4_0 in the cache and in the pool
constant bool FC_flash_attn_ext_hot_cache_q8 [[function_constant(FC_FLASH_ATTN_EXT + 27)]];
constant bool FC_flash_attn_ext_hot_pool_q8  [[function_constant(FC_FLASH_ATTN_EXT + 28)]];

// Q*K^T of one chunk of C cells, K in quantized blocks of 32 values. Each simdgroup takes every NSG-th run of 8 cells
template <typename block_q, void (*deq)(device const block_q *, short, thread half4x4 &), short DK, short C, short NSG, short SH>
static inline void flash_attn_ext_hot_scores(
        device const char      * k,
        int                      nb1, // bytes between two cells
        threadgroup const half * sq,
        threadgroup half       * sk,  // scratch of this simdgroup, 32 pieces of 16 values
        threadgroup float      * ss,
        ushort                   tiisg,
        ushort                   sgitg) {
    constexpr short DK16 = DK/16;

    threadgroup half4x4 * sk4x4 = (threadgroup half4x4 *) sk;

    const short tx = tiisg%4;
    const short ty = tiisg/4;

    for (short ccc = 0; ccc < (C/8)/NSG; ++ccc) {
        const short cc = ccc*NSG + sgitg;

        device const block_q * pk = (device const block_q *) (k + (8*cc + ty)*nb1);

        simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);

        for (short ii = 0; ii < DK16; ii += 4) {
            if (DK16%4 == 0 || ii + tx < DK16) {
                half4x4 tmp;
                deq(pk + (ii + tx)/2, (ii + tx)%2, tmp);
                sk4x4[4*ty + tx] = tmp;
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short p = 0; p < 4; ++p) {
                if (DK16%4 == 0 || ii + p < DK16) {
                    simdgroup_half8x8 mk;
                    simdgroup_half8x8 mq;

                    simdgroup_load(mk, sk + 16*p + 0*8, 4*16, 0, true); // transpose
                    simdgroup_load(mq, sq + (2*(ii + p) + 0)*8, DK);
                    simdgroup_multiply_accumulate(mqk, mq, mk, mqk);

                    simdgroup_load(mk, sk + 16*p + 1*8, 4*16, 0, true); // transpose
                    simdgroup_load(mq, sq + (2*(ii + p) + 1)*8, DK);
                    simdgroup_multiply_accumulate(mqk, mq, mk, mqk);
                }
            }
        }

        simdgroup_store(mqk, ss + 8*cc, SH, 0, false);
    }
}

// O += P*V of one chunk. A head is cut into pieces of 16 values: a simdgroup takes NP pieces of 32/NP cells at a time, so that small
// heads keep all simdgroups busy too, and holds its part of O in registers over the whole chunk
template <typename block_q, void (*deq)(device const block_q *, short, thread half4x4 &), short DV, short C, short NSG, short SH, short PV>
static inline void flash_attn_ext_hot_values(
        device const char       * v,
        int                       nb1,
        threadgroup const float * ss,
        threadgroup half        * sv,
        threadgroup float       * so,
        ushort                    tiisg,
        ushort                    sgitg) {
    constexpr short DV16 = DV/16;
    constexpr short NP   = DV16 >= 12 ? 4 : DV16 >= 6 ? 2 : 1;
    constexpr short NC   = 32/NP;

    static_assert(DV16 % NP == 0 && C % NC == 0, "whole pieces");

    threadgroup half4x4 * sv4x4 = (threadgroup half4x4 *) sv;

    const short tx = tiisg%NP;
    const short ty = tiisg/NP;

    for (short ii = NP*sgitg; ii < DV16; ii += NP*NSG) {
        simdgroup_float8x8 lo[2*NP];

        FOR_UNROLL (short p = 0; p < 2*NP; ++p) {
            simdgroup_load(lo[p], so + 8*(2*ii + p), PV, 0, false);
        }

        for (short c = 0; c < C; c += NC) {
            {
                half4x4 tmp;
                deq((device const block_q *) (v + (c + ty)*nb1) + (ii + tx)/2, (ii + tx)%2, tmp);
                sv4x4[NP*ty + tx] = tmp;
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short c8 = 0; c8 < NC; c8 += 8) {
                simdgroup_float8x8 vs;
                simdgroup_load(vs, ss + c + c8, SH, 0, false);

                FOR_UNROLL (short p = 0; p < 2*NP; ++p) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, sv + c8*16*NP + 8*p, 16*NP, 0, false);
                    simdgroup_multiply_accumulate(lo[p], vs, mv, lo[p]);
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        FOR_UNROLL (short p = 0; p < 2*NP; ++p) {
            simdgroup_store(lo[p], so + 8*(2*ii + p), PV, 0, false);
        }
    }
}

struct flash_attn_ext_two_types {
    static constexpr constant bool enabled = true;

    static inline bool is_q8(bool hot) {
        return hot ? FC_flash_attn_ext_hot_pool_q8 : FC_flash_attn_ext_hot_cache_q8;
    }
    template <short DK, short C, short NSG, short SH>
    static inline void scores(bool q8, device const char * k, int nb1, threadgroup const half * sq, threadgroup half * sk, threadgroup float * ss, ushort tiisg, ushort sgitg) {
        if (q8) {
            flash_attn_ext_hot_scores<block_q8_0, dequantize_q8_0, DK, C, NSG, SH>(k, nb1, sq, sk, ss, tiisg, sgitg);
        } else {
            flash_attn_ext_hot_scores<block_q4_0, dequantize_q4_0, DK, C, NSG, SH>(k, nb1, sq, sk, ss, tiisg, sgitg);
        }
    }
    template <short DV, short C, short NSG, short SH, short PV>
    static inline void values(bool q8, device const char * v, int nb1, threadgroup const float * ss, threadgroup half * sv, threadgroup float * so, ushort tiisg, ushort sgitg) {
        if (q8) {
            flash_attn_ext_hot_values<block_q8_0, dequantize_q8_0, DV, C, NSG, SH, PV>(v, nb1, ss, sv, so, tiisg, sgitg);
        } else {
            flash_attn_ext_hot_values<block_q4_0, dequantize_q4_0, DV, C, NSG, SH, PV>(v, nb1, ss, sv, so, tiisg, sgitg);
        }
    }
};

// kernel_flash_attn_ext over a K/V cache with blocks of 256 cells in two types (ggml-fa-hot.h), both read in place: batches below 32
// queries, mostly the tiles that the query heads of one K/V head share. Whole chunks of cells only, there is no pad buffer.
template<short DK, short DV>
kernel void kernel_flash_attn_ext_hot(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device const char * blk,
        device       char * dst,
        device const char * rel,
        device const char * ib,
        constant ggml_metal_kargs_flash_attn_ext_hot & args_hot,
        device const char    * hk,
        device const char    * hv,
        device const int32_t * map,
        threadgroup  half * shmem_f16 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    // the block types here only say "quantized", the kernel picks the type of each chunk
    kernel_flash_attn_ext_impl<half, half, half, float, float, float,
        block_q8_0, 2, dequantize_q8_0, block_q8_0, 2, dequantize_q8_0,
        DK, DV, OP_FLASH_ATTN_EXT_NQPSG, OP_FLASH_ATTN_EXT_NCPSG, 4, flash_attn_ext_two_types>(
            args, q, k, v, mask, sinks, pad, blk, dst, rel, shmem_f16, tgpig, tiisg, sgitg, ib, &args_hot, hk, hv, map);
}

typedef decltype(kernel_flash_attn_ext_hot<64, 64>) flash_attn_ext_hot_t;

#define FA_HOT(dk, dv) \
template [[host_name("kernel_flash_attn_ext_hot_dk" #dk "_dv" #dv)]] kernel flash_attn_ext_hot_t kernel_flash_attn_ext_hot<dk, dv>;

FA_HOT( 32,  32)
FA_HOT( 64,  64)
FA_HOT( 96,  64)
FA_HOT( 96,  96)
FA_HOT(128,  96)
FA_HOT(128, 128)
FA_HOT(192, 128)
FA_HOT(192, 192)
FA_HOT(256, 256)
FA_HOT(320, 256)
