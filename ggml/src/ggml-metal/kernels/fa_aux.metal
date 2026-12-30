// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common.h"
#include "dequantize.h"

// dequantize a quantized KV cache tensor to contiguous F16 before running the F16 flash attention kernels
// - one thread per block; dispatched separately for K and V
// - ref: https://github.com/ggml-org/llama.cpp/pull/27390
template <
    typename block_t,
    short QK,
    void (*deq_t4x4)(device const block_t *, short, thread float4x4 &)>
kernel void kernel_flash_attn_ext_kv_f16(
        constant ggml_metal_kargs_flash_attn_ext_kv_f16 & args,
        device const char * x,
        device       half * x_dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= (uint) args.nblocks) {
        return;
    }

    const uint nb = args.ne0/QK;
    const uint i0 = gid%nb;
    uint ib       = gid/nb;
    const uint i1 = ib%args.ne1;
    ib /= args.ne1;
    const uint i2 = ib%args.ne2;
    const uint i3 = ib/args.ne2;

    const uint64_t offs = i0*args.nb0 + i1*args.nb1 + i2*args.nb2 + i3*args.nb3;

    device const block_t * src = (device const block_t *) (x + offs);
    device half4 * dst = (device half4 *) x_dst + (QK/4)*gid;

    for (short i = 0; i < QK/16; ++i) {
        float4x4 reg;
        deq_t4x4(src, i, reg);
        dst[4*i + 0] = (half4) reg[0];
        dst[4*i + 1] = (half4) reg[1];
        dst[4*i + 2] = (half4) reg[2];
        dst[4*i + 3] = (half4) reg[3];
    }
}

typedef decltype(kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>) kernel_flash_attn_ext_kv_f16_t;

template [[host_name("kernel_flash_attn_ext_kv_q4_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_0, 32, dequantize_q4_0>;
template [[host_name("kernel_flash_attn_ext_kv_q4_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_1, 32, dequantize_q4_1>;
template [[host_name("kernel_flash_attn_ext_kv_q5_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_0, 32, dequantize_q5_0>;
template [[host_name("kernel_flash_attn_ext_kv_q5_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_1, 32, dequantize_q5_1>;
template [[host_name("kernel_flash_attn_ext_kv_q8_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>;

// gather the K/V cache rows referenced by the kv_rows lists into contiguous buffers
// - one threadgroup per (row, stream); the attention is then run as a standard dense op over the
//   gathered rows, which avoids the per-tile K/V gather in the main kernels
// - negative rows are padding: filled with zeros, their mask entries are -INF so they contribute nothing
// - T is the K/V cache type, or F16 for the dequantized scratch
template <typename T>
kernel void kernel_flash_attn_ext_rows(
        constant ggml_metal_kargs_flash_attn_ext_rows & args,
        device const char * k_src,
        device const char * v_src,
        device const int  * rows,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    const int64_t i1 = tgpig[0]; // row index
    const int64_t i3 = tgpig[1]; // stream

    const int64_t row = rows[i1 + i3*args.ne11];

    // gathered layout: [DK, n_rows, n_head_kv, n_streams] and [DV, n_rows, n_head_kv, n_streams]
    device T4 * k_dst = (device T4 *) (dst + i3*args.ne_12_2*args.ne11*args.ne10*sizeof(T));
    device T4 * v_dst = (device T4 *) (dst + args.v_off + i3*args.ne_12_2*args.ne11*args.ne20*sizeof(T));

    // note: the K/V cache is shared by all streams (ne13 = ne23 = 1), the row list selects the rows
    // each thread copies up to 4 T4 values (32 bytes) to keep the memory transactions large

    // K: all heads of this row
    {
        const int64_t per_head = args.ne10/4;

        for (int64_t i2 = 0; i2 < args.ne_12_2; ++i2) {
            for (int64_t i0 = 4*tiitg; i0 < per_head; i0 += 4*ntg.x) {
                const int n = (int) min((int64_t) 4, per_head - i0);

                device T4 * dst4 = k_dst + (i2*args.ne11 + i1)*per_head + i0;

                if (row >= 0) {
                    device const T4 * src4 = (device const T4 *) (k_src + row*args.nb11 + i2*args.nb12) + i0;
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = src4[j];
                    }
                } else {
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = (T4) ((float4) 0.0f);
                    }
                }
            }
        }
    }

    // V: all heads of this row
    {
        const int64_t per_head = args.ne20/4;

        for (int64_t i2 = 0; i2 < args.ne_12_2; ++i2) {
            for (int64_t i0 = 4*tiitg; i0 < per_head; i0 += 4*ntg.x) {
                const int n = (int) min((int64_t) 4, per_head - i0);

                device T4 * dst4 = v_dst + (i2*args.ne11 + i1)*per_head + i0;

                if (row >= 0) {
                    device const T4 * src4 = (device const T4 *) (v_src + row*args.nb21 + i2*args.nb22) + i0;
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = src4[j];
                    }
                } else {
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = (T4) ((float4) 0.0f);
                    }
                }
            }
        }
    }
}

// for the folded matrix kernels: one threadgroup per (chunk, stream). a chunk that is one run of cache rows is read from
// the cache, only its first row is noted here, else its rows are gathered. negative rows are padding, their mask entries
// are -INF, so a run may end with them as long as it stays inside the cache
kernel void kernel_flash_attn_ext_rows_chunk(
        constant ggml_metal_kargs_flash_attn_ext_rows_chunk & args,
        device const char * k_src,
        device const char * v_src,
        device const int  * rows,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    const int C = OP_FLASH_ATTN_EXT_NCPSG;

    const int64_t ic0 = tgpig[0];
    const int64_t il0 = tgpig[1]*(int64_t) args.ne11 + ic0*C; // place in the lists

    const int first = rows[il0];

    bool run = first >= 0 && first + C <= args.ne11_kv;

    for (short i = tiisg; i < C; i += N_SIMDWIDTH) {
        const int row = rows[il0 + i];

        run = run && (row < 0 || row == first + i);
    }

    run = simd_all(run);

    if (tiisg == 0) {
        ((device int *) dst)[tgpig[1]*(args.ne11/C) + ic0] = run ? first : -1;
    }

    if (run) {
        return;
    }

    for (short i = tiisg; i < C; i += N_SIMDWIDTH) {
        const int64_t row = rows[il0 + i];

        device       uint2 * k_dst = (device       uint2 *) (dst + args.k_off + (il0 + i)*args.nb11);
        device       uint2 * v_dst = (device       uint2 *) (dst + args.v_off + (il0 + i)*args.nb21);
        device const uint2 * k_row = (device const uint2 *) (k_src + max(row, (int64_t) 0)*args.nb11);
        device const uint2 * v_row = (device const uint2 *) (v_src + max(row, (int64_t) 0)*args.nb21);

        for (int j = 0; j < (int) (args.nb11/sizeof(uint2)); ++j) {
            k_dst[j] = row < 0 ? uint2(0) : k_row[j];
        }

        for (int j = 0; j < (int) (args.nb21/sizeof(uint2)); ++j) {
            v_dst[j] = row < 0 ? uint2(0) : v_row[j];
        }
    }
}

typedef decltype(kernel_flash_attn_ext_rows<half>) kernel_flash_attn_ext_rows_t;

template [[host_name("kernel_flash_attn_ext_rows_f16")]]  kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_rows_bf16")]] kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<bfloat>;
#endif
template [[host_name("kernel_flash_attn_ext_rows_f8_e4m3")]] kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<uint8_t>;

constant bool FC_flash_attn_ext_pad_has_mask [[function_constant(FC_FLASH_ATTN_EXT_PAD + 0)]];
constant bool FC_flash_attn_ext_pad_has_rows [[function_constant(FC_FLASH_ATTN_EXT_PAD + 1)]];

constant int32_t FC_flash_attn_ext_pad_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_PAD + 25)]];

// pad the last chunk of C elements of k and v into a an extra pad buffer
// - with kv_rows, the rows of the last chunk are gathered through the row list (the K/V cache is shared by all streams)
kernel void kernel_flash_attn_ext_pad(
        constant ggml_metal_kargs_flash_attn_ext_pad & args,
        device const char * k,
        device const char * v,
        device const char * mask,
        device       char * dst,
        device const int  * rows,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t C = FC_flash_attn_ext_pad_ncpsg;

    device char * k_pad    = dst;
    device char * v_pad    = k_pad + args.nb11*C*args.ne_12_2*args.ne_12_3;
    device char * mask_pad = v_pad + args.nb21*C*args.ne_12_2*args.ne_12_3;

    const int32_t icp = args.ne11 % C;
    const int32_t ic0 = args.ne11 - icp;

    const int32_t i1 = tgpig[0];
    const int32_t i2 = tgpig[1];
    const int32_t i3 = tgpig[2];

    if (i2 < args.ne_12_2 && i3 < args.ne_12_3) {
        device char * k_dst = k_pad + args.nb11*i1 + args.nb11*C*i2 + args.nb11*C*args.ne_12_2*i3;
        device char * v_dst = v_pad + args.nb21*i1 + args.nb21*C*i2 + args.nb21*C*args.ne_12_2*i3;

        // the row list of this stream selects the K/V cache rows of the last chunk
        // note: the cache rows can span all K/V heads, so only the per-head bytes are copied
        const int64_t ic  = ic0 + i1;
        const int64_t row = FC_flash_attn_ext_pad_has_rows && ic < args.ne11 ? rows[ic + (int64_t) i3*args.ne11] : -1;

        const bool pad = FC_flash_attn_ext_pad_has_rows ? row < 0 : i1 >= icp;

        // copy only ne10/ne20 elements: nb11/nb21 can span all KV heads also without kv_rows (interleaved cache)
        const uint64_t nb_k = args.nbk_row;
        const uint64_t nb_v = args.nbv_row;

        if (pad) {
            // here it is not important the exact value that will be used as we rely on masking out the scores in the attention
            for (uint64_t i = tiitg; i < nb_k; i += ntg.x) {
                k_dst[i] = 0;
            }
            for (uint64_t i = tiitg; i < nb_v; i += ntg.x) {
                v_dst[i] = 0;
            }
        } else {
            device const char * k_src = FC_flash_attn_ext_pad_has_rows
                ? k + (int64_t) row*args.nb11 + args.nb12*i2
                : k + args.nb11*(ic0 + i1) + args.nb12*i2 + args.nb13*i3;
            device const char * v_src = FC_flash_attn_ext_pad_has_rows
                ? v + (int64_t) row*args.nb21 + args.nb22*i2
                : v + args.nb21*(ic0 + i1) + args.nb22*i2 + args.nb23*i3;

            for (uint64_t i = tiitg; i < nb_k; i += ntg.x) {
                k_dst[i] = k_src[i];
            }
            for (uint64_t i = tiitg; i < nb_v; i += ntg.x) {
                v_dst[i] = v_src[i];
            }
        }
    }

    if (FC_flash_attn_ext_pad_has_mask) {
        if (i2 < args.ne32 && i3 < args.ne33) {
            for (int ib = i1; ib < args.ne31; ib += C) {
                device const half * mask_src = (device const half *)(mask      + args.nb31*ib + args.nb32*i2 + args.nb33*i3) + ic0;
                device       half * mask_dst = (device       half *)(mask_pad) + C*ib + C*args.ne31*i2 + C*args.ne31*args.ne32*i3;

                for (int i = tiitg; i < C; i += ntg.x) {
                    if (i >= icp) {
                        mask_dst[i] = -MAXHALF;
                    } else {
                        mask_dst[i] = mask_src[i];
                    }
                }
            }
        }
    }
}

constant int32_t FC_flash_attn_ext_blk_nqptg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 24)]];
constant int32_t FC_flash_attn_ext_blk_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 25)]];
constant bool    FC_flash_attn_ext_blk_part  [[function_constant(FC_FLASH_ATTN_EXT_BLK + 26)]]; // a tile can have more rows than the mask: these do not count

// scan the blocks of the mask that are not masked
// 0 -     masked (i.e. full of -INF, skip)
// 1 - not masked (i.e. at least one element of the mask is not -INF)
// 2 - all zero
kernel void kernel_flash_attn_ext_blk(
        constant ggml_metal_kargs_flash_attn_ext_blk & args,
        device const char * mask,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    // block size C x Q
    const int32_t Q = FC_flash_attn_ext_blk_nqptg;
    const int32_t C = FC_flash_attn_ext_blk_ncpsg;

    constexpr short NW  = N_SIMDWIDTH;

    const int32_t i3 = tgpig[2]/args.ne32;
    const int32_t i2 = tgpig[2]%args.ne32;
    const int32_t i1 = tgpig[1];
    const int32_t i0 = tgpig[0];

    char res = i0*C + C > args.ne30 || (!FC_flash_attn_ext_blk_part && i1*Q + Q > args.ne31) ? 1 : 0;

    device const half * mask_src = (device const half *) (mask + (i1*Q)*args.nb31 + i2*args.nb32 + i3*args.nb33) + i0*C + tiisg;

    // detailed check of the elements of the block
    if ((C > NW || Q > 1) && res == 0) {
        half mmin =  MAXHALF;
        half mmax = -MAXHALF;

        FOR_UNROLL (short j = 0; j < Q; ++j) {
            if (FC_flash_attn_ext_blk_part && i1*Q + j >= args.ne31) {
                break;
            }

            FOR_UNROLL (short ii = 0; ii < C/NW; ++ii) {
                mmin = min(mmin, mask_src[ii*NW]);
                mmax = max(mmax, mask_src[ii*NW]);
            }

            mask_src += args.nb31/2;
        }

        mmin = simd_min(mmin);
        mmax = simd_max(mmax);

        if (mmax > -MAXHALF) {
            if (mmin == 0.0 && mmax == 0.0) {
                res = 2;
            } else {
                res = 1;
            }
        }
    }

    const int32_t nblk1 = ((args.ne01 + Q - 1)/Q);
    const int32_t nblk0 = ((args.ne30 + C - 1)/C);

    if (tiisg == 0) {
        dst[((i3*args.ne32 + i2)*nblk1 + i1)*nblk0 + i0] = res;
    }
}
// compress the finite entries of each KQ mask row into a list of KV indices (ascending order),
// padded with -1 up to n_kv_max_padded (a multiple of OP_FLASH_ATTN_EXT_VEC_NCPSG)
// one threadgroup per mask row; the mask remains the single source of truth for the values
kernel void kernel_flash_attn_ext_vec_idx(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const half * mask,
        device       int  * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NLOCAL = 32; // max finite positions kept in registers per thread

    const int i1 = tgpig[0];
    const int i2 = tgpig[1];
    const int i3 = tgpig[2];

    device const half * pm  = (device const half *) ((device const char *) mask + i1*args.nb31 + i2*args.nb32 + i3*args.nb33);
    device int * pidx = idx + (((int64_t)i3*args.ne32 + i2)*args.ne31 + i1)*args.n_kv_max_padded;

    const int n  = args.ne30;
    const int q  = n/ntg.x;
    const int r  = n%ntg.x;

    // each thread handles a contiguous slice of the mask row
    const int r0 = q*tiitg + min((int) tiitg, r);
    const int r1 = r0 + q + (tiitg < r ? 1 : 0);

    // count the finite entries in the slice and keep their positions in registers (single mask read)
    int cnt = 0;  // total finite entries in the slice
    int nloc = 0; // finite entries kept in registers
    int local[NLOCAL];
    for (int i = r0; i < r1; ++i) {
        if (isfinite((float) pm[i])) {
            if (nloc < NLOCAL) {
                local[nloc] = i;
                nloc++;
            }
            cnt++;
        }
    }

    const short sgitg = tiitg/NW;
    const short tiisg = tiitg%NW;

    threadgroup int tcount[8];

    // simd_sum is a collective: all lanes must evaluate it
    const int sg_sum = simd_sum(cnt);
    if (tiisg == 0) {
        tcount[sgitg] = sg_sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total = 0;
    for (short s = 0; s < ntg.x/NW; ++s) {
        total += tcount[s];
    }

    // base offset of this thread's slice in the output list (exclusive scan within the simdgroup)
    int sg_base = 0;
    for (short s = 0; s < sgitg; ++s) {
        sg_base += tcount[s];
    }

    // exclusive prefix scan of the per-thread counts within the simdgroup
    int incl = cnt;
    for (int d = 1; d < NW; d <<= 1) {
        const int v = simd_shuffle_up(incl, d);
        if (tiisg >= d) {
            incl += v;
        }
    }
    const int base = sg_base + (incl - cnt);

    // write the finite positions in order; if the hint is violated, keep only the first n_kv_max entries
    int j = 0;
    for (; j < nloc && base + j < args.n_kv_max; ++j) {
        pidx[base + j] = local[j];
    }

    // a dense mask may have more than NLOCAL finite entries in a slice; re-read the mask to write the rest
    if (cnt > nloc && base + nloc < args.n_kv_max) {
        int j2 = 0;
        for (int i = r0; i < r1; ++i) {
            if (isfinite((float) pm[i])) {
                if (j2 >= nloc) {
                    pidx[base + j2] = i;
                }
                j2++;
                if (base + j2 >= args.n_kv_max) {
                    break;
                }
            }
        }
    }

    // pad the tail of the list with -1
    const int count = min(total, args.n_kv_max);
    for (int i = count + tiitg; i < args.n_kv_max_padded; i += ntg.x) {
        pidx[i] = -1;
    }
}

// true if one of the nr mask rows sees cell i
static inline bool fa_sel_seen(device const char * pm, uint64_t nb31, short nr, int i) {
    bool res = false;
    for (short g = 0; g < nr; ++g) {
        res = res || isfinite((float) ((device const half *) (pm + g*nb31))[i]);
    }
    return res;
}

// the same list for GT neighbouring mask rows together: the cells that any of them sees, padded up to GT*n_kv_max_padded
template<short GT>
kernel void kernel_flash_attn_ext_sel_idx(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const half * mask,
        device       int  * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NLOCAL = 32; // max finite positions kept in registers per thread

    const int i1 = tgpig[0];
    const int i2 = tgpig[1];
    const int i3 = tgpig[2];

    device const char * pm = (device const char *) mask + i1*GT*args.nb31 + i2*args.nb32 + i3*args.nb33;
    device int * pidx = idx + (((int64_t)i3*args.ne32 + i2)*((args.ne31 + GT - 1)/GT) + i1)*GT*args.n_kv_max_padded;

    const int n_max = GT*args.n_kv_max;
    const short nr  = min((int) GT, args.ne31 - i1*GT);

    const int n  = args.ne30;
    const int q  = n/ntg.x;
    const int r  = n%ntg.x;

    // each thread handles a contiguous slice of the mask row
    const int r0 = q*tiitg + min((int) tiitg, r);
    const int r1 = r0 + q + (tiitg < r ? 1 : 0);

    // count the finite entries in the slice and keep their positions in registers (single mask read)
    int cnt = 0;  // total finite entries in the slice
    int nloc = 0; // finite entries kept in registers
    int local[NLOCAL];
    for (int i = r0; i < r1; ++i) {
        if (fa_sel_seen(pm, args.nb31, nr, i)) {
            if (nloc < NLOCAL) {
                local[nloc] = i;
                nloc++;
            }
            cnt++;
        }
    }

    const short sgitg = tiitg/NW;
    const short tiisg = tiitg%NW;

    threadgroup int tcount[8];

    // simd_sum is a collective: all lanes must evaluate it
    const int sg_sum = simd_sum(cnt);
    if (tiisg == 0) {
        tcount[sgitg] = sg_sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total = 0;
    for (short s = 0; s < ntg.x/NW; ++s) {
        total += tcount[s];
    }

    // base offset of this thread's slice in the output list (exclusive scan within the simdgroup)
    int sg_base = 0;
    for (short s = 0; s < sgitg; ++s) {
        sg_base += tcount[s];
    }

    // exclusive prefix scan of the per-thread counts within the simdgroup
    int incl = cnt;
    for (int d = 1; d < NW; d <<= 1) {
        const int v = simd_shuffle_up(incl, d);
        if (tiisg >= d) {
            incl += v;
        }
    }
    const int base = sg_base + (incl - cnt);

    // write the finite positions in order; if the hint is violated, keep only the first n_kv_max entries
    int j = 0;
    for (; j < nloc && base + j < n_max; ++j) {
        pidx[base + j] = local[j];
    }

    // a dense mask may have more than NLOCAL finite entries in a slice; re-read the mask to write the rest
    if (cnt > nloc && base + nloc < n_max) {
        int j2 = 0;
        for (int i = r0; i < r1; ++i) {
            if (fa_sel_seen(pm, args.nb31, nr, i)) {
                if (j2 >= nloc) {
                    pidx[base + j2] = i;
                }
                j2++;
                if (base + j2 >= n_max) {
                    break;
                }
            }
        }
    }

    // pad the tail of the list with -1
    const int count = min(total, n_max);
    for (int i = count + tiitg; i < GT*args.n_kv_max_padded; i += ntg.x) {
        pidx[i] = -1;
    }
}

typedef decltype(kernel_flash_attn_ext_sel_idx<4>) flash_attn_ext_sel_idx_t;

template [[host_name("kernel_flash_attn_ext_sel_idx_2")]] kernel flash_attn_ext_sel_idx_t kernel_flash_attn_ext_sel_idx<2>;
template [[host_name("kernel_flash_attn_ext_sel_idx_4")]] kernel flash_attn_ext_sel_idx_t kernel_flash_attn_ext_sel_idx<4>;

// the bits of 4 neighbouring cells that a mask row sees. soft: one of them has another finite value than 0
static inline uint fa_sel_run(device const half * pm, int i, int n, thread bool & soft) {
    uint res = 0;
    for (short c = 0; c < 4 && i*4 + c < n; ++c) {
        const float x = pm[i*4 + c];
        if (isfinite(x)) {
            res |= 1u << c;
            soft = soft || x != 0.0f;
        }
    }
    return res;
}

// the lists of kernel_flash_attn_ext_sel8_tensor: the runs of 4 neighbouring cells that one of GT mask rows sees, in order.
// First value: 2*number of runs + 1 if the mask holds other values than 0 and -INF. Then one value per run: number of the run in the
// high 16 bits, bit 4*row + cell set if the row sees the cell
template<short GT>
kernel void kernel_flash_attn_ext_sel_runs(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const half * mask,
        device       uint * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NLOCAL = 32; // max runs kept in registers per thread

    const int i1 = tgpig[0];
    const int i3 = tgpig[2];

    device const char * pm = (device const char *) mask + i1*GT*args.nb31 + i3*args.nb33;
    device uint * pidx = idx + ((int64_t) i3*((args.ne31 + GT - 1)/GT) + i1)*(GT*args.n_kv_max_padded + 1);

    const int n_max = GT*args.n_kv_max_padded;
    const short nr  = min((int) GT, args.ne31 - i1*GT);

    const int n = (args.ne30 + 3)/4;
    const int q = n/ntg.x;
    const int r = n%ntg.x;

    // each thread handles a contiguous slice of the mask rows
    const int r0 = q*tiitg + min((int) tiitg, r);
    const int r1 = r0 + q + (tiitg < r ? 1 : 0);

    bool soft = false;
    int  cnt  = 0;
    uint local[NLOCAL];
    for (int i = r0; i < r1; ++i) {
        uint e = 0;
        for (short g = 0; g < nr; ++g) {
            e |= fa_sel_run((device const half *) (pm + g*args.nb31), i, args.ne30, soft) << (4*g);
        }
        if (e) {
            if (cnt < NLOCAL) {
                local[cnt] = ((uint) i << 16) | e;
            }
            cnt++;
        }
    }

    const short sgitg = tiitg/NW;
    const short tiisg = tiitg%NW;

    threadgroup int tcount[8];

    // simd_sum is a collective: all lanes must evaluate it. Twice the number of runs, the low bit collects soft
    const int sg_sum  = simd_sum(cnt);
    const int sg_soft = simd_sum((int) soft);
    if (tiisg == 0) {
        tcount[sgitg] = 2*sg_sum + (sg_soft > 0 ? 1 : 0);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total = 0;
    int any   = 0;
    int base  = 0; // of this thread's slice in the list
    for (short s = 0; s < ntg.x/NW; ++s) {
        if (s < sgitg) {
            base += tcount[s]/2;
        }
        total += tcount[s]/2;
        any   |= tcount[s] & 1;
    }

    // exclusive prefix scan of the counts within the simdgroup
    int incl = cnt;
    for (int d = 1; d < NW; d <<= 1) {
        const int v = simd_shuffle_up(incl, d);
        if (tiisg >= d) {
            incl += v;
        }
    }
    base += incl - cnt;

    if (tiitg == 0) {
        pidx[0] = (uint) min(total, n_max)*2 + any;
    }

    pidx += 1;

    const int nloc = min(cnt, (int) NLOCAL);
    for (int j = 0; j < nloc && base + j < n_max; ++j) {
        pidx[base + j] = local[j];
    }

    // more runs than the registers hold: read the mask again for the rest
    if (cnt > nloc) {
        int j = 0;
        for (int i = r0; i < r1 && base + j < n_max; ++i) {
            uint e = 0;
            for (short g = 0; g < nr; ++g) {
                e |= fa_sel_run((device const half *) (pm + g*args.nb31), i, args.ne30, soft) << (4*g);
            }
            if (e) {
                if (j >= nloc) {
                    pidx[base + j] = ((uint) i << 16) | e;
                }
                j++;
            }
        }
    }
}

typedef decltype(kernel_flash_attn_ext_sel_runs<4>) flash_attn_ext_sel_runs_t;

template [[host_name("kernel_flash_attn_ext_sel_runs_2")]] kernel flash_attn_ext_sel_runs_t kernel_flash_attn_ext_sel_runs<2>;
template [[host_name("kernel_flash_attn_ext_sel_runs_4")]] kernel flash_attn_ext_sel_runs_t kernel_flash_attn_ext_sel_runs<4>;

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
// the lists of kernel_flash_attn_ext_vec_idx (GT = 1), kernel_flash_attn_ext_sel_idx and (RUNS) kernel_flash_attn_ext_sel_runs from a
// mask with one bit per cell (ggml_top_k_mask_bits). args.ne30 is the number of 32-bit words of a mask row
template<short GT, bool RUNS>
kernel void kernel_flash_attn_ext_idx_bits(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const uint * mask,
        device       int  * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;

    const int i1 = tgpig[0];
    const int i2 = tgpig[1];
    const int i3 = tgpig[2];

    device const char * pm = (device const char *) mask + i1*GT*args.nb31 + i2*args.nb32 + i3*args.nb33;

    const int64_t il = ((int64_t) i3*args.ne32 + i2)*((args.ne31 + GT - 1)/GT) + i1;

    device int * pidx = idx + (RUNS ? il*(GT*args.n_kv_max_padded + 1) : il*GT*args.n_kv_max_padded);

    const int n_max = RUNS ? GT*args.n_kv_max_padded : GT*args.n_kv_max;
    const short nr  = min((int) GT, args.ne31 - i1*GT);

    // each thread handles a contiguous slice of the words
    const int q  = args.ne30/ntg.x;
    const int r  = args.ne30%ntg.x;
    const int r0 = q*tiitg + min((int) tiitg, r);
    const int r1 = r0 + q + (tiitg < r ? 1 : 0);

    const short sgitg = tiitg/NW;
    const short tiisg = tiitg%NW;

    threadgroup int tcount[32];

    int cnt  = 0;
    int base = 0;

    // first the number of entries of every thread, then the entries
    for (short pass = 0; pass < 2; ++pass) {
        int j = 0;

        for (int i = r0; i < r1; ++i) {
            uint w[GT];
            uint u = 0;
            FOR_UNROLL (short g = 0; g < GT; ++g) {
                w[g] = g < nr ? ((device const uint *) (pm + g*args.nb31))[i] : 0u;
                u |= w[g];
            }

            if (RUNS) {
                // one bit per run of 4 cells
                u |= u >> 1;
                u |= u >> 2;
                u &= 0x11111111u;
            }

            if (pass == 0) {
                cnt += popcount(u);
                continue;
            }

            for (; u != 0 && base + j < n_max; u &= u - 1, ++j) {
                const int b = ctz(u);

                if (RUNS) {
                    uint e = 0;
                    FOR_UNROLL (short g = 0; g < GT; ++g) {
                        e |= ((w[g] >> b) & 15u) << (4*g);
                    }
                    pidx[1 + base + j] = (int) (((uint) (8*i + b/4) << 16) | e);
                } else {
                    pidx[base + j] = 32*i + b;
                }
            }
        }

        if (pass == 0) {
            // simd_sum is a collective: all lanes must evaluate it
            const int sg_sum = simd_sum(cnt);
            base = simd_prefix_exclusive_sum(cnt);

            if (tiisg == 0) {
                tcount[sgitg] = sg_sum;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (short s = 0; s < sgitg; ++s) {
                base += tcount[s];
            }
        }
    }

    int total = 0;
    for (short s = 0; s < ntg.x/NW; ++s) {
        total += tcount[s];
    }
    total = min(total, n_max);

    if (RUNS) {
        if (tiitg == 0) {
            pidx[0] = 2*total; // all values are 0 or -INF
        }
    } else {
        // pad the tail of the list with -1
        for (int i = total + tiitg; i < GT*args.n_kv_max_padded; i += ntg.x) {
            pidx[i] = -1;
        }
    }
}

typedef decltype(kernel_flash_attn_ext_idx_bits<4, false>) flash_attn_ext_idx_bits_t;

template [[host_name("kernel_flash_attn_ext_idx_bits_1")]]  kernel flash_attn_ext_idx_bits_t kernel_flash_attn_ext_idx_bits<1, false>;
template [[host_name("kernel_flash_attn_ext_idx_bits_2")]]  kernel flash_attn_ext_idx_bits_t kernel_flash_attn_ext_idx_bits<2, false>;
template [[host_name("kernel_flash_attn_ext_idx_bits_4")]]  kernel flash_attn_ext_idx_bits_t kernel_flash_attn_ext_idx_bits<4, false>;
template [[host_name("kernel_flash_attn_ext_runs_bits_2")]] kernel flash_attn_ext_idx_bits_t kernel_flash_attn_ext_idx_bits<2, true>;
template [[host_name("kernel_flash_attn_ext_runs_bits_4")]] kernel flash_attn_ext_idx_bits_t kernel_flash_attn_ext_idx_bits<4, true>;
// SPDX-SnippetEnd

constant int32_t FC_flash_attn_ext_vec_reduce_DV  [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 0)]];
constant int32_t FC_flash_attn_ext_vec_reduce_NWG [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 1)]];

kernel void kernel_flash_attn_ext_vec_reduce(
        constant ggml_metal_kargs_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
#define NWG (FC_flash_attn_ext_vec_reduce_NWG)
#define DV  (FC_flash_attn_ext_vec_reduce_DV)

    const uint64_t rid = tgpig;

    const short iwg = tiisg;

    device const float  * ss    = (device const float  *) htmp + (uint64_t)args.nrows*DV*NWG;

    // fewer workgroups than lanes: the other lanes add nothing
    const bool has_wg = NWG == 32 || iwg < NWG;

    float S = has_wg ? ss[rid*(2*NWG) + 2*iwg + 0] : 0.0f;
    float M = has_wg ? ss[rid*(2*NWG) + 2*iwg + 1] : -FLT_MAX/2;

    const float m  = simd_max(M);
    const float ms = exp(M - m);

    S = simd_sum(S*ms);
    S = S == 0.0f ? 0.0f : 1.0f/S;

    const short DV4 = DV/4;

    device const float4 * htmp4 = (device const float4 *) htmp + rid*DV4*NWG;
    device       float4 * dst4  = (device       float4 *) dst  + rid*DV4;

    for (short i = sgitg; i < DV4; i += NWG) {
        const float4 v = simd_sum(has_wg ? htmp4[i*NWG + iwg]*ms : float4(0.0f));

        if (iwg == 0) {
            dst4[i] = v*S;
        }
    }

#undef NWG
#undef DV
}

constant short FC_lightning_indexer_nh [[function_constant(FC_LIGHTNING_INDEXER + 0)]];
constant bool  FC_lightning_indexer_w_const [[function_constant(FC_LIGHTNING_INDEXER + 1)]]; // head weights = args.w_val
constant bool  FC_lightning_indexer_gather  [[function_constant(FC_LIGHTNING_INDEXER + 2)]]; // key i is the k row kcells[i]

template<
    typename kd4x4_t,
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread half4x4 &)>
kernel void kernel_lightning_indexer(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        device const int32_t * kcells,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short DK    = OP_LIGHTNING_INDEXER_DK;
    const     short NH    = FC_lightning_indexer_nh;
    constexpr short NHPTG = OP_LIGHTNING_INDEXER_NHPTG;
    constexpr short NKPSG = OP_LIGHTNING_INDEXER_NKPSG;
    constexpr short NSG   = OP_LIGHTNING_INDEXER_NSG;
    constexpr short NBPTG = OP_LIGHTNING_INDEXER_NBPTG;

    constexpr short DK4  = DK/4;
    constexpr short DK8  = DK/8;
    constexpr short DK16 = DK/16;

    constexpr short NK  = NKPSG*NSG; // keys    per threadgroup
    constexpr short NTG = 32*NSG;    // threads per threadgroup

    const int i_stream = tgpig.z;
    const int i_kv_0   = tgpig.x*NK;            // first key of this threadgroup
    const int i_kv     = i_kv_0 + sgitg*NKPSG;  // first key of this simdgroup

    threadgroup half sk[NK * DK16 * 16];
    threadgroup half4x4 * sk4x4 = (threadgroup half4x4 *) sk;

    for (short i = tiitg; i < NK*DK16; i += NTG) {
        const short ik  = i/DK16;
        const short i16 = i%DK16;

        half4x4 tmp;

        if (i_kv_0 + ik < args.n_kv) {
            const int64_t ir = FC_lightning_indexer_gather ? (int64_t) kcells[i_kv_0 + ik] : (int64_t) (i_kv_0 + ik);

            device const kd4x4_t * kr = (device const kd4x4_t *) (k + ir*args.nbk2 + i_stream*args.nbk3);

            deq_k(kr + i16/nl_k, i16%nl_k, tmp);
        } else {
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                tmp[j] = half4(0.0h);
            }
        }

        sk4x4[i] = tmp;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // K tile of this simdgroup, transposed to [DK, NKPSG]
    simdgroup_half8x8 mk[DK8];

    FOR_UNROLL (short i = 0; i < DK8; ++i) {
        simdgroup_load(mk[i], sk + sgitg*NKPSG*DK + 8*i, DK, 0, true);
    }

    threadgroup half4   sq4[NHPTG*DK4];
    threadgroup half  * sq = (threadgroup half *) sq4;

    threadgroup float sw [NHPTG];
    threadgroup float sqk[NSG*NHPTG*NKPSG];

    const int i_batch_0 = tgpig.y*NBPTG;
    const int n_batch   = min((int) NBPTG, args.n_batch - i_batch_0);

    for (short ib = 0; ib < n_batch; ++ib) {
        const int i_batch = i_batch_0 + ib;

        device const char * pq = q + i_batch*args.nbq2 + i_stream*args.nbq3;
        device const char * pw = w + i_batch*args.nbw1 + i_stream*args.nbw3;

        float score = 0.0f;

        FOR_UNROLL (short i_head = 0; i_head < NH; i_head += NHPTG) {
            // stage the Q tile [DK, NHPTG] and the (prescaled) head weights, heads past NH are zero
            for (short i = tiitg; i < NHPTG*DK4; i += NTG) {
                const short ih = i/DK4;
                const short i4 = i%DK4;

                if (i_head + ih < NH) {
                    device const float4 * q4 = (device const float4 *) (pq + (i_head + ih)*args.nbq1);

                    sq4[ih*DK4 + i4] = half4(q4[i4]);
                } else {
                    sq4[ih*DK4 + i4] = half4(0.0h);
                }
            }

            if (tiitg < NHPTG) {
                sw[tiitg] = i_head + tiitg < NH ? (FC_lightning_indexer_w_const ? args.w_val : ((device const float *) pw)[i_head + tiitg]) : 0.0f;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_half8x8 mq;

                simdgroup_load(mq, sq + 8*i, DK, 0, false);
                simdgroup_multiply_accumulate(mqk, mq, mk[i], mqk);
            }

            threadgroup float * pqk = sqk + sgitg*NHPTG*NKPSG;

            simdgroup_store(mqk, pqk, NKPSG, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // one lane per key: ReLU, apply the head weight and accumulate over the head tile
            if (tiisg < NKPSG) {
                FOR_UNROLL (short ih = 0; ih < NHPTG; ++ih) {
                    score += max(pqk[ih*NKPSG + tiisg], 0.0f)*sw[ih];
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tiisg < NKPSG) {
            const int ik = i_kv + tiisg;
            if (ik < args.n_kv) {
                device const half  * pm = (device const half  *) (m   + i_batch*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
                device       float * pd = (device       float *) (dst + i_batch*args.nb1  + i_stream*args.nb3);

                if (args.m_range) {
                    device const int * pr = (device const int *) pm;

                    pd[ik] = ik >= pr[0] && ik < pr[1] ? score : -INFINITY;
                } else {
                    pd[ik] = score + (float) pm[ik];
                }
            }
        }
    }
}

typedef decltype(kernel_lightning_indexer<half4x4, 1, dequantize_f16>) kernel_lightning_indexer_t;

template [[host_name("kernel_lightning_indexer_f32")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<float4x4, 1, dequantize_f32>;
template [[host_name("kernel_lightning_indexer_f16")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<half4x4,  1, dequantize_f16>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_lightning_indexer_bf16")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<bfloat4x4, 1, dequantize_bf16>;
#endif

template [[host_name("kernel_lightning_indexer_q4_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_lightning_indexer_q4_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_lightning_indexer_q5_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_lightning_indexer_q5_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_lightning_indexer_q8_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_lightning_indexer_f8_e4m3")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_f8_e4m3, 2, dequantize_f8_e4m3>;
