// SPDX-License-Identifier: AGPL-3.0-only
#include "common.h"

#ifdef GGML_METAL_HAS_TENSOR

// the operands are set by hand, which needs the cooperative tensors of OS 26.2
#ifdef GGML_METAL_HAS_OS_26_2

// register fragments of the matrix units (port of LXD-8/llama.cpp metal-m5 de640a479, MIT): each lane holds rows fm and fm + 8, columns fn .. fn + 3 of a 16x16 fragment
// the layout follows MLX steel/gemm/nax.h (MIT, Apple Inc.)
static inline short2 nax_coord(ushort lane) {
    const short qid = lane >> 2;
    const short fm  = (qid & 4) | ((lane >> 1) & 3);
    const short fn  = ((qid & 2) | (lane & 1))*4;
    return short2(fn, fm);
}

// C[16x32] += A[16x16] * B, with B given as two 16x16 fragments along N (transposed when TB)
template<typename CT, typename AT, typename BT, bool TB>
static inline void nax_mma(
        thread vec<CT, 8> & c0, thread vec<CT, 8> & c1,
        thread const vec<AT, 8> & a,
        thread const vec<BT, 8> & b0, thread const vec<BT, 8> & b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, TB, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);

    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto ca = op.template get_left_input_cooperative_tensor <AT, BT, CT>();
    auto cb = op.template get_right_input_cooperative_tensor<AT, BT, CT>();
    auto cc = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ca)>, remove_addrspace_t<decltype(cb)>, CT>();

    FOR_UNROLL (short i = 0; i < 8; ++i) {
        ca[i]     = a[i];
        cb[i]     = b0[i];
        cb[8 + i] = b1[i];
        cc[i]     = c0[i];
        cc[8 + i] = c1[i];
    }

    op.run(ca, cb, cc);

    FOR_UNROLL (short i = 0; i < 8; ++i) {
        c0[i] = cc[i];
        c1[i] = cc[8 + i];
    }
}

// GGML_METAL_GDN_BLOCKS: the gated delta net over blocks of tokens, so that the products run on the matrix units
//
// a token t of a block decays the state, reads it with its key, corrects it by delta and reads it with its query:
//   P(t) = d(t) S(t-1), m(t) = P(t) k(t), delta(t) = b(t) (v(t) - m(t)), S(t) = P(t) + delta(t) k(t)', o(t) = S(t) q(t)
// with S the state before the block and D(t) = d(0)..d(t), M = S K' and O = S Q' give every token's residual against S,
//   r(t) = v(t) - D(t) M(t), the rest is a triangular system between the tokens of the block that is the same for all state rows:
//   [U | Y] = [r] [C | X]', o(t) = D(t) O(t) + Y(t), S = D(end) S + U K
// kernel_gdn_blocks_prep finds C and X, kernel_gdn_blocks_f32 carries the state
//
// the matrix units take 16-bit operands. The errors of r, C, X and U stay in the state and those of K K' and K Q' in C and X, so these go
// in as two 16-bit values, what is left after the first as the second: with one value each the result is off by 2e-7 (nmse), with two by
// 5e-8

typedef struct {
    half  x [2*OP_GDN_BLOCK_NT][OP_GDN_BLOCK_NT]; // [t][r]: C, then X, each row scaled by a power of two
    half  lo[2*OP_GDN_BLOCK_NT][OP_GDN_BLOCK_NT]; // what is left of them
    float unit[2*OP_GDN_BLOCK_NT];               // the inverse scales
    float dec[OP_GDN_BLOCK_NT];                  // D(t)
    float end[4];                                // D(last)
} gdn_block_coef;

static_assert(sizeof(gdn_block_coef) == OP_GDN_BLOCK_COEF_SIZE, "the host sizes the coefficients");

// a power of two that brings values of at most m to about 2^12, 1 for zero
static inline float gdn_block_scale(float m) {
    return m > 1e-30f && m < 1e30f ? exp2(12.0f - floor(log2(m))) : 1.0f;
}

// x as the sum of two 16-bit values: the first takes the upper bits as they are, so x minus it is exact
static inline half2 gdn_block_split(float x) {
    const float h = as_type<float>(as_type<uint>(x) & 0xffffe000u);
    return half2(half(h), half(x - h));
}

// one simdgroup per value head and block
kernel void kernel_gdn_blocks_prep(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * g,
        device const char * b,
        device gdn_block_coef * coef,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr short NT = OP_GDN_BLOCK_NT;

    threadgroup float gram[2][NT][NT]; // [0][s][t] = k(s).k(t), [1][s][t] = k(s).q(t)
    threadgroup float wd[2][NT][NT];   // [0][t][s] = D(t)/D(s) k(t).k(s), s < t; [1][t][s] = D(t)/D(s) q(t).k(s), s <= t
    threadgroup float db[2][NT];       // decay and beta, 1 and 0 past the last token

    const int i23 = tgpig.z;
    const int i21 = tgpig.y;
    const int t0  = tgpig.x*NT;

    const int S_v = args.ne20;

    device const char * kh = k + i23*args.nb13 + (i21 % args.ne11)*args.nb11;
    device const char * qh = q + i23*args.nb03 + (i21 % args.ne01)*args.nb01;

    device gdn_block_coef & c = coef[(i23*args.ne21 + i21)*((args.ne22 + NT - 1)/NT) + tgpig.x];

    const short2 sc = nax_coord(tiisg);

    if (tiisg < NT) {
        const int  t  = t0 + tiisg;
        const bool ok = t < args.ne22;
        const int  ig = (i23*args.ne22 + t)*args.ne21 + i21;

        db[0][tiisg] = ok ? exp(((device const float *) g)[ig]) : 1.0f;
        db[1][tiisg] = ok ?     ((device const float *) b)[ig]  : 0.0f;
    }

    {
        vec<float, 8> c0 = 0.0f;
        vec<float, 8> c1 = 0.0f;

        for (int h = 0; h < S_v; h += 16) {
            vec<half, 8> kf, kl;
            vec<half, 8> qf, ql;

            FOR_UNROLL (short i = 0; i < 2; ++i) {
                const int  t  = t0 + sc.y + i*8;
                const bool ok = t < args.ne22;

                float4 kv = 0.0f;
                float4 qv = 0.0f;
                if (ok) {
                    kv = *((device const float4 *) (kh + t*args.nb12) + (h + sc.x)/4);
                    qv = *((device const float4 *) (qh + t*args.nb02) + (h + sc.x)/4);
                }
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    const half2 kx = gdn_block_split(kv[j]);
                    const half2 qx = gdn_block_split(qv[j]);

                    kf[i*4 + j] = kx[0];
                    kl[i*4 + j] = kx[1];
                    qf[i*4 + j] = qx[0];
                    ql[i*4 + j] = qx[1];
                }
            }

            nax_mma<float, half, half, true>(c0, c1, kf, kf, qf);
            nax_mma<float, half, half, true>(c0, c1, kl, kf, qf);
            nax_mma<float, half, half, true>(c0, c1, kf, kl, ql);
        }

        FOR_UNROLL (short i = 0; i < 2; ++i) {
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                gram[0][sc.y + i*8][sc.x + j] = c0[i*4 + j];
                gram[1][sc.y + i*8][sc.x + j] = c1[i*4 + j];
            }
        }
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);

    {
        const short p = tiisg/NT;
        const short t = tiisg%NT;

        float since = 1.0f;
        for (short s = NT - 1; s >= 0; --s) {
            float w = 0.0f;
            if (s <= t && (s < t || p == 1)) {
                w = since*gram[p][s][t];
            }
            if (s <= t) {
                since *= db[0][s];
            }
            wd[p][t][s] = w;
        }
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);

    // lanes 0..15: the column r = lane of the inverse, then of C and X
    const short r = tiisg%NT;

    float x[NT];
    for (short t = 0; t < NT; ++t) {
        float m = t == r ? 1.0f : 0.0f;
        for (short s = r; s < t; ++s) {
            m -= wd[0][t][s]*x[s];
        }
        x[t] = t < r ? 0.0f : db[1][t]*m;
    }

    float y[NT];
    for (short t = 0; t < NT; ++t) {
        float m = 0.0f;
        for (short s = r; s <= t; ++s) {
            m += wd[1][t][s]*x[s];
        }
        y[t] = m;
    }

    float end = 1.0f;
    for (short t = NT - 1; t >= 0; --t) {
        x[t] *= end;
        end  *= db[0][t];
    }

    float dec = 1.0f;
    for (short t = 0; t < NT; ++t) {
        dec *= db[0][t];
        if (tiisg == 0) {
            c.dec[t] = dec;
        }

        const float ux = gdn_block_scale(simd_max(fabs(x[t])));
        const float uy = gdn_block_scale(simd_max(fabs(y[t])));

        if (tiisg < NT) {
            const half2 xs = gdn_block_split(x[t]*ux);
            const half2 ys = gdn_block_split(y[t]*uy);

            c.x [t][r]      = xs[0];
            c.x [NT + t][r] = ys[0];
            c.lo[t][r]      = xs[1];
            c.lo[NT + t][r] = ys[1];
        }
        if (tiisg == 0) {
            c.unit[t]      = 1.0f/ux;
            c.unit[NT + t] = 1.0f/uy;
        }
    }

    if (tiisg == 0) {
        c.end[0] = end;
    }
}

// one threadgroup per value head, a simdgroup carries OP_GDN_BLOCK_NR rows of its state. S_v is 128
[[kernel, max_total_threads_per_threadgroup(128/OP_GDN_BLOCK_NR*32)]]
void kernel_gdn_blocks_f32(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const gdn_block_coef * coef,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort sgptg [[simdgroups_per_threadgroup]]) {
    constexpr short NT = OP_GDN_BLOCK_NT;
    constexpr short NH = 8; // fragments of 16 state columns

    threadgroup half4 kq[2*NT][NH*4]; // keys, then queries

    const int i23 = tgpig.z;
    const int i21 = tgpig.y;

    const int S_v = NH*16;
    const int nt  = args.ne22;
    const int nb  = (nt + NT - 1)/NT;

    const float scale = 1.0f/sqrt((float) S_v);

    device const char * kh = k + i23*args.nb13 + (i21 % args.ne11)*args.nb11;
    device const char * qh = q + i23*args.nb03 + (i21 % args.ne01)*args.nb01;
    device const char * vh = v + i23*args.nb23 + i21*args.nb21;

    coef += (i23*args.ne21 + i21)*nb;

    const short2 sc = nax_coord(tiisg);

    // a lane holds the state rows row[0] and row[1], four columns from sc.x on of every fragment
    int row[2];
    row[0] = sgitg*OP_GDN_BLOCK_NR + sc.y;
    row[1] = row[0] + 8;

    const int state_base = (i23*args.ne21 + i21)*S_v*S_v;

    device const float4 * s_in = (device const float4 *) ((device const float *) s + state_base);

    vec<float, 8> ls[NH];
    FOR_UNROLL (short h = 0; h < NH; ++h) {
        FOR_UNROLL (short i = 0; i < 2; ++i) {
            const float4 x = s_in[(row[i]*S_v + h*16 + sc.x)/4];
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                ls[h][i*4 + j] = x[j];
            }
        }
    }

    // replay: the pending tokens before the new ones, token by token (see ggml_gated_delta_net_ext)
    const int n_r = args.n_pend > 0 ? ((device const int32_t *) n_rep)[i23] : 0;

    for (int t = 0; t < n_r; ++t) {
        device const char * gt = pgb + i23*args.nb83 + i21*args.nb81 + t*args.nb82;

        device const float4 * kt = (device const float4 *) (pk + i23*args.nb63 + (i21 % args.ne11)*args.nb61 + t*args.nb62);
        device const float  * vt = (device const float  *) (pv + i23*args.nb73 + i21*args.nb71 + t*args.nb72);

        const float d = exp(*((device const float *) gt));
        const float b = *((device const float *) (gt + args.n_pend*args.nb82));

        float2 m = 0.0f;
        FOR_UNROLL (short h = 0; h < NH; ++h) {
            const float4 x = kt[h*4 + sc.x/4];
            FOR_UNROLL (short j = 0; j < 8; ++j) {
                ls[h][j] *= d;
                m[j/4]   += ls[h][j]*x[j%4];
            }
        }

        // the four lanes of a row
        m += simd_shuffle_xor(m, 1);
        m += simd_shuffle_xor(m, 8);

        const float2 dl = (float2(vt[row[0]], vt[row[1]]) - m)*b;

        FOR_UNROLL (short h = 0; h < NH; ++h) {
            const float4 x = kt[h*4 + sc.x/4];
            FOR_UNROLL (short j = 0; j < 8; ++j) {
                ls[h][j] += x[j%4]*dl[j/4];
            }
        }
    }

    device float * attn = (device float *) dst + i23*args.ne22*args.ne21*S_v + i21*S_v;

    for (int ib = 0; ib < nb; ++ib) {
        const int t0 = ib*NT;

        device const gdn_block_coef & c = coef[ib];

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = tiitg; i < 2*NT*NH*4; i += sgptg*32) {
            const int  t  = t0 + (i/(NH*4))%NT;
            const bool is_q = i >= NT*NH*4;

            float4 x = 0.0f;
            if (t < nt) {
                x = *((device const float4 *) ((is_q ? qh : kh) + t*(is_q ? args.nb02 : args.nb12)) + i%(NH*4));
            }
            kq[i/(NH*4)][i%(NH*4)] = half4(x);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // M = S K', O = S Q'
        vec<float, 8> mm = 0.0f;
        vec<float, 8> oo = 0.0f;

        float big = 0.0f;
        FOR_UNROLL (short h = 0; h < NH; ++h) {
            FOR_UNROLL (short j = 0; j < 8; ++j) {
                big = max(big, fabs(ls[h][j]));
            }
        }

        const float us = gdn_block_scale(simd_max(big));
        const float ds = 1.0f/us;

        FOR_UNROLL (short h = 0; h < NH; ++h) {
            vec<half, 8> a;
            vec<half, 8> b0;
            vec<half, 8> b1;

            FOR_UNROLL (short i = 0; i < 2; ++i) {
                const half4 kv = kq[     sc.y + i*8][h*4 + sc.x/4];
                const half4 qv = kq[NT + sc.y + i*8][h*4 + sc.x/4];
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    a [i*4 + j] = half(ls[h][i*4 + j]*us);
                    b0[i*4 + j] = kv[j];
                    b1[i*4 + j] = qv[j];
                }
            }

            nax_mma<float, half, half, true>(mm, oo, a, b0, b1);
        }

        // the residuals, then the updates and the block's share of the outputs
        const float4 dec = *((device const float4 *) c.dec + sc.x/4);

        vec<float, 8> res;
        big = 0.0f;
        FOR_UNROLL (short i = 0; i < 2; ++i) {
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                const int t = t0 + sc.x + j;
                const float x = t < nt ? *((device const float *) (vh + t*args.nb22) + row[i]) : 0.0f;

                res[i*4 + j] = x - dec[j]*(mm[i*4 + j]*ds);
                big = max(big, fabs(res[i*4 + j]));
            }
        }

        const float ur = gdn_block_scale(simd_max(big));
        const float dr = 1.0f/ur;

        vec<float, 8> uu = 0.0f;
        vec<float, 8> yy = 0.0f;
        {
            vec<half, 8> a,  al;
            vec<half, 8> b0, bl0;
            vec<half, 8> b1, bl1;

            FOR_UNROLL (short i = 0; i < 2; ++i) {
                const half4 cv = *((device const half4 *) c.x [     sc.y + i*8] + sc.x/4);
                const half4 xv = *((device const half4 *) c.x [NT + sc.y + i*8] + sc.x/4);
                const half4 cl = *((device const half4 *) c.lo[     sc.y + i*8] + sc.x/4);
                const half4 xl = *((device const half4 *) c.lo[NT + sc.y + i*8] + sc.x/4);
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    const half2 x = gdn_block_split(res[i*4 + j]*ur);

                    a  [i*4 + j] = x[0];
                    al [i*4 + j] = x[1];
                    b0 [i*4 + j] = cv[j];
                    b1 [i*4 + j] = xv[j];
                    bl0[i*4 + j] = cl[j];
                    bl1[i*4 + j] = xl[j];
                }
            }

            nax_mma<float, half, half, true>(uu, yy, a,  b0,  b1);
            nax_mma<float, half, half, true>(uu, yy, al, b0,  b1);
            nax_mma<float, half, half, true>(uu, yy, a,  bl0, bl1);
        }

        const float4 unit_u = *((device const float4 *) c.unit + sc.x/4);
        const float4 unit_y = *((device const float4 *) c.unit + (NT + sc.x)/4);

        big = 0.0f;
        FOR_UNROLL (short i = 0; i < 2; ++i) {
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                const int t = t0 + sc.x + j;

                uu[i*4 + j] = uu[i*4 + j]*unit_u[j]*dr;
                big = max(big, fabs(uu[i*4 + j]));

                if (t < nt) {
                    attn[t*args.ne21*S_v + row[i]] = scale*(dec[j]*(oo[i*4 + j]*ds) + yy[i*4 + j]*unit_y[j]*dr);
                }
            }
        }

        // S = D S + U K
        const float uk = gdn_block_scale(simd_max(big));
        const float dk = 1.0f/uk;

        const float end = c.end[0];

        vec<half, 8> a;
        vec<half, 8> al;
        FOR_UNROLL (short j = 0; j < 8; ++j) {
            const half2 x = gdn_block_split(uu[j]*uk);

            a [j] = x[0];
            al[j] = x[1];
        }

        FOR_UNROLL (short h = 0; h < NH; h += 2) {
            vec<half, 8> b0;
            vec<half, 8> b1;

            FOR_UNROLL (short i = 0; i < 2; ++i) {
                const half4 k0 = kq[sc.y + i*8][h*4     + sc.x/4];
                const half4 k1 = kq[sc.y + i*8][h*4 + 4 + sc.x/4];
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    b0[i*4 + j] = k0[j];
                    b1[i*4 + j] = k1[j];
                }
            }

            vec<float, 8> c0 = 0.0f;
            vec<float, 8> c1 = 0.0f;

            nax_mma<float, half, half, false>(c0, c1, a,  b0, b1);
            nax_mma<float, half, half, false>(c0, c1, al, b0, b1);

            FOR_UNROLL (short j = 0; j < 8; ++j) {
                ls[h    ][j] = end*ls[h    ][j] + c0[j]*dk;
                ls[h + 1][j] = end*ls[h + 1][j] + c1[j]*dk;
            }
        }
    }

    // the state after the last token, into the cache when fused with its CPY, else after the attention output
    device float4 * s_out = args.nb_out > 0
        ? (device float4 *) ((device float *) dst_fuse + state_base)
        : (device float4 *) ((device float *) dst + args.ne22*args.ne21*S_v*args.ne23 + state_base);

    FOR_UNROLL (short h = 0; h < NH; ++h) {
        FOR_UNROLL (short i = 0; i < 2; ++i) {
            s_out[(row[i]*S_v + h*16 + sc.x)/4] = float4(ls[h][i*4 + 0], ls[h][i*4 + 1], ls[h][i*4 + 2], ls[h][i*4 + 3]);
        }
    }
}

#endif // GGML_METAL_HAS_OS_26_2

#endif // GGML_METAL_HAS_TENSOR
