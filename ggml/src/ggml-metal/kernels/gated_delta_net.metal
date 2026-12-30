// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common.h"

constant short FC_gated_delta_net_ne20 [[function_constant(FC_GATED_DELTA_NET + 0)]];
constant short FC_gated_delta_net_ne30 [[function_constant(FC_GATED_DELTA_NET + 1)]];
constant short FC_gated_delta_net_K    [[function_constant(FC_GATED_DELTA_NET + 2)]];
constant bool  FC_gated_delta_net_rep  [[function_constant(FC_GATED_DELTA_NET + 3)]];

#if 1
template<short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30
#define K   FC_gated_delta_net_K

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B (n_seqs)
    const uint i21 = tgpig.y; // H (head)
    const uint i20 = tgpig.x*NSG + ty; // row within S_v

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    // input state layout [S_v, S_v, H, n_seqs] (s0 only): per-seq stride is H*D.
    // state is stored transposed: M[i20][is] = S[is][i20], so row i20 is contiguous
    const uint state_in_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;
    device const float * s_ptr = (device const float *) (s) + state_in_base;

    float ls[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        ls[j] = s_ptr[is];
    }

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K, only slots 0..n_tokens-1 are written; older slots are caller-owned.

    // output state base offset: after attention scores
    const uint attn_size = args.ne22 * args.ne21 * S_v * args.ne23;
    // output state per-slot size: S_v * S_v * H * n_seqs
    const uint state_size_per_snap = S_v * S_v * args.ne21 * args.ne23;
    // per-(seq,head) offset within a slot
    const uint state_out_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + attn_size;
    const uint slot_stride = fused ? (uint)args.nb_out : state_size_per_snap;

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];

        device const char * pk_ptr  = pk  + i23*args.nb63 + i11*args.nb61;
        device const char * pv_ptr  = pv  + i23*args.nb73 + i21*args.nb71;
        device const char * pgb_ptr = pgb + i23*args.nb83 + i21*args.nb81;

        for (int t = 0; t < n_r; t++) {
            device const float * k_t = (device const float *) (pk_ptr  + t*args.nb62);
            device const float * g_t = (device const float *) (pgb_ptr + t*args.nb82);

            const float v_t    = ((device const float *) (pv_ptr + t*args.nb72))[i20];
            const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);

            // same update as below, without the attention output
            float s_k = 0.0f;

            if (G == 1) {
                const float g_exp = exp(g_t[0]);

                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= g_exp;

                    s_k += ls[j]*k_t[is];
                }
            } else {
                // KDA
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= exp(g_t[is]);

                    s_k += ls[j]*k_t[is];
                }
            }

            s_k = simd_sum(s_k);

            const float d = (v_t - s_k)*beta_t;

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] += k_t[is]*d;
            }
        }

        if (args.keep) {
            device float * dst_state = (device float *)state_out + state_out_base;
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                dst_state[is] = ls[j];
            }
        }
    }

    for (int t = 0; t < args.ne22; t++) {
        float s_k = 0.0f;

        if (G == 1) {
            const float g_exp = exp(g_ptr[0]);

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= g_exp;

                s_k += ls[j]*k_ptr[is];
            }
        } else {
            // KDA
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= exp(g_ptr[is]);

                s_k += ls[j]*k_ptr[is];
            }
        }

        s_k = simd_sum(s_k);

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        float y = 0.0f;

        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            ls[j] += k_ptr[is]*d;

            y += ls[j]*q_ptr[is];
        }

        y = simd_sum(y);

        if (tx == 0) {
            dst_attn[t*args.ne21*S_v] = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        if (K > 1) {
            const int target_slot = (int)args.ne22 - 1 - (int)t;
            if (target_slot >= 0 && target_slot < (int)K) {
                device float * dst_state = (device float *)state_out + (uint)target_slot * slot_stride + state_out_base;
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    dst_state[is] = ls[j];
                }
            }
        }
    }

    // replay with keep: the state output is the state after the replay
    if (K == 1 && !(FC_gated_delta_net_rep && args.keep)) {
        device float * dst_state = (device float *)state_out + state_out_base;
        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            dst_state[is] = ls[j];
        }
    }

#undef S_v
#undef G
#undef K
}

typedef decltype(kernel_gated_delta_net_impl<4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4>;

#else
// a simplified version of the above
// no performance improvement, so keep the above version for now

template<typename T, short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B
    const uint i21 = tgpig.y; // H
    const uint i20 = tgpig.x*NSG + ty;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    device const float * s_ptr = (device const float *) (s) + (i23*args.ne21 + i21)*S_v*S_v + i20;

    float lsf[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        lsf[j] = s_ptr[is*S_v];
    }

    thread T * ls = (thread T *) (lsf);

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr  = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr  = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    for (int t = 0; t < args.ne22; t++) {
        device const T * qt_ptr = (device const T *) (q_ptr);
        device const T * kt_ptr = (device const T *) (k_ptr);
        device const T * gt_ptr = (device const T *) (g_ptr);

        if (G == 1) {
            *ls *= exp(g_ptr[0]);
        } else {
            // KDA
            *ls *= exp(gt_ptr[tx]);
        }

        const float s_k = simd_sum(dot(*ls, kt_ptr[tx]));

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        *ls += kt_ptr[tx]*d;

        const float y = simd_sum(dot(*ls, qt_ptr[tx]));

        if (tx == 0) {
            *dst_attn = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        dst_attn += args.ne21*S_v;
    }

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + args.ne23*args.ne22*args.ne21*S_v;
    const uint slot_stride = fused ? (uint)args.nb_out : S_v*S_v;

    device float * dst_state  = (device float *)state_out + (i23*args.ne21 + i21)*slot_stride + i20;
    device T     * dstt_state = (device T     *) (dst_state);

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        dst_state[is*S_v] = lsf[j];
    }

#undef S_v
#undef G
}

typedef decltype(kernel_gated_delta_net_impl<float4, 4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float,  1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float2, 2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float4, 4>;
#endif

// bit-exact with the replaced kernels: same per-op code, values cross a barrier between ops, same reduction layout

// ggml_metal_log1p of unary.metal, renamed: the kernel sources may be compiled as one library
template <typename T>
inline T gdn_step_log1p(T x) {
    const T y = x / (T(2.0f) + x);
    const T y2 = y * y;
    T p = T(1.0f / 13.0f);
    p = p * y2 + T(1.0f / 11.0f);
    p = p * y2 + T(1.0f / 9.0f);
    p = p * y2 + T(1.0f / 7.0f);
    p = p * y2 + T(1.0f / 5.0f);
    p = p * y2 + T(1.0f / 3.0f);
    p = p * y2 + T(1.0f);
    const T s = T(2.0f) * y * p;
    const T l = precise::log(T(1.0f) + x);
    const auto in_series = (x >= T(-0.5f)) & (x <= T(1.0f));
    const auto tiny = fabs(x) < T(2.5e-38f);
    const T r = select(l, s, in_series);
    return select(r, x, tiny);
}

// kernel_concat + kernel_cpy + kernel_ssm_conv_f32_f32_4 (silu) + kernel_rms_norm_mul_f32_4 (scale) of the q / k heads
// one threadgroup of 128 threads per head; shmem: [128] silu output, [32] norm partial sums
kernel void kernel_gdn_conv_step_f32(
        constant ggml_metal_kargs_gdn_conv_step & args,
        device const char * src_s,  // conv state, the CONCAT src0
        device const char * src_x,  // x, the CONCAT src1
        device const char * src_w,  // conv weights [4, C]
        device       char * dst_y,  // silu(conv) [C], contiguous
        device       char * dst_s,  // new conv state [3*C], contiguous (may be the memory of src_s)
        device       char * dst_q,  // q heads [128, n_q]
        device       char * dst_k,  // k heads [128, n_q]
        threadgroup  float * shmem [[threadgroup(0)]],
        uint    tgpig[[threadgroup_position_in_grid]],
        ushort  tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    const int h = tgpig;
    const int c = h*128 + tpitg;

    device const float * s = (device const float *) (src_s + c*args.nb_s1);

    const float s0 = s[0];
    const float s1 = s[1];
    const float s2 = s[2];
    const float x  = *(device const float *) (src_x + c*args.nb_x1);

    const float4 w = *(device const float4 *) (src_w + c*args.nb_w1);

    float sumf = 0.0f;
    sumf += dot(float4(s0, s1, s2, x), w);

    const float y = sumf/(1.0f + exp(-sumf));

    ((device float *) dst_y)[c] = y;

    // kernel_cpy: every thread reads its own 3 state values above before it writes them here
    device float * so = (device float *) dst_s + 3*c;
    so[0] = s1;
    so[1] = s2;
    so[2] = x;

    if (h >= 2*args.n_q) {
        return;
    }

    threadgroup float * sh_x = shmem;       // the head row, read as float4
    threadgroup float * sh_r = shmem + 128; // shmem_f32 of kernel_rms_norm_fuse_impl

    if (sgitg == 0) {
        sh_r[tiisg] = 0.0f;
    }

    sh_x[tpitg] = y;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_q = h < args.n_q;

    threadgroup const float4 * xr = (threadgroup const float4 *) sh_x;

    float sumq = 0.0f;

    if (sgitg == 0) {
        for (int i00 = tiisg; i00 < args.ne00_t; i00 += args.nth) {
            sumq += dot(xr[i00], xr[i00]);
        }
        sumq = simd_sum(sumq);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg == 0) {
        sh_r[0] = sumq;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        sumq = sh_r[tiisg];
        sumq = simd_sum(sumq);

        const float mean  = sumq/args.ne00;
        const float scale = 1.0f/sqrt(mean + (is_q ? args.eps_q : args.eps_k));

        const float sc = is_q ? args.scale_q : args.scale_k;

        device float4 * yr = is_q ?
            (device float4 *) (dst_q + h*args.nb_q1) :
            (device float4 *) (dst_k + (h - args.n_q)*args.nb_k1);

        for (int i00 = tiisg; i00 < args.ne00_t; i00 += args.nth) {
            yr[i00] = (xr[i00]*scale) * sc;
        }
    }
}

// kernel_bin (add) + kernel_unary (softplus) + kernel_bin (mul) + kernel_unary (sigmoid) + kernel_gated_delta_net_impl<4>
// (one token) + kernel_rms_norm_mul_f32_4 + kernel_unary_f32_f32_4 (sigmoid) + kernel_bin (mul)
// one threadgroup per v head, 128/NR simdgroups of NR state rows each
// shmem: [128] gdn output, [128] rms_norm*w, [128] sigmoid(z), [32] norm partial sums, [8] head scalars
template<short NR>
kernel void kernel_gdn_delta_step_f32_impl(
        constant ggml_metal_kargs_gdn_delta_step & args,
        device const char * alpha,
        device const char * dt,
        device const char * a,
        device const char * beta,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * s,
        device const char * w,
        device const char * z,
        device       char * dst_g,     // gate [n_head]
        device       char * dst_b,     // sigmoid(beta) [n_head]
        device       char * dst_attn,  // gdn attn output [128, n_head]
        device       char * dst_s,     // new state [128, 128, n_head] (may be the memory of s)
        device       char * dst,       // gated norm output [128, n_head]
        threadgroup  float * shmem [[threadgroup(0)]],
        uint    tgpig[[threadgroup_position_in_grid]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
#define S_v FC_gated_delta_net_ne20
    constexpr short NE = 4; // state elements per thread (NSG of kernel_gated_delta_net_impl)

    const int h = tgpig;

    const bool first = sgitg == 0 && tiisg == 0;

    threadgroup float * sh_o = shmem;       // gdn output of the head
    threadgroup float * sh_n = shmem + 128; // rms_norm(o)*w
    threadgroup float * sh_g = shmem + 256; // sigmoid(z)
    threadgroup float * sh_r = shmem + 384; // shmem_f32 of kernel_rms_norm_fuse_impl
    threadgroup float * sh_v = shmem + 416; // add, softplus, gate, sigmoid(beta)

    if (sgitg == 0) {
        sh_r[tiisg] = 0.0f;
    }

    if (first) {
        sh_v[0] = *(device const float *) (alpha + h*args.nb_al0) + ((device const float *) dt)[h];

        const float x = *(device const float *) (beta + h*args.nb_be0);
        sh_v[3] = 1 / (1 + exp(-x));
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (first) {
        const float x = sh_v[0];
        sh_v[1] = select(gdn_step_log1p(precise::exp(x)), x, x > 20.0f);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (first) {
        sh_v[2] = sh_v[1] * ((device const float *) a)[h];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (first) {
        ((device float *) dst_g)[h] = sh_v[2];
        ((device float *) dst_b)[h] = sh_v[3];
    }

    // kernel_gated_delta_net_impl<4>, G == 1, K == 1, args.ne22 == 1 token
    const float scale = 1.0f / sqrt((float)S_v);

    for (short jr = 0; jr < NR; ++jr) {
        const uint i20 = sgitg*NR + jr;

        device const float * s_ptr = (device const float *) (s) + (h*S_v + i20)*S_v;

        float ls[NE];

        FOR_UNROLL (short j = 0; j < NE; j++) {
            const short is = tiisg*NE + j;
            ls[j] = s_ptr[is];
        }

        device const float * q_ptr = (device const float *) (q + (h % args.h_k)*args.nb_q1);
        device const float * k_ptr = (device const float *) (k + (h % args.h_k)*args.nb_k1);
        device const float * v_ptr = (device const float *) (v + h*args.nb_v1);

        threadgroup const float * b_ptr = sh_v + 3;
        threadgroup const float * g_ptr = sh_v + 2;

        for (short t = 0; t < args.ne22; t++) {
            float s_k = 0.0f;

            const float g_exp = exp(g_ptr[0]);

            FOR_UNROLL (short j = 0; j < NE; j++) {
                const short is = tiisg*NE + j;
                ls[j] *= g_exp;

                s_k += ls[j]*k_ptr[is];
            }

            s_k = simd_sum(s_k);

            const float d = (v_ptr[i20] - s_k)*b_ptr[0];

            float y = 0.0f;

            FOR_UNROLL (short j = 0; j < NE; j++) {
                const short is = tiisg*NE + j;
                ls[j] += k_ptr[is]*d;

                y += ls[j]*q_ptr[is];
            }

            y = simd_sum(y);

            if (tiisg == 0) {
                ((device float *) dst_attn)[h*S_v + i20] = y*scale;
                sh_o[i20] = y*scale;
            }
        }

        // every thread reads its own state elements above before it writes them here
        device float * dst_state = (device float *) (dst_s) + (h*S_v + i20)*S_v;

        FOR_UNROLL (short j = 0; j < NE; j++) {
            const short is = tiisg*NE + j;
            dst_state[is] = ls[j];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const float4 * x = (threadgroup const float4 *) sh_o;

    float sumf = 0.0f;

    if (sgitg == 0) {
        for (int i00 = tiisg; i00 < args.ne00_t; i00 += args.nth) {
            sumf += dot(x[i00], x[i00]);
        }
        sumf = simd_sum(sumf);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (first) {
        sh_r[0] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        sumf = sh_r[tiisg];
        sumf = simd_sum(sumf);

        const float mean   = sumf/args.ne00;
        const float scale_ = 1.0f/sqrt(mean + args.eps); // "scale" of kernel_rms_norm_fuse_impl

        device const float4 * f0 = (device const float4 *) w;

        threadgroup float4 * yn = (threadgroup float4 *) sh_n;

        for (int i00 = tiisg; i00 < args.ne00_t; i00 += args.nth) {
            yn[i00] = (x[i00]*scale_)*f0[i00];
        }

        device const float4 * zr = (device const float4 *) (z + h*args.nb_z1);

        threadgroup float4 * yg = (threadgroup float4 *) sh_g;

        for (int i00 = tiisg; i00 < args.ne00_t; i00 += args.nth) {
            const float4 xz = zr[i00];
            yg[i00] = args.silu != 0 ? xz / (1 + exp(-xz)) : 1 / (1 + exp(-xz));
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        threadgroup const float4 * yn = (threadgroup const float4 *) sh_n;
        threadgroup const float4 * yg = (threadgroup const float4 *) sh_g;

        device float4 * yr = (device float4 *) (dst + h*args.nb_o1);

        for (int i00 = tiisg; i00 < args.ne00_t; i00 += args.nth) {
            yr[i00] = yn[i00] * yg[i00];
        }
    }
#undef S_v
}

typedef decltype(kernel_gdn_delta_step_f32_impl<4>) kernel_gdn_delta_step_t;

template [[host_name("kernel_gdn_delta_step_f32_4")]]  kernel kernel_gdn_delta_step_t kernel_gdn_delta_step_f32_impl<4>;
template [[host_name("kernel_gdn_delta_step_f32_8")]]  kernel kernel_gdn_delta_step_t kernel_gdn_delta_step_f32_impl<8>;
template [[host_name("kernel_gdn_delta_step_f32_16")]] kernel kernel_gdn_delta_step_t kernel_gdn_delta_step_f32_impl<16>;
template [[host_name("kernel_gdn_delta_step_f32_32")]] kernel kernel_gdn_delta_step_t kernel_gdn_delta_step_f32_impl<32>;

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
// rs_replay conv step (1..8 tokens, n_seqs == 1):
// GET_ROWS(hist, win_cols) + CONCAT + CPY(tail, hist_dst) + CONT(TRANSPOSE) + SSM_CONV + SILU + 2 x (RMS_NORM + SCALE)
kernel void kernel_gdn_conv_replay_step_f32(
        constant ggml_metal_kargs_gdn_conv_replay & args,
        device const char * src_hist,
        device const char * src_cols,
        device const char * src_x,
        device const char * src_w,
        device       char * dst_y,
        device       char * dst_hist,
        device       char * dst_q,
        device       char * dst_k,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint    tgpig[[threadgroup_position_in_grid]],
        ushort  tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    const int h = (int) tgpig;
    const int c = h*128 + (int) tpitg;

    device const int32_t * wc = (device const int32_t *) src_cols;
    const uint32_t i0 = (uint32_t) wc[0];
    const uint32_t i1 = (uint32_t) wc[1];
    const uint32_t i2 = (uint32_t) wc[2];

    float s0 = *(device const float *) (src_hist + (uint64_t) c*sizeof(float) + (uint64_t) i0*args.nb_h1);
    float s1 = *(device const float *) (src_hist + (uint64_t) c*sizeof(float) + (uint64_t) i1*args.nb_h1);
    float s2 = *(device const float *) (src_hist + (uint64_t) c*sizeof(float) + (uint64_t) i2*args.nb_h1);

    const float4 w = *(device const float4 *) (src_w + (uint64_t) c*args.nb_w1);

    // Every thread reads its own channel's 3 history columns above before writing dst_hist (safe in-place).
    if (args.keep != 0) {
        *(device float *) (dst_hist + (uint64_t) c*sizeof(float) + 0*args.nb_hd1) = s0;
        *(device float *) (dst_hist + (uint64_t) c*sizeof(float) + 1*args.nb_hd1) = s1;
        *(device float *) (dst_hist + (uint64_t) c*sizeof(float) + 2*args.nb_hd1) = s2;
    }

    threadgroup float * sh_x = shmem;
    threadgroup float * sh_r = shmem + 128;

    const bool is_qk = h < 2*args.n_q;
    const bool is_q  = h < args.n_q;

    for (int t = 0; t < args.n_t; ++t) {
        const float xt = *(device const float *) (src_x + (uint64_t) c*sizeof(float) + (uint64_t) t*args.nb_x1);

        float sumf = 0.0f;
        sumf += dot(float4(s0, s1, s2, xt), w);

        const float y = sumf / (1.0f + exp(-sumf));

        ((device float *) dst_y)[(uint64_t) t*(uint64_t) args.n_c + (uint64_t) c] = y;

        if (args.keep != 0) {
            *(device float *) (dst_hist + (uint64_t) c*sizeof(float) + (uint64_t) (3 + t)*args.nb_hd1) = xt;
        }

        s0 = s1;
        s1 = s2;
        s2 = xt;

        if (is_qk) {
            if (t > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (sgitg == 0) {
                sh_r[tiisg] = 0.0f;
            }
            sh_x[tpitg] = y;

            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const float4 * xr = (threadgroup const float4 *) sh_x;

            float sumq = 0.0f;
            if (sgitg == 0) {
                for (int i00 = tiisg; i00 < args.ne00_t; i00 += args.nth) {
                    sumq += dot(xr[i00], xr[i00]);
                }
                sumq = simd_sum(sumq);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgitg == 0 && tiisg == 0) {
                sh_r[0] = sumq;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgitg == 0) {
                sumq = sh_r[tiisg];
                sumq = simd_sum(sumq);

                const float mean  = sumq / args.ne00;
                const float scale = 1.0f / sqrt(mean + (is_q ? args.eps_q : args.eps_k));
                const float sc    = is_q ? args.scale_q : args.scale_k;

                device float4 * yr = is_q ?
                    (device float4 *) (dst_q + (uint64_t) h*args.nb_q1 + (uint64_t) t*args.nb_q2) :
                    (device float4 *) (dst_k + (uint64_t) (h - args.n_q)*args.nb_k1 + (uint64_t) t*args.nb_k2);

                for (int i00 = tiisg; i00 < args.ne00_t; i00 += args.nth) {
                    yr[i00] = (xr[i00]*scale) * sc;
                }
            }
        }
    }

    if (args.keep == 0) {
        *(device float *) (dst_hist + (uint64_t) c*sizeof(float) + 0*args.nb_hd1) = s0;
        *(device float *) (dst_hist + (uint64_t) c*sizeof(float) + 1*args.nb_hd1) = s1;
        *(device float *) (dst_hist + (uint64_t) c*sizeof(float) + 2*args.nb_hd1) = s2;
    }
}

// rs_replay delta step (1..8 tokens, n_seqs == 1):
// gates + GATED_DELTA_NET (with pending replay) + CPY(state) + CPY(pv, pg, pb) + RMS_NORM * w * (sigmoid|silu)(z)
// CPY(pk) runs in kernel_gdn_spk_store_f32 after a buffer barrier because multiple v heads share h % h_k.
template<short NR>
kernel void kernel_gdn_delta_replay_step_f32_impl(
        constant ggml_metal_kargs_gdn_delta_replay & args,
        device const char * alpha,
        device const char * dt,
        device const char * a,
        device const char * beta,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * s,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        device const char * w,
        device const char * z,
        device       char * dst_s,
        device       char * dst_pv,
        device       char * dst_pg,
        device       char * dst_pb,
        device       char * dst,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint    tgpig[[threadgroup_position_in_grid]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
#define S_v FC_gated_delta_net_ne20
    constexpr short NE = 4;

    const int h   = (int) tgpig;
    const int h_k = h % args.h_k;

    threadgroup float * sh_o    = shmem;             // [8 * 128]
    threadgroup float * sh_gate = shmem + 8*128;     // [8]
    threadgroup float * sh_beta = shmem + 8*128 + 8; // [8]

    if (sgitg == 0 && (int) tiisg < args.ne22) {
        const int t = (int) tiisg;
        const float x_al = *(device const float *) (alpha + (uint64_t) h*args.nb_al0 + (uint64_t) t*args.nb_al1)
                         + ((device const float *) dt)[h];
        const float sp   = select(gdn_step_log1p(precise::exp(x_al)), x_al, x_al > 20.0f);
        sh_gate[t]       = sp * ((device const float *) a)[h];

        const float x_be = *(device const float *) (beta + (uint64_t) h*args.nb_be0 + (uint64_t) t*args.nb_be1);
        sh_beta[t]       = 1.0f / (1.0f + exp(-x_be));
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int   n_r   = ((device const int32_t *) n_rep)[0];
    const float scale = 1.0f / sqrt((float) S_v);

    device const char * pk_h  = pk  + (uint64_t) h_k*args.nb_pk1;
    device const char * pv_h  = pv  + (uint64_t) h*args.nb_pv1;
    device const char * pgb_h = pgb + (uint64_t) h*args.nb_pgb1;

    for (short jr = 0; jr < NR; ++jr) {
        const uint i20 = (uint) sgitg*NR + (uint) jr;

        device const float * s_ptr = (device const float *) (s) + ((uint) h*S_v + i20)*S_v;

        float ls[NE];
        FOR_UNROLL (short j = 0; j < NE; j++) {
            const short is = tiisg*NE + j;
            ls[j] = s_ptr[is];
        }

        for (int r = 0; r < n_r; ++r) {
            device const float * k_r = (device const float *) (pk_h + (uint64_t) r*args.nb_pk2);
            const float g_exp        = exp(*(device const float *) (pgb_h + (uint64_t) r*args.nb_pgb2));
            const float v_r          = ((device const float *) (pv_h + (uint64_t) r*args.nb_pv2))[i20];
            const float beta_r       = *(device const float *) (pgb_h + (uint64_t) (args.n_pend + r)*args.nb_pgb2);

            float s_k = 0.0f;
            FOR_UNROLL (short j = 0; j < NE; j++) {
                const short is = tiisg*NE + j;
                ls[j] *= g_exp;
                s_k += ls[j]*k_r[is];
            }
            s_k = simd_sum(s_k);

            const float d = (v_r - s_k)*beta_r;
            FOR_UNROLL (short j = 0; j < NE; j++) {
                const short is = tiisg*NE + j;
                ls[j] += k_r[is]*d;
            }
        }

        if (args.keep != 0) {
            device float * dst_state = (device float *) (dst_s) + ((uint) h*S_v + i20)*S_v;
            FOR_UNROLL (short j = 0; j < NE; j++) {
                const short is = tiisg*NE + j;
                dst_state[is] = ls[j];
            }
        }

        for (int t = 0; t < args.ne22; ++t) {
            device const float * q_t = (device const float *) (q + (uint64_t) h_k*args.nb_q1 + (uint64_t) t*args.nb_q2);
            device const float * k_t = (device const float *) (k + (uint64_t) h_k*args.nb_k1 + (uint64_t) t*args.nb_k2);
            device const float * v_t = (device const float *) (v + (uint64_t) h*args.nb_v1   + (uint64_t) t*args.nb_v2);

            const float g_exp = exp(sh_gate[t]);

            float s_k = 0.0f;
            FOR_UNROLL (short j = 0; j < NE; j++) {
                const short is = tiisg*NE + j;
                ls[j] *= g_exp;
                s_k += ls[j]*k_t[is];
            }
            s_k = simd_sum(s_k);

            const float d = (v_t[i20] - s_k)*sh_beta[t];

            float y = 0.0f;
            FOR_UNROLL (short j = 0; j < NE; j++) {
                const short is = tiisg*NE + j;
                ls[j] += k_t[is]*d;
                y += ls[j]*q_t[is];
            }
            y = simd_sum(y);

            if (tiisg == 0) {
                sh_o[(uint) t*S_v + i20] = y*scale;
            }
        }

        if (args.keep == 0) {
            device float * dst_state = (device float *) (dst_s) + ((uint) h*S_v + i20)*S_v;
            FOR_UNROLL (short j = 0; j < NE; j++) {
                const short is = tiisg*NE + j;
                dst_state[is] = ls[j];
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // All simdgroups of head h have finished reading pv_h and pgb_h; safe to write dst_pv, dst_pg, dst_pb in-place.
    if (sgitg == 0 && (int) tiisg < args.n_st) {
        const int t = (int) tiisg;
        *(device float *) (dst_pg + (uint64_t) h*args.nb_dpg1 + (uint64_t) t*args.nb_dpg2) = sh_gate[t];
        *(device float *) (dst_pb + (uint64_t) h*args.nb_dpb1 + (uint64_t) t*args.nb_dpb2) = sh_beta[t];
    }

    for (int t = (int) sgitg; t < args.n_st; t += args.nsg) {
        device const float * vs = (device const float *) (v      + (uint64_t) h*args.nb_v1   + (uint64_t) t*args.nb_v2);
        device       float * vd = (device       float *) (dst_pv + (uint64_t) h*args.nb_dpv1 + (uint64_t) t*args.nb_dpv2);
        for (int i = (int) tiisg; i < S_v; i += 32) {
            vd[i] = vs[i];
        }
    }

    device const float4 * f0 = (device const float4 *) w;
    for (int t = (int) sgitg; t < args.ne22; t += args.nsg) {
        threadgroup const float4 * xt = (threadgroup const float4 *) (sh_o + t*S_v);

        float sumf = 0.0f;
        for (int i00 = (int) tiisg; i00 < args.ne00_t; i00 += 32) {
            sumf += dot(xt[i00], xt[i00]);
        }
        sumf = simd_sum(sumf);

        const float mean   = sumf / args.ne00;
        const float scale_ = 1.0f / sqrt(mean + args.eps);

        device const float4 * zr = (device const float4 *) (z   + (uint64_t) h*args.nb_z1 + (uint64_t) t*args.nb_z2);
        device       float4 * yr = (device       float4 *) (dst + (uint64_t) h*args.nb_o1 + (uint64_t) t*args.nb_o2);

        for (int i00 = (int) tiisg; i00 < args.ne00_t; i00 += 32) {
            const float4 n  = (xt[i00]*scale_)*f0[i00];
            const float4 xz = zr[i00];
            const float4 g  = args.silu != 0 ? xz / (1.0f + exp(-xz)) : 1.0f / (1.0f + exp(-xz));
            yr[i00] = n * g;
        }
    }
#undef S_v
}

typedef decltype(kernel_gdn_delta_replay_step_f32_impl<4>) kernel_gdn_delta_replay_step_t;

template [[host_name("kernel_gdn_delta_replay_step_f32_4")]]  kernel kernel_gdn_delta_replay_step_t kernel_gdn_delta_replay_step_f32_impl<4>;
template [[host_name("kernel_gdn_delta_replay_step_f32_8")]]  kernel kernel_gdn_delta_replay_step_t kernel_gdn_delta_replay_step_f32_impl<8>;
template [[host_name("kernel_gdn_delta_replay_step_f32_16")]] kernel kernel_gdn_delta_replay_step_t kernel_gdn_delta_replay_step_f32_impl<16>;
template [[host_name("kernel_gdn_delta_replay_step_f32_32")]] kernel kernel_gdn_delta_replay_step_t kernel_gdn_delta_replay_step_f32_impl<32>;

kernel void kernel_gdn_spk_store_f32(
        constant ggml_metal_kargs_gdn_spk_store & args,
        device const char * src_k,
        device       char * dst_pk,
        uint2   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    const uint h_k = tgpig.x;
    const uint t   = tgpig.y;
    if ((int) h_k >= args.h_k || (int) t >= args.n_st) {
        return;
    }

    device const float * ks = (device const float *) (src_k  + (uint64_t) h_k*args.nb_k1   + (uint64_t) t*args.nb_k2);
    device       float * kd = (device       float *) (dst_pk + (uint64_t) h_k*args.nb_dpk1 + (uint64_t) t*args.nb_dpk2);
    for (int i = (int) tiisg; i < 128; i += 32) {
        kd[i] = ks[i];
    }
}
// SPDX-SnippetEnd
