// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// Readers of the 256-wide rows of a hyper-connection up weight for products with F32 activations (hc-mix.cu, hc-mix2.cu).
// HC_MIX2_HIP is set by hc-mix2.cu.

#include "common.cuh"
#include "vecdotq.cuh"

// exact int8 -> f32 without I2F: byte b+128 in the mantissa of 2^23, minus 2^23+128
static __device__ __forceinline__ float hc_mix2_dot4(const int q, const float4 v) {
#if defined(HC_MIX2_HIP)
    // byte b+128 to f32 (v_cvt_f32_ubyteN), minus 128: exact
    const unsigned int u = (unsigned int) q ^ 0x80808080u;
    const float w0 = (float) ( u        & 0xFF) - 128.0f;
    const float w1 = (float) ((u >>  8) & 0xFF) - 128.0f;
    const float w2 = (float) ((u >> 16) & 0xFF) - 128.0f;
    const float w3 = (float) ( u >> 24        ) - 128.0f;
#else
    const int   u  = q ^ 0x80808080;
    const float w0 = __int_as_float(__byte_perm(u, 0x4B000000, 0x7650)) - 8388736.0f;
    const float w1 = __int_as_float(__byte_perm(u, 0x4B000000, 0x7651)) - 8388736.0f;
    const float w2 = __int_as_float(__byte_perm(u, 0x4B000000, 0x7652)) - 8388736.0f;
    const float w3 = __int_as_float(__byte_perm(u, 0x4B000000, 0x7653)) - 8388736.0f;
#endif // defined(HC_MIX2_HIP)
    return w0*v.x + w1*v.y + w2*v.z + w3*v.w;
}

// one step of hc_mix2_reduce_scatter with a compile-time offset: clang and the code generator of nvcc for RTX 30 and 40 do not fully unroll the nested
// loop of a generic version and then index v at run time, through compare and select chains or the stack
template <int off>
static __device__ __forceinline__ void hc_mix2_reduce_scatter_step(float (&v)[WARP_SIZE], const int lane) {
    const bool upper = lane & off;
#pragma unroll
    for (int i = 0; i < off; ++i) {
        const float send = upper ? v[i] : v[i + off];
        const float keep = upper ? v[i + off] : v[i];
#if defined(HC_MIX2_HIP)
        v[i] = keep + __shfl_xor(send, off, WARP_SIZE);
#else
        v[i] = keep + __shfl_xor_sync(0xffffffff, send, off, WARP_SIZE);
#endif // defined(HC_MIX2_HIP)
    }
}

// sums v over the lanes of the warp, lane l returns the sum of v[l]
static __device__ __forceinline__ float hc_mix2_reduce_scatter(float (&v)[WARP_SIZE]) {
    const int lane = threadIdx.x % WARP_SIZE;
    static_assert(WARP_SIZE == 32, "32 lanes");
    hc_mix2_reduce_scatter_step<16>(v, lane);
    hc_mix2_reduce_scatter_step< 8>(v, lane);
    hc_mix2_reduce_scatter_step< 4>(v, lane);
    hc_mix2_reduce_scatter_step< 2>(v, lane);
    hc_mix2_reduce_scatter_step< 1>(v, lane);
    return v[0];
}

// the 4 weights p .. p+3 of a 256-wide up row (p a multiple of 4, one 16 or 32 wide sub-block):
// weight j = d*(byte j of the return value) + m, the formulas of dequantize.cuh / convert.cu (Q8_0 is read inline in the kernel)
template <ggml_type type>
static __device__ __forceinline__ int hc_mix2_up_load(const char * row, const int p, float & d, float & m);

// 16 scales of 16, q = (ql nibble | 2 bits of qh << 4) - 32
template <>
__device__ __forceinline__ int hc_mix2_up_load<GGML_TYPE_Q6_K>(const char * row, const int p, float & d, float & m) {
    const block_q6_K * b = (const block_q6_K *) row;
    const int ip = p/128;
    const int j  = (p % 128)/32;
    const int il = p % 32;
    const int ql = get_int_b2(b->ql, (64*ip + 32*(j & 1) + il)/4);
    const int qh = get_int_b2(b->qh, (32*ip + il)/4);
    d = __half2float(b->d) * b->scales[p/16];
    m = 0.0f;
    return __vsubss4(((ql >> (4*(j >> 1))) & 0x0F0F0F0F) | (((qh >> (2*j)) & 0x03030303) << 4), 0x20202020);
}

static __device__ __forceinline__ void hc_mix2_scale_min_k4(const int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}

// 8 scales and mins of 32, q = qs nibble (0..15), weight = dall*sc*q - dmin*mn
template <>
__device__ __forceinline__ int hc_mix2_up_load<GGML_TYPE_Q4_K>(const char * row, const int p, float & d, float & m) {
    const block_q4_K * b = (const block_q4_K *) row;
    const int sb = p/32;
    const int qs = get_int_b4(b->qs, (32*(p/64) + p % 32)/4);
    uint8_t sc, mn;
    hc_mix2_scale_min_k4(sb, b->scales, sc, mn);
    const float2 dm = __half22float2(b->dm);
    d =  dm.x*sc;
    m = -dm.y*mn;
    return (qs >> (4*(sb & 1))) & 0x0F0F0F0F;
}

// as Q4_K with bit sb of qh as the fifth bit, q in 0..31
template <>
__device__ __forceinline__ int hc_mix2_up_load<GGML_TYPE_Q5_K>(const char * row, const int p, float & d, float & m) {
    const block_q5_K * b = (const block_q5_K *) row;
    const int sb = p/32;
    const int qs = get_int_b4(b->qs, (32*(p/64) + p % 32)/4);
    const int qh = get_int_b4(b->qh, (p % 32)/4);
    uint8_t sc, mn;
    hc_mix2_scale_min_k4(sb, b->scales, sc, mn);
    const float2 dm = __half22float2(b->dm);
    d =  dm.x*sc;
    m = -dm.y*mn;
    return ((qs >> (4*(sb & 1))) & 0x0F0F0F0F) | (((qh >> sb) & 0x01010101) << 4);
}

// 8 scales of 32, q = kvalues_iq4nl[nibble], weight = d*(ls - 32)*q
template <>
__device__ __forceinline__ int hc_mix2_up_load<GGML_TYPE_IQ4_XS>(const char * row, const int p, float & d, float & m) {
    const block_iq4_xs * b = (const block_iq4_xs *) row;
    const int ib = p/32;
    const int r  = p % 32;
    const int2 v = get_int_from_table_16(get_int_b2(b->qs, (16*ib + r % 16)/4), kvalues_iq4nl);
    const int ls = ((b->scales_l[ib/2] >> (4*(ib % 2))) & 0x0F) | (((b->scales_h >> (2*ib)) & 0x03) << 4);
    d = __half2float(b->d) * (ls - 32);
    m = 0.0f;
    return r < 16 ? v.x : v.y;
}

// the dot product of 4 F16 or BF16 weights, as read from memory, with 4 activations
template <ggml_type type>
static __device__ __forceinline__ float hc_mix2_dot4_float(const uint2 w, const float4 v) {
    float4 f;
    if constexpr (type == GGML_TYPE_F16) {
        const float2 lo = __half22float2(*(const half2 *) &w.x);
        const float2 hi = __half22float2(*(const half2 *) &w.y);
        f = make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        f = make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xFFFF0000u), __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xFFFF0000u));
    }
    return f.x*v.x + f.y*v.y + f.z*v.z + f.w*v.w;
}

