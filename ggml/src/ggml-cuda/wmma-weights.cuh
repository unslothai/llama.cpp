// SPDX-License-Identifier: AGPL-3.0-only
// fp16 cooperative matrix helpers of the prompt kernels: the instruction, and quantized weights decoded to fp16 (32 values of a row at a time).
//
// One instruction multiplies 16 rows of A by 16 columns of B over 16 values of k; the result has 8 values v per lane, a lane is half hi of
// the wave and column c. On RDNA4 a lane holds values 8*hi .. 8*hi + 7 of row / column c and its results are rows 8*hi + v of A. Only the
// helpers below know this layout: kernels load row moe_row(c) of A in lane c and get rows 8*hi + v.
#pragma once

#include <cstdlib>

// The weights are staged as fp16 times this: scales of small weights then stay in the normal range of fp16.
#define MOE_FFN_WSCALE 64.0f

typedef _Float16 moe_h2 __attribute__((ext_vector_type(2)));
typedef _Float16 moe_h8 __attribute__((ext_vector_type(8)));
typedef float    moe_f8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ uint32_t moe_pack(const float a, const float b) {
    const moe_h2 h = { (_Float16) a, (_Float16) b };
    return __builtin_bit_cast(uint32_t, h);
}

static __device__ __forceinline__ float moe_half_bits(const uint32_t u16) {
    return (float) __builtin_bit_cast(_Float16, (uint16_t) u16);
}

static __device__ __forceinline__ float moe_clamp16(const float v) {
    return fminf(fmaxf(v, -65504.0f), 65504.0f);
}

static __device__ __forceinline__ moe_h8 moe_ld8(const _Float16 * p) {
    const uint4 v = *(const uint4 *) p;
    return __builtin_bit_cast(moe_h8, v);
}

// the value is computed here: without this the compiler moves the products of a loop behind later branches and keeps all their operands in registers
template <typename V> static __device__ __forceinline__ V moe_here(V v) {
#ifdef __AMDGCN__
    __asm__ volatile("" : "+v"(v) : : "memory");
#endif
    return v;
}

#include "wmma-gfx11.cuh"

#if defined(__GFX12__)
#define MOE_FFN_WMMA_DEVICE

typedef moe_h8 moe_hv; // what a lane holds of an operand

static __device__ __forceinline__ moe_f8 moe_wmma(const moe_hv a, const moe_hv b, const moe_f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
static __device__ __forceinline__ constexpr int moe_row(const int c) { return c; }
static __device__ __forceinline__ constexpr int moe_result_row(const int v, const int hi) { return 8*hi + v; } // lane c holds row c of A

// own: values 8*hi .. 8*hi + 7 of the lane's row / column
static __device__ __forceinline__ moe_hv moe_from_halves(const moe_h8 own, const int) { return own; }

// where the operand of a lane is in a row staged in chunks of 8 values, chunk i at (i ^ swz)*8. Computed once for many loads: the compiler
// does not see that the addresses of a loop are few.
struct moe_adr {
    int a;
};
static __device__ __forceinline__ moe_adr moe_chunk(const int base, const int chunk, const int swz, const int hi) {
    return { base + ((chunk + hi) ^ swz)*8 };
}
static __device__ __forceinline__ moe_hv moe_ldk(const _Float16 * p, const moe_adr k) { return moe_ld8(p + k.a); }
#endif // __GFX12__

// the devices with these kernels
#ifndef MOE_FFN_WMMA_CC
#define MOE_FFN_WMMA_CC(cc) GGML_CUDA_CC_IS_RDNA4(cc)
#endif

#ifdef MOE_FFN_WMMA_DEVICE
static __device__ __forceinline__ moe_hv moe_ldk(const _Float16 * row, const int chunk, const int swz, const int hi) {
    return moe_ldk(row, moe_chunk(0, chunk, swz, hi));
}
#endif

// 4 codes (bytes) -> 4 fp16 values code*s + m: the byte below 0x64 is the fp16 number 1024 + code, off takes the 1024 and the code offset away
static __device__ __forceinline__ void moe_codes(const uint32_t codes, const moe_h2 off, const moe_h2 s, const moe_h2 m, uint32_t & lo, uint32_t & hi) {
    const uint32_t p0 = __builtin_amdgcn_perm(0x64646464u, codes, 0x07010700u);
    const uint32_t p1 = __builtin_amdgcn_perm(0x64646464u, codes, 0x07030702u);
    const moe_h2 a0 = __builtin_bit_cast(moe_h2, p0) + off;
    const moe_h2 a1 = __builtin_bit_cast(moe_h2, p1) + off;
    lo = __builtin_bit_cast(uint32_t, a0*s + m);
    hi = __builtin_bit_cast(uint32_t, a1*s + m);
}

// The 32 weights of one thread and stage: load() reads global memory (one stage ahead), decode() writes 32 fp16 values.
// row: first byte of the weight row, b: index of the group of 32 values in the row.
template <ggml_type T> struct moe_unit;

template <> struct moe_unit<GGML_TYPE_Q4_K> {
    uint4 h, c0, c1;
    __device__ __forceinline__ void load(const uint8_t * row, const int b) {
        const uint4 * sb = (const uint4 *) (row + size_t(b >> 3)*144);
        h  = sb[0];
        c0 = sb[1 + 2*((b & 7) >> 1)];
        c1 = sb[2 + 2*((b & 7) >> 1)];
    }
    static __device__ __forceinline__ void scales(const uint4 h, const int j, moe_h2 & s, moe_h2 & m) {
        const uint32_t sh = 8*(j & 3);
        const uint32_t a = h.y >> sh, c = h.z >> sh, d = h.w >> sh;
        const uint32_t sc = j < 4 ? a & 63 : (d & 15)        | ((a & 0xC0) >> 2);
        const uint32_t mn = j < 4 ? c & 63 : ((d >> 4) & 15) | ((c & 0xC0) >> 2);
        const float fs =  moe_half_bits(h.x & 0xFFFF) * (float) sc * MOE_FFN_WSCALE;
        const float fm = -moe_half_bits(h.x >> 16)    * (float) mn * MOE_FFN_WSCALE;
        s = moe_h2{ (_Float16) fs, (_Float16) fs };
        m = moe_h2{ (_Float16) fm, (_Float16) fm };
    }
    __device__ __forceinline__ void decode(const int b, uint32_t (&o)[16]) const {
        moe_h2 s, m;
        scales(h, b & 7, s, m);
        const moe_h2 off = { (_Float16) -1024.0f, (_Float16) -1024.0f };
        const uint32_t w[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
        const uint32_t ns = 4*(b & 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            moe_codes((w[i] >> ns) & 0x0F0F0F0Fu, off, s, m, o[2*i], o[2*i + 1]);
        }
    }
};

template <> struct moe_unit<GGML_TYPE_Q5_K> {
    uint4 h, q0, q1, c0, c1;
    __device__ __forceinline__ void load(const uint8_t * row, const int b) {
        const uint4 * sb = (const uint4 *) (row + size_t(b >> 3)*176);
        h  = sb[0];
        q0 = sb[1];
        q1 = sb[2];
        c0 = sb[3 + 2*((b & 7) >> 1)];
        c1 = sb[4 + 2*((b & 7) >> 1)];
    }
    __device__ __forceinline__ void decode(const int b, uint32_t (&o)[16]) const {
        moe_h2 s, m;
        moe_unit<GGML_TYPE_Q4_K>::scales(h, b & 7, s, m);
        const moe_h2 off = { (_Float16) -1024.0f, (_Float16) -1024.0f };
        const uint32_t w[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
        const uint32_t q[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
        const uint32_t ns = 4*(b & 1), bs = b & 7;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            moe_codes(((w[i] >> ns) & 0x0F0F0F0Fu) | (((q[i] >> bs) & 0x01010101u) << 4), off, s, m, o[2*i], o[2*i + 1]);
        }
    }
};

template <> struct moe_unit<GGML_TYPE_Q6_K> {
    uint32_t l[8], u[8];
    uint32_t sc, d;
    __device__ __forceinline__ void load(const uint8_t * row, const int b) {
        const uint8_t * sb = row + size_t(b >> 3)*210; // 2-byte aligned
        const int n = (b & 7) >> 2, q = b & 3;
        memcpy(l, sb + 64*n + 32*(q & 1), 32);
        memcpy(u, sb + 128 + 32*n, 32);
        sc = *(const uint16_t *) (sb + 192 + 8*n + 2*q);
        d  = *(const uint16_t *) (sb + 208);
    }
    __device__ __forceinline__ void decode(const int b, uint32_t (&o)[16]) const {
        const int q = b & 3;
        const float fd = moe_half_bits(d) * MOE_FFN_WSCALE;
        const float s0 = fd * (float) (int8_t) (sc & 0xFF), s1 = fd * (float) (int8_t) (sc >> 8);
        const moe_h2 sa = { (_Float16) s0, (_Float16) s0 }, sb = { (_Float16) s1, (_Float16) s1 }, z = { (_Float16) 0.0f, (_Float16) 0.0f };
        const moe_h2 off = { (_Float16) -1056.0f, (_Float16) -1056.0f };
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t c = ((l[i] >> (4*(q >> 1))) & 0x0F0F0F0Fu) | (((u[i] >> (2*q)) & 0x03030303u) << 4);
            moe_codes(c, off, i < 4 ? sa : sb, z, o[2*i], o[2*i + 1]);
        }
    }
};

template <> struct moe_unit<GGML_TYPE_Q8_0> {
    uint32_t c[8];
    uint32_t d;
    __device__ __forceinline__ void load(const uint8_t * row, const int b) {
        const uint8_t * bl = row + size_t(b)*34; // 2-byte aligned
        d = *(const uint16_t *) bl;
        memcpy(c, bl + 2, 32);
    }
    __device__ __forceinline__ void decode(const int, uint32_t (&o)[16]) const {
        const float fs = moe_half_bits(d) * MOE_FFN_WSCALE;
        const moe_h2 s = { (_Float16) fs, (_Float16) fs }, z = { (_Float16) 0.0f, (_Float16) 0.0f };
        const moe_h2 off = { (_Float16) -1152.0f, (_Float16) -1152.0f };
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            moe_codes(c[i] ^ 0x80808080u, off, s, z, o[2*i], o[2*i + 1]);
        }
    }
};

// 4 codes of E2M1 (bytes) -> 4 fp16 values: twice the value of the code times s. The high byte of the fp16 number comes from a table, the low one is 0
static __device__ __forceinline__ void moe_fp4(const uint32_t codes, const moe_h2 s, uint32_t & lo, uint32_t & hi) {
    const uint32_t h = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, codes & 0x07070707u) | ((codes & 0x08080808u) << 4);
    lo = __builtin_bit_cast(uint32_t, __builtin_bit_cast(moe_h2, (uint32_t) __builtin_amdgcn_perm(0u, h, 0x010C000Cu))*s);
    hi = __builtin_bit_cast(uint32_t, __builtin_bit_cast(moe_h2, (uint32_t) __builtin_amdgcn_perm(0u, h, 0x030C020Cu))*s);
}

// the scales reach 224 and the codes 12: staged times MOE_FFN_WSCALE_FP4 to stay below 65504
#define MOE_FFN_WSCALE_FP4 16.0f

template <> struct moe_unit<GGML_TYPE_NVFP4> {
    uint32_t c[4];
    uint32_t d;
    __device__ __forceinline__ void load(const uint8_t * row, const int b) {
        const uint32_t * bl = (const uint32_t *) (row + size_t(b >> 1)*36);
        d = bl[0] >> (16*(b & 1));
        memcpy(c, bl + 1 + 4*(b & 1), 16);
    }
    static __device__ __forceinline__ float scale(const uint32_t x) { // half of the unsigned E4M3 number
        const float v = (x >> 3) ? __builtin_bit_cast(float, (x + (119u << 3)) << 20) : (float) x*(1.0f/1024.0f);
        return x == 0x7Fu ? 0.0f : v;
    }
    __device__ __forceinline__ void decode(const int, uint32_t (&o)[16]) const {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const float fs = scale((d >> (8*q)) & 0xFFu)*MOE_FFN_WSCALE_FP4;
            const moe_h2 s = { (_Float16) fs, (_Float16) fs };
#pragma unroll
            for (int i = 0; i < 2; ++i) { // values 0 to 7 of 16 in the low halves of the bytes, 8 to 15 in the high ones
                moe_fp4( c[2*q + i]       & 0x0F0F0F0Fu, s, o[8*q + 2*i],     o[8*q + 2*i + 1]);
                moe_fp4((c[2*q + i] >> 4) & 0x0F0F0F0Fu, s, o[8*q + 2*i + 4], o[8*q + 2*i + 5]);
            }
        }
    }
};
