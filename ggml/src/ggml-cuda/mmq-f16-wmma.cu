// SPDX-License-Identifier: AGPL-3.0-only
// Prompt GEMMs in fp16 WMMA for AMD RDNA3 / RDNA3.5 (gfx11, wave32), GGML_HIP_MMQ_F16_WMMA=1 (2: only the dense products,
// 3: only the routed products of MoE models).
//
// On these GPUs fp16 and int8 WMMA have the same peak rate, so the int8 path (mmq.cuh) pays for quantizing src1 and for
// converting and scaling its int32 sums every 256 values without getting anything back. Here the weights are dequantized to
// fp16 in registers and the products are summed in f32 over the whole row.
//
// Ported from PolyStrata (https://github.com/simplexai-labs/PolyStrata), engine/src/poly/mmq_hip_f16_wmma.cu at commit
// 6f7b0fde (hip_f16_wmma_dense_q8_kernel, hip_f16_wmma_moe_down_kernel, f32_to_f16_vec4_kernel and their helpers):
//
//   MIT License
//   Copyright (c) 2026 Niko1221 and the Strata contributors
//   Copyright (c) 2026 VecSzn and the PolyStrata contributors
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all
//   copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//   SOFTWARE.
//
// Changed here: Q8_0 only for the dense products, the routed products take ggml tile specs and row ids (one kernel for gate, up
// and down), ggml tensors and device checks, stubs for the other targets of a build.

#include "mmq-f16-wmma.cuh"

#ifdef GGML_USE_HIP

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define F16_WMMA_DEVICE
#endif

constexpr float  kHalfMax        = 65504.0f;
constexpr size_t kQ8_0BlockBytes = 34;
constexpr size_t kQ4KBlockBytes  = 144;
constexpr size_t kQ5KBlockBytes  = 176;
constexpr size_t kQ6KBlockBytes  = 210;
static_assert(sizeof(block_q8_0) == kQ8_0BlockBytes && sizeof(block_q4_K) == kQ4KBlockBytes &&
        sizeof(block_q5_K) == kQ5KBlockBytes && sizeof(block_q6_K) == kQ6KBlockBytes, "unexpected block size");

static __global__ __launch_bounds__(256) void f32_to_f16_rows_kernel(const float* __restrict__ src, __half* __restrict__ dst,
        int rows, int K, int64_t ld) {
    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows) return;
    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(src + static_cast<int64_t>(r) * ld);
    uint2* __restrict__ out4 = reinterpret_cast<uint2*>(dst + static_cast<size_t>(r) * static_cast<size_t>(K));
    const int k4 = K >> 2;
    for (int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
         i < k4; i += static_cast<int>(gridDim.x) * 256) {
        const float4 v = in4[i];
        const __half2 h0 = __floats2half2_rn(fminf(fmaxf(v.x, -kHalfMax), kHalfMax),
                                             fminf(fmaxf(v.y, -kHalfMax), kHalfMax));
        const __half2 h1 = __floats2half2_rn(fminf(fmaxf(v.z, -kHalfMax), kHalfMax),
                                             fminf(fmaxf(v.w, -kHalfMax), kHalfMax));
        out4[i] = make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
    }
}

#ifdef F16_WMMA_DEVICE
using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f  = __attribute__((__vector_size__(8 * sizeof(float)))) float;
using v8u  = __attribute__((__vector_size__(8 * sizeof(uint32_t)))) uint32_t;

using GPtr      = const __attribute__((address_space(1))) uint8_t *;
using GPtr16    = const __attribute__((address_space(1))) uint16_t *;
typedef uint4 u128a2 __attribute__((aligned(2)));
using GPtr128   = const __attribute__((address_space(1))) uint4 *;
using GPtr128a2 = const __attribute__((address_space(1))) u128a2 *;

static __device__ __forceinline__ uint4 ld_g128a2(GPtr p) { return *reinterpret_cast<GPtr128a2>(p); }

static __device__ __forceinline__ v8f wmma_f16(v16h a, v16h b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

static __device__ __forceinline__ __attribute__((convergent)) void sync_lds() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}

// codes 0 .. 255 -> fp16: the byte under 0x64 is 1024 + code, exact; magic takes the 1024 and the offset of the codes away
static __device__ __forceinline__ void codes_to_halves(uint32_t codes, __half2 magic, __half2 scale2, __half2 bias2,
        __half2 & lo, __half2 & hi) {
    const uint32_t p0 = __builtin_amdgcn_perm(codes, 0x64646464u, 0x01050004u);
    const uint32_t p1 = __builtin_amdgcn_perm(codes, 0x64646464u, 0x03070206u);
    lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
    hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}

static __device__ __forceinline__ uint32_t swap_halves(uint32_t v) {
    uint32_t old;
    asm("" : "=v"(old));
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlanex16(static_cast<int>(old), static_cast<int>(v), 0x76543210, 0xfedcba98, false, false));
}

static __device__ __forceinline__ uint32_t gather_bit(uint32_t w, int s) {
    return (((w >> s) & 0x01010101u) * 0x01020408u) >> 24u;
}

static __device__ __forceinline__ uint32_t spread_high_bits(uint32_t bits) {
    return (__umul24(bits, 0x00204081u) & 0x01010101u) << 4u;
}

static __device__ __forceinline__ void q6k_codes_half(const uint8_t* sb, int b, int part, uint32_t (&codes)[4]) {
    const int n = b >> 2;
    const int q = b & 3;
    uint32_t ql[4], qh[4];
    __builtin_memcpy(ql, sb + 64 * n + 32 * (q & 1) + 16 * part, 16);
    __builtin_memcpy(qh, sb + 128 + 32 * n + 16 * part, 16);
    const uint32_t lo_shift = 4u * static_cast<uint32_t>(q >> 1);
    const uint32_t hi_shift = 2u * static_cast<uint32_t>(q);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        codes[i] = ((ql[i] >> lo_shift) & 0x0F0F0F0Fu) |
                   (((qh[i] >> hi_shift) & 0x03030303u) << 4u);
    }
}

static __device__ __forceinline__ float q6k_scale_at(const uint8_t* sb, int g) {
    const auto sc = static_cast<int8_t>(sb[192 + g]);
    uint16_t d;
    __builtin_memcpy(&d, sb + 208, 2);
    return __half2float(__ushort_as_half(d)) * static_cast<float>(sc);
}

static __device__ __forceinline__ int swz4(int row, int c) { return c ^ ((row >> 1) & 3); }

// Weight-byte-aware grouped rasterization to keep weights & activations hot in the 32 MiB MALL.
struct RasterTile {
    unsigned tok_tile;
    unsigned row_tile;
};

static __device__ __forceinline__ unsigned raster_group_tokens(int batch, int m, int k, unsigned block_bytes) {
    const size_t wbytes = static_cast<size_t>(m) * static_cast<size_t>(k / 32) * static_cast<size_t>(block_bytes);
    if (wbytes <= (size_t(8) << 20)) return 256u;
    if (block_bytes == 64u && wbytes > (size_t(24) << 20)) return 4096u;
    return batch >= 4096 ? 1024u : 4096u;
}

template <int BN, int kRowGroup>
static __device__ __forceinline__ RasterTile grouped_raster_tile(unsigned group_tokens) {
    const unsigned group_tiles = max(1u, group_tokens / static_cast<unsigned>(BN));
    const unsigned per_group = group_tiles * gridDim.y;
    const unsigned linear = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned group = linear / per_group;
    const unsigned first = group * group_tiles;
    const unsigned width = min(group_tiles, gridDim.x - first);
    const unsigned rem = linear - group * per_group;
    if constexpr (kRowGroup <= 1) {
        return {first + (rem % width), rem / width};
    } else {
        const unsigned rg = static_cast<unsigned>(kRowGroup);
        const unsigned strip_blocks = rg * width;
        const unsigned strip = rem / strip_blocks;
        const unsigned r0 = strip * rg;
        const unsigned r_cnt = min(rg, gridDim.y - r0);
        const unsigned in_strip = rem - strip * strip_blocks;
        return {first + (in_strip / r_cnt), r0 + (in_strip % r_cnt)};
    }
}

#endif // F16_WMMA_DEVICE

// BM rows x BN tokens per block, BK blocks of 32 values per stage, WM x WN waves over the block
template <int BM, int BN, int BK, int WM, int WN, int kRowGroup, int kMinBlocks>
static __global__ __launch_bounds__(256, kMinBlocks)
void mul_mat_q8_0_f16_wmma_kernel(const uint8_t* __restrict__ w_bytes,
                                  const __half* __restrict__ x_f16,
                                  float* __restrict__ y,
                                  int m_i, int k_i, int batch, int ldy, int x_stride_h) {
#ifdef F16_WMMA_DEVICE
    static_assert(WM * WN == 8, "256 threads = 8 waves");
    static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
    constexpr int kRowTiles = BM / 16;
    constexpr int kTokTiles = BN / 16;
    constexpr int kWaveRowTiles = kRowTiles / WM;
    constexpr int kWaveTokTiles = kTokTiles / WN;
    static_assert(kWaveRowTiles % 2 == 0, "epilogue pairs row tiles");

    constexpr int kAUnits = BM * BK;
    constexpr int kBUnits = BN * BK;
    constexpr int kAPer = (kAUnits + 255) / 256;
    constexpr int kBPer = (kBUnits + 255) / 256;

    constexpr int kOutStride = 36;  // 32 floats + 4 pad -> float4 aligned, bank-conflict free
    constexpr size_t kStageBytes = static_cast<size_t>(BK * (BM + BN) * 4) * sizeof(uint4);
    constexpr size_t kEpiBytes = static_cast<size_t>(8 * 16 * kOutStride) * sizeof(float);  // 18,432 B
    constexpr size_t kLdsBytes = kStageBytes > kEpiBytes ? kStageBytes : kEpiBytes;
    __shared__ __attribute__((aligned(16))) uint8_t lds[kLdsBytes];
    auto* s_a = reinterpret_cast<uint4(*)[BM][4]>(lds);
    auto* s_b = reinterpret_cast<uint4(*)[BN][4]>(lds + static_cast<size_t>(BK * BM * 4) * sizeof(uint4));

    const unsigned gtok = raster_group_tokens(batch, m_i, k_i, 34u);
    const RasterTile rt = grouped_raster_tile<BN, kRowGroup>(gtok);
    const int r_block = static_cast<int>(rt.row_tile) * BM;
    const int t_block = static_cast<int>(rt.tok_tile) * BN;
    if (t_block >= batch || r_block >= m_i) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id = lane_id >> 4;
    const int wave_row = wave_id / WN;
    const int wave_tok = wave_id % WN;

    const int num_kb = k_i >> 5;
    const size_t row_bytes = static_cast<size_t>(num_kb) * kQ8_0BlockBytes;

    GPtr a_ptr[kAPer];
    bool a_live[kAPer];
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
        const int idx = p * 256 + tid;
        const int r = r_block + idx / BK;
        a_live[p] = (idx < kAUnits) && (r < m_i);
        a_ptr[p] = (GPtr)(w_bytes + static_cast<size_t>(a_live[p] ? r : m_i - 1) * row_bytes);
    }
    const __half* b_ptr[kBPer];
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
        const int idx = p * 256 + tid;
        const int t = t_block + idx / BK;
        b_ptr[p] = (idx < kBUnits && t < batch)
                       ? (x_f16 + static_cast<size_t>(t) * static_cast<size_t>(x_stride_h))
                       : nullptr;
    }

    uint16_t a_d[kAPer];
    uint4 a_c0[kAPer], a_c1[kAPer];
    uint4 b_data[kBPer][4];

    auto fetch_stage = [&](int kb0) {
#pragma unroll
        for (int p = 0; p < kAPer; ++p) {
            const int kb = kb0 + ((p * 256 + tid) % BK);
            const bool live = a_live[p] && (kb < num_kb);
            GPtr blk = a_ptr[p] + static_cast<size_t>(live ? kb : (num_kb - 1)) * kQ8_0BlockBytes;
            a_d[p] = live ? *reinterpret_cast<GPtr16>(blk) : 0u;
            a_c0[p] = ld_g128a2(blk + 2);
            a_c1[p] = ld_g128a2(blk + 18);
        }
#pragma unroll
        for (int p = 0; p < kBPer; ++p) {
            const int kb = kb0 + ((p * 256 + tid) % BK);
            if (b_ptr[p] != nullptr && kb < num_kb) {
                const uint4* src = reinterpret_cast<const uint4*>(b_ptr[p] + kb * 32);
#pragma unroll
                for (int c = 0; c < 4; ++c) b_data[p][c] = src[c];
            } else {
#pragma unroll
                for (int c = 0; c < 4; ++c) b_data[p][c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    const __half2 magic = __floats2half2_rn(-1152.0f, -1152.0f);
    const __half2 zero2 = __floats2half2_rn(0.0f, 0.0f);

    auto commit_stage = [&]() {
#pragma unroll
        for (int p = 0; p < kAPer; ++p) {
            const int idx = p * 256 + tid;
            if (idx >= kAUnits) break;
            const int row = idx / BK;
            const int kk = idx % BK;
            const uint32_t ws[8] = {
                a_c0[p].x, a_c0[p].y, a_c0[p].z, a_c0[p].w,
                a_c1[p].x, a_c1[p].y, a_c1[p].z, a_c1[p].w
            };
            const __half2 scale2 = __half2half2(__builtin_bit_cast(__half, a_d[p]));
            __half2 h[16];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                codes_to_halves(ws[i] ^ 0x80808080u, magic, scale2, zero2, h[2 * i], h[2 * i + 1]);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 v;
                __builtin_memcpy(&v, &h[4 * c], 16);
                s_a[kk][row][swz4(row, c)] = v;
            }
        }
#pragma unroll
        for (int p = 0; p < kBPer; ++p) {
            const int idx = p * 256 + tid;
            if (idx >= kBUnits) break;
            const int t = idx / BK;
            const int kk = idx % BK;
#pragma unroll
            for (int c = 0; c < 4; ++c) s_b[kk][t][swz4(t, c)] = b_data[p][c];
        }
    };

    v8f acc[kWaveRowTiles][kWaveTokTiles];
#pragma unroll
    for (int i = 0; i < kWaveRowTiles; ++i)
#pragma unroll
        for (int j = 0; j < kWaveTokTiles; ++j)
            acc[i][j] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetch_stage(0);
    for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
        commit_stage();
        sync_lds();
        if (kb0 + BK < num_kb) fetch_stage(kb0 + BK);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                __builtin_amdgcn_sched_barrier(0);
                v16h a_f[kWaveRowTiles];
#pragma unroll
                for (int i = 0; i < kWaveRowTiles; ++i) {
                    const int row = (wave_row * kWaveRowTiles + i) * 16 + sub_lane;
                    uint4 cv[2];
                    cv[0] = s_a[kk][row][swz4(row, kh * 2 + 0)];
                    cv[1] = s_a[kk][row][swz4(row, kh * 2 + 1)];
                    __builtin_memcpy(&a_f[i], &cv[0], 32);
                }
#pragma unroll
                for (int j = 0; j < kWaveTokTiles; ++j) {
                    const int tr = (wave_tok * kWaveTokTiles + j) * 16 + sub_lane;
                    uint4 bv[2];
                    bv[0] = s_b[kk][tr][swz4(tr, kh * 2 + 0)];
                    bv[1] = s_b[kk][tr][swz4(tr, kh * 2 + 1)];
                    v16h b_f;
                    __builtin_memcpy(&b_f, &bv[0], 32);
#pragma unroll
                    for (int i = 0; i < kWaveRowTiles; ++i) {
                        acc[i][j] = wmma_f16(a_f[i], b_f, acc[i][j]);
                    }
                }
            }
        }
        sync_lds();
    }

    // Per-wave LDS transpose epilogue (no block barrier needed between tiles — wave_barrier only!):
    // Each wave transposes 16 tokens x 32 output rows -> 2 lanes/token store 128-byte coalesced lines!
    float* tile_scratch = reinterpret_cast<float*>(lds) + wave_id * 16 * kOutStride;
#pragma unroll
    for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
        for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                tile_scratch[sub_lane * kOutStride + 2 * l + half_id] = acc[i][j][l];
                tile_scratch[sub_lane * kOutStride + 16 + 2 * l + half_id] = acc[i + 1][j][l];
            }
            __builtin_amdgcn_wave_barrier();
            const int r0 = r_block + (wave_row * kWaveRowTiles + i) * 16;
            const int t0 = t_block + (wave_tok * kWaveTokTiles + j) * 16;
            const int tok_l = lane_id >> 1;
            const int row_l = (lane_id & 1) * 16;
            const int tok = t0 + tok_l;
            if (tok < batch) {
                if (r0 + 32 <= m_i && ((ldy & 3) == 0)) {
                    const float4* src = reinterpret_cast<const float4*>(tile_scratch + tok_l * kOutStride + row_l);
                    float4* dst = reinterpret_cast<float4*>(
                        y + static_cast<size_t>(tok) * static_cast<size_t>(ldy) + r0 + row_l);
#pragma unroll
                    for (int q = 0; q < 4; ++q) dst[q] = src[q];
                } else {
#pragma unroll
                    for (int q = 0; q < 16; ++q) {
                        const int gr = r0 + row_l + q;
                        if (gr < m_i)
                            y[static_cast<size_t>(tok) * static_cast<size_t>(ldy) + gr] =
                                tile_scratch[tok_l * kOutStride + row_l + q];
                    }
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
#else
    GGML_UNUSED(w_bytes); GGML_UNUSED(x_f16); GGML_UNUSED(y); GGML_UNUSED(m_i); GGML_UNUSED(k_i); GGML_UNUSED(batch); GGML_UNUSED(ldy);
    GGML_UNUSED(x_stride_h);
    NO_DEVICE_CODE;
#endif // F16_WMMA_DEVICE
}

// one launch for the routed products of all experts: block y is one tile of up to 128 token slots of one expert
template <ggml_type T>
static __global__ __launch_bounds__(256)
void mul_mat_id_f16_wmma_kernel(const uint8_t* __restrict__ weights, int64_t expert_bytes,
                                const __half* __restrict__ x_f16,
                                const ggml_cuda_mm_id_tile_spec* __restrict__ tiles,
                                const int32_t* __restrict__ rows_in, const int32_t* __restrict__ rows_out,
                                float* __restrict__ out_f, int64_t ldy, int m_i, int k_i) {
#ifdef F16_WMMA_DEVICE
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 2;
    constexpr int kTokTiles = BN / 16;  // 8
    constexpr bool kQ8  = (T == GGML_TYPE_Q8_0);
    constexpr bool kQ4K = (T == GGML_TYPE_Q4_K);
    constexpr bool kQ5K = (T == GGML_TYPE_Q5_K);
    constexpr bool kQ6K = (T == GGML_TYPE_Q6_K);
    constexpr int kActStride = BN + 1;
    constexpr size_t kActBytes = static_cast<size_t>(BK * 4 * kActStride) * 16u;  // 16,512 B
    constexpr int kOutStride = BM + 8;  // 136
    constexpr int kEpiTokens = 32;
    constexpr size_t kEpiBytes = static_cast<size_t>(kEpiTokens * kOutStride) * sizeof(float); // 17,408 B
    constexpr size_t kLdsBytes = kActBytes > kEpiBytes ? kActBytes : kEpiBytes;
    __shared__ __attribute__((aligned(16))) uint8_t lds[kLdsBytes];
    auto* s_act = reinterpret_cast<uint4*>(lds);

    const ggml_cuda_mm_id_tile_spec tile = tiles[blockIdx.y];
    if (tile.expert < 0) return;
    const int bucket_begin = tile.col_low;
    const int bucket_rows = tile.col_high - tile.col_low;
    const int live_tok_tiles = min(kTokTiles, (bucket_rows + 15) >> 4);
    if (live_tok_tiles <= 0) return;

    const int num_kb = k_i >> 5;
    constexpr size_t kBB = kQ8 ? kQ8_0BlockBytes : (kQ4K ? kQ4KBlockBytes : (kQ5K ? kQ5KBlockBytes : kQ6KBlockBytes));
    const size_t row_bytes = kQ8 ? static_cast<size_t>(num_kb) * kBB : static_cast<size_t>(k_i >> 8) * kBB;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id = lane_id >> 4;
    const int r_block = static_cast<int>(blockIdx.x) * BM;
    const int f_c = half_id ^ (sub_lane & 1);
    const int row = r_block + wave_id * 16 + sub_lane;
    const bool row_live = row < m_i;

    const uint8_t* exp_down = weights + tile.expert * expert_bytes;
    GPtr w_row = (GPtr)(exp_down + static_cast<size_t>(row_live ? row : m_i - 1) * row_bytes);

    constexpr int kActFetch = BN * BK * 4 / 256;  // 4
    const __half* a_src[kActFetch];
    int a_slot[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
        const int chunk = tid + i * 256;
        const int t = chunk >> 3;
        const int sub = chunk & 7;
        const int c_row = t;
        a_src[i] = (c_row < bucket_rows)
                       ? (x_f16 + static_cast<size_t>(rows_in[bucket_begin + c_row]) * static_cast<size_t>(k_i) + sub * 8)
                       : nullptr;
        a_slot[i] = sub * kActStride + t;
    }

    uint4 a_data[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) a_data[i] = make_uint4(0u, 0u, 0u, 0u);

    // Double-buffered raw weight registers (compile-time stage index S -> 0 scratch spill!)
    uint4 w_codes[2][BK];
    uint32_t w_head[2][BK];
    uint4 qk_h[(kQ4K || kQ5K) ? 2 : 1];
    uint4 qk_qh[kQ5K ? 2 : 1];
    uint4 qk_c[(kQ4K || kQ5K) ? 2 : 1];

    auto fetch_stage = [&](auto stage, int kb0) {
        constexpr int S = decltype(stage)::value;
        if constexpr (kQ5K) {
            const int sb32 = kb0 & 7;
            GPtr128 sb = reinterpret_cast<GPtr128>(w_row + static_cast<size_t>(kb0 >> 3) * kQ5KBlockBytes);
            qk_h[S]  = sb[0];
            qk_qh[S] = sb[1 + f_c];
            qk_c[S]  = sb[3 + (sb32 >> 1) * 2 + f_c];
        } else if constexpr (kQ4K) {
            const int sb32 = kb0 & 7;
            GPtr128 sb = reinterpret_cast<GPtr128>(w_row + static_cast<size_t>(kb0 >> 3) * kQ4KBlockBytes);
            qk_h[S] = sb[0];
            qk_c[S] = sb[1 + (sb32 >> 1) * 2 + f_c];
        } else if constexpr (kQ6K) {
#pragma unroll
            for (int b = 0; b < BK; ++b) {
                const int blk = kb0 + b;
                const uint8_t* sb = (const uint8_t*)(w_row) + static_cast<size_t>(blk >> 3) * kQ6KBlockBytes;
                uint32_t cds[4];
                q6k_codes_half(sb, blk & 7, f_c, cds);
                w_codes[S][b] = make_uint4(cds[0], cds[1], cds[2], cds[3]);
                const float sc = row_live ? q6k_scale_at(sb, 8 * ((blk & 7) >> 2) + 2 * (blk & 3) + f_c) : 0.0f;
                w_head[S][b] = __builtin_bit_cast(uint32_t, __floats2half2_rn(sc, 0.0f));
            }
        } else {
#pragma unroll
            for (int b = 0; b < BK; ++b) {
                GPtr blk = w_row + static_cast<size_t>(kb0 + b) * kQ8_0BlockBytes;
                w_head[S][b] = row_live ? *reinterpret_cast<GPtr16>(blk) : 0u;
                w_codes[S][b] = ld_g128a2(blk + 2 + 16 * f_c);
            }
        }
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            if (a_src[i]) a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + kb0 * 32);
        }
    };

    v8f acc[kTokTiles];
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j)
        acc[j] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    constexpr float kMagic = (kQ4K || kQ5K) ? -1024.0f : (kQ6K ? -1056.0f : -1152.0f);
    const __half2 magic = __floats2half2_rn(kMagic, kMagic);

    auto compute_stage = [&](auto stage, int kb0) {
        constexpr int S = decltype(stage)::value;
#pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            uint32_t scale_bias;
            uint32_t q5k_high = 0u;
            uint4 c;
            if constexpr (kQ4K || kQ5K) {
                const int sb32 = (kb0 & 7) + kb;
                const uint4 h = qk_h[S];
                const uint32_t shift = 8u * (static_cast<uint32_t>(sb32) & 3u);
                const uint32_t scale_byte = h.y >> shift;
                const uint32_t min_byte = h.z >> shift;
                uint32_t sc, mn;
                if (sb32 < 4) {
                    sc = scale_byte & 0x3Fu;
                    mn = min_byte & 0x3Fu;
                } else {
                    const uint32_t packed = h.w >> shift;
                    sc = (packed & 0x0Fu) | ((scale_byte & 0xC0u) >> 2u);
                    mn = ((packed >> 4u) & 0x0Fu) | ((min_byte & 0xC0u) >> 2u);
                }
                const __half2 dm = __builtin_bit_cast(__half2, h.x);
                const float scale = row_live ? __low2float(dm) * static_cast<float>(sc) : 0.0f;
                const float offset = row_live ? __high2float(dm) * static_cast<float>(mn) : 0.0f;
                scale_bias = __builtin_bit_cast(uint32_t, __floats2half2_rn(scale, -offset));
                if constexpr (kQ5K) {
                    const uint4 qh = qk_qh[S];
                    const uint32_t qhw[4] = {qh.x, qh.y, qh.z, qh.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) q5k_high |= gather_bit(qhw[i], sb32) << (4 * i);
                }
                const uint4 raw = qk_c[S];
                const uint32_t ns = 4u * static_cast<uint32_t>(kb);
                c = make_uint4((raw.x >> ns) & 0x0F0F0F0Fu, (raw.y >> ns) & 0x0F0F0F0Fu,
                               (raw.z >> ns) & 0x0F0F0F0Fu, (raw.w >> ns) & 0x0F0F0F0Fu);
            } else {
                scale_bias = w_head[S][kb];
                c = w_codes[S][kb];
            }
            const __half2 sb2 = __builtin_bit_cast(__half2, scale_bias);
            const __half2 scale2 = __low2half2(sb2);
            const __half2 bias2 = (kQ4K || kQ5K) ? __high2half2(sb2) : __floats2half2_rn(0.0f, 0.0f);
            const uint32_t words[4] = {c.x, c.y, c.z, c.w};
            __half2 h[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t nib;
                if constexpr (kQ5K)      nib = words[i] | spread_high_bits((q5k_high >> (4 * i)) & 0xFu);
                else if constexpr (kQ4K) nib = words[i];
                else if constexpr (kQ6K) nib = words[i];
                else                     nib = words[i] ^ 0x80808080u;
                codes_to_halves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
            }
            v8u own, peer;
            __builtin_memcpy(&own, &h[0], 32);
#pragma unroll
            for (int i = 0; i < 8; ++i) peer[i] = swap_halves(own[i]);
            const v16h a_lo = __builtin_bit_cast(v16h, own);
            const v16h a_hi = __builtin_bit_cast(v16h, peer);
#pragma unroll
            for (int j = 0; j < kTokTiles; ++j) {
                asm volatile("" ::: "memory");
                if (j >= live_tok_tiles) continue;
                const uint4* frag = s_act + (kb * 4) * kActStride + j * 16 + sub_lane;
                uint4 b[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) b[q] = frag[q * kActStride];
                v16h b_lo, b_hi;
                __builtin_memcpy(&b_lo, &b[0], 32);
                __builtin_memcpy(&b_hi, &b[2], 32);
                acc[j] = wmma_f16(a_lo, b_lo, acc[j]);
                acc[j] = wmma_f16(a_hi, b_hi, acc[j]);
            }
        }
    };

    auto step_stage = [&](auto stage, int kb0) {
        constexpr int Cur = decltype(stage)::value;
        constexpr int Nxt = Cur ^ 1;
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) s_act[a_slot[i]] = a_data[i];
        sync_lds();
        if (kb0 + BK < num_kb) fetch_stage(std::integral_constant<int, Nxt>{}, kb0 + BK);
        __builtin_amdgcn_sched_barrier(0);
        compute_stage(std::integral_constant<int, Cur>{}, kb0);
        sync_lds();
    };

    fetch_stage(std::integral_constant<int, 0>{}, 0);
    for (int kb0 = 0; kb0 < num_kb; kb0 += 2 * BK) {
        step_stage(std::integral_constant<int, 0>{}, kb0);
        if (kb0 + BK < num_kb) step_stage(std::integral_constant<int, 1>{}, kb0 + BK);
    }

    // Coalesced epilogue scatter to out[rows_out[bucket_begin + t] * m_i + r]
    float* scratch = reinterpret_cast<float*>(lds);
    for (int q_b = 0; q_b < 4; ++q_b) {
        const int j0 = q_b * 2;
        if (j0 >= live_tok_tiles) break;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int j = j0 + jj;
            if (j >= live_tok_tiles) continue;
            float* dst_r = scratch + (jj * 16 + sub_lane) * kOutStride + wave_id * 16;
#pragma unroll
            for (int l = 0; l < 8; ++l) dst_r[2 * l + half_id] = acc[j][l];
        }
        sync_lds();
        const bool aligned = ((m_i & 3) == 0) && (r_block + BM <= m_i);
        if (aligned) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx = p * 256 + tid;
                const int lt = idx >> 5;   // 0..31
                const int c4 = idx & 31;   // 0..31 (x4 floats = 128)
                const int c_row = q_b * 32 + lt;
                if (c_row < bucket_rows) {
                    const int32_t dst_slot = rows_out[bucket_begin + c_row];
                    {
                        const float4 v = *reinterpret_cast<const float4*>(scratch + lt * kOutStride + c4 * 4);
                        *reinterpret_cast<float4*>(out_f + dst_slot * ldy +
                                                   r_block + c4 * 4) = v;
                    }
                }
            }
        } else {
            for (int idx = tid; idx < 32 * BM; idx += 256) {
                const int lt = idx / BM;
                const int col = idx % BM;
                const int c_row = q_b * 32 + lt;
                if (c_row < bucket_rows && r_block + col < m_i) {
                    const int32_t dst_slot = rows_out[bucket_begin + c_row];
                        out_f[dst_slot * ldy + r_block + col] =
                            scratch[lt * kOutStride + col];
                }
            }
        }
        if (q_b + 1 < 4) sync_lds();
    }
#else
    GGML_UNUSED(weights); GGML_UNUSED(expert_bytes); GGML_UNUSED(x_f16); GGML_UNUSED(tiles); GGML_UNUSED(rows_in);
    GGML_UNUSED(rows_out); GGML_UNUSED(out_f); GGML_UNUSED(ldy); GGML_UNUSED(m_i); GGML_UNUSED(k_i);
    NO_DEVICE_CODE;
#endif // F16_WMMA_DEVICE
}

template <int BM, int BN, int BK, int WM, int WN, int kRowGroup, int kMinBlocks>
static void launch(const ggml_tensor * src0, const half * x, float * y, int rows, int64_t ldy, cudaStream_t stream) {
    const int  n_out = (int) src0->ne[1];
    const int  K     = (int) src0->ne[0];
    const dim3 grid((rows + BN - 1)/BN, (n_out + BM - 1)/BM);
    mul_mat_q8_0_f16_wmma_kernel<BM, BN, BK, WM, WN, kRowGroup, kMinBlocks><<<grid, 256, 0, stream>>>(
        (const uint8_t *) src0->data, (const __half *) x, y, n_out, K, rows, (int) ldy, K);
    CUDA_CHECK(cudaGetLastError());
}

static bool enabled(bool routed) {
    static const int mode = [] {
        const char * env = getenv("GGML_HIP_MMQ_F16_WMMA");
        return env != nullptr ? atoi(env) : 0;
    }();
    return mode == 1 || mode == (routed ? 3 : 2);
}

bool ggml_cuda_mul_mat_q8_0_f16_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!enabled(false) || src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (!GGML_CUDA_CC_IS_RDNA3(dev.cc) || dev.warp_size != 32) {
        return false;
    }
    const int64_t K     = src0->ne[0];
    const int64_t n_out = src0->ne[1];
    const int64_t rows  = ggml_nrows(src1);
    // one weight matrix, its rows packed; the rows of src1 and dst at any stride, or packed over more than 2 dimensions
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || !ggml_is_contiguous(src0) || K < 64 || K > 4096 || K % 64 != 0 || n_out < 64 ||
            src1->ne[1] < 32 || rows > INT32_MAX/2 || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            src1->nb[1] % 16 != 0 || (uintptr_t) src1->data % 16 != 0 || dst->nb[1] % sizeof(float) != 0 || (uintptr_t) dst->data % 16 != 0 ||
            (src1->ne[2]*src1->ne[3] > 1 && (!ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)))) {
        return false;
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: fp16 WMMA for the dense prompt GEMMs of Q8_0 weights (GGML_HIP_MMQ_F16_WMMA=0 off)\n", __func__);
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<half> x(ctx.pool(), K*rows);
    f32_to_f16_rows_kernel<<<dim3((K/4 + 255)/256, rows, 1), 256, 0, stream>>>(
        (const float *) src1->data, (__half *) x.get(), (int) rows, (int) K, src1->nb[1]/sizeof(float));
    CUDA_CHECK(cudaGetLastError());

    float *       y   = (float *) dst->data;
    const int64_t ldy = dst->nb[1]/sizeof(float);
    const int     n   = (int) rows;
    // the tile shapes of the source: rows x tokens x 32-value steps per stage
    if (rows < 96) {
        launch<128,  64, 2, 4, 2, 1, 2>(src0, x.get(), y, n, ldy, stream);
    } else if (n_out <= 512) {
        if (K == 4096) {
            launch< 64, 128, 2, 2, 4, 5, 2>(src0, x.get(), y, n, ldy, stream);
        } else {
            launch< 64, 128, 2, 2, 4, 4, 2>(src0, x.get(), y, n, ldy, stream);
        }
    } else if (n_out == 2048 && K == 4096) {
        launch<128, 128, 2, 2, 4, 4, 2>(src0, x.get(), y, n, ldy, stream);
    } else if (n_out >= 2048) {
        launch<256, 128, 1, 4, 2, 4, 1>(src0, x.get(), y, n, ldy, stream);
    } else {
        launch<256, 128, 1, 4, 2, 2, 1>(src0, x.get(), y, n, ldy, stream);
    }
    return true;
}

// mm_ids_helper with or without a leading pool argument (the counting-sort helper takes one)
template <typename... Args>
static auto f16_wmma_ids_helper(int, ggml_cuda_pool & pool, Args... args) -> decltype(ggml_cuda_launch_mm_ids_helper(pool, args...)) {
    ggml_cuda_launch_mm_ids_helper(pool, args...);
}

template <typename... Args>
static void f16_wmma_ids_helper(long, ggml_cuda_pool &, Args... args) {
    ggml_cuda_launch_mm_ids_helper(args...);
}

bool ggml_cuda_mul_mat_id_f16_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    if (!enabled(true) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            (src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K && src0->type != GGML_TYPE_Q6_K)) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    // RDNA3.5 only: the source of the kernel was only ever run there. It gives each half of a wave the rows of A that this half
    // multiplies, the lanes of the output layout, instead of all 16 rows twice
    if (!GGML_CUDA_CC_IS_RDNA3_5(dev.cc) || dev.warp_size != 32) {
        return false;
    }
    const int64_t K        = src0->ne[0];
    const int64_t m        = src0->ne[1];
    const int64_t n_expert = src0->ne[2];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tok    = ids->ne[1];
    // prompts only: below that the tiles of 128 slots are mostly empty
    if (n_tok < 256 || K < 256 || K % 256 != 0 || src0->ne[3] != 1 || src0->nb[1] != ggml_row_size(src0->type, K) ||
            src0->nb[2] % 16 != 0 || (uintptr_t) src0->data % 16 != 0 ||
            src1->ne[2] != n_tok || src1->ne[3] != 1 || !ggml_is_contiguous(src1) || (uintptr_t) src1->data % 16 != 0 ||
            ids->ne[2] != 1 || ids->ne[3] != 1 || ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0 ||
            dst->ne[1] != n_used || dst->nb[1] != m*sizeof(float) || dst->nb[2] != n_used*dst->nb[1] || (uintptr_t) dst->data % 16 != 0) {
        return false;
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: fp16 WMMA for the routed prompt GEMMs (GGML_HIP_MMQ_F16_WMMA=0 off)\n", __func__);
    }

    constexpr int tile_width = 128; // BN of the kernel
    cudaStream_t  stream     = ctx.stream();
    const int64_t n_slots    = n_tok*n_used;
    const int     n_tiles    = (int) ggml_cuda_mm_ids_n_tiles(n_expert, n_slots, tile_width);

    ggml_cuda_pool_alloc<int32_t>                   ids_src1(ctx.pool(), n_slots);
    ggml_cuda_pool_alloc<int32_t>                   ids_dst(ctx.pool(), n_slots);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles(ctx.pool(), n_tiles);
    // the rows of src1 stay in place, the kernel reads them through ids_src1 (gate and up read one row for all experts of a token)
    f16_wmma_ids_helper(0, ctx.pool(), (const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tiles.get(),
        n_expert, n_tok, n_used, src1->ne[1], tile_width, ids->nb[1]/sizeof(int32_t), src1->ne[1], /*write_inverse =*/ false,
        dst->data, m, dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float), dst->type, stream);
    CUDA_CHECK(cudaGetLastError());

    const int64_t rows = ggml_nrows(src1);
    ggml_cuda_pool_alloc<half> x(ctx.pool(), K*rows);
    f32_to_f16_rows_kernel<<<dim3((K/4 + 255)/256, rows, 1), 256, 0, stream>>>(
        (const float *) src1->data, (__half *) x.get(), (int) rows, (int) K, K);
    CUDA_CHECK(cudaGetLastError());

    const dim3 grid((m + 127)/128, n_tiles);
    auto run = [&](auto type) {
        mul_mat_id_f16_wmma_kernel<decltype(type)::value><<<grid, 256, 0, stream>>>(
            (const uint8_t *) src0->data, src0->nb[2], (const __half *) x.get(), tiles.get(), ids_src1.get(), ids_dst.get(),
            (float *) dst->data, m, (int) m, (int) K);
    };
    switch (src0->type) {
        case GGML_TYPE_Q8_0: run(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}); break;
        case GGML_TYPE_Q4_K: run(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{}); break;
        case GGML_TYPE_Q5_K: run(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{}); break;
        default:             run(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{}); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#else

bool ggml_cuda_mul_mat_q8_0_f16_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    return false;
}

bool ggml_cuda_mul_mat_id_f16_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(ids);
    GGML_UNUSED(dst);
    return false;
}

#endif // GGML_USE_HIP
