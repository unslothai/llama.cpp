// SPDX-License-Identifier: AGPL-3.0-only
// The fp16 prompt kernels on RDNA3 and RDNA3.5 (gfx1100 to 1103, gfx1150 to 1153), GGML_HIP_PROMPT_GFX11=1 (default off) beside the switch of
// each kernel. Same kernels as on RDNA4, other layout of the matrix instruction: a lane holds all 16 values of k (both halves of the wave the
// same) and its results are rows 2*v + hi of A. moe_row() puts the rows of A so that they come out as rows 8*hi + v.
// The layout and the exchange between the halves follow PolyStrata, https://github.com/simplexai-labs/PolyStrata,
// engine/src/poly/qwen4_gdn_hip.cu at commit 6f7b0fde:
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
#pragma once

#define MOE_FFN_WMMA_CC(cc) (GGML_CUDA_CC_IS_RDNA4(cc) || (GGML_CUDA_CC_IS_RDNA3(cc) && ggml_cuda_wmma_gfx11_enabled()))

static inline bool ggml_cuda_wmma_gfx11_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_HIP_PROMPT_GFX11");
        return e != nullptr && atoi(e) != 0;
    }();
    return enabled;
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define MOE_FFN_WMMA_DEVICE
#define MOE_FFN_WMMA_GFX11

typedef _Float16 moe_hv __attribute__((ext_vector_type(16)));

static __device__ __forceinline__ moe_f8 moe_wmma(const moe_hv a, const moe_hv b, const moe_f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
static __device__ __forceinline__ constexpr int moe_row(const int c) { return ((c & 1) << 3) | (c >> 1); }
static __device__ __forceinline__ constexpr int moe_result_row(const int v, const int hi) { return 2*v + hi; } // lane c holds row c of A

static __device__ __forceinline__ moe_hv moe_join(const uint4 a, const uint4 b) {
    const uint4 ab[2] = { a, b };
    return __builtin_bit_cast(moe_hv, ab);
}
// the 8 values of the other half of the wave
static __device__ __forceinline__ uint4 moe_swap_halves(const uint4 v) {
    const auto x = [](const uint32_t u) { return (uint32_t) __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false); };
    return make_uint4(x(v.x), x(v.y), x(v.z), x(v.w));
}
// own: values 8*hi .. 8*hi + 7 of the lane's row / column
static __device__ __forceinline__ moe_hv moe_from_halves(const moe_h8 own, const int hi) {
    const uint4 a = __builtin_bit_cast(uint4, own), b = moe_swap_halves(a);
    return hi ? moe_join(b, a) : moe_join(a, b);
}

struct moe_adr {
    int a, b; // both chunks of 8 values
};
static __device__ __forceinline__ moe_adr moe_chunk(const int base, const int chunk, const int swz, const int) {
    return { base + (chunk ^ swz)*8, base + ((chunk + 1) ^ swz)*8 };
}
static __device__ __forceinline__ moe_hv moe_ldk(const _Float16 * p, const moe_adr k) {
    return moe_join(*(const uint4 *) (p + k.a), *(const uint4 *) (p + k.b));
}
#endif
