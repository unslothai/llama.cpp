// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#pragma once

#include "common-context.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

// the values v of lane i (4*i .. 4*i + 3 of a row) as part of a q8_1 row at q8, the bits of quantize_q8_1: one block = 8 lanes. A group agrees on `valid`
static __device__ __forceinline__ void norm_store_q8_1(const float4 v, const bool valid, const int i, block_q8_1 * q8) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = warp_reduce_max<8>(amax);

    const float  d  = amax / 127.0f;
    const int8_t q0 = amax == 0.0f ? 0 : roundf(v.x / d);
    const int8_t q1 = amax == 0.0f ? 0 : roundf(v.y / d);
    const int8_t q2 = amax == 0.0f ? 0 : roundf(v.z / d);
    const int8_t q3 = amax == 0.0f ? 0 : roundf(v.w / d);

    const int sum = warp_reduce_sum<8>((int) q0 + q1 + q2 + q3);

    if (valid) {
        block_q8_1 * b = q8 + i/8;
        char4 qv;
        qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
        ((char4 *) b->qs)[i % 8] = qv;
        if (i % 8 == 0) {
            b->ds = make_half2(d, d * sum);
        }
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

// sum = a + b, dst = rms_norm(sum) in one kernel, bit-identical to ADD + RMS_NORM
bool ggml_cuda_add_rms_norm_supported(const ggml_tensor * add, const ggml_tensor * rms);

void ggml_cuda_op_add_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);

// RMS_NORM(xa)*wa, RMS_NORM(xb)*wb, their sum, RMS_NORM of it *wc + res [* scale] in one launch (fusion.cu matches the graph)
bool ggml_cuda_rms_norm_join_supported(int64_t ncols);

void ggml_cuda_op_rms_norm_join(ggml_backend_cuda_context & ctx,
        const ggml_tensor * xa, const ggml_tensor * wa, float eps_a,
        const ggml_tensor * xb, const ggml_tensor * wb, float eps_b,
        const ggml_tensor * wc, float eps_c,
        const ggml_tensor * res, const ggml_tensor * scale, ggml_tensor * dst);
