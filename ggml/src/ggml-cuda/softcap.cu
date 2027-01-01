// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "softcap.cuh"

static __global__ void softcap_f32(const float * x, float * dst, const float scale, const float softcap, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    dst[i] = tanhf(scale * x[i]) * softcap;
}

static void softcap_f32_cuda(const float * x, float * dst, const float scale, const float softcap, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(softcap_f32, launch_params, x, dst, scale, softcap, k);
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE
void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src) {
    const ggml_tensor * src0 = src->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale;
    float softcap;
    memcpy(&scale,   (float *) src->op_params + 0, sizeof(float));
    memcpy(&softcap, (float *) dst->op_params + 0, sizeof(float));

    softcap_f32_cuda(src0_d, dst_d, scale, softcap, ggml_nelements(src0), stream);
}

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
// GGML_CUDA_SOFTCAP_RELU_SQR=1 (default off): SCALE + TANH + SCALE + RELU + SQR in one kernel, with the expressions of softcap_f32 and op_relu_sqr
static __device__ __forceinline__ float softcap_relu_sqr(const float x, const float scale, const float softcap) {
    const float y = fmaxf(tanhf(scale * x) * softcap, 0.0f);
    return y * y;
}

static __global__ void softcap_relu_sqr_f32(const float * x, float * dst, const float scale, const float softcap, const int64_t k) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    dst[i] = softcap_relu_sqr(x[i], scale, softcap);
}

// the same, and the q8_1 rows of dst for the mat-vec that reads it: lanes, reductions and expressions of quantize_q8_1 (see unary_op_q8_1_kernel)
static __global__ void softcap_relu_sqr_q8_1(const float * x, float * dst, void * vy, const float scale, const float softcap,
        const int64_t kq, const int64_t ne10, const int64_t ne10q) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= kq) {
        return;
    }

    const int64_t row = i / ne10q;
    const int64_t col = i - row*ne10q;

    ggml_cuda_pdl_sync();
    float xi = 0.0f;
    if (col < ne10) {
        const int64_t e = row*ne10 + col;
        xi = softcap_relu_sqr(x[e], scale, softcap);
        dst[e] = xi;
    }

    block_q8_1 * y = (block_q8_1 *) vy;

    const int64_t ib  = i / QK8_1;
    const int64_t iqs = i % QK8_1;

    float amax = fabsf(xi);

    amax = warp_reduce_max<QK8_1>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    const int sum = warp_reduce_sum<QK8_1>((int) q);

    y[ib].qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    y[ib].ds = make_half2(d, d * sum);
}

// true if the q8_1 rows were written too
bool ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, const ggml_tensor * scale_node, const ggml_tensor * softcap_node, ggml_tensor * dst) {
    const ggml_tensor * src     = scale_node->src[0];
    const float         scale   = ggml_get_op_params_f32(scale_node, 0);
    const float         softcap = ggml_get_op_params_f32(softcap_node, 0);

    static_assert(CUDA_SOFTCAP_BLOCK_SIZE % QK8_1 == 0, "a warp must cover whole q8_1 blocks");

    int64_t ne10 = 0;
    void * vy = ggml_cuda_src1_cache_put(ctx, dst, &ne10);
    const int64_t ne10q = vy != nullptr ? GGML_PAD(ne10, MATRIX_ROW_PADDING) : 0;
    const int64_t k     = vy != nullptr ? ggml_nelements(dst)/ne10*ne10q : ggml_nelements(dst);
    const ggml_cuda_kernel_launch_params launch_params((dim3) ((k + CUDA_SOFTCAP_BLOCK_SIZE - 1)/CUDA_SOFTCAP_BLOCK_SIZE), CUDA_SOFTCAP_BLOCK_SIZE, 0, ctx.stream());
    if (vy != nullptr) {
        ggml_cuda_kernel_launch(softcap_relu_sqr_q8_1, launch_params, (const float *) src->data, (float *) dst->data, vy, scale, softcap, k, ne10, ne10q);
    } else {
        ggml_cuda_kernel_launch(softcap_relu_sqr_f32, launch_params, (const float *) src->data, (float *) dst->data, scale, softcap, k);
    }
    return vy != nullptr;
}
// SPDX-SnippetEnd
