// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "mmq.cuh"

#include <atomic>
#include <cstdlib>


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// affine: weights = w_scale_out*sigmoid(weights*w_scale_in + w_base) + w_bias_out, the fused MUL -> ADD -> SIGMOID -> SCALE chain
template <bool gated, bool affine, typename T>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else if constexpr (affine) {
            const float v = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]) * w_scale_in[0] + w_base[ih];
            wv = w_scale_out / (1.0f + expf(-v)) + w_bias_out;
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(scale * sum);
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    const ggml_tensor * x = dst->src[0];

    // when fused, read the raw weights from before the MUL -> ADD -> SIGMOID -> SCALE chain
    const bool          affine  = weights_scale != nullptr;
    const ggml_tensor * add     = affine ? weights_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * mul     = affine ? add->src[0] : nullptr;
    const ggml_tensor * weights = affine ? mul->src[0] : dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    GGML_ASSERT(!(gated && affine));

    auto kernel = gated ? dsv4_hc_pre<true, false, T> : (affine ? dsv4_hc_pre<false, true, T> : dsv4_hc_pre<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale,
            affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
            affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f);
}

static bool dsv4_hc_pre_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    if (weights_scale == nullptr && dsv4_hc_pre_q8_1(ctx, dst)) {
        return;
    }
    // the fused weights chain is F32 only
    GGML_ASSERT(weights_scale == nullptr || dst->type == GGML_TYPE_F32);
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, weights_scale);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst, nullptr);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

namespace {
struct alignas(4) hc_mmq_i8x4 {
    int8_t x, y, z, w;
};
static_assert(sizeof(hc_mmq_i8x4) == 4);
} // namespace

// writes the 4 values v of float4 lane i4 of a row to its q8_1 blocks: one block = 8 consecutive lanes, amax = max |v| of this lane, same bits as quantize_q8_1
static __device__ __forceinline__ void hc_q8_1_store4(block_q8_1 * row, const int64_t i4, const float4 v, float amax) {
    amax = warp_reduce_max<8>(amax);

    const float  d  = amax / 127.0f;
    const int8_t q0 = amax == 0.0f ? 0 : roundf(v.x / d);
    const int8_t q1 = amax == 0.0f ? 0 : roundf(v.y / d);
    const int8_t q2 = amax == 0.0f ? 0 : roundf(v.z / d);
    const int8_t q3 = amax == 0.0f ? 0 : roundf(v.w / d);

    const int sum = warp_reduce_sum<8>((int) q0 + q1 + q2 + q3);

    block_q8_1 * b = row + i4 / 8;
    char4 qv;
    qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
    ((char4 *) b->qs)[i4 % 8] = qv;
    if (i4 % 8 == 0) {
        b->ds = make_half2(d, d * sum);
    }
}

// the q8_1 layout MMQ reads for a weight type: a copy of mmq_get_q8_1_ds_layout in quantize.cu (static there since #34513)
static mmq_q8_1_ds_layout dsv4_hc_q8_1_ds_layout(const ggml_type type_x) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
            return MMQ_Q8_1_DS_LAYOUT_DS4;
        case GGML_TYPE_Q5_0:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q5_1:
            return MMQ_Q8_1_DS_LAYOUT_DS4;
        case GGML_TYPE_Q8_0:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_MXFP4:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_NVFP4:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q2_K:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q3_K:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            return MMQ_Q8_1_DS_LAYOUT_DS4;
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_IQ1_S:
            return MMQ_Q8_1_DS_LAYOUT_DS4;
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        default:
            GGML_ABORT("fatal error");
    }
}

// Fused prompt Hyper-Connection prologue:
//   if has_post: res_hc[i0, ih, it] = residual[i0, ih, it] + block_out[i0, it] * post_val(ih, it)
//   inv_rms[ih, it] = rsqrt(mean(x^2) + eps) -> hc_scales[it * hc + ih]
//   xn = (x * inv_rms) * w_norm -> quantized directly to block_q8_1_mmq (no intermediate xn tensor in HBM).
// linear: rows of block_q8_1 in the src1 layout of mul_mat_vec_q with the expressions of quantize_q8_1, so the same bits (ds_layout is unused).
// One CUDA block per (ih, it); blockDim.x is a multiple of WARP_SIZE (n_embd / 4 when n_embd <= 2048, else 512 with vpt = 2).
template <bool has_post, bool gated, mmq_q8_1_ds_layout ds_layout, int vpt, bool linear = false>
static __global__ void dsv4_hc_post_rms_q8_1_f32(
        const float * __restrict__ x_in,
        const float * __restrict__ block_out,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ w_norm,
        float * __restrict__ res_hc,
        void * __restrict__ vy,
        float * __restrict__ hc_scales,
        const int64_t n_embd,
        const int64_t hc,
        const int64_t n_tokens,
        const int64_t sp0,
        const int64_t sp1,
        const bool    w_norm_has_hc,
        const float   gate_scale_in,
        const float   gate_scale_out,
        const float   eps) {
    ggml_cuda_pdl_lc();

    const int64_t it      = blockIdx.x;
    const int64_t ih      = blockIdx.y;
    const int     tid     = threadIdx.x;
    const int     n_embd4 = (int) (n_embd / 4);

    ggml_cuda_pdl_sync();

    float p = 0.0f;
    if constexpr (has_post) {
        p = post[ih * sp0 + it * sp1];
        if constexpr (gated) {
            p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
        }
    }

    const int64_t row_off  = (it * hc + ih) * n_embd;
    const float4 * x_row   = (const float4 *) (x_in + row_off);
    const float4 * sub_row = (const float4 *) (block_out + it * n_embd);
    const float4 * res_row = (const float4 *) (residual + row_off);
    float4 *       dst_row = (float4 *)       (res_hc + row_off);

    float4 xs[vpt];
    float  sum_sq = 0.0f;

#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int i4 = tid + k * blockDim.x;
        if (vpt == 1 || i4 < n_embd4) {
            float4 v;
            if constexpr (has_post) {
                const float4 s = sub_row[i4];
                const float4 r = res_row[i4];
                v = make_float4(r.x + s.x * p, r.y + s.y * p, r.z + s.z * p, r.w + s.w * p);
                dst_row[i4] = v;
            } else {
                v = x_row[i4];
            }
            xs[k] = v;
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }

    __shared__ float s_sum[32];
    sum_sq = block_reduce<block_reduce_method::SUM>(sum_sq, s_sum);
    const float inv_rms = rsqrtf(sum_sq / (float) n_embd + eps);

    if (tid == 0) {
        hc_scales[it * hc + ih] = inv_rms;
    }

    const float4 * wn_row = (const float4 *) (w_norm + (w_norm_has_hc ? ih * n_embd : 0));
    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;
    const int64_t k_blocks_per_hc = n_embd / QK8_1_MMQ;

    constexpr int vals_per_scale = 32;
    constexpr int vals_per_sum   = 32;

#pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int i4 = tid + k * blockDim.x;
        if (vpt == 1 || i4 < n_embd4) {
            const float4 w = wn_row[i4];
            const float4 v = make_float4(
                (xs[k].x * inv_rms) * w.x,
                (xs[k].y * inv_rms) * w.y,
                (xs[k].z * inv_rms) * w.z,
                (xs[k].w * inv_rms) * w.w);

            float amax = fabsf(v.x);
            amax = fmaxf(amax, fabsf(v.y));
            amax = fmaxf(amax, fabsf(v.z));
            amax = fmaxf(amax, fabsf(v.w));

            if constexpr (linear) {
                hc_q8_1_store4((block_q8_1 *) vy + row_off / QK8_1, i4, v, amax);
                continue;
            }

#pragma unroll
            for (int offset = vals_per_scale / 8; offset > 0; offset >>= 1) {
                amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, offset, WARP_SIZE));
            }

            const float d_inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            hc_mmq_i8x4 q;
            q.x = (int8_t) roundf(v.x * d_inv);
            q.y = (int8_t) roundf(v.y * d_inv);
            q.z = (int8_t) roundf(v.z * d_inv);
            q.w = (int8_t) roundf(v.w * d_inv);
            const float d = amax > 0.0f ? 1.0f / d_inv : 0.0f;

            float sum = 0.0f;
            if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
                int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);
#pragma unroll
                for (int offset = vals_per_sum / 8; offset > 0; offset >>= 1) {
                    sum_q += ggml_cuda_shfl_xor(sum_q, offset, WARP_SIZE);
                }
                sum = d * float(sum_q);
            }

            const int64_t i0      = (int64_t) i4 * 4;
            const int64_t k_block = ih * k_blocks_per_hc + (i0 / QK8_1_MMQ);
            const int64_t iqs     = i0 % QK8_1_MMQ;
            const int64_t ib      = k_block * n_tokens + it;

            ggml_cuda_memcpy_1<4>(y[ib].qs + iqs, &q);

            if (iqs % 32 == 0) {
                if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                    y[ib].ds4[iqs / 32] = make_half2(d, sum);
                } else {
                    y[ib].d4[iqs / 32] = d;
                }
            }
        }
    }
}

template <bool has_post, bool gated, mmq_q8_1_ds_layout ds_layout>
static void dsv4_hc_post_rms_q8_1_launch_vpt(
        const ggml_cuda_kernel_launch_params & launch_params,
        const int vpt,
        const float * x_in,
        const float * block_out,
        const float * residual,
        const float * post,
        const float * w_norm,
        float * res_hc,
        void * vy,
        float * hc_scales,
        const int64_t n_embd,
        const int64_t hc,
        const int64_t n_tokens,
        const int64_t sp0,
        const int64_t sp1,
        const bool    w_norm_has_hc,
        const float   gate_in,
        const float   gate_out,
        const float   eps) {
    if (vpt == 1) {
        ggml_cuda_kernel_launch(dsv4_hc_post_rms_q8_1_f32<has_post, gated, ds_layout, 1>, launch_params,
                x_in, block_out, residual, post, w_norm, res_hc, vy, hc_scales,
                n_embd, hc, n_tokens, sp0, sp1, w_norm_has_hc, gate_in, gate_out, eps);
    } else {
        GGML_ASSERT(vpt == 2);
        ggml_cuda_kernel_launch(dsv4_hc_post_rms_q8_1_f32<has_post, gated, ds_layout, 2>, launch_params,
                x_in, block_out, residual, post, w_norm, res_hc, vy, hc_scales,
                n_embd, hc, n_tokens, sp0, sp1, w_norm_has_hc, gate_in, gate_out, eps);
    }
}

template <bool has_post, bool gated>
static void dsv4_hc_post_rms_q8_1_launch_ds(
        const ggml_cuda_kernel_launch_params & launch_params,
        const int vpt,
        const mmq_q8_1_ds_layout ds_layout,
        const float * x_in,
        const float * block_out,
        const float * residual,
        const float * post,
        const float * w_norm,
        float * res_hc,
        void * vy,
        float * hc_scales,
        const int64_t n_embd,
        const int64_t hc,
        const int64_t n_tokens,
        const int64_t sp0,
        const int64_t sp1,
        const bool    w_norm_has_hc,
        const float   gate_in,
        const float   gate_out,
        const float   eps) {
    switch (ds_layout) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            dsv4_hc_post_rms_q8_1_launch_vpt<has_post, gated, MMQ_Q8_1_DS_LAYOUT_D4>(
                    launch_params, vpt, x_in, block_out, residual, post, w_norm, res_hc, vy, hc_scales,
                    n_embd, hc, n_tokens, sp0, sp1, w_norm_has_hc, gate_in, gate_out, eps);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            dsv4_hc_post_rms_q8_1_launch_vpt<has_post, gated, MMQ_Q8_1_DS_LAYOUT_DS4>(
                    launch_params, vpt, x_in, block_out, residual, post, w_norm, res_hc, vy, hc_scales,
                    n_embd, hc, n_tokens, sp0, sp1, w_norm_has_hc, gate_in, gate_out, eps);
            break;
        default:
            GGML_ABORT("unsupported mmq_q8_1_ds_layout");
    }
}

void ggml_cuda_op_dsv4_hc_post_rms_q8_1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x_in,
        const ggml_tensor * w_norm,
        ggml_tensor * hc_post,
        const ggml_tensor * gate_scale_in,
        const ggml_tensor * gate_scale_out,
        const float rms_eps,
        const ggml_type type_w_down,
        void * src1_q8_1,
        float * hc_scales,
        const bool linear) {
    GGML_ASSERT(x_in->type == GGML_TYPE_F32 && ggml_is_contiguous(x_in));
    GGML_ASSERT(w_norm->type == GGML_TYPE_F32 && ggml_is_contiguous(w_norm));

    const int64_t n_embd   = x_in->ne[0];
    const int64_t hc       = x_in->ne[1];
    const int64_t n_tokens = x_in->ne[2];

    GGML_ASSERT(n_embd >= QK8_1_MMQ && n_embd <= 4096 && n_embd % QK8_1_MMQ == 0);
    GGML_ASSERT(hc >= 1 && (hc * n_embd) % MATRIX_ROW_PADDING == 0);
    GGML_ASSERT(w_norm->ne[0] == n_embd && (w_norm->ne[1] == 1 || w_norm->ne[1] == hc));

    const bool w_norm_has_hc = w_norm->ne[1] == hc;
    const bool has_post      = hc_post != nullptr;
    const bool gated         = has_post && gate_scale_out != nullptr;

    const float * block_out_d = nullptr;
    const float * residual_d  = nullptr;
    const float * post_d      = nullptr;
    float *       res_hc_d    = nullptr;
    int64_t       sp0         = 1;
    int64_t       sp1         = hc;
    float         gate_in     = 1.0f;
    float         gate_out    = 1.0f;

    if (has_post) {
        const ggml_tensor * block_out = hc_post->src[0];
        const ggml_tensor * residual  = hc_post->src[1];
        const ggml_tensor * post      = gated
            ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
            : hc_post->src[2];

        GGML_ASSERT(hc_post->src[3] == nullptr);
        GGML_ASSERT(block_out->type == GGML_TYPE_F32 && ggml_is_contiguous(block_out));
        GGML_ASSERT(residual->type  == GGML_TYPE_F32 && ggml_is_contiguous(residual));
        GGML_ASSERT(post->type      == GGML_TYPE_F32 && post->nb[0] == sizeof(float));
        GGML_ASSERT(hc_post->type   == GGML_TYPE_F32 && ggml_is_contiguous(hc_post));

        block_out_d = (const float *) block_out->data;
        residual_d  = (const float *) residual->data;
        post_d      = (const float *) post->data;
        res_hc_d    = (float *)       hc_post->data;
        sp0         = (int64_t) (post->nb[0] / sizeof(float));
        sp1         = (int64_t) (post->nb[1] / sizeof(float));
        gate_in     = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in, 0) : 1.0f;
        gate_out    = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;
    }

    const int n_embd4    = (int) (n_embd / 4);
    const int vpt        = n_embd4 <= 512 ? 1 : 2;
    const int block_size = vpt == 1 ? n_embd4 : 512;

    const dim3 grid_dims((unsigned int) n_tokens, (unsigned int) hc, 1);
    const dim3 block_dims((unsigned int) block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());
    if (linear) {
        GGML_ASSERT(vpt == 1 && n_embd4 % 8 == 0);
        constexpr mmq_q8_1_ds_layout DS = MMQ_Q8_1_DS_LAYOUT_DS4; // unused
        auto kernel = !has_post ? dsv4_hc_post_rms_q8_1_f32<false, false, DS, 1, true> :
            gated ? dsv4_hc_post_rms_q8_1_f32<true, true, DS, 1, true> : dsv4_hc_post_rms_q8_1_f32<true, false, DS, 1, true>;
        ggml_cuda_kernel_launch(kernel, launch_params,
                (const float *) x_in->data, block_out_d, residual_d, post_d, (const float *) w_norm->data,
                res_hc_d, src1_q8_1, hc_scales,
                n_embd, hc, n_tokens, sp0, sp1, w_norm_has_hc, gate_in, gate_out, rms_eps);
        return;
    }

    const mmq_q8_1_ds_layout ds_layout = dsv4_hc_q8_1_ds_layout(type_w_down);

    if (has_post) {
        if (gated) {
            dsv4_hc_post_rms_q8_1_launch_ds<true, true>(
                    launch_params, vpt, ds_layout,
                    (const float *) x_in->data, block_out_d, residual_d, post_d, (const float *) w_norm->data,
                    res_hc_d, src1_q8_1, hc_scales,
                    n_embd, hc, n_tokens, sp0, sp1, w_norm_has_hc, gate_in, gate_out, rms_eps);
        } else {
            dsv4_hc_post_rms_q8_1_launch_ds<true, false>(
                    launch_params, vpt, ds_layout,
                    (const float *) x_in->data, block_out_d, residual_d, post_d, (const float *) w_norm->data,
                    res_hc_d, src1_q8_1, hc_scales,
                    n_embd, hc, n_tokens, sp0, sp1, w_norm_has_hc, gate_in, gate_out, rms_eps);
        }
    } else {
        dsv4_hc_post_rms_q8_1_launch_ds<false, false>(
                launch_params, vpt, ds_layout,
                (const float *) x_in->data, block_out_d, residual_d, post_d, (const float *) w_norm->data,
                res_hc_d, src1_q8_1, hc_scales,
                n_embd, hc, n_tokens, sp0, sp1, w_norm_has_hc, gate_in, gate_out, rms_eps);
    }
}

// Vectorized scale-on-the-fly gated DSV4_HC_PRE:
//   dst[i0, it] = scale * sum_{ih=0..hc-1} ((x[i0, ih, it] * hc_scales[it*hc + ih]) * w_norm[i0, ih]) * sigmoid(gate[i0, ih, it])
// scaled = false: x is normalized already (hc_scales and w_norm are unused), do_q8_1: also write dst as the q8_1 rows of quantize_q8_1 to vy
template <bool scaled, bool do_q8_1>
static __global__ void dsv4_hc_pre_scaled_f32(
        const float * __restrict__ x,
        const float * __restrict__ gate,
        const float * __restrict__ w_norm,
        const float * __restrict__ hc_scales,
        float * __restrict__ dst,
        const int64_t n_embd,
        const int64_t hc,
        const int64_t n_tokens,
        const bool    w_norm_has_hc,
        const float   scale,
        void * __restrict__ vy) {
    ggml_cuda_pdl_lc();

    const int64_t n_embd4 = n_embd / 4;
    const int64_t ir4     = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr4     = n_embd4 * n_tokens;

    if (ir4 >= nr4) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0_4 = ir4 % n_embd4;
    const int64_t it   = ir4 / n_embd4;

    const float4 w0 = w_norm_has_hc || !scaled ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : ((const float4 *) w_norm)[i0_4];

    float sx = 0.0f;
    float sy = 0.0f;
    float sz = 0.0f;
    float sw = 0.0f;

    for (int64_t ih = 0; ih < hc; ++ih) {
        const float   inv_rms = scaled ? hc_scales[it * hc + ih] : 1.0f;
        const int64_t row_off = (it * hc + ih) * n_embd;
        const float4  xv      = ((const float4 *) (x + row_off))[i0_4];
        const float4  gv      = ((const float4 *) (gate + row_off))[i0_4];
        const float4  wv      = w_norm_has_hc ? ((const float4 *) (w_norm + ih * n_embd))[i0_4] : w0;

        const float xnx = scaled ? (xv.x * inv_rms) * wv.x : xv.x;
        const float xny = scaled ? (xv.y * inv_rms) * wv.y : xv.y;
        const float xnz = scaled ? (xv.z * inv_rms) * wv.z : xv.z;
        const float xnw = scaled ? (xv.w * inv_rms) * wv.w : xv.w;

        sx += xnx * (1.0f / (1.0f + expf(-gv.x)));
        sy += xny * (1.0f / (1.0f + expf(-gv.y)));
        sz += xnz * (1.0f / (1.0f + expf(-gv.z)));
        sw += xnw * (1.0f / (1.0f + expf(-gv.w)));
    }

    const float4 r = make_float4(scale * sx, scale * sy, scale * sz, scale * sw);
    ((float4 *) (dst + it * n_embd))[i0_4] = r;
    if constexpr (do_q8_1) {
        // the grid has no lanes beyond the last block: 256 lanes per CUDA block, 8 per q8_1 block, n_embd4 % 8 == 0
        hc_q8_1_store4((block_q8_1 *) vy + it * (n_embd / QK8_1), i0_4, r, fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w))));
    }
}

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
// GGML_CUDA_HC_PRE_FINE=1 (default off): the kernel above with one value per thread. For the few tokens of a step the time of one thread counts, not the
// number of threads: four values with their gates of hc streams each are 16 exponentials and divisions in a row. Same expressions per value, same bits.
template <bool scaled, bool do_q8_1>
static __global__ void dsv4_hc_pre_fine_f32(
        const float * __restrict__ x,
        const float * __restrict__ gate,
        const float * __restrict__ w_norm,
        const float * __restrict__ hc_scales,
        float * __restrict__ dst,
        const int     n_embd,
        const int     hc,
        const int     n_tokens,
        const bool    w_norm_has_hc,
        const float   scale,
        void * __restrict__ vy) {
    ggml_cuda_pdl_lc();
    const int i = (int) (blockDim.x*blockIdx.x + threadIdx.x);
    // n_embd % QK8_1 == 0 with do_q8_1: the lanes of a warp are one q8_1 block, and either all or none of them are past the end
    if (i >= n_embd*n_tokens) {
        return;
    }
    const int it = i / n_embd;
    const int i0 = i - it*n_embd;
    ggml_cuda_pdl_sync();

    float s = 0.0f;
    for (int ih = 0; ih < hc; ++ih) {
        const int   k  = (it*hc + ih)*n_embd + i0;
        const float xv = x[k];
        const float xn = scaled ? (xv * hc_scales[it*hc + ih]) * w_norm[w_norm_has_hc ? ih*n_embd + i0 : i0] : xv;
        s += xn * (1.0f / (1.0f + expf(-gate[k])));
    }
    const float r = scale * s;
    dst[i] = r;

    if constexpr (do_q8_1) {
        const float  amax = warp_reduce_max<QK8_1>(fabsf(r));
        const float  d    = amax / 127.0f;
        const int8_t q    = amax == 0.0f ? 0 : roundf(r / d);
        const int    sum  = warp_reduce_sum<QK8_1>((int) q);
        block_q8_1 * b = (block_q8_1 *) vy + i / QK8_1;
        b->qs[i % QK8_1] = q;
        if (i % QK8_1 == 0) {
            b->ds = make_half2(d, d * sum);
        }
    }
}

// launches the fine kernel if it is enabled for this step
static bool dsv4_hc_pre_fine(ggml_backend_cuda_context & ctx, const float * x, const float * gate, const float * w_norm, const float * hc_scales, float * dst,
        const int64_t n_embd, const int64_t hc, const int64_t n_tokens, const bool w_norm_has_hc, const float scale, void * vy) {
    static const bool enabled = [] { const char * env = getenv("GGML_CUDA_HC_PRE_FINE"); return env != nullptr && atoi(env) != 0; }();
    if (!enabled || n_tokens > 8 || n_embd % QK8_1 != 0) {
        return false;
    }
    constexpr int block_size = 256;
    const ggml_cuda_kernel_launch_params launch_params(dim3((unsigned int) ((n_embd*n_tokens + block_size - 1) / block_size), 1, 1), dim3(block_size, 1, 1), 0, ctx.stream());
    auto kernel = w_norm != nullptr ? (vy != nullptr ? dsv4_hc_pre_fine_f32<true, true>  : dsv4_hc_pre_fine_f32<true, false>)
                                    : (vy != nullptr ? dsv4_hc_pre_fine_f32<false, true> : dsv4_hc_pre_fine_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params, x, gate, w_norm, hc_scales, dst, (int) n_embd, (int) hc, (int) n_tokens, w_norm_has_hc, scale, vy);
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: hyper-connection read of %lld tokens with one value per thread (GGML_CUDA_HC_PRE_FINE=1)\n", __func__, (long long) n_tokens);
    }
    return true;
}
// SPDX-SnippetEnd

void ggml_cuda_op_dsv4_hc_pre_scaled(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x_in,
        const ggml_tensor * gate,
        const ggml_tensor * w_norm,
        const float * hc_scales,
        ggml_tensor * dst) {
    GGML_ASSERT(x_in->type   == GGML_TYPE_F32 && ggml_is_contiguous(x_in));
    GGML_ASSERT(gate->type   == GGML_TYPE_F32 && ggml_is_contiguous(gate));
    GGML_ASSERT(w_norm->type == GGML_TYPE_F32 && ggml_is_contiguous(w_norm));
    GGML_ASSERT(dst->type    == GGML_TYPE_F32 && ggml_is_contiguous(dst));

    const int64_t n_embd   = x_in->ne[0];
    const int64_t hc       = x_in->ne[1];
    const int64_t n_tokens = x_in->ne[2];
    const float   scale    = ggml_get_op_params_f32(dst, 0);

    GGML_ASSERT(n_embd % 4 == 0);
    GGML_ASSERT(ggml_get_op_params_i32(dst, 1) != 0);
    GGML_ASSERT(w_norm->ne[0] == n_embd && (w_norm->ne[1] == 1 || w_norm->ne[1] == hc));

    const bool w_norm_has_hc = w_norm->ne[1] == hc;

    const int     block_size = 256;
    const int64_t nr4        = (n_embd / 4) * n_tokens;
    const dim3    block_dims(block_size, 1, 1);
    const dim3    grid_dims((unsigned int) ((nr4 + block_size - 1) / block_size), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());

    void * vy = ggml_cuda_q8_1_once_put(ctx, dst);
    if (dsv4_hc_pre_fine(ctx, (const float *) x_in->data, (const float *) gate->data, (const float *) w_norm->data, hc_scales, (float *) dst->data,
            n_embd, hc, n_tokens, w_norm_has_hc, scale, vy)) {
        return;
    }
    auto kernel = vy != nullptr ? dsv4_hc_pre_scaled_f32<true, true> : dsv4_hc_pre_scaled_f32<true, false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x_in->data, (const float *) gate->data, (const float *) w_norm->data,
            hc_scales, (float *) dst->data,
            n_embd, hc, n_tokens, w_norm_has_hc, scale, vy);
}

// GGML_CUDA_Q8_1_ONCE: a gated DSV4_HC_PRE that also writes the q8_1 rows of its output
static bool dsv4_hc_pre_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * gate = dst->src[1];
    if (ggml_get_op_params_i32(dst, 1) == 0 || x->ne[3] != 1 || !ggml_are_same_shape(x, gate)) {
        return false;
    }
    for (const ggml_tensor * t : { x, gate, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || (uintptr_t) t->data % 16 != 0) {
            return false;
        }
    }
    void * vy = ggml_cuda_q8_1_once_put(ctx, dst);
    if (vy == nullptr) {
        return false;
    }
    if (dsv4_hc_pre_fine(ctx, (const float *) x->data, (const float *) gate->data, nullptr, nullptr, (float *) dst->data,
            x->ne[0], x->ne[1], x->ne[2], false, ggml_get_op_params_f32(dst, 0), vy)) {
        return true;
    }
    const int     block_size = 256;
    const int64_t nr4        = (x->ne[0] / 4) * x->ne[2];
    const ggml_cuda_kernel_launch_params launch_params(dim3((unsigned int) ((nr4 + block_size - 1) / block_size), 1, 1), dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(dsv4_hc_pre_scaled_f32<false, true>, launch_params,
            (const float *) x->data, (const float *) gate->data, (const float *) nullptr, (const float *) nullptr, (float *) dst->data,
            x->ne[0], x->ne[1], x->ne[2], false, ggml_get_op_params_f32(dst, 0), vy);
    return true;
}
