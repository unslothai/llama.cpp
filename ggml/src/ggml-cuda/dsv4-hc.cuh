// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-context.cuh"
#include "mm.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// weights_scale: the SCALE node of a fused MUL -> ADD -> SIGMOID -> SCALE chain feeding src[1]
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale = nullptr);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);

// fused prompt Hyper-Connection prologue:
//   optional [SCALE ->] SIGMOID -> SCALE -> DSV4_HC_POST (comb == nullptr)
//   + RMS_NORM + MUL(w_norm) + quantize_mmq_q8_1(src1_q8_1), writing per-(ih, it) inv_rms to hc_scales.
void ggml_cuda_op_dsv4_hc_post_rms_q8_1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x_in,
        const ggml_tensor * w_norm,
        ggml_tensor * hc_post,
        const ggml_tensor * gate_scale_in,
        const ggml_tensor * gate_scale_out,
        float rms_eps,
        ggml_type type_w_down,
        void * src1_q8_1,
        float * hc_scales);

// fused prompt Hyper-Connection epilogue:
//   DSV4_HC_PRE (gated) reading unnormalized x_in directly and scaling on the fly with hc_scales[it*hc + ih] * w_norm.
void ggml_cuda_op_dsv4_hc_pre_scaled(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x_in,
        const ggml_tensor * gate,
        const ggml_tensor * w_norm,
        const float * hc_scales,
        ggml_tensor * dst);

// the size of the q8_1 MMQ copy of src1 for the matmul dst = src0*src1, as ggml_cuda_mul_mat_q allocates it
size_t ggml_cuda_mul_mat_q_src1_q8_1_size(int device, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

// ggml_cuda_mul_mat_q with src1 already quantized to q8_1 MMQ blocks in src1_q8_1_ext (nullptr: quantize src1 as usual)
void ggml_cuda_mul_mat_q_ext(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, const char * src1_q8_1_ext);
