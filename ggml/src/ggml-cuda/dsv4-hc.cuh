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

// The qwen4exp hyper-connection mixer of a decode step as two kernels on GPUs with thread block clusters (Hopper and newer):
// RMS_NORM -> MUL(norm) -> MUL_MAT(down|inject) -> SCALE -> SILU(down rows) -> MUL_MAT(up) -> DSV4_HC_PRE(gated).
// Not bit-identical to the unfused graph: the activations of both projections stay in f32 instead of q8_1.
// GGML_CUDA_DISABLE_HC_MIX_FUSION=1 turns it off. Single GPU only unless GGML_CUDA_HC_MIX_MULTI_GPU=1.
// Default on for compute capability 12.0 only; GGML_CUDA_HC_MIX_ARCHS=all also enables it on sm_90, sm_100 and sm_121.

// weight ranges that each block of the up kernel prefetches into L2 once it is done, while DRAM is otherwise idle
static constexpr int HC_MIX2_PREFETCH_MAX = 4;
struct hc_mix2_prefetch {
    const char * ptr[HC_MIX2_PREFETCH_MAX];
    int64_t      size[HC_MIX2_PREFETCH_MAX];
};

bool ggml_cuda_hc_mix2_supported(int device, int64_t n_embd, int64_t hc, int64_t n_lo, int64_t n_tokens);

// Q8_0, and with GGML_CUDA_HC_MIX_UP_TYPES unset or != 0 also Q6_K, Q5_K, Q4_K and IQ4_XS (up weight only)
bool ggml_cuda_hc_mix2_up_type_ok(ggml_type type);

void ggml_cuda_op_hc_mix2(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * mul,
        const ggml_tensor * mm_down, ggml_tensor * scale, const ggml_tensor * mm_up, ggml_tensor * pre, const hc_mix2_prefetch & pf);

#if defined(GGML_USE_HIP)
// ggml_cuda_op_hc_mix2 with the DSV4_HC_POST in front of it: hc_post = residual + block_out*(gated: gate_out*sigmoid(gate_in*post)). hc_post must
// not share memory with its sources, scale may (it is written when they are no longer read).
void ggml_hip_op_hc_post_mix2(ggml_backend_cuda_context & ctx, ggml_tensor * hc_post, const ggml_tensor * gate_scale_in,
        const ggml_tensor * gate_scale_out, const ggml_tensor * post, const ggml_tensor * rms, const ggml_tensor * w_norm,
        const ggml_tensor * mm_down, ggml_tensor * scale, const ggml_tensor * mm_up, ggml_tensor * pre);
#endif // defined(GGML_USE_HIP)

// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);

// fused prompt Hyper-Connection prologue:
//   optional [SCALE ->] SIGMOID -> SCALE -> DSV4_HC_POST (comb == nullptr)
//   + RMS_NORM + MUL(w_norm) + quantize_mmq_q8_1(src1_q8_1), writing per-(ih, it) inv_rms to hc_scales.
// linear: src1_q8_1 gets the rows of quantize_q8_1 for mul_mat_vec_q instead (n_embd <= 2048).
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
        float * hc_scales,
        bool linear = false);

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
