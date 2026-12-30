// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "common-context.cuh"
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

// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);
