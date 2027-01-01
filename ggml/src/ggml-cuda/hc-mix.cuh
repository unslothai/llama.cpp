// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "common.cuh"
#include "common-context.cuh"
#include "ggml-backend-impl.h"

// The qwen4exp hyper-connection mixer of a decode step in one cooperative launch (Qwen4-35B-A3B shape only).
// Not bit-identical to the unfused graph: the f32 summation order inside the two dot products differs.

#define GGML_CUDA_HC_MIX_MAX_T 4

struct ggml_cuda_hc_mix_args {
    const float * x;
    int64_t       sx1;
    int64_t       sx2;
    const float * w_norm;
    float         eps;
    const char  * w_down;
    const char  * w_up;
    int           n_inj;
    float         lo_scale;
    float         lo_bias;
    float         pre_scale;
    float       * xn;
    float       * inj;
    int64_t       inj_s1;
    float       * mixed;
    float       * part;
    // optional: the previous block's DSV4_HC_POST, x = bo*w + residual with w = post_out*sigmoid(post_in*post_w)
    const float * post_bo;
    int64_t       sbo1;
    const float * post_r;
    int64_t       sr1;
    int64_t       sr2;
    const float * post_w;
    int64_t       spw1;
    float         post_in;
    float         post_out;
    float       * x_out;
    ggml_type     up_type;   // Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS (one 256-wide super-block per up row), F16 or BF16
    bool          up_f32;    // the activations of the up weight stay in F32 (always with F16 and BF16), else they are rounded to q8_1
    int           grid;
    int           da;
    int           db;
    size_t        smem;
};

// GGML_CUDA_HC_MIX: default on for NVIDIA Ampere / Ada with at least 80 SMs, =1 forces it on, =0 off
bool ggml_cuda_hc_mix_enabled(int device);

bool ggml_cuda_hc_mix_plan(int device, int64_t n_embd, int64_t hc, int64_t n_lo, int n_inj, int T, ggml_cuda_hc_mix_args & a);

void ggml_cuda_hc_mix_launch(ggml_backend_cuda_context & ctx, ggml_cuda_hc_mix_args & a, int T);

// returns the number of nodes to skip after i, 0 = not fused
int ggml_cuda_try_fuse_hc_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

void ggml_cuda_hc_mix_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);
