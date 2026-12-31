// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml.h"
#include "topk-moe.cuh"
#include "common-math.cuh"

#include <cmath>
#include <climits>
#include <initializer_list>
#include <mutex>
#include <unordered_map>

// Kernel config struct - passed by value to CUDA kernel
struct topk_moe_config {
    bool  use_sigmoid;
    bool  use_sqrt_softplus;
    bool  with_norm;
    bool  delayed_softmax;
    int   n_groups;
    int   n_group_used;
    float norm_bias;
};

// Warp-local softmax used for both the pre-top-k logits and the post-top-k delayed path.
template <int experts_per_thread, bool use_limit>
__device__ void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = max(max_val, vals[i]);
        }
    }

    max_val = warp_reduce_max<warp_size>(max_val);

    float sum = 0.f;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = expf(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }

    sum = warp_reduce_sum<warp_size>(sum);

    const float inv_sum = 1.0f / sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sigmoid_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? 1.f / (1.f + expf(-vals[i])) : -INFINITY;
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sqrt_softplus_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? sqrtf(vals[i] > 20.0f ? vals[i] : log1pf(expf(vals[i]))) : -INFINITY;
    }
}

// Set -inf for experts outside the top n_group_used groups. Group score is the sum of its top-2 experts (DeepSeek V3).
template <int n_experts, int experts_per_thread>
__device__ void group_mask_warp_inplace(float (&vals)[experts_per_thread], const int n_groups, const int n_group_used, const int lane) {
    const int n_per_group = n_experts / n_groups;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    float score = -INFINITY; // lane g holds the score of group g
    for (int g = 0; g < n_groups; g++) {
        float top1 = -INFINITY;
        float top2 = -INFINITY;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            if ((i * warp_size + lane) / n_per_group == g) {
                top2 = fmaxf(top2, fminf(top1, vals[i]));
                top1 = fmaxf(top1, vals[i]);
            }
        }
#pragma unroll
        for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
            const float o1 = ggml_cuda_shfl_xor(top1, offset, warp_size);
            const float o2 = ggml_cuda_shfl_xor(top2, offset, warp_size);
            top2 = fmaxf(fminf(top1, o1), fmaxf(top2, o2));
            top1 = fmaxf(top1, o1);
        }
        if (lane == g) {
            score = top1 + top2;
        }
    }

    // rank of each group, lower index wins ties
    int rank = 0;
    for (int g = 0; g < n_groups; g++) {
        const float other = ggml_cuda_shfl(score, g, warp_size);
        rank += other > score || (other == score && g < lane);
    }
    const auto keep = ggml_cuda_ballot(lane < n_groups && rank < n_group_used);

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int g = (i * warp_size + lane) / n_per_group;
        if (g >= n_groups || !((keep >> g) & 1)) {
            vals[i] = -INFINITY;
        }
    }
}

static __device__ constexpr int calc_experts_per_thread(int n_experts, int warp_size)
{
    if(n_experts <= warp_size) {
        return 1;
    }
    if(n_experts % warp_size == 0) {
        return n_experts / warp_size;
    }
    return n_experts / warp_size + 1;
}

/*
    This kernel does the following:
    1. optionally softmax over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights or apply softmax over the selected logits

    It is intended as fusion of softmax->top-k->get_rows pipeline for MoE models
*/
// One warp selects the experts of one row. Shared by topk_moe_cuda and router_topk_moe_cuda so both run the same code.
// block_sync: the whole block waits after reading the logits (rows of one block can alias); otherwise only this warp.
// T_logits is const volatile float when the logits were written by other blocks of the same grid.
template <int n_experts, bool has_bias, bool block_sync, typename T_logits>
static __device__ __forceinline__ void topk_moe_row(T_logits *            logits,
                                                    float *               weights,
                                                    int32_t *             ids,
                                                    const float *         bias,
                                                    const int             n_expert_used,
                                                    const float           clamp_val,
                                                    const float           scale_val,
                                                    const topk_moe_config config,
                                                    const int             lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);

    float wt[experts_per_thread];

    // Initialize all slots to -INFINITY
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < n_experts; i += warp_size) {
        const int expert  = i + lane;
        wt[i / warp_size] = (n_experts % warp_size == 0 || expert < n_experts) ? logits[expert] : -INFINITY;
    }

    // Weights and IDs can alias logits, so wait until every row in the block reads its logits.
    if constexpr (block_sync) {
        __syncthreads();
    } else {
        ggml_cuda_syncwarp();
    }

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
           sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
        } else if (config.use_sqrt_softplus) {
           sqrt_softplus_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
        } else {
           softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, lane);
        }
    }

    // Sanitize NaN to -FLT_MAX so the iterative argmax produces unique expert IDs.
    // NaN comparisons always return false, which would cause the same expert to be
    // selected repeatedly. -FLT_MAX compares normally and is still excluded by the
    // -INFINITY sentinel used after each selection round.
    // More relevant for the cuBLAS path. See https://github.com/ggml-org/llama.cpp/issues/19659
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    // selection_wt is only needed when bias is present (selection uses wt + bias)
    // when no bias, we use wt directly for both selection and weight values
    [[maybe_unused]] float selection_wt[has_bias ? experts_per_thread : 1];

    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            selection_wt[i] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < n_experts; i += warp_size) {
            const int expert = i + lane;
            selection_wt[i / warp_size] =
                (n_experts % warp_size == 0 || expert < n_experts) ? wt[i / warp_size] + bias[expert] : -INFINITY;
            if (__isnanf(selection_wt[i / warp_size])) {
                selection_wt[i / warp_size] = -FLT_MAX;
            }
        }
    }

    // without bias, masking wt is safe: the matcher ensures the kept groups hold all used experts
    if (config.n_groups > 0) {
        if constexpr (has_bias) {
            group_mask_warp_inplace<n_experts>(selection_wt, config.n_groups, config.n_group_used, lane);
        } else {
            group_mask_warp_inplace<n_experts>(wt, config.n_groups, config.n_group_used, lane);
        }
    }

    //at this point, each thread holds either a portion of the softmax distribution
    //or the raw logits. We do the argmax reduce over n_expert_used, each time marking
    //the expert weight as -inf to exclude from the next iteration

    float wt_sum = 0.f;

    float output_weights[experts_per_thread];

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }

    ggml_cuda_pdl_lc();
    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = wt[0];
        int   max_expert = lane;

        if constexpr (has_bias) {
            float max_val_s = selection_wt[0];

#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = lane + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && selection_wt[i] > max_val_s) {
                    max_val    = wt[i];
                    max_val_s  = selection_wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const float val_s  = ggml_cuda_shfl_xor(max_val_s, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                    max_val    = val;
                    max_val_s  = val_s;
                    max_expert = expert;
                }
            }

            if ((max_expert & (warp_size - 1)) == lane) {
                selection_wt[max_expert / warp_size] = -INFINITY;
            }
        } else {
#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = lane + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }

            if ((max_expert & (warp_size - 1)) == lane) {
                wt[max_expert / warp_size] = -INFINITY;
            }
        }

        if ((k & (warp_size - 1)) == lane) {
            output_weights[k / warp_size] = max_val;
        }

        if ((max_expert & (warp_size - 1)) == lane) {
            ids[k] = max_expert;
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
    }

    if (config.with_norm) {
        wt_sum              = warp_reduce_sum<warp_size>(wt_sum);
        wt_sum              = max(wt_sum, clamp_val) + config.norm_bias;
        const float inv_sum = 1.0f / wt_sum;

        for (int i = 0; i < experts_per_thread; i++) {
            output_weights[i] *= inv_sum;
        }
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, lane);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * warp_size + lane;
        if (idx < n_expert_used) {
            weights[idx] = output_weights[i] * scale_val;
        }
    }
}

template <int n_experts, bool has_bias>
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * ggml_cuda_get_physical_warp_size(), 1)
__global__ void topk_moe_cuda(const float *         logits,
                              float *               weights,
                              int32_t *             ids,
                              float *               bias,
                              const int             n_rows,
                              const int             n_expert_used,
                              const float           clamp_val,
                              const float           scale_val,
                              const topk_moe_config config) {
#if defined(GGML_USE_MUSA)
    // MUSA: every warp of a partially filled block must reach the barrier below.
    const int row = MIN(blockIdx.x * blockDim.y + threadIdx.y, n_rows - 1);
#else
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
#endif // defined(GGML_USE_MUSA)
    if (row >= n_rows) {
        return;
    }

    topk_moe_row<n_experts, has_bias, true>(logits + n_experts * row, weights + n_expert_used * row, ids + n_experts * row,
                                            bias, n_expert_used, clamp_val, scale_val, config, threadIdx.x);
}

template<bool has_bias>
static void launch_topk_moe_cuda(ggml_backend_cuda_context & ctx,
                                 const float *               logits,
                                 float *                     weights,
                                 int32_t *                   ids,
                                 float *                     bias,
                                 const int                   n_rows,
                                 const int                   n_expert,
                                 const int                   n_expert_used,
                                 const float                 clamp_val,
                                 const float                 scale_val,
                                 const topk_moe_config       config) {
    GGML_ASSERT(!(config.with_norm && config.delayed_softmax) &&
                "delayed softmax is not supported with weight normalization");
    const int    rows_per_block = TOPK_MOE_ROWS_PER_BLOCK;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    dim3         grid_dims((n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    dim3         block_dims(warp_size, rows_per_block, 1);
    cudaStream_t stream = ctx.stream();
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    switch (n_expert) {
        case 1:
            ggml_cuda_kernel_launch(topk_moe_cuda<1, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 2:
            ggml_cuda_kernel_launch(topk_moe_cuda<2, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 4:
            ggml_cuda_kernel_launch(topk_moe_cuda<4, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 8:
            ggml_cuda_kernel_launch(topk_moe_cuda<8, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 16:
            ggml_cuda_kernel_launch(topk_moe_cuda<16, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 32:
            ggml_cuda_kernel_launch(topk_moe_cuda<32, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 64:
            ggml_cuda_kernel_launch(topk_moe_cuda<64, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 128:
            ggml_cuda_kernel_launch(topk_moe_cuda<128, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 256:
            ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 288: // StepFun 3.7
            ggml_cuda_kernel_launch(topk_moe_cuda<288, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 384: // DeepSeek V4.1
            ggml_cuda_kernel_launch(topk_moe_cuda<384, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 512:
            ggml_cuda_kernel_launch(topk_moe_cuda<512, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 576:
            ggml_cuda_kernel_launch(topk_moe_cuda<576, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
    }
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             denom,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    const int n_experts = logits->ne[0];
    const int n_rows    = logits->ne[1];

    const float * logits_d  = (const float *) logits->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    float *       bias_d    = bias ? (float *) bias->data : nullptr;

    float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const int n_expert_used = weights->ne[1];

    const bool with_norm = denom != nullptr;

    // the sum is clamped from below (CLAMP) or gets an additive bias (SCALE with scale 1)
    float clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        clamp_val = ggml_get_op_params_f32(denom, 0);
    }

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = with_norm;
    config.delayed_softmax   = args.delayed_softmax;
    config.n_groups          = args.n_groups;
    config.n_group_used      = args.n_group_used;
    config.norm_bias         = norm_bias;

    if (bias) {
        launch_topk_moe_cuda<true>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    } else {
        launch_topk_moe_cuda<false>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    }
}

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids) {
    // must match an instantiation of launch_topk_moe_cuda: a power of 2 up to 512,
    // or one of the non-power-of-2 expert counts of supported models
    const int n_expert = ids->nb[1] / ids->nb[0];
    if (((n_expert & (n_expert - 1)) != 0 || n_expert > 512) && n_expert != 288 && n_expert != 384 && n_expert != 576) {
        return false;
    }

    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(logits)) {
        return false;
    }

    // the fused kernel reads and writes F32 only
    if (weights->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32) {
        return false;
    }

    if (gating_op->op == GGML_OP_SOFT_MAX) {
        const ggml_tensor * softmax  = gating_op;
        float               scale    = 1.0f;
        float               max_bias = 0.0f;

        memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
        memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));

        if (!ggml_is_contiguous(softmax->src[0])) {
            return false;
        }

        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }

        // don't fuse when masks or sinks are present
        if (softmax->src[1] || softmax->src[2]) {
            return false;
        }
    } else if (gating_op->op == GGML_OP_UNARY) {
        ggml_unary_op op = ggml_get_unary_op(gating_op);

        if (op != GGML_UNARY_OP_SIGMOID && op != GGML_UNARY_OP_SOFTPLUS) {
            return false;
        }
    }

    return true;
}

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
// ---------------------------------------------------------------------------------------------------------------------
// Router MUL_MAT (F32 weight, one token) + topk-moe in one launch.
//
// Block r computes logit r exactly as mul_mat_vec_f<float, float, 1, block_size> does for this shape (same loads, same
// per-thread FMA chain, same warp + shared memory reduction), writes it to the MUL_MAT dst, and takes a ticket. The last
// block to finish runs topk_moe_row on all logits, so the result is the same as the MMVF launch + topk_moe_cuda launch.
// ---------------------------------------------------------------------------------------------------------------------

// Ticket counters, one per (context slot, stream). __device__ globals start at zero on every device, and the last block
// resets its counter, so the counters are zero between launches (CUDA graph replays included).
#define ROUTER_TOPK_MOE_N_SLOTS 64
static __device__ unsigned int router_topk_moe_tickets[ROUTER_TOPK_MOE_N_SLOTS * GGML_CUDA_MAX_STREAMS];

template <int n_experts, bool has_bias, int block_size>
__launch_bounds__(block_size, 1)
__global__ void router_topk_moe_cuda(const float *         x,
                                     const float *         y,
                                     float *               logits,
                                     float *               weights,
                                     int32_t *             ids,
                                     const float *         bias,
                                     const int             ticket_idx,
                                     const int             ncols2,
                                     const int             stride_row,
                                     const int             n_expert_used,
                                     const float           clamp_val,
                                     const float           scale_val,
                                     const topk_moe_config config) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(block_size % warp_size == 0, "block_size must be a multiple of the warp size");

    if (blockIdx.x >= n_experts) { return; } // idle extra blocks (cliff workaround)
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ float buf_iw[warp_size];
    __shared__ int   is_last;

    ggml_cuda_pdl_sync();

    // --- logits[row]: the mul_mat_vec_f<float, float, ncols_dst = 1> arithmetic ---
    if (block_size > warp_size) {
        if (tid < warp_size) {
            buf_iw[tid] = 0.0f;
        }
        __syncthreads();
    }

    float sumf = 0.0f;
    {
        const float2 * x2 = (const float2 *) (x + int64_t(row)*stride_row);
        const float2 * y2 = (const float2 *) y;
        for (int col2 = tid; col2 < ncols2; col2 += block_size) {
            const float2 tmpx = x2[col2];
            const float2 tmpy = y2[col2];
            ggml_cuda_mad(sumf, tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf, tmpx.y, tmpy.y);
        }
    }

    sumf = warp_reduce_sum<warp_size, true>(sumf);

    if (block_size > warp_size) {
        if (tid % warp_size == 0) {
            buf_iw[tid/warp_size] = sumf;
        }
        __syncthreads();
        if (tid < warp_size) {
            sumf = buf_iw[tid];
            sumf = warp_reduce_sum<warp_size, true>(sumf);
        }
        __syncthreads();
    }

    // --- publish the logit, the last block runs the top-k ---
    if (tid == 0) {
        logits[row] = sumf;
        __threadfence(); // the logit is visible to every block before the ticket is
        const unsigned int ticket = atomicAdd(&router_topk_moe_tickets[ticket_idx], 1u);
        is_last = ticket == n_experts - 1;
    }
    __syncthreads();

    if (!is_last || tid >= warp_size) {
        return;
    }

    __threadfence(); // order the logit reads below after the ticket
    if (tid == 0) {
        atomicExch(&router_topk_moe_tickets[ticket_idx], 0u); // ready for the next launch / graph replay
    }

    // volatile: the logits come from other blocks of this grid, bypass any stale L1 line
    topk_moe_row<n_experts, has_bias, false>((const volatile float *) logits, weights, ids, bias, n_expert_used,
                                             clamp_val, scale_val, config, tid);
}

// MMVF block size for an ncols-wide F32 row: the same choice as launch_mul_mat_vec_f_cuda (mmvf.cu)
static int router_topk_moe_mmvf_block_size(const int64_t ncols, const int device) {
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const int cc        = ggml_cuda_info().devices[device].cc;

    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
    int64_t max_block_size  = 256;
    if (cc > GGML_CUDA_CC_OFFSET_AMD && cc < GGML_CUDA_CC_RDNA1) {
        max_block_size = 128;
    }
    for (int64_t block_size = 2*warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }
    return (int) block_size_best;
}

static bool router_topk_moe_n_expert_ok(const int64_t n_expert) {
    return n_expert == 64 || n_expert == 128 || n_expert == 256 || n_expert == 512;
}

bool ggml_cuda_router_topk_moe_supported(const ggml_tensor * mm, const int device) {
    if (mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];

    // first version: F32 router weight, one token, one matrix
    if (src0 == nullptr || src1 == nullptr || src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (!router_topk_moe_n_expert_ok(src0->ne[1]) || mm->ne[0] != src0->ne[1] || !ggml_is_contiguous(mm)) {
        return false;
    }
    if (src0->ne[0] % 2 != 0 || src0->nb[0] != sizeof(float) || (src0->nb[1] / sizeof(float)) % 2 != 0 ||
            src0->nb[1] % sizeof(float) != 0 || src0->nb[1] / sizeof(float) > INT_MAX || src0->ne[0] / 2 > INT_MAX ||
            !ggml_is_contiguous(src1) || (uintptr_t) src0->data % (2*sizeof(float)) != 0 ||
            (uintptr_t) src1->data % (2*sizeof(float)) != 0) {
        return false;
    }

    // the weight must live whole on this device (no row split across GPUs), the activations and the logits too
    const ggml_backend_buffer_type_t buft = ggml_backend_cuda_buffer_type(device);
    if (src0->view_src != nullptr || src0->buffer == nullptr || ggml_backend_buffer_get_type(src0->buffer) != buft ||
            src1->buffer == nullptr || ggml_backend_buffer_get_type(src1->buffer) != buft ||
            mm->buffer == nullptr || ggml_backend_buffer_get_type(mm->buffer) != buft) {
        return false;
    }

    const int bs = router_topk_moe_mmvf_block_size(src0->ne[0], device);
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    return (bs == 128 || bs == 256) && bs % warp_size == 0;
}

template <bool has_bias, int block_size>
static void launch_router_topk_moe_cuda(const ggml_cuda_kernel_launch_params & launch_params, const int n_expert,
                                        const float * x, const float * y, float * logits, float * weights, int32_t * ids,
                                        const float * bias, const int ticket_idx, const int ncols2, const int stride_row,
                                        const int n_expert_used, const float clamp_val, const float scale_val,
                                        const topk_moe_config config) {
    switch (n_expert) {
        case 64:
            ggml_cuda_kernel_launch(router_topk_moe_cuda<64, has_bias, block_size>, launch_params,
                x, y, logits, weights, ids, bias, ticket_idx, ncols2, stride_row, n_expert_used, clamp_val, scale_val, config);
            break;
        case 128:
            ggml_cuda_kernel_launch(router_topk_moe_cuda<128, has_bias, block_size>, launch_params,
                x, y, logits, weights, ids, bias, ticket_idx, ncols2, stride_row, n_expert_used, clamp_val, scale_val, config);
            break;
        case 256:
            ggml_cuda_kernel_launch(router_topk_moe_cuda<256, has_bias, block_size>, launch_params,
                x, y, logits, weights, ids, bias, ticket_idx, ncols2, stride_row, n_expert_used, clamp_val, scale_val, config);
            break;
        case 512:
            ggml_cuda_kernel_launch(router_topk_moe_cuda<512, has_bias, block_size>, launch_params,
                x, y, logits, weights, ids, bias, ticket_idx, ncols2, stride_row, n_expert_used, clamp_val, scale_val, config);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// one ticket slot per backend context; a context runs one router launch per stream at a time
static int router_topk_moe_ctx_slot(const ggml_backend_cuda_context * ctx) {
    static std::mutex                                                mutex;
    static std::unordered_map<const ggml_backend_cuda_context *, int> slots;
    static int                                                       next_slot = 0;

    std::lock_guard<std::mutex> lock(mutex);
    const auto it = slots.find(ctx);
    if (it != slots.end()) {
        return it->second;
    }
    const int slot = next_slot++ % ROUTER_TOPK_MOE_N_SLOTS;
    slots.emplace(ctx, slot);
    return slot;
}

void ggml_cuda_op_router_topk_moe(ggml_backend_cuda_context &     ctx,
                                  const ggml_tensor *             mm,
                                  ggml_tensor *                   weights,
                                  ggml_tensor *                   ids,
                                  const ggml_tensor *             denom,
                                  const ggml_tensor *             scale,
                                  const ggml_tensor *             bias,
                                  const ggml_cuda_topk_moe_args & args) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];

    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);
    GGML_ASSERT(!args.delayed_softmax);

    const int n_expert      = src0->ne[1];
    const int n_expert_used = weights->ne[1];
    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_expert);

    const int device     = ctx.device;
    const int block_size = router_topk_moe_mmvf_block_size(src0->ne[0], device);
    GGML_ASSERT(ctx.curr_stream_no >= 0 && ctx.curr_stream_no < GGML_CUDA_MAX_STREAMS);
    const int ticket_idx = router_topk_moe_ctx_slot(&ctx) * GGML_CUDA_MAX_STREAMS + ctx.curr_stream_no;

    float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    float clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        clamp_val = ggml_get_op_params_f32(denom, 0);
    }

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = denom != nullptr;
    config.delayed_softmax   = false;
    config.n_groups          = args.n_groups;
    config.n_group_used      = args.n_group_used;
    config.norm_bias         = norm_bias;

    const float * x_d      = (const float *) src0->data;
    const float * y_d      = (const float *) src1->data;
    float *       logits_d = (float *) mm->data;
    float *       w_d      = (float *) weights->data;
    int32_t *     ids_d    = (int32_t *) ids->data;
    const float * bias_d   = bias ? (const float *) bias->data : nullptr;

    const int ncols2     = src0->ne[0] / 2;
    const int stride_row = src0->nb[1] / sizeof(float);

    const ggml_cuda_kernel_launch_params launch_params(dim3(n_expert + 8, 1, 1), dim3(block_size, 1, 1), 0, ctx.stream());

#define ROUTER_TOPK_MOE_LAUNCH(HB, BS) \
    launch_router_topk_moe_cuda<HB, BS>(launch_params, n_expert, x_d, y_d, logits_d, w_d, ids_d, bias_d, ticket_idx, ncols2, \
                                        stride_row, n_expert_used, clamp_val, scale_val, config)
    if (block_size == 256) {
        if (bias) { ROUTER_TOPK_MOE_LAUNCH(true, 256); } else { ROUTER_TOPK_MOE_LAUNCH(false, 256); }
    } else if (block_size == 128) {
        if (bias) { ROUTER_TOPK_MOE_LAUNCH(true, 128); } else { ROUTER_TOPK_MOE_LAUNCH(false, 128); }
    } else {
        GGML_ABORT("fatal error");
    }
#undef ROUTER_TOPK_MOE_LAUNCH
}
// SPDX-SnippetEnd
