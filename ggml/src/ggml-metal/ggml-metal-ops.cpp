// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "ggml-metal-ops.h"

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-fa-hot.h"
#include "ggml-backend-impl.h"

#include "ggml-metal-impl.h"
#include "ggml-metal-common.h"
#include "ggml-metal-device.h"
#include "ggml-metal-fusion.h"
#include "ggml-metal-tuning.h"

#include <atomic>
#include <cassert>
#include <algorithm>
#include <limits>
#include <cmath>

// threadgroups needed to fill the GPU
// TODO: dedup
static constexpr int64_t GGML_METAL_MIN_THREADGROUPS = 128;

static ggml_metal_buffer_id ggml_metal_get_buffer_id(const ggml_tensor * t) {
    if (!t) {
        return { nullptr, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t) buffer->context;

    return ggml_metal_buffer_get_id(ctx, t);
}

struct ggml_metal_op {
    ggml_metal_op(
        ggml_metal_device_t dev,
        ggml_metal_cmd_buf_t cmd_buf,
        ggml_cgraph * gf,
        ggml_metal_fusion_info * finfo,
        int  idx_start,
        int  idx_end,
        bool use_concurrency,
        bool use_capture,
        int  debug_graph) {
        this->dev             = dev;
        this->lib             = ggml_metal_device_get_library(dev);
        this->enc             = ggml_metal_encoder_init(cmd_buf, use_concurrency);
        this->mem_ranges      = ggml_mem_ranges_init(debug_graph);
        this->finfo           = finfo;
        this->idx_start       = idx_start;
        this->idx_end         = idx_end;
        this->use_concurrency = use_concurrency;
        this->use_capture     = use_capture;
        this->debug_graph     = debug_graph;
        this->gf              = gf;

        idxs.reserve(gf->n_nodes);

        // filter empty nodes
        // TODO: this can be removed when the allocator starts filtering them earlier
        //       https://github.com/ggml-org/llama.cpp/pull/16130#issuecomment-3327905830
        for (int i = idx_start; i < idx_end; i++) {
            if (!ggml_op_is_empty(gf->nodes[i]->op) && !ggml_is_empty(gf->nodes[i])) {
                idxs.push_back(i);
            }
        }
    }

    ~ggml_metal_op() {
        ggml_metal_encoder_end_encoding(this->enc);
        ggml_metal_encoder_free(this->enc);
        ggml_mem_ranges_free(this->mem_ranges);
    }

    int n_nodes() const {
        return idxs.size();
    }

    ggml_tensor * node(int i) const {
        assert(i >= 0 && i < (int) idxs.size());
        return ggml_graph_node(gf, idxs[i]);
    }

    // consult the fusion table for the longest pattern starting at i0
    // returns the matching pattern (nullptr if no fusion) and sets *n_out to the number of nodes
    const ggml_metal_fusion * can_fuse(int i0, enum ggml_metal_fusion_mode mode, int * n_out) const {
        assert(use_fusion());
        assert(i0 >= 0 && i0 < n_nodes());

        return ggml_metal_fusion_next(gf, idxs.data(), (int) idxs.size(), i0, mode, n_out);
    }

    // whether to attempt fusion; the toggle lives in the shared fusion debugging context owned
    // by the device (initialized from GGML_METAL_FUSION_DISABLE, overridable by the test)
    bool use_fusion() const {
        return ggml_metal_fusion_info_enabled(finfo);
    }

    // record that a fusion fired, indexed by the matching table entry
    void count_fusions(const ggml_metal_fusion * fusion) const {
        ggml_metal_fusion_info_count_fusion(finfo, fusion);
    }

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;
    ggml_metal_encoder_t enc;
    ggml_mem_ranges_t    mem_ranges;

    // shared fusion debugging context
    ggml_metal_fusion_info * finfo;

    bool use_concurrency;
    bool use_capture;

    int debug_graph;

private:
    ggml_cgraph * gf;

    int idx_start;
    int idx_end;

    // non-empty node indices
    std::vector<int> idxs;
};

ggml_metal_op_t ggml_metal_op_init(
        ggml_metal_device_t dev,
        ggml_metal_cmd_buf_t cmd_buf,
        ggml_cgraph * gf,
        ggml_metal_fusion_info * finfo,
        int idx_start,
        int idx_end,
        bool use_concurrency,
        bool use_capture,
        int debug_graph) {
    ggml_metal_op_t res = new ggml_metal_op(
        dev,
        cmd_buf,
        gf,
        finfo,
        idx_start,
        idx_end,
        use_concurrency,
        use_capture,
        debug_graph);

    return res;
}

void ggml_metal_op_free(ggml_metal_op_t ctx) {
    delete ctx;
}

int ggml_metal_op_n_nodes(ggml_metal_op_t ctx) {
    return ctx->n_nodes();
}

static bool ggml_metal_op_concurrency_reset(ggml_metal_op_t ctx) {
    if (!ctx->mem_ranges) {
        return true;
    }

    ggml_metal_encoder_memory_barrier(ctx->enc);

    ggml_mem_ranges_reset(ctx->mem_ranges);

    return true;
}

static bool ggml_metal_op_concurrency_check(ggml_metal_op_t ctx, const ggml_tensor * node) {
    if (!ctx->mem_ranges) {
        return false;
    }

    return ggml_mem_ranges_check(ctx->mem_ranges, node);
}

static bool ggml_metal_op_concurrency_add(ggml_metal_op_t ctx, const ggml_tensor * node) {
    if (!ctx->mem_ranges) {
        return true;
    }

    return ggml_mem_ranges_add(ctx->mem_ranges, node);
}

static int ggml_metal_op_hc_tail(ggml_metal_op_t ctx, int idx, int n_fuse);
static int ggml_metal_op_conv_rows(ggml_metal_op_t ctx, int idx, int n_fuse);
static int ggml_metal_op_hc_branch(ggml_metal_op_t ctx, int idx, int n_fuse);
static int ggml_metal_op_gdn_conv_step(ggml_metal_op_t ctx, int idx, int n_fuse);
static int ggml_metal_op_gdn_conv_replay(ggml_metal_op_t ctx, int idx, int n_fuse);
static int ggml_metal_op_gdn_delta_replay(ggml_metal_op_t ctx, int idx, int n_fuse);
static void ggml_metal_op_concurrency_check_group(ggml_metal_op_t ctx, int idx, int n_fuse);
static int  ggml_metal_op_qsa_topk(ggml_metal_op_t ctx, int idx, int n_fuse);

static int ggml_metal_op_out_prod(ggml_metal_op_t ctx, int idx);

static int ggml_metal_op_encode_impl(ggml_metal_op_t ctx, int idx) {
    struct ggml_tensor * node = ctx->node(idx);

    //GGML_LOG_INFO("%s: encoding node %3d, op = %8s\n", __func__, idx, ggml_op_name(node->op));

    if (ggml_is_empty(node)) {
        return 1;
    }

    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            {
                // noop -> next node
                if (ctx->debug_graph > 0) {
                    GGML_LOG_DEBUG("%s: node[%5d] - %-12s %s\n", __func__, idx, ggml_op_name(node->op), "(noop)");
                }
            } return 1;
        default:
            {
            } break;
    }

    if (!ggml_metal_device_supports_op(ctx->dev, node)) {
        GGML_LOG_ERROR("%s: error: unsupported op '%s'\n", __func__, ggml_op_desc(node));
        GGML_ABORT("unsupported op");
    }

    if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return 1;
    }

    int n_fuse = 1;

    // check if the current node can run concurrently with other nodes before it
    // the condition is that:
    //  - the current node cannot write to any previous src or dst ranges
    //  - the current node cannot read from any previous dst ranges
    //
    // if the condition is not satisfied, we put a memory barrier and clear all ranges
    // otherwise, we add the new ranges to the encoding context and process the node concurrently
    //
    {
        bool is_concurrent = ggml_metal_op_concurrency_check(ctx, node);

        if (is_concurrent && ctx->use_fusion()) {
            int n_fuse = 1;
            const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n_fuse);
            if (fusion) {
                // every node of the group contributes sources and destinations, check all of them
                for (int j = 0; j < n_fuse; ++j) {
                    if (!ggml_mem_ranges_check(ctx->mem_ranges, ctx->node(idx + j))) {
                        is_concurrent = false;
                        break;
                    }
                }
            }
        }

        if (!is_concurrent) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        if (ctx->debug_graph > 0) {
            GGML_LOG_DEBUG("%s: node[%5d] - %-12s %-12s %s\n", __func__, idx, ggml_op_name(node->op), ggml_get_name(node), is_concurrent ? "(concurrent)" : "");
        }
        if (ctx->debug_graph > 1) {
            GGML_TENSOR_LOCALS( int64_t, ne0, node->src[0], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb0, node->src[0], nb);
            GGML_TENSOR_LOCALS( int64_t, ne1, node->src[1], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb1, node->src[1], nb);
            GGML_TENSOR_LOCALS( int64_t, ne2, node->src[2], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb2, node->src[2], nb);
            GGML_TENSOR_LOCALS( int64_t, ne3, node->src[3], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb3, node->src[3], nb);
            GGML_TENSOR_LOCALS( int64_t, ne,  node,         ne);
            GGML_TENSOR_LOCALS(uint64_t, nb,  node,         nb);

            if (node->src[0]) {
                GGML_LOG_DEBUG("%s: src0 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[0]->type), ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03,
                        ggml_is_contiguous(node->src[0]), node->src[0]->name);
            }
            if (node->src[1]) {
                GGML_LOG_DEBUG("%s: src1 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[1]->type), ne10, ne11, ne12, ne13, nb10, nb11, nb12, nb13,
                        ggml_is_contiguous(node->src[1]), node->src[1]->name);
            }
            if (node->src[2]) {
                GGML_LOG_DEBUG("%s: src2 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[2]->type), ne20, ne21, ne22, ne23, nb20, nb21, nb22, nb23,
                        ggml_is_contiguous(node->src[2]), node->src[2]->name);
            }
            if (node->src[3]) {
                GGML_LOG_DEBUG("%s: src3 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[3]->type), ne30, ne31, ne32, ne33, nb30, nb31, nb32, nb33,
                        ggml_is_contiguous(node->src[3]), node->src[3]->name);
            }
            if (node) {
                GGML_LOG_DEBUG("%s: node - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], 1, %s\n", __func__, ggml_type_name(node->type), ne0, ne1, ne2, ne3, nb0, nb1, nb2, nb3,
                        node->name);
            }
        }
    }

    switch (node->op) {
        case GGML_OP_CONCAT:
            {
                n_fuse = ggml_metal_op_concat(ctx, idx);
            } break;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            {
                n_fuse = ggml_metal_op_bin(ctx, idx);
            } break;
        case GGML_OP_OUT_PROD:
            {
                n_fuse = ggml_metal_op_out_prod(ctx, idx);
            } break;
        case GGML_OP_ADD_ID:
            {
                n_fuse = ggml_metal_op_add_id(ctx, idx);
            } break;
        case GGML_OP_REPEAT:
            {
                n_fuse = ggml_metal_op_repeat(ctx, idx);
            } break;
        case GGML_OP_ACC:
            {
                n_fuse = ggml_metal_op_acc(ctx, idx);
            } break;
        case GGML_OP_SCALE:
        case GGML_OP_FILL:
        case GGML_OP_CLAMP:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
        case GGML_OP_UNARY:
            {
                n_fuse = ggml_metal_op_unary(ctx, idx);
            } break;
        case GGML_OP_SILU_BACK:
            {
                n_fuse = ggml_metal_op_silu_back(ctx, idx);
            } break;
        case GGML_OP_GLU:
            {
                n_fuse = ggml_metal_op_glu(ctx, idx);
            } break;
        case GGML_OP_SUM:
            {
                n_fuse = ggml_metal_op_sum(ctx, idx);
            } break;
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
            {
                n_fuse = ggml_metal_op_sum_rows(ctx, idx);
            } break;
        case GGML_OP_CUMSUM:
            {
                n_fuse = ggml_metal_op_cumsum(ctx, idx);
            } break;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                n_fuse = ggml_metal_op_lightning_indexer(ctx, idx);
            } break;
        case GGML_OP_TOP_K_MASK:
            {
                n_fuse = ggml_metal_op_top_k_mask(ctx, idx);
            } break;
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            {
                n_fuse = ggml_metal_op_dsv4_hc(ctx, idx);
            } break;
        case GGML_OP_SOFT_MAX:
            {
                n_fuse = ggml_metal_op_soft_max(ctx, idx);
            } break;
        case GGML_OP_SSM_CONV:
            {
                n_fuse = ggml_metal_op_ssm_conv(ctx, idx);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                n_fuse = ggml_metal_op_ssm_scan(ctx, idx);
            } break;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_RWKV_WKV7:
            {
                n_fuse = ggml_metal_op_rwkv(ctx, idx);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                n_fuse = ggml_metal_op_gated_delta_net(ctx, idx);
            } break;
        case GGML_OP_SOLVE_TRI:
            {
                n_fuse = ggml_metal_op_solve_tri(ctx, idx);
            } break;
        case GGML_OP_MUL_MAT:
            {
                n_fuse = ggml_metal_op_mul_mat(ctx, idx);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                n_fuse = ggml_metal_op_mul_mat_id(ctx, idx);
            } break;
        case GGML_OP_GET_ROWS:
            {
                n_fuse = ggml_metal_op_get_rows(ctx, idx);
            } break;
        case GGML_OP_SET_ROWS:
            {
                n_fuse = ggml_metal_op_set_rows(ctx, idx);
            } break;
        case GGML_OP_DIAG:
            {
                n_fuse = ggml_metal_op_diag(ctx, idx);
            } break;
        case GGML_OP_L2_NORM:
            {
                n_fuse = ggml_metal_op_l2_norm(ctx, idx);
            } break;
        case GGML_OP_GROUP_NORM:
            {
                n_fuse = ggml_metal_op_group_norm(ctx, idx);
            } break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
            {
                n_fuse = ggml_metal_op_norm(ctx, idx);
            } break;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            {
                n_fuse = ggml_metal_op_rope(ctx, idx);
            } break;
        case GGML_OP_IM2COL:
            {
                n_fuse = ggml_metal_op_im2col(ctx, idx);
            } break;
        case GGML_OP_CONV_2D:
            {
                n_fuse = ggml_metal_op_conv_2d(ctx, idx);
            } break;
        case GGML_OP_CONV_2D_DW:
            {
                n_fuse = ggml_metal_op_conv_2d_dw(ctx, idx);
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                n_fuse = ggml_metal_op_conv_transpose_1d(ctx, idx);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_fuse = ggml_metal_op_conv_transpose_2d(ctx, idx);
            } break;
        case GGML_OP_COL2IM_1D:
            {
                n_fuse = ggml_metal_op_col2im_1d(ctx, idx);
            } break;
        case GGML_OP_CONV_3D:
            {
                n_fuse = ggml_metal_op_conv_3d(ctx, idx);
            } break;
        case GGML_OP_UPSCALE:
            {
                n_fuse = ggml_metal_op_upscale(ctx, idx);
            } break;
        case GGML_OP_PAD:
            {
                n_fuse = ggml_metal_op_pad(ctx, idx);
            } break;
        case GGML_OP_PAD_REFLECT_1D:
            {
                n_fuse = ggml_metal_op_pad_reflect_1d(ctx, idx);
            } break;
        case GGML_OP_ROLL:
            {
                n_fuse = ggml_metal_op_roll(ctx, idx);
            } break;
        case GGML_OP_ARANGE:
            {
                n_fuse = ggml_metal_op_arange(ctx, idx);
            } break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            {
                n_fuse = ggml_metal_op_timestep_embedding(ctx, idx);
            } break;
        case GGML_OP_ARGSORT:
            {
                n_fuse = ggml_metal_op_argsort(ctx, idx);
            } break;
        case GGML_OP_TOP_K:
            {
                n_fuse = ggml_metal_op_top_k(ctx, idx);
            } break;
        case GGML_OP_TRI:
            {
                n_fuse = ggml_metal_op_tri(ctx, idx);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_FLASH_ATTN_EXT_BANDED:
            {
                n_fuse = ggml_metal_op_flash_attn_ext(ctx, idx);
            } break;
        case GGML_OP_SET:
            {
                n_fuse = ggml_metal_op_set(ctx, idx);
            } break;
        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_CONT:
            {
                n_fuse = ggml_metal_op_cpy(ctx, idx);
            } break;
        case GGML_OP_POOL_1D:
            {
                n_fuse = ggml_metal_op_pool_1d(ctx, idx);
            } break;
        case GGML_OP_POOL_2D:
            {
                n_fuse = ggml_metal_op_pool_2d(ctx, idx);
            } break;
        case GGML_OP_ARGMAX:
            {
                n_fuse = ggml_metal_op_argmax(ctx, idx);
            } break;
        case GGML_OP_OPT_STEP_ADAMW:
            {
                n_fuse = ggml_metal_op_opt_step_adamw(ctx, idx);
            } break;
        case GGML_OP_OPT_STEP_SGD:
            {
                n_fuse = ggml_metal_op_opt_step_sgd(ctx, idx);
            } break;
        case GGML_OP_COUNT_EQUAL:
            {
                n_fuse = ggml_metal_op_count_equal(ctx, idx);
            } break;
        default:
            {
                GGML_LOG_ERROR("%s: error: node %3d, op = %8s not implemented\n", __func__, idx, ggml_op_name(node->op));
                GGML_ABORT("fatal error");
            }
    }

    if (ctx->debug_graph > 0) {
        if (n_fuse > 1) {
            GGML_LOG_DEBUG("%s:               fuse %d ops\n", __func__, n_fuse);
        }
    }

    // update the mem ranges in the encoding context
    for (int i = 0; i < n_fuse; ++i) {
        if (!ggml_metal_op_concurrency_add(ctx, ctx->node(idx + i))) {
            ggml_metal_op_concurrency_reset(ctx);
        }
    }

    return n_fuse;
}

int ggml_metal_op_encode(ggml_metal_op_t ctx, int idx) {
    if (ctx->use_capture) {
        ggml_metal_encoder_debug_group_push(ctx->enc, ggml_op_desc(ctx->node(idx)));
    }

    int res = ggml_metal_op_encode_impl(ctx, idx);
    if (idx + res > ctx->n_nodes()) {
        GGML_ABORT("fusion error: nodes spanning multiple encoders have been fused. this indicates a bug in the fusion logic %s",
                "https://github.com/ggml-org/llama.cpp/pull/14849");
    }

    if (ctx->use_capture) {
        ggml_metal_encoder_debug_group_pop(ctx->enc);
    }

    return res;
}

int ggml_metal_op_concat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_GDN_CONV_STEP) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_gdn_conv_step(ctx, idx, n);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_CONV_ROWS) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_conv_rows(ctx, idx, n);
        }
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t dim = ((const int32_t *) op->op_params)[0];

    const bool is_q = ggml_is_quantized(op->type);

    // for quantized types, concat is done at the block level (nb0 == type_size == block size)
    int32_t ne00_arg = ne00;
    int32_t ne10_arg = ne10;
    int32_t ne0_arg  = ne0;
    if (is_q) {
        const int32_t blck = ggml_blck_size(op->type);
        GGML_ASSERT(ne00 % blck == 0);
        GGML_ASSERT(ne10 % blck == 0);
        GGML_ASSERT(ne0  % blck == 0);
        ne00_arg = ne00/blck;
        ne10_arg = ne10/blck;
        ne0_arg  = ne0/blck;
    }

    int nth = std::min(256, ne0_arg);

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;
    if (nth < 256) {
        nrptg = std::min((256 + nth - 1) / nth, ne1);
        if (nrptg * nth > 256) {
            nrptg = 256 / nth;
        }
    }

    const int nw0 = (ne1 + nrptg - 1) / nrptg;

    // split long rows across threadgroups when there are too few rows to fill the GPU
    const int64_t n_rows = (int64_t) nw0*ne2*ne3;

    int nc0 = 1;
    if (nrptg == 1) {
        nc0 = (int) std::max<int64_t>(1, std::min<int64_t>((ne0_arg + nth - 1)/nth, (GGML_METAL_MIN_THREADGROUPS + n_rows - 1)/n_rows));
    }

    ggml_metal_kargs_concat args = {
        /*.ne00 =*/ ne00_arg,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10_arg,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0_arg,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.dim  =*/ dim,
        /*.nc0  =*/ nc0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_concat(lib, op->type);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*nc0, ne2, ne3, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_repeat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // TODO: optimize for degenerate cases such as ggml_nelements(op->src[0]) == 1 and others

    auto pipeline = ggml_metal_library_get_pipeline_repeat(lib, op->type);

    ggml_metal_kargs_repeat args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_acc(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous_rows(op->src[1]));

    const size_t pnb1 = ((const int32_t *) op->op_params)[0];
    const size_t pnb2 = ((const int32_t *) op->op_params)[1];
    const size_t pnb3 = ((const int32_t *) op->op_params)[2];
    const size_t offs = ((const int32_t *) op->op_params)[3];

    const bool inplace = (bool) ((const int32_t *) op->op_params)[4];

    if (!inplace) {
        // run a separate kernel to cpy src->dst
        // not sure how to avoid this
        // TODO: make a simpler cpy_bytes kernel

        //const id<MTLComputePipelineState> pipeline = ctx->pipelines[GGML_METAL_PIPELINE_TYPE_CPY_F32_F32].obj;
        auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type);

        ggml_metal_kargs_cpy args = {
            /*.nk0  =*/ ne00,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.ne2  =*/ ne2,
            /*.ne3  =*/ ne3,
            /*.nb0  =*/ nb0,
            /*.nb1  =*/ nb1,
            /*.nb2  =*/ nb2,
            /*.nb3  =*/ nb3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    ggml_metal_kargs_bin args = {
        /*.ne00 =*/ ne10,
        /*.ne01 =*/ ne11,
        /*.ne02 =*/ ne12,
        /*.ne03 =*/ ne13,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ pnb1,
        /*.nb02 =*/ pnb2,
        /*.nb03 =*/ pnb3,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne10,
        /*.ne1  =*/ ne11,
        /*.ne2  =*/ ne12,
        /*.ne3  =*/ ne13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ pnb1,
        /*.nb2  =*/ pnb2,
        /*.nb3  =*/ pnb3,
        /*.offs =*/ offs,
        /*.o1   =*/ { 0 },
    };

    auto pipeline = ggml_metal_library_get_pipeline_bin_one(lib, GGML_OP_ADD);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    int nth = 1;

    while (2*nth < args.ne0 && nth < nth_max) {
        nth *= 2;
    }

    ggml_metal_encoder_dispatch_threadgroups(enc, ne11, ne12, ne13, nth, 1, 1);

    return 1;
}

static int ggml_metal_op_out_prod(ggml_metal_op_t ctx, int idx) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * op = ctx->node(idx);
    const ggml_tensor * a  = op->src[0];
    const ggml_tensor * b  = op->src[1];

    ggml_metal_kargs_out_prod args = {
        /*.ne00 =*/ (int32_t) a->ne[0],
        /*.ne01 =*/ (int32_t) a->ne[1],
        /*.r2   =*/ (int32_t) (b->ne[2]/a->ne[2]),
        /*.nb01 =*/ a->nb[1],
        /*.nb02 =*/ a->nb[2],
        /*.nb10 =*/ b->nb[0],
        /*.nb11 =*/ b->nb[1],
        /*.nb12 =*/ b->nb[2],
        /*.nb1  =*/ op->nb[1],
        /*.nb2  =*/ op->nb[2],
    };

    auto pipeline = ggml_metal_library_get_pipeline_out_prod(lib);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), std::max(1, args.ne00/4));

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(a),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(b),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 3);

    ggml_metal_encoder_dispatch_threadgroups(enc, (int) op->ne[1], (int) op->ne[2], 1, nth, 1, 1);

    return 1;
}

static int ggml_metal_op_situ(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * g   = ctx->node(idx)->src[0];
    const ggml_tensor * u   = ctx->node(idx + 5)->src[0];
    const ggml_tensor * dst = ctx->node(idx + n_fuse - 1);

    static std::atomic<bool> logged { false };
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: GGML_METAL_SITU engaged\n", __func__);
    }

    ggml_metal_kargs_situ args = {
        /*.ne0  =*/ (int32_t) dst->ne[0],
        /*.nb01 =*/ g->nb[1],
        /*.nb02 =*/ g->nb[2],
        /*.nb11 =*/ u->nb[1],
        /*.nb12 =*/ u->nb[2],
        /*.nb1  =*/ dst->nb[1],
        /*.nb2  =*/ dst->nb[2],
        /*.s    =*/ {
            ggml_get_op_params_f32(ctx->node(idx + 0), 0), ggml_get_op_params_f32(ctx->node(idx + 2), 0),
            ggml_get_op_params_f32(ctx->node(idx + 5), 0), ggml_get_op_params_f32(ctx->node(idx + 7), 0),
        },
    };

    auto pipeline = ggml_metal_library_get_pipeline_situ(lib);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), std::max(1, args.ne0/4));

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(g),   1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(u),   2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst), 3);

    ggml_metal_encoder_dispatch_threadgroups(enc, (int) dst->ne[1], (int) dst->ne[2], 1, nth, 1, 1);

    return n_fuse;
}

int ggml_metal_op_unary(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (op->op == GGML_OP_SCALE && ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SITU) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_situ(ctx, idx, n);
        }
    }

    if (op->op == GGML_OP_FILL && ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_QSA_TOPK) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_qsa_topk(ctx, idx, n);
        }
    }

    // the sigmoid and sqrt(softplus) TOPK_MOE fusions anchor at the gating unary node
    if (op->op == GGML_OP_UNARY && ctx->use_fusion() &&
        (ggml_get_unary_op(op) == GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(op) == GGML_UNARY_OP_SIGMOID)) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_TOPK_MOE) {
            return ggml_metal_op_topk_moe(ctx, idx);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_HC_TAIL_ATTN) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_hc_tail(ctx, idx, n);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_HC_BRANCH) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_hc_branch(ctx, idx, n);
        }
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_unary args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.slope =*/ 0.0,
        /*.scale =*/ 0.0,
        /*.bias  =*/ 0.0,
        /*.val   =*/ 0.0,
        /*.min   =*/ 0.0,
        /*.max   =*/ 0.0,
    };

    if (op->op == GGML_OP_LEAKY_RELU) {
        args.slope = ggml_get_op_params_f32(op, 0);
    }

    if (op->op == GGML_OP_SCALE) {
        args.scale = ggml_get_op_params_f32(op, 0);
        args.bias  = ggml_get_op_params_f32(op, 1);
    }

    if (op->op == GGML_OP_FILL) {
        args.val = ggml_get_op_params_f32(op, 0);
    }

    if (op->op == GGML_OP_CLAMP) {
        args.min = ggml_get_op_params_f32(op, 0);
        args.max = ggml_get_op_params_f32(op, 1);
    }

    if (op->op == GGML_OP_UNARY && ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU) {
        args.slope = ggml_get_op_params_f32(op, 1); // alpha_n
        args.scale = ggml_get_op_params_f32(op, 2); // alpha_p
        args.bias  = ggml_get_op_params_f32(op, 3); // beta
        args.val   = ggml_get_op_params_f32(op, 4); // eps
    }

    auto pipeline = ggml_metal_library_get_pipeline_unary(lib, op);

    // GGML_METAL_FILL_FLAT=1: a fill of contiguous memory is dispatched as one long row, whatever its shape. The [1, n_vocab] logits of a
    // draft head need a threadgroup for every number otherwise
    if (op->op == GGML_OP_FILL && !pipeline.cnt && !pipeline.c4 && ggml_is_contiguous(op) && ggml_is_contiguous(op->src[0]) &&
        ggml_nelements(op) <= INT32_MAX - 1024) {
        static const bool flat = [] { const char * e = getenv("GGML_METAL_FILL_FLAT"); return e != nullptr && atoi(e) != 0; }();
        if (flat) {
            args.ne00 = args.ne0 = (int32_t) ggml_nelements(op);
            args.ne01 = args.ne02 = args.ne03 = 1;
            const int nth = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

            ggml_metal_encoder_dispatch_threadgroups(enc, (args.ne00 + nth - 1)/nth, 1, 1, nth, 1, 1);

            return 1;
        }
    }

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    if (pipeline.cnt) {
        const int n = pipeline.c4 ? ggml_nelements(op)/4 : ggml_nelements(op);

        const int nth = MIN(256, n);

        ggml_metal_encoder_dispatch_threadgroups(enc, (n + nth - 1)/nth, 1, 1, nth, 1, 1);
    } else {
        const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        const int nth = MIN(args.ne00, nth_max);
        const int nk0 = (args.ne00 + nth - 1)/nth;

        ggml_metal_encoder_dispatch_threadgroups(enc, nk0*ne01, ne02, ne03, nth, 1, 1);
    }

    return 1;
}

int ggml_metal_op_glu(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    if (op->src[1]) {
        GGML_ASSERT(ggml_are_same_shape(op->src[0], op->src[1]));
    }

    auto pipeline = ggml_metal_library_get_pipeline_glu(lib, op);

    const int32_t swp = ggml_get_op_params_i32(op, 1);
    const float alpha = ggml_get_op_params_f32(op, 2);
    const float limit = ggml_get_op_params_f32(op, 3);

    const int32_t i00 = swp ? ne0 : 0;
    const int32_t i10 = swp ? 0 : ne0;

    ggml_metal_kargs_glu args = {
        /*.ne00 =*/ ne00,
        /*.nb01 =*/ nb01,
        /*.ne10 =*/ op->src[1] ? ne10 : ne00,
        /*.nb11 =*/ op->src[1] ? nb11 : nb01,
        /*.ne0  =*/ ne0,
        /*.nb1  =*/ nb1,
        /*.i00  =*/ op->src[1] ? 0 : i00,
        /*.i10  =*/ op->src[1] ? 0 : i10,
        /*.alpha=*/ alpha,
        /*.limit=*/ limit
    };

    const int64_t nrows = ggml_nrows(op->src[0]);

    // split each row over several threadgroups: with a single row (decode) one threadgroup would run on one GPU core
    const int32_t nth = std::max(1, std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), std::min(256, ne0)));
    const int32_t nk  = (ne0 + nth - 1)/nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    if (op->src[1]) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    } else {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 2);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, nk, nrows, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_sum(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op  = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const uint64_t n = (uint64_t) ggml_nelements(op->src[0]);

    ggml_metal_kargs_sum args = {
        /*.np =*/ n,
    };

    auto pipeline = ggml_metal_library_get_pipeline_sum(lib, op);

    int nth = 32; // SIMD width

    while (nth < (int) n && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (int) n);

    const int nsg = (nth + 31) / 32;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_PAD(nsg * sizeof(float), 16), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_sum_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_sum_rows args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_sum_rows(lib, op);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    int nth = 32; // SIMD width

    while (nth < args.ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (int) args.ne00);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    if (ne00 <= N_SHORT_ROW_NCOLS) {
        const int nth = 256;

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01*ne02 + nth - 1)/nth, 1, ne03, nth, 1, 1);

        return 1;
    }

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_cumsum(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline_blk = ggml_metal_library_get_pipeline_cumsum_blk(lib, op);

    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_blk)) {
        nth *= 2;
    }

    GGML_ASSERT(ne00 <= nth*nth);

    const int64_t net0 = (ne00 + nth - 1) / nth;
    const int64_t net1 = ne01;
    const int64_t net2 = ne02;
    const int64_t net3 = ne03;

    const uint64_t nbt0 = sizeof(float);
    const uint64_t nbt1 = net0*nbt0;
    const uint64_t nbt2 = net1*nbt1;
    const uint64_t nbt3 = net2*nbt2;

    const size_t smem = GGML_PAD(32*sizeof(float), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += ggml_nbytes(op);

    {
        ggml_metal_kargs_cumsum_blk args = {
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.net0 =*/ net0,
            /*.net1 =*/ net1,
            /*.net2 =*/ net2,
            /*.net3 =*/ net3,
            /*.nbt0 =*/ nbt0,
            /*.nbt1 =*/ nbt1,
            /*.nbt2 =*/ nbt2,
            /*.nbt3 =*/ nbt3,
            /*.outb =*/ ne00 > nth,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline_blk);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, net0*ne01, ne02, ne03, nth, 1, 1);
    }

    if (ne00 > nth) {
        ggml_metal_op_concurrency_reset(ctx);

        {
            ggml_metal_kargs_cumsum_blk args = {
                /*.ne00 =*/ net0,
                /*.ne01 =*/ net1,
                /*.ne02 =*/ net2,
                /*.ne03 =*/ net3,
                /*.nb00 =*/ nbt0,
                /*.nb01 =*/ nbt1,
                /*.nb02 =*/ nbt2,
                /*.nb03 =*/ nbt3,
                /*.net0 =*/ net0,
                /*.net1 =*/ net1,
                /*.net2 =*/ net2,
                /*.net3 =*/ net3,
                /*.nbt0 =*/ nbt0,
                /*.nbt1 =*/ nbt1,
                /*.nbt2 =*/ nbt2,
                /*.nbt3 =*/ nbt3,
                /*.outb =*/ false,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline_blk);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 3);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, net1, net2, net3, nth, 1, 1);
        }

        ggml_metal_op_concurrency_reset(ctx);

        {
            auto pipeline_add = ggml_metal_library_get_pipeline_cumsum_add(lib, op);

            ggml_metal_kargs_cumsum_add args = {
                /*.ne00 =*/ ne00,
                /*.ne01 =*/ ne01,
                /*.ne02 =*/ ne02,
                /*.ne03 =*/ ne03,
                /*.nb00 =*/ nb00,
                /*.nb01 =*/ nb01,
                /*.nb02 =*/ nb02,
                /*.nb03 =*/ nb03,
                /*.net0 =*/ net0,
                /*.net1 =*/ net1,
                /*.net2 =*/ net2,
                /*.net3 =*/ net3,
                /*.nbt0 =*/ nbt0,
                /*.nbt1 =*/ nbt1,
                /*.nbt2 =*/ nbt2,
                /*.nbt3 =*/ nbt3,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline_add);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

            ggml_metal_encoder_dispatch_threadgroups(enc, net0*ne01, ne02, ne03, nth, 1, 1);
        }
    }

    return 1;
}

int ggml_metal_op_get_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_QSA_TOPK) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_qsa_topk(ctx, idx, n);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_GDN_CONV_REPLAY) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_gdn_conv_replay(ctx, idx, n);
        }
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const ggml_tensor * hot = op->src[2]; // blocks of a K/V cache in a second type

    auto pipeline = hot ? ggml_metal_library_get_pipeline_get_rows_hot(lib) : ggml_metal_library_get_pipeline_get_rows(lib, op->src[0]->type);

    ggml_metal_kargs_get_rows args = {
        /*.ne00t =*/ ggml_is_quantized(op->src[0]->type) ? ne00/16 : ne00,
        /*.ne00  =*/ ne00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.nb10  =*/ nb10,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
    };

    const int nth = std::min(args.ne00t, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const int nw0 = (args.ne00t + nth - 1)/nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);
    if (hot) {
        const ggml_tensor * map = op->src[3];

        ggml_metal_kargs_get_rows_hot args_hot = {
            /*.nbh0     =*/ ggml_row_size(hot->type, ne00),
            /*.nbh1     =*/ hot->nb[1],
            /*.n_head   =*/ (int32_t) (hot->ne[0]/ne00),
            /*.n_map    =*/ (int32_t) map->ne[0],
            /*.cache_q8 =*/ op->src[0]->type == GGML_TYPE_Q8_0,
            /*.pool_q8  =*/ hot->type == GGML_TYPE_Q8_0,
        };

        ggml_metal_encoder_set_bytes (enc, &args_hot, sizeof(args_hot), 4);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(hot), 5);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(map), 6);
    }

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*ne10, ne11, ne12, nth, 1, 1);

    return 1;
}

int ggml_metal_op_set_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_set_rows(lib, op);

    const int32_t nk0 = ne0/ggml_blck_size(op->type);

    int nth = 32; // SIMD width

    while (nth < nk0 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    int nrptg = 1;
    if (nth > nk0) {
        nrptg = (nth + nk0 - 1)/nk0;
        nth   = nk0;

        if (nrptg*nth > ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
            nrptg--;
        }
    }

    nth = std::min(nth, nk0);

    ggml_metal_kargs_set_rows args = {
        /*.nk0  =*/ nk0,
        /*.ne01 =*/ ne01,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nrptg - 1)/nrptg, ne02, ne03, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_diag(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS(int32_t,  ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(int32_t,  ne, op, ne);
    GGML_TENSOR_LOCALS(uint64_t, nb, op, nb);

    ggml_metal_kargs_diag args = {
        /*.ne00 =*/ne00,
        /*.ne01 =*/ne01,
        /*.ne02 =*/ne02,
        /*.ne03 =*/ne03,
        /*.nb00 =*/nb00,
        /*.nb01 =*/nb01,
        /*.nb02 =*/nb02,
        /*.nb03 =*/nb03,
        /*.ne0  =*/ne0,
        /*.ne1  =*/ne1,
        /*.ne2  =*/ne2,
        /*.ne3  =*/ne3,
        /*.nb0  =*/nb0,
        /*.nb1  =*/nb1,
        /*.nb2  =*/nb2,
        /*.nb3  =*/nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_diag(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, 32, 1, 1);

    return 1;
}

// QSA_TOPK: w_fill (FILL of the head weights) replaces w by its value, k_rows (GET_ROWS of the keys) by a gather
static void ggml_metal_op_encode_lightning_indexer(ggml_metal_op_t ctx, const ggml_tensor * op, const ggml_tensor * w_fill,
        const ggml_tensor * k_rows) {
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(op->op == GGML_OP_LIGHTNING_INDEXER);

    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * w = op->src[2];
    const ggml_tensor * m = op->src[3];

    const ggml_tensor * kd = k_rows ? k_rows->src[0] : k;

    GGML_ASSERT(q->type == GGML_TYPE_F32);
    GGML_ASSERT(kd->type == GGML_TYPE_F32 || kd->type == GGML_TYPE_F16 || !k_rows);
    GGML_ASSERT(k->type == GGML_TYPE_F32  ||
                k->type == GGML_TYPE_F16  ||
                k->type == GGML_TYPE_BF16 ||
                k->type == GGML_TYPE_Q4_0 ||
                k->type == GGML_TYPE_Q4_1 ||
                k->type == GGML_TYPE_Q5_0 ||
                k->type == GGML_TYPE_Q5_1 ||
                k->type == GGML_TYPE_Q8_0 ||
                k->type == GGML_TYPE_F8_E4M3);
    GGML_ASSERT(w->type == GGML_TYPE_F32);
    GGML_ASSERT(m->type == GGML_TYPE_F16 || (m->type == GGML_TYPE_I32 && m->ne[0] == 2));
    GGML_ASSERT(op->type == GGML_TYPE_F32);

    GGML_ASSERT(q->ne[0] == OP_LIGHTNING_INDEXER_DK);

    ggml_metal_kargs_lightning_indexer args = {
        /*.n_kv      =*/ (int32_t) k->ne[2],
        /*.n_batch   =*/ (int32_t) q->ne[2],
        /*.mask_ne3  =*/ (int32_t) m->ne[3],
        /*.nb1       =*/ op->nb[1],
        /*.nb3       =*/ op->nb[3],
        /*.nbq1      =*/ q->nb[1],
        /*.nbq2      =*/ q->nb[2],
        /*.nbq3      =*/ q->nb[3],
        /*.nbk2      =*/ k_rows ? kd->nb[1] : k->nb[2],
        /*.nbk3      =*/ k_rows ? 0         : k->nb[3],
        /*.nbw1      =*/ w->nb[1],
        /*.nbw3      =*/ w->nb[3],
        /*.nbm1      =*/ m->nb[1],
        /*.nbm3      =*/ m->nb[3],
        /*.w_val     =*/ w_fill ? ggml_get_op_params_f32(w_fill, 0) : 0.0f,
        /*.m_range   =*/ m->type == GGML_TYPE_I32,
    };

    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(q),  1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(kd), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(w_fill ? q : w),  3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(m),  4);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 5);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(k_rows ? k_rows->src[1] : q), 6);

    auto pipeline = ggml_metal_library_get_pipeline_lightning_indexer(ctx->lib, op, kd->type, w_fill != nullptr, k_rows != nullptr);

    const int nsg   = pipeline.nsg;
    const int nkptg = pipeline.nr0;
    const int nbptg = pipeline.nr1;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_dispatch_threadgroups(enc,
            (k->ne[2] + nkptg - 1)/nkptg,
            (q->ne[2] + nbptg - 1)/nbptg,
            q->ne[3], 32, nsg, 1);
}

int ggml_metal_op_lightning_indexer(ggml_metal_op_t ctx, int idx) {
    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_QSA_TOPK) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_qsa_topk(ctx, idx, n);
        }
    }

    ggml_metal_op_encode_lightning_indexer(ctx, ctx->node(idx), nullptr, nullptr);

    return 1;
}

static int ggml_metal_op_qsa_topk(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse >= 2 && n_fuse <= 5);

    ggml_metal_op_concurrency_check_group(ctx, idx, n_fuse);

    const ggml_tensor * gr = n_fuse == 5 ? ctx->node(idx) : nullptr;
    const ggml_tensor * fl = n_fuse >= 4 ? ctx->node(idx + n_fuse - 4) : nullptr;
    const ggml_tensor * li = n_fuse >= 3 ? ctx->node(idx + n_fuse - 3) : nullptr;
    const ggml_tensor * tm = ctx->node(idx + n_fuse - 1);

    if (li) {
        ggml_metal_op_encode_lightning_indexer(ctx, li, fl, gr);

        ggml_metal_op_concurrency_reset(ctx);
    }

    const ggml_tensor * mask   = tm->src[0];
    const ggml_tensor * score  = tm->src[2];
    const ggml_tensor * blocks = tm->src[3];
    const ggml_tensor * extra  = tm->src[4];

    // one bit per cell, see ggml_top_k_mask_bits: there is no mask
    const bool bits = tm->type == GGML_TYPE_I32;

    ggml_metal_kargs_qsa_topk args = {
        /*.n_kv    =*/ (int32_t) (bits ? 32*tm->ne[0] : mask->ne[0]),
        /*.m1      =*/ (int32_t) (bits ? 1 : mask->ne[1]),
        /*.m2      =*/ (int32_t) (bits ? 1 : mask->ne[2]),
        /*.m3      =*/ (int32_t) (bits ? 1 : mask->ne[3]),
        /*.ne1     =*/ (int32_t) tm->ne[1],
        /*.ne2     =*/ (int32_t) tm->ne[2],
        /*.n_top   =*/ (int32_t) tm->src[1]->ne[0],
        /*.n_pick  =*/ (int32_t) score->ne[0],
        /*.n_blk   =*/ blocks ? (int32_t) blocks->ne[0] : 0,
        /*.n_extra =*/ extra  ? (int32_t) extra->ne[0]  : 0,
        /*.nb1     =*/ tm->nb[1],
        /*.nb2     =*/ tm->nb[2],
        /*.nb3     =*/ tm->nb[3],
        /*.nbm1    =*/ bits ? 0 : mask->nb[1],
        /*.nbm2    =*/ bits ? 0 : mask->nb[2],
        /*.nbm3    =*/ bits ? 0 : mask->nb[3],
        /*.nbs1    =*/ score->nb[1],
        /*.nbs2    =*/ score->nb[2],
        /*.nbs3    =*/ score->nb[3],
        /*.nbb0    =*/ blocks ? blocks->nb[0] : 0,
        /*.nbb1    =*/ blocks ? blocks->nb[1] : 0,
        /*.nbe0    =*/ extra  ? extra->nb[0]  : 0,
        /*.nbe1    =*/ extra  ? extra->nb[1]  : 0,
        /*.nbe2    =*/ extra  ? extra->nb[2]  : 0,
        /*.nbe3    =*/ extra  ? extra->nb[3]  : 0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_qsa_topk(ctx->lib, tm->type, blocks != nullptr, extra != nullptr);

    const int nth_max = std::min(1024, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    int nth = 32;
    while (2*nth <= nth_max && nth < std::max<int32_t>(args.n_pick, args.n_kv/8)) {
        nth *= 2;
    }

    ggml_metal_encoder_t enc = ctx->enc;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(bits ? score : mask), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(score), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(blocks ? blocks : score), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(extra  ? extra  : score), 4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(tm), 5);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, tm->ne[1], tm->ne[2], tm->ne[3], nth, 1, 1);

    return n_fuse;
}

// ggml_top_k_mask_bits
static int ggml_metal_op_top_k_mask_bits(ggml_metal_op_t ctx, int idx) {
    const ggml_tensor * op = ctx->node(idx);

    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * top_k  = op->src[1];
    const ggml_tensor * score  = op->src[2];
    const ggml_tensor * blocks = op->src[3];
    const ggml_tensor * extra  = op->src[4];

    ggml_metal_kargs_top_k_mask args = {
        /*.n_kv    =*/ (int32_t) (32*op->ne[0]),
        /*.m1      =*/ 1,
        /*.m2      =*/ 1,
        /*.m3      =*/ 1,
        /*.n_top   =*/ (int32_t) top_k->ne[0],
        /*.n_pick  =*/ (int32_t) blocks->ne[1],
        /*.n_blk   =*/ (int32_t) blocks->ne[0],
        /*.n_extra =*/ (int32_t) extra->ne[0],
        /*.n_elems =*/ ggml_nelements(op),
        /*.nb1     =*/ op->nb[1],
        /*.nb2     =*/ op->nb[2],
        /*.nb3     =*/ op->nb[3],
        /*.nbm1    =*/ 0,
        /*.nbm2    =*/ 0,
        /*.nbm3    =*/ 0,
        /*.nbk0    =*/ top_k->nb[0],
        /*.nbk1    =*/ top_k->nb[1],
        /*.nbk2    =*/ top_k->nb[2],
        /*.nbk3    =*/ top_k->nb[3],
        /*.nbs0    =*/ score->nb[0],
        /*.nbs1    =*/ score->nb[1],
        /*.nbs2    =*/ score->nb[2],
        /*.nbs3    =*/ score->nb[3],
        /*.nbb0    =*/ blocks->nb[0],
        /*.nbb1    =*/ blocks->nb[1],
        /*.nbe0    =*/ extra->nb[0],
        /*.nbe1    =*/ extra->nb[1],
        /*.nbe2    =*/ extra->nb[2],
        /*.nbe3    =*/ extra->nb[3],
    };

    auto pipeline = ggml_metal_library_get_pipeline_top_k_mask_bits(ctx->lib);

    const int nth_max = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);

    int nth = 32; // SIMD width
    while (2*nth <= nth_max && nth < std::max<int32_t>(args.n_top, args.n_kv/32)) {
        nth *= 2;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(top_k),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(score),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(blocks), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(extra),  4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),     5);

    ggml_metal_encoder_dispatch_threadgroups(enc, op->ne[1], op->ne[2], op->ne[3], nth, 1, 1);

    return 1;
}

int ggml_metal_op_top_k_mask(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (op->type == GGML_TYPE_I32) {
        return ggml_metal_op_top_k_mask_bits(ctx, idx);
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * mask   = op->src[0];
    const ggml_tensor * top_k  = op->src[1];
    const ggml_tensor * score  = op->src[2];
    const ggml_tensor * blocks = op->src[3];
    const ggml_tensor * extra  = op->src[4];

    GGML_ASSERT(op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
    GGML_ASSERT(mask->type == op->type);
    GGML_ASSERT(top_k->type == GGML_TYPE_I32);
    GGML_ASSERT(!score  || score->type  == GGML_TYPE_F32);
    GGML_ASSERT(!blocks || blocks->type == GGML_TYPE_I32);
    GGML_ASSERT(!extra  || extra->type  == GGML_TYPE_I32);

    const int32_t n_kv    = mask->ne[0];
    const int32_t n_top   = (int32_t) top_k->ne[0];
    const int32_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int32_t n_blk   = blocks ? blocks->ne[0] : 0;
    const int32_t n_extra = extra  ? extra->ne[0]  : 0;

    const ggml_metal_buffer_id bid = ggml_metal_get_buffer_id(op);

    // the vector fill stores 4 elements at a time
    const int32_t ts      = ggml_type_size(op->type);
    const int64_t n_elems = ggml_nelements(op);

    const bool has_score  = score  != NULL;
    const bool has_blocks = blocks != NULL;
    const bool has_extra  = extra  != NULL;

    const bool vec = n_elems % 4 == 0 && bid.offs % (4*ts) == 0;

    ggml_metal_kargs_top_k_mask args = {
        /*.n_kv    =*/ n_kv,
        /*.m1      =*/ (int32_t) mask->ne[1],
        /*.m2      =*/ (int32_t) mask->ne[2],
        /*.m3      =*/ (int32_t) mask->ne[3],
        /*.n_top   =*/ n_top,
        /*.n_pick  =*/ n_pick,
        /*.n_blk   =*/ n_blk,
        /*.n_extra =*/ n_extra,
        /*.n_elems =*/ n_elems,
        /*.nb1     =*/ op->nb[1],
        /*.nb2     =*/ op->nb[2],
        /*.nb3     =*/ op->nb[3],
        /*.nbm1    =*/ mask->nb[1],
        /*.nbm2    =*/ mask->nb[2],
        /*.nbm3    =*/ mask->nb[3],
        /*.nbk0    =*/ top_k->nb[0],
        /*.nbk1    =*/ top_k->nb[1],
        /*.nbk2    =*/ top_k->nb[2],
        /*.nbk3    =*/ top_k->nb[3],
        /*.nbs0    =*/ score  ? score->nb[0]  : 0,
        /*.nbs1    =*/ score  ? score->nb[1]  : 0,
        /*.nbs2    =*/ score  ? score->nb[2]  : 0,
        /*.nbs3    =*/ score  ? score->nb[3]  : 0,
        /*.nbb0    =*/ blocks ? blocks->nb[0] : 0,
        /*.nbb1    =*/ blocks ? blocks->nb[1] : 0,
        /*.nbe0    =*/ extra  ? extra->nb[0]  : 0,
        /*.nbe1    =*/ extra  ? extra->nb[1]  : 0,
        /*.nbe2    =*/ extra  ? extra->nb[2]  : 0,
        /*.nbe3    =*/ extra  ? extra->nb[3]  : 0,
    };

    // the fill covers the whole dst, the scatter overwrites the kept cells with the mask values
    {
        auto pipeline_fill = ggml_metal_library_get_pipeline_top_k_mask(lib, op, true, false, false, false, vec);

        const int64_t n_fill  = n_elems/(vec ? 4 : 1);
        const int32_t nth_max = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_fill);

        int nth = 32; // SIMD width

        while (nth < nth_max && nth < n_fill) {
            nth *= 2;
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline_fill);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, bid, 1);

        ggml_metal_encoder_dispatch_threadgroups(enc, (n_fill + nth - 1)/nth, 1, 1, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    {
        auto pipeline = ggml_metal_library_get_pipeline_top_k_mask(lib, op, false, has_score, has_blocks, has_extra, false);

        const int32_t n_max   = n_top + n_extra;
        const int32_t nth_max = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);

        int nth = 32; // SIMD width

        while (nth < nth_max && nth < n_max) {
            nth *= 2;
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mask),  1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(top_k), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(score  ? score  : mask), 3);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(blocks ? blocks : mask), 4);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(extra  ? extra  : mask), 5);
        ggml_metal_encoder_set_buffer(enc, bid, 6);

        ggml_metal_encoder_dispatch_threadgroups(enc, op->ne[1], op->ne[2], op->ne[3], nth, 1, 1);
    }

    return 1;
}

// sig_post: the SCALE(SIGMOID(inject)) of HC_TAIL_ATTN, or null
static void ggml_metal_op_encode_hc_post_norm(
        ggml_metal_op_t ctx,
        const ggml_tensor * hp,
        const ggml_tensor * rn,
        const ggml_tensor * mul,
        const ggml_tensor * sig_post) {
    ggml_metal_encoder_t enc = ctx->enc;

    const bool postsig = sig_post != nullptr;

    const ggml_tensor * res  = hp->src[1];
    const ggml_tensor * w    = mul->src[0] == rn ? mul->src[1] : mul->src[0];

    const ggml_tensor * post = postsig ? sig_post->src[0]->src[0] : hp->src[2];

    const ggml_tensor * x    = hp->src[0];

    float eps;
    memcpy(&eps, rn->op_params, sizeof(float));

    const int32_t n_embd = (int32_t) hp->ne[0];

    ggml_metal_kargs_dsv4_hc_post_norm args = {
        /*.n_embd =*/ n_embd,
        /*.n4     =*/ n_embd/4,
        /*.eps    =*/ eps,
        /*.ne_w1  =*/ (int32_t) w->ne[1],
        /*.nb_x1  =*/ x->nb[1],
        /*.nb_r1  =*/ res->nb[1],
        /*.nb_r2  =*/ res->nb[2],
        /*.nb_p0  =*/ post->nb[0],
        /*.nb_p1  =*/ post->nb[1],
        /*.nb_d1  =*/ hp->nb[1],
        /*.nb_d2  =*/ hp->nb[2],
        /*.nb_w1  =*/ w->nb[1],
        /*.nb_y1  =*/ mul->nb[1],
        /*.nb_y2  =*/ mul->nb[2],
        /*.pscale =*/ postsig ? ggml_get_op_params_f32(sig_post, 0) : 1.0f,
        /*.pbias  =*/ postsig ? ggml_get_op_params_f32(sig_post, 1) : 0.0f,
    };

    auto pipeline = ggml_metal_library_get_pipeline_dsv4_hc_post_norm(ctx->lib, postsig);

    // same thread count as ggml_metal_op_norm, so the reduction order matches
    int nth = 32;
    while (nth < args.n4 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }
    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (args.n4 + 31)/32*32);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),    1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(res),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(post), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),    4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(hp),   5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul),  6);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, hp->ne[1], hp->ne[2], 1, nth, 1, 1);
}

// the fused kernels also access the inner nodes of the group, which the encoder does not check for concurrency
static void ggml_metal_op_concurrency_check_group(ggml_metal_op_t ctx, int idx, int n_fuse) {
    for (int i = 1; i < n_fuse - 1; ++i) {
        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
            ggml_metal_op_concurrency_reset(ctx);
            return;
        }
    }
}

static int ggml_metal_op_dsv4_hc_post_norm(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 3);

    ggml_metal_op_concurrency_check_group(ctx, idx, n_fuse);

    ggml_metal_op_encode_hc_post_norm(ctx, ctx->node(idx), ctx->node(idx + 1), ctx->node(idx + 2), nullptr);

    return n_fuse;
}

static int ggml_metal_op_hc_tail(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 5);

    ggml_metal_op_concurrency_check_group(ctx, idx, n_fuse);

    ggml_metal_op_encode_hc_post_norm(ctx, ctx->node(idx + 2), ctx->node(idx + 3), ctx->node(idx + 4), ctx->node(idx + 1));

    return n_fuse;
}

static int ggml_metal_op_norm_mul_sigmul(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 4);

    ggml_metal_op_concurrency_check_group(ctx, idx, n_fuse);

    const ggml_tensor * rn = ctx->node(idx);
    const ggml_tensor * m1 = ctx->node(idx + 1);
    const ggml_tensor * sg = ctx->node(idx + 2);
    const ggml_tensor * m2 = ctx->node(idx + 3);

    const ggml_tensor * x = rn->src[0];
    const ggml_tensor * w = m1->src[0] == rn ? m1->src[1] : m1->src[0];
    const ggml_tensor * z = sg->src[0];

    float eps;
    memcpy(&eps, rn->op_params, sizeof(float));

    ggml_metal_kargs_norm_sigmul args = {
        /*.ne00   =*/ (int32_t) rn->ne[0],
        /*.ne00_t =*/ (int32_t) rn->ne[0]/4,
        /*.ne01   =*/ (int32_t) rn->ne[1],
        /*.eps    =*/ eps,
        /*.nb01   =*/ x->nb[1],
        /*.nb02   =*/ x->nb[2],
        /*.nb03   =*/ x->nb[3],
        /*.nbz1   =*/ z->nb[1],
        /*.nbz2   =*/ z->nb[2],
        /*.nbz3   =*/ z->nb[3],
        /*.nb1    =*/ m2->nb[1],
        /*.nb2    =*/ m2->nb[2],
        /*.nb3    =*/ m2->nb[3],
        /*.silu   =*/ ggml_get_unary_op(sg) == GGML_UNARY_OP_SILU ? 1 : 0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_norm_sigmul(ctx->lib);

    // the thread count of ggml_metal_op_norm, so the reduction order matches
    int nth = 32;
    while (nth < args.ne00_t && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }
    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (args.ne00_t + 31)/32*32);

    ggml_metal_encoder_t enc = ctx->enc;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(z),  3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(m2), 4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, rn->ne[1], rn->ne[2], rn->ne[3], nth, 1, 1);

    return n_fuse;
}

// the nth of ggml_metal_op_norm: 32 for the 128 rows the checks allow, the step kernels reduce on one simdgroup
static int32_t ggml_metal_op_norm_nth(int32_t ne00_t) {
    int32_t nth = 32;
    while (nth < ne00_t && nth < 1024) {
        nth *= 2;
    }
    nth = std::min(nth, (ne00_t + 31)/32*32);
    GGML_ASSERT(nth == 32);
    return nth;
}

static int ggml_metal_op_gdn_conv_step(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 8);

    ggml_metal_op_concurrency_check_group(ctx, idx, n_fuse);

    const ggml_tensor * cc  = ctx->node(idx);
    const ggml_tensor * cpy = ctx->node(idx + 1);
    const ggml_tensor * cv  = ctx->node(idx + 2);
    const ggml_tensor * si  = ctx->node(idx + 3);
    const ggml_tensor * rq  = ctx->node(idx + 4);
    const ggml_tensor * sq  = ctx->node(idx + 5);
    const ggml_tensor * rk  = ctx->node(idx + 6);
    const ggml_tensor * sk  = ctx->node(idx + 7);

    const ggml_tensor * st   = cc->src[0];
    const ggml_tensor * xt   = cc->src[1];
    const ggml_tensor * cw   = cv->src[1];
    const ggml_tensor * cell = cpy->src[1];

    const int64_t C = cc->ne[1];

    ggml_metal_kargs_gdn_conv_step args = {
        /*.n_q     =*/ (int32_t) rq->ne[1],
        /*.ne00    =*/ (int32_t) rq->ne[0],
        /*.ne00_t  =*/ (int32_t) rq->ne[0]/4,
        /*.nth     =*/ ggml_metal_op_norm_nth((int32_t) rq->ne[0]/4),
        /*.nb_s1   =*/ st->nb[1],
        /*.nb_x1   =*/ xt->nb[1],
        /*.nb_w1   =*/ cw->nb[1],
        /*.nb_q1   =*/ sq->nb[1],
        /*.nb_k1   =*/ sk->nb[1],
        /*.eps_q   =*/ ggml_get_op_params_f32(rq, 0),
        /*.eps_k   =*/ ggml_get_op_params_f32(rk, 0),
        /*.scale_q =*/ ggml_get_op_params_f32(sq, 0),
        /*.scale_k =*/ ggml_get_op_params_f32(sk, 0),
    };

    auto pipeline = ggml_metal_library_get_pipeline_gdn_conv_step(ctx->lib);

    ggml_metal_encoder_t enc = ctx->enc;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(st),   1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(xt),   2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cw),   3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(si),   4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cell), 5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sq),   6);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sk),   7);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, C/128, 1, 1, 128, 1, 1);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: CONCAT + CPY + SSM_CONV + SILU + 2 x (RMS_NORM + SCALE)\n", __func__);
    }

    return n_fuse;
}

static int ggml_metal_op_gdn_delta_step(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 10);

    ggml_metal_op_concurrency_check_group(ctx, idx, n_fuse);

    const ggml_tensor * ad  = ctx->node(idx);
    const ggml_tensor * mu  = ctx->node(idx + 2);
    const ggml_tensor * sg  = ctx->node(idx + 3);
    const ggml_tensor * gdn = ctx->node(idx + 4);
    const ggml_tensor * cpy = ctx->node(idx + 5);
    const ggml_tensor * rn  = ctx->node(idx + 6);
    const ggml_tensor * m1  = ctx->node(idx + 7);
    const ggml_tensor * sz  = ctx->node(idx + 8);
    const ggml_tensor * m2  = ctx->node(idx + 9);

    const ggml_tensor * al = ad->src[0];
    const ggml_tensor * dt = ad->src[1];
    const ggml_tensor * a  = mu->src[1];
    const ggml_tensor * be = sg->src[0];

    const ggml_tensor * q = gdn->src[0];
    const ggml_tensor * k = gdn->src[1];
    const ggml_tensor * v = gdn->src[2];
    const ggml_tensor * s = gdn->src[5];

    const ggml_tensor * w = m1->src[0] == rn ? m1->src[1] : m1->src[0];
    const ggml_tensor * z = sz->src[0];

    const ggml_tensor * cache = cpy->src[1];

    const int32_t H = (int32_t) v->ne[1];

    ggml_metal_kargs_gdn_delta_step args = {
        /*.h_k    =*/ (int32_t) q->ne[1],
        /*.ne22   =*/ (int32_t) v->ne[2],
        /*.ne00   =*/ (int32_t) rn->ne[0],
        /*.ne00_t =*/ (int32_t) rn->ne[0]/4,
        /*.nth    =*/ ggml_metal_op_norm_nth((int32_t) rn->ne[0]/4),
        /*.nb_q1  =*/ q->nb[1],
        /*.nb_k1  =*/ k->nb[1],
        /*.nb_v1  =*/ v->nb[1],
        /*.nb_al0 =*/ al->nb[0],
        /*.nb_be0 =*/ be->ne[0] == 1 ? be->nb[1] : be->nb[0],
        /*.nb_z1  =*/ z->nb[1],
        /*.nb_o1  =*/ m2->nb[1],
        /*.eps    =*/ ggml_get_op_params_f32(rn, 0),
        /*.silu   =*/ ggml_get_unary_op(sz) == GGML_UNARY_OP_SILU ? 1 : 0,
    };

    // the smallest nr whose 128/nr simdgroups fit in one threadgroup
    int nr = 4;

    auto pipeline = ggml_metal_library_get_pipeline_gdn_delta_step(ctx->lib, nr);
    while (nr < 32 && 32*pipeline.nsg > ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nr *= 2;
        pipeline = ggml_metal_library_get_pipeline_gdn_delta_step(ctx->lib, nr);
    }
    GGML_ASSERT(32*pipeline.nsg <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    ggml_metal_encoder_t enc = ctx->enc;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(al),    1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dt),    2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(a),     3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(be),    4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(q),     5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(k),     6);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(v),     7);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(s),     8);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),     9);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(z),     10);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mu),    11);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sg),    12);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gdn),   13);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cache), 14);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(m2),    15);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, H, 1, 1, 32, pipeline.nsg, 1);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: gates + GATED_DELTA_NET + CPY + RMS_NORM + MUL + SIGMOID + MUL (%d rows per simdgroup)\n", __func__, nr);
    }

    return n_fuse;
}

static int ggml_metal_op_gdn_conv_replay(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 10);

    ggml_metal_op_concurrency_check_group(ctx, idx, n_fuse);

    const ggml_tensor * gr  = ctx->node(idx);
    const ggml_tensor * cc  = ctx->node(idx + 1);
    const ggml_tensor * cpy = ctx->node(idx + 2);
    const ggml_tensor * cv  = ctx->node(idx + 4);
    const ggml_tensor * si  = ctx->node(idx + 5);
    const ggml_tensor * rq  = ctx->node(idx + 6);
    const ggml_tensor * sq  = ctx->node(idx + 7);
    const ggml_tensor * rk  = ctx->node(idx + 8);
    const ggml_tensor * sk  = ctx->node(idx + 9);

    const ggml_tensor * hist     = gr->src[0];
    const ggml_tensor * win_cols = gr->src[1];
    const ggml_tensor * x        = cc->src[1];
    const ggml_tensor * cw       = cv->src[1];
    const ggml_tensor * hist_dst = cpy->src[1];

    const int64_t C = gr->ne[0];
    const int64_t T = x->ne[1];

    ggml_metal_kargs_gdn_conv_replay args = {
        /*.n_q     =*/ (int32_t) rq->ne[1],
        /*.n_c     =*/ (int32_t) C,
        /*.n_t     =*/ (int32_t) T,
        /*.keep    =*/ cpy->ne[1] == 3 + T ? 1 : 0,
        /*.ne00    =*/ (int32_t) rq->ne[0],
        /*.ne00_t  =*/ (int32_t) rq->ne[0]/4,
        /*.nth     =*/ ggml_metal_op_norm_nth((int32_t) rq->ne[0]/4),
        /*.nb_h1   =*/ hist->nb[1],
        /*.nb_hd1  =*/ hist_dst->nb[1],
        /*.nb_x1   =*/ x->nb[1],
        /*.nb_w1   =*/ cw->nb[1],
        /*.nb_q1   =*/ sq->nb[1],
        /*.nb_q2   =*/ sq->nb[2],
        /*.nb_k1   =*/ sk->nb[1],
        /*.nb_k2   =*/ sk->nb[2],
        /*.eps_q   =*/ ggml_get_op_params_f32(rq, 0),
        /*.eps_k   =*/ ggml_get_op_params_f32(rk, 0),
        /*.scale_q =*/ ggml_get_op_params_f32(sq, 0),
        /*.scale_k =*/ ggml_get_op_params_f32(sk, 0),
    };

    auto pipeline = ggml_metal_library_get_pipeline_gdn_conv_replay(ctx->lib);

    ggml_metal_encoder_t enc = ctx->enc;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(hist),     1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(win_cols), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),        3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cw),       4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(si),       5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(hist_dst), 6);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sq),       7);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sk),       8);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, C/128, 1, 1, 128, 1, 1);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: GET_ROWS + CONCAT + CPY + CONT + SSM_CONV + SILU + 2 x (RMS_NORM + SCALE) (T=%d)\n", __func__, (int) T);
    }

    return n_fuse;
}

static int ggml_metal_op_gdn_delta_replay(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 14);

    ggml_metal_op_concurrency_check_group(ctx, idx, n_fuse);

    const ggml_tensor * ad     = ctx->node(idx);
    const ggml_tensor * mu     = ctx->node(idx + 2);
    const ggml_tensor * sg     = ctx->node(idx + 3);
    const ggml_tensor * gdn    = ctx->node(idx + 4);
    const ggml_tensor * cpy_s  = ctx->node(idx + 5);
    const ggml_tensor * cpy_pk = ctx->node(idx + 6);
    const ggml_tensor * cpy_pv = ctx->node(idx + 7);
    const ggml_tensor * cpy_pg = ctx->node(idx + 8);
    const ggml_tensor * cpy_pb = ctx->node(idx + 9);
    const ggml_tensor * rn     = ctx->node(idx + 10);
    const ggml_tensor * m1     = ctx->node(idx + 11);
    const ggml_tensor * sz     = ctx->node(idx + 12);
    const ggml_tensor * m2     = ctx->node(idx + 13);

    const ggml_tensor * al = ad->src[0];
    const ggml_tensor * dt = ad->src[1];
    const ggml_tensor * a  = mu->src[1];
    const ggml_tensor * be = sg->src[0];

    const ggml_tensor * q     = gdn->src[0];
    const ggml_tensor * k     = gdn->src[1];
    const ggml_tensor * v     = gdn->src[2];
    const ggml_tensor * s     = gdn->src[5];
    const ggml_tensor * pk    = gdn->src[6];
    const ggml_tensor * pv    = gdn->src[7];
    const ggml_tensor * pgb   = gdn->src[8];
    const ggml_tensor * rep_n = gdn->src[9];

    const ggml_tensor * w = m1->src[0] == rn ? m1->src[1] : m1->src[0];
    const ggml_tensor * z = sz->src[0];

    const ggml_tensor * state_dst = cpy_s->src[1];
    const ggml_tensor * dst_pk    = cpy_pk->src[1];
    const ggml_tensor * dst_pv    = cpy_pv->src[1];
    const ggml_tensor * dst_pg    = cpy_pg->src[1];
    const ggml_tensor * dst_pb    = cpy_pb->src[1];

    const int32_t H = (int32_t) v->ne[1];

    int nr = 4;
    auto pipeline = ggml_metal_library_get_pipeline_gdn_delta_replay(ctx->lib, nr);
    while (nr < 32 && 32*pipeline.nsg > ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nr *= 2;
        pipeline = ggml_metal_library_get_pipeline_gdn_delta_replay(ctx->lib, nr);
    }
    GGML_ASSERT(32*pipeline.nsg <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    ggml_metal_kargs_gdn_delta_replay args = {
        /*.h_k     =*/ (int32_t) q->ne[1],
        /*.ne22    =*/ (int32_t) v->ne[2],
        /*.n_pend  =*/ ggml_get_op_params_i32(gdn, 1),
        /*.n_st    =*/ (int32_t) dst_pk->ne[2],
        /*.keep    =*/ ggml_get_op_params_i32(gdn, 2),
        /*.ne00    =*/ (int32_t) rn->ne[0],
        /*.ne00_t  =*/ (int32_t) rn->ne[0]/4,
        /*.nsg     =*/ pipeline.nsg,
        /*.silu    =*/ ggml_get_unary_op(sz) == GGML_UNARY_OP_SILU ? 1 : 0,
        /*.eps     =*/ ggml_get_op_params_f32(rn, 0),
        /*.nb_q1   =*/ q->nb[1],
        /*.nb_q2   =*/ q->nb[2],
        /*.nb_k1   =*/ k->nb[1],
        /*.nb_k2   =*/ k->nb[2],
        /*.nb_v1   =*/ v->nb[1],
        /*.nb_v2   =*/ v->nb[2],
        /*.nb_al0  =*/ al->nb[0],
        /*.nb_al1  =*/ al->nb[1],
        /*.nb_be0  =*/ be->ne[0] == 1 ? be->nb[1] : be->nb[0],
        /*.nb_be1  =*/ be->ne[0] == 1 ? be->nb[2] : be->nb[1],
        /*.nb_pk1  =*/ pk->nb[1],
        /*.nb_pk2  =*/ pk->nb[2],
        /*.nb_pv1  =*/ pv->nb[1],
        /*.nb_pv2  =*/ pv->nb[2],
        /*.nb_pgb1 =*/ pgb->nb[1],
        /*.nb_pgb2 =*/ pgb->nb[2],
        /*.nb_dpv1 =*/ dst_pv->nb[1],
        /*.nb_dpv2 =*/ dst_pv->nb[2],
        /*.nb_dpg1 =*/ dst_pg->nb[1],
        /*.nb_dpg2 =*/ dst_pg->nb[2],
        /*.nb_dpb1 =*/ dst_pb->nb[1],
        /*.nb_dpb2 =*/ dst_pb->nb[2],
        /*.nb_z1   =*/ z->nb[1],
        /*.nb_z2   =*/ z->nb[2],
        /*.nb_o1   =*/ m2->nb[1],
        /*.nb_o2   =*/ m2->nb[2],
    };

    ggml_metal_encoder_t enc = ctx->enc;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(al),        1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dt),        2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(a),         3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(be),        4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(q),         5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(k),         6);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(v),         7);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(s),         8);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pk),        9);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pv),       10);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pgb),      11);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rep_n),    12);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),        13);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(z),        14);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(state_dst), 15);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst_pv),   16);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst_pg),   17);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst_pb),   18);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(m2),       19);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, H, 1, 1, 32, pipeline.nsg, 1);

    // Ensure all v-head threadgroups finish replaying pk before spk is updated in-place.
    ggml_metal_op_concurrency_reset(ctx);

    {
        ggml_metal_kargs_gdn_spk_store kargs_pk = {
            /*.h_k     =*/ (int32_t) q->ne[1],
            /*.n_st    =*/ (int32_t) dst_pk->ne[2],
            /*.nb_k1   =*/ k->nb[1],
            /*.nb_k2   =*/ k->nb[2],
            /*.nb_dpk1 =*/ dst_pk->nb[1],
            /*.nb_dpk2 =*/ dst_pk->nb[2],
        };

        auto pipeline_pk = ggml_metal_library_get_pipeline_gdn_spk_store(ctx->lib);

        ggml_metal_encoder_set_pipeline(enc, pipeline_pk);
        ggml_metal_encoder_set_bytes   (enc, &kargs_pk, sizeof(kargs_pk), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(k),      1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst_pk), 2);

        ggml_metal_encoder_dispatch_threadgroups(enc, kargs_pk.h_k, kargs_pk.n_st, 1, 32, 1, 1);
    }

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: gates + GATED_DELTA_NET(replay) + 5 x CPY + NORM_MUL_SIGMUL (T=%d, nr=%d)\n",
                __func__, (int) v->ne[2], nr);
    }

    return n_fuse;
}

int ggml_metal_op_dsv4_hc(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (op->op == GGML_OP_DSV4_HC_POST) {
        if (ctx->use_fusion()) {
            int n = 1;
            const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
            if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_HC_POST_NORM_MUL) {
                ctx->count_fusions(fusion);
                return ggml_metal_op_dsv4_hc_post_norm(ctx, idx, n);
            }
        }
    }

    ggml_metal_encoder_t enc = ctx->enc;
    auto pipeline = ggml_metal_library_get_pipeline_dsv4_hc(ctx->lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);

    switch (op->op) {
        case GGML_OP_DSV4_HC_COMB:
            {
                const ggml_tensor * mixes = op->src[0];
                const ggml_tensor * scale = op->src[1];
                const ggml_tensor * base  = op->src[2];

                GGML_ASSERT(mixes->type == GGML_TYPE_F32);
                GGML_ASSERT(scale->type == GGML_TYPE_F32);
                GGML_ASSERT(base->type  == GGML_TYPE_F32);
                GGML_ASSERT(op->type    == GGML_TYPE_F32);
                GGML_ASSERT(mixes->ne[0] == 24);
                GGML_ASSERT(op->ne[0] == 4 && op->ne[1] == 4);

                ggml_metal_kargs_dsv4_hc_comb args = {
                    /*.n_tokens =*/ (int32_t) mixes->ne[1],
                    /*.n_iter   =*/ ggml_get_op_params_i32(op, 1),
                    /*.nb_m0    =*/ mixes->nb[0],
                    /*.nb_m1    =*/ mixes->nb[1],
                    /*.nb_s0    =*/ scale->nb[0],
                    /*.nb_b0    =*/ base->nb[0],
                    /*.nb_d0    =*/ op->nb[0],
                    /*.nb_d1    =*/ op->nb[1],
                    /*.nb_d2    =*/ op->nb[2],
                    /*.eps      =*/ ggml_get_op_params_f32(op, 0),
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mixes), 1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(scale), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(base),  3);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),    4);

                // One SIMDgroup owns one 4x4 Sinkhorn matrix. Packing up to four
                // independent tokens per threadgroup keeps both decode and prompt
                // dispatches compact without any threadgroup-memory synchronization.
                const int nsg = std::min(4, args.n_tokens);
                ggml_metal_encoder_dispatch_threadgroups(
                        enc, (args.n_tokens + nsg - 1)/nsg, 1, 1, 32, nsg, 1);
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                const ggml_tensor * x       = op->src[0];
                const ggml_tensor * weights = op->src[1];

                GGML_ASSERT(x->type       == GGML_TYPE_F32);
                GGML_ASSERT(weights->type == GGML_TYPE_F32);
                GGML_ASSERT(op->type      == GGML_TYPE_F32);

                ggml_metal_kargs_dsv4_hc_pre args = {
                    /*.n_embd   =*/ (int32_t) x->ne[0],
                    /*.n_tokens =*/ (int32_t) x->ne[2],
                    /*.nb_x0    =*/ x->nb[0],
                    /*.nb_x1    =*/ x->nb[1],
                    /*.nb_x2    =*/ x->nb[2],
                    /*.nb_w0    =*/ weights->nb[0],
                    /*.nb_w1    =*/ weights->nb[1],
                    /*.nb_w2    =*/ weights->nb[2],
                    /*.nb_d0    =*/ op->nb[0],
                    /*.nb_d1    =*/ op->nb[1],
                    /*.scale    =*/ ggml_get_op_params_f32(op, 0),
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x),       1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(weights), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),      3);

                const int n_tiles = (args.n_embd + 31)/32;
                const int nsg = std::min(4, n_tiles);
                ggml_metal_encoder_dispatch_threadgroups(
                        enc, (n_tiles + nsg - 1)/nsg, args.n_tokens, 1, 32, nsg, 1);
            } break;
        case GGML_OP_DSV4_HC_POST:
            {
                const ggml_tensor * x        = op->src[0];
                const ggml_tensor * residual = op->src[1];
                const ggml_tensor * post     = op->src[2];
                const ggml_tensor * comb     = op->src[3];

                GGML_ASSERT(x->type        == GGML_TYPE_F32);
                GGML_ASSERT(residual->type == GGML_TYPE_F32);
                GGML_ASSERT(post->type     == GGML_TYPE_F32);
                GGML_ASSERT(op->type       == GGML_TYPE_F32);
                GGML_ASSERT(residual->ne[1] == 4);

                ggml_metal_kargs_dsv4_hc_post args = {
                    /*.n_embd   =*/ (int32_t) x->ne[0],
                    /*.n_tokens =*/ (int32_t) x->ne[1],
                    /*.nb_x0    =*/ x->nb[0],
                    /*.nb_x1    =*/ x->nb[1],
                    /*.nb_r0    =*/ residual->nb[0],
                    /*.nb_r1    =*/ residual->nb[1],
                    /*.nb_r2    =*/ residual->nb[2],
                    /*.nb_p0    =*/ post->nb[0],
                    /*.nb_p1    =*/ post->nb[1],
                    /*.nb_c0    =*/ comb ? comb->nb[0] : 0,
                    /*.nb_c1    =*/ comb ? comb->nb[1] : 0,
                    /*.nb_c2    =*/ comb ? comb->nb[2] : 0,
                    /*.nb_d0    =*/ op->nb[0],
                    /*.nb_d1    =*/ op->nb[1],
                    /*.nb_d2    =*/ op->nb[2],
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x),        1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(residual), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(post),     3);
                if (comb) {
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(comb), 4);
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),   5);
                } else {
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),   4);
                }

                const int n_tiles = (args.n_embd + 31)/32;
                const int nsg = std::min(4, n_tiles);
                ggml_metal_encoder_dispatch_threadgroups(
                        enc, (n_tiles + nsg - 1)/nsg, args.n_tokens, 1, 32, nsg, 1);
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    return 1;
}

int ggml_metal_op_soft_max(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_TOPK_MOE) {
            return ggml_metal_op_topk_moe(ctx, idx);
        }
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float scale;
    float max_bias;

    memcpy(&scale,    ((const int32_t *) op->op_params) + 0, sizeof(scale));
    memcpy(&max_bias, ((const int32_t *) op->op_params) + 1, sizeof(max_bias));

    const uint32_t n_head      = op->src[0]->ne[2];
    const  int32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    // softmax

    ggml_metal_kargs_soft_max args = {
        /*.ne00        =*/ ne00,
        /*.ne01        =*/ ne01,
        /*.ne02        =*/ ne02,
        /*.nb01        =*/ nb01,
        /*.nb02        =*/ nb02,
        /*.nb03        =*/ nb03,
        /*.ne11        =*/ ne11,
        /*.ne12        =*/ ne12,
        /*.ne13        =*/ ne13,
        /*.nb11        =*/ nb11,
        /*.nb12        =*/ nb12,
        /*.nb13        =*/ nb13,
        /*.nb1         =*/ nb1,
        /*.nb2         =*/ nb2,
        /*.nb3         =*/ nb3,
        /*.scale       =*/ scale,
        /*.max_bias    =*/ max_bias,
        /*.m0          =*/ m0,
        /*.m1          =*/ m1,
        /*.n_head_log2 =*/ n_head_log2,
    };

    auto pipeline = ggml_metal_library_get_pipeline_soft_max(lib, op);

    int nth = 32; // SIMD width

    if (ne00%4 == 0) {
        while (nth < ne00/4 && nth*ne01*ne02*ne03 < 256) {
            nth *= 2;
        }
    } else {
        while (nth < ne00 && nth*ne01*ne02*ne03 < 256) {
            nth *= 2;
        }
    }

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    if (op->src[1]) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    } else {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 2);
    }
    if (op->src[2]) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    } else {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 3);
    }
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 4);

    if (ne00 <= N_SHORT_ROW_NCOLS) {
        const int nth = 256;

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01*ne02 + nth - 1)/nth, 1, ne03, nth, 1, 1);

        return 1;
    }

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_ssm_conv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    int n_fuse = 1;
    bool use_silu = false;

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SSM_CONV_SILU) {
            n_fuse = n;
            use_silu = true;

            ctx->count_fusions(fusion);
        }
    }

    ggml_metal_kargs_ssm_conv args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.ne11 =*/ ne11,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
    };

    const ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(n_fuse > 1 ? ctx->node(idx + n_fuse - 1) : op);

    // Use batched kernel for prefill (ne1 > 1) to reduce threadgroup dispatch overhead
    const bool use_batched = (ne1 > 1);

    if (use_batched) {
        // Determine the smallest power of 2 that's >= ne1, but <= 256
        int BATCH_SIZE;
        if      (ne1 > 128) BATCH_SIZE = 256;
        else if (ne1 > 64 ) BATCH_SIZE = 128;
        else if (ne1 > 32 ) BATCH_SIZE = 64;
        else if (ne1 > 16 ) BATCH_SIZE = 32;
        else if (ne1 > 8  ) BATCH_SIZE = 16;
        else if (ne1 > 4  ) BATCH_SIZE = 8;
        else                BATCH_SIZE = 2;

        auto pipeline = ggml_metal_library_get_pipeline_ssm_conv_batched(lib, op, BATCH_SIZE, (int32_t) ne10, use_silu);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst, 3);

        // Dispatch: ne01 rows, ceil(ne1/BATCH_SIZE) token batches, ne02 sequences
        // Each threadgroup has BATCH_SIZE threads, each handling one token
        const int n_token_batches = (ne1 + BATCH_SIZE - 1) / BATCH_SIZE;
        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, n_token_batches, ne02, BATCH_SIZE, 1, 1);
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_ssm_conv(lib, op, (int32_t) ne10, use_silu);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst, 3);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne1, ne02, 1, 1, 1);
    }

    if (n_fuse > 1 && ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: SSM_CONV + UNARY\n", __func__);
    }

    return n_fuse;
}

int ggml_metal_op_ssm_scan(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;
    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);
    GGML_TENSOR_LOCALS( int32_t, ne4, op->src[4], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb4, op->src[4], nb);
    GGML_TENSOR_LOCALS( int32_t, ne5, op->src[5], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb5, op->src[5], nb);
    GGML_TENSOR_LOCALS( int32_t, ne6, op->src[6], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb6, op->src[6], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const ggml_tensor * src3 = op->src[3];
    const ggml_tensor * src4 = op->src[4];
    const ggml_tensor * src5 = op->src[5];
    const ggml_tensor * src6 = op->src[6];

    GGML_ASSERT(src3);
    GGML_ASSERT(src4);
    GGML_ASSERT(src5);
    GGML_ASSERT(src6);

    const int64_t d_state      = ne00;
    const int64_t d_inner      = ne01;
    const int64_t n_head       = ne02;
    const int64_t n_group      = ne41;
    const int64_t n_seq_tokens = ne12;
    const int64_t n_seqs       = ne13;
    const int64_t K            = ggml_get_op_params_i32(op, 0);

    GGML_ASSERT(K >= 1);
    GGML_ASSERT(ggml_nelements(op->src[1]) + K*d_state*d_inner*n_head*n_seqs == ggml_nelements(op));

    ggml_metal_kargs_ssm_scan args = {
        /*.d_state      =*/ d_state,
        /*.d_inner      =*/ d_inner,
        /*.n_head       =*/ n_head,
        /*.n_group      =*/ n_group,
        /*.n_seq_tokens =*/ n_seq_tokens,
        /*.n_seq_tokens_total =*/ n_seq_tokens,
        /*.token_offset =*/ 0,
        /*.n_seqs       =*/ n_seqs,
        /*.K            =*/ K,
        /*.s_off        =*/ ggml_nelements(op->src[1]) * sizeof(float),
        /*.nb00         =*/ nb00,
        /*.nb01         =*/ nb01,
        /*.nb02         =*/ nb02,
        /*.nb03         =*/ nb03,
        /*.nb10         =*/ nb10,
        /*.nb11         =*/ nb11,
        /*.nb12         =*/ nb12,
        /*.ns12         =*/ nb12/nb10,
        /*.nb13         =*/ nb13,
        /*.nb20         =*/ nb20,
        /*.nb21         =*/ nb21,
        /*.ns21         =*/ nb21/nb20,
        /*.nb22         =*/ nb22,
        /*.ne30         =*/ ne30,
        /*.nb31         =*/ nb31,
        /*.nb41         =*/ nb41,
        /*.nb42         =*/ nb42,
        /*.ns42         =*/ nb42/nb40,
        /*.nb43         =*/ nb43,
        /*.nb51         =*/ nb51,
        /*.nb52         =*/ nb52,
        /*.ns52         =*/ nb52/nb50,
        /*.nb53         =*/ nb53,
        /*.nb0          =*/ nb0,
    };

    constexpr int64_t CHUNK = OP_SSM_SCAN_SSD_CS;

    const int64_t snap_reserve = K > 1 ? K : 0; // tokens reserved for sequential kernel rollback snapshots
    const int64_t mma_tokens = ((n_seq_tokens - snap_reserve) / CHUNK) * CHUNK; // largest multiple of CHUNK that leaves snap_reserve for the tail
    const bool use_mma =
        mma_tokens > 0 &&
        ne30 == 1 && // checks that A tensor is set to scalar decay per head (A shape {1, n_head})
        props_dev->has_simdgroup_mm && // hardware check for M1 or newer
        d_state % 8 == 0 && // d_state must be multiple of 8 to align with simdgroup_float 8x8 tiles
        d_inner == OP_SSM_SCAN_SSD_HD; // mma kernel is specialized for the Mamba-2 head dim; this checks it

    const auto dispatch = [&](ggml_metal_pipeline_with_params pipeline, int64_t nth, int64_t n_tg_x) {
        GGML_ASSERT(nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        GGML_ASSERT(pipeline.smem <= props_dev->max_theadgroup_memory_size);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), 4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), 5);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), 6);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[6]), 7);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         8);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, n_tg_x, n_head, n_seqs, nth, 1, 1);
    };

    if (!use_mma) {
        dispatch(ggml_metal_library_get_pipeline_ssm_scan(lib, op, false), d_state, d_inner);
        return 1;
    }

    args.n_seq_tokens = mma_tokens;
    dispatch(
        ggml_metal_library_get_pipeline_ssm_scan_ssd_mma(lib, op),
        OP_SSM_SCAN_SSD_NSG*32,
        1);

    if (mma_tokens < n_seq_tokens) {
        ggml_metal_op_concurrency_reset(ctx);

        args.n_seq_tokens = n_seq_tokens - mma_tokens;
        args.token_offset = mma_tokens;
        dispatch(ggml_metal_library_get_pipeline_ssm_scan(lib, op, true), d_state, d_inner);
    }

    return 1;
}

int ggml_metal_op_rwkv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int64_t B = op->op == GGML_OP_RWKV_WKV6 ? op->src[5]->ne[1] : op->src[6]->ne[1];
    const int64_t T = op->src[0]->ne[2];
    const int64_t C = op->ne[0];
    const int64_t H = op->src[0]->ne[1];

    auto pipeline = ggml_metal_library_get_pipeline_rwkv(lib, op);

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), ida++);
    if (op->op == GGML_OP_RWKV_WKV7) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[6]), ida++);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &B, sizeof(B), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &T, sizeof(T), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &C, sizeof(C), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &H, sizeof(H), ida++);

    ggml_metal_encoder_dispatch_threadgroups(enc, B * H, 1, 1, C/H, 1, 1);

    return 1;
}

// GGML_METAL_GDN_BLOCKS
static bool ggml_metal_op_gated_delta_net_use_blocks(const ggml_tensor * op, bool has_tensor) {
    const int64_t n_min = ggml_metal_gdn_blocks_min();

    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * v = op->src[2];
    const ggml_tensor * g = op->src[3];

    return has_tensor && n_min > 0 && v->ne[2] >= n_min && v->ne[0] == 128 && g->ne[0] == 1 &&
        ggml_get_op_params_i32(op, 0) == 1 && // one state, the one after the last token
        (op->src[6] == nullptr || ggml_get_op_params_i32(op, 2) == 0) &&
        q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32 &&
        q->nb[0] == sizeof(float) && k->nb[0] == sizeof(float) && v->nb[0] == sizeof(float);
}

size_t ggml_metal_op_gated_delta_net_extra_coef(const ggml_tensor * op, bool has_tensor) {
    if (!ggml_metal_op_gated_delta_net_use_blocks(op, has_tensor)) {
        return 0;
    }

    const ggml_tensor * v = op->src[2];

    return (size_t) OP_GDN_BLOCK_COEF_SIZE*((v->ne[2] + OP_GDN_BLOCK_NT - 1)/OP_GDN_BLOCK_NT)*v->ne[1]*v->ne[3];
}

int ggml_metal_op_gated_delta_net(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool use_fusion = ctx->use_fusion();
    const int  debug_fusion = ggml_metal_fusion_info_debug(ctx->finfo);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_gated_delta_net(lib, op);

    // when fused with the trailing cache cpy, the snapshots are written straight into the
    // recurrent cache and the cpy is skipped (see GGML_METAL_FUSION_GDN_CACHE)
    ggml_metal_buffer_id bid_out = ggml_metal_get_buffer_id(op);
    uint64_t nb_out = 0;
    int n_fuse = 1;

    if (use_fusion) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_GDN_CACHE) {
            const ggml_tensor * dst_cache = ctx->node(idx + 1)->src[1]; // cache view

            bid_out = ggml_metal_get_buffer_id(dst_cache);
            nb_out  = dst_cache->nb[2]/sizeof(float);
            n_fuse = 2;

            ctx->count_fusions(fusion);

            if (debug_fusion > 1) {
                GGML_LOG_DEBUG("%s: fuse: GATED_DELTA_NET + CPY\n", __func__);
            }
        }
    }

    // replay of pending tokens, see ggml_gated_delta_net_ext
    const ggml_tensor * pk  = op->src[6];
    const ggml_tensor * pv  = op->src[7];
    const ggml_tensor * pgb = op->src[8];
    const ggml_tensor * rep = op->src[9];

    int ida = 0;

    ggml_metal_kargs_gated_delta_net args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne20 =*/ ne20,
        /*.ne21 =*/ ne21,
        /*.ne22 =*/ ne22,
        /*.ne23 =*/ ne23,
        /*.nb20 =*/ nb20,
        /*.nb21 =*/ nb21,
        /*.nb22 =*/ nb22,
        /*.nb23 =*/ nb23,
        /*.ns02 =*/ (int32_t) (nb02/sizeof(float)),
        /*.ns12 =*/ (int32_t) (nb12/sizeof(float)),
        /*.ns22 =*/ (int32_t) (nb22/sizeof(float)),
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.nb_out =*/ nb_out,
        /*.n_pend =*/ pk  ? ggml_get_op_params_i32(op, 1) : 0,
        /*.keep   =*/ pk  ? ggml_get_op_params_i32(op, 2) : 0,
        /*.nb61   =*/ pk  ? pk->nb[1]  : 0,
        /*.nb62   =*/ pk  ? pk->nb[2]  : 0,
        /*.nb63   =*/ pk  ? pk->nb[3]  : 0,
        /*.nb71   =*/ pv  ? pv->nb[1]  : 0,
        /*.nb72   =*/ pv  ? pv->nb[2]  : 0,
        /*.nb73   =*/ pv  ? pv->nb[3]  : 0,
        /*.nb81   =*/ pgb ? pgb->nb[1] : 0,
        /*.nb82   =*/ pgb ? pgb->nb[2] : 0,
        /*.nb83   =*/ pgb ? pgb->nb[3] : 0,
    };

    // an older OS does not have the kernels
    if (ggml_metal_op_gated_delta_net_use_blocks(op, ggml_metal_device_get_props(ctx->dev)->has_tensor) && ggml_metal_library_has_function(lib, "kernel_gdn_blocks_f32")) {
        ggml_metal_buffer_id bid_coef = ggml_metal_get_buffer_id(op);
        bid_coef.offs += GGML_PAD(ggml_nbytes(op), 32);

        static const bool logged = [] {
            GGML_LOG_INFO("ggml_metal: the gated delta net of a prompt runs in blocks on the matrix units (GGML_METAL_GDN_BLOCKS)\n");
            return true;
        }();
        (void) logged;

        ggml_metal_encoder_set_pipeline(enc, ggml_metal_library_get_pipeline_by_name(lib, "kernel_gdn_blocks_prep"));
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args),                  0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1); // q
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2); // k
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), 3); // gate
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), 4); // beta
        ggml_metal_encoder_set_buffer  (enc, bid_coef,                             5);

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne22 + OP_GDN_BLOCK_NT - 1)/OP_GDN_BLOCK_NT, ne21, ne23, 32, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);

        ggml_metal_encoder_set_pipeline(enc, ggml_metal_library_get_pipeline_by_name(lib, "kernel_gdn_blocks_f32"));
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args),                  0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1); // q
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2); // k
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3); // v
        ggml_metal_encoder_set_buffer  (enc, bid_coef,                             4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), 5); // state
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         6); // dst (attn)
        ggml_metal_encoder_set_buffer  (enc, bid_out,                              7); // state_out
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pk  ? pk  : op->src[0]), 8);  // pend_k
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pv  ? pv  : op->src[0]), 9);  // pend_v
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pgb ? pgb : op->src[0]), 10); // pend_gb
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rep ? rep : op->src[0]), 11); // n_rep

        ggml_metal_encoder_dispatch_threadgroups(enc, 1, ne21, ne23, 32, ne20/OP_GDN_BLOCK_NR, 1);

        return n_fuse;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args),                  ida++); // args
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++); // q
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++); // k
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++); // v
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++); // gate
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++); // beta
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), ida++); // state
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         ida++); // dst (attn)
    ggml_metal_encoder_set_buffer  (enc, bid_out,                              ida++); // state_out
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pk  ? pk  : op->src[0]), ida++); // pend_k
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pv  ? pv  : op->src[0]), ida++); // pend_v
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pgb ? pgb : op->src[0]), ida++); // pend_gb
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rep ? rep : op->src[0]), ida++); // n_rep

    const int nsg = pipeline.nsg;

    ggml_metal_encoder_dispatch_threadgroups(enc, op->src[2]->ne[0]/nsg, op->src[2]->ne[1], op->src[2]->ne[3], 32, nsg, 1);

    return n_fuse;
}

int ggml_metal_op_solve_tri(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_solve_tri args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_solve_tri(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    const int nsg = pipeline.nsg;

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne10 + nsg - 1)/nsg, ne02, ne03, 32, nsg, 1);

    return 1;
}

int ggml_metal_op_set(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    const size_t pnb1 = ((const int32_t *) op->op_params)[0];
    const size_t pnb2 = ((const int32_t *) op->op_params)[1];
    const size_t pnb3 = ((const int32_t *) op->op_params)[2];
    const size_t offs = ((const int32_t *) op->op_params)[3];

    const bool inplace = (bool) ((const int32_t *) op->op_params)[4];

    if (!inplace) {
        // run a separate kernel to cpy src->dst
        // not sure how to avoid this
        // TODO: make a simpler cpy_bytes kernel

        //const id<MTLComputePipelineState> pipeline = ctx->pipelines[GGML_METAL_PIPELINE_TYPE_CPY_F32_F32].obj;
        auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type);

        ggml_metal_kargs_cpy args = {
            /*.nk0  =*/ ne00,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.ne2  =*/ ne2,
            /*.ne3  =*/ ne3,
            /*.nb0  =*/ nb0,
            /*.nb1  =*/ nb1,
            /*.nb2  =*/ nb2,
            /*.nb3  =*/ nb3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[1]->type, op->type);

    GGML_ASSERT(ne10 % ggml_blck_size(op->src[1]->type) == 0);

    int64_t nk0 = ne10;
    if (ggml_is_quantized(op->src[1]->type)) {
        nk0 = ne10/16;
    } else if (ggml_is_quantized(op->type)) {
        nk0 = ne10/ggml_blck_size(op->type);
    }

    int nth = std::min<int>(nk0*ne11, 256);

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;

    // TODO: relax this constraint in the future
    if (ggml_blck_size(op->src[1]->type) == 1 && ggml_blck_size(op->type) == 1) {
        if (nth > nk0) {
            nrptg = (nth + nk0 - 1)/nk0;
            nth   = nk0;

            if (nrptg*nth > 256) {
                nrptg--;
            }
        }
    }

    nth = std::min<int>(nth, nk0);

    ggml_metal_kargs_cpy args = {
        /*.nk0  =*/ nk0,
        /*.ne00 =*/ ne10,
        /*.ne01 =*/ ne11,
        /*.ne02 =*/ ne12,
        /*.ne03 =*/ ne13,
        /*.nb00 =*/ nb10,
        /*.nb01 =*/ nb11,
        /*.nb02 =*/ nb12,
        /*.nb03 =*/ nb13,
        /*.ne0  =*/ ne10,
        /*.ne1  =*/ ne11,
        /*.ne2  =*/ ne12,
        /*.ne3  =*/ ne13,
        /*.nb0  =*/ ggml_element_size(op),
        /*.nb1  =*/ pnb1,
        /*.nb2  =*/ pnb2,
        /*.nb3  =*/ pnb3,
    };

    const int nw0 = nrptg == 1 ? (nk0 + nth - 1)/nth : 1;

    bid_dst.offs += offs;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*(ne11 + nrptg - 1)/nrptg, ne12, ne13, nth, nrptg, 1);

    return 1;
}

// GGML_METAL_CONV_ROWS: CONCAT + CPY + SSM_CONV + SILU, or CONT + SSM_CONV + SILU
static int ggml_metal_op_conv_rows(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * src = ctx->node(idx);
    const ggml_tensor * cv  = ctx->node(idx + n_fuse - 2);
    const ggml_tensor * si  = ctx->node(idx + n_fuse - 1);
    const ggml_tensor * w   = cv->src[1];

    const bool has_cell = src->op == GGML_OP_CONCAT;

    // the rows: behind the history in the transposed CONT source, or the second source of the CONCAT
    const ggml_tensor * xt = has_cell ? src->src[1] : src->src[0];

    ggml_metal_buffer_id bid_h = ggml_metal_get_buffer_id(src->src[0]);
    ggml_metal_buffer_id bid_x = ggml_metal_get_buffer_id(xt);
    if (!has_cell) {
        bid_x.offs += 3*xt->nb[0];
    }

    ggml_metal_kargs_conv_rows args = {
        /*.n_ch     =*/ (int32_t) cv->ne[0],
        /*.n_tokens =*/ (int32_t) cv->ne[1],
        /*.nb_hc    =*/ src->src[0]->nb[1],
        /*.nb_ht    =*/ src->src[0]->nb[0],
        /*.nb_x     =*/ xt->nb[0],
        /*.nb_w     =*/ w->nb[1],
        /*.nb_d     =*/ si->nb[1],
    };

    static const bool logged = [] {
        GGML_LOG_INFO("ggml_metal: the short convolution reads token rows (GGML_METAL_CONV_ROWS)\n");
        return true;
    }();
    (void) logged;

    ggml_metal_encoder_set_pipeline(enc, ggml_metal_library_get_pipeline_by_name(ctx->lib, "kernel_ssm_conv_rows_silu_f32"));
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_h, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_x, 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),  3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(si), 4);

    ggml_metal_encoder_dispatch_threadgroups(enc, (args.n_ch/4 + 127)/128, (args.n_tokens + 15)/16, 1, 128, 1, 1);

    if (has_cell) {
        // the cell may be the memory of the history
        ggml_metal_op_concurrency_reset(ctx);

        ggml_metal_encoder_set_pipeline(enc, ggml_metal_library_get_pipeline_by_name(ctx->lib, "kernel_ssm_conv_rows_tail_f32"));
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_x, 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ctx->node(idx + 1)->src[1]), 2);

        const int nth = 32;
        GGML_ASSERT(args.n_ch % nth == 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, args.n_ch/nth, 1, 1, nth, 1, 1);
    }

    return n_fuse;
}

int ggml_metal_op_cpy(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (op->op == GGML_OP_CONT && ggml_metal_conv_rows_min() > 0 && ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_CONV_ROWS_CONT) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_conv_rows(ctx, idx, n);
        }
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const ggml_type tsrc = op->src[0]->type;
    const ggml_type tdst = op->type;

    // source contiguous along dim 1 (e.g. ggml_cont(ggml_transpose(x))): copy in 32x32 tiles, so reads and writes are both coalesced
    // only when the tiles are at least a quarter full, smaller matrices are faster with the regular kernel
    const bool use_transpose =
        (tsrc == GGML_TYPE_F32 || tsrc == GGML_TYPE_F16 || tsrc == GGML_TYPE_BF16) &&
        (tdst == GGML_TYPE_F32 || tdst == GGML_TYPE_F16 || tdst == GGML_TYPE_BF16) &&
        ggml_are_same_shape(op->src[0], op) &&
        std::min<int64_t>(ne00, 32)*std::min<int64_t>(ne01, 32) >= 256 &&
        nb01 == ggml_type_size(tsrc) && nb00 >= ne01*nb01 && nb0 == ggml_type_size(tdst);

    auto pipeline = use_transpose ?
        ggml_metal_library_get_pipeline_cpy_transpose(lib, tsrc, tdst) :
        ggml_metal_library_get_pipeline_cpy(lib, tsrc, tdst);

    GGML_ASSERT(ne00 % ggml_blck_size(op->src[0]->type) == 0);

    // a contiguous copy is one long row, whatever the two shapes are
    const bool is_row =
        ggml_blck_size(op->src[0]->type) == 1 && ggml_blck_size(op->type) == 1 &&
        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op) && ggml_nelements(op) <= INT32_MAX;

    const int32_t n0 = is_row ? ggml_nelements(op) : ne00;
    const int32_t n1 = is_row ? 1 : ne01;
    const int32_t n2 = is_row ? 1 : ne02;
    const int32_t n3 = is_row ? 1 : ne03;

    int64_t nk0 = n0;
    if (ggml_is_quantized(op->src[0]->type)) {
        nk0 = ne00/16;
    } else if (ggml_is_quantized(op->type)) {
        nk0 = ne00/ggml_blck_size(op->type);
    }

    int nth = std::min<int64_t>(nk0*n1, 256);

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;

    // TODO: relax this constraint in the future
    if (ggml_blck_size(op->src[0]->type) == 1 && ggml_blck_size(op->type) == 1) {
        if (nth > nk0) {
            nrptg = (nth + nk0 - 1)/nk0;
            nth   = nk0;

            if (nrptg*nth > 256) {
                nrptg--;
            }
        }
    }

    nth = std::min<int>(nth, nk0);

    ggml_metal_kargs_cpy args = {
        /*.nk0  =*/ nk0,
        /*.ne00 =*/ n0,
        /*.ne01 =*/ n1,
        /*.ne02 =*/ n2,
        /*.ne03 =*/ n3,
        /*.nb00 =*/ is_row ? ggml_type_size(op->src[0]->type) : nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ is_row ? n0 : ne0,
        /*.ne1  =*/ is_row ? n1 : ne1,
        /*.ne2  =*/ is_row ? n2 : ne2,
        /*.ne3  =*/ is_row ? n3 : ne3,
        /*.nb0  =*/ is_row ? ggml_type_size(op->type) : nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    const int nw0 = nrptg == 1 ? (nk0 + nth - 1)/nth : 1;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    if (use_transpose) {
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*33*sizeof(float), 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (ne00 + 31)/32, (ne01 + 31)/32, ne02*ne03, 32, 8, 1);
    } else {
        ggml_metal_encoder_dispatch_threadgroups(enc, nw0*(n1 + nrptg - 1)/nrptg, n2, n3, nth, nrptg, 1);
    }

    return 1;
}

int ggml_metal_op_pool_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t * opts = op->op_params;
    ggml_op_pool op_pool = (ggml_op_pool) opts[0];

    const int32_t k0 = opts[1];
    const int32_t s0 = opts[2];
    const int32_t p0 = opts[3];

    const int64_t IW = op->src[0]->ne[0];
    const int64_t OW = op->ne[0];

    const int64_t np = ggml_nelements(op);

    ggml_metal_kargs_pool_1d args_pool_1d = {
        /* .k0 = */  k0,
        /* .s0 = */  s0,
        /* .p0 = */  p0,
        /* .IW = */  IW,
        /* .OW = */  OW,
        /* .np = */  np
    };

    auto pipeline = ggml_metal_library_get_pipeline_pool_1d(lib, op, op_pool);

    const int nth = std::min(256, std::max(1, k0));
    const int ntg = (int) np;

    const size_t smem = op_pool == GGML_OP_POOL_AVG ?
        2*32*sizeof(float) :
        32*sizeof(float);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args_pool_1d, sizeof(args_pool_1d),  0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_fwht(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    ggml_tensor * src1 = op->src[1];

    const int64_t n = src1->ne[0];
    const int64_t nrows = ggml_nrows(src1);

    ggml_metal_kargs_fwht args = {
        /*.nrows = */ (int32_t) nrows,
    };

    auto pipeline = ggml_metal_library_get_pipeline_fwht(lib, n, src1->type);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(src1), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 2);

    const int th_max = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    const int simd_size = 32;

    if (n >= GGML_METAL_FWHT_TG_MIN_N) {
        GGML_ASSERT(th_max >= GGML_METAL_FWHT_TG_NT);
        ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, GGML_METAL_FWHT_TG_NT, 1, 1);

        return 1;
    }

    int sg_per_tg = 2;
    sg_per_tg = std::min(sg_per_tg, th_max/simd_size);
    sg_per_tg = std::max(sg_per_tg, 1);

    const int64_t n_tg = (nrows + sg_per_tg - 1) / sg_per_tg;
    ggml_metal_encoder_dispatch_threadgroups(enc, n_tg, 1, 1, 32*sg_per_tg, 1, 1);

    return 1;
}

int ggml_metal_op_pool_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t * opts = op->op_params;
    ggml_op_pool op_pool = (ggml_op_pool) opts[0];

    const int32_t k0 = opts[1];
    const int32_t k1 = opts[2];
    const int32_t s0 = opts[3];
    const int32_t s1 = opts[4];
    const int32_t p0 = opts[5];
    const int32_t p1 = opts[6];

    const int64_t IH = op->src[0]->ne[1];
    const int64_t IW = op->src[0]->ne[0];

    const int64_t N  = op->ne[3];
    const int64_t OC = op->ne[2];
    const int64_t OH = op->ne[1];
    const int64_t OW = op->ne[0];

    const int64_t np = N * OC * OH * OW;

    ggml_metal_kargs_pool_2d args_pool_2d = {
        /* .k0 = */ k0,
        /* .k1 = */ k1,
        /* .s0 = */ s0,
        /* .s1 = */ s1,
        /* .p0 = */ p0,
        /* .p1 = */ p1,
        /* .IH = */ IH,
        /* .IW = */ IW,
        /* .OH = */ OH,
        /* .OW = */ OW,
        /* .np = */ np
    };

    auto pipeline = ggml_metal_library_get_pipeline_pool_2d(lib, op, op_pool);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), (int) np);
    const int ntg = (np + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args_pool_2d, sizeof(args_pool_2d), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

// the number of nodes from idx on that the fusion table fuses as pattern id into one dispatch, 1 if it fuses none
static int ggml_metal_op_try_fusion(ggml_metal_op_t ctx, int idx, ggml_metal_fusion_id id) {
    if (!ctx->use_fusion()) {
        return 1;
    }

    int n = 1;
    const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
    if (fusion == nullptr || ggml_metal_fusion_get_id(fusion) != id) {
        return 1;
    }

    ctx->count_fusions(fusion);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: %s to %s, %d nodes\n", __func__, ggml_op_name(ctx->node(idx)->op), ggml_op_name(ctx->node(idx + n - 1)->op), n);
    }

    return n;
}

static int ggml_metal_op_mul_mat_mma(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    // the MMA store adds the residual when the table fuses the ADD after this mat-mul
    const int  n_fuse   = ggml_metal_op_try_fusion(ctx, idx, GGML_METAL_FUSION_MUL_MAT_ADD);
    const bool fuse_add = n_fuse > 1;

    const ggml_tensor * dst = op;
    const ggml_tensor * res = dst;

    if (fuse_add) {
        dst = ctx->node(idx + n_fuse - 1);
        // the residual is the other operand of the ADD, by identity: it can itself be a MUL_MAT output
        res = dst->src[0] == op ? dst->src[1] : dst->src[0];
    }

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_auto(lib, op, fuse_add);

    ggml_metal_kargs_mul_mv_ext args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.ne11  =*/ ne11,
        /*.ne12  =*/ ne12,
        /*.nb10  =*/ nb10,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb13  =*/ nb13,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.r2    =*/ (int16_t) (ne12/ne02),
        /*.r3    =*/ (int16_t) (ne13/ne03),
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst),        3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(res),        4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    const int rows0 = pipeline.nr0;
    const int rows1 = pipeline.nr1;

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + rows0 - 1)/rows0, (ne11 + rows1 - 1)/rows1, ne12*ne13, 32, pipeline.nsg, 1);

    return n_fuse;
}

// the generic mat-vec kernel, or its 2-row Q4_0 variant if nc
static int ggml_metal_op_mul_mat_mv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    const int16_t r2 = ne12/ne02;
    const int16_t r3 = ne13/ne03;

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv(lib, op);

    const int nr0 = pipeline.nr0;
    const int nr1 = pipeline.nr1;
    const int nsg = pipeline.nsg;

    const size_t smem = pipeline.smem;

    ggml_metal_kargs_mul_mv args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.nr0  =*/ nr0,
        /*.r2   =*/ r2,
        /*.r3   =*/ r3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    if (op->src[0]->type == GGML_TYPE_F32 ||
        op->src[0]->type == GGML_TYPE_F16 ||
        op->src[0]->type == GGML_TYPE_BF16 ||
        op->src[0]->type == GGML_TYPE_Q8_0 ||
        op->src[0]->type == GGML_TYPE_F8_E4M3) {
        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0 - 1)/(nr0)), ((ne11 + nr1 - 1)/nr1), ne12*ne13, 32, nsg, 1);
    } else {
        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0*nsg - 1)/(nr0*nsg)), ((ne11 + nr1 - 1)/nr1), ne12*ne13, 32, nsg, 1);
    }

    return 1;
}

// apply the weight scale of a MUL_MAT or MUL_MAT_ID built by ggml_mul_mat_ext / ggml_mul_mat_id_ext
// the matmul kernels write the unscaled result, so this pass runs after them with a barrier
static void ggml_metal_op_mul_mat_scale(ggml_metal_op_t ctx, const ggml_tensor * op) {
    const ggml_tensor * scale = ggml_get_src_scale(op, 0);
    if (scale == nullptr) {
        return;
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type    == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_rows(op));

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * ids  = op->op == GGML_OP_MUL_MAT_ID ? op->src[2] : nullptr;

    const bool has_ids            = ids != nullptr;
    const bool per_channel_expert = has_ids && scale->ne[0] == op->ne[0] && scale->ne[1] == src0->ne[2];
    const bool per_expert         = has_ids && (ggml_nelements(scale) == src0->ne[2] || per_channel_expert);
    const bool per_channel        = per_expert ? per_channel_expert : scale->ne[0] == op->ne[0] && ggml_nelements(scale) > 1;

    ggml_metal_kargs_mul_mat_scale args = {
        /*.ne0     =*/ op->ne[0],
        /*.ne2     =*/ op->ne[2],
        /*.nb1     =*/ op->nb[1],
        /*.nb2     =*/ op->nb[2],
        /*.nb3     =*/ op->nb[3],
        /*.s_nb0   =*/ per_channel ? scale->nb[0] : 0,
        /*.s_nb1   =*/ per_expert ? (per_channel_expert ? scale->nb[1] : scale->nb[0]) : 0,
        /*.ids_nb0 =*/ has_ids ? ids->nb[0] : 0,
        /*.ids_nb1 =*/ has_ids ? ids->nb[1] : 0,
        /*.use_ids =*/ per_expert,
        /*.has_ids =*/ has_ids,
    };

    ggml_metal_op_concurrency_reset(ctx);

    auto pipeline = ggml_metal_library_get_pipeline_mul_mat_scale(lib);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(scale),                 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(has_ids ? ids : scale), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),                    3);

    const int nth = std::min<int64_t>(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), op->ne[0]);

    ggml_metal_encoder_dispatch_threadgroups(enc, op->ne[1], op->ne[2]*op->ne[3], 1, nth, 1, 1);
}

// GGML_METAL_MM_F16_ACT: the tensor mul_mm kernels are faster with half activations than with f32 ones, so the f32
// activations are converted once into an extra buffer reserved after the MUL_MAT output
// (port of LXD-8/llama.cpp metal-m5 c48088c32 + d4019837b, MIT)
// GGML_METAL_MM_NAX: the register-resident NAX mat-mat takes f16 operands only, so its shapes always convert the
// activations, and quantized weights are dequantized to f16 into the extra buffer after them
static bool ggml_metal_op_mul_mat_use_nax_shape(const ggml_tensor * op, bool has_nax) {
    return has_nax && ggml_metal_op_mul_mat_nax_shape(op, ggml_metal_mm_nax_min_rows());
}

size_t ggml_metal_op_mul_mat_extra_f16_act(const ggml_tensor * op, bool has_tensor, bool has_nax) {
    assert(op->op == GGML_OP_MUL_MAT);

    if (!has_tensor) {
        return 0;
    }

    const bool nax = ggml_metal_op_mul_mat_use_nax_shape(op, has_nax);

    if (!nax && !ggml_metal_op_mul_mat_f16_act_shape(op, ggml_metal_mm_f16_act_mode())) {
        return 0;
    }

    size_t res = GGML_PAD(ggml_nelements(op->src[1])*sizeof(ggml_fp16_t), 32);

    if (nax && op->src[0]->type != GGML_TYPE_F16) {
        res += GGML_PAD(op->src[0]->ne[0]*op->src[0]->ne[1]*sizeof(ggml_fp16_t), 32);
    }

    return res;
}

// the reserve above is a superset of this check, so a conversion that runs always finds its buffer
static bool ggml_metal_op_mul_mat_use_f16_act(const ggml_tensor * op, bool has_tensor, bool has_nax) {
    return has_tensor &&
           (ggml_metal_op_mul_mat_f16_act_shape(op, ggml_metal_mm_f16_act_mode()) || ggml_metal_op_mul_mat_use_nax_shape(op, has_nax)) &&
           ((uintptr_t) op->src[1]->data) % 16 == 0;
}

// dst = src1 * src0^T on the register-resident NAX kernel, with src0 and src1 already in f16
// long K is split into partitions run by consecutive dispatches that accumulate into dst, so that the operand slices stay in the cache
static void ggml_metal_op_mul_mat_nax_dispatch(ggml_metal_op_t ctx, const ggml_tensor * op,
        ggml_metal_pipeline_with_params pipeline,
        ggml_metal_buffer_id bid_src0, int32_t ldb,
        ggml_metal_buffer_id bid_src1, int32_t lda) {
    ggml_metal_encoder_t enc = ctx->enc;

    const int32_t K = op->src[0]->ne[0];
    const int32_t M = op->src[1]->ne[1];
    const int32_t N = op->src[0]->ne[1];

    const int tiles_m = (M + OP_MUL_MM_NAX_BM - 1)/OP_MUL_MM_NAX_BM;
    const int tiles_n = (N + OP_MUL_MM_NAX_BN - 1)/OP_MUL_MM_NAX_BN;
    const int swz = tiles_m <= 1 ? 0 : 2;

    int n_part = 1;
    if (K >= 3*std::max(M, N)) {
        n_part = (K + OP_MUL_MM_NAX_KSPLIT - 1)/OP_MUL_MM_NAX_KSPLIT;
    }
    const int k_chunk = GGML_PAD((K + n_part - 1)/n_part, 32);

    for (int ip = 0; ip < n_part; ++ip) {
        const int k_beg = ip*k_chunk;
        const int k_end = std::min(K, k_beg + k_chunk);
        if (k_beg >= k_end) {
            break;
        }

        ggml_metal_kargs_mul_mm_nax args = {
            /*.K       =*/ K,
            /*.M       =*/ M,
            /*.N       =*/ N,
            /*.lda     =*/ lda,
            /*.ldb     =*/ ldb,
            /*.ldd     =*/ (int32_t) (op->nb[1]/sizeof(float)),
            /*.tiles_m =*/ tiles_m,
            /*.tiles_n =*/ tiles_n,
            /*.swz     =*/ swz,
            /*.bk      =*/ OP_MUL_MM_NAX_BK,
            /*.k_beg   =*/ k_beg,
            /*.k_end   =*/ k_end,
            /*.accum   =*/ ip > 0,
        };

        if (ip > 0) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 3);

        ggml_metal_encoder_dispatch_threadgroups(enc,
                tiles_n << swz, (tiles_m + (1 << swz) - 1) >> swz, 1,
                32, OP_MUL_MM_NAX_WM*OP_MUL_MM_NAX_WN, 1);
    }
}

// f16 copy of a contiguous Q8_0 matrix
static void ggml_metal_op_hc_dequant(ggml_metal_op_t ctx, const ggml_tensor * w, ggml_metal_buffer_id bid_dst) {
    ggml_metal_encoder_t enc = ctx->enc;

    ggml_metal_kargs_mul_mm_dq args = {
        /*.ne00 =*/ (int32_t) w->ne[0],
        /*.nb01 =*/ w->nb[1],
    };

    ggml_metal_encoder_set_pipeline(enc, ggml_metal_library_get_pipeline_by_name(ctx->lib, "kernel_mul_mm_dq_q8_0_f16"));
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w), 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

    const int nth = std::max(1, std::min(128, (int) w->ne[0]/16));

    ggml_metal_encoder_dispatch_threadgroups(enc, w->ne[1], 1, 1, nth, 1, 1);
}

// GGML_METAL_HC_BRANCH, see ggml_metal_fusion_check_hc_branch
static int ggml_metal_op_hc_branch(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 10);

    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * hp  = ctx->node(idx + 2);
    const ggml_tensor * xn  = ctx->node(idx + 4);
    const ggml_tensor * mm  = ctx->node(idx + 5);
    const ggml_tensor * sc  = ctx->node(idx + 6);
    const ggml_tensor * si  = ctx->node(idx + 7);
    const ggml_tensor * up  = ctx->node(idx + 8);
    const ggml_tensor * pre = ctx->node(idx + 9);

    const ggml_metal_buffer_id bid_w = ggml_metal_get_buffer_id(up);

    // engagement proof for the A/B: logged once per process
    static std::atomic<bool> logged { false };
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: GGML_METAL_HC_BRANCH engaged (from %lld rows): %d rows\n", __func__,
                (long long) ggml_metal_hc_branch_min_rows(), (int) pre->ne[1]);
    }

    // 1: the pending branch is added and the streams are normalized
    ggml_metal_op_encode_hc_post_norm(ctx, hp, ctx->node(idx + 3), xn, ctx->node(idx + 1));

    // the memory of the up product can still hold a source of the step above
    const ggml_tensor * srcs[] = { hp->src[0], hp->src[1], ctx->node(idx)->src[0] };
    for (const ggml_tensor * t : srcs) {
        const ggml_metal_buffer_id bid = ggml_metal_get_buffer_id(t);
        if (bid.metal == bid_w.metal && bid.offs < bid_w.offs + ggml_nbytes(up) && bid_w.offs < bid.offs + ggml_nbytes(t)) {
            ggml_metal_op_concurrency_reset(ctx);
            break;
        }
    }
    ggml_metal_op_hc_dequant(ctx, mm->src[0], bid_w);
    ggml_metal_op_concurrency_reset(ctx);

    // 2: the down and inject rows
    ggml_metal_op_mul_mat_nax_dispatch(ctx, mm, ggml_metal_library_get_pipeline_by_name(ctx->lib, "kernel_mul_mm_nax_f16_f32"),
            bid_w, mm->src[0]->ne[0], ggml_metal_get_buffer_id(xn), mm->src[0]->ne[0]);
    ggml_metal_op_concurrency_reset(ctx);

    // 3: scale and silu, beside them the up weights
    {
        ggml_metal_kargs_hc_lo args = {
            /*.ne0    =*/ (int32_t) mm->ne[0],
            /*.n_silu =*/ (int32_t) si->ne[0],
            /*.scale  =*/ ggml_get_op_params_f32(sc, 0),
            /*.bias   =*/ ggml_get_op_params_f32(sc, 1),
            /*.nb_s1  =*/ mm->nb[1],
            /*.nb_d1  =*/ sc->nb[1],
        };

        auto pipeline = ggml_metal_library_get_pipeline_by_name(ctx->lib, "kernel_hc_lo_f16");

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sc), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(si), 3);

        ggml_metal_encoder_dispatch_threadgroups(enc, mm->ne[1], 1, 1, std::min(64, args.ne0/4), 1, 1);
    }
    ggml_metal_op_hc_dequant(ctx, up->src[0], bid_w);
    ggml_metal_op_concurrency_reset(ctx);

    // 4: the up product, its gate and the mean over the streams
    {
        const int tiles_m = (pre->ne[1] + OP_MUL_MM_NAX_BM - 1)/OP_MUL_MM_NAX_BM;
        const int tiles_n = (pre->ne[0] + OP_MUL_MM_NAX_BN - 1)/OP_MUL_MM_NAX_BN;
        const int swz     = tiles_m <= 1 ? 0 : 2;

        ggml_metal_kargs_hc_up_mix args = {
            /*.K       =*/ (int32_t) up->src[0]->ne[0],
            /*.M       =*/ (int32_t) pre->ne[1],
            /*.N       =*/ (int32_t) pre->ne[0],
            /*.n_hc    =*/ (int32_t) hp->ne[1],
            /*.tiles_m =*/ tiles_m,
            /*.tiles_n =*/ tiles_n,
            /*.swz     =*/ swz,
            /*.scale   =*/ ggml_get_op_params_f32(pre, 0),
            /*.nb_d1   =*/ pre->nb[1],
        };

        ggml_metal_encoder_set_pipeline(enc, ggml_metal_library_get_pipeline_by_name(ctx->lib, "kernel_hc_up_mix_f16"));
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_w,                         1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(si),  2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(xn),  3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pre), 4);

        ggml_metal_encoder_dispatch_threadgroups(enc,
                tiles_n << swz, (tiles_m + (1 << swz) - 1) >> swz, 1,
                32, OP_MUL_MM_NAX_WM*OP_MUL_MM_NAX_WN, 1);
    }

    return n_fuse;
}

static int ggml_metal_op_mul_mat_impl(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    if (ggml_metal_op_mul_mat_use_fwht(op, props_dev->max_theadgroup_memory_size)) {
        return ggml_metal_op_fwht(ctx, idx);
    }

    if (props_dev->has_simdgroup_mm && ggml_metal_op_mul_mat_use_mma(op)) {
        // engagement proof for the A/B: logged once per process
        if (op->src[1]->ne[1] > 16) {
            static std::atomic<bool> logged { false };
            if (!logged.exchange(true)) {
                GGML_LOG_INFO("%s: GGML_METAL_MMA_ROWS_MORE engaged: %d rows\n", __func__, (int) op->src[1]->ne[1]);
            }
        }
        return ggml_metal_op_mul_mat_mma(ctx, idx);
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ne00 == ne10);

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    const int16_t r2 = ne12/ne02;
    const int16_t r3 = ne13/ne03;

    // the small-batch kernels give a matrix with few rows only a few threadgroups, and each one walks the whole row length:
    // (M5 Max, f32 4608x64: 4 us for one src1 row, 18 us for three)
    // GGML_METAL_MV_FEW_ROWS=1: up to 5 rows go through the kernel for one row, 2: the row length is split over more threads
    static const int few_rows = [] { const char * env = getenv("GGML_METAL_MV_FEW_ROWS"); return env ? atoi(env) : 0; }();

    const bool is_few_rows = few_rows != 0 && ne01 <= 256 && ne11 >= 2 && ne11 <= 5 && op->src[1]->type == GGML_TYPE_F32 &&
        (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16);

    // first try to use small-batch mat-mv kernels
    // these should be efficient for BS [2, ~8]
    if (!(is_few_rows && few_rows == 1) && op->src[1]->type == GGML_TYPE_F32 && (ne00%128 == 0) &&
        (
         (
          (
           op->src[0]->type == GGML_TYPE_F32  || // TODO: helper function
           op->src[0]->type == GGML_TYPE_F16  ||
           op->src[0]->type == GGML_TYPE_BF16 ||
           op->src[0]->type == GGML_TYPE_Q1_0 ||
           op->src[0]->type == GGML_TYPE_Q2_0 ||
           op->src[0]->type == GGML_TYPE_Q4_0 ||
           op->src[0]->type == GGML_TYPE_Q4_1 ||
           op->src[0]->type == GGML_TYPE_Q5_0 ||
           op->src[0]->type == GGML_TYPE_Q5_1 ||
           op->src[0]->type == GGML_TYPE_Q8_0 ||
           op->src[0]->type == GGML_TYPE_MXFP4 ||
           op->src[0]->type == GGML_TYPE_IQ4_NL ||
           false) && (ne11 >= 2 && ne11 <= 8)
         ) ||
         (
          (
           op->src[0]->type == GGML_TYPE_Q4_K ||
           op->src[0]->type == GGML_TYPE_Q5_K ||
           op->src[0]->type == GGML_TYPE_Q6_K ||
           op->src[0]->type == GGML_TYPE_Q2_K ||
           op->src[0]->type == GGML_TYPE_Q3_K ||
           false) && (ne11 >= 4 && ne11 <= 8)
         )
        )
       ) {
        // TODO: determine the optimal parameters based on grid utilization
        //       I still don't know why we should not always use the maximum available threads:
        //
        //       nsg = pipeline.maxTotalThreadsPerThreadgroup / 32
        //
        //       my current hypothesis is that the work grid is not evenly divisible for different nsg
        //       values and there can be some tail effects when nsg is high. need to confirm this
        //
        const int nsg    = 2;                 // num simdgroups per threadgroup

        // num threads along row per simdgroup
        int16_t nxpsg = 0;
        if (is_few_rows && ne00 % 512 == 0) {
            nxpsg = 32;
        } else if (is_few_rows && ne00 % 256 == 0) {
            nxpsg = 16;
        } else if (ne00 % 256 == 0 && ne11 < 3) {
            nxpsg = 16;
        } else if (ne00 % 128 == 0) {
            nxpsg = 8;
        } else {
            nxpsg = 4;
        }

        const int16_t nypsg  = 32/nxpsg;          // num threads along col per simdgroup (i.e. a simdgroup processes that many src0 rows at a time)
        const int16_t r0ptg  = nypsg*nsg;         // num src0 rows per threadgroup
              int16_t r1ptg  = 4;                 // num src1 rows per threadgroup

        // note: not sure how optimal are those across all different hardware. there might be something cleverer
        switch (ne11) {
            case 2:
                r1ptg = 2; break;
            case 3:
            case 6:
                r1ptg = 3; break;
            case 4:
            case 7:
            case 8:
                r1ptg = 4; break;
            case 5:
                r1ptg = 5; break;
            default:
                GGML_ABORT("unsupported ne11");
        };

        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_ext(lib, op, nsg, nxpsg, r1ptg);

        ggml_metal_kargs_mul_mv_ext args = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne10  =*/ ne10,
            /*.ne11  =*/ ne11,
            /*.ne12  =*/ ne12,
            /*.nb10  =*/ nb10,
            /*.nb11  =*/ nb11,
            /*.nb12  =*/ nb12,
            /*.nb13  =*/ nb13,
            /*.ne0   =*/ ne0,
            /*.ne1   =*/ ne1,
            /*.r2    =*/ r2,
            /*.r3    =*/ r3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + r0ptg - 1)/r0ptg), ((ne11 + r1ptg - 1)/r1ptg), ne12*ne13, 32, nsg, 1);
    } else if (ggml_metal_op_mul_mat_use_mm(op, props_dev->has_simdgroup_mm)) {
        //GGML_LOG_INFO("matrix: ne00 = %6d, ne01 = %6d, ne02 = %6d, ne11 = %6d, ne12 = %6d\n", ne00, ne01, ne02, ne11, ne12);

        ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);

        uint64_t nb10_mm = nb10;
        uint64_t nb11_mm = nb11;
        uint64_t nb12_mm = nb12;
        uint64_t nb13_mm = nb13;

        // GGML_METAL_MM_F16_ACT: false unless the env is set, so the default path below is unchanged
        const bool use_f16_act = ggml_metal_op_mul_mat_use_f16_act(op, props_dev->has_tensor, props_dev->has_nax);

        if (use_f16_act) {
            ggml_metal_buffer_id bid_act = ggml_metal_get_buffer_id(op);
            bid_act.offs += ggml_nbytes(op);

            ggml_metal_kargs_mul_mm_cvt args_cvt = {
                /*.ne10 =*/ ne10,
                /*.ne11 =*/ ne11,
                /*.ne12 =*/ ne12,
                /*.nb11 =*/ nb11,
                /*.nb12 =*/ nb12,
                /*.nb13 =*/ nb13,
            };

            auto pipeline_cvt = ggml_metal_library_get_pipeline_mul_mm_cvt(lib);

            // the extra buffer is not covered by the concurrency tracking
            ggml_metal_op_concurrency_reset(ctx);

            ggml_metal_encoder_set_pipeline(enc, pipeline_cvt);
            ggml_metal_encoder_set_bytes   (enc, &args_cvt, sizeof(args_cvt), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_act,  2);

            const int nth = std::max(1, std::min(256, ne10/4));

            ggml_metal_encoder_dispatch_threadgroups(enc, ne11, ne12, ne13, nth, 1, 1);

            ggml_metal_op_concurrency_reset(ctx);

            // engagement proof for the A/B: logged once per process
            static std::atomic<bool> logged_f16_act { false };
            if (!logged_f16_act.exchange(true)) {
                GGML_LOG_INFO("%s: GGML_METAL_MM_F16_ACT=%d engaged: %s x f32 [%d, %d] -> f16 activations\n",
                        __func__, ggml_metal_mm_f16_act_mode(), ggml_type_name(op->src[0]->type), ne10, ne11);
            }

            bid_src1 = bid_act;

            nb10_mm = sizeof(ggml_fp16_t);
            nb11_mm = nb10_mm*ne10;
            nb12_mm = nb11_mm*ne11;
            nb13_mm = nb12_mm*ne12;
        }

        // GGML_METAL_MM_NAX: false unless the env is set
        if (use_f16_act && ggml_metal_op_mul_mat_use_nax_shape(op, props_dev->has_nax)) {
            ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);

            int32_t ldb = nb01/sizeof(ggml_fp16_t);

            if (op->src[0]->type != GGML_TYPE_F16) {
                ggml_metal_buffer_id bid_w = ggml_metal_get_buffer_id(op);
                bid_w.offs += ggml_nbytes(op) + GGML_PAD(ggml_nelements(op->src[1])*sizeof(ggml_fp16_t), 32);

                ggml_metal_kargs_mul_mm_dq args_dq = {
                    /*.ne00 =*/ ne00,
                    /*.nb01 =*/ nb01,
                };

                char name[64];
                snprintf(name, sizeof(name), "kernel_mul_mm_dq_%s_f16", ggml_type_name(op->src[0]->type));

                auto pipeline_dq = ggml_metal_library_get_pipeline_by_name(lib, name);

                ggml_metal_encoder_set_pipeline(enc, pipeline_dq);
                ggml_metal_encoder_set_bytes   (enc, &args_dq, sizeof(args_dq), 0);
                ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
                ggml_metal_encoder_set_buffer  (enc, bid_w,    2);

                const int nth = std::max(1, std::min(128, ne00/16));

                ggml_metal_encoder_dispatch_threadgroups(enc, ne01, 1, 1, nth, 1, 1);

                ggml_metal_op_concurrency_reset(ctx);

                bid_src0 = bid_w;
                ldb = ne00;
            }

            static std::atomic<bool> logged_nax { false };
            if (!logged_nax.exchange(true)) {
                GGML_LOG_INFO("%s: GGML_METAL_MM_NAX engaged (from %lld rows): %s [%d, %d] x [%d, %d]\n",
                        __func__, (long long) ggml_metal_mm_nax_min_rows(), ggml_type_name(op->src[0]->type), ne00, ne01, ne10, ne11);
            }

            ggml_metal_op_mul_mat_nax_dispatch(ctx, op, ggml_metal_library_get_pipeline_by_name(lib, "kernel_mul_mm_nax_f16"),
                    bid_src0, ldb, bid_src1, (int32_t) (nb11_mm/sizeof(ggml_fp16_t)));

            return 1;
        }

        auto pipeline = use_f16_act
            ? ggml_metal_library_get_pipeline_mul_mm_t1(lib, op, GGML_TYPE_F16)
            : ggml_metal_library_get_pipeline_mul_mm(lib, op);

        ggml_metal_kargs_mul_mm args = {
            /*.ne00 =*/ ne00,
            /*.ne02 =*/ ne02,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne12 =*/ ne12,
            /*.nb10 =*/ nb10_mm,
            /*.nb11 =*/ nb11_mm,
            /*.nb12 =*/ nb12_mm,
            /*.nb13 =*/ nb13_mm,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.r2   =*/ r2,
            /*.r3   =*/ r3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

        const size_t smem = pipeline.smem;

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;

        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne11 + nr1 - 1) / nr1), ((ne01 + nr0 - 1) / nr0), ne12 * ne13, 32, nsg, 1);
    } else {
        return ggml_metal_op_mul_mat_mv(ctx, idx);
    }

    return 1;
}

static int ggml_metal_op_mul_mv_scale_silu(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_tensor * mm = ctx->node(idx);
    ggml_tensor * sc = ctx->node(idx + 1);
    ggml_tensor * un = ctx->node(idx + n_fuse - 1);

    GGML_ASSERT(n_fuse == 3 && sc->op == GGML_OP_SCALE && un->op == GGML_OP_UNARY);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    if (!ggml_metal_op_concurrency_check(ctx, sc)) {
        ggml_metal_op_concurrency_reset(ctx);
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, mm->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, mm->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, mm->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, mm->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  mm,         ne);

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_q8_0_scale_silu(lib, mm);

    const int nr0 = pipeline.nr0;
    const int nsg = pipeline.nsg;

    ggml_metal_kargs_mul_mv args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.nr0  =*/ nr0,
        /*.r2   =*/ 1,
        /*.r3   =*/ 1,
    };

    ggml_metal_kargs_mul_mv_scale_silu epi = {
        /*.scale  =*/ ggml_get_op_params_f32(sc, 0),
        /*.bias   =*/ ggml_get_op_params_f32(sc, 1),
        /*.n_silu =*/ (int32_t) un->ne[0],
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sc),         3);
    ggml_metal_encoder_set_bytes   (enc, &epi, sizeof(epi), 4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(un),         5);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nr0 - 1)/nr0, 1, 1, 32, nsg, 1);

    return n_fuse;
}

int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (op->src[0]->type == GGML_TYPE_Q8_0 && ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MUL_MV_SCALE_SILU) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_mul_mv_scale_silu(ctx, idx, n);
        }
    }

    const int n_fuse = ggml_metal_op_mul_mat_impl(ctx, idx);

    GGML_ASSERT(ggml_get_src_scale(op, 0) == nullptr || n_fuse == 1);

    ggml_metal_op_mul_mat_scale(ctx, op);

    return n_fuse;
}

// upper bound on the number of entry tiles emitted by kernel_mul_mm_id_map0: the full tiles
// over all entries plus at most one partial tile per expert
static int64_t ggml_metal_op_mul_mat_id_max_tiles(const ggml_tensor * op, int nr1) {
    const int64_t ne02 = op->src[0]->ne[2]; // n_expert
    const int64_t ne20 = op->src[2]->ne[0]; // n_expert_used
    const int64_t ne21 = op->src[2]->ne[1]; // n_token

    const int64_t n_rows = ne20*ne21;
    const int64_t tiles  = (n_rows + nr1 - 1)/nr1 + (ne02 < n_rows ? ne02 : n_rows) - 1;

    return n_rows < tiles ? n_rows : tiles;
}

size_t ggml_metal_op_mul_mat_id_extra_tpe(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID);

    // row map of kernel_mul_mm_id: total tile count + one
    // (expert, first entry, valid rows) descriptor per tile
    const int64_t max_tiles = ggml_metal_op_mul_mat_id_max_tiles(op, 32); // larger tiles are fewer

    return ggml_type_size(GGML_TYPE_I32)*(1 + 3*max_tiles);
}

size_t ggml_metal_op_mul_mat_id_extra_ids(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID);

    const int64_t ne02 = op->src[0]->ne[2]; // n_expert
    const int64_t ne20 = op->src[2]->ne[0]; // n_expert_used
    const int64_t ne21 = op->src[2]->ne[1]; // n_token

    // one entry per (expert used, token) pair of ids plus one padding slot per expert
    // (see kernel_mul_mm_id_map0)
    return ggml_type_size(GGML_TYPE_I32)*(ne20*ne21 + ne02);
}

size_t ggml_metal_op_mul_mat_id_extra_cnt(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID);

    const int64_t ne02 = op->src[0]->ne[2]; // n_expert
    const int     nc   = ggml_metal_op_mul_mat_id_map_chunks(op);

    return nc > 1 ? ggml_type_size(GGML_TYPE_I32)*ne02*(nc + 1) : 0;
}

static int ggml_metal_op_mul_mat_id_impl(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // src2 = ids
    GGML_ASSERT(op->src[2]->type == GGML_TYPE_I32);

    GGML_ASSERT(!ggml_is_transposed(op->src[0]));
    GGML_ASSERT(!ggml_is_transposed(op->src[1]));

    GGML_ASSERT(ne03 == 1);
    GGML_ASSERT(ne13 == 1);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(op->src[2]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    const uint32_t r2 = 1;
    const uint32_t r3 = 1;

    if (ggml_metal_op_mul_mat_id_use_mm(op, props_dev->has_simdgroup_mm)) {
        // extra buffers for intermediate id mapping
        ggml_metal_buffer_id bid_tpe = bid_dst;
        bid_tpe.offs += ggml_nbytes(op);

        ggml_metal_buffer_id bid_ids = bid_tpe;
        bid_ids.offs += ggml_metal_op_mul_mat_id_extra_tpe(op);

        ggml_metal_buffer_id bid_cnt = bid_ids;
        bid_cnt.offs += ggml_metal_op_mul_mat_id_extra_ids(op);

        const auto pipeline_mm = ggml_metal_library_get_pipeline_mul_mm_id(lib, op);

        const int nc = ggml_metal_op_mul_mat_id_map_chunks(op);

        ggml_metal_kargs_mul_mm_id_map0 args_map = {
            /*.ne10 =*/ ne10,
            /*.ne11 =*/ ne11, // n_expert_used (bcast)
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.ne21 =*/ ne21, // n_tokens
            /*.ne20 =*/ ne20, // n_expert_used
            /*.nb21 =*/ nb21,
            /*.nr1  =*/ pipeline_mm.nr1,
            /*.nc   =*/ nc,
        };

        if (nc > 1) {
            // the chunks are counted side by side, then one threadgroup turns the counts into offsets
            for (const char * part : { "count", "base" }) {
                auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_map_part(lib, part, ne02, ne20);

                GGML_ASSERT(ne02 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
                GGML_ASSERT(pipeline.smem <= props_dev->max_theadgroup_memory_size);

                const bool is_base = part[0] == 'b';

                if (is_base) {
                    ggml_metal_op_concurrency_reset(ctx);
                }

                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &args_map, sizeof(args_map), 0);
                ggml_metal_encoder_set_buffer  (enc, is_base ? bid_tpe : bid_src2, 1);
                ggml_metal_encoder_set_buffer  (enc, bid_cnt, 2);

                ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

                ggml_metal_encoder_dispatch_threadgroups(enc, is_base ? 1 : nc, 1, 1, ne02, 1, 1);
            }

            ggml_metal_op_concurrency_reset(ctx);

            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_map_part(lib, "fill", ne02, ne20);

            GGML_ASSERT(ne02 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args_map, sizeof(args_map), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_cnt,  2);
            ggml_metal_encoder_set_buffer  (enc, bid_ids,  3);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, nc, 1, 1, ne02, 1, 1);
        } else {
            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_map0(lib, ne02, ne20);

            const size_t smem = pipeline.smem;

            GGML_ASSERT(ne02 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

            GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args_map, sizeof(args_map), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_tpe,  2);
            ggml_metal_encoder_set_buffer  (enc, bid_ids,  3);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, ne02, 1, 1);
        }

        // zero the rows that no expert owns - disjoint from what kernel_mul_mm_id writes
        {
            ggml_metal_kargs_mul_mm_id_zero args = {
                /*.ne0  =*/ ne0,
                /*.nb1  =*/ nb1,
                /*.nb2  =*/ nb2,
                /*.nb21 =*/ nb21,
            };

            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_zero(lib);

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

            ggml_metal_encoder_dispatch_threadgroups(enc, ne20, ne21, 1, 32, 1, 1);
        }

        // this barrier is always needed because the next kernel has to wait for the id maps to be computed
        ggml_metal_op_concurrency_reset(ctx);

        {
            const auto & pipeline = pipeline_mm;

            ggml_metal_kargs_mul_mm_id args = {
                /*.ne00  =*/ ne00,
                /*.ne02  =*/ ne02,
                /*.nb01  =*/ nb01,
                /*.nb02  =*/ nb02,
                /*.nb03  =*/ nb03,
                /*.ne11  =*/ ne11, // n_expert_used (bcast)
                /*.nb10  =*/ nb10,
                /*.nb11  =*/ nb11,
                /*.nb12  =*/ nb12,
                /*.nb13  =*/ nb13,
                /*.ne20  =*/ ne20, // n_expert_used
                /*.ne0   =*/ ne0,
                /*.ne1   =*/ ne1,
                /*.r2    =*/ r2,
                /*.r3    =*/ r3,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_tpe,  3);
            ggml_metal_encoder_set_buffer  (enc, bid_ids,  4);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  5);

            const size_t smem = pipeline.smem;

            GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            const int max_tiles = (int) ggml_metal_op_mul_mat_id_max_tiles(op, pipeline.nr1);

            if (pipeline.nr0 > 0) {
                static std::atomic<bool> logged { false };
                if (!logged.exchange(true)) {
                    GGML_LOG_INFO("%s: GGML_METAL_MM_ID_NAX engaged\n", __func__);
                }

                ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + pipeline.nr0 - 1)/pipeline.nr0, max_tiles, 1, 32, OP_MUL_MM_ID_NAX_SG, 1);
            } else {
                ggml_metal_encoder_dispatch_threadgroups(enc, max_tiles, (ne01 + 63)/64, 1, 128, 1, 1);
            }
        }
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_id(lib, op);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;

        const size_t smem = pipeline.smem;

        ggml_metal_kargs_mul_mv_id args = {
            /*.nei0 =*/ ne20,
            /*.nei1 =*/ ne21,
            /*.nbi1 =*/ nb21,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.ne10 =*/ ne10,
            /*.ne11 =*/ ne11,
            /*.ne12 =*/ ne12,
            /*.ne13 =*/ ne13,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.nb1  =*/ nb1,
            /*.nr0  =*/ nr0,
        };

        if (ggml_is_quantized(op->src[0]->type)) {
            GGML_ASSERT(ne00 >= nsg*nr0);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer(enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst,  3);
        ggml_metal_encoder_set_buffer(enc, bid_src2, 4);

        const int64_t _ne1 = 1;
        const int64_t ne123 = ne20*ne21;

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        if (op->src[0]->type == GGML_TYPE_F32 ||
            op->src[0]->type == GGML_TYPE_F16 ||
            op->src[0]->type == GGML_TYPE_BF16 ||
            op->src[0]->type == GGML_TYPE_Q8_0 ||
            op->src[0]->type == GGML_TYPE_F8_E4M3) {
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nr0 - 1)/(nr0), (_ne1 + nr1 - 1)/nr1, ne123, 32, nsg, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nr0*nsg - 1)/(nr0*nsg), (_ne1 + nr1 - 1)/nr1, ne123, 32, nsg, 1);
        }
    }

    return 1;
}

int ggml_metal_op_mul_mat_id(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    const int n_fuse = ggml_metal_op_mul_mat_id_impl(ctx, idx);

    GGML_ASSERT(ggml_get_src_scale(op, 0) == nullptr || n_fuse == 1);

    ggml_metal_op_mul_mat_scale(ctx, op);

    return n_fuse;
}

int ggml_metal_op_add_id(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[2]->type == GGML_TYPE_I32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_kargs_add_id args = {
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb11 =*/ nb11,
        /*.nb21 =*/ nb21,
    };

    auto pipeline = ggml_metal_library_get_pipeline_base(lib, GGML_OP_ADD_ID);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         4);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, 1, nth, 1, 1);

    return 1;
}

static int ggml_metal_op_flash_attn_ext_n_kv_max_sparse(const ggml_tensor * op);

// GGML_METAL_FA_GQA_MATRIX=0: off, 1: on for every Apple GPU, not set: on for GPUs with matrix units (M5, A19). The limits in
// ggml_metal_op_flash_attn_ext_gqa_fold were timed on an M5 Max only; an M1 to M4 would leave its vector kernel for them untimed.
// Set once per device, before a buffer size or a node asks for the kernel
static bool g_fa_gqa_matrix_default = false;

void ggml_metal_fa_gqa_matrix_set_default(bool has_tensor) {
    g_fa_gqa_matrix_default = has_tensor;
}

static bool ggml_metal_fa_gqa_matrix_enabled() {
    static const int env = []() {
        const char * e = getenv("GGML_METAL_FA_GQA_MATRIX");
        return e ? atoi(e) != 0 : -1;
    }();
    return env >= 0 ? env != 0 : g_fa_gqa_matrix_default;
}

// GGML_METAL_FA_GQA_VERIFY8=0: off, else on with matrix units: 8 tokens (7 draft tokens and the last one) use the 32-row tensor tiles
static bool ggml_metal_fa_gqa_verify8_enabled() {
    static const bool off = []() {
        const char * e = getenv("GGML_METAL_FA_GQA_VERIFY8");
        return e && atoi(e) == 0;
    }();
    return !off && g_fa_gqa_matrix_default;
}

// folded only: over how many workgroups the KV chunks are split. one tile per head group does not fill the GPU on a long cache
// one token uses the smallest tiles, so it takes shorter pieces of the cache
static int32_t ggml_metal_op_flash_attn_ext_gqa_nwg(const ggml_tensor * op, int32_t fold) {
    if (fold <= 1) {
        return 1;
    }
    const int64_t ne11 = op->src[5] ? op->src[5]->ne[0] : op->src[1]->ne[1];
    const int64_t piece = op->src[0]->ne[1] == 1 ? 2*OP_FLASH_ATTN_EXT_NCPSG : 4*OP_FLASH_ATTN_EXT_NCPSG;
    int32_t nwg = 1;
    while (nwg < 32 && ne11 > nwg*piece) {
        nwg *= 2;
    }
    return nwg;
}

// folded only: with K/V row lists, the kernels read a chunk that is one run of cache rows straight from the cache
// this needs the layout of llama_kv_cache (the heads of a row side by side) and whole chunks
static bool ggml_metal_op_flash_attn_ext_rows_direct_ok(const ggml_tensor * op) {
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * v = op->src[2];

    return (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_BF16) && v->type == k->type &&
        op->src[5]->ne[0] % OP_FLASH_ATTN_EXT_NCPSG == 0 &&
        k->nb[2] == ggml_row_size(k->type, k->ne[0]) && k->nb[1] == k->nb[2]*k->ne[2] &&
        v->nb[2] == ggml_row_size(v->type, v->ne[0]) && v->nb[1] == v->nb[2]*v->ne[2];
}

static bool ggml_metal_op_flash_attn_ext_has_hot(const ggml_tensor * op);

// K/V blocks of a second type: the 8x8 simdgroup kernel reads both types in place too (kernels/fa_hot.metal), for small batches and whole
// chunks of cells like the plain quantized kernels. GGML_METAL_FA_HOT_TILE=0: off, single tokens take the vec kernel, others an F16 copy
static bool ggml_metal_op_flash_attn_ext_hot_tile_ok(const ggml_tensor * op) {
    static const bool enabled = []() {
        const char * env = getenv("GGML_METAL_FA_HOT_TILE");
        return !(env && atoi(env) == 0);
    }();
    const int64_t dk = op->src[1]->ne[0];
    const int64_t dv = op->src[2]->ne[0];

    return enabled && op->src[5] == nullptr && op->src[0]->ne[1] < 32 && op->src[1]->ne[1] % OP_FLASH_ATTN_EXT_NCPSG == 0 && (
        (dk == dv && (dk == 32 || dk == 64 || dk == 96 || dk == 128 || dk == 192 || dk == 256)) ||
        (dk == 96 && dv == 64) || (dk == 128 && dv == 96) || (dk == 192 && dv == 128) || (dk == 320 && dv == 256));
}

// power-of-two GQA head fold factor F dividing both gqa = ne02 / ne12 and nqptg, or 1 when off / ineligible
static int32_t ggml_metal_op_flash_attn_ext_gqa_fold(const ggml_tensor * op, int32_t nqptg) {
    if (!ggml_metal_fa_gqa_matrix_enabled() || op->op != GGML_OP_FLASH_ATTN_EXT) {
        return 1;
    }
    // biases keep the kernels they have
    if (op->src[6] != nullptr || op->src[7] != nullptr || (op->src[5] != nullptr && !ggml_metal_op_flash_attn_ext_rows_direct_ok(op))) {
        return 1;
    }
    // a window: without a tile kernel for both types, the vec kernel is better than an F16 copy of the whole cache per token
    if (ggml_metal_op_flash_attn_ext_has_hot(op) && !ggml_metal_op_flash_attn_ext_hot_tile_ok(op)) {
        return 1;
    }
    float max_bias = 0.0f;
    memcpy(&max_bias, ((const float *) op->op_params) + 1, sizeof(max_bias));
    if (max_bias != 0.0f) {
        return 1;
    }
    if (ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op) != 0) {
        return 1;
    }

    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne01 = op->src[0]->ne[1];
    const int64_t ne02 = op->src[0]->ne[2];
    const int64_t ne03 = op->src[0]->ne[3];
    const int64_t ne12 = op->src[1]->ne[2];
    const int64_t ne13 = op->src[1]->ne[3];
    const int64_t ne22 = op->src[2]->ne[2];
    const int64_t ne23 = op->src[2]->ne[3];

    // only where the vec kernel ran before: larger batches fill the matrix kernels without help
    if (ne00 % 32 != 0 || ne01 >= 20 || ne12 <= 0 || ne02 <= ne12 || (ne02 % ne12) != 0 || ne12 != ne22 || ne13 != ne23) {
        return 1;
    }
    if (ne13 <= 0 || (ne03 % ne13) != 0) {
        return 1;
    }
    if (op->src[3] != nullptr && op->src[3]->ne[2] != 1) {
        return 1;
    }

    // the matrix kernels need an F16 copy of the whole quantized cache for large heads, the vec kernel does not
    if (ne00 >= 512 && ggml_is_quantized(op->src[1]->type)) {
        return 1;
    }

    const int64_t gqa  = ne02 / ne12;
    const int64_t ne11 = op->src[5] ? op->src[5]->ne[0] : op->src[1]->ne[1];

    auto fold_for = [&](int32_t nq) {
        auto n_tgs_for = [&](int32_t f) -> int64_t {
            const int64_t q_tok = nq / f;
            return ((ne01 + q_tok - 1) / q_tok) * (ne02 / f);
        };

        int32_t fold = 1;
        for (int32_t cand = 2; cand <= nq; cand *= 2) {
            if ((gqa % cand) == 0 && (nq % cand) == 0 && n_tgs_for(cand) < n_tgs_for(fold)) {
                fold = cand;
            }
        }
        return fold;
    };

    // measured on M5 Max: the vec kernel is faster on a short cache and where few of the 8 rows of a tile are filled
    const int32_t fold8 = fold_for(OP_FLASH_ATTN_EXT_NQPSG);
    // half full tiles over a quantized cache: heads of 128 take a third more time than with the vec kernel, heads of 256 a fifth less
    const bool    half  = ne11 >= 8192 && !(ne00 < 256 && ggml_is_quantized(op->src[1]->type));
    const bool    ok    = ne11 >= 2048 && (
            ne01 == 1 ? fold8 >= 8 || (fold8 >= 4 && half) :
            ne01 == 2 ? gqa >= 8 :
                        ne01*fold8 >= 6);

    // 8 tokens fill a tile of 8 rows, so no fold saves a workgroup there and the vec kernel would win the tie. Four heads fill a
    // 32-row tensor tile: timed on M5 Max for heads of 128, 32 of them on 2 K/V heads, F16 rows of a shared cache
    if (ok && fold8 == 1 && nqptg == OP_FLASH_ATTN_EXT_NQPSG && ne01 == 8 && ne00 == 128 && ne02 == 32 && ne12 == 2 && ne03 == 1 &&
            op->src[2]->ne[0] == 128 && op->src[1]->type == GGML_TYPE_F16 && op->src[3] && !op->src[4] && op->src[5] &&
            ggml_metal_fa_gqa_verify8_enabled() && fold_for(OP_FLASH_ATTN_EXT_TENSOR_NQPSG) == 4) {
        return 4;
    }

    return ok ? fold_for(nqptg) : 1;
}

bool ggml_metal_op_flash_attn_ext_use_vec(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT || op->op == GGML_OP_FLASH_ATTN_EXT_BANDED);

    const int64_t ne00 = op->src[0]->ne[0]; // head size
    const int64_t ne01 = op->src[0]->ne[1]; // batch size

    // K/V blocks of a second type: the vec kernel reads lists of whole blocks, any other list is gathered from the F16 copy
    if (op->op == GGML_OP_FLASH_ATTN_EXT && op->src[5] && op->src[8] && !ggml_flash_attn_ext_get_hot(op).block_rows) {
        return false;
    }

    if ((ne01 < 20) && (ne00 % 32 == 0)) {
        const int32_t fold = ggml_metal_op_flash_attn_ext_gqa_fold(op, OP_FLASH_ATTN_EXT_NQPSG);
        if (fold > 1) {
            return false;
        }
        return true;
    }

    return false;
}

static ggml_type ggml_metal_op_flash_attn_ext_kv_type(const ggml_tensor * op);

// K/V blocks of a second type (ggml-fa-hot.h): read in place for small batches, larger ones read an F16 copy
static bool ggml_metal_op_flash_attn_ext_has_hot(const ggml_tensor * op) {
    return op->op == GGML_OP_FLASH_ATTN_EXT && ggml_flash_attn_ext_get_hot(op).type != GGML_TYPE_COUNT;
}

static bool ggml_metal_op_flash_attn_ext_use_tensor(const ggml_tensor * op, bool has_tensor) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT || op->op == GGML_OP_FLASH_ATTN_EXT_BANDED);

    if (!has_tensor || ggml_metal_op_flash_attn_ext_use_vec(op) || op->src[1]->type != op->src[2]->type) {
        return false;
    }

    const int64_t ne01 = op->src[0]->ne[1];
    const int64_t ne02 = op->src[0]->ne[2];
    const int64_t ne03 = op->src[0]->ne[3];

    const int64_t dk = op->src[1]->ne[0];
    const int64_t dv = op->src[2]->ne[0];

    const bool dk_dv_ok = (dk == 64  && dv == 64)  ||
                          (dk == 128 && dv == 128) ||
                          (dk == 192 && dv == 128) ||
                          (dk == 256 && dv == 256) ||
                          (dk == 512 && dv == 512) ||
                          (dk == 576 && dv == 512);

    if (!dk_dv_ok) {
        return false;
    }

    // large heads use fewer queries per threadgroup, so that the queries fit in threadgroup memory
    const int64_t nqptg = dk >= 512 ? OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE : OP_FLASH_ATTN_EXT_TENSOR_NQPSG;
    const int32_t fold  = ggml_metal_op_flash_attn_ext_gqa_fold(op, (int32_t) nqptg);
    const int64_t ne01_eff = ne01 * fold;
    const int64_t ne02_eff = ne02 / fold;
    const int64_t ne11_attn = op->src[5] ? op->src[5]->ne[0] : op->src[1]->ne[1];

    // few heads and small batches do not fill the GPU - the 8x8 simdgroup kernel is faster there
    // TODO: tune per device
    // folded: the 8x8 simdgroup kernel is faster for one token and for pairs of heads
    if (fold > 1 && (ne01 == 1 || fold < 4)) {
        return false;
    }
    if (((ne01_eff + nqptg - 1)/nqptg)*ne02_eff*ne03*ggml_metal_op_flash_attn_ext_gqa_nwg(op, fold)*dk < 8192) {
        return false;
    }

    const ggml_type kv_type = ggml_metal_op_flash_attn_ext_kv_type(op);
    if (kv_type != GGML_TYPE_F16 && kv_type != GGML_TYPE_BF16) {
        return false;
    }

    if (op->op == GGML_OP_FLASH_ATTN_EXT_BANDED) {
        return true;
    }

    return ne11_attn % OP_FLASH_ATTN_EXT_TENSOR_NCPSG == 0;
}

// indexed bias: the F32 table [n_bins, n_head, ne01*ne03] goes through the rel fields, with ne_r0 = n_bins and the
// query rows of all streams flattened (row iq of stream iq3 is iq3*ne01 + iq)
template <typename T>
static void ggml_metal_op_flash_attn_ext_set_ib(T & args, const ggml_tensor * ib_tab, int64_t ne01) {
    if (ib_tab == nullptr) {
        return;
    }
    args.ne_r0 = (int32_t) ib_tab->ne[0];
    args.nb_r1 = ib_tab->nb[1];
    args.nb_r2 = ib_tab->nb[2];
    args.nb_r3 = (uint64_t) ne01*ib_tab->nb[2];
}

// returns the n_kv_max hint if the sparse path is available for this op, or 0 otherwise
// the mask (src[3]) remains the single source of truth: finite entries are the valid KV positions,
// n_kv_max is only an upper bound on their number per mask row, used to size the index lists
static int ggml_metal_op_flash_attn_ext_n_kv_max_sparse(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT || op->op == GGML_OP_FLASH_ATTN_EXT_BANDED);

    // K/V row lists are handled by the dense kernels, not by the sparse path
    if (op->src[5] != nullptr || op->src[1]->type != op->src[2]->type) {
        return 0;
    }

    if (ggml_metal_op_flash_attn_ext_has_hot(op)) {
        return 0;
    }

    // the indexed bias reads its bins by the cache column, which the compacted index lists do not keep
    if (op->op == GGML_OP_FLASH_ATTN_EXT && op->src[7] != nullptr) {
        return 0;
    }

    int32_t n_kv_max = 0;
    memcpy(&n_kv_max, ((const int32_t *) op->op_params) + 4, sizeof(n_kv_max));

    if (n_kv_max <= 0) {
        return 0;
    }

    // the sparse indices are gathered from the mask
    if (!op->src[3]) {
        return 0;
    }

    // bound the size of the index lists
    if (n_kv_max > 4096) {
        return 0;
    }

    // vec kernel instantiations exist for these (type, dk, dv) combinations only
    const int64_t dk = op->src[1]->ne[0];
    const int64_t dv = op->src[2]->ne[0];

    const bool dk_dv_ok = (dk == 32  && dv == 32)  ||
                          (dk == 64  && dv == 64)  ||
                          (dk == 96  && dv == 96)  ||
                          (dk == 96  && dv == 64)  ||
                          (dk == 128 && dv == 128) ||
                          (dk == 128 && dv == 96)  ||
                          (dk == 192 && dv == 128) ||
                          (dk == 192 && dv == 192) ||
                          (dk == 256 && dv == 256) ||
                          (dk == 320 && dv == 256) ||
                          (dk == 512 && dv == 512) ||
                          (dk == 576 && dv == 512);

    if (!dk_dv_ok) {
        return 0;
    }

    switch (op->src[1]->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F32:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            break;
        default:
            return 0;
    }

    return n_kv_max;
}

// a mask with one bit per cell (ggml_top_k_mask_bits) only sizes and fills the index lists
bool ggml_metal_op_flash_attn_ext_mask_bits_ok(const ggml_tensor * op) {
    float max_bias;
    memcpy(&max_bias, ((const int32_t *) op->op_params) + 1, sizeof(max_bias));

    return op->op == GGML_OP_FLASH_ATTN_EXT && max_bias == 0.0f && op->src[3]->ne[2] == 1 && ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op) > 0;
}

// GGML_METAL_FA_SPARSE_TENSOR=N (default off): the sparse path takes the matrix units from N query rows on, -1 = always,
// 1 = from 128 rows on while the cache has at least 1,024 cells: written tokens with their drafts and short prompts are faster without
// Same cells and mask as the vector kernels, 16-bit operands, 32-bit sums
// returns the rows of the product: the heads that share a K/V head, rounded up to 8 or 16. 0 = the vector kernels
static int ggml_metal_op_flash_attn_ext_sel_tensor_nh(const ggml_tensor * op, bool has_tensor) {
    static const int rows_min = [] {
        const char * env = getenv("GGML_METAL_FA_SPARSE_TENSOR");
        const int n = env ? atoi(env) : 0;
        return n == 1 ? 128 : n < 0 ? 1 : n;
    }();

    static const int64_t kv_min = [] {
        const char * env = getenv("GGML_METAL_FA_SPARSE_TENSOR");
        return (int64_t) (env && atoi(env) == 1 ? 1024 : 0);
    }();

    if (rows_min <= 0 || !has_tensor || op->op != GGML_OP_FLASH_ATTN_EXT || op->src[0]->ne[1] < rows_min || op->src[1]->ne[1] < kv_min) {
        return 0;
    }

    float max_bias;
    float logit_softcap;
    memcpy(&max_bias,      ((const int32_t *) op->op_params) + 1, sizeof(max_bias));
    memcpy(&logit_softcap, ((const int32_t *) op->op_params) + 2, sizeof(logit_softcap));

    const ggml_tensor * k = op->src[1];
    const ggml_tensor * v = op->src[2];
    const int64_t nh = op->src[0]->ne[2]/k->ne[2];

    const bool ok = max_bias <= 0.0f && logit_softcap == 0.0f && !op->src[4] && !op->src[6] && op->src[3]->ne[2] == 1 &&
        (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q8_0) && k->type == v->type &&
        (k->ne[0] == 128 || k->ne[0] == 256) && k->ne[0] == v->ne[0] && nh*k->ne[2] == op->src[0]->ne[2] && nh <= 16 &&
        op->src[0]->nb[0] == sizeof(float);

    return !ok ? 0 : nh <= 8 ? 8 : 16;
}

// neighbouring query rows share one list of cells, 32 rows of the product in all: 4 query rows of 8 heads or 2 of 16.
// GGML_METAL_FA_SPARSE_TENSOR_ROWS=1: one list per query row
// GGML_METAL_FA_SPARSE_TENSOR_ROWS_KV=N: they share lists only while the cache has up to N cells (default 0: no limit)
static int ggml_metal_op_flash_attn_ext_sel_tensor_gt(const ggml_tensor * op, int nh) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_METAL_FA_SPARSE_TENSOR_ROWS");
        return !env || atoi(env) != 1;
    }();

    static const int64_t n_kv_shared = [] {
        const char * env = getenv("GGML_METAL_FA_SPARSE_TENSOR_ROWS_KV");
        return env ? (int64_t) atoll(env) : (int64_t) 0;
    }();

    if (!enabled || nh == 0 || op->src[0]->ne[1] < 32/nh || (n_kv_shared > 0 && op->src[1]->ne[1] > n_kv_shared)) {
        return 1;
    }

    return 32/nh;
}

// GGML_METAL_FA_SPARSE_TENSOR_RUNS=1 or 2: the lists hold runs of 4 cells with one bit per cell and query row (kernel_flash_attn_ext_sel8_tensor).
// 1 = the queries lie behind the result as half, 2 = in the threadgroup memory. Default 0
static int ggml_metal_op_flash_attn_ext_sel_tensor_runs(const ggml_tensor * op, int gt) {
    static const int mode = [] {
        const char * env = getenv("GGML_METAL_FA_SPARSE_TENSOR_RUNS");
        return env ? atoi(env) : 0;
    }();

    // the number of a run has 16 bits
    return gt > 1 && op->src[1]->ne[1] <= 4*65536 && op->src[3]->ne[2] == 1 && (mode == 1 || mode == 2) ? mode : 0;
}

// in some models (e.g. MLA-based), V is a view of K (the first ne20 elements of each K row);
// the dequantized V is then a view of the dequantized K and does not need its own dequant or scratch
// - ref: https://github.com/ggml-org/llama.cpp/pull/13435
static bool ggml_metal_op_flash_attn_ext_v_is_view_of_k(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT || op->op == GGML_OP_FLASH_ATTN_EXT_BANDED);

    const ggml_tensor * K = op->src[1];
    const ggml_tensor * V = op->src[2];

    return V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
}

// the type of the K/V buffer that the flash attention kernels read
static ggml_type ggml_metal_op_flash_attn_ext_kv_type(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT || op->op == GGML_OP_FLASH_ATTN_EXT_BANDED);

    const ggml_type type = op->src[1]->type;

    if (!ggml_is_quantized(type)) {
        return type;
    }

    // banded: the kernels dequantize the KV inline, an F16 copy of the whole cache would grow with n_kv
    // mixed K/V types: dequantized inline too (the F16 pass converts K and V with one kernel type)
    if (op->op == GGML_OP_FLASH_ATTN_EXT_BANDED || op->src[1]->type != op->src[2]->type) {
        return type;
    }

    const bool has_rows = op->src[5] != nullptr;
    const bool rows_gather = has_rows && !ggml_metal_op_flash_attn_ext_use_vec(op);

    if (rows_gather) {
        return GGML_TYPE_F16;
    }

    // the sparse path dequantizes the KV inline in the vec kernel
    if (ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op) != 0) {
        return type;
    }

    if (ggml_metal_op_flash_attn_ext_has_hot(op)) {
        return ggml_metal_op_flash_attn_ext_use_vec(op) || ggml_metal_op_flash_attn_ext_hot_tile_ok(op) ? type : GGML_TYPE_F16;
    }

    // depending on compute/bandwidth ratio, dequant to f16 kv is not always beneficial
    // ref: https://github.com/ggml-org/llama.cpp/pull/27390#issuecomment-5355152767
    // TODO: tune per device
    // large heads need the upfront dequant to fit the non-vec threadgroup memory
    if (op->src[0]->ne[1] < 32 &&
        (op->src[0]->ne[0] < 512 || ggml_metal_op_flash_attn_ext_use_vec(op))) {
        return type;
    }

    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return GGML_TYPE_F16;
        default:
            return type;
    }
}

static bool ggml_metal_op_flash_attn_ext_dequant_kv(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT || op->op == GGML_OP_FLASH_ATTN_EXT_BANDED);

    return ggml_is_quantized(op->src[1]->type) &&
        ggml_metal_op_flash_attn_ext_kv_type(op) == GGML_TYPE_F16;
}

// the folded kernels take the listed rows from the cache, see ggml_metal_op_flash_attn_ext_rows_direct_ok
static bool ggml_metal_op_flash_attn_ext_rows_direct(const ggml_tensor * op) {
    return op->src[5] != nullptr && ggml_metal_op_flash_attn_ext_gqa_fold(op, OP_FLASH_ATTN_EXT_NQPSG) > 1;
}

int32_t ggml_metal_op_flash_attn_ext_gqa(const ggml_tensor * op, int32_t nqptg, int32_t * nwg, bool * has_rows) {
    const int32_t fold = ggml_metal_op_flash_attn_ext_gqa_fold(op, nqptg);
    *nwg      = ggml_metal_op_flash_attn_ext_gqa_nwg(op, fold);
    *has_rows = ggml_metal_op_flash_attn_ext_rows_direct(op);
    return fold;
}

// size of the first part of the scratch: one int per chunk and slice
static size_t ggml_metal_op_flash_attn_ext_rows_direct_k_off(const ggml_tensor * op) {
    return GGML_PAD(sizeof(int32_t)*(size_t) (op->src[5]->ne[0]/OP_FLASH_ATTN_EXT_NCPSG)*op->src[5]->ne[1], 16);
}

// size of the F16 dequantized K tensor; the dequantized V tensor follows it in the same scratch buffer
static size_t ggml_metal_op_flash_attn_ext_kv_f16_k_size(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT || op->op == GGML_OP_FLASH_ATTN_EXT_BANDED);

    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);

    return GGML_PAD(sizeof(ggml_fp16_t)*(size_t) ne10*ne11*ne12*ne13, 16);
}

size_t ggml_metal_op_flash_attn_ext_extra_pad(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT || op->op == GGML_OP_FLASH_ATTN_EXT_BANDED);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    size_t res = 0;

    const bool has_mask = op->src[3] != nullptr;

    // the KV strides below must match the ones used by ggml_metal_op_flash_attn_ext
    const bool has_rows = op->src[5] != nullptr;
    const bool rows_gather = has_rows && !ggml_metal_op_flash_attn_ext_use_vec(op) && !ggml_metal_op_flash_attn_ext_rows_direct(op);
    const bool dequant_kv = ggml_metal_op_flash_attn_ext_dequant_kv(op);
    const ggml_type kv_type = dequant_kv ? GGML_TYPE_F16 : op->src[1]->type;

    // note: when V is a view of K, the compact V is read from the compact K with K's row stride
    const bool v_is_view_of_k = (rows_gather || dequant_kv) && ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);
    uint64_t nb11_pad = nb11;
    uint64_t nb21_pad = nb21;

    if (rows_gather || dequant_kv) {
        nb11_pad = ggml_row_size(kv_type, ne10);
        nb21_pad = ggml_row_size(kv_type, v_is_view_of_k ? ne10 : ne20);
    }

    const int64_t n_kv_pad = has_rows ? ne03 : ne13;

    // note: the non-vec kernel requires more extra memory, so always reserve for it
    GGML_ASSERT(OP_FLASH_ATTN_EXT_NCPSG >= OP_FLASH_ATTN_EXT_VEC_NCPSG);

    //if (ggml_metal_op_flash_attn_ext_use_vec(op)) {
    if (false) {
        // note: always reserve the padding space to avoid graph reallocations
        //const bool has_kvpad = ne11 % OP_FLASH_ATTN_EXT_VEC_NCPSG != 0;
        const bool has_kvpad = true;

        if (has_kvpad) {
            res += OP_FLASH_ATTN_EXT_VEC_NCPSG*(
                nb11_pad*ne12*n_kv_pad +
                nb21_pad*ne22*n_kv_pad +
                (has_mask ? ggml_type_size(GGML_TYPE_F16)*ne31*ne32*ne33 : 0));
        }
    } else {
        //const bool has_kvpad = ne11 % OP_FLASH_ATTN_EXT_NCPSG != 0;
        const bool has_kvpad = true;

        if (has_kvpad) {
            res += OP_FLASH_ATTN_EXT_NCPSG*(
                nb11_pad*ne12*n_kv_pad +
                nb21_pad*ne22*n_kv_pad +
                (has_mask ? ggml_type_size(GGML_TYPE_F16)*ne31*ne32*ne33 : 0));
        }
    }

    return res;
}

size_t ggml_metal_op_flash_attn_ext_extra_blk(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT || op->op == GGML_OP_FLASH_ATTN_EXT_BANDED);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    size_t res = 0;

    const bool has_mask = op->src[3] != nullptr;

    if (!has_mask) {
        return res;
    }

    const bool is_vec = ggml_metal_op_flash_attn_ext_use_vec(op);

    // this optimization is not useful for the vector kernels
    // note: always reserve the blk buffer to avoid graph reallocations
    //if (is_vec) {
    //    return res;
    //}

    const int     nqptg_ten   = ne00 >= 512 ? OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE : OP_FLASH_ATTN_EXT_TENSOR_NQPSG;
    const int32_t fold_common = is_vec ? 1 : ggml_metal_op_flash_attn_ext_gqa_fold(op, OP_FLASH_ATTN_EXT_NQPSG);
    const int32_t fold_ten    = is_vec ? 1 : ggml_metal_op_flash_attn_ext_gqa_fold(op, nqptg_ten);
    const int     nqptg       = is_vec ? OP_FLASH_ATTN_EXT_VEC_NQPSG
                                       : std::min(OP_FLASH_ATTN_EXT_NQPSG / fold_common, nqptg_ten / fold_ten);
    const int     ncpsg       = is_vec ? OP_FLASH_ATTN_EXT_VEC_NCPSG : OP_FLASH_ATTN_EXT_NCPSG;

    const int64_t ne1 = (ne01 + nqptg - 1)/nqptg;
    const int64_t ne0 = (ne30 + ncpsg - 1)/ncpsg;

    res += GGML_PAD(ggml_type_size(GGML_TYPE_I8)*ne0*ne1*ne32*ne33, 32);

    return res;
}

size_t ggml_metal_op_flash_attn_ext_extra_tmp(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT || op->op == GGML_OP_FLASH_ATTN_EXT_BANDED);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    size_t res = 0;

    // banded: only the vec kernel (small batches) writes per-workgroup partials
    if (op->op == GGML_OP_FLASH_ATTN_EXT_BANDED && !ggml_metal_op_flash_attn_ext_use_vec(op)) {
        return res;
    }

    // note: always reserve the temp buffer to avoid graph reallocations
    if (true) {
        const int64_t nwg = 32;
        const int64_t ne01_max = std::min(ne01, 32);

        // temp buffer for writing the results from each workgroup
        // - ne20: the size of the Value head
        // -  + 2: the S and M values for each intermediate result
        res += ggml_type_size(GGML_TYPE_F32)*(ne01_max*ne02*ne03*nwg*(ne20 + 2));
    }

    return res;
}

size_t ggml_metal_op_flash_attn_ext_extra_kv_f16(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT || op->op == GGML_OP_FLASH_ATTN_EXT_BANDED);

    if (!ggml_is_quantized(op->src[1]->type)) {
        return 0;
    }

    // the sparse path dequantizes the KV inline for all batch sizes
    if (ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op) != 0) {
        return 0;
    }

    // note: always reserve the temp buffer for quantized KV on the dense path to avoid graph reallocations

    // banded and mixed K/V types: the kernels dequantize inline, no F16 copy of K/V is made
    if ((op->op == GGML_OP_FLASH_ATTN_EXT_BANDED || op->src[1]->type != op->src[2]->type) &&
        !ggml_metal_op_flash_attn_ext_dequant_kv(op)) {
        return 0;
    }

    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);

    const size_t k_size = ggml_metal_op_flash_attn_ext_kv_f16_k_size(op);

    // when V is a view of K, the dequantized V is a view of the dequantized K
    const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);
    if (v_is_view_of_k) {
        return k_size;
    }

    const size_t v_size = GGML_PAD(sizeof(ggml_fp16_t)*(size_t) ne20*ne21*ne22*ne23, 16);

    return k_size + v_size;
}

// the queries as half for kernel_flash_attn_ext_sel8_tensor, whole groups of 32 rows
static size_t ggml_metal_op_flash_attn_ext_size_qh(const ggml_tensor * op, int gt) {
    return sizeof(ggml_fp16_t)*op->src[0]->ne[0]*32*(size_t) ((op->src[0]->ne[1] + gt - 1)/gt)*op->src[1]->ne[2]*op->src[0]->ne[3];
}

// they lie in the memory for partial results, which that kernel does not use, or behind the lists if they need more
static size_t ggml_metal_op_flash_attn_ext_extra_qh(const ggml_tensor * op, int gt) {
    const size_t size = ggml_metal_op_flash_attn_ext_size_qh(op, gt);

    return size <= ggml_metal_op_flash_attn_ext_extra_tmp(op) ? 0 : size;
}

// size of the sparse index lists: one list of KV indices per mask row,
// padded with -1 up to a multiple of OP_FLASH_ATTN_EXT_VEC_NCPSG
size_t ggml_metal_op_flash_attn_ext_extra_idx(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT || op->op == GGML_OP_FLASH_ATTN_EXT_BANDED);

    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);

    const int n_kv_max = ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op);

    if (n_kv_max <= 0) {
        return 0;
    }

    const int n_kv_max_padded = GGML_PAD(n_kv_max, OP_FLASH_ATTN_EXT_VEC_NCPSG);

    // query rows that share a list take whole groups
    const int     nh     = ggml_metal_op_flash_attn_ext_sel_tensor_nh(op, true);
    const int     gt     = ggml_metal_op_flash_attn_ext_sel_tensor_gt(op, nh);
    const int64_t n_rows = GGML_PAD(ne31, gt);

    size_t res = GGML_PAD(sizeof(int32_t)*(size_t) n_kv_max_padded*n_rows*ne32*ne33, 16);

    const int runs = ggml_metal_op_flash_attn_ext_sel_tensor_runs(op, gt);
    if (runs > 0) {
        // the head of every list
        res = GGML_PAD(res + sizeof(int32_t)*(size_t) (n_rows/gt)*ne32*ne33, 16);
    }
    if (runs == 1) {
        res += ggml_metal_op_flash_attn_ext_extra_qh(op, gt);
    }

    return res;
}

// GGML_METAL_FA_ROWS_CAP=1: slices (chats) that share one K/V cache are padded to the longest list, so room for all of
// them at once is n_slices times the cache. The room holds one cache instead, and the slices that do not fit next to
// each other go one group after the other. A value above 1 is the smallest room in rows (1: 16384). Returns the rows the room holds, 0 if there is nothing to split
static int64_t ggml_metal_op_flash_attn_ext_rows_cap(const ggml_tensor * op) {
    static const int64_t n_min = [] {
        const char * env = getenv("GGML_METAL_FA_ROWS_CAP");
        const int64_t val = env ? atoi(env) : 0;
        if (val > 0) {
            GGML_LOG_INFO("ggml_metal: listed cache rows are gathered in groups of chats (GGML_METAL_FA_ROWS_CAP)\n");
        }
        return val == 1 ? 16384 : val;
    }();

    const ggml_tensor * kv_rows = op->src[5];

    if (n_min <= 0 || op->op != GGML_OP_FLASH_ATTN_EXT || !kv_rows || kv_rows->ne[1] < 2 || !op->src[3] || op->src[4] ||
        op->src[6] || op->src[7] || op->src[1]->ne[3] != 1 || ggml_is_quantized(op->src[1]->type) ||
        (op->src[3]->ne[3] != 1 && op->src[3]->ne[3] != kv_rows->ne[1]) ||
        ggml_metal_op_flash_attn_ext_has_hot(op) || ggml_metal_op_flash_attn_ext_use_vec(op)) {
        return 0;
    }

    const int64_t n_rows = kv_rows->ne[0];
    const int64_t cap    = std::max<int64_t>({ op->src[1]->ne[1], n_rows, n_min });

    return cap < n_rows*kv_rows->ne[1] ? cap : 0;
}

// size of the contiguous buffers holding the K/V rows referenced by the kv_rows lists
size_t ggml_metal_op_flash_attn_ext_extra_rows(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT || op->op == GGML_OP_FLASH_ATTN_EXT_BANDED);

    const ggml_tensor * kv_rows = op->src[5];

    if (!kv_rows || ggml_metal_op_flash_attn_ext_use_vec(op)) {
        return 0;
    }

    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);

    const int64_t n_rows   = kv_rows->ne[0];
    const int64_t n_slices = kv_rows->ne[1];

    if (const int64_t cap = ggml_metal_op_flash_attn_ext_rows_cap(op)) {
        // a group can take the folded kernels where all slices together do not, so it is room for both
        return ggml_metal_op_flash_attn_ext_rows_direct_k_off(op) +
            GGML_PAD(ggml_row_size(op->src[1]->type, ne10)*(size_t) cap*ne12, 16) +
            GGML_PAD(ggml_row_size(op->src[2]->type, ne20)*(size_t) cap*ne22, 16) +
            (size_t) (op->src[1]->nb[1] > ggml_row_size(op->src[1]->type, ne10)*ne12 ||
                      op->src[2]->nb[1] > ggml_row_size(op->src[2]->type, ne20)*ne22 ? cap*(op->src[1]->nb[1] + op->src[2]->nb[1]) : 0);
    }

    if (ggml_metal_op_flash_attn_ext_rows_direct(op)) {
        return ggml_metal_op_flash_attn_ext_rows_direct_k_off(op) + (size_t) n_rows*n_slices*(op->src[1]->nb[1] + op->src[2]->nb[1]);
    }

    // note: when V is a view of K, the gathered V is read from the gathered K, so only K is gathered
    const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);

    const ggml_type kv_type = ggml_metal_op_flash_attn_ext_kv_type(op);

    const size_t k_size = GGML_PAD(ggml_row_size(kv_type, ne10)*(size_t) n_rows*ne12*n_slices, 16);
    const size_t v_size = v_is_view_of_k ? 0 : GGML_PAD(ggml_row_size(kv_type, ne20)*(size_t) n_rows*ne22*n_slices, 16);

    return k_size + v_size;
}

// op_mem: the node that owns the room after the result, op is that node or a group of its slices
static int ggml_metal_op_flash_attn_ext_impl(ggml_metal_op_t ctx, const ggml_tensor * op, const ggml_tensor * op_mem) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS( int32_t, nb,  op,         nb);

    GGML_ASSERT(ne00 % 4 == 0);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    // mixed K/V types are dequantized inline only (no F16 pass)
    GGML_ASSERT(op->src[1]->type == op->src[2]->type || !ggml_metal_op_flash_attn_ext_dequant_kv(op));

    //GGML_ASSERT(ggml_are_same_shape (src1, src2));
    GGML_ASSERT(ne11 == ne21);
    GGML_ASSERT(ne12 == ne22);

    // one bit per cell, see ggml_top_k_mask_bits
    const bool mask_bits = op->src[3] && op->src[3]->type == GGML_TYPE_I32;

    GGML_ASSERT(!op->src[3] || op->src[3]->type == GGML_TYPE_F16 || (mask_bits && ggml_metal_op_flash_attn_ext_mask_bits_ok(op)));
    GGML_ASSERT(!op->src[3] || op->src[3]->ne[1] >= op->src[0]->ne[1] &&
            "the Flash-Attention Metal kernel requires the mask to be at least n_queries big");

    // K/V row lists (ggml_flash_attn_ext_rows): src[5] holds one list of cache rows per q slice
    // the attention loops then run over the mask columns and read K/V rows through the lists
    const ggml_tensor * kv_rows = op->src[5];
    const bool has_rows = kv_rows != nullptr;

    GGML_ASSERT(!has_rows || (kv_rows->type == GGML_TYPE_I32 && ggml_is_contiguous(kv_rows)));
    GGML_ASSERT(!has_rows || (kv_rows->ne[1] == ne03 && kv_rows->ne[2] == 1 && kv_rows->ne[3] == 1));
    GGML_ASSERT(!has_rows || op->src[3]);

    // the loop bound over the mask columns / K/V row lists
    const int64_t ne11_attn = has_rows ? kv_rows->ne[0] : ne11;

    // with kv_rows the pad buffer holds one gathered copy per q slice, not one per cache stream
    const int64_t ne_12_3_attn = has_rows ? ne03 : ne13;

    // the vec path gathers the rows of the partial last chunk with the pad kernel
    const bool pad_gather_rows = has_rows && ggml_metal_op_flash_attn_ext_use_vec(op);

    float scale;
    float max_bias;
    float logit_softcap;

    memcpy(&scale,         ((const int32_t *) op->op_params) + 0, sizeof(scale));
    memcpy(&max_bias,      ((const int32_t *) op->op_params) + 1, sizeof(max_bias));
    memcpy(&logit_softcap, ((const int32_t *) op->op_params) + 2, sizeof(logit_softcap));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const bool has_mask  = op->src[3] != NULL;
    const bool has_sinks = op->src[4] != NULL;

    // banded: add rel[dist] to the scores for 0 <= dist < ne_r0, with dist = iq1 + (ne11 - ne01) - ic
    // indexed bias (FLASH_ATTN_EXT with src[7], Inkling 2): add bias[bins[ic], head, query] to the scores, the F32
    // table [n_bins, n_head, ne01*ne03] bound in the rel slot, the bins [ne11, ne01*ne03] in their own
    const ggml_tensor * bias_idxs = op->op == GGML_OP_FLASH_ATTN_EXT ? op->src[7] : nullptr;
    const bool has_ib = bias_idxs != nullptr;
    GGML_ASSERT(!has_ib || (op->src[6]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[6]) &&
                            bias_idxs->type == GGML_TYPE_I32 && ggml_is_contiguous(bias_idxs) &&
                            bias_idxs->ne[0] == ne11 && !has_rows && op->src[3]));

    const ggml_tensor * ib_tab = has_ib ? op->src[6] : nullptr;
    GGML_ASSERT(!has_ib || ib_tab->nb[0] == ggml_type_size(ib_tab->type));

    const ggml_tensor * rel = op->op == GGML_OP_FLASH_ATTN_EXT_BANDED ? op->src[6] : nullptr;
    const bool has_rel = rel != nullptr;

    GGML_ASSERT(!has_rel || rel->type == GGML_TYPE_F32 || rel->type == GGML_TYPE_F16 || rel->type == GGML_TYPE_BF16);
    GGML_ASSERT(!has_rel || rel->nb[0] == ggml_type_size(rel->type));

    // 0: F32, 1: F16, 2: BF16
    const int32_t rel_type = !has_rel ? 0 : rel->type == GGML_TYPE_F16 ? 1 : rel->type == GGML_TYPE_BF16 ? 2 : 0;

    const int32_t  ne_r0 = has_rel ? (int32_t) rel->ne[0] : 0;
    const uint64_t nb_r1 = has_rel ? rel->nb[1] : 0;
    const uint64_t nb_r2 = has_rel ? rel->nb[2] : 0;
    const uint64_t nb_r3 = has_rel && rel->ne[3] > 1 ? rel->nb[3] : 0;

    const uint64_t nb_i1 = has_ib ? bias_idxs->nb[1] : 0;
    const uint64_t nb_i3 = has_ib ? (uint64_t) ne01*bias_idxs->nb[1] : 0;

    const uint64_t nb_s1 = has_sinks && op->src[4]->ne[1] > 1 ? op->src[4]->nb[1] : 0;
    const uint64_t nb_s2 = has_sinks && op->src[4]->ne[2] > 1 ? op->src[4]->nb[2] : 0;

    GGML_ASSERT(!has_rows || has_mask);
    const bool has_bias  = max_bias > 0.0f; // max_bias <= 0 disables ALiBi (matches CPU and soft_max)
    const bool has_scap  = logit_softcap != 0.0f;

    const uint32_t n_head      = op->src[0]->ne[2];
    const  int32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    GGML_ASSERT(ne01 < 65536);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(op->src[2]);
    ggml_metal_buffer_id bid_src3 = has_mask  ? ggml_metal_get_buffer_id(op->src[3]) : bid_src0;
    ggml_metal_buffer_id bid_src4 = has_sinks ? ggml_metal_get_buffer_id(op->src[4]) : bid_src0;
    ggml_metal_buffer_id bid_rel  = has_rel   ? ggml_metal_get_buffer_id(rel)        : bid_src0;
    if (has_ib) {
        bid_rel = ggml_metal_get_buffer_id(ib_tab); // the indexed bias table is bound in the rel slot
    }
    ggml_metal_buffer_id bid_ib   = has_ib    ? ggml_metal_get_buffer_id(bias_idxs)  : bid_src0;

    // K/V blocks of a second type (ggml-fa-hot.h)
    const bool has_hot = ggml_metal_op_flash_attn_ext_has_hot(op);

    ggml_metal_kargs_flash_attn_ext_hot args_hot = {};
    ggml_metal_buffer_id bid_hot_k = {};
    ggml_metal_buffer_id bid_hot_v = {};
    ggml_metal_buffer_id bid_map   = {};

    if (has_hot) {
        static_assert(GGML_METAL_FA_HOT_BLOCK == GGML_FA_HOT_BLOCK, "block size");

        const ggml_fa_hot hot = ggml_flash_attn_ext_get_hot(op);

        args_hot.nbk1  = hot.nbk1;
        args_hot.nbk2  = hot.nbk2;
        args_hot.nbv1  = hot.nbv1;
        args_hot.nbv2  = hot.nbv2;
        args_hot.n_map = (int32_t) hot.n_map;

        args_hot.cache_q8 = op->src[1]->type == GGML_TYPE_Q8_0;
        args_hot.pool_q8  = hot.type == GGML_TYPE_Q8_0;

        bid_hot_k = ggml_metal_get_buffer_id(op->src[8]);
        bid_hot_v = bid_hot_k;
        bid_hot_k.offs += hot.k - (const char *) op->src[8]->data;
        bid_hot_v.offs += hot.v - (const char *) op->src[8]->data;

        bid_map = ggml_metal_get_buffer_id(op->src[9]);
    }

    ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_pad = ggml_metal_get_buffer_id(op_mem);
    bid_pad.offs += ggml_nbytes(op_mem);

    ggml_metal_buffer_id bid_blk = bid_pad;
    bid_blk.offs += ggml_metal_op_flash_attn_ext_extra_pad(op);

    ggml_metal_buffer_id bid_tmp = bid_blk;
    bid_tmp.offs += ggml_metal_op_flash_attn_ext_extra_blk(op);

    ggml_metal_buffer_id bid_kv_f16 = bid_tmp;
    bid_kv_f16.offs += ggml_metal_op_flash_attn_ext_extra_tmp(op);

    // sparse path: gather the finite mask entries into index lists and run the vec kernels over them
    const int n_kv_max_sparse = ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op);
    const bool use_sparse = n_kv_max_sparse > 0;
    const int n_kv_max_padded = use_sparse ? GGML_PAD(n_kv_max_sparse, OP_FLASH_ATTN_EXT_VEC_NCPSG) : 0;

    const bool use_vec = ggml_metal_op_flash_attn_ext_use_vec(op);

    // with kv_rows, the non-vec path gathers the referenced rows into a contiguous buffer of the
    // attention type - quantized KV is first dequantized with the F16 pass
    // folded: only the chunks that are not one run of cache rows are gathered
    const bool rows_direct = ggml_metal_op_flash_attn_ext_rows_direct(op);
    const bool rows_gather = has_rows && !use_vec && !rows_direct;

    // the vec kernels dequantize the KV inline; no need for the F16 dequant pass in the sparse path
    const bool dequant_kv = ggml_metal_op_flash_attn_ext_dequant_kv(op);
    const ggml_type kv_type = dequant_kv ? GGML_TYPE_F16 : op->src[1]->type;

    ggml_metal_buffer_id bid_idx = bid_kv_f16;
    bid_idx.offs += ggml_metal_op_flash_attn_ext_extra_kv_f16(op);

    // contiguous K/V buffers holding the rows referenced by the kv_rows lists
    ggml_metal_buffer_id bid_rows = bid_idx;
    bid_rows.offs += ggml_metal_op_flash_attn_ext_extra_idx(op);

    ggml_metal_buffer_id bid_k = bid_src1;
    ggml_metal_buffer_id bid_v = bid_src2;

    uint64_t nb10_attn = nb10;
    uint64_t nb11_attn = nb11;
    uint64_t nb12_attn = nb12;
    uint64_t nb13_attn = nb13;
    uint64_t nb20_attn = nb20;
    uint64_t nb21_attn = nb21;
    uint64_t nb22_attn = nb22;
    uint64_t nb23_attn = nb23;

    ggml_type type_k_attn = op->src[1]->type;
    ggml_type type_v_attn = op->src[2]->type;

    if (dequant_kv) {
        assert(ggml_metal_op_flash_attn_ext_extra_kv_f16(op) != 0);

        if (has_hot && ne01 == 1) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                GGML_LOG_WARN("ggml_metal: single tokens convert the whole KV cache with a window to F16, this is slow (head size %d)\n", ne00);
            }
        }

        const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);

        const int64_t nblocks1_64 = (ne10/ggml_blck_size(op->src[1]->type))*(int64_t) ne11*ne12*ne13;
        GGML_ASSERT(nblocks1_64 <= INT32_MAX);
        const int32_t nblocks1 = nblocks1_64;

        ggml_metal_buffer_id bid_v_f16 = bid_kv_f16;
        bid_v_f16.offs += ggml_metal_op_flash_attn_ext_kv_f16_k_size(op);

        auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_kv_f16(lib, op);
        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline0), 256);

        // K
        ggml_metal_kargs_flash_attn_ext_kv_f16 args_k = {
            /*.ne0    =*/ ne10,
            /*.ne1    =*/ ne11,
            /*.ne2    =*/ ne12,
            /*.ne3    =*/ ne13,
            /*.nb0    =*/ nb10,
            /*.nb1    =*/ nb11,
            /*.nb2    =*/ nb12,
            /*.nb3    =*/ nb13,
            /*.nblocks =*/ nblocks1,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline0);
        ggml_metal_encoder_set_bytes   (enc, &args_k, sizeof(args_k), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src1,        1);
        ggml_metal_encoder_set_buffer  (enc, bid_kv_f16, 2);
        if (has_hot) {
            ggml_metal_encoder_set_bytes (enc, &args_hot, sizeof(args_hot), 3);
            ggml_metal_encoder_set_buffer(enc, bid_hot_k, 4);
            ggml_metal_encoder_set_buffer(enc, bid_map,   5);
        }

        ggml_metal_encoder_dispatch_threadgroups(enc, (nblocks1 + nth - 1)/nth, 1, 1, nth, 1, 1);

        // V (skip when V is a view of K: the dequantized V is a view of the dequantized K)
        if (!v_is_view_of_k) {
            const int64_t nblocks2_64 = (ne20/ggml_blck_size(op->src[2]->type))*(int64_t) ne21*ne22*ne23;
            GGML_ASSERT(nblocks2_64 <= INT32_MAX);
            const int32_t nblocks2 = nblocks2_64;

            ggml_metal_kargs_flash_attn_ext_kv_f16 args_v = {
                /*.ne0    =*/ ne20,
                /*.ne1    =*/ ne21,
                /*.ne2    =*/ ne22,
                /*.ne3    =*/ ne23,
                /*.nb0    =*/ nb20,
                /*.nb1    =*/ nb21,
                /*.nb2    =*/ nb22,
                /*.nb3    =*/ nb23,
                /*.nblocks =*/ nblocks2,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args_v, sizeof(args_v), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2,        1);
            ggml_metal_encoder_set_buffer  (enc, bid_v_f16,       2);
            if (has_hot) {
                ggml_metal_kargs_flash_attn_ext_hot args_hot_v = args_hot;
                args_hot_v.nbk1 = args_hot.nbv1;
                args_hot_v.nbk2 = args_hot.nbv2;

                ggml_metal_encoder_set_bytes (enc, &args_hot_v, sizeof(args_hot_v), 3);
                ggml_metal_encoder_set_buffer(enc, bid_hot_v, 4);
                ggml_metal_encoder_set_buffer(enc, bid_map,   5);
            }

            ggml_metal_encoder_dispatch_threadgroups(enc, (nblocks2 + nth - 1)/nth, 1, 1, nth, 1, 1);
        }

        // the pad and attention kernels read the dequantized KV
        ggml_metal_op_concurrency_reset(ctx);

        bid_k = bid_kv_f16;
        bid_v = v_is_view_of_k ? bid_k : bid_v_f16;

        type_k_attn = GGML_TYPE_F16;
        type_v_attn = GGML_TYPE_F16;

        // contiguous F16 layout of the dequantized K
        nb10_attn = sizeof(ggml_fp16_t);
        nb11_attn = nb10_attn*ne10;
        nb12_attn = nb11_attn*ne11;
        nb13_attn = nb12_attn*ne12;

        // if V is a view of K, the dequantized V is read from the dequantized K with K's strides
        if (v_is_view_of_k) {
            nb20_attn = nb10_attn;
            nb21_attn = nb11_attn;
            nb22_attn = nb12_attn;
            nb23_attn = nb13_attn;
        } else {
            // contiguous F16 layout of the dequantized V
            nb20_attn = sizeof(ggml_fp16_t);
            nb21_attn = nb20_attn*ne20;
            nb22_attn = nb21_attn*ne21;
            nb23_attn = nb22_attn*ne22;
        }
    }

    if (rows_gather) {
        assert(ggml_metal_op_flash_attn_ext_extra_rows(op) != 0);

        const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);

        GGML_ASSERT(ne20 % 4 == 0);

        const size_t k_size = GGML_PAD(ggml_row_size(kv_type, ne10)*(size_t) ne11_attn*ne12*ne03, 16);

        ggml_metal_kargs_flash_attn_ext_rows args0 = {
            /*.ne11    =*/ (int32_t) ne11_attn,
            /*.ne_12_2 =*/ ne12,
            /*.ne10    =*/ ne10,
            /*.ne20    =*/ v_is_view_of_k ? 0 : ne20, // the gathered V is a view of the gathered K
            /*.v_off   =*/ k_size,
            /*.nb11    =*/ nb11_attn,
            /*.nb12    =*/ nb12_attn,
            /*.nb21    =*/ nb21_attn,
            /*.nb22    =*/ nb22_attn,
        };

        auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_rows(lib, op, kv_type);
        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline0), 64);

        ggml_metal_encoder_set_pipeline(enc, pipeline0);
        ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_k, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_v, 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(kv_rows), 3);
        ggml_metal_encoder_set_buffer  (enc, bid_rows, 4);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne11_attn, ne03, 1, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);

        // compact layout of the gathered rows: [DK, n_rows, n_head_kv, n_streams]
        bid_k = bid_rows;

        type_k_attn = kv_type;
        type_v_attn = kv_type;

        nb10_attn = ggml_type_size(kv_type);
        nb11_attn = nb10_attn*ne10;
        nb12_attn = nb11_attn*ne11_attn;
        nb13_attn = nb12_attn*ne12;

        // if V is a view of K, the gathered V is read from the gathered K with K's strides
        if (v_is_view_of_k) {
            bid_v = bid_k;

            nb20_attn = nb10_attn;
            nb21_attn = nb11_attn;
            nb22_attn = nb12_attn;
            nb23_attn = nb13_attn;
        } else {
            bid_v = bid_rows;
            bid_v.offs += k_size;

            nb20_attn = ggml_type_size(kv_type);
            nb21_attn = nb20_attn*ne20;
            nb22_attn = nb21_attn*ne11_attn;
            nb23_attn = nb22_attn*ne22;
        }
    } else if (has_rows) {
        if (rows_direct) {
            const uint64_t k_off = ggml_metal_op_flash_attn_ext_rows_direct_k_off(op);

            ggml_metal_kargs_flash_attn_ext_rows_chunk args0 = {
                /*.ne11    =*/ (int32_t) ne11_attn,
                /*.ne11_kv =*/ ne11,
                /*.k_off   =*/ k_off,
                /*.v_off   =*/ k_off + (uint64_t) ne11_attn*ne03*nb11,
                /*.nb11    =*/ nb11,
                /*.nb21    =*/ nb21,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_rows_chunk(lib);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_k, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_v, 2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(kv_rows), 3);
            ggml_metal_encoder_set_buffer  (enc, bid_rows, 4);

            ggml_metal_encoder_dispatch_threadgroups(enc, ne11_attn/OP_FLASH_ATTN_EXT_NCPSG, ne03, 1, 32, 1, 1);

            ggml_metal_op_concurrency_reset(ctx);
        }

        // the row lists select the rows from the K/V cache shared by all slices
        nb13_attn = 0;
        nb23_attn = 0;
    }

    auto encode_pad = [&](int32_t ncpsg) {
        assert(ggml_metal_op_flash_attn_ext_extra_pad(op) != 0);

        const uint64_t nbk_row = ggml_row_size(type_k_attn, ne10);
        const uint64_t nbv_row = ggml_row_size(type_v_attn, ne20);

        GGML_ASSERT(nbk_row <= nb11_attn && nbv_row <= nb21_attn);

        ggml_metal_kargs_flash_attn_ext_pad args0 = {
            /*.ne11    =*/(int32_t) ne11_attn,
            /*.ne_12_2 =*/ne12,
            /*.ne_12_3 =*/(int32_t) ne_12_3_attn,
            /*.nb11    =*/nb11_attn,
            /*.nb12    =*/nb12_attn,
            /*.nb13    =*/nb13_attn,
            /*.nb21    =*/nb21_attn,
            /*.nb22    =*/nb22_attn,
            /*.nb23    =*/nb23_attn,
            /*.ne31    =*/ne31,
            /*.ne32    =*/ne32,
            /*.ne33    =*/ne33,
            /*.nb31    =*/nb31,
            /*.nb32    =*/nb32,
            /*.nb33    =*/nb33,
            /*.nbk_row =*/nbk_row,
            /*.nbv_row =*/nbv_row,
        };

        auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_pad(lib, op, has_mask, pad_gather_rows, ncpsg);

        ggml_metal_encoder_set_pipeline(enc, pipeline0);
        ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    1);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 3);
        ggml_metal_encoder_set_buffer  (enc, bid_pad,  4);
        ggml_metal_encoder_set_buffer  (enc, pad_gather_rows ? ggml_metal_get_buffer_id(kv_rows) : bid_src0, 5);

        assert(ne12 == ne22);
        assert(ne13 == ne23);

        ggml_metal_encoder_dispatch_threadgroups(enc, ncpsg, std::max(ne12, ne32), std::max<int64_t>(ne_12_3_attn, ne33), 32, 1, 1);
    };

    // reduce the partial results of nwg workgroups from bid_tmp into bid_dst
    const auto encode_fa_reduce = [&](int32_t nwg) {
        ggml_metal_op_concurrency_reset(ctx);

        const int32_t nrows = ne1*ne2*ne3;

        ggml_metal_kargs_flash_attn_ext_vec_reduce args0 = {
            nrows,
        };

        auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_vec_reduce(lib, op, ne20, nwg);

        ggml_metal_encoder_set_pipeline(enc, pipeline0);
        ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

        ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, 32*nwg, 1, 1);
    };

    if (!use_sparse && ggml_metal_op_flash_attn_ext_use_tensor(op, props_dev->has_tensor)) {
        // tensor API kernel
        const int nqptg = ne00 >= 512 ? OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE : OP_FLASH_ATTN_EXT_TENSOR_NQPSG; // queries per threadgroup
        const int ncpsg = OP_FLASH_ATTN_EXT_TENSOR_NCPSG; // cache values per threadgroup
        const int nsg   = OP_FLASH_ATTN_EXT_TENSOR_NSG;
        const int32_t gqa_fold  = ggml_metal_op_flash_attn_ext_gqa_fold(op, nqptg);
        const int     nqptg_blk = nqptg / gqa_fold;
        const int32_t gqa_nwg   = ggml_metal_op_flash_attn_ext_gqa_nwg(op, gqa_fold);

        if (gqa_fold > 1) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                GGML_LOG_INFO("%s: GGML_METAL_FA_GQA_MATRIX engaged on tensor FA (ne01=%d, ne02=%d, ne12=%d, fold=%d, nwg=%d)\n",
                        __func__, ne01, ne02, ne12, gqa_fold, gqa_nwg);
            }
        }

        static_assert(OP_FLASH_ATTN_EXT_TENSOR_NCPSG == OP_FLASH_ATTN_EXT_NCPSG, "pad buffer size");

        bool need_sync = false;

        const bool has_kvpad = ne11_attn % ncpsg != 0;

        if (has_kvpad) {
            encode_pad(ncpsg);

            need_sync = true;
        }

        if (has_mask) {
            assert(ggml_metal_op_flash_attn_ext_extra_blk(op) != 0);

            ggml_metal_kargs_flash_attn_ext_blk args0 = {
                /*.ne01 =*/ ne01,
                /*.ne30 =*/ ne30,
                /*.ne31 =*/ ne31,
                /*.ne32 =*/ ne32,
                /*.ne33 =*/ ne33,
                /*.nb31 =*/ nb31,
                /*.nb32 =*/ nb32,
                /*.nb33 =*/ nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_blk(lib, op, nqptg_blk, ncpsg, gqa_fold > 1);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_blk,  2);

            const int32_t nblk1 = ((ne01 + nqptg_blk - 1)/nqptg_blk);
            const int32_t nblk0 = ((ne30 + ncpsg - 1)/ncpsg);

            ggml_metal_encoder_dispatch_threadgroups(enc, nblk0, nblk1, ne32*ne33, 32, 1, 1);

            need_sync = true;
        }

        if (need_sync) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        const int32_t ns10 = nb11_attn/nb10_attn;
        const int32_t ns20 = nb21_attn/nb20_attn;

        ggml_metal_kargs_flash_attn_ext args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ (int32_t) ne11_attn,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ has_rows ? ne03 : ne13, // the gathered K/V holds one copy per stream
            /*.ns10          =*/ ns10,
            /*.nb11          =*/ nb11_attn,
            /*.nb12          =*/ nb12_attn,
            /*.nb13          =*/ nb13_attn,
            /*.ns20          =*/ ns20,
            /*.nb21          =*/ nb21_attn,
            /*.nb22          =*/ nb22_attn,
            /*.nb23          =*/ nb23_attn,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
            /*.ne_r0         =*/ ne_r0,
            /*.q_off         =*/ ne11 - ne01,
            /*.nb_r1         =*/ nb_r1,
            /*.nb_r2         =*/ nb_r2,
            /*.nb_r3         =*/ nb_r3,
            /*.nb_s1         =*/ nb_s1,
            /*.nb_s2         =*/ nb_s2,
            /*.nb_i1         =*/ nb_i1,
            /*.nb_i3         =*/ nb_i3,
        };
        ggml_metal_op_flash_attn_ext_set_ib(args, ib_tab, ne01);

        // shared memory layout: queries (16-bit), scores (float), probabilities (16-bit), row scale (float), rescale flag (int)
        const size_t smem = GGML_PAD(nqptg*ne00*sizeof(ggml_fp16_t) + nqptg*ncpsg*(sizeof(float) + sizeof(ggml_fp16_t)) + nqptg*sizeof(float) + sizeof(int32_t), 16);

        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext_tensor(lib, op, has_mask, has_sinks, has_bias, has_scap, kv_type, has_kvpad, has_rel, rel_type);

        GGML_ASSERT(nsg*32 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_blk,  6);
        ggml_metal_encoder_set_buffer  (enc, gqa_nwg > 1 ? bid_tmp : bid_dst,  7);
        ggml_metal_encoder_set_buffer  (enc, bid_pad,  8);
        ggml_metal_encoder_set_buffer  (enc, bid_rel,  9);
        ggml_metal_encoder_set_buffer  (enc, bid_ib,  10);
        if (rows_direct) {
            ggml_metal_encoder_set_buffer(enc, bid_rows, 10); // the folded kernels have no indexed bias
        }

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg_blk - 1)/nqptg_blk, ne02/gqa_fold, ne03*gqa_nwg, 32, nsg, 1);

        if (gqa_nwg > 1) {
            encode_fa_reduce(gqa_nwg);
        }
    } else if (!use_sparse && !ggml_metal_op_flash_attn_ext_use_vec(op)) {
        // 8x8 simdgroup kernel
        const int nqptg = OP_FLASH_ATTN_EXT_NQPSG; // queries per threadgroup
        const int ncpsg = OP_FLASH_ATTN_EXT_NCPSG; // cache values per simdgroup
        const int32_t gqa_fold  = ggml_metal_op_flash_attn_ext_gqa_fold(op, nqptg);
        const int     nqptg_blk = nqptg / gqa_fold;
        const int32_t gqa_nwg   = ggml_metal_op_flash_attn_ext_gqa_nwg(op, gqa_fold);

        if (gqa_fold > 1) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                GGML_LOG_INFO("%s: GGML_METAL_FA_GQA_MATRIX engaged on simdgroup FA (ne01=%d, ne02=%d, ne12=%d, fold=%d, nwg=%d)\n",
                        __func__, ne01, ne02, ne12, gqa_fold, gqa_nwg);
            }
        }

        GGML_ASSERT(nqptg <= 32);
        GGML_ASSERT(nqptg  % 8  == 0);
        GGML_ASSERT(ncpsg  % 32 == 0);

        bool need_sync = false;

        const bool has_kvpad = ne11_attn % ncpsg != 0;

        if (has_kvpad) {
            encode_pad(ncpsg);

            need_sync = true;
        }

        if (has_mask) {
            assert(ggml_metal_op_flash_attn_ext_extra_blk(op) != 0);

            ggml_metal_kargs_flash_attn_ext_blk args0 = {
                /*.ne01 =*/ ne01,
                /*.ne30 =*/ ne30,
                /*.ne31 =*/ ne31,
                /*.ne32 =*/ ne32,
                /*.ne33 =*/ ne33,
                /*.nb31 =*/ nb31,
                /*.nb32 =*/ nb32,
                /*.nb33 =*/ nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_blk(lib, op, nqptg_blk, ncpsg, gqa_fold > 1);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_blk,  2);

            const int32_t nblk1 = ((ne01 + nqptg_blk - 1)/nqptg_blk);
            const int32_t nblk0 = ((ne30 + ncpsg - 1)/ncpsg);

            ggml_metal_encoder_dispatch_threadgroups(enc, nblk0, nblk1, ne32*ne33, 32, 1, 1);

            need_sync = true;
        }

        if (need_sync) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        // mixed K/V types: V can be quantized while K is not (no F16 pass for mixed types)
        const int need_scratch = (ggml_is_quantized(kv_type) || kv_type == GGML_TYPE_F8_E4M3 || (!dequant_kv && ggml_is_quantized(op->src[2]->type))) ? 1 : 0;

        // shared memory layout (halfs unless noted):
        //   queries/attn/result: Q*(DK + 2*PAD2(DV,64) + 4*C)
        //   quantized KV scratch: 16*32*NSG (only when need_scratch)
        const int64_t dv_pad = GGML_PAD(ne20, 64);

        auto fa_smem = [&](int32_t nsg) -> size_t {
            const size_t smem_half = nqptg*(ne00 + 2*dv_pad + 4*ncpsg) + need_scratch*(16*32*nsg);
            return GGML_PAD(smem_half*sizeof(ggml_fp16_t), 16);
        };

        // simdgroups per threadgroup (a.k.a. warps)
        int32_t nsg = ne00 >= 512 ? 8 : 4;

        // the quantized KV scratch can exceed the threadgroup limit for large heads
        if (fa_smem(nsg) > props_dev->max_theadgroup_memory_size) {
            nsg = 4;
        }

        const size_t smem = fa_smem(nsg);

        const int32_t ns10 = nb11_attn/nb10_attn;
        const int32_t ns20 = nb21_attn/nb20_attn;

        ggml_metal_kargs_flash_attn_ext args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ (int32_t) ne11_attn,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ has_rows ? ne03 : ne13, // the gathered K/V holds one copy per stream
            /*.ns10          =*/ ns10,
            /*.nb11          =*/ nb11_attn,
            /*.nb12          =*/ nb12_attn,
            /*.nb13          =*/ nb13_attn,
            /*.ns20          =*/ ns20,
            /*.nb21          =*/ nb21_attn,
            /*.nb22          =*/ nb22_attn,
            /*.nb23          =*/ nb23_attn,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
            /*.ne_r0         =*/ ne_r0,
            /*.q_off         =*/ ne11 - ne01,
            /*.nb_r1         =*/ nb_r1,
            /*.nb_r2         =*/ nb_r2,
            /*.nb_r3         =*/ nb_r3,
            /*.nb_s1         =*/ nb_s1,
            /*.nb_s2         =*/ nb_s2,
            /*.nb_i1         =*/ nb_i1,
            /*.nb_i3         =*/ nb_i3,
        };
        ggml_metal_op_flash_attn_ext_set_ib(args, ib_tab, ne01);

        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext(lib, op, has_mask, has_sinks, has_bias, has_scap, has_kvpad, nsg, kv_type, ns10, ns20, has_rel, rel_type);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_pad,  6);
        ggml_metal_encoder_set_buffer  (enc, bid_blk,  7);
        ggml_metal_encoder_set_buffer  (enc, gqa_nwg > 1 ? bid_tmp : bid_dst,  8);
        ggml_metal_encoder_set_buffer  (enc, bid_rel,  9);
        ggml_metal_encoder_set_buffer  (enc, bid_ib,  10);
        if (has_hot && !dequant_kv) {
            ggml_metal_encoder_set_bytes (enc, &args_hot, sizeof(args_hot), 11);
            ggml_metal_encoder_set_buffer(enc, bid_hot_k, 12);
            ggml_metal_encoder_set_buffer(enc, bid_hot_v, 13);
            ggml_metal_encoder_set_buffer(enc, bid_map,   14);

            // one line per process and kind, so that a log shows which kernel ran
            static bool logged[2] = { false, false };
            if (!logged[ne01 == 1]) {
                logged[ne01 == 1] = true;
                GGML_LOG_INFO("ggml_metal: tile kernel for a KV cache with a window is on for %s (head size %d, %d query heads per tile)\n",
                        ne01 == 1 ? "single tokens" : "small batches", ne00, gqa_fold);
            }
        }
        if (rows_direct) {
            ggml_metal_encoder_set_buffer(enc, bid_rows, 10); // the folded kernels have no indexed bias
        }

        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg_blk - 1)/nqptg_blk, ne02/gqa_fold, ne03*gqa_nwg, 32, nsg, 1);

        if (gqa_nwg > 1) {
            encode_fa_reduce(gqa_nwg);
        }
    } else {
        // vec kernel
        // sparse: the index lists are per query row, so a threadgroup can share KV with Q == 1 only
        // mixed K/V types: only the baseline vec configuration is instantiated
        auto cfg = use_sparse || op->src[1]->type != op->src[2]->type
                ? ggml_metal_tuning::fa_vec_baseline_cfg((int) ne00, (int) ne20)
                : ggml_metal_tuning::fa_vec_pick(
                          props_dev->gpu_family,
                          (int) (has_hot ? GGML_TYPE_Q8_0 : op->src[1]->type),
                          (int) ne00, (int) ne20,   // dk, dv (ne00 == dk for FA)
                          ne11, has_hot ? 1 : ne01);

        // a window: one query per threadgroup only
        if (has_hot && cfg.Q != 1) {
            cfg = ggml_metal_tuning::fa_vec_baseline_cfg((int) ne00, (int) ne20);
        }

        if (has_hot) {
            // GGML_METAL_FA_HOT_NE=1|2|4: cells per simdgroup and step, where the head size allows it
            static const char * env_ne = getenv("GGML_METAL_FA_HOT_NE");
            for (int ne : ggml_metal_tuning::fa_vec_legal_ne((int) ne00, (int) ne20)) {
                if (env_ne && atoi(env_ne) == ne) {
                    cfg.NE = (int8_t) ne;
                }
            }
        }

        int nqptg = cfg.Q; // queries per threadgroup

        const int ncpsg = OP_FLASH_ATTN_EXT_VEC_NCPSG; // cache values per simdgroup !! sync with kernel template arguments !!
        const int nhptg = 1;                           // heads per threadgroup

        GGML_ASSERT(nqptg <= 32);
        GGML_ASSERT(nqptg == 1 || nqptg == 2 || nqptg == 4);  // only instantiated Q values
        GGML_ASSERT(ncpsg  % 32 == 0);

        bool need_sync = false;

        // the window kernel stops at the last cell by itself
        const bool has_kvpad = !use_sparse && !has_hot && ne11_attn % ncpsg != 0;

        const int nh_tensor = use_sparse ? ggml_metal_op_flash_attn_ext_sel_tensor_nh(op, props_dev->has_tensor) : 0;

        // query rows that share one list
        int gt_tensor = ggml_metal_op_flash_attn_ext_sel_tensor_gt(op, nh_tensor);

        ggml_metal_pipeline_with_params pipeline_tensor = {};
        if (nh_tensor > 0) {
            pipeline_tensor = ggml_metal_library_get_pipeline_flash_attn_ext_sel_tensor(lib, op, nh_tensor, gt_tensor);
            if (!pipeline_tensor.pipeline) {
                gt_tensor = 1; // the vector kernels take one list per query row
            }
        }

        int runs_tensor = ggml_metal_op_flash_attn_ext_sel_tensor_runs(op, gt_tensor);
        if (runs_tensor > 0) {
            auto pipeline_runs = ggml_metal_library_get_pipeline_flash_attn_ext_sel8_tensor(lib, op, nh_tensor, runs_tensor == 1);
            if (pipeline_runs.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_runs) >= ne00) {
                pipeline_tensor = pipeline_runs;
            } else {
                runs_tensor = 0;
            }
        }

        if (use_sparse) {
            assert(ggml_metal_op_flash_attn_ext_extra_idx(op) != 0);

            GGML_ASSERT((mask_bits ? 32*ne30 : ne30) == ne11);

            ggml_metal_kargs_flash_attn_ext_vec_idx args0 = {
                /*.ne30              =*/ ne30,
                /*.ne31              =*/ ne31,
                /*.ne32              =*/ ne32,
                /*.ne33              =*/ ne33,
                /*.nb31              =*/ nb31,
                /*.nb32              =*/ nb32,
                /*.nb33              =*/ nb33,
                /*.n_kv_max          =*/ n_kv_max_sparse,
                /*.n_kv_max_padded   =*/ n_kv_max_padded,
            };

            auto pipeline0 = mask_bits ?
                ggml_metal_library_get_pipeline_flash_attn_ext_idx_bits(lib, gt_tensor, runs_tensor > 0) : runs_tensor > 0 ?
                ggml_metal_library_get_pipeline_flash_attn_ext_sel_runs(lib, gt_tensor) : gt_tensor > 1 ?
                ggml_metal_library_get_pipeline_flash_attn_ext_sel_idx(lib, gt_tensor) :
                ggml_metal_library_get_pipeline_flash_attn_ext_vec_idx(lib, op);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_idx,  2);

            int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline0), 256);
            nth = std::max(32, (nth/32)*32);

            ggml_metal_encoder_dispatch_threadgroups(enc, (ne31 + gt_tensor - 1)/gt_tensor, ne32, ne33, nth, 1, 1);

            need_sync = true;
        }

        if (has_kvpad) {
            encode_pad(ncpsg);

            need_sync = true;
        }

        if (need_sync) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        // note: for simplicity assume the K is larger or equal than V
        GGML_ASSERT(ne10 >= ne20);

        // shared memory layout (halfs unless noted):
        //   queries:      Q*NSG*PAD2(ne00, 128)
        //   attn + mask:  NSG*4*Q*C
        //   results:      2*NSG*Q*PAD2(ne20, 128)
        //   sparse idx:   NSG*C ints (when use_sparse, or when gathering K/V rows)
        //   f8_e4m3 lut:  256 halfs (when kv_type == GGML_TYPE_F8_E4M3)
        const int64_t dk_pad = GGML_PAD(ne00, 128);
        const int64_t dv_pad = GGML_PAD(ne20, 128);

        auto fa_vec_smem = [&](int64_t nsg, int32_t nqptg) -> size_t {
            const size_t smem_half = (size_t) (dk_pad + 4*ncpsg + 2*dv_pad)*nqptg*nsg;
            return GGML_PAD(
                smem_half*sizeof(ggml_fp16_t) +
                ((use_sparse || has_rows) ? (size_t) nsg*ncpsg*sizeof(int) : 0) +
                (kv_type == GGML_TYPE_F8_E4M3 ? 256*sizeof(ggml_fp16_t) : 0),
                16);
        };

        int64_t nsg = 1;

        // workgroups
        // each workgroup handles nsg*nkpsg cache values
        int32_t nwg = 1;
        if (use_sparse) {
            if (ne01 > 32) {
                // large sparse batch
                nwg = 1;
                nsg = 1;
                if (n_kv_max_padded == 640) {
                    nsg = 4; // 640 % (4*32) == 0
                } else {
                    while (2*nwg*nsg*ncpsg < n_kv_max_padded && nsg < 4) {
                        nsg *= 2;
                    }
                }
            } else {
                // small sparse batch
                nwg = 32;
                nsg = 1;
                while (2*nwg*nsg*ncpsg < n_kv_max_padded && nsg < 4) {
                    nsg *= 2;
                }
            }
        } else {
            nwg = 32;
            nsg = 1;
            while (2*nwg*nsg*ncpsg < ne11_attn && nsg < 4) {
                nsg *= 2;
            }
        }

        // fall back to baseline (Q=1) if the tuned config exceeds threadgroup memory
        if (fa_vec_smem(nsg, nqptg) > props_dev->max_theadgroup_memory_size) {
            cfg   = ggml_metal_tuning::fa_vec_baseline_cfg((int) ne00, (int) ne20);
            nqptg = cfg.Q;  // = 1
        }

        const int32_t ns10 = nb11_attn/nb10_attn;
        const int32_t ns20 = nb21_attn/nb20_attn;

        ggml_metal_kargs_flash_attn_ext_vec args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ use_sparse ? n_kv_max_padded : (int32_t) ne11_attn,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ has_rows ? ne03 : ne13,
            /*.ns10          =*/ ns10,
            /*.nb11          =*/ nb11_attn,
            /*.nb12          =*/ nb12_attn,
            /*.nb13          =*/ nb13_attn,
            /*.ns20          =*/ ns20,
            /*.nb21          =*/ nb21_attn,
            /*.nb22          =*/ nb22_attn,
            /*.nb23          =*/ nb23_attn,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
            /*.n_kv_max_padded =*/ n_kv_max_padded,
            /*.ne_r0         =*/ ne_r0,
            /*.q_off         =*/ ne11 - ne01,
            /*.nb_r1         =*/ nb_r1,
            /*.nb_r2         =*/ nb_r2,
            /*.nb_r3         =*/ nb_r3,
            /*.nb_s1         =*/ nb_s1,
            /*.nb_s2         =*/ nb_s2,
            /*.nb_i1         =*/ nb_i1,
            /*.nb_i3         =*/ nb_i3,
            /*.mask_bits     =*/ mask_bits,
        };
        ggml_metal_op_flash_attn_ext_set_ib(args, ib_tab, ne01);

        if (pipeline_tensor.pipeline) {
            static const bool logged = [gt_tensor] {
                GGML_LOG_INFO("ggml_metal: the sparse attention path uses the matrix units (GGML_METAL_FA_SPARSE_TENSOR), %d tokens per list\n", gt_tensor);
                return true;
            }();
            (void) logged;

            const auto & pipeline = pipeline_tensor;

            if (runs_tensor > 0) {
                static const bool logged_runs = [runs_tensor] {
                    GGML_LOG_INFO("ggml_metal: the sparse attention path reads runs of 4 cells (GGML_METAL_FA_SPARSE_TENSOR_RUNS=%d)\n", runs_tensor);
                    return true;
                }();
                (void) logged_runs;

                // one thread per dimension: simdgroups of 32
                const int64_t NSG = ne00/32;
                const int64_t C   = 16*NSG;

                const size_t smem = GGML_PAD((size_t) (32*C*2 + 2*(C/4)*4 + 32*4 + 32*4 + 16 + (runs_tensor == 2 ? 32*ne00*2 : 0)), 16);

                GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

                const int64_t ng = (ne01 + gt_tensor - 1)/gt_tensor;

                ggml_metal_buffer_id bid_qh = bid_tmp;
                const size_t extra_qh = ggml_metal_op_flash_attn_ext_extra_qh(op, gt_tensor);
                if (extra_qh > 0) {
                    bid_qh = bid_idx;
                    bid_qh.offs += ggml_metal_op_flash_attn_ext_extra_idx(op) - extra_qh;
                }

                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
                ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
                ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
                ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
                ggml_metal_encoder_set_buffer  (enc, bid_idx,  5);
                ggml_metal_encoder_set_buffer  (enc, bid_dst,  6);
                ggml_metal_encoder_set_buffer  (enc, runs_tensor == 1 ? bid_qh : bid_dst, 7);

                ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

                ggml_metal_encoder_dispatch_threadgroups(enc, ng, ne12, ne03, ne00, 1, 1);

                return 1;
            }

            constexpr int64_t C   = 64;
            constexpr int64_t NSG = 4;

            GGML_ASSERT(NSG*32 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

            const int64_t H = nh_tensor;
            const size_t smem = gt_tensor > 1 ?
                GGML_PAD((size_t) (32*ne00*2 + 32*C*4 + 32*C*2 + C*4 + NSG*32*4 + 32*4 + 4), 16) :
                GGML_PAD((size_t) (H*ne00*2 + NSG*H*C*4 + H*C*2 + C*4 + C*4 + H*4 + 4), 16);

            GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
            ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
            ggml_metal_encoder_set_buffer  (enc, bid_idx,  5);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  6);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + gt_tensor - 1)/gt_tensor, ne12, ne03, 32*NSG, 1, 1);

            return 1;
        }

        auto pipeline = has_hot ?
            ggml_metal_library_get_pipeline_flash_attn_ext_vec_hot(lib, op, has_mask, has_sinks, has_bias, has_scap, cfg.NE, nsg, nwg) :
            ggml_metal_library_get_pipeline_flash_attn_ext_vec(lib, op, has_mask, has_sinks, has_bias, has_scap, has_kvpad, use_sparse, has_rows, nqptg, cfg.NE, nsg, nwg, kv_type, ns10, ns20, has_rel, rel_type);

        GGML_ASSERT(nsg*32 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        if (has_hot) {
            ggml_metal_encoder_set_buffer(enc, nwg == 1 ? bid_dst : bid_tmp, 6);
            ggml_metal_encoder_set_buffer(enc, bid_rel,   7);
            ggml_metal_encoder_set_buffer(enc, bid_ib,    8);
            ggml_metal_encoder_set_bytes (enc, &args_hot, sizeof(args_hot), 9);
            ggml_metal_encoder_set_buffer(enc, bid_hot_k, 10);
            ggml_metal_encoder_set_buffer(enc, bid_hot_v, 11);
            ggml_metal_encoder_set_buffer(enc, bid_map,   12);
            ggml_metal_encoder_set_buffer(enc, has_rows ? ggml_metal_get_buffer_id(kv_rows) : bid_map, 13);
        } else {
            ggml_metal_encoder_set_buffer(enc, use_sparse ? bid_idx : (has_rows ? ggml_metal_get_buffer_id(kv_rows) : bid_src0), 8);
            ggml_metal_encoder_set_buffer(enc, bid_rel,  9);
            ggml_metal_encoder_set_buffer(enc, bid_ib,  10);
            ggml_metal_encoder_set_buffer(enc, bid_pad,  6);
            ggml_metal_encoder_set_buffer(enc, nwg == 1 ? bid_dst : bid_tmp, 7);
        }

        const size_t smem = fa_vec_smem(nsg, nqptg);

        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

        if (nwg == 1) {
            // using 1 workgroup -> write the result directly into dst
            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, (ne02 + nhptg - 1)/nhptg, ne03*nwg, 32, nsg, 1);
        } else {
            // sanity checks
            assert(ggml_metal_op_flash_attn_ext_extra_tmp(op) != 0);

            GGML_ASSERT(ne01*ne02*ne03 == ne1*ne2*ne3);
            GGML_ASSERT((uint64_t)ne1*ne2*ne3 <= (1u << 31));

            // write the results from each workgroup into a temp buffer
            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, (ne02 + nhptg - 1)/nhptg, ne03*nwg, 32, nsg, 1);

            // sync the 2 kernels
            ggml_metal_op_concurrency_reset(ctx);

            // reduce the results from the workgroups
            {
                const int32_t nrows = ne1*ne2*ne3;

                ggml_metal_kargs_flash_attn_ext_vec_reduce args0 = {
                    nrows,
                };

                auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_vec_reduce(lib, op, ne20, nwg);

                ggml_metal_encoder_set_pipeline(enc, pipeline0);
                ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
                ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
                ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

                ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, 32*nwg, 1, 1);
            }
        }
    }

    return 1;
}

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
int ggml_metal_op_flash_attn_ext(ggml_metal_op_t ctx, int idx) {
    const ggml_tensor * op = ctx->node(idx);

    const int64_t cap = ggml_metal_op_flash_attn_ext_rows_cap(op);
    if (cap == 0) {
        return ggml_metal_op_flash_attn_ext_impl(ctx, op, op);
    }

    const ggml_tensor * kv_rows = op->src[5];

    const int64_t n_slices = kv_rows->ne[1];
    const int64_t n_group  = std::max<int64_t>(1, cap/kv_rows->ne[0]);

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: GGML_METAL_FA_ROWS_CAP engaged (%d chats, lists of %d rows, room for %d rows)\n",
                __func__, (int) n_slices, (int) kv_rows->ne[0], (int) cap);
    }

    for (int64_t i = 0; i < n_slices; i += n_group) {
        const int64_t n = std::min(n_group, n_slices - i);

        ggml_tensor q = *op->src[0];
        ggml_tensor m = *op->src[3];
        ggml_tensor r = *kv_rows;
        ggml_tensor d = *op;

        auto take = [&](ggml_tensor & t, int dim) {
            t.data      = (char *) t.data + i*t.nb[dim];
            t.ne[dim]   = n;
            t.view_offs = t.view_src ? t.view_offs + i*t.nb[dim] : 0;
        };

        take(q, 3);
        take(d, 3);
        take(r, 1);
        if (m.ne[3] != 1) {
            take(m, 3);
        }

        d.src[0] = &q;
        d.src[3] = &m;
        d.src[5] = &r;

        if (i > 0) {
            // the groups use the same room
            ggml_metal_op_concurrency_reset(ctx);
        }

        ggml_metal_op_flash_attn_ext_impl(ctx, &d, op);
    }

    return 1;
}
// SPDX-SnippetEnd

int ggml_metal_op_bin(ggml_metal_op_t ctx, int idx) {
    int n_fuse = 1;
    const ggml_metal_fusion * fusion = nullptr;

    const bool use_fusion = ctx->use_fusion();

    if (use_fusion) {
        int n = 1;
        fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        n_fuse = n;

        // snake activation autofuse: mul -> sin -> sqr -> mul -> add
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SNAKE) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_snake_fused(ctx, idx);
        }

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_GDN_DELTA_STEP) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_gdn_delta_step(ctx, idx, n_fuse);
        }

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_GDN_DELTA_REPLAY) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_gdn_delta_replay(ctx, idx, n_fuse);
        }

        // MoE output reduction: experts * weights -> weighted sum
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MOE_REDUCE) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_moe_reduce(ctx, idx);
        }
    }

    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int debug_fusion = ggml_metal_fusion_info_debug(ctx->finfo);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous_rows(op->src[1]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_bin args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.offs =*/ 0,
        /*.o1   =*/ { bid_src1.offs },
    };

    // c[0] = add(a,    b[0])
    // c[1] = add(c[0], b[1])
    // c[2] = add(c[1], b[2])
    // ...
    if (use_fusion && fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_ADD_CHAIN) {
        // the offsets of the fused addends are relative to the start of the src1 buffer
        for (int i = 1; i < n_fuse; i++) {
            args.o1[i] = ggml_metal_get_buffer_id(ctx->node(idx + i)->src[1]).offs;
        }

        ctx->count_fusions(fusion);

        if (debug_fusion > 1) {
            GGML_LOG_DEBUG("%s: fuse: ADD x %d\n", __func__, n_fuse);
        }
    }

    // the offsets of src1 and all fused buffers are relative to the start of the src1 buffer
    bid_src1.offs = 0;

    struct ggml_metal_pipeline_with_params pipeline;

    pipeline = ggml_metal_library_get_pipeline_bin(lib, op, n_fuse);

    if (n_fuse > 1) {
        bid_dst = ggml_metal_get_buffer_id(ctx->node(idx + n_fuse - 1));

        for (int i = 1; i < n_fuse; ++i) {
            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                ggml_metal_op_concurrency_reset(ctx);

                break;
            }
        }
    }

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne10 = ne10/4;
        args.ne0  = ne0/4;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);

    if (pipeline.cnt) {
        const int nth = MIN(256, args.ne0);

        ggml_metal_encoder_dispatch_threadgroups(enc, (args.ne0 + nth - 1)/nth, ggml_nrows(op), 1, nth, 1, 1);
    } else {
        const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        int nth = 1;

        while (2*nth < args.ne0 && nth < nth_max) {
            nth *= 2;
        }

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
    }

    return n_fuse;
}

int ggml_metal_op_silu_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    auto pipeline = ggml_metal_library_get_pipeline_silu_back(lib, op);

    const int64_t ne = ggml_nelements(op);

    ggml_metal_kargs_silu_back args = {
        /*.ne =*/ ne,
    };

    int arg_idx{0};

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), arg_idx++);

    const int nth = std::min<int64_t>(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne);
    const int64_t n = (ne + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_l2_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    float eps;
    memcpy(&eps, op->op_params, sizeof(float));

    ggml_metal_kargs_l2_norm args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.eps   =*/ eps,
    };

    auto pipeline = ggml_metal_library_get_pipeline_l2_norm(lib, op);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    int nth = 32; // SIMD width

    while (nth < ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_group_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t ngrp = ((const int32_t *) op->op_params)[0];

    float eps;
    memcpy(&eps, op->op_params + 1, sizeof(float));

    ggml_metal_kargs_group_norm args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.ngrp =*/ ngrp,
        /*.eps  =*/ eps,
    };

    auto pipeline = ggml_metal_library_get_pipeline_group_norm(lib, op);

    int nth = 32; // SIMD width
    //while (nth < ne00/4 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
    //    nth *= 2;
    //}

    //nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    //nth = std::min(nth, ne00/4);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ngrp, 1, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool use_fusion = ctx->use_fusion();

    const int debug_fusion = ggml_metal_fusion_info_debug(ctx->finfo);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float eps;
    memcpy(&eps, op->op_params, sizeof(float));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_norm args = {
        /*.ne00   =*/ ne00,
        /*.ne00_t =*/ ne00 % 4 == 0 ? ne00/4 : ne00,
        /*.nb1    =*/ nb1,
        /*.nb2    =*/ nb2,
        /*.nb3    =*/ nb3,
        /*.eps    =*/ eps,
        /*.nef1   =*/ { ne01 },
        /*.nef2   =*/ { ne02 },
        /*.nef3   =*/ { ne03 },
        /*.nbf1   =*/ { nb01 },
        /*.nbf2   =*/ { nb02 },
        /*.nbf3   =*/ { nb03 },
        /*.scale =*/ 1.0f,
    };

    int n_fuse = 1;
    bool fused_norm_scale = false;
    ggml_type add_type = GGML_TYPE_COUNT;

    ggml_metal_buffer_id bid_fuse[2] = { bid_src0, bid_src0 };

    // d[0] = norm(a)
    // d[1] = mul(d[0], b) or scale(d[0])
    // d[2] = add(d[1], c)
    if (use_fusion) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_MUL_SIGMUL) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_norm_mul_sigmul(ctx, idx, n);
        }

        if (fusion && (ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_MUL || ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_MUL_ADD)) {
            n_fuse = n;

            ctx->count_fusions(fusion);

            for (int i = 1; i < n_fuse; i++) {
                const ggml_tensor * fn = ctx->node(idx + i);
                const ggml_tensor * fs = fn->src[0] == ctx->node(idx + i - 1) ? fn->src[1] : fn->src[0];

                bid_fuse[i - 1] = ggml_metal_get_buffer_id(fs);

                args.nef1[i] = fs->ne[1];
                args.nef2[i] = fs->ne[2];
                args.nef3[i] = fs->ne[3];

                args.nbf1[i] = fs->nb[1];
                args.nbf2[i] = fs->nb[2];
                args.nbf3[i] = fs->nb[3];

                if (fn->op == GGML_OP_ADD) {
                    add_type = fs->type;
                }
            }

            if (debug_fusion > 1) {
                if (n_fuse == 2) {
                    GGML_LOG_DEBUG("%s: fuse: %s + MUL\n", __func__, ggml_op_name(op->op));
                }
                if (n_fuse == 3) {
                    GGML_LOG_DEBUG("%s: fuse: %s + MUL + ADD\n", __func__, ggml_op_name(op->op));
                }
            }
        }

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_SCALE) {
            n_fuse = n;
            fused_norm_scale = true;

            ctx->count_fusions(fusion);

            const ggml_tensor * scale_node = ctx->node(idx + 1);
            args.scale = ggml_get_op_params_f32(scale_node, 0);

            if (debug_fusion > 1) {
                GGML_LOG_DEBUG("%s: fuse: %s + SCALE\n", __func__, ggml_op_name(op->op));
            }
        }
    }

    if (n_fuse > 1) {
        bid_dst = ggml_metal_get_buffer_id(ctx->node(idx + n_fuse - 1));

        for (int i = 1; i < n_fuse; ++i) {
            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                ggml_metal_op_concurrency_reset(ctx);

                break;
            }
        }
    }

    auto pipeline = fused_norm_scale ?
        ggml_metal_library_get_pipeline_norm_scale(lib, op) :
        ggml_metal_library_get_pipeline_norm(lib, op, n_fuse, add_type);

    int nth = 32; // SIMD width

    while (nth < args.ne00_t && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (args.ne00_t + 31)/32*32);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0,    1);
    ggml_metal_encoder_set_buffer  (enc, bid_fuse[0], 2);
    ggml_metal_encoder_set_buffer  (enc, bid_fuse[1], 3);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,     4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return n_fuse;
}

int ggml_metal_op_rope(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // make sure we have one or more position id(ne10) per token(ne02)
    GGML_ASSERT(ne10 % ne02 == 0);
    GGML_ASSERT(ne10 >= ne02);

    const int nth = std::min(1024, ne00);

    const int n_past     = ((const int32_t *) op->op_params)[0];
    const int n_dims     = ((const int32_t *) op->op_params)[1];
  //const int mode       = ((const int32_t *) op->op_params)[2];
    // skip 3, n_ctx, used in GLM RoPE, unimplemented in metal
    const int n_ctx_orig = ((const int32_t *) op->op_params)[4];

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base,   (const int32_t *) op->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) op->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) op->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) op->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) op->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) op->op_params + 10, sizeof(float));

    // mrope
    const int sect_0 = ((const int32_t *) op->op_params)[11];
    const int sect_1 = ((const int32_t *) op->op_params)[12];
    const int sect_2 = ((const int32_t *) op->op_params)[13];
    const int sect_3 = ((const int32_t *) op->op_params)[14];

    const int n_offs = ((const int32_t *) op->op_params)[15];

    // when dst aliases src0, the channels outside the rotated window already hold the correct data
    const bool inplace = op->data == op->src[0]->data;

    ggml_metal_kargs_rope args = {
        /*.ne00        =*/ ne00,
        /*.ne01        =*/ ne01,
        /*.ne02        =*/ ne02,
        /*.ne03        =*/ ne03,
        /*.nb00        =*/ nb00,
        /*.nb01        =*/ nb01,
        /*.nb02        =*/ nb02,
        /*.nb03        =*/ nb03,
        /*.ne0         =*/ ne0,
        /*.ne1         =*/ ne1,
        /*.ne2         =*/ ne2,
        /*.ne3         =*/ ne3,
        /*.nb0         =*/ nb0,
        /*.nb1         =*/ nb1,
        /*.nb2         =*/ nb2,
        /*.nb3         =*/ nb3,
        /*.n_past      =*/ n_past,
        /*.n_dims      =*/ n_dims,
        /*.n_offs      =*/ n_offs,
        /*.n_ctx_orig  =*/ n_ctx_orig,
        /*.freq_base   =*/ freq_base,
        /*.freq_scale  =*/ freq_scale,
        /*.ext_factor  =*/ ext_factor,
        /*.attn_factor =*/ attn_factor,
        /*.beta_fast   =*/ beta_fast,
        /*.beta_slow   =*/ beta_slow,
        /* sect_0      =*/ sect_0,
        /* sect_1      =*/ sect_1,
        /* sect_2      =*/ sect_2,
        /* sect_3      =*/ sect_3,
        /* src2        =*/ op->src[2] != nullptr,
        /* inplace     =*/ inplace,
    };

    auto pipeline = ggml_metal_library_get_pipeline_rope(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    if (op->src[2]) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    } else {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 3);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         4);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_im2col(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t s1 = ((const int32_t *)(op->op_params))[1];
    const int32_t p0 = ((const int32_t *)(op->op_params))[2];
    const int32_t p1 = ((const int32_t *)(op->op_params))[3];
    const int32_t d0 = ((const int32_t *)(op->op_params))[4];
    const int32_t d1 = ((const int32_t *)(op->op_params))[5];

    const bool is_2D = ((const int32_t *)(op->op_params))[6] == 1;

    const int32_t N  = op->src[1]->ne[is_2D ? 3 : 2];
    const int32_t IC = op->src[1]->ne[is_2D ? 2 : 1];
    const int32_t IH = is_2D ? op->src[1]->ne[1] : 1;
    const int32_t IW =         op->src[1]->ne[0];

    const int32_t KH = is_2D ? op->src[0]->ne[1] : 1;
    const int32_t KW =         op->src[0]->ne[0];

    const int32_t OH = is_2D ? op->ne[2] : 1;
    const int32_t OW =         op->ne[1];

    const int32_t CHW = IC * KH * KW;

    const uint64_t ofs0 = op->src[1]->nb[is_2D ? 3 : 2] / 4;
    const uint64_t ofs1 = op->src[1]->nb[is_2D ? 2 : 1] / 4;

    ggml_metal_kargs_im2col args = {
        /*.ofs0 =*/ ofs0,
        /*.ofs1 =*/ ofs1,
        /*.IW   =*/ IW,
        /*.IH   =*/ IH,
        /*.CHW  =*/ CHW,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
        /*.N    =*/ N,
        /*.KH   =*/ KH,
        /*.KW   =*/ KW,
        /*.KHW  =*/ KH * KW,
        /*.OW   =*/ OW,
        /*.OH   =*/ OH,
    };

    auto pipeline = ggml_metal_library_get_pipeline_im2col(lib, op);

    // positions x kernel elements per threadgroup, see kernel_im2col
    const int64_t np = 32*(32/std::min(32, CHW));

    const int nth = std::min(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline))/32*32;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ((int64_t) OW*OH + np - 1)/np, (CHW + 31)/32, N, nth, 1, 1);

    return 1;
}

// number of reduction splits of the conv_2d matmul kernels
// A small output with a long reduction leaves the GPU idle, so the reduction is split until there are about 1M partial sums.
static int ggml_metal_op_conv_2d_nsplit(const ggml_tensor * op, int32_t * nk) {
    const int64_t K      = op->src[0]->ne[0]*op->src[0]->ne[1]*op->src[0]->ne[2];
    const int64_t nsteps = (K + 31)/32;
    const int64_t ne     = ggml_nelements(op);

    // at least 3 reduction steps of 32 per split, at most 32 splits
    const int64_t nsplit = std::max<int64_t>(1, std::min<int64_t>({ (1024*1024 + ne - 1)/ne, nsteps/3, 32 }));
    const int64_t steps  = (nsteps + nsplit - 1)/nsplit;

    if (nk) {
        *nk = (int32_t) (steps*32);
    }

    return (int) ((nsteps + steps - 1)/steps);
}

size_t ggml_metal_op_conv_2d_extra_tmp(const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_2D);

    const int nsplit = ggml_metal_op_conv_2d_nsplit(op, nullptr);

    // partial sums of the reduction splits
    return nsplit > 1 ? nsplit*ggml_nelements(op)*sizeof(float) : 0;
}

int ggml_metal_op_conv_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);

    const int32_t s0 = ((const int32_t *) op->op_params)[0];
    const int32_t s1 = ((const int32_t *) op->op_params)[1];
    const int32_t p0 = ((const int32_t *) op->op_params)[2];
    const int32_t p1 = ((const int32_t *) op->op_params)[3];
    const int32_t d0 = ((const int32_t *) op->op_params)[4];
    const int32_t d1 = ((const int32_t *) op->op_params)[5];

    ggml_metal_kargs_conv_2d args = {
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.IW   =*/ ne10,
        /*.IH   =*/ ne11,
        /*.KW   =*/ ne00,
        /*.KH   =*/ ne01,
        /*.IC   =*/ ne02,
        /*.OC   =*/ ne03,
        /*.OW   =*/ ne0,
        /*.OH   =*/ ne1,
        /*.N    =*/ ne3,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
        /*.nk   =*/ 0,
    };

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    // the matmul kernels walk the patches with 32-bit byte offsets inside an image
    // larger images, possibly a strided view, take the generic kernel
    const uint64_t max_off = (ne12 - 1)*nb12 + (ne11 - 1)*nb11 + (ne10 - 1)*nb10 + sizeof(float);
    const bool     fits_32 = max_off <= UINT32_MAX;

    if (props_dev->has_simdgroup_mm && fits_32) {
        auto pipeline = ggml_metal_library_get_pipeline_conv_2d_mm(lib, op);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;

        const int64_t NP = ne3*ne1*ne0;
        const int64_t OC = ne03;

        const int nsplit = ggml_metal_op_conv_2d_nsplit(op, &args.nk);

        ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);
        ggml_metal_buffer_id bid_tmp = bid_dst;
        bid_tmp.offs += ggml_nbytes(op);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, nsplit > 1 ? bid_tmp : bid_dst,       3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

        if (props_dev->has_tensor) {
            // per image: nr0 positions times nr1 channels per threadgroup
            const int64_t OHW = ne1*ne0;
            ggml_metal_encoder_dispatch_threadgroups(enc, (OC + nr1 - 1)/nr1, (OHW + nr0 - 1)/nr0, ne3*nsplit, 32, nsg, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, (NP + nr1 - 1)/nr1, (OC + nr0 - 1)/nr0, nsplit, 32, nsg, 1);
        }

        if (nsplit > 1) {
            GGML_ASSERT(ggml_is_contiguous(op));

            // sync the 2 kernels
            ggml_metal_op_concurrency_reset(ctx);

            ggml_metal_kargs_conv_2d_reduce args0 = {
                /*.ne     =*/ (int32_t) ggml_nelements(op),
                /*.nsplit =*/ nsplit,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_conv_2d_mm_reduce(lib, op);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

            ggml_metal_encoder_dispatch_threadgroups(enc, (args0.ne + 255)/256, 1, 1, 256, 1, 1);
        }

        return 1;
    }

    auto pipeline = ggml_metal_library_get_pipeline_conv_2d(lib, op);

    int nth = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    nth = std::min(nth, 256);
    nth = std::max(nth, 1);

    const uint64_t n_out = ggml_nelements(op);

    uint64_t tg = (n_out + nth - 1)/nth;
    tg = std::max<uint64_t>(tg, 1);
    tg = std::min<uint64_t>(tg, (uint64_t) std::numeric_limits<int>::max());

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, tg, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_conv_2d_dw(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16 || op->src[0]->type == GGML_TYPE_F32);

    const int32_t s0 = ((const int32_t *) op->op_params)[0];
    const int32_t s1 = ((const int32_t *) op->op_params)[1];
    const int32_t p0 = ((const int32_t *) op->op_params)[2];
    const int32_t p1 = ((const int32_t *) op->op_params)[3];
    const int32_t d0 = ((const int32_t *) op->op_params)[4];
    const int32_t d1 = ((const int32_t *) op->op_params)[5];

    ggml_metal_kargs_conv_2d_dw args = {
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb03,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.IW   =*/ ne10,
        /*.IH   =*/ ne11,
        /*.KW   =*/ ne00,
        /*.KH   =*/ ne01,
        /*.C    =*/ ne12,
        /*.OW   =*/ ne0,
        /*.OH   =*/ ne1,
        /*.N    =*/ ne13,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
    };

    const bool use_tiled = (nb12 < nb10);

    auto pipeline = ggml_metal_library_get_pipeline_conv_2d_dw(lib, op, use_tiled);

    int nth = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    nth = std::min(nth, 256);
    nth = std::max(nth, 1);

    const int32_t OW = ne0;
    const int32_t OH = ne1;
    const int32_t C  = ne12;
    const int32_t N  = ne13;

    const int tg_x = use_tiled ? (C + nth - 1) / nth : (OW + nth - 1) / nth;
    const int tg_y = OH;
    const int tg_z = use_tiled ? OW * N : C * N;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, tg_x, tg_y, tg_z, nth, 1, 1);

    return 1;
}

int ggml_metal_op_conv_3d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    // 1. Extract standard dimensions and byte strides
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // 2. Extract hyperparams from op_params
    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t s1 = ((const int32_t *)(op->op_params))[1];
    const int32_t s2 = ((const int32_t *)(op->op_params))[2];
    const int32_t p0 = ((const int32_t *)(op->op_params))[3];
    const int32_t p1 = ((const int32_t *)(op->op_params))[4];
    const int32_t p2 = ((const int32_t *)(op->op_params))[5];
    const int32_t d0 = ((const int32_t *)(op->op_params))[6];
    const int32_t d1 = ((const int32_t *)(op->op_params))[7];
    const int32_t d2 = ((const int32_t *)(op->op_params))[8];
    const int32_t IC = ((const int32_t *)(op->op_params))[9];
    const int32_t N  = ((const int32_t *)(op->op_params))[10];
    const int32_t OC = ((const int32_t *)(op->op_params))[11];

    // 3. Build the parameter struct using the macro-generated variables
    ggml_metal_kargs_conv_3d args = {
        /*.IW =*/ (int32_t)op->src[1]->ne[0],
        /*.IH =*/ (int32_t)op->src[1]->ne[1],
        /*.ID =*/ (int32_t)op->src[1]->ne[2],
        /*.OW =*/ (int32_t)op->ne[0],
        /*.OH =*/ (int32_t)op->ne[1],
        /*.OD =*/ (int32_t)op->ne[2],
        /*.KW =*/ (int32_t)op->src[0]->ne[0],
        /*.KH =*/ (int32_t)op->src[0]->ne[1],
        /*.KD =*/ (int32_t)op->src[0]->ne[2],
        s0, s1, s2,
        p0, p1, p2,
        d0, d1, d2,
        IC, N, OC,
        nb00, nb01, nb02, nb03, // Weight strides
        nb10, nb11, nb12, nb13, // Input strides
        nb0,  nb1,  nb2,  nb3   // Output strides
    };

    // 4. Fetch the JIT pipeline
    auto pipeline = ggml_metal_library_get_pipeline_conv_3d(lib, op);

    // 5. Grid mapping
    int nth0 = 32; // Standard SIMD width for Apple Silicon
    int nth1 = 1;
    int nth2 = 1;

    int64_t spatial_volume = args.OW * args.OH * args.OD;

    int ntg0 = (spatial_volume + nth0 - 1) / nth0;
    int ntg1 = args.OC;
    int ntg2 = args.N;

    // 6. Bind and Dispatch via the ggml C wrapper
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg0, ntg1, ntg2, nth0, nth1, nth2);

    return 1;
}

int ggml_metal_op_conv_transpose_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];

    const int32_t IC = op->src[1]->ne[1];
    const int32_t IL = op->src[1]->ne[0];

    const int32_t K  = op->src[0]->ne[0];

    const int32_t OL = op->ne[0];
    const int32_t OC = op->ne[1];

    ggml_metal_kargs_conv_transpose_1d args = {
        /*.IC  =*/ IC,
        /*.IL  =*/ IL,
        /*.K   =*/ K,
        /*.s0  =*/ s0,
        /*.OL  =*/ OL,
        /*.OC  =*/ OC,
        /*.nb0 =*/ nb0,
        /*.nb1 =*/ nb1,
    };

    auto pipeline = ggml_metal_library_get_pipeline_conv_transpose_1d(lib, op);

    const int nth = std::min(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, (OL + nth - 1)/nth, OC, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_col2im_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t OC = ((const int32_t *)(op->op_params))[1];
    const int32_t p0 = ((const int32_t *)(op->op_params))[2];

    const int32_t K_OC  = (int32_t) op->src[0]->ne[0];
    const int32_t T_in  = (int32_t) op->src[0]->ne[1];
    const int32_t K     = K_OC / OC;
    const int32_t T_out = (int32_t) op->ne[0];

    ggml_metal_kargs_col2im_1d args = {
        /*.T_in  =*/ T_in,
        /*.T_out =*/ T_out,
        /*.OC    =*/ OC,
        /*.K     =*/ K,
        /*.K_OC  =*/ K_OC,
        /*.s0    =*/ s0,
        /*.p0    =*/ p0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_col2im_1d(lib, op);

    const int total = T_out * OC;
    const int nth   = 256;
    const int ntg   = (total + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

// Dispatch the fused snake kernel from the matched mul -> sin -> sqr -> mul -> add chain.
// idx points at the leading mul. The caller has validated the chain.
int ggml_metal_op_snake_fused(ggml_metal_op_t ctx, int idx) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * mul0 = ctx->node(idx + 0);
    const ggml_tensor * sqr  = ctx->node(idx + 2);
    const ggml_tensor * mul1 = ctx->node(idx + 3);
    ggml_tensor *       add  = ctx->node(idx + 4);

    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    const bool channels_first = !(a->ne[0] == 1 && a->ne[1] == x->ne[1]);

    const int T     = (int) x->ne[channels_first ? 1 : 0];
    const int C     = (int) x->ne[channels_first ? 0 : 1];
    const int total = T * C;

    // the encode loop pre-checked the leading mul only, check the rest of the chain
    for (int i = 1; i < 5; ++i) {
        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
            ggml_metal_op_concurrency_reset(ctx);

            break;
        }
    }

    auto pipeline = ggml_metal_library_get_pipeline_snake(lib, x->type, channels_first, mul1->op == GGML_OP_DIV);

    ggml_metal_kargs_snake args = {
        /*.T =*/ T,
        /*.C =*/ C,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),     1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(a),     2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(inv_b), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(add),   4);

    const int nth = 256;
    const int ntg = (total + nth - 1) / nth;
    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 5;
}

int ggml_metal_op_conv_transpose_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];

    const int32_t IC = op->src[1]->ne[2];
    const int32_t IH = op->src[1]->ne[1];
    const int32_t IW = op->src[1]->ne[0];

    const int32_t KH = op->src[0]->ne[1];
    const int32_t KW = op->src[0]->ne[0];

    const int32_t OW = op->ne[0];
    const int32_t OH = op->ne[1];
    const int32_t OC = op->ne[2];
    const int32_t N  = op->src[1]->ne[3];

    ggml_metal_kargs_conv_transpose_2d args = {
        /*.IC  =*/ IC,
        /*.IH  =*/ IH,
        /*.IW  =*/ IW,
        /*.KH  =*/ KH,
        /*.KW  =*/ KW,
        /*.OC  =*/ OC,
        /*.s0  =*/ s0,
        /*.nb0 =*/ nb0,
        /*.nb1 =*/ nb1,
        /*.nb2 =*/ nb2,
        /*.nb3 =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_conv_transpose_2d(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    // Metal requires buffer size to be multiple of 16 bytes
    const size_t smem = GGML_PAD(KW * KH * sizeof(float), 16);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, OW, OH, OC * N, KW, KH, 1);

    return 1;
}

int ggml_metal_op_upscale(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float sf0 = (float)ne0/op->src[0]->ne[0];
    float sf1 = (float)ne1/op->src[0]->ne[1];
    float sf2 = (float)ne2/op->src[0]->ne[2];
    float sf3 = (float)ne3/op->src[0]->ne[3];

    const int32_t mode_flags = ggml_get_op_params_i32(op, 0);

    float poffs = 0.5f;

    if (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        poffs = 0.0f;
        sf0 = ne0 > 1 && ne00 > 1 ? (float)(ne0 - 1) / (ne00 - 1) : sf0;
        sf1 = ne1 > 1 && ne01 > 1 ? (float)(ne1 - 1) / (ne01 - 1) : sf1;
    }

    ggml_metal_kargs_upscale args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.sf0   =*/ sf0,
        /*.sf1   =*/ sf1,
        /*.sf2   =*/ sf2,
        /*.sf3   =*/ sf3,
        /*.poffs =*/ poffs,
    };

    auto pipeline = ggml_metal_library_get_pipeline_upscale(lib, op);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_roll(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ggml_get_op_params_i32(op, 0);
    const int32_t s1 = ggml_get_op_params_i32(op, 1);
    const int32_t s2 = ggml_get_op_params_i32(op, 2);
    const int32_t s3 = ggml_get_op_params_i32(op, 3);

    ggml_metal_kargs_roll args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.s2   =*/ s2,
        /*.s3   =*/ s3
    };

    auto pipeline = ggml_metal_library_get_pipeline_roll(lib, op);

    const int nth = std::min(1024, ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_pad(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_pad args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.lp0  =*/ ggml_get_op_params_i32(op, 0),
        /*.lp1  =*/ ggml_get_op_params_i32(op, 2),
        /*.lp2  =*/ ggml_get_op_params_i32(op, 4),
        /*.lp3  =*/ ggml_get_op_params_i32(op, 6),
    };

    auto pipeline = ggml_metal_library_get_pipeline_pad(lib, op);

    const int nth_max = MIN(64, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    const int nth = MIN(args.ne0, nth_max);
    const int nk0 = (args.ne0 + 1024 - 1)/1024; // note: 1024 is hardcoded in the kernel!

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nk0*ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_pad_reflect_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_pad_reflect_1d args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.p0 =*/ ((const int32_t *)(op->op_params))[0],
        /*.p1 =*/ ((const int32_t *)(op->op_params))[1]
    };

    auto pipeline = ggml_metal_library_get_pipeline_pad_reflect_1d(lib, op);

    const int nth = std::min(1024, ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_arange(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float start;
    float step;

    memcpy(&start, ((const int32_t *) op->op_params) + 0, sizeof(float));
    memcpy(&step,  ((const int32_t *) op->op_params) + 2, sizeof(float));

    ggml_metal_kargs_arange args = {
        /*.ne0   =*/ ne0,
        /*.start =*/ start,
        /*.step  =*/ step
    };

    const int nth = std::min(1024, ne0);

    auto pipeline = ggml_metal_library_get_pipeline_arange(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 1);

    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_timestep_embedding(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int dim        = op->op_params[0];
    const int max_period = op->op_params[1];

    ggml_metal_kargs_timestep_embedding args = {
        /*.nb1 =*/ nb1,
        /*.dim =*/ dim,
        /*.max_period =*/ max_period,
    };

    auto pipeline = ggml_metal_library_get_pipeline_timestep_embedding(lib, op);

    const int nth = std::max(1, std::min(1024, dim/2));

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne00, 1, 1, nth, 1, 1);

    return 1;
}

size_t ggml_metal_op_argmax_extra(const ggml_tensor * op) {
    assert(op->op == GGML_OP_ARGMAX);

    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne01 = op->src[0]->ne[1];

    int npart = 1;
    if (ne00 > N_ARGMAX_CHUNK) {
        npart = (int) std::min<int64_t>(N_ARGMAX_NPART_MAX, (ne00 + N_ARGMAX_CHUNK - 1)/N_ARGMAX_CHUNK);
    }

    if (npart == 1) {
        return 0;
    }

    // partial max + partial argmax for every row
    return (sizeof(float) + sizeof(int32_t)) * npart * ne01;
}

int ggml_metal_op_argmax(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int64_t nrows = ggml_nrows(op->src[0]);

    int npart = 1;
    if (ne00 > N_ARGMAX_CHUNK) {
        npart = (int) std::min<int64_t>(N_ARGMAX_NPART_MAX, (ne00 + N_ARGMAX_CHUNK - 1)/N_ARGMAX_CHUNK);
    }

    ggml_metal_kargs_argmax args = {
        /*.ne00  = */ ne00,
        /*.nb01  = */ nb01,
        /*.npart = */ npart,
        /*.ne01  = */ ne01,
    };

    const size_t smem = 32*(sizeof(float) + sizeof(int32_t));

    if (npart > 1) {
        auto pipeline_part = ggml_metal_library_get_pipeline_argmax_part(lib);
        auto pipeline_final = ggml_metal_library_get_pipeline_argmax_final(lib);

        ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);
        ggml_metal_buffer_id bid_tmp = bid_dst;
        bid_tmp.offs += ggml_nbytes(op);

        ggml_metal_encoder_set_pipeline(enc, pipeline_part);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp, 2);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, npart, nrows, 1, 256, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);

        int nth = 32; // SIMD width
        while (nth < npart && nth < 256) {
            nth *= 2;
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline_final);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, nth, 1, 1);

        return 1;
    }

    auto pipeline = ggml_metal_library_get_pipeline_argmax(lib, op);

    int nth = 32; // SIMD width
    while (nth < ne00 && nth*ne01*ne02*ne03 < 256) {
        nth *= 2;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_argsort(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_argsort(lib, op);

    // bitonic sort requires the number of elements to be power of 2
    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    const int npr = (ne00 + nth - 1)/nth;

    // Metal kernels require the buffer size to be multiple of 16 bytes
    // https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/1443142-setthreadgroupmemorylength
    const size_t smem = GGML_PAD(nth*sizeof(int32_t), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += ggml_nbytes(op);

    if ((int) ceil(std::log(npr) / std::log(2)) % 2 == 1) {
        std::swap(bid_dst, bid_tmp);
    }

    ggml_metal_kargs_argsort args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.top_k =*/ nth,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, npr*ne01, ne02, ne03, nth, 1, 1);

    auto pipeline_merge = ggml_metal_library_get_pipeline_argsort_merge(lib, op);

    int len = nth;

    while (len < ne00) {
        ggml_metal_op_concurrency_reset(ctx);

        ggml_metal_kargs_argsort_merge args_merge = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.ne03  =*/ ne03,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne0   =*/ ne0,
            /*.ne1   =*/ ne1,
            /*.ne2   =*/ ne2,
            /*.ne3   =*/ ne3,
            /*.top_k =*/ ne00,
            /*.len   =*/ len,
        };

        // merges per row
        const int nm = (ne00 + 2*len - 1) / (2*len);

        const int nth = std::min(512, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_merge));

        ggml_metal_encoder_set_pipeline(enc, pipeline_merge);
        ggml_metal_encoder_set_bytes   (enc, &args_merge, sizeof(args_merge), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  3);

        ggml_metal_encoder_dispatch_threadgroups(enc, nm*ne01, ne02, ne03, nth, 1, 1);

        std::swap(bid_dst, bid_tmp);

        len <<= 1;
    }

    return 1;
}

static bool   ggml_metal_op_top_k_use_blocks (const ggml_tensor * op);
static size_t ggml_metal_op_top_k_blocks_offs(const ggml_tensor * op);

static void ggml_metal_op_top_k_blocks(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);

    // engagement proof for the A/B: logged once per process
    static std::atomic<bool> logged { false };
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: GGML_METAL_TOP_K_BLOCKS engaged, %d of %d\n", __func__, (int) op->ne[0], ne00);
    }

    const int32_t k     = op->ne[0];
    const int32_t nb    = (ne00 + 63)/64;
    const int64_t nrows = ggml_nrows(op->src[0]);

    const ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(op->src[0]);
    const ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_max = bid_dst;
    bid_max.offs += ggml_metal_op_top_k_blocks_offs(op);
    ggml_metal_buffer_id bid_ids = bid_max;
    bid_ids.offs += sizeof(float)*nb*nrows;

    ggml_metal_kargs_top_k args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.top_k =*/ k,
    };

    auto pipeline = ggml_metal_library_get_pipeline_top_k_blocks(lib, false);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_max, 2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nb*ne01, ne02, ne03, 32, 1, 1);

    ggml_metal_op_concurrency_reset(ctx);

    ggml_metal_kargs_top_k args_max = args;
    args_max.ne00 = nb;
    args_max.nb01 = sizeof(float)*nb;
    args_max.nb02 = args_max.nb01*ne01;
    args_max.nb03 = args_max.nb02*ne02;

    pipeline = ggml_metal_library_get_pipeline_top_k_radix(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args_max, sizeof(args_max), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_max, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_ids, 2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_PAD(256*sizeof(uint32_t), 16), 0);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 16, 1);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 16, 2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03,
            std::min(1024, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)), 1, 1);

    ggml_metal_op_concurrency_reset(ctx);

    pipeline = ggml_metal_library_get_pipeline_top_k_blocks(lib, true);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_ids, 2);
    ggml_metal_encoder_set_buffer  (enc, bid_dst, 3);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_PAD(k*64*sizeof(uint32_t), 16), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03,
            std::min(k*64, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)), 1, 1);
}

// bitonic-sort + merge fallback: efficient when k is small and there are few rows,
// where the single-workgroup-per-row radix-select cannot reach enough parallelism
static void ggml_metal_op_top_k_bitonic(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_top_k(lib, op);

    // bitonic sort requires the number of elements to be power of 2
    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    // blocks per row
    const int npr = (ne00 + nth - 1)/nth;

    const size_t smem = GGML_PAD(nth*sizeof(int32_t), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += sizeof(int32_t)*ggml_nelements(op->src[0]);

    if ((int) ceil(std::log(npr) / std::log(2)) % 2 == 1) {
        std::swap(bid_dst, bid_tmp);
    }

    const int top_k = ne0;

    ggml_metal_kargs_argsort args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.top_k =*/ std::min(nth, top_k), // for each block, keep just the top_k indices
    };

    if (npr > 1) {
        args.ne0 = (npr - 1)*args.top_k + std::min(ne00 - (npr - 1)*nth, args.top_k);
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, npr*ne01, ne02, ne03, nth, 1, 1);

    auto pipeline_merge = ggml_metal_library_get_pipeline_top_k_merge(lib, op);

    int len = args.top_k;

    while (len < args.ne0) {
        ggml_metal_op_concurrency_reset(ctx);

        // merges per row
        const int nm = (args.ne0 + 2*len - 1) / (2*len);

        const int nth = std::min(512, std::min(len, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_merge)));

        ggml_metal_kargs_argsort_merge args_merge = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.ne03  =*/ ne03,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne0   =*/ args.ne0,
            /*.ne1   =*/ ne1,
            /*.ne2   =*/ ne2,
            /*.ne3   =*/ ne3,
            /*.top_k =*/ nm == 1 ? top_k : args.ne0, // the final merge outputs top_k elements
            /*.len   =*/ len,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline_merge);
        ggml_metal_encoder_set_bytes   (enc, &args_merge, sizeof(args_merge), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  3);

        ggml_metal_encoder_dispatch_threadgroups(enc, nm*ne01, ne02, ne03, nth, 1, 1);

        std::swap(bid_dst, bid_tmp);

        len <<= 1;
    }
}

// radix-select: one workgroup per row. Maps each float to an order-preserving unsigned
// key, finds the k-th largest via 4 radix-8 histogram passes, then compacts the top-k
// indices. Fast for large k and/or many rows.
static void ggml_metal_op_top_k_radix(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);

    auto pipeline = ggml_metal_library_get_pipeline_top_k_radix(lib, op);

    // one workgroup per row; radix-select the k-th largest value
    const int nth = std::min(1024, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    ggml_metal_kargs_top_k args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.top_k =*/ (int32_t) op->ne[0],
    };

    // shared memory: 256-entry histogram + bucket/above scalars
    const size_t smem_histo  = GGML_PAD(256*sizeof(uint32_t), 16);
    const size_t smem_bucket = GGML_PAD(    sizeof(uint32_t), 16);
    const size_t smem_above  = GGML_PAD(    sizeof(uint32_t), 16);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_histo,  0);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_bucket, 1);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_above,  2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
}

int ggml_metal_op_topk_moe(ggml_metal_op_t ctx, int idx) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    int n_fuse = 1;
    const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n_fuse);
    if (!fusion || ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_TOPK_MOE) {
        return 1;
    }

    ggml_tensor * first  = ctx->node(idx);
    ggml_tensor * logits = first->src[0];

    // the unary chains score with sigmoid or sqrt(softplus) and rank biased scores
    const bool with_unary = first->op == GGML_OP_UNARY;
    const int  gating     = !with_unary ? 0 : ggml_get_unary_op(first) == GGML_UNARY_OP_SOFTPLUS ? 1 : 2;

    ggml_tensor * get_rows  = nullptr;
    ggml_tensor * sum_rows  = nullptr;
    ggml_tensor * prob_bias = nullptr;
    int sum_rows_pos = -1;
    for (int j = 0; j < n_fuse; ++j) {
        ggml_tensor * node = ctx->node(idx + j);
        if (node->op == GGML_OP_GET_ROWS) { get_rows = node; }
        if (node->op == GGML_OP_ADD)      { prob_bias = node->src[1]; }
        if (node->op == GGML_OP_SUM_ROWS) { sum_rows = node; sum_rows_pos = j; }
    }

    ggml_tensor * ids     = get_rows->src[1];
    ggml_tensor * weights = ctx->node(idx + n_fuse - 1);

    const bool with_norm  = sum_rows != nullptr;
    const bool with_scale = weights->op == GGML_OP_SCALE;

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    float clamp = -INFINITY;
    float bias  = 0.0f;
    if (with_norm) {
        ggml_tensor * denom_node = ctx->node(idx + sum_rows_pos + 1);
        if (denom_node->op == GGML_OP_SCALE) {
            bias = ggml_get_op_params_f32(denom_node, 1);
        } else {
            clamp = ggml_get_op_params_f32(denom_node, 0);
        }
    }

    float scale = 1.0f;
    if (with_scale) {
        scale = ggml_get_op_params_f32(weights, 0);
    }

    ggml_metal_kargs_topk_moe args = {
        /*.ne01      =*/ (int32_t) n_tokens,
        /*.nb01      =*/ logits->nb[1],
        /*.nb1_ids   =*/ ids->nb[1],
        /*.clamp =*/ clamp,
        /*.bias  =*/ bias,
        /*.scale =*/ scale,
    };

    auto pipeline = ggml_metal_library_get_pipeline_topk_moe(lib, (int32_t) n_expert, (int32_t) n_expert_used,
            with_norm, gating, prob_bias != nullptr);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(logits),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(weights), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ids),     3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(prob_bias ? prob_bias : logits), 4);

    ggml_metal_encoder_dispatch_threadgroups(enc, (uint32_t) n_tokens, 1, 1, 32, 1, 1);

    ctx->count_fusions(fusion);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: %s + ARGSORT + GET_ROWS\n", __func__,
                gating == 1 ? "SOFTPLUS + SQRT" : gating == 2 ? "SIGMOID" : "SOFT_MAX");
    }

    return n_fuse;
}

int ggml_metal_op_moe_reduce(ggml_metal_op_t ctx, int idx) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    int n_fuse = 1;
    const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n_fuse);
    if (!fusion || ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_MOE_REDUCE) {
        return 1;
    }

    ggml_tensor * mul     = ctx->node(idx);
    ggml_tensor * experts = mul->src[0];
    ggml_tensor * weights = mul->src[1];
    ggml_tensor * dst     = ctx->node(idx + n_fuse - 1);

    ggml_metal_kargs_moe_reduce args = {
        /*.ne00 =*/ (int32_t) experts->ne[0],
        /*.ne02 =*/ (int32_t) experts->ne[2],
    };

    auto pipeline = ggml_metal_library_get_pipeline_moe_reduce(lib, (int32_t) experts->ne[1]);

    const int nth = std::min(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    const int n_col_tiles = (args.ne00 + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(experts), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(weights), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst),     3);

    ggml_metal_encoder_dispatch_threadgroups(enc, (uint32_t) args.ne02, (uint32_t) n_col_tiles, 1, nth, 1, 1);

    ctx->count_fusions(fusion);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: MOE_REDUCE\n", __func__);
    }

    return n_fuse;
}

static int ggml_metal_op_top_k_bitonic_ncols_thold(void) {
    return 128;
}

bool ggml_metal_op_top_k_use_radix(const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_TOP_K);

    const int ncols = op->src[0]->ne[0];

    return ncols > ggml_metal_op_top_k_bitonic_ncols_thold();
}

// GGML_METAL_TOP_K_BLOCKS=1: a few of a long row by blocks of 64 columns, see kernel_top_k_block_max_f32
static bool ggml_metal_op_top_k_use_blocks(const ggml_tensor * op) {
    static const bool on = [] { const char * e = getenv("GGML_METAL_TOP_K_BLOCKS"); return e != nullptr && atoi(e) != 0; }();

    return on && op->ne[0] <= 16 && op->src[0]->ne[0] >= 16384;
}

static size_t ggml_metal_op_top_k_blocks_offs(const ggml_tensor * op) {
    return GGML_PAD(ggml_nbytes(op), 16);
}

size_t ggml_metal_op_top_k_extra(const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_TOP_K);

    const int64_t nrows = ggml_nrows(op->src[0]);
    const size_t tensor_bytes = ggml_nbytes(op);

    size_t total;
    if (ggml_metal_op_top_k_use_blocks(op)) {
        // the largest number of every block and the chosen blocks
        total = ggml_metal_op_top_k_blocks_offs(op) + nrows*(sizeof(float)*((op->src[0]->ne[0] + 63)/64) + sizeof(int32_t)*op->ne[0]);
    } else if (ggml_metal_op_top_k_use_radix(op)) {
        const size_t bitonic = 2*sizeof(int32_t)*ggml_metal_op_top_k_bitonic_ncols_thold()*nrows;
        total = tensor_bytes > bitonic ? tensor_bytes : bitonic;
    } else {
        total = 2*sizeof(int32_t)*ggml_nelements(op->src[0]);
    }

    return total - tensor_bytes;
}

int ggml_metal_op_top_k(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_QSA_TOPK) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_qsa_topk(ctx, idx, n);
        }
    }

    if (ggml_metal_op_top_k_use_blocks(op)) {
        ggml_metal_op_top_k_blocks(ctx, idx);
    } else if (ggml_metal_op_top_k_use_radix(op)) {
        ggml_metal_op_top_k_radix(ctx, idx);
    } else {
        ggml_metal_op_top_k_bitonic(ctx, idx);
    }

    return 1;
}

int ggml_metal_op_tri(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_tri args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_tri(lib, op);

    int nth = 32; // SIMD width

    while (nth < ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, ne00);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_opt_step_adamw(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_opt_step_adamw(lib, op);

    const int64_t np = ggml_nelements(op->src[0]);
    ggml_metal_kargs_opt_step_adamw args = {
        /*.np =*/ np,
    };

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);
    const int64_t n = (np + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_opt_step_sgd(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_opt_step_sgd(lib, op);

    const int64_t np = ggml_nelements(op->src[0]);
    ggml_metal_kargs_opt_step_sgd args = {
        /*.np =*/ np,
    };

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);
    const int64_t n = (np + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_count_equal(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS(int32_t,  ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);

    {
        ggml_metal_kargs_memset args = { /*.val =*/ 0 };

        auto pipeline = ggml_metal_library_get_pipeline_memset(lib, op);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 1);

        ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 1, 1, 1);
    }

    ggml_metal_op_concurrency_reset(ctx);

    {
        ggml_metal_kargs_count_equal args = {
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.nb13 =*/ nb13,
        };

        auto pipeline = ggml_metal_library_get_pipeline_count_equal(lib, op);

        const size_t smem = pipeline.smem;

        const int nth = 32*pipeline.nsg;

        GGML_ASSERT(nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
    }

    return 1;
}
