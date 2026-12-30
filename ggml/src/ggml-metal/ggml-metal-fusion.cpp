// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#include "ggml-metal-fusion.h"

#include "ggml-metal-common.h"
#include "ggml-metal-device.h"
#include "ggml-metal-ops.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

// derive the non-empty op sequence from the raw `ops_all` sequence
static std::vector<ggml_op> ggml_metal_fusion_filter_ops(const std::vector<ggml_op> & ops_all) {
    std::vector<ggml_op> ops;

    for (ggml_op op : ops_all) {
        if (!ggml_op_is_empty(op)) {
            ops.push_back(op);
        }
    }

    return ops;
}

struct ggml_metal_fusion {
    ggml_metal_fusion_id id;

    std::vector<ggml_op> ops;     // non-empty op sequence, derived from ops_all
    std::vector<ggml_op> ops_all; // full raw op sequence (may include empty RESHAPE/VIEW nodes)
    std::vector<int>     outs;    // additional fused output nodes, relative to ops

    // if unsafe: the generic chain/shape + ggml_can_fuse_subgraph checks are skipped and the
    // check callback below is the sole validator (used for patterns that are not elision chains,
    // e.g. the gdn + cache-cpy write-through fusion)
    bool unsafe;

    // extra backend constraints on top of ggml_can_fuse_subgraph
    // nodes[j] is the j-th node of the pattern; node_idxs[idx + j] is its raw graph index
    bool (*check)(const struct ggml_metal_fusion   * fusion,
                  const struct ggml_tensor * const * nodes,
                  const struct ggml_cgraph         * gf,
                  const int                        * node_idxs,
                        int                          idx,
                        ggml_metal_fusion_mode       mode);

    // requires ggml_metal_fusion_graph_is_qwen4exp (both modes and the alloc deps): the patterns also occur in other models
    bool qwen4exp;
    // requires GGML_METAL_FUSION_WIDE=1
    bool wide_only;

    ggml_metal_fusion(
            ggml_metal_fusion_id id,
            const std::vector<ggml_op> & ops_all,
            const std::vector<int> & outs,
            bool unsafe,
            bool (*check)(const struct ggml_metal_fusion   * fusion,
                          const struct ggml_tensor * const * nodes,
                          const struct ggml_cgraph         * gf,
                          const int                        * node_idxs,
                                int                          idx,
                                ggml_metal_fusion_mode       mode),
            bool qwen4exp = false,
            bool wide_only = false)
        : id(id),
          ops(ggml_metal_fusion_filter_ops(ops_all)),
          ops_all(ops_all),
          outs(outs),
          unsafe(unsafe),
          check(check),
          qwen4exp(qwen4exp),
          wide_only(wide_only) {
    }
};

ggml_metal_fusion_id ggml_metal_fusion_get_id(const ggml_metal_fusion * fusion) {
    return fusion->id;
}

static bool ggml_metal_fusion_wide_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_METAL_FUSION_WIDE");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return on;
}

// GGML_METAL_SITU=1: the whole activation in one kernel
static bool ggml_metal_fusion_situ_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_METAL_SITU");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

bool ggml_metal_fusion_graph_is_qwen4exp(const ggml_cgraph * gf) {
    // GGML_METAL_QWEN4EXP_FUSION_DISABLE turns off only the qwen4exp_only fusions below
    static const bool disabled = getenv("GGML_METAL_QWEN4EXP_FUSION_DISABLE") != nullptr;
    if (disabled || gf == nullptr || gf->n_nodes <= 0) {
        return false;
    }

    const bool wide = ggml_metal_fusion_wide_enabled();

    // queried per node, possibly from several encoder threads: scan each graph once per thread
    struct sig_cache {
        const ggml_cgraph * gf;
        int                 n_nodes;
        const ggml_tensor * first;
        const ggml_tensor * mid;
        const ggml_tensor * last;
        bool                res;
    };
    static thread_local sig_cache cache = { nullptr, 0, nullptr, nullptr, nullptr, false };

    const ggml_tensor * first = gf->nodes[0];
    const ggml_tensor * mid   = gf->nodes[gf->n_nodes/2];
    const ggml_tensor * last  = gf->nodes[gf->n_nodes - 1];

    if (cache.gf == gf && cache.n_nodes == gf->n_nodes && cache.first == first && cache.mid == mid && cache.last == last) {
        return cache.res;
    }

    bool has_hc  = false;
    bool has_gdn = false;
    for (int i = 0; i < gf->n_nodes && !(wide ? (has_hc || has_gdn) : (has_hc && has_gdn)); ++i) {
        switch (gf->nodes[i]->op) {
            case GGML_OP_DSV4_HC_PRE:
                // only qwen4exp uses the gated hc_pre (op param 1); other hc models with a delta net use the plain one
                has_hc = has_hc || ggml_get_op_params_i32(gf->nodes[i], 1) != 0;
                break;
            case GGML_OP_GATED_DELTA_NET:
                has_gdn = true;
                break;
            default:
                break;
        }
    }

    const bool res = wide ? (has_hc || has_gdn) : (has_hc && has_gdn);
    if (wide && res && !(has_hc && has_gdn)) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("%s: unlocked wide Metal GDN/MTP fusions (has_hc=%d, has_gdn=%d, GGML_METAL_FUSION_WIDE=1)\n",
                    __func__, (int) has_hc, (int) has_gdn);
        }
    }

    cache = { gf, gf->n_nodes, first, mid, last, res };

    return cache.res;
}

// ---- helpers -------------------------------------------------------------

// true if two tensors live in the same Metal buffer (in STRUCTURAL mode, only checks the backend buffer)
static bool ggml_metal_fusion_same_buffer(const ggml_tensor * a, const ggml_tensor * b, ggml_metal_fusion_mode mode) {
    if (!a || !b) {
        return false;
    }

    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    if (ba != bb) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    ggml_metal_buffer_t ca = (ggml_metal_buffer_t) ba->context;
    ggml_metal_buffer_t cb = (ggml_metal_buffer_t) bb->context;

    return ggml_metal_buffer_get_id(ca, a).metal == ggml_metal_buffer_get_id(cb, b).metal;
}

// true if the memory of two tensors overlaps in the same Metal buffer
static bool ggml_metal_fusion_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    const ggml_metal_buffer_id bid_a = ggml_metal_buffer_get_id((ggml_metal_buffer_t) ba->context, a);
    const ggml_metal_buffer_id bid_b = ggml_metal_buffer_get_id((ggml_metal_buffer_t) bb->context, b);

    if (bid_a.metal == nullptr || bid_a.metal != bid_b.metal) {
        return false;
    }

    return bid_a.offs <= bid_b.offs
        ? bid_b.offs - bid_a.offs < ggml_nbytes(a)
        : bid_a.offs - bid_b.offs < ggml_nbytes(b);
}

// ---- pattern checks ------------------------------------------------------

// NORM/RMS_NORM + MUL + ADD: the weight/bias of each fused step must match the norm input
// width and be contiguous rows; the fused nodes stay F32 or, for RMS_NORM, BF16 with an F32
// mul weight and an F32 or BF16 add operand
static bool ggml_metal_fusion_check_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    GGML_ASSERT(fusion->ops.size() >= 2);

    // the fused kernel stores only the last node; each elided intermediate must be consumed
    // exactly once, else a second use (e.g. mul(a, a)) reads a buffer that is never written
    const int n_ops = (int) fusion->ops.size();
    for (int j = 0; j < n_ops - 1; j++) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (fusion->id == GGML_METAL_FUSION_NORM_SCALE) {
        GGML_ASSERT(fusion->ops.size() == 2);

        const ggml_tensor * scale = nodes[1];
        if (scale->op != GGML_OP_SCALE || scale->src[0] != nodes[0] || scale->src[1] ||
            scale->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    for (int j = 1; j < n_ops; j++) {
        // MUL/ADD are commutative, the previous node can be either operand
        const ggml_tensor * src = nodes[j]->src[0] == nodes[j - 1] ? nodes[j]->src[1] : nodes[j]->src[0];

        // the weight/bias must have the same row width as the norm input
        if (src->ne[0] != nodes[0]->ne[0]) {
            return false;
        }

        if (!ggml_is_contiguous_rows(src)) {
            return false;
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = nodes[0]->type;
        if (type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) {
            return false;
        }

        if (nodes[j]->op == GGML_OP_MUL) {
            if (src->type != GGML_TYPE_F32) {
                return false;
            }
        } else if (src->type != GGML_TYPE_F32 && src->type != type) {
            return false;
        }

        if (nodes[j]->type != type) {
            return false;
        }
    }

    return true;
}

// SSM_CONV + UNARY (silu)
static bool ggml_metal_fusion_check_ssm_conv_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * conv = nodes[0];
    const ggml_tensor * un   = nodes[1];

    if (conv->op != GGML_OP_SSM_CONV || un->op != GGML_OP_UNARY || un->src[0] != conv || un->src[1]) {
        return false;
    }

    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU) {
        return false;
    }

    if (conv->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(un)) {
        return false;
    }

    return true;
}

static bool ggml_metal_fusion_check_mul_mv_scale_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * mm = nodes[0];
    const ggml_tensor * sc = nodes[1];
    const ggml_tensor * un = nodes[2];

    if (mm->op != GGML_OP_MUL_MAT || sc->op != GGML_OP_SCALE || un->op != GGML_OP_UNARY) {
        return false;
    }

    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];

    if (w->type != GGML_TYPE_Q8_0 || x->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
        x->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || w->ne[2] != 1 || w->ne[3] != 1 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }

    if ((mm->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_node_has_n_uses(gf, node_idxs[idx], 1)) {
        return false;
    }

    if (sc->src[0] != mm || sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) || !ggml_are_same_shape(sc, mm)) {
        return false;
    }

    const ggml_tensor * v = un->src[0];
    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU || un->type != GGML_TYPE_F32 || !ggml_is_contiguous(un) ||
        v == nullptr || v->op != GGML_OP_VIEW || v->view_src != sc || v->view_offs != 0 ||
        v->type != GGML_TYPE_F32 || !ggml_is_contiguous(v) ||
        v->ne[0] > sc->ne[0] || v->ne[1] != 1 || v->ne[2] != 1 || v->ne[3] != 1) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!sc->data || !un->data || !x->data || !w->data) {
            return false;
        }
        if (ggml_metal_fusion_overlap(sc, x) || ggml_metal_fusion_overlap(un, x) || ggml_metal_fusion_overlap(un, sc)) {
            return false;
        }
    }

    return true;
}

static bool ggml_metal_fusion_check_hc_post_norm_mul_nodes(
        const ggml_tensor * hp,
        const ggml_tensor * rn,
        const ggml_tensor * mul,
        const ggml_cgraph * gf,
              int           rn_idx,
              ggml_metal_fusion_mode mode) {

    if (hp->op != GGML_OP_DSV4_HC_POST || rn->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || hp->src[3] != nullptr) {
        return false;
    }

    const ggml_tensor * x    = hp->src[0];
    const ggml_tensor * res  = hp->src[1];
    const ggml_tensor * post = hp->src[2];

    const int64_t n_embd = hp->ne[0];

    if (hp->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 ||
        n_embd % 4 != 0 || hp->ne[1] != 4 || hp->ne[3] != 1 || !ggml_is_contiguous(hp) ||
        x->nb[0] != sizeof(float) || res->nb[0] != sizeof(float) || !ggml_are_same_shape(res, hp)) {
        return false;
    }

    if (rn->src[0] != hp || rn->type != GGML_TYPE_F32 || !ggml_are_same_shape(rn, hp) ||
        (rn->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_node_has_n_uses(gf, rn_idx, 1)) {
        return false;
    }

    const ggml_tensor * w = mul->src[0] == rn ? mul->src[1] : mul->src[0];
    if ((mul->src[0] == rn) == (mul->src[1] == rn) || mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(mul, rn) ||
        !ggml_is_contiguous(mul) || w->type != GGML_TYPE_F32 || w->ne[0] != n_embd || w->nb[0] != sizeof(float) ||
        (w->ne[1] != 1 && w->ne[1] != hp->ne[1]) || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!hp->data || !mul->data || !x->data || !res->data || !post->data || !w->data) {
            return false;
        }
        // threadgroups do not synchronize: each reads all of x and the broadcast rows of w
        if (ggml_metal_fusion_overlap(hp, x) || ggml_metal_fusion_overlap(hp, post) || ggml_metal_fusion_overlap(hp, w) ||
            ggml_metal_fusion_overlap(mul, hp) || ggml_metal_fusion_overlap(mul, x) || ggml_metal_fusion_overlap(mul, res) ||
            ggml_metal_fusion_overlap(mul, post) || ggml_metal_fusion_overlap(mul, w)) {
            return false;
        }
    }

    return true;
}

static bool ggml_metal_fusion_check_hc_post_norm_mul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    return ggml_metal_fusion_check_hc_post_norm_mul_nodes(nodes[0], nodes[1], nodes[2], gf, node_idxs[idx + 1], mode);
}

// an f32 intermediate read only by the next node of the group (never written by the fused kernel)
static bool ggml_metal_fusion_is_private(const ggml_tensor * t, const ggml_cgraph * gf, int raw_idx) {
    return t->type == GGML_TYPE_F32 && !(t->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_has_n_uses(gf, raw_idx, 1);
}

static bool ggml_metal_fusion_is_sigmoid(const ggml_tensor * t) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SIGMOID;
}

static bool ggml_metal_fusion_is_silu(const ggml_tensor * t) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SILU;
}

// SPDX-SnippetBegin
// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>
static bool ggml_metal_fusion_is_tanh(const ggml_tensor * t) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_TANH;
}

// nodes = scale(g), tanh, scale, sigmoid(g), mul, scale(u), tanh, scale, mul
static bool ggml_metal_fusion_check_situ(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * g   = nodes[0]->src[0];
    const ggml_tensor * u   = nodes[5]->src[0];
    const ggml_tensor * dst = nodes[8];

    if (!ggml_metal_fusion_is_tanh(nodes[1]) || !ggml_metal_fusion_is_sigmoid(nodes[3]) || !ggml_metal_fusion_is_tanh(nodes[6])) {
        return false;
    }

    if (nodes[1]->src[0] != nodes[0] || nodes[2]->src[0] != nodes[1] || nodes[3]->src[0] != g ||
        nodes[4]->src[0] != nodes[2] || nodes[4]->src[1] != nodes[3] ||
        nodes[6]->src[0] != nodes[5] || nodes[7]->src[0] != nodes[6] ||
        dst->src[0] != nodes[4] || dst->src[1] != nodes[7]) {
        return false;
    }

    for (int j = 0; j < 8; ++j) {
        if (!ggml_metal_fusion_is_private(nodes[j], gf, node_idxs[idx + j]) || !ggml_are_same_shape(nodes[j], dst)) {
            return false;
        }
    }

    for (const ggml_tensor * t : { g, u, dst }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || t->nb[1] % 16 != 0 || t->nb[2] % 16 != 0 ||
            t->ne[0] % 4 != 0 || t->ne[3] != 1 || !ggml_are_same_shape(t, dst)) {
            return false;
        }
    }

    for (int j : { 0, 2, 5, 7 }) {
        if (ggml_get_op_params_f32(nodes[j], 1) != 0.0f) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!g->data || !u->data || !dst->data) {
            return false;
        }
        if (((uintptr_t) g->data | (uintptr_t) u->data | (uintptr_t) dst->data) % 16 != 0) {
            return false;
        }
        if (ggml_metal_fusion_overlap(dst, g) || ggml_metal_fusion_overlap(dst, u)) {
            return false;
        }
    }

    return true;
}
// SPDX-SnippetEnd

// nodes = sigmoid, scale (the hc_post weights from the inject rows), hc_post, rms_norm, mul
static bool ggml_metal_fusion_check_hc_tail_attn(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * sg = nodes[0];
    const ggml_tensor * sc = nodes[1];
    const ggml_tensor * hp = nodes[2];

    if (!ggml_metal_fusion_is_sigmoid(sg) || sc->op != GGML_OP_SCALE || hp->op != GGML_OP_DSV4_HC_POST) {
        return false;
    }

    const ggml_tensor * inj = sg->src[0];

    if (inj->type != GGML_TYPE_F32 || inj->nb[0] != sizeof(float) || inj->ne[0] != hp->ne[1] || inj->ne[1] != hp->ne[2] ||
        inj->ne[2] != 1 || inj->ne[3] != 1 || !ggml_are_same_shape(sg, inj) ||
        !ggml_metal_fusion_is_private(sg, gf, node_idxs[idx + 0])) {
        return false;
    }

    if (sc->src[0] != sg || !ggml_are_same_shape(sc, sg) || !ggml_metal_fusion_is_private(sc, gf, node_idxs[idx + 1]) ||
        hp->src[2] != sc) {
        return false;
    }

    if (!ggml_metal_fusion_check_hc_post_norm_mul_nodes(hp, nodes[3], nodes[4], gf, node_idxs[idx + 3], mode)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!inj->data || ggml_metal_fusion_overlap(hp, inj) || ggml_metal_fusion_overlap(nodes[4], inj)) {
            return false;
        }
    }

    return true;
}

static int32_t ggml_metal_fusion_uses(const ggml_cgraph * gf, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&gf->visited_hash_set, t);
    return ggml_bitset_get(gf->visited_hash_set.used, pos) ? gf->use_counts[pos] : 0;
}

// a contiguous f32 view of all of src that is read n times
static bool ggml_metal_fusion_is_full_view(const ggml_cgraph * gf, const ggml_tensor * v, const ggml_tensor * src, int32_t n) {
    return v->op == GGML_OP_RESHAPE && v->type == GGML_TYPE_F32 && ggml_is_contiguous(v) && ggml_nelements(v) == ggml_nelements(src) &&
           !(v->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_metal_fusion_uses(gf, v) == n;
}

// nodes = sigmoid, scale, hc_post, rms_norm, mul (HC_TAIL_ATTN), mul_mat (down and inject rows), scale, silu, mul_mat (up), hc_pre
// the silu rows are stored as f16, the up product is not stored: nothing outside of the group may read them
static bool ggml_metal_fusion_check_hc_branch(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int64_t min_rows = ggml_metal_hc_branch_min_rows();
    if (min_rows <= 0) {
        return false;
    }

    const ggml_tensor * hp  = nodes[2];
    const ggml_tensor * xn  = nodes[4];
    const ggml_tensor * mm  = nodes[5];
    const ggml_tensor * sc  = nodes[6];
    const ggml_tensor * si  = nodes[7];
    const ggml_tensor * up  = nodes[8];
    const ggml_tensor * pre = nodes[9];

    if (hp->op != GGML_OP_DSV4_HC_POST || xn->op != GGML_OP_MUL || mm->op != GGML_OP_MUL_MAT || sc->op != GGML_OP_SCALE ||
        si->op != GGML_OP_UNARY || ggml_get_unary_op(si) != GGML_UNARY_OP_SILU || up->op != GGML_OP_MUL_MAT ||
        pre->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(pre, 1) == 0) {
        return false;
    }

    const int64_t n_embd = hp->ne[0];
    const int64_t n_hc   = hp->ne[1];
    const int64_t nt     = hp->ne[2];

    if (nt < min_rows || n_embd % 16 != 0) {
        return false;
    }

    const ggml_tensor * wd = mm->src[0];
    const ggml_tensor * wu = up->src[0];
    const ggml_tensor * x2 = mm->src[1];
    const ggml_tensor * x3 = pre->src[0];
    const ggml_tensor * g3 = pre->src[1];
    const ggml_tensor * lo = si->src[0];

    // xn -> x2 [n_embd*n_hc, nt] -> x3 [n_embd, n_hc, nt]
    if (!ggml_metal_fusion_is_private(xn, gf, node_idxs[idx + 4]) || x2->src[0] != xn || x3->src[0] != x2 ||
        !ggml_metal_fusion_is_full_view(gf, x2, xn, 2) || !ggml_metal_fusion_is_full_view(gf, x3, xn, 1) ||
        x2->ne[0] != n_embd*n_hc || x2->ne[1] != nt || !ggml_are_same_shape(x3, hp)) {
        return false;
    }

    if (wd->type != GGML_TYPE_Q8_0 || wd->ne[0] != n_embd*n_hc || wd->ne[2] != 1 || wd->ne[3] != 1 || !ggml_is_contiguous(wd) ||
        wu->type != GGML_TYPE_Q8_0 || wu->ne[1] != n_embd*n_hc || wu->ne[2] != 1 || wu->ne[3] != 1 || !ggml_is_contiguous(wu) ||
        wu->ne[0] % 32 != 0 || wd->ne[1] % 4 != 0 || wd->ne[1] < wu->ne[0] ||
        ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(up, 0) != nullptr) {
        return false;
    }

    if (!ggml_metal_fusion_is_private(mm, gf, node_idxs[idx + 5]) || sc->src[0] != mm || sc->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(sc, mm) || !ggml_is_contiguous(sc) || !ggml_is_contiguous(mm)) {
        return false;
    }

    // the first columns of the scaled rows
    if (lo->op != GGML_OP_VIEW || lo->view_src != sc || lo->view_offs != 0 || lo->type != GGML_TYPE_F32 ||
        lo->ne[0] != wu->ne[0] || lo->ne[1] != nt || lo->nb[1] != sc->nb[1] || ggml_metal_fusion_uses(gf, lo) != 1 ||
        (lo->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (!ggml_metal_fusion_is_private(si, gf, node_idxs[idx + 7]) || !ggml_is_contiguous(si) || up->src[1] != si ||
        !ggml_metal_fusion_is_private(up, gf, node_idxs[idx + 8]) || !ggml_is_contiguous(up) || g3->src[0] != up ||
        !ggml_metal_fusion_is_full_view(gf, g3, up, 1) || !ggml_are_same_shape(g3, hp) ||
        pre->type != GGML_TYPE_F32 || pre->nb[0] != sizeof(float) || pre->ne[0] != n_embd || pre->ne[1] != nt) {
        return false;
    }

    // the up product is not stored, its memory takes the f16 copy of each weight matrix in turn
    if (ggml_nbytes(up) < sizeof(ggml_fp16_t)*std::max(ggml_nelements(wd), ggml_nelements(wu))) {
        return false;
    }

    if (!ggml_metal_fusion_check_hc_tail_attn(fusion, nodes, gf, node_idxs, idx, mode)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        for (const ggml_tensor * t : { mm, sc, si, up, pre, wd, wu }) {
            if (!t->data) {
                return false;
            }
        }

        // every node may be written while the ones before it are still read
        const ggml_tensor * dsts[] = { hp, xn, mm, sc, si, up, pre };
        for (int i = 1; i < 7; ++i) {
            for (int j = 0; j < i; ++j) {
                const bool elementwise = dsts[i] == sc && dsts[j] == mm && sc->data == mm->data;
                if (!elementwise && ggml_metal_fusion_overlap(dsts[i], dsts[j])) {
                    return false;
                }
            }
        }
    }

    return true;
}

static bool ggml_metal_fusion_check_norm_mul_sigmul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * rn = nodes[0];
    const ggml_tensor * m1 = nodes[1];
    const ggml_tensor * sg = nodes[2];
    const ggml_tensor * m2 = nodes[3];

    const bool gate_ok = ggml_metal_fusion_is_sigmoid(sg) ||
                         (ggml_metal_fusion_wide_enabled() && ggml_metal_fusion_is_silu(sg));
    if (rn->op != GGML_OP_RMS_NORM || m1->op != GGML_OP_MUL || !gate_ok || m2->op != GGML_OP_MUL) {
        return false;
    }

    const ggml_tensor * x = rn->src[0];
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || rn->ne[0] % 4 != 0 || !ggml_are_same_shape(rn, x) ||
        !ggml_metal_fusion_is_private(rn, gf, node_idxs[idx + 0])) {
        return false;
    }

    if ((m1->src[0] == rn) == (m1->src[1] == rn)) {
        return false;
    }
    const ggml_tensor * w = m1->src[0] == rn ? m1->src[1] : m1->src[0];
    if (w->type != GGML_TYPE_F32 || w->ne[0] != rn->ne[0] || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 ||
        w->nb[0] != sizeof(float) || !ggml_are_same_shape(m1, rn) || !ggml_metal_fusion_is_private(m1, gf, node_idxs[idx + 1])) {
        return false;
    }

    const ggml_tensor * z = sg->src[0];
    if (z->type != GGML_TYPE_F32 || z->nb[0] != sizeof(float) || !ggml_are_same_shape(z, rn) || !ggml_are_same_shape(sg, rn) ||
        !ggml_metal_fusion_is_private(sg, gf, node_idxs[idx + 2])) {
        return false;
    }

    if (!((m2->src[0] == m1 && m2->src[1] == sg) || (m2->src[0] == sg && m2->src[1] == m1)) ||
        m2->type != GGML_TYPE_F32 || !ggml_are_same_shape(m2, rn) || !ggml_is_contiguous_rows(m2) || m2->nb[0] != sizeof(float)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!x->data || !w->data || !z->data || !m2->data) {
            return false;
        }
        if (ggml_metal_fusion_overlap(m2, z) || ggml_metal_fusion_overlap(m2, w)) {
            return false;
        }
    }

    return true;
}

static bool ggml_metal_fusion_check_gdn_step_gates(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * ad = nodes[0];
    const ggml_tensor * sp = nodes[1];
    const ggml_tensor * mu = nodes[2];
    const ggml_tensor * sg = nodes[3];

    if (ad->op != GGML_OP_ADD || sp->op != GGML_OP_UNARY || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS ||
        mu->op != GGML_OP_MUL || !ggml_metal_fusion_is_sigmoid(sg)) {
        return false;
    }

    const ggml_tensor * al = ad->src[0];
    const ggml_tensor * dt = ad->src[1];
    const int64_t n = al->ne[0];

    if (al->type != GGML_TYPE_F32 || dt->type != GGML_TYPE_F32 || ggml_nelements(al) != n || ggml_nelements(dt) != n ||
        !ggml_is_contiguous(dt) || !ggml_are_same_shape(ad, al) || !ggml_is_contiguous(ad) ||
        !ggml_metal_fusion_is_private(ad, gf, node_idxs[idx + 0])) {
        return false;
    }

    if (sp->src[0] != ad || !ggml_are_same_shape(sp, ad) || !ggml_metal_fusion_is_private(sp, gf, node_idxs[idx + 1])) {
        return false;
    }

    if (mu->src[0] != sp) {
        return false;
    }
    const ggml_tensor * a = mu->src[1];
    if (a->type != GGML_TYPE_F32 || ggml_nelements(a) != n || !ggml_is_contiguous(a) || !ggml_are_same_shape(mu, sp) ||
        !ggml_is_contiguous(mu) || mu->type != GGML_TYPE_F32) {
        return false;
    }

    const ggml_tensor * be = sg->src[0];
    if (be->type != GGML_TYPE_F32 || ggml_nelements(be) != n || !(be->ne[0] == n || (be->ne[0] == 1 && be->ne[1] == n)) ||
        !ggml_is_contiguous(sg) || sg->type != GGML_TYPE_F32) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!al->data || !dt->data || !a->data || !be->data || !mu->data || !sg->data) {
            return false;
        }
        for (const ggml_tensor * in : { al, dt, a, be }) {
            if (ggml_metal_fusion_overlap(mu, in) || ggml_metal_fusion_overlap(sg, in)) {
                return false;
            }
        }
        if (ggml_metal_fusion_overlap(mu, sg)) {
            return false;
        }
    }

    return true;
}

// t is r or a reshape of r (contiguous view at offset 0)
static bool ggml_metal_fusion_is_reshape_of(const ggml_tensor * t, const ggml_tensor * r) {
    if (t == r) {
        return true;
    }
    return t->view_src == r && t->view_offs == 0 && ggml_is_contiguous(t) && ggml_is_contiguous(r) &&
           ggml_nelements(t) == ggml_nelements(r) && t->type == r->type;
}

// every view of r between the raw indices i0 and i1 is read once
static bool ggml_metal_fusion_views_private(const ggml_cgraph * gf, const ggml_tensor * r, int i0, int i1) {
    for (int i = i0 + 1; i < i1; ++i) {
        const ggml_tensor * v = gf->nodes[i];
        if (ggml_op_is_empty(v->op) && v->view_src == r && ggml_node_get_use_count(gf, i) != 1) {
            return false;
        }
    }
    return true;
}

// [[GET_ROWS +] FILL +] [LIGHTNING_INDEXER +] TOP_K + TOP_K_MASK; the top-k indices are never written
static bool ggml_metal_fusion_check_qsa_topk(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int n_ops = (int) fusion->ops.size();

    const ggml_tensor * gr = n_ops == 5 ? nodes[0] : nullptr;
    const ggml_tensor * fl = n_ops >= 4 ? nodes[n_ops - 4] : nullptr;
    const ggml_tensor * li = n_ops >= 3 ? nodes[n_ops - 3] : nullptr;
    const ggml_tensor * tk = nodes[n_ops - 2];
    const ggml_tensor * tm = nodes[n_ops - 1];

    if (tk->op != GGML_OP_TOP_K || tm->op != GGML_OP_TOP_K_MASK) {
        return false;
    }

    const ggml_tensor * sc = tk->src[0];

    // a subset is selected as the radix TOP_K selects it (ties by the lowest index); the bitonic path orders ties differently
    if (tk->ne[0] < sc->ne[0] && !ggml_metal_op_top_k_use_radix(tk)) {
        return false;
    }

    if (tm->src[1] != tk || tm->src[2] != sc || tk->type != GGML_TYPE_I32 ||
        !ggml_node_has_n_uses(gf, node_idxs[idx + n_ops - 2], 1)) {
        return false;
    }

    if (sc->type != GGML_TYPE_F32 || sc->nb[0] != sizeof(float) || sc->ne[0] > 16384 ||
        tm->ne[1] != sc->ne[1] || tm->ne[2] != sc->ne[2] || tm->ne[3] != sc->ne[3] ||
        (tm->type != GGML_TYPE_F16 && tm->type != GGML_TYPE_F32 && tm->type != GGML_TYPE_I32) || tm->nb[0] != ggml_type_size(tm->type)) {
        return false;
    }

    // one bit per cell (ggml_top_k_mask_bits) has no mask to copy from
    if ((tm->type == GGML_TYPE_I32) != (tm->src[0] == nullptr)) {
        return false;
    }

    const ggml_tensor * extra = tm->src[4];
    if (extra && (extra->nb[0] != sizeof(int32_t))) {
        return false;
    }

    if (li) {
        if (li->op != GGML_OP_LIGHTNING_INDEXER || li != sc) {
            return false;
        }
        if (fl) {
            if (fl->op != GGML_OP_FILL || li->src[2] != fl || fl->type != GGML_TYPE_F32 ||
                !ggml_metal_fusion_is_private(fl, gf, node_idxs[idx + n_ops - 4])) {
                return false;
            }
        }
        if (gr) {
            // the f16 -> f32 -> half round trip of the GET_ROWS copy is exact
            const ggml_tensor * kc = gr->src[0];
            const ggml_tensor * ci = gr->src[1];
            const ggml_tensor * k  = li->src[1];
            if (gr->op != GGML_OP_GET_ROWS || (kc->type != GGML_TYPE_F16 && kc->type != GGML_TYPE_F32) ||
                kc->nb[0] != ggml_type_size(kc->type) || kc->ne[2] != 1 || kc->ne[3] != 1 ||
                ci->type != GGML_TYPE_I32 || ci->nb[0] != sizeof(int32_t) || ci->ne[1] != 1 || ci->ne[2] != 1 || ci->ne[3] != 1 ||
                gr->type != GGML_TYPE_F32 || !ggml_metal_fusion_is_private(gr, gf, node_idxs[idx + 0]) ||
                !ggml_metal_fusion_is_reshape_of(k, gr) || k == gr || k->ne[3] != 1 ||
                gr->ne[0] != k->ne[0] || gr->ne[1] != k->ne[2] ||
                !ggml_metal_fusion_views_private(gf, gr, node_idxs[idx + 0], node_idxs[idx + 2])) {
                return false;
            }
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!sc->data || !tm->data || (tm->src[0] && !tm->src[0]->data) || (gr && (!gr->src[0]->data || !gr->src[1]->data))) {
            return false;
        }
        if (ggml_metal_fusion_overlap(tm, sc) || (tm->src[0] && ggml_metal_fusion_overlap(tm, tm->src[0]))) {
            return false;
        }
    }

    return true;
}

// ADD x N: each ADD reads the previous ADD as src0, and all addends must share layout and buffer
static bool ggml_metal_fusion_check_add_chain(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_ASSERT(fusion->ops.size() >= 2);

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        if (nodes[j]->src[0] != nodes[j - 1]) {
            return false;
        }

        if (!ggml_are_same_layout(nodes[j]->src[1], nodes[j - 1]->src[1])) {
            return false;
        }

        if (!ggml_metal_fusion_same_buffer(nodes[j]->src[1], nodes[0]->src[1], mode)) {
            return false;
        }
    }

    return true;
}

// GATED_DELTA_NET + CPY: the trailing cpy scatters the gdn state snapshots into the recurrent
// cache, so the gdn kernel writes them straight to the cache and the cpy is elided.
// mirrors ggml_metal_op_can_fuse_gdn_cache (PR #25788). the gdn output has other consumers (the
// attn scores view), so unlike the other patterns this is not an elision chain: the structural
// checks live entirely in this callback (unsafe = true).
static bool ggml_metal_fusion_check_gdn_cache(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * gdn = nodes[0];
    const ggml_tensor * cpy = nodes[1];

    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (cpy->op != GGML_OP_CPY || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const int64_t S_v      = gdn->src[2]->ne[0];
    const int64_t H        = gdn->src[2]->ne[1];
    const int64_t n_tokens = gdn->src[2]->ne[2];
    const int64_t n_seqs   = gdn->src[2]->ne[3];
    const int64_t K        = ggml_get_op_params_i32(gdn, 0);
    const size_t  tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    const int64_t D         = S_v * S_v * H;
    const int64_t n_written = std::min<int64_t>(n_tokens, K);

    const ggml_tensor * src = cpy->src[0]; // gdn snapshot tail view
    const ggml_tensor * dst = cpy->src[1]; // cache view

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn ||
        src->view_offs != tail_off || !ggml_is_contiguous(src)) {
        return false;
    }

    const int64_t expected_ne[GGML_MAX_DIMS] = { D, n_seqs, n_written, 1 };
    if (dst->type != GGML_TYPE_F32 ||
        !std::equal(expected_ne, expected_ne + GGML_MAX_DIMS, dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) ||
        dst->nb[1] != ggml_row_size(GGML_TYPE_F32, D)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        // the cache must be allocated so the kernel can write straight to its buffer
        if (dst->data == nullptr) {
            return false;
        }
    }

    return true;
}

static constexpr int64_t GGML_METAL_GDN_STEP_D = 128;

static bool ggml_metal_fusion_is_private_n(const ggml_tensor * t, const ggml_cgraph * gf, int raw_idx, int n_uses) {
    return t->type == GGML_TYPE_F32 && ggml_node_has_n_uses(gf, raw_idx, n_uses);
}

// in-place state update: each thread overwrites only what it read, so dst must be disjoint from src or identical to it
static bool ggml_metal_fusion_same_or_disjoint(const ggml_tensor * dst, const ggml_tensor * src) {
    if (!ggml_metal_fusion_overlap(dst, src)) {
        return true;
    }
    return dst->data == src->data && ggml_is_contiguous(dst) && ggml_is_contiguous(src) && ggml_nbytes(dst) == ggml_nbytes(src);
}

// nodes = concat, cpy, ssm_conv, silu, rms_norm (q), scale (q), rms_norm (k), scale (k); one token, one sequence
static bool ggml_metal_fusion_check_gdn_conv_step(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    constexpr int64_t D = GGML_METAL_GDN_STEP_D;

    const ggml_tensor * cc  = nodes[0];
    const ggml_tensor * cpy = nodes[1];
    const ggml_tensor * cv  = nodes[2];
    const ggml_tensor * si  = nodes[3];
    const ggml_tensor * rq  = nodes[4];
    const ggml_tensor * sq  = nodes[5];
    const ggml_tensor * rk  = nodes[6];
    const ggml_tensor * sk  = nodes[7];

    if (ggml_get_unary_op(si) != GGML_UNARY_OP_SILU) {
        return false;
    }

    const ggml_tensor * st = cc->src[0];
    const ggml_tensor * xt = cc->src[1];

    const int64_t C = cc->ne[1];

    if (ggml_get_op_params_i32(cc, 0) != 0 || cc->type != GGML_TYPE_F32 || st->type != GGML_TYPE_F32 || xt->type != GGML_TYPE_F32) {
        return false;
    }
    if (cc->ne[0] != 4 || cc->ne[2] != 1 || cc->ne[3] != 1 || C % D != 0 || !ggml_is_contiguous(cc) ||
        !ggml_metal_fusion_is_private_n(cc, gf, node_idxs[idx + 0], 2)) {
        return false;
    }
    if (st->ne[0] != 3 || st->ne[1] != C || st->ne[2] != 1 || st->ne[3] != 1 || st->nb[0] != sizeof(float)) {
        return false;
    }
    if (xt->ne[0] != 1 || xt->ne[1] != C || xt->ne[2] != 1 || xt->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * tail = cpy->src[0];
    const ggml_tensor * cell = cpy->src[1];

    // the kernel never writes the concat: its tail may only be read by the copy
    if (tail->op != GGML_OP_VIEW || tail->view_src != cc || tail->view_offs != sizeof(float) || tail->type != GGML_TYPE_F32 ||
        tail->ne[0] != 3 || tail->ne[1] != C || tail->ne[2] != 1 || tail->ne[3] != 1 ||
        tail->nb[0] != sizeof(float) || tail->nb[1] != cc->nb[1] || (tail->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        !ggml_metal_fusion_views_private(gf, cc, node_idxs[idx + 0], node_idxs[idx + 1])) {
        return false;
    }
    if (cell->type != GGML_TYPE_F32 || cpy->type != GGML_TYPE_F32 || ggml_nelements(cell) != 3*C || !ggml_is_contiguous(cell)) {
        return false;
    }

    const ggml_tensor * cw = cv->src[1];

    if (cv->src[0] != cc || cw->type != GGML_TYPE_F32 || cw->ne[0] != 4 || cw->ne[1] != C || !ggml_is_contiguous(cw)) {
        return false;
    }
    if (cv->type != GGML_TYPE_F32 || cv->ne[0] != C || cv->ne[1] != 1 || cv->ne[2] != 1 ||
        !ggml_metal_fusion_is_private(cv, gf, node_idxs[idx + 2])) {
        return false;
    }

    if (si->src[0] != cv || si->src[1] || si->type != GGML_TYPE_F32 || !ggml_are_same_shape(si, cv) || !ggml_is_contiguous(si)) {
        return false;
    }

    const int64_t H_k = rq->ne[1];

    const auto check_head = [&](const ggml_tensor * rn, const ggml_tensor * sc, size_t offs, int raw_rn) {
        const ggml_tensor * hv = rn->src[0];
        if (hv->op != GGML_OP_VIEW || hv->view_src != si || hv->view_offs != offs || hv->type != GGML_TYPE_F32 ||
            hv->ne[0] != D || hv->ne[1] != H_k || hv->ne[2] != 1 || hv->ne[3] != 1 ||
            hv->nb[0] != sizeof(float) || hv->nb[1] != D*sizeof(float)) {
            return false;
        }
        if (rn->type != GGML_TYPE_F32 || !ggml_are_same_shape(rn, hv) || !ggml_metal_fusion_is_private(rn, gf, raw_rn)) {
            return false;
        }
        if (sc->src[0] != rn || sc->type != GGML_TYPE_F32 || !ggml_are_same_shape(sc, rn) || !ggml_is_contiguous(sc) ||
            ggml_get_op_params_f32(sc, 1) != 0.0f) {
            return false;
        }
        return true;
    };

    if (H_k < 1 || 2*H_k*D > C ||
        !check_head(rq, sq, 0, node_idxs[idx + 4]) ||
        !check_head(rk, sk, H_k*D*sizeof(float), node_idxs[idx + 6])) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!st->data || !xt->data || !cw->data || !cell->data || !si->data || !sq->data || !sk->data) {
            return false;
        }
        if (!ggml_metal_fusion_same_or_disjoint(cell, st)) {
            return false;
        }
        for (const ggml_tensor * out : { cell, si, sq, sk }) {
            if (ggml_metal_fusion_overlap(out, xt) || ggml_metal_fusion_overlap(out, cw)) {
                return false;
            }
        }
        for (const ggml_tensor * out : { si, sq, sk }) {
            if (ggml_metal_fusion_overlap(out, st) || ggml_metal_fusion_overlap(out, cell)) {
                return false;
            }
        }
        if (ggml_metal_fusion_overlap(si, sq) || ggml_metal_fusion_overlap(si, sk) || ggml_metal_fusion_overlap(sq, sk)) {
            return false;
        }
    }

    return true;
}

// SSM_CONV (4 taps, one sequence, from ggml_metal_conv_rows_min() tokens on) of src + UNARY (silu)
static bool ggml_metal_fusion_check_conv_rows_conv(
        const ggml_tensor * src, const ggml_tensor * cv, const ggml_tensor * si, const ggml_cgraph * gf, int cv_raw) {
    const ggml_tensor * w = cv->src[1];

    const int64_t C  = src->ne[1];
    const int64_t nt = src->ne[0] - 3;

    return cv->op == GGML_OP_SSM_CONV && cv->src[0] == src && src->type == GGML_TYPE_F32 && nt >= ggml_metal_conv_rows_min() &&
        C % 32 == 0 && src->ne[2] == 1 && src->ne[3] == 1 &&
        w->type == GGML_TYPE_F32 && w->ne[0] == 4 && w->ne[1] == C && w->nb[0] == sizeof(float) && w->nb[1] % 16 == 0 &&
        cv->type == GGML_TYPE_F32 && cv->ne[0] == C && cv->ne[1] == nt && cv->ne[2] == 1 &&
        ggml_metal_fusion_is_private(cv, gf, cv_raw) &&
        si->op == GGML_OP_UNARY && ggml_get_unary_op(si) == GGML_UNARY_OP_SILU && si->src[0] == cv &&
        si->type == GGML_TYPE_F32 && ggml_are_same_shape(si, cv) && ggml_is_contiguous(si);
}

// nodes = concat, cpy, ssm_conv, silu
static bool ggml_metal_fusion_check_conv_rows(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    if (ggml_metal_conv_rows_min() == 0) {
        return false;
    }

    const ggml_tensor * cc  = nodes[0];
    const ggml_tensor * cpy = nodes[1];
    const ggml_tensor * cv  = nodes[2];
    const ggml_tensor * si  = nodes[3];

    if (cc->op != GGML_OP_CONCAT || cpy->op != GGML_OP_CPY || ggml_get_op_params_i32(cc, 0) != 0 ||
        !ggml_metal_fusion_check_conv_rows_conv(cc, cv, si, gf, node_idxs[idx + 2]) ||
        !ggml_metal_fusion_is_private_n(cc, gf, node_idxs[idx + 0], 2)) {
        return false;
    }

    const ggml_tensor * st = cc->src[0];
    const ggml_tensor * xt = cc->src[1];

    const int64_t C  = cc->ne[1];
    const int64_t nt = cc->ne[0] - 3;

    // the rows are read as they are, the concat sees them transposed
    if (st->type != GGML_TYPE_F32 || st->ne[0] != 3 || st->ne[1] != C || xt->type != GGML_TYPE_F32 || xt->ne[0] != nt ||
        xt->ne[1] != C || xt->nb[1] != sizeof(float) || xt->nb[0] % 16 != 0) {
        return false;
    }

    // the concat is not written: its tail may only be read by the copy
    const ggml_tensor * tail = cpy->src[0];
    const ggml_tensor * cell = cpy->src[1];

    if (tail->op != GGML_OP_VIEW || tail->view_src != cc || tail->view_offs != nt*sizeof(float) || tail->type != GGML_TYPE_F32 ||
        tail->ne[0] != 3 || tail->ne[1] != C || tail->ne[2] != 1 || tail->ne[3] != 1 ||
        tail->nb[0] != sizeof(float) || tail->nb[1] != cc->nb[1] || (tail->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        !ggml_metal_fusion_views_private(gf, cc, node_idxs[idx + 0], node_idxs[idx + 1])) {
        return false;
    }
    if (cell->type != GGML_TYPE_F32 || cpy->type != GGML_TYPE_F32 || ggml_nelements(cell) != 3*C || !ggml_is_contiguous(cell)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_tensor * w = cv->src[1];
        if (!st->data || !xt->data || !w->data || !cell->data || !si->data) {
            return false;
        }
        // the cell is written after the convolution has read the history
        if (ggml_metal_fusion_overlap(si, st) || ggml_metal_fusion_overlap(si, xt) || ggml_metal_fusion_overlap(si, w) ||
            ggml_metal_fusion_overlap(si, cell) || ggml_metal_fusion_overlap(cell, xt) || ggml_metal_fusion_overlap(cell, w)) {
            return false;
        }
    }

    return true;
}

// nodes = cont (of the transposed rows [channels, 3 + tokens]), ssm_conv, silu
static bool ggml_metal_fusion_check_conv_rows_cont(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    if (ggml_metal_conv_rows_min() == 0) {
        return false;
    }

    const ggml_tensor * ct = nodes[0];
    const ggml_tensor * cv = nodes[1];
    const ggml_tensor * si = nodes[2];

    if (ct->op != GGML_OP_CONT || !ggml_metal_fusion_check_conv_rows_conv(ct, cv, si, gf, node_idxs[idx + 1]) ||
        !ggml_metal_fusion_is_private(ct, gf, node_idxs[idx + 0])) {
        return false;
    }

    const ggml_tensor * xt = ct->src[0];

    if (xt->type != GGML_TYPE_F32 || !ggml_are_same_shape(xt, ct) || xt->nb[1] != sizeof(float) || xt->nb[0] % 16 != 0) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_tensor * w = cv->src[1];
        if (!xt->data || !w->data || !si->data || ggml_metal_fusion_overlap(si, xt) || ggml_metal_fusion_overlap(si, w)) {
            return false;
        }
    }

    return true;
}

// nodes = add, softplus, mul, sigmoid (beta), gated_delta_net, cpy, rms_norm, mul, sigmoid (z), mul; one token, S_v = 128
static bool ggml_metal_fusion_check_gdn_delta_step(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    constexpr int64_t S = GGML_METAL_GDN_STEP_D;

    if (!ggml_metal_fusion_check_gdn_step_gates(fusion, nodes, gf, node_idxs, idx, mode) ||
        !ggml_metal_fusion_check_gdn_cache(fusion, nodes + 4, gf, node_idxs, idx + 4, mode) ||
        !ggml_metal_fusion_check_norm_mul_sigmul(fusion, nodes + 6, gf, node_idxs, idx + 6, mode)) {
        return false;
    }

    const ggml_tensor * mu  = nodes[2];
    const ggml_tensor * sg  = nodes[3];
    const ggml_tensor * gdn = nodes[4];
    const ggml_tensor * cpy = nodes[5];
    const ggml_tensor * rn  = nodes[6];
    const ggml_tensor * m2  = nodes[9];

    const ggml_tensor * q = gdn->src[0];
    const ggml_tensor * k = gdn->src[1];
    const ggml_tensor * v = gdn->src[2];
    const ggml_tensor * g = gdn->src[3];
    const ggml_tensor * b = gdn->src[4];
    const ggml_tensor * s = gdn->src[5];

    for (int i = 6; i < GGML_MAX_SRC; ++i) {
        if (gdn->src[i]) {
            return false;
        }
    }

    const int64_t H   = v->ne[1];
    const int64_t H_k = q->ne[1];

    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32) {
        return false;
    }
    if (v->ne[0] != S || v->ne[2] != 1 || v->ne[3] != 1 || v->nb[0] != sizeof(float)) {
        return false;
    }
    if (q->ne[0] != S || q->ne[2] != 1 || q->ne[3] != 1 || q->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(q, k) || k->nb[0] != sizeof(float) || H_k < 1 || H % H_k != 0) {
        return false;
    }

    if ((g != mu && g->view_src != mu) || g->ne[0] != 1 || ggml_nelements(g) != H || nodes[0]->ne[0] != H) {
        return false;
    }
    if ((b != sg && b->view_src != sg) || b->ne[0] != 1 || ggml_nelements(b) != H) {
        return false;
    }

    if (s->ne[0] != S || s->ne[1] != S || s->ne[2] != H || s->ne[3] != 1 || !ggml_is_contiguous(s)) {
        return false;
    }
    if (gdn->ne[0] != S*H || ggml_node_get_use_count(gf, node_idxs[idx + 4]) != 2) {
        return false;
    }

    const ggml_tensor * at = rn->src[0];
    if (at->op != GGML_OP_VIEW || at->view_src != gdn || at->view_offs != 0 || at->ne[0] != S || at->ne[1] != H ||
        at->ne[2] != 1 || at->ne[3] != 1 || at->nb[1] != S*sizeof(float)) {
        return false;
    }

    const ggml_tensor * z = nodes[8]->src[0];
    if (z->nb[1] % 16 != 0 || z->view_offs % 16 != 0 || m2->nb[1] % 16 != 0) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_tensor * cache = cpy->src[1];

        if (!q->data || !k->data || !v->data || !s->data || !gdn->data || !cache->data) {
            return false;
        }
        if (!ggml_metal_fusion_same_or_disjoint(cache, s)) {
            return false;
        }
        const ggml_tensor * al = nodes[0]->src[0];
        const ggml_tensor * dt = nodes[0]->src[1];
        const ggml_tensor * a  = mu->src[1];
        const ggml_tensor * be = sg->src[0];
        const ggml_tensor * w  = nodes[7]->src[0] == rn ? nodes[7]->src[1] : nodes[7]->src[0];

        // one kernel reads all inputs and writes all outputs: no output may overlap an input or another output
        const ggml_tensor * outs[] = { mu, sg, gdn, cache, m2 };
        for (const ggml_tensor * out : outs) {
            for (const ggml_tensor * in : { al, dt, a, be, q, k, v, w, z }) {
                if (ggml_metal_fusion_overlap(out, in)) {
                    return false;
                }
            }
            if (out != cache && ggml_metal_fusion_overlap(out, s)) {
                return false;
            }
            for (const ggml_tensor * other : outs) {
                if (other != out && ggml_metal_fusion_overlap(out, other)) {
                    return false;
                }
            }
        }
    }

    return true;
}

static constexpr int64_t GGML_METAL_GDN_REPLAY_MAX_T = 8;

static bool ggml_metal_gdn_replay_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_METAL_GDN_REPLAY");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return on;
}

static void ggml_metal_gdn_replay_log_once() {
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: fused Metal GDN rs_replay kernels engaged (GGML_METAL_GDN_REPLAY=1)\n", __func__);
    }
}

static int ggml_metal_fusion_find_raw_node(const ggml_cgraph * gf, const ggml_tensor * t, int i0, int i1) {
    for (int i = i0; i <= i1; ++i) {
        if (gf->nodes[i] == t) {
            return i;
        }
    }
    return -1;
}

static bool ggml_metal_fusion_raw_span_matches(
        const ggml_metal_fusion * fusion,
        const ggml_cgraph       * gf,
        const int               * node_idxs,
              int                 idx) {
    const int n_ops     = (int) fusion->ops.size();
    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + n_ops - 1];
    if (raw_end - raw_start + 1 != (int) fusion->ops_all.size()) {
        return false;
    }
    for (int j = 0; j < (int) fusion->ops_all.size(); ++j) {
        if (gf->nodes[raw_start + j]->op != fusion->ops_all[j]) {
            return false;
        }
    }
    return true;
}

// nodes = get_rows, concat, cpy, cont, ssm_conv, silu, rms_norm (q), scale (q), rms_norm (k), scale (k); 1..8 tokens, 1 seq
static bool ggml_metal_fusion_check_gdn_conv_replay(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (!ggml_metal_gdn_replay_enabled() || !ggml_metal_fusion_raw_span_matches(fusion, gf, node_idxs, idx)) {
        return false;
    }

    constexpr int64_t D = GGML_METAL_GDN_STEP_D;

    const ggml_tensor * gr  = nodes[0];
    const ggml_tensor * cc  = nodes[1];
    const ggml_tensor * cpy = nodes[2];
    const ggml_tensor * ct  = nodes[3];
    const ggml_tensor * cv  = nodes[4];
    const ggml_tensor * si  = nodes[5];
    const ggml_tensor * rq  = nodes[6];
    const ggml_tensor * sq  = nodes[7];
    const ggml_tensor * rk  = nodes[8];
    const ggml_tensor * sk  = nodes[9];

    if (gr->op != GGML_OP_GET_ROWS || cc->op != GGML_OP_CONCAT || cpy->op != GGML_OP_CPY ||
        ct->op != GGML_OP_CONT || cv->op != GGML_OP_SSM_CONV || si->op != GGML_OP_UNARY ||
        ggml_get_unary_op(si) != GGML_UNARY_OP_SILU) {
        return false;
    }

    const ggml_tensor * hist     = gr->src[0];
    const ggml_tensor * win_cols = gr->src[1];
    const ggml_tensor * x        = cc->src[1];

    const int64_t C = gr->ne[0];
    const int64_t T = x->ne[1];

    if (C <= 0 || C % D != 0 || T < 1 || T > GGML_METAL_GDN_REPLAY_MAX_T) {
        return false;
    }
    if (hist->type != GGML_TYPE_F32 || hist->ne[0] != C || hist->ne[1] < 3 || hist->ne[2] != 1 || hist->ne[3] != 1 ||
        hist->nb[0] != sizeof(float) || hist->nb[1] != C*sizeof(float)) {
        return false;
    }
    if (win_cols->type != GGML_TYPE_I32 || win_cols->ne[0] != 3 || ggml_nelements(win_cols) != 3 ||
        win_cols->nb[0] != sizeof(int32_t)) {
        return false;
    }
    if (gr->type != GGML_TYPE_F32 || gr->ne[1] != 3 || gr->ne[2] != 1 || gr->ne[3] != 1 ||
        !ggml_is_contiguous(gr) || !ggml_metal_fusion_is_private(gr, gf, node_idxs[idx + 0])) {
        return false;
    }

    if (cc->src[0] != gr || ggml_get_op_params_i32(cc, 0) != 1 || cc->type != GGML_TYPE_F32 ||
        x->type != GGML_TYPE_F32 || x->ne[0] != C || x->ne[2] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float)) {
        return false;
    }
    if (cc->ne[0] != C || cc->ne[1] != 3 + T || cc->ne[2] != 1 || cc->ne[3] != 1 || !ggml_is_contiguous(cc) ||
        (cc->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_metal_fusion_is_private_n(cc, gf, node_idxs[idx + 1], 2)) {
        return false;
    }

    const ggml_tensor * tail     = cpy->src[0];
    const ggml_tensor * hist_dst = cpy->src[1];
    const int64_t       n_dst    = cpy->ne[1];
    const bool          keep     = n_dst == 3 + T;
    if (!keep && n_dst != 3) {
        return false;
    }
    const size_t expected_tail_offs = keep ? 0 : (size_t) T*cc->nb[1];
    const int    raw_tail           = ggml_metal_fusion_find_raw_node(gf, tail, node_idxs[idx + 1], node_idxs[idx + 2]);
    if (tail->op != GGML_OP_VIEW || tail->view_src != cc || tail->view_offs != expected_tail_offs ||
        tail->type != GGML_TYPE_F32 || tail->ne[0] != C || tail->ne[1] != n_dst || tail->ne[2] != 1 || tail->ne[3] != 1 ||
        tail->nb[0] != sizeof(float) || tail->nb[1] != cc->nb[1] || (tail->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        raw_tail < 0 || ggml_node_get_use_count(gf, raw_tail) != 1) {
        return false;
    }
    if (hist_dst->type != GGML_TYPE_F32 || cpy->type != GGML_TYPE_F32 ||
        hist_dst->ne[0] != C || hist_dst->ne[1] != n_dst || hist_dst->ne[2] != 1 || hist_dst->ne[3] != 1 ||
        hist_dst->nb[0] != sizeof(float) || hist_dst->nb[1] != C*sizeof(float) || n_dst > hist->ne[1] ||
        (cpy->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(gf, node_idxs[idx + 2]) != 0) {
        return false;
    }

    const ggml_tensor * tr = ct->src[0];
    const int raw_tr = ggml_metal_fusion_find_raw_node(gf, tr, node_idxs[idx + 2], node_idxs[idx + 3]);
    if (!tr || tr->op != GGML_OP_TRANSPOSE || tr->src[0] != cc || (tr->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        raw_tr < 0 || ggml_node_get_use_count(gf, raw_tr) != 1) {
        return false;
    }
    if (ct->type != GGML_TYPE_F32 || ct->ne[0] != 3 + T || ct->ne[1] != C || ct->ne[2] != 1 || ct->ne[3] != 1 ||
        !ggml_is_contiguous(ct) || !ggml_metal_fusion_is_private(ct, gf, node_idxs[idx + 3])) {
        return false;
    }

    const ggml_tensor * cw = cv->src[1];
    if (cv->src[0] != ct || cw->type != GGML_TYPE_F32 || cw->ne[0] != 4 || cw->ne[1] != C ||
        cw->ne[2] != 1 || cw->ne[3] != 1 || !ggml_is_contiguous(cw) || cw->view_offs % 16 != 0) {
        return false;
    }
    if (cv->type != GGML_TYPE_F32 || cv->ne[0] != C || cv->ne[1] != T || cv->ne[2] != 1 || cv->ne[3] != 1 ||
        !ggml_is_contiguous(cv) || !ggml_metal_fusion_is_private(cv, gf, node_idxs[idx + 4])) {
        return false;
    }
    if (si->src[0] != cv || si->src[1] || si->type != GGML_TYPE_F32 || !ggml_are_same_shape(si, cv) || !ggml_is_contiguous(si)) {
        return false;
    }

    const int64_t H_k = rq->ne[1];
    const auto check_head = [&](const ggml_tensor * rn, const ggml_tensor * sc, size_t offs, int raw_rn) {
        const ggml_tensor * hv = rn->src[0];
        if (hv->op != GGML_OP_VIEW || hv->view_src != si || hv->view_offs != offs || hv->type != GGML_TYPE_F32 ||
            hv->ne[0] != D || hv->ne[1] != H_k || hv->ne[2] != T || hv->ne[3] != 1 ||
            hv->nb[0] != sizeof(float) || hv->nb[1] != D*sizeof(float) || hv->nb[2] != C*sizeof(float)) {
            return false;
        }
        if (rn->type != GGML_TYPE_F32 || !ggml_are_same_shape(rn, hv) || !ggml_metal_fusion_is_private(rn, gf, raw_rn)) {
            return false;
        }
        if (sc->src[0] != rn || sc->type != GGML_TYPE_F32 || !ggml_are_same_shape(sc, rn) || !ggml_is_contiguous(sc) ||
            sc->view_offs % 16 != 0 || sc->nb[1] % 16 != 0 || sc->nb[2] % 16 != 0 ||
            ggml_get_op_params_f32(sc, 1) != 0.0f) {
            return false;
        }
        return true;
    };

    if (H_k < 1 || 2*H_k*D > C ||
        !check_head(rq, sq, 0, node_idxs[idx + 6]) ||
        !check_head(rk, sk, H_k*D*sizeof(float), node_idxs[idx + 8])) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!hist->data || !win_cols->data || !x->data || !cw->data || !hist_dst->data || !si->data || !sq->data || !sk->data) {
            return false;
        }
        if (ggml_metal_fusion_overlap(hist_dst, hist) && hist_dst->data != hist->data) {
            return false;
        }
        for (const ggml_tensor * out : { hist_dst, si, sq, sk }) {
            for (const ggml_tensor * in : { win_cols, x, cw }) {
                if (ggml_metal_fusion_overlap(out, in)) {
                    return false;
                }
            }
        }
        for (const ggml_tensor * out : { si, sq, sk }) {
            if (ggml_metal_fusion_overlap(out, hist) || ggml_metal_fusion_overlap(out, hist_dst)) {
                return false;
            }
        }
        if (ggml_metal_fusion_overlap(si, sq) || ggml_metal_fusion_overlap(si, sk) || ggml_metal_fusion_overlap(sq, sk)) {
            return false;
        }
        ggml_metal_gdn_replay_log_once();
    }

    return true;
}

// nodes = add, softplus, mul, sigmoid (beta), gated_delta_net (replay), cpy (state), 4 x cpy (pk, pv, pg, pb),
//         rms_norm, mul, sigmoid|silu (z), mul; 1..8 tokens, 1 seq, S_v = 128
static bool ggml_metal_fusion_check_gdn_delta_replay(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (!ggml_metal_gdn_replay_enabled() || !ggml_metal_fusion_raw_span_matches(fusion, gf, node_idxs, idx)) {
        return false;
    }

    constexpr int64_t S = GGML_METAL_GDN_STEP_D;

    const ggml_tensor * ad     = nodes[0];
    const ggml_tensor * sp     = nodes[1];
    const ggml_tensor * mu     = nodes[2];
    const ggml_tensor * sg     = nodes[3];
    const ggml_tensor * gdn    = nodes[4];
    const ggml_tensor * cpy_s  = nodes[5];
    const ggml_tensor * cpy_pk = nodes[6];
    const ggml_tensor * cpy_pv = nodes[7];
    const ggml_tensor * cpy_pg = nodes[8];
    const ggml_tensor * cpy_pb = nodes[9];
    const ggml_tensor * rn     = nodes[10];
    const ggml_tensor * m1     = nodes[11];
    const ggml_tensor * sz     = nodes[12];
    const ggml_tensor * m2     = nodes[13];

    if (ad->op != GGML_OP_ADD || sp->op != GGML_OP_UNARY || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS ||
        mu->op != GGML_OP_MUL || !ggml_metal_fusion_is_sigmoid(sg) || gdn->op != GGML_OP_GATED_DELTA_NET ||
        cpy_s->op != GGML_OP_CPY || cpy_pk->op != GGML_OP_CPY || cpy_pv->op != GGML_OP_CPY ||
        cpy_pg->op != GGML_OP_CPY || cpy_pb->op != GGML_OP_CPY ||
        rn->op != GGML_OP_RMS_NORM || m1->op != GGML_OP_MUL || sz->op != GGML_OP_UNARY ||
        (ggml_get_unary_op(sz) != GGML_UNARY_OP_SIGMOID && ggml_get_unary_op(sz) != GGML_UNARY_OP_SILU) ||
        m2->op != GGML_OP_MUL) {
        return false;
    }

    const ggml_tensor * q     = gdn->src[0];
    const ggml_tensor * k     = gdn->src[1];
    const ggml_tensor * v     = gdn->src[2];
    const ggml_tensor * g     = gdn->src[3];
    const ggml_tensor * b     = gdn->src[4];
    const ggml_tensor * s     = gdn->src[5];
    const ggml_tensor * pk    = gdn->src[6];
    const ggml_tensor * pv    = gdn->src[7];
    const ggml_tensor * pgb   = gdn->src[8];
    const ggml_tensor * rep_n = gdn->src[9];

    if (!pk || !pv || !pgb || !rep_n) {
        return false;
    }
    for (int i = 10; i < GGML_MAX_SRC; ++i) {
        if (gdn->src[i]) {
            return false;
        }
    }

    const int64_t H      = v->ne[1];
    const int64_t H_k    = q->ne[1];
    const int64_t T      = v->ne[2];
    const int64_t K      = ggml_get_op_params_i32(gdn, 0);
    const int64_t n_pend = ggml_get_op_params_i32(gdn, 1);

    if (K != 1 || H < 1 || H_k < 1 || H % H_k != 0 || T < 1 || T > GGML_METAL_GDN_REPLAY_MAX_T || n_pend < 2) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 ||
        pk->type != GGML_TYPE_F32 || pv->type != GGML_TYPE_F32 || pgb->type != GGML_TYPE_F32 || rep_n->type != GGML_TYPE_I32) {
        return false;
    }
    if (v->ne[0] != S || v->ne[3] != 1 || v->nb[0] != sizeof(float) ||
        q->ne[0] != S || q->ne[2] != T || q->ne[3] != 1 || q->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(q, k) || k->nb[0] != sizeof(float)) {
        return false;
    }
    if (s->ne[0] != S || s->ne[1] != S || s->ne[2] != H || s->ne[3] != 1 || !ggml_is_contiguous(s)) {
        return false;
    }
    if (pk->ne[0] != S || pk->ne[1] != H_k || pk->ne[2] != n_pend || pk->ne[3] != 1 || pk->nb[0] != sizeof(float) ||
        pv->ne[0] != S || pv->ne[1] != H   || pv->ne[2] != n_pend || pv->ne[3] != 1 || pv->nb[0] != sizeof(float) ||
        pgb->ne[0] != 1 || pgb->ne[1] != H || pgb->ne[2] != 2*n_pend || pgb->ne[3] != 1 || pgb->nb[0] != sizeof(float) ||
        ggml_nelements(rep_n) != 1 || rep_n->nb[0] != sizeof(int32_t)) {
        return false;
    }

    // Gate chain: ad (alpha + dt) -> sp (softplus) -> mu (* a) -> reshape g; sg (sigmoid(beta)) == b
    const ggml_tensor * al = ad->src[0];
    const ggml_tensor * dt = ad->src[1];
    const ggml_tensor * a  = mu->src[1];
    const ggml_tensor * be = sg->src[0];

    if (al->type != GGML_TYPE_F32 || dt->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || be->type != GGML_TYPE_F32 ||
        al->ne[0] != H || al->ne[1] != T || al->ne[2] != 1 || al->ne[3] != 1 ||
        ggml_nelements(dt) != H || !ggml_is_contiguous(dt) ||
        ggml_nelements(a)  != H || !ggml_is_contiguous(a)  ||
        !ggml_are_same_shape(ad, al) || !ggml_is_contiguous(ad) || !ggml_metal_fusion_is_private(ad, gf, node_idxs[idx + 0]) ||
        sp->src[0] != ad || !ggml_are_same_shape(sp, ad) || !ggml_metal_fusion_is_private(sp, gf, node_idxs[idx + 1]) ||
        mu->src[0] != sp || !ggml_are_same_shape(mu, sp) || !ggml_is_contiguous(mu) || mu->type != GGML_TYPE_F32 ||
        (mu->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    if (ggml_nelements(be) != H*T ||
        !((be->ne[0] == 1 && be->ne[1] == H && be->ne[2] == T && be->ne[3] == 1) ||
          (be->ne[0] == H && be->ne[1] == T && be->ne[2] == 1 && be->ne[3] == 1)) ||
        b != sg || !ggml_are_same_shape(sg, be) || !ggml_is_contiguous(sg) || sg->type != GGML_TYPE_F32 ||
        (sg->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_metal_fusion_is_private_n(sg, gf, node_idxs[idx + 3], 2)) {
        return false;
    }

    const int raw_g = ggml_metal_fusion_find_raw_node(gf, g, node_idxs[idx + 2], node_idxs[idx + 4]);
    if (g == mu || g->op != GGML_OP_RESHAPE || g->src[0] != mu ||
        g->ne[0] != 1 || g->ne[1] != H || g->ne[2] != T || g->ne[3] != 1 ||
        (g->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_metal_fusion_is_private(mu, gf, node_idxs[idx + 2]) ||
        raw_g < 0 || ggml_node_get_use_count(gf, raw_g) != 2) {
        return false;
    }

    // State cache store
    if (gdn->type != GGML_TYPE_F32 || gdn->ne[0] != S*H || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        !ggml_metal_fusion_is_private_n(gdn, gf, node_idxs[idx + 4], 2)) {
        return false;
    }
    const size_t        tail_off  = ggml_row_size(GGML_TYPE_F32, S*H*T);
    const ggml_tensor * new_state = cpy_s->src[0];
    const ggml_tensor * state_dst = cpy_s->src[1];
    const int           raw_ns    = ggml_metal_fusion_find_raw_node(gf, new_state, node_idxs[idx + 4], node_idxs[idx + 5]);
    if (new_state->op != GGML_OP_VIEW || new_state->view_src != gdn || new_state->view_offs != tail_off ||
        !ggml_is_contiguous(new_state) || (new_state->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        raw_ns < 0 || ggml_node_get_use_count(gf, raw_ns) != 1 ||
        state_dst->type != GGML_TYPE_F32 || ggml_nelements(state_dst) != S*S*H || !ggml_is_contiguous(state_dst) ||
        (cpy_s->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(gf, node_idxs[idx + 5]) != 0) {
        return false;
    }

    // Pending input stores (k, v, g, b)
    const int64_t n_st = std::min<int64_t>(T, n_pend);
    const auto check_store = [&](const ggml_tensor * cpy, const ggml_tensor * x_src, int64_t d0, int64_t d1, int cpy_j) {
        const ggml_tensor * x_st = cpy->src[0];
        const ggml_tensor * dst  = cpy->src[1];
        const int raw_xst = ggml_metal_fusion_find_raw_node(gf, x_st, node_idxs[idx + cpy_j - 1], node_idxs[idx + cpy_j]);
        if (x_st->op != GGML_OP_VIEW || x_st->src[0] != x_src || x_st->view_offs != x_src->view_offs ||
            x_st->ne[0] != d0 || x_st->ne[1] != d1 || x_st->ne[2] != n_st || x_st->ne[3] != 1 ||
            x_st->nb[0] != sizeof(float) || x_st->nb[1] != x_src->nb[1] || x_st->nb[2] != x_src->nb[2] ||
            (x_st->flags & GGML_TENSOR_FLAG_OUTPUT) || raw_xst < 0 || ggml_node_get_use_count(gf, raw_xst) != 1) {
            return false;
        }
        if (dst->type != GGML_TYPE_F32 || cpy->type != GGML_TYPE_F32 ||
            dst->ne[0] != d0 || dst->ne[1] != d1 || dst->ne[2] != n_st || dst->ne[3] != 1 ||
            dst->nb[0] != sizeof(float) ||
            (cpy->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(gf, node_idxs[idx + cpy_j]) != 0) {
            return false;
        }
        return true;
    };

    if (!check_store(cpy_pk, k, S, H_k, 6) ||
        !check_store(cpy_pv, v, S, H,   7) ||
        !check_store(cpy_pg, g, 1, H,   8) ||
        !check_store(cpy_pb, b, 1, H,   9)) {
        return false;
    }

    // Trailing gated RMSNorm: rms_norm(at) * w * (sigmoid|silu)(z)
    const ggml_tensor * at = rn->src[0];
    const int raw_at = ggml_metal_fusion_find_raw_node(gf, at, node_idxs[idx + 9], node_idxs[idx + 10]);
    if (at->op != GGML_OP_VIEW || at->view_src != gdn || at->view_offs != 0 ||
        at->ne[0] != S || at->ne[1] != H || at->ne[2] != T || at->ne[3] != 1 ||
        at->nb[0] != sizeof(float) || at->nb[1] != S*sizeof(float) || at->nb[2] != S*H*sizeof(float) ||
        (at->flags & GGML_TENSOR_FLAG_OUTPUT) || raw_at < 0 || ggml_node_get_use_count(gf, raw_at) != 1) {
        return false;
    }
    if (rn->type != GGML_TYPE_F32 || !ggml_are_same_shape(rn, at) || !ggml_metal_fusion_is_private(rn, gf, node_idxs[idx + 10])) {
        return false;
    }
    if (m1->src[0] != rn && m1->src[1] != rn) {
        return false;
    }
    const ggml_tensor * w = m1->src[0] == rn ? m1->src[1] : m1->src[0];
    if (w->type != GGML_TYPE_F32 || w->ne[0] != S || ggml_nelements(w) != S || !ggml_is_contiguous(w) || w->view_offs % 16 != 0 ||
        m1->type != GGML_TYPE_F32 || !ggml_are_same_shape(m1, rn) || !ggml_metal_fusion_is_private(m1, gf, node_idxs[idx + 11])) {
        return false;
    }
    const ggml_tensor * z = sz->src[0];
    if (z->type != GGML_TYPE_F32 || !ggml_are_same_shape(z, rn) || z->nb[0] != sizeof(float) ||
        z->view_offs % 16 != 0 || z->nb[1] % 16 != 0 || z->nb[2] % 16 != 0 ||
        sz->type != GGML_TYPE_F32 || !ggml_are_same_shape(sz, z) || !ggml_metal_fusion_is_private(sz, gf, node_idxs[idx + 12])) {
        return false;
    }
    if (!((m2->src[0] == m1 && m2->src[1] == sz) || (m2->src[0] == sz && m2->src[1] == m1)) ||
        m2->type != GGML_TYPE_F32 || !ggml_are_same_shape(m2, rn) || !ggml_is_contiguous(m2) ||
        m2->view_offs % 16 != 0 || m2->nb[1] % 16 != 0 || m2->nb[2] % 16 != 0) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_tensor * dst_pk = cpy_pk->src[1];
        const ggml_tensor * dst_pv = cpy_pv->src[1];
        const ggml_tensor * dst_pg = cpy_pg->src[1];
        const ggml_tensor * dst_pb = cpy_pb->src[1];

        for (const ggml_tensor * p : { al, dt, a, be, q, k, v, s, pk, pv, pgb, rep_n, w, z, state_dst, dst_pk, dst_pv, dst_pg, dst_pb, m2 }) {
            if (!p->data) {
                return false;
            }
        }
        if (!ggml_metal_fusion_same_or_disjoint(state_dst, s)) {
            return false;
        }
        if (ggml_metal_fusion_overlap(dst_pk, pk) &&
            !(dst_pk->data == pk->data && dst_pk->nb[1] == pk->nb[1] && dst_pk->nb[2] == pk->nb[2])) {
            return false;
        }
        if (ggml_metal_fusion_overlap(dst_pv, pv) &&
            !(dst_pv->data == pv->data && dst_pv->nb[1] == pv->nb[1] && dst_pv->nb[2] == pv->nb[2])) {
            return false;
        }
        if (ggml_metal_fusion_overlap(dst_pg, pgb) &&
            !(dst_pg->data == pgb->data && dst_pg->nb[1] == pgb->nb[1] && dst_pg->nb[2] == pgb->nb[2])) {
            return false;
        }
        if (ggml_metal_fusion_overlap(dst_pb, pgb) &&
            !((const char *) dst_pb->data == (const char *) pgb->data + (size_t) n_pend*pgb->nb[2] &&
              dst_pb->nb[1] == pgb->nb[1] && dst_pb->nb[2] == pgb->nb[2])) {
            return false;
        }

        const ggml_tensor * outs[] = { state_dst, dst_pk, dst_pv, dst_pg, dst_pb, m2 };
        for (const ggml_tensor * out : outs) {
            for (const ggml_tensor * in : { al, dt, a, be, q, k, v, rep_n, w, z }) {
                if (ggml_metal_fusion_overlap(out, in)) {
                    return false;
                }
            }
            if (out != state_dst && ggml_metal_fusion_overlap(out, s)) {
                return false;
            }
            if (out != dst_pk && ggml_metal_fusion_overlap(out, pk)) {
                return false;
            }
            if (out != dst_pv && ggml_metal_fusion_overlap(out, pv)) {
                return false;
            }
            if (out != dst_pg && out != dst_pb && ggml_metal_fusion_overlap(out, pgb)) {
                return false;
            }
            for (const ggml_tensor * other : outs) {
                if (other != out && ggml_metal_fusion_overlap(out, other)) {
                    return false;
                }
            }
        }
        ggml_metal_gdn_replay_log_once();
    }

    return true;
}

// MUL + SIN + SQR + MUL|DIV + ADD (snake activation)
static bool ggml_metal_fusion_check_snake(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * mul0     = nodes[0];
    const ggml_tensor * sin_node = nodes[1];
    const ggml_tensor * sqr      = nodes[2];
    const ggml_tensor * mul1     = nodes[3];
    const ggml_tensor * add      = nodes[4];

    // x carries the full activation shape, a is the broadcast operand
    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

    // mul1 reads sqr and inv_b in either operand order
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    // x + sin(a*x)^2 / b
    if (mul1->op == GGML_OP_DIV && mul1->src[0] != sqr) {
        return false;
    }

    // closure check: the trailing add reads the same x as the leading mul
    const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

    // x is in the supported whitelist and every chain intermediate shares x's type.
    // a and inv_b bind as device const float * in the kernel, so they stay F32.
    const bool types_ok =
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
        (a->type    == GGML_TYPE_F32) && (inv_b->type    == GGML_TYPE_F32) &&
        (mul0->type == x->type)       && (sin_node->type == x->type) &&
        (sqr->type  == x->type)       && (mul1->type     == x->type) &&
        (add->type  == x->type);

    // a / inv_b collapse to [1, C, 1, 1] for x = [T, C] or to [C, 1, 1, 1] for x = [C, T], x and add stay 2D
    const bool shape_ok = ggml_are_same_shape(a, inv_b) &&
        ((a->ne[0] == 1 && a->ne[1] == x->ne[1]) || (a->ne[0] == x->ne[0] && a->ne[1] == 1));
    const bool dim_ok =
        (x->ne[2]     == 1) && (x->ne[3]     == 1) &&
        (add->ne[2]   == 1) && (add->ne[3]   == 1) &&
        (a->ne[2]     == 1) && (a->ne[3]     == 1) &&
        (inv_b->ne[2] == 1) && (inv_b->ne[3] == 1);

    // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
    const bool contig_ok =
        ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

    return types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x;
}

#define GGML_METAL_TOPK_MOE_MAX_EXPERTS 1024

static const std::vector<ggml_op> ops_topk_moe = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sp = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sp_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sig = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sig_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static bool ggml_metal_fusion_check_topk_moe(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_ASSERT(fusion->ops.size() >= 3);
    GGML_UNUSED(nodes);

    const int n_ops = (int) fusion->ops.size();

    bool with_norm = false;
    for (int j = 0; j < n_ops; ++j) {
        with_norm |= fusion->ops[j] == GGML_OP_SUM_ROWS;
    }
    const bool with_scale = fusion->ops[n_ops - 1] == GGML_OP_SCALE;

    // the fusion table operates on the non-empty node sequence; the raw graph also
    // contains the RESHAPE/VIEW nodes that the fused kernel elides.
    const std::vector<ggml_op> & ops_all = fusion->ops_all;

    const int raw_start = node_idxs[idx];
    int       raw_end   = node_idxs[idx + n_ops - 1];

    // the norm variant ends with a RESHAPE that the non-empty sequence filters out;
    // include it so the output use-count check sees the real final routing tensor
    if (with_norm && !with_scale) {
        if (raw_end + 1 >= gf->n_nodes) {
            return false;
        }
        const ggml_tensor * trailing_reshape = gf->nodes[raw_end + 1];
        if (trailing_reshape->op != GGML_OP_RESHAPE || trailing_reshape->src[0] != gf->nodes[raw_end]) {
            return false;
        }
        raw_end++;
    }

    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) ops_all.size()) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * first = gf->nodes[raw_start];
    const ggml_tensor * out   = gf->nodes[raw_end];

    // the unary chains start at the sigmoid or the softplus node and rank biased scores
    const bool with_unary = first->op == GGML_OP_UNARY;
    const bool with_sp    = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SOFTPLUS;
    const bool with_sig   = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SIGMOID;

    if (with_unary && !with_sp && !with_sig) {
        return false;
    }

    const ggml_tensor * probs;          // the scoring output
    const ggml_tensor * scores;         // the node the argsort ranks (adds the bias for the unary chains)
    const ggml_tensor * probs_reshaped;
    const ggml_tensor * argsort;
    const ggml_tensor * ids;
    const ggml_tensor * get_rows;
    const ggml_tensor * logits = first->src[0];
    int ids_off;

    if (with_unary) {
        // the softplus chains add a SQRT node, the sigmoid chains start at the sigmoid node
        const int base = with_sp ? 1 : 0;

        probs          = gf->nodes[raw_start + base + 0];
        probs_reshaped = gf->nodes[raw_start + base + 1];
        scores         = gf->nodes[raw_start + base + 2];
        argsort        = gf->nodes[raw_start + base + 3];
        ids            = gf->nodes[raw_start + base + 4];
        get_rows       = gf->nodes[raw_start + base + 5];
        ids_off        = base + 4;

        if (scores->op != GGML_OP_ADD || scores->src[0] != probs ||
            (with_sp && (probs->op != GGML_OP_SQRT || probs->src[0] != first))) {
            return false;
        }

        // the selection bias is a per-expert vector shared by all rows
        const ggml_tensor * bias = scores->src[1];
        if (bias->type != GGML_TYPE_F32 || scores->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
            bias->ne[0] != probs->ne[0] || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
            return false;
        }
    } else {
        probs          = first;
        scores         = first;
        probs_reshaped = gf->nodes[raw_start + 1];
        argsort        = gf->nodes[raw_start + 2];
        ids            = gf->nodes[raw_start + 3];
        get_rows       = gf->nodes[raw_start + 4];
        ids_off        = 3;

        // the fused kernel implements plain softmax only
        float scale    = 1.0f;
        float max_bias = 0.0f;
        memcpy(&scale,    ((const int32_t *) first->op_params) + 0, sizeof(scale));
        memcpy(&max_bias, ((const int32_t *) first->op_params) + 1, sizeof(max_bias));
        if (scale != 1.0f || max_bias != 0.0f || first->src[1] || first->src[2]) {
            return false;
        }
    }

    if (logits->type != GGML_TYPE_F32 || probs->type != GGML_TYPE_F32 ||
        out->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert ||
        n_expert > GGML_METAL_TOPK_MOE_MAX_EXPERTS || n_expert_used > GGML_METAL_TOPK_MOE_MAX_EXPERTS) {
        return false;
    }

    if (logits->ne[2] != 1 || logits->ne[3] != 1 ||
        ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        out->ne[0] != 1 || out->ne[1] != n_expert_used || out->ne[2] != n_tokens || out->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(out) ||
        ids->nb[0] != ggml_type_size(GGML_TYPE_I32) ||
        ids->nb[1] != ggml_type_size(GGML_TYPE_I32) * n_expert) {
        return false;
    }

    // the top-k gathers the unbiased scores, the argsort ranks the biased ones
    if (probs_reshaped->src[0] != probs || argsort->src[0] != scores ||
        ids->src[0] != argsort || get_rows->src[0] != probs_reshaped || get_rows->src[1] != ids) {
        return false;
    }

    if (with_norm) {
        const int norm_off = with_unary ? 6 + (with_sp ? 1 : 0) : 5;

        const ggml_tensor * weights_reshaped = gf->nodes[raw_start + norm_off + 0];
        const ggml_tensor * sum_rows         = gf->nodes[raw_start + norm_off + 1];
        const ggml_tensor * denom            = gf->nodes[raw_start + norm_off + 2];
        const ggml_tensor * div              = gf->nodes[raw_start + norm_off + 3];
        const ggml_tensor * out_reshaped     = gf->nodes[raw_start + norm_off + 4];

        if (weights_reshaped->src[0] != get_rows || sum_rows->src[0] != weights_reshaped ||
            denom->src[0] != sum_rows || div->src[0] != weights_reshaped || div->src[1] != denom ||
            out_reshaped->src[0] != div) {
            return false;
        }

        // the kernel applies the sum adjustment as a lower clamp or an additive bias, never a scale
        if (denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) != 1.0f) {
            return false;
        }

        if (with_scale && out->src[0] != out_reshaped) {
            return false;
        }
    } else if (with_scale && out->src[0] != get_rows) {
        return false;
    }

    const int outputs[2] = { raw_start + ids_off, raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!logits->data || !out->data || !ids->data) {
            return false;
        }
    }

    return true;
}

#define GGML_METAL_MOE_REDUCE_MAX_EXPERTS 8

struct ggml_metal_moe_reduce_match {
    const ggml_tensor * experts;
    const ggml_tensor * weights;
    const ggml_tensor * dst;
    int node_count;
};

static bool ggml_metal_fusion_match_moe_reduce(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops_all,
        ggml_metal_moe_reduce_match * match) {
    if (match == nullptr || node_idx < 0 || node_idx + (int) ops_all.size() > gf->n_nodes) {
        return false;
    }

    const ggml_tensor * mul = gf->nodes[node_idx];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32) {
        return false;
    }

    // MUL, then one VIEW per expert, then one ADD per additional expert
    const int raw_count     = (int) ops_all.size();
    const int n_expert_used = raw_count / 2;

    if (n_expert_used < 2 || n_expert_used > GGML_METAL_MOE_REDUCE_MAX_EXPERTS ||
        raw_count != 2 * n_expert_used) {
        return false;
    }

    int n_views = 0;
    while (node_idx + 1 + n_views < gf->n_nodes &&
           gf->nodes[node_idx + 1 + n_views]->op == GGML_OP_VIEW) {
        n_views++;
    }

    if (n_views != n_expert_used) {
        return false;
    }

    for (int i = n_expert_used + 1; i < raw_count; ++i) {
        if (gf->nodes[node_idx + i]->op != GGML_OP_ADD) {
            return false;
        }
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = node_idx + i;
        if (gf->nodes[node_idx + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    const ggml_tensor * dst     = gf->nodes[node_idx + raw_count - 1];

    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = experts->ne[0];
    const int64_t n_tokens = experts->ne[2];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_embd <= 0 || experts->ne[1] != n_expert_used || experts->ne[3] != 1 ||
        weights->ne[0] != 1 || weights->ne[1] != n_expert_used || weights->ne[2] != n_tokens || weights->ne[3] != 1 ||
        dst->ne[0] != n_embd || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }

    for (int i = 1; i <= n_expert_used; ++i) {
        const ggml_tensor * view = gf->nodes[node_idx + i];
        if (view->view_src != mul || view->src[0] != mul ||
            view->view_offs != (size_t) (i - 1) * mul->nb[1] ||
            view->ne[0] != n_embd || view->ne[1] != n_tokens ||
            view->nb[1] != mul->nb[2]) {
            return false;
        }
    }

    const ggml_tensor * prev_add = nullptr;
    for (int j = 1; j < n_expert_used; ++j) {
        const ggml_tensor * add = gf->nodes[node_idx + n_expert_used + j];
        const ggml_tensor * rhs = gf->nodes[node_idx + j + 1];
        const ggml_tensor * lhs = j == 1 ? gf->nodes[node_idx + 1] : prev_add;
        if (add->src[0] != lhs || add->src[1] != rhs) {
            return false;
        }
        prev_add = add;
    }

    const int outputs[1] = { node_idx + raw_count - 1 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 1)) {
        return false;
    }

    match->experts    = experts;
    match->weights    = weights;
    match->dst        = dst;
    match->node_count = raw_count;
    return true;
}

static bool ggml_metal_fusion_check_moe_reduce(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(nodes);

    ggml_metal_moe_reduce_match match;
    if (!ggml_metal_fusion_match_moe_reduce(gf, node_idxs[idx], fusion->ops_all, &match)) {
        return false;
    }

    if ((int) fusion->ops.size() != match.experts->ne[1]) {
        return false;
    }

    const int raw_end = node_idxs[idx] + match.node_count - 1;
    if (node_idxs[idx + (int) fusion->ops.size() - 1] != raw_end) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!match.experts->data || !match.weights->data || !match.dst->data) {
            return false;
        }

        // the fused kernel reads experts and weights while writing dst, so dst must not overlap either input
        if (ggml_metal_fusion_overlap(match.dst, match.experts) || ggml_metal_fusion_overlap(match.dst, match.weights)) {
            return false;
        }
    }

    return true;
}

// true if t is or views a tensor in a buffer marked as weights, such as a bias; the model loader marks its buffers before
// any graph is optimized, and tensors in unmarked or not yet allocated buffers count as non-weights in both phases
static bool ggml_metal_tensor_is_weight(const struct ggml_tensor * t) {
    const ggml_tensor * base = t->view_src != NULL ? t->view_src : t;

    return base->buffer != NULL && ggml_backend_buffer_get_usage(base->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_operand(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    if (add->op != GGML_OP_ADD || (add->src[0] == mm) == (add->src[1] == mm)) {
        return NULL;
    }

    const ggml_tensor * other = add->src[0] == mm ? add->src[1] : add->src[0];

    const bool ok = other->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && !ggml_metal_tensor_is_weight(other);

    return ok ? other : NULL;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_residual(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    const ggml_tensor * res = ggml_metal_mul_mat_add_operand(mm, add);

    const bool ok = res != NULL && ggml_are_same_shape(res, mm) &&
        ggml_is_contiguous(res) && ggml_is_contiguous(mm) && ggml_is_contiguous(add);

    return ok ? res : NULL;
}

// MUL_MAT + ADD of an f32 non-weight: the reorder packs it without reading row counts, so ubatch sizes share one order;
// the encoder fuses only a same-shape residual in the few-row MMA store, which the sum may overlap only in place
static bool ggml_metal_fusion_check_mul_mat_add(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(fusion);

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * add = nodes[1];

    if (ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }

    if (ggml_metal_mul_mat_add_operand(mm, add) == nullptr ||
        !ggml_metal_op_mul_mat_may_use_mma(mm)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    const ggml_tensor * res = ggml_metal_mul_mat_add_residual(mm, add);

    if (res == nullptr || !ggml_metal_op_mul_mat_use_mma(mm)) {
        return false;
    }

    return !ggml_metal_fusion_overlap(add, mm->src[0]) && !ggml_metal_fusion_overlap(add, mm->src[1]) &&
        (add->data == res->data || !ggml_metal_fusion_overlap(add, res));
}

// ---- patterns ------------------------------------------------------------

static const std::vector<ggml_op> ops_norm_mul         = { GGML_OP_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_norm_mul_add     = { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_norm_scale       = { GGML_OP_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_rms_norm_mul     = { GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_rms_norm_mul_add = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_rms_norm_scale   = { GGML_OP_RMS_NORM, GGML_OP_SCALE };

static const std::vector<ggml_op> ops_add_2 = { GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_3 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_4 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_5 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_6 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_7 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_snake     = { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_snake_div = { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_DIV, GGML_OP_ADD };

static const std::vector<ggml_op> ops_gdn_cache = { GGML_OP_GATED_DELTA_NET, GGML_OP_CPY };

static const std::vector<ggml_op> ops_ssm_conv_silu = { GGML_OP_SSM_CONV, GGML_OP_UNARY };

static const std::vector<ggml_op> ops_situ = {
    GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
};
static const std::vector<ggml_op> ops_moe_reduce_2 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_3 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_4 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_5 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_6 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_7 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_8 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};

static const std::vector<ggml_op> ops_mul_mat_add = { GGML_OP_MUL_MAT, GGML_OP_ADD };

static const std::vector<ggml_op> ops_mul_mv_scale_silu = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_hc_post_norm_mul  = { GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_hc_tail_attn      = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_conv_rows         = { GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_conv_rows_cont    = { GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_norm_mul_sigmul    = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_norm_mul_sigmul_1v = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_hc_branch         = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL,
                                                            GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PRE };
static const std::vector<ggml_op> ops_gdn_conv_step     = { GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                            GGML_OP_SSM_CONV, GGML_OP_UNARY,
                                                            GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE,
                                                            GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_gdn_delta_step    = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_UNARY,
                                                            GGML_OP_RESHAPE, GGML_OP_GATED_DELTA_NET, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                            GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_gdn_delta_step_1v = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_UNARY,
                                                            GGML_OP_RESHAPE, GGML_OP_GATED_DELTA_NET, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                            GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL };

// raw sequences, views included, so that ggml_metal_fusion_add_alloc_deps covers them exactly
static const std::vector<ggml_op> ops_qsa_topk_gr       = { GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_FILL, GGML_OP_LIGHTNING_INDEXER, GGML_OP_TOP_K,
                                                            GGML_OP_TOP_K_MASK };
static const std::vector<ggml_op> ops_qsa_topk_fl       = { GGML_OP_FILL, GGML_OP_LIGHTNING_INDEXER, GGML_OP_TOP_K, GGML_OP_TOP_K_MASK };
static const std::vector<ggml_op> ops_qsa_topk_li       = { GGML_OP_LIGHTNING_INDEXER, GGML_OP_TOP_K, GGML_OP_TOP_K_MASK };
static const std::vector<ggml_op> ops_qsa_topk          = { GGML_OP_TOP_K, GGML_OP_TOP_K_MASK };

static const std::vector<ggml_op> ops_gdn_conv_replay     = { GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
                                                              GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
                                                              GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE,
                                                              GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_gdn_delta_replay    = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_UNARY,
                                                              GGML_OP_GATED_DELTA_NET, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                              GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                              GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                              GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                              GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                              GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_gdn_delta_replay_1v = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_UNARY,
                                                              GGML_OP_GATED_DELTA_NET, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                              GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                              GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                              GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                              GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                              GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_gdn_delta_replay_1r = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_UNARY,
                                                              GGML_OP_GATED_DELTA_NET, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                              GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                              GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                              GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                              GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                              GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_MUL };

static constexpr bool qwen4exp_only = true;

static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {
    { GGML_METAL_FUSION_NORM_MUL,     ops_norm_mul,         {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_norm_mul_add,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_norm_scale,       {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL,     ops_rms_norm_mul,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_rms_norm_mul_add, {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_rms_norm_scale,   {}, false, ggml_metal_fusion_check_norm },

    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_2, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_3, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_4, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_5, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_6, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_7, {}, false, ggml_metal_fusion_check_add_chain },

    { GGML_METAL_FUSION_SNAKE, ops_snake,     {}, false, ggml_metal_fusion_check_snake },
    { GGML_METAL_FUSION_SNAKE, ops_snake_div, {}, false, ggml_metal_fusion_check_snake },

    { GGML_METAL_FUSION_GDN_CACHE, ops_gdn_cache, {}, true, ggml_metal_fusion_check_gdn_cache },

    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe,                     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_scale,               {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm,                {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale,          {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_bias,           {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale_bias,     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp,                  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_scale,            {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm,             {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale,       {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_bias,        {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale_bias,  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig,                 {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_scale,           {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm,            {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale,      {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_bias,       {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale_bias, {2}, true, ggml_metal_fusion_check_topk_moe },

    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_2, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_3, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_4, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_5, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_6, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_7, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_8, {}, true, ggml_metal_fusion_check_moe_reduce },

    { GGML_METAL_FUSION_SITU, ops_situ, {}, true, ggml_metal_fusion_check_situ },
    { GGML_METAL_FUSION_SSM_CONV_SILU, ops_ssm_conv_silu, {}, false, ggml_metal_fusion_check_ssm_conv_silu },
    { GGML_METAL_FUSION_GDN_CONV_REPLAY,  ops_gdn_conv_replay,     {2, 5, 7},       true, ggml_metal_fusion_check_gdn_conv_replay,  qwen4exp_only },
    { GGML_METAL_FUSION_GDN_DELTA_REPLAY, ops_gdn_delta_replay,    {5, 6, 7, 8, 9}, true, ggml_metal_fusion_check_gdn_delta_replay, qwen4exp_only },
    { GGML_METAL_FUSION_GDN_DELTA_REPLAY, ops_gdn_delta_replay_1v, {5, 6, 7, 8, 9}, true, ggml_metal_fusion_check_gdn_delta_replay, qwen4exp_only },
    { GGML_METAL_FUSION_GDN_DELTA_REPLAY, ops_gdn_delta_replay_1r, {5, 6, 7, 8, 9}, true, ggml_metal_fusion_check_gdn_delta_replay, qwen4exp_only },

    { GGML_METAL_FUSION_MUL_MAT_ADD, ops_mul_mat_add, {}, false, ggml_metal_fusion_check_mul_mat_add },

    { GGML_METAL_FUSION_MUL_MV_SCALE_SILU, ops_mul_mv_scale_silu, {1}, true, ggml_metal_fusion_check_mul_mv_scale_silu, qwen4exp_only },
    { GGML_METAL_FUSION_HC_POST_NORM_MUL,  ops_hc_post_norm_mul,  {0}, true, ggml_metal_fusion_check_hc_post_norm_mul, qwen4exp_only },
    { GGML_METAL_FUSION_HC_TAIL_ATTN,      ops_hc_tail_attn,      {2}, true, ggml_metal_fusion_check_hc_tail_attn, qwen4exp_only },
    { GGML_METAL_FUSION_HC_BRANCH,         ops_hc_branch,         {2, 6}, true, ggml_metal_fusion_check_hc_branch, qwen4exp_only },
    { GGML_METAL_FUSION_CONV_ROWS,         ops_conv_rows,         {1},    true, ggml_metal_fusion_check_conv_rows, qwen4exp_only },
    { GGML_METAL_FUSION_CONV_ROWS_CONT,    ops_conv_rows_cont,    {},     true, ggml_metal_fusion_check_conv_rows_cont, qwen4exp_only },
    { GGML_METAL_FUSION_NORM_MUL_SIGMUL,   ops_norm_mul_sigmul,    {},  true, ggml_metal_fusion_check_norm_mul_sigmul, qwen4exp_only },
    { GGML_METAL_FUSION_NORM_MUL_SIGMUL,   ops_norm_mul_sigmul_1v, {},  true, ggml_metal_fusion_check_norm_mul_sigmul, qwen4exp_only, true },
    { GGML_METAL_FUSION_GDN_CONV_STEP,     ops_gdn_conv_step,      {1, 3, 5},    true, ggml_metal_fusion_check_gdn_conv_step, qwen4exp_only },
    { GGML_METAL_FUSION_GDN_DELTA_STEP,    ops_gdn_delta_step,     {2, 3, 4, 5}, true, ggml_metal_fusion_check_gdn_delta_step, qwen4exp_only },
    { GGML_METAL_FUSION_GDN_DELTA_STEP,    ops_gdn_delta_step_1v,  {2, 3, 4, 5}, true, ggml_metal_fusion_check_gdn_delta_step, qwen4exp_only, true },

    { GGML_METAL_FUSION_QSA_TOPK,          ops_qsa_topk_gr,       {2},    true, ggml_metal_fusion_check_qsa_topk, qwen4exp_only },
    { GGML_METAL_FUSION_QSA_TOPK,          ops_qsa_topk_fl,       {1},    true, ggml_metal_fusion_check_qsa_topk, qwen4exp_only },
    { GGML_METAL_FUSION_QSA_TOPK,          ops_qsa_topk_li,       {0},    true, ggml_metal_fusion_check_qsa_topk, qwen4exp_only },
    { GGML_METAL_FUSION_QSA_TOPK,          ops_qsa_topk,          {},     true, ggml_metal_fusion_check_qsa_topk, qwen4exp_only },
};

// ---- alloc deps -----------------------------------------------------------

static bool ggml_metal_fusion_match_raw_pattern(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops) {
    if (node_idx < 0 || node_idx + (int) ops.size() > gf->n_nodes) {
        return false;
    }

    for (int i = 0; i < (int) ops.size(); ++i) {
        if (gf->nodes[node_idx + i]->op != ops[i]) {
            return false;
        }
    }

    return true;
}

static void ggml_metal_fusion_add_pattern_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf,
        const ggml_metal_fusion * fusion,
        int node_idx) {
    const int last_node = node_idx + (int) fusion->ops_all.size() - 1;

    // keep all external inputs alive until the fused output
    std::set<ggml_tensor *> seen;
    for (int j = 0; j < (int) fusion->ops_all.size(); ++j) {
        ggml_tensor * node = gf->nodes[node_idx + j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor * src = node->src[s];
            if (src && seen.insert(src).second) {
                add_alloc_dep(user_data, src, gf->nodes[last_node]);
            }
        }
        seen.insert(node);
    }

    if (ggml_metal_fusion_wide_enabled() && !fusion->outs.empty()) {
        int non_empty_idx = 0;
        for (int j = 0; j < (int) fusion->ops_all.size(); ++j) {
            ggml_tensor * node = gf->nodes[node_idx + j];
            if (!ggml_op_is_empty(node->op)) {
                if (node_idx + j < last_node &&
                    std::find(fusion->outs.begin(), fusion->outs.end(), non_empty_idx) != fusion->outs.end()) {
                    add_alloc_dep(user_data, node, gf->nodes[last_node]);
                }
                non_empty_idx++;
            }
        }
    }
}

// HC_BRANCH writes the scaled rows, the silu rows and the mixed rows while their sources are still read, and it keeps the weights
// in the memory of the up product from the down product on: the sources and the down product must live that long
static bool ggml_metal_fusion_add_hc_branch_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf, int i, int * i_last) {
    int n = 0;
    int idxs[16];
    for (int j = i; j < gf->n_nodes && n < (int) ops_hc_branch.size(); ++j) {
        if (ggml_op_is_empty(gf->nodes[j]->op)) {
            continue;
        }
        if (gf->nodes[j]->op != ops_hc_branch[n]) {
            return false;
        }
        idxs[n++] = j;
    }
    if (n < (int) ops_hc_branch.size()) {
        return false;
    }

    ggml_tensor * const sg  = gf->nodes[idxs[0]];
    ggml_tensor * const hp  = gf->nodes[idxs[2]];
    ggml_tensor * const mul = gf->nodes[idxs[4]];
    ggml_tensor * const mm  = gf->nodes[idxs[5]];
    ggml_tensor * const si  = gf->nodes[idxs[7]];
    ggml_tensor * const up  = gf->nodes[idxs[8]];
    ggml_tensor * const pre = gf->nodes[idxs[9]];

    if (pre->ne[1] < ggml_metal_hc_branch_min_rows()) {
        return false;
    }

    add_alloc_dep(user_data, sg->src[0], mul);
    add_alloc_dep(user_data, hp->src[0], mul);
    add_alloc_dep(user_data, hp->src[1], mul);
    add_alloc_dep(user_data, mm,         up);
    add_alloc_dep(user_data, si,         pre);

    *i_last = idxs[9];

    return true;
}

void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf) {
    const bool qwen4exp = ggml_metal_fusion_graph_is_qwen4exp(gf);
    const bool wide     = ggml_metal_fusion_wide_enabled();

    const bool hc_branch = qwen4exp && ggml_metal_hc_branch_min_rows() > 0;

    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_metal_fusion * best = nullptr;
        int best_raw = 0;

        if (hc_branch && gf->nodes[i]->op == GGML_OP_UNARY) {
            int i_last = i;
            if (ggml_metal_fusion_add_hc_branch_deps(user_data, add_alloc_dep, gf, i, &i_last)) {
                i = i_last;
                continue;
            }
        }

        for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
            if ((fusion.qwen4exp && !qwen4exp) || (fusion.wide_only && !wide) || (fusion.id == GGML_METAL_FUSION_SITU && !ggml_metal_fusion_situ_enabled())) {
                continue;
            }
            if ((int) fusion.ops_all.size() <= best_raw || fusion.id == GGML_METAL_FUSION_HC_BRANCH ||
                ((fusion.id == GGML_METAL_FUSION_CONV_ROWS || fusion.id == GGML_METAL_FUSION_CONV_ROWS_CONT) &&
                 (ggml_metal_conv_rows_min() == 0 || gf->nodes[i]->ne[0] - 3 < ggml_metal_conv_rows_min()))) {
                continue;
            }
            if (ggml_metal_fusion_match_raw_pattern(gf, i, fusion.ops_all)) {
                best = &fusion;
                best_raw = (int) fusion.ops_all.size();
            }
        }

        if (best) {
            ggml_metal_fusion_add_pattern_alloc_deps(user_data, add_alloc_dep, gf, best, i);
            i += best_raw - 1;
        }
    }
}

// ---- shared fusion info ---------------------------------------------------

static std::string ggml_metal_fusion_label(const ggml_metal_fusion * fusion) {
    GGML_ASSERT(fusion != nullptr);

    std::string label;
    for (int j = 0; j < (int) fusion->ops.size(); j++) {
        if (j > 0) {
            label += '+';
        }
        label += ggml_op_name(fusion->ops[j]);
    }
    return label;
}

struct ggml_metal_fusion_info {
    std::vector<std::string> labels;
    std::vector<uint64_t>    counts;
    bool enabled;
    bool stats;
    bool labels_set;
    int  debug;
};

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug) {
    ggml_metal_fusion_info * finfo = new ggml_metal_fusion_info;
    finfo->enabled    = enabled;
    finfo->stats      = debug > 0;
    finfo->labels_set = false;
    finfo->debug      = debug;

    if (finfo->stats) {
        ggml_metal_fusion_info_labels_init(finfo);
    }

    return finfo;
}

void ggml_metal_fusion_info_free(ggml_metal_fusion_info * finfo) {
    delete finfo;
}

bool ggml_metal_fusion_info_enabled(const ggml_metal_fusion_info * finfo) {
    return finfo->enabled;
}

bool ggml_metal_fusion_info_stats(const ggml_metal_fusion_info * finfo) {
    return finfo->stats;
}

int ggml_metal_fusion_info_debug(const ggml_metal_fusion_info * finfo) {
    return finfo->debug;
}

int ggml_metal_fusion_info_n_fusions(const ggml_metal_fusion_info * finfo) {
    return (int) finfo->labels.size();
}

const char * ggml_metal_fusion_info_label(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->labels.size());
    return finfo->labels[idx].c_str();
}

uint64_t ggml_metal_fusion_info_count(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->counts.size());
    return finfo->counts[idx];
}

void ggml_metal_fusion_info_count_fusion(ggml_metal_fusion_info * finfo, const ggml_metal_fusion * fusion) {
    if (!finfo->stats || fusion == nullptr) {
        return;
    }

    const ptrdiff_t idx = fusion - ggml_metal_fusions.data();
    if (idx >= 0 && idx < (ptrdiff_t) finfo->counts.size()) {
        finfo->counts[idx]++;
    }
}

void ggml_metal_fusion_info_set_enabled(ggml_metal_fusion_info * finfo, bool enabled) {
    finfo->enabled = enabled;
}

void ggml_metal_fusion_info_labels_init(ggml_metal_fusion_info * finfo) {
    if (finfo->labels_set) {
        return;
    }

    finfo->labels.clear();
    finfo->counts.assign(ggml_metal_fusions.size(), 0);
    finfo->labels.reserve(ggml_metal_fusions.size());

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        finfo->labels.emplace_back(ggml_metal_fusion_label(&fusion));
    }

    finfo->labels_set = true;
}

void ggml_metal_fusion_info_stats_init(ggml_metal_fusion_info * finfo) {
    finfo->stats = true;
    ggml_metal_fusion_info_labels_init(finfo);
}

void ggml_metal_fusion_info_stats_reset(ggml_metal_fusion_info * finfo) {
    std::fill(finfo->counts.begin(), finfo->counts.end(), 0);
}

int ggml_metal_fusion_info_stats_get(const ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n) {
    const int n_fusions = (int) finfo->labels.size();

    if (labels == nullptr) {
        return n_fusions;
    }

    const int n_fill = std::min(n, n_fusions);
    for (int i = 0; i < n_fill; i++) {
        labels[i] = finfo->labels[i].c_str();
        if (counts != nullptr) {
            counts[i] = finfo->counts[i];
        }
    }

    return n_fill;
}

// ---- memory-range checks -------------------------------------------------

// reject fusions where an external source overlaps any fused output. the fused
// kernels elide intermediate nodes, so only sources that are not part of the
// fused subgraph can cause read/write races with the output.
static bool ggml_metal_fusion_check_memory_ranges(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        int                            node_count) {
    // some fused kernels write through a tensor that also appears as a source (e.g. the gdn
    // cache cpy), so a source that is the same memory as the output is not an external read
    // source
    auto same_memory = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (a->data && b->data && a->data == b->data) {
            return true;
        }
        for (const ggml_tensor * v = a; v; v = v->view_src) {
            if (v == b) {
                return true;
            }
        }
        for (const ggml_tensor * v = b; v; v = v->view_src) {
            if (v == a) {
                return true;
            }
        }
        if (a->op == GGML_OP_CPY || b->op == GGML_OP_CPY) {
            const ggml_tensor * ra = a;
            while (ra->view_src) {
                ra = ra->view_src;
            }
            const ggml_tensor * rb = b;
            while (rb->view_src) {
                rb = rb->view_src;
            }
            if (ra == rb) {
                return true;
            }
        }
        return false;
    };

    auto nodes_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a || !b || !a->data || !b->data || !a->buffer || !b->buffer) {
            return false;
        }

        if (a->buffer != b->buffer) {
            return false;
        }

        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        return (b_start <= a_start && a_start < b_end) ||
               (a_start <= b_start && b_start < a_end);
    };

    auto is_intermediate = [](const ggml_tensor * src, const ggml_tensor * const * nodes, int j) {
        for (int k = 0; k < j; ++k) {
            if (src == nodes[k]) {
                return true;
            }
            for (const ggml_tensor * view_src = src->view_src; view_src; view_src = view_src->view_src) {
                if (view_src == nodes[k]) {
                    return true;
                }
            }
        }
        return false;
    };

    auto check_dst = [&](const ggml_tensor * dst) {
        for (int j = 0; j < node_count; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = nodes[j]->src[s];
                if (!src || src->op == GGML_OP_NONE || same_memory(src, dst)) {
                    continue;
                }

                if (nodes_overlap(dst, src) && !is_intermediate(src, nodes, j)) {
                    return false;
                }
            }
        }
        return true;
    };

    if (!check_dst(nodes[node_count - 1])) {
        return false;
    }

    for (int offset : fusion->outs) {
        GGML_ASSERT(offset >= 0 && offset < node_count);
        if (!check_dst(nodes[offset])) {
            return false;
        }
    }

    return true;
}

// ---- queries -------------------------------------------------------------

// find the longest pattern matching the node sequence starting at idx
// (idx is a position in node_idxs, which maps to graph node indices)
const ggml_metal_fusion * ggml_metal_fusion_next(
        const ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out) {
    const ggml_metal_fusion * res = nullptr;
    int best = 1;

    const bool qwen4exp = ggml_metal_fusion_graph_is_qwen4exp(gf);
    const bool wide     = ggml_metal_fusion_wide_enabled();

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        if ((fusion.qwen4exp && !qwen4exp) || (fusion.wide_only && !wide) || (fusion.id == GGML_METAL_FUSION_SITU && !ggml_metal_fusion_situ_enabled())) {
            continue;
        }

        const int n_ops = (int) fusion.ops.size();

        // only look for a longer match than the current best
        if (n_ops <= best) {
            continue;
        }
        if (idx + n_ops > n_idxs) {
            continue;
        }

        const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];

        // the op sequence must match exactly
        bool ok = true;
        for (int j = 0; j < n_ops; j++) {
            nodes[j] = gf->nodes[node_idxs[idx + j]];
            if (nodes[j]->op != fusion.ops[j]) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }

        if (!fusion.unsafe) {
            // common element-wise chain constraints: each node reads the previous one,
            // and all nodes have the same shape
            for (int j = 1; j < n_ops && ok; j++) {
                if (nodes[j]->src[0] != nodes[j - 1] && nodes[j]->src[1] != nodes[j - 1]) {
                    ok = false;
                    break;
                }
                if (!ggml_are_same_shape(nodes[j], nodes[j - 1])) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }

            // primary output is the last node; additional outputs come from fusion.outs
            int outputs_buf[GGML_METAL_FUSION_MAX];
            outputs_buf[0] = node_idxs[idx + n_ops - 1];
            for (size_t i = 0; i < fusion.outs.size(); ++i) {
                const int out_offset = fusion.outs[i];
                GGML_ASSERT(out_offset >= 0 && out_offset < n_ops);
                outputs_buf[i + 1] = node_idxs[idx + out_offset];
            }

            const int n_outputs = 1 + (int) fusion.outs.size();

            // structural subgraph checks (op sequence, elidable uses, view containment)
            if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion.ops.data(), outputs_buf, n_outputs)) {
                continue;
            }
        }

        // pattern-specific checks (the sole validator for unsafe patterns)
        if (fusion.check && !fusion.check(&fusion, nodes, gf, node_idxs, idx, mode)) {
            continue;
        }

        // the compute phase has allocated tensors and can detect aliasing between
        // external sources and fused outputs; the optimizer phase cannot do this yet
        // HC_BRANCH: its first kernel has read the external sources before the others write, its check covers the rest
        if (mode == GGML_METAL_FUSION_FULL && fusion.id != GGML_METAL_FUSION_HC_BRANCH &&
                !ggml_metal_fusion_check_memory_ranges(&fusion, nodes, n_ops)) {
            continue;
        }

        best = n_ops;
        res = &fusion;
    }

    *n_out = best;

    return res;
}

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused, chaining patterns back-to-back. matching runs on the same filtered (view
// transparent) node sequence that the compute phase uses, so the returned count is the raw index
// span from idx to the last matched node (intermediate views are packed along).
int ggml_metal_fusion_max(const ggml_cgraph * gf, int idx) {
    // a view node cannot start a pattern - pack it alone
    if (ggml_op_is_empty(gf->nodes[idx]->op)) {
        return 1;
    }

    // collect the non-view node indices starting at idx; 0-element tensors are included so
    // that empty graphs pack like their non-empty counterparts (see ggml_metal_fusion_filter_ops)
    int idxs[GGML_METAL_FUSION_MAX];
    int n_idxs = 0;
    for (int i = idx; i < gf->n_nodes && n_idxs < GGML_METAL_FUSION_MAX; i++) {
        if (!ggml_op_is_empty(gf->nodes[i]->op)) {
            idxs[n_idxs++] = i;
        }
    }
    if (n_idxs == 0) {
        return 1;
    }

    int total = 0;
    int i_f = 0;

    while (i_f < n_idxs && total < GGML_METAL_FUSION_MAX) {
        int len = 1;
        const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs, n_idxs, i_f, GGML_METAL_FUSION_STRUCTURAL, &len);
        if (!fusion || total + len > GGML_METAL_FUSION_MAX) {
            break;
        }

        total += len;
        i_f += len;
    }

    if (i_f == 0) {
        return 1;
    }

    // map the matched non-empty nodes back to the raw index span (views are included)
    // the span may exceed GGML_METAL_FUSION_MAX: the delta step spans 18 raw nodes
    return idxs[i_f - 1] - idx + 1;
}
