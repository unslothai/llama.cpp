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
                                ggml_metal_fusion_mode       mode))
        : id(id),
          ops(ggml_metal_fusion_filter_ops(ops_all)),
          ops_all(ops_all),
          outs(outs),
          unsafe(unsafe),
          check(check) {
    }
};

ggml_metal_fusion_id ggml_metal_fusion_get_id(const ggml_metal_fusion * fusion) {
    return fusion->id;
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
// width, be contiguous rows, and the fused outputs must stay F32
static bool ggml_metal_fusion_check_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    GGML_ASSERT(fusion->ops.size() >= 2);

    if (fusion->id == GGML_METAL_FUSION_NORM_SCALE) {
        GGML_ASSERT(fusion->ops.size() == 2);

        const ggml_tensor * scale = nodes[1];
        if (scale->op != GGML_OP_SCALE || scale->src[0] != nodes[0] || scale->src[1] ||
            scale->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        // MUL/ADD are commutative, the previous node can be either operand
        const ggml_tensor * src = nodes[j]->src[0] == nodes[j - 1] ? nodes[j]->src[1] : nodes[j]->src[0];

        // the weight/bias must have the same row width as the norm input
        if (src->ne[0] != nodes[0]->ne[0]) {
            return false;
        }

        if (!ggml_is_contiguous_rows(src)) {
            return false;
        }

        if (nodes[j]->type != GGML_TYPE_F32) {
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

// Q8_0 MUL_MAT of one activation row + SCALE + silu of a leading view of the scaled rows (the qwen4exp hyper-connection
// down projection: lo = silu(view(scale(W x)))). the mat-vec epilogue writes the scaled rows (still read later through
// other views) and the silu rows, so neither the unscaled product nor the scaled one makes a round trip through memory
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

    // the plain one-row mat-vec path of a Q8_0 weight, no weight scale
    if (w->type != GGML_TYPE_Q8_0 || x->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
        x->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || w->ne[2] != 1 || w->ne[3] != 1 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }

    // the product is read only by the scale
    if ((mm->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_node_has_n_uses(gf, node_idxs[idx], 1)) {
        return false;
    }

    if (sc->src[0] != mm || sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) || !ggml_are_same_shape(sc, mm)) {
        return false;
    }

    // silu of rows [0, n) of the scaled vector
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
        // the kernel reads x while it writes both outputs
        if (ggml_metal_fusion_overlap(sc, x) || ggml_metal_fusion_overlap(un, x) || ggml_metal_fusion_overlap(un, sc)) {
            return false;
        }
    }

    return true;
}

// DSV4_HC_POST without comb, then the RMS_NORM + MUL of its output (the next sublayer's hyper-connection norm): one
// threadgroup per stream and token writes the new residual stream and its normalized copy. rn_idx: raw index of rn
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

    // the norm reads only this hc_post and is read only by the mul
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
        // every stream's threadgroup reads all of x, and the norm output must not land on the residual stream
        if (ggml_metal_fusion_overlap(hp, x) || ggml_metal_fusion_overlap(hp, post) || ggml_metal_fusion_overlap(mul, hp) ||
            ggml_metal_fusion_overlap(mul, x) || ggml_metal_fusion_overlap(mul, res) || ggml_metal_fusion_overlap(mul, post)) {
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

// an f32 intermediate node read only by the next node of the group (its result is never written)
static bool ggml_metal_fusion_is_private(const ggml_tensor * t, const ggml_cgraph * gf, int raw_idx) {
    return t->type == GGML_TYPE_F32 && !(t->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_has_n_uses(gf, raw_idx, 1);
}

static bool ggml_metal_fusion_is_sigmoid(const ggml_tensor * t) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SIGMOID;
}

// UNARY (sigmoid) + SCALE of the hc inject rows making the hc_post weights, then HC_POST_NORM_MUL:
// nodes[0..4] = sigmoid, scale, hc_post, rms_norm, mul; base is the position of nodes[0] in node_idxs
static bool ggml_metal_fusion_check_hc_tail_attn_at(
        const ggml_tensor * const * nodes,
        const ggml_cgraph         * gf,
        const int                 * node_idxs,
              int                   base,
              ggml_metal_fusion_mode mode) {
    const ggml_tensor * sg = nodes[0];
    const ggml_tensor * sc = nodes[1];
    const ggml_tensor * hp = nodes[2];

    if (!ggml_metal_fusion_is_sigmoid(sg) || sc->op != GGML_OP_SCALE || hp->op != GGML_OP_DSV4_HC_POST) {
        return false;
    }

    const ggml_tensor * inj = sg->src[0];

    if (inj->type != GGML_TYPE_F32 || inj->nb[0] != sizeof(float) || inj->ne[0] != hp->ne[1] || inj->ne[1] != hp->ne[2] ||
        inj->ne[2] != 1 || inj->ne[3] != 1 || !ggml_are_same_shape(sg, inj) ||
        !ggml_metal_fusion_is_private(sg, gf, node_idxs[base + 0])) {
        return false;
    }

    if (sc->src[0] != sg || !ggml_are_same_shape(sc, sg) || !ggml_metal_fusion_is_private(sc, gf, node_idxs[base + 1]) ||
        hp->src[2] != sc) {
        return false;
    }

    if (!ggml_metal_fusion_check_hc_post_norm_mul_nodes(hp, nodes[3], nodes[4], gf, node_idxs[base + 3], mode)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!inj->data || ggml_metal_fusion_overlap(hp, inj) || ggml_metal_fusion_overlap(nodes[4], inj)) {
            return false;
        }
    }

    return true;
}

static bool ggml_metal_fusion_check_hc_tail_attn(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    return ggml_metal_fusion_check_hc_tail_attn_at(nodes, gf, node_idxs, idx, mode);
}

// the FFN sublayer tail: block = a + b*sigmoid(g) (routed experts + gated shared expert), then HC_TAIL_ATTN of it
// nodes = sigmoid(g), mul, add, sigmoid(inject), scale, hc_post, rms_norm, mul
static bool ggml_metal_fusion_check_hc_tail_ffn(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * sg = nodes[0];
    const ggml_tensor * mu = nodes[1];
    const ggml_tensor * ad = nodes[2];
    const ggml_tensor * hp = nodes[5];

    if (!ggml_metal_fusion_is_sigmoid(sg) || mu->op != GGML_OP_MUL || ad->op != GGML_OP_ADD || hp->op != GGML_OP_DSV4_HC_POST) {
        return false;
    }

    const ggml_tensor * g = sg->src[0];
    if (g->type != GGML_TYPE_F32 || g->ne[0] != 1 || g->ne[1] != hp->ne[2] || g->ne[2] != 1 || g->ne[3] != 1 ||
        !ggml_are_same_shape(sg, g) || !ggml_metal_fusion_is_private(sg, gf, node_idxs[idx + 0])) {
        return false;
    }

    if ((mu->src[0] == sg) == (mu->src[1] == sg)) {
        return false;
    }
    const ggml_tensor * b = mu->src[0] == sg ? mu->src[1] : mu->src[0];
    if (b->type != GGML_TYPE_F32 || b->nb[0] != sizeof(float) || b->ne[0] != hp->ne[0] || b->ne[1] != hp->ne[2] ||
        b->ne[2] != 1 || b->ne[3] != 1 || !ggml_are_same_shape(mu, b) || !ggml_metal_fusion_is_private(mu, gf, node_idxs[idx + 1])) {
        return false;
    }

    if ((ad->src[0] == mu) == (ad->src[1] == mu)) {
        return false;
    }
    const ggml_tensor * a = ad->src[0] == mu ? ad->src[1] : ad->src[0];
    if (a->type != GGML_TYPE_F32 || a->nb[0] != sizeof(float) || !ggml_are_same_shape(a, b) || !ggml_are_same_shape(ad, b) ||
        !ggml_metal_fusion_is_private(ad, gf, node_idxs[idx + 2]) || hp->src[0] != ad) {
        return false;
    }

    if (!ggml_metal_fusion_check_hc_tail_attn_at(nodes + 3, gf, node_idxs, idx + 3, mode)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_tensor * mul = nodes[7];
        if (!a->data || !b->data || !g->data) {
            return false;
        }
        for (const ggml_tensor * in : { a, b, g }) {
            if (ggml_metal_fusion_overlap(hp, in) || ggml_metal_fusion_overlap(mul, in)) {
                return false;
            }
        }
    }

    return true;
}

// RMS_NORM + MUL by one weight row + MUL by sigmoid(z) of the same shape (the linear-attention gated norm)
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

    if (rn->op != GGML_OP_RMS_NORM || m1->op != GGML_OP_MUL || !ggml_metal_fusion_is_sigmoid(sg) || m2->op != GGML_OP_MUL) {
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

// ADD (alpha + dt) + UNARY (softplus) + MUL (by a), then the UNARY (sigmoid) of the beta view: the qwen4exp linear
// attention decay and beta of one token, one small kernel with two outputs
static bool ggml_metal_fusion_check_gdn_gates(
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

    // beta: n elements along one dim (ne[0] == n, or [1, n] as the graph builds it)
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

// MUL_MAT_ID (gate) + MUL_MAT_ID (up), either order, + GLU (swiglu, split): the routed experts' gate and up mat-vecs
// read the same activations with the same ids, one kernel runs both and writes the swiglu (K-quant mat-vec path only)
static bool ggml_metal_fusion_check_moe_gu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * glu = nodes[2];
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[1] == nullptr ||
        ggml_get_op_params_i32(glu, 1) != 0 || glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu)) {
        return false;
    }

    const ggml_tensor * g = glu->src[0];
    const ggml_tensor * u = glu->src[1];
    if (!((g == nodes[0] && u == nodes[1]) || (g == nodes[1] && u == nodes[0]))) {
        return false;
    }

    for (const ggml_tensor * t : { g, u }) {
        if (t->op != GGML_OP_MUL_MAT_ID || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
            ggml_get_src_scale(t, 0) != nullptr || ggml_metal_op_mul_mat_id_use_mm(t, true)) {
            return false;
        }
    }
    if (!ggml_metal_fusion_is_private(nodes[0], gf, node_idxs[idx + 0]) || !ggml_metal_fusion_is_private(nodes[1], gf, node_idxs[idx + 1])) {
        return false;
    }

    const ggml_tensor * wg = g->src[0];
    const ggml_tensor * wu = u->src[0];
    if (wg->type != wu->type || (wg->type != GGML_TYPE_Q4_K && wg->type != GGML_TYPE_Q5_K) ||
        !ggml_are_same_shape(wg, wu) || wg->nb[1] != wu->nb[1] || wg->nb[2] != wu->nb[2] || wg->ne[3] != 1) {
        return false;
    }
    if (g->src[1] != u->src[1] || g->src[2] != u->src[2] || g->src[1]->type != GGML_TYPE_F32 || g->src[1]->ne[3] != 1) {
        return false;
    }
    if (!ggml_are_same_shape(glu, g) || !ggml_are_same_shape(g, u)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!glu->data || !g->src[1]->data || !g->src[2]->data) {
            return false;
        }
        if (ggml_metal_fusion_overlap(glu, g->src[1]) || ggml_metal_fusion_overlap(glu, g->src[2])) {
            return false;
        }
    }

    return true;
}

// ADD x N: each ADD reads the previous ADD as src0, and all addends must share layout and buffer
// true if t is r or a contiguous view of the start of r with rows of the same size (a reshape)
static bool ggml_metal_fusion_is_reshape_of(const ggml_tensor * t, const ggml_tensor * r) {
    if (t == r) {
        return true;
    }
    return t->view_src == r && t->view_offs == 0 && ggml_is_contiguous(t) && ggml_is_contiguous(r) &&
           ggml_nelements(t) == ggml_nelements(r) && t->type == r->type;
}

// the use count of the view node v that lies between the raw graph indices i0 and i1, -1 if not found
static int ggml_metal_fusion_view_uses(const ggml_cgraph * gf, const ggml_tensor * v, int i0, int i1) {
    for (int i = i0 + 1; i < i1; ++i) {
        if (gf->nodes[i] == v) {
            return ggml_node_get_use_count(gf, i);
        }
    }
    return -1;
}

static bool ggml_metal_fusion_is_index(const ggml_tensor * t, int64_t n) {
    return (t->type == GGML_TYPE_I64 || t->type == GGML_TYPE_I32) && t->ne[0] == n && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
}

// a SET_ROWS (src[0] the rows, src[1] the row indices, src[2] the destination) writing an f32/f16 cache from the f32
// rows src [n, n_rows]
static bool ggml_metal_fusion_check_set_rows_dst(const ggml_tensor * sr, const ggml_tensor * src) {
    const ggml_tensor * c = sr->src[2];

    return c != nullptr && (sr->type == GGML_TYPE_F16 || sr->type == GGML_TYPE_F32) && c->type == sr->type &&
           c->nb[0] == ggml_type_size(c->type) && sr->ne[0] == src->ne[0] && sr->ne[2] == 1 && sr->ne[3] == 1 &&
           ggml_metal_fusion_is_index(sr->src[1], src->ne[1]);
}

// RMS_NORM + MUL (one weight row) + ROPE (neox or multi-section, no freq factors) [+ SET_ROWS of the rotated rows, a view
// of all of them] [+ SET_ROWS of a second f32 source with the same row shape]: the qwen4exp attention / indexer q and k
// (with the k / v cache writes) of the QSA layers, one kernel per group; the rope output is always written
static bool ggml_metal_fusion_check_norm_rope(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int n_ops = (int) fusion->ops.size();

    const ggml_tensor * rn = nodes[0];
    const ggml_tensor * m1 = nodes[1];
    const ggml_tensor * rp = nodes[2];

    if (rn->op != GGML_OP_RMS_NORM || m1->op != GGML_OP_MUL || rp->op != GGML_OP_ROPE) {
        return false;
    }

    // norm input: float4 rows
    const ggml_tensor * x = rn->src[0];
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || rn->ne[0] % 4 != 0 || rn->ne[0] > 1024 ||
        x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || x->nb[3] % 16 != 0 || x->view_offs % 16 != 0 ||
        !ggml_are_same_shape(rn, x) || !ggml_metal_fusion_is_private(rn, gf, node_idxs[idx + 0])) {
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

    // rope of the MUL output or of a reshape of it read only by the rope, rows of the norm size
    const ggml_tensor * ri = rp->src[0];
    if (!ggml_metal_fusion_is_reshape_of(ri, m1) || rp->ne[0] != rn->ne[0]) {
        return false;
    }
    if (ri != m1 && ggml_metal_fusion_view_uses(gf, ri, node_idxs[idx + 1], node_idxs[idx + 2]) != 1) {
        return false;
    }

    const int32_t * rpar = (const int32_t *) rp->op_params;

    const int  rmode     = rpar[2];
    const bool is_neox   = rmode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope  = rmode & GGML_ROPE_TYPE_MROPE;
    const bool is_vision = rmode == GGML_ROPE_TYPE_VISION;
    const bool is_multi  = !is_neox && is_mrope && !is_vision;

    const int n_dims = rpar[1];
    const int n_offs = rpar[15];

    if (!(is_neox || is_multi) || rp->src[2] != nullptr || rp->type != GGML_TYPE_F32 || rp->view_src != nullptr ||
        !ggml_is_contiguous(rp) || ri->type != GGML_TYPE_F32 ||
        n_dims <= 0 || n_dims % 2 != 0 || n_offs < 0 || n_offs % 2 != 0 || n_offs + n_dims > rp->ne[0]) {
        return false;
    }

    const ggml_tensor * pos = rp->src[1];
    if (pos->type != GGML_TYPE_I32 || pos->ne[0] < rp->ne[2]*(is_multi ? 4 : 1)) {
        return false;
    }

    const ggml_tensor * srk = n_ops > 3 ? nodes[3] : nullptr;
    const ggml_tensor * srv = n_ops > 4 ? nodes[4] : nullptr;

    // SET_ROWS of [ne0*ne1, ne2] rows of the rope output
    const ggml_tensor * sk = nullptr;
    if (srk) {
        sk = srk->src[0];
        if (srk->op != GGML_OP_SET_ROWS || sk->view_src != rp || sk->view_offs != 0 || !ggml_is_contiguous(sk) ||
            sk->type != GGML_TYPE_F32 || rp->ne[3] != 1 ||
            sk->ne[0] != rp->ne[0]*rp->ne[1] || sk->ne[1] != rp->ne[2] || sk->ne[2] != 1 || sk->ne[3] != 1 ||
            !ggml_metal_fusion_check_set_rows_dst(srk, sk)) {
            return false;
        }
    }

    // SET_ROWS of an f32 source with the same rows (the v of the k rows), produced outside the group
    const ggml_tensor * vs = nullptr;
    if (srv) {
        vs = srv->src[0];
        const ggml_tensor * vr = vs->view_src ? vs->view_src : vs;
        if (srv->op != GGML_OP_SET_ROWS || vs->type != GGML_TYPE_F32 || vs->nb[0] != sizeof(float) ||
            vs->ne[0] != sk->ne[0] || vs->ne[1] != sk->ne[1] || vs->ne[2] != 1 || vs->ne[3] != 1 ||
            vr == rn || vr == m1 || vr == rp || vr == srk ||
            !ggml_metal_fusion_check_set_rows_dst(srv, vs)) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!x->data || !w->data || !pos->data || !rp->data) {
            return false;
        }
        if (ggml_metal_fusion_overlap(rp, x) || ggml_metal_fusion_overlap(rp, w) || ggml_metal_fusion_overlap(rp, pos)) {
            return false;
        }
        if (srk && (!srk->data || !srk->src[1]->data || ggml_metal_fusion_overlap(srk, x) || ggml_metal_fusion_overlap(srk, rp))) {
            return false;
        }
        if (srv && (!srv->data || !vs->data || !srv->src[1]->data || ggml_metal_fusion_overlap(srv, srk) ||
                    ggml_metal_fusion_overlap(srv, vs) || ggml_metal_fusion_overlap(srv, x) || ggml_metal_fusion_overlap(srv, rp) ||
                    ggml_metal_fusion_overlap(rp, vs) || ggml_metal_fusion_overlap(srk, vs))) {
            return false;
        }
    }

    return true;
}

// FLASH_ATTN_EXT + (RESHAPE of its output) + CONT of a view z shaped like the output + UNARY (sigmoid) + MUL of the two:
// the qwen4exp attention output gate, applied in the attention epilogue (the vec reduce, else a small gate kernel)
static bool ggml_metal_fusion_check_fa_gate(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * fa = nodes[0];
    const ggml_tensor * ct = nodes[1];
    const ggml_tensor * sg = nodes[2];
    const ggml_tensor * mu = nodes[3];

    if (fa->op != GGML_OP_FLASH_ATTN_EXT || ct->op != GGML_OP_CONT || !ggml_metal_fusion_is_sigmoid(sg) || mu->op != GGML_OP_MUL) {
        return false;
    }

    // the attention output is read only through one reshape by the MUL
    if (fa->type != GGML_TYPE_F32 || !ggml_is_contiguous(fa) || fa->ne[0] % 4 != 0 ||
        !ggml_node_has_n_uses(gf, node_idxs[idx + 0], 1)) {
        return false;
    }

    const ggml_tensor * fr = mu->src[0] == sg ? mu->src[1] : mu->src[0];
    if (!((mu->src[0] == sg) != (mu->src[1] == sg)) || !ggml_metal_fusion_is_reshape_of(fr, fa)) {
        return false;
    }

    // z: a strided view with the attention output shape, float4 rows
    const ggml_tensor * z = ct->src[0];
    if (z->type != GGML_TYPE_F32 || z->nb[0] != sizeof(float) || z->nb[1] % 16 != 0 || z->nb[2] % 16 != 0 || z->nb[3] % 16 != 0 ||
        z->view_offs % 16 != 0 ||
        !ggml_are_same_shape(z, fa) || ct->type != GGML_TYPE_F32 || !ggml_is_contiguous(ct) ||
        !ggml_metal_fusion_is_private(ct, gf, node_idxs[idx + 1])) {
        return false;
    }
    const ggml_tensor * zr = z->view_src ? z->view_src : z;
    if (zr == fa) {
        return false;
    }

    if (sg->src[0] != ct || !ggml_are_same_shape(sg, ct) || !ggml_metal_fusion_is_private(sg, gf, node_idxs[idx + 2])) {
        return false;
    }

    if (mu->type != GGML_TYPE_F32 || !ggml_is_contiguous(mu) || !ggml_are_same_shape(mu, sg) || !ggml_are_same_shape(fr, mu)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!z->data || !mu->data || !fa->data) {
            return false;
        }
        if (ggml_metal_fusion_overlap(mu, z)) {
            return false;
        }
        // float4 loads of z
        ggml_backend_buffer_t bz = z->view_src ? z->view_src->buffer : z->buffer;
        if (ggml_metal_buffer_get_id((ggml_metal_buffer_t) bz->context, z).offs % 16 != 0) {
            return false;
        }
    }

    return true;
}

// every view of r between the raw graph indices i0 and i1 is read once (by the next view or node of a fused chain)
static bool ggml_metal_fusion_views_private(const ggml_cgraph * gf, const ggml_tensor * r, int i0, int i1) {
    for (int i = i0 + 1; i < i1; ++i) {
        const ggml_tensor * v = gf->nodes[i];
        if (ggml_op_is_empty(v->op) && v->view_src == r && ggml_node_get_use_count(gf, i) != 1) {
            return false;
        }
    }
    return true;
}

// [[GET_ROWS (the indexer keys by cell) +] FILL (the head weights) +] [LIGHTNING_INDEXER +] TOP_K + TOP_K_MASK with the
// scores of the picks: the QSA block selection; the top-k indices are never written, the picks are selected and masked
// by one kernel per row, the indexer reads the constant head weight instead of the filled tensor and gathers its keys
// from the cache rows instead of the GET_ROWS copy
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

    // the mask depends on the set of picks only: every pick taken needs no selection; a subset is selected as the
    // radix TOP_K selects it (keys, threshold, ties by the lowest index), so only where TOP_K takes its radix path (the
    // bitonic path keeps the ties in the order of its sorting network)
    if (tk->ne[0] < sc->ne[0] && !ggml_metal_op_top_k_use_radix(tk)) {
        return false;
    }

    // the indices are read only by the mask, which also reads the scores
    if (tm->src[1] != tk || tm->src[2] != sc || tk->type != GGML_TYPE_I32 ||
        !ggml_node_has_n_uses(gf, node_idxs[idx + n_ops - 2], 1)) {
        return false;
    }

    // contiguous rows of scores, one row of picks per mask row; picks are blocks or cells
    if (sc->type != GGML_TYPE_F32 || sc->nb[0] != sizeof(float) || sc->ne[0] > 16384 ||
        tm->ne[1] != sc->ne[1] || tm->ne[2] != sc->ne[2] || tm->ne[3] != sc->ne[3] ||
        (tm->type != GGML_TYPE_F16 && tm->type != GGML_TYPE_F32) || tm->nb[0] != ggml_type_size(tm->type)) {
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
            // the head weights: one filled f32 tensor read only by the indexer
            if (fl->op != GGML_OP_FILL || li->src[2] != fl || fl->type != GGML_TYPE_F32 ||
                !ggml_metal_fusion_is_private(fl, gf, node_idxs[idx + n_ops - 4])) {
                return false;
            }
        }
        if (gr) {
            // the keys: f16 / f32 rows of a 2D cache view gathered by an i32 cell list, read by the indexer through one
            // reshape (the f16 -> f32 -> half round trip of the copy is exact)
            const ggml_tensor * kc = gr->src[0];
            const ggml_tensor * ci = gr->src[1];
            const ggml_tensor * k  = li->src[1];
            if (gr->op != GGML_OP_GET_ROWS || (kc->type != GGML_TYPE_F16 && kc->type != GGML_TYPE_F32) ||
                kc->nb[0] != ggml_type_size(kc->type) || kc->ne[2] != 1 || kc->ne[3] != 1 ||
                ci->type != GGML_TYPE_I32 || ci->nb[0] != sizeof(int32_t) || ci->ne[1] != 1 || ci->ne[2] != 1 || ci->ne[3] != 1 ||
                gr->type != GGML_TYPE_F32 || !ggml_metal_fusion_is_private(gr, gf, node_idxs[idx + 0]) ||
                !ggml_metal_fusion_is_reshape_of(k, gr) || k == gr || k->ne[3] != 1 ||
                !ggml_metal_fusion_views_private(gf, gr, node_idxs[idx + 0], node_idxs[idx + 2])) {
                return false;
            }
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!sc->data || !tm->data || !tm->src[0]->data || (gr && (!gr->src[0]->data || !gr->src[1]->data))) {
            return false;
        }
        if (ggml_metal_fusion_overlap(tm, sc) || ggml_metal_fusion_overlap(tm, tm->src[0])) {
            return false;
        }
    }

    return true;
}

// FILL + CONCAT (dim 0, one side the filled block) + SET_ROWS of the concat rows (through views read once): the qwen4exp
// indexer raw keys written with a zero pooled half into the indexer cache, one kernel
static bool ggml_metal_fusion_check_cat_set_rows(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * fl = nodes[0];
    const ggml_tensor * cc = nodes[1];
    const ggml_tensor * sr = nodes[2];

    if (fl->op != GGML_OP_FILL || cc->op != GGML_OP_CONCAT || sr->op != GGML_OP_SET_ROWS) {
        return false;
    }

    if (fl->type != GGML_TYPE_F32 || !ggml_metal_fusion_is_private(fl, gf, node_idxs[idx + 0]) ||
        ggml_get_op_params_i32(cc, 0) != 0 || (cc->src[0] == fl) == (cc->src[1] == fl)) {
        return false;
    }

    const ggml_tensor * kr = cc->src[0] == fl ? cc->src[1] : cc->src[0];

    if (kr->type != GGML_TYPE_F32 || kr->nb[0] != sizeof(float) || kr->ne[2] != 1 || kr->ne[3] != 1 ||
        cc->type != GGML_TYPE_F32 || cc->ne[2] != 1 || cc->ne[3] != 1 || !ggml_is_contiguous(cc) ||
        !ggml_metal_fusion_is_private(cc, gf, node_idxs[idx + 1])) {
        return false;
    }

    const ggml_tensor * s = sr->src[0];
    if (s->view_src != cc || s->view_offs != 0 || !ggml_is_contiguous(s) || s->ne[0] != cc->ne[0] || s->ne[1] != cc->ne[1] ||
        s->ne[2] != 1 || s->ne[3] != 1 || !ggml_metal_fusion_views_private(gf, cc, node_idxs[idx + 1], node_idxs[idx + 2]) ||
        !ggml_metal_fusion_check_set_rows_dst(sr, s)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!kr->data || !sr->data || !sr->src[1]->data) {
            return false;
        }
        if (ggml_metal_fusion_overlap(sr, kr)) {
            return false;
        }
    }

    return true;
}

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

// head size of the linear-attention step kernels (kernel_gdn_conv_step_f32, kernel_gdn_delta_step_f32_*)
static constexpr int64_t GGML_METAL_GDN_STEP_D = 128;

// a node read only by the given number of nodes, never a graph output (and not a view)
static bool ggml_metal_fusion_is_private_n(const ggml_tensor * t, const ggml_cgraph * gf, int raw_idx, int n_uses) {
    return t->type == GGML_TYPE_F32 && ggml_node_has_n_uses(gf, raw_idx, n_uses);
}

// the new state is written over the old one by the thread that read it: the destination must not overlap the
// source, or be exactly the same contiguous memory
static bool ggml_metal_fusion_same_or_disjoint(const ggml_tensor * dst, const ggml_tensor * src) {
    if (!ggml_metal_fusion_overlap(dst, src)) {
        return true;
    }
    return dst->data == src->data && ggml_is_contiguous(dst) && ggml_is_contiguous(src) && ggml_nbytes(dst) == ggml_nbytes(src);
}

// CONCAT (conv state, x^T) + CPY (the last 3 columns into the conv cache) + SSM_CONV + UNARY (silu) + RMS_NORM + SCALE
// of the q heads + RMS_NORM + SCALE of the k heads: the conv step of one token of the qwen4exp linear attention, one
// kernel (the concat, the conv and the norms are not written)
// nodes = concat, cpy, ssm_conv, silu, rms_norm (q), scale (q), rms_norm (k), scale (k)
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

    // concat along dim 0 of the conv state [3, C] and x^T [1, C]: one token, one sequence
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

    // cpy of the last 3 columns of the concat into a contiguous f32 view of the conv cache
    const ggml_tensor * tail = cpy->src[0];
    const ggml_tensor * cell = cpy->src[1];

    if (tail->op != GGML_OP_VIEW || tail->view_src != cc || tail->view_offs != sizeof(float) || tail->type != GGML_TYPE_F32 ||
        tail->ne[0] != 3 || tail->ne[1] != C || tail->ne[2] != 1 || tail->ne[3] != 1 ||
        tail->nb[0] != sizeof(float) || tail->nb[1] != cc->nb[1]) {
        return false;
    }
    if (cell->type != GGML_TYPE_F32 || cpy->type != GGML_TYPE_F32 || ggml_nelements(cell) != 3*C || !ggml_is_contiguous(cell)) {
        return false;
    }

    // ssm_conv with a contiguous [4, C] f32 kernel, one output column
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

    // q / k: [D, H_k] row views of the silu output at offs, rms_norm, then scale (no bias), contiguous output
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
        // the new conv state replaces the old one in place, or goes elsewhere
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

// GDN_GATES + GATED_DELTA_NET (one token, scalar gate, S_v = 128) + CPY of the new state into the cache (GDN_CACHE) +
// RMS_NORM * w * sigmoid(z) of the output (NORM_MUL_SIGMUL): the delta step of one token of the qwen4exp linear
// attention, one kernel with one threadgroup per head
// nodes = add, softplus, mul, sigmoid (beta), gated_delta_net, cpy, rms_norm, mul, sigmoid (z), mul
static bool ggml_metal_fusion_check_gdn_delta_step(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    constexpr int64_t S = GGML_METAL_GDN_STEP_D;

    if (!ggml_metal_fusion_check_gdn_gates(fusion, nodes, gf, node_idxs, idx, mode) ||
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

    // no replay of pending tokens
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

    // the gate and beta are the outputs of the fused gates, one value per head
    if ((g != mu && g->view_src != mu) || g->ne[0] != 1 || ggml_nelements(g) != H || nodes[0]->ne[0] != H) {
        return false;
    }
    if ((b != sg && b->view_src != sg) || b->ne[0] != 1 || ggml_nelements(b) != H) {
        return false;
    }

    // the state is a contiguous [S, S, H] tensor, the gdn output is read only by the state cpy and the norm
    if (s->ne[0] != S || s->ne[1] != S || s->ne[2] != H || s->ne[3] != 1 || !ggml_is_contiguous(s)) {
        return false;
    }
    if (gdn->ne[0] != S*H || ggml_node_get_use_count(gf, node_idxs[idx + 4]) != 2) {
        return false;
    }

    // the norm reads the attn output of this gdn, [S, H] rows from offset 0
    const ggml_tensor * at = rn->src[0];
    if (at->op != GGML_OP_VIEW || at->view_src != gdn || at->view_offs != 0 || at->ne[0] != S || at->ne[1] != H ||
        at->ne[2] != 1 || at->ne[3] != 1 || at->nb[1] != S*sizeof(float)) {
        return false;
    }

    // z and the output are read and written as float4 rows
    const ggml_tensor * z = nodes[8]->src[0];
    if (z->nb[1] % 16 != 0 || z->view_offs % 16 != 0 || m2->nb[1] % 16 != 0) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_tensor * cache = cpy->src[1];

        if (!q->data || !k->data || !v->data || !s->data || !gdn->data || !cache->data) {
            return false;
        }
        // the new state replaces the old one in place, or goes elsewhere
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

// MUL + SIN + SQR + MUL + ADD (snake activation)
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

    // a / inv_b collapse to [1, C, 1, 1], x and add stay 2D
    const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];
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
static const std::vector<ggml_op> ops_snake = { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD };

static const std::vector<ggml_op> ops_gdn_cache = { GGML_OP_GATED_DELTA_NET, GGML_OP_CPY };

static const std::vector<ggml_op> ops_ssm_conv_silu = { GGML_OP_SSM_CONV, GGML_OP_UNARY };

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
static const std::vector<ggml_op> ops_hc_tail_ffn       = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_SCALE,
                                                            GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_norm_mul_sigmul   = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_gdn_gates         = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_moe_gu            = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
static const std::vector<ggml_op> ops_gdn_conv_step     = { GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                            GGML_OP_SSM_CONV, GGML_OP_UNARY,
                                                            GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE,
                                                            GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_gdn_delta_step    = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_UNARY,
                                                            GGML_OP_RESHAPE, GGML_OP_GATED_DELTA_NET, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                                                            GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL };

// the raw sequences of the qwen4exp graph (the views keep the alloc deps of ggml_metal_fusion_add_alloc_deps exact)
static const std::vector<ggml_op> ops_norm_rope         = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
static const std::vector<ggml_op> ops_norm_rope_set     = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };
static const std::vector<ggml_op> ops_norm_rope_set2    = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS,
                                                            GGML_OP_VIEW, GGML_OP_SET_ROWS };
static const std::vector<ggml_op> ops_norm_rope_rs_set  = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_ROPE, GGML_OP_RESHAPE,
                                                            GGML_OP_VIEW, GGML_OP_SET_ROWS };
static const std::vector<ggml_op> ops_fa_gate           = { GGML_OP_FLASH_ATTN_EXT, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_UNARY,
                                                            GGML_OP_MUL };
static const std::vector<ggml_op> ops_qsa_topk_gr       = { GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_FILL, GGML_OP_LIGHTNING_INDEXER, GGML_OP_TOP_K,
                                                            GGML_OP_TOP_K_MASK };
static const std::vector<ggml_op> ops_qsa_topk_fl       = { GGML_OP_FILL, GGML_OP_LIGHTNING_INDEXER, GGML_OP_TOP_K, GGML_OP_TOP_K_MASK };
static const std::vector<ggml_op> ops_cat_set_rows      = { GGML_OP_FILL, GGML_OP_CONCAT, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };
static const std::vector<ggml_op> ops_qsa_topk_li       = { GGML_OP_LIGHTNING_INDEXER, GGML_OP_TOP_K, GGML_OP_TOP_K_MASK };
static const std::vector<ggml_op> ops_qsa_topk          = { GGML_OP_TOP_K, GGML_OP_TOP_K_MASK };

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

    { GGML_METAL_FUSION_SNAKE, ops_snake, {}, false, ggml_metal_fusion_check_snake },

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

    { GGML_METAL_FUSION_SSM_CONV_SILU, ops_ssm_conv_silu, {}, false, ggml_metal_fusion_check_ssm_conv_silu },

    { GGML_METAL_FUSION_MUL_MAT_ADD, ops_mul_mat_add, {}, false, ggml_metal_fusion_check_mul_mat_add },

    { GGML_METAL_FUSION_MUL_MV_SCALE_SILU, ops_mul_mv_scale_silu, {1}, true, ggml_metal_fusion_check_mul_mv_scale_silu },
    { GGML_METAL_FUSION_HC_POST_NORM_MUL,  ops_hc_post_norm_mul,  {0}, true, ggml_metal_fusion_check_hc_post_norm_mul },
    { GGML_METAL_FUSION_HC_TAIL_ATTN,      ops_hc_tail_attn,      {2}, true, ggml_metal_fusion_check_hc_tail_attn },
    { GGML_METAL_FUSION_HC_TAIL_FFN,       ops_hc_tail_ffn,       {5}, true, ggml_metal_fusion_check_hc_tail_ffn },
    { GGML_METAL_FUSION_NORM_MUL_SIGMUL,   ops_norm_mul_sigmul,   {},  true, ggml_metal_fusion_check_norm_mul_sigmul },
    { GGML_METAL_FUSION_GDN_GATES,         ops_gdn_gates,         {2}, true, ggml_metal_fusion_check_gdn_gates },
    { GGML_METAL_FUSION_MOE_GU,            ops_moe_gu,            {},  true, ggml_metal_fusion_check_moe_gu },
    { GGML_METAL_FUSION_GDN_CONV_STEP,     ops_gdn_conv_step,     {1, 3, 5},    true, ggml_metal_fusion_check_gdn_conv_step },
    { GGML_METAL_FUSION_GDN_DELTA_STEP,    ops_gdn_delta_step,    {2, 3, 4, 5}, true, ggml_metal_fusion_check_gdn_delta_step },

    { GGML_METAL_FUSION_NORM_ROPE,         ops_norm_rope,         {},     true, ggml_metal_fusion_check_norm_rope },
    { GGML_METAL_FUSION_NORM_ROPE,         ops_norm_rope_set,     {2},    true, ggml_metal_fusion_check_norm_rope },
    { GGML_METAL_FUSION_NORM_ROPE,         ops_norm_rope_set2,    {2, 3}, true, ggml_metal_fusion_check_norm_rope },
    { GGML_METAL_FUSION_NORM_ROPE,         ops_norm_rope_rs_set,  {2},    true, ggml_metal_fusion_check_norm_rope },
    { GGML_METAL_FUSION_FA_GATE,           ops_fa_gate,           {},     true, ggml_metal_fusion_check_fa_gate },
    { GGML_METAL_FUSION_QSA_TOPK,          ops_qsa_topk_gr,       {2},    true, ggml_metal_fusion_check_qsa_topk },
    { GGML_METAL_FUSION_QSA_TOPK,          ops_qsa_topk_fl,       {1},    true, ggml_metal_fusion_check_qsa_topk },
    { GGML_METAL_FUSION_QSA_TOPK,          ops_qsa_topk_li,       {0},    true, ggml_metal_fusion_check_qsa_topk },
    { GGML_METAL_FUSION_QSA_TOPK,          ops_qsa_topk,          {},     true, ggml_metal_fusion_check_qsa_topk },
    { GGML_METAL_FUSION_CAT_SET_ROWS,      ops_cat_set_rows,      {},     true, ggml_metal_fusion_check_cat_set_rows },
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
}

void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_metal_fusion * best = nullptr;
        int best_raw = 0;

        for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
            if ((int) fusion.ops_all.size() <= best_raw) {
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

    // GGML_METAL_FUSION_OFF=<id>,<id>: skip these fusion ids (A/B only, to be removed)
    static const uint64_t off_mask = [] {
        uint64_t m = 0;
        if (const char * e = getenv("GGML_METAL_FUSION_OFF")) {
            for (const char * p = e; *p; ) {
                const int v = atoi(p);
                if (v > 0 && v < 64) {
                    m |= 1ull << v;
                }
                while (*p && *p != ',') { ++p; }
                if (*p == ',') { ++p; }
            }
        }
        return m;
    }();

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        if (off_mask & (1ull << (int) fusion.id)) {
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
        if (mode == GGML_METAL_FUSION_FULL &&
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

    // map the matched non-empty nodes back to the raw index span (views are included); at most GGML_METAL_FUSION_MAX
    // non-empty nodes are matched, the span may be longer (the linear-attention delta step spans 18 raw nodes)
    return idxs[i_f - 1] - idx + 1;
}
