// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
#pragma once

#include "ggml.h"

// Return the GLU index, or -1 to leave the complete fetch on its normal stream.
// The slots view is still live at down, so the allocator cannot recycle the
// lookup's trailing fill list while the copy reads it.
static inline int ggml_moe_down_join(ggml_tensor * const * nodes, int n) {
    if (n < 5) {
        return -1;
    }
    const ggml_tensor * op = nodes[0];
    if (op->op != GGML_OP_MOE_CACHE_LOOKUP || op->op_params[1] != 3 ||
            op->ne[0] != 8 || op->src[0]->ne[1] < 1 || op->src[0]->ne[1] > 3) {
        return -1;
    }

    // Only the separate Qwen4 Q4_K_XL and IQ3_XXS bank shapes. No bias, scales or LoRA path.
    const ggml_tensor * gate = op->src[3];
    const ggml_tensor * up   = op->src[4];
    const ggml_tensor * down = op->src[5];
    const bool supported =
        (gate->type == GGML_TYPE_Q4_K    && (down->type == GGML_TYPE_Q5_K || down->type == GGML_TYPE_Q6_K)) ||
        (gate->type == GGML_TYPE_Q5_K    && down->type == GGML_TYPE_Q6_K) ||
        (gate->type == GGML_TYPE_IQ3_XXS && down->type == GGML_TYPE_IQ3_S) ||
        (gate->type == GGML_TYPE_IQ3_S   && down->type == GGML_TYPE_IQ4_XS) ||
        (gate->type == GGML_TYPE_IQ4_XS  && down->type == GGML_TYPE_Q4_K);
    if (!supported || gate->ne[0] != 2048 || gate->ne[1] != 512 || gate->type != up->type ||
            !ggml_are_same_shape(gate, up) || down->ne[0] != 512 || down->ne[1] != 2048) {
        return -1;
    }

    // Look through metadata only. Require the three matmuls to read views of
    // these exact banks and the same slot ids, in gate/up -> GLU -> down order.
    auto view = [](const ggml_tensor * v, const ggml_tensor * base) {
        return v->op == GGML_OP_VIEW && v->view_src == base && v->view_offs == 0;
    };
    const ggml_tensor * mm[3] = {};
    int j = 1, join = -1;
    for (int k = 0; k < 3; ++k) {
        while (j < n && (nodes[j]->op == GGML_OP_VIEW || nodes[j]->op == GGML_OP_RESHAPE)) {
            ++j;
        }
        if (k == 2) {
            if (j >= n || nodes[j]->op != GGML_OP_GLU || nodes[j]->src[0] != mm[0] || nodes[j]->src[1] != mm[1]) {
                return -1;
            }
            join = j++;
        }
        if (j >= n || nodes[j]->op != GGML_OP_MUL_MAT_ID || !(nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                !view(nodes[j]->src[0], op->src[3 + k]) || nodes[j]->src[3] || nodes[j]->src[4]) {
            return -1;
        }
        mm[k] = nodes[j++];
    }
    const ggml_tensor * ids = mm[0]->src[2];
    return view(ids, op) && mm[1]->src[2] == ids && mm[2]->src[2] == ids &&
           mm[0]->src[1] == mm[1]->src[1] && mm[2]->src[1] == nodes[join] ? join : -1;
}
