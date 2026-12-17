// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ggml-backend.h"

#include <cstdlib>
#include <cstring>

namespace llama_inkling_dma {

// The loop can reuse views made in an earlier split. Find the first real
// reader of the down bank, leaving the entire SiTU chain in the prefix.
inline int boundary(ggml_cgraph * graph, const ggml_tensor * gate, const ggml_tensor * down) {
    bool seen_gate = false;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * t = ggml_graph_node(graph, i);
        switch (t->op) {
            case GGML_OP_VIEW:
            case GGML_OP_RESHAPE:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_PERMUTE:
                continue;
            case GGML_OP_GET_ROWS:
            case GGML_OP_MUL_MAT_ID:
            case GGML_OP_SCALE:
            case GGML_OP_UNARY:
            case GGML_OP_MUL:
                break;
            default:
                return 0;
        }
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * s = t->src[k];
            if (!s) {
                continue;
            }
            const ggml_tensor * base = s->view_src ? s->view_src : s;
            if (base == down) {
                return seen_gate && k == 0 && t->op == GGML_OP_MUL_MAT_ID ? i : 0;
            }
            if (base == gate && k == 0 && t->op == GGML_OP_MUL_MAT_ID) {
                seen_gate = true;
            }
        }
    }
    return 0;
}

// Only builds with the cache-owned down DMA queue can defer a bank.
template<class Cache, class Layer, class Group, class Set>
inline auto defer(int, Cache & c, const Layer & l, const Group & g, ggml_backend_t backend,
                  ggml_cgraph * graph, Set & send, size_t & bytes) -> decltype(c.dma.count, bool()) {
    static const bool enabled = [] {
        const char * s = std::getenv("LLAMA_MOE_CACHE_INKLING_DMA");
        return s && std::strcmp(s, "1") == 0;
    }();
    if (!enabled || c.devices.size() != 1 || c.dma.count || c.fills.size() > 8 ||
            c.n_expert_used != 8 || c.ids.size() != 8 || l.experts.size() != 2) {
        return false;
    }
    const auto * w = l.experts[1];
    auto * gate = g.banks[0];
    auto * down = g.banks[1];
    if (gate->type != GGML_TYPE_NVFP4 || gate->ne[0] != 2304 || gate->ne[1] != 2304 ||
            down->type != GGML_TYPE_NVFP4 || down->ne[0] != 1152 || down->ne[1] != 2304 ||
            w->ne[2] != 128 || !w->buffer || std::strcmp(ggml_backend_buffer_name(w->buffer), "CUDA_Host") != 0 ||
            (c.reader && !c.pins.has(w)) || !g.scale_banks[1][0] || g.scale_rows[1][0] != 1 ||
            g.scale_banks[1][1] || l.scales[1][0].size() != 128) {
        return false;
    }
    const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    if (!reg || std::strcmp(ggml_backend_reg_name(reg), "CUDA") || ggml_backend_reg_dev_count(reg) != 1) {
        return false;
    }
    const int join = boundary(graph, gate, down);
    if (!join) {
        return false;
    }

    // Same contiguous runs as the regular fill. Keep scalar writes on the
    // original stream before the slot map. The copy callback submits the
    // recorded weights and arranges the wait, including its serial fallback.
    auto & dma = c.dma;
    dma.join = join;
    dma.bank = down;
    for (size_t i = 0; i < c.fills.size();) {
        const auto & f = c.fills[i];
        size_t n = 1;
        while (i + n < c.fills.size() && c.fills[i+n].expert == f.expert + (int32_t) n &&
                c.fills[i+n].slot == f.slot + (int32_t) n) {
            ++n;
        }
        dma.parts[dma.count++] = { (const uint8_t *) w->data + f.expert*w->nb[2], f.slot*w->nb[2], n*w->nb[2] };
        send(backend, g.scale_banks[1][0], l.scales[1][0].data() + f.expert, f.slot*sizeof(float), n*sizeof(float));
        bytes += n*(w->nb[2] + sizeof(float));
        i += n;
    }
    return true;
}

template<class Cache, class Layer, class Group, class Set>
inline bool defer(long, Cache &, const Layer &, const Group &, ggml_backend_t, ggml_cgraph *, Set &, size_t &) {
    return false;
}

} // namespace llama_inkling_dma
