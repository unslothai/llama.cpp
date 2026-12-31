// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// Host-only policy for the CUDA clock keep-alive (keepalive.cu), kept free of CUDA so a CPU test can check it.
//
// The keep-alive keeps one single-thread sleep kernel resident on the device so Windows does not down-clock the GPU
// between decode submissions. During a prompt (a graph whose matrix multiplications see many tokens) the device is
// saturated anyway, and the resident sleep block shares one SM with MMQ / FlashAttention kernels whose grids are sized
// to the SM count (stream-k), so that one SM can set the pace of the whole kernel.
// GGML_CUDA_KEEPALIVE_PROMPT_PAUSE=1 pauses the keep-alive for such graphs: no new sleep kernels and the queued ones
// return early. GGML_CUDA_KEEPALIVE_YIELD=1 makes the sleep kernel wait with __nanosleep instead of a busy spin.
// Both are off by default; off, the keep-alive is exactly the stock one.

#include "ggml.h"

#include <cstdint>
#include <cstdlib>

// tokens a graph processes: src1 columns of the first MUL_MAT / MUL_MAT_ID, or the query rows of the first
// FLASH_ATTN_EXT, whichever comes first; 0 when the graph has none of them
static inline int64_t ggml_cuda_keepalive_graph_tokens(const struct ggml_cgraph * cgraph) {
    if (cgraph == nullptr) {
        return 0;
    }
    const int n = ggml_graph_n_nodes(const_cast<struct ggml_cgraph *>(cgraph));
    for (int i = 0; i < n; ++i) {
        const struct ggml_tensor * node = ggml_graph_node(const_cast<struct ggml_cgraph *>(cgraph), i);
        if (node == nullptr) {
            continue;
        }
        switch (node->op) {
            case GGML_OP_MUL_MAT:
                if (node->src[1] != nullptr) {
                    return node->src[1]->ne[1] * node->src[1]->ne[2] * node->src[1]->ne[3];
                }
                break;
            case GGML_OP_MUL_MAT_ID:
                // src1 is [n_embd, n_expert_used or 1, n_tokens]
                if (node->src[1] != nullptr) {
                    return node->src[1]->ne[2];
                }
                break;
            case GGML_OP_FLASH_ATTN_EXT:
                // q is [head_dim, n_tokens, n_head, n_seq]
                if (node->src[0] != nullptr) {
                    return node->src[0]->ne[1] * node->src[0]->ne[3];
                }
                break;
            default:
                break;
        }
    }
    return 0;
}

// smallest token count that counts as a prompt graph: decode, MTP / DSpark verify (<= 4 slots x 8 positions) and the
// DSpark drafter's own 64-token ubatch stay below it, prompt ubatches (512+) are above it
static constexpr int64_t GGML_CUDA_KEEPALIVE_PROMPT_MIN_DEFAULT = 128;

static inline bool ggml_cuda_keepalive_env_flag(const char * value) {
    return value != nullptr && value[0] != '\0' && atoi(value) != 0;
}

static inline int64_t ggml_cuda_keepalive_env_min_tokens(const char * value) {
    if (value == nullptr || value[0] == '\0') {
        return GGML_CUDA_KEEPALIVE_PROMPT_MIN_DEFAULT;
    }
    const long long v = atoll(value);
    return v >= 1 ? (int64_t) v : GGML_CUDA_KEEPALIVE_PROMPT_MIN_DEFAULT;
}

// per-device pause state; transitions are decided on the compute thread at the start of each graph
struct ggml_cuda_keepalive_pause_state {
    bool     paused  = false;
    uint64_t pauses  = 0; // prompt graphs that started a pause
    uint64_t resumes = 0; // decode graphs that ended one

    // returns +1 when this graph starts a pause, -1 when it ends one, 0 when nothing changes
    int on_graph(int64_t tokens, int64_t min_tokens) {
        const bool prompt = tokens >= min_tokens;
        if (prompt && !paused) {
            paused = true;
            pauses++;
            return +1;
        }
        // a graph with no matrix multiplication (tokens == 0, e.g. a copy-only split) keeps the current state
        if (!prompt && tokens > 0 && paused) {
            paused = false;
            resumes++;
            return -1;
        }
        return 0;
    }
};
