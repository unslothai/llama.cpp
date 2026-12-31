// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ggml-cpp.h"

#include <vector>

class llm_graph_result;

// All drafts of an MTP drafter in one graph (LLAMA_MTP_CHAIN=1): stage i reads the token that stage i-1 chose and its hidden state, so
// the device goes through all of them without a return to the host. A draft of its own costs the start of a command buffer, the wait
// for it and the host's part each time, on an M5 Max more than the GPU work of the draft.
//
// Token choice: the n_cand best logits, then the highest of logit + noise. No noise is the greedy choice; noise of temperature*Gumbel
// is an exact draw from softmax(logits/temperature) over the candidates. The host gets the candidates of every stage and applies its
// own rules (minimum chance, rejection sampling) to them afterwards.
struct llama_mtp_chain {
    static constexpr int n_cand = 10;
    static constexpr int n_max  = 8;

    // the token embedding where the drafter's device reads it (a chosen token is known only there), and the ids of the rows of the
    // restricted draft head, or null for the full head
    ggml_tensor * tok_embd = nullptr;
    ggml_tensor * ids      = nullptr; // I32 [n_sub]

    std::vector<float> noise; // [n_cand*n], empty: greedy
    int n = 0;                // tokens of the next decode

    const llm_graph_result * res = nullptr; // graph of the last decode

    ggml_context_ptr                     ctx;
    std::vector<ggml_backend_buffer_ptr> bufs;
};
