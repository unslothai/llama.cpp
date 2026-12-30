// SPDX-License-Identifier: AGPL-3.0-only
//
// LLAMA_MTP_DRAFT_HEAD_EXTRA=K: K extra rows next to the restricted MTP draft head (LLAMA_MTP_DRAFT_VOCAB / the row views), filled
// with the head rows of tokens outside the subset that the current requests use (prompt and generated tokens). A tokenizer whose
// ids follow the BPE rank (tekken: NemoChonk) leaves common words of a topic outside a rank cut (" timedelta", " durations"), and
// a drafter predicts exactly those repeated words well, so drafting them again costs one K-row product per drafted token instead
// of the whole vocabulary. This is the host bookkeeping only: which slot holds which token, first in, first out.

#pragma once

#include <cstdint>
#include <utility>
#include <vector>

struct llama_draft_head_extra {
    std::vector<int32_t> slot_tok; // [K] token in each slot, -1: free (its row is the pad row, see llama_model::init_draft_head_view)
    int32_t next = 0;              // the slot the next new token takes (the oldest one once all are used)

    void init(int32_t k) {
        slot_tok.assign(k > 0 ? k : 0, -1);
        next = 0;
    }

    int32_t size() const {
        return (int32_t) slot_tok.size();
    }

    // Adds the tokens outside `in` (the membership of the subset and the extra slots, updated here) and returns the slots whose
    // token changed as {slot, token}, in slot order, for the caller to copy rows; evicted tokens leave `in`. *n_left: how many of
    // the tokens are still outside afterwards (more new distinct tokens than slots in one call, or invalid ids).
    std::vector<std::pair<int32_t, int32_t>> add(const int32_t * toks, int32_t n, std::vector<uint8_t> & in, int32_t * n_left) {
        const int32_t k       = size();
        const int32_t n_vocab = (int32_t) in.size();
        std::vector<uint8_t> changed(k, 0);
        for (int32_t i = 0; k > 0 && i < n; ++i) {
            const int32_t t = toks[i];
            if (t < 0 || t >= n_vocab || in[t]) {
                continue;
            }
            const int32_t s = next;
            next = (next + 1) % k;
            if (slot_tok[s] >= 0) {
                in[slot_tok[s]] = 0;
            }
            slot_tok[s] = t;
            in[t]       = 1;
            changed[s]  = 1;
        }
        std::vector<std::pair<int32_t, int32_t>> out;
        for (int32_t s = 0; s < k; ++s) {
            if (changed[s]) {
                out.emplace_back(s, slot_tok[s]);
            }
        }
        if (n_left != nullptr) {
            int32_t left = 0;
            for (int32_t i = 0; i < n; ++i) {
                const int32_t t = toks[i];
                left += t < 0 || t >= n_vocab || !in[t];
            }
            *n_left = left;
        }
        return out;
    }
};
