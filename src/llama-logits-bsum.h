// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// LLAMA_LOGITS_BSUM=1 (default off): which graphs compute the device block sums of the logits rows, see
// llama_set_logits_bsum_seq() in llama-ext.h. Header only, so tests/test-sampler-draw-bsum.cpp checks the same code.

#include "llama-batch.h"

#include <cstdint>
#include <vector>

// true when an output row of the ubatch belongs to a sequence flagged in want (indexed by sequence id); ids outside want
// and negative ids count as not flagged
static inline bool llama_ubatch_output_seq_any(const llama_ubatch & ubatch, const std::vector<uint8_t> & want) {
    if (want.empty() || ubatch.output == nullptr || ubatch.n_seq_id == nullptr || ubatch.seq_id == nullptr) {
        return false;
    }
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (!ubatch.output[i]) {
            continue;
        }
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            const llama_seq_id s = ubatch.seq_id[i][j];
            if (s >= 0 && (size_t) s < want.size() && want[s]) {
                return true;
            }
        }
    }
    return false;
}
