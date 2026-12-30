// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "llama.h"

#include <cstdint>

// Which prompt tokens a DFlash drafter reads with LLAMA_DFLASH_PROMPT_TAIL=1.
//
// The drafter turns every prompt token into one K/V row of each of its layers. The rows do not depend on each other, and a drafter
// whose layers all have a sliding window never looks back past that window: of a long prompt only the last rows can change a draft.

// number of prompt tokens to read, counted from the end of the prompt, 0: all of them (a layer looks back without a limit)
//   n_swa:     the first draft position pos_end sees the positions > pos_end - n_swa
//   n_rollback: positions the target can step back to afterwards and still draft with a full window
static inline int32_t common_dflash_prompt_keep(int32_t n_swa, int32_t n_layer, int32_t n_layer_swa, int32_t n_rollback) {
    if (n_swa <= 1 || n_layer <= 0 || n_layer_swa != n_layer) {
        return 0;
    }
    return n_swa - 1 + (n_rollback > 0 ? n_rollback : 0);
}

// first prompt position to read, 0: the whole prompt. pos_end: position after the last prompt token, -1: not known
static inline llama_pos common_dflash_prompt_first(llama_pos pos_end, int32_t n_keep) {
    return n_keep > 0 && pos_end > n_keep ? pos_end - n_keep : 0;
}
