// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstdint>

// Inkling-2-Mini's physical layout. The older per-visit layout uses different tensor names.
template<class Matches>
static bool common_fit_inkling_loop(Matches matches) {
    return matches("general.architecture", "inkling2_loop") &&
           matches("inkling2_loop.block_count", "24") &&
           matches("inkling2_loop.loop.start", "6") &&
           matches("inkling2_loop.loop.end", "18") &&
           matches("inkling2_loop.loop.count", "3");
}

// Prefer the core (three visits) to the prelude (one). Exchange two equal-sized ranges
// so every layer, including a partly spilled boundary layer, still occurs exactly once.
static inline uint32_t common_fit_loop_block(uint32_t il) {
    if (il < 6) {
        return il + 12;
    }
    return il >= 12 && il < 18 ? il - 12 : il;
}
