// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstddef>
#include <cstdint>

// default of LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB from the smallest total memory of the model's devices (0 = no device known)
//
// The floor (a layer-major group grows the compute buffers only while this much stays free) was measured to pay on a 16 GB card
// (RX 9060 XT deep prefill: no transient spike to 13-147 MiB free). On cards below 15 GiB, Studio's plans fit to 512 MiB free or
// less, so a 512 MiB floor refuses every group that grows at all: -30% pp8k on an 8 GB RTX 2070 SUPER (Qwen4 35B, restored by
// GROW_FLOOR_MIB=0), and nothing gained on a 12 GB Qwen4 plan (+0.3% with the floor off). There the default is 0, which is the
// behaviour before the floor (the group keeps lm_pool_reserve free, as in the previous release).
static inline size_t llama_lm_grow_floor_default(uint64_t min_dev_total) {
    const uint64_t threshold = 15ull << 30;
    if (min_dev_total == 0 || min_dev_total >= threshold) {
        return (size_t) 512 << 20;
    }
    return 0;
}
