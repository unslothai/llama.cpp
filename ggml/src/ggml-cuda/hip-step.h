// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstdlib>

// GGML_HIP_STEP_FUSE=1 (default off): RDNA3, RDNA3.5 and RDNA4 write with fewer and shorter small kernels in a step of a few tokens. Same bits.
// GGML_HIP_STEP_PARTS: the sum of the parts to use, for measurements (default: all)
enum ggml_hip_step_part_id {
    GGML_HIP_STEP_Q8_1   = 1, // the q8_1 rows of a tensor are written once, by the kernel that makes it
    GGML_HIP_STEP_POST   = 2, // DSV4_HC_POST runs inside the first kernel of the next hyper-connection mixer
    GGML_HIP_STEP_ROUTER = 4, // F32 mat-vecs with few rows (the router of an MoE layer) take several rows per block
};

static inline bool ggml_hip_step_part(const int part) {
#if defined(GGML_USE_HIP)
    static const int parts = [] {
        const char * on = getenv("GGML_HIP_STEP_FUSE");
        const char * p  = getenv("GGML_HIP_STEP_PARTS");
        return on == nullptr || atoi(on) == 0 ? 0 : p != nullptr && *p != '\0' ? atoi(p) : ~0;
    }();
    return (parts & part) != 0;
#else
    (void) part;
    return false;
#endif // defined(GGML_USE_HIP)
}
