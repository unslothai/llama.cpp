// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstddef>

// Device gate of the fused prompt hyper-connection path (fusion.cu, ggml_cuda_match_hc_prompt), kept free of CUDA/HIP
// headers so tests/test-hc-prompt-gate.cpp can check it on the CPU.
//   NVIDIA: GGML_CUDA_HC_PROMPT_FUSE=1 and Turing+ MMA, unchanged.
//   HIP:    GGML_HIP_HC_PROMPT_FUSE=1 on an RDNA3 / RDNA3.5 / RDNA4 GPU whose MMQ runs on WMMA, with 32-lane waves
//           (the fused q8_1 producer reduces amax and sums over 32-lane groups like quantize_mmq_q8_1).
// GGML_CUDA_HC_PROMPT_FUSE never enables a HIP device and GGML_HIP_HC_PROMPT_FUSE never enables an NVIDIA one.
static inline bool ggml_cuda_hc_prompt_arch_ok(
        const bool cuda_env, const bool hip_env, const bool is_nvidia, const bool turing_mma,
        const bool hip_rdna_wmma, const int warp_size, const size_t smpbo) {
    if (smpbo < 48 * 1024) {
        return false;
    }
    if (is_nvidia) {
        return cuda_env && turing_mma;
    }
    return hip_env && hip_rdna_wmma && warp_size == 32;
}
