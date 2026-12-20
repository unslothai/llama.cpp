// SPDX-License-Identifier: AGPL-3.0-only
// CPU check of the fused prompt hyper-connection device gate (ggml/src/ggml-cuda/hc-prompt-gate.h):
//   1. with GGML_HIP_HC_PROMPT_FUSE unset the gate equals the pre-patch NVIDIA-only condition for every input,
//   2. GGML_CUDA_HC_PROMPT_FUSE never enables a non-NVIDIA device, GGML_HIP_HC_PROMPT_FUSE never an NVIDIA one,
//   3. HIP needs an RDNA WMMA device with 32-lane waves and >= 48 KiB shared memory.
#include "../ggml/src/ggml-cuda/hc-prompt-gate.h"

#include <cstdio>

static bool old_gate(bool cuda_env, bool is_nvidia, bool turing_mma, size_t smpbo) {
    // fusion.cu before the patch: enabled() && IS_NVIDIA && turing_mma_available && smpbo >= 48 KiB
    return cuda_env && is_nvidia && turing_mma && smpbo >= 48 * 1024;
}

int main() {
    const size_t smpbos[]     = { 32 * 1024, 48 * 1024 - 1, 48 * 1024, 64 * 1024, 228 * 1024 };
    const int    warp_sizes[] = { 32, 64 };
    int n_checked = 0;
    int n_fail    = 0;
    int n_hip_on  = 0;

    for (int bits = 0; bits < 32; ++bits) {
        const bool cuda_env      = bits & 1;
        const bool hip_env       = bits & 2;
        const bool is_nvidia     = bits & 4;
        const bool turing_mma    = bits & 8;
        const bool hip_rdna_wmma = bits & 16;
        for (const size_t smpbo : smpbos) {
            for (const int ws : warp_sizes) {
                const bool got = ggml_cuda_hc_prompt_arch_ok(cuda_env, hip_env, is_nvidia, turing_mma, hip_rdna_wmma, ws, smpbo);
                bool want;
                if (!hip_env) {
                    want = old_gate(cuda_env, is_nvidia, turing_mma, smpbo);          // (1) default off: unchanged
                } else if (is_nvidia) {
                    want = old_gate(cuda_env, is_nvidia, turing_mma, smpbo);          // (2) HIP env ignored on NVIDIA
                } else {
                    want = hip_rdna_wmma && ws == 32 && smpbo >= 48 * 1024;           // (3) HIP RDNA, any CUDA env
                }
                if (!is_nvidia && !hip_env && got) {
                    want = false;                                                     // (2) CUDA env alone never enables HIP
                }
                n_hip_on += got && !is_nvidia;
                ++n_checked;
                if (got != want) {
                    ++n_fail;
                    fprintf(stderr, "FAIL cuda_env=%d hip_env=%d nvidia=%d turing=%d rdna_wmma=%d ws=%d smpbo=%zu got=%d want=%d\n",
                            cuda_env, hip_env, is_nvidia, turing_mma, hip_rdna_wmma, ws, smpbo, got, want);
                }
            }
        }
    }
    printf("hc-prompt-gate: %d cases, %d failures, %d HIP-enabled cases\n", n_checked, n_fail, n_hip_on);
    return n_fail == 0 && n_hip_on > 0 ? 0 : 1;
}
