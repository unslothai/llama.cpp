// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstddef>

struct ggml_cuda_staged_seg {
    char * dev;
    char * host;
    size_t size;
};

// HIP: copies between a card and pageable host memory go through one pinned buffer (GGML_HIP_STAGED_COPY_MIB, default 8), see staged-copy.cu
// By default only on Linux and where the link is slow: every copy on a card behind Thunderbolt / USB4, saved chats and checkpoints (`many`: several tensors in
// one call) also on a card with PCIe 3.0 x4 or less (not RDNA2). GGML_HIP_STAGED_COPY=1 / 0: every copy / none
// false: nothing was copied, the caller copies directly
bool ggml_cuda_staged_copy(int device, bool to_host, const ggml_cuda_staged_seg * segs, size_t n_segs, bool many);
bool ggml_cuda_staged_copy_enabled(int device, bool many);

// NVIDIA cards on Linux (x86-64, 8 or more threads), only for `many`. GGML_CUDA_STAGED_COPY=1 / 0: always / never, GGML_CUDA_STAGED_COPY_MIB: default 8
bool ggml_cuda_staged_copy_state_enabled();
