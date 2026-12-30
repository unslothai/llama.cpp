// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#pragma once

#include "common-context.cuh"

#ifdef GGML_USE_HIP
// heads of size 512, prompts on RDNA4 (fattn-rdna4-512.cu); false: not handled, use the kernel of ggml_cuda_get_best_fattn_kernel
bool ggml_cuda_flash_attn_ext_rdna4_512(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
#endif

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_banded_use_mma(int device, const ggml_tensor * dst);

inline bool ggml_cuda_banded_mma_disabled() {
    static const bool disabled = [] {
        const char * env = getenv("GGML_CUDA_DISABLE_BANDED_MMA");
        return env != nullptr && atoi(env) != 0;
    }();
    return disabled;
}

// the attention over a unified cache does not read the tiles that hold only empty cells or cells of other chats, with GGML_CUDA_SKIP_IDLE_CELLS=1 (default off).
// A tile whose cells are all masked adds nothing to the sums, so the results are the same to the bit.
inline bool ggml_cuda_fattn_skip_idle_cells() {
    static const bool skip = [] {
        const char * env = getenv("GGML_CUDA_SKIP_IDLE_CELLS");
        return env != nullptr && atoi(env) != 0;
    }();
    return skip;
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);

// decode kernel for q8_0 and q4_0 K/V (fattn-vec-q.cu), GGML_CUDA_FA_VEC_Q=0 turns it off
bool ggml_cuda_fattn_vec_q_supported(int device, const ggml_tensor * dst);
void ggml_cuda_fattn_vec_q(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#ifdef GGML_USE_HIP
// heads of size 256, prompts on RDNA4 (fattn-rdna4-256.cu); false: not handled, use the kernel of ggml_cuda_get_best_fattn_kernel
bool ggml_cuda_flash_attn_ext_rdna4_256(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// whether the launch would be taken
bool ggml_cuda_flash_attn_ext_rdna4_256_applies(int device, const ggml_tensor * dst);
#endif // GGML_USE_HIP

// decode with K/V blocks in two types (ggml-fa-hot.h), both read in place (fattn-vec-hot.cu)
bool ggml_cuda_fattn_vec_hot_supported(const ggml_tensor * dst);
void ggml_cuda_fattn_vec_hot(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// false: decoding copies both types to f16, while a cache of the pool's type alone would be read in place
bool ggml_cuda_fattn_hot_in_place(const ggml_tensor * dst);
