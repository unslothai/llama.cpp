// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "llama-arch.h"

#include <cstring>

// whether the value of LLAMA_MOE_CACHE_INGRAPH_MAPPED turns the lookup within the graph on for mmap'd experts of this architecture.
// 1: every architecture but Qwen4. Programs already set 1 for it, from a time when the switch had no effect on it, and plan its memory
// without the larger CUDA graphs, which can then fill the card. 2: every architecture
static inline bool llama_moe_cache_ingraph_mapped_value(const char * env, llm_arch arch) {
    if (env == nullptr) {
        return false;
    }
    return strcmp(env, "2") == 0 || (strcmp(env, "1") == 0 && arch != LLM_ARCH_QWEN4EXP);
}
