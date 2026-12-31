// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

// LLAMA_KV_RESIDENT_DSA=1 (default off): --kv-resident also windows the K/V of the DSA layers of NemoChonk, whose attention reads
// indexer_top_k cells per query. The indexer keys are scored in full for every token and stay in device memory.
inline bool llama_kv_resident_dsa_parse(const char * env) {
    return env != nullptr && strcmp(env, "1") == 0;
}

inline bool llama_kv_resident_dsa_enabled() {
    static const bool enabled = llama_kv_resident_dsa_parse(getenv("LLAMA_KV_RESIDENT_DSA"));
    return enabled;
}

// n_kv_max of the attention node of a windowed layer: the picks per query when gathering the selected rows of the ubatch reads
// fewer rows than the cache holds, else 0 (the dense path under the top-k mask). The union of the picks of n_tokens queries can
// reach n_top*n_tokens cells, so a larger ubatch never takes the gather.
inline int64_t llama_kv_resident_dsa_n_kv_max(int64_t n_top, int64_t n_tokens, int64_t n_kv) {
    return n_top > 0 && n_tokens > 0 && n_tokens <= 8 && n_top*n_tokens < n_kv ? n_top : 0;
}
