// SPDX-License-Identifier: AGPL-3.0-only
//
// pin-kvu-fast-seqgates: graph gates that a 1-slot context takes from n_seq_max == 1 are taken per ubatch for a lone
// sequence of a unified cache (llama-kv-cache-kvufast.cpp), so one user at -kvu -np N builds the graph of -np 1.
// Gate today: the Inkling-2 banded causal attention without a mask (src/models/inkling2.cpp; the n_kv x n_tokens mask of a
// long prompt is what made -kvu -np 4 prefill about 5% slower than -np 1). A graph built for a lone ubatch is reused only
// for a lone one (llm_graph_input_mem_hybrid_iswa_rel::can_reuse). LLAMA_KVU_FAST_SEQGATES=0 keeps n_seq_max == 1.

#include "llama-kv-cache.h"

#include "llama-impl.h"

#include <atomic>
#include <cstdlib>

bool llama_kvufast_seqgates_enabled() {
    static const bool enabled = [] {
        const char * s = getenv("LLAMA_KVU_FAST_SEQGATES");
        const bool on = s == nullptr || atoi(s) != 0;
        if (!on) {
            LLAMA_LOG_INFO("%s: LLAMA_KVU_FAST_SEQGATES=0, single-sequence graph gates need n_seq_max == 1\n", __func__);
        }
        return on;
    }();
    return enabled;
}

bool llama_kv_cache_context::kvufast_lone(const llama_ubatch & ubatch) const {
    return kv != nullptr && kv->kvufast_lone(ubatch);
}

// logs, once per gate, that a lone sequence took it (the engagement evidence of the pin)
void llama_kvufast_seqgates_note(const char * gate) {
    static std::atomic<int> n_logged{0};
    if (n_logged.fetch_add(1) < 4) {
        LLAMA_LOG_INFO("%s: kvu fast seqgates: a lone sequence takes %s\n", __func__, gate);
    }
}
