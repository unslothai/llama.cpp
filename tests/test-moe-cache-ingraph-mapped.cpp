// SPDX-License-Identifier: AGPL-3.0-only
// Which architectures each value of LLAMA_MOE_CACHE_INGRAPH_MAPPED turns on. No model, no backend.
#include "../src/llama-moe-cache-ingraph.h"

#include <cstdio>

int main() {
    const struct {
        const char * env;
        llm_arch     arch;
        bool         on;
    } cases[] = {
        { nullptr, LLM_ARCH_NEMOCHONK, false },
        { nullptr, LLM_ARCH_QWEN4EXP,  false },
        { "",      LLM_ARCH_NEMOCHONK, false },
        { "",      LLM_ARCH_QWEN4EXP,  false },
        { "0",     LLM_ARCH_NEMOCHONK, false },
        { "0",     LLM_ARCH_QWEN4EXP,  false },
        { "1",     LLM_ARCH_NEMOCHONK, true  },
        { "1",     LLM_ARCH_QWEN4EXP,  false },
        { "1",     LLM_ARCH_GEMMA4,    true  },
        { "2",     LLM_ARCH_NEMOCHONK, true  },
        { "2",     LLM_ARCH_QWEN4EXP,  true  },
        { "12",    LLM_ARCH_NEMOCHONK, false },
        { "12",    LLM_ARCH_QWEN4EXP,  false },
    };

    int n_bad = 0;
    for (const auto & c : cases) {
        const bool on = llama_moe_cache_ingraph_mapped_value(c.env, c.arch);
        if (on != c.on) {
            printf("FAIL: value %s, architecture %d: %s\n", c.env ? c.env : "(unset)", (int) c.arch, on ? "on" : "off");
            n_bad++;
        }
    }
    printf("test-moe-cache-ingraph-mapped: %s\n", n_bad == 0 ? "OK" : "FAILED");
    return n_bad == 0 ? 0 : 1;
}
