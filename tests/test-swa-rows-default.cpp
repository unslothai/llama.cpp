// SPDX-License-Identifier: AGPL-3.0-only
// LLAMA_SWA_KV_MAX not set: row lists of a one-sequence sliding window only on the devices where they were timed
#include "../src/llama-swa-rows.h"

#include <cstdio>

int main() {
    const struct {
        const char *             env;
        std::vector<std::string> regs;
        bool                     want;
    } cases[] = {
        { nullptr, { "CUDA" },           true  },
        { nullptr, { "CUDA", "CUDA" },   true  },
        { nullptr, { "Vulkan" },         false },
        { nullptr, { "MTL" },            false },
        { nullptr, { "ROCm" },           false },
        { nullptr, { "CUDA", "Vulkan" }, false },
        { nullptr, {},                   false },
        { "0",     { "CUDA" },           false },
        { "1",     { "Vulkan" },         true  },
        { "1",     { "MTL" },            true  },
        { "2",     { "ROCm" },           true  },
        { "1",     {},                   true  },
    };
    int bad = 0;
    for (const auto & c : cases) {
        const bool got = llama_swa_rows_wanted(c.env, c.regs);
        if (got != c.want) {
            std::printf("FAIL env %s, %zu devices (%s): %d\n", c.env ? c.env : "-", c.regs.size(), c.regs.empty() ? "" : c.regs[0].c_str(), got);
            bad++;
        }
    }
    std::printf("%s\n", bad ? "FAIL" : "OK");
    return bad != 0;
}
