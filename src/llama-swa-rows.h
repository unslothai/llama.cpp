// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstring>
#include <string>
#include <vector>

// LLAMA_SWA_KV_MAX for a cache of one sequence: does a step of a few tokens list the cells inside the sliding window?
// regs: the backend names of the model's devices.
// Set: "0" is off, anything else is on for every backend whose attention takes row lists.
// Not set: on only where the shorter lists were timed against the masked attention, on CUDA. After a 16K prompt a step took 3 to 5%
// less time with Gemma 3 4B and Gemma 4 26B (T4) and Gemma 4 12B (RTX 5060 Ti), and three other models showed no clear change (T4).
// Vulkan and Metal take the lists too, but nobody has timed them there yet.
static inline bool llama_swa_rows_wanted(const char * env, const std::vector<std::string> & regs) {
    if (env != nullptr) {
        return std::strcmp(env, "0") != 0;
    }
    for (const auto & reg : regs) {
        if (reg != "CUDA") {
            return false;
        }
    }
    return !regs.empty();
}
