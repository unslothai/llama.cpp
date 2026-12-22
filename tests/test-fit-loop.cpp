// SPDX-License-Identifier: AGPL-3.0-only
#include "../common/fit-loop.h"

#include <cstdio>
#include <map>
#include <string>

int main() {
    std::map<std::string, std::string> meta = {
        {"general.architecture", "inkling2_loop"}, {"inkling2_loop.block_count", "24"},
        {"inkling2_loop.loop.start", "6"}, {"inkling2_loop.loop.end", "18"}, {"inkling2_loop.loop.count", "3"},
    };
    auto matches = [&](const char * key, const char * value) { return meta.at(key) == value; };
    if (!common_fit_inkling_loop(matches)) {
        return 1;
    }
    for (auto & entry : meta) {
        const std::string saved = entry.second;
        entry.second.clear();
        if (common_fit_inkling_loop(matches)) {
            return 2;
        }
        entry.second = saved;
    }
    for (uint32_t full = 0; full <= 24; ++full) {
        bool host[24] = {};
        for (uint32_t i = full; i < 24; ++i) {
            const uint32_t block = common_fit_loop_block(i);
            if (block >= 24 || host[block]) {
                return 3;
            }
            host[block] = true;
        }
        uint32_t visits = 0;
        for (uint32_t i = 0; i < 24; ++i) {
            if (!host[i]) {
                visits += i >= 6 && i < 18 ? 3 : 1;
            }
        }
        if (visits != (full <= 12 ? 3*full : full + 24) || common_fit_loop_block(24) != 24) {
            return 4;
        }
    }
    std::puts("Inkling loop metadata and all 25 fit boundaries passed");
}
