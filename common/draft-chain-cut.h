// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstdint>
#include <cstdlib>
#include <vector>

// A DFlash2 drafter pays once for its whole block, but every drafted token is one more row for the target to check: 1.45 ms on an
// RTX 3090 and 0.7 ms on an RTX 4090 with Qwen4 and the expert cache. A token deep in the block is worth its row only while the tokens before it are likely kept, and
// then a long draft is worth it too.
//
// LLAMA_DFLASH2_P_CUM=1:0.2,3:0.4,7:0.6 (unset, 0 or anything it cannot read: off, every draft has n_max tokens): drafts end after token 1,
// 3 or 7, or are empty. A group of places (1 | 2, 3 | 4 to 7) is drafted whole, or not at all, when at its first place
//   chance(all tokens before it) * highest probability there >= the number of the group
// 1:1e-6,3:0.4 always drafts token 1, and tokens 2 and 3 only while the drafter is sure.
// Few lengths matter: the target records one graph for each number of rows, and each takes device memory. A plain number (0.3) is the same
// rule at every place, with all lengths from 0 to n_max.
// The rule reads the tokens before a group and the distribution at its start, never a token it would draw there, so sampled drafts stay
// exact under rejection sampling. Cutting a drawn group short would not: whether its tokens are sent would depend on them.
// LLAMA_MTP_P_CUM: the same rule for an MTP drafter.
// LLAMA_DFLASH2_P_CUM_MANY=N (default 3): while several sequences draft in one batch, each has N tokens (at most n_max) and the rule rests:
// their drafts share the rows of one verify batch.
struct common_draft_chain_cut {
    struct group {
        int32_t end; // last place of the group, counted from 1
        float   p;
    };

    std::vector<group> groups; // empty: off
    bool  every = false;       // a plain number: groups[0].p at every place
    float reach = 1.0f;        // chance of the tokens drafted so far

    // false: off
    bool parse(const char * s) {
        groups.clear();
        every = false;
        if (s == nullptr || *s == '\0') {
            return false;
        }
        const auto chance = [](float v) { return v > 0.0f && v <= 1.0f; };
        char * end = nullptr;
        const float one = std::strtof(s, &end);
        if (end != s && *end == '\0') {
            if (!chance(one)) {
                return false;
            }
            groups.push_back({ INT32_MAX, one });
            every = true;
            return true;
        }
        while (true) {
            const long place = std::strtol(s, &end, 10);
            if (end == s || *end != ':' || place < 1 || place > 1024 || (!groups.empty() && place <= groups.back().end)) {
                groups.clear();
                return false;
            }
            s = end + 1;
            const float p = std::strtof(s, &end);
            if (end == s || !chance(p) || (*end != ',' && *end != '\0')) {
                groups.clear();
                return false;
            }
            groups.push_back({ (int32_t) place, p });
            if (*end == '\0') {
                return true;
            }
            s = end + 1;
        }
    }

    bool on() const {
        return !groups.empty();
    }

    // whether a token is drafted after n others, p_top: the highest probability at its place
    bool next(int32_t n, float p_top) const {
        if (!on()) {
            return true;
        }
        int32_t beg = 0;
        for (const group & g : groups) {
            if (n < g.end) {
                return (n > beg && !every) || reach*p_top >= g.p;
            }
            beg = g.end;
        }
        return false; // past the last group
    }

    // the token drafted there had probability q
    void took(float q) {
        reach *= q;
    }
};
