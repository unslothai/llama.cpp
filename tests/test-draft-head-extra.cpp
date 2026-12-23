// SPDX-License-Identifier: AGPL-3.0-only
//
// LLAMA_MTP_DRAFT_HEAD_EXTRA: the slot bookkeeping of the extra draft head rows (src/llama-draft-head-extra.h). Tokens outside
// the subset take slots first in, first out; evicted tokens leave the membership; subset tokens, repeats and invalid ids take no
// slot; the reported slot changes are the final state of each changed slot, so the caller copies each row once.

#include "../src/llama-draft-head-extra.h"

#include <cstdio>
#include <vector>

static int n_fail = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); n_fail++; } } while (0)

int main() {
    const int32_t n_vocab = 64;
    const int32_t n_sub   = 16; // subset: ids [0, 16)

    std::vector<uint8_t> in(n_vocab, 0);
    for (int32_t t = 0; t < n_sub; ++t) {
        in[t] = 1;
    }

    // off: nothing changes, every outside token stays outside
    {
        llama_draft_head_extra x;
        x.init(0);
        std::vector<uint8_t> m = in;
        const std::vector<int32_t> toks = { 3, 40, 41, 40 };
        int32_t left = -1;
        const auto ch = x.add(toks.data(), (int32_t) toks.size(), m, &left);
        CHECK(ch.empty());
        CHECK(left == 3);
        CHECK(m == in);
    }

    llama_draft_head_extra x;
    x.init(4);
    std::vector<uint8_t> m = in;

    // subset tokens, repeats and invalid ids take no slot; repeats of a new token are covered after the call
    {
        const std::vector<int32_t> toks = { 1, 20, 20, 2, 21, -1, 64, 20 };
        int32_t left = -1;
        const auto ch = x.add(toks.data(), (int32_t) toks.size(), m, &left);
        CHECK(ch.size() == 2);
        CHECK(ch.size() == 2 && ch[0].first == 0 && ch[0].second == 20);
        CHECK(ch.size() == 2 && ch[1].first == 1 && ch[1].second == 21);
        CHECK(left == 2); // -1 and 64
        CHECK(m[20] && m[21]);
        CHECK(x.slot_tok[2] == -1 && x.slot_tok[3] == -1);
    }

    // fill the rest, then the oldest slot is reused and its token leaves the membership
    {
        const std::vector<int32_t> toks = { 22, 23, 24 };
        int32_t left = -1;
        const auto ch = x.add(toks.data(), (int32_t) toks.size(), m, &left);
        CHECK(left == 0);
        CHECK(ch.size() == 3);
        CHECK(x.slot_tok[0] == 24 && x.slot_tok[1] == 21 && x.slot_tok[2] == 22 && x.slot_tok[3] == 23);
        CHECK(!m[20] && m[21] && m[22] && m[23] && m[24]);
        int32_t n_in = 0;
        for (int32_t t = 0; t < n_vocab; ++t) {
            n_in += m[t];
        }
        CHECK(n_in == n_sub + 4);
    }

    // more new tokens than slots in one call: each slot reports its final token once, the evicted ones count as outside
    {
        const std::vector<int32_t> toks = { 30, 31, 32, 33, 34, 35 };
        int32_t left = -1;
        const auto ch = x.add(toks.data(), (int32_t) toks.size(), m, &left);
        CHECK(ch.size() == 4);
        CHECK(left == 2); // 30 and 31 were evicted within the call
        CHECK(!m[30] && !m[31] && m[32] && m[33] && m[34] && m[35]);
        for (const auto & [slot, tok] : ch) {
            CHECK(x.slot_tok[slot] == tok);
        }
        for (int32_t t = 0; t < n_sub; ++t) {
            CHECK(m[t]); // the subset never leaves
        }
    }

    printf("%s\n", n_fail == 0 ? "all checks pass" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
