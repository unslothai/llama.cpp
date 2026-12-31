// SPDX-License-Identifier: AGPL-3.0-only
//
// llama_batch_allocr ubatch cut with LLAMA_BATCH_CUTS_BALANCE (set_ubatch_cut_min_piece): LLAMA_SERVER_LM_TAIL_MERGE=1 keeps
// the checkpoint tail in the batch and cuts it at n_cut. When n_cut is a few tokens past a multiple of n_ubatch, the first
// piece ends in a short ubatch, which a layer-major MoE group does not take, so the tail ubatch makes one more pass over the
// host experts and the merge saves nothing (an 8,214-token prompt at -b 16384: piece 7,173 = 7 x 1024 + 5). With a min piece
// the first piece takes its last two ubatches in halves. Checked for split_simple / split_equal (n_keep_tail 0 and 2) /
// split_seq: off = the two-batch split (stock); on = covers the batch in order, the cut stays a boundary, no ubatch of the
// first piece shorter than n_min when the piece is longer than n_ubatch, the second piece splits as off, and a cut without a
// short piece splits exactly as off.

#include "llama.h"

#include "../src/llama-batch.h"
#include "../src/llama-vocab.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

enum split_mode { SPLIT_SIMPLE, SPLIT_EQUAL, SPLIT_SEQ };

static std::vector<std::pair<uint32_t, llama_pos>> split_all(int n, int c, split_mode mode, uint32_t n_ubatch, uint32_t keep_tail, uint32_t n_min) {
    static llama_vocab vocab;
    llama_batch_ext b(/*n_tokens_max*/ 20000, /*n_embd*/ 2, /*n_embd_inp_enc*/ 2, /*n_seq_max*/ 4, nullptr, /*n_vocab*/ 0, /*n_pos_per_embd*/ 1);
    for (int i = 0; i < n; ++i) {
        const int32_t idx = b.add_token(0);
        const float row[2] = { (float) i, 1.0f };
        const llama_pos pos[4] = { (llama_pos) i, 0, 0, 0 };
        if (idx < 0 || !b.set_token_embd(idx, { row, 1, 2 }) || !b.set_token_pos(idx, pos) || !b.set_output(idx, false)) {
            fprintf(stderr, "fill failed\n");
            exit(2);
        }
    }
    llama_batch_allocr ba(1);
    if (!ba.init(b, vocab, false)) {
        fprintf(stderr, "init failed\n");
        exit(2);
    }
    bool passed = false;
    ba.set_ubatch_cut(ba.find_cut(0, c, passed));
    ba.set_ubatch_cut_min_piece(n_min);
    ba.split_reset();
    std::vector<std::pair<uint32_t, llama_pos>> ubs;
    for (int guard = 0; guard < 4096; ++guard) {
        llama_ubatch ub = mode == SPLIT_SIMPLE ? ba.split_simple(n_ubatch) :
                          mode == SPLIT_EQUAL  ? ba.split_equal(n_ubatch, false, keep_tail) :
                                                 ba.split_seq(n_ubatch);
        if (ub.n_tokens == 0) {
            break;
        }
        ubs.emplace_back(ub.n_tokens, ub.pos[0]);
    }
    return ubs;
}

int main() {
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    int n_cases = 0, n_fail = 0, n_changed = 0;
    // the measured case: batch [13, 8210) of an 8,214-token prompt at -b 16384 -ub 1024, cut at 7186 (index 7173)
    {
        const auto off = split_all(8197, 7173, SPLIT_EQUAL, 1024, 0, 0);
        const auto on  = split_all(8197, 7173, SPLIT_EQUAL, 1024, 0, 256);
        printf("tail merge 8214 (piece 7173 + 1024): off");
        for (const auto & u : off) printf(" %u", u.first);
        printf("; on");
        for (const auto & u : on) printf(" %u", u.first);
        printf("\n");
        bool short_off = false, short_on = false;
        for (const auto & u : off) short_off = short_off || u.first < 256;
        for (const auto & u : on) short_on = short_on || u.first < 256;
        n_cases++;
        if (!short_off || short_on) {
            n_fail++;
            fprintf(stderr, "FAIL measured case: off must have the 5-token ubatch, on none\n");
        }
    }
    for (split_mode mode : { SPLIT_SIMPLE, SPLIT_EQUAL, SPLIT_SEQ }) {
        for (uint32_t ub : { 96u, 128u, 256u }) {
            for (uint32_t tail : { 0u, 2u }) {
                if (mode != SPLIT_EQUAL && tail > 0) {
                    continue;
                }
                const uint32_t n_min = std::max(33u, ub/4 + 1); // as llama-context: > llama_moe_cache::n_small_max (32), 2*n_min <= n_ubatch
                for (int n = 2; n <= 3*(int) ub + 40; ++n) {
                    for (int c : { n - (int) ub, n - 4, n/2 }) {
                        if (c < 1 || c >= n) {
                            continue;
                        }
                        const auto off = split_all(n, c, mode, ub, tail, 0);
                        const auto on  = split_all(n, c, mode, ub, tail, n_min);
                        n_cases++;
                        int pos = 0;
                        bool ok = true, cut_bound = false;
                        for (const auto & u : on) {
                            ok = ok && u.second == pos && u.first >= 1 && u.first <= ub;
                            if (u.second < c && c > (int) ub && n - (c - (int) ub - c % (int) ub) > (int) (ub + n_min)) {
                                ok = ok && u.first >= n_min;
                            }
                            pos += u.first;
                            cut_bound = cut_bound || pos == c;
                        }
                        ok = ok && pos == n && cut_bound;
                        // the second piece splits as off
                        std::vector<std::pair<uint32_t, llama_pos>> s_off, s_on;
                        for (const auto & u : off) if (u.second >= c) s_off.push_back(u);
                        for (const auto & u : on)  if (u.second >= c) s_on.push_back(u);
                        ok = ok && s_off == s_on;
                        const bool short_piece = c > (int) ub && c % (int) ub != 0 && c % (int) ub < (int) n_min &&
                            n - (c - (int) ub - c % (int) ub) > (int) (ub + n_min);
                        if (!short_piece && (mode != SPLIT_EQUAL || tail == 0)) {
                            ok = ok && on == off;
                        }
                        n_changed += on != off;
                        if (!ok) {
                            n_fail++;
                            if (n_fail <= 20) {
                                fprintf(stderr, "FAIL mode %d ub=%u tail=%u n=%d c=%d\n", (int) mode, ub, tail, n, c);
                            }
                        }
                    }
                }
            }
        }
    }
    printf("test-ubatch-cut-balance: %d cases, %d changed, %d failures\n", n_cases, n_changed, n_fail);
    if (n_changed == 0) {
        fprintf(stderr, "FAIL: nothing balanced, the test cannot see the change\n");
        return 1;
    }
    return n_fail == 0 ? 0 : 1;
}
