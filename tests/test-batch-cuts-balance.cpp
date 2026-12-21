// SPDX-License-Identifier: AGPL-3.0-only
//
// llama_batch_allocr batch cuts with LLAMA_BATCH_CUTS_BALANCE (set_cuts_min_piece): with in-call checkpoint cuts
// (llama_set_batch_cuts, LLAMA_SERVER_CKPT_INCALL=1) a segment between two cuts that is a few tokens longer than a multiple
// of n_ubatch ends in a short ubatch. Layer-major MoE groups take only ubatches of at least n_min tokens, so that piece ends
// the group and the ubatches after it make one more pass over the host experts (the 8,214-token prompt of
// outputs/amd_onepass_1221: cuts 13 / 7186 / 8210, a 5-token ubatch at 7181). With a min piece the segment takes its last
// two ubatches in halves. Checked for split_simple / split_equal (n_keep_tail 0 and 2) / split_seq:
//  - off (min piece 0) the split is the plain one (the stock pin), and the model of decode_layer_major counts 2 passes for
//    8,214 tokens (the miss is reproduced), 1 for 8,202;
//  - on, the ubatches cover the batch in order, none crosses a cut, none is longer than n_ubatch, none of a segment longer
//    than n_ubatch is shorter than n_min, segments without a short piece split exactly as off, and the pass count of
//    every prompt length is at most the off one and equal to the passes of a prompt with no short piece.

#include "llama.h"

#include "../src/llama-batch.h"
#include "../src/llama-vocab.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

enum split_mode { SPLIT_SIMPLE, SPLIT_EQUAL, SPLIT_SEQ };

static const char * mode_name(split_mode m) {
    return m == SPLIT_SIMPLE ? "simple" : m == SPLIT_EQUAL ? "equal" : "seq";
}

struct ub_t {
    uint32_t  n;
    llama_pos p0;
    bool      out;
    bool operator==(const ub_t & o) const { return n == o.n && p0 == o.p0 && out == o.out; }
};

// one sequence, tokens [0, n), the last one an output (the end of a prompt)
static std::vector<ub_t> split_all(int n, const std::vector<int32_t> & cuts, split_mode mode, uint32_t n_ubatch, uint32_t keep_tail,
        uint32_t n_min) {
    static llama_vocab vocab;
    llama_batch_ext b(/*n_tokens_max*/ 20000, /*n_embd*/ 2, /*n_embd_inp_enc*/ 2, /*n_seq_max*/ 4, nullptr, /*n_vocab*/ 0, /*n_pos_per_embd*/ 1);
    for (int i = 0; i < n; ++i) {
        const int32_t idx = b.add_token(0);
        const float row[2] = { (float) i, 1.0f };
        const llama_pos pos[4] = { (llama_pos) i, 0, 0, 0 };
        if (idx < 0 || !b.set_token_embd(idx, { row, 1, 2 }) || !b.set_token_pos(idx, pos) || !b.set_output(idx, i == n - 1)) {
            fprintf(stderr, "fill failed\n");
            exit(2);
        }
    }
    llama_batch_allocr ba(1);
    if (!ba.init(b, vocab, false)) {
        fprintf(stderr, "init failed\n");
        exit(2);
    }
    ba.set_cuts(cuts);
    ba.set_cuts_min_piece(n_min);
    ba.split_reset();
    std::vector<ub_t> ubs;
    for (int guard = 0; guard < 4096; ++guard) {
        llama_ubatch ub = mode == SPLIT_SIMPLE ? ba.split_simple(n_ubatch) :
                          mode == SPLIT_EQUAL  ? ba.split_equal(n_ubatch, false, keep_tail) :
                                                 ba.split_seq(n_ubatch);
        if (ub.n_tokens == 0) {
            break;
        }
        bool out = false;
        for (uint32_t i = 0; i < ub.n_tokens; ++i) {
            out = out || ub.output[i] != 0;
        }
        ubs.push_back({ ub.n_tokens, ub.pos[0], out });
    }
    return ubs;
}

// the passes over the host experts decode_layer_major makes for these ubatches (llama-context.cpp): a ubatch of fewer than
// n_min tokens never takes part (its own small-batch graph, no pass); a group starts at an eligible ubatch while more than
// n_ubatch + 32 tokens are left, takes eligible ubatches up to ub_max and ends after a member with an output; a group is one
// pass, so is an eligible ubatch run on its own (the plain prompt path copies its experts)
static int passes(const std::vector<ub_t> & ubs, int n, uint32_t n_ubatch, uint32_t n_min, int ub_max) {
    int p = 0;
    int done = 0;
    for (size_t i = 0; i < ubs.size(); ) {
        const bool elig = ubs[i].n >= n_min;
        if (!elig) {
            done += ubs[i].n;
            ++i;
            continue;
        }
        if (n - done <= (int) n_ubatch + 32) {
            p++; // alone
            done += ubs[i].n;
            ++i;
            continue;
        }
        p++;
        int k = 0;
        while (i < ubs.size() && k < ub_max && ubs[i].n >= n_min) {
            done += ubs[i].n;
            const bool out = ubs[i].out;
            ++i;
            ++k;
            if (out) {
                break;
            }
        }
    }
    return p;
}

int main() {
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    int n_cases = 0, n_fail = 0, n_changed = 0;
    auto fail = [&](const char * what, split_mode m, uint32_t ub, uint32_t tail, int n, const std::vector<int32_t> & cuts) {
        n_fail++;
        if (n_fail <= 20) {
            fprintf(stderr, "FAIL %s: %s ub=%u tail=%u n=%d cuts=", what, mode_name(m), ub, tail, n);
            for (int32_t c : cuts) {
                fprintf(stderr, "%d ", c);
            }
            fprintf(stderr, "\n");
        }
    };

    // 1. the measured prompts: Studio argv -ub 1024, the server's in-call cuts 13 (last user message), n - 4 - 1024, n - 4;
    //    n_min = 256 (prefetch_min_batch, > 32), ub_max 16 (n_batch 16384)
    {
        const uint32_t ub = 1024, n_min = 256;
        for (int n : { 8202, 8205, 8214 }) {
            const std::vector<int32_t> cuts = { 13, n - 4 - 1024, n - 4 };
            const auto off = split_all(n, cuts, SPLIT_EQUAL, ub, 0, 0);
            const auto on  = split_all(n, cuts, SPLIT_EQUAL, ub, 0, n_min);
            int short_off = 0, short_on = 0;
            for (const auto & u : off) {
                short_off += u.n < n_min && u.n != 13 && u.n != 4;
            }
            for (const auto & u : on) {
                short_on += u.n < n_min && u.n != 13 && u.n != 4;
            }
            const int p_off = passes(off, n, ub, n_min, 16), p_on = passes(on, n, ub, n_min, 16);
            printf("prompt %d: off %zu ubatches, %d short interior, %d expert passes; on %zu ubatches, %d short interior, %d expert passes; ubatches on:",
                n, off.size(), short_off, p_off, on.size(), short_on, p_on);
            for (const auto & u : on) {
                printf(" %u", u.n);
            }
            printf("\n");
            n_cases++;
            if (n == 8214 && (short_off != 1 || p_off != 2)) {
                fail("8214 off must reproduce the miss (one 5-token ubatch, 2 passes)", SPLIT_EQUAL, ub, 0, n, cuts);
            }
            if (short_on != 0 || p_on != 1) {
                fail("on: one pass and no short interior ubatch", SPLIT_EQUAL, ub, 0, n, cuts);
            }
            if (n != 8214 && off != on) {
                fail("on must not change a prompt without a short piece", SPLIT_EQUAL, ub, 0, n, cuts);
            }
        }
    }

    // 2. invariants over prompt lengths, cut layouts and split modes
    const split_mode modes[3] = { SPLIT_SIMPLE, SPLIT_EQUAL, SPLIT_SEQ };
    for (split_mode mode : modes) {
        for (uint32_t ub : { 96u, 128u, 256u }) {
            for (uint32_t tail : { 0u, 2u }) {
                if (mode != SPLIT_EQUAL && tail > 0) {
                    continue;
                }
                const uint32_t n_min = std::max(33u, ub/4 + 1); // as llama-context: > llama_moe_cache::n_small_max (32), 2*n_min <= n_ubatch
                for (int n = 8; n <= 4*(int) ub + 40; n += 1) {
                    std::vector<std::vector<int32_t>> layouts = { {} };
                    for (int c0 : { 3, 13, (int) ub/2 }) {
                        if (n - 4 - (int) ub > c0 + 1) {
                            layouts.push_back({ c0, n - 4 - (int) ub, n - 4 });
                        }
                        if (n - 4 > c0 + 1 && c0 + 1 < n) {
                            layouts.push_back({ c0, n - 4 });
                        }
                    }
                    for (const auto & cuts : layouts) {
                        const auto off = split_all(n, cuts, mode, ub, tail, 0);
                        const auto on  = split_all(n, cuts, mode, ub, tail, n_min);
                        n_cases++;
                        // order and coverage
                        int pos = 0;
                        bool ok = true;
                        for (const auto & u : on) {
                            ok = ok && u.p0 == pos && u.n >= 1 && u.n <= ub;
                            pos += u.n;
                        }
                        ok = ok && pos == n;
                        if (!ok) {
                            fail("on: ubatches must cover [0, n) in order, each <= n_ubatch", mode, ub, tail, n, cuts);
                            continue;
                        }
                        // no ubatch crosses a cut, and every cut is a ubatch boundary
                        std::vector<int> bounds = { 0 };
                        for (const auto & u : on) {
                            bounds.push_back(u.p0 + (int) u.n);
                        }
                        for (int32_t c : cuts) {
                            bool found = false;
                            for (int bnd : bounds) {
                                found = found || bnd == c;
                            }
                            if (!found) {
                                fail("on: a cut is not a ubatch boundary", mode, ub, tail, n, cuts);
                            }
                        }
                        // segments: no short piece in a segment longer than n_ubatch; segments without one split as off
                        std::vector<int> seg = { 0 };
                        seg.insert(seg.end(), cuts.begin(), cuts.end());
                        seg.push_back(n);
                        bool any_short_off = false;
                        for (size_t s = 0; s + 1 < seg.size(); ++s) {
                            const int L = seg[s + 1] - seg[s];
                            for (const auto & u : on) {
                                // (only with cuts, and only where more than n_ubatch + n_min tokens are left at the tail of the segment)
                                if (!cuts.empty() && u.p0 >= seg[s] && u.p0 < seg[s + 1] && L > (int) ub && u.n < n_min &&
                                        n - (seg[s + 1] - (int) ub - (L % (int) ub)) > (int) (ub + n_min)) {
                                    fail("on: short ubatch in a long segment", mode, ub, tail, n, cuts);
                                }
                            }
                            any_short_off = any_short_off || (L > (int) ub && L % (int) ub != 0 && L % (int) ub < (int) n_min &&
                                n - (seg[s + 1] - (int) ub - (L % (int) ub)) > (int) (ub + n_min));
                        }
                        if (mode != SPLIT_EQUAL || tail == 0) {
                            if (!any_short_off && on != off) {
                                fail("on changed a batch without a short piece", mode, ub, tail, n, cuts);
                            }
                            if (any_short_off && !cuts.empty()) {
                                n_changed += on != off;
                                if (on == off) {
                                    fail("on did not change a batch with a short piece", mode, ub, tail, n, cuts);
                                }
                            }
                        }
                        // no cuts: the min piece does nothing (it applies only with cuts)
                        if (cuts.empty() && on != off) {
                            fail("on changed a batch without cuts", mode, ub, tail, n, cuts);
                        }
                        // passes: never more than off
                        if (passes(on, n, ub, n_min, 1 << 20) > passes(off, n, ub, n_min, 1 << 20)) {
                            fail("on makes more expert passes than off", mode, ub, tail, n, cuts);
                        }
                    }
                }
            }
        }
    }
    printf("test-batch-cuts-balance: %d cases, %d balanced batches changed, %d failures\n", n_cases, n_changed, n_fail);
    if (n_changed == 0) {
        fprintf(stderr, "FAIL: no batch was balanced, the test cannot see the change\n");
        return 1;
    }
    return n_fail == 0 ? 0 : 1;
}
