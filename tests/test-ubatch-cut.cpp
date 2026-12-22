// SPDX-License-Identifier: AGPL-3.0-only
//
// llama_batch_allocr ubatch cut (llama_set_ubatch_cut, LLAMA_SERVER_LM_TAIL_MERGE=1): a one-sequence batch [0, n) cut at c
// must split into exactly the ubatches of the two batches [0, c) and [c, n) submitted one by one (n_keep_tail included),
// for split_simple, split_equal and split_seq; a batch of two sequence sets must not change; find_cut must locate the
// interior token only and report a passed position. The kill switch (no cut) gives the plain split, which differs from
// the two-batch one in some cases, so the comparison can fail.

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

// tokens [p0, p0 + n) of sequence 0 (or alternating sequences 0 and 1 when two_seqs), no outputs
static bool fill(llama_batch_ext & b, int p0, int n, bool two_seqs) {
    for (int i = 0; i < n; ++i) {
        const llama_seq_id s = two_seqs ? (llama_seq_id) (i % 2) : 0;
        const int32_t idx = b.add_token(s);
        if (idx < 0) {
            return false;
        }
        const float row[2] = { (float) (p0 + i), 1.0f };
        const llama_pos pos[4] = { two_seqs ? (llama_pos) ((p0 + i)/2) : (llama_pos) (p0 + i), 0, 0, 0 };
        if (!b.set_token_embd(idx, { row, 1, 2 }) || !b.set_token_pos(idx, pos) || !b.set_output(idx, false)) {
            return false;
        }
    }
    return true;
}

struct split_result {
    std::vector<std::pair<uint32_t, llama_pos>> ubs; // size and first position of each ubatch
    uint32_t n_cut  = 0;
    bool     passed = false;
};

// cut_pos < 0: no cut (the kill switch)
static split_result split_all(int p0, int n, bool two_seqs, split_mode mode, uint32_t n_ubatch, uint32_t keep_tail, llama_pos cut_pos) {
    static llama_vocab vocab;
    llama_batch_ext b(/*n_tokens_max*/ 512, /*n_embd*/ 2, /*n_embd_inp_enc*/ 2, /*n_seq_max*/ 4, nullptr, /*n_vocab*/ 0, /*n_pos_per_embd*/ 1);
    split_result res;
    if (!fill(b, p0, n, two_seqs)) {
        fprintf(stderr, "fill failed\n");
        exit(2);
    }
    llama_batch_allocr ba(1);
    if (!ba.init(b, vocab, false)) {
        fprintf(stderr, "init failed\n");
        exit(2);
    }
    if (cut_pos >= 0) {
        res.n_cut = ba.find_cut(0, cut_pos, res.passed);
        ba.set_ubatch_cut(res.n_cut);
    }
    ba.split_reset();
    for (int guard = 0; guard < 1024; ++guard) {
        llama_ubatch ub = mode == SPLIT_SIMPLE ? ba.split_simple(n_ubatch) :
                          mode == SPLIT_EQUAL  ? ba.split_equal(n_ubatch, false, keep_tail) :
                                                 ba.split_seq(n_ubatch);
        if (ub.n_tokens == 0) {
            break;
        }
        res.ubs.emplace_back(ub.n_tokens, ub.pos[0]);
    }
    return res;
}

int main() {
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);

    int n_cases = 0, n_fail = 0, n_plain_differs = 0, n_multi = 0, n_find = 0;
    const split_mode modes[3] = { SPLIT_SIMPLE, SPLIT_EQUAL, SPLIT_SEQ };
    for (split_mode mode : modes) {
        for (uint32_t ub : { 2u, 3u, 4u, 5u, 7u, 8u }) {
            for (uint32_t tail : { 0u, 1u, 2u, 3u }) {
                if ((mode != SPLIT_EQUAL && tail > 0) || tail >= ub) {
                    continue; // split_equal asserts n_ubatch > n_keep_tail
                }
                for (int p0 : { 0, 37 }) {
                    for (int n = 2; n <= 40; ++n) {
                        for (int c = 1; c < n; ++c) {
                            // reference: the two batches submitted one by one
                            auto ref = split_all(p0, c, false, mode, ub, tail, -1).ubs;
                            const auto second = split_all(p0 + c, n - c, false, mode, ub, tail, -1).ubs;
                            ref.insert(ref.end(), second.begin(), second.end());

                            const auto got   = split_all(p0, n, false, mode, ub, tail, p0 + c);
                            const auto plain = split_all(p0, n, false, mode, ub, tail, -1).ubs;
                            n_cases++;
                            if (got.ubs != ref || got.n_cut != (uint32_t) c || !got.passed) {
                                n_fail++;
                                if (n_fail <= 10) {
                                    fprintf(stderr, "FAIL %s ub=%u tail=%u p0=%d n=%d c=%d: %zu ubatches, two batches %zu, n_cut %u passed %d\n",
                                        mode_name(mode), ub, tail, p0, n, c, got.ubs.size(), ref.size(), got.n_cut, (int) got.passed);
                                }
                            }
                            if (plain != ref) {
                                n_plain_differs++;
                            }
                            // two sequence sets: the cut does not apply
                            if (mode != SPLIT_SEQ && tail == 0) {
                                const auto m_on  = split_all(p0, n, true, mode, ub, 0, (p0 + c)/2);
                                const auto m_off = split_all(p0, n, true, mode, ub, 0, -1);
                                n_multi++;
                                if (m_on.ubs != m_off.ubs || m_on.n_cut != 0) {
                                    n_fail++;
                                    if (n_fail <= 10) {
                                        fprintf(stderr, "FAIL two seqs %s ub=%u n=%d c=%d: the cut changed the split\n", mode_name(mode), ub, n, c);
                                    }
                                }
                            }
                        }
                        // find_cut: the first token is not a cut (but is passed), a later position is neither, an earlier one is passed
                        {
                            const auto first = split_all(p0, n, false, mode, ub, tail, p0);
                            const auto after = split_all(p0, n, false, mode, ub, tail, p0 + n);
                            const auto before = split_all(p0 + 1, n, false, mode, ub, tail, p0);
                            const auto plain = split_all(p0, n, false, mode, ub, tail, -1).ubs;
                            n_find++;
                            if (first.n_cut != 0 || !first.passed || first.ubs != plain ||
                                after.n_cut != 0 || after.passed || after.ubs != plain ||
                                before.n_cut != 0 || !before.passed) {
                                n_fail++;
                                if (n_fail <= 10) {
                                    fprintf(stderr, "FAIL find_cut %s ub=%u p0=%d n=%d\n", mode_name(mode), ub, p0, n);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    printf("test-ubatch-cut: %d one-sequence cases, %d two-sequence cases, %d find_cut cases, %d failures; the plain split (no cut) "
        "differs from the two-batch one in %d cases\n", n_cases, n_multi, n_find, n_fail, n_plain_differs);
    if (n_plain_differs == 0) {
        fprintf(stderr, "FAIL: the plain split never differs, the test cannot detect a missing cut\n");
        return 1;
    }
    return n_fail == 0 ? 0 : 1;
}
