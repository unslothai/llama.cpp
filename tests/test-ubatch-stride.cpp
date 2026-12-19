// SPDX-License-Identifier: AGPL-3.0-only
//
// llama_batch_allocr::set_ubatch_stride (LLAMA_MOE_LAYER_MAJOR_STRIDE=1): a one-sequence batch of a grown n_batch must split into
// exactly the ubatches its pieces of the old n_batch gave when they were submitted one by one (n_keep_tail included), for
// split_simple, split_equal and split_seq; a batch of several sequence sets must not change. The kill switch (stride 0) must
// give the plain split, which differs from the piecewise one, so the comparison can fail.

#include "llama.h"

#include "../src/llama-batch.h"
#include "../src/llama-vocab.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

enum split_mode { SPLIT_SIMPLE, SPLIT_EQUAL, SPLIT_SEQ };

static const char * mode_name(split_mode m) {
    return m == SPLIT_SIMPLE ? "simple" : m == SPLIT_EQUAL ? "equal" : "seq";
}

// tokens [p0, p0 + n) of sequence 0 (or alternating sequences 0 and 1 when two_seqs), output on the last one
static bool fill(llama_batch_ext & b, int p0, int n, bool two_seqs) {
    for (int i = 0; i < n; ++i) {
        const llama_seq_id s = two_seqs ? (llama_seq_id) (i % 2) : 0;
        const int32_t idx = b.add_token(s);
        if (idx < 0) {
            return false;
        }
        const float row[2] = { (float) (p0 + i), 1.0f };
        const llama_pos pos[4] = { two_seqs ? (llama_pos) ((p0 + i)/2) : (llama_pos) (p0 + i), 0, 0, 0 };
        if (!b.set_token_embd(idx, { row, 1, 2 }) || !b.set_token_pos(idx, pos) || !b.set_output(idx, i == n - 1)) {
            return false;
        }
    }
    return true;
}

// the sizes and first positions of the ubatches of one batch
static std::vector<std::pair<uint32_t, llama_pos>> split_all(int p0, int n, bool two_seqs, split_mode mode, uint32_t n_ubatch,
        uint32_t keep_tail, uint32_t stride) {
    static llama_vocab vocab;
    llama_batch_ext b(/*n_tokens_max*/ 512, /*n_embd*/ 2, /*n_embd_inp_enc*/ 2, /*n_seq_max*/ 4, nullptr, /*n_vocab*/ 0, /*n_pos_per_embd*/ 1);
    std::vector<std::pair<uint32_t, llama_pos>> out;
    if (!fill(b, p0, n, two_seqs)) {
        fprintf(stderr, "fill failed\n");
        exit(2);
    }
    llama_batch_allocr ba(1);
    if (!ba.init(b, vocab, false)) {
        fprintf(stderr, "init failed\n");
        exit(2);
    }
    ba.set_ubatch_stride(stride);
    ba.split_reset();
    for (int guard = 0; guard < 1024; ++guard) {
        llama_ubatch ub = mode == SPLIT_SIMPLE ? ba.split_simple(n_ubatch) :
                          mode == SPLIT_EQUAL  ? ba.split_equal(n_ubatch, false, keep_tail) :
                                                 ba.split_seq(n_ubatch);
        if (ub.n_tokens == 0) {
            break;
        }
        out.emplace_back(ub.n_tokens, ub.pos[0]);
    }
    return out;
}

int main() {
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);

    int n_cases = 0, n_fail = 0, n_plain_differs = 0, n_multi = 0;
    const split_mode modes[3] = { SPLIT_SIMPLE, SPLIT_EQUAL, SPLIT_SEQ };
    for (split_mode mode : modes) {
        for (uint32_t ub : { 3u, 4u, 5u, 6u, 7u }) {
            for (uint32_t stride : { 4u, 6u, 8u, 10u }) {
                if (ub > stride) {
                    continue; // n_ubatch <= n_batch, as llama_context clamps it
                }
                for (uint32_t tail : { 0u, 1u, 2u, 3u }) {
                    if (mode != SPLIT_EQUAL && tail > 0) {
                        continue;
                    }
                    if (tail >= ub) {
                        continue; // split_equal asserts n_ubatch > n_keep_tail
                    }
                    for (int n = 1; n <= 7*(int) stride + 3; ++n) {
                        // reference: the pieces of the old n_batch submitted one by one
                        std::vector<std::pair<uint32_t, llama_pos>> ref;
                        for (int p0 = 0; p0 < n; p0 += (int) stride) {
                            const auto part = split_all(p0, std::min<int>((int) stride, n - p0), false, mode, ub, tail, 0);
                            ref.insert(ref.end(), part.begin(), part.end());
                        }
                        const auto got   = split_all(0, n, false, mode, ub, tail, stride);
                        const auto plain = split_all(0, n, false, mode, ub, tail, 0);
                        n_cases++;
                        if (got != ref) {
                            n_fail++;
                            if (n_fail <= 10) {
                                fprintf(stderr, "FAIL %s ub=%u stride=%u tail=%u n=%d: %zu ubatches, piecewise %zu\n",
                                    mode_name(mode), ub, stride, tail, n, got.size(), ref.size());
                            }
                        }
                        if (plain != ref) {
                            n_plain_differs++;
                        }
                        // two sequence sets: the stride does not apply
                        if (n >= 2 && mode != SPLIT_SEQ) {
                            const auto m_on  = split_all(0, n, true, mode, ub, 0, stride);
                            const auto m_off = split_all(0, n, true, mode, ub, 0, 0);
                            n_multi++;
                            if (m_on != m_off) {
                                n_fail++;
                                if (n_fail <= 10) {
                                    fprintf(stderr, "FAIL two seqs %s ub=%u stride=%u n=%d: the stride changed the split\n",
                                        mode_name(mode), ub, stride, n);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // the stride matters exactly when n_ubatch does not divide it: the plain split must then differ in some cases
    printf("test-ubatch-stride: %d one-sequence cases, %d two-sequence cases, %d failures; the plain split (stride 0) differs from "
        "the piecewise one in %d cases\n", n_cases, n_multi, n_fail, n_plain_differs);
    if (n_plain_differs == 0) {
        fprintf(stderr, "FAIL: the plain split never differs, the test cannot detect a missing stride\n");
        return 1;
    }
    return n_fail == 0 ? 0 : 1;
}
