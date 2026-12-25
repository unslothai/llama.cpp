// SPDX-License-Identifier: AGPL-3.0-only
// lookup extension after a model draft (LLAMA_SPEC_EXTEND): the lookup and the row policy, no model needed
// run with no argument: the switch must read 0 (off); with "on" under LLAMA_SPEC_EXTEND=16 it must read 16

#include "common.h"
#include "speculative.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int n_fail = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); n_fail++; } } while (0)

static llama_tokens toks(std::initializer_list<llama_token> l) { return llama_tokens(l); }

static void test_lookup() {
    // hist: 1..10, then 1 2 3 again as the tail: the match ends at 3 (index 2), the continuation is 4 5 6 ...
    const llama_tokens hist = toks({ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 });
    {
        const auto out = common_speculative_extend_lookup(hist, toks({ 1, 2, 3 }), 3, 4, 0);
        CHECK(out == toks({ 4, 5, 6, 7 }));
    }
    // too short a match
    {
        const auto out = common_speculative_extend_lookup(hist, toks({ 9, 2, 3 }), 3, 4, 0);
        CHECK(out.empty());
    }
    // the latest occurrence wins: 5 6 7 | ... | 5 6 9 | ... tail 5 6 -> continue after the later "5 6"
    {
        const llama_tokens h = toks({ 5, 6, 7, 0, 5, 6, 9, 0 });
        const auto out = common_speculative_extend_lookup(h, toks({ 5, 6 }), 2, 2, 0);
        CHECK(out == toks({ 9, 0 }));
    }
    // the continuation stops at n_ext and may run into the tail
    {
        const llama_tokens h = toks({ 1, 2, 3, 4 });
        const auto out = common_speculative_extend_lookup(h, toks({ 1, 2 }), 2, 8, 0);
        // S = 1 2 3 4 1 2: match at j=1, continuation 3 4 1 2 then periodic 3 4 1 2
        CHECK(out == toks({ 3, 4, 1, 2, 3, 4, 1, 2 }));
    }
    // a run continues periodically: 7 7 7 7 with key 7 7 -> 7s
    {
        const auto out = common_speculative_extend_lookup(toks({ 7, 7, 7 }), toks({ 7 }), 2, 5, 0);
        CHECK(out == toks({ 7, 7, 7, 7, 7 }));
    }
    // the window bounds the search
    {
        llama_tokens h = toks({ 1, 2, 3, 4, 5 });
        for (int i = 0; i < 100; ++i) {
            h.push_back(100 + i);
        }
        CHECK(!common_speculative_extend_lookup(h, toks({ 1, 2, 3 }), 3, 2, 0).empty());
        CHECK( common_speculative_extend_lookup(h, toks({ 1, 2, 3 }), 3, 2, 50).empty());
        CHECK(!common_speculative_extend_lookup(h, toks({ 1, 2, 3 }), 3, 2, 105).empty());
    }
    // the key itself is never its own match, empty inputs, null tokens
    CHECK(common_speculative_extend_lookup(toks({}), toks({ 1, 2, 3 }), 3, 4, 0).empty());
    CHECK(common_speculative_extend_lookup(toks({ 1, 2 }), toks({}), 3, 4, 0).empty());
    CHECK(common_speculative_extend_lookup(toks({ 1, 2, 3, 4 }), toks({ 1, 2, 3 }), 3, 0, 0).empty());
    CHECK(common_speculative_extend_lookup(toks({ 1, -1, 3 }), toks({ 1, -1 }), 2, 4, 0).empty());
    {
        // a null token in the continuation ends it
        const auto out = common_speculative_extend_lookup(toks({ 1, 2, 3, -1, 5 }), toks({ 1, 2 }), 2, 4, 0);
        CHECK(out == toks({ 3 }));
    }
}

// one verify step: draft of n_model model rows (+ the rows the policy asks for, as if the lookup found them all),
// the target accepts n_acc of them; returns the extension rows used
static int32_t step(common_speculative_extend_state & st, int32_t n_model, int32_t n_acc, int32_t n_max) {
    const int32_t n_ext = common_speculative_extend_rows(st, n_max);
    st.n_draft = n_model + n_ext;
    st.n_ext   = n_ext;
    common_speculative_extend_accept(st, std::min(n_acc, st.n_draft), n_max);
    return n_ext;
}

static void test_policy() {
    // off: never any rows, whatever is accepted
    {
        common_speculative_extend_state st;
        for (int i = 0; i < 10; ++i) {
            CHECK(step(st, 3, 3, 0) == 0);
        }
    }
    const int32_t N = 16;
    common_speculative_extend_state st;
    CHECK(step(st, 3, 1, N) == 0);            // partial accept: not armed
    CHECK(!st.armed);
    CHECK(step(st, 3, 3, N) == 0);            // full accept: armed for the next step
    CHECK(st.armed);
    CHECK(step(st, 3, 100, N) == 4);          // starts at 4 rows, all taken
    CHECK(step(st, 3, 100, N) == 8);          // doubles
    CHECK(step(st, 3, 100, N) == 16);         // up to N
    CHECK(step(st, 3, 100, N) == 16);         // stays at N
    CHECK(step(st, 3, 3 + 9, N) == 16);       // took 9 of 16: kept, still armed
    CHECK(st.armed && st.cool == 0);
    CHECK(step(st, 3, 3 + 2, N) == 16);       // took 2 of 16: back off, cooldown 4
    CHECK(!st.armed && st.cool == 4 && st.cool_next == 8);
    // cooldown: full accepts arm the sequence but no rows until the cooldown has run out
    int32_t used = 0;
    for (int i = 0; i < 4; ++i) {
        used += step(st, 3, 3, N);
    }
    CHECK(used == 0 && st.cool == 0 && st.armed);
    CHECK(step(st, 3, 0, N) == 4);            // restarts at 4; rejected at once: cooldown 8
    CHECK(st.cool == 8 && st.cool_next == 16);
    // repeated failures: the cooldown doubles up to 64
    for (int k = 0; k < 6; ++k) {
        while (st.cool > 0) {
            step(st, 3, 3, N);
        }
        CHECK(step(st, 3, 3, N) == 4);        // rows only after a full accept with no cooldown left... (armed)
    }
    CHECK(st.cool_next == 64);
    // a success resets the cooldown ramp
    while (st.cool > 0) {
        step(st, 3, 3, N);
    }
    CHECK(step(st, 3, 100, N) == 4);
    CHECK(st.cool_next == 4 && st.n_rows == 8);
    // a step with no draft disarms
    st.n_draft = 0;
    st.n_ext   = 0;
    common_speculative_extend_accept(st, 0, N);
    CHECK(!st.armed);
    CHECK(common_speculative_extend_rows(st, N) == 0);
    // N below the start value
    common_speculative_extend_state s2;
    step(s2, 2, 2, 2);
    CHECK(step(s2, 2, 100, 2) == 2);
    CHECK(step(s2, 2, 100, 2) == 2);
}

// the verify batch of an extended draft must fit the output rows of the target context (o1 r70: the r51 build sized
// them with common_speculative_n_max, so the first extension failed the decode with "backend sampling supports at most
// 3 outputs per sequence (seq_id 0 had 4)" -> HTTP 500, or hit GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max))
static void test_output_bound(bool on) {
    const int32_t n_batch = 2048;
    const int32_t n_parallel = 4;

    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    params.draft.n_max = 2;

    const int32_t n_old = common_speculative_n_max(&params);
    const int32_t n_new = common_speculative_n_max_verify(&params);
    const auto lim_old = common_speculative_get_output_limits(n_batch, n_parallel, n_old);
    const auto lim_new = common_speculative_get_output_limits(n_batch, n_parallel, n_new);

    if (!on) {
        // off: bit-identical sizing
        CHECK(n_new == n_old);
        CHECK(lim_new.per_seq == lim_old.per_seq && lim_new.total == lim_old.total);
    } else {
        CHECK(n_new == 2 + 16);
        CHECK(lim_new.per_seq == 1 + 2 + 16);
        CHECK(lim_new.total == n_parallel * (1 + 2 + 16));
    }

    // a lookup type never gets extension rows; a larger lookup n_max stays the bound
    {
        common_params_speculative p2;
        p2.types = { COMMON_SPECULATIVE_TYPE_NGRAM_MOD };
        CHECK(common_speculative_n_max_verify(&p2) == common_speculative_n_max(&p2));
        p2.types = { COMMON_SPECULATIVE_TYPE_NGRAM_MOD, COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        p2.draft.n_max = 2;
        CHECK(common_speculative_n_max_verify(&p2) == std::max(common_speculative_n_max(&p2), on ? 2 + 16 : 0));
    }

    // replay the policy on a copy prompt with every draft accepted, applying the clamps of
    // common_speculative_extend_drafts (n_rs_seq bound ext_cap and the output bound ext_out)
    const int32_t n_ext_max = common_speculative_extend_max();
    const int32_t ext_cap   = params.need_n_rs_seq();
    const int32_t ext_out   = n_new;

    llama_tokens hist;
    for (int r = 0; r < 2; ++r) {
        for (int i = 0; i < 300; ++i) {
            hist.push_back(1000 + i);
        }
    }
    // the second copy is being regenerated: the history ends 20 tokens into it
    hist.resize(300 + 20);

    common_speculative_extend_state st;
    int32_t n_over_old = 0;
    int32_t n_ext_rows = 0;
    for (int step = 0; step < 40; ++step) {
        const llama_token id_last = hist.back() + 1;
        llama_tokens draft = { id_last + 1, id_last + 2 }; // the model draft (n_max = 2), right on the copy

        int32_t n_add = common_speculative_extend_rows(st, n_ext_max);
        n_add = std::min(n_add, ext_cap - (int32_t) draft.size());
        n_add = std::min(n_add, ext_out - (int32_t) draft.size());
        llama_tokens cont;
        if (n_add > 0) {
            llama_tokens tail = { id_last };
            tail.insert(tail.end(), draft.begin(), draft.end());
            cont = common_speculative_extend_lookup(hist, tail, 8, n_add, 65536);
        }
        st.n_draft = (int32_t) (draft.size() + cont.size());
        st.n_ext   = (int32_t) cont.size();
        n_ext_rows += st.n_ext;

        const int32_t n_outputs = 1 + st.n_draft; // id_last + every draft row
        CHECK(n_outputs <= lim_new.per_seq);
        n_over_old += n_outputs > lim_old.per_seq;

        // everything accepted: id_last + draft enter the history
        hist.push_back(id_last);
        for (int32_t i = 0; i < st.n_draft; ++i) {
            hist.push_back(hist.back() + 1);
        }
        common_speculative_extend_accept(st, st.n_draft, n_ext_max); // a full accept arms the next extension
    }
    if (on) {
        // the r51 sizing would have failed these steps; the new bound holds them
        CHECK(n_ext_rows > 0);
        CHECK(n_over_old > 0);
        printf("output bound: %d of 40 copy steps exceed the r51 per-seq outputs (%d), all fit %d; %d rows appended\n",
                n_over_old, lim_old.per_seq, lim_new.per_seq, n_ext_rows);
    } else {
        CHECK(n_ext_rows == 0);
        CHECK(n_over_old == 0);
    }
}

// LLAMA_SPEC_LONG_ROWS: the drafts above the model drafter's length share the rows of a verify step
static void test_share_rows() {
    const auto run = [](std::vector<int32_t> n, int32_t n_base, int32_t n_rows, const std::vector<int32_t> & want, int32_t want_left) {
        const auto before = n;
        const int32_t left = common_speculative_share_rows(n, n_base, n_rows);
        CHECK(n == want);
        CHECK(left == want_left);
        int32_t used = 0;
        for (size_t i = 0; i < n.size(); ++i) {
            CHECK(n[i] <= before[i]);                      // never longer
            CHECK(n[i] >= std::min(before[i], n_base));    // the model drafter's length is always there
            used += std::max(0, n[i] - n_base);
        }
        CHECK(used + left == std::max(0, n_rows));
    };
    run({ 64 },             2, 64, { 64 },             2);  // one chat that copies has all rows
    run({ 64, 2, 1, 0 },    2, 64, { 64, 2, 1, 0 },    2);
    run({ 64, 64 },         2, 64, { 34, 34 },         0);  // two share them
    run({ 64, 64, 64, 64 }, 2, 64, { 18, 18, 18, 18 }, 0);
    run({ 64, 10, 64 },     2, 64, { 30, 10, 30 },     0);  // what the short one leaves goes to the others
    run({ 64, 64, 64 },     2,  2, { 2, 3, 3 },        0);  // fewer rows than chats: the model drafter's length stays
    run({ 64, 64 },         0,  4, { 2, 2 },           0);  // no model drafter
    run({ 64, 3 },          2,  0, { 2, 2 },           0);
    run({ 2, 1 },           2, 64, { 2, 1 },          64);
    run({},                 2, 64, {},                64);

    // step by step like llama-server: chat 0 copies a long text from step 0, chat 1 writes new text (the model drafter's
    // two tokens), chat 2 joins in step 5 and copies too, chat 3 joins in step 8 with new text. Chat 0's draft of step 6 is
    // rejected in part, so step 7 replays 20 tokens of it, which the server leaves whole
    const int32_t n_base = 2, n_rows = 64;
    for (int step = 0; step < 12; ++step) {
        const int32_t n_replay = step == 7 ? 20 : 0;
        std::vector<int32_t> n;
        if (n_replay == 0) { n.push_back(64); }
        n.push_back(2);
        if (step >= 5) { n.push_back(64); }
        if (step >= 8) { n.push_back(2); }
        common_speculative_share_rows(n, n_base, n_rows - std::max(0, n_replay - n_base));

        size_t i = 0;
        const int32_t n0 = n_replay == 0 ? n[i++] : n_replay;
        const int32_t n1 = n[i++];
        const int32_t n2 = step >= 5 ? n[i++] : 0;
        const int32_t n3 = step >= 8 ? n[i++] : 0;
        CHECK(n1 == 2);                               // the copies take nothing from the chat that writes new text
        CHECK(step < 8 || n3 == 2);
        CHECK(n0 == (step < 5 ? 64 : step == 7 ? 20 : 34));  // alone: the whole draft; the other half from the step chat 2 joins
        CHECK(step < 5 || n2 == (step == 7 ? 48 : 34)); // the chat that joins gets its half at once, the rest beside a replay
        CHECK(4 + n0 + n1 + n2 + n3 <= 4*(1 + n_base) + n_rows); // never more rows than the context has
    }

    common_params_speculative p;
    p.draft.n_max = 2;
    p.types = { COMMON_SPECULATIVE_TYPE_NGRAM_MOD, COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    CHECK(common_speculative_n_max_base(&p) == 2);
    p.types = { COMMON_SPECULATIVE_TYPE_NGRAM_MOD };
    CHECK(common_speculative_n_max_base(&p) == 0);
}

int main(int argc, char ** argv) {
    const bool on = argc > 1 && strcmp(argv[1], "on") == 0;

    // the switch: off unless LLAMA_SPEC_EXTEND is set, and need_n_rs_seq is unchanged when off
    common_params_speculative params;
    params.types   = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    params.draft.n_max = 3;
    if (on) {
        CHECK(common_speculative_extend_max() == 16);
        CHECK(params.need_n_rs_seq() == 3 + 16);
    } else {
        CHECK(getenv("LLAMA_SPEC_EXTEND") != nullptr || common_speculative_extend_max() == 0);
        CHECK(getenv("LLAMA_SPEC_EXTEND") != nullptr || params.need_n_rs_seq() == 3);
    }
    params.types = { COMMON_SPECULATIVE_TYPE_NGRAM_MOD };
    CHECK(params.need_n_rs_seq() == 0);

    test_lookup();
    test_policy();
    test_output_bound(on);
    test_share_rows();

    if (n_fail == 0) {
        printf("test-speculative-extend (%s): OK\n", on ? "on" : "off");
        return 0;
    }
    fprintf(stderr, "test-speculative-extend: %d failure(s)\n", n_fail);
    return 1;
}
