// SPDX-License-Identifier: AGPL-3.0-only
// LLAMA_MTP_KV_WINDOW: the K/V cache of an MTP head that is smaller than the context (llama_kv_cache::set_draft_window). A full cache
// gives up old cells of its longest sequences, idle ones first: no batch may be refused, every sequence keeps its first tokens and an
// unbroken run of its newest, short sequences lose nothing, and the last row of each is always there. Prompts, single-token steps, drafts that
// are taken back, new chats and restored states in random order. Without the window the same schedules must be refused.
// No model file: a one-layer cache built from hparams, as test-kv-cache does.

#include "llama-kv-cache.h"
#include "llama-model.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

static void init_model(llama_model & model) {
    model.hparams = {};
    model.hparams.n_layer_all        = 1;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(1);
}

// one ubatch: runs of (seq, first pos, n tokens)
struct ub_data {
    std::vector<llama_token>    token;
    std::vector<llama_pos>      pos;
    std::vector<int32_t>        n_seq_id;
    std::vector<llama_seq_id>   seq;
    std::vector<llama_seq_id *> seq_ids;
    std::vector<int8_t>         output;
    std::vector<llama_seq_id>   seq_unq;
    int32_t                     seq_idx[LLAMA_MAX_SEQ];
    llama_ubatch                ub = {};

    struct run { llama_seq_id s; llama_pos p0; uint32_t n; };

    explicit ub_data(const std::vector<run> & runs) {
        std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
        for (const auto & r : runs) {
            for (uint32_t i = 0; i < r.n; ++i) {
                token.push_back(1);
                pos.push_back(r.p0 + (llama_pos) i);
                n_seq_id.push_back(1);
                seq.push_back(r.s);
                output.push_back(i == r.n - 1);
            }
            seq_idx[r.s] = (int32_t) seq_unq.size();
            seq_unq.push_back(r.s);
        }
        for (auto & s : seq) {
            seq_ids.push_back(&s);
        }

        ub.b_equal_seqs = runs.size() == 1;
        ub.n_tokens     = (uint32_t) token.size();
        ub.n_seq_tokens = runs.size() == 1 ? ub.n_tokens : 1;
        ub.n_seqs       = runs.size() == 1 ? 1 : ub.n_tokens;
        ub.n_seqs_unq   = (uint32_t) seq_unq.size();
        ub.n_pos        = 1;
        ub.token        = token.data();
        ub.pos          = pos.data();
        ub.n_seq_id     = n_seq_id.data();
        ub.seq_id       = seq_ids.data();
        ub.seq_id_unq   = seq_unq.data();
        ub.seq_idx      = seq_idx;
        ub.output       = output.data();
    }
};

static const uint32_t N_CELLS  = 1024;
static const uint32_t N_UBATCH = 64;
static const uint32_t N_FIRST  = 16; // a quarter of the share of an idle chat, N_CELLS/16

static std::unique_ptr<llama_kv_cache> make(const llama_model & model, uint32_t n_seq, bool window) {
    auto kv = std::make_unique<llama_kv_cache>(model, false, model.hparams, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true, N_CELLS,
            n_seq, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
    if (window) {
        kv->set_draft_window(N_FIRST);
    }
    return kv;
}

// ubatches of up to N_UBATCH rows, placed and applied as llama_decode does it
static bool put(llama_kv_cache & kv, const std::vector<ub_data::run> & runs) {
    std::vector<std::unique_ptr<ub_data>> data;
    std::vector<ub_data::run> cur;
    uint32_t n = 0;
    for (auto r : runs) {
        while (r.n > 0) {
            const uint32_t k = std::min(r.n, N_UBATCH - n);
            cur.push_back({ r.s, r.p0, k });
            r.p0 += (llama_pos) k; r.n -= k; n += k;
            if (n == N_UBATCH) {
                data.push_back(std::make_unique<ub_data>(cur));
                cur.clear();
                n = 0;
            }
        }
    }
    if (!cur.empty()) {
        data.push_back(std::make_unique<ub_data>(cur));
    }

    std::vector<llama_ubatch> ubs;
    for (auto & d : data) {
        ubs.push_back(d->ub);
    }
    const auto sinfos = kv.prepare(ubs);
    if (sinfos.size() != ubs.size()) {
        return false;
    }
    for (size_t i = 0; i < ubs.size(); ++i) {
        kv.apply_ubatch(sinfos[i], ubs[i]);
        for (uint32_t k = 0; k < ubs[i].n_tokens; ++k) {
            GGML_ASSERT(kv.get_cells(0).pos_get(sinfos[i].idxs[0][k]) == ubs[i].pos[k]); // no cell was handed out twice
        }
    }
    return true;
}

// the newest positions of the sequence, without a gap, and its first ones; returns how many
static uint32_t check_run(const llama_kv_cache & kv, llama_seq_id s, llama_pos p_last) {
    const auto & cells = kv.get_cells(s);
    if (cells.seq_pos_max(s) < 0) {
        return 0;
    }
    std::vector<char> has(p_last + 1, 0);
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i) && cells.seq_has(i, s)) {
            GGML_ASSERT(cells.pos_get(i) <= p_last && !has[cells.pos_get(i)]);
            has[cells.pos_get(i)] = 1;
        }
    }
    llama_pos p = p_last;
    while (p >= 0 && has[p]) {
        p--;
    }
    uint32_t n = p_last - p;
    llama_pos q = 0;
    while (q < p && has[q]) {
        q++;
    }
    GGML_ASSERT(p < 0 || q == (llama_pos) N_FIRST);
    n += p < 0 ? 0 : q;
    GGML_ASSERT(n > 0 && n == cells.seq_n_cells(s)); // nothing in between
    return n;
}

// n_seq chats at random; returns the number of refused batches
static int chats(const llama_model & model, uint32_t n_seq, bool window, uint32_t seed) {
    auto kv = make(model, n_seq, window);
    std::mt19937 rng(seed);
    std::vector<llama_pos> pos(n_seq, 0);
    int n_refused = 0;
    for (int step = 0; step < 600; ++step) {
        std::vector<ub_data::run> runs;
        const uint32_t kind = rng() % 10;
        const uint32_t s0   = rng() % n_seq;
        if (kind == 0) {                       // a new chat in this slot
            kv->seq_rm(s0, -1, -1);
            pos[s0] = 0;
        }
        for (uint32_t s = 0; s < n_seq; ++s) { // one long prompt at most, the others write with drafts
            const uint32_t n = s == s0 && kind < 4 ? 1 + rng() % 700 : pos[s] > 0 && rng() % 2 ? 1 + rng() % 4 : 0;
            if (n > 0) {
                runs.push_back({ (llama_seq_id) s, pos[s], n });
            }
        }
        if (runs.empty()) {
            continue;
        }
        if (!put(*kv, runs)) {
            n_refused++;
            kv->clear(true);
            std::fill(pos.begin(), pos.end(), 0);
            continue;
        }
        for (const auto & r : runs) {
            pos[r.s] += (llama_pos) r.n;
            if (r.n > 1 && r.n <= 4) {         // some drafted rows are rejected
                const llama_pos back = (llama_pos) (rng() % r.n);
                pos[r.s] -= back;
                kv->seq_rm(r.s, pos[r.s], -1);
            }
        }
        for (uint32_t s = 0; s < n_seq; ++s) {
            const uint32_t n = check_run(*kv, s, pos[s] - 1);
            GGML_ASSERT(pos[s] == 0 || n > 0);
        }
    }
    return n_refused;
}

int main() {
    llama_backend_init();

    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN35, llama_model_default_params()));
    init_model(*model);

    { // one chat far longer than the cache: refused without the window, the newest cells with it
        auto off = make(*model, 4, false);
        GGML_ASSERT(!put(*off, { { 0, 0, 3000 } }));

        auto kv = make(*model, 4, true);
        GGML_ASSERT(put(*kv, { { 0, 0, 3000 } }));
        GGML_ASSERT(check_run(*kv, 0, 2999) >= N_CELLS - N_UBATCH);
        for (llama_pos p = 3000; p < 3300; p += 3) {
            GGML_ASSERT(put(*kv, { { 0, p, 3 } }));
            GGML_ASSERT(check_run(*kv, 0, p + 2) >= N_CELLS - N_UBATCH - 3);
        }

        // a short second chat takes only what it needs and is not shortened by the long one
        GGML_ASSERT(put(*kv, { { 1, 0, 100 } }));
        GGML_ASSERT(put(*kv, { { 0, 3300, 200 } }));
        GGML_ASSERT(check_run(*kv, 1, 99) == 100);
        GGML_ASSERT(check_run(*kv, 0, 3499) >= N_CELLS - 100 - 2*N_UBATCH);

        // two long chats at work end near half each
        GGML_ASSERT(put(*kv, { { 1, 100, 2000 } }));
        for (llama_pos p = 0; p < 600; p += 3) {
            GGML_ASSERT(put(*kv, { { 0, 3500 + p, 3 }, { 1, 2100 + p, 3 } }));
        }
        uint32_t n0 = check_run(*kv, 0, 4099), n1 = check_run(*kv, 1, 2699);
        printf("two long chats keep %u and %u of %u cells", n0, n1, N_CELLS);
        GGML_ASSERT(n0 >= N_CELLS/2 - 2*N_UBATCH && n1 >= N_CELLS/2 - 2*N_UBATCH);

        // when one rests, the other takes over all but 1/16
        for (llama_pos p = 0; p < 900; p += 3) {
            GGML_ASSERT(put(*kv, { { 0, 4100 + p, 3 } }));
        }
        n0 = check_run(*kv, 0, 4999), n1 = check_run(*kv, 1, 2699);
        printf(", then %u and %u\n", n0, n1);
        GGML_ASSERT(n0 >= N_CELLS - N_CELLS/16 - 2*N_UBATCH && n1 >= N_CELLS/16 - N_UBATCH/4 && n1 <= N_CELLS/16);
    }

    { // below its size the cache behaves as without the window
        auto a = make(*model, 2, false);
        auto b = make(*model, 2, true);
        for (auto * kv : { a.get(), b.get() }) {
            GGML_ASSERT(put(*kv, { { 0, 0, 500 }, { 1, 0, 300 } }));
            kv->seq_rm(0, 400, -1);
            GGML_ASSERT(put(*kv, { { 0, 400, 200 } }));
        }
        for (uint32_t i = 0; i < N_CELLS; ++i) {
            GGML_ASSERT(a->get_cells(0).is_empty(i) == b->get_cells(0).is_empty(i));
            GGML_ASSERT(a->get_cells(0).is_empty(i) || (a->get_cells(0).pos_get(i) == b->get_cells(0).pos_get(i) &&
                        a->get_cells(0).seq_get_all(i) == b->get_cells(0).seq_get_all(i)));
        }
    }

    int n_off = 0;
    for (uint32_t seed = 0; seed < 40; ++seed) {
        for (uint32_t n_seq : { 1u, 2u, 4u }) {
            n_off += chats(*model, n_seq, false, seed);
            GGML_ASSERT(chats(*model, n_seq, true, seed) == 0);
        }
    }
    GGML_ASSERT(n_off > 0); // the schedules do fill the cache
    printf("random chats: %d batches refused without the window, 0 with it\n", n_off);

    llama_backend_free();
    return 0;
}
