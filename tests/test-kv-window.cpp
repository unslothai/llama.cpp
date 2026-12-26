// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
//
// KV window (llama_context_params::kv_window, src/llama-kv-cache-hot.h) on small generated models, one line per model:
// whether the mode is on, or the reason it stays off, and the scenarios below.
//   same    a pool of the cache's own type (q4_0 beside q4_0): every scenario has to give the logits of a plain q4_0 cache bit for
//           bit, since moving a q4_0 block to a q4_0 pool and back changes nothing. A cell read from the wrong place shows up here.
//   recent  q8_0 pool, no token older than the window: the logits of a plain q8_0 cache, bit for bit
//   and with a q8_0 pool, bit for bit:
//   redo    a sequence cut far back and evaluated again from llama_memory_seq_window_start() = a fresh prompt of the same tokens
//   reject  rejected drafts leave no trace: two runs with other drafts give the same logits
//   park    saved, removed, restored = never parked
//   shared  a block that seq_cp shares stays hot for the sequence that did not move on
//   full    window of one micro-batch and of none, micro-batches of 512: no block is converted inside a window, no token is left without one
//   mixed   one sequence with every operation the server uses, alone and beside three others that come and go. The pool holds two windows
//           (--kv-window-slots 2), so rows move to host memory and back; same bits, also with room for all windows
//   batch   all sequences in every batch: a pool that grows = one with room for all; one that does not grow takes turns
//   lend    mixed with KV lending = without
//   lend-restore  a saved sequence restored into a cache that is still small, among two others = alone
//   k8      K all in q8_0, only V has a window: recent = plain q8_0, old differs from it, mixed as above
//   tight   sequences that have to share blocks of cells (tolerance: the sums run in another order)
//   pairs   q4_0 / q8_0 cache with f16 pool, q8_0 cache with q8_0 pool (= plain q8_0)
// scenarios: prompt + decode past the window, rejected drafts (seq_rm), a cut far back, a save / restore into a new context, a context
// shift, two sequences in one stream and in two, seq_cp
// usage: test-kv-window FILE.gguf... [--ngl N] [--quick] [--skip SCENARIO] [--only SCENARIO]     (with layers on a GPU the bits become a tolerance)

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int         g_ngl = 0;
static std::string g_log; // lines about the window

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (strstr(text, "KV window") != nullptr || strstr(text, "KV lend") != nullptr) {
        g_log += text;
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

struct cfg {
    ggml_type type     = GGML_TYPE_Q4_0;
    int32_t   window   = -1;
    ggml_type wtype    = GGML_TYPE_Q8_0;
    uint32_t  n_ctx    = 2048;
    uint32_t  n_seq    = 1;
    bool      unified  = true;
    uint32_t  n_ubatch = 64;
    uint32_t  slots    = 2; // windows in the pool
    bool      k_hot    = false; // K all in the type of the window, only V has two types
};

static llama_context * make_ctx(llama_model * model, const cfg & c) {
    auto cp = llama_context_default_params();
    cp.n_ctx           = c.unified ? c.n_ctx : c.n_ctx*c.n_seq;
    cp.n_batch         = std::max<uint32_t>(256, c.n_ubatch);
    cp.n_ubatch        = c.n_ubatch;
    cp.n_seq_max       = c.n_seq;
    cp.n_rs_seq        = 4;
    cp.kv_unified      = c.unified;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.op_offload      = g_ngl > 0;
    cp.n_threads       = 1;
    cp.n_threads_batch = 1;
    cp.type_k          = c.k_hot ? c.wtype : c.type;
    cp.type_v          = c.type;
    cp.kv_window       = c.window;
    cp.kv_sinks        = 4;
    cp.type_kv_window  = c.wtype;
    cp.kv_window_slots = c.slots;
    return llama_init_from_model(model, cp);
}

typedef std::vector<float> logits_t;

struct runner {
    llama_model * model;
    cfg c;
    llama_context * ctx;
    int n_vocab;
    logits_t out;
    bool ok;

    runner(llama_model * model, const cfg & c) : model(model), c(c), ctx(make_ctx(model, c)),
        n_vocab(llama_vocab_n_tokens(llama_model_get_vocab(model))), ok(ctx != nullptr) {}
    ~runner() { llama_free(ctx); }

    llama_memory_t mem() { return llama_get_memory(ctx); }

    void feed(const std::vector<llama_token> & toks, llama_pos p0, llama_seq_id seq = 0) {
        const size_t n_batch = std::max<size_t>(256, c.n_ubatch);
        for (size_t i0 = 0; ok && i0 < toks.size(); i0 += n_batch) {
            const size_t n = std::min(n_batch, toks.size() - i0);
            llama_batch b = llama_batch_init((int32_t) n, 0, 1);
            for (size_t i = 0; i < n; ++i) {
                b.token[i]     = toks[i0 + i];
                b.pos[i]       = p0 + (llama_pos) (i0 + i);
                b.n_seq_id[i]  = 1;
                b.seq_id[i][0] = seq;
                b.logits[i]    = i0 + i + 1 == toks.size();
            }
            b.n_tokens = (int32_t) n;
            ok = llama_decode(ctx, b) == 0;
            if (ok && i0 + n == toks.size()) {
                const float * l = llama_get_logits_ith(ctx, -1);
                out.insert(out.end(), l, l + n_vocab);
            }
            llama_batch_free(b);
        }
    }

    llama_pos end(llama_seq_id seq = 0) { return llama_memory_seq_pos_max(mem(), seq) + 1; }

    void steps(std::mt19937 & gen, int n, llama_seq_id seq = 0) {
        for (int i = 0; ok && i < n; ++i) {
            feed({ (llama_token) (gen() % (n_vocab - 1)) + 1 }, end(seq), seq);
        }
    }
};

static std::vector<llama_token> rand_toks(std::mt19937 & gen, int n, int n_vocab) {
    std::vector<llama_token> t(n);
    for (auto & x : t) {
        x = (llama_token) (gen() % (n_vocab - 1)) + 1;
    }
    return t;
}

// each returns the logits of every call, empty if the model cannot do it
typedef logits_t (*scenario_fn)(llama_model *, cfg);

static logits_t scn_long(llama_model * m, cfg c) {
    std::mt19937 gen(1);
    runner r(m, c);
    if (r.ok) {
        r.feed(rand_toks(gen, 900, r.n_vocab), 0);
        r.steps(gen, 40);
        r.feed(rand_toks(gen, 700, r.n_vocab), r.end());
        r.steps(gen, 3);
    }
    return r.ok ? r.out : logits_t();
}

static logits_t scn_short(llama_model * m, cfg c) {
    std::mt19937 gen(2);
    runner r(m, c);
    if (r.ok) {
        r.feed(rand_toks(gen, 300, r.n_vocab), 0);
        r.steps(gen, 20);
    }
    return r.ok ? r.out : logits_t();
}

static logits_t scn_draft(llama_model * m, cfg c) {
    std::mt19937 gen(3);
    runner r(m, c);
    if (r.ok) {
        r.feed(rand_toks(gen, 500, r.n_vocab), 0);
    }
    for (int i = 0; r.ok && i < 150; ++i) {
        const llama_pos p = r.end();
        r.feed(rand_toks(gen, 3, r.n_vocab), p);
        if (!llama_memory_seq_rm(r.mem(), 0, p + 1, -1)) {
            return {};
        }
    }
    r.steps(gen, 3);
    return r.ok ? r.out : logits_t();
}

static logits_t scn_cut(llama_model * m, cfg c) {
    std::mt19937 gen(4);
    runner r(m, c);
    if (r.ok) {
        r.feed(rand_toks(gen, 1200, r.n_vocab), 0);
        if (!llama_memory_seq_rm(r.mem(), 0, 333, -1)) { // into blocks that left the window long ago
            return {};
        }
        r.feed(rand_toks(gen, 400, r.n_vocab), 333);
        r.steps(gen, 5);
    }
    return r.ok ? r.out : logits_t();
}

static logits_t scn_state(llama_model * m, cfg c) {
    std::mt19937 gen(5);
    std::vector<uint8_t> buf;
    logits_t out;
    c.n_seq = 2;
    c.n_ctx = 4096;
    {
        runner r(m, c);
        if (!r.ok) {
            return {};
        }
        r.feed(rand_toks(gen, 800, r.n_vocab), 0);
        buf.resize(llama_state_seq_get_size(r.ctx, 0));
        if (!r.ok || buf.empty() || llama_state_seq_get_data(r.ctx, buf.data(), buf.size(), 0) != buf.size()) {
            return {};
        }
        // parked behind another sequence in the same cache
        llama_memory_seq_rm(r.mem(), 0, -1, -1);
        r.feed(rand_toks(gen, 200, r.n_vocab), 0, 1);
        if (llama_state_seq_set_data(r.ctx, buf.data(), buf.size(), 0) == 0) {
            return {};
        }
        r.steps(gen, 5);
        r.steps(gen, 5, 1);
        if (!r.ok) {
            return {};
        }
        out = r.out;
    }
    runner r(m, c);
    if (!r.ok || llama_state_seq_set_data(r.ctx, buf.data(), buf.size(), 0) == 0) {
        return {};
    }
    r.steps(gen, 5);
    out.insert(out.end(), r.out.begin(), r.out.end());
    return r.ok ? out : logits_t();
}

static logits_t scn_shift(llama_model * m, cfg c) {
    std::mt19937 gen(6);
    runner r(m, c);
    if (!r.ok || !llama_memory_can_shift(r.mem())) {
        return {};
    }
    r.feed(rand_toks(gen, 1000, r.n_vocab), 0);
    if (!llama_memory_seq_rm(r.mem(), 0, 100, 500)) {
        return {};
    }
    llama_memory_seq_add(r.mem(), 0, 500, -1, -400);
    r.steps(gen, 5);
    r.feed(rand_toks(gen, 300, r.n_vocab), r.end());
    return r.ok ? r.out : logits_t();
}

static logits_t scn_seqs(llama_model * m, cfg c) {
    std::mt19937 gen(7);
    c.n_seq = 3;
    c.n_ctx = std::max(c.n_ctx, 4096u);
    runner r(m, c);
    for (int i = 0; r.ok && i < 6; ++i) {
        r.feed(rand_toks(gen, 100 + 37*i, r.n_vocab), r.end(i%2), i%2);
        r.steps(gen, 9, i%2);
    }
    if (r.ok) {
        llama_memory_seq_cp(r.mem(), 0, 2, -1, -1);
        r.steps(gen, 4, 2);
        r.steps(gen, 4, 0);
    }
    return r.ok ? r.out : logits_t();
}

static logits_t scn_streams(llama_model * m, cfg c) {
    c.unified = false;
    return scn_seqs(m, c);
}

// a prompt that shares 704 tokens with a longer one before it: p0 is where the evaluation starts again
static logits_t scn_redo(llama_model * m, cfg c, bool fresh, int n_old, llama_pos & p0) {
    std::mt19937 gen(8);
    c.n_ctx = 8192;
    runner r(m, c);
    if (!r.ok) {
        return {};
    }
    const int  n_same = 704;
    const auto old = rand_toks(gen, n_old, r.n_vocab);
    const auto add = rand_toks(gen, 90, r.n_vocab);
    if (fresh) {
        r.feed({ old.begin(), old.begin() + p0 }, 0);
    } else {
        r.feed(old, 0);
        p0 = llama_memory_seq_window_start(r.mem(), 0, n_same);
        // the short one still has its rows in the pool, the long one lost them
        if ((n_old > 2000) != (p0 < n_same) || !llama_memory_seq_rm(r.mem(), 0, p0, -1)) {
            return {};
        }
    }
    r.out.clear();
    std::vector<llama_token> toks(old.begin() + p0, old.begin() + n_same);
    toks.insert(toks.end(), add.begin(), add.end());
    r.feed(toks, p0);
    for (int i = 0; i < 5; ++i) {
        r.feed({ add[i] }, r.end());
    }
    return r.ok ? r.out : logits_t();
}

static logits_t scn_reject(llama_model * m, cfg c, uint32_t seed) {
    std::mt19937 gen(9);
    std::mt19937 gd(seed);
    runner r(m, c);
    if (r.ok) {
        r.feed(rand_toks(gen, 500, r.n_vocab), 0);
    }
    for (int i = 0; r.ok && i < 300; ++i) {
        const llama_pos p = r.end();
        auto toks = rand_toks(gen, 1, r.n_vocab);
        const auto drafts = rand_toks(gd, 3, r.n_vocab);
        toks.insert(toks.end(), drafts.begin(), drafts.end());
        r.feed(toks, p);
        r.out.clear();
        if (!llama_memory_seq_rm(r.mem(), 0, p + 1, -1)) {
            return {};
        }
    }
    r.steps(gen, 5);
    return r.ok ? r.out : logits_t();
}

static logits_t scn_park(llama_model * m, cfg c, bool park) {
    std::mt19937 gen(10);
    c.n_seq = 2;
    runner r(m, c);
    if (!r.ok) {
        return {};
    }
    r.feed(rand_toks(gen, 300, r.n_vocab), 0, 1);
    r.feed(rand_toks(gen, 777, r.n_vocab), 0);
    for (int i = 0; r.ok && i < 4; ++i) {
        r.steps(gen, 70);
        if (park) {
            std::vector<uint8_t> buf(llama_state_seq_get_size(r.ctx, 0));
            if (buf.empty() || llama_state_seq_get_data(r.ctx, buf.data(), buf.size(), 0) != buf.size()) {
                return {};
            }
            llama_memory_seq_rm(r.mem(), 0, -1, -1);
            if (llama_state_seq_set_data(r.ctx, buf.data(), buf.size(), 0) == 0) {
                return {};
            }
        }
    }
    r.steps(gen, 5);
    return r.ok ? r.out : logits_t();
}

static logits_t scn_shared(llama_model * m, cfg c, bool move_on) {
    std::mt19937 gen(11);
    c.n_seq = 2;
    runner r(m, c);
    if (r.ok) {
        r.feed(rand_toks(gen, 500, r.n_vocab), 0);
        llama_memory_seq_cp(r.mem(), 0, 1, -1, -1);
        if (move_on) {
            std::mt19937 g2(12);
            r.feed(rand_toks(g2, 900, r.n_vocab), r.end());
        }
        r.out.clear();
        r.steps(gen, 5, 1);
    }
    return r.ok ? r.out : logits_t();
}

static std::vector<uint8_t> save_seq(runner & r, llama_seq_id seq) {
    std::vector<uint8_t> buf(llama_state_seq_get_size(r.ctx, seq));
    if (buf.empty() || llama_state_seq_get_data(r.ctx, buf.data(), buf.size(), seq) != buf.size()) {
        r.ok = false;
    }
    return buf;
}

// sequences 1 to 3 at work: prompts, tokens, a cut, a shift, one that is saved, removed and restored, one that ends and starts again
static void others_step(runner & r, std::mt19937 & gen, int step, std::vector<uint8_t> & parked) {
    const logits_t keep = r.out;
    for (llama_seq_id q = 1; r.ok && q <= 3; ++q) {
        if (q == 2 && !parked.empty()) {
            r.ok = llama_state_seq_set_data(r.ctx, parked.data(), parked.size(), q) != 0;
            parked.clear();
        }
        if (q == 3 && step % 2 == 1) {
            llama_memory_seq_rm(r.mem(), q, -1, -1);
        }
        r.feed(rand_toks(gen, 90 + 113*q + 31*step, r.n_vocab), r.end(q), q);
        r.steps(gen, 3, q);
        if (q == 1 && r.end(q) > 500 && step % 2 == 0) {
            if (llama_memory_seq_rm(r.mem(), q, r.end(q) - 180, -1)) {
                r.steps(gen, 2, q);
            }
        }
        if (q == 1 && step == 3 && r.end(q) > 700 && llama_memory_can_shift(r.mem()) && llama_memory_seq_rm(r.mem(), q, 50, 300)) {
            llama_memory_seq_add(r.mem(), q, 300, -1, -250);
        }
        if (q == 2 && step % 2 == 0) {
            parked = save_seq(r, q);
            llama_memory_seq_rm(r.mem(), q, -1, -1);
        }
    }
    r.out = keep;
}

static logits_t scn_mixed(llama_model * m, cfg c, bool others) {
    c.n_seq = 4;
    c.n_ctx = 16384;
    std::mt19937 gen(14);
    std::mt19937 g2(15);
    std::vector<uint8_t> parked;
    runner r(m, c);
    int step = 0;
    const auto rest = [&]() {
        if (others) {
            others_step(r, g2, step++, parked);
        }
    };
    const auto note = [&](double x) { r.out.push_back((float) (1e-6*x)); }; // small: max_rel divides by the largest value
    r.feed(rand_toks(gen, 700, r.n_vocab), 0);
    rest();
    r.steps(gen, 20);
    rest();
    // drafts
    for (int i = 0; r.ok && i < 60; ++i) {
        const llama_pos p = r.end();
        r.feed(rand_toks(gen, 4, r.n_vocab), p);
        if (i == 30 && llama_model_n_swa(m) == 0) {
            rest(); // before the drafts are removed (a sliding window takes back the cells behind the last draft at once)
        }
        const bool ok = llama_memory_seq_rm(r.mem(), 0, p + 2, -1);
        note(ok);
        if (!ok) {
            break;
        }
    }
    rest();
    // back by less than a window, then by more
    for (const int n : { 200, 600 }) {
        if (!r.ok) {
            break;
        }
        const llama_pos p  = r.end() - n;
        // a sliding window may have lost the tokens before p, the server evaluates the prompt again then
        const llama_pos p0 = llama_model_n_swa(m) > 0 ? 0 : llama_memory_seq_window_start(r.mem(), 0, p);
        note(p0);
        if (llama_memory_seq_rm(r.mem(), 0, p0, -1)) {
            r.feed(rand_toks(gen, 100 + (int) (p - p0), r.n_vocab), p0);
        }
        rest();
        r.steps(gen, 5);
    }
    // context shift, applied while the blocks of this sequence are in host memory
    if (r.ok && llama_memory_can_shift(r.mem()) && llama_memory_seq_rm(r.mem(), 0, 60, 460)) {
        rest();
        llama_memory_seq_add(r.mem(), 0, 460, -1, -400);
        rest();
        r.steps(gen, 5);
        r.feed(rand_toks(gen, 300, r.n_vocab), r.end());
    }
    // parked, restored among the others
    if (r.ok) {
        const auto buf = save_seq(r, 0);
        llama_memory_seq_rm(r.mem(), 0, -1, -1);
        rest();
        r.ok = r.ok && llama_state_seq_set_data(r.ctx, buf.data(), buf.size(), 0) != 0;
        r.steps(gen, 5);
        rest();
        r.feed(rand_toks(gen, 500, r.n_vocab), r.end());
        r.steps(gen, 5);
    }
    return r.ok ? r.out : logits_t();
}

// KV lending: a saved sequence comes back into a cache of 1024 cells in which two others left enough free cells, but no empty block
static logits_t scn_lend_restore(llama_model * m, cfg c, bool others) {
    c.n_seq = 3;
    c.n_ctx = 8192;
    std::mt19937 gen(17);
    std::mt19937 g2(18);
    runner r(m, c);
    r.feed(rand_toks(gen, 500, r.n_vocab), 0);
    const auto buf = save_seq(r, 0);
    if (!r.ok) {
        return {};
    }
    llama_memory_seq_rm(r.mem(), 0, -1, -1);
    if (others) {
        const logits_t keep = r.out;
        r.feed(rand_toks(g2, 260, r.n_vocab), 0, 1);
        r.feed(rand_toks(g2, 260, r.n_vocab), 0, 2);
        r.out = keep;
    }
    r.ok = r.ok && llama_state_seq_set_data(r.ctx, buf.data(), buf.size(), 0) != 0;
    r.steps(gen, 5);
    r.feed(rand_toks(gen, 300, r.n_vocab), r.end());
    r.steps(gen, 5);
    return r.ok ? r.out : logits_t();
}

// every batch has a token of each sequence, seq 0 is compared
static logits_t scn_batch(llama_model * m, cfg c, int n_seq) {
    c.n_seq = 4;
    c.n_ctx = 8192;
    runner r(m, c);
    std::vector<std::mt19937> gens;
    for (int q = 0; q < 4; ++q) {
        gens.emplace_back(20 + q);
    }
    for (int q = 0; r.ok && q < n_seq; ++q) {
        r.feed(rand_toks(gens[q], 600 + 40*q, r.n_vocab), 0, q);
    }
    r.out.clear();
    for (int i = 0; r.ok && i < 40; ++i) {
        llama_batch b = llama_batch_init(n_seq, 0, 1);
        for (int q = 0; q < n_seq; ++q) {
            b.token[q]     = (llama_token) (gens[q]() % (r.n_vocab - 1)) + 1;
            b.pos[q]       = r.end(q);
            b.n_seq_id[q]  = 1;
            b.seq_id[q][0] = q;
            b.logits[q]    = true;
        }
        b.n_tokens = n_seq;
        r.ok = llama_decode(r.ctx, b) == 0;
        if (r.ok) {
            const float * l = llama_get_logits_ith(r.ctx, 0);
            r.out.insert(r.out.end(), l, l + r.n_vocab);
        }
        llama_batch_free(b);
    }
    return r.ok ? r.out : logits_t();
}

static logits_t scn_tight(llama_model * m, cfg c) {
    c.n_seq = 3;
    c.n_ctx = 1024;
    std::mt19937 gen(16);
    runner r(m, c);
    r.feed(rand_toks(gen, 260, r.n_vocab), 0, 0);
    r.feed(rand_toks(gen, 270, r.n_vocab), 0, 1);
    r.feed(rand_toks(gen, 280, r.n_vocab), 0, 2);
    for (llama_seq_id q = 0; r.ok && q < 3; ++q) {
        r.steps(gen, 20, q);
    }
    return r.ok ? r.out : logits_t();
}

static double max_rel(const logits_t & a, const logits_t & b) {
    double mx = 0.0, ref = 1e-6;
    for (size_t i = 0; i < a.size(); ++i) {
        mx  = std::max(mx,  (double) fabsf(a[i] - b[i]));
        ref = std::max(ref, (double) fabsf(b[i]));
    }
    return mx/ref;
}

// how far the logits of the plain cache move when a sequence only sits in other cells
static double cell_noise(llama_model * m, cfg c) {
    c.n_seq = 2;
    c.n_ctx = 4096;
    logits_t out[2];
    for (int behind = 0; behind < 2; ++behind) {
        std::mt19937 gen(5);
        std::mt19937 g1(13);
        runner r(m, c);
        if (r.ok && behind) {
            r.feed(rand_toks(g1, 200, r.n_vocab), 0, 1);
        }
        r.feed(rand_toks(gen, 800, r.n_vocab), 0);
        r.steps(gen, 5);
        if (!r.ok) {
            return 0.0;
        }
        out[behind] = r.out;
    }
    return max_rel(out[1], out[0]);
}

// lists of rows per sequence, as the server reads a unified cache
static void set_rows(bool on) {
#ifndef _WIN32
    if (on) {
        unsetenv("LLAMA_KV_ROWS_DISABLE");
    } else {
        setenv("LLAMA_KV_ROWS_DISABLE", "1", 1);
    }
#else
    (void) on;
#endif
}

static std::string one_line(const std::string & s, const char * key) {
    const size_t p = s.find(key);
    if (p == std::string::npos) {
        return "";
    }
    return s.substr(p, s.find('\n', p) - p);
}

int main(int argc, char ** argv) {
    std::vector<std::string> files;
    bool quick = false; // one scenario only
    std::string only;   // one scenario of the list below
    std::string skip;   // a scenario the model cannot run without a window either
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--ngl") == 0 && i + 1 < argc) {
            g_ngl = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--skip") == 0 && i + 1 < argc) {
            skip = argv[++i];
        } else if (strcmp(argv[i], "--only") == 0 && i + 1 < argc) {
            only = argv[++i];
        } else if (strcmp(argv[i], "--quick") == 0) {
            quick = true;
        } else {
            files.push_back(argv[i]);
        }
    }
#ifndef _WIN32
    // the plain cache reads interleaved sequences through a list of rows, which changes the order of the sums
    setenv("LLAMA_KV_ROWS_DISABLE", "1", 1);
    // caches too small to save memory, types and head sizes that are only copied: tested as well
    setenv("LLAMA_KV_WINDOW_FORCE", "1", 0);
    setenv("GGML_METAL_FA_HOT_SMALL", "1", 0); // the small models here have small heads, Metal refuses those only for speed
#endif
    llama_backend_init();
    llama_log_set(log_cb, nullptr);

    const struct { const char * name; scenario_fn fn; } scenarios[] = {
        { "long", scn_long }, { "draft", scn_draft }, { "cut", scn_cut }, { "state", scn_state },
        { "shift", scn_shift }, { "seqs", scn_seqs }, { "streams", scn_streams },
    };
    int n_fail = 0;
    int n_on   = 0;
    for (const auto & file : files) {
        const std::string name = file.substr(file.find_last_of('/') + 1);
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = g_ngl;
        llama_model * model = llama_model_load_from_file(file.c_str(), mp);
        if (!model) {
            printf("%-34s | no model\n", name.c_str());
            continue;
        }

        cfg q4;
        cfg same = q4;
        same.window = 100;
        same.wtype  = GGML_TYPE_Q4_0;

        g_log.clear();
        { runner probe(model, q4); if (!probe.ok) { printf("%-34s | no q4_0 KV cache\n", name.c_str()); llama_model_free(model); continue; } }
        cfg w8 = q4;
        w8.window = 100;
        { runner probe(model, w8); }
        // every cache with a pool logs one line, every one that lost it again another one, and the caches are made again after each
        size_t n_pools = 0;
        for (size_t p = 0; (p = g_log.find("KV window on", p)) != std::string::npos; ++p) {
            n_pools++;
        }
        const size_t p_last = g_log.rfind("KV window off for one cache");
        const bool on = p_last == std::string::npos ? n_pools > 0 : g_log.find("KV window on", p_last) != std::string::npos;
        std::string line = on ? "on" : one_line(g_log, "KV window");
        if (!on && line.empty()) {
            line = "no attention cache";
        }
        if (on && p_last != std::string::npos) {
            line += ", " + one_line(g_log.substr(p_last), "one cache");
        }
        n_on += on;
        if (getenv("KVW_LOG")) { fputs(g_log.c_str(), stderr); }

        std::string res;
        const auto check = [&](const char * scn, const logits_t & a, const logits_t & b, double tol) {
            char buf[96];
            if (b.empty()) {
                snprintf(buf, sizeof(buf), " %s -", scn); // the plain cache cannot do it either
            } else if (a.size() != b.size()) {
                snprintf(buf, sizeof(buf), " %s FAIL(run)", scn);
                n_fail++;
            } else {
                const bool   eq = memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
                const double d  = eq ? 0.0 : max_rel(a, b);
                const bool   ok = eq || d <= tol;
                snprintf(buf, sizeof(buf), eq ? " %s =" : ok ? " %s ~%.1e" : " %s FAIL(%.1e)", scn, d);
                n_fail += !ok;
                if (!eq && getenv("KVW_LOG")) {
                    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
                    fprintf(stderr, "%s:", scn);
                    for (size_t i = 0; i < a.size(); i += nv) {
                        fprintf(stderr, "%s", memcmp(&a[i], &b[i], nv*sizeof(float)) == 0 ? "." : "x");
                    }
                    fprintf(stderr, "\n");
                }
            }
            res += buf;
        };
        const double tol = g_ngl > 0 ? 2e-2 : 0.0;
        if (quick) {
            cfg s = same;
            s.window = 64;
            check("quick", scn_draft(model, on ? s : w8), scn_draft(model, on ? q4 : w8), tol);
        } else if (on) {
            bool can_cut = true;
            for (const auto & s : scenarios) {
                if (!only.empty() && only != s.name) {
                    continue;
                }
                if (skip == s.name) {
                    res += std::string(" ") + s.name + " skipped";
                    continue;
                }
                // the pool puts a sequence into blocks of its own, the plain cache into the next free cells: lists of rows (in the
                // order of the positions) give both the same sums
                const bool rows = strcmp(s.name, "streams") != 0;
                set_rows(rows);
                g_log.clear();
                const logits_t a = s.fn(model, same);
                const bool moved = g_log.find("blocks converted") != std::string::npos || a.empty();
                const logits_t b = s.fn(model, q4);
                can_cut = can_cut && (strcmp(s.name, "cut") != 0 || !b.empty());
                set_rows(false);
                check(s.name, a, b, // the order of the sums differs without lists (streams), and where the plain cache restores to other cells
                      std::max({ tol, strcmp(s.name, "state") == 0 ? 1e-5 : 0.0, cell_noise(model, q4) }));
                if (!moved) {
                    res += "(no block left the window)";
                    n_fail += strcmp(s.name, "streams") != 0;
                }
            }
            if (only.empty()) {
                cfg q8 = q4;
                q8.type = GGML_TYPE_Q8_0;
                cfg wide = q4;
                wide.window = 600;
                check("recent", scn_short(model, wide), scn_short(model, q8), tol);
                cfg w = w8;
                w.window = 300;
                for (const int n_old : can_cut ? std::vector<int>{ 1000, 4000 } : std::vector<int>{}) {
                    llama_pos p0 = 0;
                    const logits_t a = scn_redo(model, w, false, n_old, p0);
                    check("redo", a, scn_redo(model, w, true, n_old, p0), tol);
                }
                check("reject", scn_reject(model, w, 1),     scn_reject(model, w, 2),     tol);
                check("park",   scn_park  (model, w, true),  scn_park  (model, w, false), tol);
                check("shared", scn_shared(model, w, true),  scn_shared(model, w, false), tol);

#ifndef _WIN32
                // each sequence is read through its own list, as the server does it
                set_rows(true);
                {
                    const auto moved_ok = [&](const char * name) {
                        const bool moved = g_log.find("blocks moved to host memory") != std::string::npos;
                        const bool full  = g_log.find(" forced out, ") != std::string::npos && g_log.find(" 0 forced out, 0 tokens") == std::string::npos;
                        if (!moved || full) {
                            res += std::string("(") + name + (full ? ": pool ran full)" : ": no rows in host memory)");
                            n_fail++;
                        }
                    };
                    for (const bool unified : { true, false }) {
                        cfg s2 = w;
                        s2.window  = 200;
                        s2.unified = unified;
                        cfg s4 = s2;
                        s4.slots = 0;
                        if (!unified && skip == "streams") {
                            continue;
                        }
                        const logits_t alone = scn_mixed(model, s2, false);
                        // the bits have to be the same unless they already depend on the other sequences in a plain q8_0 cache (the small
                        // cache of a sliding window can lose cells to them): then not farther apart than there
                        double tol_mixed = -1.0;
                        const auto check_mixed = [&](const char * name, const logits_t & a) {
                            if (tol_mixed < 0.0 && !a.empty() && a.size() == alone.size() && memcmp(a.data(), alone.data(), a.size()*sizeof(float)) != 0) {
                                const std::string keep = g_log;
                                cfg p8 = s2;
                                p8.type   = GGML_TYPE_Q8_0;
                                p8.window = -1;
                                const logits_t p0 = scn_mixed(model, p8, false);
                                const double d8 = p0.empty() ? 0.0 : max_rel(scn_mixed(model, p8, true), p0);
                                tol_mixed = std::max(tol, 2*d8);
                                g_log = keep;
                                if (d8 > 0.0) {
                                    char buf[96];
                                    snprintf(buf, sizeof(buf), " (plain q8_0 depends on the others too: ~%.1e)", d8);
                                    res += buf;
                                }
                            }
                            check(name, a, alone, std::max(tol, tol_mixed));
                        };
                        g_log.clear();
                        check_mixed(unified ? "mixed" : "mixed-streams", scn_mixed(model, s2, true));
                        if (!alone.empty()) {
                            moved_ok("mixed");
                        }
                        check_mixed("mixed-own", scn_mixed(model, s4, true));
                        if (unified) {
                            // KV lending: the cache starts with fewer cells and is made again as it fills up
                            setenv("LLAMA_KV_LEND_ANY_DEVICE", "1", 1);
                            setenv("LLAMA_KV_LEND", "1024", 1);
                            g_log.clear();
                            const logits_t lent = scn_mixed(model, s2, true);
                            const bool grew = g_log.find("KV lend: on") != std::string::npos;
                            if (grew && lent.size() == alone.size() && memcmp(lent.data(), alone.data(), lent.size()*sizeof(float)) != 0) {
                                if (getenv("KVW_LOG")) {
                                    fputs(g_log.c_str(), stderr);
                                }
                                // the control: a plain q8_0 cache with and without lending
                                const std::string keep = g_log;
                                cfg p8 = s2;
                                p8.type   = GGML_TYPE_Q8_0;
                                p8.window = -1;
                                const logits_t p1 = scn_mixed(model, p8, true);
                                unsetenv("LLAMA_KV_LEND");
                                const logits_t p0 = scn_mixed(model, p8, true);
                                const double   dl = p0.empty() || p0.size() != p1.size() ? 0.0 : max_rel(p1, p0);
                                if (dl > 0.0) {
                                    char buf[96];
                                    snprintf(buf, sizeof(buf), " (plain q8_0 depends on lending too: %.1e)", dl);
                                    res += buf;
                                    tol_mixed = std::max({ tol, tol_mixed, 2*dl });
                                }
                                g_log = keep;
                            }
                            unsetenv("LLAMA_KV_LEND");
                            if (grew || alone.empty()) {
                                check_mixed("lend", lent);
                                const logits_t r0 = scn_lend_restore(model, s2, false);
                                setenv("LLAMA_KV_LEND", "1024", 1);
                                g_log.clear();
                                const logits_t r1 = scn_lend_restore(model, s2, true);
                                const bool grew_there = g_log.find("(sequence state restore") != std::string::npos;
                                unsetenv("LLAMA_KV_LEND");
                                check("lend-restore", r1, r0, std::max(tol, tol_mixed));
                                if (!grew_there && !r0.empty()) {
                                    res += "(the cache did not grow for it)";
                                    n_fail++;
                                }
                            } else {
                                res += " lend off"; // models with other kinds of memory do not lend
                            }
                            // a batch with more sequences changes the sums of the other layers too: a grown pool = a pool with room for all,
                            // and taking turns (one or two sequences per micro-batch) is as far from a sequence alone as the plain cache
                            const logits_t all = scn_batch(model, s4, 4);
                            check("batch-grow", scn_batch(model, s2, 4), all, tol);
                            const logits_t one = scn_batch(model, s2, 1);
                            cfg q8 = q4;
                            q8.type = GGML_TYPE_Q8_0;
                            const logits_t p4 = scn_batch(model, q8, 4);
                            const double  dp = p4.empty() ? 0.0 : max_rel(p4, scn_batch(model, q8, 1));
                            setenv("LLAMA_KV_WINDOW_GROW", "0", 1);
                            g_log.clear();
                            check("batch-turns", scn_batch(model, s2, 4), one, std::max({ tol, 1e-6, 4*dp }));
                            if (!one.empty()) {
                                moved_ok("batch");
                            }
                            unsetenv("LLAMA_KV_WINDOW_GROW");
                            cfg t = same;
                            t.window = 30;
                            check("tight", scn_tight(model, t), scn_tight(model, q4), std::max(tol, 2e-5));
                        }
                    }
                }
                set_rows(false);
#endif

                for (const uint32_t n_ubatch : { 64u, 512u }) {
                    for (const bool one : { false, true }) {
                        for (const bool seqs : { false, true }) {
                            cfg f = same;
                            f.n_ctx    = 4096;
                            f.n_ubatch = n_ubatch;
                            f.window   = one ? n_ubatch : 0;
                            cfg p = f;
                            p.window = -1;
                            g_log.clear();
                            set_rows(seqs || one);
                            const logits_t a = seqs ? scn_seqs(model, f) : scn_long(model, f);
                            const bool full = g_log.find(" forced out, ") != std::string::npos && g_log.find(" 0 forced out, 0 tokens") == std::string::npos;
                            check(full && !a.empty() ? "full(pool ran full)" : "full", full ? logits_t() : a, seqs ? scn_seqs(model, p) : scn_long(model, p),
                                  std::max(tol, cell_noise(model, q4)));
                            set_rows(false);
                        }
                    }
                }

                cfg q8q8 = same;
                q8q8.type  = GGML_TYPE_Q8_0;
                q8q8.wtype = GGML_TYPE_Q8_0;
                check("q8+q8", scn_long(model, q8q8), scn_long(model, q8), std::max(tol, 4*cell_noise(model, q4))); // MiniMax-M3 takes the rows out as f16
                {
                    // K all in q8_0, only old V in q4_0 (models with K and V in one tensor refuse two types)
                    cfg k8 = w8;
                    k8.k_hot = true;
                    cfg wk = k8;
                    wk.window = 600;
                    const logits_t r = scn_short(model, wk);
                    check("k8-recent", r, r.empty() ? logits_t() : scn_short(model, q8), tol);
                    g_log.clear();
                    const logits_t a = scn_long(model, k8);
                    if (!a.empty() && g_log.find("KV window on") != std::string::npos) {
                        const logits_t b = scn_long(model, q8);
                        if (a == b) {
                            res += " k8-old FAIL(no V in q4_0)";
                            n_fail++;
                        }
#ifndef _WIN32
                        set_rows(true);
                        k8.window = 200;
                        check("k8-mixed", scn_mixed(model, k8, true), scn_mixed(model, k8, false), std::max(tol, 2*cell_noise(model, q4)));
                        set_rows(false);
#endif
                    }
                }
                for (const ggml_type t : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 }) {
                    cfg f = w8;
                    f.type  = t;
                    f.wtype = GGML_TYPE_F16;
                    g_log.clear();
                    const logits_t a = scn_long(model, f);
                    const bool ran = !a.empty() && g_log.find("KV window on") != std::string::npos;
                    // Metal and Vulkan have no kernel for a f16 window: they refuse the pair, and the whole cache is made in f16
                    const size_t off = g_log.find("KV window off for this");
                    const std::string why = off == std::string::npos ? "" : g_log.substr(off, g_log.find('\n', off) - off);
                    if (!ran && !a.empty() && (why.find(" on MTL") != std::string::npos || why.find(" on Vulkan") != std::string::npos)) {
                        cfg p;
                        p.type = GGML_TYPE_F16;
                        check(t == GGML_TYPE_Q4_0 ? "q4+f16-refused" : "q8+f16-refused", a, scn_long(model, p), tol);
                    } else {
                        check(t == GGML_TYPE_Q4_0 ? "q4+f16" : "q8+f16", { ran ? 1.0f : 0.0f }, { 1.0f }, 0.0);
                    }
                }
            }
        } else {
            check("long", scn_long(model, w8), scn_long(model, w8), 0.0);
        }
        printf("%-34s | %s |%s\n", name.c_str(), line.c_str(), res.c_str());
        fflush(stdout);
        llama_model_free(model);
    }
    printf("%zu models, window on for %d, %d failed checks\n", files.size(), n_on, n_fail);
    llama_backend_free();
    return n_fail == 0 ? 0 : 1;
}
