// SPDX-License-Identifier: AGPL-3.0-only
// KV-tail lending (LLAMA_KV_LEND): the logits of a context that allocates fewer KV cells than its context and grows
// them on demand (state save, make the memory again, state restore) must be bit-identical to a plain context.
// With a qwen4exp model (llama_memory_hybrid_idx: recurrent states, attention KV and a QSA indexer cache whose k-pool
// layout names cells) the mid-sequence edit script removes a cell inside the sequence before every decode, so every
// growth carries a pending regrouping over (a pool that is not pooled again keeps a stale pooled key, which changes the
// top-k selection and the logits); the rollback script does the same with speculative-decoding rollbacks at the end.
//
// usage: test-kv-lend <model.gguf> [swa_override] [n_ctx] [lend]
// runs on the CPU with LLAMA_KV_LEND_ANY_DEVICE=1 (no GPU / MoE cache needed for the growth path)

#include "llama.h"
#include "ggml-cpu.h"
#include "../ggml/src/ggml-backend-impl.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static int g_n_on     = 0;
static int g_n_grow   = 0;
static int g_n_off    = 0;
static int g_n_fail   = 0;
static bool g_verbose = false;

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (strstr(text, "KV lend: on")) {
        g_n_on++;
    }
    if (strstr(text, "KV lend: growth ") && !strstr(text, "KV lend: growth failed")) {
        g_n_grow++;
    }
    if (strstr(text, "KV lend: growth failed")) {
        g_n_fail++;
    } else
    if (strstr(text, "KV lend off")) {
        g_n_off++;
    }
    if (strstr(text, "KV lend") || level >= GGML_LOG_LEVEL_ERROR || g_verbose) {
        fputs(text, stderr);
    }
}

struct cfg {
    std::string path;
    int64_t     swa      = 0; // override of <arch>.attention.sliding_window, 0 = none
    uint32_t    n_ctx    = 4096;
    uint32_t    n_seq    = 1;
    bool        fa       = true;
    long        lend     = 256;
    uint32_t    n_rs_seq = 0; // recurrent-state snapshots for rollbacks (hybrid models refuse a partial seq_rm without them)
};

struct rng {
    uint64_t s;
    uint32_t next() { s = s*6364136223846793005ull + 1442695040888963407ull; return (uint32_t) (s >> 33); }
};

struct result {
    std::vector<std::vector<float>> rows;
    int n_grow = 0;
    int n_on   = 0;
    bool ok    = true;
    bool na    = false; // the script does not apply to this model
};

static llama_model * load(const cfg & c, std::vector<llama_model_kv_override> & ov) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    ov.clear();
    if (c.swa > 0) {
        llama_model * probe = nullptr;
        (void) probe;
        llama_model_kv_override o = {};
        o.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        // arch prefix: read from the file name of the key in the model after loading would need a second load,
        // so the caller passes the architecture through LLAMA_KV_LEND_TEST_ARCH
        const char * arch = getenv("LLAMA_KV_LEND_TEST_ARCH");
        snprintf(o.key, sizeof(o.key), "%s.attention.sliding_window", arch ? arch : "gemma3");
        o.val_i64 = c.swa;
        ov.push_back(o);
        llama_model_kv_override end = {};
        ov.push_back(end);
        mp.kv_overrides = ov.data();
    }
    return llama_model_load_from_file(c.path.c_str(), mp);
}

static llama_context * make_ctx(llama_model * model, const cfg & c, bool lend) {
    if (lend) {
        setenv("LLAMA_KV_LEND", std::to_string(c.lend).c_str(), 1);
        setenv("LLAMA_KV_LEND_ANY_DEVICE", "1", 1);
    } else {
        unsetenv("LLAMA_KV_LEND");
        unsetenv("LLAMA_KV_LEND_ANY_DEVICE");
    }
    auto cp = llama_context_default_params();
    cp.n_ctx           = c.n_ctx;
    cp.n_batch         = 128;
    cp.n_ubatch        = 128;
    cp.n_seq_max       = c.n_seq;
    cp.n_rs_seq        = c.n_rs_seq;
    cp.kv_unified      = true;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.flash_attn_type = c.fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    // the server default (llama-server --swa-full is off), LLAMA_KV_LEND_TEST_SWA_FULL=1 for the library default
    cp.swa_full        = getenv("LLAMA_KV_LEND_TEST_SWA_FULL") != nullptr && atoi(getenv("LLAMA_KV_LEND_TEST_SWA_FULL")) != 0;
    llama_context * ctx = llama_init_from_model(model, cp);
    unsetenv("LLAMA_KV_LEND");
    unsetenv("LLAMA_KV_LEND_ANY_DEVICE");
    return ctx;
}

// decode tokens [i0, i1) of seq s in chunks of up to n_chunk, keep all logits rows
static bool feed(llama_context * ctx, const std::vector<llama_token> & toks, int i0, int i1, llama_seq_id s, llama_pos & pos,
        int n_chunk, int n_vocab, std::vector<std::vector<float>> & rows) {
    llama_batch b = llama_batch_init(n_chunk, 0, 1);
    for (int i = i0; i < i1; ) {
        const int n = std::min(n_chunk, i1 - i);
        b.n_tokens = 0;
        for (int j = 0; j < n; ++j) {
            b.token   [b.n_tokens] = toks[i + j];
            b.pos     [b.n_tokens] = pos++;
            b.n_seq_id[b.n_tokens] = 1;
            b.seq_id  [b.n_tokens][0] = s;
            b.logits  [b.n_tokens] = true;
            b.n_tokens++;
        }
        if (llama_decode(ctx, b) != 0) {
            fprintf(stderr, "decode failed at token %d\n", i);
            llama_batch_free(b);
            return false;
        }
        for (int j = 0; j < n; ++j) {
            const float * l = llama_get_logits_ith(ctx, j);
            rows.emplace_back(l, l + n_vocab);
        }
        i += n;
    }
    llama_batch_free(b);
    return true;
}

// script A: one sequence, a 300-token prompt in ubatches, then single tokens to n_total, then 2 x 64-token chunks
static result script_single(llama_model * model, const cfg & c, bool lend, int n_total) {
    result r;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    rng g = {1234};
    std::vector<llama_token> toks(n_total + 256);
    for (auto & t : toks) {
        t = (llama_token) (g.next() % (uint32_t) n_vocab);
    }
    const int on0 = g_n_on, gr0 = g_n_grow;
    llama_context * ctx = make_ctx(model, c, lend);
    if (!ctx) {
        r.ok = false;
        return r;
    }
    llama_pos pos = 0;
    r.ok = feed(ctx, toks, 0, 300, 0, pos, 128, n_vocab, r.rows) &&
           feed(ctx, toks, 300, n_total - 128, 0, pos, 1, n_vocab, r.rows) &&
           feed(ctx, toks, n_total - 128, n_total, 0, pos, 64, n_vocab, r.rows);
    llama_free(ctx);
    r.n_on   = g_n_on - on0;
    r.n_grow = g_n_grow - gr0;
    return r;
}

// script B: two sequences in one unified cache, interleaved, with a range of seq 1 removed (holes), then seq 1 dropped
static result script_two(llama_model * model, const cfg & c, bool lend, int n_each) {
    result r;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    rng g = {99};
    std::vector<llama_token> t0(n_each), t1(n_each);
    for (auto & t : t0) { t = (llama_token) (g.next() % (uint32_t) n_vocab); }
    for (auto & t : t1) { t = (llama_token) (g.next() % (uint32_t) n_vocab); }
    const int on0 = g_n_on, gr0 = g_n_grow;
    llama_context * ctx = make_ctx(model, c, lend);
    if (!ctx) {
        r.ok = false;
        return r;
    }
    llama_pos p0 = 0, p1 = 0;
    int i0 = 0, i1 = 0;
    bool ok = feed(ctx, t0, 0, 200, 0, p0, 128, n_vocab, r.rows) && feed(ctx, t1, 0, 150, 1, p1, 128, n_vocab, r.rows);
    i0 = 200; i1 = 150;
    bool removed = false;
    while (ok && (i0 < n_each || i1 < n_each)) {
        if (i0 < n_each) { ok = ok && feed(ctx, t0, i0, std::min(n_each, i0 + 3), 0, p0, 3, n_vocab, r.rows); i0 = std::min(n_each, i0 + 3); }
        if (i1 < n_each) { ok = ok && feed(ctx, t1, i1, std::min(n_each, i1 + 2), 1, p1, 2, n_vocab, r.rows); i1 = std::min(n_each, i1 + 2); }
        if (!removed && i1 >= 600) {
            llama_memory_seq_rm(llama_get_memory(ctx), 1, 100, 300);
            removed = true;
        }
    }
    r.ok = ok;
    llama_free(ctx);
    r.n_on   = g_n_on - on0;
    r.n_grow = g_n_grow - gr0;
    return r;
}

// script D: speculative-decoding rollbacks: 4 tokens decoded, the last 1-3 removed again (a rejected draft), the
// accepted ones decoded again, so the decode that grows the KV follows a sequence edit
static result script_rollback(llama_model * model, const cfg & c, bool lend, int n_total) {
    result r;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    rng g = {4242};
    std::vector<llama_token> toks(n_total + 8);
    for (auto & t : toks) {
        t = (llama_token) (g.next() % (uint32_t) n_vocab);
    }
    const int on0 = g_n_on, gr0 = g_n_grow;
    llama_context * ctx = make_ctx(model, c, lend);
    if (!ctx) {
        r.ok = false;
        return r;
    }
    if ((llama_model_is_recurrent(model) || llama_model_is_hybrid(model)) && llama_n_rs_seq(ctx) == 0) {
        // the architecture has no recurrent rollback: nothing to compare
        r.na = true;
        llama_free(ctx);
        return r;
    }
    llama_pos pos = 0;
    bool ok = feed(ctx, toks, 0, 250, 0, pos, 128, n_vocab, r.rows);
    int i = 250;
    while (ok && i + 4 <= n_total) {
        std::vector<std::vector<float>> draft_rows; // the rejected tokens' rows are not compared
        llama_pos p = pos;
        ok = feed(ctx, toks, i, i + 4, 0, p, 4, n_vocab, draft_rows);
        const int n_acc = 1 + (int) (g.next() % 3);
        ok = ok && llama_memory_seq_rm(llama_get_memory(ctx), 0, pos + n_acc, -1);
        ok = ok && feed(ctx, toks, i + n_acc, i + n_acc + 1, 0, p = pos + n_acc, 1, n_vocab, r.rows);
        pos = p;
        i  += n_acc + 1;
    }
    r.ok = ok;
    llama_free(ctx);
    r.n_on   = g_n_on - on0;
    r.n_grow = g_n_grow - gr0;
    return r;
}

// script E: one cell inside the sequence removed before every 4-token decode (k-pools from there on regroup), so the
// decodes that grow the KV follow a sequence edit
static result script_midedit(llama_model * model, const cfg & c, bool lend, int n_total) {
    result r;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    rng g = {777};
    std::vector<llama_token> toks(n_total + 8);
    for (auto & t : toks) {
        t = (llama_token) (g.next() % (uint32_t) n_vocab);
    }
    const int on0 = g_n_on, gr0 = g_n_grow;
    llama_context * ctx = make_ctx(model, c, lend);
    if (!ctx) {
        r.ok = false;
        return r;
    }
    llama_pos pos = 0;
    bool ok = feed(ctx, toks, 0, 250, 0, pos, 128, n_vocab, r.rows);
    for (int i = 250; ok && i + 4 <= n_total; i += 4) {
        const llama_pos k = 16 + (llama_pos) (g.next() % (uint32_t) (pos - 64));
        ok = llama_memory_seq_rm(llama_get_memory(ctx), 0, k, k + 1) &&
             feed(ctx, toks, i, i + 4, 0, pos, 4, n_vocab, r.rows);
    }
    r.ok = ok;
    llama_free(ctx);
    r.n_on   = g_n_on - on0;
    r.n_grow = g_n_grow - gr0;
    return r;
}

// the CPU buffer type with allocations that fail on request: as a device whose memory another program took
static ggml_backend_buffer_t (*g_alloc)(ggml_backend_buffer_type_t, size_t) = nullptr;
static int g_alloc_skip = -1; // allocations that still work, < 0: all of them
static int g_alloc_fail = 0;  // allocations that fail after them
static int g_n_refused  = 0;

static ggml_backend_buffer_t alloc_or_fail(ggml_backend_buffer_type_t buft, size_t size) {
    if (g_alloc_skip >= 0) {
        if (g_alloc_skip > 0) {
            g_alloc_skip--;
        } else if (g_alloc_fail > 0) {
            g_alloc_fail--;
            g_n_refused++;
            return nullptr;
        }
    }
    return g_alloc(buft, size);
}

// script F: allocations fail while the KV grows (from token n_from on the first n_skip ones work, then n_fail do not). A decode may refuse the batch, but the
// context must stay usable with everything it holds: after the memory is back, the same batch and the rest give the plain logits
static result script_alloc_fail(llama_model * model, const cfg & c, bool lend, int n_total, int n_from, int n_skip, int n_fail, bool & hit) {
    result r;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    rng g = {31};
    std::vector<llama_token> toks(n_total);
    for (auto & t : toks) {
        t = (llama_token) (g.next() % (uint32_t) n_vocab);
    }
    const int on0 = g_n_on, gr0 = g_n_grow;
    llama_context * ctx = make_ctx(model, c, lend);
    if (!ctx) {
        r.ok = false;
        return r;
    }
    const int refused0 = g_n_refused;
    llama_pos pos = 0;
    try {
        for (int i = 0; r.ok && i < n_total; i += 64) {
            const int i1 = std::min(n_total, i + 64);
            // every batch may be the one that grows
            g_alloc_skip = lend && i >= n_from && g_n_refused == refused0 ? n_skip : -1;
            g_alloc_fail = n_fail;
            const llama_pos pos0  = pos;
            const size_t    rows0 = r.rows.size();
            r.ok = feed(ctx, toks, i, i1, 0, pos, 64, n_vocab, r.rows);
            g_alloc_skip = -1;
            if (!r.ok && g_n_refused > refused0) {
                // the memory is back: the same batch again, once the context is willing to try
                std::this_thread::sleep_for(std::chrono::milliseconds(1100));
                pos = pos0;
                r.rows.resize(rows0);
                r.ok = feed(ctx, toks, i, i1, 0, pos, 64, n_vocab, r.rows);
            }
        }
    } catch (const std::exception & err) {
        g_alloc_skip = -1;
        printf("decode threw: %s\n", err.what());
        fflush(stdout);
        r.ok = false;
    }
    g_alloc_skip = -1;
    hit = g_n_refused > refused0;
    llama_free(ctx);
    r.n_on   = g_n_on - on0;
    r.n_grow = g_n_grow - gr0;
    return r;
}

// script C: a sequence state saved from a plain context and restored into this one (longer than the lent cells), then decode;
// from host memory, or from a sequence state file (a server slot) or a context state file
static result script_restore(llama_model * model, const cfg & c, bool lend, const std::vector<uint8_t> & state, const std::vector<llama_token> & toks, int n_saved,
        const char * seq_file = nullptr, const char * ctx_file = nullptr) {
    result r;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int on0 = g_n_on, gr0 = g_n_grow;
    llama_context * ctx = make_ctx(model, c, lend);
    if (!ctx) {
        r.ok = false;
        return r;
    }
    bool   ok = false;
    size_t n  = 0;
    if (seq_file || ctx_file) {
        // the files hold the state and the tokens it was saved with
        std::vector<llama_token> got(n_saved);
        size_t n_got = 0;
        ok = seq_file ? llama_state_seq_load_file(ctx, seq_file, 0, got.data(), got.size(), &n_got) > 0 :
                        llama_state_load_file(ctx, ctx_file, got.data(), got.size(), &n_got);
        ok = ok && n_got == got.size() && std::equal(got.begin(), got.end(), toks.begin());
    } else {
        n  = llama_state_seq_set_data(ctx, state.data(), state.size(), 0);
        ok = n == state.size();
    }
    if (!ok) {
        fprintf(stderr, "state restore failed (%zu of %zu bytes)\n", n, state.size());
        r.ok = false;
        llama_free(ctx);
        return r;
    }
    llama_pos pos = n_saved;
    r.ok = feed(ctx, toks, n_saved, n_saved + 200, 0, pos, 1, n_vocab, r.rows) &&
           feed(ctx, toks, n_saved + 200, n_saved + 400, 0, pos, 100, n_vocab, r.rows);
    llama_free(ctx);
    r.n_on   = g_n_on - on0;
    r.n_grow = g_n_grow - gr0;
    return r;
}

static bool compare(const char * name, const result & a, const result & b, int min_grow) {
    if (a.na && b.na) {
        printf("%-34s N/A: the model refuses partial recurrent rollbacks (llama_n_rs_seq = 0)\n", name);
        fflush(stdout);
        return true;
    }
    bool ok = a.ok && b.ok && a.rows.size() == b.rows.size();
    size_t n_diff = 0, first = SIZE_MAX;
    double max_abs = 0.0;
    if (ok) {
        for (size_t i = 0; i < a.rows.size(); ++i) {
            if (memcmp(a.rows[i].data(), b.rows[i].data(), a.rows[i].size()*sizeof(float)) != 0) {
                n_diff++;
                if (first == SIZE_MAX) {
                    first = i;
                }
                for (size_t j = 0; j < a.rows[i].size(); ++j) {
                    max_abs = std::max(max_abs, (double) std::fabs(a.rows[i][j] - b.rows[i][j]));
                }
            }
        }
    }
    const bool engaged = b.n_on == 1 && b.n_grow >= min_grow && a.n_on == 0 && a.n_grow == 0;
    const bool pass = ok && n_diff == 0 && engaged;
    printf("%-34s %s: rows %zu / %zu, differing rows %zu (first %lld, max |d| %.3g), lend on %d, growths %d (plain: on %d, growths %d)\n",
        name, pass ? "PASS" : "FAIL", a.rows.size(), b.rows.size(), n_diff, first == SIZE_MAX ? -1LL : (long long) first, max_abs,
        b.n_on, b.n_grow, a.n_on, a.n_grow);
    fflush(stdout);
    return pass;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.gguf [swa_override] [n_ctx] [lend]\n", argv[0]);
        return 2;
    }
    g_verbose = getenv("LLAMA_KV_LEND_TEST_VERBOSE") != nullptr;
    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    cfg c;
    c.path = argv[1];
    if (argc > 2) { c.swa   = atoll(argv[2]); }
    if (argc > 3) { c.n_ctx = (uint32_t) atoi(argv[3]); }
    if (argc > 4) { c.lend  = atol(argv[4]); }

    std::vector<llama_model_kv_override> ov;
    llama_model * model = load(c, ov);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", c.path.c_str());
        return 2;
    }
    char desc[256];
    llama_model_desc(model, desc, sizeof(desc));
    printf("model %s (%s), n_ctx %u, lend %ld, swa override %lld, swa_full %d\n", c.path.c_str(), desc, c.n_ctx, c.lend, (long long) c.swa,
        getenv("LLAMA_KV_LEND_TEST_SWA_FULL") != nullptr && atoi(getenv("LLAMA_KV_LEND_TEST_SWA_FULL")) != 0);

    bool all = true;
    const int n_total = (int) c.n_ctx - 300;

    // LLAMA_KV_LEND_TEST_PLAIN_ONLY=1: only the plain runs, print a hash of their logits (to compare this build, lend off,
    // with a build without the lend patch)
    if (getenv("LLAMA_KV_LEND_TEST_PLAIN_ONLY") != nullptr) {
        uint64_t h = 1469598103934665603ull;
        size_t n_rows = 0;
        auto mix = [&](const result & r) {
            for (const auto & row : r.rows) {
                const unsigned char * p = (const unsigned char *) row.data();
                for (size_t i = 0; i < row.size()*sizeof(float); ++i) {
                    h = (h ^ p[i])*1099511628211ull;
                }
                n_rows++;
            }
        };
        for (bool fa : { true, false }) {
            cfg cc = c;
            cc.fa = fa;
            mix(script_single(model, cc, false, n_total));
        }
        {
            cfg cc = c;
            cc.n_seq = 2;
            mix(script_two(model, cc, false, ((int) c.n_ctx - 400)/2));
        }
        {
            cfg cc = c;
            cc.fa       = true;
            cc.n_rs_seq = 3;
            mix(script_rollback(model, cc, false, n_total));
        }
        {
            cfg cc = c;
            cc.fa = true;
            mix(script_midedit(model, cc, false, n_total));
        }
        printf("plain logits: %zu rows, fnv1a64 %016llx\n", n_rows, (unsigned long long) h);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    for (bool fa : { true, false }) {
        cfg cc = c;
        cc.fa = fa;
        const result a = script_single(model, cc, false, n_total);
        const result b = script_single(model, cc, true,  n_total);
        all &= compare(fa ? "single seq, FA on" : "single seq, FA off", a, b, 3);
    }
    {
        cfg cc = c;
        cc.n_seq = 2;
        cc.fa    = true;
        const int n_each = ((int) c.n_ctx - 400)/2;
        const result a = script_two(model, cc, false, n_each);
        const result b = script_two(model, cc, true,  n_each);
        all &= compare("two seqs unified + holes, FA on", a, b, 3);
    }
    {
        cfg cc = c;
        cc.fa       = true;
        cc.n_rs_seq = 3;
        const result a = script_rollback(model, cc, false, n_total);
        const result b = script_rollback(model, cc, true,  n_total);
        all &= compare("draft rollbacks across growths, FA on", a, b, 3);
    }
    {
        cfg cc = c;
        cc.fa = true;
        const result a = script_midedit(model, cc, false, n_total);
        const result b = script_midedit(model, cc, true,  n_total);
        all &= compare("mid-sequence edits across growths", a, b, 3);
    }
    {
        // the saved state comes from a plain context
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        rng g = {7};
        const int n_saved = 1500;
        std::vector<llama_token> toks(n_saved + 400);
        for (auto & t : toks) { t = (llama_token) (g.next() % (uint32_t) n_vocab); }
        cfg cc = c;
        cc.fa = true;
        llama_context * ctx = make_ctx(model, cc, false);
        std::vector<std::vector<float>> rows;
        llama_pos pos = 0;
        bool ok = ctx && feed(ctx, toks, 0, n_saved, 0, pos, 128, n_vocab, rows);
        std::vector<uint8_t> state;
        if (ok) {
            state.resize(llama_state_seq_get_size(ctx, 0));
            ok = llama_state_seq_get_data(ctx, state.data(), state.size(), 0) == state.size();
        }
        const std::string seq_file = "test-kv-lend-seq.bin";
        const std::string ctx_file = "test-kv-lend-ctx.bin";
        ok = ok && llama_state_seq_save_file(ctx, seq_file.c_str(), 0, toks.data(), n_saved) > 0 &&
             llama_state_save_file(ctx, ctx_file.c_str(), toks.data(), n_saved);
        if (ctx) {
            llama_free(ctx);
        }
        if (!ok) {
            printf("restore: FAIL (saving the state)\n");
            all = false;
        } else {
            const result a = script_restore(model, cc, false, state, toks, n_saved);
            const result b = script_restore(model, cc, true,  state, toks, n_saved);
            all &= compare("seq state restore past the cells", a, b, 1);
            const result fa = script_restore(model, cc, false, state, toks, n_saved, seq_file.c_str());
            const result fb = script_restore(model, cc, true,  state, toks, n_saved, seq_file.c_str());
            all &= compare("seq state file past the cells", fa, fb, 1);
            const result ga = script_restore(model, cc, false, state, toks, n_saved, nullptr, ctx_file.c_str());
            const result gb = script_restore(model, cc, true,  state, toks, n_saved, nullptr, ctx_file.c_str());
            all &= compare("context state file past the cells", ga, gb, 1);
        }
        std::remove(seq_file.c_str());
        std::remove(ctx_file.c_str());
    }

    {
        cfg cc = c;
        cc.fa = true;
        const int n_part = std::min(n_total, (int) (5*c.lend));
        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
        g_alloc = buft->iface.alloc_buffer;
        buft->iface.alloc_buffer = alloc_or_fail;
        bool hit = false;
        const result a = script_alloc_fail(model, cc, false, n_part, 0, 0, 0, hit);
        // at the second growth twice the cells and the needed cells differ: one failure makes the KV grow in a smaller step
        for (int n_from : { 0, (int) (2*c.lend) })
        for (int n_fail : { 1, 1000000 }) {
            for (int n_skip = 0; n_skip < 64; ++n_skip) {
                const int fail0 = g_n_fail;
                const result b = script_alloc_fail(model, cc, true, n_part, n_from, n_skip, n_fail, hit);
                if (!hit) {
                    // a growth makes no more than n_skip allocations: every one of them has failed once
                    all &= n_skip > 0;
                    break;
                }
                const std::string name = "from " + std::to_string(n_from) + ": alloc " + std::to_string(n_skip) + (n_fail == 1 ? " fails once" : " and later fail");
                all &= compare(name.c_str(), a, b, 1);
                printf("  growths that failed: %d\n", g_n_fail - fail0);
            }
        }
        buft->iface.alloc_buffer = g_alloc;
    }

    llama_model_free(model);
    llama_backend_free();
    printf("%s\n", all ? "ALL PASS" : "SOME FAILED");
    return all ? 0 : 1;
}
