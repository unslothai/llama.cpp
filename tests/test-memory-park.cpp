// SPDX-License-Identifier: AGPL-3.0-only
// [TAG_PREEMPT] What a server park does to the memory, on any model: a memory that says it shares cells must free a
// sequence's cells when the sequence is saved and removed (llama_memory_n_cells_used drops by them), another sequence
// may take them meanwhile, and the restored sequence must continue exactly as if it had never left.
// Also: a sequence sharing a prefix frees only its own tail (zero-benefit victims are visible to the scheduler), and
// several sequences with distinct histories, parked together and restored into other physical rows (recurrent / GDN /
// QSA state included), keep their serialized state byte for byte and decode a long greedy continuation identically.

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static bool decode(llama_context * ctx, const std::vector<std::pair<llama_seq_id, llama_pos>> & runs, int n, int salt) {
    llama_batch batch = llama_batch_init(n * (int) runs.size(), 0, 1);
    int k = 0;
    for (const auto & [seq, p0] : runs) {
        for (int i = 0; i < n; ++i, ++k) {
            batch.token[k]     = 3 + (salt * 7 + seq * 13 + (p0 + i) * 5) % 100;
            batch.pos[k]       = p0 + i;
            batch.n_seq_id[k]  = 1;
            batch.seq_id[k][0] = seq;
            batch.logits[k]    = i == n - 1;
        }
    }
    batch.n_tokens = k;
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    return ok;
}

static llama_context * make_ctx(llama_model * model, int n_seq_max = 2) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx      = 512;
    cparams.n_batch    = 256;
    cparams.n_ubatch   = 256;
    cparams.n_seq_max  = n_seq_max;
    cparams.kv_unified = true;
    cparams.n_threads  = 4;
    return llama_init_from_model(model, cparams);
}

// seq 0: 64 tokens, seq 1: 48 tokens, then seq 0 grows by 40 while seq 1 is away (parked) or not, then one step of both
static bool prefix(llama_context * ctx) {
    return decode(ctx, { { 0, 0 } }, 64, 1) && decode(ctx, { { 1, 0 } }, 48, 2);
}

static std::vector<float> last_step(llama_context * ctx, const llama_model * model) {
    if (!decode(ctx, { { 0, 104 }, { 1, 48 } }, 1, 3)) {
        return {};
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<float> res;
    for (int i = 0; i < 2; ++i) {
        const float * l = llama_get_logits_ith(ctx, i);
        res.insert(res.end(), l, l + n_vocab);
    }
    return res;
}


static uint64_t fnv1a(const std::vector<uint8_t> & v) {
    uint64_t h = 1469598103934665603ull;
    for (uint8_t b : v) {
        h = (h ^ b) * 1099511628211ull;
    }
    return h;
}

static std::vector<uint8_t> save_seq(llama_context * ctx, llama_seq_id seq) {
    std::vector<uint8_t> v(llama_state_seq_get_size_ext(ctx, seq, 0));
    v.resize(llama_state_seq_get_data_ext(ctx, v.data(), v.size(), seq, 0));
    return v;
}

struct gen_seq {
    llama_seq_id seq;
    llama_pos    pos;
    llama_token  next;
};

// one greedy step for every listed sequence in one batch; appends the sampled tokens and the logits
static bool gen_step(llama_context * ctx, const llama_model * model, std::vector<gen_seq *> seqs,
                     std::vector<llama_token> & toks, std::vector<float> & logits) {
    llama_batch batch = llama_batch_init((int) seqs.size(), 0, 1);
    for (size_t i = 0; i < seqs.size(); ++i) {
        batch.token[i]     = seqs[i]->next;
        batch.pos[i]       = seqs[i]->pos;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seqs[i]->seq;
        batch.logits[i]    = true;
    }
    batch.n_tokens = (int) seqs.size();
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    if (!ok) {
        return false;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (size_t i = 0; i < seqs.size(); ++i) {
        const float * l = llama_get_logits_ith(ctx, (int) i);
        logits.insert(logits.end(), l, l + n_vocab);
        seqs[i]->next = (llama_token) (std::max_element(l, l + n_vocab) - l);
        seqs[i]->pos++;
        toks.push_back(seqs[i]->next);
    }
    return true;
}

// seqs 0, 1, 2 with distinct 40-token prompts generate 24 steps; with `park` seqs 0 and 1 are saved and removed; seq 3
// prefills 40 tokens and generates 8 steps beside seq 2 (taking free rows); seqs 0 and 1 are restored (at least one of
// them lands in a row it did not hold before) and all four generate 40 more steps.
struct multi_result {
    bool                     ok = false;
    std::vector<llama_token> toks;
    std::vector<float>       logits;
    std::vector<uint8_t>     saved[2];
    std::vector<uint8_t>     restored[2];
    int32_t                  used_before = -1, used_parked = -1;
};

static multi_result run_multi(llama_model * model, bool park) {
    multi_result r;
    llama_context * ctx = make_ctx(model, 4);
    if (!ctx) {
        return r;
    }
    llama_memory_t mem = llama_get_memory(ctx);
    gen_seq g[4] = { { 0, 40, 0 }, { 1, 40, 0 }, { 2, 40, 0 }, { 3, 40, 0 } };
    bool ok = true;
    for (int s = 0; s < 3 && ok; ++s) {
        ok = decode(ctx, { { s, 0 } }, 40, 10 + s);
        if (ok) {
            const float * l = llama_get_logits_ith(ctx, -1);
            const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
            g[s].next = (llama_token) (std::max_element(l, l + n_vocab) - l);
        }
    }
    for (int i = 0; i < 24 && ok; ++i) {
        ok = gen_step(ctx, model, { &g[0], &g[1], &g[2] }, r.toks, r.logits);
    }
    if (ok && park) {
        r.used_before = llama_memory_n_cells_used(mem, nullptr, 0, nullptr);
        for (int s = 0; s < 2; ++s) {
            r.saved[s] = save_seq(ctx, s);
            llama_memory_seq_rm(mem, s, -1, -1);
        }
        r.used_parked = llama_memory_n_cells_used(mem, nullptr, 0, nullptr);
    }
    if (ok) {
        ok = decode(ctx, { { 3, 0 } }, 40, 13);
    }
    if (ok) {
        const float * l = llama_get_logits_ith(ctx, -1);
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        g[3].next = (llama_token) (std::max_element(l, l + n_vocab) - l);
    }
    for (int i = 0; i < 8 && ok; ++i) {
        ok = gen_step(ctx, model, { &g[2], &g[3] }, r.toks, r.logits);
    }
    if (ok && park) {
        for (int s = 1; s >= 0 && ok; --s) {
            ok = llama_state_seq_set_data_ext(ctx, r.saved[s].data(), r.saved[s].size(), s, 0) == r.saved[s].size();
            r.restored[s] = save_seq(ctx, s);
        }
    }
    for (int i = 0; i < 40 && ok; ++i) {
        ok = gen_step(ctx, model, { &g[0], &g[1], &g[2], &g[3] }, r.toks, r.logits);
    }
    r.ok = ok;
    llama_free(ctx);
    return r;
}

static int check(const char * what, int64_t got, int64_t want) {
    printf("%-60s %6lld (want %lld)\n", what, (long long) got, (long long) want);
    return got == want ? 0 : 1;
}

int main(int argc, char ** argv) {
    const char * path = nullptr;
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0) {
            path = argv[i + 1];
        }
    }
    if (!path) {
        fprintf(stderr, "usage: %s -m model.gguf\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path, mparams);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", path);
        return 1;
    }

    // reference: seq 1 never leaves
    llama_context * ref = make_ctx(model);
    if (!ref || !prefix(ref) || !decode(ref, { { 0, 64 } }, 40, 4)) {
        fprintf(stderr, "reference decode failed\n");
        return 1;
    }
    const std::vector<float> want = last_step(ref, model);
    llama_free(ref);

    llama_context * ctx = make_ctx(model);
    llama_memory_t  mem = llama_get_memory(ctx);
    if (!ctx || !prefix(ctx)) {
        fprintf(stderr, "decode failed\n");
        return 1;
    }

    if (!llama_memory_shares_cells(mem)) {
        printf("this memory keeps cells per sequence: the server does not park on it (gate off)\n");
        return 0;
    }

    int bad = 0;

    const llama_seq_id s1[] = { 1 };
    int32_t reclaim = -1;
    const int32_t used0 = llama_memory_n_cells_used(mem, s1, 1, &reclaim);
    bad += check("cells used by 64 + 48 tokens", used0, 112);
    bad += check("cells only seq 1 holds", reclaim, 48);

    // park: save target state, then release the cells
    std::vector<uint8_t> state(llama_state_seq_get_size_ext(ctx, 1, 0));
    bad += check("saved bytes == state size", llama_state_seq_get_data_ext(ctx, state.data(), state.size(), 1, 0), state.size());
    llama_memory_seq_rm(mem, 1, -1, -1);
    bad += check("cells used once seq 1 is parked (really freed)", llama_memory_n_cells_used(mem, nullptr, 0, nullptr), used0 - 48);
    bad += check("parked seq 1 holds no position", llama_memory_seq_pos_max(mem, 1), -1);

    // another sequence takes the freed cells meanwhile
    if (!decode(ctx, { { 0, 64 } }, 40, 4)) {
        fprintf(stderr, "decode while parked failed\n");
        return 1;
    }
    bad += check("cells used after seq 0 grew into the room", llama_memory_n_cells_used(mem, nullptr, 0, nullptr), 104);

    // restore
    bad += check("restored bytes == state size", llama_state_seq_set_data_ext(ctx, state.data(), state.size(), 1, 0), state.size());
    bad += check("restored seq 1 ends where it was parked", llama_memory_seq_pos_max(mem, 1), 47);
    bad += check("cells used after the restore", llama_memory_n_cells_used(mem, nullptr, 0, nullptr), 152);

    const std::vector<float> got = last_step(ctx, model);
    double max_diff = got.size() == want.size() ? 0.0 : INFINITY;
    for (size_t i = 0; i < got.size() && i < want.size(); ++i) {
        max_diff = std::max(max_diff, (double) std::fabs(got[i] - want[i]));
    }
    const bool same = got.size() == want.size() && memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0;
    printf("%-60s %s (max |diff| %g)\n", "next-step logits of both sequences vs never parked", same ? "identical" : "DIFFER", max_diff);
    bad += same ? 0 : 1;

    // a sequence sharing a prefix with another frees only its own tail when parked (attention caches; recurrent rows
    // cannot share a partial prefix)
    if (!llama_model_is_recurrent(model) && !llama_model_is_hybrid(model)) {
        llama_memory_seq_rm(mem, 1, -1, -1);
        llama_memory_seq_cp(mem, 0, 1, 0, 32);
        if (!decode(ctx, { { 1, 32 } }, 16, 5)) {
            fprintf(stderr, "decode of the shared-prefix sequence failed\n");
            return 1;
        }
        int32_t shared_reclaim = -1;
        const int32_t used_s = llama_memory_n_cells_used(mem, s1, 1, &shared_reclaim);
        bad += check("cells only the shared-prefix seq 1 holds (its tail)", shared_reclaim, 16);
        llama_memory_seq_rm(mem, 1, -1, -1);
        bad += check("cells used once it is parked: only the tail is freed", llama_memory_n_cells_used(mem, nullptr, 0, nullptr), used_s - 16);
    } else {
        printf("%-60s skipped (recurrent rows hold no partial prefix)\n", "shared-prefix reclaim");
    }

    llama_free(ctx);

    // distinct histories, long continuation, restore into other rows
    const multi_result ref_m = run_multi(model, false);
    const multi_result got_m = run_multi(model, true);
    if (!ref_m.ok || !got_m.ok) {
        fprintf(stderr, "multi-sequence decode failed (ref %d, parked %d)\n", ref_m.ok, got_m.ok);
        return 1;
    }
    bad += check("cells freed by parking seqs 0 and 1 (2 x 64)", got_m.used_before - got_m.used_parked, 128);
    for (int s = 0; s < 2; ++s) {
        char what[96];
        snprintf(what, sizeof(what), "seq %d state re-read after restore == parked bytes (fnv %016llx)", s, (unsigned long long) fnv1a(got_m.saved[s]));
        bad += check(what, got_m.restored[s] == got_m.saved[s] ? 1 : 0, 1);
    }
    bad += check("greedy tokens over 24 + 8 + 40 steps, 4 seqs, equal", got_m.toks == ref_m.toks ? 1 : 0, 1);
    const bool same_m = got_m.logits.size() == ref_m.logits.size() &&
                        memcmp(got_m.logits.data(), ref_m.logits.data(), ref_m.logits.size() * sizeof(float)) == 0;
    // rows before the park must be bit-identical; after the restore the restored cells sit in other physical cells,
    // so attention sums the same terms in another order: report the largest difference, the tokens decide
    const int n_vocab_m = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const size_t n_pre = (size_t) 24 * 3 * n_vocab_m;
    double max_diff_m = 0.0;
    size_t first_diff = SIZE_MAX;
    for (size_t i = 0; i < got_m.logits.size() && i < ref_m.logits.size(); ++i) {
        const double d = std::fabs((double) got_m.logits[i] - (double) ref_m.logits[i]);
        if (d > 0 && first_diff == SIZE_MAX) {
            first_diff = i;
        }
        max_diff_m = std::max(max_diff_m, d);
    }
    printf("%-60s %s (%zu tokens, first differing step row %lld, max |diff| %g)\n", "logits of every step vs never parked",
           same_m ? "identical" : "differ", ref_m.toks.size(),
           first_diff == SIZE_MAX ? -1ll : (long long) (first_diff / n_vocab_m), max_diff_m);
    bad += check("logits before the park bit-identical", first_diff >= n_pre ? 1 : 0, 1);
    bad += check("logits after the restore within 1e-3", max_diff_m <= 1e-3 ? 1 : 0, 1);

    llama_model_free(model);
    llama_backend_free();

    printf("%s\n", bad == 0 ? "ok: parks free their cells, restored state is byte-identical and decodes the same tokens" : "FAIL");
    return bad == 0 ? 0 : 1;
}
