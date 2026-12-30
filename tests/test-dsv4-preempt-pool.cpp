// SPDX-License-Identifier: AGPL-3.0-only
// [TAG_PREEMPT_DSV4_POOL] A DeepSeek V4 / V4.1 cache with --kv-unified and several sequences is one shared pool (raw cells
// plus the compressed row pools). Two sequences that together outgrow it make a decode fail; the server can only recover
// by parking one, which it does only when the memory reports shares_cells(). This test drives that exact sequence on a
// tiny generated model (test-llama-archs -a deepseek4 / deepseek41):
//   - the growth fails while both sequences are resident, and the failure changes nothing;
//   - a park (save + seq_rm) frees exactly the parked sequence's cells and the growth then succeeds;
//   - a restore without room is refused and leaves the other sequence intact;
//   - once there is room the restore is byte-exact and the parked sequence decodes the same greedy tokens as a run that
//     never left.
// With LLAMA_DSV4_PREEMPT_POOL=0 (the kill switch) it only checks that the memory reports no shared pool, as before.
//
// usage: test-dsv4-preempt-pool -m deepseek41-moe.gguf   (run once as is and once with LLAMA_DSV4_PREEMPT_POOL=0)

#include "llama.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static const int N_CTX = 256;
static const int P0    = 128; // seq 0 prompt
static const int P1    = 96;  // seq 1 prompt
static const int GROW  = 48;  // seq 0 growth: P0 + P1 + GROW > N_CTX, P0 + GROW + P1 > N_CTX, P0 + GROW <= N_CTX
static const int GEN   = 24;  // greedy steps of seq 1 after its restore

static int g_n_vocab = 0;

static llama_context * make_ctx(llama_model * model) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = N_CTX;
    cparams.n_batch         = N_CTX;
    cparams.n_ubatch        = 64;
    cparams.n_seq_max       = 2;
    cparams.kv_unified      = true;
    cparams.n_threads       = 4;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    return llama_init_from_model(model, cparams);
}

// n tokens of seq from position p0, a deterministic token stream per (seq, salt); logits for the last one
static int decode(llama_context * ctx, llama_seq_id seq, llama_pos p0, int n, int salt) {
    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; ++i) {
        batch.token[i]     = 3 + (salt * 7 + seq * 13 + (p0 + i) * 5) % 100;
        batch.pos[i]       = p0 + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seq;
        batch.logits[i]    = i == n - 1;
    }
    batch.n_tokens = n;
    const int ret = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return ret;
}

static std::vector<float> last_logits(llama_context * ctx) {
    const float * l = llama_get_logits_ith(ctx, -1);
    return std::vector<float>(l, l + g_n_vocab);
}

static llama_token argmax(const std::vector<float> & l) {
    return (llama_token) (std::max_element(l.begin(), l.end()) - l.begin());
}

// GEN greedy steps of seq from pos, starting with token next; appends tokens and logits
static bool generate(llama_context * ctx, llama_seq_id seq, llama_pos pos, llama_token next,
                     std::vector<llama_token> & toks, std::vector<float> & logits) {
    for (int i = 0; i < GEN; ++i) {
        llama_batch batch = llama_batch_init(1, 0, 1);
        batch.token[0]     = next;
        batch.pos[0]       = pos + i;
        batch.n_seq_id[0]  = 1;
        batch.seq_id[0][0] = seq;
        batch.logits[0]    = true;
        batch.n_tokens     = 1;
        const int ret = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (ret != 0) {
            return false;
        }
        const std::vector<float> l = last_logits(ctx);
        logits.insert(logits.end(), l.begin(), l.end());
        next = argmax(l);
        toks.push_back(next);
    }
    return true;
}

static std::vector<uint8_t> save_seq(llama_context * ctx, llama_seq_id seq) {
    std::vector<uint8_t> v(llama_state_seq_get_size_ext(ctx, seq, 0));
    v.resize(llama_state_seq_get_data_ext(ctx, v.data(), v.size(), seq, 0));
    return v;
}

static int check(const char * what, int64_t got, int64_t want) {
    printf("%-66s %6lld (want %lld)%s\n", what, (long long) got, (long long) want, got == want ? "" : "  <-- FAIL");
    return got == want ? 0 : 1;
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return INFINITY;
    }
    double res = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        res = std::max(res, (double) std::fabs(a[i] - b[i]));
    }
    return res;
}

int main(int argc, char ** argv) {
    const char * path = nullptr;
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0) {
            path = argv[i + 1];
        }
    }
    if (!path) {
        fprintf(stderr, "usage: %s -m deepseek41-moe.gguf\n", argv[0]);
        return 1;
    }

    const char * env = getenv("LLAMA_DSV4_PREEMPT_POOL");
    const bool   on  = env == nullptr || atoi(env) != 0;

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path, mparams);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", path);
        return 1;
    }
    g_n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    int bad = 0;

    if (!on) {
        // kill switch: the memory answers as it did before the row pools could be parked on (no shared pool, cannot tell)
        llama_context * ctx = make_ctx(model);
        llama_memory_t  mem = llama_get_memory(ctx);
        bad += check("LLAMA_DSV4_PREEMPT_POOL=0: shares_cells", llama_memory_shares_cells(mem) ? 1 : 0, 0);
        bad += check("LLAMA_DSV4_PREEMPT_POOL=0: n_cells_used", llama_memory_n_cells_used(mem, nullptr, 0, nullptr), -1);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        printf("%s\n", bad == 0 ? "ok (switch off: unchanged)" : "FAIL");
        return bad == 0 ? 0 : 1;
    }

    // references: each sequence alone in the same kind of context (unified, 2 sequences, so the same pooled layout)
    std::vector<float> ref0;
    std::vector<llama_token> ref1_toks;
    std::vector<float>       ref1_logits;
    {
        llama_context * ref = make_ctx(model);
        if (decode(ref, 0, 0, P0, 1) != 0 || decode(ref, 0, P0, GROW, 4) != 0) {
            fprintf(stderr, "reference decode of seq 0 failed\n");
            return 1;
        }
        ref0 = last_logits(ref);
        llama_free(ref);

        ref = make_ctx(model);
        if (decode(ref, 1, 0, P1, 2) != 0) {
            fprintf(stderr, "reference decode of seq 1 failed\n");
            return 1;
        }
        if (!generate(ref, 1, P1, argmax(last_logits(ref)), ref1_toks, ref1_logits)) {
            fprintf(stderr, "reference generation of seq 1 failed\n");
            return 1;
        }
        llama_free(ref);
    }

    llama_context * ctx = make_ctx(model);
    llama_memory_t  mem = llama_get_memory(ctx);

    bad += check("shares_cells with the unified row pools", llama_memory_shares_cells(mem) ? 1 : 0, 1);
    if (!llama_memory_shares_cells(mem)) {
        fprintf(stderr, "not a unified DSV4 pool (LLAMA_DSV4_UNIFIED_KV=0, or not a DeepSeek V4 model?)\n");
        return 1;
    }

    if (decode(ctx, 0, 0, P0, 1) != 0 || decode(ctx, 1, 0, P1, 2) != 0) {
        fprintf(stderr, "prompt decode failed\n");
        return 1;
    }
    const llama_token next1 = argmax(last_logits(ctx));

    const llama_seq_id s1[] = { 1 };
    int32_t reclaim = -1;
    const int32_t used0 = llama_memory_n_cells_used(mem, s1, 1, &reclaim);
    bad += check("cells used by the two prompts", used0, P0 + P1);
    bad += check("cells only seq 1 holds", reclaim, P1);

    // 1) the pool is full: seq 0 cannot grow while seq 1 is resident (what a 2-slot DeepSeek server hits today)
    const int ret_full = decode(ctx, 0, P0, GROW, 4);
    bad += check("growth of seq 0 with seq 1 resident fails (pool full)", ret_full != 0 ? 1 : 0, 1);
    bad += check("  ... and changes nothing: cells used", llama_memory_n_cells_used(mem, nullptr, 0, nullptr), P0 + P1);
    bad += check("  ... seq 0 pos max", llama_memory_seq_pos_max(mem, 0), P0 - 1);
    bad += check("  ... seq 1 pos max", llama_memory_seq_pos_max(mem, 1), P1 - 1);

    // 2) park seq 1: copy its state out, then release its cells (what the server does)
    const std::vector<uint8_t> parked = save_seq(ctx, 1);
    bad += check("parked bytes == state size", (int64_t) parked.size(), (int64_t) llama_state_seq_get_size_ext(ctx, 1, 0));
    llama_memory_seq_rm(mem, 1, -1, -1);
    bad += check("cells used once seq 1 is parked (really freed)", llama_memory_n_cells_used(mem, nullptr, 0, nullptr), P0);
    bad += check("parked seq 1 holds no position", llama_memory_seq_pos_max(mem, 1), -1);

    // 3) now seq 0 grows into the room
    bad += check("growth of seq 0 with seq 1 parked succeeds", decode(ctx, 0, P0, GROW, 4), 0);
    const std::vector<float> got0 = last_logits(ctx);
    bad += check("cells used after the growth", llama_memory_n_cells_used(mem, nullptr, 0, nullptr), P0 + GROW);
    bad += check("seq 0 next token == never-contended reference", argmax(got0), argmax(ref0));
    printf("%-66s %s (max |diff| %g)\n", "seq 0 logits vs reference", got0 == ref0 ? "identical" : "differ", max_abs_diff(got0, ref0));
    bad += max_abs_diff(got0, ref0) <= 1e-3 ? 0 : 1;

    // 4) no room for seq 1 yet: the restore must be refused and leave seq 0 alone
    const size_t n_refused = llama_state_seq_set_data_ext(ctx, parked.data(), parked.size(), 1, 0);
    bad += check("restore without room is refused", n_refused == 0 ? 1 : 0, 1);
    bad += check("  ... seq 1 still holds no position", llama_memory_seq_pos_max(mem, 1), -1);
    bad += check("  ... seq 0 intact: pos max", llama_memory_seq_pos_max(mem, 0), P0 + GROW - 1);
    bad += check("  ... cells used", llama_memory_n_cells_used(mem, nullptr, 0, nullptr), P0 + GROW);

    // 5) seq 0 completes; seq 1 comes back byte for byte and continues as if it had never left
    llama_memory_seq_rm(mem, 0, -1, -1);
    bad += check("cells used once seq 0 completed", llama_memory_n_cells_used(mem, nullptr, 0, nullptr), 0);
    bad += check("restored bytes == parked bytes", (int64_t) llama_state_seq_set_data_ext(ctx, parked.data(), parked.size(), 1, 0), (int64_t) parked.size());
    bad += check("restored seq 1 ends where it was parked", llama_memory_seq_pos_max(mem, 1), P1 - 1);
    bad += check("cells used after the restore", llama_memory_n_cells_used(mem, nullptr, 0, nullptr), P1);
    bad += check("state re-read after the restore == parked bytes", save_seq(ctx, 1) == parked ? 1 : 0, 1);

    std::vector<llama_token> got1_toks;
    std::vector<float>       got1_logits;
    if (!generate(ctx, 1, P1, next1, got1_toks, got1_logits)) {
        fprintf(stderr, "generation of the restored seq 1 failed\n");
        return 1;
    }
    bad += check("restored seq 1: greedy tokens over 24 steps == never parked", got1_toks == ref1_toks ? 1 : 0, 1);
    const double d1 = max_abs_diff(got1_logits, ref1_logits);
    printf("%-66s %s (max |diff| %g)\n", "restored seq 1 logits vs never parked", got1_logits == ref1_logits ? "identical" : "differ", d1);
    bad += d1 <= 1e-3 ? 0 : 1;

    // 6) seq_id < 0 wipes every sequence
    bad += check("seq 0 beside seq 1 before the wipe", decode(ctx, 0, 0, 64, 1), 0);
    llama_synchronize(ctx);
    llama_memory_seq_wipe(mem, -1);
    bad += check("cells used after the wipe of everything", llama_memory_n_cells_used(mem, nullptr, 0, nullptr), 0);
    bad += check("a new prompt after the wipe", decode(ctx, 0, 0, P0, 1) == 0 && decode(ctx, 0, P0, GROW, 4) == 0 ? 0 : 1, 0);
    bad += max_abs_diff(last_logits(ctx), ref0) <= 1e-3 ? 0 : 1;

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    printf("%s\n", bad == 0 ? "ok: the DSV4 pool parks, refuses a restore without room, and restores byte-exact" : "FAIL");
    return bad == 0 ? 0 : 1;
}
