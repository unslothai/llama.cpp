// SPDX-License-Identifier: AGPL-3.0-only
//
// Decodes a fixed schedule on a qwen4exp (QSA) model and prints one hash over every logit.
// Run it with LLAMA_QSA_POOL_INPLACE unset, =0 and =1: the hashes must match (tests/test-qsa-pool-inplace.sh).
// The schedule is what can make a pooled key wrong when it replaces a raw key: rejected drafts and restored checkpoints that
// cut a block at each of its members, two sequences in one unified cache, a copied sequence, a saved and restored
// sequence, and a cache filled to its last cell.
//
// usage: test-qsa-pool-inplace <model.gguf> [flash_attn 0|1] [type_k f16|q8_0] [kv_unified 0|1]

#include "llama.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint64_t g_hash = 1469598103934665603ull;
static int      g_decode = 0;
static uint32_t g_rng = 12345;

static llama_token next_rand(int32_t n_vocab) {
    g_rng = g_rng*1664525u + 1013904223u;
    return (llama_token) ((g_rng >> 8) % (uint32_t) n_vocab);
}

struct tok { llama_seq_id seq; llama_pos pos; llama_token id; };

static int decode(llama_context * ctx, llama_batch & batch, const std::vector<tok> & toks) {
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    batch.n_tokens = 0;
    for (const auto & t : toks) {
        const int j = batch.n_tokens++;
        batch.token[j]     = t.id;
        batch.pos[j]       = t.pos;
        batch.n_seq_id[j]  = 1;
        batch.seq_id[j][0] = t.seq;
        batch.logits[j]    = 1;
    }
    const int ret = llama_decode(ctx, batch);
    if (ret != 0) {
        return ret;
    }
    g_decode++;
    for (int j = 0; j < batch.n_tokens; ++j) {
        const uint8_t * p = (const uint8_t *) llama_get_logits_ith(ctx, j);
        for (size_t i = 0; i < sizeof(float)*n_vocab; ++i) {
            g_hash = (g_hash ^ p[i])*1099511628211ull;
        }
    }
    return 0;
}

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "FAILED at line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [flash_attn 0|1] [type_k f16|q8_0] [kv_unified 0|1]\n", argv[0]);
        return 2;
    }
    llama_backend_init();

    // a top-k of 8 keys (2 blocks), so the selection really depends on the pooled keys
    std::vector<llama_model_kv_override> kvo(3);
    snprintf(kvo[0].key, sizeof(kvo[0].key), "qwen4exp.attention.indexer.top_k");
    kvo[0].tag     = LLAMA_KV_OVERRIDE_TYPE_INT;
    kvo[0].val_i64 = 8;
    // tiny models written by test-llama-archs carry pooling type -1, which the loader refuses
    snprintf(kvo[1].key, sizeof(kvo[1].key), "qwen4exp.pooling_type");
    kvo[1].tag     = LLAMA_KV_OVERRIDE_TYPE_INT;
    kvo[1].val_i64 = 0;
    kvo[2].key[0]  = 0;

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = getenv("NGL") ? atoi(getenv("NGL")) : 0;
    mp.kv_overrides = kvo.data();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    REQUIRE(model);

    llama_context_params cp = llama_context_default_params();
    const bool unified = argc <= 4 || atoi(argv[4]) != 0;
    cp.n_ctx           = unified ? 512 : 3*512;
    cp.n_batch         = 128;
    cp.n_ubatch        = 32;
    cp.n_seq_max       = 3;
    cp.n_rs_seq        = 3;
    cp.kv_unified      = unified;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.flash_attn_type = argc > 2 && atoi(argv[2]) == 0 ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (argc > 3 && strcmp(argv[3], "q8_0") == 0) {
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    REQUIRE(ctx);
    llama_memory_t mem = llama_get_memory(ctx);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_batch batch = llama_batch_init(128, 0, 1);

    llama_pos pos[3] = { 0, 0, 0 };
    auto feed = [&](llama_seq_id s, int n) {
        std::vector<tok> t;
        for (int i = 0; i < n; ++i) {
            t.push_back({ s, pos[s] + i, next_rand(n_vocab) });
        }
        const int ret = decode(ctx, batch, t);
        if (ret == 0) {
            pos[s] += n;
        }
        return ret;
    };

    // 1. prompts of several ubatches, then steps of 1-4 tokens with 0-3 of them taken back, the two sequences in turn and together
    REQUIRE(feed(0, 90) == 0);
    REQUIRE(feed(1, 37) == 0);
    int n_back = 0;
    for (int s = 0; s < 48; ++s) {
        const llama_seq_id q = s % 3 == 2;
        const int n = 1 + s % 4;
        REQUIRE(feed(q, n) == 0);
        const int back = (s/4) % 4;
        if (back > 0 && back < n) {
            REQUIRE(llama_memory_seq_rm(mem, q, pos[q] - back, -1));
            pos[q] -= back;
            n_back++;
        }
        if (s % 5 == 4) {
            std::vector<tok> t = { { 0, pos[0], next_rand(n_vocab) }, { 0, pos[0] + 1, next_rand(n_vocab) }, { 1, pos[1], next_rand(n_vocab) }, { 1, pos[1] + 1, next_rand(n_vocab) } };
            REQUIRE(decode(ctx, batch, t) == 0);
            pos[0] += 2;
            pos[1] += 2;
        }
    }

    // 2. a checkpoint (recurrent states only) at each phase of a block, more tokens, back to the checkpoint, other tokens
    for (int phase = 0; phase < 8; ++phase) {
        while (pos[0] % 4 != phase % 4) {
            REQUIRE(feed(0, 1) == 0);
        }
        std::vector<uint8_t> ck(llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
        REQUIRE(llama_state_seq_get_data_ext(ctx, ck.data(), ck.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == ck.size());
        const llama_pos p = pos[0];
        REQUIRE(feed(0, 13) == 0);
        REQUIRE(llama_state_seq_set_data_ext(ctx, ck.data(), ck.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == ck.size());
        REQUIRE(llama_memory_seq_rm(mem, 0, p, -1));
        pos[0] = p;
        REQUIRE(feed(0, 1 + phase) == 0);
    }

    // 3. a copied sequence that goes its own way from the middle of a block
    llama_memory_seq_cp(mem, 0, 2, -1, -1);
    pos[2] = pos[0];
    for (int i = 0; i < 6; ++i) {
        REQUIRE(feed(2, 3) == 0);
        REQUIRE(feed(0, 1) == 0);
    }
    REQUIRE(llama_memory_seq_rm(mem, 2, -1, -1));

    // 4. a sequence saved with its cells and read back into another one, then a cut in the middle of a block
    {
        std::vector<uint8_t> st(llama_state_seq_get_size(ctx, 1));
        REQUIRE(llama_state_seq_get_data(ctx, st.data(), st.size(), 1) == st.size());
        REQUIRE(llama_state_seq_set_data(ctx, st.data(), st.size(), 2) == st.size());
        pos[2] = pos[1];
        printf("state bytes %zu\n", st.size());
    }
    for (int i = 0; i < 5; ++i) {
        REQUIRE(feed(2, 3) == 0);
        REQUIRE(llama_memory_seq_rm(mem, 2, pos[2] - 2, -1));
        pos[2] -= 2;
    }
    REQUIRE(llama_memory_seq_rm(mem, 2, -1, -1));

    // 5. fill the cache to its last cell one token at a time: no free cell is left for a padded pool
    int n_fill = 0;
    int ret = 0;
    while ((ret = feed(1, 1)) == 0) {
        n_fill++;
        REQUIRE(n_fill <= 512);
    }
    REQUIRE(ret == 1 && (unified ? pos[0] : 0) + pos[1] == 512);
    // one sequence goes, the other goes on over the freed cells
    REQUIRE(llama_memory_seq_rm(mem, 0, -1, -1));
    pos[0] = 0;
    for (int i = 0; unified && i < 12; ++i) {
        REQUIRE(feed(1, 1 + i % 3) == 0);
    }

    // 6. a new conversation on the same context
    llama_memory_clear(mem, true);
    pos[1] = 0;
    REQUIRE(feed(0, 61) == 0);
    for (int i = 0; i < 9; ++i) {
        REQUIRE(feed(0, 1) == 0);
    }

    printf("qsa-pool-inplace-test: n_decode=%d n_back=%d n_fill=%d hash=%016" PRIx64 "\n", g_decode, n_back, n_fill, g_hash);

    // 7. a cell in the middle of a sequence: the blocks after it would need their raw keys again, so the in-place mode refuses,
    //    and a refused call changes nothing. The two raw keys of the stock layout allow it.
    printf("mid-sequence removal: %s\n", llama_memory_seq_rm(mem, 0, 10, 11) ? "done" : "refused");
    REQUIRE(feed(0, 5) == 0);

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
