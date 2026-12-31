// SPDX-License-Identifier: AGPL-3.0-only
// LLAMA_ROWS_AHEAD: the slots of llama_rows_ahead hold the table rows of the ubatches of one graph. In a layer-major group two prompts of
// different sequences can begin at the same position: each needs a slot of its own, else the second one overwrites the rows of the first
// before the graph runs. The two parts (token and per-layer embeddings) of one ubatch share a slot. No model file, no device.
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "../src/llama-batch.h"
#include "../src/llama-lookahead.h"
#include "../src/llama-model.h"
#include "../src/llama-vocab.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

// a device with host memory and events, all that the slots need
static ggml_backend_device fake_dev;

static ggml_backend_buffer_type_t fake_host_buft(ggml_backend_dev_t) { return ggml_backend_cpu_buffer_type(); }
static ggml_backend_event_t fake_event_new(ggml_backend_dev_t dev)   { return new ggml_backend_event { dev, nullptr }; }
static void fake_event_free(ggml_backend_dev_t, ggml_backend_event_t event) { delete event; }
static void fake_event_sync(ggml_backend_dev_t, ggml_backend_event_t) {}

static constexpr int64_t N_VOCAB = 512, N_EMBD = 16, N_TOKENS = 128;

struct prompt {
    std::vector<llama_token>    token;
    std::vector<llama_pos>      pos;
    std::vector<int32_t>        n_seq_id;
    std::vector<llama_seq_id *> seq_id;
    llama_seq_id                seq;
    llama_ubatch                ub = {};

    prompt(llama_seq_id seq, llama_token t, llama_pos p0) : token(N_TOKENS, t), pos(N_TOKENS), n_seq_id(N_TOKENS, 1), seq_id(N_TOKENS, &this->seq), seq(seq) {
        for (int64_t i = 0; i < N_TOKENS; ++i) {
            pos[i] = p0 + (llama_pos) i;
        }
        ub.n_tokens = ub.n_seq_tokens = N_TOKENS;
        ub.n_seqs = ub.n_seqs_unq = 1;
        ub.n_pos      = 1;
        ub.token      = token.data();
        ub.pos        = pos.data();
        ub.n_seq_id   = n_seq_id.data();
        ub.seq_id     = seq_id.data();
        ub.seq_id_unq = &this->seq;
    }
};

static int n_fail = 0;

// new chats of these lengths in one batch, split as a cache that they share splits it (--kv-unified, a drafter with 3 drafts: the last 4 tokens
// of a chat stay together). The parts that hold one chat are the members of a group. Returns how many of them begin where another one does
static int chats_in_one_batch(llama_rows_ahead & ahead, const llama_model & model, const std::vector<int> & lens, uint32_t n_ubatch);

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #x); n_fail++; } } while (0)

static int chats_in_one_batch(llama_rows_ahead & ahead, const llama_model & model, const std::vector<int> & lens, uint32_t n_ubatch) {
    static llama_vocab vocab;
    llama_batch_ext b(/*n_tokens_max*/ 8192, N_EMBD, N_EMBD, /*n_seq_max*/ 4, nullptr, N_VOCAB, /*n_pos_per_embd*/ 1);
    for (size_t s = 0; s < lens.size(); ++s) {
        for (llama_pos i = 0; i < lens[s]; ++i) {
            const int32_t idx = b.add_token((llama_seq_id) s);
            CHECK(idx >= 0 && b.set_token_id(idx, (llama_token) (100*(s + 1) + i % 100)) && b.set_token_pos(idx, &i) && b.set_output(idx, false));
        }
    }
    llama_batch_allocr ba(1);
    CHECK(ba.init(b, vocab, false));
    ba.split_reset();
    std::vector<llama_ubatch> group;
    while (true) {
        llama_ubatch ub = ba.split_equal(n_ubatch, /*sequential*/ false, /*n_keep_tail*/ 4);
        if (ub.n_tokens == 0) {
            break;
        }
        if (ub.n_seqs_unq == 1 && ub.n_tokens >= 256) {
            group.push_back(ub);
        }
    }
    ahead.begin();
    ggml_context_ptr cg(ggml_init({ 16*ggml_tensor_overhead(), nullptr, true }));
    std::vector<ggml_tensor *> inputs;
    for (const llama_ubatch & ub : group) { // all inputs of a group are filled before its first graph runs
        auto * s = ahead.acquire(ub);
        CHECK(s != nullptr);
        inputs.push_back(ahead.input(cg.get(), s, llama_rows_ahead::TOK, model.tok_embd, N_EMBD, ub.n_tokens));
        ahead.finish(s, llama_rows_ahead::TOK, { ub.token, ub.token + ub.n_tokens });
    }
    int n_same = 0;
    for (size_t i = 0; i < group.size(); ++i) {
        for (size_t j = 0; j < i; ++j) {
            n_same += group[j].pos[0] == group[i].pos[0];
        }
        int n_wrong = 0;
        for (uint32_t k = 0; k < group[i].n_tokens; ++k) {
            n_wrong += ((const float *) inputs[i]->data)[k*N_EMBD] != (float) group[i].token[k];
        }
        if (n_wrong > 0) {
            printf("chats of");
            for (const int n : lens) {
                printf(" %d", n);
            }
            printf(" tokens: %d of %u rows of chat %d from position %d are not its own\n", n_wrong, group[i].n_tokens, group[i].seq_id[0][0], group[i].pos[0]);
        }
        CHECK(n_wrong == 0);
    }
    return n_same;
}

int main() {
    setenv("LLAMA_ROWS_AHEAD", "2", 1); // the slots are also compared with GET_ROWS

    fake_dev = {};
    fake_dev.iface.get_host_buffer_type = fake_host_buft;
    fake_dev.iface.event_new            = fake_event_new;
    fake_dev.iface.event_free           = fake_event_free;
    fake_dev.iface.event_synchronize    = fake_event_sync;
    ggml_backend fake_backend = {};
    fake_backend.device = &fake_dev;

    ggml_context_ptr ctx(ggml_init({ 16*ggml_tensor_overhead(), nullptr, true }));
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
    auto & hp = model->hparams;
    hp.ple_ngram_size      = 3;
    hp.ple_heads_per_ngram = 1;
    hp.ple_n_heads         = 2;
    hp.ple_head_dim        = N_EMBD;
    hp.ple_eos_token_id    = 1;
    for (int i = 0; i < 3; ++i) {
        hp.ple_layer_multipliers[i] = 2*i + 1;
    }
    for (int i = 0; i < 2; ++i) {
        hp.ple_head_vocab_sizes[i] = N_VOCAB;
        hp.ple_head_offsets[i]     = 0;
    }
    model->tok_embd           = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, N_EMBD, N_VOCAB);
    model->per_layer_tok_embd = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, N_EMBD, N_VOCAB);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
    for (ggml_tensor * t : { model->tok_embd, model->per_layer_tok_embd }) {
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *) t->data)[i] = (float) (i/N_EMBD); // each value is the number of its row
        }
    }

    auto ahead = llama_rows_ahead::create(*model, &fake_backend, N_TOKENS);
    CHECK(ahead != nullptr);
    if (!ahead) {
        return 1;
    }

    // a group of two prompts that begin at position 0, then the next part of each
    for (const llama_pos p0 : { 0, (int) N_TOKENS }) {
        prompt a(0, 100, p0);
        prompt b(2, 200, p0);
        ahead->begin();
        ggml_context_ptr cg(ggml_init({ 16*ggml_tensor_overhead(), nullptr, true }));
        std::vector<llama_rows_ahead::slot *> slots;
        std::vector<ggml_tensor *> inputs;
        for (const prompt * p : { &a, &b }) {
            auto * s = ahead->acquire(p->ub);
            CHECK(s != nullptr && s == ahead->acquire(p->ub)); // both parts of a ubatch
            slots.push_back(s);
            inputs.push_back(ahead->input(cg.get(), s, llama_rows_ahead::TOK, model->tok_embd, N_EMBD, N_TOKENS));
            CHECK(inputs.back() != nullptr);
        }
        CHECK(slots[0] != slots[1]);
        // all inputs of a group are filled before its first graph runs
        ahead->finish(slots[0], llama_rows_ahead::TOK, a.token);
        ahead->finish(slots[1], llama_rows_ahead::TOK, b.token);
        const float got[2] = { ((const float *) inputs[0]->data)[0], ((const float *) inputs[1]->data)[0] };
        printf("position %d: chat 0 reads the rows of token %.0f (100), chat 2 those of token %.0f (200)\n", p0, got[0], got[1]);
        CHECK(got[0] == 100.0f && got[1] == 200.0f);
    }

    // with a shared cache two chats are mostly read in one ubatch, but not always
    ahead = llama_rows_ahead::create(*model, &fake_backend, 2048);
    CHECK(ahead != nullptr);
    int n_same = 0;
    for (const std::vector<int> & lens : { std::vector<int>{ 1025, 1500 }, { 400, 402, 404, 6000 }, { 1500, 1025 }, { 300, 5200 }, { 1026, 3000 } }) {
        n_same += ahead ? chats_in_one_batch(*ahead, *model, lens, 2048) : 0;
    }
    printf("%d ubatches of a shared cache begin where another chat's does\n", n_same);
    CHECK(n_same > 0); // else the lengths do not test anything any more

    printf("test-rows-ahead: %s\n", n_fail ? "FAILED" : "OK");
    ahead.reset();
    return n_fail ? 1 : 0;
}
