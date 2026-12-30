// SPDX-License-Identifier: AGPL-3.0-only
//
// llama_state_seq_get_size_ext() returns 0 when it fails. The server compared that 0 with the 0 bytes it then copied and took both
// for a success: a slot got the tokens of one chat with the K/V of another one. The function is replaced by the one below in this
// program only (it comes before the one of the shared library), so that the server has no switch for it.
// usage: test-server-state-size-zero <directory with llama-dense.gguf and mamba-dense.gguf of test-llama-archs -o>

#include "testing.h"

#include "../tools/server/server-context.h"
#include "../tools/server/server-slot-sched.h"
#include "arg.h"
#include "gguf.h"
#include "llama-cpp.h"

#include <dlfcn.h>

#include <atomic>
#include <cstdlib>
#include <thread>

static std::atomic<int> fail_flags { -1 }; // the queries with these flags fail, -1: none
static std::atomic<int> n_failed   { 0 };

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    using fn_t = size_t (*)(llama_context *, llama_seq_id, llama_state_seq_flags);
    static const fn_t real = (fn_t) dlsym(RTLD_NEXT, "llama_state_seq_get_size_ext");
    if ((int) flags == fail_flags) {
        n_failed++;
        return 0;
    }
    return real(ctx, seq_id, flags);
}

// the generated models have no vocabulary, the server needs one
static void add_vocab(const std::string & path_in, const std::string & path_out, const std::string & arch) {
    ggml_context * ctx = nullptr;
    gguf_context * in  = gguf_init_from_file(path_in.c_str(), { /*.no_alloc =*/ false, /*.ctx =*/ &ctx });
    if (in == nullptr) {
        fprintf(stderr, "failed to read %s\n", path_in.c_str());
        exit(1);
    }
    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, in);
    for (int64_t i = 0; i < gguf_get_n_tensors(in); ++i) {
        gguf_add_tensor(out, ggml_get_tensor(ctx, gguf_get_tensor_name(in, i)));
    }
    const int64_t n_vocab = ggml_get_tensor(ctx, "token_embd.weight")->ne[1];

    std::vector<std::string>  text = { "<unk>", "<s>", "</s>", "<0x0A>" };
    std::vector<int32_t>      type = { 2, 3, 3, 6 };
    std::vector<float>        score(n_vocab, 0.0f);
    std::vector<const char *> ptrs;
    for (int64_t i = text.size(); i < n_vocab; ++i) {
        text.push_back("w" + std::to_string(i));
        type.push_back(1);
    }
    for (const auto & s : text) {
        ptrs.push_back(s.c_str());
    }

    gguf_set_val_str (out, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str (out, "tokenizer.ggml.tokens", ptrs.data(), n_vocab);
    gguf_set_arr_data(out, "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, score.data(), n_vocab);
    gguf_set_arr_data(out, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   type.data(),  n_vocab);
    gguf_set_val_bool(out, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_u32 (out, (arch + ".context_length").c_str(), 1024);
    GGML_ASSERT(gguf_write_to_file(out, path_out.c_str(), false));

    gguf_free(out);
    gguf_free(in);
    ggml_free(ctx);
}

static llama_tokens make_tokens(uint32_t seed, size_t n) {
    llama_tokens res;
    for (size_t i = 0; i < n; ++i) {
        seed = seed*1664525u + 1013904223u;
        res.push_back(4 + (seed >> 16) % 124);
    }
    return res;
}

struct reply {
    int  status   = 0;
    int  n_cached = 0;
    int  n_draft  = 0;
    json tokens;
};

// one server with one slot, without the HTTP layer
struct test_server {
    common_params                  params;
    server_context                 ctx;
    std::unique_ptr<server_routes> routes;
    std::thread                    loop;

    test_server(const std::string & model, const std::vector<std::string> & extra = {}) {
        std::vector<std::string> args = { "test", "-m", model, "-c", "1024", "-np", "1", "-ngl", "0", "-t", "2", "--no-warmup", "--fit", "off", "--cache-ram", "64" };
        args.insert(args.end(), extra.begin(), extra.end());
        std::vector<char *> argv;
        for (auto & a : args) {
            argv.push_back(a.data());
        }
        GGML_ASSERT(common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER));
        GGML_ASSERT(ctx.load_model(params));
        routes = std::make_unique<server_routes>(params, ctx);
        routes->update_meta(ctx);
        loop = std::thread([this] { ctx.start_loop(); });
    }

    ~test_server() {
        ctx.terminate();
        loop.join();
    }

    reply ask(const llama_tokens & prompt, int n_predict) {
        const std::function<bool()> should_stop = [] { return false; };
        const json body = {
            { "prompt", prompt }, { "n_predict", n_predict }, { "temperature", 0 }, { "ignore_eos", true }, { "return_tokens", true }, { "cache_prompt", true },
        };
        const server_http_req req { {}, {}, "/completion", "", body.dump(), {}, should_stop };
        const auto res = routes->post_completions(req);

        reply r;
        r.status = res->status;
        if (r.status == 200) {
            const json data = json::parse(res->data);
            r.tokens = data.at("tokens");
            const json & timings = data.at("timings");
            r.n_cached = timings.value("cache_n", 0);
            r.n_draft  = timings.value("draft_n", 0);
        } else {
            fprintf(stderr, "status %d: %s\n", r.status, res->data.c_str());
        }
        return r;
    }
};

static void test_save(testing & t, const std::string & model) {
    const llama_tokens chat_a = make_tokens(1, 80);
    const llama_tokens chat_b = make_tokens(2, 120);
    llama_tokens       next_a = chat_a;
    for (llama_token tok : make_tokens(3, 10)) {
        next_a.push_back(tok);
    }

    const reply want = test_server(model).ask(next_a, 24);

    for (bool fail : { false, true }) {
        const std::string name = fail ? "size fails: " : "no failure: ";
        test_server server(model);
        server.ask(chat_a, 1);

        n_failed   = 0;
        fail_flags = fail ? LLAMA_STATE_SEQ_FLAGS_NONE : -1;
        server.ask(chat_b, 1); // saves chat A
        fail_flags = -1;

        const reply got = server.ask(next_a, 24);
        t.assert_true (name + "failed queries", fail == (n_failed > 0)); // the server may ask more than once: first for the room in the cache
        t.assert_equal(name + "status", 200, got.status);
        t.assert_true (name + "chat A gets the reply of a fresh server", got.tokens == want.tokens);
        t.assert_true (name + "chat A is cached only with its own state", fail ? got.n_cached < 80 : got.n_cached >= 80);
    }
}

static void decode(llama_context * ctx, const llama_tokens & tokens) {
    common_batch batch = common_batch_get_one(ctx, tokens);
    GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
}

// the restore on its own: an entry without a state, and one with the state of an empty sequence
static void test_restore(testing & t, const std::string & path) {
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), llama_model_default_params()));
    GGML_ASSERT(model);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 256;
    cparams.n_seq_max = 2;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
    GGML_ASSERT(ctx);
    llama_memory_t mem = llama_get_memory(ctx.get());

    const llama_tokens chat_a = make_tokens(1, 40);
    const llama_tokens chat_b = make_tokens(2, 60);

    for (const std::string name : { "no state", "state without cells", "good state" }) {
        const std::string msg = name + ": ";
        llama_memory_clear(mem, true);
        decode(ctx.get(), chat_a);

        server_prompt_cache       cache(64, 0);
        server_prompt_cache_state entry;
        entry.prompt.tokens = server_tokens(chat_a, false);
        if (name != "no state") {
            const llama_seq_id seq_id = name == "good state" ? 0 : 1;
            entry.data.main.resize(llama_state_seq_get_size_ext(ctx.get(), seq_id, 0));
            GGML_ASSERT(llama_state_seq_get_data_ext(ctx.get(), entry.data.main.data(), entry.data.main.size(), seq_id, 0) == entry.data.main.size());
        }
        cache.states.push_back(std::move(entry));

        llama_memory_clear(mem, true);
        decode(ctx.get(), chat_b);
        server_prompt slot;
        slot.tokens = server_tokens(chat_b, false);

        const bool ok = cache.load(slot, server_tokens(chat_a, false), {}, ctx.get(), nullptr, 0, 256);
        if (name == "good state") {
            t.assert_true (msg + "restored", ok);
            t.assert_equal(msg + "tokens of chat A", chat_a.size(), slot.tokens.size());
            t.assert_equal(msg + "cells of chat A", (int) chat_a.size() - 1, (int) llama_memory_seq_pos_max(mem, 0));
        } else {
            t.assert_true (msg + "the restore fails", !ok); // the caller clears the tokens and the cells
            t.assert_true (msg + "the slot does not get the tokens of chat A", slot.tokens.size() != chat_a.size());
            t.assert_true (msg + "the entry is gone", cache.states.empty());
        }
    }
}

// a recurrent model goes back to a context checkpoint when a prompt changes near its end
static void test_checkpoint(testing & t, const std::string & model) {
    const llama_tokens first = make_tokens(4, 700);
    llama_tokens       next(first.begin(), first.begin() + 640);
    for (llama_token tok : make_tokens(5, 30)) {
        next.push_back(tok);
    }

    const reply want = test_server(model).ask(next, 12);

    for (bool fail : { false, true }) {
        const std::string name = fail ? "size fails: " : "no failure: ";
        test_server server(model, { "--ctx-checkpoints", "8", "--checkpoint-min-step", "0" });

        n_failed   = 0;
        fail_flags = fail ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : -1;
        server.ask(first, 8);
        fail_flags = -1;

        const reply got = server.ask(next, 12);
        t.assert_true (name + "failed queries", fail == (n_failed > 0));
        t.assert_equal(name + "status", 200, got.status);
        t.assert_true (name + "the reply of a fresh server", got.tokens == want.tokens);
        t.assert_true (name + "a checkpoint is used only if there is one", fail == (got.n_cached == 0));
    }
}

// a rejected draft of a recurrent model goes back to the speculative checkpoint
static void test_spec_checkpoint(testing & t, const std::string & model) {
    const llama_tokens part = make_tokens(6, 40);
    llama_tokens       prompt;
    for (int i = 0; i < 5; ++i) {
        prompt.insert(prompt.end(), part.begin(), part.end());
    }

    const reply want = test_server(model).ask(prompt, 60);

    for (bool fail : { false, true }) {
        const std::string name = fail ? "size fails: " : "no failure: ";
        test_server server(model, { "--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "1", "--spec-ngram-simple-size-m", "6" });

        n_failed   = 0;
        fail_flags = fail ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : -1;
        const reply got = server.ask(prompt, 60);
        fail_flags = -1;

        t.assert_true (name + "failed queries", fail == (n_failed > 0));
        t.assert_equal(name + "status", 200, got.status);
        t.assert_true (name + "drafts were made", got.n_draft > 0);
        t.assert_true (name + "the reply without drafts", got.tokens == want.tokens);
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model directory> [test]\n", argv[0]);
        return 1;
    }
    common_init();
    ggml_backend_load_all();
    llama_backend_init();

    const std::string dir   = argv[1];
    const std::string llama = dir + "/server-state-size-zero-llama.gguf";
    const std::string mamba = dir + "/server-state-size-zero-mamba.gguf";
    add_vocab(dir + "/llama-dense.gguf", llama, "llama");
    add_vocab(dir + "/mamba-dense.gguf", mamba, "mamba");

    testing t;
    if (argc > 2) {
        t.set_filter(argv[2]);
    }
    t.test("save",            [&](testing & t) { test_save(t, llama); });
    t.test("restore",         [&](testing & t) { test_restore(t, llama); });
    t.test("checkpoint",      [&](testing & t) { test_checkpoint(t, mamba); });
    t.test("spec_checkpoint", [&](testing & t) { test_spec_checkpoint(t, mamba); });
    return t.summary();
}
