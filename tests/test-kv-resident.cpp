// SPDX-License-Identifier: AGPL-3.0-only
// Equivalence test for the resident KV window (--kv-resident N).
//
// usage: test-kv-resident MODEL.gguf [f16|q8_0|q4_0]
//
// The window only changes where KV pages live, never what the kernels compute, so every
// check here is bitwise: logits, greedy tokens and the serialized sequence state of a
// context with the window must equal those of the same model with the window off.
//
//   equivalence: prompt + greedy decode across many page migrations, a 4 token draft
//                batch whose last 3 entries are rejected (seq_rm), more decode after the
//                rollback, then the sequence state
//   multi:       2 sequences (unified KV; split KV must turn the window off), seq_cp, interleaved decode, seq_rm on
//                one sequence, clear + state restore
//   placement:   the window buffer exists, has fewer device pages than pages, migrated
//                pages during the run, the context's device memory is smaller than with
//                the window off, and LLAMA_KV_RESIDENT=0 gives the off layout exactly
//
// Needs a CUDA device with host NUMA VMM. Models without sparse-attention layers need
// LLAMA_KV_RESIDENT_ALL_LAYERS=1 (set here unless already set) so the window covers their dense
// layers; pass LLAMA_KV_RESIDENT_ALL_LAYERS=0 to test a sparse model with its own layer choice.
// KVRES_TEST_CTX, KVRES_TEST_UB, KVRES_TEST_THREADS and KVRES_TEST_CPU_MOE size the run for a real model.

#include "llama.h"
#include "../src/llama-ext.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations" // the plain batch API keeps this test short
#endif

#ifdef _WIN32
// MSVC and clang-cl have no setenv / unsetenv
static int setenv(const char * name, const char * value, int overwrite) {
    if (!overwrite && getenv(name) != nullptr) {
        return 0;
    }
    return _putenv_s(name, value);
}
static int unsetenv(const char * name) {
    return _putenv_s(name, "");
}
#endif

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

typedef void (*kvres_stats_fn)(ggml_backend_buffer_t, uint64_t *);

static llama_model * g_model = nullptr;
static int g_n_vocab = 0;

struct layout {
    size_t gpu = 0, host = 0;
    bool   has_window = false;
    uint64_t stats[5] = {0, 0, 0, 0, 0}; // n_dev, n_pages, moved in, moved out, moves
};

static layout get_layout(llama_context * ctx) {
    layout l;
    for (const auto & [buft, mb] : llama_get_memory_breakdown(ctx)) {
        (ggml_backend_buft_is_host(buft) ? l.host : l.gpu) += mb.context;
    }
    for (ggml_backend_buffer_t buf : llama_memory_get_buffers(llama_get_memory(ctx))) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
        if (!strstr(ggml_backend_buft_name(buft), "_KVRes")) {
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto fn = reg ? (kvres_stats_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_kv_resident_stats") : nullptr;
        CHECK(fn);
        fn(buf, l.stats);
        l.has_window = true;
    }
    return l;
}

static std::vector<uint8_t> seq_state(llama_context * ctx, int seq) {
    std::vector<uint8_t> v(llama_state_seq_get_size(ctx, seq));
    CHECK(!v.empty());
    CHECK(llama_state_seq_get_data(ctx, v.data(), v.size(), seq) == v.size());
    return v;
}

static llama_context * make_ctx(llama_context_params cp, uint32_t window) {
    cp.kv_resident = window;
    llama_context * ctx = llama_init_from_model(g_model, cp);
    CHECK(ctx);
    return ctx;
}

// one sequence: prompt, greedy decode, rejected draft, decode after rollback
struct trace {
    std::vector<float>       logits;
    std::vector<llama_token> tokens;
    std::vector<uint8_t>     state;
    layout                   lay;
};

static trace run_single(llama_context_params cp, uint32_t window, int depth, int n_gen) {
    llama_context * ctx = make_ctx(cp, window);
    llama_memory_t mem = llama_get_memory(ctx);
    trace t;
    int pos = 0;
    auto decode = [&](std::vector<llama_token> x) {
        CHECK(llama_decode(ctx, llama_batch_get_one(x.data(), (int) x.size())) == 0);
        pos += (int) x.size();
        CHECK(llama_memory_seq_pos_max(mem, 0) == pos - 1);
        const float * p = llama_get_logits_ith(ctx, -1);
        CHECK(p);
        for (int i = 0; i < g_n_vocab; ++i) CHECK(std::isfinite(p[i]));
        t.logits.insert(t.logits.end(), p, p + g_n_vocab);
        t.tokens.push_back((llama_token) (std::max_element(p, p + g_n_vocab) - p));
    };
    while (pos < depth) {
        std::vector<llama_token> x(std::min<int>((int) cp.n_batch, depth - pos));
        for (size_t i = 0; i < x.size(); ++i) x[i] = 3 + (llama_token) (((pos + i) * 73) % (g_n_vocab - 3));
        decode(x);
    }
    for (int i = 0; i < n_gen; ++i) decode({t.tokens.back()});
    // verify a draft of 4 and reject the last 3, as speculative decoding does
    decode({t.tokens.back(), 17, 42, 13});
    const int cut = pos - 3;
    CHECK(llama_memory_seq_rm(mem, 0, cut, -1));
    pos = cut;
    CHECK(llama_memory_seq_pos_max(mem, 0) == pos - 1);
    for (int i = 0; i < n_gen/2; ++i) decode({t.tokens.back()});
    t.state = seq_state(ctx, 0);
    t.lay = get_layout(ctx);
    llama_free(ctx);
    return t;
}

static void same_trace(const trace & a, const trace & b, const char * what) {
    CHECK(a.logits.size() == b.logits.size());
    for (size_t i = 0; i < a.logits.size(); ++i) {
        if (memcmp(&a.logits[i], &b.logits[i], sizeof(float)) != 0) {
            fprintf(stderr, "%s: first mismatch at output %zu logit %zu: %a vs %a\n", what,
                    i / g_n_vocab, i % g_n_vocab, a.logits[i], b.logits[i]);
            exit(1);
        }
    }
    CHECK(a.tokens == b.tokens);
    CHECK(a.state == b.state);
    printf("PASS %s: %zu outputs bitwise identical, same greedy tokens, same %zu byte sequence state\n",
           what, a.tokens.size(), a.state.size());
}

static void run_multi(llama_context_params cp, uint32_t window, bool unified, int depth) {
    cp.n_seq_max  = 2;
    cp.kv_unified = unified;
    llama_context * a = make_ctx(cp, 0);
    llama_context * b = make_ctx(cp, window);

    auto same = [&]() {
        const float * x = llama_get_logits_ith(a, -1);
        const float * y = llama_get_logits_ith(b, -1);
        CHECK(x && y && memcmp(x, y, g_n_vocab*sizeof(float)) == 0);
    };
    std::vector<llama_token> prefix(depth);
    for (int i = 0; i < depth; ++i) prefix[i] = 3 + (i*17) % (g_n_vocab - 3);
    for (int n = 0; n < depth; n += (int) cp.n_batch) {
        for (auto * c : {a, b}) {
            CHECK(llama_decode(c, llama_batch_get_one(prefix.data() + n, std::min<int>((int) cp.n_batch, depth - n))) == 0);
        }
        same();
    }
    {
        // a cache reports its buffers once it holds cells; separate streams per sequence are gated off (the attention
        // row lists index one stream)
        const layout lb = get_layout(b);
        CHECK(unified ? (lb.has_window && lb.stats[0] < lb.stats[1]) : !lb.has_window);
    }
    for (auto * c : {a, b}) llama_memory_seq_cp(llama_get_memory(c), 0, 1, 0, -1);

    llama_batch batch = llama_batch_init(1, 0, 1);
    auto append = [&](int seq, int pos) {
        batch.n_tokens     = 1;
        batch.token[0]     = 3 + (13*pos + seq) % (g_n_vocab - 3);
        batch.pos[0]       = pos;
        batch.n_seq_id[0]  = 1;
        batch.seq_id[0][0] = seq;
        batch.logits[0]    = 1;
        for (auto * c : {a, b}) CHECK(llama_decode(c, batch) == 0);
        same();
    };
    const int n_div = std::min(depth - 8, 600);
    for (int i = 0; i < n_div; ++i) {
        append(1, depth + i);
        append(0, depth + i);
    }
    const std::vector<uint8_t> ckpt = seq_state(a, 1);
    CHECK(ckpt == seq_state(b, 1));
    // roll seq 1 back by 3 tokens (a rejected draft), keep decoding both
    const bool rm_a = llama_memory_seq_rm(llama_get_memory(a), 1, depth + n_div - 3, -1);
    const bool rm_b = llama_memory_seq_rm(llama_get_memory(b), 1, depth + n_div - 3, -1);
    CHECK(rm_a == rm_b);
    if (!rm_a) {
        printf("note: the recurrent state of this model refuses the seq_rm on the copied sequence (both contexts)\n");
    }
    append(1, rm_a ? depth + n_div - 3 : depth + n_div);
    append(0, depth + n_div);
    CHECK(seq_state(a, 0) == seq_state(b, 0));
    CHECK(seq_state(a, 1) == seq_state(b, 1));
    // drop everything and restore seq 1 from the checkpoint (prompt cache / context checkpoint path)
    for (auto * c : {a, b}) {
        llama_memory_clear(llama_get_memory(c), true);
        CHECK(llama_state_seq_set_data(c, ckpt.data(), ckpt.size(), 1) == ckpt.size());
    }
    append(1, depth + n_div);
    CHECK(seq_state(a, 1) == seq_state(b, 1));
    const layout lb2 = get_layout(b);
    printf("PASS multi unified=%d: 2 sequences, copy, divergence, seq_rm, clear, restore; logits and state identical; "
           "window %llu of %llu pages in VRAM, %llu pages moved in over %llu moves\n", unified,
           (unsigned long long) lb2.stats[0], (unsigned long long) lb2.stats[1],
           (unsigned long long) lb2.stats[2], (unsigned long long) lb2.stats[4]);
    CHECK(!unified || lb2.stats[2] > 0);
    llama_batch_free(batch);
    llama_free(a);
    llama_free(b);
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL.gguf [f16|q8_0|q4_0]\n", argv[0]);
        return 2;
    }
    const std::string kv = argc > 2 ? argv[2] : "f16";
    const ggml_type type = kv == "q8_0" ? GGML_TYPE_Q8_0 : kv == "q4_0" ? GGML_TYPE_Q4_0 : GGML_TYPE_F16;
    if (!getenv("LLAMA_KV_RESIDENT_ALL_LAYERS")) {
        setenv("LLAMA_KV_RESIDENT_ALL_LAYERS", "1", 1);
    }
    unsetenv("LLAMA_KV_RESIDENT");
    CHECK(llama_context_default_params().kv_resident == 0);

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN || strstr(text, "resident") || strstr(text, "KVRes")) {
            fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    // KVRES_TEST_CPU_MOE=1 keeps the routed experts in host memory so a large MoE fits any card
    static const llama_model_tensor_buft_override cpu_moe[] = {
        { "\\.ffn_(up|down|gate|gate_up)_exps", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    if (getenv("KVRES_TEST_CPU_MOE") && atoi(getenv("KVRES_TEST_CPU_MOE")) > 0) {
        mp.tensor_buft_overrides = cpu_moe;
    }
    g_model = llama_model_load_from_file(argv[1], mp);
    CHECK(g_model);
    g_n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(g_model));

    auto cp = llama_context_default_params();
    cp.n_ctx           = (uint32_t) (getenv("KVRES_TEST_CTX") ? atoi(getenv("KVRES_TEST_CTX")) : 16384);
    cp.n_batch         = cp.n_ubatch = (uint32_t) (getenv("KVRES_TEST_UB") ? atoi(getenv("KVRES_TEST_UB")) : 256);
    cp.n_rs_seq        = 4; // recurrent snapshots so hybrid models can roll back a rejected draft
    cp.n_seq_max       = 1;
    cp.n_threads       = cp.n_threads_batch = getenv("KVRES_TEST_THREADS") ? atoi(getenv("KVRES_TEST_THREADS")) : 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k          = type;
    cp.type_v          = type;
    const uint32_t window = 256;
    const int depth = (int) cp.n_ctx * 3 / 4;
    printf("model %s, K/V %s, n_ctx %u, window %u cells, prompt %d\n", argv[1], kv.c_str(), cp.n_ctx, window, depth);

    // equivalence + placement
    const trace off = run_single(cp, 0, depth, 384);
    CHECK(!off.lay.has_window);
    const trace on = run_single(cp, window, depth, 384);
    same_trace(off, on, "equivalence (prompt, greedy decode, rejected draft, rollback)");
    CHECK(on.lay.has_window);
    CHECK(on.lay.stats[0] < on.lay.stats[1]);
    CHECK(on.lay.stats[2] > 0 && on.lay.stats[2] == on.lay.stats[3]);
    CHECK(on.lay.gpu < off.lay.gpu && on.lay.host > off.lay.host);
    CHECK(on.lay.gpu + on.lay.host >= off.lay.gpu + off.lay.host); // each windowed tensor is padded to whole pages
    printf("placement: window off GPU/host %zu/%zu bytes, on %zu/%zu bytes; %llu of %llu pages in VRAM, "
           "%llu pages moved in and %llu out in %llu moves\n", off.lay.gpu, off.lay.host, on.lay.gpu, on.lay.host,
           (unsigned long long) on.lay.stats[0], (unsigned long long) on.lay.stats[1], (unsigned long long) on.lay.stats[2],
           (unsigned long long) on.lay.stats[3], (unsigned long long) on.lay.stats[4]);

    // kill switch: LLAMA_KV_RESIDENT=0 overrides the parameter and restores the off layout
    setenv("LLAMA_KV_RESIDENT", "0", 1);
    const trace ks = run_single(cp, window, depth, 64);
    unsetenv("LLAMA_KV_RESIDENT");
    CHECK(!ks.lay.has_window && ks.lay.gpu == off.lay.gpu && ks.lay.host == off.lay.host);
    printf("PASS kill switch: LLAMA_KV_RESIDENT=0 gives the window-off layout (%zu/%zu bytes)\n", ks.lay.gpu, ks.lay.host);

    // multiple sequences, split and unified KV
    for (bool unified : {false, true}) {
        run_multi(cp, window, unified, depth / 2);
    }

    llama_model_free(g_model);
    llama_backend_free();
    printf("ALL PASS\n");
    return 0;
}
