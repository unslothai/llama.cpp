// SPDX-License-Identifier: AGPL-3.0-only
// in-call checkpoints (llama_set_batch_cuts, LLAMA_SERVER_CKPT_INCALL): one decode with forced ubatch cuts against the separate
// calls the server makes today at its checkpoint breaks, on a small hybrid (recurrent + attention) model on the CPU:
// - the same ubatch boundaries (the token count of every graph, from the eval callback),
// - the same logits (memcmp, every token is an output),
// - the same checkpoint bytes: llama_get_batch_cut_state() at each cut against llama_state_seq_get_data_ext(PARTIAL_ONLY) taken
//   between the separate calls, and the same llama_memory_seq_pos_min / pos_max.
// usage: test-ckpt-incall <model.gguf> [graph]
//   graph: LLAMA_CKPT_INCALL_GRAPH=1, the state at a cut is copied by an eval callback right after the last node of the ubatch
//          graph that writes it (as a layer-major group does), instead of being read after the ubatch
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int fails  = 0;
static int checks = 0;

static int n_graph_copies = 0; // "copied from the graph" log lines

static void log_cb(ggml_log_level level, const char * text, void * /*user_data*/) {
    if (strstr(text, "copied from the graph") != nullptr) {
        n_graph_copies++;
    }
    if (level >= GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

static void expect(bool ok, const std::string & what) {
    checks++;
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what.c_str());
        fails++;
    }
}

// the token count of every ubatch graph: the first layer's input norm sees each ubatch once
struct ub_log {
    std::vector<int64_t> n_tokens;
};

static bool eval_cb(ggml_tensor * t, bool ask, void * user_data) {
    if (strcmp(t->name, "attn_norm-0") != 0) {
        return !ask;
    }
    if (!ask) {
        static_cast<ub_log *>(user_data)->n_tokens.push_back(t->ne[1]);
    }
    return true;
}

struct arm_result {
    std::vector<int64_t>              ubatches;
    std::vector<float>                logits;   // n_tokens x n_vocab
    std::vector<std::vector<uint8_t>> states;   // at each cut
    std::vector<llama_pos>            pos_min;
    std::vector<llama_pos>            pos_max;
    bool                              ok = true;
};

static llama_context * make_ctx(llama_model * model, uint32_t n_ubatch, uint32_t n_rs_seq, ub_log & log) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx             = 512;
    cp.n_batch           = 512;
    cp.n_ubatch          = n_ubatch;
    cp.n_seq_max         = 1;
    cp.n_threads         = 4;
    cp.n_threads_batch   = 4;
    cp.n_rs_seq          = n_rs_seq;
    cp.no_perf           = true;
    cp.cb_eval           = eval_cb;
    cp.cb_eval_user_data = &log;
    return llama_init_from_model(model, cp);
}

static void fill(llama_batch_ext * b, const std::vector<llama_token> & toks, int32_t i0, int32_t i1) {
    llama_batch_ext_clear(b);
    for (int32_t i = i0; i < i1; ++i) {
        const int32_t idx = llama_batch_ext_add_token(b, 0, toks[i]);
        const llama_pos pos = i;
        llama_batch_ext_set_pos(b, idx, &pos);
        llama_batch_ext_set_output_logits(b, idx, true);
    }
}

static void read_logits(llama_context * ctx, int32_t n, int32_t n_vocab, std::vector<float> & out) {
    for (int32_t i = 0; i < n; ++i) {
        const float * l = llama_get_logits_ith(ctx, i);
        out.insert(out.end(), l, l + n_vocab);
    }
}

// (a) the server today: one call per segment, the checkpoint taken before the next call
static arm_result run_separate(llama_model * model, uint32_t n_ubatch, uint32_t n_rs_seq, const std::vector<llama_token> & toks,
        const std::vector<int32_t> & cuts, int32_t n_vocab) {
    arm_result r;
    ub_log log;
    llama_context * ctx = make_ctx(model, n_ubatch, n_rs_seq, log);
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    std::vector<int32_t> bounds = { 0 };
    bounds.insert(bounds.end(), cuts.begin(), cuts.end());
    bounds.push_back((int32_t) toks.size());
    for (size_t k = 0; k + 1 < bounds.size(); ++k) {
        if (k > 0) {
            llama_memory_t mem = llama_get_memory(ctx);
            r.pos_min.push_back(llama_memory_seq_pos_min(mem, 0));
            r.pos_max.push_back(llama_memory_seq_pos_max(mem, 0));
            const size_t n = llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            std::vector<uint8_t> s(n);
            r.ok = r.ok && llama_state_seq_get_data_ext(ctx, s.data(), n, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == n;
            r.states.push_back(std::move(s));
        }
        fill(b, toks, bounds[k], bounds[k + 1]);
        r.ok = r.ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0;
        read_logits(ctx, bounds[k + 1] - bounds[k], n_vocab, r.logits);
    }
    r.ubatches = log.n_tokens;
    llama_batch_ext_free(b);
    llama_free(ctx);
    return r;
}

// (b) one call with the cuts, the checkpoints saved inside it
static arm_result run_incall(llama_model * model, uint32_t n_ubatch, uint32_t n_rs_seq, const std::vector<llama_token> & toks,
        const std::vector<int32_t> & cuts, int32_t n_vocab) {
    arm_result r;
    ub_log log;
    llama_context * ctx = make_ctx(model, n_ubatch, n_rs_seq, log);
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    fill(b, toks, 0, (int32_t) toks.size());
    r.ok = llama_set_batch_cuts(ctx, cuts.data(), (int32_t) cuts.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    r.ok = r.ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0;
    read_logits(ctx, (int32_t) toks.size(), n_vocab, r.logits);
    for (size_t i = 0; i < cuts.size(); ++i) {
        const uint8_t * data = nullptr;
        size_t size = 0;
        llama_pos p0 = -1, p1 = -1;
        const bool got = llama_get_batch_cut_state(ctx, (int32_t) i, &data, &size, &p0, &p1);
        r.ok = r.ok && got;
        r.states.emplace_back(got ? data : nullptr, got ? data + size : nullptr);
        r.pos_min.push_back(p0);
        r.pos_max.push_back(p1);
    }
    // the cuts last for one decode: the next one has none
    r.ok = r.ok && !llama_get_batch_cut_state(ctx, (int32_t) cuts.size(), nullptr, nullptr, nullptr, nullptr);
    r.ubatches = log.n_tokens;
    llama_batch_ext_free(b);
    llama_free(ctx);
    return r;
}

static std::string list(const std::vector<int64_t> & v) {
    std::string s;
    for (int64_t x : v) {
        s += (s.empty() ? "" : ",") + std::to_string(x);
    }
    return s;
}

static void compare(const char * name, const arm_result & a, const arm_result & b) {
    const std::string n = name;
    expect(a.ok, n + ": separate calls ran");
    expect(b.ok, n + ": in-call cuts ran");
    expect(a.ubatches == b.ubatches && !a.ubatches.empty(), n + ": ubatches " + list(a.ubatches) + " vs " + list(b.ubatches));
    expect(a.logits.size() == b.logits.size() && memcmp(a.logits.data(), b.logits.data(), a.logits.size()*sizeof(float)) == 0,
        n + ": logits bit-identical");
    expect(a.states.size() == b.states.size(), n + ": number of checkpoints");
    for (size_t i = 0; i < a.states.size() && i < b.states.size(); ++i) {
        const auto & sa = a.states[i];
        const auto & sb = b.states[i];
        expect(sa.size() == sb.size() && !sa.empty() && memcmp(sa.data(), sb.data(), sa.size()) == 0,
            n + ": checkpoint " + std::to_string(i) + " bytes (" + std::to_string(sa.size()) + " vs " + std::to_string(sb.size()) + ")");
        expect(a.pos_min[i] == b.pos_min[i] && a.pos_max[i] == b.pos_max[i],
            n + ": checkpoint " + std::to_string(i) + " pos " + std::to_string(a.pos_min[i]) + ".." + std::to_string(a.pos_max[i]) +
            " vs " + std::to_string(b.pos_min[i]) + ".." + std::to_string(b.pos_max[i]));
    }
    printf("%s: ubatches [%s], %zu checkpoints of %zu bytes\n", name, list(b.ubatches).c_str(), b.states.size(),
        b.states.empty() ? (size_t) 0 : b.states[0].size());
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [graph]\n", argv[0]);
        return 1;
    }
    const bool graph = argc > 2 && strcmp(argv[2], "graph") == 0;
    if (graph) {
        setenv("LLAMA_CKPT_INCALL_GRAPH", "1", 1);
    }

    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    // a deterministic prompt
    const int32_t n_prompt = 100;
    std::vector<llama_token> toks(n_prompt);
    uint32_t x = 12345;
    for (auto & t : toks) {
        x = x*1664525u + 1013904223u;
        t = (llama_token) (1000 + (x >> 8) % 20000);
    }

    struct cfg {
        const char * name;
        uint32_t n_ubatch;
        uint32_t n_rs_seq;
        std::vector<int32_t> cuts;
    };
    // the server's breaks: the last user message start (13), then 4 + n_ubatch and 4 tokens before the end
    const std::vector<cfg> cfgs = {
        { "ub16",           16, 0, { 13, n_prompt - 4 - 16, n_prompt - 4 } },
        { "ub16-rs3",       16, 3, { 13, n_prompt - 4 - 16, n_prompt - 4 } },
        { "ub32-one-cut",   32, 0, { n_prompt - 4 - 32 } },
        { "ub7-uneven",      7, 0, { 5, 13, 50, 51, n_prompt - 4 } },
    };
    for (const auto & c : cfgs) {
        const arm_result a = run_separate(model, c.n_ubatch, c.n_rs_seq, toks, c.cuts, n_vocab);
        const arm_result b = run_incall  (model, c.n_ubatch, c.n_rs_seq, toks, c.cuts, n_vocab);
        compare(c.name, a, b);
    }

    // invalid cuts are refused
    {
        ub_log log;
        llama_context * ctx = make_ctx(model, 16, 0, log);
        const int32_t bad_order[] = { 20, 10 };
        expect(!llama_set_batch_cuts(ctx, bad_order, 2, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY), "decreasing cuts refused");
        const int32_t past_end[] = { 30 };
        llama_batch_ext * b = llama_batch_ext_init(ctx);
        fill(b, toks, 0, 20);
        expect(llama_set_batch_cuts(ctx, past_end, 1, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY), "cut accepted before the decode");
        expect(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == -1, "a cut past the batch fails the decode");
        llama_batch_ext_free(b);
        llama_free(ctx);
    }

    if (graph) {
        expect(n_graph_copies > 0, "the graph callback copied the states (" + std::to_string(n_graph_copies) + " cuts)");
    }

    llama_model_free(model);
    llama_backend_free();

    printf("%s: %d/%d checks passed%s\n", fails ? "FAIL" : "OK", checks - fails, checks, graph ? " (graph copies)" : "");
    return fails ? 1 : 0;
}
