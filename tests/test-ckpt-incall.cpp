// SPDX-License-Identifier: AGPL-3.0-only
// in-call checkpoints (llama_set_batch_cuts, LLAMA_SERVER_CKPT_INCALL): one decode with forced ubatch cuts against the separate
// calls the server makes today at its checkpoint breaks, on a small hybrid (recurrent + attention) model on the CPU:
// - the same ubatch boundaries (the token count of every graph, from the eval callback),
// - the same logits (memcmp, every token is an output),
// - the same checkpoint bytes: llama_get_batch_cut_state() at each cut against llama_state_seq_get_data_ext(PARTIAL_ONLY) taken
//   between the separate calls, and the same llama_memory_seq_pos_min / pos_max.
// usage: test-ckpt-incall <model.gguf> [graph | multiturn [strict] | layermajor]
//   graph: LLAMA_CKPT_INCALL_GRAPH=1, the state at a cut is copied by an eval callback right after the last node of the ubatch
//          graph that writes it (as a layer-major group does), instead of being read after the ubatch
//   multiturn: two server turns. Turn 1 is a prompt with its output at the last token only (as the server decodes it), the
//          checkpoints taken at the cuts. Turn 2 restores each checkpoint (llama_state_seq_set_data_ext
//          PARTIAL_ONLY, then llama_memory_seq_rm past it, as the server does) and decodes a different continuation. Compared byte
//          for byte against the separate calls: the checkpoints, the turn 1 output, the turn 2 output and the full seq state.
//          The in-call arm is what the server runs: one call with cuts if llama_supports_batch_cuts(), else the separate calls.
//          On a model without it (a graph that prunes rows by the call's output position and does not keep the rows before
//          the cuts, DeepSeek-V4.1 before its state_reads fix) the cuts are also forced (LLAMA_BATCH_CUTS_FORCE=1) to show what
//          the check guards against: they must differ. strict: a forced difference fails the run.
//   layermajor: layer-major MoE cache groups (LLAMA_MOE_LAYER_MAJOR=1, experts in host memory, the rest on the first GPU)
//          whose ubatches run past a cut. The in-call arm (one call, the cuts inside groups) against the separate calls (one
//          call per segment, a group never crosses a call end): the checkpoint bytes and positions, the last output and the
//          full seq state, byte for byte, and no assert. Needs a GPU device for the MoE cache: without one it exits 77 (not run).
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int fails  = 0;
static int checks = 0;

static int n_graph_copies = 0; // "copied from the graph" log lines
static int n_lm_groups    = 0; // layer-major groups run (LLAMA_MOE_LAYER_MAJOR_LOG=1: one "N ubatches (" line per group)
static int n_dsv4_pooled  = 0; // DeepSeek V4 caches on the unified row pools: one "shared by all sequences" line per cache

static void log_cb(ggml_log_level level, const char * text, void * /*user_data*/) {
    if (strstr(text, "copied from the graph") != nullptr) {
        n_graph_copies++;
    }
    if (strstr(text, "decode_layer_major: ") != nullptr && strstr(text, " ubatches (") != nullptr) {
        n_lm_groups++;
    }
    if (strstr(text, "(unified, shared by all sequences)") != nullptr) {
        n_dsv4_pooled++;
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
// last_rows: the rows the last layer's input norm sees in that ubatch (-1: the layer was not built), fewer when the graph prunes
struct ub_log {
    std::vector<int64_t> n_tokens;
    std::vector<int64_t> last_rows;
    std::string          last_name;
};

static bool eval_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto * log = static_cast<ub_log *>(user_data);
    const bool first = strcmp(t->name, "attn_norm-0") == 0;
    const bool last  = !log->last_name.empty() && log->last_name != "attn_norm-0" && log->last_name == t->name;
    if (!first && !last) {
        return !ask;
    }
    if (!ask) {
        if (first) {
            log->n_tokens.push_back(t->ne[1]);
            log->last_rows.push_back(-1);
        } else if (!log->last_rows.empty()) {
            log->last_rows.back() = t->ne[1];
        }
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

static llama_context * make_ctx(llama_model * model, uint32_t n_ubatch, uint32_t n_rs_seq, ub_log & log, uint32_t n_ctx = 512,
        bool pooled = false) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx             = n_ctx;
    cp.n_batch           = n_ctx;
    cp.n_ubatch          = n_ubatch;
    cp.n_seq_max         = 1;
    cp.n_threads         = 4;
    cp.n_threads_batch   = 4;
    cp.n_rs_seq          = n_rs_seq;
    if (pooled) {
        // two sequences in one unified KV cache: DeepSeek V4 keeps its compressed rows in the shared row pools
        cp.n_seq_max  = 2;
        cp.kv_unified = true;
    }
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

// turn 2 of multiturn has 8 tokens, each one an output; LLAMA_TEST_CKPT_LAST_OUTPUT=1: 40 tokens, the last one an output
static const bool mt_every_output = getenv("LLAMA_TEST_CKPT_LAST_OUTPUT") == nullptr;

// multiturn: see the usage above
struct mt_result {
    arm_result                        t1;        // turn 1: ubatches, the last output, the checkpoints
    std::vector<int64_t>              last_rows; // turn 1: rows of the last layer per ubatch
    std::vector<std::vector<float>>   logits2;   // turn 2 after restoring checkpoint k: the last output
                                                 // (every output with mt_every_output)
    std::vector<std::vector<uint8_t>> full2;     // turn 2 after restoring checkpoint k: the full seq state
    bool                              cuts_set = false;
};

static void fill_server(llama_batch_ext * b, const std::vector<llama_token> & toks, int32_t i0, int32_t i1, llama_pos p0, bool out_last) {
    llama_batch_ext_clear(b);
    for (int32_t i = i0; i < i1; ++i) {
        const int32_t idx = llama_batch_ext_add_token(b, 0, toks[i]);
        const llama_pos pos = p0 + (i - i0);
        llama_batch_ext_set_pos(b, idx, &pos);
        llama_batch_ext_set_output_logits(b, idx, out_last && i == i1 - 1);
    }
}

// pooled: another sequence (1) decodes before turn 1 and while sequence 0 is parked
static bool decode_seq1(llama_context * ctx, llama_batch_ext * b, const std::vector<llama_token> & toks, llama_pos p0, int32_t n) {
    llama_batch_ext_clear(b);
    for (int32_t i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_token(b, 1, toks[i % toks.size()]);
        const llama_pos pos = p0 + i;
        llama_batch_ext_set_pos(b, idx, &pos);
        llama_batch_ext_set_output_logits(b, idx, i == n - 1);
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0;
}

static mt_result run_multiturn(llama_model * model, uint32_t n_ubatch, uint32_t n_rs_seq, uint32_t n_ctx, const std::vector<llama_token> & toks1,
        const std::vector<int32_t> & cuts, const std::vector<llama_token> & toks2, int32_t n_vocab, const std::string & last_name, bool incall,
        bool pooled = false) {
    mt_result r;
    ub_log log;
    log.last_name = last_name;
    llama_context * ctx = make_ctx(model, n_ubatch, n_rs_seq, log, n_ctx, pooled);
    if (ctx == nullptr) {
        r.t1.ok = false;
        return r;
    }
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    llama_memory_t mem = llama_get_memory(ctx);
    const int32_t n1 = (int32_t) toks1.size();

    // pooled: sequence 1 takes the first pool pages, so the pages of sequence 0 are not the identity
    if (pooled && !decode_seq1(ctx, b, toks2, 0, 40)) {
        r.t1.ok = false;
    }

    if (incall) {
        fill_server(b, toks1, 0, n1, 0, true);
        r.cuts_set = llama_set_batch_cuts(ctx, cuts.data(), (int32_t) cuts.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        r.t1.ok = r.cuts_set && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0;
        for (size_t i = 0; r.t1.ok && i < cuts.size(); ++i) {
            const uint8_t * data = nullptr;
            size_t size = 0;
            llama_pos p0 = -1, p1 = -1;
            const bool got = llama_get_batch_cut_state(ctx, (int32_t) i, &data, &size, &p0, &p1);
            r.t1.ok = r.t1.ok && got;
            r.t1.states.emplace_back(got ? data : nullptr, got ? data + size : nullptr);
            r.t1.pos_min.push_back(p0);
            r.t1.pos_max.push_back(p1);
        }
    } else {
        std::vector<int32_t> bounds = { 0 };
        bounds.insert(bounds.end(), cuts.begin(), cuts.end());
        bounds.push_back(n1);
        for (size_t k = 0; k + 1 < bounds.size(); ++k) {
            if (k > 0) {
                r.t1.pos_min.push_back(llama_memory_seq_pos_min(mem, 0));
                r.t1.pos_max.push_back(llama_memory_seq_pos_max(mem, 0));
                const size_t n = llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                std::vector<uint8_t> st(n);
                r.t1.ok = r.t1.ok && llama_state_seq_get_data_ext(ctx, st.data(), n, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == n;
                r.t1.states.push_back(std::move(st));
            }
            // the server asks for an output only at the end of the prompt
            fill_server(b, toks1, bounds[k], bounds[k + 1], bounds[k], k + 2 == bounds.size());
            r.t1.ok = r.t1.ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0;
        }
    }
    if (r.t1.ok) {
        const float * l = llama_get_logits_ith(ctx, -1);
        r.t1.logits.assign(l, l + n_vocab);
    }
    r.t1.ubatches = log.n_tokens;
    r.last_rows   = log.last_rows;

    // the state copied in steps, with cuts inside of tensors: the same bytes
    if (r.t1.ok) {
        std::vector<uint8_t> whole(llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE));
        bool ok = !whole.empty() && llama_state_seq_get_data_ext(ctx, whole.data(), whole.size(), 0, LLAMA_STATE_SEQ_FLAGS_NONE) == whole.size();
        std::vector<uint8_t> steps(whole.size(), 0xee);
        for (size_t beg = 0, n = 5; ok && beg < steps.size(); beg += n, n = n*3 + 1) {
            ok = llama_state_seq_get_data_part(ctx, steps.data(), steps.size(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, beg, beg + n) == steps.size();
        }
        expect(ok && steps == whole, "state copied in steps: the same bytes");
        r.t1.ok = ok;
    }

    // pooled: park sequence 0 as KV preemption does (its full state to host memory, its cells and pool pages freed), let
    // sequence 1 take the freed pages, then restore it: turn 2 reads the checkpoints of a sequence that moved in the pools
    if (pooled && r.t1.ok) {
        std::vector<uint8_t> parked(llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE));
        bool ok = !parked.empty() &&
            llama_state_seq_get_data_ext(ctx, parked.data(), parked.size(), 0, LLAMA_STATE_SEQ_FLAGS_NONE) == parked.size();
        ok = ok && llama_memory_seq_rm(mem, 0, -1, -1);
        ok = ok && decode_seq1(ctx, b, toks1, 40, 48);
        ok = ok && llama_state_seq_set_data_ext(ctx, parked.data(), parked.size(), 0, LLAMA_STATE_SEQ_FLAGS_NONE) == parked.size();
        std::vector<uint8_t> back(ok ? llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE) : 0);
        ok = ok && llama_state_seq_get_data_ext(ctx, back.data(), back.size(), 0, LLAMA_STATE_SEQ_FLAGS_NONE) == back.size();
        expect(ok && back == parked, std::string("pooled: sequence 0 parked and restored with the same state bytes") + (incall ? " (in-call)" : ""));
        r.t1.ok = ok;
    }

    // turn 2: restore each checkpoint, the latest first (each restore drops every position past it)
    for (int32_t k = (int32_t) r.t1.states.size() - 1; r.t1.ok && k >= 0; --k) {
        const auto & st = r.t1.states[k];
        const llama_pos pm = r.t1.pos_max[k];
        // the server's order: load the checkpoint, then drop the positions past it
        bool ok = llama_state_seq_set_data_ext(ctx, st.data(), st.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == st.size();
        ok = ok && llama_memory_seq_rm(mem, 0, pm + 1, -1);
        // every turn 2 token is an output: shorter than the attention window, so each one reads the restored window rows
        if (mt_every_output) {
            fill(b, toks2, 0, (int32_t) toks2.size());
            for (int32_t i = 0; i < (int32_t) toks2.size(); ++i) {
                const llama_pos pos = pm + 1 + i;
                llama_batch_ext_set_pos(b, i, &pos);
            }
        } else {
            fill_server(b, toks2, 0, (int32_t) toks2.size(), pm + 1, true);
        }
        ok = ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0;
        std::vector<float> lg;
        std::vector<uint8_t> full;
        if (ok) {
            if (mt_every_output) {
                read_logits(ctx, (int32_t) toks2.size(), n_vocab, lg);
            } else {
                const float * l = llama_get_logits_ith(ctx, -1);
                lg.assign(l, l + n_vocab);
            }
            full.resize(llama_state_seq_get_size_ext(ctx, 0, 0));
            ok = llama_state_seq_get_data_ext(ctx, full.data(), full.size(), 0, 0) == full.size();
        }
        r.t1.ok = r.t1.ok && ok;
        r.logits2.insert(r.logits2.begin(), std::move(lg));
        r.full2.insert(r.full2.begin(), std::move(full));
    }

    llama_batch_ext_free(b);
    llama_free(ctx);
    return r;
}

// the differences of b against a, each one printed; expected: count them as failures
static int compare_mt(const std::string & n, const mt_result & a, const mt_result & b, bool expected) {
    int diffs = 0;
    auto chk = [&](bool ok, const std::string & what) {
        if (expected) {
            expect(ok, n + ": " + what);
        } else if (!ok) {
            printf("  %s: differs: %s\n", n.c_str(), what.c_str());
        }
        diffs += ok ? 0 : 1;
    };
    auto same_f = [](const std::vector<float> & x, const std::vector<float> & y) {
        return x.size() == y.size() && !x.empty() && memcmp(x.data(), y.data(), x.size()*sizeof(float)) == 0;
    };
    auto same_b = [](const std::vector<uint8_t> & x, const std::vector<uint8_t> & y) {
        return x.size() == y.size() && !x.empty() && memcmp(x.data(), y.data(), x.size()) == 0;
    };
    chk(a.t1.ok, "separate calls ran");
    chk(b.t1.ok, "the other arm ran");
    chk(a.t1.ubatches == b.t1.ubatches && !a.t1.ubatches.empty(), "turn 1 ubatches " + list(a.t1.ubatches) + " vs " + list(b.t1.ubatches));
    chk(same_f(a.t1.logits, b.t1.logits), "turn 1 output logits bit-identical");
    chk(a.t1.states.size() == b.t1.states.size(), "number of checkpoints");
    for (size_t i = 0; i < a.t1.states.size() && i < b.t1.states.size(); ++i) {
        const std::string ck = "checkpoint " + std::to_string(i);
        chk(same_b(a.t1.states[i], b.t1.states[i]), ck + " bytes (" + std::to_string(a.t1.states[i].size()) + " vs " +
            std::to_string(b.t1.states[i].size()) + ")");
        chk(a.t1.pos_min[i] == b.t1.pos_min[i] && a.t1.pos_max[i] == b.t1.pos_max[i], ck + " pos");
        if (i < a.logits2.size() && i < b.logits2.size()) {
            chk(same_f(a.logits2[i], b.logits2[i]), "turn 2 from " + ck + ": output logits bit-identical");
            chk(same_b(a.full2[i], b.full2[i]), "turn 2 from " + ck + ": full seq state bytes (" +
                std::to_string(a.full2[i].size()) + " vs " + std::to_string(b.full2[i].size()) + ")");
        } else {
            chk(false, "turn 2 from " + ck + " ran");
        }
    }
    return diffs;
}

static int run_multiturn_mode(llama_model * model, int32_t n_vocab, bool strict) {
    char arch[64] = {};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    const int32_t n_layer = llama_model_n_layer(model);
    const std::string last_name = "attn_norm-" + std::to_string(n_layer - 1);
    const bool supported = getenv("LLAMA_BATCH_CUTS_FORCE") == nullptr && [&] {
        ub_log log;
        llama_context * ctx = make_ctx(model, 16, 0, log, 256);
        const bool sup = ctx && llama_supports_batch_cuts(ctx);
        llama_free(ctx);
        return sup;
    }();
    printf("multiturn: arch %s, %d layers, llama_supports_batch_cuts = %d\n", arch, n_layer, supported ? 1 : 0);

    // a deterministic prompt and a different turn 2, the ids inside any vocab
    const int32_t n1 = 120;
    const int32_t n2 = 40;
    std::vector<llama_token> toks1(n1), toks2(n2);
    if (mt_every_output) {
        toks2.resize(8);
    }
    uint32_t x = 777;
    for (auto & t : toks1) {
        x = x*1664525u + 1013904223u;
        t = (llama_token) (3 + (x >> 8) % (uint32_t) (n_vocab - 3));
    }
    for (auto & t : toks2) {
        x = x*1664525u + 1013904223u;
        t = (llama_token) (3 + (x >> 8) % (uint32_t) (n_vocab - 3));
    }

    struct cfg {
        const char * name;
        uint32_t n_ubatch;
        uint32_t n_rs_seq;
        std::vector<int32_t> cuts;
        bool pooled;
    };
    const std::vector<cfg> cfgs = {
        { "mt-ub16",          16, 0, { 13, n1 - 4 - 16, n1 - 4 }, false },
        { "mt-ub16-rs3",      16, 3, { 13, n1 - 4 - 16, n1 - 4 }, false },
        { "mt-ub32",          32, 0, { 13, n1 - 4 - 32, n1 - 4 }, false },
        // two sequences in a unified KV cache, sequence 0 parked and restored between the turns (DeepSeek V4: the row pools)
        { "mt-ub16-pool",     16, 0, { 13, n1 - 4 - 16, n1 - 4 }, true  },
        { "mt-ub32-pool",     32, 0, { 13, n1 - 4 - 32, n1 - 4 }, true  },
    };
    const uint32_t n_ctx = 256;
    for (const auto & c : cfgs) {
        const int pooled0 = n_dsv4_pooled;
        const mt_result a = run_multiturn(model, c.n_ubatch, c.n_rs_seq, n_ctx, toks1, c.cuts, toks2, n_vocab, last_name, false, c.pooled);
        if (c.pooled && strncmp(arch, "deepseek4", 9) == 0) {
            expect(n_dsv4_pooled > pooled0, std::string(c.name) + ": the DeepSeek V4 caches are on the unified row pools (" +
                std::to_string(n_dsv4_pooled - pooled0) + " pooled caches)");
        }

        int pruned = 0;
        for (size_t i = 0; i < a.last_rows.size(); ++i) {
            pruned += (a.last_rows[i] < a.t1.ubatches[i]) ? 1 : 0;
        }
        printf("%s: turn 1 ubatches [%s], last layer rows [%s], %d pruned ubatches, %zu checkpoints of %zu bytes\n", c.name,
            list(a.t1.ubatches).c_str(), list(a.last_rows).c_str(), pruned, a.t1.states.size(),
            a.t1.states.empty() ? (size_t) 0 : a.t1.states[0].size());
        if (strcmp(arch, "deepseek41") == 0) {
            expect(pruned > 0, std::string(c.name) + ": the deepseek41 graph prunes rows in the separate calls");
        }

        // what the server runs: one call with cuts if the model supports them, else the separate calls
        const mt_result b = run_multiturn(model, c.n_ubatch, c.n_rs_seq, n_ctx, toks1, c.cuts, toks2, n_vocab, last_name, supported, c.pooled);
        expect(!supported || b.cuts_set, std::string(c.name) + ": the cuts were set");
        compare_mt(std::string(c.name) + (supported ? " in-call" : " fallback"), a, b, true);
        if (!supported) {
            // the refusal itself
            ub_log log;
            llama_context * ctx = make_ctx(model, c.n_ubatch, c.n_rs_seq, log, n_ctx, c.pooled);
            expect(ctx && !llama_set_batch_cuts(ctx, c.cuts.data(), (int32_t) c.cuts.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY),
                std::string(c.name) + ": llama_set_batch_cuts refused");
            llama_free(ctx);

            // the cuts forced past the check: what INCALL would do without the guard
            setenv("LLAMA_BATCH_CUTS_FORCE", "1", 1);
            const mt_result f = run_multiturn(model, c.n_ubatch, c.n_rs_seq, n_ctx, toks1, c.cuts, toks2, n_vocab, last_name, true, c.pooled);
            unsetenv("LLAMA_BATCH_CUTS_FORCE");
            int pruned_f = 0;
            for (size_t i = 0; i < f.last_rows.size(); ++i) {
                pruned_f += (f.last_rows[i] < f.t1.ubatches[i]) ? 1 : 0;
            }
            printf("%s forced: last layer rows [%s], %d pruned ubatches\n", c.name, list(f.last_rows).c_str(), pruned_f);
            const int diffs = compare_mt(std::string(c.name) + " forced", a, f, strict);
            printf("%s forced: %d differences against the separate calls\n", c.name, diffs);
            if (!strict) {
                expect(f.cuts_set && f.t1.ok, std::string(c.name) + ": the forced cuts ran");
                expect(diffs > 0, std::string(c.name) + ": forced cuts differ from the separate calls (the guard is needed)");
            }
        }
    }
    return 0;
}

// layermajor: see the usage above
struct lm_result {
    bool                              ok = false;
    std::vector<std::vector<uint8_t>> states;
    std::vector<llama_pos>            pos_min, pos_max;
    std::vector<float>                logits; // the last output
    std::vector<uint8_t>              full;   // the full seq state after the prompt
    int                               groups = 0;
    size_t                            cache_size = 0; // the MoE cache size the context was created with
};

static lm_result run_layer_major(llama_model * model, const std::vector<llama_token> & toks, const std::vector<int32_t> & cuts,
        uint32_t n_ubatch, int32_t n_vocab, bool incall) {
    lm_result r;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 2048;
    cp.n_batch         = 2048;
    cp.n_ubatch        = n_ubatch;
    cp.n_seq_max       = 1;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.no_perf         = true;
    // the smallest power-of-two cache from 128 KiB up that holds the experts of one token: a partial cache, so the
    // groups run with misses (the same size in both arms, it depends only on the model)
    llama_context * ctx = nullptr;
    for (size_t sz = 128*1024; ctx == nullptr && sz <= ((size_t) 1 << 32); sz *= 2) {
        cp.moe_cache_size = sz;
        ctx = llama_init_from_model(model, cp);
    }
    if (ctx == nullptr) {
        return r;
    }
    r.cache_size = cp.moe_cache_size;
    const int groups0 = n_lm_groups;
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    llama_memory_t mem = llama_get_memory(ctx);
    const int32_t n = (int32_t) toks.size();
    r.ok = true;
    if (incall) {
        fill_server(b, toks, 0, n, 0, true);
        r.ok = llama_set_batch_cuts(ctx, cuts.data(), (int32_t) cuts.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) &&
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0;
        for (size_t i = 0; r.ok && i < cuts.size(); ++i) {
            const uint8_t * data = nullptr;
            size_t size = 0;
            llama_pos p0 = -1, p1 = -1;
            r.ok = llama_get_batch_cut_state(ctx, (int32_t) i, &data, &size, &p0, &p1);
            r.states.emplace_back(r.ok ? data : nullptr, r.ok ? data + size : nullptr);
            r.pos_min.push_back(p0);
            r.pos_max.push_back(p1);
        }
    } else {
        std::vector<int32_t> bounds = { 0 };
        bounds.insert(bounds.end(), cuts.begin(), cuts.end());
        bounds.push_back(n);
        for (size_t k = 0; r.ok && k + 1 < bounds.size(); ++k) {
            if (k > 0) {
                r.pos_min.push_back(llama_memory_seq_pos_min(mem, 0));
                r.pos_max.push_back(llama_memory_seq_pos_max(mem, 0));
                const size_t sz = llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                std::vector<uint8_t> st(sz);
                r.ok = sz > 0 && llama_state_seq_get_data_ext(ctx, st.data(), sz, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == sz;
                r.states.push_back(std::move(st));
            }
            fill_server(b, toks, bounds[k], bounds[k + 1], bounds[k], k + 2 == bounds.size());
            r.ok = r.ok && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0;
        }
    }
    if (r.ok) {
        const float * l = llama_get_logits_ith(ctx, -1);
        r.logits.assign(l, l + n_vocab);
        r.full.resize(llama_state_seq_get_size(ctx, 0));
        r.ok = llama_state_seq_get_data(ctx, r.full.data(), r.full.size(), 0) == r.full.size();
    }
    r.groups = n_lm_groups - groups0;
    llama_batch_ext_free(b);
    llama_free(ctx);
    return r;
}

static int run_layer_major_mode(const char * path) {
    ggml_backend_dev_t gpu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && gpu == nullptr; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            gpu = dev;
        }
    }
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (gpu == nullptr || cpu == nullptr) {
        printf("NOT RUN: layermajor needs a GPU device for the MoE cache\n");
        return 77;
    }
    setenv("LLAMA_MOE_LAYER_MAJOR", "1", 1);
    setenv("LLAMA_MOE_LAYER_MAJOR_LOG", "1", 1);

    const llama_model_tensor_buft_override overrides[] = {
        { "\\.ffn_(up|down|gate|gate_up)_exps", ggml_backend_dev_buffer_type(cpu) },
        { nullptr, nullptr },
    };
    ggml_backend_dev_t devs[] = { gpu, nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers          = 999;
    mp.devices               = devs;
    mp.tensor_buft_overrides = overrides;
    llama_model * model = llama_model_load_from_file(path, mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", path);
        return 1;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    std::vector<llama_token> toks(1500);
    uint32_t x = 4242;
    for (auto & t : toks) {
        x = x*1664525u + 1013904223u;
        t = (llama_token) (1000 + (x >> 8) % 20000);
    }
    const int32_t n = (int32_t) toks.size();
    struct cfg {
        const char * name;
        uint32_t n_ubatch;
        std::vector<int32_t> cuts;
    };
    // the server's breaks at the ubatch boundaries (groups run past them), then one off a boundary
    const std::vector<cfg> cfgs = {
        { "lm-ub256",        256, { 512, 1024, n - 4 - 256, n - 4 } },
        { "lm-ub256-uneven", 256, { 300, 1100, n - 4 } },
    };
    for (const auto & c : cfgs) {
        const lm_result a = run_layer_major(model, toks, c.cuts, c.n_ubatch, n_vocab, false);
        const lm_result b = run_layer_major(model, toks, c.cuts, c.n_ubatch, n_vocab, true);
        const std::string nm = c.name;
        expect(a.ok, nm + ": separate calls ran");
        expect(b.ok, nm + ": in-call cuts ran (no assert, every cut state saved)");
        expect(b.groups > 0, nm + ": layer-major groups ran in the in-call arm (" + std::to_string(b.groups) + ")");
        expect(a.states.size() == b.states.size(), nm + ": number of checkpoints");
        for (size_t i = 0; i < a.states.size() && i < b.states.size(); ++i) {
            expect(a.states[i] == b.states[i] && !a.states[i].empty(), nm + ": checkpoint " + std::to_string(i) + " bytes");
            expect(a.pos_min[i] == b.pos_min[i] && a.pos_max[i] == b.pos_max[i], nm + ": checkpoint " + std::to_string(i) + " positions");
        }
        expect(a.logits.size() == b.logits.size() && !a.logits.empty() &&
            memcmp(a.logits.data(), b.logits.data(), a.logits.size()*sizeof(float)) == 0, nm + ": last output bit-identical");
        expect(a.full == b.full && !a.full.empty(), nm + ": full seq state bit-identical");
        expect(a.cache_size == b.cache_size && a.cache_size > 0, nm + ": both arms on the same MoE cache size");
        printf("%s: %zu checkpoints, layer-major groups %d (separate calls) / %d (in-call), MoE cache %zu KiB, graph copies so far %d\n",
            c.name, b.states.size(), a.groups, b.groups, b.cache_size/1024, n_graph_copies);
    }
    llama_model_free(model);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [graph | multiturn [strict] | layermajor]\n", argv[0]);
        return 1;
    }
    const bool graph = argc > 2 && strcmp(argv[2], "graph") == 0;
    const bool multiturn = argc > 2 && strcmp(argv[2], "multiturn") == 0;
    const bool strict    = argc > 3 && strcmp(argv[3], "strict") == 0;
    const bool layermajor = argc > 2 && strcmp(argv[2], "layermajor") == 0;
    if (graph) {
        setenv("LLAMA_CKPT_INCALL_GRAPH", "1", 1);
    }

    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    if (layermajor) {
        const int rc = run_layer_major_mode(argv[1]);
        llama_backend_free();
        if (rc != 0) {
            return rc;
        }
        printf("%s: %d/%d checks passed (layermajor)\n", fails ? "FAIL" : "OK", checks - fails, checks);
        return fails ? 1 : 0;
    }

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    if (multiturn) {
        run_multiturn_mode(model, n_vocab, strict);
        llama_model_free(model);
        llama_backend_free();
        printf("%s: %d/%d checks passed (multiturn%s)\n", fails ? "FAIL" : "OK", checks - fails, checks, strict ? ", strict" : "");
        return fails ? 1 : 0;
    }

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
