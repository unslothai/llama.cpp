// SPDX-License-Identifier: AGPL-3.0-only
// A DFlash2 draft tree reads the lattice up to its own depth (LLAMA_SPEC_TREE_DEPTH), which may lie past --spec-draft-n-max: the draft block
// has to have a row for each level. Else the tree reads zeros, or what a round with several chats left there.

#include "common.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "spec-tree.h"
#include "speculative.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

static void add_vocab(gguf_context * g, int64_t n_vocab, bool with_mask) {
    std::vector<std::string>  tokens;
    std::vector<const char *> names;
    for (int64_t i = 0; i < n_vocab; ++i) {
        tokens.push_back("tok_" + std::to_string(i));
    }
    for (const auto & t : tokens) {
        names.push_back(t.c_str());
    }
    const std::vector<float> scores(n_vocab, 0.0f);
    gguf_set_val_str (g, "tokenizer.ggml.model",  "llama");
    gguf_set_arr_str (g, "tokenizer.ggml.tokens", names.data(), names.size());
    gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    if (with_mask) {
        gguf_set_val_u32(g, "tokenizer.ggml.mask_token_id", n_vocab - 1);
    }
}

static bool write_target(const std::string & path, int64_t n_embd, int64_t n_vocab) {
    const int64_t n_head = 2, n_ff = 64, n_layer = 2;

    gguf_context_ptr gguf(gguf_init_empty());
    gguf_context * g = gguf.get();
    gguf_set_val_str(g, "general.architecture",                   "llama");
    gguf_set_val_u32(g, "llama.context_length",                   256);
    gguf_set_val_u32(g, "llama.embedding_length",                 n_embd);
    gguf_set_val_u32(g, "llama.block_count",                      n_layer);
    gguf_set_val_u32(g, "llama.feed_forward_length",              n_ff);
    gguf_set_val_u32(g, "llama.attention.head_count",             n_head);
    gguf_set_val_u32(g, "llama.attention.head_count_kv",          n_head);
    gguf_set_val_f32(g, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    add_vocab(g, n_vocab, false);

    ggml_context_ptr ctx(ggml_init({ (size_t) 32*1024*1024, nullptr, false }));
    std::mt19937 rng(3);
    std::normal_distribution<float> dist(0.0f, 0.1f);
    auto add = [&](const std::string & name, int64_t a, int64_t b = 1) {
        ggml_tensor * t = b > 1 ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, a, b)
                                : ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, a);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *) t->data)[i] = (b == 1 ? 1.0f : 0.0f) + dist(rng);
        }
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
    };
    add("token_embd.weight",  n_embd, n_vocab);
    add("output_norm.weight", n_embd);
    add("output.weight",      n_embd, n_vocab);
    for (int64_t il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add(p + "attn_norm.weight",   n_embd);
        add(p + "attn_q.weight",      n_embd, n_embd);
        add(p + "attn_k.weight",      n_embd, n_embd);
        add(p + "attn_v.weight",      n_embd, n_embd);
        add(p + "attn_output.weight", n_embd, n_embd);
        add(p + "ffn_norm.weight",    n_embd);
        add(p + "ffn_gate.weight",    n_embd, n_ff);
        add(p + "ffn_down.weight",    n_ff,   n_embd);
        add(p + "ffn_up.weight",      n_embd, n_ff);
    }
    return gguf_write_to_file(g, path.c_str(), false);
}

static bool write_drafter(const std::string & path, int64_t n_embd, int64_t n_vocab) {
    const int64_t n_head = 2, n_ff = 64, rank = 16, kernel = 3, group = n_embd/4, top_k = 4;

    gguf_context_ptr gguf(gguf_init_empty());
    gguf_context * g = gguf.get();
    gguf_set_val_str(g, "general.architecture",                    "dflash");
    gguf_set_val_u32(g, "dflash.context_length",                   256);
    gguf_set_val_u32(g, "dflash.embedding_length",                 n_embd);
    gguf_set_val_u32(g, "dflash.block_count",                      1);
    gguf_set_val_u32(g, "dflash.feed_forward_length",              n_ff);
    gguf_set_val_u32(g, "dflash.attention.head_count",             n_head);
    gguf_set_val_u32(g, "dflash.attention.head_count_kv",          n_head);
    gguf_set_val_f32(g, "dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(g, "dflash.block_size",                       16);
    gguf_set_val_u32(g, "dflash.conv_kernel_size",                 kernel);
    gguf_set_val_u32(g, "dflash.conv_group_size",                  group);
    gguf_set_val_u32(g, "dflash.selector_rank",                    rank);
    gguf_set_val_u32(g, "dflash.selector_top_k",                   top_k);
    const int32_t layers[] = { 1 };
    gguf_set_arr_data(g, "dflash.target_layers", GGUF_TYPE_INT32, layers, 1);
    add_vocab(g, n_vocab, true);

    ggml_context_ptr ctx(ggml_init({ (size_t) 32*1024*1024, nullptr, false }));
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    auto add = [&](const char * name, int64_t a, int64_t b = 1, int64_t c = 1) {
        ggml_tensor * t = c > 1 ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, a, b, c) :
                          b > 1 ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, a, b)
                                : ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, a);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *) t->data)[i] = (b == 1 ? 1.0f : 0.0f) + dist(rng);
        }
        ggml_set_name(t, name);
        gguf_add_tensor(g, t);
    };
    add("token_embd.weight",           n_embd, n_vocab);
    add("output.weight",               n_embd, n_vocab);
    add("output_norm.weight",          n_embd);
    add("fc.weight",                   n_embd, n_embd);
    add("enc.output_norm.weight",      n_embd);
    add("selector_predecessor.weight", rank, n_vocab);
    add("selector_successor.weight",   rank, n_vocab);
    add("selector_hidden.weight",      n_embd, rank);
    // Make tokens 2 & 3 dominate top-K selection (regardless of h[0] sign) and make the selector strongly prefer
    // token 2 (> token 3 >> all other tokens) so best-first 32-node tree reaches full depth 15 (> n_max = 7).
    {
        float * out_d  = (float *) ggml_get_tensor(ctx.get(), "output.weight")->data;
        float * norm_d = (float *) ggml_get_tensor(ctx.get(), "output_norm.weight")->data;
        float * pred_d = (float *) ggml_get_tensor(ctx.get(), "selector_predecessor.weight")->data;
        float * succ_d = (float *) ggml_get_tensor(ctx.get(), "selector_successor.weight")->data;
        float * hid_d  = (float *) ggml_get_tensor(ctx.get(), "selector_hidden.weight")->data;
        norm_d[0] = 4.0f;
        out_d[2 * n_embd + 0] =  12.0f;
        out_d[3 * n_embd + 0] = -12.0f;
        std::fill(hid_d, hid_d + n_embd * rank, 0.0f);
        for (int64_t v = 0; v < n_vocab; ++v) {
            pred_d[v * rank + 0] = 2.0f;
            succ_d[v * rank + 0] = (v == 2) ? 5.0f : (v == 3) ? 4.5f : -2.0f;
        }
    }
    add("blk.0.attn_norm.weight",      n_embd);
    add("blk.0.attn_q.weight",         n_embd, n_embd);
    add("blk.0.attn_k.weight",         n_embd, n_embd);
    add("blk.0.attn_v.weight",         n_embd, n_embd);
    add("blk.0.attn_output.weight",    n_embd, n_embd);
    add("blk.0.ffn_norm.weight",       n_embd);
    add("blk.0.ffn_gate.weight",       n_embd, n_ff);
    add("blk.0.ffn_down.weight",       n_ff, n_embd);
    add("blk.0.ffn_up.weight",         n_embd, n_ff);
    add("blk.0.attn_conv_base",        n_embd, kernel, 2);
    add("blk.0.ffn_conv_base",         n_embd, kernel, 2);
    add("blk.0.attn_conv_proj.weight", n_embd, 2*kernel*(n_embd/group));
    add("blk.0.ffn_conv_proj.weight",  n_embd, 2*kernel*(n_embd/group));
    return gguf_write_to_file(g, path.c_str(), false);
}

static bool trees_equal(const common_draft_tree & a, const common_draft_tree & b) {
    if (a.nodes.size() != b.nodes.size()) {
        return false;
    }
    for (size_t i = 0; i < a.nodes.size(); ++i) {
        const auto & x = a.nodes[i];
        const auto & y = b.nodes[i];
        if (x.id != y.id || x.parent != y.parent || x.depth != y.depth || x.drawn != y.drawn || x.q.size() != y.q.size()) {
            return false;
        }
        for (size_t k = 0; k < x.q.size(); ++k) {
            if (x.q[k].id != y.q[k].id || std::fabs(x.q[k].p - y.q[k].p) > 1e-6f) {
                return false;
            }
        }
    }
    return true;
}

static bool tree_q_ids_unique(const common_draft_tree & tree) {
    for (const auto & n : tree.nodes) {
        std::set<llama_token> seen;
        for (const auto & cand : n.q) {
            if (!seen.insert(cand.id).second) {
                return false;
            }
        }
    }
    return true;
}

static int32_t tree_max_depth(const common_draft_tree & tree) {
    int32_t d = 0;
    for (const auto & n : tree.nodes) {
        d = std::max(d, n.depth);
    }
    return d;
}

static common_draft_tree run_tree_draft(
        const std::string & tgt_path,
        const std::string & dft_path,
        int32_t n_max,
        uint32_t dft_n_batch,
        bool after_two_slot_linear,
        llama_tokens * linear = nullptr) { // set: a linear draft in place of a tree
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model_ptr model_tgt(llama_model_load_from_file(tgt_path.c_str(), mparams));
    llama_model_ptr model_dft(llama_model_load_from_file(dft_path.c_str(), mparams));
    CHECK(model_tgt && model_dft);

    auto cparams_tgt = llama_context_default_params();
    cparams_tgt.n_ctx           = 256;
    cparams_tgt.n_batch         = 68;
    cparams_tgt.n_ubatch        = 68;
    cparams_tgt.n_seq_max       = 2;
    cparams_tgt.kv_unified      = true;
    cparams_tgt.n_threads       = 1;
    cparams_tgt.n_threads_batch = 1;
    llama_context_ptr ctx_tgt(llama_init_from_model(model_tgt.get(), cparams_tgt));
    CHECK(ctx_tgt);

    auto cparams_dft = llama_context_default_params();
    cparams_dft.n_ctx           = 256;
    cparams_dft.n_batch         = dft_n_batch;
    cparams_dft.n_ubatch        = dft_n_batch;
    cparams_dft.n_seq_max       = 2;
    cparams_dft.kv_unified      = true;
    cparams_dft.n_threads       = 1;
    cparams_dft.n_threads_batch = 1;
    cparams_dft.ctx_other       = ctx_tgt.get();
    llama_context_ptr ctx_dft(llama_init_from_model(model_dft.get(), cparams_dft));
    CHECK(ctx_dft);

    common_params_speculative sp;
    sp.types               = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
    sp.draft.ctx_tgt       = ctx_tgt.get();
    sp.draft.ctx_dft       = ctx_dft.get();
    sp.draft.n_max         = n_max;
    sp.draft.probabilistic = true;

    common_speculative * spec = common_speculative_init(sp, 2);
    CHECK(spec != nullptr);

    llama_tokens prompt;
    for (int i = 0; i < 16; ++i) {
        prompt.push_back((llama_token) (2 + (i % 20)));
    }
    common_batch b_tgt(ctx_tgt.get());
    for (int s = 0; s < 2; ++s) {
        for (int i = 0; i < (int) prompt.size(); ++i) {
            b_tgt.add(prompt[i], i, s, i + 1 == (int) prompt.size());
        }
    }
    CHECK(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, b_tgt.get()) == 0);
    CHECK(common_speculative_process(spec, b_tgt));
    for (int s = 0; s < 2; ++s) {
        common_speculative_begin(spec, s, prompt);
    }

    if (after_two_slot_linear) {
        llama_tokens lin[2];
        std::vector<std::vector<llama_token_data>> lin_q[2];
        for (int s = 0; s < 2; ++s) {
            auto & dp      = common_speculative_get_draft_params(spec, s);
            dp             = {};
            dp.drafting    = true;
            dp.n_max       = 64;
            dp.pos0        = (llama_pos) prompt.size();
            dp.id_last     = 5 + 11*s;
            dp.prompt      = &prompt;
            dp.result      = &lin[s];
            dp.result_q    = &lin_q[s];
            dp.temp        = 0.8f;
            dp.seed        = 100 + s;
            dp.result_tree = nullptr;
        }
        common_speculative_draft(spec);
        CHECK(!lin[0].empty() && !lin[1].empty() && (int32_t) std::max(lin[0].size(), lin[1].size()) <= n_max);
        for (int s = 0; s < 2; ++s) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), s, (llama_pos) prompt.size(), -1);
        }
        // Reset seq 0 RNG seed so the tree draw matches a cold single-slot request.
        common_speculative_begin(spec, 0, prompt);
    }

    llama_tokens out;
    std::vector<std::vector<llama_token_data>> out_q;
    common_draft_tree tree;

    common_speculative_get_draft_params(spec, 1).drafting = false;
    auto & dp      = common_speculative_get_draft_params(spec, 0);
    dp             = {};
    dp.drafting    = true;
    dp.n_max       = 64;
    dp.pos0        = (llama_pos) prompt.size();
    dp.id_last     = 9;
    dp.prompt      = &prompt;
    dp.result      = &out;
    dp.result_q    = &out_q;
    dp.temp        = 0.8f;
    dp.seed        = 42;
    dp.result_tree = linear ? nullptr : &tree;
    dp.entropy     = 0.3f;

    common_speculative_draft(spec);
    common_speculative_free(spec);
    if (linear) {
        *linear = out;
    }
    return tree;
}

static void report(const char * name, const common_draft_tree & tree, const common_draft_tree & ref) {
    int32_t past = 0, repeated = 0;
    for (const auto & n : tree.nodes) {
        if (n.depth < 7 || n.q.empty()) {
            continue;
        }
        past++;
        std::set<llama_token> ids;
        for (const auto & c : n.q) {
            ids.insert(c.id);
        }
        repeated += ids.size() < n.q.size();
    }
    printf("%-28s nodes %d, depth %d, draws past the seventh level %d, of these with one token listed twice or more %d, same as with n_max 15: %s\n",
            name, (int) tree.nodes.size(), tree_max_depth(tree), past, repeated, trees_equal(tree, ref) ? "yes" : "NO");
}

int main(int argc, char ** argv) {
    const int n_nodes = argc > 1 ? atoi(argv[1]) : 32; // read once per process
    llama_log_set([](ggml_log_level l, const char * t, void *) {
        if (l >= GGML_LOG_LEVEL_ERROR && l != GGML_LOG_LEVEL_CONT) {
            fputs(t, stderr);
        }
    }, nullptr);

    ggml_backend_load_all();

    setenv("LLAMA_SPEC_TREE_N",     std::to_string(n_nodes).c_str(), 1);
    setenv("LLAMA_SPEC_TREE_DEPTH", "15",    1);
    setenv("LLAMA_SPEC_TREE_GROW",  "0,0,0", 1);

    const std::string base     = "test-dflash2-tree-rows-" + std::to_string(n_nodes);
    const std::string tgt_path = base + "-tgt.gguf";
    const std::string dft_path = base + "-dft.gguf";
    CHECK(write_target (tgt_path, 64, 64));
    CHECK(write_drafter(dft_path, 64, 64));

    const auto ref   = run_tree_draft(tgt_path, dft_path, /*n_max=*/ 15, /*dft_n_batch=*/ 68, false);
    const auto cold  = run_tree_draft(tgt_path, dft_path, /*n_max=*/  7, /*dft_n_batch=*/ 68, false);
    const auto many  = run_tree_draft(tgt_path, dft_path, /*n_max=*/  7, /*dft_n_batch=*/ 68, true);  // after a round of two chats
    const auto above = run_tree_draft(tgt_path, dft_path, /*n_max=*/ 31, /*dft_n_batch=*/ 68, false); // more than the block of 16 has
    const auto b12   = run_tree_draft(tgt_path, dft_path, /*n_max=*/  7, /*dft_n_batch=*/ 12, false); // a draft batch below the block: rows
    const auto b8    = run_tree_draft(tgt_path, dft_path, /*n_max=*/  7, /*dft_n_batch=*/  8, false); // from 12 or 8 on are outside its buffer
    // (a shorter block is another input for the drafter, so those two trees differ from the others)

    // linear drafts read only the rows they wrote, with a fixed length and with one that the drafter's own chance ends
    llama_tokens lin[2][2];
    for (int cut = 0; cut < 2; ++cut) {
        if (cut) {
            setenv("LLAMA_DFLASH2_P_CUM", "2:1e-6,7:0.8", 1);
        }
        for (int after = 0; after < 2; ++after) {
            run_tree_draft(tgt_path, dft_path, /*n_max=*/ 7, /*dft_n_batch=*/ 68, after != 0, &lin[cut][after]);
        }
        printf("%-28s %d tokens, the same after two chats: %s\n", cut ? "linear, 2 or 7 drafts" : "linear, 7 drafts",
                (int) lin[cut][0].size(), lin[cut][0] == lin[cut][1] ? "yes" : "NO");
    }

    std::remove(tgt_path.c_str());
    std::remove(dft_path.c_str());

    report("n_max 15",                  ref,   ref);
    report("n_max 7",                   cold,  ref);
    report("n_max 7, after two chats",  many,  ref);
    report("n_max 31",                  above, ref);
    report("n_max 7, draft batch 12",   b12,   ref);
    report("n_max 7, draft batch 8",    b8,    ref);
    fflush(stdout);

    CHECK((int) ref.nodes.size() == n_nodes && (n_nodes < 32 || tree_max_depth(ref) > 7));
    CHECK(trees_equal(cold,  ref));
    CHECK(trees_equal(many,  ref));
    CHECK(trees_equal(above, ref));
    CHECK(tree_max_depth(b12) <= 11 && tree_q_ids_unique(b12));
    CHECK(tree_max_depth(b8)  <=  7 && tree_q_ids_unique(b8));
    CHECK(lin[0][0].size() == 7 && lin[0][0] == lin[0][1]);
    CHECK(lin[1][0].size() >= 2 && lin[1][0] == lin[1][1]);
    return 0;
}
