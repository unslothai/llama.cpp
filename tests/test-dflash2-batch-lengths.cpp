// SPDX-License-Identifier: AGPL-3.0-only
// Two chats of one server draft with DFlash2 and --spec-draft-adaptive. The adaptive length is chosen per chat, but the graph of the
// drafter splits the batch into equal blocks. Chats with 2 and 5 tokens (3 + 6 rows) ended the server at "n_tokens % n_blocks == 0",
// chats with 3 and 5 tokens (4 + 6 rows) got blocks of 5 rows that held rows of both.
// A tiny random drafter is written here; -m is the tiny random target of test-speculative-rejection-sampling.

#include "arg.h"
#include "common.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "log.h"
#include "speculative.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

static int n_fail = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); n_fail++; } } while (0)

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
    gguf_set_val_u32(g, "dflash.block_size",                       8);
    gguf_set_val_u32(g, "dflash.conv_kernel_size",                 kernel);
    gguf_set_val_u32(g, "dflash.conv_group_size",                  group);
    gguf_set_val_u32(g, "dflash.selector_rank",                    rank);
    gguf_set_val_u32(g, "dflash.selector_top_k",                   top_k);
    const int32_t layers[] = { 1 };
    gguf_set_arr_data(g, "dflash.target_layers", GGUF_TYPE_INT32, layers, 1);

    std::vector<std::string>  tokens;
    std::vector<const char *> names;
    for (int64_t i = 0; i < n_vocab; ++i) {
        tokens.push_back("tok_" + std::to_string(i));
    }
    for (const auto & t : tokens) {
        names.push_back(t.c_str());
    }
    const std::vector<float> scores(n_vocab, 0.0f);
    gguf_set_val_str (g, "tokenizer.ggml.model",         "test");
    gguf_set_arr_str (g, "tokenizer.ggml.tokens",        names.data(), names.size());
    gguf_set_arr_data(g, "tokenizer.ggml.scores",        GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_val_u32 (g, "tokenizer.ggml.mask_token_id", n_vocab - 1);

    ggml_context_ptr ctx(ggml_init({ (size_t) 64*1024*1024, nullptr, false }));
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 0.1f);
    auto add = [&](const char * name, int64_t a, int64_t b = 1, int64_t c = 1) {
        ggml_tensor * t = c > 1 ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, a, b, c) :
                          b > 1 ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, a, b) : ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, a);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *) t->data)[i] = (b == 1 ? 1.0f : 0.0f) + dist(rng); // the vectors are norms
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

struct chats {
    common_speculative * spec;
    llama_context      * ctx_dft;
    llama_tokens         prompt = llama_tokens(16, 5);
    llama_tokens         drafts[2] = {};

    // one drafting round of the chats in use, the way the server runs it: the rows of the block leave the K/V cache afterwards
    void draft(bool a, bool b) {
        const bool use[2] = { a, b };
        for (int s = 0; s < 2; ++s) {
            drafts[s].clear();
            auto & dp  = common_speculative_get_draft_params(spec, s);
            dp.drafting = use[s];
            dp.pos0     = (llama_pos) prompt.size();
            dp.id_last  = 11 + 6*s;
            dp.prompt   = &prompt;
            dp.result   = &drafts[s];
        }
        common_speculative_draft(spec);
        for (int s = 0; s < 2; ++s) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), s, (llama_pos) prompt.size(), -1);
        }
    }
};

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    params.n_ctx        = 256;
    params.n_parallel   = 2;
    params.kv_unified   = true;
    params.warmup       = false;
    params.n_gpu_layers = 0;

    auto init = common_init_from_params(params);
    llama_model   * model_tgt = init->model();
    llama_context * ctx_tgt   = init->context();
    if (!model_tgt || !ctx_tgt) {
        fprintf(stderr, "no target\n");
        return 1;
    }

    const std::string path = "test-dflash2-batch-lengths.gguf";
    if (!write_drafter(path, llama_model_n_embd(model_tgt), llama_vocab_n_tokens(llama_model_get_vocab(model_tgt)))) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        return 1;
    }

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model_ptr model_dft(llama_model_load_from_file(path.c_str(), mparams));
    if (!model_dft) {
        fprintf(stderr, "the drafter does not load\n");
        return 1;
    }
    auto cparams = llama_context_default_params();
    cparams.n_ctx      = 256;
    cparams.n_seq_max  = 2;
    cparams.kv_unified = true;
    cparams.ctx_other  = ctx_tgt;
    llama_context_ptr ctx_dft(llama_init_from_model(model_dft.get(), cparams));
    if (!ctx_dft) {
        fprintf(stderr, "no drafter context\n");
        return 1;
    }

    params.speculative.types          = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
    params.speculative.draft.ctx_tgt  = ctx_tgt;
    params.speculative.draft.ctx_dft  = ctx_dft.get();
    params.speculative.draft.n_max    = 5;
    params.speculative.draft.adaptive = true;
    common_speculative * spec = common_speculative_init(params.speculative, 2);
    if (!spec) {
        fprintf(stderr, "no speculative context\n");
        return 1;
    }

    chats c { spec, ctx_dft.get() };
    for (int s = 0; s < 2; ++s) {
        common_speculative_begin(spec, s, c.prompt);
    }

    // both chats start with 5 tokens
    c.draft(true, true);
    CHECK(c.drafts[0].size() == 5 && c.drafts[1].size() == 5);
    const llama_tokens first[2] = { c.drafts[0], c.drafts[1] };

    // the target takes everything from chat 1, which stays at 5 tokens, and little from chat 0, which goes down to 3 and then to 2.
    // Same place, same text: a shorter draft is the start of the long one, and the long one stays what it was
    bool seen_3 = false;
    for (int i = 0; i < 80 && c.drafts[0].size() != 2; ++i) {
        common_speculative_accept(spec, 0, seen_3 ? 0 : 1 + i % 2);
        common_speculative_accept(spec, 1, (uint16_t) c.drafts[1].size());
        c.draft(true, true);
        const size_t n = c.drafts[0].size();
        fprintf(stderr, "round %2d: %zu and %zu tokens\n", i, n, c.drafts[1].size());
        seen_3 = seen_3 || n == 3;
        CHECK(n >= 2 && n <= 5 && c.drafts[0] == llama_tokens(first[0].begin(), first[0].begin() + std::min<size_t>(n, 5)));
        CHECK(c.drafts[1] == first[1]);
    }
    CHECK(seen_3 && c.drafts[0].size() == 2);

    // alone in the batch chat 0 drafts its 2 tokens as before
    c.draft(true, false);
    CHECK(c.drafts[0].size() == 2 && c.drafts[1].empty());

    common_speculative_free(spec);
    std::remove(path.c_str());
    fprintf(stderr, "%s\n", n_fail == 0 ? "OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
