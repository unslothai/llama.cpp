// SPDX-License-Identifier: AGPL-3.0-only
// An NVFP4 token embedding comes with a scalar 'token_embd.scale': the rows of the lookup are multiplied by it. The model must
// load and give the logits of the same model with the scaled F32 rows, with its own output matrix (bitwise) and with the
// embedding as output matrix (up to the rounding of the NVFP4 product). The rows that llama_model_get_tok_embd returns are scaled too.

#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const int   n_embd  = 64;
static const int   n_vocab = 32;
static const float scale   = 0.00106957f;

static std::vector<float> random_data(int64_t n, unsigned int seed, float stddev) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, stddev);
    std::vector<float> data(n);
    for (auto & x : data) {
        x = dist(gen);
    }
    return data;
}

// the unscaled rows of the table, as NVFP4 stores them
static void make_table(std::vector<uint8_t> & quantized, std::vector<float> & rows) {
    const auto src = random_data(n_embd*n_vocab, 1, 100.0f);
    quantized.resize(ggml_row_size(GGML_TYPE_NVFP4, n_embd)*n_vocab);
    ggml_quantize_chunk(GGML_TYPE_NVFP4, src.data(), quantized.data(), 0, n_vocab, n_embd, nullptr);
    rows.resize(n_embd*n_vocab);
    ggml_get_type_traits(GGML_TYPE_NVFP4)->to_float(quantized.data(), rows.data(), n_embd*n_vocab);
}

static bool write_model(const char * path, bool nvfp4, bool tied) {
    ggml_context_ptr ctx(ggml_init({ 4u*1024*1024, nullptr, false }));
    gguf_context_ptr g(gguf_init_empty());
    gguf_set_val_str(g.get(), "general.architecture",                   "llama");
    gguf_set_val_u32(g.get(), "llama.context_length",                   128);
    gguf_set_val_u32(g.get(), "llama.embedding_length",                 n_embd);
    gguf_set_val_u32(g.get(), "llama.feed_forward_length",              n_embd);
    gguf_set_val_u32(g.get(), "llama.block_count",                      1);
    gguf_set_val_u32(g.get(), "llama.attention.head_count",             2);
    gguf_set_val_f32(g.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(g.get(), "llama.vocab_size",                       n_vocab);
    gguf_set_val_str(g.get(), "tokenizer.ggml.model",                   "no_vocab");

    unsigned int seed = 2;
    const auto add = [&](const char * name, int64_t ne0, int64_t ne1, float stddev) {
        ggml_tensor * t = ne1 > 0 ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, ne1) : ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        const auto data = random_data(ggml_nelements(t), seed++, stddev);
        memcpy(t->data, data.data(), ggml_nbytes(t));
        gguf_add_tensor(g.get(), t);
    };

    std::vector<uint8_t> quantized;
    std::vector<float>   rows;
    make_table(quantized, rows);
    ggml_tensor * embd = ggml_new_tensor_2d(ctx.get(), nvfp4 ? GGML_TYPE_NVFP4 : GGML_TYPE_F32, n_embd, n_vocab);
    ggml_set_name(embd, "token_embd.weight");
    if (nvfp4) {
        memcpy(embd->data, quantized.data(), quantized.size());
        ggml_tensor * s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        ggml_set_name(s, "token_embd.scale");
        memcpy(s->data, &scale, sizeof(scale));
        gguf_add_tensor(g.get(), s);
    } else {
        for (auto & x : rows) {
            x *= scale;
        }
        memcpy(embd->data, rows.data(), ggml_nbytes(embd));
    }
    gguf_add_tensor(g.get(), embd);

    add("output_norm.weight", n_embd, 0, 1.0f);
    if (!tied) {
        add("output.weight", n_embd, n_vocab, 0.1f);
    }
    for (const char * name : { "attn_norm", "ffn_norm" }) {
        add((std::string("blk.0.") + name + ".weight").c_str(), n_embd, 0, 1.0f);
    }
    for (const char * name : { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_down", "ffn_up" }) {
        add((std::string("blk.0.") + name + ".weight").c_str(), n_embd, n_embd, 0.1f);
    }
    return gguf_write_to_file(g.get(), path, false);
}

struct result {
    std::vector<float> logits;
    std::vector<float> rows; // llama_model_get_tok_embd
};

static bool run(const char * path, result & res) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(path, mp));
    if (!model) {
        return false;
    }
    res.rows.resize(llama_model_get_tok_embd(model.get(), nullptr));
    if (res.rows.size() != (size_t) n_embd*n_vocab || llama_model_get_tok_embd(model.get(), res.rows.data()) != res.rows.size()) {
        return false;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 64;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!ctx) {
        return false;
    }
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    const int n_tokens = 20;
    for (llama_pos pos = 0; pos < n_tokens; pos++) {
        llama_batch_ext_add_token(batch.get(), 0, pos*7 % n_vocab);
        llama_batch_ext_set_pos(batch.get(), pos, &pos);
    }
    llama_batch_ext_set_output_logits(batch.get(), n_tokens - 1, true);
    if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        return false;
    }
    const float * l = llama_get_logits_ith(ctx.get(), -1);
    res.logits.assign(l, l + n_vocab);
    return true;
}

// squared error over the squared reference
static double nmse(const std::vector<float> & a, const std::vector<float> & ref) {
    double err = 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        err += std::pow((double) a[i] - ref[i], 2);
        sum += std::pow((double) ref[i], 2);
    }
    return sum > 0.0 && std::isfinite(err) ? err/sum : INFINITY;
}

int main() {
    llama_backend_init();
    int n_fail = 0;
    for (const bool tied : { false, true }) {
        const std::string name = std::string("test-nvfp4-token-embd-") + (tied ? "tied" : "own") + "-";
        const std::string f_ref = name + "f32.gguf";
        const std::string f_nv  = name + "nvfp4.gguf";
        if (!write_model(f_ref.c_str(), false, tied) || !write_model(f_nv.c_str(), true, tied)) {
            printf("FAIL: the test files were not written\n");
            return 1;
        }
        result ref;
        result nv;
        const bool ok_ref = run(f_ref.c_str(), ref);
        const bool ok_nv  = run(f_nv.c_str(),  nv);
        std::remove(f_ref.c_str());
        std::remove(f_nv.c_str());
        if (!ok_ref || !ok_nv) {
            printf("FAIL %s: the %s model does not run\n", tied ? "tied output" : "own output", ok_ref ? "NVFP4" : "F32");
            n_fail++;
            continue;
        }
        const double e_logits = nmse(nv.logits, ref.logits);
        const double e_rows   = nmse(nv.rows,   ref.rows);
        const bool ok = e_rows == 0.0 && e_logits <= (tied ? 1e-3 : 0.0);
        printf("%s %s: logits differ by %.1e, embedding rows by %.1e\n", ok ? "OK" : "FAIL", tied ? "tied output" : "own output", e_logits, e_rows);
        n_fail += !ok;
    }
    llama_backend_free();
    return n_fail == 0 ? 0 : 1;
}
