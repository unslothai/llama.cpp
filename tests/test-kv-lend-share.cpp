// KV-tail lending (LLAMA_KV_LEND) and the compute buffers that a draft context shares with its target exclude each other:
// the lent bytes are measured as if each context had its own buffers (see "KV-tail lending" in llama-context.cpp)
//
// CPU only: LLAMA_KV_LEND_ANY_DEVICE=1 lends without a GPU and without a MoE cache

#include "ggml.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

static int g_n_on    = 0; // contexts that lend
static int g_n_grow  = 0; // growths of a lent KV
static int g_n_share = 0; // contexts that allocate in the compute buffers of their parent

static void log_cb(ggml_log_level level, const char * text, void *) {
    g_n_on    += strstr(text, "KV lend: on") != nullptr;
    g_n_grow  += strstr(text, "KV lend: growth") != nullptr;
    g_n_share += strstr(text, "sharing the compute buffers") != nullptr;
    if (level >= GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    if (*value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static void set_tensor(ggml_tensor * t, void *) {
    std::mt19937 gen(std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(0.0f, 0.1f);
    std::vector<float> data(ggml_nelements(t));
    for (auto & x : data) {
        x = dist(gen);
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<uint8_t> q(ggml_nbytes(t));
        ggml_quantize_chunk(t->type, data.data(), q.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
        ggml_backend_tensor_set(t, q.data(), 0, q.size());
    }
}

static gguf_context_ptr model_meta() {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture",                   "llama");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model",                   "none");
    gguf_set_val_u32(meta.get(), "llama.vocab_size",                       128);
    gguf_set_val_u32(meta.get(), "llama.context_length",                   2048);
    gguf_set_val_u32(meta.get(), "llama.embedding_length",                 64);
    gguf_set_val_u32(meta.get(), "llama.feed_forward_length",              96);
    gguf_set_val_u32(meta.get(), "llama.block_count",                      2);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count",             4);
    gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(meta.get(), "llama.rope.dimension_count",             16);
    return meta;
}

static llama_context_params context_params() {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 2048;
    cp.n_batch         = 64;
    cp.n_ubatch        = 64;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.kv_unified      = true;
    return cp;
}

static bool decode(llama_context * ctx, int n_vocab, int pos, int n, std::vector<float> * out) {
    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i]     = (pos + i)*31 % n_vocab;
        batch.pos[i]       = pos + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = i == n - 1;
    }
    batch.n_tokens = n;
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    if (ok && out) {
        const float * l = llama_get_logits_ith(ctx, -1);
        out->insert(out->end(), l, l + n_vocab);
    }
    return ok;
}

struct run {
    bool ok        = false;
    bool shareable = false; // of the target
    int  n_on      = 0;
    int  n_grow    = 0;
    int  n_share   = 0;
    std::vector<float> logits; // of the target and the draft
};

// a target and a draft context take turns, past several growths of a lent KV
static run run_pair(llama_model * model, const char * lend, const char * share) {
    run r;
    const int on0 = g_n_on, grow0 = g_n_grow, share0 = g_n_share;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    set_env("LLAMA_SHARE_COMPUTE_BUFFERS", share);
    set_env("LLAMA_KV_LEND",               lend);
    set_env("LLAMA_KV_LEND_ANY_DEVICE",    *lend ? "1" : "");
    llama_context_ptr target(llama_init_from_model(model, context_params()));
    set_env("LLAMA_KV_LEND",               "");
    set_env("LLAMA_KV_LEND_ANY_DEVICE",    "");
    if (!target) {
        return r;
    }
    llama_context_params cp = context_params();
    cp.ctx_other = target.get();
    llama_context_ptr draft(llama_init_from_model(model, cp));
    r.shareable = llama_get_compute_shareable(target.get());
    set_env("LLAMA_SHARE_COMPUTE_BUFFERS", "");
    if (!draft) {
        return r;
    }
    r.ok = true;
    for (int pos = 0; r.ok && pos < 1600; pos += 64) {
        r.ok = decode(target.get(), n_vocab, pos, 64, &r.logits) && decode(draft.get(), n_vocab, pos, 64, &r.logits);
    }
    r.n_on    = g_n_on    - on0;
    r.n_grow  = g_n_grow  - grow0;
    r.n_share = g_n_share - share0;
    return r;
}

static bool check(const char * name, const run & r, const run & ref, bool lends, bool shares) {
    const bool same = r.logits == ref.logits;
    const bool ok   = r.ok && same && r.shareable == shares && (r.n_share > 0) == shares && r.n_on == (lends ? 1 : 0) && (r.n_grow >= 2) == lends;
    printf("%-34s %s: lending %d (%d growths), shareable %d, sharing contexts %d, logits %s\n", name, ok ? "OK" : "FAIL",
        r.n_on, r.n_grow, r.shareable, r.n_share, same ? "equal" : "DIFFER");
    return ok;
}

// what the memory fitting reads: a model without allocations
static bool check_fit(const char * name, const gguf_context * meta, const char * lend, const char * share, bool shares) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.no_alloc     = true;
    llama_model_ptr model(llama_model_init_from_user(const_cast<gguf_context *>(meta), set_tensor, nullptr, mp));
    if (!model) {
        printf("%-34s FAIL: no model\n", name);
        return false;
    }
    set_env("LLAMA_SHARE_COMPUTE_BUFFERS", share);
    set_env("LLAMA_KV_LEND",               lend);
    set_env("LLAMA_KV_LEND_ANY_DEVICE",    *lend ? "1" : "");
    llama_context_ptr ctx(llama_init_from_model(model.get(), context_params()));
    set_env("LLAMA_KV_LEND",               "");
    set_env("LLAMA_KV_LEND_ANY_DEVICE",    "");
    const bool shareable = ctx && llama_get_compute_shareable(ctx.get());
    set_env("LLAMA_SHARE_COMPUTE_BUFFERS", "");
    const bool ok = ctx && shareable == shares;
    printf("%-34s %s: shareable %d\n", name, ok ? "OK" : "FAIL", shareable);
    return ok;
}

int main() {
    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    gguf_context_ptr meta = model_meta();
    bool ok = true;
    {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        llama_model_ptr model(llama_model_init_from_user(meta.get(), set_tensor, nullptr, mp));
        if (!model) {
            fprintf(stderr, "failed to create the model\n");
            return 1;
        }
        const run ref = run_pair(model.get(), "", "0");
        ok &= check("neither",                  ref,                              ref, false, false);
        ok &= check("sharing",                  run_pair(model.get(), "",    ""),  ref, false, true);
        ok &= check("lending",                  run_pair(model.get(), "256", ""),  ref, true,  false);
        ok &= check("lending, sharing asked for", run_pair(model.get(), "256", "1"), ref, false, true);
        ok &= check("lending, sharing off",     run_pair(model.get(), "256", "0"), ref, true,  false);
    }
    ok &= check_fit("fit: sharing",                    meta.get(), "",    "",  true);
    ok &= check_fit("fit: lending",                    meta.get(), "256", "",  false);
    ok &= check_fit("fit: lending, sharing asked for", meta.get(), "256", "1", true);

    llama_backend_free();
    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
