// SPDX-License-Identifier: AGPL-3.0-only
// with LLAMA_SHARE_COMPUTE_BUFFERS=1 a draft context allocates its graphs in the compute buffers of its target
// (see llama_context::sched_shared_parent), by default each context has its own
//
// the draft logits checks need a device that counts as a GPU: an RPC server on the CPU, started in this process

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-rpc.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#ifdef __GLIBC__
#include <malloc.h>
#endif

#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

static int g_n_group = 0; // layer-major groups that grew the compute buffers
static int g_n_child = 0; // schedulers that share the buffers of a parent context
static int g_n_kv    = 0; // growths of a lent KV

static void log_cb(ggml_log_level level, const char * text, void *) {
    double a = 0.0;
    double b = 0.0;
    const char * s = strstr(text, "decode_layer_major: compute buffers ");
    if (s != nullptr && sscanf(s, "decode_layer_major: compute buffers %lf -> %lf MiB", &a, &b) == 2 && b > a) {
        g_n_group++;
    }
    g_n_child += strstr(text, "sharing the compute buffers of the parent context") != nullptr;
    g_n_kv    += strstr(text, "KV lend: growth ") != nullptr && strstr(text, "growth failed") == nullptr;
    if (level >= GGML_LOG_LEVEL_ERROR || getenv("LLAMA_TEST_VERBOSE") != nullptr) {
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

static std::vector<float> random_data(const std::string & name, int64_t n) {
    std::mt19937 gen(std::hash<std::string>{}(name));
    std::normal_distribution<float> dist(0.0f, 0.1f);
    std::vector<float> data(n);
    for (auto & x : data) {
        x = dist(gen);
    }
    return data;
}

static void set_tensor(ggml_tensor * t, void *) {
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    const std::vector<float> data = random_data(t->name, ggml_nelements(t));
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

static const int N_VOCAB = 128;
static const int N_EMBD  = 64;

static gguf_context_ptr llama_meta(bool moe) {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture",                   "llama");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model",                   "none");
    gguf_set_val_u32(meta.get(), "llama.vocab_size",                       N_VOCAB);
    gguf_set_val_u32(meta.get(), "llama.context_length",                   2048);
    gguf_set_val_u32(meta.get(), "llama.embedding_length",                 N_EMBD);
    gguf_set_val_u32(meta.get(), "llama.feed_forward_length",              96);
    gguf_set_val_u32(meta.get(), "llama.block_count",                      2);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count",             4);
    gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(meta.get(), "llama.rope.dimension_count",             16);
    if (moe) {
        gguf_set_val_u32(meta.get(), "llama.expert_count",      8);
        gguf_set_val_u32(meta.get(), "llama.expert_used_count", 2);
    }
    return meta;
}

static bool decode(llama_context * ctx, int pos, int n, bool output = true) {
    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i]     = (pos + i)*31 % N_VOCAB;
        batch.pos[i]       = pos + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = output && i == n - 1;
    }
    batch.n_tokens = n;
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    return ok;
}

static bool report(const char * name, bool ok, const std::string & what) {
    printf("%-52s %s: %s\n", name, ok ? "OK" : "FAIL", what.c_str());
    return ok;
}

// a DFlash draft of one layer with its own embeddings and head, it reads the input of layer 0 of the target
static llama_model_ptr dflash_model(const llama_model_params & mp) {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture",                    "dflash");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model",                    "none");
    gguf_set_val_u32(meta.get(), "dflash.vocab_size",                       N_VOCAB);
    gguf_set_val_u32(meta.get(), "dflash.context_length",                   2048);
    gguf_set_val_u32(meta.get(), "dflash.embedding_length",                 N_EMBD);
    gguf_set_val_u32(meta.get(), "dflash.feed_forward_length",              96);
    gguf_set_val_u32(meta.get(), "dflash.block_count",                      1);
    gguf_set_val_u32(meta.get(), "dflash.attention.head_count",             4);
    gguf_set_val_f32(meta.get(), "dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(meta.get(), "dflash.rope.dimension_count",             16);
    gguf_set_val_u32(meta.get(), "dflash.block_size",                       4);
    const int32_t layers[1] = { 0 };
    gguf_set_arr_data(meta.get(), "dflash.target_layers", GGUF_TYPE_INT32, layers, 1);

    ggml_context_ptr ctx(ggml_init({ 1u << 20, nullptr, false }));
    auto add = [&](const char * name, std::vector<int64_t> ne) {
        ggml_tensor * t = ggml_new_tensor(ctx.get(), GGML_TYPE_F32, (int) ne.size(), ne.data());
        ggml_set_name(t, name);
        const std::vector<float> data = random_data(name, ggml_nelements(t));
        memcpy(t->data, data.data(), ggml_nbytes(t));
        gguf_add_tensor(meta.get(), t);
    };
    add("token_embd.weight",        { N_EMBD, N_VOCAB });
    add("output.weight",            { N_EMBD, N_VOCAB });
    add("fc.weight",                { N_EMBD, N_EMBD });
    add("enc.output_norm.weight",   { N_EMBD });
    add("output_norm.weight",       { N_EMBD });
    add("blk.0.attn_norm.weight",   { N_EMBD });
    add("blk.0.attn_q.weight",      { N_EMBD, N_EMBD });
    add("blk.0.attn_k.weight",      { N_EMBD, N_EMBD });
    add("blk.0.attn_v.weight",      { N_EMBD, N_EMBD });
    add("blk.0.attn_output.weight", { N_EMBD, N_EMBD });
    add("blk.0.ffn_norm.weight",    { N_EMBD });
    add("blk.0.ffn_gate.weight",    { N_EMBD, 96 });
    add("blk.0.ffn_down.weight",    { 96, N_EMBD });
    add("blk.0.ffn_up.weight",      { N_EMBD, 96 });

    FILE * file = tmpfile();
    if (file == nullptr || !gguf_write_to_file_ptr(meta.get(), file, false)) {
        return nullptr;
    }
    rewind(file);
    llama_model_ptr model(llama_model_load_from_file_ptr(file, mp));
    fclose(file);
    return model;
}

// the buffers of the results a graph computes, views (of the KV cache) not counted
static bool collect_buffers(ggml_tensor * t, bool ask, void * user_data) {
    if (ask && t->view_src == nullptr && t->buffer != nullptr) {
        ((std::set<ggml_backend_buffer_t> *) user_data)->insert(t->buffer);
    }
    return false;
}

static size_t compute_size(const llama_context * ctx) {
    size_t res = 0;
    for (const auto & [buft, mb] : llama_get_memory_breakdown(ctx)) {
        res += mb.compute;
    }
    return res;
}

// what the memory fitting counts for the pair: contexts without allocations, the larger buffers if both can share, else both
static size_t compute_counted(const llama_model_params & mparams, llama_context_params cp, uint32_t n_ubatch_dft) {
    llama_model_params mp = mparams;
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    gguf_context_ptr meta = llama_meta(false);
    llama_model_ptr model_tgt(llama_model_init_from_user(meta.get(), set_tensor, nullptr, mp));
    llama_model_ptr model_dft = dflash_model(mp);
    llama_context_ptr target(model_tgt ? llama_init_from_model(model_tgt.get(), cp) : nullptr);
    cp.n_batch   = n_ubatch_dft;
    cp.n_ubatch  = n_ubatch_dft;
    cp.ctx_other = target.get();
    llama_context_ptr draft(target && model_dft ? llama_init_from_model(model_dft.get(), cp) : nullptr);
    if (!draft) {
        return 0;
    }
    const size_t a = compute_size(target.get());
    const size_t b = compute_size(draft.get());
    return llama_get_compute_shareable(target.get()) && llama_get_compute_shareable(draft.get()) ? std::max(a, b) : a + b;
}

// the draft has a scheduler for its token batches and one for the batches of target features: both use the buffers of the target
// (shared) or one set of buffers of the draft (default), and what is allocated in the end is what the fitting counts
static bool check_graph_kinds(bool shared) {
    const char * name = shared ? "=1: both graph kinds of a draft share" : "unset: the draft has one own buffer";
    set_env("LLAMA_SHARE_COMPUTE_BUFFERS", shared ? "1" : "");
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    gguf_context_ptr meta = llama_meta(false);
    llama_model_ptr model_tgt(llama_model_init_from_user(meta.get(), set_tensor, nullptr, mp));
    llama_model_ptr model_dft = dflash_model(mp);
    if (!model_tgt || !model_dft) {
        return report(name, false, "no model");
    }

    std::set<ggml_backend_buffer_t> bufs[3]; // target, draft tokens, draft features
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx             = 512;
    cp.n_batch           = 128;
    cp.n_ubatch          = 128;
    cp.n_threads         = 2;
    cp.n_threads_batch   = 2;
    cp.cb_eval           = collect_buffers;
    cp.cb_eval_user_data = &bufs[0];
    const size_t counted = compute_counted(mp, cp, 32);
    llama_context_ptr target(llama_init_from_model(model_tgt.get(), cp));
    cp.n_batch           = 32;
    cp.n_ubatch          = 32;
    cp.ctx_other         = target.get();
    std::set<ggml_backend_buffer_t> cur;
    cp.cb_eval_user_data = &cur;
    llama_context_ptr draft(target ? llama_init_from_model(model_dft.get(), cp) : nullptr);
    if (!draft) {
        return report(name, false, "no context");
    }

    llama_batch batch = llama_batch_init(8, N_EMBD, 1);
    batch.n_tokens = 8;
    std::fill(batch.embd, batch.embd + 8*N_EMBD, 0.5f);
    for (int i = 0; i < 8; i++) {
        batch.pos[i]       = i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = 0;
    }
    cur.clear();
    bool ok = llama_decode(draft.get(), batch) == 0;
    bufs[2] = cur;
    llama_batch_free(batch);
    cur.clear();
    ok = ok && decode(draft.get(), 8, 4);
    bufs[1] = cur;
    bufs[0].clear();
    ok = ok && decode(target.get(), 0, 16);
    if (!ok) {
        return report(name, false, "decode failed");
    }
    auto shares = [&](int i, int j) {
        return std::any_of(bufs[i].begin(), bufs[i].end(), [&](ggml_backend_buffer_t b) { return bufs[j].count(b) > 0; });
    };
    const size_t actual = compute_size(target.get()) + compute_size(draft.get());
    ok = shares(1, 0) == shared && shares(2, 0) == shared && shares(1, 2) && counted == actual && actual > 0;
    return report(name, ok, "in the target's buffer: tokens " + std::to_string(shares(1, 0)) + ", features " + std::to_string(shares(2, 0)) +
        "; one buffer for both: " + std::to_string(shares(1, 2)) + "; counted " + std::to_string(counted) + ", allocated " + std::to_string(actual) + " bytes");
}

// an RPC server of this process on the CPU device, nullptr if there is none
static ggml_backend_dev_t rpc_device() {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("RPC");
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (reg == nullptr || cpu == nullptr) {
        return nullptr;
    }
    auto start = (decltype(ggml_backend_rpc_start_server) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_start_server");
    auto add   = (decltype(ggml_backend_rpc_add_server) *)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_add_server");
    if (start == nullptr || add == nullptr) {
        return nullptr;
    }
    static ggml_backend_dev_t devs[1];
    devs[0] = cpu;
    // a port can be taken
    for (int i = 0; i < 8; i++) {
        const std::string endpoint = "127.0.0.1:" + std::to_string(20000 + (getpid() + i*1237) % 12000);
        std::thread([start, endpoint]() { start(endpoint.c_str(), nullptr, 2, 1, devs); }).detach();
        std::this_thread::sleep_for(std::chrono::seconds(1));
        ggml_backend_reg_t server = add(endpoint.c_str());
        if (server != nullptr && ggml_backend_reg_dev_count(server) > 0) {
            return ggml_backend_reg_dev_get(server, 0);
        }
    }
    return nullptr;
}

enum between {
    BETWEEN_NOTHING, // the draft logits are read right after the draft decode
    BETWEEN_LEND,    // the target first asks the idle contexts for their compute buffers, then decodes
    BETWEEN_PROMPT,  // the target first runs a prompt as a layer-major group
};

// the logits row of a draft decode that stays on the device, read after the target has used the shared buffers
static bool draft_logits(llama_model * model, between what, std::vector<float> & out, size_t & lent) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 2048;
    cp.n_batch         = 512;
    cp.n_ubatch        = 64;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.moe_cache_size  = 1536*1024;
    llama_context_ptr target(llama_init_from_model(model, cp));
    cp.moe_cache_size  = 0;
    cp.ctx_other       = target.get();
    llama_context_ptr draft(target ? llama_init_from_model(model, cp) : nullptr);
    if (!draft || !llama_get_compute_shareable(target.get()) || !llama_get_compute_shareable(draft.get()) || !llama_set_logits_topk(draft.get(), 40)) {
        return false;
    }
    if (!decode(target.get(), 0, 64) || !decode(draft.get(), 0, 64) || !decode(draft.get(), 64, 1)) {
        return false;
    }
    if (what == BETWEEN_LEND) {
        lent = llama_test_lend_idle(target.get());
        // what another allocation leaves in the memory
        ggml_backend_buffer_ptr junk(ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(llama_model_get_device(model, 0)), std::max<size_t>(lent, 1)));
        ggml_backend_buffer_clear(junk.get(), 0x3f);
        if (!decode(target.get(), 64, 1)) {
            return false;
        }
    }
    if (what == BETWEEN_PROMPT && (!decode(target.get(), 64, 512) || !decode(target.get(), 576, 1))) {
        return false;
    }
    const float * l = llama_get_logits_ith(draft.get(), -1);
    if (l == nullptr) {
        return false;
    }
    out.assign(l, l + N_VOCAB);
    return true;
}

// random steps of a target and its drafts: every logits row is read late, after other contexts used, grew or freed the compute
// buffers, and must equal the row that a run without sharing reads right after its decode
enum stress_op {
    OP_TARGET,       // a small batch of the target
    OP_PROMPT,       // a prompt with outputs: one ubatch or a layer-major group
    OP_PROMPT_OPEN,  // a prompt that goes on: no outputs, its MoE routing is read by the next small batch
    OP_DRAFT,        // a small batch of the draft
    OP_DRAFT_PROMPT, // a larger batch of the draft
    OP_FEATURES,     // target features into the DFlash draft
    OP_DFLASH,       // a small batch of the DFlash draft
    OP_READ,         // read the row a context still holds
    OP_LEND,         // the target frees the compute buffers of the idle contexts
    OP_LEND_OTHER,   // a context outside of the family does
    OP_SHIFT,        // K-shift of the target or the draft, outside of a decode
    OP_STATE,        // save, drop and restore the sequence of the target (a lent KV can grow)
    OP_RECREATE,     // the draft goes and comes back
    OP_COUNT,
};

static const char * const stress_names[OP_COUNT] = { "target", "prompt", "prompt-open", "draft", "draft-prompt", "features",
    "dflash", "read", "lend", "lend-other", "shift", "state", "recreate" };

struct stress_step {
    stress_op op;
    int       ctx; // 0 target, 1 draft, 2 DFlash draft
    int       n;
    int       how; // read: 0 row, 1 top-k, 2 part of a row
};

static std::vector<stress_step> stress_script(uint32_t seed, int n_steps, uint32_t mask) {
    std::mt19937 gen(seed);
    auto rnd = [&](int a, int b) { return a + (int) (gen() % (uint32_t) (b - a + 1)); };
    static const int weight[OP_COUNT] = { 20, 4, 6, 20, 4, 8, 8, 24, 4, 2, 4, 2, 1 };
    std::vector<stress_op> pick;
    for (int i = 0; i < OP_COUNT; i++) {
        if (mask & (1u << i)) {
            pick.insert(pick.end(), weight[i], (stress_op) i);
        }
    }
    std::vector<stress_step> steps;
    while ((int) steps.size() < n_steps) {
        stress_step s = { pick[gen() % pick.size()], 0, 1, rnd(0, 2) };
        switch (s.op) {
            case OP_TARGET:                                 s.n = rnd(1, 4);                  break;
            case OP_PROMPT: case OP_PROMPT_OPEN:            s.n = rnd(0, 1) ? 512 : rnd(40, 300); break;
            case OP_DRAFT:                    s.ctx = 1;    s.n = rnd(1, 4);                  break;
            case OP_DRAFT_PROMPT:             s.ctx = 1;    s.n = rnd(10, 200);               break;
            case OP_FEATURES:                 s.ctx = 2;    s.n = rnd(1, 48);                 break;
            case OP_DFLASH:                   s.ctx = 2;    s.n = 4;                          break;
            case OP_READ:                     s.ctx = rnd(0, 2);                              break;
            case OP_SHIFT:                    s.ctx = rnd(0, 1); s.n = rnd(1, 16);            break;
            default:                                                                          break;
        }
        steps.push_back(s);
    }
    return steps;
}

struct stress_models {
    llama_model * target;
    llama_model * dflash;
};

// lazy: rows are read by OP_READ, else right after the decode that made them (and nothing is lent)
static bool stress_run(const stress_models & models, const std::vector<stress_step> & steps, bool lazy, std::vector<std::vector<float>> & rows, int & n_read, int & n_bad, std::string & err) {
    static const int N_CTX = 2048;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = N_CTX;
    cp.n_batch         = 512;
    cp.n_ubatch        = 64;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    llama_context_ptr other(llama_init_from_model(models.target, cp));
    cp.moe_cache_size  = 1536*1024;
    llama_context_ptr target(llama_init_from_model(models.target, cp));
    cp.moe_cache_size  = 0;
    cp.ctx_other       = target.get();
    llama_context_ptr draft;
    llama_context_ptr dflash;
    auto create = [&]() {
        draft.reset(target ? llama_init_from_model(models.target, cp) : nullptr);
        dflash.reset(target ? llama_init_from_model(models.dflash, cp) : nullptr);
        return draft && dflash && llama_set_logits_topk(draft.get(), 40) && llama_set_logits_topk(dflash.get(), 40);
    };
    if (!other || !target || !create() || !llama_set_logits_topk(target.get(), 40)) {
        err = "no context";
        return false;
    }
    if (!decode(other.get(), 0, 64)) {
        err = "decode of the other context failed";
        return false;
    }

    int pos[3]  = { 0, 0, 0 };
    int held[3] = { -1, -1, -1 }; // the step whose row a context still holds
    rows.resize(steps.size());

    auto get = [&](int c, int how, std::vector<float> & out, std::vector<int> & idx) {
        llama_context * ctx = c == 0 ? target.get() : c == 1 ? draft.get() : dflash.get();
        out.clear();
        idx.clear();
        if (how == 1) {
            const llama_token * ids  = nullptr;
            const float       * vals = nullptr;
            const int k = llama_get_logits_topk_ith(ctx, -1, &ids, &vals);
            out.assign(vals, vals + k);
            idx.assign(ids, ids + k);
            if (k > 0) {
                return true;
            }
        }
        const float * l = llama_get_logits_ith(ctx, -1);
        if (l == nullptr) {
            return false;
        }
        out.assign(l, l + N_VOCAB);
        for (int i = 0; i < N_VOCAB; i++) {
            idx.push_back(i);
        }
        return true;
    };

    for (size_t i = 0; i < steps.size(); i++) {
        const auto & s = steps[i];
        llama_context * ctx = s.ctx == 0 ? target.get() : s.ctx == 1 ? draft.get() : dflash.get();
        if (getenv("LLAMA_TEST_STRESS_LOG") != nullptr) {
            fprintf(stderr, "step %zu: %s ctx %d n %d pos %d\n", i, stress_names[s.op], s.ctx, s.n, pos[s.ctx]);
        }
        const bool has_batch = s.op <= OP_DFLASH;
        if (has_batch && pos[s.ctx] + s.n > N_CTX - 64) {
            llama_memory_seq_rm(llama_get_memory(ctx), -1, -1, -1);
            pos[s.ctx] = 0;
        }
        bool ok = true;
        bool out = false;
        switch (s.op) {
            case OP_TARGET: case OP_PROMPT: case OP_DRAFT: case OP_DRAFT_PROMPT: case OP_DFLASH:
                ok  = decode(ctx, pos[s.ctx], s.n);
                out = true;
                break;
            case OP_PROMPT_OPEN:
                ok = decode(ctx, pos[s.ctx], s.n, false);
                break;
            case OP_FEATURES: {
                llama_batch batch = llama_batch_init(s.n, N_EMBD, 1);
                batch.n_tokens = s.n;
                for (int j = 0; j < s.n*N_EMBD; j++) {
                    batch.embd[j] = 0.01f*(float) ((j*7 + pos[s.ctx]) % 101) - 0.5f;
                }
                for (int j = 0; j < s.n; j++) {
                    batch.pos[j]       = pos[s.ctx] + j;
                    batch.n_seq_id[j]  = 1;
                    batch.seq_id[j][0] = 0;
                    batch.logits[j]    = 0;
                }
                ok = llama_decode(ctx, batch) == 0;
                llama_batch_free(batch);
            } break;
            case OP_READ:
                if (lazy && held[s.ctx] >= 0) {
                    std::vector<float> v;
                    std::vector<int>   idx;
                    ok = get(s.ctx, s.how, v, idx);
                    const auto & ref = rows[held[s.ctx]];
                    bool same = ok;
                    for (size_t j = 0; same && j < v.size(); j++) {
                        same = v[j] == ref[idx[j]];
                    }
                    n_read++;
                    if (!same) {
                        if (n_bad++ == 0) {
                            err = "step " + std::to_string(i) + ": the row of step " + std::to_string(held[s.ctx]) + " (" + stress_names[steps[held[s.ctx]].op] +
                                ") is not the reference, steps between:";
                            for (size_t j = held[s.ctx] + 1; j < i; j++) {
                                err += std::string(" ") + stress_names[steps[j].op];
                            }
                        }
                        ok = true;
                    }
                }
                break;
            case OP_LEND: case OP_LEND_OTHER:
                if (lazy) {
                    const size_t lent = llama_test_lend_idle(s.op == OP_LEND ? target.get() : other.get());
                    // what another allocation leaves in the memory
                    ggml_backend_buffer_ptr junk(ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(llama_model_get_device(models.target, 0)), std::max<size_t>(lent, 1)));
                    ggml_backend_buffer_clear(junk.get(), 0x3f);
                }
                break;
            case OP_SHIFT:
                if (pos[s.ctx] > s.n + 8) {
                    llama_memory_t mem = llama_get_memory(ctx);
                    llama_memory_seq_rm (mem, 0, 4, 4 + s.n);
                    llama_memory_seq_add(mem, 0, 4 + s.n, -1, -s.n);
                    ok = llama_memory_update(ctx) == 1;
                    pos[s.ctx] -= s.n;
                }
                break;
            case OP_STATE:
                if (pos[0] > 0) {
                    std::vector<uint8_t> state(llama_state_seq_get_size(ctx, 0));
                    ok = llama_state_seq_get_data(ctx, state.data(), state.size(), 0) == state.size();
                    llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
                    ok = ok && llama_state_seq_set_data(ctx, state.data(), state.size(), 0) > 0;
                }
                break;
            case OP_RECREATE:
                draft.reset();
                dflash.reset();
                ok = create();
                pos[1]  = pos[2]  = 0;
                held[1] = held[2] = -1;
                break;
            case OP_COUNT:
                break;
        }
        if (!ok) {
            err = "step " + std::to_string(i) + ": " + stress_names[s.op] + " failed";
            return false;
        }
        if (has_batch) {
            pos[s.ctx] += s.n;
            held[s.ctx] = out ? (int) i : -1;
            if (out && !lazy) {
                std::vector<int> idx;
                if (!get(s.ctx, 0, rows[i], idx)) {
                    err = "no logits";
                    return false;
                }
            }
        }
    }
    return true;
}

static bool check_stress(const stress_models & models) {
    const char * env_steps = getenv("LLAMA_TEST_STRESS_STEPS");
    const char * env_seed  = getenv("LLAMA_TEST_STRESS_SEED");
    const char * env_ops   = getenv("LLAMA_TEST_STRESS_OPS");  // bit mask of stress_op
    const char * env_mode  = getenv("LLAMA_TEST_STRESS_MODE"); // one of the modes below
    const int n_steps = env_steps ? atoi(env_steps) : 600;
    const std::vector<stress_step> steps = stress_script(env_seed ? atoi(env_seed) : 5, n_steps, env_ops ? strtoul(env_ops, nullptr, 0) : ~0u);

    std::vector<std::vector<float>> rows;
    std::string err;
    int n_read = 0;
    int n_bad  = 0;
    set_env("LLAMA_KV_LEND", "0");
    set_env("LLAMA_SHARE_COMPUTE_BUFFERS", "0");
    if (!stress_run(models, steps, false, rows, n_read, n_bad, err)) {
        return report("random steps, reference", false, err);
    }

    static const struct {
        const char * name;
        const char * share;
        const char * kv_lend;
    } modes[] = { { "shared buffers", "1", "0" }, { "own buffers", "", "0" }, { "own buffers, lent KV", "", "256" } };
    bool res = true;
    for (int m = 0; m < 3; m++) {
        if (env_mode != nullptr && atoi(env_mode) != m) {
            continue;
        }
        set_env("LLAMA_SHARE_COMPUTE_BUFFERS", modes[m].share);
        set_env("LLAMA_KV_LEND", modes[m].kv_lend);
        g_n_child = g_n_kv = g_n_group = n_read = n_bad = 0;
        err.clear();
        bool ok = stress_run(models, steps, true, rows, n_read, n_bad, err) && n_bad == 0 && n_read > 0;
        ok = ok && (m == 0) == (g_n_child > 0) && (m == 2) == (g_n_kv > 0);
        res &= report((std::string("random steps, ") + modes[m].name).c_str(), ok, std::to_string(n_steps) + " steps, " + std::to_string(n_read) + " rows read, " +
            std::to_string(n_bad) + " wrong, " + std::to_string(g_n_child) + " shared schedulers, " + std::to_string(g_n_group) + " grown groups, " +
            std::to_string(g_n_kv) + " KV growths " + err);
    }
    set_env("LLAMA_KV_LEND", "0");
    return res;
}

// a context outside of the family asks for memory while the target computes: the draft is idle, but its buffers are the ones of the target
struct lend_ask {
    llama_context * other = nullptr;
    int64_t lent = -1;
};

static bool ask_while_computing(ggml_tensor *, bool, void * data) {
    lend_ask & a = *(lend_ask *) data;
    if (a.other != nullptr && a.lent < 0) {
        std::thread([&a]() { a.lent = (int64_t) llama_test_lend_idle(a.other); }).join();
    }
    return false;
}

static bool check_lend_busy(llama_model * model) {
    std::vector<float> rows[2];
    int64_t busy = -1;
    int64_t idle = -1;
    for (int k = 0; k < 2; k++) {
        lend_ask a;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 512; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_threads = 2; cp.n_threads_batch = 2;
        cp.cb_eval           = ask_while_computing;
        cp.cb_eval_user_data = &a;
        llama_context_ptr target(llama_init_from_model(model, cp));
        cp.cb_eval   = nullptr;
        cp.ctx_other = target.get();
        const int n_child = g_n_child;
        llama_context_ptr draft(target ? llama_init_from_model(model, cp) : nullptr);
        cp.ctx_other = nullptr;
        llama_context_ptr other(llama_init_from_model(model, cp));
        if (!draft || !other || g_n_child == n_child || !decode(target.get(), 0, 64) || !decode(draft.get(), 0, 64)) {
            return report("a busy target keeps its buffers", false, "no contexts that share");
        }
        a.other = k == 1 ? other.get() : nullptr;
        if (!decode(target.get(), 64, 32)) {
            return report("a busy target keeps its buffers", false, "the decode failed");
        }
        const float * l = llama_get_logits_ith(target.get(), -1);
        rows[k].assign(l, l + N_VOCAB);
        if (k == 1) {
            busy = a.lent;
            idle = (int64_t) llama_test_lend_idle(other.get());
        }
    }
    return report("a busy target keeps its buffers", busy == 0 && idle > 0 && rows[0] == rows[1], std::to_string(busy) + " bytes lent while it computes, " +
        std::to_string(idle) + " when it is idle, logits " + (rows[0] == rows[1] ? "kept" : "LOST"));
}

static bool check_draft_logits() {
    ggml_backend_dev_t dev = rpc_device();
    if (dev == nullptr) {
        if (ggml_backend_reg_by_name("RPC") != nullptr) {
            return report("draft logits", false, "the RPC server did not start");
        }
        printf("draft logits: skipped, no RPC backend\n");
        return true;
    }
    ggml_backend_dev_t devs[] = { dev, nullptr };
    const llama_model_tensor_buft_override overrides[] = { { "ffn_(gate|down|up)_exps", ggml_backend_cpu_buffer_type() }, { nullptr, nullptr } };
    llama_model_params mp = llama_model_default_params();
    mp.devices               = devs;
    mp.n_gpu_layers          = 99;
    mp.tensor_buft_overrides = overrides;
    gguf_context_ptr meta = llama_meta(true);
    llama_model_ptr model(llama_model_init_from_user(meta.get(), set_tensor, nullptr, mp));
    if (!model) {
        return report("draft logits", false, "no model");
    }

    if (getenv("LLAMA_TEST_STRESS_ONLY") != nullptr) {
        llama_model_ptr dflash = dflash_model(mp);
        return dflash ? check_stress({ model.get(), dflash.get() }) : report("random steps", false, "no model");
    }

    std::vector<float> ref;
    std::vector<float> out;
    size_t lent = 0;
    set_env("LLAMA_SHARE_COMPUTE_BUFFERS", "1");
    if (!draft_logits(model.get(), BETWEEN_NOTHING, ref, lent)) {
        return report("draft logits", false, "the reference run failed");
    }
    bool ok = draft_logits(model.get(), BETWEEN_LEND, out, lent) && out == ref && lent == 0;
    bool res = report("the target does not lend its own buffers to itself", ok, std::to_string(lent) + " bytes lent, draft logits " + (out == ref ? "kept" : "LOST"));

    out.clear();
    g_n_group = 0;
    ok = draft_logits(model.get(), BETWEEN_PROMPT, out, lent) && out == ref && g_n_group > 0;
    res &= report("draft logits after a layer-major prompt", ok, std::to_string(g_n_group) + " groups grew the buffers, draft logits " + (out == ref ? "kept" : "LOST"));

    res &= check_lend_busy(model.get());

    llama_model_ptr dflash = dflash_model(mp);
    res &= dflash ? check_stress({ model.get(), dflash.get() }) : report("random steps", false, "no model");
    return res;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
#ifdef __GLIBC__
    mallopt(M_PERTURB, 0xa5); // freed memory is filled
#endif
    // read once per process: device logits rows on a device that is not CUDA, and layer-major groups of small ubatches
    set_env("LLAMA_LOGITS_TOPK",              "1");
    set_env("LLAMA_MOE_LAYER_MAJOR",          "1");
    set_env("LLAMA_MOE_LAYER_MAJOR_LOG",      "1");
    set_env("GGML_SCHED_PREFETCH_EXPERTS",    "1");
    set_env("GGML_SCHED_PREFETCH_MIN_BATCH",  "33");

    llama_log_set(log_cb, nullptr);
    ggml_backend_load_all();
    llama_backend_init();

    bool ok = getenv("LLAMA_TEST_STRESS_ONLY") != nullptr || (int(check_graph_kinds(true)) & int(check_graph_kinds(false)));
    ok &= check_draft_logits();

    printf("%s\n", ok ? "OK" : "FAIL");
    fflush(stdout);
    // the RPC server thread has no stop
    std::_Exit(ok ? 0 : 1);
}
