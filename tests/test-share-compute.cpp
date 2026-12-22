// a draft context allocates its graphs in the compute buffers of its target (see llama_context::sched_shared_parent)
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

#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

static int g_n_group = 0; // layer-major groups that grew the compute buffers

static void log_cb(ggml_log_level level, const char * text, void *) {
    double a = 0.0;
    double b = 0.0;
    const char * s = strstr(text, "decode_layer_major: compute buffers ");
    if (s != nullptr && sscanf(s, "decode_layer_major: compute buffers %lf -> %lf MiB", &a, &b) == 2 && b > a) {
        g_n_group++;
    }
    if (level >= GGML_LOG_LEVEL_ERROR || getenv("LLAMA_TEST_VERBOSE") != nullptr) {
        fputs(text, stderr);
    }
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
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

static bool decode(llama_context * ctx, int pos, int n) {
    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i]     = (pos + i)*31 % N_VOCAB;
        batch.pos[i]       = pos + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = i == n - 1;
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

// the draft has a scheduler for its token batches and one for the batches of target features, both share the buffers of the target
static bool check_graph_kinds() {
    const char * name = "every graph kind of a draft shares";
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
    auto shares = [&](int i) {
        return std::any_of(bufs[i].begin(), bufs[i].end(), [&](ggml_backend_buffer_t b) { return bufs[0].count(b) > 0; });
    };
    return report(name, shares(1) && shares(2), "tokens " + std::to_string(shares(1)) + ", features " + std::to_string(shares(2)));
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
    static std::string endpoint;
    endpoint = "127.0.0.1:" + std::to_string(20000 + getpid() % 20000);
    static ggml_backend_dev_t devs[1];
    devs[0] = cpu;
    std::thread([start]() { start(endpoint.c_str(), nullptr, 2, 1, devs); }).detach();
    std::this_thread::sleep_for(std::chrono::seconds(2));
    ggml_backend_reg_t server = add(endpoint.c_str());
    return server != nullptr && ggml_backend_reg_dev_count(server) > 0 ? ggml_backend_reg_dev_get(server, 0) : nullptr;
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

static bool check_draft_logits() {
    ggml_backend_dev_t dev = rpc_device();
    if (dev == nullptr) {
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

    std::vector<float> ref;
    std::vector<float> out;
    size_t lent = 0;
    if (!draft_logits(model.get(), BETWEEN_NOTHING, ref, lent)) {
        return report("draft logits", false, "the reference run failed");
    }
    bool ok = draft_logits(model.get(), BETWEEN_LEND, out, lent) && out == ref && lent == 0;
    bool res = report("the target does not lend its own buffers to itself", ok, std::to_string(lent) + " bytes lent, draft logits " + (out == ref ? "kept" : "LOST"));

    out.clear();
    g_n_group = 0;
    ok = draft_logits(model.get(), BETWEEN_PROMPT, out, lent) && out == ref && g_n_group > 0;
    res &= report("draft logits after a layer-major prompt", ok, std::to_string(g_n_group) + " groups grew the buffers, draft logits " + (out == ref ? "kept" : "LOST"));
    return res;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    // read once per process: device logits rows on a device that is not CUDA, and layer-major groups of small ubatches
    set_env("LLAMA_LOGITS_TOPK",              "1");
    set_env("LLAMA_MOE_LAYER_MAJOR",          "1");
    set_env("LLAMA_MOE_LAYER_MAJOR_LOG",      "1");
    set_env("GGML_SCHED_PREFETCH_EXPERTS",    "1");
    set_env("GGML_SCHED_PREFETCH_MIN_BATCH",  "33");

    llama_log_set(log_cb, nullptr);
    ggml_backend_load_all();
    llama_backend_init();

    bool ok = check_graph_kinds();
    ok &= check_draft_logits();

    printf("%s\n", ok ? "OK" : "FAIL");
    fflush(stdout);
    // the RPC server thread has no stop
    std::_Exit(ok ? 0 : 1);
}
