// SPDX-License-Identifier: AGPL-3.0-only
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

static bool decode(llama_context * ctx, int n_vocab, int pos, int n, std::vector<float> * out, llama_seq_id seq = 0) {
    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i]     = (pos + i)*31 % n_vocab;
        batch.pos[i]       = pos + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seq;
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

// LLAMA_SHARE_COMPUTE_BUFFERS of a check. "": the check asks for the sharing (1), with lending the variable is not set. "unset": not set
static const char * share_value(const char * lend, const char * share) {
    if (strcmp(share, "unset") == 0) {
        return "";
    }
    return *share == '\0' && *lend == '\0' ? "1" : share;
}

// a target and a draft context take turns, past several growths of a lent KV
static run run_pair(llama_model * model, const char * lend, const char * share) {
    run r;
    const int on0 = g_n_on, grow0 = g_n_grow, share0 = g_n_share;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    share = share_value(lend, share);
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

// Gemma 4 and its assistant: the draft has no KV of its own, it reads the cells of its target, so every growth has to give it the new ones
static gguf_context_ptr gemma4_meta(bool assistant, uint32_t n_swa = 64) {
    gguf_context_ptr meta(gguf_init_empty());
    const std::string arch = assistant ? "gemma4-assistant" : "gemma4";
    auto u32 = [&](const char * key, uint32_t v) { gguf_set_val_u32(meta.get(), (arch + key).c_str(), v); };
    gguf_set_val_str(meta.get(), "general.architecture", arch.c_str());
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");
    gguf_set_val_f32(meta.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    u32(".vocab_size",                       128);
    u32(".context_length",                   2048);
    u32(".embedding_length",                 assistant ? 32 : 64);
    u32(".feed_forward_length",              96);
    u32(".block_count",                      2);
    u32(".attention.head_count",             4);
    u32(".attention.key_length",             16);
    u32(".attention.value_length",           16);
    u32(".attention.key_length_swa",         16);
    u32(".attention.value_length_swa",       16);
    u32(".attention.sliding_window",         n_swa);
    u32(".embedding_length_per_layer_input", 0);
    u32(".rope.dimension_count",             16);
    u32(".rope.dimension_count_swa",         16);
    if (assistant) {
        u32(".embedding_length_out",         64);
        u32(".nextn_predict_layers",         2);
        u32(".attention.shared_kv_layers",   2);
    }
    const bool swa[2] = { true, false };
    gguf_set_arr_data(meta.get(), (arch + ".attention.sliding_window_pattern").c_str(), GGUF_TYPE_BOOL, swa, 2);
    return meta;
}

// the assistant is loaded from a file: it has optional tensors without a shape, which llama_model_init_from_user() cannot make
static llama_model_ptr gemma4_assistant(const llama_model_params & mp) {
    gguf_context_ptr meta = gemma4_meta(true);
    ggml_context_ptr ctx(ggml_init({ 1u << 20, nullptr, false }));
    auto add = [&](const std::string & name, std::vector<int64_t> ne) {
        ggml_tensor * t = ggml_new_tensor(ctx.get(), GGML_TYPE_F32, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        std::mt19937 gen(std::hash<std::string>{}(name));
        std::normal_distribution<float> dist(0.0f, 0.1f);
        for (int64_t i = 0; i < ggml_nelements(t); i++) {
            ((float *) t->data)[i] = dist(gen);
        }
        gguf_add_tensor(meta.get(), t);
    };
    add("token_embd.weight",             { 32, 128 });
    add("rope_freqs.weight",             { 8 });
    add("output_norm.weight",            { 32 });
    add("nextn.pre_projection.weight",   { 128, 32 });
    add("nextn.post_projection.weight",  { 32, 64 });
    for (int il = 0; il < 2; il++) {
        const std::string blk = "blk." + std::to_string(il) + ".";
        add(blk + "attn_norm.weight",           { 32 });
        add(blk + "attn_q.weight",              { 32, 64 });
        add(blk + "attn_q_norm.weight",         { 16 });
        add(blk + "attn_output.weight",         { 64, 32 });
        add(blk + "post_attention_norm.weight", { 32 });
        add(blk + "layer_output_scale.weight",  { 1 });
        add(blk + "ffn_norm.weight",            { 32 });
        add(blk + "ffn_gate.weight",            { 32, 96 });
        add(blk + "ffn_up.weight",              { 32, 96 });
        add(blk + "ffn_down.weight",            { 96, 32 });
        add(blk + "post_ffw_norm.weight",       { 32 });
    }
    FILE * file = tmpfile();
    if (file == nullptr || !gguf_write_to_file_ptr(meta.get(), file, false)) {
        return nullptr;
    }
    rewind(file);
    llama_model_ptr model(llama_model_load_from_file_ptr(file, mp));
    fclose(file);
    return model;
}

static bool check_view(const char * name) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    gguf_context_ptr meta_tgt = gemma4_meta(false);
    llama_model_ptr model_tgt(llama_model_init_from_user(meta_tgt.get(), set_tensor, nullptr, mp));
    llama_model_ptr model_dft = gemma4_assistant(mp);
    if (!model_tgt || !model_dft) {
        printf("%-34s FAIL: no model\n", name);
        return false;
    }
    std::vector<float> logits[2];
    int n_grow = 0;
    for (int lend = 0; lend < 2; lend++) {
        const int grow0 = g_n_grow;
        set_env("LLAMA_KV_LEND",            lend ? "256" : "");
        set_env("LLAMA_KV_LEND_ANY_DEVICE", lend ? "1"   : "");
        llama_context_params cp = context_params();
        cp.swa_full = false;
        llama_context_ptr target(llama_init_from_model(model_tgt.get(), cp));
        cp.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other = target.get();
        llama_context_ptr draft(target ? llama_init_from_model(model_dft.get(), cp) : nullptr);
        set_env("LLAMA_KV_LEND",            "");
        set_env("LLAMA_KV_LEND_ANY_DEVICE", "");
        if (!draft) {
            printf("%-34s FAIL: no context\n", name);
            return false;
        }
        llama_batch_ext_ptr batch(llama_batch_ext_init(draft.get()));
        const std::vector<float> h(64, 0.5f);
        for (int pos = 0; pos < 1600; pos += 48) { // not a divisor of the lent sizes: with all cells taken there is no slot for a drafted token
            bool ok = decode(target.get(), 128, pos, 48, &logits[lend]);
            // one drafted token on the cells of the target
            llama_batch_ext_clear(batch.get());
            const llama_pos p = pos + 48;
            const int idx = llama_batch_ext_add_token(batch.get(), 0, pos % 128);
            ok = ok && idx >= 0 && llama_batch_ext_set_pos(batch.get(), idx, &p) && llama_batch_ext_set_output_logits(batch.get(), idx, true) &&
                llama_batch_ext_set_embd_state(batch.get(), idx, { h.data(), 1, h.size() }) &&
                llama_process(draft.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
            const float * l = ok ? llama_get_logits_ith(draft.get(), idx) : nullptr;
            if (l == nullptr) {
                printf("%-34s FAIL: decode at %d, lending %d\n", name, pos, lend);
                return false;
            }
            logits[lend].insert(logits[lend].end(), l, l + 128);
        }
        n_grow = g_n_grow - grow0;
    }
    const bool same = logits[0] == logits[1];
    const bool ok   = same && n_grow >= 2;
    printf("%-34s %s: %d growths, logits %s\n", name, ok ? "OK" : "FAIL", n_grow, same ? "equal" : "DIFFER");
    return ok;
}

// an SWA cache with cells for one window (n_seq_resident) beside two running sequences: a batch or a restore that finds no room there is refused
// as without lending, and the lent KV does not grow for it: the SWA cache would keep its size, and the MoE cache would lose the memory for nothing
static bool check_window(const char * name) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    gguf_context_ptr meta = gemma4_meta(false, 128);
    llama_model_ptr model(llama_model_init_from_user(meta.get(), set_tensor, nullptr, mp));
    if (!model) {
        printf("%-34s FAIL: no model\n", name);
        return false;
    }
    bool ok = true;
    std::vector<float> logits[3];
    std::string        steps [3];
    int n_grow[3][3] = {}; // after the refused batch, the refused restore, and at the end
    for (int arm = 0; arm < 3; arm++) { // no lending, lending, lending with a growth for every refusal
        set_env("LLAMA_KV_LEND",            arm > 0 ? "768" : "");
        set_env("LLAMA_KV_LEND_ANY_DEVICE", arm > 0 ? "1"   : "");
        set_env("LLAMA_KV_LEND_GROW_ANY",   arm > 1 ? "1"   : "");
        const int grow0 = g_n_grow;
        llama_context_params cp = context_params();
        cp.swa_full       = false;
        cp.n_seq_max      = 3;
        cp.n_seq_resident = 1;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        if (!ctx || llama_n_seq_resident(ctx.get()) != 1) {
            printf("%-34s FAIL: no context for one resident sequence\n", name);
            return false;
        }
        const auto step = [&](llama_seq_id seq, int pos, int n) {
            const bool res = decode(ctx.get(), 128, pos, n, &logits[arm], seq);
            steps[arm] += res ? '+' : '-';
            return res;
        };
        // 256 SWA cells: the window of the first sequence and 128 tokens of the second, the next ones have no room
        for (int pos = 0; pos < 256; pos += 64) {
            step(0, pos, 64);
        }
        step(1, 0, 64);
        step(1, 64, 64);
        ok = ok && !step(1, 128, 64);
        n_grow[arm][0] = g_n_grow - grow0;

        // a third window has no room either
        std::vector<uint8_t> state(llama_state_seq_get_size(ctx.get(), 1));
        ok = ok && llama_state_seq_get_data(ctx.get(), state.data(), state.size(), 1) == state.size();
        ok = ok && llama_state_seq_set_data(ctx.get(), state.data(), state.size(), 2) == 0;
        n_grow[arm][1] = g_n_grow - grow0;

        // the first sequence is gone: the restore has room
        ok = ok && llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1);
        ok = ok && llama_state_seq_set_data(ctx.get(), state.data(), state.size(), 2) == state.size();
        step(2, 128, 1);

        // so has the refused batch, and the KV grows when its cells run out
        ok = ok && llama_memory_seq_rm(llama_get_memory(ctx.get()), 2, -1, -1);
        for (int pos = 128; pos < 1024; pos += 64) {
            step(1, pos, 64);
        }
        n_grow[arm][2] = g_n_grow - grow0;
        set_env("LLAMA_KV_LEND",            "");
        set_env("LLAMA_KV_LEND_ANY_DEVICE", "");
        set_env("LLAMA_KV_LEND_GROW_ANY",   "");
    }
    const bool same = logits[0] == logits[1] && logits[0] == logits[2] && steps[0] == steps[1] && steps[0] == steps[2];
    ok = ok && same && n_grow[0][2] == 0 && n_grow[1][0] == 0 && n_grow[1][1] == 0 && n_grow[1][2] == 1 && n_grow[2][0] > 0;
    printf("%-34s %s: growths %d/%d/%d, for every refusal %d/%d/%d, steps %s %s %s, logits %s\n", name, ok ? "OK" : "FAIL",
        n_grow[1][0], n_grow[1][1], n_grow[1][2], n_grow[2][0], n_grow[2][1], n_grow[2][2],
        steps[0].c_str(), steps[1].c_str(), steps[2].c_str(), same ? "equal" : "DIFFER");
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
    share = share_value(lend, share);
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
        ok &= check("default",                  run_pair(model.get(), "",    "unset"), ref, false, false);
        ok &= check("sharing",                  run_pair(model.get(), "",    ""),  ref, false, true);
        ok &= check("lending",                  run_pair(model.get(), "256", ""),  ref, true,  false);
        ok &= check("lending, sharing asked for", run_pair(model.get(), "256", "1"), ref, false, true);
        ok &= check("lending, sharing off",     run_pair(model.get(), "256", "0"), ref, true,  false);
    }
    ok &= check_view("a draft that reads the target's KV");
    ok &= check_window("no room in the SWA cache");
    ok &= check_fit("fit: default",                    meta.get(), "",    "unset", false);
    ok &= check_fit("fit: sharing",                    meta.get(), "",    "",  true);
    ok &= check_fit("fit: lending",                    meta.get(), "256", "",  false);
    ok &= check_fit("fit: lending, sharing asked for", meta.get(), "256", "1", true);

    llama_backend_free();
    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
