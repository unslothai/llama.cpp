// SPDX-License-Identifier: AGPL-3.0-only
// LLAMA_MOE_PROMPT_BY_MEMBER=1: a pipelined prompt group (LLAMA_MOE_PROMPT_PIPELINE) runs the pieces of a layer member by member, on the mock GPU of
// test-moe-cache-loop-logits. The logits must be those of the usual order bit for bit, the compute buffers must grow less, and every expert tensor
// must still be uploaded ahead (a copy that two splits read keeps its staging slot). Two models: gemma4 with two expert tensors per layer, qwen3moe with
// three (gate, up, down), which runs by member only with staging slots for two layers. The switches are read once, so each order runs in its own process
int test_moe_cache_loop_logits_main();
#define main test_moe_cache_loop_logits_main
#include "test-moe-cache-loop-logits.cpp"
#undef main

#include <fstream>
#include <iterator>

#ifdef _WIN32
static void set_env(const char * name, const char * value) { _putenv_s(name, value); }
#else
static void set_env(const char * name, const char * value) { setenv(name, value, 1); }
#endif

static double after(const std::string & s, const char * key, size_t & pos) {
    pos = s.find(key, pos);
    if (pos == std::string::npos) {
        return -1.0;
    }
    pos += strlen(key);
    return atof(s.c_str() + pos);
}

// 4 layers of separate gate, up and down experts of the same total size as those of make_gemma4_scaled_meta
static gguf_context_ptr make_qwen3moe_meta() {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture",                      "qwen3moe");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model",                      "none");
    gguf_set_val_u32(meta.get(), "qwen3moe.vocab_size",                       64);
    gguf_set_val_u32(meta.get(), "qwen3moe.context_length",                   256);
    gguf_set_val_u32(meta.get(), "qwen3moe.embedding_length",                 64);
    gguf_set_val_u32(meta.get(), "qwen3moe.feed_forward_length",              128);
    gguf_set_val_u32(meta.get(), "qwen3moe.block_count",                      4);
    gguf_set_val_u32(meta.get(), "qwen3moe.attention.head_count",             2);
    gguf_set_val_u32(meta.get(), "qwen3moe.attention.head_count_kv",          2);
    gguf_set_val_u32(meta.get(), "qwen3moe.attention.key_length",             32);
    gguf_set_val_u32(meta.get(), "qwen3moe.attention.value_length",           32);
    gguf_set_val_f32(meta.get(), "qwen3moe.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(meta.get(), "qwen3moe.rope.dimension_count",             32);
    gguf_set_val_u32(meta.get(), "qwen3moe.expert_feed_forward_length",       96);
    gguf_set_val_u32(meta.get(), "qwen3moe.expert_count",                     16);
    gguf_set_val_u32(meta.get(), "qwen3moe.expert_used_count",                4);
    return meta;
}

static int run_order(const char * path, bool separate_gate) {
    ggml_backend_load_all();
    llama_backend_init();
    init_mock_gpu();
    llama_log_set([](ggml_log_level, const char * text, void *) { g_log += text; }, nullptr);

    ggml_backend_dev_t devs[] = { g_mock_dev, nullptr };
    const llama_model_tensor_buft_override overrides[] = {
        { "blk\\.[0-9]+\\.ffn_(up|down|gate|gate_up)_exps\\.weight", &g_mock_host_buft },
        { nullptr, nullptr },
    };
    llama_model_params mp = llama_model_default_params();
    mp.devices               = devs;
    mp.tensor_buft_overrides = overrides;
    ggml_context_ptr stubs;
    gguf_context_ptr meta = separate_gate ? make_qwen3moe_meta() : make_gemma4_scaled_meta(stubs);
    llama_model_ptr model(llama_model_init_from_user(meta.get(), fill_deterministic_tensor, nullptr, mp));
    GGML_ASSERT(model != nullptr);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 1024;
    cp.n_batch         = 512;
    cp.n_ubatch        = 64;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.moe_cache_size  = 24*(64*192*sizeof(float) + 96*64*sizeof(float));
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx != nullptr && ctx->moe_cache != nullptr);

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    std::ofstream out(path, std::ios::binary);
    llama_batch batch = llama_batch_init(512, 0, 1);
    for (int n_prompt : { 512, 300, 448 }) {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        std::mt19937 gen(n_prompt);
        for (int pos = 0; pos < n_prompt + 6; pos += batch.n_tokens) {
            batch.n_tokens = 0;
            for (int i = pos; i < (pos < n_prompt ? n_prompt : pos + 1); ++i) {
                batch_add(batch, (llama_token) (gen() % n_vocab), i);
                batch.logits[batch.n_tokens - 1] = i >= n_prompt - 1;
            }
            GGML_ASSERT(llama_decode(ctx.get(), batch) == 0);
            out.write((const char *) llama_get_logits_ith(ctx.get(), batch.n_tokens - 1), n_vocab*sizeof(float));
        }
    }
    llama_batch_free(batch);
    ctx.reset();

    double grown = 0.0;
    int    n_whole_ahead = 0, n_by_member = 0;
    size_t p = 0;
    while (after(g_log, "decode_layer_major: compute buffers ", p) >= 0.0) {
        grown = std::max(grown, after(g_log, "-> ", p));
    }
    for (p = 0; after(g_log, "eligible splits = ", p) >= 0.0; ) {
        n_whole_ahead = std::max(n_whole_ahead, atoi(g_log.c_str() + p));
    }
    for (p = 0; (p = g_log.find("member by member", p)) != std::string::npos; ++p) {
        n_by_member++;
    }
    printf("RESULT grown %.3f ahead %d by_member %d\n", grown, n_whole_ahead, n_by_member);
    if (getenv("LLAMA_TEST_VERBOSE")) {
        fputs(g_log.c_str(), stderr);
    }
    return 0;
}

struct order_result {
    std::string data;
    double grown = 0.0;
    int    ahead = 0, by_member = 0;
};

static bool run_child(const char * exe, const char * model, bool on, int slots, order_result & r) {
    set_env("LLAMA_MOE_PROMPT_BY_MEMBER", on ? "1" : "0");
    set_env("LLAMA_MOE_PROMPT_PIPELINE",  std::to_string(slots).c_str());
    const std::string bin = std::string("test-moe-prompt-by-member.") + model + (on ? ".1." : ".0.") + std::to_string(slots);
    const std::string cmd = std::string("\"") + exe + "\" run " + bin + ".bin " + model + " > " + bin + ".txt";
    if (std::system(cmd.c_str()) != 0) {
        fprintf(stderr, "FAIL: %s\n", cmd.c_str());
        return false;
    }
    std::ifstream f(bin + ".bin", std::ios::binary), t(bin + ".txt");
    r.data.assign(std::istreambuf_iterator<char>(f), {});
    const std::string text((std::istreambuf_iterator<char>(t)), {});
    const size_t p = text.find("RESULT ");
    GGML_ASSERT(p != std::string::npos && sscanf(text.c_str() + p, "RESULT grown %lf ahead %d by_member %d", &r.grown, &r.ahead, &r.by_member) == 3);
    printf("test-moe-prompt-by-member: %s, %s, %d slots: compute buffers up to %.3f MiB, %d expert tensors uploaded ahead, %d groups by member\n",
        model, on ? "by member" : "usual order", slots, r.grown, r.ahead, r.by_member);
    return true;
}

static bool same_logits(const order_result & a, const order_result & b) {
    size_t n_diff = 0;
    for (size_t i = 0; i < a.data.size() && a.data.size() == b.data.size(); ++i) {
        n_diff += a.data[i] != b.data[i];
    }
    printf("test-moe-prompt-by-member: %zu of %zu bytes of the logits differ\n", n_diff, a.data.size());
    return !a.data.empty() && a.data.size() == b.data.size() && n_diff == 0;
}

int main(int argc, char ** argv) {
    if (argc == 4 && strcmp(argv[1], "run") == 0) {
        return run_order(argv[2], strcmp(argv[3], "qwen3moe") == 0);
    }
    set_env("GGML_SCHED_PREFETCH_MIN_BATCH",     "32");
    set_env("LLAMA_PROMPT_ONE_PASS_MIN",         "auto");
    set_env("LLAMA_MOE_LAYER_MAJOR_UB_MAX",      "8");
    set_env("LLAMA_MOE_LAYER_MAJOR_LOG",         "1");
    order_result g0, g1, q0, q4, q6;
    if (!run_child(argv[0], "gemma4",   false, 4, g0) || !run_child(argv[0], "gemma4",   true, 4, g1) ||
        !run_child(argv[0], "qwen3moe", false, 4, q0) || !run_child(argv[0], "qwen3moe", true, 4, q4) || !run_child(argv[0], "qwen3moe", true, 6, q6)) {
        return 1;
    }
    bool ok = same_logits(g0, g1);
    ok = same_logits(q0, q4) && ok;
    ok = same_logits(q0, q6) && ok;
    ok = ok && g0.by_member == 0 && g1.by_member > 0;       // the switch switches
    ok = ok && g0.ahead == g1.ahead && g0.ahead >= 6;       // 2 expert tensors per layer, the last layer computes the outputs only
    ok = ok && g1.grown < g0.grown;
    ok = ok && q0.by_member == 0 && q4.by_member == 0;      // 4 slots hold one layer of 3 and one tensor of the next: the usual order
    ok = ok && q6.by_member > 0;
    ok = ok && q0.ahead == q6.ahead && q0.ahead >= 9;
    printf(ok ? "OK\n" : "FAIL\n");
    return ok ? 0 : 1;
}
