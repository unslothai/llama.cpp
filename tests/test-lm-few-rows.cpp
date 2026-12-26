// SPDX-License-Identifier: AGPL-3.0-only
// A member of a layer-major prompt group with only a few rows left in a layer. The prompt prune of deepseek41 keeps the last sliding_window rows
// before each batch cut, so with a piece a little shorter than the window at its end the ubatch before that piece keeps 1 to 31 rows. The device does
// not take expert matmuls that small (GGML_OP_OFFLOAD_MIN_BATCH), and the MoE cache does not serve them in the layers that it keeps in the compute
// buffer (the group needs that memory): they run on the CPU. The routed union of the group must not read their ids: they are freed after the first of these matmuls. It did, which aborted
// with GGML_ASSERT(id >= 0 && id < n_expert) in sched_copy_experts_impl (RTX 5090, a prompt of 15488 tokens whose last piece had 123).
// Checked on the mock GPU of test-moe-cache-loop-logits: no abort, and the logits are those of the prompt without groups, bit for bit
// With "split": the graph of the group grows the compute buffers by more than LLAMA_MOE_LAYER_MAJOR_GROW_MIB and runs in halves, and the MoE cache serves
// the few rows of layer 5. Each half runs after a reset of the scheduler, which forgot that their slot lookups belong on the device: on the CPU nothing loaded the
// missing experts, and the matmuls read slots past the end of the cache
int test_moe_cache_loop_logits_main();
#define main test_moe_cache_loop_logits_main
#include "test-moe-cache-loop-logits.cpp"
#undef main

#ifdef _WIN32
static void set_env(const char * name, const char * value) { _putenv_s(name, value); }
#else
static void set_env(const char * name, const char * value) { setenv(name, value, 1); }
#endif

static constexpr int N_WINDOW = 48;
static constexpr int N_UBATCH = 1024;

// window-only, Engram, ratio-2 and ratio-1 layers as in test-llama-archs; the prune starts behind the last KV source, layer 4
static gguf_context_ptr make_deepseek41_meta() {
    constexpr uint32_t n_vocab = 128;
    gguf_context_ptr meta(gguf_init_empty());
    gguf_context * m = meta.get();
    const std::string a = "deepseek41.";
    auto u32 = [&](const char * k, uint32_t v) { gguf_set_val_u32(m, (a + k).c_str(), v); };
    auto f32 = [&](const char * k, float v)    { gguf_set_val_f32(m, (a + k).c_str(), v); };
    auto arr = [&](const char * k, std::vector<uint32_t> v) { gguf_set_arr_data(m, (a + k).c_str(), GGUF_TYPE_UINT32, v.data(), v.size()); };
    auto a64 = [&](const char * k, std::vector<uint64_t> v) { gguf_set_arr_data(m, (a + k).c_str(), GGUF_TYPE_UINT64, v.data(), v.size()); };
    gguf_set_val_str(m, "general.architecture", "deepseek41");
    gguf_set_val_str(m, "tokenizer.ggml.model", "none");
    u32("vocab_size", n_vocab);
    u32("context_length", 256);
    u32("embedding_length", 512);
    u32("block_count", 7);
    u32("leading_dense_block_count", 0);
    u32("feed_forward_length", 64);
    u32("attention.head_count", 8);
    u32("attention.head_count_kv", 1);
    u32("attention.key_length", 64);
    u32("attention.value_length", 64);
    f32("attention.layer_norm_rms_epsilon", 1e-5f);
    u32("attention.q_lora_rank", 64);
    u32("attention.output_group_count", 8);
    u32("attention.output_lora_rank", 32);
    u32("attention.sliding_window", N_WINDOW);
    u32("attention.indexer.head_count", 64);
    u32("attention.indexer.key_length", 128);
    u32("attention.indexer.top_k", 131072);
    f32("attention.compress_rope_freq_base", 160000.0f);
    arr("attention.compress_ratios", { 0, 0, 2, 2, 1, 1, 1 });
    arr("attention.kv_source_layers", { 2, 4 });
    arr("attention.indexer.source_layers", { 2, 4, 6 });
    gguf_set_val_i32(m, "deepseek41.attention.indexer.candidate_source_layer", 4);
    u32("attention.indexer.candidate_top_k_blocks", 4096);
    u32("attention.indexer.candidate_block_size", 4);
    u32("hyper_connection.count", 4);
    u32("hyper_connection.sinkhorn_iterations", 2);
    f32("hyper_connection.epsilon", 1e-6f);
    u32("hash_layer_count", 0);
    f32("swiglu_clamp_exp", 10.0f);
    u32("rope.dimension_count", 32);
    u32("expert_feed_forward_length", 8);
    u32("expert_count", 16);
    u32("expert_used_count", 4);
    u32("expert_shared_count", 1);
    u32("expert_gating_func", 4);
    f32("expert_weights_scale", 1.0f);
    gguf_set_val_bool(m, "deepseek41.expert_weights_norm", true);
    arr("ple.layers", { 1, 3 });
    u32("ple.ngram_size", 3);
    u32("ple.heads_per_ngram", 2);
    u32("embedding_length_per_layer_input", 64);
    a64("ple.layer_multipliers", { 76632096046245ull, 4839876093313ull, 35959672319349ull, 67716810739261ull, 51510806800915ull, 30921347202721ull });
    a64("ple.head_offsets", { 0, 101, 204, 311, 420, 533, 660, 791 });
    a64("ple.head_vocab_sizes", { 101, 103, 107, 109, 113, 127, 131, 137 });
    u32("engram.pad_token_id", 2);
    std::vector<int32_t> token_map(n_vocab);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        token_map[i] = (int32_t) (i % 61);
    }
    gguf_set_arr_data(m, "deepseek41.engram.token_map", GGUF_TYPE_INT32, token_map.data(), token_map.size());
    return meta;
}

// logits of a prompt whose last pieces are n_rest, one ubatch and 4 tokens, cut inside one call as llama-server does it, and of two more tokens
static std::vector<float> run_prompt(llama_model * model, size_t cache, int n_rest, bool groups) {
    set_env("LLAMA_MOE_LAYER_MAJOR", groups ? "auto" : "0");
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 2304;
    cp.n_batch         = 2304;
    cp.n_ubatch        = N_UBATCH;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.moe_cache_size  = cache;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    GGML_ASSERT(ctx != nullptr && ctx->moe_cache != nullptr);

    const int     n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int     n_prompt = 1 + N_UBATCH + n_rest + N_UBATCH + 4;
    const int32_t cuts[]   = { 1, n_prompt - 4 - N_UBATCH, n_prompt - 4 };
    std::mt19937 gen(n_prompt);
    std::vector<float> res;
    llama_batch batch = llama_batch_init(n_prompt, 0, 1);
    GGML_ASSERT(llama_set_batch_cuts(ctx.get(), cuts, 3, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
    for (int pos = 0; pos < n_prompt + 2; pos += batch.n_tokens) {
        batch.n_tokens = 0;
        for (int i = pos; i < (pos < n_prompt ? n_prompt : pos + 1); ++i) {
            batch_add(batch, (llama_token) (gen() % n_vocab), i);
            batch.logits[batch.n_tokens - 1] = i >= n_prompt - 1;
        }
        GGML_ASSERT(llama_decode(ctx.get(), batch) == 0);
        const float * l = llama_get_logits_ith(ctx.get(), batch.n_tokens - 1);
        res.insert(res.end(), l, l + n_vocab);
    }
    llama_batch_free(batch);
    return res;
}

int main(int argc, char ** argv) {
    const bool split = argc > 1 && strcmp(argv[1], "split") == 0;
    set_env("LLAMA_MOE_LAYER_MAJOR_GROW_MIB",   split ? "1" : "1024");
    set_env("GGML_SCHED_PREFETCH_MIN_BATCH",    "64");
    set_env("LLAMA_PROMPT_ONE_PASS_MIN",        "auto"); // short pieces join a group
    set_env("LLAMA_BATCH_CUTS_BALANCE",         "0");    // and stay short
    set_env("LLAMA_MOE_PROMPT_PIPELINE",        "0");    // the routed union instead of whole copies
    set_env("LLAMA_MOE_LAYER_MAJOR_WHOLE_MAX",  "0");
    set_env("LLAMA_MOE_LAYER_MAJOR_UB_MAX",     "8");
    set_env("LLAMA_MOE_LAYER_MAJOR_LOG",        "1");

    ggml_backend_load_all();
    llama_backend_init();
    init_mock_gpu();
    // the rule of the CUDA device
    g_mock_device_obj.iface.offload_op = [](ggml_backend_dev_t, const ggml_tensor * op) {
        return op->op == GGML_OP_MUL_MAT_ID ? op->ne[2] >= 32 : op->op == GGML_OP_MUL_MAT && op->ne[1] >= 32;
    };
    // the mock queues a graph by its node pointers, a device reads the nodes when it is submitted: the next graph reuses their memory
    g_mock_device_obj.iface.init_backend = [](ggml_backend_dev_t dev, const char * params) {
        ggml_backend_t backend = mock_dev_init_backend(dev, params);
        backend->iface.graph_compute = [](ggml_backend_t b, ggml_cgraph * g) {
            const ggml_status status = mock_graph_compute(b, g);
            drain_all_live_streams();
            return status;
        };
        return backend;
    };
    llama_log_set([](ggml_log_level, const char * text, void *) { g_log += text; }, nullptr);

    ggml_backend_dev_t devs[] = { g_mock_dev, nullptr };
    const llama_model_tensor_buft_override overrides[] = {
        { "blk\\.[0-9]+\\.ffn_(up|down|gate)_exps\\.weight", &g_mock_host_buft },
        { nullptr, nullptr },
    };
    llama_model_params mp = llama_model_default_params();
    mp.devices               = devs;
    mp.tensor_buft_overrides = overrides;
    gguf_context_ptr meta = make_deepseek41_meta();
    llama_model_ptr model(llama_model_init_from_user(meta.get(), fill_deterministic_tensor, nullptr, mp));
    GGML_ASSERT(model != nullptr);
    // 40 slots for 7 layers of 16 experts: the layers with few rows (5 and 6) move to the compute buffer; with 96 slots only layer 6 does
    const size_t cache = (split ? 96 : 40)*3*512*8*sizeof(float);

    bool ok = true;
    // rows left in the ubatch before the short piece: 15, 8, 4 and none
    for (int n_rest : { N_WINDOW - 15, N_WINDOW - 8, N_WINDOW - 4, N_WINDOW + 8 }) {
        const std::vector<float> ref = run_prompt(model.get(), cache, n_rest, false);
        const bool   borrowed = g_log.find(" to the compute buffer, ") != std::string::npos;
        g_log.clear();
        const std::vector<float> res = run_prompt(model.get(), cache, n_rest, true);
        const bool grouped = g_log.find("decode_layer_major: 3 ubatches") != std::string::npos && g_log.find("(no staging slots)") != std::string::npos &&
            (g_log.find("): split at ") != std::string::npos) == split;
        const bool same    = ref.size() == res.size() && memcmp(ref.data(), res.data(), ref.size()*sizeof(float)) == 0;
        printf("test-lm-few-rows: a piece of %d tokens before a cut, %d rows left in the ubatch before it: %s, logits %s\n", n_rest, std::max(0, N_WINDOW - n_rest),
            !borrowed ? "NO LAYER IN THE COMPUTE BUFFER" : !grouped ? "NOT THE GROUP OF THIS TEST" : split ? "a split group" : "one group", same ? "identical" : "DIFFER");
        ok = ok && borrowed && grouped && same;
    }
    if (!ok && getenv("LLAMA_TEST_VERBOSE")) {
        fputs(g_log.c_str(), stderr);
    }
    printf(ok ? "OK\n" : "FAIL\n");
    return ok ? 0 : 1;
}
