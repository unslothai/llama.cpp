// SPDX-License-Identifier: AGPL-3.0-only
// LLAMA_MOE_PROMPT_CHAIN: the experts of a prompt that are not in the MoE cache go through a small device buffer that is filled one tensor
// ahead, and LLAMA_MOE_PROMPT_IDS_ONCE: a group reads the routing of a layer once. On the mock GPU of test-moe-cache-loop-logits (streams that run
// as late, or as early, as the events allow) the logits must be those of the usual copies bit for bit: groups of ubatches and single ubatches, a small
// and a large cache, three expert tensors per layer (qwen3moe) and two (gemma4).
// Three controls must change the logits: a wrong byte in the buffer (so the products read it), a missing wait for the upload,
// a missing wait for the last read of the buffer. Without free memory for the buffer nothing may be staged.
// The switches are read once, so each run is a process of its own
int test_moe_cache_loop_logits_main();
#define main test_moe_cache_loop_logits_main
#include "test-moe-cache-loop-logits.cpp"
#undef main
#ifdef TEST_MOE_PROMPT_CHAIN_MAIN // included by another test
int TEST_MOE_PROMPT_CHAIN_MAIN(int argc, char ** argv);
#define main TEST_MOE_PROMPT_CHAIN_MAIN
#endif

#include <fstream>
#include <iterator>

#ifdef _WIN32
static void set_env(const char * name, const char * value) { _putenv_s(name, value); }
#else
static void set_env(const char * name, const char * value) { setenv(name, value, 1); }
#endif

static std::string g_control;
static void     (* g_hooks)() = nullptr; // a test that includes this one changes the mock GPU further

static bool is_stage(const ggml_tensor * t) {
    return strncmp(t->name, "prompt_chain_stage", 18) == 0;
}

static bool chain_copy_regions(ggml_backend_t backend, const ggml_backend_copy_region * regions, size_t n_regions) {
    if (!mock_copy_regions_async(backend, regions, n_regions)) {
        return false;
    }
    if (g_control == "byte") {
        for (size_t i = 0; i < n_regions; ++i) {
            if (is_stage(regions[i].dst) && regions[i].size > 0) {
                // the exponent of a float in the middle of the upload
                char * p = (char *) regions[i].dst->data + regions[i].dst_offset + (regions[i].size/2 & ~(size_t) 3) + 3;
                static_cast<MockStream *>(backend->context)->enqueue([p]() { *p ^= 0x40; });
            }
        }
    }
    return true;
}

// less than what a graph has to leave free
static void chain_no_memory(ggml_backend_dev_t, size_t * free_b, size_t * total_b) {
    *free_b  = 120ull * 1024 * 1024;
    *total_b = 12ull * 1024 * 1024 * 1024;
}

static void * chain_reg_get_proc(ggml_backend_reg_t reg, const char * name) {
    if (strcmp(name, "ggml_backend_copy_regions_async") == 0) {
        return (void *) &chain_copy_regions;
    }
    return mock_reg_get_proc(reg, name);
}

static void chain_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    auto * s = static_cast<MockStream *>(backend->context);
    if ((g_control == "ready" && s->is_main) || (g_control == "released" && !s->is_main)) {
        return;
    }
    mock_event_wait(backend, event);
}

static void chain_event_sync(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    if (g_control != "ready") {
        mock_dev_event_sync(dev, event);
    }
}

static ggml_backend_t chain_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_t b = mock_dev_init_backend(dev, params);
    b->iface.event_wait = chain_event_wait;
    return b;
}

// 4 layers of separate gate, up and down experts
static gguf_context_ptr make_qwen3moe_meta() {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture",                      "qwen3moe");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model",                      "none");
    gguf_set_val_u32(meta.get(), "qwen3moe.vocab_size",                       64);
    gguf_set_val_u32(meta.get(), "qwen3moe.context_length",                   1024);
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

static double sum_after(const char * line, const char * key) {
    double sum = 0.0;
    for (size_t p = g_log.find(line); p != std::string::npos; p = g_log.find(line, p + 1)) {
        const size_t e = g_log.find('\n', p);
        const size_t q = g_log.find(key, p);
        if (q != std::string::npos && q < e) {
            sum += atof(g_log.c_str() + q + strlen(key));
        }
    }
    return sum;
}

static int run_one(const char * path, bool separate_gate, bool group, int n_slots) {
    ggml_backend_load_all();
    llama_backend_init();
    init_mock_gpu();
    if (getenv("TEST_MOCK_ROCM") && atoi(getenv("TEST_MOCK_ROCM")) != 0) {
        g_mock_reg.iface.get_name       = [](ggml_backend_reg_t) { return "ROCm"; };
        g_mock_host_buft.iface.get_name = [](ggml_backend_buffer_type_t) { return "ROCm_Host"; };
    }
    g_regions = MOCK_REGIONS_ALL;
    g_mock_reg.iface.get_proc_address         = chain_reg_get_proc;
    g_mock_device_obj.iface.init_backend      = chain_init_backend;
    g_mock_device_obj.iface.event_synchronize = chain_event_sync;
    // the upload queue runs as early as its events allow; for the missing wait on main as late as possible
    g_metrics.adversarial_copy_first = g_control != "ready";
    if (g_hooks != nullptr) {
        g_hooks();
    }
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
    cp.n_ctx           = getenv("TEST_MOE_CTX") ? atoi(getenv("TEST_MOE_CTX")) : 1024;
    cp.n_batch         = 512;
    cp.n_ubatch        = group ? 64 : 256;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.moe_cache_size  = n_slots*(64*192*sizeof(float) + 96*64*sizeof(float));
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx != nullptr && ctx->moe_cache != nullptr);

    if (g_control == "memory") {
        g_mock_device_obj.iface.get_memory = chain_no_memory;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    std::ofstream out(path, std::ios::binary);
    llama_batch batch = llama_batch_init(512, 0, 1);
    for (int n_prompt : { 512, 300, 448, 512, 900 }) {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        std::mt19937 gen(n_prompt);
        for (int pos = 0; pos < n_prompt + 6; pos += batch.n_tokens) {
            batch.n_tokens = 0;
            const int end = pos < n_prompt ? std::min(n_prompt, pos + 512) : pos + 1;
            for (int i = pos; i < end; ++i) {
                batch_add(batch, (llama_token) (gen() % n_vocab), i);
                batch.logits[batch.n_tokens - 1] = i >= n_prompt - 1;
            }
            GGML_ASSERT(llama_decode(ctx.get(), batch) == 0);
            if (end >= n_prompt) {
                out.write((const char *) llama_get_logits_ith(ctx.get(), batch.n_tokens - 1), n_vocab*sizeof(float));
            }
        }
    }
    llama_batch_free(batch);
    const int64_t n_union = ctx->lm_n_union, n_kept = ctx->lm_n_union_kept;
    ctx.reset();

    const char * line = "prompt chain: ";
    if (g_hooks != nullptr) {
        for (const char * line : { "experts at their slots: ", "seed check total: " }) {
            const size_t p = g_log.rfind(line);
            printf("%s\n", p == std::string::npos ? "" : g_log.substr(p, g_log.find('\n', p) - p).c_str());
        }
    }
    printf("RESULT known %.3f guessed %.3f used %.3f waited %.3f union %lld kept %lld up %.3f\n",
        sum_after(line, "uploaded beside the products "), sum_after(line, "guessed "), sum_after(line, "MiB ("), sum_after(line, "while the card waits "),
        (long long) n_union, (long long) n_kept, sum_after("routed prompt up used ", "routed prompt up used "));
    if (getenv("LLAMA_TEST_VERBOSE")) {
        fputs(g_log.c_str(), stderr);
    }
    return 0;
}

struct result {
    std::string data;
    double    known = 0.0, guessed = 0.0, used = 0.0, waited = 0.0, up = 0.0;
    long long n_union = 0, n_kept = 0;
};

static bool run_child(const char * exe, const char * model, const char * mode, int slots, const char * chain, const char * once, const char * control, result & r) {
    set_env("LLAMA_MOE_PROMPT_CHAIN",    chain);
    set_env("LLAMA_MOE_PROMPT_IDS_ONCE", once);
    set_env("LLAMA_MOE_LAYER_MAJOR",     strcmp(mode, "group") == 0 ? "auto" : "0"); // "1" would not size the group, so it would never copy the union
    set_env("GGML_SCHED_PREFETCH_MIN_BATCH", strcmp(mode, "group") == 0 ? "32" : "256"); // the smallest member of a group
    const std::string bin = std::string("test-moe-prompt-chain.") + model + "." + mode + "." + std::to_string(slots) + "." + chain + once + "." + control;
    const std::string cmd = std::string("\"") + exe + "\" run " + bin + ".bin " + model + " " + mode + " " + std::to_string(slots) + " " + control + " > " + bin + ".txt";
    if (std::system(cmd.c_str()) != 0) {
        fprintf(stderr, "FAIL: %s\n", cmd.c_str());
        return false;
    }
    std::ifstream f(bin + ".bin", std::ios::binary), t(bin + ".txt");
    r.data.assign(std::istreambuf_iterator<char>(f), {});
    const std::string text((std::istreambuf_iterator<char>(t)), {});
    const size_t p = text.find("RESULT ");
    GGML_ASSERT(p != std::string::npos && sscanf(text.c_str() + p, "RESULT known %lf guessed %lf used %lf waited %lf union %lld kept %lld up %lf",
        &r.known, &r.guessed, &r.used, &r.waited, &r.n_union, &r.n_kept, &r.up) == 7);
    return true;
}

int main(int argc, char ** argv) {
    if (argc == 7 && strcmp(argv[1], "run") == 0) {
        g_control = argv[6];
        return run_one(argv[2], strcmp(argv[3], "qwen3moe") == 0, strcmp(argv[4], "group") == 0, atoi(argv[5]));
    }
    set_env("LLAMA_MOE_LAYER_MAJOR_UB_MAX",    "8");
    set_env("LLAMA_MOE_LAYER_MAJOR_LOG",       "1");
    set_env("LLAMA_MOE_LAYER_MAJOR_WHOLE_MAX", "0"); // groups copy the routed union, not whole tensors
    bool ok = true;
    auto check = [&](bool cond, const char * what) {
        if (!cond) {
            printf("FAIL: %s\n", what);
            ok = false;
        }
    };
    for (const char * model : { "qwen3moe", "gemma4" }) {
        for (const char * mode : { "group", "single" }) {
            const bool group = strcmp(mode, "group") == 0;
            for (int slots : { 24, 40 }) {
                result ref;
                if (!run_child(argv[0], model, mode, slots, "0", "0", "none", ref)) {
                    return 1;
                }
                check(ref.known + ref.guessed + ref.waited == 0.0 && ref.n_kept == 0, "the chain ran without its switch");
                check((ref.n_union > 0) == group, "a group must copy the routed union, a single ubatch must not");
                for (const char * sw : { "10", "20", "01", "11" }) {
                    const char chain[2] = { sw[0], 0 }, once[2] = { sw[1], 0 };
                    result r;
                    if (!run_child(argv[0], model, mode, slots, chain, once, "none", r)) {
                        return 1;
                    }
                    const bool same = !ref.data.empty() && ref.data == r.data;
                    printf("test-moe-prompt-chain: %s, %s, %d slots, chain %s, ids once %s: logits %s; MiB beside the products %.2f, guessed %.2f (%.2f used), waited %.2f; %lld of %lld unions kept\n",
                        model, mode, slots, chain, once, same ? "equal" : "DIFFERENT", r.known, r.guessed, r.used, r.waited, r.n_kept, r.n_union);
                    check(same, "the logits changed");
                    check((sw[0] != '0') == (r.known > 0.0), "experts uploaded beside the products");
                    check((sw[0] == '1') == (r.guessed > 0.0 && r.used > 0.0), "experts uploaded before their routing");
                    check(r.used <= r.guessed, "more used than guessed");
                    check((group && sw[1] == '1') == (r.n_kept > 0), "unions kept");
                }
                for (const char * control : { "byte", "ready", "released" }) {
                    result r;
                    if (!run_child(argv[0], model, mode, slots, "1", "1", control, r)) {
                        return 1;
                    }
                    const bool same = ref.data == r.data;
                    printf("test-moe-prompt-chain: %s, %s, %d slots, control \"%s\": logits %s\n", model, mode, slots, control, same ? "equal" : "different, found");
                    check(!same, "a control was not found");
                }
                if (!group) {
                    result r;
                    if (!run_child(argv[0], model, mode, slots, "1", "1", "memory", r)) {
                        return 1;
                    }
                    const bool same = ref.data == r.data;
                    printf("test-moe-prompt-chain: %s, %s, %d slots, no memory for the buffer: logits %s, %.2f MiB staged\n", model, mode, slots, same ? "equal" : "DIFFERENT", r.known + r.guessed);
                    check(same && r.known + r.guessed == 0.0, "staged without memory");
                }
            }
        }
    }
    // the same on a device with the names of the ROCm backend
    set_env("TEST_MOCK_ROCM", "1");
    for (const char * mode : { "group", "single" }) {
        result ref, r, byte;
        if (!run_child(argv[0], "qwen3moe", mode, 24, "0", "0", "none", ref) || !run_child(argv[0], "qwen3moe", mode, 24, "1", "1", "none", r) ||
                !run_child(argv[0], "qwen3moe", mode, 24, "1", "1", "byte", byte)) {
            return 1;
        }
        const bool same = !ref.data.empty() && ref.data == r.data;
        printf("test-moe-prompt-chain: ROCm, %s: logits %s, MiB beside the products %.2f, guessed %.2f (%.2f used), waited %.2f; control \"byte\": %s\n",
            mode, same ? "equal" : "DIFFERENT", r.known, r.guessed, r.used, r.waited, ref.data == byte.data ? "equal" : "different, found");
        check(same && ref.known + ref.guessed == 0.0 && r.known > 0.0 && r.used > 0.0 && ref.data != byte.data, "the chain on ROCm");
    }
    printf(ok ? "OK\n" : "FAIL\n");
    return ok ? 0 : 1;
}
