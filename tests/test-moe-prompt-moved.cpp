// SPDX-License-Identifier: AGPL-3.0-only
// LLAMA_MOE_PROMPT_CHAIN_MOVED: between two prompts the MoE cache keeps the experts of the last layers in the compute buffer. In a prompt none of them is
// cached, and they must go up ahead like those of the other layers. On the mock GPU of test-moe-prompt-layer the logits of the prompts and of the
// tokens after them must be those of the usual copies bit for bit, alone and with the other switches, and a wrong byte in such an upload must change them.
// The mock GPU counts its memory here: with less and less of it the groups must be split exactly where they are without the switch
#define TEST_MOE_PROMPT_LAYER_MAIN test_moe_prompt_layer_main
#include "test-moe-prompt-layer.cpp"
#undef main

static size_t g_total = 0, g_used = 0, g_peak = 0;
static size_t g_ahead_bytes = 0, g_waited_bytes = 0; // experts of the moved layers: through the upload queue, on the queue of the kernels

static ggml_backend_buffer_t moved_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    if (g_used + size > g_total) {
        return nullptr;
    }
    ggml_backend_buffer_t buffer = mock_dev_buft_alloc(buft, size);
    if (buffer != nullptr) {
        g_used += size;
        g_peak  = std::max(g_peak, g_used);
    }
    return buffer;
}

static void moved_free(ggml_backend_buffer_t buffer) {
    if (buffer->buft == &g_mock_dev_buft) {
        g_used -= buffer->size;
    }
    mock_buf_free(buffer);
}

static void moved_memory(ggml_backend_dev_t, size_t * free_b, size_t * total_b) {
    *free_b  = g_total - g_used;
    *total_b = g_total;
}

static bool is_moved_layer(const char * name) {
    static const char * layers = getenv("TEST_MOVED_LAYERS"); // ",3,"
    int il = -1;
    return layers != nullptr && sscanf(name, "blk.%d.ffn_", &il) == 1 && strstr(layers, ("," + std::to_string(il) + ",").c_str()) != nullptr;
}

static bool moved_copy_regions(ggml_backend_t backend, const ggml_backend_copy_region * regions, size_t n_regions) {
    if (!layer_copy_regions(backend, regions, n_regions)) {
        return false;
    }
    auto * s = static_cast<MockStream *>(backend->context);
    for (size_t i = 0; i < n_regions; ++i) {
        if (is_moved_layer(regions[i].src->name)) {
            (s->is_main ? g_waited_bytes : g_ahead_bytes) += regions[i].size;
            if (g_control == "moved" && !s->is_main && regions[i].size > 0) {
                char * p = (char *) regions[i].dst->data + regions[i].dst_offset + (regions[i].size/2 & ~(size_t) 3) + 3;
                s->enqueue([p]() { *p ^= 0x40; });
            }
        }
    }
    return true;
}

static void (* moved_next_set_async)(ggml_backend_t, ggml_tensor *, const void *, size_t, size_t) = nullptr;

static void moved_set_async(ggml_backend_t backend, ggml_tensor * t, const void * data, size_t offset, size_t size) {
    const char * name = strstr(t->name, "blk.");
    if (name != nullptr && size > 0 && is_moved_layer(name)) {
        g_waited_bytes += size; // the usual copies, one run of experts after the other
    }
    moved_next_set_async(backend, t, data, offset, size);
}

static ggml_backend_t moved_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_t b = layer_init_backend(dev, params);
    moved_next_set_async = b->iface.set_tensor_async;
    b->iface.set_tensor_async = moved_set_async;
    return b;
}

static void * moved_reg_get_proc(ggml_backend_reg_t reg, const char * name) {
    return strcmp(name, "ggml_backend_copy_regions_async") == 0 ? (void *) &moved_copy_regions : layer_reg_get_proc(reg, name);
}

static void moved_hooks() {
    g_total = getenv("TEST_MOCK_TOTAL") ? (size_t) atoll(getenv("TEST_MOCK_TOTAL")) : (size_t) 12 << 30;
    g_mock_reg.iface.get_proc_address     = moved_reg_get_proc;
    g_mock_device_obj.iface.get_memory    = moved_memory;
    g_mock_device_obj.iface.init_backend  = moved_init_backend;
    g_mock_dev_buft.iface.alloc_buffer    = moved_alloc;
    g_mock_buf_iface.free_buffer          = moved_free;
}

struct moved_result {
    layer_result r;
    std::string  layers;    // ",3,"
    long long    n_groups = 0, n_split = 0, peak = 0, ahead = 0, waited = 0;
    double       log_ahead = 0.0;
};

static bool moved_run(const char * exe, const char * model, const char * sw, const char * control, bool moved, moved_result & m) {
    set_env("LLAMA_MOE_PROMPT_CHAIN_MOVED", moved ? "1" : "0");
    if (!layer_run(exe, model, 34, sw, control, m.r)) {
        return false;
    }
    std::ifstream t(std::string("test-moe-prompt-chain.") + model + ".group.34." + (strchr(sw, 'c') ? "1" : "0") + (strchr(sw, 'o') ? "1" : "0") + "." + control + ".txt");
    const std::string text((std::istreambuf_iterator<char>(t)), {});
    const size_t p = text.find("MOVED ");
    char layers[64] = "";
    if (p == std::string::npos || sscanf(text.c_str() + p, "MOVED %63s groups %lld split %lld peak %lld ahead %lld waited %lld log %lf", layers, &m.n_groups, &m.n_split, &m.peak,
            &m.ahead, &m.waited, &m.log_ahead) != 7) {
        return false;
    }
    m.layers = layers;
    return true;
}

int main(int argc, char ** argv) {
    if (argc == 7 && strcmp(argv[1], "run") == 0) {
        g_layer_hooks = moved_hooks;
        const int rc = test_moe_prompt_layer_main(argc, argv);
        std::string layers = "-";
        const char * key = "moving the layers with the fewest visits (LLAMA_MOE_BORROW_VISITS=1): ";
        if (const size_t p = g_log.find(key); p != std::string::npos && g_log.find("to the compute buffer, ") != std::string::npos) {
            layers = "," + g_log.substr(p + strlen(key), g_log.find('\n', p) - p - strlen(key)) + ",";
            layers.erase(std::remove(layers.begin(), layers.end(), ' '), layers.end());
        }
        printf("MOVED %s groups %lld split %lld peak %zu ahead %zu waited %zu log %.3f\n", layers.c_str(), count_lines("compute buffers "), count_lines("would grow the compute buffers"), g_peak,
            g_ahead_bytes, g_waited_bytes, sum_after("layers in the compute buffer: ", "compute buffer: "));
        return rc;
    }
    set_env("LLAMA_MOE_LAYER_MAJOR_UB_MAX",         "4");
    set_env("LLAMA_MOE_LAYER_MAJOR_LOG",            "1");
    set_env("LLAMA_MOE_LAYER_MAJOR_WHOLE_MAX",      "0");
    set_env("LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB", "8");
    set_env("LLAMA_MOE_PROMPT_UP_DMA",              "0");
    set_env("LLAMA_MOE_BORROW_VISITS",              "1"); // names the layers, all have one visit
    bool ok = true;
    auto check = [&](bool cond, const char * what) {
        if (!cond) {
            printf("FAIL: %s\n", what);
            ok = false;
        }
    };
    long long most = 0, least = 1000000, whole = 0; // splits of the groups, runs with too little memory for a group
    for (const char * model : { "qwen3moe", "gemma4" }) {
        // a context whose compute buffer has room for two layers: large ubatches without outputs leave the last one out
        moved_result ref;
        int n_ctx = 2048;
        for (; n_ctx <= 16384; n_ctx += 1024) {
            set_env("TEST_MOE_CTX", std::to_string(n_ctx).c_str());
            set_env("TEST_MOVED_LAYERS", "");
            ref = {};
            if (!moved_run(argv[0], model, "", "none", false, ref)) {
                return 1;
            }
            if (ref.layers == ",2,3,") {
                break;
            }
        }
        printf("test-moe-prompt-moved: %s, %d tokens of context, layers in the compute buffer: %s\n", model, n_ctx, ref.layers.c_str());
        check(ref.layers == ",2,3,", "two layers in the compute buffer: this test shows nothing");
        set_env("TEST_MOVED_LAYERS", ref.layers.c_str());
        for (const char * rocm : { "0", "1" }) {
            set_env("TEST_MOCK_ROCM", rocm);
            for (const char * sw : { "c", "cl", "clo", "claos", "clp", "claosp" }) {
                moved_result old, r;
                set_env("LLAMA_MOE_CACHE_SEED_CHECK", strchr(sw, 's') ? "1" : "0");
                if (!moved_run(argv[0], model, sw, "none", false, old) || !moved_run(argv[0], model, sw, "none", true, r)) {
                    return 1;
                }
                set_env("LLAMA_MOE_CACHE_SEED_CHECK", "0");
                const bool same = !ref.r.c.data.empty() && ref.r.c.data == r.r.c.data && ref.r.c.data == old.r.c.data;
                printf("test-moe-prompt-moved: %s, %s, switches %s: logits %s; KiB of these layers uploaded ahead %lld (without the switch %lld), on the queue of the kernels %lld (%lld), log %.2f MiB; "
                       "groups %lld (%lld), split %lld (%lld), most memory %lld (%lld) bytes\n", model, rocm[0] == '1' ? "ROCm" : "CUDA", sw, same ? "equal" : "DIFFERENT", r.ahead/1024, old.ahead/1024,
                       r.waited/1024, old.waited/1024, r.log_ahead, r.n_groups, old.n_groups, r.n_split, old.n_split, r.peak, old.peak);
                check(same, "the logits changed");
                check(old.ahead == 0 && old.log_ahead == 0.0 && old.waited > 0, "without the switch these experts go up on the queue of the kernels");
                check(r.ahead > 0 && r.log_ahead > 0.0 && r.waited < old.waited, "no upload ahead with the switch");
                // the places in the small cache of this test hold one or two experts, the 40 MiB of the other arm a layer
                check(strchr(sw, 'l') != nullptr || r.ahead > 4*r.waited, "most of the experts of these layers go up ahead");
                check(r.peak == old.peak && r.n_groups == old.n_groups, "the switch needs memory");
            }
        }
        set_env("TEST_MOCK_ROCM", "0");
        for (const char * sw : { "c", "cl" }) {
            moved_result bad;
            if (!moved_run(argv[0], model, sw, "moved", true, bad)) {
                return 1;
            }
            printf("test-moe-prompt-moved: %s, switches %s, a wrong byte in such an upload: logits %s\n", model, sw, ref.r.c.data == bad.r.c.data ? "equal" : "different, found");
            check(ref.r.c.data != bad.r.c.data, "a wrong byte was not found");
        }

        // groups of up to 8 ubatches with less and less memory beside the largest of them; a group leaves 128 MiB free
        set_env("LLAMA_MOE_LAYER_MAJOR_UB_MAX", "8");
        moved_result roomy;
        if (!moved_run(argv[0], model, "cl", "none", false, roomy)) {
            return 1;
        }
        check(ref.r.c.data == roomy.r.c.data, "the logits of the larger groups");
        for (int kib : { 2048, 0, -256, -512, -768, -1024, -1280, -1536, -2048, -8192 }) {
            const long long total = roomy.peak + (128*1024 + kib)*1024ll;
            set_env("TEST_MOCK_TOTAL", std::to_string(total).c_str());
            moved_result old, r;
            if (!moved_run(argv[0], model, "cl", "none", false, old) || !moved_run(argv[0], model, "cl", "none", true, r)) {
                return 1;
            }
            printf("test-moe-prompt-moved: %s, 128 MiB %+5d KiB beside the largest group: %lld groups (without the switch %lld), split %lld (%lld), lowest free %lld (%lld) KiB, "
                   "KiB uploaded ahead %lld (%lld), logits %s\n", model, kib, r.n_groups, old.n_groups, r.n_split, old.n_split, (total - r.peak)/1024, (total - old.peak)/1024, r.ahead/1024,
                   old.ahead/1024, ref.r.c.data == r.r.c.data ? "equal" : "DIFFERENT");
            check(r.n_split == old.n_split && r.n_groups == old.n_groups && r.peak == old.peak, "with little memory the switch splits other groups");
            check((r.n_groups > 0) == (r.ahead > 0) && old.ahead == 0, "every group sends these layers up ahead");
            check(ref.r.c.data == r.r.c.data && ref.r.c.data == old.r.c.data, "the logits changed with little memory");
            most  = std::max(most, r.n_split);
            least = std::min(least, r.n_split);
            whole += r.n_groups == 0;
        }
        set_env("TEST_MOCK_TOTAL", std::to_string((size_t) 12 << 30).c_str());
        set_env("LLAMA_MOE_LAYER_MAJOR_UB_MAX", "4");
    }
    check(least == 0 && most > 1 && whole > 0, "the memory limit has no effect: this part shows nothing");
    printf(ok ? "OK\n" : "FAIL\n");
    return ok ? 0 : 1;
}
