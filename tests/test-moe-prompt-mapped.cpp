// SPDX-License-Identifier: AGPL-3.0-only
// LLAMA_MOE_PROMPT_CHAIN_MAPPED: the experts of a mapped model file, page-locked for the device lookups of the MoE cache, go up ahead in a prompt like
// those in a host buffer of the backend. On the mock GPU of test-kv-lend-locks, whose chat grows the K/V cache four times (each time the MoE cache is
// made again and takes over the page locks), the logits must be those of a run without a MoE cache bit for bit; without the switch, and
// where the experts are not page-locked, nothing may go up ahead; a wrong byte in such an upload must change the logits, and no lock may be left.
// The switches are read once, so each run is a process of its own
#define TEST_KV_LEND_LOCKS_MAIN test_kv_lend_locks_main
#include "test-kv-lend-locks.cpp"
#undef main

#include <cinttypes>
#include <fstream>
#include <iterator>

static size_t      g_ahead = 0; // bytes of experts through the upload queue
static bool        g_wrong = false;
static std::string g_host_name;

static bool mapped_copy_regions(ggml_backend_t backend, const ggml_backend_copy_region * regions, size_t n_regions) {
    if (!mock_copy_regions_async(backend, regions, n_regions)) {
        return false;
    }
    auto * s = static_cast<MockStream *>(backend->context);
    for (size_t i = 0; i < n_regions && !s->is_main; ++i) {
        if (regions[i].size > 0 && strstr(regions[i].src->name, "_exps") != nullptr) {
            g_ahead += regions[i].size;
            if (g_wrong) {
                char * p = (char *) regions[i].dst->data + regions[i].dst_offset + (regions[i].size/2 & ~(size_t) 3) + 3;
                s->enqueue([p]() { *p ^= 0x40; });
            }
        }
    }
    return true;
}

static void * mapped_get_proc(ggml_backend_reg_t reg, const char * name) {
    return strcmp(name, "ggml_backend_copy_regions_async") == 0 ? (void *) &mapped_copy_regions : dev_get_proc(reg, name);
}

static int child(const char * path, const char * host_name, const char * control, bool cache, bool lend) {
    ggml_backend_load_all();
    llama_backend_init();
    init_mock_gpu();
    g_host_name = host_name;
    g_wrong     = strcmp(control, "byte") == 0;
    g_last_logits = true;
    g_mock_host_buft.iface.get_name      = [](ggml_backend_buffer_type_t) { return g_host_name.c_str(); };
    g_mock_buf_iface.free_buffer         = dev_free_buffer;
    g_mock_dev_buft.iface.alloc_buffer   = dev_alloc;
    g_mock_device_obj.iface.get_memory   = dev_memory;
    g_mock_device_obj.iface.supports_op  = dev_supports_op;
    g_mock_device_obj.iface.init_backend = dev_init_backend;
    g_mock_reg.iface.get_proc_address    = mapped_get_proc;
    if (getenv("TEST_MOCK_ROCM") && atoi(getenv("TEST_MOCK_ROCM")) != 0) {
        g_mock_reg.iface.get_name = [](ggml_backend_reg_t) { return "ROCm"; };
    }
    std::string all;
    static std::string * p_all = &all;
    llama_log_set([](ggml_log_level, const char * text, void *) { g_log += text; *p_all += text; }, nullptr);
    g_regions = MOCK_REGIONS_ALL;

    ggml_backend_dev_t devs[] = { g_mock_dev, nullptr };
    const llama_model_tensor_buft_override overrides[] = {
        { "blk\\.[0-9]+\\.ffn_(up|down|gate|gate_up)_exps\\.weight", &g_mock_host_buft },
        { nullptr, nullptr },
    };
    llama_model_params mp = llama_model_default_params();
    mp.devices               = devs;
    mp.tensor_buft_overrides = overrides;
    mp.n_gpu_layers          = 99;
    ggml_context_ptr stubs;
    gguf_context_ptr meta = make_gemma4_scaled_meta(stubs, false);
    llama_model_ptr model(llama_model_init_from_user(meta.get(), fill_deterministic_tensor, nullptr, mp));
    GGML_ASSERT(model != nullptr);
    const outcome o = run(model.get(), cache ? 24*(64*192 + 96*64)*sizeof(float) : 0, lend, nullptr);
    std::ofstream(path, std::ios::binary).write((const char *) o.logits.data(), o.logits.size()*sizeof(float));
    printf("RESULT ahead %zu chain %zu groups %zu grown %zu lookups %zu locks %zu back %zu held %zu wrong %zu\n", g_ahead, count(all, "prompt chain: uploaded beside the products"),
        count(all, "decode_layer_major: compute buffers"), o.n_grow, o.n_lookup, o.n_lock, o.n_unlock, g_locks.size(), g_n_bad);
    if (getenv("LLAMA_TEST_VERBOSE")) {
        fputs(all.c_str(), stderr);
    }
    return o.ok ? 0 : 1;
}

struct mapped_result {
    std::string data;
    size_t ahead = 0, chain = 0, groups = 0, grown = 0, lookups = 0, locks = 0, back = 0, held = 0, wrong = 0;
};

static bool run_child(const char * exe, const char * host_name, const char * control, bool cache, bool lend, mapped_result & r) {
    const std::string cmd = std::string("\"") + exe + "\" run test-moe-prompt-mapped.bin " + host_name + " " + control + (cache ? " 1" : " 0") + (lend ? " 1" : " 0") + " > test-moe-prompt-mapped.txt";
    if (std::system(cmd.c_str()) != 0) {
        fprintf(stderr, "FAIL: %s\n", cmd.c_str());
        return false;
    }
    std::ifstream f("test-moe-prompt-mapped.bin", std::ios::binary), t("test-moe-prompt-mapped.txt");
    r.data.assign(std::istreambuf_iterator<char>(f), {});
    const std::string text((std::istreambuf_iterator<char>(t)), {});
    const size_t p = text.find("RESULT ");
    return p != std::string::npos && sscanf(text.c_str() + p, "RESULT ahead %zu chain %zu groups %zu grown %zu lookups %zu locks %zu back %zu held %zu wrong %zu", &r.ahead, &r.chain, &r.groups,
        &r.grown, &r.lookups, &r.locks, &r.back, &r.held, &r.wrong) == 9;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc == 7 && strcmp(argv[1], "run") == 0) {
        return child(argv[2], argv[3], argv[4], atoi(argv[5]) != 0, atoi(argv[6]) != 0);
    }
    setenv("LLAMA_MOE_LAYER_MAJOR",           "auto", 1);
    setenv("LLAMA_MOE_LAYER_MAJOR_UB_MAX",    "4",    1);
    setenv("LLAMA_MOE_LAYER_MAJOR_LOG",       "1",    1);
    setenv("LLAMA_MOE_LAYER_MAJOR_WHOLE_MAX", "0",    1);
    setenv("GGML_SCHED_PREFETCH_MIN_BATCH",   "32",   1); // the smallest member of a group
    setenv("LLAMA_MOE_PROMPT_UP_DMA",         "0",    1);
    setenv("LLAMA_MOE_CACHE_DEVICE",          "1",    1);
    setenv("LLAMA_MOE_PROMPT_CHAIN",          "1",    1);
    for (const char * rocm : { "0", "1" }) {
        setenv("TEST_MOCK_ROCM", rocm, 1);
        const char * pinned = rocm[0] == '1' ? "ROCm_Host" : "CUDA_Host";
        for (const bool lend : { false, true }) {
            mapped_result ref;
            if (!run_child(argv[0], "CPU_Mapped", "none", false, false, ref)) {
                return 1;
            }
            struct arm { const char * name, * host, * mapped, * layer, * device, * control; bool ahead; };
            size_t n_pinned[2] = { 0, 0 };
            for (const arm & a : {
                    arm { "host buffer",                             pinned,       "0", "0", "1", "none", true  },
                    arm { "host buffer with CHAIN_LAYER",            pinned,       "0", "1", "1", "none", true  },
                    arm { "mapped",                                  "CPU_Mapped", "0", "0", "1", "none", false },
                    arm { "mapped, with the switch",                 "CPU_Mapped", "1", "0", "1", "none", true  },
                    arm { "mapped, with the switch and CHAIN_LAYER", "CPU_Mapped", "1", "1", "1", "none", true  },
                    arm { "mapped, not page-locked",                 "CPU_Mapped", "1", "0", "0", "none", false },
                    arm { "mapped, a wrong byte",                    "CPU_Mapped", "1", "0", "1", "byte", true  } }) {
                setenv("LLAMA_MOE_PROMPT_CHAIN_MAPPED", a.mapped, 1);
                setenv("LLAMA_MOE_PROMPT_CHAIN_LAYER",  a.layer,  1);
                setenv("LLAMA_MOE_CACHE_DEVICE",        a.device, 1);
                mapped_result r;
                if (!run_child(argv[0], a.host, a.control, true, lend, r)) {
                    return 1;
                }
                const bool same = !ref.data.empty() && ref.data == r.data;
                printf("test-moe-prompt-mapped: %s, %-40s %s: logits %s, %zu KiB up ahead, %zu groups with the chain of %zu, K/V grown %zu times, lookups on the device %zu, page locks %zu made, %zu given back\n",
                    rocm[0] == '1' ? "ROCm" : "CUDA", a.name, lend ? "lending" : "whole K/V", same ? "equal" : "different", r.ahead/1024, r.chain, r.groups, r.grown, r.lookups, r.locks, r.back);
                expect(same == (strcmp(a.control, "none") == 0), "the logits");
                expect((r.ahead > 0) == a.ahead && (r.chain > 0) == a.ahead, "uploads ahead");
                expect(r.groups > 0 && r.grown == (lend ? 4 : 0), "groups and growths");
                expect((r.lookups > 0) == (a.device[0] == '1') && r.locks == r.back && r.held == 0 && r.wrong == 0, "page locks");
                if (a.host == pinned) {
                    n_pinned[a.layer[0] - '0'] = r.ahead;
                } else if (a.ahead && same) { // after a wrong byte the products choose other experts
                    expect(r.ahead == n_pinned[a.layer[0] - '0'], "as much goes up ahead as from a host buffer");
                }
            }
        }
    }
    printf(g_fail == 0 ? "OK\n" : "FAIL: %d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
