// SPDX-License-Identifier: AGPL-3.0-only
// LLAMA_MOE_EXPERTS_AT: the expert products of a prompt read the experts of the MoE cache at their slots. On the mock GPU of
// test-moe-prompt-chain the logits of the prompts and of the tokens after them must be those of the usual copies bit for bit, and the cache
// must hold the right bytes (LLAMA_MOE_CACHE_SEED_CHECK): groups of ubatches and single ubatches, a small and a large cache, three expert
// tensors per layer and two, alone and with the switches that upload the other experts ahead.
// Three controls must change the logits: the mock GPU ignores the places, a wrong byte in a slot while the product reads it, and the experts
// whose slot is overwritten by the seed are not copied out first. The switches are read once, so each run is a process of its own
#define TEST_MOE_PROMPT_CHAIN_MAIN test_moe_prompt_chain_main
#include "test-moe-prompt-chain.cpp"
#undef main
#ifdef TEST_MOE_EXPERTS_AT_MAIN // included by another test
int TEST_MOE_EXPERTS_AT_MAIN(int argc, char ** argv);
#define main TEST_MOE_EXPERTS_AT_MAIN
#endif

struct at_state {
    const ggml_tensor *  w    = nullptr;
    const char *         base = nullptr;
    std::vector<int32_t> place;
    int                  n_left = 0;
};
static at_state g_at;

static int at_readers(const ggml_cgraph * graph, const ggml_tensor * w) {
    int n = 0;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (node->src[k] != nullptr && (node->src[k] == w || node->src[k]->view_src == w)) {
                if (node->op != GGML_OP_MUL_MAT_ID || k != 0 || node->ne[2] <= 32) {
                    return -1;
                }
                n++;
            }
        }
    }
    return n;
}

static bool mock_experts_at(ggml_backend_t backend, const ggml_cgraph * graph, const ggml_tensor * w, const void * base, const int32_t * place) {
    GGML_ASSERT(static_cast<MockStream *>(backend->context)->is_main);
    g_at.w      = nullptr;
    g_at.n_left = 0;
    if (graph == nullptr) {
        return true;
    }
    const int n = at_readers(graph, w);
    if (n <= 0 || base == nullptr) {
        return n > 0;
    }
    g_at = { w, (const char *) base, std::vector<int32_t>(place, place + w->ne[2]), n };
    return true;
}

static void * at_reg_get_proc(ggml_backend_reg_t reg, const char * name) {
    return strcmp(name, "ggml_backend_experts_at") == 0 ? (void *) &mock_experts_at : chain_reg_get_proc(reg, name);
}

static bool is_bank(const ggml_tensor * t) {
    return strncmp(t->name, "moe_cache", 9) == 0;
}

static bool at_copy_regions(ggml_backend_t backend, const ggml_backend_copy_region * regions, size_t n_regions) {
    if (g_control == "out" && n_regions > 0 && std::all_of(regions, regions + n_regions, [](const auto & r) { return is_bank(r.src) && !is_bank(r.dst); })) {
        return true;
    }
    return chain_copy_regions(backend, regions, n_regions);
}

static void * at_reg_get_proc_out(ggml_backend_reg_t reg, const char * name) {
    return strcmp(name, "ggml_backend_copy_regions_async") == 0 ? (void *) &at_copy_regions : at_reg_get_proc(reg, name);
}

// the products get their weights from the places when the stream comes to them
static ggml_status at_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    const int n = g_at.w != nullptr ? at_readers(cgraph, g_at.w) : 0;
    if (n == 0 || g_control == "place") {
        return mock_graph_compute(backend, cgraph);
    }
    GGML_ASSERT(n > 0 && n <= g_at.n_left);
    auto * s = static_cast<MockStream *>(backend->context);
    ggml_tensor * w = const_cast<ggml_tensor *>(g_at.w);
    void * data = w->data;
    auto tmp = std::make_shared<std::vector<char>>(ggml_nbytes(w));
    char * bad = nullptr;
    if (g_control == "slot") {
        const char * lo = (const char *) data;
        for (const int32_t p : g_at.place) {
            const char * at = g_at.base + p*w->nb[2];
            if (at < lo || at >= lo + ggml_nbytes(w)) {
                bad = const_cast<char *>(at) + (w->nb[2]/2 & ~(size_t) 3) + 3;
            }
        }
    }
    s->enqueue([w, tmp, bad, at = g_at]() {
        if (bad != nullptr) {
            *bad ^= 0x40;
        }
        for (size_t e = 0; e < at.place.size(); ++e) {
            memcpy(tmp->data() + e*w->nb[2], at.base + at.place[e]*w->nb[2], w->nb[2]);
        }
        if (bad != nullptr) {
            *bad ^= 0x40;
        }
        w->data = tmp->data();
    });
    const ggml_status st = mock_graph_compute(backend, cgraph);
    s->enqueue([w, tmp, data]() { w->data = data; });
    g_at.n_left -= n;
    if (g_at.n_left == 0) {
        g_at.w = nullptr;
    }
    return st;
}

static ggml_backend_t at_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_t b = chain_init_backend(dev, params);
    b->iface.graph_compute = at_graph_compute;
    return b;
}

static void at_hooks() {
    g_mock_reg.iface.get_proc_address    = at_reg_get_proc_out;
    g_mock_device_obj.iface.init_backend = at_init_backend;
}

struct at_result {
    std::string data;
    long long tensors = 0, read = 0, out = 0, into = 0, verified = 0, mismatches = -1;
    double    up = 0.0, known = 0.0;
};

static bool at_run(const char * exe, const char * model, const char * mode, int slots, const char * sw, const char * control, at_result & r) {
    set_env("LLAMA_MOE_EXPERTS_AT",     strchr(sw, 'a') ? "1" : "0");
    set_env("LLAMA_MOE_PROMPT_UP_DMA",  strchr(sw, 'u') ? "1" : "0");
    set_env("LLAMA_MOE_PROMPT_STAGE_ANY", strchr(sw, 'u') ? "1" : "0");
    set_env("LLAMA_MOE_CACHE_SEED_CHECK", strchr(sw, 's') ? "1" : "0"); // it waits after every prompt graph, so not in every run
    result c;
    if (!run_child(exe, model, mode, slots, strchr(sw, 'c') ? "1" : "0", strchr(sw, 'c') ? "1" : "0", control, c)) {
        return false;
    }
    r.data  = c.data;
    r.up    = c.up;
    r.known = c.known;
    std::ifstream t(std::string("test-moe-prompt-chain.") + model + "." + mode + "." + std::to_string(slots) + (strchr(sw, 'c') ? ".11." : ".00.") + control + ".txt");
    const std::string text((std::istreambuf_iterator<char>(t)), {});
    size_t p = text.find("experts at their slots: ");
    if (p != std::string::npos) {
        GGML_ASSERT(sscanf(text.c_str() + p, "experts at their slots: %lld tensors, %lld experts read in the MoE cache, %lld copied out first, %lld uploaded",
            &r.tensors, &r.read, &r.out, &r.into) == 4);
    }
    p = text.find("seed check total: ");
    if (p != std::string::npos) {
        GGML_ASSERT(sscanf(text.c_str() + p, "seed check total: %lld expert copies verified, %lld mismatches", &r.verified, &r.mismatches) == 2);
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc == 7 && strcmp(argv[1], "run") == 0) {
        g_hooks = at_hooks;
        return test_moe_prompt_chain_main(argc, argv);
    }
    set_env("LLAMA_MOE_LAYER_MAJOR_UB_MAX",    "8");
    set_env("LLAMA_MOE_LAYER_MAJOR_LOG",       "1");
    set_env("LLAMA_MOE_LAYER_MAJOR_WHOLE_MAX", "0");
    bool ok = true;
    int n_out = 0, n_cases = 0;
    auto check = [&](bool cond, const char * what) {
        if (!cond) {
            printf("FAIL: %s\n", what);
            ok = false;
        }
    };
    for (const char * model : { "qwen3moe", "gemma4" }) {
        for (const char * mode : { "group", "single" }) {
            for (int slots : { 24, 40 }) {
                at_result ref, ref_s;
                if (!at_run(argv[0], model, mode, slots, "", "none", ref) || !at_run(argv[0], model, mode, slots, "s", "none", ref_s)) {
                    return 1;
                }
                check(ref.tensors == 0 && ref.data == ref_s.data && ref_s.verified > 0 && ref_s.mismatches == 0, "the runs without the switch");
                bool out = false; // a seed overwrites slots that the product needs
                for (const char * sw : { "a", "as", "ac", "au" }) {
                    at_result r;
                    if (!at_run(argv[0], model, mode, slots, sw, "none", r)) {
                        return 1;
                    }
                    const bool same = !ref.data.empty() && ref.data == r.data;
                    printf("test-moe-experts-at: %s, %s, %d slots, switches %s: logits %s; %lld tensors, %lld experts read at their slot, %lld copied out first, "
                           "%lld uploaded into their slot; %lld seeded experts verified, %lld wrong; MiB ahead %.2f %.2f\n",
                        model, mode, slots, sw, same ? "equal" : "DIFFERENT", r.tensors, r.read, r.out, r.into, r.verified, r.mismatches, r.known, r.up);
                    check(same, "the logits changed");
                    check(r.tensors > 0 && r.read > 0 && r.into > 0, "experts must be read at old and at new slots");
                    out = r.out > 0;
                    check(strchr(sw, 's') == nullptr || (r.verified == ref_s.verified && r.mismatches == 0), "the cache");
                    check((strchr(sw, 'c') != nullptr) == (r.known > 0.0), "experts uploaded ahead");
                }
                n_cases++;
                n_out += out;
                for (const char * control : { "place", "slot", "out" }) {
                    at_result r;
                    if (!out && strcmp(control, "out") == 0) {
                        printf("test-moe-experts-at: %s, %s, %d slots, control \"out\": nothing is copied out of a slot here\n", model, mode, slots);
                        continue;
                    }
                    if (!at_run(argv[0], model, mode, slots, "a", control, r)) {
                        return 1;
                    }
                    const bool same = ref.data == r.data;
                    printf("test-moe-experts-at: %s, %s, %d slots, control \"%s\": logits %s\n", model, mode, slots, control, same ? "equal" : "different, found");
                    check(!same, "a control was not found");
                }
            }
        }
    }
    printf("test-moe-experts-at: experts copied out of a slot in %d of %d cases\n", n_out, n_cases);
    check(n_out >= n_cases - 2, "most cases must copy experts out of a slot");
    printf(ok ? "OK\n" : "FAIL\n");
    return ok ? 0 : 1;
}
