// SPDX-License-Identifier: AGPL-3.0-only
// LLAMA_MOE_PROMPT_CHAIN_LAYER: the experts of a whole layer are uploaded before its routing is known, into slots that the MoE cache gives for the
// prompt. On the mock GPU of test-moe-prompt-chain the logits of the prompts must be those of the usual copies bit for bit, and so must those of
// the tokens after them, which read the experts that came back into these slots: a small and a large cache, three expert tensors per layer and
// two, alone, with the products that read the cache at its slots, with the routing read once, and with places as small as one expert.
// Four controls must change the logits: a wrong byte in a place, a missing wait for the upload, a missing wait for the last read of a place, and
// a wrong byte in the experts that come back. The switches are read once, so each run is a process of its own
// LLAMA_MOE_PROMPT_PACE: the size of the guesses, never a value
#define TEST_MOE_EXPERTS_AT_MAIN test_moe_experts_at_main
#include "test-moe-experts-at.cpp"
#undef main
#ifdef TEST_MOE_PROMPT_LAYER_MAIN // included by another test
int TEST_MOE_PROMPT_LAYER_MAIN(int argc, char ** argv);
#define main TEST_MOE_PROMPT_LAYER_MAIN
#endif
static void (* g_layer_hooks)() = nullptr; // it changes the mock GPU further

#include <map>

static int       g_layer = -1; // the layer whose experts were copied last for a product
static long long g_ahead = 0;  // uploads of up or down experts before the routing of their layer was read
static std::map<const ggml_tensor *, int> g_place; // the tensors with places of the upload queue: the layer whose experts went there last

static bool layer_copy_regions(ggml_backend_t backend, const ggml_backend_copy_region * regions, size_t n_regions) {
    if (!at_copy_regions(backend, regions, n_regions)) {
        return false;
    }
    auto * s = static_cast<MockStream *>(backend->context);
    for (size_t i = 0; i < n_regions; ++i) {
        int il = -1;
        if (const auto it = g_place.find(regions[i].src); s->is_main && it != g_place.end()) {
            g_layer = it->second; // a product takes experts from a place
        } else if (sscanf(regions[i].src->name, "blk.%d.", &il) == 1) {
            if (s->is_main) {
                g_layer = il;
                continue;
            }
            g_place[regions[i].dst] = il;
            if (il > g_layer && (strstr(regions[i].src->name, "ffn_up_exps") || strstr(regions[i].src->name, "ffn_down_exps"))) {
                g_ahead++;
                break;
            }
        }
    }
    if (g_control == "byte" && !s->is_main) {
        for (size_t i = 0; i < n_regions; ++i) {
            if (is_bank(regions[i].dst) && regions[i].size > 0) {
                char * p = (char *) regions[i].dst->data + regions[i].dst_offset + (regions[i].size/2 & ~(size_t) 3) + 3;
                s->enqueue([p]() { *p ^= 0x40; });
            }
        }
    }
    return true;
}

static void * layer_reg_get_proc(ggml_backend_reg_t reg, const char * name) {
    return strcmp(name, "ggml_backend_copy_regions_async") == 0 ? (void *) &layer_copy_regions : at_reg_get_proc(reg, name);
}

static void (* layer_set_async)(ggml_backend_t, ggml_tensor *, const void *, size_t, size_t) = nullptr;

static void layer_set_tensor_async(ggml_backend_t backend, ggml_tensor * t, const void * data, size_t offset, size_t size) {
    layer_set_async(backend, t, data, offset, size);
    if (g_control == "back" && is_bank(t) && size == t->nb[2]) {
        char * p = (char *) t->data + offset + (size/2 & ~(size_t) 3) + 3;
        static_cast<MockStream *>(backend->context)->enqueue([p]() { *p ^= 0x40; });
    }
}

static ggml_backend_t layer_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_t b = at_init_backend(dev, params);
    layer_set_async = b->iface.set_tensor_async;
    b->iface.set_tensor_async = layer_set_tensor_async;
    return b;
}

static void layer_hooks() {
    g_mock_reg.iface.get_proc_address    = layer_reg_get_proc;
    g_mock_device_obj.iface.init_backend = layer_init_backend;
    if (g_layer_hooks != nullptr) {
        g_layer_hooks();
    }
}

struct layer_result {
    result    c;
    long long n_places = 0, n_lent = 0, n_back = 0, n_ahead = 0, read = 0;
    long long n_paced = 0; // guesses with a size of their own
};

// c: LLAMA_MOE_PROMPT_CHAIN, l: LLAMA_MOE_PROMPT_CHAIN_LAYER, a: LLAMA_MOE_EXPERTS_AT, o: LLAMA_MOE_PROMPT_IDS_ONCE, p: LLAMA_MOE_PROMPT_PACE
static bool layer_run(const char * exe, const char * model, int slots, const char * sw, const char * control, layer_result & r) {
    set_env("LLAMA_MOE_PROMPT_PACE",        strchr(sw, 'p') ? "1" : "0");
    set_env("LLAMA_MOE_PROMPT_CHAIN_LAYER", strchr(sw, 'l') ? "1" : "0");
    set_env("LLAMA_MOE_EXPERTS_AT",         strchr(sw, 'a') ? "1" : "0");
    const char * chain = strchr(sw, 'c') ? "1" : "0", * once = strchr(sw, 'o') ? "1" : "0";
    if (!run_child(exe, model, "group", slots, chain, once, control, r.c)) {
        return false;
    }
    std::ifstream t(std::string("test-moe-prompt-chain.") + model + ".group." + std::to_string(slots) + "." + chain + once + "." + control + ".txt");
    const std::string text((std::istreambuf_iterator<char>(t)), {});
    const size_t p = text.find("PLACES ");
    GGML_ASSERT(p != std::string::npos && sscanf(text.c_str() + p, "PLACES %lld lent %lld back %lld ahead %lld paced %lld", &r.n_places, &r.n_lent, &r.n_back, &r.n_ahead, &r.n_paced) == 5);
    const size_t q = text.find("experts at their slots: ");
    if (q != std::string::npos) {
        long long n = 0;
        GGML_ASSERT(sscanf(text.c_str() + q, "experts at their slots: %lld tensors, %lld experts", &n, &r.read) == 2);
    }
    return true;
}

static long long count_lines(const char * key) {
    long long n = 0;
    for (size_t p = g_log.find(key); p != std::string::npos; p = g_log.find(key, p + 1)) {
        n++;
    }
    return n;
}

static long long n_paced() {
    long long sum = 0, n = 0;
    for (size_t p = g_log.find("prompt chain: paced "); p != std::string::npos; p = g_log.find("prompt chain: paced ", p + 1)) {
        sum += sscanf(g_log.c_str() + p, "prompt chain: paced %lld", &n) == 1 ? n : 0;
    }
    return sum;
}

int main(int argc, char ** argv) {
    if (argc == 7 && strcmp(argv[1], "run") == 0) {
        g_hooks = layer_hooks;
        const int rc = test_moe_prompt_chain_main(argc, argv);
        printf("PLACES %lld lent %lld back %lld ahead %lld paced %lld\n", count_lines(", in the MoE cache"), count_lines("slots for the uploads of a prompt"),
            count_lines("prompt loan returned"), g_ahead, n_paced());
        return rc;
    }
    set_env("LLAMA_MOE_LAYER_MAJOR_UB_MAX",    "4"); // several groups per prompt
    set_env("LLAMA_MOE_LAYER_MAJOR_LOG",       "1");
    set_env("LLAMA_MOE_LAYER_MAJOR_WHOLE_MAX", "0");
    set_env("LLAMA_MOE_PROMPT_UP_DMA",         "0");
    bool ok = true;
    auto check = [&](bool cond, const char * what) {
        if (!cond) {
            printf("FAIL: %s\n", what);
            ok = false;
        }
    };
    for (const char * model : { "qwen3moe", "gemma4" }) {
        for (int slots : { 30, 44 }) {
            layer_result ref, one;
            if (!layer_run(argv[0], model, slots, "", "none", ref) || !layer_run(argv[0], model, slots, "c", "none", one)) {
                return 1;
            }
            printf("test-moe-prompt-layer: %s, %d slots, without the switch: logits %s, places %lld / %lld, uploads of up or down experts before the routing %lld / %lld\n", model, slots,
                ref.c.data == one.c.data ? "equal" : "DIFFERENT", ref.n_places + ref.n_lent, one.n_places + one.n_lent, ref.n_ahead, one.n_ahead);
            check(ref.c.data == one.c.data && one.c.known > 0.0 && ref.n_lent + one.n_lent + ref.n_places + one.n_places + ref.n_ahead + one.n_ahead == 0, "the runs without the switch");
            for (const char * sw : { "cl", "clo", "cla", "claos", "clp", "claosp" }) {
                layer_result r;
                set_env("LLAMA_MOE_CACHE_SEED_CHECK", strchr(sw, 's') ? "1" : "0");
                if (!layer_run(argv[0], model, slots, sw, "none", r)) {
                    return 1;
                }
                set_env("LLAMA_MOE_CACHE_SEED_CHECK", "0");
                const bool same = !ref.c.data.empty() && ref.c.data == r.c.data;
                printf("test-moe-prompt-layer: %s, %d slots, switches %s: logits %s; %lld groups with places, given %lld times, back %lld times; MiB beside the products %.2f, "
                       "guessed %.2f (%.2f used), waited %.2f; %lld uploads of up or down experts before the routing; %lld experts read at their slot, %lld guesses paced\n",
                    model, slots, sw, same ? "equal" : "DIFFERENT", r.n_places, r.n_lent, r.n_back, r.c.known, r.c.guessed, r.c.used, r.c.waited, r.n_ahead, r.read, r.n_paced);
                check(same, "the logits changed");
                check(r.n_places > 5 && r.n_lent > 1 && r.n_lent < r.n_places && r.n_lent == r.n_back, "the cache gives the places once per prompt and takes them back");
                check(r.n_ahead > r.n_places, "up and down experts uploaded before their routing");
                check(r.c.known > 0.0 && r.c.used > 0.0 && r.c.used <= r.c.guessed, "uploaded experts");
                check((strchr(sw, 'a') != nullptr) == (r.read > 0), "experts read at their slot");
                check((strchr(sw, 'p') != nullptr) == (r.n_paced > 0), "guesses with a size of their own");
            }
            for (const char * control : { "byte", "ready", "released", "back" }) {
                layer_result r;
                if (!layer_run(argv[0], model, slots, "cl", control, r)) {
                    return 1;
                }
                const bool same = ref.c.data == r.c.data;
                printf("test-moe-prompt-layer: %s, %d slots, control \"%s\": logits %s\n", model, slots, control, same ? "equal" : "different, found");
                check(!same, "a control was not found");
            }
        }
    }
    printf(ok ? "OK\n" : "FAIL\n");
    return ok ? 0 : 1;
}
