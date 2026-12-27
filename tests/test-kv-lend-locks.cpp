// SPDX-License-Identifier: AGPL-3.0-only
// A KV lend growth makes the MoE cache again. The host experts stay page-locked meanwhile (llama_moe_cache::hold_host_locks): locking
// 45 GiB again takes 2 to 4 s. On the mock GPU of test-moe-cache-loop-logits, with a host_map that counts like the one of the CUDA backend:
//   - 20 growths over 5 chats lock each host buffer once per chat, never twice at the same time, and leave nothing locked;
//   - LLAMA_KV_LEND_KEEP_LOCKS=0 (the control) locks them again at each growth;
//   - when the lock cannot be handed over, or the new cache gets no mapping, the growth works as before;
//   - a growth that finds no device memory leaves nothing locked either;
//   - LLAMA_KV_LEND_SHRINK: the KV of a new chat goes back to its first step, and that does not lock them again either;
//   - a MoE cache that a failed growth left small gets its size back at the start of a request, once there is memory again, not before and
//     not inside a reply (LLAMA_KV_LEND_CACHE_RETRY=0, the control: it stays small until the next growth);
//   - the logits are bit-identical in every case.
int test_moe_cache_loop_logits_main();
#define main test_moe_cache_loop_logits_main
#include "test-moe-cache-loop-logits.cpp"
#undef main
#ifdef TEST_KV_LEND_LOCKS_MAIN // included by another test
int TEST_KV_LEND_LOCKS_MAIN();
#define main TEST_KV_LEND_LOCKS_MAIN
#endif

#include <climits>
#include <map>

// device memory with a limit

static size_t g_cap  = SIZE_MAX;
static size_t g_used = 0;

static void dev_free_buffer(ggml_backend_buffer_t buffer) {
    if (buffer->buft == &g_mock_dev_buft) {
        g_used -= std::min(g_used, buffer->size);
    }
    mock_buf_free(buffer);
}

static ggml_backend_buffer_t dev_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    if (g_used + size > g_cap) {
        return nullptr;
    }
    ggml_backend_buffer_t buf = mock_dev_buft_alloc(buft, size);
    g_used += buf ? size : 0;
    return buf;
}

static void dev_memory(ggml_backend_dev_t, size_t * free_b, size_t * total_b) {
    const size_t cap = g_cap == SIZE_MAX ? (size_t) 8 << 30 : g_cap;
    *free_b  = cap > g_used ? cap - g_used : 0;
    *total_b = cap;
}

// page locks, as in ggml_cuda_host_map

struct host_lock {
    size_t size;
    int    refs;
};
static std::map<char *, host_lock> g_locks;
static size_t g_n_lock = 0, g_n_unlock = 0, g_n_bad = 0;
static int    g_map_calls = 0;
static int    g_refuse_at = -1; // refuse from this call of host_map on
static int    g_refuse_n  = 0;  // this many calls

static void * host_map(ggml_backend_dev_t, void * buffer, size_t size, bool * registered) {
    *registered = false;
    const int call = g_map_calls++;
    if (g_refuse_at >= 0 && call >= g_refuse_at && call < g_refuse_at + g_refuse_n) {
        return nullptr;
    }
    const auto it = g_locks.find((char *) buffer);
    if (it != g_locks.end()) {
        if (size > it->second.size) {
            return nullptr;
        }
        it->second.refs++;
        *registered = true;
        return buffer;
    }
    for (const auto & [p, l] : g_locks) {
        g_n_bad += (char *) buffer < p + l.size && p < (char *) buffer + size; // a second lock of the same pages
    }
    g_locks[(char *) buffer] = { size, 1 };
    g_n_lock++;
    *registered = true;
    return buffer;
}

static void host_unmap(void * buffer) {
    const auto it = g_locks.find((char *) buffer);
    if (it == g_locks.end()) {
        g_n_bad++;
        return;
    }
    if (--it->second.refs == 0) {
        g_locks.erase(it);
        g_n_unlock++;
    }
}

static size_t g_n_lookup = 0, g_n_fill = 0;

// GGML_OP_MOE_CACHE_LOOKUP: the CPU backend has no such op, so the mock runs it as a custom op that finds the parameters here
static std::map<const ggml_tensor *, std::vector<int32_t>> g_lookup_params;

static void op_lookup(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return; // every thread calls it
    }
    const std::vector<int32_t> & p = g_lookup_params.at(dst);
    const int il = p[0], n_banks = p[1];
    const ggml_tensor * ids = dst->src[0];
    ggml_tensor * tmap = dst->src[1], * tst = dst->src[2];
    const int n_ids = (int) ggml_nelements(ids), ne0 = (int) ids->ne[0], n_expert = (int) tmap->ne[0];
    const int n_slots = (int) ((ggml_nelements(tst) - 8)/3);
    int32_t * state = (int32_t *) tst->data, * map = (int32_t *) tmap->data, * row = map + (size_t) il*n_expert;
    int32_t * key_of = state + 8, * ref = key_of + n_slots, * pin = ref + n_slots;
    int32_t * out = (int32_t *) dst->data, * fill_e = out + n_ids + ne0, * fill_s = fill_e + n_ids;
    const int32_t * id = (const int32_t *) ids->data;
    g_n_lookup++;

    const int32_t epoch = ++state[1];
    std::vector<int32_t> miss;
    uint64_t n_hit = 0;
    for (int i = 0; i < n_ids; ++i) {
        const int32_t s = row[id[i]];
        if (s >= 0) {
            GGML_ASSERT(s < n_slots && key_of[s] == il*n_expert + id[i]);
            ref[s] = 1;
            n_hit += pin[s] != epoch;
            pin[s] = epoch;
        } else if (std::find(miss.begin(), miss.end(), id[i]) == miss.end()) {
            miss.push_back(id[i]);
        }
    }
    int h = state[0];
    GGML_ASSERT(h < n_slots);
    for (size_t j = 0; j < miss.size(); ) {
        const int s = h;
        h = h + 1 < n_slots ? h + 1 : 0;
        if (pin[s] == epoch) {
            continue;
        }
        if (ref[s]) {
            ref[s] = 0;
            continue;
        }
        if (key_of[s] >= 0) {
            map[key_of[s]] = -1;
        }
        const int32_t e = miss[j];
        key_of[s] = il*n_expert + e;
        ref[s]    = 1;
        pin[s]    = epoch;
        row[e]    = s;
        fill_e[j] = e;
        fill_s[j] = s;
        for (int b = 0; b < n_banks; ++b) {
            const ggml_tensor * bank = dst->src[3 + b];
            const char * host = nullptr;
            memcpy(&host, &p[2 + 2*b], sizeof(host));
            memcpy((char *) bank->data + s*bank->nb[2], host + e*bank->nb[2], bank->nb[2]);
        }
        g_n_fill++;
        j++;
    }
    state[0]   = h;
    out[n_ids] = (int32_t) miss.size();
    uint64_t cnt[2];
    memcpy(cnt, state + 2, sizeof(cnt));
    cnt[0] += n_hit;
    cnt[1] += miss.size();
    memcpy(state + 2, cnt, sizeof(cnt));
    for (int i = 0; i < n_ids; ++i) {
        out[i] = row[id[i]];
    }
}

static bool dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    return op->op == GGML_OP_MOE_CACHE_LOOKUP || (op->op != GGML_OP_CUSTOM && mock_dev_supports_op(dev, op));
}

static ggml_status dev_graph_compute(ggml_backend_t backend, ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * t = gf->nodes[i];
        if (t->op == GGML_OP_MOE_CACHE_LOOKUP) {
            drain_all_live_streams(); // a queued graph may still use the parameters of an op at the same address
            g_lookup_params[t].assign(t->op_params, t->op_params + 10);
            t->op = GGML_OP_CUSTOM;
            const ggml_custom_op_params p = { op_lookup, 1, nullptr };
            memcpy(t->op_params, &p, sizeof(p));
        }
    }
    const ggml_status res = mock_graph_compute(backend, gf);
    drain_all_live_streams();
    return res;
}

static ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_t b = mock_dev_init_backend(dev, params);
    b->iface.graph_compute = dev_graph_compute;
    return b;
}

static void * dev_get_proc(ggml_backend_reg_t reg, const char * name) {
    if (strcmp(name, "ggml_backend_host_map")   == 0) { return (void *) host_map;   }
    if (strcmp(name, "ggml_backend_host_unmap") == 0) { return (void *) host_unmap; }
    return mock_reg_get_proc(reg, name);
}

// one chat past every growth step

static bool g_last_logits = false; // only of the last token of a batch, as for a prompt: ubatches with an output in every row form no groups

struct outcome {
    std::vector<float> logits;
    size_t n_grow = 0, n_failed = 0;
    size_t n_lock = 0, n_unlock = 0; // page locks made and given back, from the load to the end
    int    n_load = 0;               // calls of host_map up to the first decode
    size_t n_lookup = 0;
    size_t n_shrink = 0;
    bool   ok = true;
};

static size_t count(const std::string & s, const char * what) {
    size_t n = 0;
    for (size_t p = s.find(what); p != std::string::npos; p = s.find(what, p + 1)) {
        n++;
    }
    return n;
}

static outcome run(llama_model * model, size_t cache, bool lend, const char * keep, bool once = false, int refuse_at = -1, int refuse_n = 0, long free_kib = LONG_MAX, bool back = false) {
    lend ? setenv("LLAMA_KV_LEND", "256", 1) : unsetenv("LLAMA_KV_LEND");
    keep ? setenv("LLAMA_KV_LEND_KEEP_LOCKS", keep, 1) : unsetenv("LLAMA_KV_LEND_KEEP_LOCKS");
    once ? setenv("LLAMA_KV_LEND_GROW_ONCE", "1", 1) : unsetenv("LLAMA_KV_LEND_GROW_ONCE");
    back ? setenv("LLAMA_KV_LEND_KEEP",   "1", 1) : unsetenv("LLAMA_KV_LEND_KEEP"); // the mock maps no chunks: the cache is made again each time
    back ? setenv("LLAMA_KV_LEND_SHRINK", "1", 1) : unsetenv("LLAMA_KV_LEND_SHRINK");
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 4096;
    cp.n_batch         = 192;
    cp.n_ubatch        = 64;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.kv_unified      = true;
    cp.swa_full        = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.moe_cache_size  = cache;

    g_log.clear();
    g_map_calls = 0;
    g_refuse_at = -1;
    outcome res;
    const size_t lock0 = g_n_lock, unlock0 = g_n_unlock, lookup0 = g_n_lookup;
    {
        llama_context_ptr ctx(llama_init_from_model(model, cp));
        GGML_ASSERT(ctx != nullptr);
        res.n_load = g_map_calls;
        if (refuse_at >= 0) {
            g_refuse_at = g_map_calls + refuse_at;
            g_refuse_n  = refuse_n;
        }
        g_cap = free_kib == LONG_MAX ? SIZE_MAX : g_used + free_kib*1024; // < 0: another program took memory, a growth finds less than the cache frees
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        std::mt19937 gen(42);
        llama_batch batch = llama_batch_init(cp.n_batch, 0, 1);
        const int n_total = 2200; // 256 -> 512 -> 1024 -> 2048 -> 4096 cells
        for (int pos = 0; pos < n_total && res.ok; ) {
            const int n_left = (pos < 900 ? 900 : n_total) - pos;
            const int n = pos < 900 ? std::min(n_left, 192) : std::min(n_left, pos % 5 == 0 ? 120 : 1 + (int) (gen() % 8));
            if (pos == 0 && once) {
                llama_kv_lend_prepare(ctx.get(), 900);
            }
            batch.n_tokens = 0;
            for (int i = 0; i < n; ++i) {
                batch_add(batch, (llama_token) (((pos/300)*23 + gen() % 14) % std::min(n_vocab, 128)), pos + i);
                batch.logits[i] = !g_last_logits || i == n - 1;
            }
            res.ok = llama_decode(ctx.get(), batch) == 0;
            for (int i = 0; i < n && res.ok; ++i) {
                if (!batch.logits[i]) {
                    continue;
                }
                const float * l = llama_get_logits_ith(ctx.get(), i);
                res.logits.insert(res.logits.end(), l, l + n_vocab);
            }
            pos += n;
        }
        // two short new chats: the second one finds a short request before it
        for (int chat = 0; chat < 2 && back && res.ok; ++chat) {
            res.ok = llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1);
            llama_kv_lend_trim(ctx.get(), 100);
            batch.n_tokens = 0;
            for (int i = 0; i < 100; ++i) {
                batch_add(batch, (llama_token) (gen() % std::min(n_vocab, 128)), i);
            }
            res.ok = res.ok && llama_decode(ctx.get(), batch) == 0;
            for (int i = 0; i < 100 && res.ok; ++i) {
                const float * l = llama_get_logits_ith(ctx.get(), i);
                res.logits.insert(res.logits.end(), l, l + n_vocab);
            }
        }
        llama_batch_free(batch);
    }
    g_cap        = SIZE_MAX;
    g_refuse_at  = -1;
    res.n_failed = count(g_log, "KV lend: growth failed");
    res.n_grow   = count(g_log, "KV lend: growth ") - res.n_failed;
    res.n_shrink = count(g_log, "KV lend: shrink ");
    res.n_lock   = g_n_lock - lock0;
    res.n_unlock = g_n_unlock - unlock0;
    res.n_lookup = g_n_lookup - lookup0;
    return res;
}

static int g_fail = 0;

static void expect(bool ok, const char * what) {
    if (!ok) {
        printf("  FAIL: %s\n", what);
        g_fail++;
    }
}

#include "test-kv-lend-retry.h"

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    ggml_backend_load_all();
    llama_backend_init();
    init_mock_gpu();
    g_mock_buf_iface.free_buffer         = dev_free_buffer;
    g_mock_dev_buft.iface.alloc_buffer   = dev_alloc;
    g_mock_device_obj.iface.get_memory   = dev_memory;
    g_mock_device_obj.iface.supports_op  = dev_supports_op;
    g_mock_device_obj.iface.init_backend = dev_init_backend;
    g_mock_reg.iface.get_proc_address    = dev_get_proc;
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        g_log += text;
        if (level >= GGML_LOG_LEVEL_ERROR || getenv("LLAMA_TEST_VERBOSE")) {
            fputs(text, stderr);
        }
    }, nullptr);
    setenv("LLAMA_MOE_CACHE_DEVICE", "1", 1);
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
    const size_t cache = 40*(64*192 + 96*64)*sizeof(float);

    const outcome ref = run(model.get(), 0, false, nullptr);
    auto show = [&](const char * name, const outcome & o) {
        size_t n_diff = o.logits.size() > ref.logits.size() ? 1 : 0;
        for (size_t i = 0; i < std::min(o.logits.size(), ref.logits.size()); ++i) {
            n_diff += memcmp(&o.logits[i], &ref.logits[i], sizeof(float)) != 0;
        }
        printf("%-44s growths %zu (failed %zu), page locks made %zu, given back %zu, still held %zu, wrong %zu, lookups on the device %zu, %zu of %zu logits differ\n",
            name, o.n_grow, o.n_failed, o.n_lock, o.n_unlock, g_locks.size(), g_n_bad, o.n_lookup, n_diff, o.logits.size());
        expect(n_diff == 0 && o.logits.size() > 0, "the logits differ");
        expect(g_locks.empty() && o.n_lock == o.n_unlock, "memory is still page-locked");
        expect(g_n_bad == 0, "the same memory was locked twice, or unlocked too often");
    };

    size_t n_buf = 0;
    {
        const outcome o = run(model.get(), cache, false, nullptr);
        show("cache", o);
        n_buf = o.n_lock;
        expect(n_buf > 0 && o.n_lookup > 0 && o.logits.size() == ref.logits.size(), "the host experts are not mapped");
    }
    size_t n_grow = 0;
    for (int i = 0; i < 5; ++i) {
        const outcome o = run(model.get(), cache, true, nullptr);
        show("lending", o);
        n_grow += o.n_grow;
        expect(o.n_grow == 4 && o.n_failed == 0, "4 growths");
        expect(o.n_lock == n_buf, "a growth locked the host experts again");
        expect(o.n_lookup > 0 && o.logits.size() == ref.logits.size(), "the device lookup is gone");
    }
    expect(n_grow == 20, "20 growths");
    const outcome ctl = run(model.get(), cache, true, "0");
    show("lending, KEEP_LOCKS=0 (control)", ctl);
    expect(ctl.n_lock == 5*n_buf, "control: a lock at the load and at each of the 4 growths");
    // the first growth: n_buf calls to hold the locks, then n_buf of the new cache
    const outcome no_hold = run(model.get(), cache, true, nullptr, false, 0, (int) n_buf);
    show("lending, the lock is not handed over", no_hold);
    expect(no_hold.n_grow == 4 && no_hold.n_lock == 2*n_buf, "locked again once, as before");
    const outcome no_map = run(model.get(), cache, true, nullptr, false, (int) n_buf, 1);
    show("lending, the new cache gets no mapping", no_map);
    expect(no_map.n_grow == 4 && no_map.logits.size() == ref.logits.size(), "the chat goes on");
    size_t n_failed = 0;
    for (long free_kib = 512; free_kib >= -3584; free_kib -= 256) {
        const outcome o = run(model.get(), cache, true, nullptr, false, -1, 0, free_kib);
        show(("lending, " + std::to_string(free_kib) + " KiB of free device memory").c_str(), o);
        n_failed += o.n_failed;
    }
    expect(n_failed > 0, "no growth ran out of device memory");
    test_retry(model.get(), cache, false);
    expect(g_locks.empty() && g_n_bad == 0, "retry: memory is still page-locked, or was locked twice");
    const outcome once = run(model.get(), cache, true, nullptr, true);
    show("lending, LLAMA_KV_LEND_GROW_ONCE=1", once);
    expect(once.n_grow == 3 && once.n_lock == n_buf, "one growth for the first prompt");
    const outcome ref_back = run(model.get(), 0, false, nullptr, false, -1, 0, LONG_MAX, true);
    for (const char * keep : { (const char *) nullptr, "0" }) {
        const outcome o = run(model.get(), cache, true, keep, false, -1, 0, LONG_MAX, true);
        printf("%-44s growths %zu, shrinks %zu, page locks made %zu, given back %zu, still held %zu, wrong %zu\n",
            keep == nullptr ? "lending, LLAMA_KV_LEND_SHRINK=1" : "lending, SHRINK=1, KEEP_LOCKS=0 (control)",
            o.n_grow, o.n_shrink, o.n_lock, o.n_unlock, g_locks.size(), g_n_bad);
        expect(ref_back.logits.size() > ref.logits.size() && o.logits.size() == ref_back.logits.size() &&
            memcmp(o.logits.data(), ref_back.logits.data(), o.logits.size()*sizeof(float)) == 0, "the logits differ after the way back");
        expect(o.n_grow == 4 && o.n_shrink == 1, "4 growths and one way back");
        expect(g_locks.empty() && o.n_lock == o.n_unlock && g_n_bad == 0, "memory is still page-locked, or was locked twice");
        expect(keep == nullptr ? o.n_lock == n_buf : o.n_lock == 7*n_buf, "locks: one for the chat; control: twice at the load, one per growth, one for the way back");
    }
    printf(g_fail == 0 ? "OK\n" : "FAIL: %d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
