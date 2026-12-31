// SPDX-License-Identifier: AGPL-3.0-only
// LLAMA_KV_LEND_KEEP=1: a KV growth that takes memory from the ends of the banks of the MoE cache and keeps its other experts
// (llama_context::kv_lend_grow_keep, llama_moe_cache::resize), on the mock GPU of test-moe-cache-loop-logits, which gets here
//   - device memory with a limit, and chunk-mapped buffers whose unmapped chunks cannot be touched (a read or a write there crashes),
//   - the two lookups that run on a device: within the graph (ggml_internal_cache_assign / _fill / _book) and GGML_OP_MOE_CACHE_LOOKUP.
// One chat of small and large batches passes every growth step. Its logits must be bit-identical without a cache, with a cache and no
// lending, with lending, and with lending and the kept cache; every growth must keep the cache, and every cached slot must hold its expert.
//
// usage: test-kv-lend-keep [model.gguf]     (only the metadata of the file is used, with more experts; e.g. a qwen4exp one of
//                                            test-llama-archs, whose memory has an indexer cache and recurrent states)
// LLAMA_TEST_FAULT_ALL=1: test-kv-lend-fault.h for every model and lookup, not only for one
int test_moe_cache_loop_logits_main();
#define main test_moe_cache_loop_logits_main
#include "test-moe-cache-loop-logits.cpp"
#include "../src/llama-ext.h"
#undef main

#ifdef KV_LEND_R15 // see test-kv-lend-fault.h
static void llama_kv_lend_trim   (llama_context *, uint32_t) {}
static void llama_kv_lend_prepare(llama_context *, uint32_t) {}
#endif

#if defined(_WIN32)
int main() {
    printf("test-kv-lend-keep: skipped, needs mmap\n");
    return 0;
}
#else
#include <sys/mman.h>
#include <unistd.h>

#include <map>

#ifdef __GLIBC__
#include <malloc.h>
#endif

// device memory

static const char * g_keep = getenv("LLAMA_TEST_KEEP") ? getenv("LLAMA_TEST_KEEP") : "1"; // LLAMA_KV_LEND_KEEP of the arms that keep the cache
static size_t g_cap  = SIZE_MAX;
static size_t g_used = 0;

// see test-kv-lend-fault.h: the allocations are counted, the ones from g_alloc_fail_at on are refused
static long g_alloc_n = 0, g_alloc_fail_at = -1, g_alloc_fail_n = 0;

static bool alloc_refused() {
    const long i = g_alloc_n++;
    return g_alloc_fail_at >= 0 && i >= g_alloc_fail_at && i - g_alloc_fail_at < g_alloc_fail_n;
}

// see test-kv-lend-hog.h: before an allocation another program takes the free memory but g_hog bytes, g_hog_n times (0: half of the
// free memory, once)
static size_t g_hog = SIZE_MAX;
static size_t g_hog_cap = 0; // the memory of the device before that
static long   g_hog_n = 0, g_n_hog = 0;

static void hog() {
    if (g_hog != SIZE_MAX && g_hog_n == 0 && g_n_hog == 0) {
        g_cap = g_used + (g_hog_cap - std::min(g_hog_cap, g_used))/2;
        g_n_hog++;
    } else if (g_hog != SIZE_MAX && g_used + g_hog < g_cap && g_n_hog < g_hog_n) {
        g_cap = g_used + g_hog;
        g_n_hog++;
    }
}

static void dev_free_buffer(ggml_backend_buffer_t buffer) {
    if (buffer->buft == &g_mock_dev_buft) {
        g_used -= std::min(g_used, buffer->size);
    }
    mock_buf_free(buffer);
}

static ggml_backend_buffer_t dev_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    hog();
    if (alloc_refused() || g_used + size > g_cap) {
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

struct lend_mem {
    size_t chunk = 0;
    size_t size  = 0;
    std::vector<uint8_t> mapped;
};
static std::map<void *, lend_mem> g_lend;
static size_t g_n_decommit = 0, g_n_recommit = 0;

static void lend_free_buffer(ggml_backend_buffer_t buffer) {
    drain_all_live_streams();
    auto * ctx = static_cast<MockBufCtx *>(buffer->context);
    const lend_mem & m = g_lend.at(ctx->base);
    for (uint8_t x : m.mapped) {
        g_used -= x ? m.chunk : 0;
    }
    munmap(ctx->base, m.size);
    g_lend.erase(ctx->base);
    delete ctx;
}

static size_t g_n_lend_alloc = 0;

static ggml_backend_buffer_t lend_alloc(ggml_backend_buffer_type_t buft, size_t size, size_t chunk_hint) {
    g_n_lend_alloc++;
    if ((chunk_hint & (chunk_hint - 1)) != 0) {
        return nullptr; // a CUDA card refuses it: the chunk is the alignment of the reserved range
    }
    lend_mem m;
    m.chunk = std::max<size_t>(16384, sysconf(_SC_PAGESIZE));
    m.mapped.assign((size + m.chunk - 1)/m.chunk, 1);
    m.size  = m.mapped.size()*m.chunk;
    hog();
    if (alloc_refused() || g_used + m.size > g_cap) {
        return nullptr;
    }
    void * base = mmap(nullptr, m.size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    GGML_ASSERT(base != MAP_FAILED);
    g_used += m.size;
    g_lend[base] = m;
    ggml_backend_buffer_i iface = g_mock_buf_iface;
    iface.free_buffer = lend_free_buffer;
    return ggml_backend_buffer_init(buft, iface, new MockBufCtx{ base, size, false }, size);
}

static lend_mem * lend_of(ggml_backend_buffer_t buf) {
    const auto it = g_lend.find(static_cast<MockBufCtx *>(buf->context)->base);
    return it != g_lend.end() ? &it->second : nullptr;
}

static size_t g_n_ask_other = 0; // questions about a buffer that cannot lend
static size_t lend_chunk(ggml_backend_buffer_t buf) {
    const lend_mem * m = lend_of(buf);
    g_n_ask_other += m == nullptr;
    return m ? m->chunk : 0;
}

static size_t lend_commit(ggml_backend_buffer_t buf, size_t offset, size_t size, bool map) {
    drain_all_live_streams();
    lend_mem * m = lend_of(buf);
    char * base = (char *) static_cast<MockBufCtx *>(buf->context)->base;
    size_t res = 0;
    const size_t c0 = map ? offset/m->chunk : (offset + m->chunk - 1)/m->chunk;
    const size_t c1 = std::min(m->mapped.size(), map ? (offset + size + m->chunk - 1)/m->chunk : (offset + size)/m->chunk);
    size_t n_map = 0;
    bool   none  = false;
    for (size_t c = c0; c < c1; ++c) {
        if ((m->mapped[c] != 0) == map) {
            continue;
        }
        none = none || (map && n_map++ < 3 && alloc_refused()); // the first chunks stand for the other ones of the call
        if (map && (none || g_used + m->chunk > g_cap)) {
            res += m->chunk;
            continue;
        }
        GGML_ASSERT(mprotect(base + c*m->chunk, m->chunk, map ? PROT_READ | PROT_WRITE : PROT_NONE) == 0);
        if (!map) {
            GGML_ASSERT(madvise(base + c*m->chunk, m->chunk, MADV_DONTNEED) == 0);
            res += m->chunk;
        }
        m->mapped[c] = map;
        g_used += map ? m->chunk : -m->chunk;
        (map ? g_n_recommit : g_n_decommit)++;
    }
    return res;
}
static size_t lend_decommit(ggml_backend_buffer_t buf, size_t offset, size_t size) { return lend_commit(buf, offset, size, false); }
static size_t lend_recommit(ggml_backend_buffer_t buf, size_t offset, size_t size) { return lend_commit(buf, offset, size, true); }

// the lookups on the device, as in ggml-cuda/internal-ops.cu and moe-cache.cu, one thread

enum lookup_mode { LOOKUP_HOST, LOOKUP_IN_GRAPH, LOOKUP_DEVICE };
static lookup_mode g_lookup = LOOKUP_HOST;
static size_t g_n_assign = 0, g_n_lookup = 0, g_n_fill = 0;

struct state_view {
    int n_expert, n_slots, n_class, n_decay, n_layer;
    int32_t * map, * key_of, * prev, * next, * list_of, * head, * tail, * n_filled, * log;
    float * crf;
    int64_t * last_use, * clock;
    const float * decay;

    state_view(const ggml_tensor * op, ggml_tensor * tmap, ggml_tensor * lru, ggml_tensor * tcrf, ggml_tensor * use, ggml_tensor * clk, ggml_tensor * dec) {
        n_expert = tcrf->ne[0];
        n_layer  = tcrf->ne[1];
        n_slots  = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
        n_class  = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
        n_decay  = dec->ne[0] - n_class;
        map      = tmap ? (int32_t *) tmap->data : nullptr;
        key_of   = (int32_t *) lru->data;
        prev     = key_of + n_slots;
        next     = prev + n_slots;
        list_of  = next + n_slots;
        head     = list_of + n_slots;
        tail     = head + n_class;
        n_filled = tail + n_class;
        log      = n_filled + 1;
        crf      = (float *) tcrf->data;
        last_use = (int64_t *) use->data;
        clock    = (int64_t *) clk->data;
        decay    = (const float *) dec->data;
    }
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        (prev[s] >= 0 ? next[prev[s]] : head[from]) = next[s];
        (next[s] >= 0 ? prev[next[s]] : tail[from]) = prev[s];
        prev[s] = tail[c];
        next[s] = -1;
        (tail[c] >= 0 ? next[tail[c]] : head[c]) = s;
        tail[c]    = s;
        list_of[s] = c;
    }
    void use(int il, int32_t key) {
        const int64_t d = clock[il] - last_use[key];
        crf[key]      = fmaf(crf[key], d < n_decay ? decay[d] : 0.0f, 1.0f);
        last_use[key] = clock[il];
    }
    int class_of(int32_t key) const {
        int c = 0;
        for (int i = 1; i < n_class; i++) {
            c += crf[key] >= decay[n_decay + i];
        }
        return c;
    }
};

static void op_assign(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return; // every thread calls it
    }
    state_view st(dst, dst->src[1], dst->src[2], dst->src[3], dst->src[4], dst->src[5], dst->src[6]);
    const int       il    = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int32_t * ids   = (const int32_t *) dst->src[0]->data;
    const int       n_ids = (int) ggml_nelements(dst->src[0]);
    int32_t * res   = (int32_t *) dst->data;
    int32_t * map_l = st.map + (size_t) il*st.n_expert;
    GGML_ASSERT(st.log[0] == 0 && st.log[1] == 0);
    g_n_assign++;

    std::fill(res, res + 4*n_ids, -1);
    std::vector<int32_t> first(st.n_expert, -1), misses;
    int32_t n_hit = 0, n_miss = 0;
    for (int i = 0; i < n_ids; i++) {
        const int32_t e = ids[i];
        if (first[e] >= 0) {
            continue;
        }
        first[e] = i;
        if (map_l[e] >= 0) {
            GGML_ASSERT(map_l[e] < st.n_slots && st.key_of[map_l[e]] == il*st.n_expert + e);
            st.log[3 + 2*n_hit + 0] = e;
            st.log[3 + 2*n_hit + 1] = map_l[e];
            n_hit++;
        } else {
            st.use(il, il*st.n_expert + e);
            misses.push_back(e);
        }
    }
    std::sort(misses.begin(), misses.end());
    for (int32_t e : misses) {
        int32_t v = -1;
        int64_t v_score = -1;
        for (int c = 0; c < st.n_class; c++) {
            int32_t s = st.head[c];
            while (s >= 0 && st.key_of[s] >= 0 && st.key_of[s]/st.n_expert == il && first[st.key_of[s] % st.n_expert] >= 0) {
                s = st.next[s];
            }
            if (s < 0) {
                continue;
            }
            const int32_t key = st.key_of[s];
            if (key < 0) {
                v = s;
                break;
            }
            const int64_t score = (st.clock[key/st.n_expert] - st.last_use[key]) << (st.n_class - 1 - c);
            if (score > v_score) {
                v       = s;
                v_score = score;
            }
        }
        GGML_ASSERT(v >= 0 && v < st.n_slots);
        if (st.key_of[v] >= 0) {
            st.map[st.key_of[v]] = -1;
        } else {
            (*st.n_filled)++;
        }
        const int32_t key = il*st.n_expert + e;
        st.key_of[v] = key;
        map_l[e]     = v;
        st.move(v, st.class_of(key));
        st.log[3 + 2*(n_hit + n_miss) + 0] = e;
        st.log[3 + 2*(n_hit + n_miss) + 1] = v;
        n_miss++;
        res[n_ids + first[e]] = e;
    }
    for (int i = 0; i < n_ids; i++) {
        const int32_t s      = map_l[ids[i]];
        const bool    copied = res[n_ids + first[ids[i]]] >= 0;
        res[i]           = s;
        res[2*n_ids + i] = copied ? -1 : s;
        res[3*n_ids + i] = copied ? s : -1;
    }
    st.log[0] = n_hit;
    st.log[1] = n_miss;
    st.log[2] = (int32_t) ggml_nrows(dst->src[0]);
}

static void op_fill(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return; // every thread calls it
    }
    const ggml_tensor * bank = dst->src[1];
    int64_t addr;
    memcpy(&addr, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(addr));
    const int32_t * res   = (const int32_t *) dst->data;
    const int64_t   n_ids = dst->ne[0];
    for (int64_t i = 0; i < n_ids; ++i) {
        if (res[n_ids + i] >= 0) {
            memcpy((char *) bank->data + res[i]*bank->nb[2], (const char *) (intptr_t) addr + res[n_ids + i]*bank->nb[2], bank->nb[2]);
            g_n_fill++;
        }
    }
}

static void op_book(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) {
        return; // every thread calls it
    }
    state_view st(dst, nullptr, dst, dst->src[2], dst->src[3], dst->src[4], dst->src[5]);
    const int il = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int32_t n_hit = st.log[0], n_miss = st.log[1];
    for (int32_t k = 0; k < n_hit + n_miss; k++) {
        const int32_t key = il*st.n_expert + st.log[3 + 2*k];
        if (k < n_hit) {
            st.use(il, key);
        }
        st.move(st.log[3 + 2*k + 1], st.class_of(key));
    }
    st.clock[il]             += st.log[2];
    st.clock[st.n_layer + 0] += n_hit;
    st.clock[st.n_layer + 1] += n_miss;
    st.log[0] = st.log[1] = st.log[2] = 0;
}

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
    if (op->op == GGML_OP_MOE_CACHE_LOOKUP) {
        return g_lookup == LOOKUP_DEVICE;
    }
    if (op->op == GGML_OP_CUSTOM) {
        const char * id = ggml_internal_op_id(op);
        return g_lookup == LOOKUP_IN_GRAPH && id != nullptr && (strcmp(id, "ggml_internal_cache_fill") == 0 ||
            strcmp(id, "ggml_internal_cache_book") == 0 || (strcmp(id, "ggml_internal_cache_assign") == 0 && op->src[7] == nullptr));
    }
    return mock_dev_supports_op(dev, op);
}

static ggml_status dev_graph_compute(ggml_backend_t backend, ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * t = gf->nodes[i];
        ggml_custom_op_params p = { nullptr, 1, nullptr };
        if (t->op == GGML_OP_MOE_CACHE_LOOKUP) {
            drain_all_live_streams(); // a queued graph may still use the parameters of an op at the same address
            g_lookup_params[t].assign(t->op_params, t->op_params + 10);
            p.fun = op_lookup;
            t->op = GGML_OP_CUSTOM;
        } else if (const char * id = ggml_internal_op_id(t)) {
            p.fun = strcmp(id, "ggml_internal_cache_assign") == 0 ? op_assign : strcmp(id, "ggml_internal_cache_fill") == 0 ? op_fill : op_book;
        } else {
            continue;
        }
        memcpy(t->op_params, &p, sizeof(p));
    }
    // the mock runs a graph when something waits for it, with the tensors of the graph as they are then: a batch of several ubatches
    // builds the next graph before that
    const ggml_status res = mock_graph_compute(backend, gf);
    drain_all_live_streams();
    return res;
}

static ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_t b = mock_dev_init_backend(dev, params);
    b->iface.graph_compute = dev_graph_compute;
    return b;
}

static void * host_map(ggml_backend_dev_t, void * buffer, size_t, bool * registered) {
    *registered = false;
    return buffer;
}
static void host_unmap(void *) {}

static bool g_lendable = true;

static void * dev_get_proc(ggml_backend_reg_t reg, const char * name) {
    if (g_lendable) {
        if (strcmp(name, "ggml_backend_lendable_buffer_alloc") == 0) { return (void *) lend_alloc;    }
        if (strcmp(name, "ggml_backend_lendable_chunk")        == 0) { return (void *) lend_chunk;    }
        if (strcmp(name, "ggml_backend_lendable_decommit")     == 0) { return (void *) lend_decommit; }
        if (strcmp(name, "ggml_backend_lendable_recommit")     == 0) { return (void *) lend_recommit; }
    }
    if (g_lookup == LOOKUP_DEVICE) {
        if (strcmp(name, "ggml_backend_host_map")   == 0) { return (void *) host_map;   }
        if (strcmp(name, "ggml_backend_host_unmap") == 0) { return (void *) host_unmap; }
    }
    return mock_reg_get_proc(reg, name);
}

// the chat

struct outcome {
    std::vector<float> logits;
    std::string        log;
    size_t             n_grow = 0, n_kept = 0, n_bad = 0, n_checked = 0, n_check = 0, n_failed = 0;
    size_t             n_stay = 0, n_had = 0; // experts in the cache after and before the first growth
    unsigned long long hits = 0, misses = 0;
    double             lent_back = 0;
    size_t             used = 0; // device memory at the end
    bool               ok = true; // false: a decode failed, the run ended there
    size_t             n_mapped = 0; // caches made in chunk-mapped memory before the first decode
};

static size_t count(const std::string & s, const char * what) {
    size_t n = 0;
    for (size_t p = s.find(what); p != std::string::npos; p = s.find(what, p + 1)) {
        n++;
    }
    return n;
}

struct decode_failed {}; // too little memory for a growth

static void decode(llama_context * ctx, llama_batch & batch, std::mt19937 & gen, int n, int & pos, std::vector<float> & out) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    batch.n_tokens = 0;
    // the routing drifts: each part of the chat uses its own part of the vocabulary
    for (int i = 0; i < n; ++i) {
        batch_add(batch, (llama_token) (((pos/300)*23 + gen() % 14) % std::min(n_vocab, 128)), pos + i);
    }
    const int ret = llama_decode(ctx, batch);
    if (ret != 0) {
        fprintf(stderr, "decode of %d tokens at %d: %d\n", n, pos, ret);
        throw decode_failed();
    }
    for (int i = 0; i < n; ++i) {
        const float * l = llama_get_logits_ith(ctx, i);
        out.insert(out.end(), l, l + n_vocab);
    }
    pos += n;
}

static outcome run(llama_model * model, llama_context_params cp, size_t cache, const char * lend, bool keep, size_t slack = SIZE_MAX, bool once = false) {
    cp.moe_cache_size = cache;
    setenv("LLAMA_KV_LEND_KEEP_VERIFY", "1", 1);
    lend ? setenv("LLAMA_KV_LEND", lend, 1) : unsetenv("LLAMA_KV_LEND");
    keep ? setenv("LLAMA_KV_LEND_KEEP", g_keep, 1) : unsetenv("LLAMA_KV_LEND_KEEP");
    once ? setenv("LLAMA_KV_LEND_GROW_ONCE", "1", 1) : unsetenv("LLAMA_KV_LEND_GROW_ONCE");
    g_cap = SIZE_MAX;
    g_log.clear();
    outcome res;
    g_n_lend_alloc = 0;
    {
        llama_context_ptr ctx(llama_init_from_model(model, cp));
        GGML_ASSERT(ctx != nullptr);
        res.n_mapped = g_n_lend_alloc;
        if (slack != SIZE_MAX) {
            g_cap = g_used + slack;
        }
        std::mt19937 gen(42);
        llama_batch batch = llama_batch_init(cp.n_batch, 0, 1);
        const int n_total = (int) cp.n_ctx - 64;
        int pos = 0;
        try {
            // a first prompt of 900 tokens: past the first and the second step of the KV
            while (pos < 900) {
                llama_kv_lend_prepare(ctx.get(), 900 - pos);
                decode(ctx.get(), batch, gen, std::min<int>(900 - pos, cp.n_batch), pos, res.logits);
            }
            while (pos < n_total) {
                decode(ctx.get(), batch, gen, std::min(n_total - pos, 40 + (int) (gen() % (cp.n_batch - 40))), pos, res.logits); // a prompt
                for (int i = 0; i < 24 && pos < n_total; ++i) {                                                                  // an answer
                    decode(ctx.get(), batch, gen, i % 5 == 4 ? std::min(n_total - pos, 3) : 1, pos, res.logits);
                }
                decode(ctx.get(), batch, gen, std::min(std::max(1, n_total - pos), 20), pos, res.logits);                         // 9 to 32 tokens
                const int n_rm = 1 + (int) (gen() % 9);
                if (llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos - n_rm, -1)) {                                        // an edit
                    pos -= n_rm;
                }
                if (n_total - pos < 40) {
                    break;
                }
            }
        } catch (const decode_failed &) {
            res.ok = false;
        }
        llama_batch_free(batch);
        res.used = g_used;
    }
    g_cap = SIZE_MAX;
    res.log       = g_log;
    res.n_grow    = count(g_log, "KV lend: growth ") - count(g_log, "KV lend: growth failed");
    res.n_failed  = count(g_log, "KV lend: growth failed");
    res.n_kept    = count(g_log, "MoE cache kept (LLAMA_KV_LEND_KEEP)");
    for (size_t p = g_log.find("keep check: "); p != std::string::npos; p = g_log.find("keep check: ", p + 1)) {
        size_t n = 0, bad = 0;
        GGML_ASSERT(sscanf(g_log.c_str() + p, "keep check: %zu experts, %zu slots", &n, &bad) == 2);
        res.n_check++;
        res.n_checked += n;
        res.n_bad     += bad;
    }
    if (const size_t p = g_log.find("(LLAMA_KV_LEND_KEEP): "); p != std::string::npos) {
        GGML_ASSERT(sscanf(g_log.c_str() + p, "(LLAMA_KV_LEND_KEEP): %zu of %zu experts", &res.n_stay, &res.n_had) == 2);
    }
    for (size_t p = g_log.find(" MiB lent back for a moment"); p != std::string::npos; p = g_log.find(" MiB lent back for a moment", p + 1)) {
        res.lent_back += atof(g_log.c_str() + g_log.rfind(' ', p - 1));
    }
    for (size_t q = g_log.find("llama_moe_cache: "); q != std::string::npos; q = g_log.find("llama_moe_cache: ", q + 1)) {
        const size_t end = g_log.find('\n', q);
        const size_t r   = g_log.find(": hits = ", q);
        unsigned long long h = 0, m = 0;
        if (r != std::string::npos && r < end && sscanf(g_log.c_str() + r, ": hits = %llu, misses = %llu", &h, &m) == 2) {
            res.hits   += h;
            res.misses += m;
        }
    }
    return res;
}

// the way back: a long chat, then new chats. Each request drops the cells it does not use, calls llama_kv_lend_trim, then decodes: as the server
struct back {
    std::vector<float> logits;
    std::string log;
    std::vector<size_t> used;      // device memory after each request
    std::vector<uint32_t> cells;   // cells of the KV after each request
    size_t used_start = 0;         // device memory at the start and after the last way back
    size_t used_back  = 0;
    size_t n_shrink = 0, n_grow = 0, n_kept = 0, n_bad = 0, n_checked = 0;
    bool ok = true;
};

// the assistant of make_gemma4_scaled_meta: a draft without a KV of its own, it reads the cells of its target. It is loaded from a file: it
// has optional tensors without a shape, which llama_model_init_from_user() cannot make
static llama_model_ptr gemma4_assistant(const llama_model_params & mp) {
    gguf_context_ptr meta(gguf_init_empty());
    auto u32 = [&](const char * key, uint32_t v) { gguf_set_val_u32(meta.get(), (std::string("gemma4-assistant") + key).c_str(), v); };
    gguf_set_val_str(meta.get(), "general.architecture", "gemma4-assistant");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");
    gguf_set_val_f32(meta.get(), "gemma4-assistant.attention.layer_norm_rms_epsilon", 1e-5f);
    u32(".vocab_size",                       64);
    u32(".context_length",                   256);
    u32(".embedding_length",                 32);
    u32(".embedding_length_out",             64);
    u32(".embedding_length_per_layer_input", 0);
    u32(".feed_forward_length",              96);
    u32(".block_count",                      2);
    u32(".nextn_predict_layers",             2);
    u32(".attention.shared_kv_layers",       2);
    u32(".attention.head_count",             2);
    u32(".attention.key_length",             32);
    u32(".attention.value_length",           32);
    u32(".attention.key_length_swa",         32);
    u32(".attention.value_length_swa",       32);
    u32(".attention.sliding_window",         64);
    u32(".rope.dimension_count",             32);
    u32(".rope.dimension_count_swa",         32);
    const bool swa[2] = { true, false };
    gguf_set_arr_data(meta.get(), "gemma4-assistant.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa, 2);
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
    add("token_embd.weight",             { 32, 64 });
    add("rope_freqs.weight",             { 16 });
    add("output_norm.weight",            { 32 });
    add("nextn.pre_projection.weight",   { 128, 32 });
    add("nextn.post_projection.weight",  { 32, 64 });
    for (int il = 0; il < 2; il++) {
        const std::string blk = "blk." + std::to_string(il) + ".";
        add(blk + "attn_norm.weight",           { 32 });
        add(blk + "attn_q.weight",              { 32, 64 });
        add(blk + "attn_q_norm.weight",         { 32 });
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
    GGML_ASSERT(file != nullptr && gguf_write_to_file_ptr(meta.get(), file, false));
    rewind(file);
    llama_model_ptr model(llama_model_load_from_file_ptr(file, mp));
    fclose(file);
    return model;
}

static back run_back(llama_model * model, llama_context_params cp, size_t cache, bool lend, int shrink, int step, size_t slack = SIZE_MAX, llama_model * assistant = nullptr, bool keep = true, const char * more = nullptr, int cycles = 0) {
    cp.moe_cache_size = cache;
    if (more != nullptr) {
        setenv(more, "1", 1);
    }
    setenv("LLAMA_KV_LEND_KEEP_VERIFY", "1", 1);
    lend   ? setenv("LLAMA_KV_LEND", "256", 1)      : unsetenv("LLAMA_KV_LEND");
    lend && keep ? setenv("LLAMA_KV_LEND_KEEP", g_keep, 1) : unsetenv("LLAMA_KV_LEND_KEEP");
    shrink ? setenv("LLAMA_KV_LEND_SHRINK", std::to_string(shrink).c_str(), 1) : unsetenv("LLAMA_KV_LEND_SHRINK");
    step   ? setenv("LLAMA_KV_LEND_STEP", std::to_string(step).c_str(), 1) : unsetenv("LLAMA_KV_LEND_STEP");
    unsetenv("LLAMA_KV_LEND_GROW_ONCE");
    g_cap = SIZE_MAX;
    g_log.clear();
    back res;
    {
        llama_context_ptr ctx(llama_init_from_model(model, cp));
        GGML_ASSERT(ctx != nullptr);
        llama_context_ptr draft;
        if (assistant != nullptr) {
            llama_context_params cp_d = cp;
            cp_d.moe_cache_size = 0;
            cp_d.ctx_type       = LLAMA_CONTEXT_TYPE_MTP;
            cp_d.ctx_other      = ctx.get();
            draft.reset(llama_init_from_model(assistant, cp_d));
            GGML_ASSERT(draft != nullptr);
        }
        llama_batch_ext_ptr drafted(draft ? llama_batch_ext_init(draft.get()) : nullptr);
        const std::vector<float> h(64, 0.5f);
        res.used_start = g_used;
        if (slack != SIZE_MAX) {
            g_cap = g_used + slack;
        }
        std::mt19937 gen(7);
        llama_batch batch = llama_batch_init(cp.n_batch, 0, 1);
        int pos = 0;
        // (keep: the turn goes on with the cells of the chat, else a new chat; tokens of the prompt)
        std::vector<std::pair<bool, int>> requests = {
            { false, 2300 }, { true, 60 }, { false, 90 }, { true, 40 }, { true, 50 }, { true, 700 }, { true, 30 }, { false, 80 }, { true, 60 }, { false, 2300 }, { false, 70 }, { false, 90 },
            { false, 2300 }, { false, 40 }, { false, 2300 }, { false, 50 }, { true, 20 },
        };
        if (cycles > 0) { // a long chat, then two short ones: a growth and a way back each time
            requests.clear();
            for (int i = 0; i < cycles; ++i) {
                requests.insert(requests.end(), { { false, 700 }, { false, 40 }, { false, 40 } });
            }
        }
        try {
            for (const auto & [cont, n_prompt] : requests) {
                if (!cont) {
                    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1));
                    pos = 0;
                }
                const size_t n_log = g_log.size();
                llama_kv_lend_trim(ctx.get(), n_prompt);
                if (g_log.find("KV lend: shrink ", n_log) != std::string::npos) {
                    res.used_back = g_used;
                }
                for (int n = 0; n < n_prompt; ) {
                    llama_kv_lend_prepare(ctx.get(), n_prompt - n);
                    const int k = std::min<int>(n_prompt - n, cp.n_batch);
                    decode(ctx.get(), batch, gen, k, pos, res.logits);
                    n += k;
                }
                for (int i = 0; i < 12; ++i) {
                    decode(ctx.get(), batch, gen, 1, pos, res.logits);
                    if (draft) {
                        // one drafted token on the cells of the target
                        llama_batch_ext_clear(drafted.get());
                        const llama_pos p = pos;
                        const int idx = llama_batch_ext_add_token(drafted.get(), 0, pos % 64);
                        GGML_ASSERT(idx >= 0 && llama_batch_ext_set_pos(drafted.get(), idx, &p) && llama_batch_ext_set_output_logits(drafted.get(), idx, true) &&
                            llama_batch_ext_set_embd_state(drafted.get(), idx, { h.data(), 1, h.size() }) &&
                            llama_process(draft.get(), LLAMA_PROCESS_TYPE_DECODE, drafted.get()) == 0);
                        const float * l = llama_get_logits_ith(draft.get(), idx);
                        GGML_ASSERT(l != nullptr);
                        res.logits.insert(res.logits.end(), l, l + 64);
                    }
                }
                res.used.push_back(g_used);
                uint32_t from = 0, to = 256;
                const size_t g = g_log.rfind("KV lend: growth "), r = g_log.rfind("KV lend: shrink ");
                if (const size_t l = g == std::string::npos ? r : r == std::string::npos ? g : std::max(g, r); l != std::string::npos) {
                    GGML_ASSERT(sscanf(g_log.c_str() + g_log.find("): ", l), "): %u -> %u of", &from, &to) == 2);
                }
                res.cells.push_back(to);
            }
        } catch (const decode_failed &) {
            res.ok = false;
        }
        llama_batch_free(batch);
    }
    g_cap = SIZE_MAX;
    unsetenv("LLAMA_KV_LEND_SHRINK");
    unsetenv("LLAMA_KV_LEND_STEP");
    if (more != nullptr) {
        unsetenv(more);
    }
    res.log      = g_log;
    res.n_shrink = count(g_log, "KV lend: shrink ");
    res.n_grow   = count(g_log, "KV lend: growth ") - count(g_log, "KV lend: growth failed");
    res.n_kept   = count(g_log, "MoE cache kept (LLAMA_KV_LEND_KEEP)");
    for (size_t p = g_log.find("keep check: "); p != std::string::npos; p = g_log.find("keep check: ", p + 1)) {
        size_t n = 0, bad = 0;
        GGML_ASSERT(sscanf(g_log.c_str() + p, "keep check: %zu experts, %zu slots", &n, &bad) == 2);
        res.n_checked += n;
        res.n_bad     += bad;
    }
    return res;
}

static size_t n_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return SIZE_MAX;
    }
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        n += memcmp(&a[i], &b[i], sizeof(float)) != 0;
    }
    return n;
}

static size_t n_diff(const outcome & a, const outcome & b) {
    if (a.logits.size() != b.logits.size()) {
        return SIZE_MAX;
    }
    size_t n = 0;
    for (size_t i = 0; i < a.logits.size(); ++i) {
        n += memcmp(&a.logits[i], &b.logits[i], sizeof(float)) != 0;
    }
    return n;
}

static int g_fail = 0;

static void expect(bool ok, const char * what) {
    if (!ok) {
        printf("  FAIL: %s\n", what);
        g_fail++;
    }
}

#ifndef KV_LEND_R15
#define KV_LEND_TEST_REFUSE
#include "test-kv-lend-retry.h"
#endif
#include "test-kv-lend-fault.h"

#ifndef KV_LEND_R15
#include "test-kv-lend-hog.h"
#endif

static int g_n_again = 0; // runs in which the way back made the cache again
[[maybe_unused]] static size_t g_n_own = 0; // LLAMA_KV_LEND_DRAFT: how often a draft context gave its compute buffers back

static void test_back(llama_model * model, const llama_context_params & cp, size_t cache, llama_model * assistant) {
    const back ref  = run_back(model, cp, 0,     false, 0, 0);
    const back stay = run_back(model, cp, cache, true,  0, 0);
    const back dbl  = run_back(model, cp, cache, true,  1, 0);
    const back two  = run_back(model, cp, cache, true,  2, 0);
    const back lin  = run_back(model, cp, cache, true,  1, 512);
    size_t slack = (size_t) 256 << 10; // little free memory, as in test_model
    while (!run_back(model, cp, cache, true, 0, 0, slack, nullptr, false).ok) {
        slack *= 2;
    }
    const back tght = run_back(model, cp, cache, true,  1, 0, slack);
    std::vector<std::pair<const char *, const back *>> arms = { { "back: never", &stay }, { "back: doubled steps", &dbl }, { "back: after 2 requests", &two }, { "back: steps of 512", &lin }, { "back: little memory", &tght } };
    // at once after a long chat
    const char * first  = "LLAMA_KV_LEND_SHRINK_FIRST";
    const back fst   = run_back(model, cp, cache, true, 1, 0, SIZE_MAX, nullptr, true,  first);
    const back fst_t = run_back(model, cp, cache, true, 1, 0, slack,    nullptr, true,  first);
    const back off   = run_back(model, cp, cache, true, 1, 0, SIZE_MAX, nullptr, false);
    // the device memory after each of 20 growths and ways back: nothing may stay behind each time
    const back ref_c = run_back(model, cp, 0, false, 0, 0, SIZE_MAX, nullptr, true, nullptr, 20);
    for (const size_t s : { (size_t) SIZE_MAX, slack }) {
        const back c = run_back(model, cp, cache, true, 1, 0, s, nullptr, true, nullptr, 20);
        printf("  back: 20 times%s: growths %zu, shrinks %zu (kept %zu), %zu logits differ, KiB at the start %zu, after each way back", s == slack ? ", little memory" : "",
            c.n_grow, c.n_shrink, c.n_kept, n_diff(ref_c.logits, c.logits), c.used_start/1024);
        size_t lo = SIZE_MAX, hi = 0;
        for (size_t i = 2; i < c.used.size(); i += 3) {
            printf(" %zu", c.used[i]/1024);
            if (i > 2*3) {
                lo = std::min(lo, c.used[i]);
                hi = std::max(hi, c.used[i]);
            }
        }
        printf("\n");
        expect(c.ok && n_diff(ref_c.logits, c.logits) == 0 && c.n_shrink == 20 && c.used.size() == 60, "back: 20 times: the KV follows the chats");
        expect(c.used.size() == 60 && c.used.back() <= c.used_start + 256*1024 && hi - lo <= 64*1024 && c.used.back() <= c.used[2*3 + 2] + 16*1024, "back: 20 times: the device memory grows");
    }
    for (const auto & a : std::vector<std::pair<const char *, const back *>>{ { "back: at once", &fst }, { "back: at once, little m.", &fst_t }, { "back: no KEEP", &off } }) {
        arms.push_back(a);
    }
    back ref_d;
    back dbl_d;
    if (assistant != nullptr) {
        ref_d = run_back(model, cp, 0,     false, 0, 0, SIZE_MAX, assistant);
        dbl_d = run_back(model, cp, cache, true,  1, 0, SIZE_MAX, assistant);
        arms.push_back({ "back: with a draft", &dbl_d });
    }
    for (const auto & [arm, o] : arms) {
        const back & ref_a = o == &dbl_d ? ref_d : ref;
        printf("  %-24s growths %zu, shrinks %zu (kept %zu), %zu of %zu logits differ, checked %zu, wrong %zu, cells", arm, o->n_grow, o->n_shrink, o->n_kept,
            n_diff(ref_a.logits, o->logits), ref_a.logits.size(), o->n_checked, o->n_bad);
        for (const uint32_t c : o->cells) {
            printf(" %u", c);
        }
        printf(", MiB %.2f at the start, %.2f after the last way back, %.2f at the end\n", o->used_start/1048576.0, o->used_back/1048576.0, o->used.back()/1048576.0);
    }
    for (const auto & [arm, o] : arms) {
        expect(n_diff(o == &dbl_d ? ref_d.logits : ref.logits, o->logits) == 0, "back: the logits differ");
        expect(o->n_bad == 0, "back: a slot does not hold its expert");
        GGML_UNUSED(arm);
    }
    expect(stay.n_shrink == 0, "back: no shrink without the switch");
    // the request after a long one keeps the cells, the next one gives them back
    const std::vector<uint32_t> want = { 4096, 4096, 4096, 256, 256, 1024, 1024, 1024, 256, 4096, 4096, 256, 4096, 4096, 4096, 4096, 256 };
    expect(dbl.cells == want && dbl.n_shrink == 4 && dbl.n_kept == dbl.n_grow + dbl.n_shrink, "back: the KV follows the chats");
    const std::vector<uint32_t> want2 = { 4096, 4096, 4096, 4096, 256, 1024, 1024, 1024, 1024, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096 };
    expect(two.cells == want2 && two.n_shrink == 1, "back: two requests before must fit");
    expect(lin.n_shrink >= 3 && lin.cells.back() == 256 && lin.cells[0] == 2560 && lin.n_kept == lin.n_grow + lin.n_shrink, "back: steps of 512");
    // at once, but not after the long chat that came right after the short one
    const std::vector<uint32_t> want_f = { 4096, 4096, 256, 256, 256, 1024, 1024, 256, 256, 4096, 256, 256, 4096, 256, 4096, 4096, 256 };
    expect(fst.cells == want_f && fst.n_shrink == 5 && fst.n_kept == fst.n_grow + fst.n_shrink, "back: at once: the KV follows the chats, a swing waits");
    // with little memory a growth may make a smaller step
    expect(fst_t.ok && fst_t.cells.size() == want_f.size() && fst_t.n_shrink == 5, "back: at once, little memory: a swing waits");
    for (size_t i = 0; i < want_f.size() && i < fst_t.cells.size(); ++i) {
        expect((fst_t.cells[i] == 256) == (want_f[i] == 256), "back: at once, little memory: the KV follows the chats");
    }
    expect(off.n_shrink == 0, "back: no way back without KEEP");
    // a growth without the memory to keep the cache makes it again, smaller: so does the way back, to its size of the start
    expect(tght.ok && tght.cells.size() == want.size() && tght.cells[3] == 256 && tght.cells.back() == 256 && tght.n_shrink == 4, "back: little memory: the KV follows the chats");
    if (tght.n_kept < tght.n_grow + tght.n_shrink) {
        expect(tght.log.find("the cache is made again") != std::string::npos, "back: little memory: the cache is made again");
        g_n_again++;
    }
    expect(assistant == nullptr || (dbl_d.cells == want && dbl_d.n_shrink == 4 && dbl_d.n_kept == dbl_d.n_grow + dbl_d.n_shrink), "back: the KV follows the chats, with a draft");
    for (const back * o : std::vector<const back *>{ &dbl, &lin, &tght, &dbl_d, &fst, &fst_t }) {
        // a chunk per bank may be missing
        expect(o->used.empty() || (o->used_back <= o->used_start + 64*1024 && o->used_back + 512*1024 >= o->used_start), "back: the device memory of the start");
    }
    if (g_fail > 0) {
        for (size_t p = dbl.log.find("KV lend: "); p != std::string::npos; p = dbl.log.find("KV lend: ", p + 1)) {
            printf("    %s\n", dbl.log.substr(p, dbl.log.find('\n', p) - p).c_str());
        }
    }
}

static void test_model(const char * name, llama_model * model, size_t cache, lookup_mode lookup, float cpu_share = 0.0f, llama_model * assistant = nullptr) {
    static const char * modes[] = { "lookups on the host", "lookups within the graph", "lookup op" };
    g_lookup = lookup;
    setenv("LLAMA_MOE_CACHE_DEVICE", lookup == LOOKUP_DEVICE ? "1" : "0", 1);
    g_n_assign = g_n_lookup = g_n_fill = g_n_decommit = g_n_recommit = 0;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 4096;
    cp.n_batch         = 192;
    cp.n_ubatch        = 64;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.kv_unified      = true;
    cp.swa_full        = false;
    cp.moe_cache_cpu_share = cpu_share;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    printf("%s, %s, cache %.2f MiB, %.0f%% of the misses on the CPU\n", name, modes[lookup], cache/1048576.0, 100*cpu_share);
    const outcome ref  = run(model, cp, 0,     nullptr, false);
    const outcome base = run(model, cp, cache, nullptr, false);
    const outcome lend = run(model, cp, cache, "256",   false);
    const outcome keep = run(model, cp, cache, "256",   true);
    const size_t  n_dev = lookup == LOOKUP_IN_GRAPH ? g_n_assign : lookup == LOOKUP_DEVICE ? g_n_lookup : 1;
    // little free memory: as little as a growth that makes the cache again can do with
    auto least = [&](const llama_context_params & p, outcome & o) {
        for (size_t slack = (size_t) 256 << 10; ; slack *= 2) {
            o = run(model, p, cache, "256", false, slack);
            if (o.ok && o.n_failed == 0) {
                return slack;
            }
        }
    };
    outcome tight_l;
    outcome tight32_l;
    const outcome tight = run(model, cp, cache, "256", true, least(cp, tight_l));
    // an F32 KV is larger than the compute buffers: the cache gives more for a moment and takes it back
    llama_context_params cp32 = cp;
    cp32.type_k = GGML_TYPE_F32;
    cp32.type_v = GGML_TYPE_F32;
    const outcome ref32   = run(model, cp32, 0, nullptr, false);
    const outcome tight32 = run(model, cp32, cache, "256", true, least(cp32, tight32_l));
    // LLAMA_KV_LEND_GROW_ONCE: the first prompt grows the KV once, not twice
    const outcome once_l = run(model, cp, cache, "256", false, SIZE_MAX, true);
    const outcome once_k = run(model, cp, cache, "256", true,  SIZE_MAX, true);
    // a device without chunk-mapped memory: as without the switch
    g_lendable = false;
    const outcome none = run(model, cp, cache, "256", true);
    g_lendable = true;

    const std::vector<std::pair<const char *, const outcome *>> arms = {
        { "no cache", &ref }, { "cache", &base }, { "lending", &lend }, { "lending + keep", &keep },
        { "lending, little memory", &tight_l }, { "  + keep", &tight }, { "lending, the same, F32 KV", &tight32_l }, { "  + keep", &tight32 }, { "  no chunk-mapped memory", &none },
        { "lending + once", &once_l }, { "lending + keep + once", &once_k } };
    for (const auto & [arm, o] : arms) {
        printf("  %-24s growths %zu (kept %zu, failed %zu), %zu of %zu logits differ, hits %llu, misses %llu, %.2f MiB in use, lent back %.2f MiB, checked %zu, wrong %zu\n",
            arm, o->n_grow, o->n_kept, o->n_failed, n_diff(o == &tight32 || o == &tight32_l ? ref32 : ref, *o), ref.logits.size(), o->hits, o->misses, o->used/1048576.0, o->lent_back, o->n_checked, o->n_bad);
    }
    for (const auto & [arm, o] : arms) {
        expect(n_diff(o == &tight32 || o == &tight32_l ? ref32 : ref, *o) == 0, "the logits differ");
        expect(o->n_bad == 0, "a slot does not hold its expert");
        GGML_UNUSED(arm);
    }
    expect(n_dev > 0, "no lookup ran on the device");
    expect(lend.n_grow == 4 && lend.n_kept == 0, "lending: 4 growths, the cache made again");
    expect(keep.n_grow == 4 && keep.n_kept == 4 && keep.n_check >= 4 && keep.n_checked > 0, "keep: 4 growths, the cache kept in each");
    expect(base.n_mapped == 0 && lend.n_mapped == 0 && keep.n_mapped == 1, "keep: one cache in chunk-mapped memory at load, none without the switch");
    expect(keep.n_had > 0 && 100*keep.n_stay >= 85*keep.n_had, "keep: at least 85% of the experts stay in the first growth");
    expect(once_l.n_grow == 3 && once_k.n_grow == 3 && once_k.n_kept == 3, "once: 3 growths");
    // the budget of these small models leaves out up to 16 MiB of compute buffers: the last growths can lose the cache in both ways
    for (const auto & [l, k] : std::vector<std::pair<const outcome *, const outcome *>>{ { &tight_l, &tight }, { &tight32_l, &tight32 } }) {
        expect(k->ok && k->n_failed == 0 && k->n_grow == l->n_grow && 10*k->hits >= 9*l->hits, "little free memory: at least what a cache made again does");
    }
    expect(tight32.n_kept > 0 && tight32.lent_back > 0, "little free memory: the cache lent more for a moment");
    expect(none.n_grow == 4 && none.n_kept == 0 && none.misses == lend.misses, "no chunk-mapped memory: as without the switch");
    // the kept cache has a few slots less: whole chunks go back, and here a chunk is a fifth of an expert
    // these caches have 27 to 64 slots, so one mapped chunk less per bank is up to 7% of them; a cache that forgot its slots in the compute buffer has about twice the misses
    expect(100*keep.misses <= 140*lend.misses, "keep: about the misses of a cache made again");
    expect(keep.used <= lend.used + 1024*1024, "keep: no more device memory than a growth that makes the cache again");
    test_back(model, cp, cache, assistant);
#ifndef KV_LEND_R15
    test_retry(model, cache, true);
    test_hog(name, model, cache);
#endif
    if (getenv("LLAMA_TEST_FAULT_ALL") != nullptr || (assistant != nullptr && lookup == LOOKUP_IN_GRAPH)) { // some hundred chats
        test_fault(name, model, assistant, cache, lookup == LOOKUP_IN_GRAPH);
    }
    if (g_fail > 0 && getenv("LLAMA_TEST_VERBOSE") == nullptr) {
        for (const char * what : { "KV lend" }) {
            for (size_t p = keep.log.find(what); p != std::string::npos; p = keep.log.find(what, p + 1)) {
                printf("    %s\n", keep.log.substr(p, keep.log.find('\n', p) - p).c_str());
            }
        }
    }
}

#ifndef KV_LEND_R15
// two chats with drafts of changing length: ubatches of 1 to 8 tokens in turn, from one chat or in equal parts from both, so a size comes in
// two shapes, with a larger ubatch now and then. The graphs are kept with a MoE cache too where a device looks the experts up, and one that
// runs again must read the experts and the K/V cells of now: bit-identical logits without a cache, with one, and with one and growths of the KV
static void test_kept_graphs(const char * name, llama_model * model, size_t cache, lookup_mode lookup) {
    static const char * modes[] = { "lookups on the host", "lookups within the graph", "lookup op" };
    g_lookup = lookup;
    setenv("LLAMA_MOE_CACHE_DEVICE", lookup == LOOKUP_DEVICE ? "1" : "0", 1);
    const char * env  = getenv("LLAMA_GRAPH_SMALL_CACHE_MOE");
    const bool   on   = env == nullptr || atoi(env) != 0; // the mock GPU reports itself as CUDA, where this is on by default

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 4096;
    cp.n_batch         = 192;
    cp.n_ubatch        = 64;
    cp.n_seq_max       = 2;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.kv_unified      = true;
    cp.swa_full        = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const auto run_two = [&](size_t size, bool lend, std::vector<float> & out) {
        lend ? setenv("LLAMA_KV_LEND", "256", 1) : unsetenv("LLAMA_KV_LEND");
        lend ? setenv("LLAMA_KV_LEND_KEEP", g_keep, 1) : unsetenv("LLAMA_KV_LEND_KEEP");
        cp.moe_cache_size = size;
        g_log.clear();
        {
            llama_context_ptr ctx(llama_init_from_model(model, cp));
            GGML_ASSERT(ctx != nullptr);
            llama_batch batch = llama_batch_init(cp.n_batch, 0, 1);
            std::mt19937 gen(42);
            int pos[2] = { 0, 0 };
            for (int step = 0; step < 240; ++step) {
                const bool large = step % 29 == 28;
                const bool both  = !large && step % 3 != 0;
                const int  chat  = (step/2) % 2;
                const int  n     = large ? 60 : 1 + (3*step + step/7) % 4;
                batch.n_tokens = 0;
                for (int q = 0; q < 2; ++q) {
                    for (int i = 0; i < n && (both || q == chat); ++i) {
                        const int k = batch.n_tokens;
                        batch_add(batch, (llama_token) (((step/40)*23 + gen() % 14) % std::min(n_vocab, 128)), pos[q]++);
                        batch.seq_id[k][0] = q;
                    }
                }
                llama_kv_lend_prepare(ctx.get(), batch.n_tokens);
                GGML_ASSERT(llama_decode(ctx.get(), batch) == 0);
                for (int i = 0; i < batch.n_tokens; ++i) {
                    const float * l = llama_get_logits_ith(ctx.get(), i);
                    out.insert(out.end(), l, l + n_vocab);
                }
            }
            llama_batch_free(batch);
        }
        unsetenv("LLAMA_KV_LEND");
        unsetenv("LLAMA_KV_LEND_KEEP");
        return g_log;
    };
    std::vector<float> ref;
    run_two(0, false, ref);
    for (const bool lend : { false, true }) {
        // without lending the experts of one layer are in the compute buffer, and the lookup op leaves that layer to the host: nothing is kept then
        const bool want = on && (lookup == LOOKUP_IN_GRAPH || (lookup == LOOKUP_DEVICE && lend));
        std::vector<float> cur;
        const std::string log = run_two(cache, lend, cur);
        size_t saved = 0, restored = 0;
        const size_t p = log.rfind("kept graph plans (LLAMA_SCHED_SIZE_CACHE): ");
        if (p != std::string::npos) {
            GGML_ASSERT(sscanf(log.c_str() + p, "kept graph plans (LLAMA_SCHED_SIZE_CACHE): %zu saved, %zu restored", &saved, &restored) == 2);
        }
        const bool   kept   = log.find("runs again with the MoE cache") != std::string::npos;
        const size_t n_grow = count(log, "KV lend: growth ");
        printf("%s, %s, kept graphs%s: %zu of %zu logits differ, %zu graphs saved, %zu run again (want %s), growths %zu\n", name, modes[lookup], lend ? ", lending" : "",
            n_diff(ref, cur), ref.size(), saved, restored, want ? "some" : "none", n_grow);
        expect(n_diff(ref, cur) == 0, "kept graphs: the logits differ");
        expect(kept == want && (restored > 0) == want, "kept graphs: LLAMA_GRAPH_SMALL_CACHE_MOE");
        expect(!lend || n_grow > 0, "kept graphs: no growth of the KV");
    }
}

// a prompt loan leaves empty slots, the KV grows (resize), then idle_fill() uploads experts into the slots: only into those that still exist.
// The memory behind the last slot is unmapped, so a write there crashes
static void test_idle_fill(llama_model * model, size_t cache) {
    setenv("LLAMA_KV_LEND", "256", 1);
    setenv("LLAMA_KV_LEND_KEEP", "2", 1);
    setenv("LLAMA_KV_LEND_KEEP_VERIFY", "1", 1);
    setenv("LLAMA_MOE_CACHE_WARM", "0", 1); // every slot is empty
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 4096;
    cp.n_batch         = 192;
    cp.n_ubatch        = 64;
    cp.kv_unified      = true;
    cp.swa_full        = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.moe_cache_size  = cache;
    g_log.clear();
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    GGML_ASSERT(ctx != nullptr && ctx->moe_cache != nullptr);
    llama_moe_cache & c = *ctx->moe_cache;
    ggml_backend_t backend = nullptr;
    for (ggml_backend_t b : ctx->backend_ptrs) {
        if (ggml_backend_get_device(b) == g_mock_dev) {
            backend = b;
        }
    }
    GGML_ASSERT(backend != nullptr);
    const size_t size = c.device_size();
    const size_t lent = c.prompt_lend(backend, size, 0.95);
    for (const auto & l : model->layers) {
        if (l.ffn_down_exps != nullptr) {
            c.set_seed_counts(l.ffn_down_exps, std::vector<int32_t>(l.ffn_down_exps->ne[2], 3));
        }
    }
    const bool back = c.prompt_return();
    size_t n_moved = 0, n_dropped = 0, bytes = 0;
    const bool less = c.resize(size - size/4, n_moved, n_dropped);
    printf("idle fill: lent %zu of %zu, returned %d, resized %d\n", lent, size, back, less);
    while (const size_t n = c.idle_fill(1 << 16)) {
        bytes += n;
    }
    const size_t n_cached = c.n_cached();
    const bool more = c.resize(size, n_moved, n_dropped);
    size_t n_check = 0, n_bad = 0;
    const size_t p = g_log.rfind("keep check: ");
    const bool checked = p != std::string::npos && sscanf(g_log.c_str() + p, "keep check: %zu experts, %zu slots", &n_check, &n_bad) == 2;
    printf("idle fill: %zu bytes, %zu experts cached, resized %d, checked %zu, wrong %zu\n", bytes, n_cached, more, n_check, n_bad);
    expect(lent > 0 && back && less && more, "idle fill: the loan and the two resizes");
    expect(bytes > 0 && n_cached > 0 && checked && n_check == n_cached && n_bad == 0, "idle fill: every slot holds its expert");
    unsetenv("LLAMA_MOE_CACHE_WARM");
}

// the last layers of the MoE cache are in the compute buffer, which is another one after a large graph: a prompt loan may only look at the
// buffer of the cache itself (it read a freed one, a crash in the second part of a long prompt)
static void test_loan_moved_layers(llama_model * model, size_t cache) {
    unsetenv("LLAMA_KV_LEND");
    unsetenv("LLAMA_KV_LEND_KEEP");
    unsetenv("LLAMA_KV_LEND_KEEP_VERIFY");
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
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    GGML_ASSERT(ctx != nullptr && ctx->moe_cache != nullptr);
    const bool moved = g_log.find("to the compute buffer, ") != std::string::npos;
    llama_batch batch = llama_batch_init(cp.n_batch, 0, 1);
    for (int i = 0; i < 4; ++i) { // small graphs: they give the moved layers their banks
        batch.n_tokens = 0;
        batch_add(batch, 3 + i, i);
        GGML_ASSERT(llama_decode(ctx.get(), batch) == 0);
    }
    llama_batch_free(batch);
    llama_synchronize(ctx.get());
    ggml_backend_t backend = nullptr;
    for (ggml_backend_t b : ctx->backend_ptrs) {
        if (ggml_backend_get_device(b) == g_mock_dev) {
            backend = b;
        }
    }
    GGML_ASSERT(backend != nullptr);
    g_n_ask_other = 0;
    const size_t lent  = ctx->moe_cache->prompt_lend(backend, ctx->moe_cache->device_size(), 0.95);
    const size_t other = g_n_ask_other;
    const bool   back  = ctx->moe_cache->prompt_return();
    printf("loan beside moved layers: layers moved %d, lent %zu, returned %d, asked about %zu other buffers\n", moved, lent, back, other);
    expect(moved && lent > 0 && back, "loan beside moved layers: a layer in the compute buffer and a loan");
    expect(other == 0, "loan beside moved layers: it looked at the compute buffer");
}

// the logits rows of a small decode stay on the device, in the compute buffers, until somebody reads them (llama_set_logits_topk). Then the KV
// grows or gets smaller, which frees these buffers: the rows must be the ones that are read right after the decode. The requests are those of
// a server: a chat, the KV gets the size for the next one, and only then the last row of the one before is read. Some prompts are cancelled:
// then the expert routing of their last ubatch is still in these buffers (for the MoE cache) when the KV changes its size.
// LLAMA_LOGITS_TOPK is read once, so this has a process of its own; freed memory is filled there, so that a read of it shows. With
// LLAMA_SHARED_LOGITS_PRESERVE=0 only the routing is read there: then the rows are read at once
static void test_late_logits(llama_model * model, llama_model * assistant, size_t cache, const char * keep) {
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
    setenv("LLAMA_KV_LEND_KEEP", keep, 1);
    setenv("LLAMA_KV_LEND_SHRINK", "1", 1);
    setenv("GGML_SCHED_PREFETCH_EXPERTS", "1", 1); // large ubatches record their routing
    setenv("GGML_SCHED_PREFETCH_MIN_BATCH", "33", 1);
    const char * preserve = getenv("LLAMA_SHARED_LOGITS_PRESERVE");
    const bool   can_wait = preserve == nullptr || atoi(preserve) != 0;

    std::vector<float> rows[3]; // the KV at its full size, a lent one with the rows read at once, and read late
    size_t n_grow = 0, n_shrink = 0;
    for (int arm = 0; arm < 3; ++arm) {
        const bool late = arm == 2 && can_wait;
        arm == 0 ? unsetenv("LLAMA_KV_LEND") : setenv("LLAMA_KV_LEND", "256", 1);
        g_log.clear();
        {
            llama_context_ptr ctx(llama_init_from_model(model, cp));
            GGML_ASSERT(ctx != nullptr && llama_set_logits_topk(ctx.get(), 8));
            llama_context_ptr draft;
            if (assistant != nullptr) {
                llama_context_params cp_d = cp;
                cp_d.moe_cache_size = 0;
                cp_d.ctx_type       = LLAMA_CONTEXT_TYPE_MTP;
                cp_d.ctx_other      = ctx.get();
                draft.reset(llama_init_from_model(assistant, cp_d));
                GGML_ASSERT(draft != nullptr && llama_set_logits_topk(draft.get(), 8));
            }
            llama_batch_ext_ptr drafted(draft ? llama_batch_ext_init(draft.get()) : nullptr);
            const std::vector<float> h(64, 0.5f);
            int idx = -1; // of the drafted token
            const auto read = [&]() {
                const float * l = llama_get_logits_ith(ctx.get(), 0);
                GGML_ASSERT(l != nullptr);
                rows[arm].insert(rows[arm].end(), l, l + 64);
                if (idx >= 0) {
                    l = llama_get_logits_ith(draft.get(), idx);
                    GGML_ASSERT(l != nullptr);
                    rows[arm].insert(rows[arm].end(), l, l + 64);
                }
            };
            std::mt19937 gen(11);
            std::vector<float> unused;
            llama_batch batch = llama_batch_init(cp.n_batch, 0, 1);
            bool pending = false;
            for (const auto & [n_prompt, cancelled] : std::vector<std::pair<int, bool>> { { 90, false }, { 700, false }, { 40, false }, { 50, false }, { 2300, true }, { 40, true },
                    { 60, false }, { 700, false }, { 2300, true }, { 30, false }, { 40, false } }) {
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1));
                int pos = 0;
                if (cancelled) { // the prompt before this one, without its end
                    if (pending) {
                        read();
                        pending = false;
                    }
                    batch.n_tokens = 0;
                    for (int i = 0; i < 128; ++i) {
                        batch_add(batch, (llama_token) (gen() % 64), i);
                        batch.logits[i] = false;
                    }
                    GGML_ASSERT(llama_decode(ctx.get(), batch) == 0);
                    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1));
                }
                llama_kv_lend_trim(ctx.get(), n_prompt);
                llama_kv_lend_prepare(ctx.get(), n_prompt);
                if (pending) {
                    read();
                }
                while (pos < n_prompt) {
                    decode(ctx.get(), batch, gen, std::min<int>(n_prompt - pos, cp.n_batch), pos, unused);
                }
                for (int i = 0; i < 3; ++i) {
                    batch.n_tokens = 0;
                    batch_add(batch, (llama_token) (gen() % 64), pos++);
                    GGML_ASSERT(llama_decode(ctx.get(), batch) == 0);
                }
                if (draft) {
                    llama_batch_ext_clear(drafted.get());
                    const llama_pos p = pos;
                    idx = llama_batch_ext_add_token(drafted.get(), 0, pos % 64);
                    GGML_ASSERT(idx >= 0 && llama_batch_ext_set_pos(drafted.get(), idx, &p) && llama_batch_ext_set_output_logits(drafted.get(), idx, true) &&
                        llama_batch_ext_set_embd_state(drafted.get(), idx, { h.data(), 1, h.size() }) &&
                        llama_process(draft.get(), LLAMA_PROCESS_TYPE_DECODE, drafted.get()) == 0);
                }
                pending = late;
                if (!late) {
                    read();
                }
            }
            if (pending) {
                read();
            }
            llama_batch_free(batch);
        }
        n_grow   = count(g_log, "KV lend: growth ") - count(g_log, "KV lend: growth failed");
        n_shrink = count(g_log, "KV lend: shrink ");
    }
    printf("late logits, LLAMA_KV_LEND_KEEP=%s%s: %zu of %zu differ, %zu from a full KV, growths %zu, shrinks %zu\n", keep, assistant ? ", with a draft" : "",
        n_diff(rows[1], rows[2]), rows[1].size(), n_diff(rows[0], rows[1]), n_grow, n_shrink);
    expect(n_diff(rows[1], rows[2]) == 0, "late logits: the rows that were still on the device are lost");
    expect(n_diff(rows[0], rows[1]) == 0, "late logits: not the rows of a KV with its full size");
    expect(n_grow > 1 && (n_shrink > 0 || atoi(keep) == 0), "late logits: the KV did not grow and shrink");
    unsetenv("GGML_SCHED_PREFETCH_EXPERTS");
    unsetenv("GGML_SCHED_PREFETCH_MIN_BATCH");
    unsetenv("LLAMA_KV_LEND");
    unsetenv("LLAMA_KV_LEND_KEEP");
    unsetenv("LLAMA_KV_LEND_SHRINK");
}
#endif

#ifndef KV_LEND_R15
// LLAMA_KV_LEND_COMPUTE_STEPS: larger compute buffers at the full context than at the start (the other tests here have less than 16 MiB between
// them, so nothing of them is lent). In between the MoE cache must hold more experts with the switch than without it, at the end the same number.
// The logits stay bit-identical, no growth fails, and little free memory that is enough without the switch is enough with it
static void test_compute_steps(const char * name, llama_model * model, size_t cache) {
    g_lookup = LOOKUP_HOST;
    setenv("LLAMA_MOE_CACHE_DEVICE", "0", 1);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 8192;
    cp.n_batch         = 512;
    cp.n_ubatch        = 512;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.kv_unified      = true;
    cp.swa_full        = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    // MiB of the MoE cache after each growth
    auto after = [](const outcome & o) {
        std::vector<double> res;
        for (size_t p = o.log.find("KV lend: growth "); p != std::string::npos; p = o.log.find("KV lend: growth ", p + 1)) {
            const size_t q = o.log.find("MoE cache ", p);
            double a = 0.0, b = 0.0;
            if (q != std::string::npos && q < o.log.find('\n', p) && sscanf(o.log.c_str() + q, "MoE cache %lf -> %lf", &a, &b) == 2) {
                res.push_back(b);
            }
        }
        return res;
    };
    unsetenv("LLAMA_KV_LEND_COMPUTE_STEPS");
    const outcome ref = run(model, cp, 0, nullptr, false);
    for (const bool keep : { false, true }) {
        unsetenv("LLAMA_KV_LEND_COMPUTE_STEPS");
        const outcome off = run(model, cp, cache, "256", keep);
        const std::vector<double> c_off = after(off);
        size_t slack = SIZE_MAX;
        for (size_t n = (size_t) 256 << 10; keep && slack == SIZE_MAX; n *= 2) { // little free memory: as little as is enough without the switch
            const outcome o = run(model, cp, cache, "256", keep, n);
            if (o.ok && o.n_failed == 0) {
                slack = n;
            }
        }
        expect(off.log.find(" 0.00 MiB more lent to the MoE cache") == std::string::npos, "compute steps: compute buffers are lent");
        {
            setenv("LLAMA_KV_LEND_COMPUTE_STEPS", "1", 1);
            const outcome on    = run(model, cp, cache, "256", keep);
            const outcome tight = keep ? run(model, cp, cache, "256", keep, slack) : on;
            const std::vector<double> c_on = after(on);
            printf("%s, 1 MiB, keep %d: growths %zu (kept %zu, failed %zu), %zu logits differ, misses %llu -> %llu, %.2f -> %.2f MiB in use; with %.2f MiB free: failed %zu, %zu logits differ\n",
                name, keep, on.n_grow, on.n_kept, on.n_failed, n_diff(ref, on), off.misses, on.misses, off.used/1048576.0, on.used/1048576.0,
                keep ? slack/1048576.0 : 0.0, tight.n_failed, n_diff(ref, tight));
            size_t n_more = 0;
            for (size_t i = 0; i < std::min(c_on.size(), c_off.size()); ++i) {
                printf("  after growth %zu: MoE cache %.2f -> %.2f MiB\n", i + 1, c_off[i], c_on[i]);
                expect(c_on[i] >= c_off[i], "compute steps: never a smaller cache");
                n_more += c_on[i] > c_off[i] + 1.0;
            }
            expect(n_diff(ref, off) == 0 && n_diff(ref, on) == 0 && n_diff(ref, tight) == 0, "compute steps: the logits differ");
            expect(on.n_bad == 0 && tight.n_bad == 0, "compute steps: a slot does not hold its expert");
            expect(on.ok && tight.ok && on.n_failed == 0 && tight.n_failed == 0, "compute steps: a growth failed");
            expect(c_on.size() == c_off.size() && c_on.size() >= 3 && n_more >= 1, "compute steps: more experts between the start and the full context");
            expect(!c_on.empty() && c_on.size() == c_off.size() && c_on.back() <= c_off.back() + 0.01, "compute steps: the same cache at the full context");
            expect(on.used <= off.used + 1024*1024, "compute steps: no more device memory at the full context");
        }
    }
    unsetenv("LLAMA_KV_LEND_COMPUTE_STEPS");
}
#endif

#ifndef TEST_MOCK_CARD_ONLY // test-mmproj-visit takes the mock GPU from here
int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    ggml_backend_load_all();
    llama_backend_init();
    init_mock_gpu();
    g_mock_buf_iface.free_buffer             = dev_free_buffer;
    g_mock_dev_buft.iface.alloc_buffer       = dev_alloc;
    g_mock_device_obj.iface.get_memory       = dev_memory;
    g_mock_device_obj.iface.supports_op      = dev_supports_op;
    g_mock_device_obj.iface.init_backend     = dev_init_backend;
    g_mock_reg.iface.get_proc_address        = dev_get_proc;
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        g_log += text;
        g_n_own += strstr(text, "the draft context gives these compute buffers back") != nullptr;
        size_t stay = 0, before = 0;
        const char * kept = strstr(text, "MoE cache kept (LLAMA_KV_LEND_KEEP): ");
        if (kept != nullptr && sscanf(strstr(kept, "): ") + 3, "%zu of %zu experts stay", &stay, &before) == 2) {
            expect(stay <= before, "a kept cache holds more experts than before");
        }
        if (level >= GGML_LOG_LEVEL_ERROR || getenv("LLAMA_TEST_VERBOSE")) {
            fputs(text, stderr);
        }
    }, nullptr);
    setenv("LLAMA_MOE_CACHE_LOOP_COPY", "1", 1);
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

#ifdef KV_LEND_R15
    // growths of an older build: the fault test only
    for (const lookup_mode lookup : { LOOKUP_IN_GRAPH, LOOKUP_DEVICE, LOOKUP_HOST }) {
        g_lookup = lookup;
        setenv("LLAMA_MOE_CACHE_DEVICE", lookup == LOOKUP_DEVICE ? "1" : "0", 1);
        ggml_context_ptr stubs;
        gguf_context_ptr meta = make_gemma4_scaled_meta(stubs, false);
        llama_model_ptr model(llama_model_init_from_user(meta.get(), fill_deterministic_tensor, nullptr, mp));
        llama_model_params mp_d = mp;
        mp_d.tensor_buft_overrides = nullptr;
        llama_model_ptr assistant = gemma4_assistant(mp_d);
        GGML_ASSERT(model != nullptr && assistant != nullptr);
        printf("lookup %d\n", (int) lookup);
        const size_t cache = 40*(64*192 + 96*64)*sizeof(float);
        test_fault("gemma4", model.get(), nullptr, cache, false);
        test_fault("gemma4 and a draft", model.get(), assistant.get(), cache, false);
    }
    printf(g_fail == 0 ? "OK\n" : "FAIL: %d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
#endif
    if (argc > 1) {
        gguf_context_ptr file(gguf_init_from_file(argv[1], { /*.no_alloc =*/ true, /*.ctx =*/ nullptr }));
        GGML_ASSERT(file != nullptr);
        gguf_context_ptr meta(gguf_init_empty());
        gguf_set_kv(meta.get(), file.get());
        const std::string arch = gguf_get_val_str(meta.get(), gguf_find_key(meta.get(), "general.architecture"));
        const uint32_t n_embd = gguf_get_val_u32(meta.get(), gguf_find_key(meta.get(), (arch + ".embedding_length").c_str()));
        gguf_set_val_u32(meta.get(), (arch + ".expert_count").c_str(),               32);
        gguf_set_val_u32(meta.get(), (arch + ".expert_used_count").c_str(),          4);
        gguf_set_val_u32(meta.get(), (arch + ".expert_feed_forward_length").c_str(), 64);
        mp.load_mtp = true; // a skipped tensor has no buffer type
        llama_model_ptr model(llama_model_init_from_user(meta.get(), fill_deterministic_tensor, nullptr, mp));
        GGML_ASSERT(model != nullptr);
        const uint32_t n_layer = gguf_get_val_u32(meta.get(), gguf_find_key(meta.get(), (arch + ".block_count").c_str()));
        const size_t cache = (size_t) n_layer*32*n_embd*64*3*sizeof(float)*6/10;
        const int64_t k_mtp = gguf_find_key(meta.get(), (arch + ".nextn_predict_layers").c_str());
        if (k_mtp >= 0 && gguf_get_val_u32(meta.get(), k_mtp) > 0) { // the draft context of the model itself: the fault test only
            g_lookup = LOOKUP_HOST;
            setenv("LLAMA_MOE_CACHE_DEVICE", "0", 1);
            const char * mode = getenv("LLAMA_KV_LEND_DRAFT");
            test_fault((arch + " and its MTP context, LLAMA_KV_LEND_DRAFT=" + (mode ? mode : "0")).c_str(), model.get(), model.get(), cache, false);
            printf("%zu times the draft context gave its compute buffers back\n", g_n_own);
            expect((mode != nullptr && atoi(mode) > 0) == (g_n_own > 0), "the draft context did not follow LLAMA_KV_LEND_DRAFT");
            printf(g_fail == 0 ? "OK\n" : "FAIL: %d\n", g_fail);
            return g_fail == 0 ? 0 : 1;
        }
        test_model(arch.c_str(), model.get(), cache, LOOKUP_HOST);
        test_model(arch.c_str(), model.get(), cache, LOOKUP_IN_GRAPH);
        test_model(arch.c_str(), model.get(), cache, LOOKUP_DEVICE);
    } else {
        const size_t expert = (64*192 + 96*64)*sizeof(float);
        const char * only = getenv("LLAMA_TEST_ONLY"); // gemma4, scales, inkling, kept, or idle, logits, compute (alone: LLAMA_MOE_PROMPT_LEND, LLAMA_LOGITS_TOPK are read once)
#ifndef KV_LEND_R15
        if (only != nullptr && strcmp(only, "logits") == 0) {
            setenv("LLAMA_LOGITS_TOPK", "1", 1); // the mock is not a CUDA device
#ifdef __GLIBC__
            mallopt(M_PERTURB, 0xa5); // freed memory is filled
#endif
            ggml_context_ptr stubs;
            gguf_context_ptr meta = make_gemma4_scaled_meta(stubs, false);
            llama_model_ptr model(llama_model_init_from_user(meta.get(), fill_deterministic_tensor, nullptr, mp));
            GGML_ASSERT(model != nullptr);
            llama_model_params mp_d = mp;
            mp_d.tensor_buft_overrides = nullptr;
            llama_model_ptr assistant = gemma4_assistant(mp_d);
            GGML_ASSERT(assistant != nullptr);
            for (const lookup_mode lookup : { LOOKUP_HOST, LOOKUP_DEVICE }) {
                g_lookup = lookup;
                setenv("LLAMA_MOE_CACHE_DEVICE", lookup == LOOKUP_DEVICE ? "1" : "0", 1);
                for (const char * keep : { "0", "1", "2" }) {
                    test_late_logits(model.get(), nullptr,         40*expert, keep);
                    test_late_logits(model.get(), assistant.get(), 40*expert, keep);
                }
            }
        }
        if (only != nullptr && strcmp(only, "compute") == 0) {
            ggml_context_ptr stubs;
            const uint32_t n_ff = 2048; // 1.5 MiB per expert
            gguf_context_ptr meta = make_inkling2_loop_scaled_meta(stubs, 16, n_ff);
            llama_model_ptr model(llama_model_init_from_user(meta.get(), fill_deterministic_tensor, nullptr, mp));
            GGML_ASSERT(model != nullptr);
            test_compute_steps("inkling2_loop", model.get(), 24*(size_t) (64*2*n_ff + n_ff*64)*sizeof(float));
        }
        if (only != nullptr && strcmp(only, "idle") == 0) {
            setenv("LLAMA_MOE_PROMPT_LEND", "1", 1);
            ggml_context_ptr stubs;
            gguf_context_ptr meta = make_gemma4_scaled_meta(stubs, false);
            llama_model_ptr model(llama_model_init_from_user(meta.get(), fill_deterministic_tensor, nullptr, mp));
            GGML_ASSERT(model != nullptr);
            for (const lookup_mode lookup : { LOOKUP_HOST, LOOKUP_IN_GRAPH, LOOKUP_DEVICE }) {
                g_lookup = lookup;
                setenv("LLAMA_MOE_CACHE_DEVICE", lookup == LOOKUP_DEVICE ? "1" : "0", 1);
                test_idle_fill(model.get(), 40*expert);
                test_loan_moved_layers(model.get(), 40*expert);
            }
        }
#endif
#ifndef KV_LEND_R15
        if (only == nullptr || strcmp(only, "kept") == 0) {
            ggml_context_ptr stubs;
            gguf_context_ptr meta = make_gemma4_scaled_meta(stubs, false);
            llama_model_ptr model(llama_model_init_from_user(meta.get(), fill_deterministic_tensor, nullptr, mp));
            GGML_ASSERT(model != nullptr);
            for (const lookup_mode lookup : { LOOKUP_IN_GRAPH, LOOKUP_DEVICE, LOOKUP_HOST }) {
                test_kept_graphs("gemma4", model.get(), 40*expert, lookup);
            }
        }
#endif
        if (only == nullptr || strcmp(only, "gemma4") == 0) {
            ggml_context_ptr stubs;
            gguf_context_ptr meta = make_gemma4_scaled_meta(stubs, false);
            llama_model_ptr model(llama_model_init_from_user(meta.get(), fill_deterministic_tensor, nullptr, mp));
            GGML_ASSERT(model != nullptr);
            llama_model_params mp_d = mp;
            mp_d.tensor_buft_overrides = nullptr;
            llama_model_ptr assistant = gemma4_assistant(mp_d);
            GGML_ASSERT(assistant != nullptr);
            test_model("gemma4", model.get(), 40*expert, LOOKUP_IN_GRAPH, 0.0f, assistant.get());
            test_model("gemma4", model.get(), 40*expert, LOOKUP_DEVICE);
            test_model("gemma4", model.get(), 40*expert, LOOKUP_HOST, 0.5f); // no scales: the zero slots alone cancel the experts of the CPU
        }
        if (only == nullptr || strcmp(only, "scales") == 0) {
            ggml_context_ptr stubs;
            gguf_context_ptr meta = make_gemma4_scaled_meta(stubs, true);
            llama_model_ptr model(llama_model_init_from_user(meta.get(), fill_deterministic_tensor, nullptr, mp));
            GGML_ASSERT(model != nullptr);
            test_model("gemma4 with expert scales", model.get(), 40*expert, LOOKUP_HOST);
            test_model("gemma4 with expert scales", model.get(), 40*expert, LOOKUP_HOST, 0.5f);
        }
        if (only == nullptr || strcmp(only, "inkling") == 0) {
            ggml_context_ptr stubs;
            gguf_context_ptr meta = make_inkling2_loop_scaled_meta(stubs);
            llama_model_ptr model(llama_model_init_from_user(meta.get(), fill_deterministic_tensor, nullptr, mp));
            GGML_ASSERT(model != nullptr);
            test_model("inkling2_loop", model.get(), 40*expert, LOOKUP_HOST);
        }
    }
    if (argc == 1 && getenv("LLAMA_TEST_ONLY") == nullptr) {
        expect(g_n_again > 0, "back: no run made the cache again");
    }
    printf(g_fail == 0 ? "OK\n" : "FAIL: %d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
#endif
#endif
