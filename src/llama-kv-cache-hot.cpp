// SPDX-License-Identifier: AGPL-3.0-only
#include "llama-kv-cache-hot.h"

#include "llama-cparams.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-alloc.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstring>
#include <mutex>
#include <set>
#include <tuple>

static thread_local const llama_kv_hot_params * g_kv_hot_request = nullptr;
static thread_local llama_kv_hot_graph        * g_kv_hot_graph   = nullptr;

static thread_local uint32_t                    g_kv_hot_next_id = 0;

llama_kv_hot_scope::llama_kv_hot_scope(const llama_kv_hot_params * params) : prev(g_kv_hot_request), prev_id(g_kv_hot_next_id) {
    g_kv_hot_request = params;
    g_kv_hot_next_id = 0;
}
llama_kv_hot_scope::~llama_kv_hot_scope() {
    g_kv_hot_request = prev;
    g_kv_hot_next_id = prev_id;
}
uint32_t llama_kv_hot_scope::next_id() { return g_kv_hot_next_id++; }
const llama_kv_hot_params * llama_kv_hot_scope::request() { return g_kv_hot_request; }

llama_memory_i * llama_kv_hot_create_memory(const llama_model & model, const llama_memory_params & params, const llama_cparams & cparams) {
    llama_kv_hot_params hot;
    hot.n_window  = std::max(0, cparams.kv_window);
    hot.n_sinks   = cparams.kv_sinks;
    hot.n_ubatch  = cparams.n_ubatch;
    hot.n_seq_max = std::max<uint32_t>(1, cparams.n_seq_max);
    hot.type      = cparams.type_kv_window;
    hot.n_active  = cparams.kv_window_slots;
    hot.n_full    = cparams.kv_window_n_ctx;
    while (true) {
        hot.skip = cparams.kv_window_skip;
        llama_kv_hot_scope scope(cparams.kv_window >= 0 && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !params.mem_other ? &hot : nullptr);
        try {
            return model.create_memory(params, cparams);
        } catch (const llama_kv_hot_unsupported & err) {
            cparams.kv_window_skip |= 1u << err.id; // each cache only once
        }
    }
}

static thread_local llama_kv_hot_ubatch_scope * g_kv_hot_ubatch = nullptr;

static std::mutex               g_kv_hot_mtx;
static std::set<llama_kv_hot *> g_kv_hot_all;

static uint64_t kv_hot_next_scope() {
    static std::atomic<uint64_t> next{1};
    return next++;
}

llama_kv_hot_ubatch_scope::llama_kv_hot_ubatch_scope(const void * owner, std::function<void()> sync) :
    id(kv_hot_next_scope()), owner(owner), sync(std::move(sync)), prev(g_kv_hot_ubatch) {
    g_kv_hot_ubatch = this;
}
llama_kv_hot_ubatch_scope::~llama_kv_hot_ubatch_scope() {
    g_kv_hot_ubatch = prev;
    // the last ubatch first, its moves came after those of the others
    for (auto it = cbs.rbegin(); it != cbs.rend(); ++it) {
        (*it)();
    }
}
void llama_kv_hot_ubatch_scope::on_failed(std::function<void()> cb) {
    if (g_kv_hot_ubatch) {
        g_kv_hot_ubatch->cbs.push_back(std::move(cb));
    }
}
const llama_kv_hot_ubatch_scope * llama_kv_hot_ubatch_scope::current() { return g_kv_hot_ubatch; }
void llama_kv_hot_ubatch_scope::forget(const void * owner) {
    std::lock_guard<std::mutex> lock(g_kv_hot_mtx);
    for (auto * hot : g_kv_hot_all) {
        hot->syncs.erase(owner);
    }
}

static uint32_t kv_hot_n_blocks(uint32_t n) {
    return (n + GGML_FA_HOT_BLOCK - 1)/GGML_FA_HOT_BLOCK;
}

//
// llama_kv_hot
//

uint32_t llama_kv_hot::blocks_per_seq(const llama_kv_hot_params & params) {
    // a window that does not start at a block touches one block more, and the block that left it last can come back (rejected drafts)
    return kv_hot_n_blocks(params.n_window) + 2 + kv_hot_n_blocks(params.n_sinks);
}

uint32_t llama_kv_hot::n_slots_for(const llama_kv_hot_params & params, uint32_t kv_size, uint32_t n_stream) {
    const uint32_t n_active = params.n_active ? std::min(params.n_active, params.n_seq_max) : params.n_seq_max;
    const uint64_t n        = uint64_t(n_active)*blocks_per_seq(params) + kv_hot_n_blocks(params.n_ubatch) + 1;
    return (uint32_t) std::min<uint64_t>(n, uint64_t(kv_hot_n_blocks(std::max(kv_size, params.n_full)))*n_stream);
}

bool llama_kv_hot::force() {
    const char * e = getenv("LLAMA_KV_WINDOW_FORCE");
    return e && atoi(e) != 0;
}

bool llama_kv_hot::saves(const llama_kv_hot_params & params, uint32_t kv_size, uint32_t n_stream, ggml_type type_k, ggml_type type_v) {
    const uint64_t n_all  = uint64_t(kv_hot_n_blocks(std::max(kv_size, params.n_full)))*n_stream;
    const uint64_t n_pool = n_slots_for(params, kv_size, n_stream);
    if (n_pool >= n_all) {
        return false;
    }
    const uint64_t hot  = 2*ggml_row_size(params.type, 1024);
    const uint64_t cold = ggml_row_size(type_k, 1024) + ggml_row_size(type_v, 1024);
    return force() || n_pool*hot + n_all*cold < n_all*hot;
}

llama_kv_hot::llama_kv_hot(const llama_kv_hot_params & params_, uint32_t kv_size, uint32_t n_stream, bool no_alloc) :
    params(params_), kv_size(kv_size), n_stream(n_stream), n_blocks(kv_hot_n_blocks(kv_size)),
    n_slots(n_slots_for(params_, kv_size, n_stream)), bufs(no_alloc) {
    params.n_active = params.n_active ? std::min(params.n_active, params.n_seq_max) : params.n_seq_max;
    // the pool has room for them while one sequence is active, if it holds more than one window
    n_back = params.n_active > 1 ? std::max<uint32_t>(params.n_window, GGML_FA_HOT_BLOCK) : GGML_FA_HOT_BLOCK;
    clear();
    std::lock_guard<std::mutex> lock(g_kv_hot_mtx);
    g_kv_hot_all.insert(this);
}

llama_kv_hot::~llama_kv_hot() {
    {
        std::lock_guard<std::mutex> lock(g_kv_hot_mtx);
        g_kv_hot_all.erase(this);
    }
    if (n_demoted > 0 || n_cold > 0) {
        LLAMA_LOG_INFO("%s: KV window: %llu blocks converted, %llu hot again, %llu brought back from %s, %llu forced out, %llu tokens without a block\n",
                __func__, (unsigned long long) n_demoted, (unsigned long long) n_back_hits, (unsigned long long) n_promoted,
                layers.empty() ? "" : "the cache", (unsigned long long) n_forced, (unsigned long long) n_cold);
    }
    if (n_spilled > 0 || n_restored > 0) {
        LLAMA_LOG_INFO("%s: KV window: %llu blocks moved to host memory, %llu back, %.1f ms, at most %.2f MiB there\n", __func__,
                (unsigned long long) n_spilled, (unsigned long long) n_restored, t_moves_us/1000.0,
                double(n_ram_max)/n_ram_chunk*ram_chunk_size/1024.0/1024.0);
    }
}

void llama_kv_hot::clear() {
    const size_t n = size_t(n_blocks)*n_stream;
    map.assign(n, -1);
    is_hot.assign(n, 0);
    held.assign(n, -1);
    ram.assign(n, -1);
    converted.assign(n, 1);
    owner.assign(n_slots, -1);
    slot_scope.assign(n_slots, 0);
    block_scope.assign(n, 0);
    seq_used.assign(params.n_seq_max, 0);
    std::fill(ram_owner.begin(), ram_owner.end(), -1);
}

const char * llama_kv_hot::check_layer(ggml_backend_dev_t dev, const ggml_tensor * k, const ggml_tensor * v,
        int64_t dk, int64_t dv, int64_t n_head, int64_t n_head_kv, uint32_t n_ubatch) const {
    const int64_t blck = std::max(ggml_blck_size(k->type), ggml_blck_size(params.type));
    if (v && v->type != k->type && k->type != params.type) {
        return "K and V have different types, and K is not in the type of the window";
    }
    if (n_head_kv <= 0 || k->ne[0] != dk*n_head_kv || (v && v->ne[0] != dv*n_head_kv) || n_head % n_head_kv != 0) {
        return "the heads do not divide the rows of the cache";
    }
    if (!v) {
        dv = std::min(dv, dk); // the attention reads V out of the K rows
    }
    if (dk % blck != 0 || dv % blck != 0) {
        return "the head size is not a multiple of the block size of the types";
    }
    if (dev == nullptr) {
        return nullptr;
    }

    // ask for the node itself, for one row and for a full ubatch
    for (const int64_t n_q : { int64_t(1), int64_t(n_ubatch) }) {
        ggml_init_params ip = { 24*ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx { ggml_init(ip) };
        ggml_context * c = ctx.get();
        const int64_t n_kv   = GGML_PAD(std::min<int64_t>(kv_size, 1024), GGML_FA_HOT_BLOCK);
        const int64_t n_rows = GGML_FA_HOT_BLOCK;
        ggml_tensor * kc = ggml_new_tensor_3d(c, k->type, k->ne[0], n_kv, 1);
        ggml_tensor * vc = v ? ggml_new_tensor_3d(c, v->type, v->ne[0], n_kv, 1) : kc;
        ggml_tensor * q  = ggml_new_tensor_4d(c, GGML_TYPE_F32, dk, n_q, n_head, 1);
        ggml_tensor * kv = ggml_permute(c, ggml_view_4d(c, kc, dk, n_head_kv, n_kv, 1, ggml_row_size(k->type, dk), kc->nb[1], kc->nb[2], 0), 0, 2, 1, 3);
        ggml_tensor * vv = ggml_permute(c, ggml_view_4d(c, vc, dv, n_head_kv, n_kv, 1, ggml_row_size(vc->type, v ? dv : dk), vc->nb[1], vc->nb[2], 0), 0, 2, 1, 3);
        ggml_tensor * m  = ggml_new_tensor_4d(c, GGML_TYPE_F16, n_kv, n_q, 1, 1);
        ggml_tensor * fa = ggml_flash_attn_ext(c, q, kv, vv, m, 1.0f, 0.0f, 0.0f);
        ggml_tensor * pool = ggml_new_tensor_1d(c, params.type, n_rows*(k->ne[0] + (v ? v->ne[0] : 0)));
        ggml_tensor * ids  = ggml_new_tensor_2d(c, GGML_TYPE_I32, n_kv/GGML_FA_HOT_BLOCK, 1);
        ggml_flash_attn_ext_set_hot(fa, pool, ids, n_rows);
        ggml_prec_set_acc(fa, GGML_PREC_F32);
        if (!ggml_backend_dev_supports_op(dev, fa)) {
            return "the device has no flash attention over two cache types";
        }
        // decoding must read both types in place: a copy of the whole cache to f16 for every token is slow.
        if (n_q == 1) {
            typedef bool (*in_place_fn)(const ggml_tensor *);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            auto in_place = reg ? (in_place_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fa_hot_in_place") : nullptr;
            if (in_place && !in_place(fa) && !force()) {
                return "the device would copy the cache for every token or prompt with this head size and these types";
            }
        }
        // the moves between the pool and the cache
        ggml_tensor * rows = ggml_new_tensor_1d(c, GGML_TYPE_I32, GGML_FA_HOT_BLOCK);
        for (ggml_tensor * t : { kc, vc }) {
            ggml_tensor * back = ggml_get_rows(c, ggml_view_2d(c, pool, t->ne[0], n_rows, ggml_row_size(params.type, t->ne[0]), 0), rows);
            ggml_tensor * cold = ggml_set_rows(c, ggml_view_2d(c, t, t->ne[0], n_kv, t->nb[1], 0), back, rows);
            if (!ggml_backend_dev_supports_op(dev, back) || !ggml_backend_dev_supports_op(dev, cold)) {
                return "the device cannot convert rows between the two cache types";
            }
        }
    }
    return nullptr;
}

// the pool tensors of n_slots blocks for all layers
static void kv_hot_make_pools(std::map<ggml_backend_buffer_type_t, ggml_context_ptr> & ctxs, std::vector<llama_kv_hot::layer> & layers,
        ggml_type type, uint32_t n_slots) {
    for (auto & l : layers) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(l.k->buffer);
        auto & ctx = ctxs[buft];
        if (!ctx) {
            ggml_init_params ip = { 4*1024*ggml_tensor_overhead(), nullptr, true };
            ctx.reset(ggml_init(ip));
        }
        const int64_t n_rows = int64_t(n_slots)*GGML_FA_HOT_BLOCK;
        const size_t  nb_k   = ggml_row_size(type, l.k->ne[0]);
        l.pool = ggml_new_tensor_1d(ctx.get(), type, n_rows*(l.k->ne[0] + (l.v ? l.v->ne[0] : 0)));
        ggml_format_name(l.pool, "cache_hot_l%d", l.il);
        l.k_rows = ggml_view_2d(ctx.get(), l.pool, l.k->ne[0], n_rows, nb_k, 0);
        l.v_rows = l.v ? ggml_view_2d(ctx.get(), l.pool, l.v->ne[0], n_rows, ggml_row_size(type, l.v->ne[0]), n_rows*nb_k) : nullptr;
    }
}

void llama_kv_hot::add_layer(int32_t il, ggml_tensor * k, ggml_tensor * v) {
    layers.push_back({ il, k, v, nullptr, nullptr, nullptr });
    ram_offs[0].push_back(ram_chunk_size);
    ram_chunk_size += size_t(n_ram_chunk)*GGML_FA_HOT_BLOCK*ggml_row_size(params.type, k->ne[0]);
    ram_offs[1].push_back(ram_chunk_size);
    ram_chunk_size += v ? size_t(n_ram_chunk)*GGML_FA_HOT_BLOCK*ggml_row_size(params.type, v->ne[0]) : 0;
}

void llama_kv_hot::alloc() {
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctxs;
    kv_hot_make_pools(ctxs, layers, params.type, n_slots);
    for (auto & [buft, ctx] : ctxs) {
        ggml_backend_buffer_t buf = bufs.emplace(std::move(ctx), buft, "kv window");
        LLAMA_LOG_INFO("%s: %10s KV window buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf),
                ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }
}

bool llama_kv_hot::grow(uint32_t n_active) {
    n_active = std::min(n_active, params.n_seq_max);
    if (n_active <= params.n_active) {
        return true;
    }
    if (n_active <= n_grow_refused || bufs.no_alloc) {
        return false;
    }
    if (const char * e = getenv("LLAMA_KV_WINDOW_GROW"); e && atoi(e) == 0) { // for tests
        return false;
    }
    llama_kv_hot_params p = params;
    p.n_active = n_active;
    const uint32_t n_new = n_slots_for(p, kv_size, n_stream);

    // the old pool is there until the rows are copied. Some memory stays free, other things grow as well
    static const size_t keep = [] {
        const char * e = getenv("LLAMA_KV_WINDOW_GROW_KEEP_MIB");
        return size_t(e ? std::max(0, atoi(e)) : 512) << 20;
    }();
    size_t size = 0;
    if (!resize(n_new, keep, size)) {
        n_grow_refused = n_active;
        LLAMA_LOG_INFO("%s: KV window: no device memory for the windows of %u sequences at a time (%.2f MiB and %.0f MiB to spare), it stays at %u\n",
                __func__, n_active, size/1024.0/1024.0, keep/1024.0/1024.0, params.n_active);
        return false;
    }
    params = p;
    LLAMA_LOG_INFO("%s: KV window: room for %u sequences at a time now, %.2f MiB\n", __func__, n_active, size/1024.0/1024.0);
    return true;
}

static void kv_hot_copy_pool(const std::vector<llama_kv_hot::layer> & src, const std::vector<llama_kv_hot::layer> & dst) {
    for (size_t il = 0; il < src.size(); ++il) {
        ggml_init_params ip = { 2*ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx { ggml_init(ip) };
        for (const auto & [a, b] : { std::make_pair(src[il].k_rows, dst[il].k_rows), std::make_pair(src[il].v_rows, dst[il].v_rows) }) {
            if (a) {
                ggml_tensor * part = ggml_view_2d(ctx.get(), b, a->ne[0], a->ne[1], a->nb[1], 0);
                ggml_backend_view_init(part);
                ggml_backend_tensor_copy(a, part);
            }
        }
    }
}

// a larger pool with the same rows; size: of the new one
bool llama_kv_hot::resize(uint32_t n_new, size_t keep_free, size_t & size) {
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctxs;
    std::vector<layer> next = layers;
    kv_hot_make_pools(ctxs, next, params.type, n_new);

    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> next_bufs;
    bool ok = true;
    size = 0;
    for (auto & [buft, ctx] : ctxs) {
        const size_t n = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        size_t free = SIZE_MAX, total = 0;
        if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            ggml_backend_dev_memory(dev, &free, &total);
        }
        size += n;
        ok = ok && (free == SIZE_MAX || free >= n + keep_free);
    }
    for (auto it = ctxs.begin(); ok && it != ctxs.end(); ++it) {
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(it->second.get(), it->first));
        ok = buf != nullptr;
        next_bufs.emplace_back(std::move(it->second), std::move(buf));
    }
    if (!ok) {
        return false;
    }
    sync();
    kv_hot_copy_pool(layers, next);
    bufs.bufs = std::move(next_bufs);
    layers = std::move(next);
    owner.resize(n_new, -1);
    slot_scope.resize(n_new, 0);
    n_slots = n_new;
    generation++;
    return true;
}

bool llama_kv_hot::can_copy_from(const llama_kv_hot & src) const {
    return src.params.n_window == params.n_window && src.params.n_sinks == params.n_sinks && src.params.type == params.type &&
        src.params.n_seq_max == params.n_seq_max && src.n_stream == n_stream && src.layers.size() == layers.size() && src.n_slots >= n_slots;
}

bool llama_kv_hot::copy_from(const llama_kv_hot & src) {
    if (!can_copy_from(src)) {
        return false;
    }
    size_t size;
    if (src.n_slots > n_slots && !resize(src.n_slots, 0, size)) { // it has grown for more sequences
        return false;
    }
    src.sync();
    kv_hot_copy_pool(src.layers, layers);

    const auto copy = [&](auto & a, const auto & b) {
        for (uint32_t s = 0; s < n_stream; ++s) {
            std::copy_n(b.begin() + size_t(s)*src.n_blocks, std::min(src.n_blocks, n_blocks), a.begin() + size_t(s)*n_blocks);
        }
    };
    // the block here, -1 (its rows are given up) behind the end of a smaller cache: no cell there is in use
    const auto moved = [&](int32_t block) {
        return block < 0 || block%src.n_blocks >= n_blocks ? -1 : int32_t(block/src.n_blocks*n_blocks + block%src.n_blocks);
    };
    clear();
    copy(map,       src.map);
    copy(is_hot,    src.is_hot);
    copy(held,      src.held);
    copy(ram,       src.ram);
    copy(converted, src.converted);
    for (uint32_t s = 0; s < n_slots; ++s) {
        owner[s] = moved(src.owner[s]);
    }
    ram_chunks = src.ram_chunks; // one of the two caches is gone before the other one moves a row
    ram_owner  = src.ram_owner;
    for (auto & block : ram_owner) {
        block = moved(block);
    }
    params.n_active = src.params.n_active;
    n_back          = src.n_back;
    seq_used        = src.seq_used;
    tick            = src.tick;
    n_demoted  = src.n_demoted;  n_back_hits = src.n_back_hits; n_promoted = src.n_promoted; n_forced  = src.n_forced; n_cold = src.n_cold;
    n_spilled  = src.n_spilled;  n_restored  = src.n_restored;  t_moves_us = src.t_moves_us; n_ram_max = src.n_ram_max;
    return true;
}

std::vector<llama_pos> llama_kv_hot::window_refs(const llama_kv_cells_vec & cells, const std::vector<llama_seq_id> & strm,
        const std::vector<std::vector<uint32_t>> & idxs) const {
    std::vector<llama_pos> refs(size_t(n_stream)*params.n_seq_max);
    for (uint32_t st = 0; st < n_stream; ++st) {
        for (uint32_t q = 0; q < params.n_seq_max; ++q) {
            refs[st*params.n_seq_max + q] = cells[st].seq_pos_max(q) + 1;
        }
    }
    for (size_t i = 0; i < idxs.size(); ++i) {
        const auto & c = cells[strm[i]];
        for (const uint32_t idx : idxs[i]) {
            for (uint32_t q = 0; q < params.n_seq_max; ++q) {
                if (c.seq_has(idx, q)) {
                    auto & ref = refs[strm[i]*params.n_seq_max + q];
                    ref = std::min(ref, c.pos_get(idx));
                }
            }
        }
    }
    return refs;
}

int32_t llama_kv_hot::block_need(const llama_kv_cells_vec & cells, const std::vector<llama_pos> & refs, int32_t block) const {
    const int32_t  strm = block/n_blocks;
    const auto &   c    = cells[strm];
    const uint32_t i0   = (block%n_blocks)*GGML_FA_HOT_BLOCK;
    int32_t need = INT32_MIN;
    for (uint32_t q = 0; q < params.n_seq_max; ++q) {
        llama_pos p_min = INT32_MAX;
        llama_pos p_max = -1;
        c.seq_for_cells(q, i0, i0 + GGML_FA_HOT_BLOCK, [&](uint32_t i) {
            p_min = std::min(p_min, c.pos_get(i));
            p_max = std::max(p_max, c.pos_get(i));
            return true;
        });
        if (p_max < 0) {
            continue;
        }
        if (p_min < (llama_pos) params.n_sinks) {
            return INT32_MAX;
        }
        need = std::max(need, p_max - refs[strm*params.n_seq_max + q] + (int32_t) params.n_window);
    }
    return need;
}

bool llama_kv_hot::in_block(const llama_kv_cells_vec & cells, int32_t block, const std::vector<llama_seq_id> & seq_ids) const {
    const uint32_t i0 = (block%n_blocks)*GGML_FA_HOT_BLOCK;
    for (const llama_seq_id q : seq_ids) {
        if (cells[block/n_blocks].seq_any(q, i0, i0 + GGML_FA_HOT_BLOCK)) {
            return true;
        }
    }
    return false;
}

bool llama_kv_hot::empty_block(const llama_kv_cells_vec & cells, int32_t block) const {
    const auto &   c  = cells[block/n_blocks];
    const uint32_t i0 = (block%n_blocks)*GGML_FA_HOT_BLOCK;
    const uint32_t i1 = std::min(i0 + GGML_FA_HOT_BLOCK, kv_size);
    for (uint32_t i = i0; i < i1; ++i) {
        if (!c.is_empty(i)) {
            return false;
        }
    }
    return true;
}

uint64_t llama_kv_hot::scope_id() const {
    const auto * scope = llama_kv_hot_ubatch_scope::current();
    return scope ? scope->id : kv_hot_next_scope();
}

void llama_kv_hot::sync() const {
    if (const auto * scope = llama_kv_hot_ubatch_scope::current()) {
        scope->sync();
    }
    for (const auto & [ctx, fn] : syncs) {
        GGML_UNUSED(ctx);
        fn();
    }
}

void llama_kv_hot::bind(int32_t block, int32_t slot) {
    held[block] = slot;
    owner[slot] = block;
    map[block]  = is_hot[block] ? slot : -1;
}

void llama_kv_hot::unbind(int32_t block) {
    if (held[block] >= 0) {
        owner[held[block]] = -1;
    }
    held[block] = -1;
    map[block]  = -1;
}

void llama_kv_hot::ram_free(int32_t block) {
    if (ram[block] >= 0) {
        ram_owner[ram[block]] = -1;
        ram[block] = -1;
    }
}

void llama_kv_hot::drop(int32_t block) {
    unbind(block);
    ram_free(block);
    is_hot[block]    = 0;
    converted[block] = 1;
}

int32_t llama_kv_hot::ram_take() {
    for (size_t i = 0; i < ram_owner.size(); ++i) {
        if (ram_owner[i] == -1) {
            return (int32_t) i;
        }
    }
    auto c = std::make_shared<chunk>();
    // memory the device can copy from directly, if it has such a type
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(layers[0].k->buffer));
    if (ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr) {
        c->buf.reset(ggml_backend_buft_alloc_buffer(buft, ram_chunk_size));
    }
    if (c->buf) {
        c->base = (char *) ggml_backend_buffer_get_base(c->buf.get());
    } else {
        try {
            c->mem.resize(ram_chunk_size);
        } catch (const std::bad_alloc &) {
            return -1;
        }
        c->base = c->mem.data();
    }
    const int32_t res = (int32_t) ram_owner.size();
    ram_chunks.push_back(std::move(c));
    ram_owner.resize(ram_owner.size() + n_ram_chunk, -1);
    n_ram_max = std::max<uint32_t>(n_ram_max, ram_owner.size());
    return res;
}

char * llama_kv_hot::ram_ptr(int32_t r, size_t il, bool is_v) const {
    const ggml_tensor * t = is_v ? layers[il].v : layers[il].k;
    return ram_chunks[r/n_ram_chunk]->base + ram_offs[is_v][il] + size_t(r%n_ram_chunk)*GGML_FA_HOT_BLOCK*ggml_row_size(params.type, t->ne[0]);
}

void llama_kv_hot::run(const moves & mv) {
    if (mv.out.empty() && mv.in.empty()) {
        return;
    }
    sync();
    const int64_t t0 = ggml_time_us();
    for (const bool out : { true, false }) {
        std::vector<move> list = out ? mv.out : mv.in;
        std::sort(list.begin(), list.end(), [](const move & a, const move & b) { return a.slot < b.slot; });
        for (size_t i = 0; i < list.size(); ) {
            size_t n = 1;
            while (i + n < list.size() && list[i + n].slot == list[i].slot + (int32_t) n && list[i + n].ram == list[i].ram + (int32_t) n &&
                    list[i + n].ram/n_ram_chunk == list[i].ram/n_ram_chunk) {
                n++;
            }
            for (size_t il = 0; il < layers.size(); ++il) {
                for (const bool is_v : { false, true }) {
                    ggml_tensor * t = is_v ? layers[il].v_rows : layers[il].k_rows;
                    if (!t) {
                        continue;
                    }
                    const size_t nb = GGML_FA_HOT_BLOCK*t->nb[1];
                    if (out) {
                        ggml_backend_tensor_get(t, ram_ptr(list[i].ram, il, is_v), list[i].slot*nb, n*nb);
                    } else {
                        ggml_backend_tensor_set(t, ram_ptr(list[i].ram, il, is_v), list[i].slot*nb, n*nb);
                    }
                }
            }
            i += n;
        }
    }
    n_spilled  += mv.out.size();
    n_restored += mv.in.size();
    t_moves_us += ggml_time_us() - t0;
}

int32_t llama_kv_hot::take_slot(const llama_kv_cells_vec & cells, const std::vector<llama_pos> & refs, const std::vector<uint8_t> & keep,
        const llama_kv_hot_plan * plan, bool host, moves & mv) {
    const uint64_t scope = scope_id();
    for (uint32_t s = 0; s < n_slots; ++s) {
        if (owner[s] < 0 && (!host || slot_scope[s] != scope)) {
            return s;
        }
    }
    // the sequence that was idle longest first, of one sequence the oldest rows; ties go to the lower block of cells
    typedef std::tuple<uint64_t, int32_t, int32_t> key_t;
    int32_t best = -1;
    key_t   best_key;
    for (uint32_t s = 0; s < n_slots; ++s) {
        const int32_t block = owner[s];
        if (block < 0 || keep[block]) {
            continue;
        }
        const bool demoted = plan && std::any_of(plan->demote.begin(), plan->demote.end(), [&](const auto & m) { return m.block == block; });
        if (host && (demoted || slot_scope[s] == scope)) {
            continue;
        }
        if (ram[block] < 0 && block_scope[block] == scope) {
            continue; // the graph that writes the rows is still to run
        }
        uint64_t used = 0;
        const uint32_t i0 = (block%n_blocks)*GGML_FA_HOT_BLOCK;
        for (uint32_t q = 0; q < params.n_seq_max; ++q) {
            if (seq_used[q] > used && cells[block/n_blocks].seq_any(q, i0, i0 + GGML_FA_HOT_BLOCK)) {
                used = seq_used[q];
            }
        }
        const key_t key { used, block_need(cells, refs, block), block };
        if (best < 0 || key < best_key) {
            best     = s;
            best_key = key;
        }
    }
    if (best < 0) {
        return -1;
    }
    const int32_t block = owner[best];
    if (ram[block] < 0) {
        const int32_t r = ram_take();
        if (r < 0) {
            if (!converted[block]) {
                sync();
                move_to_cache(block);
                n_forced++;
            }
            drop(block);
            return best;
        }
        ram[block]   = r;
        ram_owner[r] = block;
        mv.out.push_back({ best, r });
    }
    unbind(block);
    return best;
}

void llama_kv_hot::update(const llama_kv_cells_vec & cells, const std::vector<llama_seq_id> & strm,
        const std::vector<std::vector<uint32_t>> & idxs, llama_kv_hot_plan & plan) {
    plan.demote.clear();
    plan.promote.clear();
    plan.pad.clear();
    plan.cold.clear();
    plan.n_tokens = 0;

    const uint64_t scope = scope_id();
    if (const auto * sc = llama_kv_hot_ubatch_scope::current()) {
        syncs[sc->owner] = sc->sync;
    }

    std::vector<int32_t>  touched;
    std::vector<uint32_t> n_written;
    std::vector<uint8_t>  keep(size_t(n_blocks)*n_stream, 0); // blocks this ubatch needs in the pool
    std::vector<llama_seq_id> active;
    for (size_t s = 0; s < idxs.size(); ++s) {
        for (const uint32_t idx : idxs[s]) {
            const int32_t block = strm[s]*n_blocks + idx/GGML_FA_HOT_BLOCK;
            size_t i = touched.size();
            while (i > 0 && touched[i - 1] != block) {
                --i;
            }
            if (i == 0) {
                touched.push_back(block);
                n_written.push_back(1);
                keep[block] = 1;
            } else {
                n_written[i - 1]++;
            }
            plan.n_tokens++;
        }
    }
    tick++;
    for (uint32_t q = 0; q < params.n_seq_max; ++q) {
        for (size_t s = 0; s < idxs.size(); ++s) {
            const auto & c = cells[strm[s]];
            if (std::any_of(idxs[s].begin(), idxs[s].end(), [&](uint32_t idx) { return c.seq_has(idx, q); })) {
                active.push_back(q);
                seq_used[q] = tick;
                break;
            }
        }
    }

    // (1) the blocks with better rows: hot exactly while they are in a window or get new tokens
    const auto refs = window_refs(cells, strm, idxs);
    std::vector<int32_t> bring;
    std::vector<int32_t> demote;
    for (int32_t block = 0; block < (int32_t) keep.size(); ++block) {
        if (!alive(block)) {
            continue;
        }
        const bool is_touched = keep[block];
        if (!is_touched && !in_block(cells, block, active)) {
            if (empty_block(cells, block)) {
                drop(block); // its tokens were removed
            }
            continue;
        }
        const int32_t need = block_need(cells, refs, block);
        if (need > 0 || is_touched) {
            keep[block] = 1;
            n_back_hits += !is_hot[block];
            is_hot[block] = 1;
            if (held[block] < 0) {
                bring.push_back(block);
            } else {
                map[block] = held[block];
            }
            continue;
        }
        is_hot[block] = 0;
        map[block]    = -1;
        if (!converted[block]) {
            demote.push_back(block);
            keep[block] = 1; // until the plan has it
            if (held[block] < 0) {
                bring.push_back(block);
            }
        } else if (need <= -(int32_t) n_back) {
            drop(block);
        }
    }

    // (2) rows from host memory
    moves mv;
    for (const int32_t block : bring) {
        const int32_t slot = take_slot(cells, refs, keep, nullptr, true, mv);
        if (slot < 0) {
            if (!converted[block]) {
                run(mv);
                mv = {};
                move_to_cache(block); // more sequences than fit: this one goes on with the smaller type
            }
            n_forced++;
            keep[block] = std::find(touched.begin(), touched.end(), block) != touched.end();
            drop(block);
            continue;
        }
        bind(block, slot);
        mv.in.push_back({ slot, ram[block] });
    }
    for (const int32_t block : demote) {
        if (held[block] >= 0) {
            plan.demote.push_back({ held[block], block });
            converted[block] = 1;
            n_demoted++;
        }
        keep[block] = 0;
    }

    // (3) a pool block for every block that gets tokens
    for (size_t t = 0; t < touched.size(); ++t) {
        const int32_t block = touched[t];
        if (held[block] < 0) {
            int32_t slot = take_slot(cells, refs, keep, &plan, false, mv);
            if (slot < 0) {
                // too many sequences at once: the hot block that is needed least is converted inside its window
                int32_t least = INT32_MAX;
                int32_t out   = -1;
                for (uint32_t s = 0; s < n_slots; ++s) {
                    const int32_t b = owner[s];
                    if (b < 0 || std::find(touched.begin(), touched.end(), b) != touched.end()) {
                        continue;
                    }
                    const int32_t need = block_need(cells, refs, b);
                    if (out < 0 || need < least) {
                        least = need;
                        out   = b;
                    }
                }
                if (out < 0) {
                    continue;
                }
                slot = held[out];
                if (!converted[out]) {
                    plan.demote.push_back({ slot, out });
                    n_demoted++;
                }
                n_forced++;
                keep[out] = 0;
                drop(out);
            }
            is_hot[block] = 1;
            bind(block, slot);

            const auto &   c  = cells[block/n_blocks];
            const uint32_t i0 = (block%n_blocks)*GGML_FA_HOT_BLOCK;
            const uint32_t i1 = std::min(i0 + GGML_FA_HOT_BLOCK, kv_size);
            uint32_t n_used = 0;
            for (uint32_t i = i0; i < i1; ++i) {
                n_used += !c.is_empty(i);
            }
            if (n_used > n_written[t]) {
                plan.promote.push_back({ slot, block });
                n_promoted++;
            }
        }
    }
    run(mv);

    // (4) the new tokens
    for (const int32_t block : touched) {
        if (map[block] >= 0) {
            converted[block]   = 0;
            block_scope[block] = scope;
            ram_free(block);
        }
    }
    for (int32_t block = 0; block < (int32_t) keep.size(); ++block) {
        if (keep[block] && held[block] >= 0) {
            slot_scope[held[block]] = scope;
        }
    }
    for (const auto & m : plan.demote) {
        slot_scope[m.slot] = scope;
    }
    uint32_t i = 0;
    for (size_t s = 0; s < idxs.size(); ++s) {
        for (const uint32_t idx : idxs[s]) {
            if (pool_row(strm[s], idx) < 0) {
                plan.cold.push_back(i);
            }
            i++;
        }
    }
    // (5) a prompt graph has the moves of the reserved graph (plan_max), whether so many blocks leave the window or not. With another
    // shape the compute buffer would be planned again for every ubatch, which first waits for the device: the CPU could not
    // prepare a ubatch (its mask alone has n_ubatch*n_kv values) while the device computes the one before.
    // The rows of a block that takes new tokens now are never read from the cache, so writing them there early is harmless.
    static const bool pad_moves = getenv("LLAMA_KV_WINDOW_PAD") == nullptr || atoi(getenv("LLAMA_KV_WINDOW_PAD")) != 0;
    if (pad_moves && plan.n_tokens > 32) {
        std::vector<llama_kv_hot_plan::move> own;
        for (const int32_t block : touched) {
            if (held[block] >= 0 && std::none_of(plan.promote.begin(), plan.promote.end(), [&](const auto & m) { return m.block == block; })) {
                own.push_back({ held[block], block });
            }
        }
        const size_t n_max = n_demote_max();
        for (size_t j = 0; !own.empty() && plan.demote.size() + plan.pad.size() < n_max; ++j) {
            plan.pad.push_back(own[j % own.size()]);
        }
    }
    if (!plan.cold.empty()) {
        if (n_cold == 0) {
            LLAMA_LOG_WARN("%s: the KV window has no free block for %zu of %u tokens, they are stored as %s\n", __func__,
                    plan.cold.size(), plan.n_tokens, ggml_type_name(layers.empty() ? GGML_TYPE_COUNT : layers[0].k->type));
        }
        n_cold += plan.cold.size();
    }
}

void llama_kv_hot::ensure(const llama_kv_cells_vec & cells, uint32_t strm, const std::vector<llama_seq_id> & seq_ids) {
    if (const auto * sc = llama_kv_hot_ubatch_scope::current()) {
        syncs[sc->owner] = sc->sync;
    }
    std::vector<int32_t> bring;
    std::vector<uint8_t> keep(size_t(n_blocks)*n_stream, 0);
    for (int32_t block = strm*n_blocks; block < (int32_t) ((strm + 1)*n_blocks); ++block) {
        if (is_hot[block] && alive(block) && in_block(cells, block, seq_ids)) {
            keep[block] = 1;
            if (held[block] < 0) {
                bring.push_back(block);
            }
        }
    }
    if (bring.empty()) {
        return;
    }
    tick++;
    for (const llama_seq_id q : seq_ids) {
        if ((size_t) q < seq_used.size()) {
            seq_used[q] = tick;
        }
    }
    const auto refs = window_refs(cells, {}, {});
    moves mv;
    for (const int32_t block : bring) {
        const int32_t slot = take_slot(cells, refs, keep, nullptr, true, mv);
        if (slot < 0) {
            LLAMA_LOG_WARN("%s: KV window: no room for the window of the sequences of a draft\n", __func__);
            break;
        }
        bind(block, slot);
        mv.in.push_back({ slot, ram[block] });
    }
    run(mv);
}

llama_pos llama_kv_hot::window_start(const llama_kv_cells & cells, uint32_t strm, llama_seq_id seq_id, llama_pos p_end) const {
    std::vector<uint8_t> missing(n_blocks, 0);
    bool any = false;
    for (uint32_t i = 0; i < kv_size; ++i) {
        if (cells.is_empty(i) || !cells.seq_has(i, seq_id)) {
            continue;
        }
        const llama_pos pos = cells.pos_get(i);
        if (pos < p_end && pos > p_end - (llama_pos) params.n_window && !alive(strm*n_blocks + i/GGML_FA_HOT_BLOCK)) {
            missing[i/GGML_FA_HOT_BLOCK] = 1;
            any = true;
        }
    }
    if (!any) {
        return p_end;
    }
    // whole blocks, as the older tokens of the block would be hot as well
    llama_pos res = p_end;
    for (uint32_t i = 0; i < kv_size; ++i) {
        if (missing[i/GGML_FA_HOT_BLOCK] && !cells.is_empty(i) && cells.seq_has(i, seq_id)) {
            res = std::min(res, cells.pos_get(i));
        }
    }
    return res;
}

uint32_t llama_kv_hot::n_demote_max() const {
    return std::min(n_slots, kv_hot_n_blocks(params.n_ubatch) + 1);
}

llama_kv_hot_plan llama_kv_hot::plan_max() const {
    llama_kv_hot_plan plan;
    plan.demote.assign(n_demote_max(), { 0, 0 });
    plan.n_kv = kv_size;
    plan.ns   = n_stream;
    return plan;
}

std::vector<int32_t> llama_kv_hot::undo(const llama_kv_hot_plan & plan) {
    std::vector<int32_t> lost;
    for (const auto & m : plan.promote) {
        if (held[m.block] == m.slot) {
            drop(m.block); // the cache still has the rows, the new tokens are removed by the caller
        }
    }
    for (const auto & m : plan.demote) {
        if (alive(m.block)) {
            is_hot[m.block]    = 1; // the better rows are still there
            converted[m.block] = 0;
            map[m.block]       = held[m.block];
        } else {
            lost.push_back(m.block);
        }
    }
    return lost;
}

void llama_kv_hot::fill_idxs(int64_t * data, const std::vector<llama_seq_id> & strm, const std::vector<std::vector<uint32_t>> & idxs,
        const llama_kv_hot_plan & plan) const {
    size_t i_hot  = 0;
    size_t i_cold = plan.n_tokens - plan.cold.size();
    for (size_t s = 0; s < idxs.size(); ++s) {
        for (const uint32_t idx : idxs[s]) {
            const int64_t row = pool_row(strm[s], idx);
            if (row >= 0) {
                data[i_hot++] = row;
            } else {
                data[i_cold++] = int64_t(strm[s])*kv_size + idx;
            }
        }
    }
    GGML_ASSERT(i_cold == plan.n_tokens);
}

void llama_kv_hot::convert(ggml_type src_type, const void * src, ggml_type dst_type, void * dst, int64_t n_rows, int64_t n_embd) {
    if (src_type == dst_type) {
        memcpy(dst, src, ggml_row_size(src_type, n_embd)*n_rows);
        return;
    }
    std::vector<float> f32(n_rows*n_embd);
    if (src_type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) src, f32.data(), f32.size());
    } else {
        ggml_get_type_traits(src_type)->to_float(src, f32.data(), f32.size());
    }
    ggml_quantize_chunk(dst_type, f32.data(), dst, 0, n_rows, n_embd, nullptr);
}

// one block of rows between the better rows and the cache
void llama_kv_hot::move_to_cache(int32_t block) {
    const uint32_t i0     = (block%n_blocks)*GGML_FA_HOT_BLOCK;
    const uint32_t n_rows = std::min<uint32_t>(GGML_FA_HOT_BLOCK, kv_size - i0);
    const size_t   row    = size_t(block/n_blocks)*kv_size + i0;
    std::vector<uint8_t> a;
    std::vector<uint8_t> b;
    for (size_t il = 0; il < layers.size(); ++il) {
        for (const bool is_v : { false, true }) {
            ggml_tensor * cache = is_v ? layers[il].v : layers[il].k;
            if (!cache) {
                continue;
            }
            a.resize(ggml_row_size(params.type, cache->ne[0])*n_rows);
            b.resize(cache->nb[1]*n_rows);
            rows_get(block, il, is_v, 0, n_rows, a.data());
            convert(params.type, a.data(), cache->type, b.data(), n_rows, cache->ne[0]);
            ggml_backend_tensor_set(cache, b.data(), row*cache->nb[1], b.size());
        }
    }
    converted[block] = 1;
}

void llama_kv_hot::rows_get(int32_t block, size_t il, bool is_v, uint32_t row, uint32_t n, void * data) const {
    const ggml_tensor * t  = is_v ? layers[il].v_rows : layers[il].k_rows;
    const size_t        nb = t->nb[1];
    if (held[block] >= 0) {
        ggml_backend_tensor_get(t, data, (size_t(held[block])*GGML_FA_HOT_BLOCK + row)*nb, n*nb);
    } else {
        memcpy(data, ram_ptr(ram[block], il, is_v) + row*nb, n*nb);
    }
}

void llama_kv_hot::rows_set(int32_t block, size_t il, bool is_v, uint32_t row, uint32_t n, const void * data) {
    ggml_tensor * t  = is_v ? layers[il].v_rows : layers[il].k_rows;
    const size_t  nb = t->nb[1];
    if (held[block] >= 0) {
        ram_free(block);
        ggml_backend_tensor_set(t, data, (size_t(held[block])*GGML_FA_HOT_BLOCK + row)*nb, n*nb);
    } else {
        memcpy(ram_ptr(ram[block], il, is_v) + row*nb, data, n*nb);
    }
}

void llama_kv_hot::ram_drop_copies() {
    for (size_t block = 0; block < held.size(); ++block) {
        if (held[block] >= 0) {
            ram_free(block);
        }
    }
}

std::vector<int32_t> llama_kv_hot::ram_only() const {
    std::vector<int32_t> res;
    for (size_t block = 0; block < held.size(); ++block) {
        if (held[block] < 0 && ram[block] >= 0) {
            res.push_back(block);
        }
    }
    return res;
}

size_t llama_kv_hot::bring(const std::vector<int32_t> & blocks, const std::function<bool(int32_t)> & may_leave) {
    moves  mv;
    size_t n = 0;
    uint32_t s = 0;
    for (; n < blocks.size(); ++n) {
        while (s < n_slots && owner[s] >= 0 && !may_leave(owner[s])) {
            s++;
        }
        if (s == n_slots) {
            break;
        }
        if (const int32_t block = owner[s]; block >= 0) {
            if (ram[block] < 0) {
                const int32_t r = ram_take();
                if (r < 0) {
                    break;
                }
                ram[block]   = r;
                ram_owner[r] = block;
                mv.out.push_back({ (int32_t) s, r });
            }
            unbind(block);
        }
        bind(blocks[n], s);
        mv.in.push_back({ (int32_t) s, ram[blocks[n]] });
        s++;
    }
    run(mv);
    return n;
}

bool llama_kv_hot::acquire_host(int32_t block, bool keep_rows) {
    if (alive(block)) {
        return true;
    }
    const uint64_t scope = scope_id();
    int32_t slot = -1;
    for (uint32_t s = 0; s < n_slots && slot < 0; ++s) {
        if (owner[s] < 0 && slot_scope[s] != scope) {
            slot = s;
        }
    }
    is_hot[block] = 1;
    if (slot >= 0) {
        bind(block, slot);
    } else {
        const int32_t r = ram_take();
        if (r < 0) {
            is_hot[block] = 0;
            return false;
        }
        ram[block]   = r;
        ram_owner[r] = block;
    }
    if (keep_rows) {
        const uint32_t i0     = (block%n_blocks)*GGML_FA_HOT_BLOCK;
        const uint32_t n_rows = std::min<uint32_t>(GGML_FA_HOT_BLOCK, kv_size - i0);
        const size_t   row    = size_t(block/n_blocks)*kv_size + i0;
        std::vector<uint8_t> a;
        std::vector<uint8_t> b;
        for (size_t il = 0; il < layers.size(); ++il) {
            for (const bool is_v : { false, true }) {
                const ggml_tensor * cache = is_v ? layers[il].v : layers[il].k;
                if (cache) {
                    a.resize(cache->nb[1]*n_rows);
                    b.resize(ggml_row_size(params.type, cache->ne[0])*n_rows);
                    ggml_backend_tensor_get(cache, a.data(), row*cache->nb[1], a.size());
                    convert(cache->type, a.data(), params.type, b.data(), n_rows, cache->ne[0]);
                    rows_set(block, il, is_v, 0, n_rows, b.data());
                }
            }
        }
        n_promoted++;
    }
    converted[block] = 0;
    return true;
}

void llama_kv_hot::copy_stream(uint32_t ssrc, uint32_t sdst) {
    // the rows of the cache itself are copied by the caller
    std::vector<uint8_t> buf;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const int32_t src = ssrc*n_blocks + b;
        const int32_t dst = sdst*n_blocks + b;
        drop(dst);
        if (!alive(src)) {
            continue;
        }
        if (!acquire_host(dst, false)) {
            GGML_ABORT("KV window: no memory for the copy of a sequence");
        }
        for (size_t il = 0; il < layers.size(); ++il) {
            for (const bool is_v : { false, true }) {
                if (const ggml_tensor * t = is_v ? layers[il].v_rows : layers[il].k_rows) {
                    buf.resize(t->nb[1]*GGML_FA_HOT_BLOCK);
                    rows_get(src, il, is_v, 0, GGML_FA_HOT_BLOCK, buf.data());
                    rows_set(dst, il, is_v, 0, GGML_FA_HOT_BLOCK, buf.data());
                }
            }
        }
        converted[dst] = converted[src];
        is_hot[dst]    = is_hot[src];
        map[dst]       = is_hot[dst] ? held[dst] : -1;
    }
}

//
// graph
//

class llm_graph_input_kv_hot : public llm_graph_input_i {
public:
    llm_graph_input_kv_hot(const llama_kv_hot & hot, const llama_kv_hot_plan & plan) :
        hot(hot), plan(plan), n_demote(plan.demote.size() + plan.pad.size()), n_promote(plan.promote.size()), n_cold(plan.cold.size()),
        n_kv(plan.n_kv), ns(plan.ns), s0(plan.s0), generation(hot.generation) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);

        if (map->buffer) {
            const int64_t nb = map->ne[0];
            data.resize(nb*ns);
            for (uint32_t s = 0; s < ns; ++s) {
                std::copy_n(hot.map.begin() + size_t(plan.s0 + s)*hot.n_blocks, nb, data.begin() + s*nb);
            }
            ggml_backend_tensor_set(map, data.data(), 0, data.size()*sizeof(int32_t));
        }
        std::vector<llama_kv_hot_plan::move> demote = plan.demote;
        demote.insert(demote.end(), plan.pad.begin(), plan.pad.end());
        set_moves(demote_pool,  demote,       true);
        set_moves(demote_cache, demote,       false);
        set_moves(promote_pool,  plan.promote, true);
        set_moves(promote_cache, plan.promote, false);
        if (sel_cold && sel_cold->buffer) {
            std::vector<int32_t> cold(plan.cold.begin(), plan.cold.end());
            ggml_backend_tensor_set(sel_cold, cold.data(), 0, ggml_nbytes(sel_cold));
        }
        if (sel_hot && sel_hot->buffer) {
            std::vector<int32_t> h;
            size_t ic = 0;
            for (uint32_t i = 0; i < plan.n_tokens; ++i) {
                if (ic < plan.cold.size() && plan.cold[ic] == i) {
                    ic++;
                } else {
                    h.push_back(i);
                }
            }
            ggml_backend_tensor_set(sel_hot, h.data(), 0, ggml_nbytes(sel_hot));
        }
    }

    // the plan belongs to the cache and was updated for the new ubatch before this check
    bool can_reuse(const llm_graph_params & params) override {
        GGML_UNUSED(params);
        return plan.demote.size() + plan.pad.size() == n_demote && plan.promote.size() == n_promote && plan.cold.size() == n_cold &&
            plan.n_kv == n_kv && plan.ns == ns && plan.s0 == s0 && hot.generation == generation;
    }

    const llama_kv_hot      & hot;
    const llama_kv_hot_plan & plan;
    const size_t   n_demote;
    const size_t   n_promote;
    const size_t   n_cold;
    const uint32_t n_kv;
    const uint32_t ns;
    const uint32_t s0;
    const uint32_t generation;

    ggml_tensor * map           = nullptr; // I32 [ceil(n_kv/GGML_FA_HOT_BLOCK), ns]
    ggml_tensor * demote_pool   = nullptr; // I32 pool rows
    ggml_tensor * demote_cache  = nullptr; // I64 cache rows
    ggml_tensor * promote_pool  = nullptr; // I64
    ggml_tensor * promote_cache = nullptr; // I32
    ggml_tensor * sel_hot       = nullptr; // I32 tokens written to the pool, only if some are not
    ggml_tensor * sel_cold      = nullptr; // I32

private:
    void set_moves(ggml_tensor * dst, const std::vector<llama_kv_hot_plan::move> & moves, bool pool) const {
        if (!dst || !dst->buffer) {
            return;
        }
        std::vector<int64_t> rows;
        rows.reserve(moves.size()*GGML_FA_HOT_BLOCK);
        for (const auto & m : moves) {
            const int64_t base = pool ? int64_t(m.slot)*GGML_FA_HOT_BLOCK :
                int64_t(m.block/hot.n_blocks)*hot.kv_size + int64_t(m.block%hot.n_blocks)*GGML_FA_HOT_BLOCK;
            for (int64_t i = 0; i < GGML_FA_HOT_BLOCK; ++i) {
                rows.push_back(base + i);
            }
        }
        GGML_ASSERT((int64_t) rows.size() == dst->ne[0]);
        if (dst->type == GGML_TYPE_I64) {
            ggml_backend_tensor_set(dst, rows.data(), 0, ggml_nbytes(dst));
        } else {
            std::vector<int32_t> rows32(rows.begin(), rows.end());
            ggml_backend_tensor_set(dst, rows32.data(), 0, ggml_nbytes(dst));
        }
    }

    std::vector<int32_t> data;
};

llama_kv_hot_graph::llama_kv_hot_graph(llm_graph_result * res) : res(res), prev(g_kv_hot_graph) { g_kv_hot_graph = this; }
llama_kv_hot_graph::~llama_kv_hot_graph() { g_kv_hot_graph = prev; }
llama_kv_hot_graph * llama_kv_hot_graph::current() { return g_kv_hot_graph; }

void llama_kv_hot_graph::note_idxs(const ggml_tensor * idxs, const llama_kv_hot * hot) {
    idxs_of.emplace_back(idxs, hot);
}

void llama_kv_hot_graph::note_rows(const ggml_tensor * rows, const llama_kv_hot * hot) {
    rows_of.emplace_back(rows, hot);
}

llama_kv_hot_graph::entry & llama_kv_hot_graph::get(const llama_kv_hot & hot, const llama_kv_hot_plan & plan) {
    for (auto & e : entries) {
        if (e.hot == &hot && e.plan == &plan) {
            return e;
        }
    }

    ggml_context * ctx = res->get_ctx();
    auto inp = std::make_unique<llm_graph_input_kv_hot>(hot, plan);

    const auto new_input = [&](ggml_type type, int64_t ne0, int64_t ne1, const char * name) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, type, ne0, ne1);
        ggml_set_input(t);
        ggml_set_name(t, name);
        return t;
    };
    inp->map = new_input(GGML_TYPE_I32, kv_hot_n_blocks(plan.n_kv), plan.ns, "kv_window_map");
    // the attention gets it after the graph is built, the allocator has to know it now
    ggml_build_forward_expand(res->get_gf(), inp->map);
    if (const int64_t n = (plan.demote.size() + plan.pad.size())*GGML_FA_HOT_BLOCK; n > 0) {
        inp->demote_pool  = new_input(GGML_TYPE_I32, n, 1, "kv_window_demote_src");
        inp->demote_cache = new_input(GGML_TYPE_I64, n, 1, "kv_window_demote_dst");
    }
    if (!plan.promote.empty()) {
        const int64_t n = plan.promote.size()*GGML_FA_HOT_BLOCK;
        inp->promote_cache = new_input(GGML_TYPE_I32, n, 1, "kv_window_promote_src");
        inp->promote_pool  = new_input(GGML_TYPE_I64, n, 1, "kv_window_promote_dst");
    }
    if (!plan.cold.empty()) {
        inp->sel_cold = new_input(GGML_TYPE_I32, plan.cold.size(), 1, "kv_window_sel_cold");
        if (plan.cold.size() < plan.n_tokens) {
            inp->sel_hot = new_input(GGML_TYPE_I32, plan.n_tokens - plan.cold.size(), 1, "kv_window_sel_hot");
        }
    }

    entries.push_back({ &hot, &plan, inp.get(), std::vector<uint8_t>(hot.layers.size(), 0) });
    res->add_input(std::move(inp));
    return entries.back();
}

void llama_kv_hot_graph::read(const llama_kv_hot & hot, const llama_kv_hot_plan & plan) {
    get(hot, plan);
}

void llama_kv_hot_graph::move_layer(entry & e, size_t i) {
    if (e.moved[i]) {
        return;
    }
    e.moved[i] = 1;

    ggml_context * ctx = res->get_ctx();
    ggml_cgraph  * gf  = res->get_gf();
    const auto &   l   = e.hot->layers[i];
    for (const auto & [cache, pool] : { std::make_pair(l.k, l.k_rows), std::make_pair(l.v, l.v_rows) }) {
        if (!cache) {
            continue;
        }
        ggml_tensor * rows = ggml_reshape_2d(ctx, cache, cache->ne[0], cache->ne[1]*cache->ne[2]);
        if (e.inp->demote_pool) {
            ggml_tensor * src = ggml_get_rows(ctx, pool, e.inp->demote_pool);
            ggml_tensor * dst = ggml_set_rows(ctx, rows, src, e.inp->demote_cache);
            own.push_back(src);
            own.push_back(dst);
            ggml_build_forward_expand(gf, dst);
        }
        if (e.inp->promote_pool) {
            ggml_tensor * src = ggml_get_rows(ctx, rows, e.inp->promote_cache);
            ggml_tensor * dst = ggml_set_rows(ctx, pool, src, e.inp->promote_pool);
            own.push_back(src);
            own.push_back(dst);
            ggml_build_forward_expand(gf, dst);
        }
    }
}

ggml_tensor * llama_kv_hot_graph::write(const llama_kv_hot & hot, const llama_kv_hot_plan & plan, ggml_tensor * cur, ggml_tensor * idxs,
        int32_t il, bool is_v) {
    const bool known = std::any_of(idxs_of.begin(), idxs_of.end(), [&](const auto & p) { return p.first == idxs && p.second == &hot; });
    if (!known) {
        throw llama_kv_hot_unsupported(hot.id, format("layer %d writes the cache with its own row ids", il));
    }
    size_t i = 0;
    while (i < hot.layers.size() && hot.layers[i].il != il) {
        ++i;
    }
    GGML_ASSERT(i < hot.layers.size());

    entry & e = get(hot, plan);
    move_layer(e, i);

    ggml_context * ctx  = res->get_ctx();
    const auto   & l    = hot.layers[i];
    ggml_tensor  * pool = is_v ? l.v_rows : l.k_rows;
    if (!e.inp->sel_cold) {
        ggml_tensor * dst = ggml_set_rows(ctx, pool, cur, idxs);
        own.push_back(dst);
        return dst;
    }

    // some tokens go to the cache itself
    ggml_tensor * cache = is_v ? l.v : l.k;
    cache = ggml_reshape_2d(ctx, cache, cache->ne[0], cache->ne[1]*cache->ne[2]);
    const int64_t n_cold = e.inp->sel_cold->ne[0];
    const int64_t n_hot  = idxs->ne[0] - n_cold;
    ggml_tensor * dst = ggml_set_rows(ctx, cache, ggml_get_rows(ctx, cur, e.inp->sel_cold),
            ggml_view_1d(ctx, idxs, n_cold, n_hot*idxs->nb[0]));
    own.push_back(dst);
    if (n_hot > 0) {
        ggml_build_forward_expand(res->get_gf(), dst);
        dst = ggml_set_rows(ctx, pool, ggml_get_rows(ctx, cur, e.inp->sel_hot), ggml_view_1d(ctx, idxs, n_hot, 0));
        own.push_back(dst);
    }
    return dst;
}

void llama_kv_hot_graph::finish() {
    if (entries.empty()) {
        return;
    }
    ggml_cgraph * gf = res->get_gf();

    // a layer this graph does not write still has to give up the blocks that leave the window
    for (auto & e : entries) {
        for (size_t i = 0; i < e.hot->layers.size(); ++i) {
            if (e.inp->demote_pool || e.inp->promote_pool) {
                move_layer(e, i);
            }
        }
    }

    const auto root = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
    const auto find = [&](const ggml_tensor * t, bool & is_pool) -> std::pair<entry *, const llama_kv_hot::layer *> {
        const ggml_tensor * r = root(t);
        for (auto & e : entries) {
            for (const auto & l : e.hot->layers) {
                if (r == l.k || r == l.v || r == l.pool) {
                    is_pool = r == l.pool;
                    return { &e, &l };
                }
            }
        }
        return { nullptr, nullptr };
    };

    for (int n = 0; n < ggml_graph_n_nodes(gf); ++n) {
        ggml_tensor * node = ggml_graph_node(gf, n);
        switch (node->op) {
            case GGML_OP_NONE:
            case GGML_OP_VIEW:
            case GGML_OP_RESHAPE:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                continue; // checked where they are read
            default:
                break;
        }
        if (std::find(own.begin(), own.end(), node) != own.end()) {
            continue;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = node->src[j];
            if (!src) {
                continue;
            }
            bool is_pool = false;
            const auto [e, l] = find(src, is_pool);
            if (!e) {
                continue;
            }
            if (node->op == GGML_OP_GET_ROWS && j == 0 && !is_pool && node->type == GGML_TYPE_F32 && !node->src[2]) {
                // rows of single heads, with row ids that are computed in the graph
                const ggml_tensor * full  = root(src) == l->k ? l->k : l->v;
                const int64_t       n_row = full->ne[0]/src->ne[0]; // per cell
                if (src->ne[0]*n_row == full->ne[0] && src->nb[1]*n_row == full->nb[1] && src->ne[1] == n_row*e->plan->n_kv &&
                        src->ne[2] == e->plan->ns && src->ne[3] == 1 && (src->ne[2] == 1 || src->nb[2] == full->nb[2]) && src->view_offs == e->plan->s0*full->nb[2]) {
                    const int64_t n_pool = int64_t(e->hot->n_slots)*GGML_FA_HOT_BLOCK;
                    ggml_get_rows_set_hot(node, root(src) == l->k ? l->k_rows : l->v_rows, e->inp->map, n_row);
                    GGML_ASSERT(node->src[2]->ne[1] == n_pool);
                    break;
                }
            }
            if (node->op != GGML_OP_FLASH_ATTN_EXT || is_pool || j > 2 || j < 1) {
                throw llama_kv_hot_unsupported(e->hot->id, format("%s (%s) reads the cache of layer %d directly", ggml_op_name(node->op), node->name, l->il));
            }
            if (j == 2) { // with K from the cache too the loop ended at K
                throw llama_kv_hot_unsupported(e->hot->id, format("the attention of layer %d takes only V from the cache", l->il));
            }
            const ggml_tensor * k = node->src[1];
            const ggml_tensor * v = node->src[2];
            const bool same_v = l->v ? root(v) == l->v : root(v) == l->k;
            const ggml_tensor * rows = node->src[5];
            // lists of whole blocks come from the cache, others from the graph (selected cells of a sparse attention)
            const bool block_rows = rows && std::any_of(rows_of.begin(), rows_of.end(), [&, &e = e](const auto & p) { return p.first == rows && p.second == e->hot; });
            if (node->src[8] || !same_v || k->ne[1] != e->plan->n_kv || k->ne[3] != e->plan->ns ||
                    k->ne[0]*k->ne[2] != l->k->ne[0] || (l->v && v->ne[0]*v->ne[2] != l->v->ne[0]) ||
                    k->view_offs != e->plan->s0*l->k->nb[2] || (l->v && v->view_offs != e->plan->s0*l->v->nb[2])) {
                throw llama_kv_hot_unsupported(e->hot->id, format("the attention of layer %d reads a part of the cache or a list of its rows", l->il));
            }
            ggml_flash_attn_ext_set_hot(node, l->pool, e->inp->map, int64_t(e->hot->n_slots)*GGML_FA_HOT_BLOCK);
            if (block_rows) {
                ggml_flash_attn_ext_set_hot_block_rows(node);
            }
            break; // K and V are both checked, src[8] is the pool now
        }
    }
}
