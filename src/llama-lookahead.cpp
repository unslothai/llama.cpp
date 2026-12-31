// SPDX-License-Identifier: AGPL-3.0-only
#include "llama-lookahead.h"

#include "llama-batch.h"
#include "llama-ext.h"
#include "llama-graph.h"
#include "llama-helper-threads.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>

#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

size_t llama_row_lookahead::n_max() {
    static const size_t n = []() -> size_t {
        const char * e = getenv("LLAMA_LAZY_LOOKAHEAD");
        const long   v = e ? atol(e) : 0;
        return v <= 0 ? 0 : v == 1 ? 8192 : (size_t) v; // 8192 tokens of Qwen4 are about 380 MB of pages
    }();
    return n;
}

size_t llama_row_lookahead::read_once_reserve() {
    static const size_t n = []() -> size_t {
        const char * e = getenv("LLAMA_LAZY_READ_ONCE");
        const long   v = e ? atol(e) : 0;
        return v <= 0 ? 0 : (v == 1 ? 4096 : (size_t) v)*1024*1024; // 1 or a number of MiB
    }();
    return n;
}

void llama_row_lookahead::read_once(size_t n_mapped) {
    if (read_once_reserve() == 0) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (once) {
            return;
        }
        once     = true;
        once_pos = once_check = 0;
        once_need = ggml_nbytes(tensor) + n_mapped + read_once_reserve();
        t_once   = ggml_time_us();
        if (!thread.joinable() && !llama_thread_start(thread, [this] { run(); })) {
            LLAMA_LOG_WARN("%s: no thread to read '%s' ahead, its pages are read as they are used\n", __func__, tensor->name);
            return;
        }
    }
    cv.notify_one();
}

// bytes of [addr, addr + size) that are in the page cache, size if the system cannot tell
// (Linux reports all pages of a file that the user neither owns nor may write)
static size_t llama_n_bytes_cached(const char * addr, size_t size) {
#ifdef __linux__
    const size_t page  = sysconf(_SC_PAGESIZE);
    const size_t block = 65536*page;
    const char * end   = addr + size;
    const char * beg   = (const char *) ((uintptr_t) addr/page*page);
    std::vector<unsigned char> vec(65536);
    size_t n_missing = 0;
    for (const char * p = beg; p < end; p += block) {
        const size_t n = std::min<size_t>(block, end - p);
        if (mincore(const_cast<char *>(p), n, vec.data()) != 0) {
            return size;
        }
        n_missing += (n + page - 1)/page - std::count_if(vec.begin(), vec.begin() + (n + page - 1)/page, [](unsigned char v) { return v & 1; });
    }
    return size - std::min(size, n_missing*page);
#else
    GGML_UNUSED(addr);
    return size;
#endif
}

bool llama_row_lookahead::read_next() {
    const size_t size = ggml_nbytes(tensor);
    const char * base = (const char *) tensor->data;
    if (once_pos >= once_check) {
        // the page cache counts as available: also the pages of the table that were read, and those of the other mapped weights
        const size_t avail = llama_get_memory_available();
        if (avail < once_need) {
            LLAMA_LOG_INFO("%s: '%s' stays on disk after %zu MiB: %zu MiB of RAM are available, reading all of it needs %zu MiB\n", __func__,
                    tensor->name, once_pos >> 20, avail >> 20, once_need >> 20);
            return false;
        }
        once_check = once_pos + (256u << 20);
    }
    const size_t  n  = std::min(once_chunk, size - once_pos);
    const int64_t t0 = ggml_time_us();
#ifdef _WIN32
    const size_t step = n;
#else
    const size_t step = 128u << 10; // Linux cuts a longer MADV_WILLNEED off at the readahead size of the disk
#endif
    for (size_t i = 0; i < n; i += step) {
        llama_prefetch({ { base + once_pos + i, std::min(step, n - i) } });
    }
    // the call may only start the reads: wait for their end, so that never more than one chunk is in the way of another read
    for (size_t i = 0; i < n; i += step) {
        (void) *(const volatile char *) (base + once_pos + std::min(i + step, n) - 1);
    }
    const int64_t t = ggml_time_us() - t0;
    // about 5 ms per chunk
    if (t > 8000 && once_chunk > (512u << 10)) {
        once_chunk /= 2;
    } else if (t < 3000 && once_chunk < (32u << 20)) {
        once_chunk *= 2;
    }
    once_pos += n;
    if (once_pos < size) {
        return true;
    }
    const size_t n_cached = llama_n_bytes_cached(base, size);
    if (n_cached < size - size/100) {
        LLAMA_LOG_WARN("%s: '%s' was read, but only %zu of %zu MiB are in the RAM\n", __func__, tensor->name, n_cached >> 20, size >> 20);
        return false;
    }
    LLAMA_LOG_INFO("%s: '%s' was read into the RAM, %zu of %zu MiB in %.1f s\n", __func__, tensor->name, n_cached >> 20, size >> 20, (ggml_time_us() - t_once)/1e6);
    return false;
}

void llama_row_lookahead::read_rows(const std::vector<int32_t> & rows) {
    for (size_t i = 0; i < rows.size() && !stop && owner_cur >= 0;) {
        const size_t  n  = std::min(n_rows_call, rows.size() - i);
        const int64_t t0 = ggml_time_us();
        llama_prefetch_rows(tensor, rows.data() + i, n);
        const int64_t t = ggml_time_us() - t0;
        if (t > 100000 && n_rows_call > 16) {
            n_rows_call /= 2;
        } else if (t < 30000 && n_rows_call < 8192) {
            n_rows_call *= 2;
        }
        i += n;
    }
}

void llama_row_lookahead::push(llama_seq_id owner, llama_pos pos, size_t n_tokens, std::vector<int32_t> rows) {
    if (rows.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        n_pushed += rows.size();
        queue.push_back({ owner, pos, pos + (llama_pos) n_tokens, std::move(rows) });
        if (!thread.joinable()) {
            LLAMA_LOG_INFO("%s: reading the rows of '%s' up to %zu prompt tokens ahead (LLAMA_LAZY_LOOKAHEAD)\n", __func__, tensor->name, n_max());
            if (!llama_thread_start(thread, [this] { run(); })) {
                LLAMA_LOG_WARN("%s: no thread to read rows ahead, they are read as they are used\n", __func__);
                n_dropped += queue.back().rows.size();
                queue.clear();
                return;
            }
        }
    }
    cv.notify_one();
}

void llama_row_lookahead::clear(llama_seq_id owner) {
    std::lock_guard<std::mutex> lock(mutex);
    for (auto it = queue.begin(); it != queue.end();) {
        if (it->owner != owner) {
            ++it;
            continue;
        }
        n_dropped += it->rows.size();
        it = queue.erase(it);
    }
    if (owner_cur == owner) {
        owner_cur = -1;
    }
    done.erase(owner);
}

bool llama_row_lookahead::covers(llama_seq_id owner, llama_pos pos) {
    std::lock_guard<std::mutex> lock(mutex);
    bool res = false;
    const auto it = done.find(owner);
    if (it != done.end()) {
        for (const auto & range : it->second) {
            res = res || (pos >= range.first && pos < range.second);
        }
    }
    (res ? n_covered : n_missed)++;
    return res;
}

void llama_row_lookahead::run() {
    std::unique_lock<std::mutex> lock(mutex);
    while (true) {
        cv.wait(lock, [this] { return stop || once || !queue.empty(); });
        if (stop) {
            return;
        }
        if (queue.empty()) {
            if (n_use > 0 || ggml_time_us() - t_use < 200000) {
                cv.wait_for(lock, std::chrono::milliseconds(20));
                continue;
            }
            lock.unlock();
            const bool more = read_next();
            lock.lock();
            once = more;
            continue;
        }
        const part cur = std::move(queue.front());
        queue.pop_front();
        owner_cur = cur.owner;
        lock.unlock();
        read_rows(cur.rows);
        lock.lock();
        if (owner_cur >= 0) {
            auto & ranges = done[cur.owner];
            if (!ranges.empty() && cur.pos >= ranges.back().first && cur.pos <= ranges.back().second) {
                ranges.back().second = std::max(ranges.back().second, cur.pos_end);
            } else {
                ranges.emplace_back(cur.pos, cur.pos_end);
            }
            owner_cur = -1;
        }
    }
}

llama_row_lookahead::~llama_row_lookahead() {
    {
        std::lock_guard<std::mutex> lock(mutex);
        stop = true;
    }
    cv.notify_one();
    if (thread.joinable()) {
        thread.join();
        LLAMA_LOG_INFO("%s: %zu rows of '%s' read ahead (%zu dropped), %zu prompt tokens found theirs in memory, %zu did not\n", __func__,
                n_pushed, tensor->name, n_dropped, n_covered, n_missed);
    }
}

//
// llama_rows_ahead
//

bool llama_rows_ahead::enabled() {
    static const bool on = []() {
        const char * e = getenv("LLAMA_ROWS_AHEAD");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

std::unique_ptr<llama_rows_ahead> llama_rows_ahead::create(const llama_model & model, ggml_backend_t backend, uint32_t n_ubatch) {
    const llama_token token = 0;
    const int64_t n_width = model.rows_ahead_width();
    ggml_backend_dev_t dev = backend ? ggml_backend_get_device(backend) : nullptr;
    auto * buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
    if (n_width == 0 || buft == nullptr || n_ubatch < n_min || !llm_graph_host_rows_supported(model.per_layer_tok_embd)) {
        return nullptr;
    }
    std::unique_ptr<llama_rows_ahead> res(new llama_rows_ahead(model, backend));
    res->n_ubatch  = n_ubatch;
    size_t size = 0;
    if (llm_graph_host_rows_supported(model.tok_embd)) {
        res->tabs[TOK] = { model.tok_embd, model.tok_embd->ne[0], 0 };
        size = GGML_PAD(n_ubatch*model.tok_embd->ne[0]*sizeof(float), 4096);
    }
    res->tabs[PLE] = { model.per_layer_tok_embd, n_width, size };
    size += n_ubatch*model.rows_ahead_ids(&token, 1, 0).size()*n_width*sizeof(float);
    res->slot_size = size;
    if (res->slot_free(1) == nullptr) {
        LLAMA_LOG_WARN("%s: no pinned memory or no events for the rows of '%s'\n", __func__, model.per_layer_tok_embd->name);
        return nullptr;
    }
    LLAMA_LOG_INFO("%s: the rows of %s'%s' are gathered ahead of the ubatches, %.2f MiB of pinned memory for each, never shared by two chats (LLAMA_ROWS_AHEAD)\n", __func__,
            res->tabs[TOK].t ? "the token embeddings and of " : "", model.per_layer_tok_embd->name, size/1048576.0);
    return res;
}

llama_rows_ahead::slot * llama_rows_ahead::slot_free(size_t n_max) {
    slot * res = nullptr;
    for (auto & s : slots) {
        // rows that were gathered for a later ubatch stay unless nothing else is left; one whose copy is done first
        if (std::find(used.begin(), used.end(), s.get()) != used.end()) {
            continue;
        }
        auto rank = [](const slot & x) { return x.pos >= 0 ? 2 : (int) x.ev_on; };
        if (res == nullptr || rank(*s) < rank(*res)) {
            res = s.get();
        }
    }
    if ((res == nullptr || res->pos >= 0) && slots.size() < n_max) {
        auto * dev = ggml_backend_get_device(backend);
        auto s = std::make_unique<slot>();
        s->buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev), slot_size));
        s->ev.reset(ggml_backend_event_new(dev));
        if (s->buf && s->ev) {
            slots.push_back(std::move(s));
            return slots.back().get();
        }
    }
    if (res != nullptr) {
        wait(*res);
    }
    return res;
}

llama_rows_ahead::~llama_rows_ahead() {
    {
        std::lock_guard<std::mutex> lock(mutex);
        stop = true;
    }
    cv.notify_all();
    if (thread.joinable()) {
        thread.join();
        LLAMA_LOG_INFO("%s: %zu ubatches found their rows, %zu gathered them late, %zu x %.2f MiB of pinned memory\n", __func__,
                n_hit, n_miss, slots.size(), slot_size/1048576.0);
    }
}

void llama_rows_ahead::batch(const llama_token * tokens, const llama_pos * pos, size_t n) {
    b_tokens.assign(tokens, tokens + n);
    b_pos.assign(pos, pos + n);
}

void llama_rows_ahead::batch_add(const llama_token * tokens, llama_pos pos, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        b_tokens.push_back(tokens[i]);
        b_pos.push_back(pos + (llama_pos) i);
    }
}

void llama_rows_ahead::wait(slot & s) {
    std::unique_lock<std::mutex> lock(mutex);
    cv.wait(lock, [&] { return !s.busy; });
}

llama_rows_ahead::slot * llama_rows_ahead::acquire(const llama_ubatch & ubatch) {
    if (ubatch.n_tokens < n_min || ubatch.n_tokens > n_ubatch || ubatch.n_seqs_unq != 1 || !ubatch.token || ubatch.is_mixed()) {
        return nullptr;
    }
    const llama_seq_id seq = ubatch.seq_id[0][0];
    for (auto * s : used) {
        if (s->pos_used == ubatch.pos[0] && s->seq_used == seq) {
            return s; // another part of the same ubatch
        }
    }
    slot * res = nullptr;
    for (auto & s : slots) {
        if (s->pos == ubatch.pos[0] && s->n >= ubatch.n_tokens && std::find(used.begin(), used.end(), s.get()) == used.end()) {
            res = s.get();
        }
    }
    if (res == nullptr) {
        // not foreseen, the rows are gathered in finish
        res = slot_free(slots.size() + 1);
        if (res == nullptr) {
            return nullptr;
        }
        for (auto & ids : res->ids) {
            ids.clear();
        }
    }
    res->pos      = -1; // the rows are used once
    res->pos_used = ubatch.pos[0];
    res->seq_used = seq;
    used.push_back(res);
    return res;
}

ggml_tensor * llama_rows_ahead::input(ggml_context * ctx, const slot * s, part p, const ggml_tensor * tab, int64_t n_embd, int64_t n_tokens) const {
    const table & tb = tabs[p];
    if (s == nullptr || tb.t == nullptr || tb.t != tab || n_embd % tb.n_width != 0) {
        return nullptr;
    }
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(t);
    auto * buf = s->buf.get();
    GGML_ASSERT(ggml_backend_tensor_alloc(buf, t, (char *) ggml_backend_buffer_get_base(buf) + tb.offs) == GGML_STATUS_SUCCESS);
    return t;
}

void llama_rows_ahead::gather(slot & s, part p, int n_threads) {
    const ggml_tensor * tab     = tabs[p].t;
    const int64_t       n_width = tabs[p].n_width;
    if (tab == nullptr) {
        return;
    }
    if (s.ev_on) {
        ggml_backend_event_synchronize(s.ev.get()); // an earlier graph may still copy the old rows
        s.ev_on = false;
    }
    const bool    paired = tab->ne[0] == 2*n_width; // two rows of n_width in each stored row
    const auto &  ids    = s.ids[p];
    float *       dst    = (float *) ((char *) ggml_backend_buffer_get_base(s.buf.get()) + tabs[p].offs);
    if (model.can_prefetch.count(tab)) {
        std::vector<int32_t> stored(ids);
        if (paired) {
            for (auto & id : stored) {
                id >>= 1;
            }
        }
        llama_prefetch_rows(tab, stored.data(), stored.size());
    }
    const ggml_to_float_t to_float = tab->type == GGML_TYPE_F32 ? nullptr : ggml_get_type_traits(tab->type)->to_float;
    auto part = [&](size_t i0, size_t i1) {
        std::vector<float> row(tab->ne[0]);
        for (size_t i = i0; i < i1; ++i) {
            const int64_t r = paired ? ids[i] >> 1 : ids[i];
            GGML_ASSERT(r >= 0 && r < tab->ne[1]);
            const char * src = (const char *) tab->data + r*tab->nb[1];
            if (to_float && !paired) {
                to_float(src, dst + i*n_width, n_width);
                continue;
            }
            const float * f = (const float *) src;
            if (to_float) {
                to_float(src, row.data(), tab->ne[0]);
                f = row.data();
            }
            memcpy(dst + i*n_width, f + (paired ? (ids[i] & 1)*n_width : 0), n_width*sizeof(float));
        }
    };
    llama_parallel_parts((int64_t) ids.size(), n_threads, part);
}

void llama_rows_ahead::finish(slot * s, part p, const std::vector<int32_t> & ids) {
    wait(*s);
    auto & have = s->ids[p];
    if (have.size() >= ids.size() && std::equal(ids.begin(), ids.end(), have.begin())) {
        n_hit += p == PLE;
    } else {
        n_miss += p == PLE;
        have = ids;
        gather(*s, p, (int) std::min<size_t>(8, 1 + ids.size()*tabs[p].n_width/(1u << 18)));
    }
    check(*s, p, ids.size());
}

// LLAMA_ROWS_AHEAD=2, a test: the slot against the rows as GET_ROWS makes them
void llama_rows_ahead::check(const slot & s, part p, size_t n) {
    static const bool on = atoi(getenv("LLAMA_ROWS_AHEAD")) == 2;
    if (!on) {
        return;
    }
    const ggml_tensor * tab     = tabs[p].t;
    const int64_t       n_width = tabs[p].n_width;
    const auto &        ids     = s.ids[p];
    const bool paired = tab->ne[0] == 2*n_width;
    std::vector<int32_t> stored(ids.begin(), ids.begin() + n);
    for (auto & id : stored) {
        id >>= paired;
    }
    std::vector<float> rows(n*tab->ne[0]);
    llm_graph_host_get_rows(tab, stored.data(), n, rows.data());
    const float * have = (const float *) ((const char *) ggml_backend_buffer_get_base(s.buf.get()) + tabs[p].offs);
    size_t n_zero = 0;
    for (size_t i = 0; i < n; ++i) {
        const float * r = rows.data() + i*tab->ne[0] + (paired ? (ids[i] & 1)*n_width : 0);
        GGML_ASSERT(memcmp(have + i*n_width, r, n_width*sizeof(float)) == 0);
        n_zero += std::all_of(r, r + n_width, [](float v) { return v == 0.0f; });
    }
    LLAMA_LOG_INFO("%s: %zu rows of '%s' are right, %zu of them zero\n", __func__, n, tab->name, n_zero);
}

void llama_rows_ahead::next(const llama_ubatch & ubatch, size_t n_ahead) {
    if (used.empty() || b_tokens.empty()) {
        return;
    }
    size_t beg = std::upper_bound(b_pos.begin(), b_pos.end(), ubatch.pos[ubatch.n_tokens - 1]) - b_pos.begin();
    // what was gathered and not used was for another prompt
    for (auto & s : slots) {
        if (std::find(used.begin(), used.end(), s.get()) == used.end()) {
            wait(*s);
            s->pos = -1;
        }
    }
    const size_t n_slots = used.size() + n_ahead;
    for (size_t k = 0; k < n_ahead; ++k) {
        const size_t n = std::min<size_t>(n_ubatch, b_pos.size() - beg);
        slot * s = n < n_min || beg < n_prev ? nullptr : slot_free(n_slots);
        if (s == nullptr || s->pos >= 0) {
            return;
        }
        s->pos = b_pos[beg];
        s->n   = n;
        s->tokens.assign(b_tokens.begin() + beg - n_prev, b_tokens.begin() + beg + n);
        beg += n;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!thread.joinable() && !llama_thread_start(thread, [this] { run(); })) {
                s->pos = -1; // nobody gathers them ahead, finish() does
                return;
            }
            s->busy = true;
            work.push_back(s);
        }
        cv.notify_all();
    }
}

void llama_rows_ahead::queued() {
    for (auto * s : used) {
        ggml_backend_event_record(s->ev.get(), backend);
        s->ev_on = true;
    }
}

void llama_rows_ahead::run() {
    std::unique_lock<std::mutex> lock(mutex);
    while (true) {
        cv.wait(lock, [this] { return stop || !work.empty(); });
        if (stop) {
            return;
        }
        slot * s = work.front();
        work.pop_front();
        lock.unlock();
        s->ids[TOK].assign(s->tokens.begin() + n_prev, s->tokens.end());
        s->ids[PLE] = model.rows_ahead_ids(s->tokens.data(), s->tokens.size(), n_prev);
        gather(*s, PLE, 1);
        gather(*s, TOK, 1);
        lock.lock();
        s->busy = false;
        cv.notify_all();
    }
}
