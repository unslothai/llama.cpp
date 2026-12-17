// SPDX-License-Identifier: AGPL-3.0-only
// included once by llama-context.cpp: the definition of llama_context::prompt_ring (LLAMA_MOE_PROMPT_RING, see llama-moe-ring.h)
//
// A ring of device memory, allocated from a prompt loan of MoE cache slots, that a layer-major group in sync mode fills one layer
// ahead with the experts the cache does not hold, on its own stream. When the split of an expert tensor starts, the copy plan
// (sched_copy_experts_impl) takes its routed uncached experts from the ring instead of uploading them; the cached ones still come
// from the cache. The ring is freed before the loan goes back (before any small ubatch), so decode sees the whole cache.
//
// Ordering: an entry's uploads are followed by a `ready` event on the ring stream that the consumer waits for before its device
// copies; the consumer records `done` after them, and the ring stream waits for `done` before it writes over the entry's bytes.

#include "llama-moe-ring.h"

struct llama_context::prompt_ring {
    ggml_backend_t          main = nullptr; // the device's compute backend
    ggml_backend_ptr        queue;          // the ring's stream
    ggml_context_ptr        meta;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor *           ring = nullptr;
    llama_moe_ring_fifo     fifo;
    int                     ahead = 6;      // tensors issued at most ahead of the consumer
    bool                    predict = false; // upload ahead only the uncached experts the tensor's last copy routed (LLAMA_MOE_PROMPT_RING_PREDICT)
    // per expert tensor: the experts its last routed copy used (kept across prompts)
    std::unordered_map<const ggml_tensor *, std::vector<uint8_t>> hist;
    std::vector<bool> skip;

    struct entry {
        const ggml_tensor * w = nullptr;
        std::vector<llama_moe_ring_run> runs;
        size_t start    = 0;
        int    state    = 0;     // 0 not issued, 1 issued, 2 not in the ring (all cached, larger than the ring, or the upload failed)
        bool   consumed = false;
        ggml_backend_event_t ready = nullptr;
        ggml_backend_event_t done  = nullptr;
    };
    std::vector<entry> seq; // the expert tensors of the current graph in the order their splits start
    std::unordered_map<const ggml_tensor *, int> index;
    int next     = 0;       // next entry to issue
    int consumer = 0;       // entries before it were consumed or passed

    std::vector<ggml_backend_event_ptr> ev_all;
    std::vector<ggml_backend_event_t>   ev_free;

    std::vector<bool> cached;
    std::vector<ggml_backend_copy_region> regions;

    // per prompt (since the ring was allocated)
    size_t  b_ahead = 0, b_used = 0, b_host = 0;
    int64_t n_issued = 0, n_skipped = 0, n_used = 0, n_graphs = 0;
    // totals
    size_t  t_ahead = 0, t_used = 0, t_host = 0;
    int64_t t_prompts = 0, t_used_n = 0;

    ~prompt_ring() {
        free();
        if (t_prompts > 0) {
            LLAMA_LOG_INFO("prompt ring: %" PRId64 " prompts, %.2f MiB uploaded ahead, %.2f MiB of it copied for %" PRId64 " expert tensors, %.2f MiB uploaded when a split started (LLAMA_MOE_PROMPT_RING)\n",
                t_prompts, t_ahead/1048576.0, t_used/1048576.0, t_used_n, t_host/1048576.0);
        }
        if (queue) {
            ggml_backend_synchronize(queue.get());
        }
    }

    bool allocated() const {
        return buffer != nullptr;
    }

    size_t capacity() const {
        return ring ? ggml_nbytes(ring) : 0;
    }

    bool alloc(ggml_backend_t b, size_t cap) {
        free();
        const auto dev = ggml_backend_get_device(b);
        if (!queue) {
            queue.reset(ggml_backend_dev_init(dev, nullptr));
            if (!queue) {
                return false;
            }
        }
        meta.reset(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
        if (!meta) {
            return false;
        }
        ring = ggml_new_tensor_1d(meta.get(), GGML_TYPE_I8, (int64_t) cap);
        ggml_set_name(ring, "prompt_ring");
        buffer.reset(ggml_backend_alloc_ctx_tensors(meta.get(), b));
        if (!buffer) {
            ring = nullptr;
            meta.reset();
            return false;
        }
        main = b;
        fifo.reset(cap);
        b_ahead = b_used = b_host = 0;
        n_issued = n_skipped = n_used = n_graphs = 0;
        return true;
    }

    ggml_backend_event_t get_event() {
        if (!ev_free.empty()) {
            auto e = ev_free.back();
            ev_free.pop_back();
            return e;
        }
        ggml_backend_event_t e = ggml_backend_event_new(ggml_backend_get_device(main));
        if (e != nullptr) {
            ev_all.emplace_back(e);
        }
        return e;
    }

    // the ring stream writes over an entry's bytes only after its reads
    void retire(entry & en) {
        if (en.done != nullptr) {
            ggml_backend_event_wait(queue.get(), en.done);
            ev_free.push_back(en.done);
            en.done = nullptr;
        }
        if (en.ready != nullptr) {
            ev_free.push_back(en.ready);
            en.ready = nullptr;
        }
    }

    // a new graph: its expert tensors in order
    void begin(const std::vector<const ggml_tensor *> & ws) {
        for (auto & en : seq) {
            retire(en);
        }
        seq.clear();
        index.clear();
        for (const ggml_tensor * w : ws) {
            index.emplace(w, (int) seq.size());
            seq.push_back({});
            seq.back().w = w;
        }
        fifo.reset(capacity());
        next     = 0;
        consumer = 0;
        n_graphs++;
    }

    // the uncached experts of w now, as runs
    static size_t runs_of(llama_moe_cache * mc, ggml_backend_t b, const ggml_tensor * w, std::vector<bool> & cached,
            std::vector<ggml_backend_copy_region> & tmp, std::vector<llama_moe_ring_run> & runs) {
        const int64_t n_expert = w->ne[2];
        cached.assign(n_expert, false);
        for (int64_t e = 0; e < n_expert; ) {
            tmp.clear();
            const int64_t n = mc->copy_experts(b, w, const_cast<ggml_tensor *>(w), e, n_expert - 1, &tmp);
            if (n <= 0) {
                e++;
                continue;
            }
            for (int64_t i = 0; i < n; ++i) {
                cached[e + i] = true;
            }
            e += n;
        }
        return llama_moe_ring_runs(n_expert, w->nb[2], cached, runs);
    }

    void advance(llama_moe_cache * mc) {
        static const std::vector<uint8_t> all;
        while (next < (int) seq.size() && next < consumer + ahead) {
            entry & en = seq[next];
            if (en.state != 0) {
                next++;
                continue;
            }
            runs_of(mc, main, en.w, cached, regions, en.runs);
            const auto h = predict ? hist.find(en.w) : hist.end();
            const size_t len = llama_moe_ring_runs_pred(en.w->ne[2], en.w->nb[2], cached, h != hist.end() ? h->second : all, skip, en.runs);
            if (len == 0 || len > fifo.cap) {
                en.state = 2;
                n_skipped++;
                next++;
                continue;
            }
            std::vector<int> popped;
            const size_t s = fifo.place(next, len, popped);
            for (int id : popped) {
                retire(seq[id]);
            }
            if (s == SIZE_MAX) {
                break;
            }
            regions.clear();
            for (const auto & r : en.runs) {
                regions.push_back({ en.w, r.off, ring, s + r.roff, r.len });
            }
            if (!ggml_backend_tensor_copy_regions_async(queue.get(), regions.data(), regions.size())) {
                for (const auto & r : en.runs) {
                    ggml_backend_tensor_set_async(queue.get(), ring, (const uint8_t *) en.w->data + r.off, s + r.roff, r.len);
                }
            }
            en.ready = get_event();
            if (en.ready == nullptr) {
                // no event: the consumer could not order its reads after the uploads
                ggml_backend_synchronize(queue.get());
            } else {
                ggml_backend_event_record(en.ready, queue.get());
            }
            en.start = s;
            en.state = 1;
            n_issued++;
            b_ahead += len;
            next++;
        }
    }

    // the entry of w for a copy on backend b, its uploads ordered before the copy; nullptr if w is not in the ring
    const entry * acquire(llama_moe_cache * mc, ggml_backend_t b, const ggml_tensor * w) {
        const auto it = index.find(w);
        if (it == index.end() || b == queue.get()) {
            return nullptr;
        }
        const int id = it->second;
        // the splits run in graph order: an entry before this one that was not read is never read, one not issued never will be
        for (int i = consumer; i <= id; ++i) {
            if (i < id && seq[i].state == 1 && !seq[i].consumed) {
                seq[i].consumed = true;
                if (auto * f = fifo.find(i)) {
                    f->consumed = true;
                }
            }
            if (seq[i].state == 0) {
                // not uploaded ahead (the ring was full): the usual path uploads only the routed experts
                seq[i].state = 2;
                n_skipped++;
            }
        }
        consumer = std::max(consumer, id);
        next     = std::max(next, id + 1);
        entry & en = seq[id];
        if (en.state != 1 || en.consumed) {
            consumer = std::max(consumer, id + 1);
            advance(mc);
            return nullptr;
        }
        if (en.ready != nullptr) {
            ggml_backend_event_wait(b, en.ready);
        }
        return &en;
    }

    // after the copy reading the entry of w was queued on b (read = false: nothing read it)
    void release(llama_moe_cache * mc, ggml_backend_t b, const ggml_tensor * w, bool read, size_t used, size_t host, const std::vector<bool> * routed) {
        const int id = index.at(w);
        entry & en = seq[id];
        if (routed != nullptr && (int64_t) routed->size() == w->ne[2]) {
            auto & hv = hist[w];
            hv.assign(routed->begin(), routed->end());
        }
        if (read) {
            en.done = get_event();
            if (en.done == nullptr) {
                ggml_backend_synchronize(b);
            } else {
                ggml_backend_event_record(en.done, b);
            }
            n_used++;
            b_used += used;
        }
        b_host += host;
        en.consumed = true;
        if (auto * f = fifo.find(id)) {
            f->consumed = true;
        }
        consumer = std::max(consumer, id + 1);
        advance(mc);
    }

    void free() {
        if (!buffer) {
            return;
        }
        ggml_backend_synchronize(queue.get());
        if (main) {
            ggml_backend_synchronize(main);
        }
        for (auto & en : seq) {
            en.done = en.ready = nullptr;
        }
        ev_free.clear();
        for (auto & e : ev_all) {
            ev_free.push_back(e.get());
        }
        seq.clear();
        index.clear();
        t_prompts++;
        t_ahead  += b_ahead;
        t_used   += b_used;
        t_host   += b_host;
        t_used_n += n_used;
        LLAMA_LOG_INFO("prompt ring: %.2f MiB ring, %" PRId64 " graphs, %.2f MiB uploaded ahead (%" PRId64 " tensors, %" PRId64 " not in the ring), %.2f MiB copied from it for %" PRId64 " tensors, %.2f MiB uploaded when a split started\n",
            capacity()/1048576.0, n_graphs, b_ahead/1048576.0, n_issued, n_skipped, b_used/1048576.0, n_used, b_host/1048576.0);
        buffer.reset();
        meta.reset();
        ring = nullptr;
    }
};
