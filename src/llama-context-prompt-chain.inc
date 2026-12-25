// SPDX-License-Identifier: AGPL-3.0-only
// included once by llama-context.cpp, after llama-context-prompt-up.inc: the definition of llama_context::prompt_chain

// LLAMA_MOE_PROMPT_CHAIN=1 (default 0): the experts of a prompt that are not in the MoE cache are uploaded while the card computes.
//
// The products of a layer read gate, up and down experts, each copied when its product starts. LLAMA_MOE_PROMPT_UP_DMA uploads the up
// experts into a small device buffer while the gate product runs. The gate experts are uploaded while the card waits, and the down experts
// too, unless LLAMA_MOE_PROMPT_DOWN_DMA applies (ubatches of exactly 1024 tokens and a free place in the compute buffer).
// Here the same buffer (at most 40 MiB, as for prompt_up, which it replaces) is always one tensor ahead:
//   - up experts while gate is computed, down experts while up is computed: the routing is known, so exactly the missing ones
//   - gate experts of the next layer during the rest of the layer and the next mixer: the routing is not known yet, so the experts
//     that are not cached and had the most tokens in the last prompt ubatches. A wrong guess costs link time only
// The copy plan of the tensor stays as it is: each byte range that is in the buffer is copied from there, the others from host memory as before.
// So the product reads the same bytes in every case.
struct llama_context::prompt_chain {
    using region = ggml_backend_copy_region;

    struct span {
        size_t src; // bytes [src, src + len) of the tensor
        size_t len;
        size_t pos; // are at this offset of the buffer
    };

    ggml_backend_t main = nullptr;
    ggml_backend_ptr queue;
    ggml_backend_event_ptr released, ready;
    ggml_context_ptr meta;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * scratch = nullptr; // nullptr: no memory for it beside this graph

    const ggml_tensor * held = nullptr; // the tensor whose experts are in the buffer
    bool guessed = false;               // they were uploaded before the routing was known
    std::vector<span> spans;            // sorted by src, no overlap
    size_t n_spans = 0;                 // bytes

    bool single = false; // graphs of one ubatch: kept from one ubatch to the next

    // bytes for the log line
    size_t b_known = 0, b_guessed = 0, b_guessed_used = 0, b_waited = 0;

    static bool enabled() {
        static const bool on = [] {
            const char * env = getenv("LLAMA_MOE_PROMPT_CHAIN");
            return env != nullptr && atoi(env) != 0;
        }();
        return on;
    }

    // LLAMA_MOE_PROMPT_CHAIN=2: without the guessed gate experts (to measure the two parts)
    static bool guess_enabled() {
        static const bool on = [] {
            const char * env = getenv("LLAMA_MOE_PROMPT_CHAIN");
            return env != nullptr && atoi(env) != 2;
        }();
        return on;
    }

    ~prompt_chain() {
        if (queue) {
            // includes the wait for the last read on main (see release)
            ggml_backend_synchronize(queue.get());
        }
        if (b_known + b_guessed + b_waited > 0) {
            LLAMA_LOG_INFO("%s: prompt chain: uploaded beside the products %.2f MiB, guessed %.2f MiB (%.2f used), while the card waits %.2f MiB, buffer %.2f MiB%s\n",
                __func__, b_known/1048576.0, b_guessed/1048576.0, b_guessed_used/1048576.0, b_waited/1048576.0,
                scratch ? ggml_nbytes(scratch)/1048576.0 : 0.0, single ? ", single ubatches" : "");
        }
    }

    // the queue goes on after everything that is queued on main now
    void release() {
        ggml_backend_event_record(released.get(), main);
        ggml_backend_event_wait(queue.get(), released.get());
    }

    void init(ggml_backend_t b, size_t reserve) {
        const auto dev = ggml_backend_get_device(b);
        size_t avail = 0, total = 0;
        ggml_backend_dev_memory(dev, &avail, &total);
        // after the allocation of the graph, never from what the group has to leave free
        if (avail <= reserve || avail - reserve < (16u << 20)) {
            return;
        }
        const size_t cap = std::min<size_t>(40u << 20, (avail - reserve) >> 20 << 20);
        released.reset(ggml_backend_event_new(dev));
        ready.reset(ggml_backend_event_new(dev));
        meta.reset(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
        if (!released || !ready || !meta) {
            return;
        }
        ggml_tensor * t = ggml_new_tensor_1d(meta.get(), GGML_TYPE_I8, cap);
        ggml_set_name(t, "prompt_chain_stage");
        buffer.reset(ggml_backend_alloc_ctx_tensors(meta.get(), b));
        if (!buffer) {
            return;
        }
        queue.reset(ggml_backend_dev_init(dev, nullptr));
        if (queue) {
            main    = b;
            scratch = t;
        }
    }

    // splits r into the parts that are in the buffer and the others
    void cover(const region & r, std::vector<region> & rest, std::vector<region> & staged) const {
        size_t a = r.src_offset;
        const size_t e = a + r.size;
        auto it = std::upper_bound(spans.begin(), spans.end(), a, [](size_t v, const span & s) { return v < s.src + s.len; });
        while (a < e) {
            if (it == spans.end() || it->src >= e) {
                rest.push_back({ r.src, a, r.dst, r.dst_offset + (a - r.src_offset), e - a });
                break;
            }
            if (it->src > a) {
                rest.push_back({ r.src, a, r.dst, r.dst_offset + (a - r.src_offset), it->src - a });
                a = it->src;
            }
            const size_t m = std::min(e, it->src + it->len);
            staged.push_back({ scratch, it->pos + (a - it->src), r.dst, r.dst_offset + (a - r.src_offset), m - a });
            a = m;
            ++it;
        }
    }

    // uploads the byte ranges of t into the buffer, as many as fit
    void stage(const ggml_tensor * t, const std::vector<std::pair<size_t, size_t>> & ranges, size_t cap, bool guess) {
        held = nullptr;
        spans.clear();
        std::vector<region> batch;
        const size_t total = ggml_nbytes(t);
        size_t off = 0, sum = 0;
        for (const auto & [pos, size] : ranges) {
            if (off >= cap || pos >= total) {
                break;
            }
            const size_t len = std::min({ size, cap - off, total - pos });
            batch.push_back({ t, pos, scratch, off, len });
            spans.push_back({ pos, len, off });
            sum += len;
            off += GGML_PAD(len, 512);
        }
        if (batch.empty()) {
            return;
        }
        release(); // the last read of the buffer, and the uploads that main waits for go first
        if (ggml_backend_tensor_copy_regions_async(queue.get(), batch.data(), batch.size())) {
            ggml_backend_event_record(ready.get(), queue.get());
            held    = t;
            guessed = guess;
            (guess ? b_guessed : b_known) += sum;
        }
    }

    // the layer of an expert tensor in the host memory of the one CUDA or ROCm device, -1: not one of ours
    static int layer_of(llama_context & ctx, ggml_backend_t b, const ggml_tensor * src) {
        auto & info = ctx.chain_info;
        if (info.layer.empty()) {
            for (size_t il = 0; il < ctx.model.layers.size(); ++il) {
                const auto & l = ctx.model.layers[il];
                for (const ggml_tensor * t : { l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps, l.ffn_gate_up_exps }) {
                    if (t != nullptr && t->view_src == nullptr) {
                        info.layer.emplace(t, (int) il);
                    }
                }
            }
            info.layer.emplace(nullptr, -1);
            const auto dev = ctx.backends.empty() ? nullptr : ggml_backend_get_device(ctx.backends.front().get());
            const auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            const std::string name = reg ? ggml_backend_reg_name(reg) : "";
            if ((name == "CUDA" || name == "ROCm") && ggml_backend_reg_dev_count(reg) == 1 && ctx.model.n_devices() == 1) {
                info.host_buft = name + "_Host";
            }
        }
        // not in the context of a draft layer: its buffer would lie beside the one of the target
        if (info.host_buft.empty() || ctx.cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || ctx.backends.size() != 2 || ctx.backends.front().get() != b || !ctx.moe_cache || ctx.moe_cache->direct_io()) {
            return -1;
        }
        const auto it = info.layer.find(src);
        if (it == info.layer.end() || it->second < 0 || src->ne[3] != 1 || src->nb[2] <= 512 || !src->buffer ||
                info.host_buft != ggml_backend_buft_name(ggml_backend_buffer_get_type(src->buffer)) || ctx.moe_cache->get_experts(src) == nullptr) {
            return -1;
        }
        // a merged group: only where the union of its routing is copied
        if (ctx.lm_merged_active && (!ctx.lm_sync_mode || ctx.lm_union_ids.count(src) == 0)) {
            return -1;
        }
        return it->second;
    }

    // with a few tokens only a few experts are read: nothing to guess and little to upload
    static bool large(const llama_context & ctx) {
        return ctx.lm_merged_active || ctx.prefetch_n_tokens >= 256;
    }

    // the tokens per expert of a graph
    static void note(llama_context & ctx, ggml_backend_t b, const ggml_tensor * src, const std::vector<int32_t> & counts) {
        if (!enabled() || layer_of(ctx, b, src) < 0) {
            return;
        }
        auto & used = ctx.chain_info.used[src];
        used.resize(counts.size(), 0);
        for (size_t e = 0; e < counts.size(); ++e) {
            used[e] = used[e]/2 + (uint32_t) std::max(0, counts[e]);
        }
    }

    // the copies of src: regions as planned, host experts from the buffer where they are there
    static bool submit(llama_context & ctx, ggml_backend_t b, const ggml_tensor * src, const region * regions, size_t n) {
        if (!enabled() || n == 0 || layer_of(ctx, b, src) < 0 || !large(ctx)) {
            return prompt_up::submit(ctx, b, src, regions, n, 0);
        }
        auto & info = ctx.chain_info;
        info.host.clear();
        info.host_of = nullptr;

        auto * c = ctx.chain.get();
        const bool have = c != nullptr && c->main == b && c->held == src;
        std::vector<region> rest, staged;
        rest.reserve(n + 16);
        size_t b_host = 0;
        for (size_t i = 0; i < n; ++i) {
            const region & r = regions[i];
            if (r.src != src || r.size == 0) {
                rest.push_back(r);
                continue;
            }
            info.host.emplace_back(r.src_offset, r.size);
            b_host += r.size;
            if (have) {
                c->cover(r, rest, staged);
            } else {
                rest.push_back(r);
            }
        }
        if (c != nullptr && c->held != nullptr) {
            c->held = nullptr;
        }
        // first what does not need the buffer, so that main has work while the buffer is filled
        if (!ggml_backend_tensor_copy_regions_async(b, rest.data(), rest.size())) {
            return false;
        }
        size_t b_staged = 0;
        if (!staged.empty()) {
            for (const auto & r : staged) {
                b_staged += r.size;
            }
            if (c->guessed) {
                // main is idle: its routing was just read. If the guess is still on its way, guess less next time
                const int64_t t0 = ggml_time_us();
                ggml_backend_event_synchronize(c->ready.get());
                info.n_guess = ggml_time_us() - t0 > 50 ? std::max<size_t>(4u << 20, info.n_guess/4*3) : info.n_guess + info.n_guess/8;
                c->b_guessed_used += b_staged;
            }
            ggml_backend_event_wait(b, c->ready.get());
            if (!ggml_backend_tensor_copy_regions_async(b, staged.data(), staged.size())) {
                return false;
            }
            c->release(); // no reuse or destruction before this read
        }
        if (c != nullptr) {
            c->b_waited += b_host - b_staged;
        }
        info.host_of = src;
        return true;
    }

    // the copies of src are queued: fill the buffer for the tensor that is copied next
    // started = false: only learn the order (the next copy has already been made on another way)
    static void advance(llama_context & ctx, ggml_backend_t b, const ggml_tensor * src, bool start) {
        if (!enabled()) {
            return;
        }
        const int il = layer_of(ctx, b, src);
        if (il < 0) {
            return;
        }
        auto & info = ctx.chain_info;
        if (info.last != nullptr && info.last != src) {
            info.next[info.last] = src;
        }
        info.last = src;
        const auto it = info.next.find(src);
        if (!start || !large(ctx) || it == info.next.end()) {
            return;
        }
        const ggml_tensor * next = it->second;
        const int il_next = layer_of(ctx, b, next);
        if (il_next < 0 || next->ne[2] != src->ne[2]) {
            return;
        }
        const int64_t n_expert = next->ne[2];
        const size_t  es       = next->nb[2];
        const size_t  pad      = std::min<size_t>(es, 512); // as in the copy plan: the first bytes after the last expert of a run
        std::vector<std::pair<size_t, size_t>> ranges;
        const bool guess = il_next != il;
        if (!guess) {
            if (info.host_of != src) {
                return;
            }
            // the same routing: the experts of src that came from host memory
            for (const auto & [pos, size] : info.host) {
                const int64_t e0 = pos/src->nb[2];
                const int64_t e1 = std::min<int64_t>(n_expert, e0 + size/src->nb[2]);
                if (e1 > e0) {
                    ranges.emplace_back(e0*es, (e1 - e0)*es + (e1 < n_expert ? pad : 0));
                }
            }
        } else {
            const auto u = info.used.find(next);
            if (!guess_enabled() || u == info.used.end() || (int64_t) u->second.size() != n_expert) {
                return;
            }
            std::vector<int32_t> ids;
            std::vector<region>  hits;
            for (int64_t e = 0; e < n_expert; ) {
                const int64_t n = ctx.moe_cache->copy_experts(b, next, const_cast<ggml_tensor *>(next), e, n_expert - 1, &hits);
                if (n > 0) {
                    e += n;
                    continue;
                }
                if (u->second[e] > 0) {
                    ids.push_back((int32_t) e);
                }
                e++;
            }
            const size_t n_max = std::min<size_t>(info.n_guess, 40u << 20)/(es + 1024); // each expert alone needs its padding too
            if (ids.size() > n_max) {
                std::partial_sort(ids.begin(), ids.begin() + n_max, ids.end(), [&](int32_t x, int32_t y) {
                    return u->second[x] != u->second[y] ? u->second[x] > u->second[y] : x < y;
                });
                ids.resize(n_max);
                std::sort(ids.begin(), ids.end());
            }
            for (size_t i = 0; i < ids.size(); ) {
                size_t k = i + 1;
                while (k < ids.size() && ids[k] == ids[k - 1] + 1) {
                    k++;
                }
                ranges.emplace_back(ids[i]*es, (k - i)*es + (ids[k - 1] + 1 < n_expert ? pad : 0));
                i = k;
            }
        }
        if (ranges.empty()) {
            return;
        }
        if (!ctx.chain) {
            ctx.chain = std::make_unique<prompt_chain>();
            ctx.chain->single = !ctx.lm_merged_active;
            // single ubatches have no guard for the free memory of their own
            ctx.chain->init(b, std::max<size_t>(ctx.lm_pool_reserve, ctx.chain->single ? 256u << 20 : 128u << 20));
        }
        auto & c = *ctx.chain;
        if (c.scratch == nullptr || c.main != b) {
            return;
        }
        info.n_guess = std::min(info.n_guess, ggml_nbytes(c.scratch));
        c.stage(next, ranges, guess ? info.n_guess : ggml_nbytes(c.scratch), guess);
    }
};
