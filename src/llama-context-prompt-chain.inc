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
//
// LLAMA_MOE_PROMPT_CHAIN_LAYER=1 (default 0; 8 or more: MiB per tensor), for groups of ubatches: the time between the routing of a layer and its up
// and down products is short, with many experts in host memory the card still waits there. The time before the routing is long. So there all the
// expert tensors of the next layer are uploaded, not only the gate experts, and after the routing only the ones that the guess left out. Each
// tensor has a place of its own, in slots that the MoE cache gives for the prompt (llama_moe_cache::prompt_stage): no buffer, the free device
// memory stays. A place whose tensor was read takes what the guess of the next tensor left out
//
// LLAMA_MOE_PROMPT_PACE=1 (default 0), with these places: how much is uploaded before the routing of a layer is known. The link takes the uploads in
// their order: experts of the gate product that the guess left out (a few MiB) come after the whole guess (up to 290 MiB), and the card waits for
// them. Without it only a guess that is late for its own product makes the next one smaller, so this wait was never seen. With it the host measures
// the wait where it is, and the guess of each layer gets the size that is on the device when its routing is known. Bytes per token, so that a
// shorter group guesses less. What is left out is uploaded beside the gate and up products as before
//
// LLAMA_MOE_PROMPT_CHAIN_MOVED=1 (default 0): also for the layers whose experts the MoE cache keeps in the compute buffer between two prompts
// (llama_moe_cache::borrow, "moved N layers to the compute buffer"). A prompt takes this memory back, so none of their experts is cached: every one that
// is used goes up in every group, and without the switch in the queue of the kernels, while nothing else runs. The guess for such a layer has a
// size of its own (llama-prompt-pace.h): it needs several times the experts of another layer. The places stay as large as the other layers need them
//
// LLAMA_MOE_PROMPT_CHAIN_MAPPED=1 (default 0): also for experts in a mapped model file (-lm mmap), when the MoE cache has page-locked them for the
// device (llama_moe_cache::host_locked). Without it only experts in the host buffers of the backend go up ahead
struct llama_context::prompt_chain {
    using region = ggml_backend_copy_region;

    struct span {
        size_t src; // bytes [src, src + len) of the tensor
        size_t len;
        size_t pos; // are at this offset of the buffer
    };

    // device memory that holds experts of one tensor: the buffer, or a place in the MoE cache
    struct lot {
        ggml_tensor * t = nullptr;
        size_t base = 0;
        size_t cap  = 0;
        ggml_backend_event_ptr ready;       // its uploads are done
        const ggml_tensor * held = nullptr; // the tensor whose experts are in it
        bool guessed = false;               // they were uploaded before the routing was known
        bool last    = false;               // the last one of a guess
        std::vector<span> spans;            // sorted by src, no overlap
        std::vector<region> staged;         // scratch of submit
    };

    ggml_backend_t main = nullptr;
    ggml_backend_ptr queue;
    ggml_backend_event_ptr released;
    ggml_context_ptr meta;
    ggml_backend_buffer_ptr buffer;
    std::vector<lot> lots; // empty: no memory for it beside this graph

    bool single = false; // graphs of one ubatch: kept from one ubatch to the next

    // bytes for the log line
    size_t b_known = 0, b_guessed = 0, b_guessed_used = 0, b_waited = 0;

    bool late = false; // a part of the last guess was still on its way when its product came

    // LLAMA_MOE_PROMPT_PACE, see llama-prompt-pace.h
    bool    pace_open  = false; // the last guess is not measured yet
    size_t  pace_want  = 0;     // the bytes of all the experts that it could have had
    size_t  pace_size  = 0;     // the bytes that it was allowed
    size_t  pace_es    = 0;
    size_t  pace_begin = 0;     // b_guessed before it
    const ggml_tensor * pace_first = nullptr; // the tensor of the guess whose products come first
    int64_t pace_us    = 0;     // waited behind guesses in all
    int     pace_n     = 0, pace_late = 0;

    static bool pace_enabled() {
        static const bool on = [] {
            const char * env = getenv("LLAMA_MOE_PROMPT_PACE");
            return env != nullptr && atoi(env) != 0;
        }();
        return on;
    }

    // what sized the last guess, nullptr: the common size (chain_info.n_guess)
    llama_prompt_pace * pace = nullptr;

    static bool moved_enabled() {
        static const bool on = [] {
            const char * env = getenv("LLAMA_MOE_PROMPT_CHAIN_MOVED");
            return env != nullptr && atoi(env) != 0;
        }();
        return on;
    }

    // src belongs to a layer that is cached in the compute buffer
    static bool moved(const llama_context & ctx, const ggml_tensor * src) {
        return moved_enabled() && enabled() && ctx.moe_cache && ctx.moe_cache->in_compute_buffer(src);
    }
    static bool mapped(const llama_context & ctx, const ggml_tensor * src) {
        static const bool on = [] {
            const char * env = getenv("LLAMA_MOE_PROMPT_CHAIN_MAPPED");
            return env != nullptr && atoi(env) != 0;
        }();
        return on && ggml_backend_buffer_is_host(src->buffer) && ctx.moe_cache->host_locked(src);
    }
    size_t b_moved = 0, b_moved_waited = 0; // bytes of such layers: uploaded ahead, uploaded while the card waits

    // the bytes to guess for layer il, whose first tensor is t. n_ids: the experts that could be guessed
    size_t pace_start(llama_context & ctx, const ggml_tensor * t, int il, size_t n_ids) {
        auto & info = ctx.chain_info;
        pace_open  = true;
        pace_begin = b_guessed;
        pace_want  = 0;
        pace_es    = 0;
        for (const ggml_tensor * next = t; next != nullptr; ) {
            pace_want += n_ids*next->nb[2];
            pace_es    = std::max(pace_es, next->nb[2]);
            const auto it = info.next.find(next);
            next = it != info.next.end() && it->second != t && layer_of(ctx, main, it->second) == il ? it->second : nullptr;
        }
        pace_size = pace->start(il, info.n_tokens, size(), ggml_time_us());
        return pace_size;
    }

    // the routing of the layer is known, and what its first product still needs is queued. behind: uploads are among it, they come after the guess.
    // ready: the end of the guess
    void pace_end(bool behind, ggml_backend_event_t ready) {
        if (!pace_open) {
            return;
        }
        pace_open = false;
        const size_t  bytes  = ready != nullptr ? b_guessed - pace_begin : 0;
        const int64_t routed = ggml_time_us();
        int64_t wait = 0;
        if (behind && bytes > 0) {
            ggml_backend_event_synchronize(ready);
            wait = ggml_time_us() - routed;
        }
        // cut by its size, not by the end of the list or by the room for one tensor
        const bool more = pace_want > pace_size && bytes + 3*pace_es >= pace_size;
        pace->end(routed, wait, bytes, more, size());
        if (wait > llama_prompt_pace::t_noise) {
            pace_us += wait;
            pace_late++;
        }
        pace_n += bytes > 0;
    }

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

    // LLAMA_MOE_PROMPT_CHAIN_LAYER: bytes per expert tensor (0: off), as many as the last groups needed where the size is not given
    static size_t layer_bytes(const llama_context & ctx) {
        static const int mib = [] {
            const char * env = getenv("LLAMA_MOE_PROMPT_CHAIN_LAYER");
            return env != nullptr ? std::max(0, atoi(env)) : 0;
        }();
        if (mib == 0 || !enabled() || !guess_enabled()) {
            return 0;
        }
        if (mib >= 8) {
            return (size_t) mib << 20;
        }
        return std::min<size_t>(std::max<size_t>(ctx.chain_info.n_host_max != 0 ? ctx.chain_info.n_host_max : 40u << 20, 16u << 20), 96u << 20);
    }

    size_t size() const {
        size_t res = 0;
        for (const lot & l : lots) {
            res += l.cap;
        }
        return res;
    }

    bool in_cache() const { return !lots.empty() && !buffer; }

    ~prompt_chain() {
        if (queue) {
            // includes the wait for the last read on main (see release)
            ggml_backend_synchronize(queue.get());
        }
        if (b_known + b_guessed + b_waited > 0) {
            LLAMA_LOG_INFO("%s: prompt chain: uploaded beside the products %.2f MiB, guessed %.2f MiB (%.2f used), while the card waits %.2f MiB, buffer %.2f MiB%s\n",
                __func__, b_known/1048576.0, b_guessed/1048576.0, b_guessed_used/1048576.0, b_waited/1048576.0,
                size()/1048576.0, single ? ", single ubatches" : in_cache() ? ", in the MoE cache" : "");
        }
        if (pace_n > 0) {
            LLAMA_LOG_INFO("%s: prompt chain: paced %d guesses by the time of their layer, %d late, %.2f ms waited (%s=1)\n",
                __func__, pace_n, pace_late, pace_us/1000.0, pace_enabled() ? "LLAMA_MOE_PROMPT_PACE" : "LLAMA_MOE_PROMPT_CHAIN_MOVED");
        }
        if (b_moved + b_moved_waited > 0) {
            LLAMA_LOG_INFO("%s: prompt chain: layers in the compute buffer: %.2f MiB uploaded ahead, %.2f MiB while the card waits (LLAMA_MOE_PROMPT_CHAIN_MOVED=1)\n",
                __func__, b_moved/1048576.0, b_moved_waited/1048576.0);
        }
    }

    // the queue goes on after everything that is queued on main now
    void release() {
        ggml_backend_event_record(released.get(), main);
        ggml_backend_event_wait(queue.get(), released.get());
    }

    // the places that the MoE cache gave for the prompt
    bool init_places(ggml_backend_t b, const std::vector<llama_moe_cache::stage_place> & places) {
        const auto dev = ggml_backend_get_device(b);
        released.reset(ggml_backend_event_new(dev));
        std::vector<lot> v(places.size());
        for (size_t i = 0; i < v.size(); ++i) {
            v[i].t    = places[i].t;
            v[i].base = places[i].offset;
            v[i].cap  = places[i].size;
            v[i].ready.reset(ggml_backend_event_new(dev));
            if (!v[i].ready) {
                return false;
            }
        }
        queue.reset(released ? ggml_backend_dev_init(dev, "copy") : nullptr);
        if (!queue) {
            return false;
        }
        main = b;
        lots = std::move(v);
        return true;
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
        ggml_backend_event_ptr ready(ggml_backend_event_new(dev));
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
        queue.reset(ggml_backend_dev_init(dev, "copy"));
        if (queue) {
            main = b;
            lots.resize(1);
            lots[0].t     = t;
            lots[0].cap   = cap;
            lots[0].ready = std::move(ready);
        }
    }

    // splits r into the parts that are in l and the others
    static void cover(lot & l, const region & r, std::vector<region> & rest) {
        const auto & spans = l.spans;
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
            l.staged.push_back({ l.t, it->pos + (a - it->src), r.dst, r.dst_offset + (a - r.src_offset), m - a });
            a = m;
            ++it;
        }
    }

    // uploads the byte ranges of t into l, as many as fit, and takes them out of ranges
    void stage(lot & l, const ggml_tensor * t, std::vector<std::pair<size_t, size_t>> & ranges, size_t cap, bool guess) {
        l.held = nullptr;
        l.last = false;
        l.spans.clear();
        std::vector<region> batch;
        const size_t total = ggml_nbytes(t);
        size_t off = 0, sum = 0, n = 0;
        for (auto & [pos, size] : ranges) {
            if (off >= cap || pos >= total) {
                break;
            }
            const size_t len = std::min({ size, cap - off, total - pos });
            batch.push_back({ t, pos, l.t, l.base + off, len });
            l.spans.push_back({ pos, len, l.base + off });
            sum += len;
            off += GGML_PAD(len, 512);
            if (len < size) {
                pos  += len;
                size -= len;
                break;
            }
            n++;
        }
        ranges.erase(ranges.begin(), ranges.begin() + n);
        if (batch.empty()) {
            return;
        }
        release(); // the last read of the buffer, and the uploads that main waits for go first
        if (ggml_backend_tensor_copy_regions_async(queue.get(), batch.data(), batch.size())) {
            ggml_backend_event_record(l.ready.get(), queue.get());
            l.held    = t;
            l.guessed = guess;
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
                (info.host_buft != ggml_backend_buft_name(ggml_backend_buffer_get_type(src->buffer)) && !mapped(ctx, src)) || (ctx.moe_cache->get_experts(src) == nullptr && !moved(ctx, src))) {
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
        std::vector<lot *> have;
        if (c != nullptr && c->main == b) {
            for (lot & l : c->lots) {
                l.staged.clear();
                if (l.held == src) {
                    have.push_back(&l);
                }
            }
        }
        std::vector<region> rest, left, next;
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
            left.assign(1, r);
            for (lot * l : have) {
                next.clear();
                for (const region & q : left) {
                    cover(*l, q, next);
                }
                left.swap(next);
            }
            rest.insert(rest.end(), left.begin(), left.end());
        }
        if (c != nullptr) {
            for (lot & l : c->lots) {
                // the buffer holds nothing for a later tensor; a guess for the up and down experts waits for them
                if (l.held == src || c->lots.size() == 1) {
                    l.held = nullptr;
                }
            }
        }
        // first what does not need the buffer, so that main has work while the buffer is filled
        if (!ggml_backend_tensor_copy_regions_async(b, rest.data(), rest.size())) {
            return false;
        }
        if (c != nullptr && c->pace != nullptr && c->pace_first == src) {
            ggml_backend_event_t ready = nullptr;
            for (const lot & l : c->lots) {
                if (l.last) {
                    ready = l.ready.get();
                }
            }
            c->pace_end(std::any_of(rest.begin(), rest.end(), [&](const region & r) { return r.src == src; }), ready);
        }
        size_t b_staged = 0;
        for (lot * l : have) {
            if (l->staged.empty()) {
                continue;
            }
            size_t b_lot = 0;
            for (const auto & r : l->staged) {
                b_lot += r.size;
            }
            b_staged += b_lot;
            if (l->guessed) {
                // main is idle: its routing was just read. If the guess is still on its way, guess less next time
                static const bool ids_once = getenv("LLAMA_MOE_PROMPT_IDS_ONCE") != nullptr && atoi(getenv("LLAMA_MOE_PROMPT_IDS_ONCE")) != 0;
                if ((l == &c->lots[0] || !ids_once) && c->pace == nullptr) { // else the host is ahead of main
                    const int64_t t0 = ggml_time_us();
                    ggml_backend_event_synchronize(l->ready.get());
                    if (ggml_time_us() - t0 > 50) {
                        if (!c->late) {
                            info.n_guess = std::max<size_t>(4u << 20, info.n_guess/4*3);
                        }
                        c->late = true;
                    } else if (!c->late && l->last) {
                        info.n_guess += info.n_guess/8;
                    }
                }
                c->b_guessed_used += b_lot;
            }
            ggml_backend_event_wait(b, l->ready.get());
            if (!ggml_backend_tensor_copy_regions_async(b, l->staged.data(), l->staged.size())) {
                return false;
            }
        }
        if (b_staged > 0) {
            c->release(); // no reuse or destruction before this read
        }
        if (c != nullptr) {
            c->b_waited += b_host - b_staged;
        }
        const bool is_moved = moved(ctx, src);
        if (c != nullptr && is_moved) {
            c->b_moved        += b_staged;
            c->b_moved_waited += b_host - b_staged;
        }
        if (ctx.lm_merged_active && !is_moved) { // else larger places, and fewer cached experts for all the other layers
            info.n_host_now = std::max(info.n_host_now, b_host);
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
        std::vector<int32_t> ids; // the guess: the most used experts first
        if (!guess) {
            if (info.host_of != src) {
                return;
            }
            // the same routing: the experts of src that came from host memory, without those that the guess has already
            const auto held = [&](size_t begin, size_t end) {
                if (ctx.chain == nullptr) {
                    return false;
                }
                for (const lot & l : ctx.chain->lots) {
                    if (l.held != next) {
                        continue;
                    }
                    const auto it = std::upper_bound(l.spans.begin(), l.spans.end(), begin, [](size_t v, const span & s) { return v < s.src + s.len; });
                    if (it != l.spans.end() && it->src <= begin && end <= it->src + it->len) {
                        return true;
                    }
                }
                return false;
            };
            for (const auto & [pos, size] : info.host) {
                const int64_t e0 = pos/src->nb[2];
                const int64_t e1 = std::min<int64_t>(n_expert, e0 + size/src->nb[2]);
                for (int64_t first = e0; first < e1; ) {
                    if (held(first*es, (first + 1)*es)) {
                        first++;
                        continue;
                    }
                    int64_t last = first + 1;
                    while (last < e1 && !held(last*es, (last + 1)*es)) {
                        last++;
                    }
                    ranges.emplace_back(first*es, (last - first)*es + (last < n_expert ? pad : 0));
                    first = last;
                }
            }
        } else {
            const auto u = info.used.find(next);
            if (!guess_enabled() || u == info.used.end() || (int64_t) u->second.size() != n_expert) {
                return;
            }
            std::vector<region> hits;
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
            std::sort(ids.begin(), ids.end(), [&](int32_t x, int32_t y) {
                return u->second[x] != u->second[y] ? u->second[x] > u->second[y] : x < y;
            });
        }
        if (guess ? ids.empty() : ranges.empty()) {
            return;
        }
        if (!ctx.chain) {
            ctx.chain = std::make_unique<prompt_chain>();
            ctx.chain->single = !ctx.lm_merged_active;
            if (info.places == nullptr || info.places->empty() || !ctx.chain->init_places(b, *info.places)) {
                // single ubatches have no guard for the free memory of their own
                ctx.chain->init(b, std::max<size_t>(ctx.lm_pool_reserve, ctx.chain->single ? 256u << 20 : 128u << 20));
            }
        }
        auto & c = *ctx.chain;
        if (c.lots.empty() || c.main != b) {
            return;
        }
        if (!guess) {
            for (lot & l : c.lots) {
                if (l.held == nullptr && !ranges.empty()) {
                    c.stage(l, next, ranges, l.cap, false);
                }
            }
            return;
        }
        const bool is_moved = moved(ctx, next);
        c.pace = !c.in_cache() ? nullptr : is_moved ? &info.pace_moved : pace_enabled() ? &info.pace : nullptr;
        info.n_guess = std::min(info.n_guess, c.size());
        const size_t n_guess = c.pace != nullptr ? c.pace_start(ctx, next, il_next, ids.size()) : info.n_guess;
        c.pace_first = next;
        c.late = false;
        for (lot & l : c.lots) {
            l.held = nullptr; // everything of the layer before was read, or never will be
            l.last = false;
        }
        size_t left = n_guess;
        lot * last = nullptr;
        const ggml_tensor * t = next;
        for (lot & l : c.lots) { // the parts of the layer in the order of their products: with a slow link the first ones only
            const size_t es_t = t->nb[2];
            const size_t cap  = c.lots.size() == 1 ? std::min<size_t>(left, 40u << 20) : std::min(left, l.cap);
            const size_t n_max = cap/(es_t + 1024); // each expert alone needs its padding too
            std::vector<int32_t> part(ids.begin(), ids.begin() + std::min(ids.size(), n_max));
            std::sort(part.begin(), part.end());
            ranges.clear();
            for (size_t i = 0; i < part.size(); ) {
                size_t k = i + 1;
                while (k < part.size() && part[k] == part[k - 1] + 1) {
                    k++;
                }
                ranges.emplace_back(part[i]*es_t, (k - i)*es_t + (part[k - 1] + 1 < n_expert ? std::min<size_t>(es_t, 512) : 0));
                i = k;
            }
            if (!ranges.empty()) {
                c.stage(l, t, ranges, c.lots.size() == 1 ? n_guess : l.cap, true);
                if (l.held != nullptr) {
                    last = &l;
                }
                left -= std::min(left, part.size()*es_t);
            }
            // the next part of the same layer
            const auto it = info.next.find(t);
            const ggml_tensor * t_next = it != info.next.end() ? it->second : nullptr;
            if (t_next == nullptr || layer_of(ctx, b, t_next) != il_next || t_next->ne[2] != n_expert) {
                break;
            }
            t = t_next;
        }
        if (last != nullptr) {
            last->last = true;
        }
    }
};

// LLAMA_MOE_PROMPT_CHAIN_LAYER: before a group of ubatches, the MoE cache gives the places for its uploads; they stay until prompt_return()
void llama_context::lm_chain_places(bool on) {
    chain_info.places = nullptr;
    const size_t bytes = on && moe_cache ? prompt_chain::layer_bytes(*this) : 0;
    if (bytes == 0) {
        return;
    }
    ggml_backend_t b = backends.front().get();
    for (const auto & l : model.layers) {
        const ggml_tensor * t = l.ffn_gate_exps != nullptr ? l.ffn_gate_exps : l.ffn_gate_up_exps;
        if (t != nullptr && prompt_chain::layer_of(*this, b, t) >= 0) {
            chain_info.places     = &moe_cache->prompt_stage(b, bytes, 0.1);
            chain_info.n_host_now = 0;
            return;
        }
    }
}
