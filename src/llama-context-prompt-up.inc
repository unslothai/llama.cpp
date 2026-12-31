// SPDX-License-Identifier: AGPL-3.0-only
// included once by llama-context.cpp: the definition of llama_context::prompt_up

// Gate and up share the routed union but their staging tensors may alias.
// Save only a prefix of up's host misses outside the graph until gate is done.
// One instance per graph, including failed graph submissions.
struct llama_context::prompt_up {
    ggml_backend_t main = nullptr;
    ggml_backend_ptr queue;
    ggml_backend_event_ptr released, ready;
    ggml_context_ptr meta;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * scratch = nullptr;
    const ggml_tensor * pending = nullptr;
    std::vector<std::pair<size_t, size_t>> spans;
    size_t consumed = 0;
    bool single = false; // staged for graphs of one ubatch (LLAMA_MOE_PROMPT_STAGE_LOOP), kept from one ubatch to the next

    ~prompt_up() {
        if (queue) {
            // Includes the wait for the last read on main, or an unconsumed upload.
            ggml_backend_synchronize(queue.get());
        }
        if (consumed) {
            LLAMA_LOG_INFO("%s: routed prompt up used %.2f MiB, buffer %.2f MiB%s\n",
                    __func__, consumed/1048576.0, ggml_nbytes(scratch)/1048576.0, single ? ", single ubatches (LLAMA_MOE_PROMPT_STAGE_LOOP)" : "");
        }
    }

    void release() {
        ggml_backend_event_record(released.get(), main);
        ggml_backend_event_wait(queue.get(), released.get());
    }

    // the bank of down experts staged last is the one that src reads: each visit of a looped layer has its own view of the weight
    bool holds(const ggml_tensor * src) const {
        return pending == src || (single && pending && pending->data == src->data && ggml_nbytes(pending) == ggml_nbytes(src));
    }

    void init(ggml_backend_t b, size_t reserve, size_t cap_max) {
        const auto dev = ggml_backend_get_device(b);
        size_t avail = 0, total = 0;
        ggml_backend_dev_memory(dev, &avail, &total);
        // After graph allocation, never borrow the backend pool allowance.
        if (avail <= reserve || avail - reserve < (16u << 20)) {
            return;
        }
        const size_t cap = std::min<size_t>(cap_max, (avail - reserve) >> 20 << 20);
        queue.reset(ggml_backend_dev_init(dev, nullptr));
        released.reset(ggml_backend_event_new(dev));
        ready.reset(ggml_backend_event_new(dev));
        if (!queue || !released || !ready) {
            return;
        }
        meta.reset(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
        if (!meta) {
            return;
        }
        scratch = ggml_new_tensor_1d(meta.get(), GGML_TYPE_I8, cap);
        ggml_set_name(scratch, "prompt_up_stage");
        buffer.reset(ggml_backend_alloc_ctx_tensors(meta.get(), b));
        if (buffer) {
            main = b;
        }
    }

    template<class R>
    void stage(const ggml_tensor * gate, const ggml_tensor * up, const R * regions, size_t n) {
        pending = nullptr;
        spans.clear();
        std::vector<R> batch;
        size_t off = 0;
        const size_t cap = ggml_nbytes(scratch);
        const size_t src_es  = gate->nb[2];
        const size_t next_es = up->nb[2];
        const size_t src_pad = std::min<size_t>(src_es, 512);
        const size_t nxt_pad = std::min<size_t>(next_es, 512);
        const size_t next_total = ggml_nbytes(up);
        if (src_es == 0 || next_es == 0) {
            return;
        }
        for (size_t i = 0; i < n && off < cap; ++i) {
            const auto & r = regions[i];
            if (r.src == gate && r.size) {
                size_t next_off = r.src_offset;
                size_t next_len = r.size;
                if (src_es != next_es) {
                    if (r.src_offset % src_es != 0) {
                        break;
                    }
                    const size_t rem = r.size % src_es;
                    if (rem != 0 && rem != src_pad) {
                        break;
                    }
                    const size_t e0    = r.src_offset / src_es;
                    const size_t n_exp = r.size / src_es;
                    next_off = e0 * next_es;
                    next_len = n_exp * next_es + (rem ? nxt_pad : 0);
                }
                if (next_len == 0 || next_off > next_total || next_len > next_total - next_off) {
                    break;
                }
                const size_t len = std::min(next_len, cap - off);
                batch.push_back({ up, next_off, scratch, off, len });
                spans.emplace_back(next_off, len);
                off += len;
            }
        }
        if (off == 0) {
            return;
        }
        release(); // let the gate uploads use the link first
        if (ggml_backend_tensor_copy_regions_async(queue.get(), batch.data(), batch.size())) {
            ggml_backend_event_record(ready.get(), queue.get());
            pending = up;
        }
    }

    template<class R>
    bool use(const ggml_tensor * up, const R * regions, size_t n) {
        pending = nullptr;
        // Verify against the real up plan before submitting anything. Preserve
        // all cache hits, padding, destinations and the unstaged suffix.
        std::vector<R> batch;
        size_t j = 0, off = 0;
        for (size_t i = 0; i < n; ++i) {
            auto r = regions[i];
            if (r.src == up && r.size && j < spans.size()) {
                const auto [pos, len] = spans[j++];
                if (r.src_offset != pos || r.size < len) {
                    return false;
                }
                batch.push_back({ scratch, off, r.dst, r.dst_offset, len });
                off += len;
                r.src_offset += len;
                r.dst_offset += len;
                r.size -= len;
            }
            if (r.size) {
                batch.push_back(r);
            }
        }
        if (j != spans.size()) {
            return false;
        }
        ggml_backend_event_wait(main, ready.get());
        if (!ggml_backend_tensor_copy_regions_async(main, batch.data(), batch.size())) {
            return false;
        }
        consumed += off;
        release(); // no reuse or destruction before the final scratch read
        return true;
    }

    // Older builds lack the layer-major union. Only instantiate the overlap
    // path when both the union and the batched copy API are available.
    template<class C, class R>
    static bool submit(C &, ggml_backend_t b, const ggml_tensor *, R r, size_t n, long) {
        return ggml_backend_tensor_copy_regions_async(b, r, n);
    }

    template<class C, class R>
    static auto submit(C & ctx, ggml_backend_t b, const ggml_tensor * src, R * r, size_t n, int)
            -> decltype(ctx.lm_union_ids.size(), bool()) {
        static const bool enabled = [] {
            const char * env = getenv("LLAMA_MOE_PROMPT_UP_DMA");
            return env && strcmp(env, "1") == 0;
        }();
        // LLAMA_MOE_PROMPT_STAGE_ANY=1 extends prompt_up staging to any 3-bank (gate->up) or
        // 2-bank fused (gate_up->down) MoE layer in CUDA_Host, regardless of arch, shape, or quant type.
        static const bool stage_any = [] {
            const char * env = getenv("LLAMA_MOE_PROMPT_STAGE_ANY");
            return env && strcmp(env, "1") == 0;
        }();
        // LLAMA_MOE_PROMPT_STAGE_LOOP=1: stage the down experts of fused (gate_up->down) layers also in a graph of one ubatch.
        // Looped layers (Inkling 2) never merge their ubatches, so STAGE_ANY does nothing for them. Both products of a layer
        // read the same ids; use() compares the staged spans with the real copy plan before anything is read from the scratch
        static const bool stage_loop = [] {
            const char * env = getenv("LLAMA_MOE_PROMPT_STAGE_LOOP");
            return env && strcmp(env, "1") == 0;
        }();
        const bool single = stage_loop && !ctx.lm_merged_active;
        auto & dma = ctx.up_dma;
        const bool active = enabled || stage_any || single;
        const bool shape_ok = stage_any || single
            ? (src->ne[0] > 0 && src->ne[1] > 0 && src->ne[2] > 0 && src->ne[3] == 1 && src->nb[2] > 512)
            : (ctx.model.arch == LLM_ARCH_QWEN4EXP &&
               src->ne[0] == 2048 && src->ne[1] == 512 &&
               src->ne[2] == 256 && src->ne[3] == 1 &&
               (src->type == GGML_TYPE_Q4_K || src->type == GGML_TYPE_Q5_K));
        if (!active || !n || !ctx.moe_cache || (!single && (!ctx.lm_merged_active || !ctx.lm_sync_mode)) ||
                !shape_ok || ctx.model.n_devices() != 1 ||
                ctx.backends.size() != 2 || ctx.backends.front().get() != b ||
                !src->buffer || strcmp(ggml_backend_buft_name(ggml_backend_buffer_get_type(src->buffer)), "CUDA_Host") != 0 ||
                (dma && (dma->main != b || dma->single != single))) {
            return ggml_backend_tensor_copy_regions_async(b, r, n);
        }
        if (dma && dma->holds(src) && dma->use(src, r, n)) {
            return true;
        }
        if (!ggml_backend_tensor_copy_regions_async(b, r, n)) {
            return false;
        }
        const auto it = ctx.lm_union_ids.find(src);
        if (!single && (it == ctx.lm_union_ids.end() || it->second.size() < 2)) {
            return true;
        }
        for (const auto & layer : ctx.model.layers) {
            const ggml_tensor * next = nullptr;
            bool same_layout_req = true;
            if (layer.ffn_gate_exps == src) {
                next = layer.ffn_up_exps;
            } else if ((stage_any || single) && layer.ffn_gate_up_exps == src) {
                next = layer.ffn_down_exps;
                same_layout_req = false;
            } else {
                continue;
            }
            const auto ids = next ? ctx.lm_union_ids.find(next) : ctx.lm_union_ids.end();
            const bool layout_ok = next && next->buffer && next->data &&
                    next->ne[2] == src->ne[2] && next->ne[3] == 1 && next->nb[2] > 512 &&
                    ggml_backend_buffer_get_type(next->buffer) == ggml_backend_buffer_get_type(src->buffer) &&
                    (!same_layout_req || (next->type == src->type && ggml_are_same_shape(src, next) && ggml_are_same_stride(src, next)));
            if (single) {
                // the cache knows a looped layer by the weight of its first visit
                const ggml_tensor * root = next;
                while (root && root->view_src) {
                    root = root->view_src;
                }
                if (!layout_ok || same_layout_req || !ctx.moe_cache->get_experts(root)) {
                    return true;
                }
            } else if (!layout_ok || ids == ctx.lm_union_ids.end() || it->second != ids->second || !ctx.moe_cache->get_experts(next)) {
                return true;
            }
            if (!dma) {
                const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(b));
                if (!reg || strcmp(ggml_backend_reg_name(reg), "CUDA") != 0 || ggml_backend_reg_dev_count(reg) != 1) {
                    return true;
                }
                dma = std::make_unique<prompt_up>();
                dma->single = single;
                dma->init(b, std::max<size_t>(ctx.lm_pool_reserve, 128u << 20), (single ? 64u : 40u) << 20);
            }
            if (dma->main == b) {
                dma->stage(src, next, r, n);
            }
            break;
        }
        return true;
    }
};
