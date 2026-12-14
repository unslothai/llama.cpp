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

    ~prompt_up() {
        if (queue) {
            // Includes the wait for the last read on main, or an unconsumed upload.
            ggml_backend_synchronize(queue.get());
        }
        if (consumed) {
            LLAMA_LOG_INFO("%s: routed prompt up used %.2f MiB, buffer %.2f MiB\n",
                    __func__, consumed/1048576.0, ggml_nbytes(scratch)/1048576.0);
        }
    }

    void release() {
        ggml_backend_event_record(released.get(), main);
        ggml_backend_event_wait(queue.get(), released.get());
    }

    void init(ggml_backend_t b, size_t reserve) {
        const auto dev = ggml_backend_get_device(b);
        size_t avail = 0, total = 0;
        ggml_backend_dev_memory(dev, &avail, &total);
        // After graph allocation, never borrow the backend pool allowance.
        if (avail <= reserve || avail - reserve < (16u << 20)) {
            return;
        }
        const size_t cap = std::min<size_t>(40u << 20, (avail - reserve) >> 20 << 20);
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
        for (size_t i = 0; i < n && off < cap; ++i) {
            const auto & r = regions[i];
            if (r.src == gate && r.size) {
                const size_t len = std::min(r.size, cap - off);
                batch.push_back({ up, r.src_offset, scratch, off, len });
                spans.emplace_back(r.src_offset, len);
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
        auto & dma = ctx.up_dma;
        if (!enabled || !n || !ctx.moe_cache || !ctx.lm_merged_active || !ctx.lm_sync_mode ||
                ctx.model.arch != LLM_ARCH_QWEN4EXP || ctx.model.n_devices() != 1 ||
                ctx.backends.size() != 2 || ctx.backends.front().get() != b ||
                src->ne[0] != 2048 || src->ne[1] != 512 ||
                src->ne[2] != 256 || src->ne[3] != 1 ||
                (src->type != GGML_TYPE_Q4_K && src->type != GGML_TYPE_Q5_K) ||
                !src->buffer || strcmp(ggml_backend_buft_name(ggml_backend_buffer_get_type(src->buffer)), "CUDA_Host") != 0 ||
                (dma && dma->main != b)) {
            return ggml_backend_tensor_copy_regions_async(b, r, n);
        }
        if (dma && dma->pending == src && dma->use(src, r, n)) {
            return true;
        }
        if (!ggml_backend_tensor_copy_regions_async(b, r, n)) {
            return false;
        }
        const auto it = ctx.lm_union_ids.find(src);
        if (it == ctx.lm_union_ids.end() || it->second.size() < 2) {
            return true;
        }
        for (const auto & layer : ctx.model.layers) {
            if (layer.ffn_gate_exps != src) {
                continue;
            }
            const auto * up = layer.ffn_up_exps;
            const auto ids = ctx.lm_union_ids.find(up);
            if (!up || !up->buffer || up->type != src->type || !ggml_are_same_shape(src, up) ||
                    !ggml_are_same_stride(src, up) || !up->data ||
                    ggml_backend_buffer_get_type(up->buffer) != ggml_backend_buffer_get_type(src->buffer) ||
                    ids == ctx.lm_union_ids.end() || it->second != ids->second || !ctx.moe_cache->get_experts(up)) {
                return true;
            }
            if (!dma) {
                const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(b));
                if (!reg || strcmp(ggml_backend_reg_name(reg), "CUDA") != 0 || ggml_backend_reg_dev_count(reg) != 1) {
                    return true;
                }
                dma = std::make_unique<prompt_up>();
                dma->init(b, std::max<size_t>(ctx.lm_pool_reserve, 128u << 20));
            }
            if (dma->main == b) {
                dma->stage(src, up, r, n);
            }
            break;
        }
        return true;
    }
};
