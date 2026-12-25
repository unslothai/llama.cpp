// SPDX-License-Identifier: AGPL-3.0-only
// included once by llama-context.cpp, after llama-context-prompt-chain.inc: the definition of llama_context::experts_at

// LLAMA_MOE_EXPERTS_AT=1 (default 0): the expert products of a prompt read the experts of the MoE cache at their slots.
//
// The scheduler gives these products one tensor dst with a place for every expert, so without this each cached expert that they need is
// copied from the cache into dst first (on the device). Here every product gets a list with the place of each expert, in units of the
// size of one expert from a common base (ggml_backend_experts_at of the CUDA backend: the same kernels, with these numbers instead of the
// expert numbers). The slots are at whole units, so dst is used from its first byte that is a whole number of units away from them:
//
//   cached expert                                       read at its slot
//   cached expert whose slot the seed of this copy      copied into dst first, before the slot is overwritten, and read there
//   gives to another expert
//   expert that the seed admits                         uploaded into its new slot and read there (else: into dst, then to the slot)
//   every other expert                                  uploaded into dst
//
// The products read the same bytes in every case. All of this is queued on the backend of the products in this order, and a later copy or
// seed is queued after them, so no slot changes before it was read.
struct llama_context::experts_at {
    using region = ggml_backend_copy_region;
    typedef bool (*fn_t)(ggml_backend_t backend, const ggml_cgraph * graph, const ggml_tensor * w, const void * base, const int32_t * place);

    static bool enabled() {
        static const bool on = [] {
            const char * env = getenv("LLAMA_MOE_EXPERTS_AT");
            return env != nullptr && atoi(env) != 0;
        }();
        return on;
    }

    static fn_t fn(ggml_backend_t b) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
        return reg != nullptr ? (fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_experts_at") : nullptr;
    }

    static void log(const llama_context & ctx) {
        const auto & in = ctx.experts_at_state;
        if (in.n_products > 0) {
            LLAMA_LOG_INFO("%s: experts at their slots: %" PRId64 " tensors, %" PRId64 " experts read in the MoE cache, %" PRId64 " copied out first, %" PRId64
                " uploaded into their slot so far (LLAMA_MOE_EXPERTS_AT=1)\n", __func__, in.n_products, in.n_read, in.n_out, in.n_into);
        }
        if (in.n_far > 0) {
            LLAMA_LOG_INFO("%s: experts at their slots: not used for %" PRId64 " tensors so far, the addresses of the MoE cache and of the compute buffer are too far apart\n",
                __func__, in.n_far);
        }
    }

    static void begin(llama_context & ctx, const ggml_cgraph * gf) {
        auto & in = ctx.experts_at_state;
        in.gf = gf;
        in.readers.clear();
    }

    static void end(llama_context & ctx) {
        auto & in = ctx.experts_at_state;
        in.gf = nullptr;
        if (in.backend != nullptr) {
            // nothing is left of it unless the computation stopped early
            fn(in.backend)(in.backend, nullptr, nullptr, nullptr, nullptr);
            in.backend = nullptr;
        }
    }

    // a graph that computes several ubatches could read dst in a later split too, which would then find it incomplete
    static bool only_here(llama_context & ctx, const ggml_tensor * dst, ggml_cgraph * graph) {
        auto & in = ctx.experts_at_state;
        if (in.gf == nullptr) {
            return false;
        }
        const auto count = [](ggml_cgraph * g, auto && f) {
            for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
                const ggml_tensor * node = ggml_graph_node(g, i);
                if (node->op == GGML_OP_MUL_MAT_ID) {
                    f(node->src[0]);
                }
            }
        };
        if (in.readers.empty()) {
            count(const_cast<ggml_cgraph *>(in.gf), [&](const ggml_tensor * w) { in.readers[w]++; });
        }
        int n = 0;
        count(graph, [&](const ggml_tensor * w) { n += w == dst; });
        const auto it = in.readers.find(dst);
        return n > 0 && it != in.readers.end() && it->second == n;
    }

    static void push(std::vector<region> & v, const ggml_tensor * src, size_t src_offset, const ggml_tensor * dst, size_t dst_offset, size_t size) {
        if (!v.empty()) {
            region & r = v.back();
            if (r.src == src && r.dst == dst && r.src_offset + r.size == src_offset && r.dst_offset + r.size == dst_offset) {
                r.size += size;
                return;
            }
        }
        v.push_back({ src, src_offset, const_cast<ggml_tensor *>(dst), dst_offset, size });
    }

    // ctx.copy_experts: the experts that the products read (used) and the copies of the cached ones as planned (regions).
    // counts: the routing for the seed of the cache with src, nullptr: no seed. false: nothing was done
    template <typename F>
    static bool copy(llama_context & ctx, ggml_backend_t b, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph,
            const std::vector<int32_t> * counts, F && upload) {
        auto & in = ctx.experts_at_state;
        const auto & used = ctx.copy_experts.used;
        const auto & hits = ctx.copy_experts.regions;
        const int64_t n_expert = src->ne[2];
        const size_t  es       = src->nb[2];
        if (hits.empty() || (int64_t) used.size() != n_expert || es % 16 != 0 || dst->nb[2] != es || dst->nb[1] != src->nb[1] || !ggml_is_contiguous(dst)) {
            return false;
        }
        const ggml_tensor * bank = hits[0].src;
        if (bank->type != src->type || bank->nb[1] != src->nb[1] || bank->nb[2] != es || bank->data == nullptr || dst->data == nullptr) {
            return false;
        }
        in.slot.assign(n_expert, -1);
        for (const auto & r : hits) {
            if (r.src != bank || r.dst != dst || r.size % es != 0 || r.src_offset % es != 0 || r.dst_offset % es != 0) {
                return false;
            }
            for (size_t k = 0; k < r.size/es; ++k) {
                in.slot[r.dst_offset/es + k] = (int32_t) (r.src_offset/es + k);
            }
        }
        const fn_t set = fn(b);
        if (set == nullptr || !only_here(ctx, dst, graph) || !set(b, graph, dst, nullptr, nullptr)) {
            return false;
        }

        // the units: places 0 .. n_place - 1 of dst and the slots, both a whole number of experts from base
        const uintptr_t a_bank  = (uintptr_t) bank->data;
        const uintptr_t a_dst   = (uintptr_t) dst->data;
        const size_t    shift   = (a_bank % es + es - a_dst % es) % es;
        const int64_t   n_place = (int64_t) ((ggml_nbytes(dst) - shift)/es);
        const uintptr_t base    = std::min(a_bank, a_dst + shift);
        const int64_t   p_bank  = (int64_t) ((a_bank - base)/es);
        const int64_t   p_dst   = (int64_t) ((a_dst + shift - base)/es);
        if ((std::max(p_bank + bank->ne[2], p_dst + n_place) + 1)*(int64_t) (es/ggml_type_size(src->type)) > INT32_MAX) {
            in.n_far++;
            return false;
        }

        // the seed: which experts get which slots. From here on there is no way back
        in.fills.clear();
        if (counts != nullptr) {
            ctx.moe_cache->seed_slots(b, src, *counts, used, in.fills);
        }
        in.into.assign(n_expert, -1);
        in.taken.clear();
        for (const auto & [e, s] : in.fills) {
            GGML_ASSERT(used[e] && in.slot[e] < 0);
            in.into[e] = s;
            in.taken.push_back(s);
        }
        std::sort(in.taken.begin(), in.taken.end());

        // the experts in dst: at the place of their number. The last one can be behind the end of dst (n_place is n_expert - 1 then), it
        // takes a free place, and there is one: a cached expert that keeps its slot, or the expert that takes the slot
        in.at.assign(n_expert, -1);
        int64_t e_far = -1;
        for (int64_t e = 0; e < n_expert; ++e) {
            if (!used[e]) {
                continue;
            }
            const bool lost = in.slot[e] >= 0 && std::binary_search(in.taken.begin(), in.taken.end(), in.slot[e]);
            if (in.slot[e] >= 0 ? !lost : in.into[e] >= 0) {
                continue;
            }
            if (e < n_place) {
                in.at[e] = (int32_t) e;
            } else {
                GGML_ASSERT(e_far < 0);
                e_far = e;
            }
        }
        if (e_far >= 0) {
            int64_t p = n_place - 1;
            while (p >= 0 && in.at[p] >= 0) {
                p--;
            }
            GGML_ASSERT(p >= 0);
            in.at[e_far] = (int32_t) p;
        }

        in.out.clear();
        in.up.clear();
        in.place.assign(n_expert, (int32_t) p_dst); // of an expert that no token uses: never read
        for (int64_t e = 0; e < n_expert; ++e) {
            if (!used[e]) {
                continue;
            }
            const int32_t s = in.slot[e] >= 0 ? in.slot[e] : in.into[e];
            if (in.at[e] >= 0) {
                in.place[e] = (int32_t) p_dst + in.at[e];
                if (s >= 0) {
                    push(in.out, bank, s*es, dst, shift + in.at[e]*es, es);
                } else {
                    push(in.up, src, e*es, dst, shift + in.at[e]*es, es);
                }
            } else {
                in.place[e] = (int32_t) p_bank + s;
                if (in.slot[e] < 0) {
                    push(in.up, src, e*es, bank, s*es, es);
                }
            }
            in.n_read += in.at[e] < 0 && in.slot[e] >= 0;
            in.n_out  += in.at[e] >= 0 && s >= 0;
            in.n_into += in.at[e] < 0 && in.slot[e] < 0;
        }
        in.n_products++;

        // one after the other: an upload can overwrite a slot that is copied out
        if (!in.out.empty()) {
            GGML_ASSERT(ggml_backend_tensor_copy_regions_async(b, in.out.data(), in.out.size()));
        }
        if (!in.up.empty()) {
            upload(in.up);
        }
        GGML_ASSERT(set(b, graph, dst, (const void *) base, in.place.data()));
        in.backend = b;
        return true;
    }
};
