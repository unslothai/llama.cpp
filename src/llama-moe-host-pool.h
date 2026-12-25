// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

// LLAMA_MOE_CPU_POOL=1 (default off): the misses of the MoE cache that the CPU computes within the graph (--moe-cache-cpu-share) run on
// the workers of the CPU expert pool (ggml-cpu-experts.h) instead of the threads of the context. The workers spin between the
// layers and split each phase of a job into fixed ranges, so the speed does not depend on --threads and there is one barrier per phase, not
// one per matmul and chunk. The pool computes plain gated experts (gate, up, SwiGLU / GeGLU, down); any other chain keeps its graph.
// LLAMA_MOE_CPU_POOL_THREADS=N: the number of workers (default: the physical cores or the CPU quota, minus one).

#include "ggml-backend.h"
#include "ggml-cpu-experts.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include "llama-impl.h"
#include "llama-cpu-limit.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

struct llama_moe_host_pool {
    llama_moe_host_pool() = default;
    llama_moe_host_pool(const llama_moe_host_pool &) = delete;
    llama_moe_host_pool & operator=(const llama_moe_host_pool &) = delete;

    ~llama_moe_host_pool() {
        if (pool == nullptr) {
            return;
        }
        ggml_cpu_expert_pool_stats st = {};
        api->get_stats(pool, &st);
        if (st.n_jobs > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: CPU expert pool: %lld jobs, %lld experts x tokens, %.1f us per job, %lld after the spin window, %d workers\n",
                (long long) st.n_jobs, (long long) st.n_experts, (double) st.t_job_us/st.n_jobs, (long long) st.n_wake, st.n_threads);
        }
        api->remove_channel(pool, channel);
        api->release(pool);
        n_active()--;
        n_partial() -= warned ? 1 : 0;
    }

    static bool enabled() {
        const char * env = getenv("LLAMA_MOE_CPU_POOL");
        return env != nullptr && atoi(env) > 0;
    }

    // true while a cache of this process has a pool and no cache has a layer that the threads of the context compute instead
    static bool active() {
        return n_active().load(std::memory_order_relaxed) > 0 && n_partial().load(std::memory_order_relaxed) == 0;
    }

    bool init(ggml_backend_reg_t cpu_reg, int64_t n_embd, int32_t n_ids_max, int32_t n_tokens_max) {
        if (!enabled() || pool != nullptr) {
            return pool != nullptr;
        }
        // the workers would need all the CPUs of a container or of an affinity mask, and share them with the thread that waits for the device
        if (getenv("LLAMA_MOE_CPU_POOL_THREADS") == nullptr && llama_moe_cpu_limited(llama_get_cpu_limits())) {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_CPU_POOL: the process can use only a part of the CPUs, the threads of the context compute the CPU share\n", __func__);
            return false;
        }
        auto api_fn = (ggml_cpu_expert_pool_api_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_cpu_expert_pool_api");
        api = api_fn ? api_fn(GGML_CPU_EXPERT_POOL_VERSION) : nullptr;
        const size_t size = ggml_cpu_expert_mb_size(n_embd, n_ids_max, n_tokens_max);
        buf.reset(api ? ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size + 64) : nullptr);
        if (!buf) {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_CPU_POOL: no CPU expert pool, the threads of the context compute the CPU share\n", __func__);
            return false;
        }
        mb = (char *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(buf.get()), 64);
        memset(mb, 0, size);
        const char * env = getenv("LLAMA_MOE_CPU_POOL_THREADS");
        pool    = api->acquire(env ? atoi(env) : 0);
        channel = pool ? api->add_channel(pool, mb, size, n_embd, n_ids_max, n_tokens_max) : -1;
        if (channel < 0) {
            if (pool != nullptr) {
                api->release(pool);
                pool = nullptr;
            }
            LLAMA_LOG_WARN("%s: LLAMA_MOE_CPU_POOL: no free channel in the CPU expert pool, the threads of the context compute the CPU share\n", __func__);
            return false;
        }
        this->n_embd = n_embd;
        off_ids = ggml_cpu_expert_mb_ids(n_embd, n_ids_max, n_tokens_max);
        off_x   = ggml_cpu_expert_mb_x  (n_embd, n_ids_max, n_tokens_max);
        off_y   = ggml_cpu_expert_mb_y  (n_embd, n_ids_max, n_tokens_max);
        n_active()++;
        LLAMA_LOG_INFO("%s: LLAMA_MOE_CPU_POOL=1: the CPU expert pool computes the CPU share of the lookups within the graph\n", __func__);
        return true;
    }

    // the layer in the pool for the graph of a host part, -1 if the graph is not exactly gate, up, GLU, down of the experts in ids
    int32_t add(const ggml_cgraph * graph, const ggml_tensor * out, const ggml_tensor * ids, const ggml_tensor * input) {
        if (pool == nullptr) {
            return -1;
        }
        ggml_cpu_expert_layer l = {};
        if (!match(graph, out, ids, input, l)) {
            warn("other operations than gate, up, GLU, down");
            return -1;
        }
        const ggml_tensor * key = l.down;
        for (const auto & [w, handle] : handles) {
            if (w == key) {
                return handle;
            }
        }
        const int32_t res = api->add_layer(pool, channel, &l);
        if (res < 0) {
            warn("the types or shapes of the experts");
        }
        handles.emplace_back(key, res);
        return res;
    }

    // blocks until the workers have computed the experts in ids (those >= 0) for x, their rows are written to y
    void compute(int32_t layer, int32_t n_tokens, int32_t n_ids, const int32_t * ids, const float * x, float * y) {
        memcpy(mb + off_ids, ids, sizeof(int32_t)*n_ids*n_tokens);
        memcpy(mb + off_x,   x,   sizeof(float)*n_embd*n_tokens);
        const int32_t job[3] = { layer, n_tokens, n_ids };
        memcpy(mb + GGML_CPU_EXPERT_MB_LAYER, job, sizeof(job));

        api->kick(pool);
        seq++;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *(volatile int64_t *) (mb + GGML_CPU_EXPERT_MB_REQ_SEQ) = seq;
        while (*(const volatile int64_t *) (mb + GGML_CPU_EXPERT_MB_DONE_SEQ) < seq) {
            relax();
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);

        const float * rows = (const float *) (mb + off_y);
        for (int64_t i = 0; i < (int64_t) n_ids*n_tokens; ++i) {
            if (ids[i] >= 0) {
                memcpy(y + i*n_embd, rows + i*n_embd, sizeof(float)*n_embd);
            }
        }
    }

    static bool match(const ggml_cgraph * graph, const ggml_tensor * out, const ggml_tensor * ids, const ggml_tensor * input, ggml_cpu_expert_layer & l) {
        // the operations of the graph, without views
        int n_mm  = 0;
        int n_glu = 0;
        for (int i = 0; i < ggml_graph_n_nodes(const_cast<ggml_cgraph *>(graph)); ++i) {
            const ggml_tensor * t = ggml_graph_node(const_cast<ggml_cgraph *>(graph), i);
            switch (t->op) {
                case GGML_OP_NONE: case GGML_OP_VIEW: case GGML_OP_RESHAPE: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE: break;
                case GGML_OP_MUL_MAT_ID: n_mm++;  break;
                case GGML_OP_GLU:        n_glu++; break;
                default: return false;
            }
        }
        const ggml_tensor * glu = out->op == GGML_OP_MUL_MAT_ID ? out->src[1] : nullptr;
        if (n_glu != 1 || glu == nullptr || glu->op != GGML_OP_GLU || glu->src[0] == nullptr || glu->src[1] == nullptr) {
            return false;
        }
        const enum ggml_glu_op op = ggml_get_glu_op(glu);
        if (op != GGML_GLU_OP_SWIGLU && op != GGML_GLU_OP_GEGLU) {
            return false;
        }
        // op_params: the op, then swapped halves and limits, which the pool does not have
        for (size_t i = 1; i < sizeof(glu->op_params)/sizeof(glu->op_params[0]); ++i) {
            if (glu->op_params[i] != 0) {
                return false;
            }
        }
        const ggml_tensor * a = glu->src[0];
        const ggml_tensor * b = glu->src[1];
        const auto is_mm = [&](const ggml_tensor * t) {
            return t != nullptr && t->op == GGML_OP_MUL_MAT_ID && t->src[2] != nullptr && t->src[2]->data == ids->data && plain(t->src[0]) &&
                (t == out || (t->src[1]->data == input->data && t->src[1]->type == GGML_TYPE_F32 && t->src[1]->ne[1] == 1));
        };
        l.down   = out->src[0];
        l.glu_op = op;
        if (!is_mm(out)) {
            return false;
        }
        if (n_mm == 3 && is_mm(a) && is_mm(b)) {
            l.gate = a->src[0];
            l.up   = b->src[0];
            return true;
        }
        // merged gate and up: two views of one matmul, the gate rows first
        if (n_mm == 2 && a->op == GGML_OP_VIEW && b->op == GGML_OP_VIEW && a->src[0] == b->src[0] && is_mm(a->src[0]) &&
                2*a->ne[0] == a->src[0]->ne[0] && a->view_offs == 0 && b->view_offs == a->ne[0]*sizeof(float)) {
            l.gate_up = a->src[0]->src[0];
            return true;
        }
        return false;
    }

  private:
    // experts in host memory with the layout of their type
    static bool plain(const ggml_tensor * w) {
        const ggml_backend_buffer_t b = w->view_src ? w->view_src->buffer : w->buffer;
        return w->data != nullptr && w->extra == nullptr && (b == nullptr || ggml_backend_buffer_is_host(b));
    }

    static void relax() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        _mm_pause();
#elif defined(__aarch64__) && !defined(_MSC_VER)
        __asm__ __volatile__("yield" ::: "memory");
#endif
    }

    void warn(const char * why) {
        if (!warned) {
            warned = true;
            n_partial()++;
            LLAMA_LOG_WARN("llama_moe_cache: LLAMA_MOE_CPU_POOL: the threads of the context compute the CPU share of some layers (%s)\n", why);
        }
    }

    static std::atomic<int32_t> & n_active() {
        static std::atomic<int32_t> n{0};
        return n;
    }

    // pools that refused a layer
    static std::atomic<int32_t> & n_partial() {
        static std::atomic<int32_t> n{0};
        return n;
    }

    const ggml_cpu_expert_pool_i * api = nullptr;
    ggml_cpu_expert_pool * pool = nullptr;
    int32_t channel = -1;
    ggml_backend_buffer_ptr buf;
    char *  mb      = nullptr;
    int64_t seq     = 0;
    int64_t n_embd  = 0;
    size_t  off_ids = 0;
    size_t  off_x   = 0;
    size_t  off_y   = 0;
    bool    warned  = false;
    std::vector<std::pair<const ggml_tensor *, int32_t>> handles; // by down experts
};
