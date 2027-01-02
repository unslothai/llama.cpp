// SPDX-License-Identifier: AGPL-3.0-only
// CPU expert pool (ggml-cpu-experts.h): the pool's outputs vs the CPU backend's MUL_MAT_ID + GLU + MUL_MAT_ID graph, bit for bit,
// for several weight types, GLUs, gate/up layouts, token counts and CPU slot masks. The mailbox is plain host memory and this
// thread plays the device.
//
//   test-cpu-expert-pool            correctness (exit code 0 = every case is bit-identical)
//   test-cpu-expert-pool bench [T [TYPE]]  latency of one job (2048 x 512 experts of TYPE, default q4_K, 1 token), pool vs the CPU backend graph

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu-experts.h"

#if defined(_MSC_VER)
#include <malloc.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

// the device side of the mailbox: release store / acquire load of the int64 sequence words (MSVC has no __atomic builtins)
static int64_t seq_load_acquire(const char * at) {
#if defined(_MSC_VER) && !defined(__clang__)
    const int64_t v = *(const volatile int64_t *) at;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
#else
    return __atomic_load_n((const int64_t *) at, __ATOMIC_ACQUIRE);
#endif
}

static void seq_store_release(char * at, int64_t v) {
#if defined(_MSC_VER) && !defined(__clang__)
    std::atomic_thread_fence(std::memory_order_release);
    *(volatile int64_t *) at = v;
#else
    __atomic_store_n((int64_t *) at, v, __ATOMIC_RELEASE);
#endif
}

static const ggml_cpu_expert_pool_i * get_api(ggml_backend_dev_t cpu) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(cpu);
    auto fn = (ggml_cpu_expert_pool_api_t) ggml_backend_reg_get_proc_address(reg, "ggml_cpu_expert_pool_api");
    return fn ? fn(GGML_CPU_EXPERT_POOL_VERSION) : nullptr;
}

static int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct expert_set {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * gate = nullptr, * up = nullptr, * gate_up = nullptr, * down = nullptr;
    ~expert_set() {
        if (buf) { ggml_backend_buffer_free(buf); }
        if (ctx) { ggml_free(ctx); }
    }
};

static void fill_quant(ggml_tensor * t, std::mt19937 & rng) {
    const int64_t n_per_row = t->ne[0];
    const int64_t nrows     = t->ne[1]*t->ne[2];
    std::vector<float> f(n_per_row*nrows);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (auto & v : f) { v = nd(rng); }
    std::vector<char> q(ggml_nbytes(t));
    if (t->type == GGML_TYPE_F32) {
        memcpy(q.data(), f.data(), q.size());
    } else {
        const std::vector<float> imatrix(ggml_quantize_requires_imatrix(t->type) ? n_per_row : 0, 1.0f);
        ggml_quantize_chunk(t->type, f.data(), q.data(), 0, nrows, n_per_row, imatrix.empty() ? nullptr : imatrix.data());
    }
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

static void make_experts(expert_set & es, ggml_backend_t be, ggml_type tgu, ggml_type td, int64_t n_embd, int64_t n_ff, int64_t n_expert, bool fused, std::mt19937 & rng) {
    ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
    es.ctx = ggml_init(ip);
    if (fused) {
        es.gate_up = ggml_new_tensor_3d(es.ctx, tgu, n_embd, 2*n_ff, n_expert);
    } else {
        es.gate = ggml_new_tensor_3d(es.ctx, tgu, n_embd, n_ff, n_expert);
        es.up   = ggml_new_tensor_3d(es.ctx, tgu, n_embd, n_ff, n_expert);
    }
    es.down = ggml_new_tensor_3d(es.ctx, td, n_ff, n_embd, n_expert);
    es.buf = ggml_backend_alloc_ctx_tensors(es.ctx, be);
    for (ggml_tensor * t : { es.gate, es.up, es.gate_up, es.down }) {
        if (t) { fill_quant(t, rng); }
    }
}

// reference: the CPU backend graph [n_embd, n_ids, n_tokens] for all slots (ids -1 give zero rows)
static std::vector<float> reference(ggml_backend_t be, const expert_set & es, int glu, const std::vector<float> & x, const std::vector<int32_t> & ids,
        int64_t n_embd, int n_ids, int n_tokens, int n_threads, double * t_us = nullptr, int reps = 1) {
    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tokens);
    ggml_tensor * sel = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids, n_tokens);
    ggml_tensor * g, * u;
    if (es.gate_up) {
        ggml_tensor * gu = ggml_mul_mat_id(ctx, es.gate_up, cur, sel);
        const int64_t n_ff = gu->ne[0]/2;
        g = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
        u = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], n_ff*gu->nb[0]);
    } else {
        u = ggml_mul_mat_id(ctx, es.up, cur, sel);
        g = ggml_mul_mat_id(ctx, es.gate, cur, sel);
    }
    ggml_tensor * a = glu == GGML_GLU_OP_GEGLU ? ggml_geglu_split(ctx, g, u) : ggml_swiglu_split(ctx, g, u);
    ggml_tensor * out = ggml_mul_mat_id(ctx, es.down, a, sel);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(cur, x.data(), 0, ggml_nbytes(cur));
    ggml_backend_tensor_set(sel, ids.data(), 0, ggml_nbytes(sel));
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_set_n_threads");
    set_n_threads(be, n_threads);
    ggml_backend_graph_compute(be, gf);
    if (t_us) {
        const int64_t t0 = now_ns();
        for (int r = 0; r < reps; ++r) {
            ggml_backend_graph_compute(be, gf);
        }
        *t_us = (now_ns() - t0)/1e3/reps;
    }
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

struct mailbox {
    char * mb = nullptr;
    size_t size = 0;
    int64_t n_embd; int n_ids_max, n_tok_max;
    int64_t seq = 0;
    mailbox(int64_t n_embd, int n_ids_max, int n_tok_max) : n_embd(n_embd), n_ids_max(n_ids_max), n_tok_max(n_tok_max) {
        size = ggml_cpu_expert_mb_size(n_embd, n_ids_max, n_tok_max);
#if defined(_MSC_VER)
        mb = (char *) _aligned_malloc((size + 63) & ~(size_t) 63, 64); // MSVC has no C11 aligned_alloc
#else
        mb = (char *) aligned_alloc(64, (size + 63) & ~(size_t) 63);
#endif
        memset(mb, 0, size);
    }
#if defined(_MSC_VER)
    ~mailbox() { _aligned_free(mb); }
#else
    ~mailbox() { free(mb); }
#endif
    // play the device: write the job and raise req_seq
    void submit(int layer, int n_tokens, int n_ids, const float * x, const int32_t * cpu_ids) {
        memcpy(mb + ggml_cpu_expert_mb_ids(n_embd, n_ids_max, n_tok_max), cpu_ids, sizeof(int32_t)*n_ids*n_tokens);
        memcpy(mb + ggml_cpu_expert_mb_x(n_embd, n_ids_max, n_tok_max), x, sizeof(float)*n_embd*n_tokens);
        *(int32_t *) (mb + GGML_CPU_EXPERT_MB_LAYER)    = layer;
        *(int32_t *) (mb + GGML_CPU_EXPERT_MB_N_TOKENS) = n_tokens;
        *(int32_t *) (mb + GGML_CPU_EXPERT_MB_N_IDS)    = n_ids;
        seq_store_release(mb + GGML_CPU_EXPERT_MB_REQ_SEQ, ++seq);
    }
    void run(int layer, int n_tokens, int n_ids, const float * x, const int32_t * cpu_ids) {
        submit(layer, n_tokens, n_ids, x, cpu_ids);
        while (seq_load_acquire(mb + GGML_CPU_EXPERT_MB_DONE_SEQ) != seq) {
        }
    }
    const float * y() const { return (const float *) (mb + ggml_cpu_expert_mb_y(n_embd, n_ids_max, n_tok_max)); }
};

static int test_correctness(ggml_backend_t be, const ggml_cpu_expert_pool_i * api) {
    struct tcase { ggml_type tgu, td; bool fused; int glu; };
    const tcase cases[] = {
        { GGML_TYPE_Q4_K,    GGML_TYPE_Q6_K,   false, GGML_GLU_OP_SWIGLU },
        { GGML_TYPE_Q4_K,    GGML_TYPE_Q5_K,   true,  GGML_GLU_OP_SWIGLU },
        { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS, false, GGML_GLU_OP_SWIGLU },
        { GGML_TYPE_IQ3_S,   GGML_TYPE_Q4_K,   false, GGML_GLU_OP_SWIGLU },
        { GGML_TYPE_Q5_K,    GGML_TYPE_Q5_K,   false, GGML_GLU_OP_SWIGLU },
        { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, false, GGML_GLU_OP_SWIGLU },
        { GGML_TYPE_Q8_0,    GGML_TYPE_Q8_0,   false, GGML_GLU_OP_GEGLU  },
        { GGML_TYPE_Q5_1,    GGML_TYPE_Q4_0,   true,  GGML_GLU_OP_GEGLU  },
        { GGML_TYPE_MXFP4,   GGML_TYPE_MXFP4,  false, GGML_GLU_OP_SWIGLU },
        { GGML_TYPE_F16,     GGML_TYPE_F32,    false, GGML_GLU_OP_SWIGLU },
    };
    const int64_t n_embd = 512, n_ff = 256, n_expert = 16;
    const int n_ids = 8, n_tok_max = 4;
    std::mt19937 rng(42);
    int n_fail = 0, n_run = 0;

    ggml_cpu_expert_pool * pool = api->acquire(0);
    mailbox mb(n_embd, n_ids, n_tok_max);
    const int ch = api->add_channel(pool, mb.mb, mb.size, n_embd, n_ids, n_tok_max);
    if (ch < 0) { printf("add_channel failed\n"); return 1; }

    std::vector<expert_set> sets(sizeof(cases)/sizeof(cases[0]));
    std::vector<int> layers;
    for (size_t ic = 0; ic < sets.size(); ++ic) {
        const tcase & c = cases[ic];
        make_experts(sets[ic], be, c.tgu, c.td, n_embd, n_ff, n_expert, c.fused, rng);
        ggml_cpu_expert_layer l = { sets[ic].gate, sets[ic].up, sets[ic].gate_up, sets[ic].down, c.glu };
        layers.push_back(api->add_layer(pool, ch, &l));
        if (layers.back() < 0) { printf("add_layer %zu failed\n", ic); return 1; }
    }
    api->kick(pool);

    for (size_t ic = 0; ic < sets.size(); ++ic) {
        const tcase & c = cases[ic];
        for (int n_tokens : { 1, 2, 4 }) {
            for (int mask_kind = 0; mask_kind < 3; ++mask_kind) {
                std::vector<float> x(n_embd*n_tokens);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                for (auto & v : x) { v = nd(rng); }
                std::vector<int32_t> ids(n_ids*n_tokens), cpu(n_ids*n_tokens);
                for (int t = 0; t < n_tokens; ++t) {
                    // distinct experts per token, tokens share some
                    std::vector<int32_t> perm(n_expert);
                    for (int e = 0; e < n_expert; ++e) { perm[e] = e; }
                    std::shuffle(perm.begin(), perm.end(), rng);
                    for (int k = 0; k < n_ids; ++k) {
                        ids[t*n_ids + k] = perm[k];
                        const bool on_cpu = mask_kind == 0 ? true : mask_kind == 1 ? (k % 3 == 1) : (rng() % 4 == 0);
                        cpu[t*n_ids + k] = on_cpu ? perm[k] : -1;
                    }
                }
                const std::vector<float> ref = reference(be, sets[ic], c.glu, x, ids, n_embd, n_ids, n_tokens, 4);
                mb.run(layers[ic], n_tokens, n_ids, x.data(), cpu.data());
                int n_bad = 0; double max_diff = 0.0; int n_slots = 0;
                for (int i = 0; i < n_ids*n_tokens; ++i) {
                    if (cpu[i] < 0) { continue; }
                    n_slots++;
                    const float * a = ref.data() + (size_t) i*n_embd;
                    const float * b = mb.y() + (size_t) i*n_embd;
                    if (memcmp(a, b, sizeof(float)*n_embd) != 0) {
                        n_bad++;
                        for (int64_t r = 0; r < n_embd; ++r) { max_diff = std::max(max_diff, (double) std::fabs(a[r] - b[r])); }
                    }
                }
                n_run++;
                if (n_bad > 0) {
                    n_fail++;
                    printf("FAIL %s/%s fused=%d glu=%d tokens=%d mask=%d: %d of %d slots differ, max diff %g\n", ggml_type_name(c.tgu), ggml_type_name(c.td),
                        c.fused, c.glu, n_tokens, mask_kind, n_bad, n_slots, max_diff);
                }
            }
        }
    }
    // Two outstanding requests with different sequence numbers, on the same pool.
    mailbox other(n_embd, n_ids, n_tok_max);
    const int ch2 = api->add_channel(pool, other.mb, other.size, n_embd, n_ids, n_tok_max);
    ggml_cpu_expert_layer layer = { sets[0].gate, sets[0].up, nullptr, sets[0].down, cases[0].glu };
    const int second = api->add_layer(pool, ch2, &layer);
    if (ch2 < 0 || second < 0) { fprintf(stderr, "second channel setup failed\n"); abort(); }
    api->kick(pool);
    const int32_t id = 0;
    std::vector<float> x(n_embd, 0.25f);
    for (int i = 0; i < 128; ++i) {
        x[0] = float(i);
        mb.submit(layers[0], 1, 1, x.data(), &id);
        other.submit(second, 1, 1, x.data(), &id);
        const int64_t deadline = now_ns() + 5000000000LL;
        while (seq_load_acquire(mb.mb + GGML_CPU_EXPERT_MB_DONE_SEQ) != mb.seq ||
               seq_load_acquire(other.mb + GGML_CPU_EXPERT_MB_DONE_SEQ) != other.seq) {
            if (now_ns() > deadline) { fprintf(stderr, "missing expert pool completion at pair %d\n", i); abort(); }
        }
        if (memcmp(mb.y(), other.y(), n_embd*sizeof(float)) != 0) {
            fprintf(stderr, "expert pool channel mismatch at pair %d\n", i);
            n_fail++;
        }
        n_run++;
    }
    // The channel being removed is idle. The other one may be in either phase.
    mb.submit(layers[0], 1, 1, x.data(), &id);
    api->remove_channel(pool, ch2);
    const int64_t deadline = now_ns() + 5000000000LL;
    while (seq_load_acquire(mb.mb + GGML_CPU_EXPERT_MB_DONE_SEQ) != mb.seq) {
        if (now_ns() > deadline) { fprintf(stderr, "lost job during channel removal\n"); abort(); }
    }
    if (memcmp(mb.y(), other.y(), n_embd*sizeof(float)) != 0) {
        fprintf(stderr, "expert pool output changed during channel removal\n");
        n_fail++;
    }
    n_run++;
    ggml_cpu_expert_pool_stats st;
    api->get_stats(pool, &st);
    printf("%d of %d cases bit-identical (pool: %d workers, %lld jobs, %lld expert-tokens)\n", n_run - n_fail, n_run, st.n_threads, (long long) st.n_jobs, (long long) st.n_experts);
    api->remove_channel(pool, ch);
    api->release(pool);
    return n_fail == 0 ? 0 : 1;
}

static int bench(ggml_backend_t be, const ggml_cpu_expert_pool_i * api, int n_threads, ggml_type type) {
    const int64_t n_embd = 2048, n_ff = 512, n_expert = 64;
    const int n_ids = 8;
    std::mt19937 rng(1);
    expert_set es;
    make_experts(es, be, type, type, n_embd, n_ff, n_expert, false, rng);
    ggml_cpu_expert_pool * pool = api->acquire(n_threads);
    mailbox mb(n_embd, n_ids, 1);
    const int ch = api->add_channel(pool, mb.mb, mb.size, n_embd, n_ids, 1);
    ggml_cpu_expert_layer l = { es.gate, es.up, nullptr, es.down, GGML_GLU_OP_SWIGLU };
    const int layer = api->add_layer(pool, ch, &l);
    api->kick(pool);
    ggml_cpu_expert_pool_stats st;
    api->get_stats(pool, &st);
    std::vector<float> x(n_embd, 0.1f);
    for (int n_cpu : { 1, 2, 4, 8 }) {
        std::vector<int32_t> ids(n_ids), cpu(n_ids, -1);
        const int reps = 400;
        int64_t t_pool = 0, t_warm = 0;
        for (int r = 0; r < reps; ++r) {
            // rotate experts so the weights come from memory, not the cache
            for (int k = 0; k < n_ids; ++k) { ids[k] = (r*n_ids + k) % n_expert; cpu[k] = k < n_cpu ? ids[k] : -1; }
            api->kick(pool);
            const int64_t t0 = now_ns();
            mb.run(layer, 1, n_ids, x.data(), cpu.data());
            t_pool += now_ns() - t0;
        }
        for (int r = 0; r < reps; ++r) {
            // the same experts every time, as the reference graph below
            for (int k = 0; k < n_ids; ++k) { cpu[k] = k < n_cpu ? k : -1; }
            api->kick(pool);
            const int64_t t0 = now_ns();
            mb.run(layer, 1, n_ids, x.data(), cpu.data());
            t_warm += now_ns() - t0;
        }
        std::vector<int32_t> sel(n_ids);
        for (int k = 0; k < n_ids; ++k) { sel[k] = k < n_cpu ? k : -1; }
        double t_ref = 0.0;
        reference(be, es, GGML_GLU_OP_SWIGLU, x, sel, n_embd, n_ids, 1, st.n_threads, &t_ref, 100);
        const double mb_expert = (double) (3*ggml_row_size(type, n_embd)*n_ff)/1e6;
        printf("bench %d CPU experts (%.2f MB each): pool %.1f us (%.1f GB/s) cold, %.1f us warm, CPU backend graph %.1f us warm, %d threads\n", n_cpu, mb_expert,
            t_pool/1e3/reps, n_cpu*mb_expert*1e3/(t_pool/1e3/reps), t_warm/1e3/reps, t_ref, st.n_threads);
    }
    api->remove_channel(pool, ch);
    api->release(pool);
    return 0;
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu) { printf("no CPU device\n"); return 1; }
    const ggml_cpu_expert_pool_i * api = get_api(cpu);
    if (!api) { printf("the CPU backend has no expert pool\n"); return 1; }
    ggml_backend_t be = ggml_backend_dev_init(cpu, nullptr);
    int rc;
    if (argc > 1 && strcmp(argv[1], "bench") == 0) {
        ggml_type type = GGML_TYPE_Q4_K;
        for (int i = 0; argc > 3 && i < GGML_TYPE_COUNT; ++i) {
            const char * name = ggml_type_name((ggml_type) i);
            if (name != nullptr && strcmp(name, argv[3]) == 0) {
                type = (ggml_type) i;
            }
        }
        rc = bench(be, api, argc > 2 ? atoi(argv[2]) : 0, type);
    } else {
        rc = test_correctness(be, api);
    }
    ggml_backend_free(be);
    return rc;
}
