// SPDX-License-Identifier: AGPL-3.0-only
// CPU expert pool (ggml-cpu-experts.h): the pool's outputs vs the CPU backend's MUL_MAT_ID + GLU + MUL_MAT_ID graph, bit for bit,
// for several weight types, GLUs, gate/up layouts, token counts and CPU slot masks. The mailbox is plain host memory and this
// thread plays the device.
//
//   test-cpu-expert-pool            correctness (exit code 0 = every case is bit-identical), with 1, 2, 3 and the default worker count;
//                                   clamped SwiGLU (ggml_swiglu_clamp, DeepSeek-V4) cases must also differ from the unclamped graph
//   test-cpu-expert-pool bench [T] [E]  latency of one job (2048 x 512 Q4_K experts, the Qwen4-35B-A3B shape, 1 token), pool vs the
//                                       CPU backend graph; E experts in the ring (default 64 = 113 MB, which a large L3 holds: pass 512
//                                       or more so that the weights come from DRAM)
//   test-cpu-expert-pool plan       the GGML_CPU_EXPERT_PLAN worker count on mock topologies (also run by the correctness mode)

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
        ggml_quantize_chunk(t->type, f.data(), q.data(), 0, nrows, n_per_row, nullptr);
    }
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

static void make_experts(expert_set & es, ggml_backend_t be, ggml_type tgu, ggml_type td, int64_t n_embd, int64_t n_ff, int64_t n_expert, bool fused, std::mt19937 & rng,
        bool ungated = false) {
    ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
    es.ctx = ggml_init(ip);
    if (ungated) {
        es.up = ggml_new_tensor_3d(es.ctx, tgu, n_embd, n_ff, n_expert);
    } else if (fused) {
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
        int64_t n_embd, int n_ids, int n_tokens, int n_threads, double * t_us = nullptr, int reps = 1, float lim = 0.0f) {
    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tokens);
    ggml_tensor * sel = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids, n_tokens);
    ggml_tensor * g = nullptr, * u = nullptr, * a = nullptr;
    if (glu == GGML_CPU_EXPERT_ACT_RELU_SQR) {
        // build_moe_ffn with LLM_FFN_RELU_SQR: build_relu_clamp (scale, tanh, scale when the limit is set), relu, sqr
        u = ggml_mul_mat_id(ctx, es.up, cur, sel);
        if (lim > 0.0f) {
            u = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, u, 1.0f/lim)), lim);
        }
        a = ggml_sqr(ctx, ggml_relu(ctx, u));
    } else if (es.gate_up) {
        ggml_tensor * gu = ggml_mul_mat_id(ctx, es.gate_up, cur, sel);
        const int64_t n_ff = gu->ne[0]/2;
        g = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
        u = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], n_ff*gu->nb[0]);
    } else {
        u = ggml_mul_mat_id(ctx, es.up, cur, sel);
        g = ggml_mul_mat_id(ctx, es.gate, cur, sel);
    }
    if (a == nullptr) {
        // GGML_GLU_OP_SWIGLU_CLAMP: build_moe_ffn of DeepSeek-V4 and the other ggml_swiglu_clamp archs
        a = glu == GGML_GLU_OP_GEGLU ? ggml_geglu_split(ctx, g, u) : glu == GGML_GLU_OP_SWIGLU_CLAMP ? ggml_swiglu_clamp(ctx, g, u, lim) : ggml_swiglu_split(ctx, g, u);
    }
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
    // play the device: write the job, raise req_seq, wait for done_seq
    void run(int layer, int n_tokens, int n_ids, const float * x, const int32_t * cpu_ids) {
        memcpy(mb + ggml_cpu_expert_mb_ids(n_embd, n_ids_max, n_tok_max), cpu_ids, sizeof(int32_t)*n_ids*n_tokens);
        memcpy(mb + ggml_cpu_expert_mb_x(n_embd, n_ids_max, n_tok_max), x, sizeof(float)*n_embd*n_tokens);
        *(int32_t *) (mb + GGML_CPU_EXPERT_MB_LAYER)    = layer;
        *(int32_t *) (mb + GGML_CPU_EXPERT_MB_N_TOKENS) = n_tokens;
        *(int32_t *) (mb + GGML_CPU_EXPERT_MB_N_IDS)    = n_ids;
        seq_store_release(mb + GGML_CPU_EXPERT_MB_REQ_SEQ, ++seq);
        while (seq_load_acquire(mb + GGML_CPU_EXPERT_MB_DONE_SEQ) != seq) {
        }
    }
    const float * y() const { return (const float *) (mb + ggml_cpu_expert_mb_y(n_embd, n_ids_max, n_tok_max)); }
};

// GGML_CPU_EXPERT_PLAN: the default worker count (ggml_cpu_expert_plan_workers) on mock topologies
static int test_plan() {
    struct pcase { const char * what; int host_cores; double quota; int want; };
    const pcase cases[] = {
        { "8 cores",                          8,   0.0,  7 },
        { "16 cores / 32 threads",           16,   0.0, 15 },
        { "1 x 30 cores, quota 30.7",        30,  30.7, 28 },
        { "2 x 64 cores, quota 30.7",        64,  30.7, 28 },
        { "2 x 64 cores, no quota",          64,   0.0, 32 },
        { "2 x 48 cores, no quota",          48,   0.0, 32 },
        { "1 x 33 cores, no quota",          33,   0.0, 32 },
        { "8 cores, quota 4",                 8,   4.0,  2 },
        { "8 cores, quota 2.5",               8,   2.5,  1 },
        { "1 core",                           1,   0.0,  1 },
        { "2 cores, quota 64",                2,  64.0,  1 },
        { "topology not known (0 cores)",     0,   0.0,  1 },
    };
    int n_fail = 0, n_run = 0;
    for (const pcase & c : cases) {
        const int got = ggml_cpu_expert_plan_workers(c.host_cores, c.quota, GGML_CPU_EXPERT_PLAN_CAP);
        n_run++;
        if (got != c.want) {
            n_fail++;
            printf("FAIL plan %s: %d workers, want %d\n", c.what, got, c.want);
        }
    }
    printf("plan: %d of %d topologies give the expected worker count\n", n_run - n_fail, n_run);
    return n_fail == 0 ? 0 : 1;
}

static int test_correctness(ggml_backend_t be, const ggml_cpu_expert_pool_i * api, int n_workers) {
    struct tcase { ggml_type tgu, td; bool fused; int glu; float lim = 0.0f; };
    const tcase cases[] = {
        { GGML_TYPE_Q4_K,    GGML_TYPE_Q6_K,   false, GGML_GLU_OP_SWIGLU },
        { GGML_TYPE_Q4_K,    GGML_TYPE_Q5_K,   true,  GGML_GLU_OP_SWIGLU },
        { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS, false, GGML_GLU_OP_SWIGLU },
        { GGML_TYPE_IQ3_S,   GGML_TYPE_Q4_K,   false, GGML_GLU_OP_SWIGLU },
        { GGML_TYPE_Q8_0,    GGML_TYPE_Q8_0,   false, GGML_GLU_OP_GEGLU  },
        { GGML_TYPE_Q5_1,    GGML_TYPE_Q4_0,   true,  GGML_GLU_OP_GEGLU  },
        { GGML_TYPE_MXFP4,   GGML_TYPE_MXFP4,  false, GGML_GLU_OP_SWIGLU },
        { GGML_TYPE_F16,     GGML_TYPE_F32,    false, GGML_GLU_OP_SWIGLU },
        // ungated relu^2 experts (NemoChonk), with and without the tanh clamp of relu_clamp = 16
        { GGML_TYPE_Q4_K,    GGML_TYPE_Q6_K,   false, GGML_CPU_EXPERT_ACT_RELU_SQR, 16.0f },
        { GGML_TYPE_Q8_0,    GGML_TYPE_Q5_K,   false, GGML_CPU_EXPERT_ACT_RELU_SQR, 0.0f },
        // clamped SwiGLU (DeepSeek-V4.1: swiglu_clamp_exp = 10 on every layer), and a tighter limit that clamps most rows
        { GGML_TYPE_Q4_K,    GGML_TYPE_Q6_K,   false, GGML_GLU_OP_SWIGLU_CLAMP, 10.0f },
        { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS, false, GGML_GLU_OP_SWIGLU_CLAMP, 10.0f },
        { GGML_TYPE_Q8_0,    GGML_TYPE_Q8_0,   true,  GGML_GLU_OP_SWIGLU_CLAMP, 2.0f  },
        { GGML_TYPE_F16,     GGML_TYPE_F32,    false, GGML_GLU_OP_SWIGLU_CLAMP, 2.0f  },
    };
    const int64_t n_embd = 512, n_ff = 256, n_expert = 16;
    const int n_ids = 8, n_tok_max = 4;
    std::mt19937 rng(42);
    int n_fail = 0, n_run = 0, n_neg = 0, n_neg_fail = 0;

    ggml_cpu_expert_pool * pool = api->acquire(n_workers);
    mailbox mb(n_embd, n_ids, n_tok_max);
    const int ch = api->add_channel(pool, mb.mb, mb.size, n_embd, n_ids, n_tok_max);
    if (ch < 0) { printf("add_channel failed\n"); return 1; }

    std::vector<expert_set> sets(sizeof(cases)/sizeof(cases[0]));
    std::vector<int> layers;
    for (size_t ic = 0; ic < sets.size(); ++ic) {
        const tcase & c = cases[ic];
        const bool ungated = c.glu == GGML_CPU_EXPERT_ACT_RELU_SQR;
        make_experts(sets[ic], be, c.tgu, c.td, n_embd, n_ff, n_expert, c.fused, rng, ungated);
        ggml_cpu_expert_layer l = { sets[ic].gate, sets[ic].up, sets[ic].gate_up, sets[ic].down, c.glu, c.lim };
        layers.push_back(api->add_layer(pool, ch, &l));
        if (layers.back() < 0) { printf("add_layer %zu failed\n", ic); return 1; }
    }
    {
        // a clamped SwiGLU layer without a limit is refused (its misses are then copied)
        ggml_cpu_expert_layer l = { sets[0].gate, sets[0].up, sets[0].gate_up, sets[0].down, GGML_GLU_OP_SWIGLU_CLAMP, 0.0f };
        n_neg++;
        if (api->add_layer(pool, ch, &l) >= 0) {
            n_neg_fail++;
            printf("FAIL add_layer accepted a clamped SwiGLU layer with limit 0\n");
        }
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
                const std::vector<float> ref = reference(be, sets[ic], c.glu, x, ids, n_embd, n_ids, n_tokens, 4, nullptr, 1, c.lim);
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
                if (c.glu == GGML_GLU_OP_SWIGLU_CLAMP && mask_kind == 0) {
                    // the limit matters: the unclamped graph gives other outputs on the same inputs
                    const std::vector<float> ref_nc = reference(be, sets[ic], GGML_GLU_OP_SWIGLU, x, ids, n_embd, n_ids, n_tokens, 4);
                    int n_same = 0;
                    for (int i = 0; i < n_ids*n_tokens; ++i) {
                        n_same += memcmp(ref_nc.data() + (size_t) i*n_embd, mb.y() + (size_t) i*n_embd, sizeof(float)*n_embd) == 0;
                    }
                    n_neg++;
                    if (n_same == n_ids*n_tokens) {
                        n_neg_fail++;
                        printf("FAIL %s/%s limit %g tokens=%d: the pool output equals the unclamped graph's\n", ggml_type_name(c.tgu), ggml_type_name(c.td), c.lim, n_tokens);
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
    ggml_cpu_expert_pool_stats st;
    api->get_stats(pool, &st);
    printf("%d of %d cases bit-identical (pool: %d workers, %lld jobs, %lld expert-tokens); %d of %d negative checks pass\n", n_run - n_fail, n_run,
        st.n_threads, (long long) st.n_jobs, (long long) st.n_experts, n_neg - n_neg_fail, n_neg);
    api->remove_channel(pool, ch);
    api->release(pool);
    return n_fail == 0 && n_neg_fail == 0 ? 0 : 1;
}

static int bench(ggml_backend_t be, const ggml_cpu_expert_pool_i * api, int n_threads, int64_t n_expert) {
    const int64_t n_embd = 2048, n_ff = 512;
    const int n_ids = 8;
    std::mt19937 rng(1);
    expert_set es;
    make_experts(es, be, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, n_embd, n_ff, n_expert, false, rng);
    ggml_cpu_expert_pool * pool = api->acquire(n_threads);
    mailbox mb(n_embd, n_ids, 1);
    const int ch = api->add_channel(pool, mb.mb, mb.size, n_embd, n_ids, 1);
    ggml_cpu_expert_layer l = { es.gate, es.up, nullptr, es.down, GGML_GLU_OP_SWIGLU, 0.0f };
    const int layer = api->add_layer(pool, ch, &l);
    api->kick(pool);
    ggml_cpu_expert_pool_stats st;
    api->get_stats(pool, &st);
    std::vector<float> x(n_embd, 0.1f);
    printf("bench ring: %lld experts (%.0f MB of weights)\n", (long long) n_expert, n_expert*(3.0*ggml_row_size(GGML_TYPE_Q4_K, n_embd)*n_ff)/1e6);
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
        const double mb_expert = (double) (3*ggml_row_size(GGML_TYPE_Q4_K, n_embd)*n_ff)/1e6;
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
        rc = bench(be, api, argc > 2 ? atoi(argv[2]) : 0, argc > 3 ? std::max(8, atoi(argv[3])) : 64);
    } else if (argc > 1 && strcmp(argv[1], "plan") == 0) {
        rc = test_plan();
    } else {
        rc = test_plan();
        for (int n_workers : { 1, 2, 3, 0 }) {
            rc = test_correctness(be, api, n_workers) != 0 ? 1 : rc;
        }
    }
    ggml_backend_free(be);
    return rc;
}
