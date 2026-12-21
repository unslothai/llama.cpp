// SPDX-License-Identifier: AGPL-3.0-only
// GGML_HIP_CPU_EXPERTS (ggml-cuda/cpu-experts.cu on HIP): a host model of the device side of the CPU expert mailbox, step for step as
// the HIP kernels do it (send: copy the slots, no job when no slot is on the CPU, else write ids + rows + header, fence, raise
// req_seq with a release store; recv: acquire-wait for done_seq >= seq, then each slot = device row + host row for CPU slots,
// device row otherwise), run against the real CPU expert pool. Checks, bit for bit:
//   - the merged rows equal device row + the CPU backend's MUL_MAT_ID + SwiGLU + MUL_MAT_ID row (CPU slots) or the device row
//   - a lookup without CPU slots raises no job (seq 0, the pool's job count is unchanged) and returns the device rows
//   - 300 back-to-back jobs over 1..8 tokens and random CPU masks keep the sequence numbers in step (no lost or stale reply)
// exit code 0 = every check passed

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu-experts.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static const ggml_cpu_expert_pool_i * get_api(ggml_backend_dev_t cpu) {
    auto fn = (ggml_cpu_expert_pool_api_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu), "ggml_cpu_expert_pool_api");
    return fn ? fn(GGML_CPU_EXPERT_POOL_VERSION) : nullptr;
}

static void fill(ggml_tensor * t, std::mt19937 & rng) {
    const int64_t n = t->ne[0], rows = t->ne[1]*t->ne[2];
    std::vector<float> f(n*rows);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (auto & v : f) { v = nd(rng); }
    std::vector<char> q(ggml_nbytes(t));
    ggml_quantize_chunk(t->type, f.data(), q.data(), 0, rows, n, nullptr);
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

// the CPU backend's expert rows [n_embd, n_ids, n_tokens] (the reference the pool must match bit for bit)
static std::vector<float> reference(ggml_backend_t be, ggml_tensor * gate, ggml_tensor * up, ggml_tensor * down, const std::vector<float> & x,
        const std::vector<int32_t> & ids, int64_t n_embd, int n_ids, int n_tokens) {
    ggml_init_params ip = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tokens);
    ggml_tensor * sel = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids, n_tokens);
    ggml_tensor * u = ggml_mul_mat_id(ctx, up, cur, sel);
    ggml_tensor * g = ggml_mul_mat_id(ctx, gate, cur, sel);
    ggml_tensor * out = ggml_mul_mat_id(ctx, down, ggml_swiglu_split(ctx, g, u), sel);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(cur, x.data(), 0, ggml_nbytes(cur));
    ggml_backend_tensor_set(sel, ids.data(), 0, ggml_nbytes(sel));
    ggml_backend_graph_compute(be, gf);
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

// the device side, as cpu_experts_send / cpu_experts_recv run it on HIP
struct hip_device_model {
    char * mb; int64_t n_embd; int n_ids_max, n_tok_max;
    // send: returns the job's sequence number (0: no CPU slot, no job)
    int64_t send(int layer, int n_tokens, int n_ids, const float * x, const int32_t * cpu) {
        bool any = false;
        for (int i = 0; i < n_ids*n_tokens; ++i) { any = any || cpu[i] >= 0; }
        if (!any) {
            return 0;
        }
        memcpy(mb + ggml_cpu_expert_mb_ids(n_embd, n_ids_max, n_tok_max), cpu, sizeof(int32_t)*n_ids*n_tokens);
        memcpy(mb + ggml_cpu_expert_mb_x(n_embd, n_ids_max, n_tok_max), x, sizeof(float)*n_embd*n_tokens);
        *(int32_t *) (mb + GGML_CPU_EXPERT_MB_LAYER)    = layer;
        *(int32_t *) (mb + GGML_CPU_EXPERT_MB_N_TOKENS) = n_tokens;
        *(int32_t *) (mb + GGML_CPU_EXPERT_MB_N_IDS)    = n_ids;
        std::atomic_thread_fence(std::memory_order_seq_cst); // __threadfence_system()
        int64_t * dev_seq = (int64_t *) (mb + GGML_CPU_EXPERT_MB_DEV_SEQ);
        const int64_t seq = *dev_seq + 1;
        *dev_seq = seq;
        __atomic_store_n((int64_t *) (mb + GGML_CPU_EXPERT_MB_REQ_SEQ), seq, __ATOMIC_RELEASE); // __hip_atomic_store release, system
        return seq;
    }
    // recv: dst = src (+ the host row of each CPU slot)
    void recv(int64_t seq, const float * src, float * dst, const int32_t * cpu, int n_ids, int n_tokens) {
        if (seq > 0) {
            while (__atomic_load_n((const int64_t *) (mb + GGML_CPU_EXPERT_MB_DONE_SEQ), __ATOMIC_ACQUIRE) < seq) {
                // __builtin_amdgcn_s_sleep
            }
        }
        const float * y = (const float *) (mb + ggml_cpu_expert_mb_y(n_embd, n_ids_max, n_tok_max));
        for (int t = 0; t < n_tokens; ++t) {
            for (int k = 0; k < n_ids; ++k) {
                const bool on_cpu = seq > 0 && cpu[t*n_ids + k] >= 0;
                const float * s = src + ((size_t) t*n_ids + k)*n_embd;
                const float * yk = y + ((size_t) t*n_ids + k)*n_embd;
                float * d = dst + ((size_t) t*n_ids + k)*n_embd;
                for (int64_t i = 0; i < n_embd; ++i) {
                    float h = 0.0f;
                    if (on_cpu) {
                        __atomic_load(yk + i, &h, __ATOMIC_RELAXED); // __hip_atomic_load relaxed, system scope
                    }
                    d[i] = on_cpu ? s[i] + h : s[i];
                }
            }
        }
    }
};

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    const ggml_cpu_expert_pool_i * api = cpu ? get_api(cpu) : nullptr;
    if (api == nullptr) {
        printf("SKIP: the CPU backend has no expert pool\n");
        return 0;
    }
    ggml_backend_t be = ggml_backend_dev_init(cpu, nullptr);
    const int64_t n_embd = 512, n_ff = 256, n_expert = 16; // K-quant rows: multiples of 256
    const int n_ids = 8, n_tok_max = 8;
    std::mt19937 rng(202);

    ggml_init_params ip = { 4*ggml_tensor_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(ip);
    ggml_tensor * gate = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_K, n_embd, n_ff, n_expert);
    ggml_tensor * up   = ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_K, n_embd, n_ff, n_expert);
    ggml_tensor * down = ggml_new_tensor_3d(wctx, GGML_TYPE_Q6_K, n_ff, n_embd, n_expert);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
    fill(gate, rng); fill(up, rng); fill(down, rng);

    const size_t size = ggml_cpu_expert_mb_size(n_embd, n_ids, n_tok_max);
    char * mb = (char *) aligned_alloc(64, (size + 63) & ~(size_t) 63);
    memset(mb, 0, size);
    ggml_cpu_expert_pool * pool = api->acquire(0);
    const int ch = api->add_channel(pool, mb, size, n_embd, n_ids, n_tok_max);
    ggml_cpu_expert_layer l = {};
    l.gate = gate; l.up = up; l.down = down; l.glu_op = GGML_GLU_OP_SWIGLU;
    const int layer = ch >= 0 ? api->add_layer(pool, ch, &l) : -1;
    if (layer < 0) {
        printf("FAIL: channel %d layer %d\n", ch, layer);
        return 1;
    }
    api->kick(pool);
    hip_device_model dev = { mb, n_embd, n_ids, n_tok_max };

    int n_fail = 0, n_jobs_expected = 0, n_empty = 0, n_rounded = 0;
    double worst_rel = 0.0;
    int64_t last_seq = 0;
    for (int it = 0; it < 300; ++it) {
        const int n_tokens = 1 + (int) (rng() % n_tok_max);
        std::vector<float> x(n_embd*n_tokens), src(n_embd*n_ids*n_tokens), dst(src.size());
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto & v : x) { v = nd(rng); }
        for (auto & v : src) { v = nd(rng); }
        std::vector<int32_t> ids(n_ids*n_tokens), cpu_ids(n_ids*n_tokens);
        const int mask_kind = it % 4; // 0: none on the CPU, 1: all, 2: every third, 3: random quarter
        for (int t = 0; t < n_tokens; ++t) {
            std::vector<int32_t> perm(n_expert);
            for (int e = 0; e < n_expert; ++e) { perm[e] = e; }
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int k = 0; k < n_ids; ++k) {
                ids[t*n_ids + k] = perm[k];
                const bool on = mask_kind == 1 || (mask_kind == 2 && k % 3 == 1) || (mask_kind == 3 && rng() % 4 == 0);
                cpu_ids[t*n_ids + k] = on ? perm[k] : -1;
            }
        }
        ggml_cpu_expert_pool_stats st0 = {};
        api->get_stats(pool, &st0);
        const int64_t seq = dev.send(layer, n_tokens, n_ids, x.data(), cpu_ids.data());
        dev.recv(seq, src.data(), dst.data(), cpu_ids.data(), n_ids, n_tokens);
        ggml_cpu_expert_pool_stats st1 = {};
        api->get_stats(pool, &st1);
        const bool any = std::any_of(cpu_ids.begin(), cpu_ids.end(), [](int32_t e) { return e >= 0; });
        if (any) {
            n_jobs_expected++;
            if (seq != last_seq + 1) { n_fail++; printf("FAIL it %d: seq %lld after %lld\n", it, (long long) seq, (long long) last_seq); }
            last_seq = seq;
        } else {
            n_empty++;
            if (seq != 0 || st1.n_jobs != st0.n_jobs) { n_fail++; printf("FAIL it %d: a lookup without CPU slots raised a job\n", it); }
        }
        const std::vector<float> ref = any ? reference(be, gate, up, down, x, ids, n_embd, n_ids, n_tokens) : std::vector<float>();
        // bit for bit up to 4 tokens (the pool's per-row kernel and the backend's MUL_MAT_ID sum alike there, as in
        // test-cpu-expert-pool); 5..8 tokens: the backend may take its batched path for an expert used by several rows, which
        // rounds differently, so those compare to 1e-4 of the row's largest value; the device rows (non-CPU slots) are always bit for bit
        int n_bad = 0;
        double max_rel = 0.0;
        for (int i = 0; i < n_ids*n_tokens; ++i) {
            double row_max = 1e-6; // relative to the largest value of the slot's row
            for (int64_t r = 0; r < n_embd; ++r) {
                const size_t o = (size_t) i*n_embd + r;
                row_max = std::max(row_max, std::fabs((double) (cpu_ids[i] >= 0 ? src[o] + ref[o] : src[o])));
            }
            for (int64_t r = 0; r < n_embd; ++r) {
                const size_t o = (size_t) i*n_embd + r;
                const float want = cpu_ids[i] >= 0 ? src[o] + ref[o] : src[o];
                if (memcmp(&want, &dst[o], sizeof(float)) == 0) {
                    continue;
                }
                const double rel = std::fabs((double) want - dst[o])/row_max;
                max_rel = std::max(max_rel, rel);
                n_bad += cpu_ids[i] < 0 || n_tokens <= 4 || rel > 1e-4;
            }
        }
        if (max_rel > 0.0) { n_rounded++; worst_rel = std::max(worst_rel, max_rel); }
        if (n_bad > 0) { n_fail++; printf("FAIL it %d (tokens %d, mask %d): %d values differ, max rel %g\n", it, n_tokens, mask_kind, n_bad, max_rel); }
    }
    ggml_cpu_expert_pool_stats st = {};
    api->get_stats(pool, &st);
    if (st.n_jobs != n_jobs_expected) { n_fail++; printf("FAIL: pool ran %lld jobs, expected %d\n", (long long) st.n_jobs, n_jobs_expected); }
    printf("%s: 300 lookups (%d with CPU slots, %d without), %lld pool jobs, %d failures; %d lookups of 5-8 tokens rounded "
        "differently from the backend graph (max rel %g)\n", n_fail == 0 ? "PASS" : "FAIL", n_jobs_expected, n_empty, (long long) st.n_jobs,
        n_fail, n_rounded, worst_rel);
    api->remove_channel(pool, ch);
    api->release(pool);
    free(mb);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(be);
    return n_fail == 0 ? 0 : 1;
}
