// SPDX-License-Identifier: AGPL-3.0-only
// CPU flash attention verify path (ggml-cpu/fattn-verify.h): short MTP verify batches (2-4 queries, 16 q heads,
// head dim 256 with 8 kv heads or 512 with 2 kv heads, unit scale, F16 K/V and mask) scan each K/V row once for
// every query. Its output must be bit-identical to the reference path (use_ref), which runs the same one-chunk
// algorithm these shapes take without it. Run with GGML_CPU_FA_VERIFY=0 to check the kill switch (no dispatch).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_hits = 0;

static void log_cb(ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    if (strncmp(text, "GGML_CPU_FA_VERIFY d=", 21) == 0) {
        g_hits++;
    }
}

struct fa_case {
    int  d;
    int  n_kv_head;
    int  nq;
    int  n_kv;
    bool indexed;     // ggml_flash_attn_ext_rows with a row list that has padding (-1) entries
    bool interleaved; // K/V as a view of a [d, n_kv_head, n_rows] cache, like the llama KV cache
    float scale;      // != 1 must not dispatch
    bool expect_hit;
};

static bool run_case(ggml_backend_t be, ggml_backend_t be_ref, ggml_backend_set_n_threads_t set_threads,
                     const fa_case & c, int n_threads, int seed, int & hits) {
    const int n_head = 16;
    const int n_rows = c.indexed ? c.n_kv + 64 : c.n_kv;

    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));

    ggml_tensor * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, c.d, c.nq, n_head, 1);
    ggml_tensor * k;
    ggml_tensor * v;
    if (c.interleaved) {
        ggml_tensor * kc = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, c.d, c.n_kv_head, n_rows);
        ggml_tensor * vc = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, c.d, c.n_kv_head, n_rows);
        k = ggml_permute(ctx.get(), kc, 0, 2, 1, 3);
        v = ggml_permute(ctx.get(), vc, 0, 2, 1, 3);
    } else {
        k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, c.d, n_rows, c.n_kv_head);
        v = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, c.d, n_rows, c.n_kv_head);
    }
    ggml_tensor * m = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, c.n_kv, c.nq);
    ggml_tensor * rows = c.indexed ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, c.n_kv) : nullptr;

    ggml_tensor * out = c.indexed ? ggml_flash_attn_ext_rows(ctx.get(), q, k, v, m, rows, c.scale, 0.0f, 0.0f)
                                  : ggml_flash_attn_ext(ctx.get(), q, k, v, m, c.scale, 0.0f, 0.0f);

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), be));
    if (!buf) {
        fprintf(stderr, "failed to allocate tensors\n");
        return false;
    }

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    std::vector<float> qd(ggml_nelements(q));
    for (auto & x : qd) {
        x = u(rng);
    }
    ggml_backend_tensor_set(q, qd.data(), 0, qd.size()*sizeof(float));

    // mask: a sliding window start, a causal tail across the verify rows, finite biases, and fully hidden columns
    const int start = c.n_kv/5;
    std::vector<int32_t> rd(c.n_kv);
    std::vector<bool> hidden(c.n_kv, false);
    std::vector<ggml_fp16_t> md((size_t) c.n_kv*c.nq);
    for (int i = 0; i < c.n_kv; ++i) {
        hidden[i] = i < start || i % 97 == 13;
        rd[i] = (int32_t) ((i*7 + 3) % n_rows);
        if (c.indexed && i % 61 == 5) {
            rd[i] = -1;
            hidden[i] = true;
        }
    }
    for (int j = 0; j < c.nq; ++j) {
        for (int i = 0; i < c.n_kv; ++i) {
            const bool visible = !hidden[i] && i < c.n_kv - (c.nq - 1 - j);
            const float bias = (i % 11 == 0) ? 0.25f*u(rng) : 0.0f;
            md[(size_t) j*c.n_kv + i] = ggml_fp32_to_fp16(visible ? bias : -INFINITY);
        }
    }
    ggml_backend_tensor_set(m, md.data(), 0, md.size()*sizeof(ggml_fp16_t));
    if (rows) {
        ggml_backend_tensor_set(rows, rd.data(), 0, rd.size()*sizeof(int32_t));
    }

    // K/V: random values; the rows behind fully hidden columns hold NaN, which neither path may read
    for (ggml_tensor * t : { k, v }) {
        ggml_tensor * base = t->view_src ? t->view_src : t;
        std::vector<ggml_fp16_t> kd(ggml_nelements(base));
        for (auto & x : kd) {
            x = ggml_fp32_to_fp16(u(rng));
        }
        const size_t row_elems = (size_t) c.d*c.n_kv_head; // one K/V row (all heads) in either layout
        for (int i = 0; i < c.n_kv; ++i) {
            if (!c.indexed && hidden[i] && i % 97 == 13 && c.interleaved) {
                for (size_t e = 0; e < row_elems; ++e) {
                    kd[(size_t) i*row_elems + e] = ggml_fp32_to_fp16(NAN);
                }
            }
        }
        ggml_backend_tensor_set(base, kd.data(), 0, kd.size()*sizeof(ggml_fp16_t));
    }

    std::vector<float> res[2];
    ggml_backend_t bes[2] = { be, be_ref };
    for (int a = 0; a < 2; ++a) {
        set_threads(bes[a], n_threads);
        const int before = g_hits;
        if (ggml_backend_graph_compute(bes[a], gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "compute failed\n");
            return false;
        }
        if (a == 1 && g_hits != before) {
            fprintf(stderr, "reference path dispatched the verify kernel\n");
            return false;
        }
        hits += g_hits - before;
        res[a].resize(ggml_nelements(out));
        ggml_backend_tensor_get(out, res[a].data(), 0, res[a].size()*sizeof(float));
    }

    size_t n_diff = 0;
    for (size_t i = 0; i < res[0].size(); ++i) {
        n_diff += memcmp(&res[0][i], &res[1][i], sizeof(float)) != 0;
    }
    bool finite = true;
    for (float x : res[0]) {
        finite &= std::isfinite(x);
    }
    if (n_diff || !finite) {
        fprintf(stderr, "  mismatch d=%d kv_heads=%d nq=%d n_kv=%d indexed=%d interleaved=%d scale=%g threads=%d: %zu of %zu differ, finite=%d\n",
                c.d, c.n_kv_head, c.nq, c.n_kv, c.indexed, c.interleaved, c.scale, n_threads, n_diff, res[0].size(), finite);
        return false;
    }
    return true;
}

int main() {
    const char * env = getenv("GGML_CPU_FA_VERIFY");
    const bool off = env && strcmp(env, "0") == 0;
    if (!env) {
#ifdef _WIN32
        _putenv_s("GGML_CPU_FA_VERIFY", "trace");
#else
        setenv("GGML_CPU_FA_VERIFY", "trace", 1);
#endif
    }
    const bool tracing = !env || strcmp(env, "trace") == 0;
    ggml_log_set(log_cb, nullptr);

    ggml_backend_load_all();
    ggml_backend_ptr be(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_ptr be_ref(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!be || !be_ref) {
        fprintf(stderr, "no CPU backend\n");
        return 1;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be.get()));
    auto set_use_ref = (void (*)(ggml_backend_t, bool)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_use_ref");
    auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    auto get_features = (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
    if (!set_use_ref || !set_threads) {
        fprintf(stderr, "CPU backend has no use_ref / n_threads entry points\n");
        return 1;
    }
    set_use_ref(be_ref.get(), true);

    // the verify kernel is compiled for AVX2 + F16C + FMA variants only
    int has = 0;
    if (get_features) {
        for (ggml_backend_feature * f = get_features(reg); f && f->name; ++f) {
            has += strcmp(f->name, "AVX2") == 0 || strcmp(f->name, "F16C") == 0 || strcmp(f->name, "FMA") == 0;
        }
    }
    const bool capable = has == 3;

    std::vector<fa_case> cases;
    for (int nq = 2; nq <= 4; ++nq) {
        for (bool indexed : { false, true }) {
            for (bool interleaved : { false, true }) {
                // the d=256 branch needs at least 3 verify rows; d=512 takes 2-4
                cases.push_back({ 256, 8, nq, 1280, indexed, interleaved, 1.0f, nq >= 3 });
                cases.push_back({ 512, 2, nq,  640, indexed, interleaved, 1.0f, true });
            }
        }
    }
    cases.push_back({ 256, 8, 4, 1280, false, true, 0.0625f, false }); // non-unit scale: regular path
    cases.push_back({ 256, 4, 4, 1280, false, true, 1.0f,    false }); // other kv head count: regular path
    cases.push_back({ 128, 8, 4, 1280, false, true, 1.0f,    false }); // other head dim: regular path

    int n_fail = 0, n_run = 0, hits = 0, expected = 0;
    int seed = 1;
    for (int n_threads : { 1, 3, 4, 12, 16, 24 }) {
        for (const auto & c : cases) {
            n_run++;
            if (!run_case(be.get(), be_ref.get(), set_threads, c, n_threads, seed++, hits)) {
                n_fail++;
            }
            expected += c.expect_hit;
        }
    }

    printf("test-cpu-fa-verify: %d/%d cases bit-identical to the reference path, verify dispatches %d (expected %d, %s, %s)\n",
           n_run - n_fail, n_run, hits, expected, off ? "GGML_CPU_FA_VERIFY=0" : "enabled",
           capable ? "AVX2+F16C+FMA variant" : "no AVX2+F16C+FMA variant");
    if (n_fail) {
        return 1;
    }
    if (off && hits != 0) {
        fprintf(stderr, "GGML_CPU_FA_VERIFY=0 still dispatched\n");
        return 1;
    }
    if (!off && tracing && capable && hits != expected) {
        fprintf(stderr, "dispatch count %d != expected %d\n", hits, expected);
        return 1;
    }
    return 0;
}
