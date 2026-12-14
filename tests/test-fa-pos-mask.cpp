// SPDX-License-Identifier: AGPL-3.0-only

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static void run_fa_case(
        ggml_backend_t backend,
        int64_t dk,
        int64_t dv,
        int64_t n_head,
        int64_t n_head_kv,
        int64_t n_kv,
        int64_t n_q,
        ggml_type kv_type,
        float softcap,
        bool with_sinks,
        const std::vector<int32_t> & k_pos,
        const std::vector<int32_t> & q_pos,
        std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const size_t ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
    std::vector<uint8_t> buf_meta(ctx_size);
    struct ggml_init_params params = { ctx_size, buf_meta.data(), true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dk, n_q, n_head, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, kv_type, dk, n_kv, n_head_kv, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, kv_type, dv, n_kv, n_head_kv, 1);
    ggml_tensor * mask_f16 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_q, 1, 1);
    ggml_tensor * mask_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, GGML_PAD(n_kv + n_q, 4));
    ggml_tensor * sinks = with_sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head) : nullptr;

    const float scale = 1.0f / std::sqrt(float(dk));
    ggml_tensor * out_f16 = ggml_flash_attn_ext(ctx, q, k, v, mask_f16, scale, 0.0f, softcap);
    ggml_tensor * out_pos = ggml_flash_attn_ext(ctx, q, k, v, mask_pos, scale, 0.0f, softcap);
    if (sinks) {
        ggml_flash_attn_ext_set_sinks(out_f16, sinks);
        ggml_flash_attn_ext_set_sinks(out_pos, sinks);
    }
    ggml_prec_set_acc(out_f16, GGML_PREC_F32);
    ggml_prec_set_acc(out_pos, GGML_PREC_F32);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out_f16);
    ggml_build_forward_expand(gf, out_pos);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::vector<float> q_data(ggml_nelements(q));
    for (float & x : q_data) x = dist(rng);
    ggml_backend_tensor_set(q, q_data.data(), 0, q_data.size() * sizeof(float));

    std::vector<float> k_f32(ggml_nelements(k));
    std::vector<float> v_f32(ggml_nelements(v));
    for (float & x : k_f32) x = dist(rng);
    for (float & x : v_f32) x = dist(rng);

    std::vector<uint8_t> k_raw(ggml_nbytes(k));
    std::vector<uint8_t> v_raw(ggml_nbytes(v));
    ggml_quantize_chunk(kv_type, k_f32.data(), k_raw.data(), 0, ggml_nrows(k), dk, nullptr);
    ggml_quantize_chunk(kv_type, v_f32.data(), v_raw.data(), 0, ggml_nrows(v), dv, nullptr);
    ggml_backend_tensor_set(k, k_raw.data(), 0, k_raw.size());
    ggml_backend_tensor_set(v, v_raw.data(), 0, v_raw.size());

    if (sinks) {
        std::vector<float> s_data(n_head);
        for (float & x : s_data) x = dist(rng);
        ggml_backend_tensor_set(sinks, s_data.data(), 0, s_data.size() * sizeof(float));
    }

    const ggml_fp16_t h_zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t h_ninf = ggml_fp32_to_fp16(-INFINITY);
    std::vector<ggml_fp16_t> m_f16(n_kv * n_q);
    for (int64_t iq = 0; iq < n_q; ++iq) {
        for (int64_t ik = 0; ik < n_kv; ++ik) {
            const bool ok = k_pos[ik] >= 0 && k_pos[ik] <= q_pos[iq];
            m_f16[iq * n_kv + ik] = ok ? h_zero : h_ninf;
        }
    }
    ggml_backend_tensor_set(mask_f16, m_f16.data(), 0, m_f16.size() * sizeof(ggml_fp16_t));

    std::vector<int32_t> m_pos(mask_pos->ne[0], -1);
    for (int64_t ik = 0; ik < n_kv; ++ik) m_pos[ik] = k_pos[ik];
    for (int64_t iq = 0; iq < n_q; ++iq)  m_pos[n_kv + iq] = q_pos[iq];
    ggml_backend_tensor_set(mask_pos, m_pos.data(), 0, m_pos.size() * sizeof(int32_t));

    ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: graph compute failed (dk=%ld, n_kv=%ld, n_q=%ld)\n", (long) dk, (long) n_kv, (long) n_q);
        std::exit(1);
    }

    std::vector<float> res_f16(ggml_nelements(out_f16));
    std::vector<float> res_pos(ggml_nelements(out_pos));
    ggml_backend_tensor_get(out_f16, res_f16.data(), 0, res_f16.size() * sizeof(float));
    ggml_backend_tensor_get(out_pos, res_pos.data(), 0, res_pos.size() * sizeof(float));

    if (std::memcmp(res_f16.data(), res_pos.data(), res_f16.size() * sizeof(float)) != 0) {
        float max_diff = 0.0f;
        for (size_t i = 0; i < res_f16.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(res_f16[i] - res_pos[i]));
        }
        fprintf(stderr, "FAIL: mismatch dk=%ld dv=%ld nh=%ld nhkv=%ld n_kv=%ld n_q=%ld type=%d softcap=%.1f sinks=%d max_diff=%g\n",
                (long) dk, (long) dv, (long) n_head, (long) n_head_kv, (long) n_kv, (long) n_q,
                (int) kv_type, softcap, (int) with_sinks, max_diff);
        std::exit(1);
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_kv_max_scan_parity(std::mt19937 & rng) {
    constexpr int stride = 256;
    for (int trial = 0; trial < 200; ++trial) {
        const int iter_k = 1 + (rng() % 8);
        const int n_kv   = iter_k * stride;
        const int ncols1 = (trial % 3 == 0) ? 8 : ((trial % 3 == 1) ? 16 : 32);
        const int n_q    = 1 + (rng() % 96);
        const int ntiles = (n_q + ncols1 - 1) / ncols1;

        std::vector<int32_t> k_pos(n_kv, -1);
        const int active = rng() % (n_kv + 1);
        for (int i = 0; i < active; ++i) {
            k_pos[i] = (rng() % 5 == 0) ? -1 : int32_t(rng() % 2048);
        }
        std::vector<int32_t> q_pos(n_q);
        for (int i = 0; i < n_q; ++i) {
            q_pos[i] = int32_t(rng() % 2048);
        }

        for (int jt = 0; jt < ntiles; ++jt) {
            // Reference 2D scan with wrapped last tile (same as flash_attn_ext_f16_load_mask)
            int ref_kv_max = (iter_k - 1) * stride;
            for (; ref_kv_max >= 0; ref_kv_max -= stride) {
                bool all_masked = true;
                for (int j = 0; j < ncols1 && all_masked; ++j) {
                    const int qi = jt * ncols1 + j;
                    const int qv = qi < n_q ? qi : (qi % n_q);
                    for (int k = 0; k < stride; ++k) {
                        const int32_t kp = k_pos[ref_kv_max + k];
                        if (kp >= 0 && kp <= q_pos[qv]) {
                            all_masked = false;
                            break;
                        }
                    }
                }
                if (!all_masked) break;
            }
            ref_kv_max += stride;

            // Pos-mask 1D scan (flash_attn_pos_mask_to_KV_max)
            int32_t q_max = std::numeric_limits<int32_t>::min();
            for (int j = 0; j < ncols1; ++j) {
                const int qi = jt * ncols1 + j;
                const int qv = qi < n_q ? qi : (qi % n_q);
                q_max = std::max(q_max, q_pos[qv]);
            }
            int pos_kv_max = (iter_k - 1) * stride;
            for (; pos_kv_max >= 0; pos_kv_max -= stride) {
                bool all_masked = true;
                for (int k = 0; k < stride; ++k) {
                    const int32_t kp = k_pos[pos_kv_max + k];
                    if (kp >= 0 && kp <= q_max) {
                        all_masked = false;
                        break;
                    }
                }
                if (!all_masked) break;
            }
            pos_kv_max += stride;

            if (ref_kv_max != pos_kv_max) {
                fprintf(stderr, "FAIL: KV_max mismatch trial=%d jt=%d ref=%d pos=%d\n",
                        trial, jt, ref_kv_max, pos_kv_max);
                std::exit(1);
            }
        }
    }
}

static int run_backend(ggml_backend_t backend, bool is_cpu) {
    std::mt19937 rng(20261214);
    int n_cases = 0;

    struct shape_t {
        int64_t dk, dv, nh, nhkv, n_kv, n_q;
        ggml_type kv_type;
        float softcap;
        bool sinks;
        bool gpu_only;
    };

    const shape_t shapes[] = {
        // Gemma-4 global geometry (D=512, GQA=8, Q8_0 KV)
        { 512, 512, 16, 2, 256,  1, GGML_TYPE_Q8_0,  0.0f, false, false },
        { 512, 512, 16, 2, 256,  9, GGML_TYPE_Q8_0,  0.0f, false, false },
        { 512, 512, 16, 2, 256, 16, GGML_TYPE_Q8_0,  0.0f, false, false },
        { 512, 512, 16, 2, 512, 33, GGML_TYPE_Q8_0,  0.0f, false, false },
        { 512, 512, 16, 2, 256, 16, GGML_TYPE_F16,   0.0f, false, false },
        // Standard D=64/128/256 with F16 & Q8_0, softcap, sinks, GQA=1/2/4
        { 128, 128,  8, 2, 256,  7, GGML_TYPE_F16,   0.0f, false, false },
        { 128, 128,  8, 2, 256,  8, GGML_TYPE_F16,   0.0f, false, false },
        { 128, 128,  8, 2, 256,  9, GGML_TYPE_Q8_0, 30.0f, false, false },
        { 128, 128,  8, 2, 512, 64, GGML_TYPE_Q8_0,  0.0f, true,  false },
        { 256, 256,  4, 2, 256, 17, GGML_TYPE_Q8_0, 50.0f, false, false },
        {  64,  64,  4, 4, 256, 19, GGML_TYPE_F16,   0.0f, true,  false },
        // prefill widths that take the KV_max scan (n_q >= 256) on GPU backends
        { 512, 512, 16, 2, 1024, 300, GGML_TYPE_Q8_0, 0.0f, false, true },
        { 512, 512, 16, 2, 2048, 896, GGML_TYPE_Q8_0, 0.0f, false, true },
        { 128, 128,  8, 2, 1024, 257, GGML_TYPE_F16, 30.0f, true,  true },
    };

    for (const auto & s : shapes) {
        if (s.gpu_only && is_cpu) {
            continue;
        }
        // Pattern 0: contiguous causal prefix + padded tail (-1)
        {
            std::vector<int32_t> k_pos(s.n_kv, -1);
            std::vector<int32_t> q_pos(s.n_q);
            const int32_t base = 40;
            for (int64_t i = 0; i < std::min<int64_t>(s.n_kv, base + s.n_q); ++i) {
                k_pos[i] = int32_t(i);
            }
            for (int64_t i = 0; i < s.n_q; ++i) {
                q_pos[i] = base + int32_t(i);
            }
            run_fa_case(backend, s.dk, s.dv, s.nh, s.nhkv, s.n_kv, s.n_q, s.kv_type, s.softcap, s.sinks, k_pos, q_pos, rng);
            ++n_cases;
        }
        // Pattern 1: holes (-1), shuffled KV slots, non-monotonic positions
        {
            std::vector<int32_t> k_pos(s.n_kv, -1);
            std::vector<int32_t> q_pos(s.n_q);
            for (int64_t i = 0; i < s.n_kv; ++i) {
                if ((rng() % 4) != 0) {
                    k_pos[i] = int32_t(rng() % 512);
                }
            }
            for (int64_t i = 0; i < s.n_q; ++i) {
                q_pos[i] = int32_t(rng() % 512);
            }
            run_fa_case(backend, s.dk, s.dv, s.nh, s.nhkv, s.n_kv, s.n_q, s.kv_type, s.softcap, s.sinks, k_pos, q_pos, rng);
            ++n_cases;
        }
    }
    return n_cases;
}

int main() {
    ggml_backend_load_all();

    int n_backends = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_CPU && type != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        const bool is_cpu = type == GGML_BACKEND_DEVICE_TYPE_CPU;
        // the position mask is implemented by the CPU and CUDA backends only
        if (!is_cpu && strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") != 0) {
            continue;
        }
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            fprintf(stderr, "FAIL: could not init %s\n", ggml_backend_dev_name(dev));
            return 1;
        }
        if (is_cpu) {
            auto * set_n_threads = (ggml_backend_set_n_threads_t)
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_set_n_threads");
            if (set_n_threads) {
                set_n_threads(backend, 2);
            }
        }
        const int n_cases = run_backend(backend, is_cpu);
        printf("test-fa-pos-mask: %s: %d bitwise FA cases (I32 position mask vs F16 mask) PASS\n", ggml_backend_dev_name(dev), n_cases);
        ggml_backend_free(backend);
        ++n_backends;
    }
    if (n_backends == 0) {
        fprintf(stderr, "FAIL: no CPU or CUDA device\n");
        return 1;
    }

    std::mt19937 rng(20261215);
    test_kv_max_scan_parity(rng);

    printf("test-fa-pos-mask: PASS (%d backends, 200 KV_max scan cases)\n", n_backends);
    return 0;
}
