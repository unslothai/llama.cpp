// SPDX-License-Identifier: AGPL-3.0-only
// CUDA runs MUL_MATs on one src1 together at the first of them, so it writes the outputs of the later ones early. A fused
// RMS_NORM + MUL also writes its rows as q8_1 to a scratch buffer, which no node has as a src. When a norm lies between two such
// MUL_MATs and its scratch is free again before the second one, the allocator can give the second output the memory of the scratch:
// computed early, it is then overwritten. This test allocates such graphs on every GPU and compares the results with the CPU.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static constexpr int64_t N_IN  = 1024;
static constexpr int64_t N_MID = 1280;

struct test_case {
    ggml_type type;
    int64_t   n_tokens;
    int64_t   n_out;    // rows of the second MUL_MAT, its output must fit in the scratch
    bool      soft_max; // a SOFT_MAX between the MUL_MATs keeps graph_optimize from moving them together
};

static std::vector<float> random_data(std::mt19937 & rng, size_t n) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(n);
    for (float & x : v) {
        x = dist(rng);
    }
    return v;
}

static bool run(ggml_backend_t backend, ggml_backend_t cpu, const test_case & tc, std::vector<std::vector<float>> & res, int & n_shared) {
    std::mt19937 rng(42);

    ggml_init_params wp = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr wctx(ggml_init(wp));
    ggml_tensor * g1 = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, N_IN);
    ggml_tensor * g2 = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, N_MID);
    ggml_tensor * wa = ggml_new_tensor_2d(wctx.get(), tc.type, N_IN,  N_MID);
    ggml_tensor * wb = ggml_new_tensor_2d(wctx.get(), tc.type, N_IN,  tc.n_out);
    ggml_tensor * wc = ggml_new_tensor_2d(wctx.get(), tc.type, N_MID, 64);
    ggml_backend_buffer_ptr wbuf(ggml_backend_alloc_ctx_tensors(wctx.get(), backend));
    ggml_backend_buffer_set_usage(wbuf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (ggml_tensor * w : { g1, g2, wa, wb, wc }) {
        const std::vector<float> data = random_data(rng, ggml_nelements(w));
        std::vector<uint8_t> raw(ggml_nbytes(w));
        if (ggml_is_quantized(w->type)) {
            ggml_quantize_chunk(w->type, data.data(), raw.data(), 0, w->ne[1], w->ne[0], nullptr);
        } else {
            memcpy(raw.data(), data.data(), raw.size());
        }
        ggml_backend_tensor_set(w, raw.data(), 0, raw.size());
    }

    ggml_init_params gp = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr gctx(ggml_init(gp));
    ggml_context * ctx = gctx.get();
    ggml_cgraph * gf = ggml_new_graph(ctx);

    // like the q, k and v projections of an attention with a norm on q
    ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_IN, tc.n_tokens);
    ggml_set_input(inp);
    ggml_tensor * x = ggml_mul(ctx, ggml_rms_norm(ctx, inp, 1e-6f), g1);
    ggml_tensor * a = ggml_mul_mat(ctx, wa, x);
    ggml_tensor * y = ggml_mul(ctx, ggml_rms_norm(ctx, a, 1e-6f), g2);
    ggml_tensor * c = ggml_mul_mat(ctx, wc, y);
    // small values: a SOFT_MAX of large ones would amplify the difference between the q8 kernels of the CPU and the GPU
    ggml_tensor * out_c = ggml_scale(ctx, c, 1e-3f);
    if (tc.soft_max) {
        out_c = ggml_soft_max(ctx, out_c);
    }
    ggml_tensor * b = ggml_mul_mat(ctx, wb, x);
    // b is freed before the end of the graph, so it is not kept apart from the other tensors
    ggml_tensor * out_b = ggml_scale(ctx, b, 0.5f);
    // y is read again after b, so only the scratch is free for b
    ggml_tensor * out_y = ggml_scale(ctx, y, 0.5f);
    const std::vector<ggml_tensor *> outputs = { out_c, out_b, out_y };
    for (ggml_tensor * t : outputs) {
        ggml_set_output(t);
        ggml_build_forward_expand(gf, t);
    }

    std::vector<ggml_backend_t> backends = { backend };
    if (backend != cpu) {
        backends.push_back(cpu);
    }
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), 256, false, true));
    if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
        return false;
    }
    // the CUDA backend links the scratch as the extra of the MUL
    const ggml_tensor * scratch = (const ggml_tensor *) y->extra;
    if (backend != cpu && scratch != nullptr) {
        const char * s0 = (const char *) scratch->data;
        const char * b0 = (const char *) b->data;
        n_shared += s0 < b0 + ggml_nbytes(b) && b0 < s0 + ggml_nbytes(scratch);
    }
    const std::vector<float> data = random_data(rng, ggml_nelements(inp));
    ggml_backend_tensor_set(inp, data.data(), 0, ggml_nbytes(inp));
    if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS) {
        return false;
    }
    for (ggml_tensor * t : outputs) {
        res.emplace_back(ggml_nelements(t));
        ggml_backend_tensor_get(t, res.back().data(), 0, ggml_nbytes(t));
    }
    return true;
}

int main() {
    ggml_backend_load_all();

    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    int n_run = 0, n_fail = 0, n_shared = 0;

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU || (strcmp(reg, "CUDA") != 0 && strcmp(reg, "ROCm") != 0)) {
            continue;
        }
        ggml_backend_ptr gpu(ggml_backend_dev_init(dev, nullptr));

        for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q4_1 }) {
            for (int64_t n_tokens = 1; n_tokens <= 8; ++n_tokens) {
                for (int64_t n_out : { 32, 256, 512, 1024 }) {
                    for (bool soft_max : { false, true }) {
                        const test_case tc = { type, n_tokens, n_out, soft_max };
                        std::vector<std::vector<float>> r_gpu, r_cpu;
                        bool ok = run(gpu.get(), cpu.get(), tc, r_gpu, n_shared) && run(cpu.get(), cpu.get(), tc, r_cpu, n_shared);
                        double err = 0.0;
                        for (size_t k = 0; ok && k < r_gpu.size(); ++k) {
                            double diff = 0.0, ref = 0.0;
                            for (size_t j = 0; j < r_gpu[k].size(); ++j) {
                                const double d = (double) r_gpu[k][j] - r_cpu[k][j];
                                diff += d*d;
                                ref  += (double) r_cpu[k][j]*r_cpu[k][j];
                            }
                            // not std::max: it drops a NaN
                            const double nmse = diff/ref;
                            ok  = nmse < 5e-3;
                            err = nmse > err || std::isnan(nmse) ? nmse : err;
                        }
                        if (!ok) {
                            printf("%s: %s, %d tokens, %4d rows, soft_max %d: nmse %.2e: FAIL\n", ggml_backend_dev_name(dev),
                                    ggml_type_name(type), (int) n_tokens, (int) n_out, soft_max, err);
                        }
                        n_run++;
                        n_fail += !ok;
                    }
                }
            }
        }
    }
    if (n_run == 0) {
        printf("no CUDA or ROCm device, nothing to test\n");
    } else {
        printf("%d of %d cases passed, the output shared memory with the scratch in %d\n", n_run - n_fail, n_run, n_shared);
    }
    return n_fail == 0 ? 0 : 1;
}
