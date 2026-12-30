// SPDX-License-Identifier: AGPL-3.0-only
// GGML_CUDA_HC_UPMIX: the gate projection and the read of a prompt hyper-connection in one launch must give the bits of the two launches.
// A chain of Qwen4 blocks (post, norm, down product, gate product, read) with random weights runs in one process per value of the switch, as the
// backend reads it once. The parent compares the hashes of every mixed input and of the last streams. Times are medians of 30 runs.
// The backend logs only the first use in a process. Use --per-shape for a fresh process and an independent dispatch check at each width and norm.
// Needs a CUDA device from sm_80 on, else the test does nothing.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static bool g_named = false;

static void log_cb(enum ggml_log_level level, const char * text, void * user) {
    (void) level; (void) user;
    if (strstr(text, "GGML_CUDA_HC_UPMIX=") != nullptr) {
        g_named = true;
    }
}

static void put_env(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

static ggml_backend_dev_t cuda_dev() {
    ggml_backend_load_all();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (strncmp(ggml_backend_dev_name(dev), "CUDA", 4) == 0) {
            return dev;
        }
    }
    return nullptr;
}

static void fill(ggml_tensor * t, std::mt19937 & rng, const float sd) {
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<float> f((size_t) ggml_nelements(t));
    for (auto & v : f) { v = nd(rng); }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
        return;
    }
    std::vector<uint8_t> q(ggml_nbytes(t));
    ggml_quantize_chunk(t->type, f.data(), q.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

static constexpr int n_shapes = 14;

static int child(const char * out, int selected) {
    ggml_log_set(log_cb, nullptr);
    ggml_backend_dev_t dev = cuda_dev();
    if (dev == nullptr) {
        return 3;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend.get());
    constexpr int64_t n_embd = 2048, hc = 4, K = 256, n_blocks = 8;
    FILE * fo = fopen(out, selected > 0 ? "a" : "w");
    int shape = 0;
    for (const bool norm_hc : { false, true }) {
        for (const int64_t nt : { 100, 128, 500, 884, 1024, 1536, 2048 }) {
            if (selected >= 0 && shape++ != selected) {
                continue;
            }
            std::mt19937 rng((unsigned) (nt + norm_hc));
            ggml_context_ptr cw(ggml_init({ ggml_tensor_overhead()*64, nullptr, true })), ci(ggml_init({ ggml_tensor_overhead()*16, nullptr, true })),
                cg(ggml_init({ ggml_tensor_overhead()*512 + ggml_graph_overhead(), nullptr, true }));
            std::vector<ggml_tensor *> wn, wd, wu;
            for (int b = 0; b < n_blocks; ++b) {
                wn.push_back(norm_hc ? ggml_new_tensor_2d(cw.get(), GGML_TYPE_F32, n_embd, hc) : ggml_new_tensor_1d(cw.get(), GGML_TYPE_F32, n_embd));
                wd.push_back(ggml_new_tensor_2d(cw.get(), GGML_TYPE_Q8_0, n_embd*hc, K + hc));
                wu.push_back(ggml_new_tensor_2d(cw.get(), GGML_TYPE_Q8_0, K, n_embd*hc));
            }
            ggml_tensor * res  = ggml_new_tensor_3d(ci.get(), GGML_TYPE_F32, n_embd, hc, nt);
            ggml_tensor * cur  = ggml_new_tensor_2d(ci.get(), GGML_TYPE_F32, n_embd, nt);
            ggml_tensor * inj  = ggml_new_tensor_2d(ci.get(), GGML_TYPE_F32, hc, nt);
            ggml_backend_buffer_ptr bw(ggml_backend_alloc_ctx_tensors_from_buft(cw.get(), buft)), bi(ggml_backend_alloc_ctx_tensors_from_buft(ci.get(), buft));
            ggml_backend_buffer_set_usage(bw.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (int b = 0; b < n_blocks; ++b) {
                fill(wn[b], rng, 1.0f); fill(wd[b], rng, 0.05f); fill(wu[b], rng, 0.05f);
            }
            fill(res, rng, 1.0f); fill(cur, rng, 1.0f); fill(inj, rng, 1.0f);

            ggml_context * c = cg.get();
            ggml_cgraph * gf = ggml_new_graph(c);
            std::vector<ggml_tensor *> outs;
            for (int b = 0; b < n_blocks; ++b) {
                res = ggml_dsv4_hc_post(c, cur, res, ggml_scale(c, ggml_sigmoid(c, inj), 2.0f), nullptr);
                ggml_tensor * xn = ggml_reshape_2d(c, ggml_mul(c, ggml_rms_norm(c, res, 1e-6f), wn[b]), n_embd*hc, nt);
                ggml_tensor * x3 = ggml_reshape_3d(c, xn, n_embd, hc, nt);
                ggml_tensor * lo = ggml_scale(c, ggml_mul_mat(c, wd[b], xn), 1.0f/hc);
                inj = ggml_view_2d(c, lo, hc, nt, lo->nb[1], ggml_row_size(lo->type, K));
                ggml_tensor * g = ggml_mul_mat(c, wu[b], ggml_silu(c, ggml_view_2d(c, lo, K, nt, lo->nb[1], 0)));
                ggml_build_forward_expand(gf, x3);
                cur = ggml_dsv4_hc_pre_gated(c, x3, ggml_reshape_3d(c, g, n_embd, hc, nt), 1.0f/hc);
                ggml_build_forward_expand(gf, cur);
                ggml_tensor * keep = ggml_cont(c, cur); // a copy, so that the mixed input itself stays an ordinary node
                ggml_set_output(keep);
                ggml_build_forward_expand(gf, keep);
                outs.push_back(keep);
            }
            ggml_set_output(res);
            outs.push_back(res);
            ggml_gallocr_ptr ga(ggml_gallocr_new(buft));
            if (!ggml_gallocr_alloc_graph(ga.get(), gf)) {
                return 4;
            }
            std::vector<double> ms;
            for (int r = 0; r < 33; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                if (ggml_backend_graph_compute(backend.get(), gf) != GGML_STATUS_SUCCESS) {
                    return 5;
                }
                ggml_backend_synchronize(backend.get());
                if (r > 2) {
                    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                }
            }
            std::sort(ms.begin(), ms.end());
            uint64_t h = 1469598103934665603ull;
            for (ggml_tensor * t : outs) {
                std::vector<uint8_t> v(ggml_nbytes(t));
                ggml_backend_tensor_get(t, v.data(), 0, v.size());
                for (const uint8_t x : v) { h = (h ^ x)*1099511628211ull; }
            }
            fprintf(fo, "%d %d %016llx %.1f %d\n", (int) nt, (int) norm_hc, (unsigned long long) h, 1000.0*ms[ms.size()/2]/n_blocks, (int) g_named);
        }
    }
    fclose(fo);
    return 0;
}

int main(int argc, char ** argv) {
    if ((argc == 3 || argc == 4) && strcmp(argv[1], "--child") == 0) {
        return child(argv[2], argc == 4 ? std::atoi(argv[3]) : -1);
    }
    if (cuda_dev() == nullptr) {
        printf("test-cuda-hc-upmix: no CUDA device, nothing to do\n");
        return 0;
    }
    const bool per_shape = argc == 2 && strcmp(argv[1], "--per-shape") == 0;
    put_env("GGML_CUDA_HC_PROMPT_FUSE", "1");
    const std::string tmp = "test-cuda-hc-upmix.txt";
    std::vector<std::vector<std::string>> rows;
    int bad = 0;
    // 0 twice: the noise of the times
    for (const char * mode : { "0", "1", "2", "3", "0" }) {
        put_env("GGML_CUDA_HC_UPMIX", mode);
        const std::string cmd = "\"" + std::string(argv[0]) + "\" --child " + tmp;
        for (int j = 0; j < (per_shape ? n_shapes : 1); ++j) {
            const std::string args = per_shape ? " " + std::to_string(j) : "";
            const int rc = std::system((cmd + args).c_str());
            if (rc != 0) {
                printf("test-cuda-hc-upmix: FAIL, the run with GGML_CUDA_HC_UPMIX=%s ended with %d\n", mode, rc);
                return 1;
            }
        }
        FILE * f = fopen(tmp.c_str(), "r");
        int nt, nh, named; char hash[32]; float us; size_t i = 0;
        while (f != nullptr && fscanf(f, "%d %d %31s %f %d", &nt, &nh, hash, &us, &named) == 5) {
            if (rows.size() <= i) { rows.push_back({ hash, std::to_string(us) }); }
            const bool eq = rows[i][0] == hash;
            // In the short run, the first eligible case sets the marker for the remainder of this mode.
            const bool eng = named == (mode[0] != '0' && (per_shape ? nt >= 128 : i > 0));
            printf("test-cuda-hc-upmix: switch %s, %4d tokens, norm per stream %d: %7.1f us per block (off %7.1f), %s%s\n", mode, nt, nh, us, atof(rows[i][1].c_str()),
                eq ? "bits equal" : "BITS DIFFER", eng ? "" : ", LOG LINE WRONG");
            bad += !eq || !eng;
            ++i;
        }
        if (f != nullptr) { fclose(f); }
        bad += i != n_shapes;
    }
    remove(tmp.c_str());
    printf("test-cuda-hc-upmix: %s\n", bad ? "FAIL" : "OK");
    return bad != 0;
}
