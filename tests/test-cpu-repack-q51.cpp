// SPDX-License-Identifier: AGPL-3.0-only
// GGML_CPU_REPACK_Q51: q5_1 expert banks in the interleaved layout give the bytes of the plain ones.
// With arguments "bench THREADS SECONDS WIDTHS" it times MUL_MAT_ID on banks larger than the caches: "RES width us_per_op".
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static ggml_backend_buffer_type_t repack_buft() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto get = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    if (get != nullptr) {
        for (ggml_backend_buffer_type_t * b = get(dev); b != nullptr && *b != nullptr; ++b) {
            if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) {
                return *b;
            }
        }
    }
    return nullptr;
}

struct bank {
    ggml_context * ctx;
    ggml_tensor  * w;
    ggml_backend_buffer_t buf;
    bank(ggml_backend_buffer_type_t buft, int64_t k, int64_t n, int64_t e, const std::vector<uint8_t> & data) {
        ctx = ggml_init({ ggml_tensor_overhead()*2, nullptr, true });
        w   = ggml_new_tensor_3d(ctx, GGML_TYPE_Q5_1, k, n, e);
        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        GGML_ASSERT(buf != nullptr);
        if (buft == ggml_backend_cpu_buffer_type() || w->extra != nullptr) {
            ggml_backend_tensor_set(w, data.data(), 0, data.size());
        }
    }
    ~bank() {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
};

static std::vector<uint8_t> weights(int64_t k, int64_t n, int64_t e, uint32_t seed) {
    std::vector<uint8_t> res(ggml_row_size(GGML_TYPE_Q5_1, k)*n*e);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < res.size(); i += 24) {
        const uint16_t d = rng() % 256 == 0 ? 0 : 0x1800 + rng() % 4096;
        const uint16_t m = 0xb000 + rng() % 1024;
        memcpy(&res[i], &d, 2);
        memcpy(&res[i + 2], &m, 2);
        for (size_t j = 4; j < 24; j += 4) {
            const uint32_t u = rng();
            memcpy(&res[i + j], &u, 4);
        }
    }
    return res;
}

struct run {
    ggml_context * ctx;
    ggml_tensor * x, * ids;
    std::vector<ggml_tensor *> y;
    std::vector<ggml_cgraph *> g;
    // one graph per bank
    run(const std::vector<ggml_tensor *> & w, int n_used, int nt, bool per_expert, uint32_t seed) {
        ctx = ggml_init({ (size_t) 64*1024*1024 + (size_t) (nt*n_used*(w[0]->ne[0] + w[0]->ne[1]*w.size())*4), nullptr, false });
        x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w[0]->ne[0], per_expert ? n_used : 1, nt);
        ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, nt);
        std::mt19937 rng(seed);
        std::normal_distribution<float> dist;
        for (int64_t i = 0; i < ggml_nelements(x); ++i) {
            ((float *) x->data)[i] = i < 32 ? 0.0f : dist(rng);
        }
        for (ggml_tensor * t : w) {
            y.push_back(ggml_mul_mat_id(ctx, t, x, ids));
            g.push_back(ggml_new_graph(ctx));
            ggml_build_forward_expand(g.back(), y.back());
        }
    }
    ~run() { ggml_free(ctx); }
    // distinct experts per token, as the router gives them; share: each token keeps this many of the first token
    void route(std::mt19937 & rng, int n_expert, int share, bool sparse) {
        std::vector<int32_t> e(n_expert);
        int32_t * id = (int32_t *) ids->data;
        const int n_used = ids->ne[0];
        for (int t = 0; t < ids->ne[1]; ++t) {
            for (int i = 0; i < n_expert; ++i) {
                e[i] = i;
            }
            std::shuffle(e.begin(), e.end(), rng);
            for (int i = 0, k = 0; i < n_used; ++i) {
                if (t > 0 && i < share) {
                    id[t*n_used + i] = id[i];
                    continue;
                }
                while (t > 0 && std::find(id, id + share, e[k]) != id + share) {
                    ++k;
                }
                id[t*n_used + i] = e[k++];
            }
        }
        for (int i = 0; sparse && i < n_used*ids->ne[1]; i += 3) {
            id[i] = -1;
        }
    }
};

int main(int argc, char ** argv) {
    if (getenv("GGML_CPU_REPACK_Q51") == nullptr) {
#if defined(_WIN32)
        _putenv_s("GGML_CPU_REPACK_Q51", "1");
#else
        setenv("GGML_CPU_REPACK_Q51", "1", 0);
#endif
    }
    const bool bench = argc == 5 && strcmp(argv[1], "bench") == 0;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_buffer_type_t raw = ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_type_t rep = repack_buft();
    const bool on = atoi(getenv("GGML_CPU_REPACK_Q51")) == 1;

    if (bench) {
        const int n_layer = 5; // 5 x 190 MB
        const std::vector<uint8_t> data = weights(704, 2816, 128, 1);
        std::vector<bank *> banks;
        std::vector<ggml_tensor *> w;
        for (int i = 0; i < n_layer; ++i) {
            banks.push_back(new bank(on ? rep : raw, 704, 2816, 128, data));
            w.push_back(banks.back()->w);
        }
        GGML_ASSERT(!on || w[0]->extra != nullptr);
        ggml_backend_cpu_set_n_threads(cpu, atoi(argv[2]));
        for (char * p = strtok(argv[4], ","); p != nullptr; p = strtok(nullptr, ",")) {
            const int nt = atoi(p);
            run r(w, 8, nt, true, 7);
            std::mt19937 rng(11);
            std::vector<double> us;
            double sum = 0;
            for (int i = 0; sum < atof(argv[3])*1e6 || i < 4*n_layer; ++i) {
                if (i % n_layer == 0) {
                    r.route(rng, 128, nt > 1 && nt <= 8 ? 3 : 0, false);
                }
                const auto t0 = std::chrono::steady_clock::now();
                GGML_ASSERT(ggml_backend_graph_compute(cpu, r.g[i % n_layer]) == GGML_STATUS_SUCCESS);
                us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                sum += us.back();
            }
            std::sort(us.begin(), us.end());
            printf("RES %d %.2f\n", nt, us[us.size()/2]);
            fflush(stdout);
        }
        return 0;
    }

    int n_run = 0;
    for (const auto & [k, n, e] : std::vector<std::array<int64_t, 3>>{ { 704, 2816, 16 }, { 640, 2048, 9 }, { 32, 16, 40 }, { 1280, 48, 12 } }) {
        const std::vector<uint8_t> data = weights(k, n, e, (uint32_t) (k + n));
        if (rep == nullptr) {
            break;
        }
        bank a(raw, k, n, e, data);
        bank b(rep, k, n, e, data);
        if (b.w->extra == nullptr) {
            break;
        }
        std::mt19937 rng(5);
        for (int nt : { 1, 2, 3, 4, 5, 8, 33 }) {
            for (int mode = 0; mode < 3; ++mode) {
                run r({ a.w, b.w }, 4, nt, mode != 1, (uint32_t) (nt*7 + mode));
                r.route(rng, (int) e, mode == 0 ? 2 : 0, mode == 2);
                for (int th : { 1, 3 }) {
                    ggml_backend_cpu_set_n_threads(cpu, th);
                    memset(r.y[0]->data, 0x55, ggml_nbytes(r.y[0]));
                    memset(r.y[1]->data, 0xaa, ggml_nbytes(r.y[1]));
                    GGML_ASSERT(ggml_backend_supports_op(cpu, r.y[1]));
                    GGML_ASSERT(ggml_backend_graph_compute(cpu, r.g[0]) == GGML_STATUS_SUCCESS);
                    GGML_ASSERT(ggml_backend_graph_compute(cpu, r.g[1]) == GGML_STATUS_SUCCESS);
                    if (memcmp(r.y[0]->data, r.y[1]->data, ggml_nbytes(r.y[0])) != 0) {
                        printf("FAIL %dx%dx%d, %d tokens, mode %d, %d threads\n", (int) k, (int) n, (int) e, nt, mode, th);
                        return 1;
                    }
                    ++n_run;
                }
            }
        }
    }
    printf(n_run > 0 ? "%d cases OK\n" : "SKIP: no packed q5_1 layout for this CPU (%d)\n", n_run);
    ggml_backend_free(cpu);
    return 0;
}
