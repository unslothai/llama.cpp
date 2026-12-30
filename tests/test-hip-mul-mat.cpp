// SPDX-License-Identifier: AGPL-3.0-only
// Quantized matrix products with fixed data on a GPU: a hash of every result, its error against the exact product, its time.
// Two runs with other switches or libraries can be compared bit by bit (hashes) or value by value (--dump, --cmp).
//
// test-hip-mul-mat [--lib DIR] [--types q6_K,q8_0,...] [--shapes few|real|small] [--reps N] [--dump FILE | --cmp FILE] [--poke 1] [--pause N] [--guard 1]
//   The weights and the input end with the last byte of their own buffers, so that a read past the last block leaves the allocation.
//   --shapes small: 1 to 48 columns, as in writing and at the end of a prompt
//   --shapes real: the Q6_K matrices of Qwen4, Qwen3.x, Gemma-4 and Inkling files with whole and partly filled tiles
//   --poke 1:  one input value differs, the hashes must differ (control)
//   --pause N: N products of each type with random pauses of 0 to 200 ms before them, all must have the same bits
//   --guard 1: each product again with other bytes (0x00, 0xFF) around the weights and the input, all must have the same bits
//   --extreme 1: weights, scales and input at the ends of their ranges, so that the integer sums and their products with a scale are as large as they can be
//   --copies N: with --batch, N copies of the weights at different places in memory: the time does not depend on one lucky or unlucky place, and the weights
//                 come from memory as in writing, not from a cache
//   --cols A,B,...: other columns for --shapes small
//   --batch N: N products in one graph, the time is that of one of them (for products that are shorter than the start of a graph)

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

struct shape {
    int64_t k, rows, cols;
    int     n_expert; // 0: a dense product, else 8 experts per column
};

static std::string arg(int argc, char ** argv, const char * name, const char * def) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (!strcmp(argv[i], name)) {
            return argv[i + 1];
        }
    }
    return def;
}

static std::vector<float> normal(std::mt19937 & rng, const size_t n, const float sigma) {
    std::normal_distribution<float> d(0.0f, sigma);
    std::vector<float> f(n);
    for (float & v : f) {
        v = d(rng);
    }
    return f;
}

// quantized rows with extreme values: the float scales stay, the bytes of the integer scales and of the weights are all 0, all 1 or random, block by block
static void make_extreme(std::mt19937 & rng, const ggml_type type, std::vector<uint8_t> & q) {
    struct part { size_t d0, d1, s0, s1; }; // bytes [d0, d1) hold the float scales, [s0, s1) the integer scales
    part p = { 0, 2, 0, 0 };
    switch (type) {
        case GGML_TYPE_Q2_K:   p = { 80, 84, 0, 16 };     break;
        case GGML_TYPE_Q3_K:   p = { 108, 110, 96, 108 }; break;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:   p = { 0, 4, 4, 16 };       break;
        case GGML_TYPE_Q6_K:   p = { 208, 210, 192, 208 }; break;
        case GGML_TYPE_IQ4_XS: p = { 0, 2, 2, 8 };        break;
        case GGML_TYPE_IQ3_S:  p = { 0, 2, 106, 110 };    break;
        default: break;
    }
    const size_t nb = ggml_type_size(type);
    for (size_t b = 0; b + nb <= q.size(); b += nb) {
        const uint32_t kind = rng() % 3;
        for (size_t i = 0; i < nb; ++i) {
            if (i >= p.d0 && i < p.d1) {
                continue;
            }
            const uint8_t scale[4] = { 0x80, 0x7F, 0xFF, (uint8_t) rng() };
            q[b + i] = i >= p.s0 && i < p.s1 ? scale[rng() % 4] : kind == 0 ? 0x00 : kind == 1 ? 0xFF : (uint8_t) rng();
        }
    }
}

static uint64_t fnv(const std::vector<float> & v) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t * p = (const uint8_t *) v.data();
    for (size_t i = 0; i < v.size()*sizeof(float); ++i) {
        h = (h ^ p[i])*1099511628211ull;
    }
    return h;
}

struct product {
    ggml_context * cw = nullptr;
    ggml_context * cg = nullptr;
    std::vector<ggml_backend_buffer_t> bufs;
    ggml_gallocr_t ga = nullptr;
    ggml_cgraph * g = nullptr;
    ggml_tensor * dst = nullptr;
    double err = 0.0;

    // guard < 0: t ends at the end of a buffer of whole 2 MiB pages, else 1 MiB of bytes with this value lies on both sides of it
    void place(ggml_backend_t gpu, ggml_tensor * t, const int guard) {
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(gpu);
        const size_t al = ggml_backend_buft_get_alignment(buft), need = ggml_backend_buft_get_alloc_size(buft, t), pad = 1u << 20;
        const size_t size = guard < 0 ? GGML_PAD(need, 2*pad) : need + 2*pad;
        ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(buft, size);
        GGML_ASSERT(b);
        ggml_backend_buffer_clear(b, guard < 0 ? 0xFF : (uint8_t) guard);
        ggml_backend_tensor_alloc(b, t, (char *) ggml_backend_buffer_get_base(b) + (guard < 0 ? (size - need)/al*al : pad));
        bufs.push_back(b);
    }

    product(ggml_backend_t gpu, const ggml_type type, const shape & s, const bool poke, const int guard, const bool extreme, const int batch, const int copies = 1) {
        std::mt19937 rng((uint32_t) (s.k*31 + s.rows*7 + s.cols + type*1000003));
        const ggml_init_params ip = { ggml_tensor_overhead()*(16 + batch + copies) + ggml_graph_overhead(), nullptr, true };
        cw = ggml_init(ip);
        cg = ggml_init(ip);
        const int64_t ne = std::max(1, s.n_expert);
        ggml_tensor * w   = ggml_new_tensor_3d(cw, type, s.k, s.rows, ne);
        ggml_tensor * x   = s.n_expert ? ggml_new_tensor_3d(cw, GGML_TYPE_F32, s.k, 1, s.cols) : ggml_new_tensor_2d(cw, GGML_TYPE_F32, s.k, s.cols);
        ggml_tensor * ids = s.n_expert ? ggml_new_tensor_2d(cw, GGML_TYPE_I32, 8, s.cols) : nullptr;
        for (ggml_tensor * t : { w, x, ids }) {
            if (t) {
                place(gpu, t, guard);
            }
        }

        // rows of 256 random ones in another order and scale: no two tiles are equal and the start is quick
        const int64_t nb = std::min<int64_t>(256, s.rows);
        const std::vector<float> f = normal(rng, (size_t) (s.k*nb), 0.02f), im((size_t) s.k, 1.0f);
        const size_t row = ggml_row_size(type, s.k);
        std::vector<uint8_t> q(row*nb), wd(row*s.rows*ne);
        ggml_quantize_chunk(type, f.data(), q.data(), 0, nb, s.k, im.data());
        if (extreme) {
            make_extreme(rng, type, q);
        }
        auto base = [&](const int64_t e, const int64_t r) { return (r*(e % 5 + 1) + r/nb*13 + e) % nb; };
        for (int64_t e = 0; e < ne; ++e) {
            for (int64_t r = 0; r < s.rows; ++r) {
                memcpy(wd.data() + (e*s.rows + r)*row, q.data() + base(e, r)*row, row);
            }
        }
        ggml_backend_tensor_set(w, wd.data(), 0, wd.size());
        std::vector<ggml_tensor *> ws = { w };
        for (int c = 1; c < copies; ++c) {
            // a hole of 0 to 7 MiB between two copies
            bufs.push_back(ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(gpu), (size_t) (rng() % 1793 + 1)*4096));
            ws.push_back(ggml_new_tensor_3d(cw, type, s.k, s.rows, ne));
            place(gpu, ws.back(), guard);
            ggml_backend_tensor_set(ws.back(), wd.data(), 0, wd.size());
        }
        std::vector<float> xd = normal(rng, (size_t) (s.k*s.cols), 1.0f);
        if (extreme) { // every quantized input is 127 or -127: runs of 32 with one sign in even columns, single signs in odd ones
            float sign = 1.0f;
            for (size_t i = 0; i < xd.size(); ++i) {
                sign = i % 32 == 0 || (i/s.k) % 2 == 1 ? (rng() % 2 ? 1.0f : -1.0f) : sign;
                xd[i] = sign;
            }
        }
        if (poke) {
            uint32_t u;
            float & v = xd[(size_t) (s.cols > 1 ? s.k : 0) + 3];
            memcpy(&u, &v, 4);
            u ^= 1u << 22;
            memcpy(&v, &u, 4);
        }
        ggml_backend_tensor_set(x, xd.data(), 0, xd.size()*sizeof(float));
        std::vector<int32_t> idd;
        if (ids) {
            for (int64_t t = 0; t < s.cols; ++t) {
                for (int i = 0; i < 8; ++i) {
                    idd.push_back((int32_t) ((t*7 + i*(s.n_expert/8) + rng() % (s.n_expert/8)) % s.n_expert));
                }
            }
            ggml_backend_tensor_set(ids, idd.data(), 0, idd.size()*sizeof(int32_t));
        }
        dst = ids ? ggml_mul_mat_id(cg, w, x, ids) : ggml_mul_mat(cg, w, x);
        g   = ggml_new_graph(cg);
        ggml_build_forward_expand(g, dst);
        for (int i = 1; i < batch; ++i) {
            ggml_tensor * wi = ws[(size_t) i % ws.size()];
            ggml_build_forward_expand(g, ids ? ggml_mul_mat_id(cg, wi, x, ids) : ggml_mul_mat(cg, wi, x));
        }
        ga  = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        ggml_gallocr_alloc_graph(ga, g);

        // error of some values against the exact product of the stored weights
        const std::vector<float> r = compute(gpu);
        std::vector<float> wf((size_t) (s.k*nb));
        ggml_get_type_traits(type)->to_float(q.data(), wf.data(), s.k*nb);
        double num = 0.0, den = 0.0;
        for (int64_t t = 0; t < s.cols; t += std::max<int64_t>(1, s.cols/16)) {
            for (int64_t i = 0; i < s.rows; i += std::max<int64_t>(1, s.rows/61)) {
                const int     slot = (int) (t % 8);
                const int64_t e    = ids ? idd[(size_t) (t*8 + slot)] : 0;
                double v = 0.0;
                for (int64_t k = 0; k < s.k; ++k) {
                    v += (double) wf[(size_t) (base(e, i)*s.k + k)]*xd[(size_t) (t*s.k + k)];
                }
                const double got = r[(size_t) ((ids ? t*8 + slot : t)*s.rows + i)];
                num += (got - v)*(got - v);
                den += v*v;
            }
        }
        err = std::sqrt(num/den);
    }

    std::vector<float> compute(ggml_backend_t gpu) {
        ggml_backend_graph_compute(gpu, g);
        std::vector<float> r((size_t) ggml_nelements(dst));
        ggml_backend_tensor_get(dst, r.data(), 0, r.size()*sizeof(float));
        return r;
    }

    ~product() {
        ggml_gallocr_free(ga);
        for (ggml_backend_buffer_t b : bufs) {
            ggml_backend_buffer_free(b);
        }
        ggml_free(cw);
        ggml_free(cg);
    }
};

int main(int argc, char ** argv) {
    const std::string lib = arg(argc, argv, "--lib", "");
    lib.empty() ? ggml_backend_load_all() : ggml_backend_load_all_from_path(lib.c_str());
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!gpu) {
        gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
    }
    if (!gpu) {
        if (arg(argc, argv, "--cpu", "0") != "1") {
            printf("no GPU\n");
            return 2;
        }
        gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    }
    const std::string types = arg(argc, argv, "--types", "q6_K,q5_K,q4_K,q3_K,q2_K,iq4_xs,iq3_s,iq3_xxs,iq2_s,iq2_xs,iq2_xxs,q8_0") + ",";
    const std::string dump = arg(argc, argv, "--dump", ""), cmp = arg(argc, argv, "--cmp", "");
    const int  reps  = atoi(arg(argc, argv, "--reps", "20").c_str());
    const int  pause = atoi(arg(argc, argv, "--pause", "0").c_str());
    const bool poke  = arg(argc, argv, "--poke", "0") == "1";
    const bool guard = arg(argc, argv, "--guard", "0") == "1";
    const bool extreme = arg(argc, argv, "--extreme", "0") == "1";
    const int  batch = std::max(1, atoi(arg(argc, argv, "--batch", "1").c_str()));
    const int  copies = std::max(1, atoi(arg(argc, argv, "--copies", "1").c_str()));
    std::vector<shape> small;
    const std::string cols = arg(argc, argv, "--cols", "1,2,3,4,5,8,12,16,17,24,32,48");
    for (const char * c = cols.c_str(); *c; c += strcspn(c, ","), c += *c == ',') {
        small.push_back({ 2048, 2048, atoll(c), 0 });
        small.push_back({ 4096, 1024, atoll(c), 0 });
    }
    const std::vector<shape> few = {
        { 2048, 12288, 1024, 0 }, { 4096, 2048, 1024, 0 }, { 2048, 512, 1024, 0 }, { 256, 8192, 1024, 0 }, { 15360, 3840, 512, 0 }, { 2304, 384, 512, 0 },
        { 2048, 1000, 100, 0 }, { 2048, 2048, 48, 0 }, { 2048, 2048, 17, 0 }, { 2048, 2048, 8, 0 }, { 2048, 2048, 4, 0 }, { 2048, 2048, 3, 0 }, { 2048, 2048, 1, 0 },
        { 2048, 512, 1024, 64 }, { 512, 2048, 1024, 64 },
    };
    // the matrices that are stored as Q6_K in UD-IQ3_XXS, UD-Q3_K_XL, UD-Q4_K_XL and UD-Q5_K_XL files; 1024, 512 and 1120 tokens are the micro-batches Studio
    // sets, the others are rests of a prompt
    std::vector<shape> real;
    const int64_t kr[][2] = {
        { 2048, 12288 }, { 2048, 8192 }, { 2048, 4096 }, { 2048, 512 }, { 4096, 2048 }, { 512, 2048 }, { 256, 8192 },                         // Qwen4, Qwen3.6-35B
        { 4096, 12288 }, { 12288, 4096 }, { 4096, 8192 }, { 4096, 4096 }, { 4096, 1024 },                                                    // Qwen3.5-9B
        { 5120, 17408 }, { 17408, 5120 }, { 5120, 12288 }, { 5120, 10240 }, { 5120, 6144 }, { 6144, 5120 }, { 5120, 1024 },                  // Qwen3.8-27B
        { 3840, 15360 }, { 15360, 3840 }, { 3840, 8192 }, { 8192, 3840 }, { 3840, 2048 }, { 3840, 512 },                                     // Gemma-4-12B
        { 2816, 2112 }, { 2816, 4096 }, { 4096, 2816 }, { 2816, 2048 }, { 2304, 3072 }, { 3072, 2304 }, { 2304, 384 },        // Gemma-4-26B, Inkling 2
        { 2560, 10240 }, { 2560, 6144 }, { 6144, 2560 }, { 2560, 640 }, { 2560, 512 },                                                       // Qwen3.8-Flash-Next
    };
    const int64_t nc[] = { 1024, 1120, 512, 777, 130, 65, 33, 17 };
    for (size_t i = 0; i < sizeof(kr)/sizeof(kr[0]); ++i) {
        real.push_back({ kr[i][0], kr[i][1], nc[i % 3], 0 });
        real.push_back({ kr[i][0], kr[i][1], nc[3 + i % 5], 0 });
    }
    const std::vector<shape> & shapes = arg(argc, argv, "--shapes", "few") == "real" ? real : arg(argc, argv, "--shapes", "few") == "small" ? small : few;
    FILE * fd = dump.empty() ? nullptr : fopen(dump.c_str(), "wb");
    FILE * fc = cmp.empty() ? nullptr : fopen(cmp.c_str(), "rb");
    int bad = 0;
    printf("%s\n", ggml_backend_name(gpu));
    for (int ty = 0; ty < GGML_TYPE_COUNT; ++ty) {
        const ggml_type type = (ggml_type) ty;
        const char * name = ggml_type_name(type);
        if (!name || !*name || ("," + types).find("," + std::string(name) + ",") == std::string::npos) {
            continue;
        }
        for (const shape & s : shapes) {
            if (s.k % ggml_blck_size(type) != 0) {
                continue;
            }
            product p(gpu, type, s, poke, -1, extreme, batch, copies);
            const std::vector<float> r = p.compute(gpu);
            std::vector<double> us;
            for (int i = 0; i < reps; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                ggml_backend_graph_compute(gpu, p.g);
                us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(us.begin(), us.end());
            const double t = us.empty() ? 0.0 : us[us.size()/2]/batch, mac = (double) s.k*s.rows*s.cols*(s.n_expert ? 8 : 1);
            printf("%-6s k %5d rows %5d cols %4d experts %2d hash %016llx error %.5f time %9.1f us %6.2f GMAC/ms", name, (int) s.k, (int) s.rows, (int) s.cols, s.n_expert,
                (unsigned long long) fnv(r), p.err, t, t > 0.0 ? mac/t*1e-6 : 0.0);
            if (fd) {
                fwrite(r.data(), sizeof(float), r.size(), fd);
            }
            if (fc) {
                std::vector<float> o(r.size());
                if (fread(o.data(), sizeof(float), o.size(), fc) != o.size()) {
                    printf(" | --cmp file too short\n");
                    return 3;
                }
                double num = 0.0, den = 0.0;
                size_t neq = 0;
                for (size_t i = 0; i < r.size(); ++i) {
                    num += ((double) r[i] - o[i])*((double) r[i] - o[i]);
                    den += (double) o[i]*o[i];
                    neq += memcmp(&r[i], &o[i], 4) != 0;
                }
                printf(" | against file: %5.1f%% other bits, difference %.2e", 100.0*neq/r.size(), std::sqrt(num/den));
            }
            if (guard) {
                int wrong = 0;
                for (const int b : { 0x00, 0xFF }) {
                    product q(gpu, type, s, poke, b, extreme, 1);
                    const std::vector<float> v = q.compute(gpu);
                    wrong += memcmp(v.data(), r.data(), r.size()*sizeof(float)) != 0;
                }
                bad += wrong;
                printf(" | other bytes around it: %d of 2 wrong", wrong);
            }
            if (pause > 0 && s.cols >= 512) {
                std::mt19937 rng(7);
                const int ms[] = { 0, 1, 5, 20, 60, 200 };
                int wrong = 0;
                for (int i = 0; i < pause; ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(ms[rng() % 6]));
                    const std::vector<float> v = p.compute(gpu);
                    wrong += memcmp(v.data(), r.data(), r.size()*sizeof(float)) != 0;
                }
                bad += wrong;
                printf(" | after a pause: %d of %d wrong", wrong, pause);
            }
            printf("\n");
            fflush(stdout);
        }
    }
    if (fd) {
        fclose(fd);
    }
    if (fc) {
        fclose(fc);
    }
    ggml_backend_free(gpu);
    return bad ? 1 : 0;
}
