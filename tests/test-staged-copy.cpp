// SPDX-License-Identifier: AGPL-3.0-only
// Tensor data to the first GPU and back, from two threads at once: every byte must come back, and no byte beside the target may change.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

static constexpr uint8_t GUARD = 0xA5;

static int run(ggml_backend_t backend, const int seed) {
    int bad = 0;
    std::mt19937_64 rng(seed);
    const size_t cap = (70u << 20) + 4096;
    ggml_init_params params = { ggml_tensor_overhead()*8, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * t[3];
    for (ggml_tensor *& x : t) {
        x = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, cap);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<uint8_t> src(cap), dst(cap + 64), dev(cap);
    for (size_t i = 0; i + 8 <= cap; i += 8) {
        const uint64_t v = rng();
        memcpy(&src[i], &v, 8);
    }
    const auto check = [&](const char * what, const bool ok, const size_t size) {
        if (!ok) {
            printf("FAIL %s, %zu bytes, thread %d\n", what, size, seed);
            bad++;
        }
    };
    const size_t M = 1u << 20;
    const size_t sizes[] = { 1, 4095, 256*1024 - 1, 256*1024, 256*1024 + 1, M, 2*M - 1, 2*M, 2*M + 1, 8*M - 1, 8*M, 8*M + 1, 16*M + 3, 32*M, 32*M + 1, 40*M - 7, 64*M + 13, 70*M };
    for (const size_t size : sizes) {
        const size_t off_t = rng() % 4096, off_h = rng() % 64;
        ggml_backend_tensor_memset(t[0], 0, 0, cap);
        memset(dev.data(), 0, cap);
        ggml_backend_tensor_set(t[0], src.data() + off_h, off_t, size);
        memcpy(dev.data() + off_t, src.data() + off_h, size);
        memset(dst.data(), GUARD, dst.size());
        ggml_backend_tensor_get(t[0], dst.data() + off_h, off_t, size);
        bool ok = memcmp(dst.data() + off_h, dev.data() + off_t, size) == 0;
        for (size_t i = 0; i < 64; ++i) {
            ok = ok && (i >= off_h || dst[i] == GUARD) && (i + size >= dst.size() - off_h || dst[off_h + size + i] == GUARD || off_h + size + i >= dst.size());
        }
        check("set and get", ok, size);
        ggml_backend_tensor_get(t[0], dst.data(), 0, cap); // beside the target nothing changed
        check("beside the target", memcmp(dst.data(), dev.data(), cap) == 0, size);
    }
    // rows with gaps on both sides
    const size_t rows[][4] = { { 512, 2000, 768, 1024 }, { 100000, 300, 100352, 130000 }, { 9*M + 5, 4, 10*M, 9*M + 64 }, { 3000, 200, 3000, 3000 } }; // size, number, stride of the tensor, stride of the host
    for (const auto & r : rows) {
        ggml_backend_tensor_memset(t[1], 0, 0, cap);
        memset(dev.data(), 0, cap);
        ggml_backend_tensor_set_2d(t[1], src.data(), 128, r[0], r[1], r[2], r[3]);
        for (size_t i = 0; i < r[1]; ++i) {
            memcpy(dev.data() + 128 + i*r[2], src.data() + i*r[3], r[0]);
        }
        ggml_backend_tensor_get(t[1], dst.data(), 0, cap);
        check("set_2d", memcmp(dst.data(), dev.data(), cap) == 0, r[0]*r[1]);
        memset(dst.data(), GUARD, dst.size());
        ggml_backend_tensor_get_2d(t[1], dst.data(), 128, r[0], r[1], r[2], r[3]);
        bool ok = true;
        for (size_t i = 0; i < r[1]; ++i) {
            ok = ok && memcmp(dst.data() + i*r[3], src.data() + i*r[3], r[0]) == 0;
            for (size_t k = r[0]; k < r[3] && i + 1 < r[1]; ++k) {
                ok = ok && dst[i*r[3] + k] == GUARD;
            }
        }
        check("get_2d", ok, r[0]*r[1]);
    }
    // a state: many pieces of three tensors in one buffer
    for (int rep = 0; rep < 9; ++rep) {
        // CUDA copies 128 small pieces or more with a kernel, so the last ones have fewer
        const int n_get = rep < 6 ? 400 : 120;
        const int n_set = rep < 6 ? 4000 : 120;
        for (ggml_tensor * x : t) {
            ggml_backend_tensor_set(x, src.data(), 0, cap);
        }
        std::vector<const ggml_tensor *> ts;
        std::vector<size_t> offs, szs, data;
        size_t pos = rng() % 100;
        for (int i = 0; i < n_get; ++i) {
            const size_t n = i % 50 == 0 ? rng() % (4*M) : i % 7 == 0 ? 0 : rng() % 40000;
            if (pos + n > cap) {
                break;
            }
            ts.push_back(t[i % 3]);
            offs.push_back(rng() % (cap - n));
            szs.push_back(n);
            data.push_back(pos);
            pos += n;
        }
        memset(dst.data(), GUARD, dst.size());
        ggml_backend_tensor_get_n(ts.data(), dst.data(), offs.data(), szs.data(), data.data(), ts.size());
        bool ok = dst[pos] == GUARD;
        for (size_t i = 0; i < ts.size(); ++i) {
            ok = ok && memcmp(dst.data() + data[i], src.data() + offs[i], szs[i]) == 0;
        }
        check("get_n", ok, pos);

        // reads of the same bytes of the host: the last one wins
        const size_t n_same = 3*M + 5;
        ts.assign(12, t[0]);
        szs.assign(ts.size(), n_same);
        data.assign(ts.size(), 7);
        offs.clear();
        for (size_t i = 0; i < ts.size(); ++i) {
            offs.push_back(i*5*M);
        }
        memset(dst.data(), GUARD, dst.size());
        ggml_backend_tensor_get_n(ts.data(), dst.data(), offs.data(), szs.data(), data.data(), ts.size());
        check("get_n to the same place", memcmp(dst.data() + 7, src.data() + offs.back(), n_same) == 0 && dst[6] == GUARD && dst[7 + n_same] == GUARD, n_same);

        // and back: pieces that do not overlap, whole or as small as one row of a K/V cell
        for (ggml_tensor * x : t) {
            ggml_backend_tensor_memset(x, 0, 0, cap);
        }
        std::vector<ggml_tensor *> to;
        std::vector<std::vector<uint8_t>> want(3, std::vector<uint8_t>(cap, 0));
        offs.clear();
        szs.clear();
        data.clear();
        size_t at[3] = { 0, 0, 0 };
        pos = rng() % 100;
        for (int i = 0; i < n_set; ++i) {
            const size_t n = rep % 2 == 0 ? 544*(1 + rng() % 5) : i % 50 == 0 ? rng() % (4*M) : 1 + rng() % 9000;
            const int    k = i % 3;
            if (pos + n > cap || at[k] + n > cap) {
                break;
            }
            to.push_back(t[k]);
            offs.push_back(at[k]);
            szs.push_back(n);
            data.push_back(pos);
            memcpy(want[k].data() + at[k], src.data() + pos, n);
            at[k] += n + 544*(rng() % 4);
            pos += n + 12*(i % 2);
        }
        ggml_backend_tensor_set_n(to.data(), src.data(), offs.data(), szs.data(), data.data(), to.size());
        ok = true;
        for (int k = 0; k < 3; ++k) {
            ggml_backend_tensor_get(t[k], dst.data(), 0, cap);
            ok = ok && memcmp(dst.data(), want[k].data(), cap) == 0;
        }
        check("set_n", ok, pos);
    }
    {
        // small writes into a large one: the last one wins
        ggml_tensor * const to[]   = { t[0], t[0], t[0] };
        const size_t        offs[] = { 0, 4096, M };
        const size_t        szs[]  = { 2*M, 4096, 4096 };
        const size_t        data[] = { 0, 3*M, 4*M };
        ggml_backend_tensor_set_n(to, src.data(), offs, szs, data, 3);
        ggml_backend_tensor_get(t[0], dst.data(), 0, 2*M);
        memcpy(dev.data(), src.data(), 2*M);
        for (int i = 1; i < 3; ++i) {
            memcpy(dev.data() + offs[i], src.data() + data[i], szs[i]);
        }
        check("set_n into the same place", memcmp(dst.data(), dev.data(), 2*M) == 0, 2*M);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return bad;
}

// HIP and CUDA say once that it copies through the pinned buffer, and with how many pieces
static int g_pieces = 0;

static void on_log(ggml_log_level, const char * text, void *) {
    const char * p = strstr(text, "copies through a pinned buffer");
    const char * e = p != nullptr ? strstr(p, "engaged (") : nullptr;
    const char * c = e != nullptr ? strchr(e, ',') : nullptr;
    if (c != nullptr) {
        g_pieces = atoi(c + 1);
    }
}

int main() {
    ggml_backend_load_all();
    ggml_log_set(on_log, nullptr);
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev == nullptr) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    }
    if (dev == nullptr) {
        printf("no GPU, skipped\n");
        return 0;
    }
    int bad[2] = { 0, 0 };
    std::thread th[2];
    ggml_backend_t backends[2];
    for (ggml_backend_t & b : backends) {
        b = ggml_backend_dev_init(dev, nullptr);
    }
    for (int i = 0; i < 2; ++i) {
        th[i] = std::thread([&, i] { bad[i] = run(backends[i], i + 1); });
    }
    for (std::thread & x : th) {
        x.join();
    }
    for (ggml_backend_t b : backends) {
        ggml_backend_free(b);
    }
    printf("%s: %d failed\n", ggml_backend_dev_name(dev), bad[0] + bad[1]);
#ifdef __linux__
    if (strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "ROCm") == 0) {
        // not set: the link of the card decides
        const char * e   = getenv("GGML_HIP_STAGED_COPY");
        const bool   set = e != nullptr && *e != 0;
        const bool   ok  = !set || (atoi(e) == 0) == (g_pieces == 0);
        printf("GGML_HIP_STAGED_COPY=%s: first copy through the pinned buffer has %d pieces: %s\n", set ? e : "", g_pieces, ok ? "OK" : "FAIL");
        bad[0] += !ok;
    }
#endif
#if defined(__linux__) && defined(__x86_64__)
    if (strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0) {
        const char * e = getenv("GGML_CUDA_STAGED_COPY");
        if (e != nullptr && *e != 0) {
            const bool ok = (atoi(e) == 0) == (g_pieces == 0);
            printf("GGML_CUDA_STAGED_COPY=%s: first copy through the pinned buffer has %d pieces: %s\n", e, g_pieces, ok ? "OK" : "FAIL");
            bad[0] += !ok;
        }
    }
#endif
    return bad[0] + bad[1] == 0 ? 0 : 1;
}
