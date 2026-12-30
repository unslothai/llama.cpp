// SPDX-License-Identifier: AGPL-3.0-only
// GGML_CUDA_MMQ_PIPE_TMA: the pipelined 8-bit product of the CUDA backend must give the same bits when it loads its rows with raw tensor
// copies. The switch is read once per process, so the test starts itself twice, without and with it, and compares a checksum of every
// result. Products that must keep the old path (another width, too few inputs, tokens that are no multiple of 128) are among them. Every
// graph runs four times, so that a captured CUDA graph is replayed, and again with other inputs, with the weight tensor exchanged for one at
// another address and with the first one put back. All of it with CUDA graphs and without. On an RTX 50 the second process must say that the
// new path ran, elsewhere that it did not. Needs a CUDA device, else the test does nothing.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

struct tcase {
    int64_t k, rows, cols;
    bool    fast; // takes the new path on an RTX 50
};

// first the products that must keep the old path: the backend says once that the new one runs, and that must be at the first fast case
static const tcase CASES[] = {
    { 256,  8192,  2048, false }, { 2048, 8192, 887,  false }, { 2048, 8192,  2049, false }, { 2048, 2112, 2048, false }, { 4096, 2048, 8, false },
    { 2048, 12288, 2048, true  }, { 2048, 8192, 2048, true  }, { 4096, 2048,  2048, true  }, { 512,  2048, 2048, true  },
    { 2048, 12288, 4096, true  }, { 2048, 8192, 1536, true  },
};

static bool g_said = false;

static void on_log(ggml_log_level, const char * text, void *) {
    g_said = g_said || strstr(text, "loads by TMA") != nullptr;
}

static uint64_t fnv(const std::vector<uint8_t> & v) {
    uint64_t h = 1469598103934665603ull;
    for (uint8_t b : v) {
        h = (h ^ b)*1099511628211ull;
    }
    return h;
}

static int child(const char * path) {
    ggml_log_set(on_log, nullptr);
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !dev; ++i) {
        if (strncmp(ggml_backend_dev_name(ggml_backend_dev_get(i)), "CUDA", 4) == 0) {
            dev = ggml_backend_dev_get(i);
        }
    }
    std::ofstream out(path);
    if (!dev) {
        out << "none\n";
        return 0;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    std::mt19937 rng(1296);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (const tcase & c : CASES) {
        g_said = false;
        ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(ip));
        ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, c.k, c.rows);
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, c.k, c.rows);
        ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, c.k, c.cols);
        ggml_tensor * y = ggml_mul_mat(ctx.get(), w, x);
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
        if (!buf) {
            out << "no memory\n";
            return 1;
        }
        std::vector<float> f(c.k*64);
        for (float & v : f) {
            v = 0.05f*dist(rng);
        }
        const size_t rs = ggml_row_size(GGML_TYPE_Q8_0, c.k);
        std::vector<uint8_t> q(64*rs), all(ggml_nbytes(w));
        ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), q.data(), 0, 64, c.k, nullptr);
        for (ggml_tensor * t : { w, w2 }) {
            for (int64_t r = 0; r < c.rows; ++r) {
                memcpy(all.data() + r*rs, q.data() + (rng() % 64)*rs, rs);
            }
            ggml_backend_tensor_set(t, all.data(), 0, all.size());
        }
        std::vector<float> fx(c.k*c.cols);
        std::vector<uint8_t> res(ggml_nbytes(y));
        uint64_t h[4] = {};
        for (int input = 0; input < 4; ++input) { // 2: the input of 1 with the other weights, 3: with the first ones again
            if (input < 2) {
                for (float & v : fx) {
                    v = dist(rng);
                }
                ggml_backend_tensor_set(x, fx.data(), 0, ggml_nbytes(x));
            }
            y->src[0] = input == 2 ? w2 : w;
            for (int run = 0; run < 4; ++run) {
                if (ggml_backend_graph_compute(backend.get(), gf) != GGML_STATUS_SUCCESS) {
                    out << "failed\n";
                    return 1;
                }
            }
            ggml_backend_tensor_get(y, res.data(), 0, res.size());
            h[input] = fnv(res);
            char line[160];
            snprintf(line, sizeof(line), "K %" PRId64 " rows %" PRId64 " tokens %" PRId64 " input %d: %016" PRIx64 "\n", c.k, c.rows, c.cols, input, h[input]);
            out << line;
        }
        if (h[2] == h[1] || h[3] != h[1]) {
            out << "stale weights\n";
            return 1;
        }
        out << (g_said ? "tma\n" : "-\n");
    }
    out << "device " << ggml_backend_dev_description(dev) << "\n";
    return 0;
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static std::vector<std::string> lines_of(const std::string & self, const char * value) {
    const std::string path = std::string("test-cuda-q8-pipe-tma-") + value + ".txt";
    set_env("GGML_CUDA_MMQ_PIPE_TMA", value);
    std::string cmd = "\"" + self + "\" --child " + path;
#ifdef _WIN32
    cmd = "\"" + cmd + "\"";
#endif
    std::vector<std::string> res;
    if (std::system(cmd.c_str()) == 0) {
        std::ifstream in(path);
        for (std::string l; std::getline(in, l); ) {
            res.push_back(l);
        }
    }
    std::remove(path.c_str());
    return res;
}

static int compare(const std::string & self) {
    const std::vector<std::string> a = lines_of(self, "0"), b = lines_of(self, "1");
    if (a.empty() || b.empty() || a.size() != b.size()) {
        fprintf(stderr, "FAIL: a run did not finish\n");
        return 1;
    }
    if (a[0] == "none") {
        printf("no CUDA device, nothing tested\n");
        return 0;
    }
    int bad = 0, ran_at = -1, n_case = 0, first_fast = 0;
    while (!CASES[first_fast].fast) {
        ++first_fast;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == "-" || a[i] == "tma") {
            if (b[i] == "tma" && ran_at < 0) {
                ran_at = n_case;
            }
            bad += a[i] == "tma"; // the switch at 0 must keep the old path
            ++n_case;
        } else {
            const bool same = a[i] == b[i];
            printf("%s %s\n", same ? "same bits " : "DIFFERENT ", b[i].c_str());
            bad += !same;
        }
    }
    bool has = false; // cards of compute architecture 12.0 and 12.1
    for (const char * name : { "RTX 50", "Blackwell", "GB10" }) {
        has = has || a.back().find(name) != std::string::npos;
    }
    printf("new path: %s, first at case %d, card with it: %s\n", ran_at >= 0 ? "ran" : "did not run", ran_at, has ? "yes" : "no");
    if (ran_at != (has ? first_fast : -1)) {
        fprintf(stderr, "FAIL: the new path did not run where it should, or ran where it should not\n");
        return 1;
    }
    return bad ? 1 : 0;
}

int main(int argc, char ** argv) {
    if (argc == 3 && strcmp(argv[1], "--child") == 0) {
        return child(argv[2]);
    }
    int bad = 0;
    for (const bool graphs : { true, false }) {
        if (!graphs) {
            set_env("GGML_CUDA_DISABLE_GRAPHS", "1");
        }
        printf("CUDA graphs %s\n", graphs ? "as set" : "off");
        bad += compare(argv[0]);
    }
    printf("%s\n", bad ? "FAIL" : "OK");
    return bad ? 1 : 0;
}
