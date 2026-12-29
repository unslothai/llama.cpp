// SPDX-License-Identifier: AGPL-3.0-only
// Qwen4 attention layers: the q, k, v projections run on a second stream beside the indexer (ggml_cuda_mixer_stream_plan).
// With a quantized K/V cache q, k and v are also multiplied by a Hadamard matrix. The plan has to find the projections behind it:
// the same number of regions with every type of the cache, and the same bits as with GGML_CUDA_DISABLE_MIXER_STREAM=1.
// Every case is a process of its own, because the plan reads its switch once.

#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static constexpr int N_HEAD_DIM = 256;
static constexpr int N_HEAD     = 4;
static constexpr int N_EMBD     = 512;
static constexpr int N_KV       = 256;
static constexpr int N_LAYER    = 3;

static int n_regions = 0;

static void log_cb(ggml_log_level level, const char * text, void *) {
    const char * p = strstr(text, " attention regions split from their indexer");
    if (p != nullptr) {
        while (p > text && p[-1] >= '0' && p[-1] <= '9') {
            p--;
        }
        n_regions = atoi(p);
    }
    if (level >= GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

static uint32_t seed = 1;

static void fill(ggml_tensor * t, float scale) {
    std::vector<float> v(ggml_nelements(t));
    for (float & x : v) {
        seed = seed*1664525u + 1013904223u;
        x    = ((float) (seed >> 8)/(1u << 24) - 0.5f)*scale;
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        return;
    }
    std::vector<uint8_t> q(ggml_nbytes(t));
    ggml_quantize_chunk(t->type, v.data(), q.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

static void fill_hadamard(ggml_tensor * t) {
    const int n = t->ne[0];
    std::vector<float> h(n*n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            int bits = 0;
            for (int b = i & j; b != 0; b >>= 1) {
                bits += b & 1;
            }
            h[i*n + j] = (bits & 1 ? -1.0f : 1.0f)/sqrtf((float) n);
        }
    }
    ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
}

static ggml_tensor * rotate(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * rot) {
    ggml_tensor * res = ggml_mul_mat(ctx, rot, ggml_reshape_2d(ctx, cur, rot->ne[0], ggml_nelements(cur)/rot->ne[0]));
    ggml_mul_mat_set_hint(res, GGML_HINT_SRC0_IS_HADAMARD);
    return ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);
}

// prints the number of regions and a checksum of the output bits
static int run_case(ggml_backend_dev_t dev, ggml_type type_kv, int n_tokens) {
    ggml_log_set(log_cb, nullptr);
    ggml_backend_t backends[2] = { ggml_backend_dev_init(dev, nullptr), ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr) };

    ggml_init_params params_w = { ggml_tensor_overhead()*64, nullptr, true };
    ggml_context * ctx_w = ggml_init(params_w);
    struct layer { ggml_tensor * wi, * wq, * wk, * wv, * wo, * k, * v; } layers[N_LAYER];
    for (layer & l : layers) {
        l.wi = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q4_0, N_EMBD, 128);
        l.wq = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q8_0, N_EMBD, N_HEAD_DIM*N_HEAD);
        l.wk = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q8_0, N_EMBD, N_HEAD_DIM*N_HEAD);
        l.wv = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q8_0, N_EMBD, N_HEAD_DIM*N_HEAD);
        l.wo = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q8_0, N_HEAD_DIM*N_HEAD, N_EMBD);
        l.k  = ggml_new_tensor_2d(ctx_w, type_kv, N_HEAD_DIM*N_HEAD, N_KV);
        l.v  = ggml_new_tensor_2d(ctx_w, type_kv, N_HEAD_DIM*N_HEAD, N_KV);
    }
    ggml_tensor * rot  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N_HEAD_DIM, N_HEAD_DIM);
    ggml_tensor * rotv = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, 64, 64);
    ggml_tensor * inp  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N_EMBD, n_tokens);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, N_KV, n_tokens);
    ggml_tensor * idxs = ggml_new_tensor_1d(ctx_w, GGML_TYPE_I64, n_tokens);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_w, backends[0]);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_clear(buf, 0);
    for (layer & l : layers) {
        for (ggml_tensor * t : { l.wi, l.wq, l.wk, l.wv, l.wo }) {
            fill(t, 0.2f);
        }
    }
    fill(inp, 1.0f);
    fill_hadamard(rot);
    fill_hadamard(rotv);

    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, true);
    const bool quantized = ggml_is_quantized(type_kv);
    uint64_t   sum       = 14695981039346656037ull;
    for (int step = 0; step < 6; ++step) { // the later steps replay the captured graph
        std::vector<int64_t> cells(n_tokens);
        for (int i = 0; i < n_tokens; ++i) {
            cells[i] = step*n_tokens + i;
        }
        ggml_backend_tensor_set(idxs, cells.data(), 0, ggml_nbytes(idxs));

        ggml_init_params params_g = { ggml_tensor_overhead()*512 + ggml_graph_overhead_custom(512, false), nullptr, true };
        ggml_context * ctx = ggml_init(params_g);
        ggml_cgraph *  gf  = ggml_new_graph_custom(ctx, 512, false);
        ggml_tensor *  cur = ggml_scale(ctx, inp, 0.5f);
        for (int il = 0; il < N_LAYER; ++il) {
            const layer & l = layers[il];
            ggml_tensor * x = ggml_rms_norm(ctx, cur, 1e-6f);
            ggml_build_forward_expand(gf, x);
            ggml_tensor * ik = ggml_mul_mat(ctx, l.wi, x);
            ggml_format_name(ik, "indexer_k_raw-%d", il);
            ik = ggml_rms_norm(ctx, ik, 1e-6f);
            ggml_build_forward_expand(gf, ik);

            ggml_tensor * q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.wq, x), N_HEAD_DIM, N_HEAD, n_tokens);
            ggml_tensor * k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.wk, x), N_HEAD_DIM, N_HEAD, n_tokens);
            ggml_tensor * v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.wv, x), N_HEAD_DIM, N_HEAD, n_tokens);
            q = ggml_rms_norm(ctx, q, 1e-6f);
            k = ggml_rms_norm(ctx, k, 1e-6f);
            if (quantized) {
                q = rotate(ctx, q, rot);
                k = rotate(ctx, k, rot);
                v = rotate(ctx, v, rotv);
            }
            ggml_build_forward_expand(gf, q);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, l.k, ggml_reshape_2d(ctx, k, N_HEAD_DIM*N_HEAD, n_tokens), idxs));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, l.v, ggml_reshape_2d(ctx, v, N_HEAD_DIM*N_HEAD, n_tokens), idxs));

            const auto cache = [&](ggml_tensor * t) {
                return ggml_permute(ctx, ggml_view_3d(ctx, t, N_HEAD_DIM, N_HEAD, N_KV, ggml_row_size(type_kv, N_HEAD_DIM), t->nb[1], 0), 0, 2, 1, 3);
            };
            ggml_tensor * a = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), cache(l.k), cache(l.v), mask, 1.0f/16.0f, 0.0f, 0.0f);
            if (quantized) {
                a = rotate(ctx, a, rotv);
            }
            a   = ggml_mul_mat(ctx, l.wo, ggml_reshape_2d(ctx, a, N_HEAD_DIM*N_HEAD, n_tokens));
            cur = ggml_add(ctx, a, ggml_repeat(ctx, ggml_mean(ctx, ik), a));
        }
        ggml_build_forward_expand(gf, cur);
        ggml_backend_sched_reset(sched);
        if (!ggml_backend_sched_alloc_graph(sched, gf) || ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
            printf("compute failed\n");
            return 1;
        }
        std::vector<float> out(ggml_nelements(cur));
        ggml_backend_tensor_get(cur, out.data(), 0, ggml_nbytes(cur));
        for (const float f : out) {
            if (!std::isfinite(f)) {
                printf("not a number\n");
                return 1;
            }
            uint32_t b;
            memcpy(&b, &f, 4);
            sum = (sum ^ b)*1099511628211ull;
        }
        ggml_free(ctx);
    }
    printf("CASE %d %016llx\n", n_regions, (unsigned long long) sum);
    fflush(stdout);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    ggml_backend_free(backends[0]);
    ggml_backend_free(backends[1]);
    return 0;
}

static bool child(const std::string & exe, ggml_type type, int n_tokens, bool off, int & regions, unsigned long long & sum) {
#ifdef _WIN32
    _putenv_s("GGML_CUDA_DISABLE_MIXER_STREAM", off ? "1" : "");
    FILE * f = _popen(("\"\"" + exe + "\" " + std::to_string((int) type) + " " + std::to_string(n_tokens) + "\"").c_str(), "r");
#else
    if (off) {
        setenv("GGML_CUDA_DISABLE_MIXER_STREAM", "1", 1);
    } else {
        unsetenv("GGML_CUDA_DISABLE_MIXER_STREAM");
    }
    FILE * f = popen(("'" + exe + "' " + std::to_string((int) type) + " " + std::to_string(n_tokens)).c_str(), "r");
#endif
    if (f == nullptr) {
        return false;
    }
    char line[256];
    bool ok = false;
    while (fgets(line, sizeof(line), f) != nullptr) {
        ok = sscanf(line, "CASE %d %llx", &regions, &sum) == 2 || ok;
    }
#ifdef _WIN32
    return _pclose(f) == 0 && ok;
#else
    return pclose(f) == 0 && ok;
#endif
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && dev == nullptr; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (strncmp(ggml_backend_dev_name(d), "CUDA", 4) == 0) {
            dev = d;
        }
    }
    if (dev == nullptr) {
        printf("no CUDA device, skipped\n");
        return 0;
    }
    if (argc == 3) {
        return run_case(dev, (ggml_type) atoi(argv[1]), atoi(argv[2]));
    }

    int n_fail = 0;
    for (const ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q4_0 }) {
        for (const int n_tokens : { 1, 3, 4 }) {
            int                r_on = -1, r_off = -1;
            unsigned long long s_on = 0, s_off = 1;
            const bool ran = child(argv[0], type, n_tokens, false, r_on, s_on) && child(argv[0], type, n_tokens, true, r_off, s_off);
            const bool ok  = ran && r_on == N_LAYER && r_off == 0 && s_on == s_off;
            printf("%-5s %d tokens: %d of %d regions, %d with the switch off, %s: %s\n", ggml_type_name(type), n_tokens, r_on, N_LAYER, r_off,
                    s_on == s_off ? "same bits" : "OTHER BITS", ok ? "OK" : "FAIL");
            n_fail += !ok;
        }
    }
    printf("%d failed\n", n_fail);
    return n_fail == 0 ? 0 : 1;
}
