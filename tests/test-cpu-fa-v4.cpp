// SPDX-License-Identifier: AGPL-3.0-only
//
// GGML_CPU_FA_V4 on top of GGML_CPU_FA_DECODE_ROWS: four value rows per pass must give the same bytes as the stock CPU flash
// attention. The switches are read once per process, so the cases run in three child processes (no switch, DECODE_ROWS, both),
// and the parent compares the outputs bit for bit. The kernel must run in the third child only, on x86 with AVX2 and F16C.

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(_WIN32)
int main() {
    printf("test-cpu-fa-v4: skipped on Windows (needs fork)\n");
    return 0;
}
#else
#include <sys/wait.h>
#include <unistd.h>

struct fa_case {
    int D, H, Hkv, N, n_kv, n_cols, n_stream, nth;
    bool rows, sinks;
    float softcap, max_bias, hidden; // hidden: share of masked cells
};

static const fa_case cases[] = {
    //D    H  Hkv N  n_kv  cols  str nth rows   sinks  softcap max_bias hidden
    { 512, 16, 2, 4, 1500, 1536, 1, 4,  true,  false, 0.0f,  0.0f, 0.02f }, // Gemma-4 global, 4 queries
    { 512, 16, 2, 4, 1500, 1536, 1, 16, true,  false, 0.0f,  0.0f, 0.02f },
    { 256, 16, 8, 4, 1100, 1280, 1, 8,  true,  false, 0.0f,  0.0f, 0.02f }, // Gemma-4 SWA
    { 256, 16, 4, 3, 900,  1024, 1, 4,  true,  false, 0.0f,  0.0f, 0.02f },
    { 256, 24, 4, 3, 700,  768,  1, 8,  true,  true,  0.0f,  0.0f, 0.02f }, // sinks
    { 256, 16, 4, 1, 900,  1024, 1, 4,  true,  false, 0.0f,  0.0f, 0.02f }, // one query
    { 128, 32, 8, 2, 333,  512,  2, 3,  true,  false, 30.0f, 0.0f, 0.02f }, // 2 streams, softcap
    { 128, 8,  8, 7, 300,  300,  1, 2,  false, false, 0.0f,  0.0f, 0.02f }, // no GQA, no row list
    { 128, 8,  8, 5, 300,  300,  1, 2,  false, false, 0.0f,  8.0f, 0.02f }, // ALiBi slopes
    { 64,  12, 4, 6, 257,  257,  1, 3,  false, true,  0.0f,  0.0f, 0.02f },
    { 80,  8,  2, 4, 129,  129,  1, 2,  false, false, 0.0f,  0.0f, 0.02f },
    { 72,  8,  2, 4, 129,  129,  1, 2,  false, false, 0.0f,  0.0f, 0.02f }, // D is no multiple of 16: the kernel stays off
    { 256, 16, 4, 4, 515,  515,  1, 4,  false, false, 0.0f,  0.0f, 0.0f  }, // full groups of 4 value rows
    { 256, 16, 4, 4, 515,  515,  1, 4,  false, false, 0.0f,  0.0f, 0.5f  }, // most groups are cut short by the mask
};

static int n_quads = 0;

static void log_cb(enum ggml_log_level, const char * text, void *) {
    const char * q = strstr(text, "GGML_CPU_FA_V4 engaged") ? strstr(text, "quads=") : nullptr;
    n_quads += q ? atoi(q + 6) : 0;
}

static std::vector<float> run_case(const fa_case & c, uint32_t seed) {
    ggml_init_params ip = { (size_t) 8*c.D*c.n_kv*c.Hkv + (size_t) 8*c.D*c.N*c.H*c.n_stream + 256*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    const int k_streams = c.rows ? 1 : c.n_stream;
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.D, c.N, c.H, c.n_stream);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.D, c.n_kv, c.Hkv, k_streams);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.D, c.n_kv, c.Hkv, k_streams);
    for (int64_t i = 0; i < ggml_nelements(q); ++i) { ((float *) q->data)[i] = nd(rng); }
    for (ggml_tensor * t : { k, v }) {
        for (int64_t i = 0; i < ggml_nelements(t); ++i) { ((ggml_fp16_t *) t->data)[i] = ggml_fp32_to_fp16(nd(rng)); }
    }

    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.n_cols, c.N, 1, c.n_stream);
    ggml_tensor * list = c.rows ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_cols, c.n_stream) : nullptr;
    for (int s = 0; s < c.n_stream; ++s) {
        std::vector<int> perm(c.n_kv);
        for (int i = 0; i < c.n_kv; ++i) { perm[i] = i; }
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int col = 0; col < c.n_cols; ++col) {
            const bool pad = list && (col >= c.n_kv || ud(rng) < 0.03f);
            if (list) {
                ((int32_t *) list->data)[s*c.n_cols + col] = pad ? -1 : perm[col];
            }
            for (int t = 0; t < c.N; ++t) {
                const bool off = pad || col > c.n_cols - c.N + t || ud(rng) < c.hidden; // causal tail
                ((ggml_fp16_t *) mask->data)[(s*c.N + t)*c.n_cols + col] = ggml_fp32_to_fp16(off ? -INFINITY : c.max_bias > 0 ? -0.01f*col : 0.0f);
            }
        }
    }

    const float scale = 1.0f/sqrtf((float) c.D);
    ggml_tensor * out = list ? ggml_flash_attn_ext_rows(ctx, q, k, v, mask, list, scale, c.max_bias, c.softcap) :
                               ggml_flash_attn_ext     (ctx, q, k, v, mask,       scale, c.max_bias, c.softcap);
    if (c.sinks) {
        ggml_tensor * sk = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.H);
        for (int h = 0; h < c.H; ++h) { ((float *) sk->data)[h] = nd(rng); }
        ggml_flash_attn_ext_set_sinks(out, sk);
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    if (ggml_graph_compute_with_ctx(ctx, gf, c.nth) != GGML_STATUS_SUCCESS) {
        _exit(2);
    }
    std::vector<float> res((float *) out->data, (float *) out->data + ggml_nelements(out));
    ggml_free(ctx);
    return res;
}

int main() {
    const char * names[3] = { "no switch", "DECODE_ROWS", "DECODE_ROWS + V4" };
    const bool has_v4 = ggml_cpu_has_avx2() && ggml_cpu_has_f16c();
    std::vector<char> ref;
    for (int m = 0; m < 3; ++m) {
        FILE * f = tmpfile();
        if (!f) {
            printf("FAIL: no temporary file\n");
            return 1;
        }
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) {
            unsetenv("GGML_CPU_FA_DECODE_ROWS");
            unsetenv("GGML_CPU_FA_V4");
            if (m >= 1) { setenv("GGML_CPU_FA_DECODE_ROWS", "1", 1); }
            if (m == 2) { setenv("GGML_CPU_FA_V4", "trace", 1); }
            ggml_log_set(log_cb, nullptr);
            uint32_t seed = 1234;
            for (const fa_case & c : cases) {
                const std::vector<float> r = run_case(c, seed++);
                fwrite(r.data(), sizeof(float), r.size(), f);
            }
            fwrite(&n_quads, sizeof(int), 1, f);
            _exit(fflush(f) == 0 ? 0 : 3);
        }
        int st = 0;
        if (pid < 0 || waitpid(pid, &st, 0) != pid || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
            printf("FAIL: child %d (%s) ended with status %d\n", m, names[m], st);
            return 1;
        }
        fseek(f, 0, SEEK_END);
        std::vector<char> out((size_t) ftell(f));
        rewind(f);
        if (out.size() <= sizeof(int) || fread(out.data(), 1, out.size(), f) != out.size()) {
            printf("FAIL: no output from child %d (%s)\n", m, names[m]);
            return 1;
        }
        fclose(f);
        int quads = 0;
        memcpy(&quads, out.data() + out.size() - sizeof(int), sizeof(int));
        out.resize(out.size() - sizeof(int));
        if (m == 0) {
            ref = out;
        }
        printf("%s: %zu bytes, %s, groups of 4 value rows: %d\n", names[m], out.size(), out == ref ? "identical" : "DIFFERENT", quads);
        if (out != ref || (quads != 0) != (m == 2 && has_v4)) {
            printf("FAIL\n");
            return 1;
        }
    }
    printf("PASS\n");
    return 0;
}
#endif
