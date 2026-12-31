// SPDX-License-Identifier: AGPL-3.0-only
//
// GGML_CPU_FA_DECODE_ROWS: the grouped few-query CPU flash attention must give the same bytes as the
// stock row-by-row path. The env switch is read once per process, so every case runs in two child
// processes (unset and =trace) and the parent compares the outputs bit for bit. The =trace child
// must log at least one engagement, the unset child none.
//
//   test-cpu-fa-decode-rows                 exactness, exit 0 = all cases identical and engaged
//   test-cpu-fa-decode-rows --bench [nth]   timing of model shapes in this process (set the env yourself)

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(_WIN32)
int main() {
    printf("test-cpu-fa-decode-rows: skipped on Windows (needs fork)\n");
    return 0;
}
#else
#include <sys/wait.h>
#include <unistd.h>

struct fa_case {
    int D, H, Hkv, N, n_kv, n_cols, n_stream, nth;
    bool rows, sinks, pos_mask;
    float softcap, max_bias;
};

static int g_engaged = 0;

static void log_cb(enum ggml_log_level level, const char * text, void * user) {
    (void) level; (void) user;
    if (strstr(text, "GGML_CPU_FA_DECODE_ROWS engaged")) {
        g_engaged++;
    }
}

// returns the dst bytes of one FLASH_ATTN_EXT node, or the time per call in us when reps > 0
static std::vector<float> run_case(const fa_case & c, uint32_t seed, int reps, double * us) {
    const size_t mem = (size_t) 2*c.D*c.n_kv*c.Hkv*2*2 + (size_t) c.D*c.N*c.H*c.n_stream*8 +
        (size_t) c.n_cols*64*c.n_stream*4 + (size_t) 512*1024*1024;
    ggml_init_params ip = { mem, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.D, c.N, c.H, c.n_stream);
    const int k_streams = c.rows ? 1 : c.n_stream;
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.D, c.n_kv, c.Hkv, k_streams);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.D, c.n_kv, c.Hkv, k_streams);

    for (int64_t i = 0; i < ggml_nelements(q); ++i) ((float *) q->data)[i] = nd(rng);
    for (int64_t i = 0; i < ggml_nelements(k); ++i) ((ggml_fp16_t *) k->data)[i] = ggml_fp32_to_fp16(nd(rng));
    for (int64_t i = 0; i < ggml_nelements(v); ++i) ((ggml_fp16_t *) v->data)[i] = ggml_fp32_to_fp16(nd(rng));

    ggml_tensor * mask = nullptr;
    ggml_tensor * kv_rows = nullptr;
    if (c.pos_mask) {
        // position list: n_kv key positions then N query positions (single stream, no row list)
        mask = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.n_kv + c.N);
        int32_t * pd = (int32_t *) mask->data;
        for (int i = 0; i < c.n_kv; ++i) pd[i] = ud(rng) < 0.05f ? -1 : i;
        for (int i = 0; i < c.N; ++i) pd[c.n_kv + i] = c.n_kv - c.N + i;
    } else {
        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.n_cols, c.N, 1, c.n_stream);
        ggml_fp16_t * md = (ggml_fp16_t *) mask->data;
        if (c.rows) {
            kv_rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_cols, c.n_stream);
        }
        for (int s = 0; s < c.n_stream; ++s) {
            std::vector<int> perm(c.n_kv);
            for (int i = 0; i < c.n_kv; ++i) perm[i] = i;
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int col = 0; col < c.n_cols; ++col) {
                const bool pad = c.rows && (col >= c.n_kv || ud(rng) < 0.03f);
                if (kv_rows) {
                    ((int32_t *) kv_rows->data)[s*c.n_cols + col] = pad ? -1 : perm[col % c.n_kv];
                }
                for (int t = 0; t < c.N; ++t) {
                    // causal tail: the last columns are visible only to the later queries
                    const bool causal_hidden = col >= c.n_cols - c.N + t + 1 && col < c.n_cols;
                    float m = (pad || causal_hidden || ud(rng) < 0.02f) ? -INFINITY : (c.max_bias > 0 ? -0.01f*col : 0.0f);
                    md[(s*c.N + t)*c.n_cols + col] = ggml_fp32_to_fp16(m);
                }
            }
        }
    }

    const float scale = 1.0f/sqrtf((float) c.D);
    ggml_tensor * out = kv_rows ?
        ggml_flash_attn_ext_rows(ctx, q, k, v, mask, kv_rows, scale, c.max_bias, c.softcap) :
        ggml_flash_attn_ext(ctx, q, k, v, mask, scale, c.max_bias, c.softcap);
    if (c.sinks) {
        ggml_tensor * sk = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.H);
        for (int h = 0; h < c.H; ++h) ((float *) sk->data)[h] = nd(rng);
        ggml_flash_attn_ext_set_sinks(out, sk);
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    if (ggml_graph_compute_with_ctx(ctx, gf, c.nth) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "compute failed\n");
        exit(2);
    }
    if (reps > 0) {
        std::vector<double> t;
        for (int r = 0; r < reps; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            ggml_graph_compute_with_ctx(ctx, gf, c.nth);
            t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        // fastest call: on a shared host preemptions only add time
        std::sort(t.begin(), t.end());
        us[0] = t[0];
        us[1] = t[t.size()/2];
    }
    std::vector<float> res((float *) out->data, (float *) out->data + ggml_nelements(out));
    ggml_free(ctx);
    return res;
}

// I32 position masks come from a separate change; trees without it abort in ggml_flash_attn_ext
static bool g_pos_mask_ok = true;

static bool probe_pos_mask() {
    const pid_t pid = fork();
    if (pid == 0) {
        FILE * null = freopen("/dev/null", "w", stderr);
        (void) null;
        ggml_init_params ip = { 16*1024*1024, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 1, 2, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 8, 2, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 8, 2, 1);
        ggml_tensor * m = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 8 + 1);
        ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f, 0.0f, 0.0f);
        ggml_free(ctx);
        _exit(0);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

static std::vector<fa_case> exact_cases() {
    std::vector<fa_case> cs;
    //            D    H  Hkv N  n_kv cols  str nth rows  sinks  pos    softcap max_bias
    cs.push_back({512, 16, 2, 4, 1500, 1536, 1, 4, true,  false, false, 0.0f,  0.0f}); // Gemma-4 global, MTP3 verify
    cs.push_back({512, 16, 2, 4, 1500, 1536, 1, 16, true, false, false, 0.0f,  0.0f});
    cs.push_back({256, 16, 8, 4, 1100, 1280, 1, 8, true,  false, false, 0.0f,  0.0f}); // Gemma-4 SWA
    cs.push_back({256, 16, 4, 3, 900,  1024, 1, 4, true,  false, false, 0.0f,  0.0f}); // Qwen3.5, MTP2 verify
    cs.push_back({256, 24, 4, 3, 700,  768,  1, 8, true,  true,  false, 0.0f,  0.0f}); // Qwen3.8-27B + sinks
    cs.push_back({256, 16, 4, 1, 900,  1024, 1, 4, true,  false, false, 0.0f,  0.0f}); // single query, few workers
    cs.push_back({128, 32, 8, 2, 333,  512,  2, 3, true,  false, false, 30.0f, 0.0f}); // 2 streams, softcap, odd nth
    cs.push_back({128, 8,  8, 7, 300,  300,  1, 2, false, false, false, 0.0f,  0.0f}); // no GQA, no row list
    cs.push_back({128, 8,  8, 5, 300,  300,  1, 2, false, false, false, 0.0f,  8.0f}); // ALiBi slopes
    cs.push_back({64,  12, 4, 6, 257,  257,  1, 3, false, true,  false, 0.0f,  0.0f}); // D 64, sinks
    cs.push_back({256, 16, 4, 3, 1000, 1000, 1, 4, false, false, true,  0.0f,  0.0f}); // I32 position mask
    cs.push_back({80,  8,  2, 4, 129,  129,  1, 2, false, false, false, 0.0f,  0.0f}); // D 80: AVX2 tail
    if (!g_pos_mask_ok) {
        cs.erase(std::remove_if(cs.begin(), cs.end(), [](const fa_case & c) { return c.pos_mask; }), cs.end());
    }
    return cs;
}

static int child(const char * path, const char * mode) {
    if (mode) setenv("GGML_CPU_FA_DECODE_ROWS", mode, 1); else unsetenv("GGML_CPU_FA_DECODE_ROWS");
    ggml_log_set(log_cb, nullptr);
    FILE * f = fopen(path, "wb");
    if (!f) return 3;
    const auto cs = exact_cases();
    for (size_t i = 0; i < cs.size(); ++i) {
        const auto r = run_case(cs[i], 1234 + (uint32_t) i, 0, nullptr);
        fwrite(r.data(), sizeof(float), r.size(), f);
    }
    fwrite(&g_engaged, sizeof(int), 1, f);
    fclose(f);
    return 0;
}

static std::vector<char> slurp(const std::string & p) {
    std::vector<char> b;
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) return b;
    char buf[1 << 16];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) b.insert(b.end(), buf, buf + n);
    fclose(f);
    return b;
}

static int bench(int nth) {
    const char * env = getenv("GGML_CPU_FA_DECODE_ROWS");
    struct shape { const char * name; int D, H, Hkv, N, n_kv; };
    const shape shapes[] = {
        {"gemma4-global-v4", 512, 16, 2, 4, 4096},  {"gemma4-global-v4", 512, 16, 2, 4, 16384},
        {"gemma4-global-v4", 512, 16, 2, 4, 32768}, {"gemma4-global-d1", 512, 16, 2, 1, 16384},
        {"gemma4-swa-v4",    256, 16, 8, 4, 1280},  {"qwen35-9b-v3",     256, 16, 4, 3, 16384},
        {"qwen38-27b-v3",    256, 24, 4, 3, 16384}, {"qwen35-9b-d1",     256, 16, 4, 1, 8192},
    };
    for (const auto & s : shapes) {
        fa_case c = {s.D, s.H, s.Hkv, s.N, s.n_kv, s.n_kv, 1, nth, true, false, false, 0.0f, 0.0f};
        double us[2] = {0, 0};
        run_case(c, 7, 40, us);
        const double kv_mb = 2.0*s.D*s.n_kv*s.Hkv*2/1e6;
        printf("bench mode=%s nth=%d %-18s D=%d H=%d Hkv=%d N=%d n_kv=%d  min %9.1f us  median %9.1f us  %6.2f GB/s(KV once, min)\n",
            env ? env : "unset", nth, s.name, s.D, s.H, s.Hkv, s.N, s.n_kv, us[0], us[1], kv_mb/us[0]*1e3);
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc >= 2 && strcmp(argv[1], "--bench") == 0) {
        return bench(argc >= 3 ? atoi(argv[2]) : 8);
    }
    g_pos_mask_ok = probe_pos_mask();
    if (!g_pos_mask_ok) {
        printf("I32 position masks not supported by this tree, that case is skipped\n");
    }
    char dir[] = "/tmp/fadrXXXXXX";
    if (!mkdtemp(dir)) return 3;
    const std::string pa = std::string(dir) + "/a.bin", pb = std::string(dir) + "/b.bin";
    const char * modes[2] = { nullptr, "trace" };
    const std::string paths[2] = { pa, pb };
    for (int m = 0; m < 2; ++m) {
        const pid_t pid = fork();
        if (pid == 0) _exit(child(paths[m].c_str(), modes[m]));
        int st = 0;
        waitpid(pid, &st, 0);
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
            printf("FAIL: child %d exited abnormally (%d)\n", m, st);
            return 1;
        }
    }
    const auto a = slurp(pa), b = slurp(pb);
    unlink(pa.c_str()); unlink(pb.c_str()); rmdir(dir);
    if (a.size() != b.size() || a.size() < sizeof(int)) {
        printf("FAIL: output sizes %zu vs %zu\n", a.size(), b.size());
        return 1;
    }
    int ea, eb;
    memcpy(&ea, a.data() + a.size() - sizeof(int), sizeof(int));
    memcpy(&eb, b.data() + b.size() - sizeof(int), sizeof(int));
    const size_t nbytes = a.size() - sizeof(int);
    size_t diff = 0;
    for (size_t i = 0; i < nbytes; ++i) diff += a[i] != b[i];
    const size_t n_cases = exact_cases().size();
    printf("cases %zu, output bytes %zu, differing bytes %zu, engaged lines: unset %d, trace %d\n",
        n_cases, nbytes, diff, ea, eb);
    if (diff != 0) { printf("FAIL: not bit-identical\n"); return 1; }
    if (ea != 0)   { printf("FAIL: engaged without the switch\n"); return 1; }
    if (eb == 0)   { printf("FAIL: never engaged with the switch\n"); return 1; }
    printf("PASS\n");
    return 0;
}
#endif
