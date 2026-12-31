// SPDX-License-Identifier: AGPL-3.0-only
//
// CPU test of the GGML_HIP_MMQ_FILL tile-width rule (ggml/src/ggml-cuda/mmq-fill.h) against the real AMD RDNA MMQ config
// tables (mmq-config-rdna*.cuh, included here with host stubs). No GPU needed.
//
//   test-hip-mmq-fill            checks the rule and the Qwen4-35B-A3B prefill shapes on R9700 / 9060 XT / 7900 XTX / gfx1151
//   test-hip-mmq-fill FILE.tsv   also prints the picks for "name type_id K rows" lines (one dense weight per line)

#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <string>

#define __host__
#define __device__

enum ggml_cuda_mmq_sram_layout {
    GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0,
    GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1,
    GGML_CUDA_MMQ_SRAM_LAYOUT_Q4_0,
    GGML_CUDA_MMQ_SRAM_LAYOUT_Q4_1,
    GGML_CUDA_MMQ_SRAM_LAYOUT_Q2_K,
    GGML_CUDA_MMQ_SRAM_LAYOUT_Q3_K,
    GGML_CUDA_MMQ_SRAM_LAYOUT_Q6_K,
    GGML_CUDA_MMQ_SRAM_LAYOUT_FP4,
    GGML_CUDA_MMQ_SRAM_LAYOUT_NVFP4,
};

#define MMQ_ITER_K     256
#define MMQ_ITER_K_FP4 512

struct ggml_cuda_mmq_config {
    ggml_type                 type;
    int                       nthreads;
    int                       occupancy;
    int                       I;
    int                       J;
    ggml_cuda_mmq_sram_layout sram_layout;
    int                       K_vram;
    bool                      stream_k;
    bool                      fallback;

    constexpr ggml_cuda_mmq_config(
            ggml_type type, int nthreads, int occupancy, int I, int J, ggml_cuda_mmq_sram_layout sram_layout, int K_vram, bool stream_k, bool fallback) :
        type(type), nthreads(nthreads), occupancy(occupancy), I(I), J(J), sram_layout(sram_layout), K_vram(K_vram), stream_k(stream_k), fallback(fallback) {}
};

// same macro as ggml/src/ggml-cuda/mmq.cuh
#define CASE(type_, nthreads_, occupancy_, I_, J_, sram_layout_, K_vram_, stream_k_, fallback_)                                           \
    if (type == (type_) && J == (J_) && fallback == (fallback_)) {                                                                        \
        return ggml_cuda_mmq_config((type_), (nthreads_), (occupancy_), (I_), (J_), (sram_layout_), (K_vram_), (stream_k_), (fallback_)); \
    }

#include "mmq-config-rdna2.cuh"
#include "mmq-config-rdna3.cuh"
#include "mmq-config-rdna3-5.cuh"
#include "mmq-config-rdna4.cuh"

#undef CASE

#include "mmq-fill.h"

enum arch_t { ARCH_RDNA2, ARCH_RDNA3, ARCH_RDNA3_5, ARCH_RDNA4 };

static ggml_cuda_mmq_config get_config(arch_t arch, ggml_type type, int J, bool fallback) {
    switch (arch) {
        case ARCH_RDNA2:   return ggml_cuda_mmq_get_config_rdna2(type, J, fallback);
        case ARCH_RDNA3:   return ggml_cuda_mmq_get_config_rdna3(type, J, fallback);
        case ARCH_RDNA3_5: return ggml_cuda_mmq_get_config_rdna3_5(type, J, fallback);
        default:           return ggml_cuda_mmq_get_config_rdna4(type, J, fallback);
    }
}

// ggml_cuda_mmq_get_J_best without the shared memory check: the J with the fewest column tiles, the narrowest of equals
static int J_best(arch_t arch, ggml_type type, int64_t ncols, bool fallback) {
    int J_b = 0;
    int64_t nt_b = INT64_MAX;
    for (int J = 8; J <= 128 && nt_b > 1; J += 8) {
        const ggml_cuda_mmq_config c = get_config(arch, type, J, fallback);
        if (c.type == GGML_TYPE_COUNT) {
            continue;
        }
        const int64_t nt = (ncols + c.J - 1) / c.J;
        if (nt < nt_b) {
            nt_b = nt;
            J_b  = J;
        }
    }
    return J_b;
}

// mirrors ggml_cuda_mmq_fill_J in mmq.cu (all RDNA configs have stream_k = false)
static int fill_J(arch_t arch, ggml_type type, int J_def, int64_t nrows, int64_t ncols, int64_t target, int64_t * t_def, int64_t * t_new) {
    const bool fallback = nrows % 128 != 0;
    ggml_cuda_mmq_fill_cand cands[16];
    int n = 0;
    for (int J = 8; J <= J_def && n < 16; J += 8) {
        const ggml_cuda_mmq_config c = get_config(arch, type, J, fallback);
        if (c.type == GGML_TYPE_COUNT || c.stream_k) {
            continue;
        }
        cands[n++] = { J, c.I };
    }
    const int J = ggml_cuda_mmq_fill_pick_J(cands, n, J_def, nrows, ncols, 1, target);
    for (int i = 0; i < n; ++i) {
        if (cands[i].J == J_def) { *t_def = ggml_cuda_mmq_fill_tiles(cands[i], nrows, ncols, 1); }
        if (cands[i].J == J)     { *t_new = ggml_cuda_mmq_fill_tiles(cands[i], nrows, ncols, 1); }
    }
    return J;
}

static int n_fail = 0;

// local names, so the test needs no ggml library at run time
static std::string tname(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_0: return "q4_0";
        case GGML_TYPE_Q5_0: return "q5_0";
        case GGML_TYPE_Q8_0: return "q8_0";
        case GGML_TYPE_Q2_K: return "q2_K";
        case GGML_TYPE_Q3_K: return "q3_K";
        case GGML_TYPE_Q4_K: return "q4_K";
        case GGML_TYPE_Q5_K: return "q5_K";
        case GGML_TYPE_Q6_K: return "q6_K";
        case GGML_TYPE_IQ4_XS: return "iq4_xs";
        case GGML_TYPE_IQ4_NL: return "iq4_nl";
        default: return "type" + std::to_string((int) t);
    }
}

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++n_fail; } } while (0)

static void test_rule() {
    // synthetic configs: J 16..64 with I 64, J 80..128 with I 128
    const ggml_cuda_mmq_fill_cand c[] = { {16, 64}, {32, 64}, {48, 64}, {64, 64}, {80, 128}, {96, 128}, {112, 128}, {128, 128} };
    const int n = (int) (sizeof(c)/sizeof(c[0]));

    // enough tiles: unchanged
    CHECK(ggml_cuda_mmq_fill_pick_J(c, n, 128, 12288, 512, 1, 64) == 128);
    CHECK(ggml_cuda_mmq_fill_pick_J(c, n, 128,  2048, 512, 1, 64) == 128); // exactly 64 tiles
    // the widest J that reaches the target
    CHECK(ggml_cuda_mmq_fill_pick_J(c, n, 128,   260, 512, 1, 64) ==  32); // 12 -> 80 tiles
    CHECK(ggml_cuda_mmq_fill_pick_J(c, n, 128,   512, 512, 1, 64) ==  64); // 16 -> 64 tiles
    // none reaches it: the most tiles
    CHECK(ggml_cuda_mmq_fill_pick_J(c, n, 128,    64, 512, 1, 64) ==  16); // 4 -> 32 tiles
    // channels count as tiles
    CHECK(ggml_cuda_mmq_fill_pick_J(c, n, 128,   512, 512, 4, 64) == 128);
    // J_def not launchable: unchanged
    CHECK(ggml_cuda_mmq_fill_pick_J(c, n, 120,   260, 512, 1, 64) == 120);
    // no narrower J gives more tiles: unchanged
    const ggml_cuda_mmq_fill_cand c2[] = { {64, 128}, {128, 128} };
    CHECK(ggml_cuda_mmq_fill_pick_J(c2, 2, 128, 128, 64, 1, 64) == 128);
    // never wider than J_def
    CHECK(ggml_cuda_mmq_fill_pick_J(c, n, 32, 260, 64, 1, 64) <= 32);
    // target 0 (off-like): unchanged
    CHECK(ggml_cuda_mmq_fill_pick_J(c, n, 128, 64, 512, 1, 0) == 128);
}

struct shape { const char * name; ggml_type type; int64_t k; int64_t rows; int n_per_ubatch; };

// Qwen4-35B-A3B UD-Q4_K_XL dense weights that run through MMQ in a prompt (30 GDN + 10 attention layers)
static const shape qwen4[] = {
    { "attn_qkv_gate (GDN)",     GGML_TYPE_Q8_0, 2048, 12288, 30 },
    { "ssm_beta_alpha (GDN)",    GGML_TYPE_Q8_0, 2048,    64, 30 },
    { "ssm_out (GDN)",           GGML_TYPE_Q8_0, 4096,  2048, 30 },
    { "hc_*_down_inject",        GGML_TYPE_Q8_0, 8192,   260, 80 },
    { "hc_*_up",                 GGML_TYPE_Q8_0,  256,  8192, 80 },
    { "ffn_gate/up_shexp",       GGML_TYPE_Q8_0, 2048,   512, 80 },
    { "ffn_down_shexp",          GGML_TYPE_Q8_0,  512,  2048, 40 },
};

struct device { const char * name; arch_t arch; int nsm; };

static const device devices[] = {
    { "R9700 gfx1201",   ARCH_RDNA4,   64 },
    { "9060 XT gfx1200", ARCH_RDNA4,   32 },
    { "7900 XTX gfx1100", ARCH_RDNA3,  96 },
    { "8060S gfx1151",   ARCH_RDNA3_5, 40 },
};

static void print_pick(const device & d, const char * name, ggml_type type, int64_t k, int64_t rows, int64_t ub, int mult) {
    const bool fallback = rows % 128 != 0;
    const int  Jd = J_best(d.arch, type, ub, fallback);
    if (Jd == 0) {
        printf("%-17s %-26s %-6s K %5lld rows %6lld ub %4lld: no MMQ config\n", d.name, name, tname(type).c_str(), (long long) k, (long long) rows, (long long) ub);
        return;
    }
    int64_t td = 0, tn = 0;
    const int J = fill_J(d.arch, type, Jd, rows, ub, (int64_t) mult*d.nsm, &td, &tn);
    printf("%-17s %-26s %-6s K %5lld rows %6lld ub %4lld: J %3d -> %3d tiles %5lld -> %5lld%s\n", d.name, name, tname(type).c_str(),
        (long long) k, (long long) rows, (long long) ub, Jd, J, (long long) td, (long long) tn, J != Jd ? "  ENGAGED" : "");
}

static void test_qwen4() {
    // the R9700 picks at Studio's ubatch 512, GGML_HIP_MMQ_FILL=1
    const device & r9700 = devices[0];
    int64_t td = 0, tn = 0;
    CHECK(J_best(r9700.arch, GGML_TYPE_Q8_0, 512, true) == 128);
    CHECK(fill_J(r9700.arch, GGML_TYPE_Q8_0, 128,   260, 512, 64, &td, &tn) == 32 && td == 12 && tn == 80);
    CHECK(fill_J(r9700.arch, GGML_TYPE_Q8_0, 128,    64, 512, 64, &td, &tn) == 16 && td ==  4 && tn == 32);
    CHECK(fill_J(r9700.arch, GGML_TYPE_Q8_0, 128,   512, 512, 64, &td, &tn) == 64 && td == 16 && tn == 64);
    CHECK(fill_J(r9700.arch, GGML_TYPE_Q8_0, 128, 12288, 512, 64, &td, &tn) == 128);
    CHECK(fill_J(r9700.arch, GGML_TYPE_Q8_0, 128,  2048, 512, 64, &td, &tn) == 128);
    CHECK(fill_J(r9700.arch, GGML_TYPE_Q8_0, 128,  8192, 512, 64, &td, &tn) == 128);
    // every pick is a launchable config of the same fallback class, never wider than the default
    for (const device & d : devices) {
        for (const shape & s : qwen4) {
            for (int64_t ub : { 512, 1024, 2048 }) {
                const bool fallback = s.rows % 128 != 0;
                const int  Jd = J_best(d.arch, s.type, ub, fallback);
                if (Jd == 0) {
                    continue;
                }
                const int J = fill_J(d.arch, s.type, Jd, s.rows, ub, d.nsm, &td, &tn);
                CHECK(J <= Jd);
                CHECK(get_config(d.arch, s.type, J, fallback).type != GGML_TYPE_COUNT);
                CHECK(J == Jd || tn > td);
            }
        }
    }
    printf("Qwen4-35B-A3B dense MMQ launches, GGML_HIP_MMQ_FILL=1 (target = CU count):\n");
    for (const device & d : devices) {
        for (const shape & s : qwen4) {
            for (int64_t ub : { 512, 1024 }) {
                print_pick(d, s.name, s.type, s.k, s.rows, ub, 1);
            }
        }
    }
}

static void print_file(const char * path) {
    FILE * f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        ++n_fail;
        return;
    }
    char name[256];
    int type_id;
    long long k, rows;
    printf("\nshapes from %s, GGML_HIP_MMQ_FILL=1, ub 512:\n", path);
    while (fscanf(f, "%255s %d %lld %lld", name, &type_id, &k, &rows) == 4) {
        for (const device & d : devices) {
            print_pick(d, name, (ggml_type) type_id, k, rows, 512, 1);
        }
    }
    fclose(f);
}

int main(int argc, char ** argv) {
    test_rule();
    test_qwen4();
    for (int i = 1; i < argc; ++i) {
        print_file(argv[i]);
    }
    if (n_fail != 0) {
        fprintf(stderr, "test-hip-mmq-fill: %d check(s) failed\n", n_fail);
        return 1;
    }
    printf("test-hip-mmq-fill: OK\n");
    return 0;
}
