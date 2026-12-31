// SPDX-License-Identifier: AGPL-3.0-only
// CPU test for GGML_HIP_FA_WMMA_512 (ggml/src/ggml-cuda/fattn-wmma512.cuh): the dispatch predicate, the config rows
// and their shared-memory budget. Host-only, no GPU: g++ -std=c++17 -I ggml/src/ggml-cuda tests/test-fa-wmma512.cpp
#include "fattn-wmma512.cuh"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

static int n_fail = 0;
static int n_check = 0;

#define CHECK(cond, ...) do { ++n_check; if (!(cond)) { ++n_fail; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

// The ncols the AMD prompt path launches for heads > 256 (ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1 with
// turing_mma_available() == false): 16/ncols2 columns per tile below n_q*ncols2 <= 16, else 32/ncols2.
static int amd_ncols(const long long n_q, const int ncols2) {
    if (ncols2 <= 16 && n_q <= 16/ncols2) {
        return 16;
    }
    return 32;
}

static bool row_valid(const ggml_fa_wmma512_row r, const int DKQ, const int DV) {
    // the static_asserts of GGML_CUDA_FATTN_MMA_CONFIG_CASE plus whole K/V/combine batches over the head
    return r.nthreads % 32 == 0 && r.nthreads <= 512 && r.occupancy >= 1 && r.occupancy <= 8 &&
        r.nbatch_fa % 32 == 0 && r.nbatch_fa <= 256 && r.nbatch_K2 % 4 == 0 && r.nbatch_K2 <= 512 &&
        r.nbatch_V2 % 4 == 0 && r.nbatch_V2 <= 256 && r.nbatch_combine % 4 == 0 && r.nbatch_combine <= 128 &&
        r.nstages_target >= 1 && r.nstages_target <= 2 &&
        (DKQ/2) % r.nbatch_K2 == 0 && (DV/2) % r.nbatch_V2 == 0 && (DV/2) % r.nbatch_combine == 0;
}

int main() {
    const long long heads[] = {40, 64, 72, 80, 96, 112, 128, 192, 256, 320, 512, 576};
    const long long n_qs[]  = {1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 64, 512, 2048};
    const int ncols2s[]     = {1, 2, 4, 8, 16};

    // 1. Off (the default): never true, so the kernel choice is the stock one for every shape and arch.
    for (const long long D : heads) for (const long long n_q : n_qs) for (const int ncols2 : ncols2s)
    for (int a = 0; a < 4; ++a) {
        const bool r3 = a & 1, r4 = a & 2;
        CHECK(!ggml_fa_wmma512_dispatch(false, r3, r4, D, D, n_q, true, ncols2),
              "off but true: D=%lld n_q=%lld ncols2=%d", D, n_q, ncols2);
    }

    // 2. On: exactly head 512 prompt tiles (n_q > 8) on RDNA3 / RDNA4 with the GQA launch and 8+ query heads per K/V head.
    int n_on = 0;
    for (const long long D : heads) for (const long long n_q : n_qs) for (const int ncols2 : ncols2s)
    for (int a = 0; a < 16; ++a) {
        const bool r30 = a & 1, r35 = a & 2, r4 = a & 4, gqa = a & 8;
        if (r30 + r35 + r4 > 1) {
            continue; // one architecture at a time
        }
        const bool got  = ggml_fa_wmma512_dispatch(true, r30 || r35, r4, D, D, n_q, gqa, ncols2);
        const bool want = (r30 || r35 || r4) && D == 512 && n_q > 8 && gqa && ncols2 >= 8;
        CHECK(got == want, "on: D=%lld n_q=%lld ncols2=%d r30=%d r35=%d r4=%d gqa=%d got %d", D, n_q, ncols2,
              r30, r35, r4, gqa, got);
        n_on += got;
        if (got) {
            // decode (1) and MTP verify (2..4, Studio sends 3) never change kernel
            CHECK(n_q > 8, "verify/decode width %lld switched", n_q);
            // the only tile it reaches is the 32-column one, which has a row and compiles a body on both archs
            const int ncols = amd_ncols(n_q, ncols2);
            CHECK(ncols == 32, "n_q=%lld ncols2=%d reaches ncols %d", n_q, ncols2, ncols);
            CHECK(ggml_fa_wmma512_device_body(512, 512, ncols, true), "no device body for ncols %d", ncols);
            CHECK(ggml_fa_wmma512_get_row(512, 512, ncols, r30, r35).nthreads != 0, "no row for ncols %d r30=%d r35=%d", ncols, r30, r35);
        }
    }
    CHECK(n_on > 0, "never on");
    // DKQ != DV (DeepSeek 576/512) is never switched
    CHECK(!ggml_fa_wmma512_dispatch(true, true, true, 576, 512, 512, true, 8), "576/512 switched");
    CHECK(!ggml_fa_wmma512_dispatch(true, true, true, 512, 256, 512, true, 8), "512/256 switched");

    // 3. Rows: only DKQ == DV == 512 is overridden; every other head keeps the generic RDNA table.
    for (const long long D : heads) for (const int ncols : {8, 16, 32, 64}) for (const int arch : {0, 1, 2}) {
        const bool r30 = arch == 1, r35 = arch == 2;
        const ggml_fa_wmma512_row r = ggml_fa_wmma512_get_row((int) D, (int) D, ncols, r30, r35);
        if (D != 512) {
            CHECK(r.nthreads == 0, "D=%lld ncols=%d overridden", D, ncols);
        } else if (r.nthreads != 0) {
            CHECK(row_valid(r, 512, 512), "invalid row ncols=%d r30=%d r35=%d", ncols, r30, r35);
        }
    }
    CHECK(ggml_fa_wmma512_get_row(576, 512, 32, true).nthreads == 0, "576/512 overridden");

    // whole blocks of the value sum: every row must reach the block size exactly
    for (const int arch : {0, 1, 2}) {
        CHECK(ggml_fa_wmma512_sum_cells % ggml_fa_wmma512_get_row(512, 512, 32, arch == 1, arch == 2).nbatch_fa == 0, "sum block, arch %d", arch);
    }

    // 4. RDNA3 keeps Q in shared memory (the spill fix), RDNA4 keeps Q in registers.
    CHECK(!ggml_fa_wmma512_get_row(512, 512, 32, true).Q_in_reg, "RDNA3_0 row keeps Q in registers");
    CHECK(!ggml_fa_wmma512_get_row(512, 512, 32, false, true).Q_in_reg, "RDNA3_5 row keeps Q in registers");
    CHECK(ggml_fa_wmma512_get_row(512, 512, 32, false).Q_in_reg, "RDNA4 row streams Q");

    // 5. Shared memory of the launched tiles fits one workgroup's 64 KiB LDS.
    for (const int arch : {0, 1, 2}) for (const int ncols2 : {2, 4, 8}) {
        const bool r30 = arch == 1, r35 = arch == 2;
        const ggml_fa_wmma512_row r = ggml_fa_wmma512_get_row(512, 512, 32, r30, r35);
        const long long b = ggml_fa_wmma512_lds_bytes(r, 32/ncols2, ncols2, 512, 16);
        printf("row %-6s ncols1=%2d ncols2=%d: nthreads %d occ %d fa %d K2 %d V2 %d comb %d Q_in_reg %d -> LDS %lld B\n",
               r30 ? "RDNA30" : r35 ? "RDNA35" : "RDNA4", 32/ncols2, ncols2, r.nthreads, r.occupancy, r.nbatch_fa, r.nbatch_K2, r.nbatch_V2,
               r.nbatch_combine, (int) r.Q_in_reg, b);
        CHECK(b <= 65536, "LDS %lld > 64 KiB (r30=%d r35=%d ncols2=%d)", b, r30, r35, ncols2);
        // occupancy target is reachable on one 128 KiB WGP (two workgroups of the RDNA4 row)
        CHECK(b * r.occupancy <= 131072, "occupancy %d needs %lld B", r.occupancy, b * r.occupancy);
    }

    // 6. Device bodies: nothing above head 256 compiles except the 512 x 32-column tile, and only on RDNA3 / RDNA4.
    for (const long long D : heads) for (const int ncols : {16, 32, 64}) {
        CHECK(!ggml_fa_wmma512_device_body((int) D, (int) D, ncols, false), "body without arch D=%lld", D);
        CHECK(ggml_fa_wmma512_device_body((int) D, (int) D, ncols, true) == (D == 512 && ncols == 32),
              "body D=%lld ncols=%d", D, ncols);
    }

    printf("test-fa-wmma512: %d checks, %d failed (dispatch cells switched on: %d)\n", n_check, n_fail, n_on);
    return n_fail == 0 ? 0 : 1;
}
