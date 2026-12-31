// SPDX-License-Identifier: AGPL-3.0-only
// llama_lm_batch_cap_rows (src/llama-lm-batch-cap.h, used by llama_context::lm_batch_cap): the n_batch a per-token device buffer
// allocated after the fit may use so that the layer-major floor stays free. The measured cases first (RTX 4090, Qwen4-35B-A3B +
// DFlash2: 5 x 2048 floats per token, ~750 MiB free when the features are allocated; RTX 4060 Ti MTP: 8192 floats per token),
// then a sweep of the invariants.
#include "../src/llama-lm-batch-cap.h"

#include <cstdio>

static int fails  = 0;
static int checks = 0;

static const size_t MiB = 1024*1024;

static void expect(uint32_t b, uint32_t ub, size_t extra, size_t row, size_t free, size_t floor_b, uint32_t want) {
    const uint32_t got = llama_lm_batch_cap_rows(b, ub, extra, row, free, floor_b, 4096);
    checks++;
    if (got != want) {
        fprintf(stderr, "FAIL: b %u ub %u extra %zu row %zu free %zu MiB floor %zu MiB: got %u, want %u\n", b, ub, extra, row,
            free/MiB, floor_b/MiB, got, want);
        fails++;
    }
}

// a model whose MTP rows are wider than its output rows (hyper-connections)
struct wide_hparams {
    uint32_t n_embd_out()   const { return 2048; }
    uint32_t n_embd_nextn() const { return 4*n_embd_out(); }
};

int main() {
    const size_t dfl = 5*2048*4, mtp = 8192*4, fl = 384*MiB;
    expect(16384, 1536, 0, dfl, 750*MiB, fl, 9216);  // 4090 G1: (750 - 384) MiB / 40 KiB = 9369 rows -> 6 x 1536
    expect( 9216, 1536, 0, dfl, 750*MiB, fl, 9216);  // 4090 G9: 360 MiB fits beside the floor, kept
    expect( 4096, 1536, 0, dfl, 100*MiB, fl, 4096);  // the default window is never capped
    expect(16384, 1536, 0, dfl, 300*MiB, fl, 4096);  // nothing fits: back to the window
    expect(16384, 1024, 4, mtp, 950*MiB, fl, 16384); // 4060 Ti G1 MTP: 512 MiB fits beside the floor, kept (it ran)
    expect(16384, 1024, 4, mtp, 700*MiB, fl, 9216);  // (700 - 384) MiB / 32 KiB = 10112 rows - 4 -> 9 x 1024
    expect(16384, 1536, 0, 0,   0,       fl, 16384); // no rows: unchanged
    expect(16384,    0, 0, dfl, 0,       fl, 16384); // degenerate n_ubatch: unchanged
    expect( 8192, 1536, 0, dfl, 750*MiB, 0,  8192);  // floor 0: 320 MiB fits
    // RTX 3060 12 GB, Qwen4-35B-A3B + MTP, n_batch 15360: 634 MiB free, 480 MiB of rows leave too little. Counted at n_embd_out they
    // passed as 120 MiB, n_batch stayed 15360 and cudaGraphInstantiate ran out of memory after the second 8K prompt
    const size_t wide = llama_lm_h_nextn_row_bytes(wide_hparams{});
    checks++;
    if (wide != mtp) {
        fprintf(stderr, "FAIL: h_nextn row of %zu bytes, want %zu\n", wide, mtp);
        fails++;
    }
    expect(15360, 1536, 1, wide, 634*MiB, fl, 7680);
    // h_nextn_dev_alloc caps at the width of the rows and then once more at n_embd_out: the second call never changes n_batch
    const size_t narrow = wide_hparams{}.n_embd_out()*sizeof(float);
    expect(15360, 1536, 1, narrow, 634*MiB, fl, 15360); // alone it let all 15360 rows through
    expect( 7680, 1536, 1, narrow, 634*MiB, fl, 7680);
    for (uint32_t ub : {512u, 1024u, 1536u, 2048u}) {
        for (uint32_t b = 1024; b <= 32768; b += 1024) {
            for (size_t free = 0; free <= 4096*MiB; free += 7*MiB) {
                const uint32_t r = llama_lm_batch_cap_rows(b, ub, 4, wide, free, fl, 4096);
                checks++;
                if (llama_lm_batch_cap_rows(r, ub, 4, narrow, free, fl, 4096) != r) {
                    fprintf(stderr, "FAIL: b %u ub %u free %zu: the call at n_embd_out changes %u\n", b, ub, free, r);
                    fails++;
                }
            }
        }
    }
    // sweep: result <= n_batch; == n_batch when it fits; a multiple of n_ubatch or the window when capped; the capped rows fit
    // whenever the result is above the window; monotone in free
    for (uint32_t ub : {512u, 1024u, 1536u, 2048u}) {
        for (uint32_t b = 1024; b <= 32768; b += 1024) {
            for (size_t row : {(size_t) 4, (size_t) 4096, dfl, mtp}) {
                for (size_t extra : {(size_t) 0, (size_t) 4}) {
                    uint32_t prev = 0;
                    for (size_t free = 0; free <= 4096*MiB; free += 37*MiB) {
                        const uint32_t r = llama_lm_batch_cap_rows(b, ub, extra, row, free, fl, 4096);
                        const bool fits = free >= fl && free - fl >= ((size_t) b + extra)*row;
                        bool ok = r <= b && r >= prev;
                        if (b <= 4096 || fits) {
                            ok = ok && r == b;
                        } else if (r != 4096) {
                            ok = ok && r % ub == 0 && free >= fl && ((size_t) r + extra)*row <= free - fl;
                        }
                        checks++;
                        if (!ok) {
                            fprintf(stderr, "FAIL: sweep b %u ub %u row %zu extra %zu free %zu: %u (prev %u)\n", b, ub, row, extra, free, r, prev);
                            fails++;
                        }
                        prev = r;
                    }
                }
            }
        }
    }
    printf("test-lm-batch-cap: %d checks, %d failures\n", checks, fails);
    return fails == 0 ? 0 : 1;
}
