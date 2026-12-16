// SPDX-License-Identifier: AGPL-3.0-only
// the layer-major MoE cache n_batch window (common_lm_batch_target, used by common_fit_apply_lm_batch): when n_ubatch does not
// divide n_batch the window grows to the target only for n_ubatch <= n_batch < 2*n_ubatch (and LLAMA_MOE_LAYER_MAJOR_RESPLIT on);
// when it divides, n_batch grows to the largest multiple of itself up to the target; never below 2*n_ubatch, never past n_ctx
#include "lm-batch.h"

#include "common.h"
#include "llama.h"

#include <cstdio>

static int fails  = 0;
static int checks = 0;

static int32_t target_of(int32_t b, int32_t ub, int32_t target, int64_t n_ctx, bool resplit_ok) {
    common_params params;
    params.n_batch  = b;
    params.n_ubatch = ub;
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) n_ctx;
    return common_lm_batch_target(params, cparams, target, resplit_ok);
}

static void expect(int32_t b, int32_t ub, int32_t target, int64_t n_ctx, bool resplit_ok, int32_t want) {
    const int32_t got = target_of(b, ub, target, n_ctx, resplit_ok);
    checks++;
    if (got != want) {
        fprintf(stderr, "FAIL: b %d ub %d target %d n_ctx %lld resplit %d: got %d, want %d\n",
            b, ub, target, (long long) n_ctx, resplit_ok ? 1 : 0, got, want);
        fails++;
    }
}

int main() {
    // the cases the change is about
    expect(2048, 1536, 4096,    0, true,  4096); // Studio -ub 1536 at the default -b 2048: re-split window
    expect(2048, 1536, 4096,    0, false, 2048); // LLAMA_MOE_LAYER_MAJOR_RESPLIT=0 keeps it
    expect(1024, 1536, 4096,    0, true,  1024); // n_batch below n_ubatch caps the ubatch: kept
    expect(4096, 1536, 4096,    0, true,  4096); // already >= 2*n_ubatch: kept
    expect(2048, 1024, 4096,    0, true,  4096); // divisible: the old path
    expect(2048, 1024, 4096,    0, false, 4096); // divisible: resplit switch does not matter
    expect(1792,  896, 4096,    0, true,  3584); // divisible: largest multiple of 1792 up to 4096
    expect(2048, 1536, 4096, 3000, true,  2048); // n_ctx 3000 clamps the target below 2*n_ubatch: kept
    expect(2048, 1536,    0,    0, true,  2048); // LLAMA_MOE_LAYER_MAJOR_BATCH=0 keeps n_batch
    expect(2048, 1024,    0,    0, true,  2048);
    expect(   0, 1024, 4096,    0, true,     0); // degenerate input: unchanged
    expect(2048,    0, 4096,    0, true,  2048);

    // sweep: b, ub in 256..8192 step 256, target 4096 (default) and 8192, n_ctx 0 and 6144, resplit on and off
    int grown_resplit = 0;
    for (int32_t target : {4096, 8192}) {
        for (int64_t n_ctx : {(int64_t) 0, (int64_t) 6144}) {
            const int32_t t = n_ctx > 0 && n_ctx < target ? (int32_t) n_ctx : target;
            for (bool resplit_ok : {true, false}) {
                for (int32_t ub = 256; ub <= 8192; ub += 256) {
                    for (int32_t b = 256; b <= 8192; b += 256) {
                        int32_t want = b;
                        if (b % ub != 0) {
                            // growth exactly when n_ubatch <= b < 2*n_ubatch, the switch is on and the target is a real window
                            if (resplit_ok && b >= ub && b < 2*ub && t > b && t >= 2*ub) {
                                want = t;
                                grown_resplit++;
                            }
                        } else {
                            const int32_t m = t - t % b;
                            if (m > b && m >= 2*ub) {
                                want = m;
                            }
                        }
                        expect(b, ub, target, n_ctx, resplit_ok, want);
                        // and the rule from the other side: a non-divisible b outside [ub, 2*ub) never grows
                        if (b % ub != 0 && (b < ub || b >= 2*ub)) {
                            checks++;
                            if (target_of(b, ub, target, n_ctx, resplit_ok) != b) {
                                fprintf(stderr, "FAIL: b %d ub %d grew outside [ub, 2*ub)\n", b, ub);
                                fails++;
                            }
                        }
                    }
                }
            }
        }
    }
    if (grown_resplit == 0) {
        fprintf(stderr, "FAIL: the sweep never hit the re-split growth\n");
        fails++;
    }

    printf("test-lm-window: %d checks, %d re-split growths in the sweep, %d failures\n", checks, grown_resplit, fails);
    return fails == 0 ? 0 : 1;
}
