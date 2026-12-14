// SPDX-License-Identifier: AGPL-3.0-only
// the unified-memory cap of the fit (common_fit_uma_free): the input-layer weights resident on the host (a per-layer embedding table)
// come out of the memory an integrated GPU allocates from, which the GPU's reported free memory does not show
#include "fit.h"

#include <cstdio>
#include <cstdlib>

static int fails = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        fails++;
    }
}

int main() {
    const int64_t MiB = int64_t(1) << 20;
    const int64_t GiB = int64_t(1) << 30;

    // a 128 GB unified-memory APU whose GPU reports 114540 MiB free, a qwen4exp Q8_0 model with a 20 GiB PLE table kept on the host
    const int64_t dev_free = 114540 * MiB;
    const int64_t ple      = 20 * GiB;
    const int64_t avail    = 120 * GiB;

    check(common_fit_uma_free(dev_free, avail, ple) == avail - ple, "a resident table caps the GPU at the host memory left after it");
    check(common_fit_uma_free(dev_free, avail, 0) == dev_free, "nothing resident (lazy or mapped): the reported free memory");
    check(common_fit_uma_free(dev_free, 200 * GiB, ple) == dev_free, "more host memory than the GPU reports: the reported free memory");
    check(common_fit_uma_free(dev_free, -1, ple) == dev_free - ple, "unknown host memory: the table comes off the reported free memory");
    check(common_fit_uma_free(dev_free, 10 * GiB, ple) == 0, "never below zero");

    if (fails == 0) {
        printf("test-fit-uma: OK\n");
    }
    return fails == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
