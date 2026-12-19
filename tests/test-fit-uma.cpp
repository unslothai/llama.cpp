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

    // issue 24472: Windows Strix Halo (Radeon 8060S), 128 GB with a 96 GB BIOS carve-out, so Windows sees ~32 GB. Vulkan sums the
    // device-local carve-out heap and the shared heap of an iGPU: 114507 MiB total, 108782 MiB free. With ~11.5 GB of system memory
    // available and the input layer resident, the plain cap left 10524 MiB, so the experts of a 33.8 GB MoE went to the CPU
    {
        const int64_t vk_total   = 114507 * MiB;
        const int64_t vk_free    = 108782 * MiB;
        const int64_t host_total = 32 * GiB;
        const int64_t host_avail = 11 * GiB + 512 * MiB;
        const int64_t input      = 1000 * MiB;
        const int64_t before     = common_fit_uma_free(vk_free, host_avail, input);
        const int64_t dedicated  = common_fit_uma_dedicated(vk_total, host_total);
        const int64_t after      = common_fit_uma_free_dedicated(vk_free, dedicated, host_avail, input);
        printf("issue 24472 cap: before %lld MiB, after %lld MiB (dedicated %lld MiB)\n",
            (long long) (before/MiB), (long long) (after/MiB), (long long) (dedicated/MiB));
        check(before == host_avail - input && before < 34 * GiB, "before: the plain cap leaves the GPU less than the 33.8 GB model");
        check(dedicated == vk_total - host_total, "a GPU reporting more memory than the host has a carve-out of at least the difference");
        check(after == dedicated + (host_avail - input) && after > 80 * GiB, "the carve-out is not capped by free system memory");
        check(after <= vk_free, "never above the reported free memory");
        check(common_fit_uma_free_dedicated(vk_free, 0, host_avail, input) == before, "no carve-out (or LLAMA_FIT_UMA_DEDICATED=0): as before");
    }
    // shared memory only (Linux GTT, or a 512 MB carve-out): the GPU reports no more than the host has, so nothing is dedicated
    check(common_fit_uma_dedicated(114540 * MiB, 128 * GiB) == 0, "unified memory without a carve-out: nothing dedicated");
    check(common_fit_uma_free_dedicated(dev_free, common_fit_uma_dedicated(114540 * MiB, 128 * GiB), avail, ple) == avail - ple,
        "unified memory without a carve-out: the cap is unchanged");
    check(common_fit_uma_dedicated(100 * GiB, -1) == 0 && common_fit_uma_dedicated(0, 32 * GiB) == 0, "unknown totals: nothing dedicated");

    // the load modes that map the input layer, so the cap above is not applied (a DGX Spark under mmap+mlock was capped to 0 MiB:
    // its 129 GB lazily read engram table counted as resident, though mmap+mlock maps it and never locks it)
    check(common_fit_uma_load_maps(LLAMA_LOAD_MODE_MMAP, false, false), "mmap maps");
    check(common_fit_uma_load_maps(LLAMA_LOAD_MODE_MMAP_MLOCK, false, true), "mmap+mlock maps");
    check(!common_fit_uma_load_maps(LLAMA_LOAD_MODE_MMAP_MLOCK, true, false), "mmap+mlock with the kill switch: unmapped, as before");
    check(common_fit_uma_load_maps(LLAMA_LOAD_MODE_AUTO, true, false), "auto maps where every device supports mmap");
    check(!common_fit_uma_load_maps(LLAMA_LOAD_MODE_AUTO, false, true), "auto on an integrated GPU: unmapped");
    check(!common_fit_uma_load_maps(LLAMA_LOAD_MODE_NONE, true, true), "none: unmapped");
    check(!common_fit_uma_load_maps(LLAMA_LOAD_MODE_MLOCK, true, true), "mlock (a locked copy): unmapped");
    check(!common_fit_uma_load_maps(LLAMA_LOAD_MODE_DIRECT_IO, true, true), "direct io: unmapped");

    if (fails == 0) {
        printf("test-fit-uma: OK\n");
    }
    return fails == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
