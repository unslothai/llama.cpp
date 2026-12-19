// SPDX-License-Identifier: AGPL-3.0-only
// the unified-memory cap of the fit (common_fit_uma_free): the input-layer weights resident on the host (a per-layer embedding table)
// come out of the memory an integrated GPU allocates from, which the GPU's reported free memory does not show
#include "fit.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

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


    // every other unified-memory device keeps the exact old decision: a heap sum over the host total by a clear margin is the only
    // trigger. dev = the GPU's reported total (llama-server device line), host = ggml's CPU total (Windows ullTotalPhys, Linux
    // _SC_PHYS_PAGES). (m) = measured device line from our logs, (a) = assumed / derived host total
    struct uma_case { const char * name; int64_t dev_total_mib; int64_t host_total_mib; };
    const uma_case keep[] = {
        { "Linux Strix Halo ROCm, GTT 100 GiB (m: ROCm0 8060S 102400 MiB), 128 GB host (a)",            102400, 130198 },
        { "Linux Strix Halo Vulkan RADV, GTT (existing case: 114540 MiB), 128 GiB host",                114540, 131072 },
        { "Linux Strix Halo Vulkan RADV, GTT limit at 128 GiB + 512 MiB VRAM heap, MemTotal 123.5 GiB", 131584, 126464 },
        { "Windows Strix Halo, 512 MiB carve-out (m: AMD CI s05-d05, Vulkan0 104671 MiB, ullTotalPhys 130198 MiB)", 104671, 130198 },
        { "Apple M5 Max Metal (m: MTL0 110100 MiB), 128 GiB",                                            110100, 131072 },
        { "Apple M3 Max Metal (m: MTL0 98304 MiB), 128 GiB",                                              98304, 131072 },
        { "NVIDIA GB10 / RTX Spark (m: CUDA0 GB10 124544 MiB), host = the same memory",                  124544, 124544 },
        { "NVIDIA GB10 / RTX Spark, host total 512 MiB below the CUDA total (rounding)",                 124544, 124032 },
        { "Jetson AGX Orin 64 GB, CUDA total = MemTotal (a)",                                             62841,  62841 },
        { "Jetson AGX Thor 128 GB, CUDA total = MemTotal (a)",                                           125772, 125772 },
        { "Jetson Orin Nano 8 GB, CUDA total 1 GiB over MemTotal (a)",                                     8640,   7616 },
    };
    for (const uma_case & c : keep) {
        const int64_t dt = c.dev_total_mib * MiB;
        const int64_t ht = c.host_total_mib * MiB;
        const int64_t df = dt - 512 * MiB;
        bool same = common_fit_uma_dedicated(dt, ht) == 0;
        for (const int64_t av : { ht / 2, ht / 8, int64_t(-1) }) {
            for (const int64_t in : { int64_t(0), 1000 * MiB, 20 * GiB }) {
                same = same && common_fit_uma_free_dedicated(df, common_fit_uma_dedicated(dt, ht), av, in) == common_fit_uma_free(df, av, in);
            }
        }
        printf("%s: %s\n", same ? "same" : "DIFF", c.name);
        check(same, c.name);
    }
    // the reporter's machine with the host total Windows actually shows (31.6 GiB) still triggers
    check(common_fit_uma_dedicated(114507 * MiB, 32358 * MiB) == (114507 - 32358) * MiB, "reporter, 31.6 GiB host: dedicated");
    // a 64 GB carve-out of 128 GB (Vulkan: 64 GiB device-local + 32 GiB shared vs 64 GiB host) and 32 of 64 GB trigger too
    check(common_fit_uma_dedicated(96 * GiB, 64 * GiB) == 32 * GiB, "64 of 128 GB carve-out: dedicated");
    check(common_fit_uma_dedicated(48 * GiB, 32 * GiB) == 16 * GiB, "32 of 64 GB carve-out: dedicated");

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
