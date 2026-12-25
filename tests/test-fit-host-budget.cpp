// SPDX-License-Identifier: AGPL-3.0-only
// the system memory rung of --fit with injected platform numbers (common/fit-host-budget.h)
#include "../common/fit-host-budget.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

static int n_fail = 0;

namespace fs = std::filesystem;

static void put(const fs::path & path, const std::string & text) {
    fs::create_directories(path.parent_path());
    std::ofstream(path) << text;
}

static void check(bool ok, const char * what) {
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    n_fail += ok ? 0 : 1;
}

int main() {
    constexpr int64_t MiB = 1024*1024;
    constexpr int64_t GiB = 1024*MiB;

    // Windows: the smaller of available physical memory and commit left
    check(common_fit_host_avail_windows(uint64_t(117156)*MiB, uint64_t(143000)*MiB) == 117156*MiB, "windows: physical is the limit");
    check(common_fit_host_avail_windows(uint64_t(117156)*MiB, uint64_t(20000)*MiB)  ==  20000*MiB, "windows: commit left is the limit");

    // macOS: free + inactive + purgeable pages
    check(common_fit_host_avail_apple(1000, 500, 24, 16384) == int64_t(1524)*16384, "apple: free + inactive + purgeable");

    // unknown host memory: no check
    check(common_fit_host_fits(-1, 100*GiB, 100*GiB), "unknown host memory is not a refusal");

    // issue 24472: Strix Halo with a 96 GB BIOS carve-out, Windows sees ~32 GB (32 GiB here) and has ~22156 MiB free; Vulkan reports
    // 114507 MiB for the iGPU (carve-out heap + shared heap). All of a 33.8 GB MoE on the iGPU (~36000 MiB with KV and compute)
    {
        const int64_t host_total = 32*GiB;
        const int64_t host_free  = 22156*MiB;
        const int64_t vk_total   = 114507*MiB;
        const int64_t on_gpu     = 36000*MiB;
        const int64_t host_need  = 600*MiB;
        const bool before = common_fit_host_fits(host_free, host_need, on_gpu);
        const bool after  = common_fit_host_fits(host_free, host_need, common_fit_igpu_host_used(on_gpu, vk_total, host_total));
        printf("issue 24472 host check, all layers on the iGPU: before %s, after %s\n", before ? "fits" : "refused", after ? "fits" : "refused");
        check(!before, "before: the carve-out counted as system memory refuses the full GPU placement");
        check(after, "after: what fits the carve-out is not system memory");
        check(common_fit_igpu_host_used(on_gpu, vk_total, host_total) == 0, "36000 MiB fits a ~81 GB carve-out entirely");
        check(common_fit_igpu_host_used(100*GiB, vk_total, host_total) == 100*GiB - (vk_total - host_total), "beyond the carve-out counts");
        check(common_fit_igpu_host_used(on_gpu, 114540*MiB, 128*GiB) == on_gpu, "no carve-out (shared memory only): all of it, as before");
        check(common_fit_igpu_host_used(on_gpu, -1, host_total) == on_gpu, "unknown totals: all of it");
    }

    {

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
            bool same = true;
            for (const int64_t used : { int64_t(0), 1*GiB, 20*GiB, 60*GiB, c.dev_total_mib*MiB }) {
                same = same && common_fit_igpu_host_used(used, c.dev_total_mib*MiB, c.host_total_mib*MiB) == used;
            }
            check(same, c.name);
        }
        check(common_fit_igpu_host_used(40*GiB, 114507*MiB, 32358*MiB) == 0, "reporter, 31.6 GiB host: 40 GiB fits the carve-out");
    }

    // Strix Halo (Radeon 8060S iGPU, Vulkan, Windows, 130198 MiB RAM), DeepSeek-V4.1 UD-IQ1_S with Studio defaults: at fit time the
    // host reported 117156 MiB free, the fit put 81638 MiB on the iGPU and left 58 MiB compute + 55 MiB KV in host buffers, experts mapped
    const int64_t host_free = 117156*MiB;
    const int64_t host_need = (58 + 55)*MiB;
    const int64_t uma_used  = 81638*MiB;
    check(common_fit_host_left(host_free, host_need, 0) == (117156 - 113)*MiB, "discrete accounting: the iGPU buffers are not counted");
    check(common_fit_host_left(host_free, host_need, uma_used) == (117156 - 113 - 81638)*MiB, "iGPU buffers count against system memory");
    check(common_fit_host_fits(host_free, host_need, uma_used), "that placement still leaves 35405 MiB (the run starved on mapped experts, not on buffers)");

    // the same box with less free system memory: the iGPU placement alone no longer leaves the 1 GiB floor
    check(!common_fit_host_fits(82000*MiB, host_need, uma_used), "82000 MiB free: 249 MiB left after the iGPU buffers, below the floor");
    check(common_fit_host_fits(82775*MiB, host_need, uma_used), "82775 MiB free: exactly the floor (1024 MiB) left");
    check(!common_fit_host_fits(82774*MiB, host_need, uma_used), "82774 MiB free: 1 MiB under the floor");

    // the run's measured low point after load: 0.11 GiB available, below the floor
    check(!common_fit_host_fits(int64_t(0.11*GiB), 0, 0), "0.11 GiB available is below the 1 GiB floor");

    // issue 24597: Qwen4-35B-A3B UD-Q6_K_XL on a 24 GB ROCm card, 32 GB of RAM (28811 MiB available), --load-mode none
    // --lazy-mode on --moe-cache-mib 2048 --ple <BF16 engram table>: the host row of the measured placement is 64964 MiB of
    // weights (the experts next to the MoE cache plus the 39063 MiB BF16 per-layer table, 128 x 160003584 x 2 bytes, read lazily
    // from its mapping) and 45 MiB of compute buffers
    {
        const int64_t host_free = 28811*MiB;
        const int64_t model     = 64964*MiB;
        const int64_t lazy      = int64_t(128)*160003584*2;
        const int64_t compute   = 45*MiB;
        check(!common_fit_host_fits(host_free, compute + model, 0), "24597: counting the lazy table as resident refuses (65009 MiB of 28811)");
        const int64_t need = compute + common_fit_host_resident_weights(model, lazy);
        check(need/MiB == 25945, "24597: without the lazy table the placement needs 25945 MiB");
        check(common_fit_host_fits(host_free, need, 0), "24597: and fits 28811 MiB available with the 1 GiB floor (2865 MiB left)");
        // the refusal stays for what is resident: the same placement with 3000 MiB less available
        check(!common_fit_host_fits(host_free - 3000*MiB, need, 0), "24597: 25811 MiB available still refuses (resident experts)");
        check(common_fit_host_resident_weights(10*MiB, 20*MiB) == 0, "lazy bytes above the host weights clamp at 0");
        check(common_fit_host_resident_weights(10*MiB, -1) == 10*MiB, "a negative lazy count is ignored");
    }

    // the iGPU reserve for the mapped-weight working set, same run: 222180 MiB of weights, the iGPU reports 99436 MiB free and has a
    // target of 17675 MiB (--fit-target 16384 + projector 1291), so at most 81761 MiB of weights fit on it and 140419 MiB stay mapped
    {
        const int64_t mapped_cpu = (222180 - (99436 - 17675))*MiB;
        const int64_t host_total = 130198*MiB;
        const int64_t reserve    = common_fit_igpu_mapped_reserve(mapped_cpu, host_total, -1);
        check(reserve == host_total/10, "b_amdci: the reserve is capped at 10% of RAM (13019 MiB), not 25% of the mapped weights (35104 MiB)");
        check(reserve/MiB == 13019, "b_amdci: 13019 MiB reserve");
        const int64_t placement = (99436 - 17675)*MiB - reserve;
        check(placement/MiB == 68741, "b_amdci: the iGPU placement drops from 81761 to 68741 MiB"); 
        check(common_fit_igpu_mapped_reserve(8*GiB, host_total, -1) == 2*GiB, "small spill: 25% of the mapped weights");
        check(common_fit_igpu_mapped_reserve(0, host_total, -1) == 0, "nothing mapped: no reserve");
        check(common_fit_igpu_mapped_reserve(100*GiB, 16*GiB, -1) == 4*GiB, "16 GiB box: the 4 GiB floor of the cap");
        check(common_fit_igpu_mapped_reserve(mapped_cpu, host_total, 0) == 0, "LLAMA_FIT_IGPU_MAPPED_RESERVE_MIB=0: off");
        check(common_fit_igpu_mapped_reserve(mapped_cpu, host_total, 2048) == 2048*MiB, "LLAMA_FIT_IGPU_MAPPED_RESERVE_MIB=2048");
        // with the reserve the placement leaves 113 MiB host buffers + 68741 MiB iGPU out of 117156 MiB: 48301 MiB for mapped pages
        check(common_fit_host_left(117156*MiB, 113*MiB, placement)/MiB == 48301, "b_amdci: 48301 MiB left for the mapped working set instead of 35405");
    }

    // a fit that throws (e.g. a KV cache write the device cannot run) refuses the unfitted load unless LLAMA_FIT_ERROR_REFUSE=0
    {
        const char * what = "layer 20 K cache (5082.50 MiB, 4 streams) cannot be written on Vulkan0";
        const std::string r = common_fit_error_refusal(what, nullptr);
        check(!r.empty(), "fit error: the load is refused by default");
        check(r.find(what) != std::string::npos, "fit error: the refusal names the error");
        check(r.find("LLAMA_FIT_ERROR_REFUSE=0") != std::string::npos, "fit error: the refusal names its kill switch");
        check(!common_fit_error_refusal(what, "1").empty(), "LLAMA_FIT_ERROR_REFUSE=1: refused");
        check(common_fit_error_refusal(what, "0").empty(), "LLAMA_FIT_ERROR_REFUSE=0: loads unfitted as before");
    }


    // container limit: a 3090 Vast Docker box with DeepSeek-V4-Flash IQ1_S mapped. memory.current was at the 183.2 GB limit, almost all
    // inactive page cache of the mapped model, while MemAvailable showed 211 GiB: limit - usage left 6-38 MiB and the fit refused a
    // 347 MiB placement. limit - (usage - inactive_file) leaves the ~180 GB the kernel reclaims before it OOM-kills the container
    {
        const fs::path root = fs::temp_directory_path() / ("test-fit-host-budget-" + std::to_string(rand()));
        const int64_t  lim  = int64_t(183200) * 1000 * 1000;
        const int64_t  cur  = lim - 20*MiB;
        const int64_t  inac = int64_t(180000) * 1000 * 1000;
        const std::string stat = "anon 2900000000\nfile 180200000000\nactive_anon 100000\ninactive_anon 2900000000\nactive_file 200000000\n"
            "inactive_file " + std::to_string(inac) + "\nunevictable 0\n";

        check(common_fit_cgroup_headroom((root / "none").string(), true) == -1, "no cgroup files: no cap");
        check(common_fit_cgroup_headroom((root / "none").string(), false) == -1, "no cgroup files, kill switch: no cap");

        const fs::path v2 = root / "v2";
        put(v2 / "memory.max", std::to_string(lim) + "\n");
        put(v2 / "memory.current", std::to_string(cur) + "\n");
        put(v2 / "memory.stat", stat);
        const int64_t got = common_fit_cgroup_headroom(v2.string(), true);
        printf("      v2 3090: %lld MiB left (old %lld MiB)\n", (long long)(got/MiB), (long long)(common_fit_cgroup_headroom(v2.string(), false)/MiB));
        check(got == inac + 20*MiB, "v2 3090: limit - (usage - inactive_file) = inactive_file + 20 MiB");
        check(got > 167*GiB, "v2 3090: ~180 GB (167.6 GiB) available, not 20 MiB");
        check(common_fit_host_fits(std::min<int64_t>(211*GiB, got), 347*MiB, 0), "v2 3090: the 347 MiB placement fits");
        check(common_fit_cgroup_headroom(v2.string(), false) == 20*MiB, "v2 3090, LLAMA_FIT_HOST_RECLAIMABLE=0: limit - usage = 20 MiB as before");
        check(!common_fit_host_fits(common_fit_cgroup_headroom(v2.string(), false), 347*MiB, 0), "v2 3090, kill switch: refused as before");

        put(v2 / "memory.max", "max\n");
        check(common_fit_cgroup_headroom(v2.string(), true) == -1, "v2 memory.max = max: no cap");
        check(common_fit_cgroup_headroom(v2.string(), false) == -1, "v2 memory.max = max, kill switch: no cap");

        put(v2 / "memory.max", std::to_string(lim) + "\n");
        fs::remove(v2 / "memory.stat");
        check(common_fit_cgroup_headroom(v2.string(), true) == 20*MiB, "v2 without memory.stat: limit - usage");

        const fs::path v1 = root / "v1";
        put(v1 / "memory" / "memory.limit_in_bytes", std::to_string(lim) + "\n");
        put(v1 / "memory" / "memory.usage_in_bytes", std::to_string(cur) + "\n");
        put(v1 / "memory" / "memory.stat", "cache 180200000000\ninactive_file 5\ntotal_cache 180200000000\ntotal_inactive_file " + std::to_string(inac) + "\n");
        check(common_fit_cgroup_headroom(v1.string(), true) == inac + 20*MiB, "v1 3090: limit - (usage - total_inactive_file)");
        check(common_fit_cgroup_headroom(v1.string(), false) == -1, "v1, kill switch: no cap (the old code read cgroup v2 only)");
        put(v1 / "memory" / "memory.limit_in_bytes", "9223372036854771712\n");
        check(common_fit_cgroup_headroom(v1.string(), true) == -1, "v1 unlimited (9223372036854771712): no cap");

        check(common_fit_cgroup_left(10*GiB, 4*GiB, 9*GiB) == 10*GiB, "inactive_file above usage: the working set is 0, not negative");
        check(common_fit_cgroup_left(10*GiB, 12*GiB, 0) == 0, "usage over the limit: 0, not negative");

        std::error_code ec;
        fs::remove_all(root, ec);
    }

    // Mac Studio with 256 GiB, DeepSeek-V4.1-Flash UD-Q8_K_XL: 268.9 GiB of MXFP4 experts are repacked for the CPU when they do not go
    // to Metal, 283.4 GiB of weights in all. The copies are private memory although the file is mapped
    {
        const int64_t free256 = 248*GiB; // 8 GiB for macOS
        const int64_t need    = 2*GiB;
        check(common_fit_host_fits(free256, need, 0), "before: the host check counted neither the copies nor Metal, the load ran out of memory");
        check(!common_fit_repack_fits(free256, need, 230*GiB,  65*GiB), "wired limit 245 GiB: Metal and the copies do not fit, keep the file mapping");
        check(!common_fit_repack_fits(free256, need, 180*GiB, 114*GiB), "default wired limit: the split does not matter, keep the file mapping");
        check(!common_fit_repack_fits(free256, need, 0, 269*GiB), "CPU only: the copies alone do not fit");
        check(common_fit_repack_fits(504*GiB, need, 180*GiB, 114*GiB), "512 GiB: repack as before");
        check(common_fit_repack_fits(free256, need, 0, 40*GiB), "ample RAM: repack as before");
        check(common_fit_repack_fits(free256, need, 247*GiB, 0), "nothing to repack: nothing to decide");
        check(common_fit_repack_fits(-1, need, 230*GiB, 65*GiB), "unknown host memory: repack as before");
    }

    if (n_fail) {
        printf("%d check(s) failed\n", n_fail);
        return 1;
    }
    printf("all checks passed\n");

    return 0;
}
