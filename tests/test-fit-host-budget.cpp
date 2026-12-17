// SPDX-License-Identifier: AGPL-3.0-only
// the system memory rung of --fit with injected platform numbers (common/fit-host-budget.h)
#include "../common/fit-host-budget.h"

#include <cstdio>
#include <cstdlib>
#include <string>

static int n_fail = 0;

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

    if (n_fail) {
        printf("%d check(s) failed\n", n_fail);
        return 1;
    }
    printf("all checks passed\n");

    return 0;
}
