// SPDX-License-Identifier: AGPL-3.0-only
// the system memory rung of --fit with injected platform numbers (common/fit-host-budget.h)
#include "../common/fit-host-budget.h"

#include <cstdio>
#include <cstdlib>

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

    if (n_fail) {
        printf("%d check(s) failed\n", n_fail);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}
