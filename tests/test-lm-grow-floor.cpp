// SPDX-License-Identifier: AGPL-3.0-only
// default of LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB by device size (src/llama-lm-floor.h)
#include "../src/llama-lm-floor.h"

#include <cstdio>
#include <cstdlib>

static int fails = 0;

static void check(const char * what, uint64_t total_mib, size_t want_mib) {
    const size_t got = llama_lm_grow_floor_default(total_mib << 20) >> 20;
    if (got != want_mib) {
        fprintf(stderr, "FAIL %s: total %llu MiB -> floor %zu MiB, want %zu\n", what, (unsigned long long) total_mib, got, want_mib);
        fails++;
    }
}

int main() {
    check("RTX 2070 SUPER 8 GB", 7799, 0);
    check("RTX 3060 12 GB", 12288, 0);
    check("RTX 4070 12 GB", 11965, 0);
    check("just below 15 GiB", 15359, 0);
    check("15 GiB", 15360, 512);
    check("RX 9060 XT 16 GB", 16304, 512);
    check("Windows WDDM 16 GB (15.9 GiB)", 16282, 512);
    check("Windows 16 GB as reported", 16303, 512);
    check("RTX 4060 Ti 16 GB", 16311, 512);
    check("RTX 5060 Ti 16 GB", 16311, 512);
    check("RTX 4090 24 GB", 24564, 512);
    check("RTX 5090 32 GB", 32607, 512);
    check("no device memory reported", 0, 512);
    if (fails == 0) {
        printf("test-lm-grow-floor: OK\n");
    }
    return fails == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
