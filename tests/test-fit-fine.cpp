// SPDX-License-Identifier: AGPL-3.0-only
#include "../common/fit-fine.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <vector>

// replays the numbers of the MoE fit on a 24 GB GPU (DeepSeek-V4.1-Flash UD-IQ1_S, -c 176640 --parallel 2, DSpark draft)
// once the draft's 120 MiB hookup is priced: UP misses the 23144 MiB target by 28 MiB, ATTN fits at 22319 MiB

static constexpr int64_t MiB = 1024*1024;

static int n_fail = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); n_fail++; } } while (0)

struct model_t {
    int64_t mem_up;        // UP overflow, no extra ATTN layers
    int64_t saved_per_lay; // dense FFN tensors (shared experts + router) of one MOE layer moved by the ATTN pattern
    int64_t mem_next;      // use of the next device, 0: single device
    int64_t target_next;
    std::vector<uint32_t> probes;

    model_t(int64_t up, int64_t saved, int64_t next = 0, int64_t target = 0) :
        mem_up(up), saved_per_lay(saved), mem_next(next), target_next(target) {}

    int64_t operator()(uint32_t k) {
        probes.push_back(k);
        if (mem_next > 0 && mem_next >= target_next) {
            return INT64_MAX;
        }
        return mem_up - int64_t(k) * saved_per_lay;
    }
};

static uint32_t run(model_t & m, int64_t target, int64_t mem_base, uint32_t k_max, int64_t & mem_out) {
    mem_out = -1;
    return common_fit_fine_overflow(target, m.mem_up, mem_base, k_max, [&](uint32_t k) { return m(k); }, mem_out);
}

int main() {
    const int64_t target   = 23144*MiB;
    const int64_t mem_attn = 22319*MiB;
    const int64_t mem_up   = 23172*MiB;
    const int64_t mem_dense_only = 22354*MiB; // (41, 39) before the extra layer, ATTN is 35 MiB below it
    const int64_t shexp    = mem_dense_only - mem_attn;

    // 1) the 3090 case: one more layer on the ATTN pattern fits, and keeps the up experts of the extra layer on the GPU
    {
        model_t m(mem_up, shexp);
        int64_t mem_out;
        const uint32_t k = run(m, target, mem_attn, 38, mem_out);
        printf("3090: k=%" PRIu32 ", mem=%" PRId64 " MiB, target=%" PRId64 " MiB, kept over ATTN=%" PRId64 " MiB, probes=%zu\n",
            k, mem_out/MiB, target/MiB, (mem_out - mem_attn)/MiB, m.probes.size());
        CHECK(k == 1);
        CHECK(mem_out < target);
        CHECK(mem_out - mem_attn >= 600*MiB);
        CHECK(m.probes.size() == 1);
    }

    // 2) UP fits: the step is not taken and measures nothing, so the plan stays as before
    {
        model_t m(23052*MiB, shexp);
        int64_t mem_out;
        const uint32_t k = run(m, target, mem_dense_only, 38, mem_out);
        CHECK(k == 0);
        CHECK(m.probes.empty());
        CHECK(mem_out == -1);
    }

    // 3) a larger miss needs several layers: extrapolated from the first probe, the smallest k that fits
    {
        model_t m(target + 100*MiB, shexp);
        int64_t mem_out;
        const uint32_t k = run(m, target, mem_attn, 38, mem_out);
        printf("miss 100 MiB: k=%" PRIu32 ", mem=%" PRId64 " MiB, probes=%zu\n", k, mem_out/MiB, m.probes.size());
        CHECK(k == 3); // 100/35 -> 3
        CHECK(mem_out < target);
        CHECK(m.probes.size() == 2);
        CHECK(mem_out > mem_attn);
    }

    // 4) no shared experts, only a small router per layer: more layers, still a small amount moved
    {
        model_t m(mem_up, 2*MiB);
        int64_t mem_out;
        const uint32_t k = run(m, target, mem_attn, 38, mem_out);
        printf("router only: k=%" PRIu32 ", mem=%" PRId64 " MiB, probes=%zu\n", k, mem_out/MiB, m.probes.size());
        CHECK(k == 15); // 28.x MiB / 2 MiB
        CHECK(mem_out < target);
        CHECK(m.probes.size() == 2);
    }

    // 4b) a miss too large for the step: moving 9 layers (315 MiB) is more than a quarter of the 853 MiB UP keeps
    {
        model_t m(target + 300*MiB, shexp);
        int64_t mem_out;
        const uint32_t k = run(m, target, mem_attn, 38, mem_out);
        CHECK(k == 0);
        CHECK(m.probes.size() == 1);
    }

    // 4c) a placement where nothing per layer is moved: not taken
    {
        model_t m(mem_up, 0);
        int64_t mem_out;
        CHECK(run(m, target, mem_attn, 38, mem_out) == 0);
        CHECK(m.probes.size() == 1);
    }

    // 5) not enough partial layers on the device to absorb the miss
    {
        model_t m(target + 100*MiB, shexp);
        int64_t mem_out;
        const uint32_t k = run(m, target, mem_attn, 2, mem_out);
        CHECK(k == 0);
    }

    // 6) no partial layer after the extra one (e.g. a device before the dense-only layers): nothing measured
    {
        model_t m(mem_up, shexp);
        int64_t mem_out;
        CHECK(run(m, target, mem_attn, 0, mem_out) == 0);
        CHECK(m.probes.empty());
    }

    // 7) the next device overflows: not taken
    {
        model_t m(mem_up, shexp, 10*MiB, 5*MiB);
        int64_t mem_out;
        CHECK(run(m, target, mem_attn, 38, mem_out) == 0);
    }

    // 8) nothing would fit but the fallback keeps more: not taken
    {
        model_t m(mem_up, shexp);
        int64_t mem_out;
        CHECK(run(m, target, mem_up - 10*MiB, 38, mem_out) == 0);
    }

    // 9) kill switch
    {
        setenv("LLAMA_FIT_FINE_OVERFLOW", "0", 1);
        CHECK(!common_fit_fine_overflow_enabled());
        setenv("LLAMA_FIT_FINE_OVERFLOW", "1", 1);
        CHECK(common_fit_fine_overflow_enabled());
        unsetenv("LLAMA_FIT_FINE_OVERFLOW");
        CHECK(common_fit_fine_overflow_enabled());
    }

    if (n_fail > 0) {
        fprintf(stderr, "%d checks failed\n", n_fail);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}
