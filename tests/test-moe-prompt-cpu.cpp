// SPDX-License-Identifier: AGPL-3.0-only
// LLAMA_MOE_PROMPT_CPU: the choice of the experts that the CPU computes for a prompt ubatch
#include "../src/llama-moe-prompt-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

static double total(const std::vector<int32_t> & n, size_t k, const llama_moe_prompt_cpu_cost & c, size_t m) {
    double sum = 0.0;
    for (size_t i = 0; i < k; ++i) {
        sum += n[i];
    }
    return k == 0 ? (n.size() + m)*c.upload : std::max(c.start + k*c.cpu_expert + sum*c.cpu_token, (n.size() + m - k)*c.upload) + sum*c.row;
}

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #x); return 1; } } while (0)

int main() {
    std::mt19937 rng(1);
    auto uni = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };

    // the best split of all of them, never slower than uploading everything
    size_t n_split = 0, n_none = 0;
    for (int it = 0; it < 20000; ++it) {
        std::vector<int32_t> n(std::uniform_int_distribution<int>(1, 256)(rng));
        const double scale = std::exp(uni(0.0, 5.0));
        for (auto & x : n) {
            x = 1 + (int32_t) (scale*-std::log(uni(1e-6, 1.0)));
        }
        std::sort(n.begin(), n.end());
        const llama_moe_prompt_cpu_cost c = { uni(0.02, 0.5), uni(0.0, 0.2), uni(0.001, 0.05), uni(0.0, 0.002), uni(0.0, 5.0) };
        const size_t m = std::uniform_int_distribution<int>(0, 100)(rng);

        const size_t k = llama_moe_prompt_cpu_split(n, c, m);
        CHECK(k <= n.size());
        double best = total(n, 0, c, m);
        for (size_t i = 1; i <= n.size(); ++i) {
            best = std::min(best, total(n, i, c, m));
        }
        if (k == 0) {
            CHECK(best >= 0.9*total(n, 0, c, m) - 1e-9);
            n_none++;
        } else {
            CHECK(total(n, k, c, m) <= best + 1e-9);
            CHECK(total(n, k, c, m) < 0.9*total(n, 0, c, m));
            n_split++;
        }
    }
    CHECK(n_split > 1000 && n_none > 1000);

    // nothing to do, a slow CPU, a free link
    CHECK(llama_moe_prompt_cpu_split({},           { 0.3, 0.05, 0.01, 0.001, 0.0 })   == 0);
    CHECK(llama_moe_prompt_cpu_split({ 1, 1, 1 },  { 0.3, 5.0,  1.0,  0.001, 0.0 })   == 0);
    CHECK(llama_moe_prompt_cpu_split({ 1, 1, 1 },  { 0.0, 0.05, 0.01, 0.001, 0.0 })   == 0);
    CHECK(llama_moe_prompt_cpu_split({ 1, 1, 1 },  { 0.3, 0.05, 0.01, 0.001, 0.0 })   == 3);

    // off by default, and with most experts in the MoE cache
    CHECK(llama_moe_prompt_cpu::create(0.0) == nullptr);
#ifndef _WIN32
    setenv("LLAMA_MOE_PROMPT_CPU", "1", 1);
    CHECK(llama_moe_prompt_cpu::create(0.47) != nullptr);
    CHECK(llama_moe_prompt_cpu::create(0.77) == nullptr);
    setenv("LLAMA_MOE_PROMPT_CPU_CACHED_MAX", "101", 1);
    CHECK(llama_moe_prompt_cpu::create(1.0) != nullptr);
#endif

    printf("OK: %zu splits, %zu without one\n", n_split, n_none);
    return 0;
}
