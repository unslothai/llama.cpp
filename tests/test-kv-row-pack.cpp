// SPDX-License-Identifier: AGPL-3.0-only
// Standalone: c++ -std=c++17 -O2 tests/test-kv-row-pack.cpp -o test-pack && ./test-pack
#include "../src/llama-kv-row-pack.h"

#include <cstdio>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(4703);
    int cases = 0;
    for (int n : { 1, 63, 64, 65, 129, 255, 256, 257, 8192, 15807, 16384, 65539 }) {
        std::vector<uint64_t> bits((n + 63)/64);
        std::vector<int32_t> pos(n);
        for (int shape = 0; shape < 7; ++shape) {
            std::fill(bits.begin(), bits.end(), 0);
            std::vector<int32_t> live;
            for (int i = 0; i < n; ++i) {
                pos[i] = int(rng() % 10000);
                const bool selected[] = { false, true, i % 2 == 0, i >= 67, i == n - 1,
                                          (i/64) % 3 != 0, rng() % 5 != 0 };
                if (selected[shape]) {
                    bits[i/64] |= uint64_t(1) << (i%64);
                    live.push_back(i);
                }
            }
            const size_t width = std::max<size_t>(1, (live.size() + 255)/256)*256;
            for (size_t nq = 1; nq <= 8; ++nq) {
                int32_t query[] = { 9999, 0, 100, 100, 7750, 1, 499, 790 };
                std::vector<int32_t> rows(width + 2, -3);
                std::vector<uint16_t> mask(width*nq + 2, 7);
                if (!llama_kv_row_pack::write(bits.data(), bits.size(), pos.data(), n, query, nq,
                                               rows.data() + 1, mask.data() + 1, width)) {
                    return 1;
                }
                for (size_t j = 0; j < width; ++j) {
                    const int32_t id = j < live.size() ? live[j] : -1;
                    if (rows[1 + j] != id) {
                        return 2;
                    }
                    for (size_t q = 0; q < nq; ++q) {
                        const uint16_t expected = id < 0 || pos[id] > query[q] ? 0xfc00 : 0;
                        if (mask[1 + q*width + j] != expected) {
                            return 3;
                        }
                    }
                }
                if (rows.front() != -3 || rows.back() != -3 || mask.front() != 7 || mask.back() != 7) {
                    return 4;
                }
                ++cases;
            }
        }
    }
    int32_t pos[64] = {}, row[64], query = 0;
    uint16_t mask[64];
    const uint64_t bits = UINT64_MAX;
    if (llama_kv_row_pack::write(&bits, 1, pos, 64, &query, 1, row, mask, 63) ||
        llama_kv_row_pack::write(&bits, 1, pos, 63, &query, 1, row, mask, 64)) {
        return 5;
    }
    std::printf("PASS %d KV list/mask cases and two bounds checks\n", cases);
}
