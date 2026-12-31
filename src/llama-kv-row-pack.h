// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>

// One owner, one slice, base cache (no SWA). The bitmap already selects exactly
// the live cells of the requested sequence, including any shared prefix.
struct llama_kv_row_pack {
    static int mode() {
        static const int value = [] {
            const char * s = std::getenv("LLAMA_KV_ROW_PACK");
            return s && std::strcmp(s, "trace") == 0 ? 2 : s && std::strcmp(s, "1") == 0 ? 1 : 0;
        }();
        return value;
    }

    template<class Context>
    static bool from_cache(const Context & ctx, int32_t id, const int32_t * query, size_t nq,
                           int32_t * rows, uint16_t * mask, size_t width) {
        if (ctx.kv->get_n_stream() != 1) {
            return false;
        }
        const auto & cells = ctx.kv->get_cells(id);
        const auto & bits = cells.seq_bits[id];
        const size_t end = cells.used_max_p1();
        if (end > INT32_MAX || cells.seq_n_cells(id) > width) {
            return false;
        }
        return write(bits.data(), std::min(bits.size(), (end + 63)/64), cells.pos.data(), cells.pos.size(),
                     query, nq, rows, mask, width);
    }

    // Keep the contiguous loops independent of the graph setter for vectorization.
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#elif defined(_MSC_VER)
    __declspec(noinline)
#endif
    static bool write(const uint64_t * bits, size_t words, const int32_t * pos, size_t count,
                      const int32_t * query, size_t nq, int32_t * rows, uint16_t * mask, size_t width) {
        // Base FA masks store binary16 +0 for visible cells and -inf otherwise.
        constexpr uint16_t drop = 0xfc00;
        if (words > (count + 63)/64) {
            return false;
        }
        size_t n = 0;
        for (size_t w = 0; w < words; ++w) {
            const uint64_t word = bits[w];
            if (word == 0) {
                continue;
            }
            const size_t base = w*64;
            if (word == UINT64_MAX) {
                if (count - base < 64 || width - n < 64) {
                    return false;
                }
                std::iota(rows + n, rows + n + 64, int32_t(base));
                for (size_t q = 0; q < nq; ++q) {
                    const int32_t p = query[q];
                    uint16_t * dst = mask + q*width + n;
                    for (size_t j = 0; j < 64; ++j) {
                        dst[j] = pos[base + j] > p ? drop : 0;
                    }
                }
                n += 64;
            } else {
                for (size_t j = 0; j < 64; ++j) {
                    if ((word >> j) & 1) {
                        const size_t i = base + j;
                        if (i >= count || n == width) {
                            return false;
                        }
                        rows[n] = int32_t(i);
                        for (size_t q = 0; q < nq; ++q) {
                            mask[q*width + n] = pos[i] > query[q] ? drop : 0;
                        }
                        ++n;
                    }
                }
            }
        }
        std::fill(rows + n, rows + width, -1);
        for (size_t q = 0; q < nq; ++q) {
            std::fill(mask + q*width + n, mask + (q + 1)*width, drop);
        }
        return true;
    }
};
