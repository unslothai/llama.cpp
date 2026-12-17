// SPDX-License-Identifier: AGPL-3.0-only
// prompt-time loans of MoE cache slots (llama-moe-cache-lend.h, LLAMA_MOE_PROMPT_LEND), on the CPU with a mock lendable buffer:
// - the unmapped chunks of a window lie inside its slots' bytes past the margin, in every bank, and never touch a slot outside it;
// - a window of llama_moe_cache_lend_slots(bytes) slots frees at least `bytes` wherever it starts (or is the cap);
// - windows of live loans never overlap, and the chosen window has the least value;
// - mapping the ranges again restores exactly the chunks unmapped (mock of the CUDA decommit / recommit chunk rules), and the
//   bytes of every slot outside the lent windows are never unmapped at any time.
#include "../src/llama-moe-cache-lend.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>

static int fails  = 0;
static int checks = 0;

#define CHECK(cond, ...) do { checks++; if (!(cond)) { fails++; if (fails < 20) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } } while (0)

// the CUDA rules (ggml_backend_cuda_lendable_decommit / _recommit): decommit unmaps the whole chunks inside the range, recommit maps
// every unmapped chunk that meets it
struct mock_buffer {
    size_t chunk;
    std::vector<uint8_t> mapped;
    mock_buffer(size_t size, size_t chunk) : chunk(chunk), mapped((size + chunk - 1)/chunk, 1) {}
    size_t decommit(size_t off, size_t size) {
        const size_t c0 = (off + chunk - 1)/chunk;
        const size_t c1 = std::min(mapped.size(), (off + size)/chunk);
        size_t freed = 0;
        for (size_t c = c0; c < c1; ++c) {
            freed += mapped[c] ? chunk : 0;
            mapped[c] = 0;
        }
        return freed;
    }
    size_t recommit(size_t off, size_t size) {
        const size_t c0 = off/chunk;
        const size_t c1 = std::min(mapped.size(), (off + size + chunk - 1)/chunk);
        for (size_t c = c0; c < c1; ++c) {
            mapped[c] = 1;
        }
        return 0;
    }
    bool byte_mapped(size_t b) const { return mapped[b/chunk] != 0; }
};

static void test_interior() {
    std::mt19937_64 rng(1);
    for (int it = 0; it < 200000; ++it) {
        const size_t chunk  = (size_t) (1 + rng() % 8) << 20;
        const size_t margin = (size_t) (rng() % 3) << 15;
        const size_t begin  = rng() % (1ull << 32);
        const size_t end    = begin + rng() % (64ull << 20);
        const auto r = llama_moe_cache_lend_interior(begin, end, chunk, margin);
        if (r.second == 0) {
            // nothing whole fits: then no chunk lies inside [begin + margin, end)
            const size_t b = (begin + margin + chunk - 1)/chunk*chunk;
            CHECK(end <= begin + margin || b + chunk > end, "missed a chunk %zu %zu %zu", begin, end, chunk);
            continue;
        }
        CHECK(r.first % chunk == 0 && r.second % chunk == 0, "not chunk aligned");
        CHECK(r.first >= begin + margin, "inside the margin");
        CHECK(r.first + r.second <= end, "past the window");
        CHECK(r.first < begin + margin + chunk && r.first + r.second + chunk > end, "not the largest interior");
    }
}

static void test_slots() {
    std::mt19937_64 rng(2);
    for (int it = 0; it < 20000; ++it) {
        const size_t chunk  = (size_t) (1 + rng() % 4) << 21;
        const size_t margin = 64u << 10;
        std::vector<size_t> nb;
        const int n_banks = 1 + (int) (rng() % 3);
        for (int k = 0; k < n_banks; ++k) {
            nb.push_back(((size_t) (200 + rng() % 2000) << 10) + 16*(rng() % 64)); // ~0.2-2.2 MiB per slot, odd sizes
        }
        const int64_t n_max = 2 + (int64_t) (rng() % 400);
        const size_t bytes  = (size_t) (rng() % (1ull << 31));
        const int64_t n = llama_moe_cache_lend_slots(nb, bytes, n_max, chunk, margin);
        CHECK(n >= 1 && n <= n_max, "n %lld out of [1, %lld]", (long long) n, (long long) n_max);
        const size_t lo = llama_moe_cache_lend_min_freed(nb, n, chunk, margin);
        if (n < n_max) {
            CHECK(lo >= bytes, "n %lld frees %zu < %zu", (long long) n, lo, bytes);
        }
        if (n > 1 && lo >= bytes) {
            CHECK(llama_moe_cache_lend_min_freed(nb, n - 1, chunk, margin) < bytes, "n %lld not the fewest", (long long) n);
        }
        // the bound holds wherever the window starts, in banks laid out one after another (as in the cache buffer)
        const int64_t n_slots = n_max*4 + 3;
        std::vector<size_t> off(n_banks);
        size_t at = 0;
        for (int k = 0; k < n_banks; ++k) {
            at  = (at + 127)/128*128;
            off[k] = at;
            at += nb[k]*(size_t) (n_slots + 2);
        }
        for (int t = 0; t < 4; ++t) {
            const int64_t s0 = (int64_t) (rng() % (uint64_t) (n_slots - n + 1));
            size_t freed = 0;
            for (int k = 0; k < n_banks; ++k) {
                freed += llama_moe_cache_lend_interior(off[k] + (size_t) s0*nb[k], off[k] + (size_t) (s0 + n)*nb[k], chunk, margin).second;
            }
            CHECK(freed >= lo, "s0 %lld frees %zu < bound %zu", (long long) s0, freed, lo);
        }
    }
}

// several loans over a mock cache of a few groups: windows never overlap, the chunks of slots outside every window stay mapped,
// and returning a loan maps exactly its chunks again
static void test_loans() {
    std::mt19937_64 rng(3);
    for (int it = 0; it < 300; ++it) {
        const size_t chunk  = (size_t) 2 << 20;
        const size_t margin = 64u << 10;
        const int n_groups = 1 + (int) (rng() % 3);
        struct grp { int32_t n_slots; std::vector<size_t> nb, off; std::vector<int32_t> key_of; std::vector<int8_t> list_of; };
        std::vector<grp> gs(n_groups);
        size_t at = 0;
        for (auto & g : gs) {
            g.n_slots = 50 + (int32_t) (rng() % 500);
            const int n_banks = 1 + (int) (rng() % 3);
            for (int k = 0; k < n_banks; ++k) {
                at = (at + 127)/128*128;
                g.nb.push_back(((size_t) (300 + rng() % 1500) << 10) + 16*(rng() % 64));
                g.off.push_back(at);
                at += g.nb.back()*(size_t) (g.n_slots + 3); // zero slots and the last slot after the cached ones
            }
            for (int32_t s = 0; s < g.n_slots; ++s) {
                g.key_of.push_back(rng() % 4 == 0 ? -1 : (int32_t) s);
                g.list_of.push_back((int8_t) (rng() % 8));
            }
        }
        mock_buffer buf(at, chunk);
        llama_moe_cache_lend_book book;
        for (int step = 0; step < 12; ++step) {
            if (!book.empty() && rng() % 3 == 0) {
                // return every loan
                for (const auto & w : book.win) {
                    for (const auto & r : w.ranges) {
                        buf.recommit(r.first, r.second);
                    }
                }
                book.win.clear();
                bool all = true;
                for (uint8_t m : buf.mapped) {
                    all = all && m;
                }
                CHECK(all, "a chunk stays unmapped after the return");
                continue;
            }
            const int ig = (int) (rng() % n_groups);
            grp & g = gs[ig];
            const int64_t n_max = (int64_t) (0.25*g.n_slots) - book.n_held(ig);
            if (n_max < 2) {
                continue;
            }
            const size_t bytes = (size_t) (rng() % (512ull << 20));
            int64_t n = llama_moe_cache_lend_slots(g.nb, bytes, n_max, chunk, margin);
            const std::vector<int32_t> h = book.held_prefix(ig, g.n_slots);
            int32_t s0 = -1;
            while (n >= 2 && (s0 = llama_moe_cache_lend_choose_window(g.n_slots, g.key_of.data(), g.list_of.data(), h, (int32_t) n)) < 0) {
                n = n*3/4;
            }
            if (s0 < 0) {
                continue;
            }
            // the least value among the free windows of n slots
            int64_t v_best = INT64_MAX, v = 0;
            for (int32_t a = 0; a + n <= g.n_slots; ++a) {
                if (h[a + n] - h[a] != 0) {
                    continue;
                }
                int64_t vv = 0;
                for (int32_t s = a; s < a + n; ++s) {
                    vv += g.key_of[s] >= 0 ? 1 + g.list_of[s] : 0;
                }
                v_best = std::min(v_best, vv);
                if (a == s0) {
                    v = vv;
                }
            }
            CHECK(v == v_best, "window value %lld, best %lld", (long long) v, (long long) v_best);
            CHECK(h[s0 + n] - h[s0] == 0, "window overlaps a live loan");
            llama_moe_cache_lend_window w;
            w.ig = ig;
            w.s0 = s0;
            w.n  = (int32_t) n;
            for (size_t k = 0; k < g.nb.size(); ++k) {
                const auto r = llama_moe_cache_lend_interior(g.off[k] + (size_t) s0*g.nb[k], g.off[k] + (size_t) (s0 + n)*g.nb[k], chunk, margin);
                if (r.second > 0) {
                    w.ranges.push_back(r);
                    buf.decommit(r.first, r.second);
                }
            }
            book.win.push_back(w);
            // every byte of every slot that no window holds (and of the zero slots after them) is still mapped; the margin too
            for (int jg = 0; jg < n_groups; ++jg) {
                const grp & q = gs[jg];
                const std::vector<int32_t> hq = book.held_prefix(jg, q.n_slots);
                for (size_t k = 0; k < q.nb.size(); ++k) {
                    for (int32_t s = 0; s < q.n_slots + 3; ++s) {
                        const bool held = s < q.n_slots && hq[s + 1] - hq[s] != 0;
                        const size_t b0 = q.off[k] + (size_t) s*q.nb[k];
                        if (!held) {
                            CHECK(buf.byte_mapped(b0) && buf.byte_mapped(b0 + q.nb[k] - 1) && buf.byte_mapped(b0 + q.nb[k]/2),
                                "slot %d of group %d bank %zu unmapped", s, jg, k);
                        } else if (s > 0 && !(hq[s] - hq[s - 1] != 0)) {
                            // the first slot of a window: its first margin bytes stay mapped (reads past the previous slot)
                            CHECK(buf.byte_mapped(b0) && buf.byte_mapped(b0 + margin - 1), "margin unmapped");
                        }
                    }
                }
            }
        }
    }
}

// a loan never leaves fewer than min(slots, experts) slots of a group linked
static void test_spare() {
    CHECK(llama_moe_cache_lend_spare(38, 128, 9, 0) == 0, "singleton layer with fewer slots than experts lends nothing");
    CHECK(llama_moe_cache_lend_spare(128, 128, 32, 0) == 0, "a whole layer of slots lends nothing");
    CHECK(llama_moe_cache_lend_spare(144, 128, 36, 10) == 6, "second window");
    CHECK(llama_moe_cache_lend_spare(144, 128, 36, 16) == 0, "no spare slots");
    CHECK(llama_moe_cache_lend_spare(1144, 128, 286, 8) == 278, "the share still binds");
    CHECK(llama_moe_cache_lend_spare(2009, 256, 502, 0) == 502, "Qwen4 16 GB group unchanged");
    for (int64_t slots = 1; slots <= 600; slots += 7) {
        for (int64_t experts = 1; experts <= 300; experts += 13) {
            const int64_t cap = slots/4;
            int64_t held = 0;
            for (int k = 0; k < 6; ++k) {
                const int64_t n = llama_moe_cache_lend_spare(slots, experts, cap, held);
                CHECK(n >= 0 && held + n <= cap, "spare over the share");
                held += n;
                CHECK(slots - held >= std::min(slots, experts), "fewer than a layer linked (%lld slots, %lld experts, %lld held)", (long long) slots, (long long) experts, (long long) held);
            }
        }
    }
}

int main() {
    test_spare();
    test_interior();
    test_slots();
    test_loans();
    printf("test-moe-cache-lend: %d checks, %d failures\n", checks, fails);
    return fails == 0 ? 0 : 1;
}
