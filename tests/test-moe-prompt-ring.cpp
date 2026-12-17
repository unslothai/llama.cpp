// SPDX-License-Identifier: AGPL-3.0-only
// prompt ring (llama-moe-ring.h, LLAMA_MOE_PROMPT_RING) on the CPU:
// - runs: every upload of the usual copy plan (routed uncached chunks, with the MMQ padding) is found in the ring entry built from
//   the same cache state, except a padding-only chunk whose expert is cached; whatever is found holds exactly the host bytes, also
//   when the cache changed between the ring upload and the copy;
// - FIFO: live entries never overlap and lie inside the ring; the room of an entry is taken back only after it was consumed;
//   a ring with every entry consumed always has room for an entry up to its capacity (no deadlock);
// - producer / consumer in graph order with a lookahead: every tensor whose entry fits is issued before its copy needs it.
#include "../src/llama-moe-ring.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int fails  = 0;
static int checks = 0;

#define CHECK(cond, ...) do { checks++; if (!(cond)) { fails++; if (fails < 20) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } } while (0)

// the uploads of llama_context::sched_copy_experts_impl's plan(): per run of routed experts, the cached runs are copied from the
// cache and the experts between them uploaded; the last chunk of a run carries the padding
static std::vector<std::pair<size_t, size_t>> stock_uploads(int64_t n_expert, size_t es, const std::vector<bool> & used, const std::vector<bool> & cached) {
    std::vector<std::pair<size_t, size_t>> up;
    for (int64_t first = 0; first < n_expert; ) {
        if (!used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && used[last + 1]) {
            last++;
        }
        int64_t next = first;
        for (int64_t e = first; e <= last; ) {
            if (!cached[e]) {
                e++;
                continue;
            }
            int64_t n = 1;
            while (e + n <= last && cached[e + n]) {
                n++;
            }
            if (next < e) {
                up.push_back({ (size_t) next*es, (size_t) (e - next)*es });
            }
            e   += n;
            next = e;
        }
        const size_t size = (size_t) (last + 1 - next)*es + llama_moe_ring_pad(last, n_expert, es);
        if (size > 0) {
            up.push_back({ (size_t) next*es, size });
        }
        first = last + 1;
    }
    return up;
}

static void test_runs(std::mt19937 & rng) {
    const size_t ess[] = { 64, 144, 512, 640, 4096, 176*8 };
    for (int iter = 0; iter < 4000; ++iter) {
        const int64_t n_expert = 1 + rng() % 300;
        const size_t  es       = ess[rng() % (sizeof(ess)/sizeof(ess[0]))];
        const double  p_cached = (rng() % 101)/100.0;
        const double  p_used   = (rng() % 101)/100.0;
        std::uniform_real_distribution<double> u(0, 1);
        std::vector<bool> cached(n_expert), used(n_expert);
        for (int64_t e = 0; e < n_expert; ++e) {
            cached[e] = u(rng) < p_cached;
            used[e]   = u(rng) < p_used;
        }
        std::vector<uint8_t> host((size_t) n_expert*es);
        for (auto & b : host) {
            b = (uint8_t) rng();
        }
        std::vector<llama_moe_ring_run> runs;
        const size_t total = llama_moe_ring_runs(n_expert, es, cached, runs);
        std::vector<uint8_t> ring(total);
        size_t sum = 0;
        for (size_t i = 0; i < runs.size(); ++i) {
            const auto & r = runs[i];
            CHECK(r.roff == sum, "roff");
            CHECK(r.off == (size_t) r.e0*es, "off");
            CHECK(r.off + r.len <= host.size(), "run past the tensor");
            CHECK(i == 0 || runs[i - 1].e1 + 1 < r.e0, "runs not maximal");
            for (int64_t e = r.e0; e <= r.e1; ++e) {
                CHECK(!cached[e], "cached expert in a run");
            }
            memcpy(ring.data() + r.roff, host.data() + r.off, r.len);
            sum += r.len;
        }
        CHECK(sum == total, "total");
        int64_t n_unc = 0;
        for (int64_t e = 0; e < n_expert; ++e) {
            n_unc += !cached[e];
        }
        CHECK(total >= (size_t) n_unc*es && total <= (size_t) n_unc*es + runs.size()*512, "total bounds");

        // same cache state: every upload is in the ring with the host bytes, except a padding-only chunk of a cached expert
        for (const auto & [off, size] : stock_uploads(n_expert, es, used, cached)) {
            const size_t ro = llama_moe_ring_find(runs, off, size);
            const bool pad_only = off % es == 0 && size == std::min<size_t>(es, 512) && size < es && cached[off/es];
            if (ro == SIZE_MAX) {
                CHECK(pad_only || (es <= 512 && cached[off/es]), "upload [%zu, +%zu) not in the ring (es %zu)", off, size, es);
                continue;
            }
            CHECK(ro + size <= ring.size(), "find past the entry");
            CHECK(memcmp(ring.data() + ro, host.data() + off, size) == 0, "ring bytes differ from the host bytes");
        }

        // a predicted subset: every upload splits into pieces that tile it, the ring pieces hold the host bytes
        {
            std::vector<uint8_t> pred(n_expert);
            for (auto & p : pred) {
                p = u(rng) < 0.6;
            }
            if (rng() % 5 == 0) {
                pred.clear();
            }
            std::vector<bool> skip;
            std::vector<llama_moe_ring_run> pr;
            const size_t ptot = llama_moe_ring_runs_pred(n_expert, es, cached, pred, skip, pr);
            std::vector<uint8_t> pring(ptot);
            for (const auto & r : pr) {
                for (int64_t e = r.e0; e <= r.e1; ++e) {
                    CHECK(!cached[e] && (pred.empty() || pred[e]), "unpredicted or cached expert in a predicted run");
                }
                memcpy(pring.data() + r.roff, host.data() + r.off, r.len);
            }
            std::vector<llama_moe_ring_piece> pcs;
            for (const auto & [off, size] : stock_uploads(n_expert, es, used, cached)) {
                llama_moe_ring_split(pr, off, size, pcs);
                size_t pos = off;
                for (const auto & pc : pcs) {
                    CHECK(pc.off == pos && pc.size > 0, "pieces do not tile the upload");
                    if (pc.roff != SIZE_MAX) {
                        CHECK(pc.roff + pc.size <= pring.size() && memcmp(pring.data() + pc.roff, host.data() + pc.off, pc.size) == 0, "piece bytes differ");
                    } else {
                        // a host piece holds no byte any run holds
                        for (const auto & r : pr) {
                            CHECK(pc.off + pc.size <= r.off || pc.off >= r.off + r.len, "host piece overlaps a run");
                        }
                    }
                    pos += pc.size;
                }
                CHECK(pos == off + size, "pieces do not cover the upload");
                if (pred.empty()) {
                    const size_t ro = llama_moe_ring_find(pr, off, size);
                    CHECK((ro != SIZE_MAX) == (pcs.size() == 1 && pcs[0].roff != SIZE_MAX), "split and find disagree");
                }
            }
        }

        // the cache changed after the ring upload: whatever is found still holds the host bytes
        std::vector<bool> cached2 = cached;
        for (int64_t e = 0; e < n_expert; ++e) {
            if (u(rng) < 0.2) {
                cached2[e] = !cached2[e];
            }
        }
        for (const auto & [off, size] : stock_uploads(n_expert, es, used, cached2)) {
            const size_t ro = llama_moe_ring_find(runs, off, size);
            if (ro != SIZE_MAX) {
                CHECK(ro + size <= ring.size() && memcmp(ring.data() + ro, host.data() + off, size) == 0, "stale find, bytes differ");
            }
        }
    }
}

static void test_fifo(std::mt19937 & rng) {
    for (int iter = 0; iter < 3000; ++iter) {
        llama_moe_ring_fifo f;
        const size_t cap = 1 + rng() % 5000;
        f.reset(cap);
        std::vector<uint8_t> owner(cap, 0); // live entries per byte
        struct live { int id; size_t s, len; bool consumed; };
        std::vector<live> lv;
        int next_id = 0;
        for (int step = 0; step < 200; ++step) {
            if (rng() % 3 == 0 && !lv.empty()) {
                // consume the oldest unconsumed entry (graph order)
                for (auto & l : lv) {
                    if (!l.consumed) {
                        l.consumed = true;
                        auto * it = f.find(l.id);
                        CHECK(it != nullptr, "consumed entry not in the fifo");
                        if (it) {
                            it->consumed = true;
                        }
                        break;
                    }
                }
                continue;
            }
            const size_t len = 1 + rng() % (cap + cap/4);
            std::vector<int> popped;
            const bool all_consumed = std::all_of(lv.begin(), lv.end(), [](const live & l) { return l.consumed; });
            const size_t s = f.place(next_id, len, popped);
            for (int id : popped) {
                auto it = std::find_if(lv.begin(), lv.end(), [id](const live & l) { return l.id == id; });
                CHECK(it != lv.end() && it->consumed, "popped an unconsumed entry");
                if (it != lv.end()) {
                    for (size_t b = it->s; b < it->s + it->len; ++b) {
                        owner[b]--;
                    }
                    lv.erase(it);
                }
            }
            if (s == SIZE_MAX) {
                CHECK(len > cap || !all_consumed, "no room although every entry was consumed (len %zu cap %zu)", len, cap);
                continue;
            }
            CHECK(len <= cap && s + len <= cap, "entry outside the ring");
            for (size_t b = s; b < s + len && b < cap; ++b) {
                CHECK(owner[b] == 0, "overlap with a live entry at %zu", b);
                owner[b]++;
            }
            lv.push_back({ next_id, s, len, false });
            next_id++;
        }
    }
}

// a graph's tensors in order, a producer that issues as far ahead as the ring allows, a consumer in the same order
static void test_pipeline(std::mt19937 & rng) {
    for (int iter = 0; iter < 2000; ++iter) {
        const int n = 1 + rng() % 130;
        std::vector<size_t> len(n);
        size_t mx = 0;
        for (auto & l : len) {
            l = rng() % 7 == 0 ? 0 : 1 + rng() % 1000;
            mx = std::max(mx, l);
        }
        const int depth = 2 + rng() % 3;
        llama_moe_ring_fifo f;
        f.reset(std::max<size_t>(1, depth*mx));
        int issued = 0;
        std::vector<int> state(n, 0); // 0 not issued, 1 issued, 2 skipped (empty or too large)
        auto advance = [&]() {
            while (issued < n) {
                if (len[issued] == 0 || len[issued] > f.cap) {
                    state[issued++] = 2;
                    continue;
                }
                std::vector<int> popped;
                if (f.place(issued, len[issued], popped) == SIZE_MAX) {
                    break;
                }
                state[issued++] = 1;
            }
        };
        advance();
        for (int t = 0; t < n; ++t) {
            if (state[t] == 0) {
                advance();
            }
            CHECK(state[t] != 0, "tensor %d not issued when its copy starts (depth %d)", t, depth);
            if (state[t] == 1) {
                auto * it = f.find(t);
                CHECK(it != nullptr, "issued entry missing");
                if (it) {
                    it->consumed = true;
                }
            }
            advance();
        }
    }
}

int main() {
    std::mt19937 rng(42);
    test_runs(rng);
    test_fifo(rng);
    test_pipeline(rng);
    printf("test-moe-prompt-ring: %d checks, %d failures\n", checks, fails);
    return fails == 0 ? 0 : 1;
}
