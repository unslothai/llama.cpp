// SPDX-License-Identifier: AGPL-3.0-only
// Which K/V tiles a step of a few tokens reads with GGML_HIP_FA_STEP_SKIP=1 (ggml-cuda/fattn-skip.h), without a GPU:
//  1. the bits that all threads of a block find together are the tiles with a cell that a query of the block sees, for every tile size of the kernels
//  2. the sums of the attention without the other tiles are the same to the bit as with them, in fp32 and with the fp16 sum of a tile
//  3. steps, lengths and masks that the switch does not take
#include "ggml-cuda/fattn-skip.h"

#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct ring { int n_kv, window, n_past, n_q, chats; };

// position and chat of each cell: the first chats hold a window each, chat 0 fills the rest of the ring in order
static std::vector<uint16_t> make_mask(const ring & r, const int stride) {
    std::vector<uint16_t> m(size_t(r.n_q)*stride, 0xfc00);
    const int other = std::min((r.chats - 1)*r.window, r.n_kv - r.window - r.n_q);
    const int n     = r.n_kv - other;
    const int n_all = r.n_past + r.n_q;
    for (int p = std::max(0, n_all - n); p < n_all; ++p) {
        const int c = other + p % n;
        for (int q = 0; q < r.n_q; ++q) {
            const int d = r.n_past + q - p;
            if (d >= 0 && d < r.window) {
                m[size_t(q)*stride + c] = 0;
            }
        }
    }
    return m;
}

static long n_checks = 0;

template <int ncols1, int tile, int nthreads>
static void check_bits(const std::vector<uint16_t> & m, const int stride, const int n_kv, const int n_q, const int n_blocks) {
    for (int q0 = 0; q0 < n_q; q0 += ncols1) {
        for (int y = 0; y < n_blocks; ++y) {
            uint64_t live = 0;
            for (int tid = 0; tid < nthreads; ++tid) {
                live |= fattn_skip_live<ncols1, tile, nthreads>(m.data(), stride, y*tile, n_blocks*tile, n_kv, q0, n_q, tid);
            }
            int i = 0;
            for (int k = y*tile; k < n_kv; k += n_blocks*tile, ++i) {
                bool see = false;
                for (int q = q0; q < std::min(q0 + ncols1, n_q); ++q) {
                    for (int c = k; c < k + tile; ++c) {
                        see = see || m[size_t(q)*stride + c] != 0xfc00;
                    }
                }
                assert(i >= FATTN_SKIP_MAX_TILES || see == bool(live >> i & 1));
                ++n_checks;
            }
        }
    }
}

static uint32_t bits(const float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

#if defined(__FLT16_MAX__)
typedef _Float16 half_t;
#else
typedef float half_t; // compilers without fp16: the fp32 half of the check only
#endif

// the sums of flash_attn_tile for one query head: maximum, weights, values of a tile in fp16, sum of the tiles in fp32
static std::vector<uint32_t> attention(const std::vector<uint16_t> & m, const int n_kv, const int tile, const int y, const int n_blocks, const uint64_t live, int & n_read) {
    constexpr int D = 16;
    std::mt19937 rng(77 + n_kv);
    std::normal_distribution<float> dist;
    std::vector<float> score(n_kv), value(size_t(n_kv)*D);
    for (float & x : score) { x = 3.0f*dist(rng); }
    for (float & x : value) { x = float(half_t(0.4f + dist(rng))); }
    float top = -FLT_MAX/2.0f, sum = 0.0f, acc[D] = {};
    int i = 0;
    for (int k = y*tile; k < n_kv; k += n_blocks*tile, ++i) {
        if (i < FATTN_SKIP_MAX_TILES && !(live >> i & 1)) {
            continue;
        }
        n_read += tile;
        std::vector<float> s(tile);
        float top_new = top;
        for (int c = 0; c < tile; ++c) {
            s[c]    = score[k + c] + (m[k + c] == 0xfc00 ? -INFINITY : 0.0f);
            top_new = fmaxf(top_new, s[c] + 3.0f*0.6931f);
        }
        const float scale = expf(top - top_new);
        top = top_new;
        sum *= scale;
        half_t part[D] = {};
        for (float & a : acc) { a *= scale; }
        for (int c = 0; c < tile; ++c) {
            const float w = expf(s[c] - top);
            sum += w;
            for (int d = 0; d < D; ++d) {
                part[d] = half_t(part[d] + half_t(w)*half_t(value[size_t(k + c)*D + d]));
            }
        }
        for (int d = 0; d < D; ++d) { acc[d] += float(part[d]); }
    }
    std::vector<uint32_t> r = { bits(top), bits(sum) };
    for (const float a : acc) { r.push_back(bits(a)); }
    return r;
}

static void check_sums(const std::vector<uint16_t> & m, const int n_kv, const int tile, const int n_blocks, int & n_read, int & n_all) {
    for (int y = 0; y < n_blocks; ++y) {
        uint64_t live = 0;
        for (int tid = 0; tid < 128; ++tid) {
            live |= tile == 64 ? fattn_skip_live<1, 64, 128>(m.data(), n_kv, y*tile, n_blocks*tile, n_kv, 0, 1, tid)
                               : fattn_skip_live<1, 32, 128>(m.data(), n_kv, y*tile, n_blocks*tile, n_kv, 0, 1, tid);
        }
        assert(attention(m, n_kv, tile, y, n_blocks, live, n_read) == attention(m, n_kv, tile, y, n_blocks, ~uint64_t(0), n_all));
        ++n_checks;
    }
}

int main() {
    std::mt19937 rng(1);
    std::vector<ring> rings = {
        { 5120, 1024, 9000, 3, 1 }, { 5120, 1024, 10600, 3, 1 }, { 5120, 1024, 10237, 3, 1 }, { 5120, 1024, 9000, 4, 3 }, { 2560, 1024, 7000, 3, 1 },
        { 5376, 1024, 9000, 3, 1 }, { 5376, 1024, 11100, 3, 1 }, { 5120, 1024, 700, 3, 1 }, { 8192, 8192, 8189, 3, 1 }, { 8192, 8192, 4000, 1, 1 },
    };
    for (int i = 0; i < 40; ++i) {
        rings.push_back({ 256*int(5 + rng() % 28), 1 + int(rng() % 1200), int(rng() % 30000), 1 + int(rng() % 4), 1 + int(rng() % 4) });
    }
    int n_read = 0, n_all = 0;
    for (const ring & r : rings) {
        const int stride = r.n_kv + 256*int(rng() % 2);
        std::vector<uint16_t> m = make_mask(r, stride);
        for (const int n_blocks : { 1, 2, 3, 7, 15, 16, 40 }) {
            // (queries, cells per tile, threads) of the kernels with the variant, see the tables in fattn-tile.cuh
            check_bits<4,  64, 128>(m, stride, r.n_kv, r.n_q, n_blocks);
            check_bits<2,  32,  64>(m, stride, r.n_kv, r.n_q, n_blocks);
            check_bits<4,  32, 128>(m, stride, r.n_kv, r.n_q, n_blocks);
            check_bits<2,  32, 128>(m, stride, r.n_kv, r.n_q, n_blocks);
            check_bits<1,  32,  64>(m, stride, r.n_kv, r.n_q, n_blocks);
            check_bits<4,  64, 256>(m, stride, r.n_kv, r.n_q, n_blocks);
            check_bits<1, 128, 256>(m, stride, r.n_kv, r.n_q, n_blocks);
        }
        m.resize(r.n_kv);
        check_sums(m, r.n_kv, 64, 5, n_read, n_all);
        check_sums(m, r.n_kv, 32, 15, n_read, n_all);
    }
    // the rings of today's launches after a long prompt: cells that a step of 3 tokens reads
    for (const ring & r : { ring{ 5120, 1024, 16811, 3, 1 }, ring{ 2560, 1024, 16811, 3, 1 }, ring{ 5376, 1024, 9354, 3, 1 } }) {
        double cells = 0;
        const int tile = r.n_kv == 5376 ? 32 : 64;
        int n = 0;
        for (int p = 0; p < r.n_kv; p += 13, ++n) {
            ring s = r;
            s.n_past += p;
            const std::vector<uint16_t> m = make_mask(s, r.n_kv);
            for (int k = 0; k < r.n_kv; k += tile) {
                bool see = false;
                for (int q = 0; q < r.n_q; ++q) {
                    see = see || std::any_of(m.begin() + size_t(q)*r.n_kv + k, m.begin() + size_t(q)*r.n_kv + k + tile, [](uint16_t v) { return v != 0xfc00; });
                }
                cells += see ? tile : 0;
            }
        }
        printf("ring of %d cells, window %d, 3 tokens, tiles of %d: %.0f cells read on average\n", r.n_kv, r.window, tile, cells/n);
    }
    // what the switch takes
    const auto want = [](int64_t n_q, int64_t n_kv, bool f16 = true, int64_t ne2 = 1, size_t addr = 64, size_t nb1 = 10240, float bias = 0.0f) {
        return fattn_skip_wanted(n_q, n_kv, f16, n_kv, ne2, addr, nb1, nb1*4, bias);
    };
    assert(want(1, 5120) && want(3, 5120) && want(4, 2560) && want(3, 8192));
    assert(!want(5, 5120) && !want(0, 5120) && !want(3, 1024) && !want(3, 8448) && !want(3, 5000));
    assert(!want(3, 5120, false) && !want(3, 5120, true, 24) && !want(3, 5120, true, 1, 4) && !want(3, 5120, true, 1, 64, 10244) && !want(3, 5120, true, 1, 64, 10240, 8.0f));
    static_assert(fattn_skip_compiled(128, 128, 4, 1, false, true, false, false) && fattn_skip_compiled(256, 256, 4, 2, false, false, false, false), "Inkling 2 and Gemma 4");
    static_assert(!fattn_skip_compiled(512, 512, 4, 8, false, false, false, false) && !fattn_skip_compiled(128, 128, 8, 1, false, true, false, false) &&
        !fattn_skip_compiled(256, 256, 1, 8, false, false, false, true) && !fattn_skip_compiled(128, 128, 4, 1, false, true, true, false), "others");
    static_assert(fattn_skip_compiled_vec(128, 1, 1, false) && !fattn_skip_compiled_vec(256, 1, 1, false) && !fattn_skip_compiled_vec(128, 2, 1, false), "one token of Inkling 2");
#if !defined(GGML_USE_HIP)
    assert(!ggml_hip_fa_skip_masked());
#endif
    printf("%ld checks, same bits with %d of %d cells: OK\n", n_checks, n_read, n_all);
    return 0;
}
