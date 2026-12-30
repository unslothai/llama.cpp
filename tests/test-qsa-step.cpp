// SPDX-License-Identifier: AGPL-3.0-only
// The block selection of a Qwen4 attention layer in a small step, built as src/models/qwen4exp.cpp builds it: the raw index keys are stored,
// the blocks that the step completes are pooled and stored, all blocks are scored, the best ones become a cell list and its mask.
//
// test-qsa-step            every case twice on the device: once as the model builds it, once with a node between the parts, so that no two of
//                          them can run in one kernel. The index cache, the lists and the masks must have equal bits, the lists must be those
//                          of the scores (computed here), and one changed key must be found.
//                          Which of several equal scores the top-k takes is open for 1 or 2 rows of up to 2,048 blocks (DeviceTopK of CUB with
//                          determinism::not_guaranteed): there the lists must be a right choice, and with GGML_CUDA_QSA_STEP_SELECT=1 the one
//                          that takes the lowest blocks. The reference runs twice, so that its own differences are counted.
// test-qsa-step --bench N  time of 10 layers as the model builds them, N steps
// test-qsa-step --need S   fails unless a log line with each of the comma separated words appeared (the kernel ran)
// The switches GGML_CUDA_QSA_INDEX_STEP and GGML_CUDA_QSA_STEP_SELECT come from the environment.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

static constexpr int64_t DIM = 128, HEADS = 4, KPOOL = 4, TOP = 2048;

struct tcase {
    int64_t n_tokens, n_kv, n_new;
    bool    inplace;
    int     ties; // 0: none, 1: many equal scores, 2: most blocks are not visible, 3: fewer visible blocks than picks
};

static std::string g_log;

static void on_log(ggml_log_level level, const char * text, void * user) {
    (void) level;
    (void) user;
    if (strstr(text, "GGML_CUDA_QSA_") != nullptr) {
        g_log += text;
    }
}

struct layer {
    ggml_tensor * cache, * k_raw, * q, * weight; // state and inputs
    ggml_tensor * score = nullptr, * top_k = nullptr, * rows = nullptr, * mask = nullptr;
};

struct world {
    ggml_context * cs = nullptr;
    ggml_context * cg = nullptr;
    ggml_cgraph  * g  = nullptr;
    ggml_backend_buffer_t bs = nullptr;
    ggml_gallocr_t galloc = nullptr;
    ggml_tensor * raw_rows, * members, * rep, * pos, * tail, * blocks, * pmask;
    std::vector<layer> layers;
    int64_t n_res = 0;
};

static ggml_tensor * top_k_rows(ggml_context * c, ggml_tensor * top_k, ggml_tensor * score, ggml_tensor * blocks, ggml_tensor * extra, int64_t n_kv, int64_t n_res, ggml_type type) {
    ggml_tensor * args[] = { top_k, score, blocks, extra };
    ggml_tensor * t = ggml_custom_4d(c, type, n_res, top_k->ne[1], 1, 1, args, 4, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
    const int32_t p[2] = { (int32_t) n_kv, 1 };
    memcpy(&t->op_params[GGML_INTERNAL_OP_PARAMS], p, sizeof(p));
    return t;
}

// apart: a node that has nothing to do with the selection between its parts
static void build(world & w, ggml_backend_t be, const tcase & c, const int n_layers, const bool apart) {
    const int64_t nt = c.n_tokens, n_pool = c.n_kv/KPOOL, n_top = std::min(n_pool, TOP/KPOOL), row = c.inplace ? DIM : 2*DIM;
    w.n_res = GGML_PAD(n_top*KPOOL + KPOOL - 1, 256);
    w.cs = ggml_init({ ggml_tensor_overhead()*(size_t) (n_layers*8 + 16), nullptr, true });
    w.cg = ggml_init({ ggml_tensor_overhead()*(size_t) (n_layers*80 + 64) + ggml_graph_overhead_custom(4096, false), nullptr, true });
    w.g  = ggml_new_graph_custom(w.cg, 4096, false);
    w.raw_rows = ggml_new_tensor_1d(w.cs, GGML_TYPE_I64, nt);
    w.members  = ggml_new_tensor_1d(w.cs, GGML_TYPE_I32, KPOOL*c.n_new);
    w.rep      = ggml_new_tensor_1d(w.cs, GGML_TYPE_I64, c.n_new);
    w.pos      = ggml_new_tensor_1d(w.cs, GGML_TYPE_I32, 4*c.n_new);
    w.tail     = ggml_new_tensor_2d(w.cs, GGML_TYPE_I32, KPOOL - 1, nt);
    w.blocks   = ggml_new_tensor_2d(w.cs, GGML_TYPE_I32, KPOOL, n_pool);
    w.pmask    = ggml_new_tensor_2d(w.cs, GGML_TYPE_F16, n_pool, nt);
    ggml_tensor * spare = ggml_new_tensor_1d(w.cs, GGML_TYPE_F32, 4);
    ggml_context * g = w.cg;
    const auto space = [&]() {
        if (apart) {
            ggml_tensor * t = ggml_scale(g, spare, 2.0f);
            ggml_set_output(t);
            ggml_build_forward_expand(w.g, t);
        }
    };
    int sections[4] = { 11, 11, 10, 0 };
    for (int il = 0; il < n_layers; ++il) {
        layer l;
        l.cache  = ggml_new_tensor_2d(w.cs, GGML_TYPE_F16, row, c.n_kv);
        l.k_raw  = ggml_new_tensor_2d(w.cs, GGML_TYPE_F32, DIM, nt);
        l.q      = ggml_new_tensor_3d(w.cs, GGML_TYPE_F32, DIM, HEADS, nt);
        l.weight = ggml_new_tensor_1d(w.cs, GGML_TYPE_F32, DIM);
        // the model's k_raw is the result of a product
        ggml_tensor * k_raw = ggml_scale(g, l.k_raw, 1.0f);

        ggml_tensor * packed = k_raw;
        if (!c.inplace) {
            ggml_tensor * zero = ggml_fill(g, ggml_new_tensor_2d(g, GGML_TYPE_F32, DIM, nt), 0.0f);
            packed = ggml_concat(g, k_raw, zero, 0);
        }
        packed = ggml_reshape_3d(g, packed, row, 1, nt);
        packed = ggml_clamp(g, packed, -65504.0f, 65504.0f);
        packed = ggml_view_2d(g, packed, row, nt, packed->nb[2], 0);
        ggml_build_forward_expand(w.g, ggml_set_rows(g, l.cache, packed, w.raw_rows));
        space();

        ggml_tensor * key  = ggml_view_2d(g, l.cache, DIM, c.n_kv, l.cache->nb[1], 0);
        ggml_tensor * poolk = ggml_view_2d(g, l.cache, DIM, c.n_kv, l.cache->nb[1], ggml_row_size(GGML_TYPE_F16, row - DIM));
        ggml_tensor * m = ggml_reshape_3d(g, ggml_get_rows(g, key, w.members), DIM, KPOOL, c.n_new);
        ggml_tensor * p = nullptr;
        for (int64_t k = 0; k < KPOOL; ++k) {
            ggml_tensor * s = ggml_view_2d(g, m, DIM, c.n_new, m->nb[2], k*m->nb[1]);
            p = p ? ggml_add(g, p, s) : ggml_cont(g, s);
        }
        p = ggml_scale(g, p, 1.0f/KPOOL);
        p = ggml_mul(g, ggml_rms_norm(g, p, 1e-6f), l.weight);
        p = ggml_reshape_3d(g, p, DIM, 1, c.n_new);
        p = ggml_rope_multi(g, p, w.pos, nullptr, DIM/2, sections, GGML_ROPE_TYPE_IMROPE, 1048576, 1e7f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        p = ggml_reshape_2d(g, p, DIM, c.n_new);
        ggml_build_forward_expand(w.g, ggml_set_rows(g, poolk, p, w.rep));

        ggml_tensor * pooled = ggml_view_3d(g, l.cache, DIM, 1, n_pool, ggml_row_size(GGML_TYPE_F16, DIM), KPOOL*l.cache->nb[1],
            (KPOOL - 1)*l.cache->nb[1] + ggml_row_size(GGML_TYPE_F16, row - DIM));
        ggml_tensor * hw = ggml_fill(g, ggml_new_tensor_2d(g, GGML_TYPE_F32, HEADS, nt), 1.0f/sqrtf((float) DIM));
        l.score = ggml_lightning_indexer(g, l.q, pooled, hw, w.pmask);
        l.top_k = ggml_top_k(g, l.score, n_top);
        if (apart) { // read back
            ggml_set_output(l.score);
            ggml_set_output(l.top_k);
        }
        ggml_build_forward_expand(w.g, l.top_k);
        space();
        l.rows = top_k_rows(g, l.top_k, l.score, w.blocks, w.tail, c.n_kv, w.n_res, GGML_TYPE_I32);
        ggml_set_output(l.rows);
        ggml_build_forward_expand(w.g, l.rows);
        space();
        l.mask = top_k_rows(g, l.top_k, l.score, w.blocks, w.tail, c.n_kv, w.n_res, GGML_TYPE_F16);
        ggml_set_output(l.mask);
        ggml_build_forward_expand(w.g, l.mask);
        w.layers.push_back(l);
    }
    w.bs = ggml_backend_alloc_ctx_tensors(w.cs, be);
    GGML_ASSERT(w.bs != nullptr);
    w.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    GGML_ASSERT(ggml_gallocr_alloc_graph(w.galloc, w.g));
}

static void fill(world & w, const tcase & c, const uint32_t seed, const bool change) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd;
    const int64_t nt = c.n_tokens, n_pool = c.n_kv/KPOOL;
    // the step writes the last cells; its blocks are the last ones, blocks beyond the first are earlier ones that are pooled again
    std::vector<int64_t> cells(nt), rep(c.n_new);
    for (int64_t t = 0; t < nt; ++t) {
        cells[t] = c.n_kv - nt + t;
    }
    std::vector<int32_t> mem(KPOOL*c.n_new), pos(4*c.n_new), blocks(KPOOL*n_pool), tail((KPOOL - 1)*nt);
    for (int64_t p = 0; p < c.n_new; ++p) {
        const int64_t b = n_pool - 1 - p;
        for (int64_t k = 0; k < KPOOL; ++k) {
            mem[KPOOL*p + k] = (int32_t) (KPOOL*b + k);
        }
        rep[p] = KPOOL*b + KPOOL - 1;
        for (int64_t s = 0; s < 3; ++s) {
            pos[s*c.n_new + p] = (int32_t) (KPOOL*b + 7*s);
        }
        pos[3*c.n_new + p] = 0;
    }
    for (int64_t i = 0; i < KPOOL*n_pool; ++i) {
        blocks[i] = (int32_t) i;
    }
    for (size_t i = 0; i < tail.size(); ++i) {
        tail[i] = (int32_t) (i % 5 == 4 ? c.n_kv : (i*13) % c.n_kv); // n_kv: no cell
    }
    for (int64_t i = n_pool - n_pool/16; i < n_pool; ++i) {
        blocks[KPOOL*i + 1 + i % 3] = i % 2 ? (int32_t) c.n_kv : blocks[KPOOL*i + 1 + i % 3];
    }
    std::vector<ggml_fp16_t> pm(n_pool*nt);
    for (size_t i = 0; i < pm.size(); ++i) {
        const int64_t b = (int64_t) i % n_pool;
        const bool hidden = c.ties == 2 ? rng() % 4 != 0 : c.ties == 3 ? b >= TOP/KPOOL - 100 : b == n_pool - 1 || rng() % 64 == 0;
        pm[i] = ggml_fp32_to_fp16(hidden ? -INFINITY : 0.0f);
    }
    ggml_backend_tensor_set(w.raw_rows, cells.data(), 0, ggml_nbytes(w.raw_rows));
    ggml_backend_tensor_set(w.members, mem.data(), 0, ggml_nbytes(w.members));
    ggml_backend_tensor_set(w.rep, rep.data(), 0, ggml_nbytes(w.rep));
    ggml_backend_tensor_set(w.pos, pos.data(), 0, ggml_nbytes(w.pos));
    ggml_backend_tensor_set(w.tail, tail.data(), 0, ggml_nbytes(w.tail));
    ggml_backend_tensor_set(w.blocks, blocks.data(), 0, ggml_nbytes(w.blocks));
    ggml_backend_tensor_set(w.pmask, pm.data(), 0, ggml_nbytes(w.pmask));
    std::vector<ggml_fp16_t> cache;
    for (layer & l : w.layers) {
        const int64_t row = l.cache->ne[0];
        if (cache.empty() || w.layers.size() <= 2) { // the many layers of --bench share their keys
            cache.resize(row*c.n_kv);
            for (int64_t r = 0; r < c.n_kv; ++r) {
                const int64_t from = c.ties == 1 && r >= 8*KPOOL ? r % (8*KPOOL) : -1; // 8 different keys only
                for (int64_t i = 0; i < row; ++i) {
                    cache[r*row + i] = from >= 0 ? cache[from*row + i] : ggml_fp32_to_fp16(nd(rng));
                }
            }
        }
        std::vector<float> k(DIM*nt), q(DIM*HEADS*nt), wt(DIM);
        for (float & v : k)  { v = 3.0f*nd(rng); }
        for (float & v : q)  { v = nd(rng); }
        for (float & v : wt) { v = 1.0f + 0.1f*nd(rng); }
        k[5] = 1e6f; // beyond half precision: the clamp acts
        if (change) {
            k[DIM*(nt - 1) + 77] += 0.25f;
        }
        ggml_backend_tensor_set(l.cache, cache.data(), 0, ggml_nbytes(l.cache));
        ggml_backend_tensor_set(l.k_raw, k.data(), 0, ggml_nbytes(l.k_raw));
        ggml_backend_tensor_set(l.q, q.data(), 0, ggml_nbytes(l.q));
        ggml_backend_tensor_set(l.weight, wt.data(), 0, ggml_nbytes(l.weight));
    }
}

template <typename T>
static std::vector<T> get(const ggml_tensor * t) {
    std::vector<T> v(ggml_nbytes(t)/sizeof(T));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

static void clear(world & w) {
    ggml_gallocr_free(w.galloc);
    ggml_backend_buffer_free(w.bs);
    ggml_free(w.cg);
    ggml_free(w.cs);
}

// what the lists of a layer follow from, read from the run with the parts apart
struct source {
    std::vector<float>   score;
    std::vector<int32_t> blocks, tail;
};

// larger floats have larger keys, the order of top-k.cu
static uint32_t key_of(const float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u ^ (u >> 31 ? 0xffffffffu : 0x80000000u);
}

// the picks of one row by the rule of the radix kernels: the best scores, of equal ones the lowest blocks; in block order
static std::vector<int32_t> lowest_picks(const source & src, const int64_t t, const int64_t n_pool, const int64_t n_top) {
    std::vector<int32_t> p(n_pool);
    for (int64_t b = 0; b < n_pool; ++b) {
        p[b] = (int32_t) b;
    }
    const float * s = src.score.data() + t*n_pool;
    std::stable_sort(p.begin(), p.end(), [&](int32_t x, int32_t y) { return key_of(s[x]) > key_of(s[y]); });
    p.resize(n_top);
    std::sort(p.begin(), p.end());
    return p;
}

// the block that each part of the list holds, -1: a pick that is not visible and lists no cell (every visible block has at least 3 cells)
static std::vector<int32_t> listed_picks(const std::vector<int32_t> & rows, const int64_t t, const int64_t n_res, const int64_t n_top) {
    std::vector<int32_t> p(n_top, -1);
    for (int64_t e = 0; e < n_top*KPOOL; ++e) {
        const int32_t v = rows[t*n_res + e];
        if (v >= 0) {
            p[e/KPOOL] = (int32_t) (v/KPOOL);
        }
    }
    return p;
}

// lowest: the picks must be those of lowest_picks, else any right choice among equal scores will do
static bool lists_ok(const source & src, const tcase & c, const int64_t n_res, const std::vector<int32_t> & rows, const std::vector<ggml_fp16_t> & mask, const bool lowest) {
    const int64_t n_pool = c.n_kv/KPOOL, n_top = std::min(n_pool, TOP/KPOOL);
    for (int64_t t = 0; t < c.n_tokens; ++t) {
        const float * s = src.score.data() + t*n_pool;
        const std::vector<int32_t> p = lowest ? lowest_picks(src, t, n_pool, n_top) : listed_picks(rows, t, n_res, n_top);
        // the picks are different visible blocks in block order, and the worst one is not below the best visible block that was left out
        std::vector<char> in(n_pool, 0);
        int64_t visible = 0, taken = 0;
        int32_t last = -1;
        for (int32_t b : p) {
            if (b < 0 || !(s[b] > -INFINITY)) {
                continue;
            }
            if (b >= n_pool || b <= last) {
                printf("  token %d: block %d after block %d\n", (int) t, b, last);
                return false;
            }
            in[b] = 1;
            last  = b;
            taken++;
        }
        float lo = INFINITY, hi = -INFINITY;
        for (int64_t b = 0; b < n_pool; ++b) {
            visible += s[b] > -INFINITY;
            (in[b] ? lo : hi) = in[b] ? std::min(lo, s[b]) : std::max(hi, s[b]);
        }
        if (taken != std::min(visible, n_top) || lo < hi) {
            printf("  token %d: %d of %d visible blocks taken, worst taken %g, best left out %g\n", (int) t, (int) taken, (int) visible, lo, hi);
            return false;
        }
        for (int64_t e = 0; e < n_res; ++e) {
            int32_t v = -1;
            if (e < n_top*KPOOL) {
                const int32_t b = p[e/KPOOL];
                v = b >= 0 && s[b] > -INFINITY ? src.blocks[KPOOL*b + e % KPOOL] : -1;
            } else if (e < n_top*KPOOL + KPOOL - 1) {
                v = src.tail[t*(KPOOL - 1) + e - n_top*KPOOL];
            }
            v = v >= 0 && v < c.n_kv ? v : -1;
            const float m = ggml_fp16_to_fp32(mask[t*n_res + e]);
            if (rows[t*n_res + e] != v || (v >= 0 ? m != 0.0f : !(m < -1e30f))) {
                printf("  token %d entry %d: cell %d, wanted %d, mask %g\n", (int) t, (int) e, rows[t*n_res + e], v, m);
                return false;
            }
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    int bench = 0;
    std::string need;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--bench")) {
            bench = atoi(argv[i + 1]);
        } else if (!strcmp(argv[i], "--need")) {
            need = argv[i + 1];
        }
    }
    ggml_backend_load_all();
    ggml_log_set(on_log, nullptr);
    ggml_backend_t be = ggml_backend_init_best();
    GGML_ASSERT(be != nullptr);
    printf("device %s\n", ggml_backend_name(be));

    if (bench > 0) {
        for (const int64_t n_kv : { (int64_t) 2560, (int64_t) 4096, (int64_t) 8192, (int64_t) 16384, (int64_t) 32768, (int64_t) 65536, (int64_t) 131072 }) {
            for (const int64_t nt : { 1, 2, 4, 8 }) {
                const tcase c = { nt, n_kv, 1 + (nt + 3)/4 - (nt == 1), false, 0 };
                world w;
                build(w, be, c, 10, false);
                fill(w, c, 1, false);
                std::vector<double> us;
                for (int r = 0; r < bench + 5; ++r) {
                    const auto t0 = std::chrono::steady_clock::now();
                    GGML_ASSERT(ggml_backend_graph_compute(be, w.g) == GGML_STATUS_SUCCESS);
                    if (r >= 5) {
                        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                    }
                }
                std::sort(us.begin(), us.end());
                printf("BENCH n_kv=%d tokens=%d  med %8.1f us per step of 10 layers  min %8.1f\n", (int) n_kv, (int) nt, us[us.size()/2], us[0]);
                fflush(stdout);
                clear(w);
            }
        }
        printf("%s", g_log.c_str());
        return 0;
    }

    std::vector<tcase> cases;
    for (const int64_t nt : { 1, 2, 3, 4, 5, 8 }) {
        for (const int64_t n_kv : { 2304, 4096, 8192, 8448, 16384, 16640, 32768, 33024, 50176 }) {
            cases.push_back({ nt, n_kv, 1 + nt % 4, (nt + n_kv/256) % 3 == 0, (int) ((nt + n_kv/256) % 4) });
        }
    }
    const char * sel = getenv("GGML_CUDA_QSA_STEP_SELECT");
    const bool one_kernel = strncmp(ggml_backend_name(be), "CUDA", 4) == 0 && sel != nullptr && atoi(sel) == 1;
    int bad = 0, changed = 0, n_open = 0, n_self = 0;
    for (const tcase & c : cases) {
        const int64_t n_pool = c.n_kv/KPOOL;
        const bool open   = c.n_tokens <= 2 && n_pool <= 2048; // which of equal scores the device takes is not fixed
        const bool lowest = one_kernel && n_pool <= 8192;      // the selection in one kernel: the lowest blocks
        std::vector<uint8_t> keys[4], list[4];
        std::vector<source> src;
        bool lists = true;
        for (int arm = 0; arm < 4; ++arm) { // apart, as the model, as the model with one changed key, apart again
            world w;
            build(w, be, c, 2, arm == 0 || arm == 3);
            fill(w, c, 100 + (uint32_t) (&c - cases.data()), arm == 2);
            for (int step = 0; step < 3; ++step) { // the later steps run from a recorded graph
                GGML_ASSERT(ggml_backend_graph_compute(be, w.g) == GGML_STATUS_SUCCESS);
            }
            for (size_t il = 0; il < w.layers.size(); ++il) {
                const layer & l = w.layers[il];
                std::vector<int32_t>     rows = get<int32_t>(l.rows);
                std::vector<ggml_fp16_t> mask = get<ggml_fp16_t>(l.mask);
                if (arm == 0) {
                    src.push_back({ get<float>(l.score), get<int32_t>(w.blocks), get<int32_t>(w.tail) });
                }
                if (arm < 2) { // equal keys give equal scores, so those of the first run hold for the second one
                    lists = lists && lists_ok(src[il], c, w.n_res, rows, mask, arm == 1 && lowest);
                }
                const std::vector<uint8_t> cache = get<uint8_t>(l.cache);
                const auto add = [](std::vector<uint8_t> & to, const void * p, size_t n) { to.insert(to.end(), (const uint8_t *) p, (const uint8_t *) p + n); };
                add(keys[arm], cache.data(), cache.size());
                add(list[arm], rows.data(), rows.size()*sizeof(rows[0]));
                add(list[arm], mask.data(), mask.size()*sizeof(mask[0]));
            }
            clear(w);
        }
        const bool same_keys  = keys[0] == keys[1] && keys[0] == keys[3];
        const bool same_lists = list[0] == list[1];
        const bool self       = list[0] == list[3];
        const bool found      = keys[1] != keys[2];
        changed += found;
        n_open  += open && !same_lists;
        n_self  += !self;
        if (!same_keys || !lists || !found || (!open && (!same_lists || !self))) {
            printf("tokens %d cells %d new blocks %d in place %d ties %d: keys %s, lists %s and %s, changed key %s\n", (int) c.n_tokens, (int) c.n_kv, (int) c.n_new, c.inplace, c.ties,
                same_keys ? "equal" : "OTHER BITS", same_lists ? "equal" : open ? "another choice among equal scores" : "OTHER BITS", lists ? "right" : "WRONG", found ? "found" : "NOT FOUND");
            bad++;
        }
    }
    printf("equal scores, 1 or 2 rows: another choice than the parts apart in %d cases; the parts apart differ from themselves in %d\n", n_open, n_self);
    printf("%s", g_log.c_str());
    for (size_t at = 0; !need.empty() && at <= need.size(); ) {
        const size_t end = std::min(need.find(',', at), need.size());
        const std::string word = need.substr(at, end - at);
        if (g_log.find(word) == std::string::npos) {
            printf("did not run: %s\n", word.c_str());
            bad++;
        }
        at = end + 1;
    }
    printf("%d cases, %d changed keys found, %d bad: %s\n", (int) cases.size(), changed, bad, bad ? "FAIL" : "OK");
    ggml_backend_free(be);
    return bad ? 1 : 0;
}
