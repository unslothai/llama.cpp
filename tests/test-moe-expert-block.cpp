// SPDX-License-Identifier: AGPL-3.0-only
// The expert block of a small step with the MoE cache looked up within the graph, as llama_moe_cache builds it: router -> top-k -> lookup -> copies -> book,
// the pass of the cached experts, the pass of the copied ones, their sum, the weighted reduction and a sigmoid-gated shared expert, between two hyper-connection
// mixers (Qwen4). The result must have the bits of the same block without a cache, for any state of the cache.
//
// test-moe-expert-block [--lib DIR] [--layers N] [--tokens 1,2,4] [--steps N] [--warm N] [--miss F] [--slots N] [--small 0|1] [--mode check|ref|cache|poison]
//   check  (default) ref and cache: equal bits for every step; then poison: one copied expert has another weight, the bits must differ
//   ref / cache: one of the two alone, with the time of a step
// The switches of the CUDA backend (GGML_CUDA_MOE_STEP_TAIL, GGML_CUDA_MOE_MISS_STREAM, GGML_CUDA_CACHE_ASSIGN_QUICK, ...) come from the environment.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

struct params {
    int         layers = 4;
    int         steps  = 24;
    int         warm   = 12;
    int         slots  = 0;    // 0: the experts that stay the same and a few more, so that the other ones are copied each time
    float       miss   = 0.5f; // share of the layers that use an expert that is not cached, per step
    bool        small  = true;
    std::string tokens = "1,2,3,4,5,8";
    std::string mode   = "check";
};

struct dims {
    int64_t embd, lo, ff, ff_sh;
    int     n_expert;
    int64_t hc     = 4;
    int     n_used = 8;
};

struct result {
    std::vector<uint64_t> hash; // of the outputs of each step
    double med = 0.0, min = 0.0;
    int    n_copied = 0;
    bool   finite   = true;
    bool   ok       = false;
};

static std::mt19937 rng;

static std::vector<uint8_t> random_rows(ggml_type type, int64_t k, int64_t rows, float sigma) {
    std::normal_distribution<float> d(0.0f, sigma);
    std::vector<float> f((size_t) (k*rows)), im((size_t) k, 1.0f);
    for (float & v : f) {
        v = d(rng);
    }
    std::vector<uint8_t> q(ggml_row_size(type, k)*rows);
    if (type == GGML_TYPE_F32) {
        memcpy(q.data(), f.data(), q.size());
    } else {
        ggml_quantize_chunk(type, f.data(), q.data(), 0, rows, k, im.data());
    }
    return q;
}

// n experts of rows rows each: rows of 4 random experts in another order, so that the start is quick and no two experts are equal
static void fill_experts(uint8_t * dst, ggml_type type, int64_t k, int64_t rows, int n) {
    const std::vector<uint8_t> base = random_rows(type, k, rows*4, 0.02f);
    const size_t row = ggml_row_size(type, k);
    for (int e = 0; e < n; ++e) {
        for (int64_t r = 0; r < rows; ++r) {
            memcpy(dst + ((size_t) e*rows + r)*row, base.data() + ((size_t) (e % 4)*rows + (r + 7*e + 1) % rows)*row, row);
        }
    }
}

struct host_experts {
    ggml_backend_buffer_t buf = nullptr;
    uint8_t * w[3] = {}; // gate, up, down
    std::vector<uint8_t> vec;
};

static const ggml_type EXPERT_TYPE[3] = { GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K };

static size_t expert_bytes(const dims & d, int b) {
    return b < 2 ? ggml_row_size(EXPERT_TYPE[b], d.embd)*d.ff : ggml_row_size(EXPERT_TYPE[b], d.ff)*d.embd;
}

static result run(ggml_backend_t gpu, ggml_backend_t cpu, const params & p, const dims & d, const host_experts & host, const int nt, const bool cache, const bool poison) {
    result res;
    const int L     = p.layers;
    const int n_ids = d.n_used*nt;
    int slots = p.slots > 0 ? p.slots : L*std::min(n_ids, d.n_expert/4) + 2*L + 8;
    slots = std::max(slots, n_ids + 1);

    ggml_init_params ip = { ggml_tensor_overhead()*(size_t) (L*220 + 64) + ggml_graph_overhead_custom(16384, false), nullptr, true };
    ggml_context * cw = ggml_init(ip); // weights and state
    ggml_context * c  = ggml_init(ip);
    ggml_cgraph  * g  = ggml_new_graph_custom(c, 16384, false);

    std::map<std::string, std::vector<uint8_t>> pool;
    std::vector<std::pair<ggml_tensor *, std::string>> todo;
    rng.seed(5);
    const auto W = [&](ggml_type type, int64_t k, int64_t r, int64_t n = 1) {
        ggml_tensor * t = ggml_new_tensor_3d(cw, type, k, r, n);
        const std::string key = std::string(ggml_type_name(type)) + "_" + std::to_string(k) + "x" + std::to_string(r*n);
        if (pool.count(key) == 0) {
            pool[key] = random_rows(type, k, r*n, ggml_is_quantized(type) ? 0.02f : 1.0f);
        }
        todo.push_back({ t, key });
        return t;
    };

    // the experts on the device: all of them, or the slots of the cache
    ggml_tensor * bank[3];
    for (int b = 0; b < 3; ++b) {
        bank[b] = ggml_new_tensor_3d(cw, EXPERT_TYPE[b], b < 2 ? d.embd : d.ff, b < 2 ? d.ff : d.embd, cache ? slots : d.n_expert);
    }
    constexpr int n_class = 8, n_decay = 64;
    ggml_tensor * map = nullptr, * lru = nullptr, * crf = nullptr, * last_use = nullptr, * clock = nullptr, * decay = nullptr;
    if (cache) {
        map      = ggml_new_tensor_2d(cw, GGML_TYPE_I32, d.n_expert, L);
        lru      = ggml_new_tensor_1d(cw, GGML_TYPE_I32, 4*slots + 2*n_class + 4 + 2*64);
        crf      = ggml_new_tensor_2d(cw, GGML_TYPE_F32, d.n_expert, L);
        last_use = ggml_new_tensor_2d(cw, GGML_TYPE_I64, d.n_expert, L);
        clock    = ggml_new_tensor_1d(cw, GGML_TYPE_I64, L + 2);
        decay    = ggml_new_tensor_1d(cw, GGML_TYPE_F32, n_decay + n_class);
    }
    ggml_tensor * bias = ggml_new_tensor_3d(cw, GGML_TYPE_F32, d.n_expert, nt, L); // picks the experts of each step

    const int64_t E = d.embd, HC = d.hc, LO = d.lo;
    const auto mix = [&](ggml_tensor * x, ggml_tensor ** inject) {
        ggml_tensor * xn   = ggml_reshape_2d(c, ggml_mul(c, ggml_rms_norm(c, x, 1e-6f), W(GGML_TYPE_F32, E, HC)), HC*E, nt);
        ggml_tensor * li   = ggml_scale(c, ggml_mul_mat(c, W(GGML_TYPE_Q8_0, HC*E, LO + HC), xn), 1.0f/HC);
        ggml_tensor * lo   = ggml_view_2d(c, li, LO, nt, li->nb[1], 0);
        *inject            = ggml_view_2d(c, li, HC, nt, li->nb[1], LO*sizeof(float));
        ggml_tensor * gate = ggml_mul_mat(c, W(GGML_TYPE_Q8_0, LO, HC*E), ggml_silu(c, lo));
        ggml_tensor * m    = ggml_dsv4_hc_pre_gated(c, ggml_reshape_3d(c, xn, E, HC, nt), ggml_reshape_3d(c, gate, E, HC, nt), 1.0f/HC);
        ggml_build_forward_expand(g, m);
        return m;
    };
    static const bool ids_in_place = [] { const char * e = getenv("LLAMA_MOE_CACHE_IDS_IN_PLACE"); return e != nullptr && atoi(e) != 0; }();

    ggml_tensor * stream = W(GGML_TYPE_F32, E, HC, nt), * blk = W(GGML_TYPE_F32, E, nt), * inj = W(GGML_TYPE_F32, HC, nt);
    ggml_tensor * lru_last = lru;
    for (int l = 0; l < L; ++l) {
        stream = ggml_dsv4_hc_post(c, blk, stream, ggml_scale(c, ggml_sigmoid(c, inj), 2.0f), nullptr);
        ggml_tensor * x = mix(stream, &inj);

        // build_moe_ffn
        ggml_tensor * logits = ggml_mul_mat(c, W(GGML_TYPE_F32, E, d.n_expert), x);
        logits = ggml_add(c, ggml_scale(c, logits, 1e-3f), ggml_view_2d(c, bias, d.n_expert, nt, bias->nb[1], l*bias->nb[2]));
        ggml_tensor * probs    = ggml_soft_max(c, logits);
        ggml_tensor * selected = ggml_argsort_top_k(c, probs, d.n_used);
        ggml_tensor * weights  = ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, d.n_expert, nt), selected);
        weights = ggml_reshape_2d(c, weights, d.n_used, nt);
        weights = ggml_div(c, weights, ggml_clamp(c, ggml_sum_rows(c, weights), 6.103515625e-5f, INFINITY));
        weights = ggml_reshape_3d(c, weights, 1, d.n_used, nt);
        ggml_build_forward_expand(g, weights);
        ggml_build_forward_expand(g, x);

        ggml_tensor * slots_hit = selected, * slots_miss = nullptr;
        if (cache) {
            // llama_moe_cache::build_lookup
            const auto build_assign = [&](ggml_tensor * ids) {
                ggml_tensor * args[] = { ids, map, lru_last, crf, last_use, clock, decay };
                ggml_tensor * r = ggml_custom_4d(c, GGML_TYPE_I32, n_ids, 4, 1, 1, args, 7, nullptr, 1, const_cast<char *>("ggml_internal_cache_assign"));
                r->op_params[GGML_INTERNAL_OP_PARAMS + 0] = l;
                r->op_params[GGML_INTERNAL_OP_PARAMS + 1] = slots;
                r->op_params[GGML_INTERNAL_OP_PARAMS + 2] = n_class;
                return r;
            };
            ggml_tensor * assign = nullptr;
            if (!ggml_is_contiguous(selected)) {
                if (ids_in_place) {
                    assign = build_assign(selected);
                    assign = ggml_backend_supports_op(gpu, assign) ? assign : nullptr;
                }
                if (assign == nullptr) {
                    assign = build_assign(ggml_cont(c, selected));
                }
            } else {
                assign = build_assign(selected);
            }
            ggml_tensor * filled = assign;
            for (int b : { 1, 0, 2 }) {
                filled = ggml_custom_inplace(c, filled, &bank[b], 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
                const int64_t addr = (int64_t) (intptr_t) host.w[b];
                memcpy(&filled->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
                filled->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2;
            }
            ggml_build_forward_expand(g, filled);
            ggml_tensor * args[] = { assign, crf, last_use, clock, decay };
            lru_last = ggml_custom_inplace(c, lru_last, args, 5, nullptr, 1, const_cast<char *>("ggml_internal_cache_book"));
            lru_last->op_params[GGML_INTERNAL_OP_PARAMS + 0] = l;
            lru_last->op_params[GGML_INTERNAL_OP_PARAMS + 1] = slots;
            lru_last->op_params[GGML_INTERNAL_OP_PARAMS + 2] = n_class;
            ggml_build_forward_expand(g, lru_last);
            if (!ggml_backend_supports_op(gpu, assign) || !ggml_backend_supports_op(gpu, filled) || !ggml_backend_supports_op(gpu, lru_last)) {
                printf("the device has no lookup within the graph\n");
                ggml_free(c);
                ggml_free(cw);
                return res;
            }
            slots_hit  = ggml_view_2d(c, assign, d.n_used, nt, d.n_used*sizeof(int32_t), 2*assign->nb[1]);
            slots_miss = ggml_view_2d(c, filled, d.n_used, nt, d.n_used*sizeof(int32_t), 3*filled->nb[1]);
        }
        ggml_tensor * x3 = ggml_reshape_3d(c, x, E, 1, nt);
        const auto experts_of = [&](ggml_tensor * ids) {
            ggml_tensor * up   = ggml_mul_mat_id(c, bank[1], x3, ids);
            ggml_tensor * gate = ggml_mul_mat_id(c, bank[0], x3, ids);
            return ggml_mul_mat_id(c, bank[2], ggml_swiglu_split(c, gate, up), ids);
        };
        ggml_tensor * experts = experts_of(slots_hit);
        if (slots_miss != nullptr) {
            ggml_build_forward_expand(g, experts);
            experts = ggml_add(c, experts, experts_of(slots_miss));
        }
        experts = ggml_mul(c, experts, weights);
        ggml_build_forward_expand(g, experts);
        std::vector<ggml_tensor *> views;
        for (int e = 0; e < d.n_used; ++e) {
            views.push_back(ggml_view_2d(c, experts, E, nt, experts->nb[2], e*experts->nb[1]));
            ggml_build_forward_expand(g, views.back());
        }
        ggml_tensor * out = views[0];
        for (int e = 1; e < d.n_used; ++e) {
            out = ggml_add(c, out, views[e]);
            ggml_build_forward_expand(g, out);
        }
        ggml_tensor * sh_up   = ggml_mul_mat(c, W(GGML_TYPE_Q8_0, E, d.ff_sh), x);
        ggml_tensor * sh_gate = ggml_mul_mat(c, W(GGML_TYPE_Q8_0, E, d.ff_sh), x);
        ggml_tensor * sh      = ggml_mul_mat(c, W(GGML_TYPE_Q8_0, d.ff_sh, E), ggml_swiglu_split(c, sh_gate, sh_up));
        ggml_tensor * sg      = ggml_sigmoid(c, ggml_mul_mat(c, W(GGML_TYPE_F32, E, 1), x));
        blk = ggml_add(c, out, ggml_mul(c, sh, sg));
        ggml_build_forward_expand(g, blk);
    }
    ggml_tensor * outs[2] = { ggml_scale(c, blk, 1.0f), ggml_scale(c, stream, 1.0f) };
    for (ggml_tensor * o : outs) {
        ggml_set_output(o);
        ggml_build_forward_expand(g, o);
    }

    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, gpu);
    if (bw == nullptr) {
        printf("no memory for the weights\n");
        return res;
    }
    ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (const auto & [t, key] : todo) {
        ggml_backend_tensor_set(t, pool[key].data(), 0, ggml_nbytes(t));
    }
    if (!cache) {
        for (int b = 0; b < 3; ++b) {
            ggml_backend_tensor_set(bank[b], host.w[b], 0, ggml_nbytes(bank[b]));
        }
    } else {
        // an empty cache: every slot is in the list of class 0
        std::vector<int32_t> m((size_t) d.n_expert*L, -1), r((size_t) ggml_nelements(lru), 0);
        std::vector<int64_t> lu((size_t) d.n_expert*L, -1), ck((size_t) L + 2, 0);
        std::vector<float>   cr((size_t) d.n_expert*L, 0.0f), de((size_t) n_decay + n_class);
        for (int s = 0; s < slots; ++s) {
            r[s]           = -1;
            r[slots + s]   = s - 1;
            r[2*slots + s] = s + 1 < slots ? s + 1 : -1;
        }
        for (int k = 0; k < n_class; ++k) {
            r[4*slots + k]           = k == 0 ? 0 : -1;
            r[4*slots + n_class + k] = k == 0 ? slots - 1 : -1;
            de[n_decay + k]          = k == 0 ? 0.0f : std::ldexp(1.0f, k);
        }
        for (int k = 0; k < n_decay; ++k) {
            de[k] = std::exp2(-k/16.0f);
        }
        ggml_backend_tensor_set(map,      m.data(),  0, ggml_nbytes(map));
        ggml_backend_tensor_set(lru,      r.data(),  0, ggml_nbytes(lru));
        ggml_backend_tensor_set(crf,      cr.data(), 0, ggml_nbytes(crf));
        ggml_backend_tensor_set(last_use, lu.data(), 0, ggml_nbytes(last_use));
        ggml_backend_tensor_set(clock,    ck.data(), 0, ggml_nbytes(clock));
        ggml_backend_tensor_set(decay,    de.data(), 0, ggml_nbytes(decay));
    }
    ggml_backend_t       bes[2] = { gpu, cpu };
    ggml_backend_sched_t sched  = ggml_backend_sched_new(bes, nullptr, 2, 16384, false, false);
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(g, i), gpu);
    }
    if (!ggml_backend_sched_alloc_graph(sched, g)) {
        printf("no memory for the graph\n");
        return res;
    }

    // the experts of each layer and token: a fixed set, of which a step replaces one in p.miss of the layers by one that was not used for long.
    // poison: the first of those experts has another weight in the host memory from step warm + 1 on
    const int n_stable = d.n_expert/4;
    std::vector<int> fresh(L, 0);
    std::vector<float> b((size_t) d.n_expert*nt*L);
    std::vector<double> times;
    uint8_t * hurt = nullptr;
    float  acc    = 0.0f;
    int    where  = 0;
    for (int s = 0; s < p.warm + p.steps; ++s) {
        std::fill(b.begin(), b.end(), 0.0f);
        std::set<int> swap;
        for (acc += p.miss*L; acc >= 1.0f; acc -= 1.0f) {
            swap.insert(where++ % L);
        }
        if (poison && s == p.warm + 1 && !swap.empty()) {
            const int l = *swap.begin();
            const int e = n_stable + fresh[l] % (d.n_expert - n_stable);
            hurt = host.w[2] + (size_t) e*expert_bytes(d, 2) + expert_bytes(d, 2)/2; // a scale or weight in the middle of its down matrix
            for (int k = 0; k < 64; ++k) {
                hurt[k] ^= 0x11;
            }
        }
        for (int l = 0; l < L; ++l) {
            for (int t = 0; t < nt; ++t) {
                std::vector<int> es;
                for (int k = 0; k < d.n_used; ++k) { // tokens share about a third of their experts
                    int e = (l*5 + (k % 3 == 0 ? k : k + t*d.n_used)*3) % n_stable;
                    while (std::find(es.begin(), es.end(), e) != es.end()) {
                        e = (e + 1) % n_stable;
                    }
                    es.push_back(e);
                }
                if (swap.count(l) != 0 && t == s % nt) {
                    es[s % d.n_used] = n_stable + fresh[l]++ % (d.n_expert - n_stable);
                }
                for (int k = 0; k < d.n_used; ++k) {
                    b[((size_t) l*nt + t)*d.n_expert + es[k]] = 12.0f + 0.25f*k;
                }
            }
        }
        ggml_backend_tensor_set(bias, b.data(), 0, ggml_nbytes(bias));
        ggml_backend_sched_synchronize(sched);
        const auto t0 = std::chrono::steady_clock::now();
        if (ggml_backend_sched_graph_compute_async(sched, g) != GGML_STATUS_SUCCESS) {
            printf("compute failed\n");
            return res;
        }
        ggml_backend_sched_synchronize(sched);
        if (s >= p.warm) {
            times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        uint64_t h = 1469598103934665603ull;
        for (ggml_tensor * o : outs) {
            std::vector<uint32_t> v((size_t) ggml_nelements(o));
            ggml_backend_tensor_get(o, v.data(), 0, ggml_nbytes(o));
            for (uint32_t u : v) {
                h = (h ^ u)*1099511628211ull;
                res.finite &= (u & 0x7f800000u) != 0x7f800000u;
            }
        }
        res.hash.push_back(h);
    }
    if (cache) {
        std::vector<int64_t> ck((size_t) L + 2);
        ggml_backend_tensor_get(clock, ck.data(), 0, ggml_nbytes(clock));
        res.n_copied = (int) ck[L + 1];
    }
    if (hurt != nullptr) {
        for (int k = 0; k < 64; ++k) {
            hurt[k] ^= 0x11;
        }
    }
    std::sort(times.begin(), times.end());
    res.med = times[times.size()/2];
    res.min = times[0];
    res.ok  = true;
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(bw);
    ggml_free(c);
    ggml_free(cw);
    return res;
}

int main(int argc, char ** argv) {
    params p;
    std::string lib;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if      (a == "--lib")    { lib = v; }
        else if (a == "--layers") { p.layers = atoi(v.c_str()); }
        else if (a == "--tokens") { p.tokens = v; }
        else if (a == "--steps")  { p.steps = atoi(v.c_str()); }
        else if (a == "--warm")   { p.warm = atoi(v.c_str()); }
        else if (a == "--miss")   { p.miss = (float) atof(v.c_str()); }
        else if (a == "--slots")  { p.slots = atoi(v.c_str()); }
        else if (a == "--small")  { p.small = atoi(v.c_str()) != 0; }
        else if (a == "--mode")   { p.mode = v; }
        else {
            printf("unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (lib.empty()) {
        ggml_backend_load_all();
    } else {
        ggml_backend_load_all_from_path(lib.c_str());
    }
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (gpu == nullptr || cpu == nullptr) {
        printf("no GPU, nothing to test\n");
        return p.mode == "check" ? 0 : 1;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(gpu);
    printf("device %s\n", ggml_backend_dev_description(dev));

    const dims d = p.small ? dims{ 1024, 256, 256, 256, 64 } : dims{ 2048, 256, 512, 512, 256 };
    size_t size = 0;
    for (int b = 0; b < 3; ++b) {
        size += expert_bytes(d, b)*d.n_expert + 256;
    }
    host_experts host;
    ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
    host.buf = buft != nullptr ? ggml_backend_buft_alloc_buffer(buft, size) : nullptr;
    if (host.buf == nullptr) {
        host.vec.resize(size);
    }
    uint8_t * at = host.buf != nullptr ? (uint8_t *) ggml_backend_buffer_get_base(host.buf) : host.vec.data();
    rng.seed(11);
    for (int b = 0; b < 3; ++b) {
        at = (uint8_t *) (((uintptr_t) at + 127)/128*128);
        host.w[b] = at;
        fill_experts(at, EXPERT_TYPE[b], b < 2 ? d.embd : d.ff, b < 2 ? d.ff : d.embd, d.n_expert);
        at += expert_bytes(d, b)*d.n_expert;
    }

    int bad = 0;
    for (size_t pos = 0; pos < p.tokens.size(); ) {
        const size_t end = std::min(p.tokens.find(',', pos), p.tokens.size());
        const int    nt  = atoi(p.tokens.substr(pos, end - pos).c_str());
        pos = end + 1;
        const auto show = [&](const char * name, const result & r) {
            uint64_t h = 1469598103934665603ull;
            for (uint64_t v : r.hash) {
                h = (h ^ v)*1099511628211ull;
            }
            printf("BLOCK %-6s nt=%d layers=%d miss=%.2f  med %9.1f us  min %9.1f us  copied %d  hash %016llx%s\n", name, nt, p.layers, p.miss, r.med, r.min, r.n_copied,
                (unsigned long long) h, r.ok && r.finite ? "" : "  BAD");
            fflush(stdout);
        };
        if (p.mode != "check") {
            const result r = run(gpu, cpu, p, d, host, nt, p.mode != "ref", p.mode == "poison");
            show(p.mode.c_str(), r);
            bad += !r.ok || !r.finite;
            continue;
        }
        const result a = run(gpu, cpu, p, d, host, nt, false, false);
        const result b = run(gpu, cpu, p, d, host, nt, true, false);
        if (a.ok && !b.ok) {
            printf("%d tokens: not supported\n", nt);
            continue;
        }
        const result n = run(gpu, cpu, p, d, host, nt, true, true);
        const bool equal  = a.ok && a.finite && a.hash == b.hash;
        const bool caught = n.ok && n.hash != a.hash;
        show("ref", a);
        show("cache", b);
        printf("%d tokens: with the cache %s, changed expert %s: %s\n", nt, equal ? "equal bits" : "OTHER BITS", caught ? "found" : "NOT FOUND", equal && caught && b.n_copied > 0 ? "OK" : "FAIL");
        bad += !(equal && caught && b.n_copied > 0);
    }
    printf("%s\n", bad ? "FAIL" : "OK");
    if (host.buf != nullptr) {
        ggml_backend_buffer_free(host.buf);
    }
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return bad ? 1 : 0;
}
