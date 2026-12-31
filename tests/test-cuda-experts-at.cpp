// SPDX-License-Identifier: AGPL-3.0-only
// "ggml_backend_experts_at" of the CUDA backend: expert products that read each expert at a place in units of its size from a common base must
// give the bits of the same products with the experts in one tensor. The experts lie as LLAMA_MOE_EXPERTS_AT puts them: most in the slots of a
// cache, the others in the tensor of the products from its first byte that is a whole number of experts away from the slots, the last expert at
// another place. Two products with one expert tensor, as in a group of two ubatches, and one. The plain graph runs three times before, so that a
// captured CUDA graph would be replayed. Two controls must change the bits: two places swapped, and other bytes in the slots.
// The same with the slots in a lendable buffer (LLAMA_KV_LEND), which must lie close enough to the other one.
// Needs a CUDA device, else the test does nothing.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

typedef ggml_backend_buffer_t (*lend_alloc_t)(ggml_backend_buffer_type_t buft, size_t size, size_t chunk);
typedef bool (*experts_at_t)(ggml_backend_t backend, const ggml_cgraph * graph, const ggml_tensor * w, const void * base, const int32_t * place);

struct tcase {
    ggml_type type;
    int64_t   n_in;
    int64_t   n_out;
    int       n_expert;
    int       n_tokens;
    bool      down; // src1 has one row per routed expert, else one per token
    int       n_products;
};

static constexpr int N_USED = 8;

static bool run_case(ggml_backend_t backend, experts_at_t experts_at, const tcase & c, std::mt19937 & rng, lend_alloc_t lend = nullptr) {
    const int n_slots = c.n_expert; // three of four are in the cache, the other slots hold other experts
    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx_w(ggml_init(ip)), ctx(ggml_init(ip));
    ggml_tensor * bank = ggml_new_tensor_3d(ctx_w.get(), c.type, c.n_in, c.n_out, n_slots + 1);
    ggml_backend_buffer_ptr buf_w;
    if (lend == nullptr) {
        buf_w.reset(ggml_backend_alloc_ctx_tensors(ctx_w.get(), backend));
    } else {
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
        buf_w.reset(lend(buft, ggml_backend_buft_get_alloc_size(buft, bank), 0));
        if (buf_w && ggml_backend_tensor_alloc(buf_w.get(), bank, ggml_backend_buffer_get_base(buf_w.get())) != GGML_STATUS_SUCCESS) {
            return false;
        }
    }

    ggml_tensor * pad  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 128*(1 + rng() % 200));
    ggml_tensor * copy = ggml_new_tensor_3d(ctx.get(), c.type, c.n_in, c.n_out, c.n_expert);
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    std::vector<ggml_tensor *> xs, idss, outs;
    for (int p = 0; p < c.n_products; ++p) {
        xs.push_back(ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, c.n_in, c.down ? N_USED : 1, c.n_tokens));
        idss.push_back(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, N_USED, c.n_tokens));
        outs.push_back(ggml_mul_mat_id(ctx.get(), copy, xs[p], idss[p]));
        ggml_build_forward_expand(gf, outs[p]);
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf_w || !buf || !ggml_backend_supports_op(backend, outs[0])) {
        fprintf(stderr, "cannot allocate or run the case\n");
        return false;
    }
    GGML_UNUSED(pad);

    const size_t es = copy->nb[2];
    static std::vector<uint8_t> weights; // n_expert + 1 experts
    static tcase last = {};
    if (weights.empty() || last.type != c.type || last.n_in != c.n_in || last.n_out != c.n_out || last.n_expert != c.n_expert) {
        // quantizing takes long for some types: every expert is made of 64 different rows in another order
        const int64_t n_rows = 64;
        const size_t rs = ggml_row_size(c.type, c.n_in);
        std::normal_distribution<float> dist(0.0f, 0.05f);
        std::vector<float> f(n_rows*c.n_in), imatrix(c.n_in, 1.0f);
        for (float & v : f) {
            v = dist(rng);
        }
        std::vector<uint8_t> q(n_rows*rs);
        ggml_quantize_chunk(c.type, f.data(), q.data(), 0, n_rows, c.n_in, imatrix.data());
        weights.resize((c.n_expert + 1)*es);
        for (size_t r = 0; r < weights.size()/rs; ++r) {
            memcpy(weights.data() + r*rs, q.data() + (rng() % n_rows)*rs, rs);
        }
        last = c;
    }

    for (int p = 0; p < c.n_products; ++p) {
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> xd(ggml_nelements(xs[p]));
        for (float & v : xd) {
            v = dist(rng);
        }
        ggml_backend_tensor_set(xs[p], xd.data(), 0, ggml_nbytes(xs[p]));
        // expert 3 has no tokens
        std::vector<int32_t> id(ggml_nelements(idss[p]));
        for (int t = 0; t < c.n_tokens; ++t) {
            for (int k = 0; k < N_USED; ++k) {
                const int32_t e = (int32_t) (k*(c.n_expert/N_USED) + rng() % (c.n_expert/N_USED));
                id[t*N_USED + k] = e == 3 ? c.n_expert - 1 : e;
            }
        }
        ggml_backend_tensor_set(idss[p], id.data(), 0, ggml_nbytes(idss[p]));
    }

    auto compute = [&](std::vector<float> & res) {
        res.clear();
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
        for (ggml_tensor * out : outs) {
            const size_t n = res.size();
            res.resize(n + ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data() + n, 0, ggml_nbytes(out));
        }
        return true;
    };

    std::vector<float> ref;
    ggml_backend_tensor_set(copy, weights.data(), 0, c.n_expert*es);
    for (int i = 0; i < 3; ++i) {
        std::vector<float> res;
        if (!compute(res) || (i > 0 && memcmp(res.data(), ref.data(), ref.size()*sizeof(float)) != 0)) {
            fprintf(stderr, "the plain product does not repeat\n");
            return false;
        }
        ref = res;
    }
    if (!std::all_of(ref.begin(), ref.end(), [](float v) { return v > -1e30f && v < 1e30f; })) {
        fprintf(stderr, "the reference is not finite\n");
        return false;
    }

    const std::vector<uint8_t> junk(ggml_nbytes(copy), 0xff);
    const uintptr_t a_bank = (uintptr_t) bank->data, a_copy = (uintptr_t) copy->data;
    const size_t    shift  = (a_bank % es + es - a_copy % es) % es;
    const int       n_place = (int) ((ggml_nbytes(copy) - shift)/es);
    const uintptr_t base   = std::min(a_bank, a_copy + shift);
    const int32_t   p_bank = (int32_t) ((a_bank - base)/es), p_copy = (int32_t) ((a_copy + shift - base)/es);
    if ((std::max((a_bank - base)/es + n_slots, (a_copy + shift - base)/es + n_place) + 1)*(es/ggml_type_size(c.type)) > INT32_MAX) {
        printf("  FAIL %-8s: the slots at %p and the tensor at %p are too far apart\n", ggml_type_name(c.type), bank->data, copy->data);
        return false;
    }

    bool ok = true;
    enum { RUN_PLACES, RUN_AGAIN, RUN_SWAPPED, RUN_SLOTS, RUN_PLAIN, RUN_COUNT };
    for (int mode = 0; mode < RUN_COUNT; ++mode) {
        std::vector<float> res;
        if (mode == RUN_PLAIN) {
            ggml_backend_tensor_set(copy, weights.data(), 0, c.n_expert*es);
        } else {
            if (!experts_at(backend, gf, copy, nullptr, nullptr)) {
                printf("  %-8s in %lld out %lld tokens %d: refused\n", ggml_type_name(c.type), (long long) c.n_in, (long long) c.n_out, c.n_tokens);
                return false;
            }
            ggml_backend_tensor_set(copy, junk.data(), 0, junk.size());
            for (int s = 0; s <= n_slots; ++s) {
                ggml_backend_tensor_set(bank, weights.data() + c.n_expert*es, s*es, es);
            }
            std::vector<int32_t> slot(n_slots), place(c.n_expert);
            for (int s = 0; s < n_slots; ++s) {
                slot[s] = s;
            }
            std::shuffle(slot.begin(), slot.end(), rng);
            for (int e = 0; e < c.n_expert; ++e) {
                if (e % 4 != 0 && e != c.n_expert - 1) {
                    ggml_backend_tensor_set(bank, weights.data() + e*es, slot[e]*es, es);
                    place[e] = p_bank + slot[e];
                } else {
                    const int p = e < n_place && e != c.n_expert - 1 ? e : 1; // place 1 is free: expert 1 is in the cache
                    ggml_backend_tensor_set(copy, weights.data() + e*es, shift + p*es, es);
                    place[e] = p_copy + p;
                }
            }
            place[3] = p_copy;
            if (mode == RUN_SWAPPED) {
                std::swap(place[4], place[5]);
            }
            if (!experts_at(backend, gf, copy, (const void *) base, place.data())) {
                return false;
            }
            if (mode == RUN_SLOTS) {
                for (int s = 0; s < n_slots; ++s) {
                    ggml_backend_tensor_set(bank, weights.data() + c.n_expert*es, s*es, es);
                }
            }
        }
        const bool ran  = compute(res);
        const bool same = ran && res.size() == ref.size() && memcmp(res.data(), ref.data(), ref.size()*sizeof(float)) == 0;
        if (!ran || same == (mode == RUN_SWAPPED || mode == RUN_SLOTS)) {
            const char * names[] = { "places", "other places", "control: two places swapped", "control: other bytes in the slots", "plain again" };
            printf("  FAIL %-8s in %lld out %lld experts %d tokens %d products %d: %s: %s bits\n", ggml_type_name(c.type), (long long) c.n_in, (long long) c.n_out,
                c.n_expert, c.n_tokens, c.n_products, names[mode], same ? "same" : "other");
            ok = false;
        }
    }
    return ok;
}

int main() {
    // read when the first lendable buffer is made
#ifdef _WIN32
    _putenv_s("LLAMA_MOE_EXPERTS_AT", "1");
#else
    setenv("LLAMA_MOE_EXPERTS_AT", "1", 1);
#endif
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && dev == nullptr; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(d)), "CUDA") == 0) {
            dev = d;
        }
    }
    if (dev == nullptr) {
        printf("no CUDA device: nothing tested\n");
        return 0;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    const auto experts_at = (experts_at_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_experts_at");
    if (experts_at == nullptr) {
        printf("FAIL: the CUDA backend has no ggml_backend_experts_at\n");
        return 1;
    }

    // the shapes of Qwen4 (gate / up and down) with tiles of 32 to 64 columns and more, 256 smaller experts, and a row count that takes the fallback of MMQ
    std::vector<tcase> cases;
    for (ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS, GGML_TYPE_Q3_K, GGML_TYPE_Q2_K, GGML_TYPE_IQ3_XXS,
                            GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL }) {
        for (int n_tokens : { 64, 160, 1024 }) {
            cases.push_back({ type, 2048, 512, 32, n_tokens, false, 2 });
            cases.push_back({ type, 512, 2048, 32, n_tokens, true,  1 });
        }
        cases.push_back({ type, 512, 128, 256, 2048, false, 2 });
        cases.push_back({ type, 1024, 200, 64, 300, true, 2 });
    }
    std::mt19937 rng(740);
    size_t n_ok = 0;
    const int64_t t0 = ggml_time_ms();
    for (const tcase & c : cases) {
        n_ok += run_case(backend.get(), experts_at, c, rng);
    }
    size_t n_cases = cases.size();
    const auto lend = (lend_alloc_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_lendable_buffer_alloc");
    ggml_backend_buffer_ptr probe(lend != nullptr ? lend(ggml_backend_get_default_buffer_type(backend.get()), 1 << 20, 0) : nullptr);
    if (probe) {
        for (ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0 }) {
            n_ok += run_case(backend.get(), experts_at, { type, 2048, 512, 32, 1024, false, 2 }, rng, lend);
            n_ok += run_case(backend.get(), experts_at, { type, 512, 2048, 32, 1024, true,  1 }, rng, lend);
            n_cases += 2;
        }
    } else {
        printf("no lendable buffers on this device: not tested\n");
    }
    printf("%.1f s\n", (ggml_time_ms() - t0)/1000.0);

    // what must be refused: NVFP4 (its kernel takes the scale by the expert) and rows that are no multiple of 512 (read past their end)
    size_t n_refused = 0;
    for (const tcase & c : { tcase{ GGML_TYPE_NVFP4, 2048, 512, 32, 160, false, 1 }, tcase{ GGML_TYPE_Q4_K, 2304, 512, 32, 160, false, 1 } }) {
        ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(ip));
        ggml_tensor * copy  = ggml_new_tensor_3d(ctx.get(), c.type, c.n_in, c.n_out, c.n_expert);
        ggml_tensor * x     = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, c.n_in, 1, c.n_tokens);
        ggml_tensor * ids   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, N_USED, c.n_tokens);
        ggml_tensor * scale = ggml_needs_scale(c.type) ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, c.n_expert) : nullptr;
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, ggml_mul_mat_id_ext(ctx.get(), copy, x, ids, scale, nullptr));
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
        n_refused += buf && !experts_at(backend.get(), gf, copy, nullptr, nullptr);
    }
    printf("%zu of %zu cases passed, %zu of 2 refused\n", n_ok, n_cases, n_refused);
    return n_ok == n_cases && n_refused == 2 ? 0 : 1;
}
