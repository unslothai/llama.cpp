// SPDX-License-Identifier: AGPL-3.0-only
// LLAMA_KV_RESIDENT_DSA (resident KV window of the NemoChonk DSA layers), CPU only:
//   1. the switch is off unless it is exactly "1", and the gather is chosen only when it reads fewer rows than the cache holds
//   2. attention over the gathered rows (the ascending union of the picks of all queries, -1 padding, mask columns taken along)
//      equals attention over the whole cache under the top-k mask, for 1 to 8 queries with overlapping and disjoint picks
//   3. a list limited to the picks of one query drops cells of the other queries and must not pass check 2
#include "llama-kv-resident-dsa.h"

#include "ggml.h"
#include "ggml-cpu.h"

#undef NDEBUG
#include <cassert>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

static constexpr int D = 32, N_HEAD = 4, N_KV = 1024, N_TOP = 64;

static std::vector<float> attention(const std::vector<float> & q, const std::vector<float> & k, const std::vector<float> & v,
        const std::vector<float> & mask, int n_q, int n_kv) {
    ggml_init_params ip = { 64u*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, n_q, N_HEAD, 1);
    ggml_tensor * tk = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, n_kv, 1, 1);
    ggml_tensor * tv = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, n_kv, 1, 1);
    ggml_tensor * tm = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_q, 1, 1);
    std::copy(q.begin(), q.end(), (float *) tq->data);
    ggml_fp32_to_fp16_row(k.data(), (ggml_fp16_t *) tk->data, k.size());
    ggml_fp32_to_fp16_row(v.data(), (ggml_fp16_t *) tv->data, v.size());
    ggml_fp32_to_fp16_row(mask.data(), (ggml_fp16_t *) tm->data, mask.size());
    ggml_tensor * out = ggml_flash_attn_ext(ctx, tq, tk, tv, tm, 1.0f/std::sqrt(float(D)), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    assert(ggml_graph_compute_with_ctx(ctx, gf, 2) == GGML_STATUS_SUCCESS);
    std::vector<float> res((float *) out->data, (float *) out->data + ggml_nelements(out));
    ggml_free(ctx);
    return res;
}

static double max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    assert(a.size() == b.size());
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        assert(std::isfinite(a[i]) && std::isfinite(b[i]));
        d = std::max(d, (double) std::fabs(a[i] - b[i]));
    }
    return d;
}

int main() {
    assert(!llama_kv_resident_dsa_parse(nullptr) && !llama_kv_resident_dsa_parse("") && !llama_kv_resident_dsa_parse("0"));
    assert(!llama_kv_resident_dsa_parse("10") && llama_kv_resident_dsa_parse("1"));

    assert(llama_kv_resident_dsa_n_kv_max(2048, 1, 65536) == 2048);
    assert(llama_kv_resident_dsa_n_kv_max(2048, 3, 6400) == 2048);
    assert(llama_kv_resident_dsa_n_kv_max(2048, 3, 6144) == 0);     // the union could be the whole cache
    assert(llama_kv_resident_dsa_n_kv_max(2048, 9, 236288) == 0);   // prompt ubatches stay dense at any length
    assert(llama_kv_resident_dsa_n_kv_max(2048, 1536, 236288) == 0);
    assert(llama_kv_resident_dsa_n_kv_max(0, 1, 65536) == 0);

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto fill = [&](size_t n) { std::vector<float> x(n); for (float & f : x) { f = nd(rng); } return x; };
    const auto k = fill(size_t(D)*N_KV), v = fill(size_t(D)*N_KV);

    for (const bool overlap : { true, false }) {
        for (int n_q = 1; n_q <= 8; ++n_q) {
            const auto q = fill(size_t(D)*n_q*N_HEAD);
            std::vector<float> mask(size_t(N_KV)*n_q, -INFINITY);
            std::set<int> all, first;
            for (int iq = 0; iq < n_q; ++iq) {
                for (int i = 0; i < N_TOP; ++i) {
                    const int c = overlap ? int(rng() % N_KV) : (i*n_q + iq)*2 % N_KV;
                    mask[size_t(iq)*N_KV + c] = 0.0f;
                    all.insert(c);
                    if (iq == 0) {
                        first.insert(c);
                    }
                }
            }
            const auto gathered = [&](const std::set<int> & cells) {
                const int n = N_TOP*n_q;
                std::vector<int> rows(cells.begin(), cells.end());   // ascending
                assert((int) rows.size() <= n);
                rows.resize(n, -1);
                std::vector<float> gk(size_t(D)*n), gv(size_t(D)*n), gm(size_t(n)*n_q);
                for (int i = 0; i < n; ++i) {
                    const int c = std::max(rows[i], 0);
                    std::copy_n(&k[size_t(c)*D], D, &gk[size_t(i)*D]);
                    std::copy_n(&v[size_t(c)*D], D, &gv[size_t(i)*D]);
                    for (int iq = 0; iq < n_q; ++iq) {
                        gm[size_t(iq)*n + i] = rows[i] < 0 ? -INFINITY : mask[size_t(iq)*N_KV + rows[i]];
                    }
                }
                return attention(q, gk, gv, gm, n_q, n);
            };
            const auto ref = attention(q, k, v, mask, n_q, N_KV);
            const double d = max_diff(ref, gathered(all));
            printf("%s picks, %d queries: max diff %g\n", overlap ? "random  " : "disjoint", n_q, d);
            assert(d < 1e-5);
            if (n_q > 1) {
                assert(max_diff(ref, gathered(first)) > 1e-2);
            }
        }
    }
    printf("OK\n");
    return 0;
}
