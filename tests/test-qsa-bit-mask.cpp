// SPDX-License-Identifier: AGPL-3.0-only
// The one-bit-per-cell selection mask (ggml_top_k_mask_bits) against the fp16 mask (ggml_top_k_mask) in flash attention: same picks,
// same K/V. Where both run the same kernel (up to 8,192 cells without GGML_HIP_FA_256_GROUP=1) the outputs must be equal bit for bit, else
// each is compared with a sum in double precision and the bit mask may not be the less exact one. K/V once as [cells, heads] and once as the
// cache stores them, [heads, cells]. GGML_HIP_FA_256_Q8=1 in addition: Q8_0 K/V take the grouped kernel too. Metal: the same kernels in
// both, so every size must be equal. No ROCm or Metal device: skipped.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct tcase { int64_t dk, nh, nhkv, nq, nkv, kpool, ntop; ggml_type kt; bool cache; };

// flip: change one bit of the selection of the bit arm (the comparison must then fail)
static bool run(ggml_backend_t be, const tcase & c, bool flip, double & us_mask, double & us_bits, size_t & n_bad, double & e_mask, double & e_bits) {
    const int64_t n_pool = c.nkv/c.kpool;
    ggml_init_params ip = { 64*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.dk, c.nq, c.nh, 1);
    ggml_tensor * ks     = c.cache ? ggml_new_tensor_4d(ctx, c.kt, c.dk, c.nhkv, c.nkv, 1) : ggml_new_tensor_4d(ctx, c.kt, c.dk, c.nkv, c.nhkv, 1);
    ggml_tensor * vs     = ggml_dup_tensor(ctx, ks);
    ggml_tensor * k      = c.cache ? ggml_permute(ctx, ks, 0, 2, 1, 3) : ks;
    ggml_tensor * v      = c.cache ? ggml_permute(ctx, vs, 0, 2, 1, 3) : vs;
    ggml_tensor * score  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_pool, c.nq);
    ggml_tensor * topk   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.ntop, c.nq);
    ggml_tensor * topk2  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.ntop, c.nq);
    ggml_tensor * blocks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.kpool, n_pool);
    ggml_tensor * extra  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.kpool - 1, c.nq);
    ggml_tensor * keep   = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, c.nkv);
    const float scale = 1.0f/sqrtf(float(c.dk));
    ggml_tensor * m0 = ggml_top_k_mask(ctx, keep, topk, score, blocks, extra);
    ggml_tensor * m1 = ggml_top_k_mask_bits(ctx, c.nkv, topk2, score, blocks, extra);
    ggml_tensor * a0 = ggml_flash_attn_ext(ctx, q, k, v, m0, scale, 0.0f, 0.0f);
    ggml_tensor * a1 = ggml_flash_attn_ext(ctx, q, k, v, m1, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_n_kv_max(a0, c.kpool*c.ntop + c.kpool - 1);
    ggml_flash_attn_ext_set_n_kv_max(a1, c.kpool*c.ntop + c.kpool - 1);
    ggml_prec_set_acc(a0, GGML_PREC_F32);
    ggml_prec_set_acc(a1, GGML_PREC_F32);
    bool ok = ggml_backend_supports_op(be, m1) && ggml_backend_supports_op(be, a1) && ggml_backend_supports_op(be, a0);
    if (!ok) {
        ggml_free(ctx);
        return false;
    }
    ggml_cgraph * g0 = ggml_new_graph(ctx);
    ggml_cgraph * g1 = ggml_new_graph(ctx);
    ggml_build_forward_expand(g0, a0);
    ggml_build_forward_expand(g1, a1);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    GGML_ASSERT(buf);

    std::mt19937 rng(uint32_t(c.nq*131 + c.nkv));
    std::normal_distribution<float> nd;
    std::vector<float> host[3];
    const auto fill = [&](ggml_tensor * t, float s, std::vector<float> & h) {
        std::vector<float> f(ggml_nelements(t));
        for (float & x : f) {
            x = s*nd(rng);
        }
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
        } else {
            std::vector<char> d(ggml_nbytes(t));
            ggml_quantize_chunk(t->type, f.data(), d.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
            ggml_backend_tensor_set(t, d.data(), 0, d.size());
            ggml_get_type_traits(t->type)->to_float(d.data(), f.data(), f.size());
        }
        h = std::move(f);
    };
    fill(q, 2.0f, host[0]); fill(ks, 1.0f, host[1]); fill(vs, 1.0f, host[2]);
    for (int a = 1; c.cache && a < 3; ++a) { // to [cells, heads], the order of the reference below
        std::vector<float> t(host[a].size());
        for (int64_t h = 0; h < c.nhkv; ++h) {
            for (int64_t i = 0; i < c.nkv; ++i) {
                std::copy_n(&host[a][(i*c.nhkv + h)*c.dk], c.dk, &t[(h*c.nkv + i)*c.dk]);
            }
        }
        host[a] = std::move(t);
    }
    std::vector<ggml_fp16_t> z(c.nkv, ggml_fp32_to_fp16(0.0f));
    ggml_backend_tensor_set(keep, z.data(), 0, ggml_nbytes(keep));
    std::vector<int32_t> bl(c.kpool*n_pool), tk(c.ntop*c.nq), ex((c.kpool - 1)*c.nq);
    std::vector<float>   sc(n_pool*c.nq);
    for (int64_t p = 0; p < n_pool; ++p) {
        for (int64_t i = 0; i < c.kpool; ++i) {
            bl[p*c.kpool + i] = p + 8 < n_pool ? int32_t(p*c.kpool + i) : int32_t(c.nkv); // the last pools are padding
        }
    }
    for (int64_t j = 0; j < c.nq; ++j) {
        const int64_t vis = std::max<int64_t>(1, n_pool*(c.nq/2 + j)/(2*c.nq)); // causal: later pools are invisible
        for (int64_t p = 0; p < n_pool; ++p) {
            sc[j*n_pool + p] = p < vis ? fabsf(nd(rng)) : -INFINITY;
        }
        // clustered picks, some of them invisible (dead)
        const int64_t base = rng() % vis;
        for (int64_t i = 0; i < c.ntop; ++i) {
            tk[j*c.ntop + i] = int32_t(i % 3 == 0 ? (base + i) % n_pool : rng() % n_pool);
        }
        for (int64_t i = 0; i < c.kpool - 1; ++i) {
            ex[j*(c.kpool - 1) + i] = i == 0 && j % 5 == 0 ? int32_t(c.nkv) : int32_t((vis*c.kpool + i) % c.nkv);
        }
    }
    ggml_backend_tensor_set(blocks, bl.data(), 0, ggml_nbytes(blocks));
    ggml_backend_tensor_set(topk,   tk.data(), 0, ggml_nbytes(topk));
    if (flip) {
        tk[(c.nq/2)*c.ntop] = (tk[(c.nq/2)*c.ntop] + 1) % 2;
    }
    ggml_backend_tensor_set(topk2,  tk.data(), 0, ggml_nbytes(topk2));
    ggml_backend_tensor_set(extra,  ex.data(), 0, ggml_nbytes(extra));
    ggml_backend_tensor_set(score,  sc.data(), 0, ggml_nbytes(score));

    std::vector<char> r0(ggml_nbytes(a0)), r1(ggml_nbytes(a1));
    const auto time = [&](ggml_cgraph * g) {
        ggml_backend_graph_compute(be, g);
        ggml_backend_synchronize(be);
        const int n = 8;
        const int64_t t = ggml_time_us();
        for (int i = 0; i < n; ++i) {
            ggml_backend_graph_compute(be, g);
        }
        ggml_backend_synchronize(be);
        return double(ggml_time_us() - t)/n;
    };
    us_mask = time(g0);
    ggml_backend_tensor_get(a0, r0.data(), 0, r0.size());
    us_bits = time(g1);
    ggml_backend_tensor_get(a1, r1.data(), 0, r1.size());
    n_bad = 0;
    for (size_t i = 0; i < r0.size()/4; ++i) {
        n_bad += memcmp(r0.data() + 4*i, r1.data() + 4*i, 4) != 0 || !std::isfinite(((const float *) r0.data())[i]);
    }
    // reference: up to 24 queries, 4 of the heads, in double
    e_mask = e_bits = 0;
    if (!flip) {
        double den = 0;
        std::vector<double> w(c.nkv), out(c.dk);
        std::vector<int32_t> cells;
        for (int64_t s = 0; s < 24; ++s) {
            const int64_t j = s*(c.nq - 1)/23;
            cells.clear();
            for (int64_t i = 0; i < c.ntop; ++i) {
                const int32_t p = tk[j*c.ntop + i];
                if (sc[j*n_pool + p] > -INFINITY) {
                    cells.insert(cells.end(), &bl[p*c.kpool], &bl[p*c.kpool] + c.kpool);
                }
            }
            cells.insert(cells.end(), &ex[j*(c.kpool - 1)], &ex[j*(c.kpool - 1)] + c.kpool - 1);
            std::sort(cells.begin(), cells.end());
            cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
            while (!cells.empty() && cells.back() >= c.nkv) {
                cells.pop_back();
            }
            for (int64_t h = 0; h < c.nh; h += std::max<int64_t>(1, c.nh/4)) {
                const int64_t hk = h/(c.nh/c.nhkv);
                double mx = -INFINITY, sum = 0;
                for (size_t i = 0; i < cells.size(); ++i) {
                    double d = 0;
                    for (int64_t e = 0; e < c.dk; ++e) {
                        d += (double) host[0][(h*c.nq + j)*c.dk + e]*host[1][(hk*c.nkv + cells[i])*c.dk + e];
                    }
                    w[i] = d*scale;
                    mx = std::max(mx, w[i]);
                }
                std::fill(out.begin(), out.end(), 0.0);
                for (size_t i = 0; i < cells.size(); ++i) {
                    const double p = exp(w[i] - mx);
                    sum += p;
                    for (int64_t e = 0; e < c.dk; ++e) {
                        out[e] += p*host[2][(hk*c.nkv + cells[i])*c.dk + e];
                    }
                }
                for (int64_t e = 0; e < c.dk; ++e) {
                    const double o = out[e]/sum;
                    const size_t at = (j*c.nh + h)*c.dk + e;
                    e_mask += pow(((const float *) r0.data())[at] - o, 2);
                    e_bits += pow(((const float *) r1.data())[at] - o, 2);
                    den += o*o;
                }
            }
        }
        e_mask = sqrt(e_mask/den);
        e_bits = sqrt(e_bits/den);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

int main() {
    ggml_backend_load_all();
    ggml_time_init();
    ggml_backend_t be = nullptr;
    bool metal = false;
    for (size_t i = 0; i < ggml_backend_dev_count() && !be; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        metal = strcmp(reg, "MTL") == 0;
        if (metal || strcmp(reg, "ROCm") == 0) {
            be = ggml_backend_dev_init(dev, nullptr);
        }
    }
    if (!be) {
        printf("no ROCm or Metal device, skipped\n");
        return 0;
    }
    const auto on = [](const char * name) { return getenv(name) && atoi(getenv(name)) != 0; };
    const bool group = on("GGML_HIP_FA_256_GROUP"), group_q8 = group && on("GGML_HIP_FA_256_Q8");
    int n = 0, bad = 0, skipped = 0;
    for (int form = 0; form < 4; ++form) {
        const ggml_type kt = form & 1 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        const bool cache = form >= 2;
        for (int64_t nkv : { 1024, 8192, 32768, 131072 }) {
            for (int64_t nq : { 32, 77, 512, 1024, 2048 }) {
                const tcase c = { 256, 16, 2, nq, nkv, 4, std::min<int64_t>(512, nkv/4), kt, cache };
                double a, b, ea, eb;
                size_t nb;
                if (!run(be, c, false, a, b, nb, ea, eb)) {
                    printf("SKIP %s%s nkv %6d nq %4d\n", ggml_type_name(kt), cache ? " cache" : "", (int) nkv, (int) nq);
                    ++skipped;
                    continue;
                }
                ++n;
                const bool same = metal || (nkv <= 8192 && !(kt == GGML_TYPE_F16 ? group : group_q8));
                const bool fail = same ? nb != 0 : !(eb <= 1.5*ea || eb <= 1e-3);
                bad += fail;
                printf("%s %s%s nkv %6d nq %4d  different values %zu%s  rms error mask %.4f%% bits %.4f%%  mask %.0f us  bits %.0f us\n", fail ? "FAIL" : "OK  ",
                    ggml_type_name(kt), cache ? " cache" : "", (int) nkv, (int) nq, nb, same ? " (0 required)" : "", 100*ea, 100*eb, a, b);
            }
        }
    }
    double a, b, ea, eb;
    size_t nb = 0;
    const tcase c = { 256, 16, 2, 512, 8192, 4, 512, GGML_TYPE_F16, false };
    const bool ran = run(be, c, true, a, b, nb, ea, eb);
    printf("control (one pick changed): %s, %zu different values\n", !ran ? "skipped" : nb ? "found" : "NOT FOUND", nb);
    ggml_backend_free(be);
    printf("%d compared, %d failed, %d skipped\n", n, bad, skipped);
    return bad || (ran && !nb) ? 1 : 0;
}
