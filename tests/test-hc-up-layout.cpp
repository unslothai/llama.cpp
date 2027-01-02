// Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not change the license.
// SPDX-License-Identifier: AGPL-3.0-only
// The gate projection of a hyper-connection read (MUL_MAT + RESHAPE + DSV4_HC_PRE, activations in F16) must give the same bits wherever the
// result lies in memory: behind its inputs, over the activations, or over the streams.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static const int64_t N_LO = 256, N_EMBD = 2048, HC = 4;

struct data {
    std::vector<uint8_t> w;
    std::vector<float>   z, x;
};

// place: 0 apart, 1 over the activations, 2 over the streams
static bool run(ggml_backend_t be, const ggml_type type, const int64_t nt, const data & d, const int place, std::vector<float> & out) {
    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w    = ggml_new_tensor_2d(ctx, type, N_LO, HC*N_EMBD);
    ggml_tensor * z    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_LO, nt);
    ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_EMBD, HC, nt);
    ggml_tensor * gate = ggml_mul_mat(ctx, w, z);
    ggml_prec_set_src(gate, GGML_PREC_F16, 1);
    ggml_tensor * g3   = ggml_reshape_3d(ctx, gate, N_EMBD, HC, nt);
    ggml_tensor * res  = ggml_dsv4_hc_pre_gated(ctx, x, g3, 0.25f);

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(be);
    const size_t al = ggml_backend_buft_get_alignment(buft);
    const auto   sz = [&](const ggml_tensor * t) { return GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), al); };
    // room for the result behind every input: it is larger than the activations
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, sz(w) + sz(z) + sz(x) + sz(gate) + 3*sz(res) + 8*al);
    char * p = (char *) ggml_backend_buffer_get_base(buf);
    const auto put = [&](ggml_tensor * t, const size_t room) { char * at = p; ggml_backend_tensor_alloc(buf, t, at); p += GGML_PAD(room, al); return at; };
    put(w, sz(w));
    put(gate, sz(gate));
    char * az = put(z, sz(z) + sz(res));
    char * ax = put(x, sz(x));
    ggml_backend_view_init(g3);
    ggml_backend_tensor_alloc(buf, res, place == 1 ? az : place == 2 ? ax : p);

    ggml_backend_tensor_set(w, d.w.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(z, d.z.data(), 0, ggml_nbytes(z));
    ggml_backend_tensor_set(x, d.x.data(), 0, ggml_nbytes(x));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, res);
    const bool ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
    out.resize(ggml_nelements(res));
    ggml_backend_tensor_get(res, out.data(), 0, ggml_nbytes(res));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_backend_load_all();
    int n = 0, bad = 0;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") != 0) {
            continue;
        }
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        for (const ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_XS, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
            std::vector<float> wf(N_LO*HC*N_EMBD);
            for (float & v : wf) { v = 0.05f*nd(rng); }
            data d;
            d.w.resize(ggml_row_size(type, N_LO)*HC*N_EMBD);
            ggml_quantize_chunk(type, wf.data(), d.w.data(), 0, HC*N_EMBD, N_LO, nullptr);
            for (const int64_t nt : { 1, 2, 3, 4, 5, 8, 9, 16, 17, 33, 64, 65, 128 }) {
                d.z.resize(N_LO*nt);
                d.x.resize(N_EMBD*HC*nt);
                for (float & v : d.z) { v = nd(rng); }
                for (float & v : d.x) { v = nd(rng); }
                std::vector<float> r[3];
                // over the streams only up to 64 tokens: longer prompts run the steps one after the other there
                const int np = nt <= 64 ? 3 : 2;
                for (int k = 0; k < np; ++k) {
                    const bool ok = run(be, type, nt, d, k, r[k]);
                    if (k > 0) {
                        ++n;
                        if (!ok || memcmp(r[0].data(), r[k].data(), r[0].size()*sizeof(float)) != 0) {
                            ++bad;
                            printf("FAIL %s, %d tokens, result over the %s\n", ggml_type_name(type), (int) nt, k == 1 ? "activations" : "streams");
                        }
                    }
                }
            }
        }
        ggml_backend_free(be);
    }
    printf("test-hc-up-layout: %d of %d cases with the same bits%s\n", n - bad, n, n == 0 ? " (no CUDA device)" : "");
    return bad != 0;
}
