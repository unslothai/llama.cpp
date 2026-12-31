// SPDX-License-Identifier: AGPL-3.0-only
// GGML_TYPE_Q4_U: the block check, the lossless conversion from Q4_K, and on every GPU that supports it the product against the CPU
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "../src/llama-q4u.h"

#include <cmath>
#include <cstdio>
#include <random>

static int n_fail = 0;
#define CHECK(x) do { if (!(x)) { printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #x); n_fail++; } } while (0)

static float f16(const uint8_t * p) { uint16_t h; memcpy(&h, p, 2); return ggml_fp16_to_fp32(h); }

// uniform Q4_K blocks: one scale and one min for all 8 groups
static std::vector<uint8_t> make_q4k(int64_t n_blocks, std::mt19937 & rng) {
    std::vector<uint8_t> v(n_blocks*Q4K_BLOCK_SIZE);
    for (int64_t i = 0; i < n_blocks; ++i) {
        uint8_t * b = v.data() + i*Q4K_BLOCK_SIZE;
        const uint16_t d = ggml_fp32_to_fp16(1e-3f*(1 + rng()%1000)), dm = ggml_fp32_to_fp16(1e-4f*(rng()%1000));
        const uint32_t m = rng()%64, f = rng()%4 ? 1 : rng()%64, all = 0x01010101u;
        const uint32_t s[3] = { all*((f >> 4) << 6 | f), all*((m >> 4) << 6 | m), all*((m & 15) << 4 | (f & 15)) };
        memcpy(b, &d, 2); memcpy(b + 2, &dm, 2); memcpy(b + 4, s, 12);
        for (int k = 16; k < 144; ++k) { b[k] = rng(); }
    }
    return v;
}

int main() {
    std::mt19937 rng(1);
    // layout: decode Q4_U as documented in ggml.h and compare with ggml's own Q4_K decoder, exactly
    const int64_t nu = 3, n_groups = 5, rows = 16*n_groups, cols = 256*nu, nb = rows*nu;
    auto q4k = make_q4k(nb, rng);
    CHECK(q4u_is_uniform(q4k.data(), nb));
    std::vector<uint8_t> q4u(nb*134);
    q4u_from_q4k(q4k.data(), nu, n_groups, (uint32_t *) q4u.data(), (uint32_t *) (q4u.data() + nb*128), (uint16_t *) (q4u.data() + nb*132));
    std::vector<float> ref(rows*cols);
    ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(q4k.data(), ref.data(), rows*cols);
    int64_t n_diff = 0;
    for (int64_t r = 0; r < rows; ++r) for (int64_t c = 0; c < cols; ++c) {
        const int64_t g = r/16, r16 = r%16, u = c/256, i = c%256, j = i/64, k = i%32, hi = (i/32)%2, base = (g*nu + u);
        const uint8_t by = q4u[(base*128 + j*32 + (r16%8)*4 + (k%16)/4)*16 + (k/16)*8 + (r16/8)*4 + k%4];
        const int     q  = ((by >> 4*hi) & 15) ^ 8;
        const uint8_t * dm = q4u.data() + nb*128 + (base*16 + r16)*4;
        const uint8_t * ms = q4u.data() + nb*132 + (base*16 + r16)*2;
        const float w = f16(dm)*ms[1]*q - f16(dm + 2)*ms[0];
        n_diff += w != ref[r*cols + c];
    }
    printf("conversion: %lld of %lld weights differ\n", (long long) n_diff, (long long) (rows*cols)); CHECK(n_diff == 0);
    // every single deviation in the scales has to be found
    int n_missed = 0;
    for (int bit = 0; bit < 96; ++bit) {
        auto x = q4k; x[(nb - 1)*Q4K_BLOCK_SIZE + 4 + bit/8] ^= 1 << bit%8;
        n_missed += q4u_is_uniform(x.data(), nb);
    }
    printf("block check: %d of 96 changed scale bits missed\n", n_missed); CHECK(n_missed == 0);

    // the product on the GPU, plain and with neighbors that share the activations
    ggml_backend_load_all();
    for (size_t id = 0; id < ggml_backend_dev_count(); ++id) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(id);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
        for (const int glu : { 0, 1 }) for (const int n : { 1, 2, 7, 8, 9, 16, 17, 24, 31, 32, 33, 40, 48, 49, 64, 65, 200 }) {
            const int64_t nu = 26, rows = 16*37, cols = 256*nu, nb = rows*nu;
            ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context_ptr ctx(ggml_init(ip));
            ggml_tensor * w[2], * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, cols, n), * y[2];
            for (auto & t : w) { t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_U, cols, rows); }
            for (int k = 0; k < 2; ++k) { y[k] = ggml_mul_mat(ctx.get(), w[k], x); }
            if (!ggml_backend_dev_supports_op(dev, y[0])) { printf("%s: no Q4_U\n", ggml_backend_dev_name(dev)); goto next; }
            {
                ggml_tensor * out = glu ? ggml_swiglu_split(ctx.get(), y[0], y[1]) : ggml_concat(ctx.get(), y[0], y[1], 1);
                ggml_cgraph * gf = ggml_new_graph(ctx.get()); ggml_build_forward_expand(gf, out);
                ggml_backend_ptr be(ggml_backend_dev_init(dev, nullptr));
                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), be.get()));
                std::normal_distribution<float> gauss; std::vector<float> xv(cols*n); for (auto & v : xv) { v = gauss(rng); if (rng()%500 == 0) { v *= 20; } }
                ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
                std::vector<float> wf[2];
                for (int k = 0; k < 2; ++k) {
                    auto a = make_q4k(nb, rng); std::vector<uint8_t> u(nb*134); q4u_from_q4k(a.data(), nu, rows/16, (uint32_t *) u.data(), (uint32_t *) (u.data() + nb*128), (uint16_t *) (u.data() + nb*132));
                    ggml_backend_tensor_set(w[k], u.data(), 0, u.size()); wf[k].resize(rows*cols); ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(a.data(), wf[k].data(), rows*cols);
                }
                CHECK(ggml_backend_graph_compute(be.get(), gf) == GGML_STATUS_SUCCESS);
                std::vector<float> got(ggml_nelements(out)); ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
                double e = 0, s = 0;
                for (int c = 0; c < n; ++c) for (int64_t r = 0; r < rows; ++r) {
                    double v[2] = {}; for (int k = 0; k < 2; ++k) for (int64_t i = 0; i < cols; ++i) { v[k] += (double) wf[k][r*cols + i]*xv[c*cols + i]; }
                    if (glu) { const double t = v[0]/(1 + std::exp(-v[0]))*v[1], d = t - got[c*rows + r]; e += d*d; s += t*t; }
                    else for (int k = 0; k < 2; ++k) { const double d = v[k] - got[(k*n + c)*rows + r]; e += d*d; s += v[k]*v[k]; }
                }
                printf("%s glu=%d columns=%3d nmse=%.2e\n", ggml_backend_dev_name(dev), glu, n, e/s); CHECK(e/s < 1e-5);
            }
        }
        next:;
    }
    puts(n_fail ? "FAILED" : "OK");
    return n_fail != 0;
}
