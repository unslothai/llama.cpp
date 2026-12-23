// SPDX-License-Identifier: AGPL-3.0-only
// GGML_CPU_MOE_ONE_PASS against the separate ops, bit for bit. The switch is set by CMake.
// One pass: the same expert job twice, the second time with its gate result marked as an output, which keeps the ops separate.
// More than one token: the separate ops run in both.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <utility>
#include <vector>

static std::mt19937 rng(7);
static int n_engaged = 0;

static void log_cb(ggml_log_level, const char * text, void *) {
    n_engaged += strncmp(text, "moe-one-pass", 12) == 0;
}

// random rows; for the quantized types 61 of them are quantized once and repeated, 61 so that the experts differ
static void fill(ggml_tensor * t) {
    std::normal_distribution<float> nd(0.0f, 0.1f);
    if (t->type == GGML_TYPE_F32) {
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *) t->data)[i] = nd(rng);
        }
        return;
    }
    static std::map<std::pair<int, int64_t>, std::vector<uint8_t>> cache;
    const int64_t n_row = 61;
    std::vector<uint8_t> & rows = cache[{ t->type, t->ne[0] }];
    if (rows.empty()) {
        std::vector<float> f(n_row*t->ne[0]);
        for (float & v : f) {
            v = nd(rng);
        }
        std::vector<float> im(t->ne[0], 1.0f);
        rows.resize(n_row*t->nb[1]);
        ggml_quantize_init(t->type);
        ggml_quantize_chunk(t->type, f.data(), rows.data(), 0, n_row, t->ne[0], im.data());
    }
    for (int64_t r = 0; r < ggml_nrows(t); ++r) {
        memcpy((char *) t->data + r*t->nb[1], rows.data() + (r % n_row)*t->nb[1], t->nb[1]);
    }
}

struct job {
    ggml_type gu, down;
    int64_t k, ff, n_tok;
    int live;      // slots with an expert per token, the others are -1
    bool merged, scale;
    int glu;
    int threads;
};

static bool test_job(ggml_backend_t be, const job & j) {
    const int64_t n_expert = 6, n_used = 4;
    ggml_context * ctx = ggml_init({ 64*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true });
    ggml_tensor * g = ggml_new_tensor_3d(ctx, j.gu, j.k, j.merged ? 2*j.ff : j.ff, n_expert);
    ggml_tensor * u = ggml_new_tensor_3d(ctx, j.gu, j.k, j.ff, n_expert);
    ggml_tensor * d = ggml_new_tensor_3d(ctx, j.down, j.ff, j.k, n_expert);
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, j.k, 1, j.n_tok);
    ggml_tensor * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, j.n_tok);
    ggml_tensor * out[2];
    ggml_cgraph * gf[2];
    for (int i = 0; i < 2; ++i) {
        const auto mm = [&](ggml_tensor * w, ggml_tensor * in) {
            return j.scale ? ggml_mul_mat_id_ext(ctx, w, in, ids, s, nullptr) : ggml_mul_mat_id(ctx, w, in, ids);
        };
        ggml_tensor * a = mm(g, x);
        if (i == 1) {
            ggml_set_output(a);
        }
        ggml_tensor * b;
        if (j.merged) {
            ggml_tensor * m = a;
            a = ggml_view_3d(ctx, m, j.ff, n_used, j.n_tok, m->nb[1], m->nb[2], 0);
            b = ggml_view_3d(ctx, m, j.ff, n_used, j.n_tok, m->nb[1], m->nb[2], j.ff*sizeof(float));
        } else {
            b = mm(u, x);
        }
        ggml_tensor * act = j.glu == 0 ? ggml_swiglu_split(ctx, a, b) : j.glu == 1 ? ggml_geglu_split(ctx, a, b) : ggml_reglu_split(ctx, a, b);
        out[i] = mm(d, act);
        gf[i]  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf[i], out[i]);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    for (ggml_tensor * t : { g, u, d, x }) {
        fill(t);
    }
    for (int64_t e = 0; e < n_expert; ++e) {
        ((float *) s->data)[e] = j.scale ? 0.5f + 0.13f*e : 1.0f;
    }
    for (int64_t t = 0; t < j.n_tok; ++t) {
        for (int64_t i = 0; i < n_used; ++i) {
            // the experts of the tokens overlap, the dead slots move
            const bool on = (i + t) % n_used < j.live;
            ((int32_t *) ids->data)[t*n_used + i] = on ? (int32_t) ((i + 2*(t % 2)) % n_expert) : -1;
        }
    }
    ggml_backend_cpu_set_n_threads(be, j.threads);
    const int before = n_engaged;
    ggml_backend_graph_compute(be, gf[0]);
    const int engaged = n_engaged - before;
    ggml_backend_graph_compute(be, gf[1]);
    const int engaged_ref = n_engaged - before - engaged;
    const bool same = memcmp(out[0]->data, out[1]->data, ggml_nbytes(out[0])) == 0;
    const bool ok = same && engaged == (j.n_tok == 1 ? 1 : 0) && engaged_ref == 0;
    if (!ok) {
        printf("FAIL one pass %s %s k=%d ff=%d tok=%d live=%d merged=%d scale=%d glu=%d threads=%d: same=%d engaged=%d/%d\n", ggml_type_name(j.gu), ggml_type_name(j.down),
                (int) j.k, (int) j.ff, (int) j.n_tok, j.live, j.merged, j.scale, j.glu, j.threads, same, engaged, engaged_ref);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_log_set(log_cb, nullptr);
    int n = 0, bad = 0;
    const ggml_type types[][2] = {
        { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }, { GGML_TYPE_Q5_K, GGML_TYPE_Q5_K }, { GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0 }, { GGML_TYPE_MXFP4, GGML_TYPE_MXFP4 },
        { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 }, { GGML_TYPE_Q4_K, GGML_TYPE_Q5_1 }, { GGML_TYPE_F32, GGML_TYPE_F32 },
    };
    for (const auto & t : types) {
        for (const int64_t n_tok : { 1, 2, 5 }) {
            for (const int live : { 0, 1, 4 }) {
                for (const int mode : { 0, 1, 2, 3 }) {
                    for (const int threads : { 1, 3 }) {
                        bad += !test_job(be, { t[0], t[1], 512, 256, n_tok, live, (mode & 1) != 0, (mode & 2) != 0, (mode + live) % 3, threads });
                        ++n;
                    }
                }
            }
        }
    }
    ggml_backend_free(be);
    printf("%d of %d cases passed\n", n - bad, n);
    return bad == 0 ? 0 : 1;
}
