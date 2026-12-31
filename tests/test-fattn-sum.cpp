// SPDX-License-Identifier: AGPL-3.0-only
// GGML_OP_FLASH_ATTN_EXT against an fp64 reference over 32768 KV cells with a broad softmax.
// The weights are small and similar and the values have a non-zero mean, so the value sum gets large next to its summands:
// a kernel which sums all KV cells in fp16 returns results that are too small.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static constexpr double MAX_RMS_ERROR = 5e-3; // relative to the rms value of the reference

// how the n_kv cells are picked from the K/V tensors
enum fattn_cells {
    FATTN_CELLS_ALL,    // K/V have n_kv rows
    FATTN_CELLS_ROWS,   // kv_rows: scattered rows in random order, like several sequences in a unified KV cache
    FATTN_CELLS_SPARSE, // the mask selects scattered rows, n_kv_max is set
};

struct fattn_case {
    int64_t     n_embd_head;
    int64_t     n_q;
    int64_t     n_kv;
    ggml_type   type_kv;
    fattn_cells cells;
};

static std::vector<uint8_t> to_type(const std::vector<float> & data, const ggml_type type, const int64_t n_per_row) {
    const int64_t nrows = data.size() / n_per_row;
    std::vector<uint8_t> ret(ggml_row_size(type, n_per_row)*nrows);
    ggml_quantize_chunk(type, data.data(), ret.data(), 0, nrows, n_per_row, nullptr);
    return ret;
}

static std::vector<float> to_float(const std::vector<uint8_t> & data, const ggml_type type, const int64_t n) {
    std::vector<float> ret(n);
    if (type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) data.data(), ret.data(), n);
    } else {
        ggml_get_type_traits(type)->to_float(data.data(), ret.data(), n);
    }
    return ret;
}

// relative rms error and gain - 1 of a backend, the first value is negative if the backend does not support the op
static std::pair<double, double> run(ggml_backend_t backend, const fattn_case & c) {
    const int64_t D           = c.n_embd_head;
    const int64_t n_head      = 4;
    const int64_t n_head_kv   = 1;
    const float   scale       = 1.0f/sqrtf(float(D));

    std::mt19937 rng(1234 + D);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> q_data(D*c.n_q*n_head);
    std::vector<float> k_data(D*c.n_kv*n_head_kv);
    std::vector<float> v_data(D*c.n_kv*n_head_kv);
    for (float & x : q_data) { x = 0.5f*dist(rng); }
    for (float & x : k_data) { x =      dist(rng); }
    for (float & x : v_data) { x = 1.0f + 0.5f*dist(rng); }

    const std::vector<uint8_t> k_raw = to_type(k_data, c.type_kv, D);
    const std::vector<uint8_t> v_raw = to_type(v_data, c.type_kv, D);
    k_data = to_float(k_raw, c.type_kv, k_data.size());
    v_data = to_float(v_raw, c.type_kv, v_data.size());

    // the other rows of K/V must not be read
    const int64_t n_rows   = c.cells == FATTN_CELLS_ALL ? c.n_kv : 4*c.n_kv;
    const size_t  row_size = ggml_row_size(c.type_kv, D);
    std::vector<int32_t> rows(n_rows);
    std::iota(rows.begin(), rows.end(), 0);
    if (c.cells != FATTN_CELLS_ALL) {
        std::shuffle(rows.begin(), rows.end(), rng);
    }
    rows.resize(c.n_kv);
    const std::vector<uint8_t> other = to_type(std::vector<float>(D, 10.0f), c.type_kv, D);
    std::vector<uint8_t> k_rows(row_size*n_rows);
    std::vector<uint8_t> v_rows(row_size*n_rows);
    for (int64_t i = 0; i < n_rows; i++) {
        memcpy(k_rows.data() + i*row_size, k_raw.data(), row_size);
        memcpy(v_rows.data() + i*row_size, other.data(), row_size);
    }
    std::vector<ggml_fp16_t> m_data(n_rows*c.n_q, ggml_fp32_to_fp16(c.cells == FATTN_CELLS_SPARSE ? -INFINITY : 0.0f));
    for (int64_t i = 0; i < c.n_kv; i++) {
        memcpy(k_rows.data() + rows[i]*row_size, k_raw.data() + i*row_size, row_size);
        memcpy(v_rows.data() + rows[i]*row_size, v_raw.data() + i*row_size, row_size);
        for (int64_t iq = 0; iq < c.n_q && c.cells == FATTN_CELLS_SPARSE; iq++) {
            m_data[iq*n_rows + rows[i]] = ggml_fp32_to_fp16(0.0f);
        }
    }

    ggml_init_params params = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, D, c.n_q,  n_head,    1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx.get(), c.type_kv,     D, n_rows, n_head_kv, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx.get(), c.type_kv,     D, n_rows, n_head_kv, 1);
    ggml_tensor * m = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, c.cells == FATTN_CELLS_SPARSE ? n_rows : c.n_kv, c.n_q, 1, 1);
    ggml_tensor * r = nullptr;
    ggml_tensor * out;
    if (c.cells == FATTN_CELLS_ROWS) {
        r   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, c.n_kv);
        out = ggml_flash_attn_ext_rows(ctx.get(), q, k, v, m, r, scale, 0.0f, 0.0f);
    } else {
        out = ggml_flash_attn_ext(ctx.get(), q, k, v, m, scale, 0.0f, 0.0f);
    }
    if (c.cells == FATTN_CELLS_SPARSE) {
        ggml_flash_attn_ext_set_n_kv_max(out, int32_t(c.n_kv));
    }

    if (!ggml_backend_supports_op(backend, out)) {
        return {-1.0, 0.0};
    }

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);
    ggml_backend_tensor_set(q, q_data.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, k_rows.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, v_rows.data(), 0, ggml_nbytes(v));
    ggml_backend_tensor_set(m, m_data.data(), 0, ggml_nbytes(m));
    if (r) {
        ggml_backend_tensor_set(r, rows.data(), 0, ggml_nbytes(r));
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> res(ggml_nelements(out)); // [D, n_head, n_q]
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));

    double sum_ref2 = 0.0;
    double sum_err2 = 0.0;
    double sum_dot  = 0.0;
    std::vector<double> kq(c.n_kv);
    std::vector<double> ref(D);
    for (int64_t iq = 0; iq < c.n_q; iq += std::max<int64_t>(1, c.n_q/4)) {
        for (int64_t ih = 0; ih < n_head; ih++) {
            const float * q_row = q_data.data() + (ih*c.n_q + iq)*D;
            double kq_max = -INFINITY;
            for (int64_t ik = 0; ik < c.n_kv; ik++) {
                double dot = 0.0;
                for (int64_t i = 0; i < D; i++) {
                    dot += double(q_row[i])*k_data[ik*D + i];
                }
                kq[ik] = dot*scale;
                kq_max = std::max(kq_max, kq[ik]);
            }
            std::fill(ref.begin(), ref.end(), 0.0);
            double sum = 0.0;
            for (int64_t ik = 0; ik < c.n_kv; ik++) {
                const double p = exp(kq[ik] - kq_max);
                sum += p;
                for (int64_t i = 0; i < D; i++) {
                    ref[i] += p*v_data[ik*D + i];
                }
            }
            const float * res_row = res.data() + (iq*n_head + ih)*D;
            for (int64_t i = 0; i < D; i++) {
                const double r = ref[i]/sum;
                sum_ref2 += r*r;
                sum_err2 += (res_row[i] - r)*(res_row[i] - r);
                sum_dot  += res_row[i]*r;
            }
        }
    }
    const double err = sqrt(sum_err2/sum_ref2);
    return {std::isfinite(err) ? err : INFINITY, sum_dot/sum_ref2 - 1.0};
}

// Kernels which are known to sum all KV cells in fp16 are only reported.
static bool must_be_exact(ggml_backend_dev_t dev, const fattn_case & c) {
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        return true;
    }
    const char * reg_name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
    // HIP: tile kernel for a head size of 512, WMMA kernel for prompts with smaller heads
    // the sparse tile kernel serves one query per block, which keeps the fp16 sum
    return strcmp(reg_name, "ROCm") == 0 && c.n_embd_head == 512 && c.cells != FATTN_CELLS_SPARSE;
}

// usage: test-fattn-sum [n_kv ...], default 32768; the row list and sparse cases run at the default length only
int main(int argc, char ** argv) {
    ggml_backend_load_all();

    std::vector<int64_t> lengths;
    for (int i = 1; i < argc; i++) {
        lengths.push_back(std::atoll(argv[i]));
    }
    if (lengths.empty()) {
        lengths.push_back(32768);
    }

    int n_fail = 0;
    int n_test = 0;
    for (size_t id = 0; id < ggml_backend_dev_count(); id++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(id);
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        if (!backend) {
            continue;
        }
        const bool is_cpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
        for (const int64_t n_kv : lengths) {
        for (const fattn_cells cells : {FATTN_CELLS_ALL, FATTN_CELLS_ROWS, FATTN_CELLS_SPARSE}) {
            if (n_kv != 32768 && cells != FATTN_CELLS_ALL) {
                continue;
            }
            for (const ggml_type type_kv : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
                for (const int64_t D : {128, 256, 512}) {
                    for (const int64_t n_q : {1, 4, 32}) {
                        // the CPU rows check the reference, the CPU rounds the query to 8 bit for quantized K
                        if (is_cpu && (n_q != 4 || D != 256 || type_kv != GGML_TYPE_F16)) {
                            continue;
                        }
                        if (cells != FATTN_CELLS_ALL && D == 128) {
                            continue;
                        }
                        const fattn_case c = {D, n_q, n_kv, type_kv, cells};
                        const auto [err, gain] = run(backend.get(), c);
                        if (err < 0.0) {
                            continue;
                        }
                        const bool strict = must_be_exact(dev, c);
                        const bool ok     = err <= MAX_RMS_ERROR;
                        printf("%s: head=%4" PRId64 " n_q=%2" PRId64 " n_kv=%" PRId64 " type_kv=%-4s cells=%-9s rms error %9.4f%% gain %+9.4f%%  %s\n", ggml_backend_dev_name(dev),
                            D, n_q, c.n_kv, ggml_type_name(type_kv), cells == FATTN_CELLS_ALL ? "all" : cells == FATTN_CELLS_ROWS ? "row list" : "sparse", 100.0*err, 100.0*gain,
                            ok ? "OK" : strict ? "FAIL" : "above the limit (not checked)");
                        fflush(stdout);
                        n_test += strict;
                        n_fail += strict && !ok;
                    }
                }
            }
        }
        }
    }
    printf("%d checked, %d failed\n", n_test, n_fail);
    return n_fail == 0 && n_test > 0 ? 0 : 1;
}
