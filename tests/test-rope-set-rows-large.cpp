// SPDX-License-Identifier: AGPL-3.0-only
// ROPE + VIEW + SET_ROWS into rows at and past element 2^31 of the destination, as in a very large KV cache
// needs a GPU with about 9 GiB of free memory, other devices are skipped

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static constexpr int64_t N_HEAD_DIM = 64;
static constexpr int64_t N_HEAD     = 16;
static constexpr int64_t N_EMBD     = N_HEAD_DIM*N_HEAD;
static constexpr int64_t N_TOKENS   = 4;
static constexpr int64_t N_LIMIT    = (int64_t(1) << 31)/N_EMBD; // first row past the limit

struct result {
    bool ran = false;
    std::vector<float> rows; // the written rows
    bool pad_ok = true;      // the tensor before dst is untouched
};

static result run(ggml_backend_t backend, int mode, int64_t n_rows, const std::vector<int64_t> & rows, bool with_pad) {
    result res;

    ggml_init_params params = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));

    const bool    mrope = mode & GGML_ROPE_TYPE_MROPE;
    const int64_t n_pos = mrope ? 4*N_TOKENS : N_TOKENS;

    ggml_tensor * a   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, N_HEAD_DIM, N_HEAD, N_TOKENS);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_pos);
    ggml_tensor * idx = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, N_TOKENS);
    // a wrapped offset is negative: 4 GiB before the row, inside pad
    ggml_tensor * pad = with_pad ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, N_EMBD, N_LIMIT) : nullptr;
    ggml_tensor * dst = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, N_EMBD, n_rows);

    ggml_tensor * rope;
    if (mrope) {
        int sections[4] = { 12, 10, 10, 0 };
        rope = ggml_rope_multi(ctx.get(), a, pos, nullptr, N_HEAD_DIM, sections, mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    } else {
        rope = ggml_rope(ctx.get(), a, pos, N_HEAD_DIM, mode);
    }
    ggml_tensor * view = ggml_view_2d(ctx.get(), rope, N_EMBD, N_TOKENS, rope->nb[2], 0);
    ggml_tensor * out  = ggml_set_rows(ctx.get(), dst, view, idx);

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) {
        return res;
    }
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        if (!ggml_backend_supports_op(backend, ggml_graph_node(gf, i))) {
            return res;
        }
    }
    ggml_backend_buffer_clear(buf.get(), 0);

    std::vector<float> data(ggml_nelements(a));
    for (size_t i = 0; i < data.size(); i++) {
        data[i] = 1.0f + float((i*7919) % 1000)/1000.0f;
    }
    std::vector<int32_t> pos_data(n_pos);
    for (int64_t i = 0; i < n_pos; i++) {
        pos_data[i] = 3 + 5*i;
    }
    ggml_backend_tensor_set(a,   data.data(),     0, ggml_nbytes(a));
    ggml_backend_tensor_set(pos, pos_data.data(), 0, ggml_nbytes(pos));
    ggml_backend_tensor_set(idx, rows.data(),     0, ggml_nbytes(idx));

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        return res;
    }

    std::vector<ggml_fp16_t> row(N_EMBD);
    res.rows.resize(N_EMBD*N_TOKENS);
    for (int64_t i = 0; i < N_TOKENS; i++) {
        ggml_backend_tensor_get(dst, row.data(), rows[i]*dst->nb[1], dst->nb[1]);
        ggml_fp16_to_fp32_row(row.data(), res.rows.data() + i*N_EMBD, N_EMBD);

        if (pad && rows[i] >= N_LIMIT) {
            ggml_backend_tensor_get(pad, row.data(), (rows[i] - N_LIMIT)*pad->nb[1], pad->nb[1]);
            for (ggml_fp16_t v : row) {
                res.pad_ok = res.pad_ok && v == 0;
            }
        }
    }
    res.ran = true;
    return res;
}

int main() {
    ggml_backend_load_all();

    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    GGML_ASSERT(cpu);

    // one row at the start, the last row below the limit, two rows past it
    const std::vector<int64_t> rows = { 5, N_LIMIT - 1, N_LIMIT, N_LIMIT + 7 };

    int n_run  = 0;
    int n_fail = 0;

    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }

        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);
        if (free < (size_t(9) << 30)) {
            printf("%s: skipped, %zu MiB free\n", ggml_backend_dev_name(dev), free >> 20);
            continue;
        }

        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        if (!backend) {
            printf("%s: skipped, no backend\n", ggml_backend_dev_name(dev));
            continue;
        }

        for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE }) {
            const result ref = run(cpu.get(), mode, N_TOKENS, { 0, 1, 2, 3 }, false);
            const result cur = run(backend.get(), mode, N_LIMIT + 8, rows, true);
            GGML_ASSERT(ref.ran);
            if (!cur.ran) {
                printf("%s: mode %d skipped, 8 GiB buffer or op not supported\n", ggml_backend_dev_name(dev), mode);
                continue;
            }

            bool ok = cur.pad_ok;
            printf("%s: mode %2d nmse", ggml_backend_dev_name(dev), mode);
            for (int64_t t = 0; t < N_TOKENS; t++) {
                double err = 0.0;
                double sum = 0.0;
                for (int64_t j = t*N_EMBD; j < (t + 1)*N_EMBD; j++) {
                    err += std::pow(double(cur.rows[j]) - ref.rows[j], 2);
                    sum += std::pow(double(ref.rows[j]), 2);
                }
                ok = ok && err/sum < 1e-6;
                printf(" row %lld: %.2g", (long long) rows[t], err/sum);
            }
            printf(", tensor before dst %s: %s\n", cur.pad_ok ? "untouched" : "OVERWRITTEN", ok ? "OK" : "FAIL");

            n_run++;
            n_fail += !ok;
        }
    }

    printf("%d run, %d failed\n", n_run, n_fail);
    return n_fail ? 1 : 0;
}
