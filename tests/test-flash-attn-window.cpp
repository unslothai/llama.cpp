// SPDX-License-Identifier: AGPL-3.0-only
// Prompt attention over caches in which most cells are masked (sliding windows of several slots in one ring, chats beside each other),
// against the same sums in double precision.
//
//   test-flash-attn-window [--device NAME] [--out FILE]
//
// The hash of the result bits is printed for each case and --out FILE writes them: two runs with and without a switch, e.g. GGML_HIP_FA_128_BANDED=1, can be compared bit for bit.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

struct test_case {
    const char * name;
    int64_t n_embd_head, n_head, n_head_kv;
    int64_t n_kv, n_tokens;
    int64_t window;   // 0: all earlier cells of the sequence
    int64_t n_past;   // positions before the batch
    int     n_slots;  // chats in the cache, the batch belongs to the first one
    int     bias;     // 0: none, 1: indexed table, 2: banded op with positions
};

static constexpr int64_t N_EXTENT = 1024; // range of the relative bias

// largest root mean square error relative to the result: some kernels sum in half precision, so it grows with the cells a query reads
static double max_error(const test_case & tc) {
    return tc.window > 0 ? 0.02 : 0.1*std::max(1.0, tc.n_kv/8192.0);
}

struct cells {
    std::vector<int32_t> pos, slot;
};

// The cells as a prompt leaves them. A window: a ring that is filled in order, the other slots hold their last windows in it.
// No window: runs of 256 cells of every slot in turn.
static cells fill_cells(const test_case & tc) {
    cells c;
    c.pos.assign(tc.n_kv, -1);
    c.slot.assign(tc.n_kv, -1);
    const int64_t n_all = tc.n_past + tc.n_tokens;
    if (tc.window > 0) {
        std::vector<int64_t> ring;
        for (int64_t i = 0; i < tc.n_kv; ++i) {
            const bool other = tc.n_slots > 1 && i < (tc.n_slots - 1)*tc.window && i + tc.window + tc.n_tokens < tc.n_kv;
            if (other) {
                c.pos[i]  = 100 + i % tc.window;
                c.slot[i] = 1 + i/tc.window;
            } else {
                ring.push_back(i);
            }
        }
        const int64_t n = ring.size();
        for (int64_t p = std::max<int64_t>(0, n_all - n); p < n_all; ++p) {
            c.pos[ring[p % n]]  = p;
            c.slot[ring[p % n]] = 0;
        }
        return c;
    }
    int64_t p = 0;
    int64_t i = 0;
    for (int s = 0; p < n_all && i < tc.n_kv; ++s) {
        const int slot = s % tc.n_slots;
        for (int64_t j = 0; j < 256 && i < tc.n_kv && (slot != 0 || p < n_all); ++j, ++i) {
            c.slot[i] = slot;
            c.pos[i]  = slot == 0 ? p++ : (s/tc.n_slots)*256 + j;
        }
    }
    GGML_ASSERT(p == n_all);
    return c;
}

// returns false if the device does not support the op
static bool run(ggml_backend_t backend, const test_case & tc, FILE * out_file, double & error, double & error_row, uint64_t & bits) {
    ggml_init_params params = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));

    const int64_t D  = tc.n_embd_head;
    const int64_t nq = tc.n_tokens;
    const int64_t nh = tc.n_head;
    const float   scale = 1.0f/std::sqrt(float(D));

    ggml_tensor * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, D, nq, nh);
    ggml_tensor * k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, D, tc.n_kv, tc.n_head_kv);
    ggml_tensor * v = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, D, tc.n_kv, tc.n_head_kv);
    ggml_tensor * m = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, tc.n_kv, nq);

    ggml_tensor * rel = nullptr, * sinks = nullptr, * idxs = nullptr, * k_pos = nullptr, * q_pos = nullptr;
    ggml_tensor * out;
    if (tc.bias == 2) {
        rel   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, N_EXTENT, nh, nq);
        sinks = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, nh, nq, 1);
        k_pos = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, tc.n_kv);
        q_pos = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, nq);
        out   = ggml_flash_attn_ext_banded(ctx.get(), q, k, v, m, rel, scale, N_EXTENT);
        ggml_flash_attn_ext_set_sinks(out, sinks);
        ggml_flash_attn_ext_banded_set_pos(out, k_pos, q_pos);
    } else {
        out = ggml_flash_attn_ext(ctx.get(), q, k, v, m, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        if (tc.bias == 1) {
            rel   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, N_EXTENT + 1, nh, nq);
            sinks = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, nh);
            idxs  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, tc.n_kv, nq);
            ggml_flash_attn_ext_set_sinks(out, sinks);
            ggml_flash_attn_ext_set_bias(out, rel, idxs);
        }
    }
    if (!ggml_backend_supports_op(backend, out)) {
        return false;
    }
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);

    std::mt19937 rng(4321);
    std::normal_distribution<float> dist;

    std::vector<float> q_data(ggml_nelements(q));
    for (float & x : q_data) {
        x = 1.5f*dist(rng);
    }
    std::vector<ggml_fp16_t> k_data(ggml_nelements(k)), v_data(ggml_nelements(v));
    for (ggml_fp16_t & x : k_data) {
        x = ggml_fp32_to_fp16(dist(rng));
    }
    // the values have a mean that is not zero, as in a real model: sums over many cells do not cancel
    for (size_t i = 0; i < v_data.size(); ++i) {
        v_data[i] = ggml_fp32_to_fp16(0.3f*float(int64_t(i % D) % 5 - 2) + dist(rng));
    }
    // bias of a query and head by distance, and the score of the sink (an extra key with a value of zero)
    std::vector<float> r_data(nq*nh*N_EXTENT), t_data(nq*nh);
    if (tc.bias) {
        for (float & x : r_data) {
            x = dist(rng);
        }
        for (float & x : t_data) {
            x = 2.0f + dist(rng);
        }
    }

    const cells c = fill_cells(tc);
    std::vector<ggml_fp16_t> m_data(tc.n_kv*nq);
    std::vector<int32_t>     i_data(tc.n_kv*nq);
    std::vector<int32_t>     q_pos_data(nq);
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t p = tc.n_past + i;
        q_pos_data[i] = p;
        for (int64_t j = 0; j < tc.n_kv; ++j) {
            const int64_t d   = c.pos[j] < 0 ? -1 : p - c.pos[j];
            const bool    see = c.slot[j] == 0 && d >= 0 && (tc.window == 0 || d < tc.window);
            m_data[i*tc.n_kv + j] = ggml_fp32_to_fp16(see ? 0.0f : -INFINITY);
            i_data[i*tc.n_kv + j] = d >= 0 && d < N_EXTENT ? d : N_EXTENT;
        }
    }
    ggml_backend_tensor_set(q, q_data.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, k_data.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, v_data.data(), 0, ggml_nbytes(v));
    ggml_backend_tensor_set(m, m_data.data(), 0, ggml_nbytes(m));
    if (tc.bias == 1) {
        // the sink is taken into the table, as the model does
        std::vector<float> table(ggml_nelements(rel));
        for (int64_t i = 0; i < nq*nh; ++i) {
            for (int64_t d = 0; d <= N_EXTENT; ++d) {
                table[i*(N_EXTENT + 1) + d] = (d < N_EXTENT ? r_data[i*N_EXTENT + d] : 0.0f) - t_data[i];
            }
        }
        const std::vector<float> zero(nh, 0.0f);
        ggml_backend_tensor_set(rel,   table.data(),  0, ggml_nbytes(rel));
        ggml_backend_tensor_set(sinks, zero.data(),   0, ggml_nbytes(sinks));
        ggml_backend_tensor_set(idxs,  i_data.data(), 0, ggml_nbytes(idxs));
    } else if (tc.bias == 2) {
        ggml_backend_tensor_set(rel,   r_data.data(),     0, ggml_nbytes(rel));
        ggml_backend_tensor_set(sinks, t_data.data(),     0, ggml_nbytes(sinks));
        ggml_backend_tensor_set(k_pos, c.pos.data(),      0, ggml_nbytes(k_pos));
        ggml_backend_tensor_set(q_pos, q_pos_data.data(), 0, ggml_nbytes(q_pos));
    }

    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    bits = 14695981039346656037ull;
    for (const float x : res) {
        uint32_t u;
        memcpy(&u, &x, sizeof(u));
        bits = (bits ^ u)*1099511628211ull;
    }
    if (out_file) {
        GGML_ASSERT(fwrite(res.data(), sizeof(float), res.size(), out_file) == res.size());
    }

    // double precision, for every 7th query
    std::vector<float> k_f32(k_data.size()), v_f32(v_data.size());
    ggml_fp16_to_fp32_row(k_data.data(), k_f32.data(), k_data.size());
    ggml_fp16_to_fp32_row(v_data.data(), v_f32.data(), v_data.size());
    std::vector<int64_t> rows;
    for (int64_t i = 0; i < nq; i += 7) {
        rows.push_back(i);
    }
    rows.push_back(nq - 1);
    std::vector<double> e2(rows.size()*nh), s2(rows.size()*nh);
    std::atomic<size_t> next{0};
    const auto work = [&]() {
        std::vector<double> sum(D);
        std::vector<double> score(tc.n_kv);
        for (size_t u; (u = next++) < e2.size();) {
            const int64_t iq = rows[u/nh], h = u % nh, hk = h/(nh/tc.n_head_kv);
            const float * qr = q_data.data() + (h*nq + iq)*D;
            double top = tc.bias ? double(t_data[iq*nh + h]) : -INFINITY;
            for (int64_t j = 0; j < tc.n_kv; ++j) {
                score[j] = -INFINITY;
                if (ggml_fp16_to_fp32(m_data[iq*tc.n_kv + j]) != 0.0f) {
                    continue;
                }
                const float * kr = k_f32.data() + (hk*tc.n_kv + j)*D;
                double s = 0.0;
                for (int64_t i = 0; i < D; ++i) {
                    s += double(qr[i])*double(kr[i]);
                }
                s *= double(scale);
                const int32_t d = i_data[iq*tc.n_kv + j];
                if (tc.bias && d < N_EXTENT) {
                    s += double(r_data[(iq*nh + h)*N_EXTENT + d]);
                }
                score[j] = s;
                top = std::max(top, s);
            }
            double div = tc.bias ? std::exp(double(t_data[iq*nh + h]) - top) : 0.0;
            std::fill(sum.begin(), sum.end(), 0.0);
            for (int64_t j = 0; j < tc.n_kv; ++j) {
                if (score[j] == -INFINITY) {
                    continue;
                }
                const double w = std::exp(score[j] - top);
                const float * vr = v_f32.data() + (hk*tc.n_kv + j)*D;
                for (int64_t i = 0; i < D; ++i) {
                    sum[i] += w*double(vr[i]);
                }
                div += w;
            }
            const float * r = res.data() + (iq*nh + h)*D;
            for (int64_t i = 0; i < D; ++i) {
                const double ref = sum[i]/div;
                e2[u] += (double(r[i]) - ref)*(double(r[i]) - ref);
                s2[u] += ref*ref;
            }
        }
    };
    std::vector<std::thread> threads;
    for (unsigned i = 0; i < std::max(1u, std::min(16u, std::thread::hardware_concurrency())); ++i) {
        threads.emplace_back(work);
    }
    for (auto & t : threads) {
        t.join();
    }
    double e = 0.0, s = 0.0;
    error_row = 0.0;
    for (size_t u = 0; u < e2.size(); ++u) {
        e += e2[u];
        s += s2[u];
        error_row = std::max(error_row, std::isnan(e2[u]) ? INFINITY : std::sqrt(e2[u]/s2[u]));
    }
    error = std::isnan(e) ? INFINITY : std::sqrt(e/s);
    return true;
}

int main(int argc, char ** argv) {
    std::string device, out_path;
    for (int i = 1; i + 1 < argc; i += 2) {
        (strcmp(argv[i], "--out") == 0 ? out_path : device) = argv[i + 1];
    }
    ggml_backend_load_all();

    const std::vector<test_case> cases = {
        // name                                      head  heads   cells  batch window  past   slots bias
        { "window ring, first batch",                 128, 24, 8,  1024, 1024, 1024,     0, 1, 1 },
        { "window ring of 4 slots, one chat",         128, 24, 8,  5120, 1024, 1024,  8192, 1, 1 },
        { "window ring of 4 slots, wrapped",          128, 24, 8,  5120, 1024, 1024, 10600, 1, 1 },
        { "window ring of 4 slots, 3 chats",          128, 24, 8,  5120, 1024, 1024,  9000, 3, 1 },
        { "window ring of 4 slots, 1000 queries",     128, 24, 8,  5120, 1000, 1024,  7301, 1, 1 },
        { "window ring of 4 slots, 100 queries",      128, 24, 8,  5120,  100, 1024, 10200, 1, 1 },
        // around the batch sizes at which kernels change: 9 (head 128 with the bias by distance), 17 (sparse or not), 33 (prompt or not)
        { "window ring of 4 slots, 16 queries",       128, 24, 8,  5120,   16, 1024, 10300, 1, 1 },
        { "window ring of 4 slots, 17 queries",       128, 24, 8,  5120,   17, 1024, 10300, 1, 1 },
        { "all cells of a chat, 8K",                  128, 24, 8,  8192, 1024,    0,  7168, 1, 1 },
        { "all cells of a chat, 32K",                 128, 24, 8, 32768, 1024,    0, 31744, 1, 1 },
        { "all cells of one of 2 chats",              128, 24, 8, 16384, 1024,    0,  6912, 2, 1 },
        { "banded: window ring, one chat",            128, 24, 8,  5120, 1024, 1024,  8192, 1, 2 },
        { "banded: window ring, wrapped",             128, 24, 8,  5120, 1024, 1024, 10600, 1, 2 },
        { "banded: window ring, 8 queries",           128, 24, 8,  5120,    8, 1024, 10300, 1, 2 },
        { "banded: window ring, 9 queries",           128, 24, 8,  5120,    9, 1024, 10300, 1, 2 },
        { "banded: window ring, 32 queries",          128, 24, 8,  5120,   32, 1024, 10300, 1, 2 },
        { "banded: window ring, 33 queries",          128, 24, 8,  5120,   33, 1024, 10300, 1, 2 },
        { "banded: window ring, 43 queries",          128, 24, 8,  5120,   43, 1024, 10300, 1, 2 },
        { "banded: all cells of a chat, 8K",          128, 24, 8,  8192, 1024,    0,  7168, 1, 2 },
        { "banded: all cells of a chat, 32K",         128, 24, 8, 32768, 1024,    0, 31744, 1, 2 },
        { "banded: all cells of one of 2 chats",      128, 24, 8, 16384, 1024,    0,  6912, 2, 2 },
        { "head 256, ring of 4 slots, wrapped",       256, 16, 8,  5376, 1120, 1024, 10900, 1, 0 },
        { "head 256, ring of 4 slots, 3 chats",       256, 16, 8,  5376,  512, 1024,  9000, 3, 0 },
        { "head 256, ring of 4 slots, 40 queries",    256, 16, 8,  5376,   40, 1024, 10740, 1, 0 },
        { "head 256, all cells of one of 2 chats",    256, 16, 8, 16384, 1024,    0,  6912, 2, 0 },
        { "head 128, 16 query heads per K/V head",    128, 32, 2,  2560,  512, 2048, 11000, 1, 0 },
        // steps of a few tokens (one word, drafts): GGML_HIP_FA_STEP_SKIP=1 leaves out the tiles that all queries mask, same bits
        { "step of 1, ring of 4 slots",               128, 24, 8,  5120,    1, 1024, 10300, 1, 1 },
        { "step of 2, ring of 4 slots",               128, 24, 8,  5120,    2, 1024, 10300, 1, 1 },
        { "step of 3, ring of 4 slots",               128, 24, 8,  5120,    3, 1024,  9000, 1, 1 },
        { "step of 3, ring of 4 slots, wrapped",      128, 24, 8,  5120,    3, 1024, 10600, 1, 1 },
        { "step of 3, window ends at a tile",         128, 24, 8,  5120,    3, 1024, 10237, 1, 1 },
        { "step of 4, ring of 4 slots, 3 chats",      128, 24, 8,  5120,    4, 1024,  9000, 3, 1 },
        { "step of 3, ring of 2 slots",               128, 24, 8,  2560,    3, 1024,  7000, 1, 1 },
        { "step of 3, all cells of a chat, 8K",       128, 24, 8,  8192,    3,    0,  8189, 1, 1 },
        { "step of 3, one of 2 chats, 8K",            128, 24, 8,  8192,    3,    0,  3581, 2, 1 },
        { "step of 3, cells not full",                128, 24, 8,  5120,    3, 1024,   700, 1, 1 },
        { "head 256, step of 1, ring of 4 slots",     256, 16, 8,  5376,    1, 1024, 10900, 1, 0 },
        { "head 256, step of 2, ring of 4 slots",     256, 16, 8,  5376,    2, 1024, 10900, 1, 0 },
        { "head 256, step of 3, ring of 4 slots",     256, 16, 8,  5376,    3, 1024,  9000, 1, 0 },
        { "head 256, step of 3, wrapped",             256, 16, 8,  5376,    3, 1024, 11100, 1, 0 },
        { "head 256, step of 4, 3 chats",             256, 16, 8,  5376,    4, 1024,  9000, 3, 0 },
        { "head 256, step of 3, 8 queries per K/V",   256,  8, 1,  5376,    3, 1024,  9000, 1, 0 },
        { "head 256, step of 3, 4 queries per K/V",   256, 16, 4,  5376,    3, 1024,  9000, 1, 0 },
        { "head 256, step of 3, all cells, 8K",       256, 16, 8,  8192,    3,    0,  8189, 1, 0 },
    };

    FILE * f = out_path.empty() ? nullptr : fopen(out_path.c_str(), "wb");
    GGML_ASSERT(out_path.empty() || f);
    int n_run  = 0;
    int n_fail = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (device.empty() ? ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU : device != ggml_backend_dev_name(dev)) {
            continue; // the CPU only when it is asked for: slow
        }
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        if (!backend) {
            continue;
        }
        for (const test_case & tc : cases) {
            double error = 0.0, error_row = 0.0;
            uint64_t bits = 0;
            if (!run(backend.get(), tc, f, error, error_row, bits)) {
                printf("%s: %-42s not supported\n", ggml_backend_dev_name(dev), tc.name);
                continue;
            }
            const bool ok = error <= max_error(tc);
            printf("%s: %-42s error %.3e, worst query and head %.3e, bits %016llx%s\n", ggml_backend_dev_name(dev), tc.name, error, error_row, (unsigned long long) bits, ok ? "" : " FAIL");
            fflush(stdout);
            n_run++;
            n_fail += !ok;
        }
    }
    if (f) {
        fclose(f);
    }
    printf("%d run, %d failed\n", n_run, n_fail);
    return n_fail ? 1 : 0;
}
