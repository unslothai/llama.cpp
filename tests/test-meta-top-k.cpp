#include "ggml-cpp.h"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <vector>

static ggml_backend_meta_split_state split(const ggml_tensor * t, void *) {
    return { GGML_BACKEND_SPLIT_AXIS_1, {t->ne[1]/2, t->ne[1] - t->ne[1]/2}, {1}, 1 };
}

static void check(ggml_backend_t backend, int vocab, int rows, int k) {
    auto * buft = ggml_backend_get_default_buffer_type(backend);
    ggml_context_ptr ctx(ggml_init({ 2*1024*1024, nullptr, true }));
    auto * weight = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 1, vocab);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
    std::vector<float> data(vocab);
    for (int i = 0; i < vocab; ++i) {
        data[i] = float((i*37) % vocab) - vocab/2;
    }
    ggml_backend_tensor_set(weight, data.data(), 0, data.size()*sizeof(float));
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 1, rows);
    ggml_set_input(x);
    auto * logits = ggml_mul_mat(ctx.get(), weight, x);
    ggml_tensor * ids;
    ggml_tensor * scores;
    GGML_ASSERT(ggml_backend_meta_top_k(ctx.get(), weight, logits, k, &ids, &scores));
    ggml_set_output(ids);
    ggml_set_output(scores);
    auto * graph = ggml_new_graph_custom(ctx.get(), 128, false);
    ggml_build_forward_expand(graph, ids);
    ggml_build_forward_expand(graph, scores);
    ggml_gallocr_ptr alloc(ggml_gallocr_new(buft));
    GGML_ASSERT(ggml_gallocr_alloc_graph(alloc.get(), graph));
    std::vector<float> in(rows), values(rows*k);
    std::vector<int> out(rows*k), expected(vocab);
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < rows; ++i) {
            in[i] = (i+pass)%2 ? 1.0f : -1.0f;
        }
        ggml_backend_tensor_set(x, in.data(), 0, in.size()*sizeof(float));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(ids, out.data(), 0, out.size()*sizeof(int));
        ggml_backend_tensor_get(scores, values.data(), 0, values.size()*sizeof(float));
        for (int i = 0; i < rows; ++i) {
            std::iota(expected.begin(), expected.end(), 0);
            std::partial_sort(expected.begin(), expected.begin()+k, expected.end(),
                    [&](int a, int b) { return data[a]*in[i] > data[b]*in[i]; });
            // GGML_OP_TOP_K makes no ordering guarantee. Check pairs before sorting IDs.
            for (int j = 0; j < k; ++j) {
                const int id = out[i*k+j];
                GGML_ASSERT(id >= 0 && id < vocab);
                GGML_ASSERT(values[i*k+j] == data[id]*in[i]);
            }
            auto begin = out.begin() + i*k;
            std::sort(begin, begin + k);
            std::sort(expected.begin(), expected.begin() + k);
            GGML_ASSERT(std::equal(begin, begin + k, expected.begin()));
        }
    }
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    auto * cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devices[] = { cpu, cpu };
    if (argc == 3) {
        devices[0] = ggml_backend_dev_by_name(argv[1]);
        devices[1] = ggml_backend_dev_by_name(argv[2]);
    }
    GGML_ASSERT(devices[0] && devices[1]);
    ggml_backend_ptr backend(ggml_backend_dev_init(ggml_backend_meta_device(devices, 2, split, nullptr), nullptr));
    GGML_ASSERT(backend);
    check(backend.get(), 128, 1, 1);
    check(backend.get(), 128, 16, 8);
    check(backend.get(), 129, 16, 8);
    check(backend.get(), 202048, 16, 16);
    puts("Distributed top-k passed");
}
