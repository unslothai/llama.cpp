// Alternate retained graphs with independent allocators and a shared cache.
#include "ggml-cpp.h"

#include <array>
#include <cstdio>

static ggml_backend_meta_split_state mirrored(const ggml_tensor *, void *) {
    return { GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1 };
}

int main() {
    ggml_backend_load_all();
    auto * cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu);
    ggml_backend_dev_t devices[] = { cpu, cpu };
    ggml_backend_ptr backend(ggml_backend_dev_init(ggml_backend_meta_device(devices, 2, mirrored, nullptr), nullptr));
    GGML_ASSERT(backend);
    auto * buft = ggml_backend_get_default_buffer_type(backend.get());
    ggml_context_ptr ctx(ggml_init({ 2*1024*1024, nullptr, true }));
    auto * cache = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
    const float values[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    ggml_backend_tensor_set(cache, values, 0, sizeof(values));

    std::array<ggml_gallocr_ptr, 2> alloc;
    ggml_cgraph * graphs[2];
    ggml_tensor * outputs[2];
    for (int step = 0; step < 8; ++step) {
        const int i = step % 2;
        if (step < 2) {
            alloc[i].reset(ggml_gallocr_new(buft));
            auto * view = ggml_view_1d(ctx.get(), cache, 4, i*4*sizeof(float));
            outputs[i] = ggml_scale(ctx.get(), view, 2.0f);
            graphs[i] = ggml_new_graph_custom(ctx.get(), 32, false);
            ggml_build_forward_expand(graphs[i], outputs[i]);
            GGML_ASSERT(ggml_gallocr_alloc_graph(alloc[i].get(), graphs[i]));
        }
        GGML_ASSERT(ggml_backend_graph_compute(backend.get(), graphs[i]) == GGML_STATUS_SUCCESS);
        float result[4];
        ggml_backend_tensor_get(outputs[i], result, 0, sizeof(result));
        for (int k = 0; k < 4; ++k) {
            GGML_ASSERT(result[k] == 2*values[4*i+k]);
        }
    }
    puts("Alternating meta graphs passed");
}
