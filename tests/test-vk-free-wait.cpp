// SPDX-License-Identifier: AGPL-3.0-only
//
// GGML_VK_FREE_WAIT_MS: on a discrete AMD card under Linux a big new buffer waits until the driver counts the memory of the last big
// free. Needs such a card with the Vulkan backend and fills it for some seconds, so it is not registered in ctest.
// The card is filled up to 700 MiB, then a buffer of 256 MiB is freed and made again ten times. The backend must say each time that it
// has waited, and never with GGML_VK_FREE_WAIT_MS=0.
//
// usage: test-vk-free-wait    and    GGML_VK_FREE_WAIT_MS=0 test-vk-free-wait

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_waits = 0;

static void on_log(ggml_log_level, const char * text, void *) {
    g_waits += strstr(text, "(GGML_VK_FREE_WAIT_MS)") != nullptr;
}

int main() {
    constexpr size_t MIB = 1024*1024;
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && dev == nullptr; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(d)), "Vulkan") == 0) {
            dev = d;
        }
    }
    if (dev == nullptr) {
        printf("no Vulkan card, skipped\n");
        return 0;
    }
    ggml_log_set(on_log, nullptr);
    ggml_backend_t             backend = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_buffer_type_t buft    = ggml_backend_dev_buffer_type(dev);
    std::vector<ggml_backend_buffer_t> fill;
    size_t free = 0, total = 0;
    for (ggml_backend_dev_memory(dev, &free, &total); free > 700*MIB && fill.size() < 512; ggml_backend_dev_memory(dev, &free, &total)) {
        const size_t         size = free - 700*MIB > 512*MIB ? 512*MIB : free - 700*MIB;
        ggml_backend_buffer_t b   = ggml_backend_buft_alloc_buffer(buft, size);
        if (b == nullptr) {
            break;
        }
        ggml_backend_buffer_clear(b, 0); // the driver only counts what was used
        fill.push_back(b);
        if (size < 16*MIB) {
            break;
        }
    }
    ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(buft, 256*MIB);
    g_waits = 0;
    int n_bad = b == nullptr;
    for (int i = 0; i < 10 && b != nullptr; ++i) {
        ggml_backend_buffer_clear(b, 0);
        ggml_backend_buffer_free(b);
        b = ggml_backend_buft_alloc_buffer(buft, 256*MIB);
        n_bad += b == nullptr;
    }
    const char * env  = getenv("GGML_VK_FREE_WAIT_MS");
    const bool   off  = env != nullptr && *env != '\0' && atoi(env) <= 0;
    printf("%s, %zu MiB free: 10 buffers made again, %d waits, %d not made\n", ggml_backend_dev_description(dev), free/MIB, g_waits, n_bad);
    ggml_backend_buffer_free(b);
    for (ggml_backend_buffer_t x : fill) {
        ggml_backend_buffer_free(x);
    }
    ggml_backend_free(backend);
    const bool ok = n_bad == 0 && (off ? g_waits == 0 : g_waits == 10);
    printf(ok ? "OK\n" : "FAIL\n");
    return ok ? 0 : 1;
}
