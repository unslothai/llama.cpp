// SPDX-License-Identifier: AGPL-3.0-only
// The process's shader file and kernel builder, see ggml-vulkan-kernels.h.
#include "ggml-vulkan-kernels.h"
#include "ggml-vulkan-shaderc.h"
#include "ggml-vulkan-common.h"

using namespace ggml_vk_kernels;

// Everything the SPIR-V depends on beside the text of a shader: the build and its GLSL sources
static uint64_t ggml_vk_shader_file_key() {
    uint64_t key = hash(std::string(ggml_version()) + "/" + ggml_commit());
#ifdef GGML_VULKAN_SHADER_DEBUG_INFO
    key = hash(std::string("debug info"), key);
#endif
    ggml_vk_compile_shader_variant(0, nullptr, false, nullptr, 0, 0,
        [](void * user, const uint32_t * words, size_t count, const char *) {
            uint64_t & key = *static_cast<uint64_t *>(user);
            key = hash(words, count*sizeof(uint32_t), key);
        }, &key);
    return key;
}

// Neither is ever freed: a thread that outlives the static objects of the process would still use them.
static shader_file & ggml_vk_shader_file() {
    static shader_file * f = [] {
        const settings s = get_settings();
        auto * res = new shader_file(s, s.dir.empty() ? 0 : ggml_vk_shader_file_key());
        if (res->enabled()) {
            GGML_LOG_INFO("ggml_vulkan: %zu shaders from the last start (GGML_VK_KERNEL_CACHE=0 off)\n", res->n_from_file());
        }
        return res;
    }();
    return *f;
}

static builder & ggml_vk_builder() {
    static builder * b = [] {
        const char * env = getenv("GGML_VK_PREPARE_KERNELS");
        const int n_cpu = (int) std::thread::hardware_concurrency();
        const int n     = env != nullptr ? atoi(env) : std::max(1, std::min(n_cpu/4, 8));
        return new builder((size_t) std::max(0, std::min(n, 64)));
    }();
    return *b;
}

bool ggml_vk_shader_file_find(const std::string & text, std::vector<uint32_t> & spirv) {
    return ggml_vk_shader_file().find(text, spirv);
}

void ggml_vk_shader_file_add(const std::string & text, const std::vector<uint32_t> & spirv) {
    ggml_vk_shader_file().add(text, spirv);
}

bool ggml_vk_prepare_enabled(const vk_device & device) {
    // phones have few cores and slow compilers
    return ggml_vk_builder().enabled() &&
        (device->vendor_id == VK_VENDOR_ID_AMD || device->vendor_id == VK_VENDOR_ID_INTEL || device->vendor_id == VK_VENDOR_ID_NVIDIA);
}

void ggml_vk_prepare(int group, int rank, std::function<void()> job) {
    ggml_vk_builder().add(group, rank, [job = std::move(job)] {
        try {
            job();
        } catch (const std::exception & e) {
            GGML_LOG_DEBUG("ggml_vulkan: kernel not built ahead: %s\n", e.what()); // the step that needs it builds it
        }
    });
}

void ggml_vk_prepare_hurry(int group) {
    ggml_vk_builder().hurry(group);
}

void ggml_vk_kernels_begin() {
    ggml_vk_shader_file().begin();
    ggml_vk_builder().begin();
    // the process ends without freeing its contexts: end the threads before the static objects they use
    static struct guard {
        ~guard() {
            ggml_vk_builder().at_exit();
            ggml_vk_shader_file().at_exit();
        }
    } g;
}

void ggml_vk_kernels_end() {
    ggml_vk_builder().end();
    ggml_vk_shader_file().end(); // writes the shaders of the last jobs too
}
