// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstdint>
#include <cstdlib>

// Defaults that depend on the vendor of the card. No Vulkan types here, tests/test-vk-defaults.cpp reads them without a GPU.

// ARGMAX of few wide rows as a TOP_K tournament, and TOP_K with k = 1 compares floats. Measured on AMD cards only (RDNA2, RDNA4).
// GGML_VK_ARGMAX_TOPK: 0 = off, 1 = on, for every vendor.
static inline bool ggml_vk_argmax_topk_on(uint32_t vendor_id, const char * env) {
    return env != nullptr && env[0] != '\0' ? atoi(env) != 0 : vendor_id == 0x1002;
}
