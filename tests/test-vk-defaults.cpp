// SPDX-License-Identifier: AGPL-3.0-only
// Defaults of the Vulkan backend that depend on the vendor of the card. No GPU needed.
#include "../ggml/src/ggml-vulkan/ggml-vulkan-defaults.h"

#include <cstdio>

int main() {
    const uint32_t amd = 0x1002, others[] = { 0x10de /* NVIDIA */, 0x8086 /* Intel */, 0x106b /* Apple */, 0x5143 /* Qualcomm */, 0x10005 /* Mesa */, 0 };
    int n_fail = 0;
    const auto check = [&](uint32_t vendor, const char * env, bool want) {
        if (ggml_vk_argmax_topk_on(vendor, env) != want) {
            fprintf(stderr, "FAILED: vendor 0x%x, GGML_VK_ARGMAX_TOPK %s, expected %s\n", vendor, env ? env : "unset", want ? "on" : "off");
            n_fail++;
        }
    };
    check(amd, nullptr, true);
    check(amd, "",      true);
    check(amd, "0",     false);
    check(amd, "1",     true);
    for (uint32_t vendor : others) {
        check(vendor, nullptr, false);
        check(vendor, "",      false);
        check(vendor, "0",     false);
        check(vendor, "1",     true);
    }
    printf("%s\n", n_fail ? "FAILED" : "OK");
    return n_fail != 0;
}
