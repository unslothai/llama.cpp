// SPDX-License-Identifier: AGPL-3.0-only
// src/llama-kv-lend-step.h: a lent KV has room for the start of a reply before the prompt is read.
#include "../src/llama-kv-lend-step.h"

#include <cstdio>

static int fails = 0, checks = 0;

static void expect(bool ok, const char * what, unsigned long long at = 0) {
    checks++;
    if (!ok) {
        fprintf(stderr, "FAIL: %s (%llu)\n", what, at);
        fails++;
    }
}

int main() {
    constexpr size_t mib = 1u << 20, full = 5708*mib;
    expect(llama_kv_lend_rebuild_first(full, full, 5710*mib) == 4281*mib, "same short cache: ordinary retry");
    expect(llama_kv_lend_rebuild_first(full, full, full - mib) == 4281*mib, "the reported free memory is clipped");
    expect(llama_kv_lend_rebuild_first(full, full, full + 128*mib) == full, "room may have come back");
    expect(llama_kv_lend_rebuild_first(full, 0, full) == full, "off or no refusal");
    expect(llama_kv_lend_rebuild_first(full, full-1, full) == full, "different cache");
    expect(llama_kv_lend_rebuild_first(full, full, 0) == full, "missing reading");
    expect(llama_kv_lend_rebuild_first(full, full, SIZE_MAX) == full, "no device");
    expect(llama_kv_lend_rebuild_first(64*mib, 64*mib, mib) == 64*mib, "never skip to zero");
    const uint32_t step = 8192, room = step/32;
    expect(llama_kv_lend_reply_room(step, nullptr) == room, "on by default");
    expect(llama_kv_lend_reply_room(step, "1024") == 1024, "as many cells as asked for");
    expect(llama_kv_lend_reply_room(step, "99999") == step/8, "at most the room that a growth adds");
    expect(llama_kv_lend_reply_room(step, "-1") == 0, "never below 0");
    expect(llama_kv_lend_reply_room(step, "0") == 0, "0 turns it off");

    // the measured case: 8192 tokens in 8192 cells grew at the first drafts of the reply
    expect(!llama_kv_lend_grow_first(8192, 0, 8192), "before: the prompt does not grow the KV");
    expect( llama_kv_lend_grow_first(8192, room, 8192), "now it does");
    expect(llama_kv_lend_step_for(8193, step, room, 8192) == 16384, "to the next step");
    // measured with 1024 cells of room: the KV grew from 16384 cells to 24576 and back with every prompt of this length
    expect(!llama_kv_lend_grow_first(15715, room, 16384), "a short reply fits behind the prompt");
    expect(!llama_kv_lend_grow_first(300, room, 8192), "a short chat stays as it is");
    // measured: 7900 tokens and a reply of 300 grew the KV in the reply; 1024 cells of room move the growth before the prompt
    expect(!llama_kv_lend_grow_first(7900, room, 8192) && llama_kv_lend_grow_first(7900, 1024, 8192), "a longer reply needs more room");

    for (const uint32_t r : { 0u, room, step/8 }) {
        for (uint64_t n_init : { 4096ull, 8192ull, 9216ull }) {
            uint64_t last = 0;
            for (uint64_t need = 1; need < 70000; need += 7) {
                const uint64_t n = llama_kv_lend_step_for(need, step, r, n_init);
                expect(n >= need + r, "holds the cells and the room", need);
                expect(n >= last, "never fewer cells for more tokens", need);
                // the way back stops at a size that the same prompt does not make larger again
                expect(!llama_kv_lend_grow_first(need, r, n), "no growth right after the way back", need);
                if (r == 0) {
                    expect(n == (need <= n_init ? n_init : std::max<uint64_t>(n_init, (need + step/8 + step - 1)/step*step)), "off: as before", need);
                }
                last = n;
            }
        }
    }
    printf("test-kv-lend-step: %d checks, %d failed\n", checks, fails);
    return fails != 0;
}
