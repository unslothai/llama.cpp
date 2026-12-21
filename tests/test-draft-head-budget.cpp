// SPDX-License-Identifier: AGPL-3.0-only
// The free-memory decision for the restricted MTP draft head copy (src/llama-draft-head-budget.h), on the numbers of a
// 24 GB RX 7900 XTX running Qwen3.8-27B UD-Q4_K_XL with MTP at -c 100000 (aborted with out of memory under the flat 512 MiB check).

#include "../src/llama-draft-head-budget.h"

#include <cstdio>
#include <cstdlib>

static int n_fail = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); n_fail++; } } while (0)

static constexpr int64_t MiB = 1ll << 20;

// Qwen3.8-27B: n_embd 5120, n_ff 17408, largest layer weight 17408 x 5120; restricted head 98304 rows of a 5120-wide Q6_K row
static llama_draft_head_budget q38_27b_rocm(int64_t free_mib) {
    llama_draft_head_budget b;
    b.free        = free_mib * MiB;
    b.total       = 24560 * MiB;
    b.head        = 98304ll * (5120 / 256 * 210) + 98304ll * 8; // 393.8 MiB
    b.n_ubatch    = 512;
    b.n_embd      = 5120;
    b.n_ff        = 17408;
    b.max_w_elems = 17408ll * 5120;
    return b;
}

int main() {
    // the head is ~394 MiB
    CHECK(q38_27b_rocm(0).head > 393 * MiB && q38_27b_rocm(0).head < 395 * MiB);

    // priced reserve: draft compute at n_ubatch ~162 MiB, two contexts of ubatch scratch ~408 MiB, runtime 512 MiB
    {
        const auto p = llama_draft_head_decide(q38_27b_rocm(950));
        CHECK(p.draft_compute > 155 * MiB && p.draft_compute < 170 * MiB);
        CHECK(p.scratch > 400 * MiB && p.scratch < 415 * MiB);
        // the card used 1010 MiB after the check at its peak without the copy: the reserve covers it
        CHECK(p.reserve > 1010 * MiB && p.reserve < 1100 * MiB);
        // the issue: 1076 MiB free when the head is made at -c 100000 -> the copy would leave less than the run needs
        CHECK(!p.keep);
        CHECK(!llama_draft_head_decide(q38_27b_rocm(1076)).keep);
        // the copy needs 394 MiB on top of the 1010 MiB the run used: anything under 1404 MiB free must drop it
        CHECK(!llama_draft_head_decide(q38_27b_rocm(1404)).keep);
    }
    // the same card with a smaller context (-c 32768: 5612 MiB free at the check) or Studio's default launch (q8_0 KV at
    // -c 130304: 2380 MiB free): the head stays
    CHECK(llama_draft_head_decide(q38_27b_rocm(5612)).keep);
    CHECK(llama_draft_head_decide(q38_27b_rocm(2380)).keep);

    // a larger n_ubatch prices more: -ub 2048 with 2000 MiB free drops the copy that -ub 512 keeps
    {
        CHECK(llama_draft_head_decide(q38_27b_rocm(2000)).keep);
        auto b = q38_27b_rocm(2000);
        b.n_ubatch = 2048;
        const auto p = llama_draft_head_decide(b);
        CHECK(p.draft_compute > 600 * MiB);
        CHECK(!p.keep);
    }

    // CUDA (MMQ for every quantized batch): no whole-weight dequantization in the price
    {
        auto b = q38_27b_rocm(1300);
        b.dequant_scratch = false;
        const auto p = llama_draft_head_decide(b);
        CHECK(p.scratch < 100 * MiB);
        CHECK(!llama_draft_head_decide(q38_27b_rocm(1300)).keep);
        CHECK(p.keep);
    }

    // LLAMA_MTP_DRAFT_HEAD_PRICED=0: the flat 512 MiB check of before, which kept the head in the issue
    {
        auto b = q38_27b_rocm(950);
        b.priced = false;
        const auto p = llama_draft_head_decide(b);
        CHECK(p.reserve == 512 * MiB);
        CHECK(p.keep);
        b.free = 900 * MiB;
        CHECK(!llama_draft_head_decide(b).keep);
    }

    // LLAMA_MTP_DRAFT_HEAD_MIN_FREE_MIB=0: no check at all
    {
        auto b = q38_27b_rocm(400);
        b.min_free = 0;
        CHECK(llama_draft_head_decide(b).keep);
    }

    // LLAMA_MTP_DRAFT_HEAD_RESERVE_MIB replaces the estimate, never below the min-free floor
    {
        auto b = q38_27b_rocm(950);
        b.reserve_over = 200 * MiB;
        auto p = llama_draft_head_decide(b);
        CHECK(p.reserve == 512 * MiB);
        CHECK(p.keep);
        b.reserve_over = 2048 * MiB;
        p = llama_draft_head_decide(b);
        CHECK(p.reserve == 2048 * MiB);
        CHECK(!p.keep);
    }

    // a device that reports no memory: no check
    {
        auto b = q38_27b_rocm(100);
        b.total = 0;
        CHECK(llama_draft_head_decide(b).keep);
    }

    if (n_fail == 0) {
        printf("test-draft-head-budget: OK\n");
    }
    return n_fail == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
