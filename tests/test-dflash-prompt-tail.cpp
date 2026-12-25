// SPDX-License-Identifier: AGPL-3.0-only
// LLAMA_DFLASH_PROMPT_TAIL: the prompt tokens a windowed DFlash drafter reads must cover every position a draft can look back to,
// for the prompt itself and for a restart at the checkpoints before its end. No model needed.
#include "../common/dflash-prompt-tail.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <initializer_list>

int main() {
    // a layer without a window, or no window at all: everything is read
    assert(common_dflash_prompt_keep(1025, 3, 2, 516) == 0);
    assert(common_dflash_prompt_keep(0,    5, 0, 516) == 0);
    assert(common_dflash_prompt_keep(1,    5, 5, 516) == 0);
    assert(common_dflash_prompt_first(31000, 0) == 0);

    // the end is not known, or the prompt is short: everything is read
    assert(common_dflash_prompt_first(-1,   2563) == 0);
    assert(common_dflash_prompt_first(2563, 2563) == 0);
    assert(common_dflash_prompt_first(2564, 2563) == 1);

    // Muse-Glimmer with n_ubatch 512
    assert(common_dflash_prompt_keep(2048, 5, 5, 516) == 2563);

    int64_t n_checked = 0;
    for (int32_t n_swa : { 2, 8, 64 }) {
        for (int32_t n_rollback : { 0, 4, 20 }) {
            const int32_t keep = common_dflash_prompt_keep(n_swa, 2, 2, n_rollback);
            for (llama_pos n = 1; n < 300; ++n) {
                const llama_pos first = common_dflash_prompt_first(n, keep);
                assert(first >= 0 && first < n);
                // the last prompt token is always read, and not more than needed
                assert(n - first <= keep);
                for (int32_t back = 0; back <= n_rollback && back < n; ++back) {
                    const llama_pos q = n - back; // the first draft position after stepping back
                    for (llama_pos p = 0; p < q; ++p) {
                        const bool visible = q - p < n_swa; // llama_hparams::is_masked_swa, LLAMA_SWA_TYPE_STANDARD
                        assert(!visible || p >= first);
                        ++n_checked;
                    }
                }
            }
        }
    }
    printf("test-dflash-prompt-tail: OK, %lld positions\n", (long long) n_checked);
    return 0;
}
