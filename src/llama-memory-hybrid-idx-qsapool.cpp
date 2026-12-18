// SPDX-License-Identifier: AGPL-3.0-only
//
// pin-kvu-fast-qsapool: the QSA k-pool list of a unified cache is sized for the sequences that can hold state at once.
//
// The pooled key list of the qwen4exp indexer is reserved for kv_size/kpool pools per sequence, n_seq_max sequences (a cell
// shared by several sequences is pooled once per sequence). With the recurrent state rows limited to R sequences
// (--kv-resident-seqs, pin-kvu-fast-rsrows) at most R sequences hold state, so the list is reserved for R: one user at
// -kvu -np N --kv-resident-seqs 1 gets the compute buffer of -np 1. A batch that still needs more pools (an n_cmpl family
// sharing one state row across more sequences) only makes ggml-alloc grow the buffer at that decode.
// LLAMA_KVU_QSAPOOL=0 keeps n_seq_max.

#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include "llama-impl.h"

#include <cstdlib>
#include <cstring>

uint32_t llama_kvu_qsa_pool_seqs(const llama_memory_i * mem, uint32_t n_seq_max) {
    static const bool enabled = [] {
        const char * s = getenv("LLAMA_KVU_QSAPOOL");
        return !(s && strcmp(s, "0") == 0);
    }();

    if (!enabled) {
        return n_seq_max;
    }

    return llama_kvu_rs_reserve_seqs(mem, n_seq_max);
}
