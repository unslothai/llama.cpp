// SPDX-License-Identifier: AGPL-3.0-only AND MIT
// Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). Upstream code: MIT, the ggml authors.
#pragma once

#include "llama.h"
#include "ggml-cpp.h"

#include "llama-arch.h"
#include "llama-cparams.h"

#include <array>
#include <vector>
#include <set>
#include <bitset>
#include <memory>
#include <unordered_map>
#include <unordered_set>

// keep this struct lightweight
struct llama_ubatch {
    bool equal_seqs() const {
        return b_equal_seqs != 0;
    }

    // typical for M-RoPE cases:
    //   0 - sequential position of the tokens/embeddings in the sequence
    //   1 - y position in the image
    //   2 - x position in the image
    //   3 - other
    bool is_pos_2d() const {
        // TODO @ngxson : we may need to check for model arch when more models use >1 positions
        return n_pos >= 3;
    }

    // mixed: type picks token or embd per row, pos has n_pos sections for all rows
    bool is_mixed() const {
        return type != nullptr;
    }

    bool has_embd() const {
        return embd || (data && data->embd_tensor);
    }

    void set_input_embd(ggml_tensor * dst) const;

    uint32_t b_equal_seqs; // note: this is a boolean, but we use an int32_t for alignment
                           //       otherwise address sanitizer complains
    // TODO: whole_seqs for embeddings?

    uint32_t n_tokens;     // total tokens (n_seq_tokens * n_seqs)
    uint32_t n_seq_tokens; // tokens per sequence set
    uint32_t n_seqs;       // sequence sets in the ubatch
    uint32_t n_seqs_unq;   // unique sequence ids in the ubatch
    uint32_t n_pos;        // number of position inputs for each token/embedding

    // seq_id_unq: unique sequence ids in the ubatch
    // seq_idx:    indices of the unique sequence ids in the ubatch in [0, n_seqs_unq)
    //             used for extracting sequence pooled embeddings

    //                          // size                     | idx | val
    llama_token  *  token;      // [n_tokens]               | i   | id, token
    float        *  embd;       // [n_embd, n_tokens]       | i   | embd
    float        *  embd_state; // [n_embd_state, n_tokens] | i   | hidden state carried over from a previous stage (e.g. MTP)
    int32_t      *  embd_row;   // [n_tokens]               | i   | embd is this row of ctx_other's layer input device buffer
    llama_pos    *  pos;        // [n_tokens*n_pos]         | i   | pos
    int32_t      *  n_seq_id;   // [n_tokens]         | i   | -
    llama_seq_id ** seq_id;     // [n_tokens]         | s   | s0, s1, seq_id
    llama_seq_id *  seq_id_unq; // [n_seqs_unq]       | s   | seq_id
    int32_t      *  seq_idx;    // [LLAMA_MAX_SEQ]    | -   | seq_idx
    int8_t       *  output;     // [n_tokens]         | i   | -
    int8_t       *  type;       // [n_tokens]         | i   | -     (mixed ubatch only, 0 - token, 1 - embd)
    int32_t      *  span;       // [n_tokens], NULL if no entry has one, see llama_batch_ext_set_pool_span()
    int32_t      *  span_type;  // [n_tokens], NULL if no entry has a span
    int32_t      *  attn_scope; // [n_tokens], NULL if no entry has one, see llama_batch_ext_set_attn_scope()
    int32_t      *  tree_parent; // [n_tokens], NULL if no entry has one, ubatch index of the parent (-1: root), see llama_batch_ext_set_tree_parent()

    struct data_t {
        const ggml_tensor * embd_tensor = nullptr;
        std::vector<llama_token>    token;
        std::vector<float>          embd;
        std::vector<float>          embd_state;
        std::vector<int32_t>        embd_row;
        std::vector<int32_t>        embd_state_row; // the state is this row of ctx_state_src's h_nextn device buffer, empty if none
        std::vector<llama_pos>      pos;
        std::vector<int32_t>        n_seq_id;
        std::vector<llama_seq_id *> seq_id;      // these point into the seq_id_data below
        std::vector<llama_seq_id>   seq_id_unq;
        std::vector<int32_t>        seq_idx;
        std::vector<int8_t>         output;
        std::vector<int8_t>         type;
        std::vector<int32_t>        batch_idxs;  // original batch index for each token
        std::vector<int32_t>        span;
        std::vector<int32_t>        span_type;
        std::vector<int32_t>        attn_scope;
        std::vector<int32_t>        tree_parent;

        std::vector<llama_seq_id> seq_id_data;
    };

    // the llama_ubatch pointers above point to this data if set. otherwise - point to external non-owning data
    std::shared_ptr<data_t> data;
};

// a span of a ubatch, see llama_batch_ext_set_pool_span()
struct llama_ubatch_span {
    int32_t id;
    int32_t type;  // see llama_pool_span_type
    int32_t start; // [start, end) in ubatch token indices
    int32_t end;
};

// the spans of the ubatch, in the order of their first token
std::vector<llama_ubatch_span> llama_ubatch_get_spans(const llama_ubatch & ubatch);

// crash if a mixed ubatch reaches code that expects only tokens or only embd
#define ASSERT_EMBD_OR_TOKEN(ubatch) GGML_ASSERT(!(ubatch).is_mixed() && "mixed token/embd ubatch is not supported here")

struct llama_hparams;

// DFlash batches carry the fused target features at the encoder input width (n_embd_inp_enc size).
// Other batches carry token embeddings (n_embd_inp size).
size_t llama_batch_ext_select_n_embd_inp(llama_context_type ctx_type, llm_arch arch, const llama_hparams & hparams);

// MTP contexts also take the target model's hidden state (n_embd_nextn size), 0 = no state input
size_t llama_batch_ext_select_n_embd_state(llama_context_type ctx_type, const llama_hparams & hparams);

struct llama_batch_ext {
    const size_t n_tokens_max;     // max number of tokens that can be stored in the batch
    const size_t n_embd_inp;       // decoder embd row width
    const size_t n_embd_inp_enc;   // encoder embd row width (e.g. eagle3/dflash extracted features)
    const size_t n_embd_state;     // state embd row width, 0 if the context takes no state
    const llama_seq_id n_seq_max;  // max number of sequences
    llama_memory_i * mem;          // memory for position inference
    const llama_token n_vocab;     // max token ID that we accept
    const size_t n_pos_per_embd;

    // actual embd row width of this batch, set by the first set_token_embd()
    // must be either n_embd_inp or n_embd_inp_enc; encode/decode verify it against the graph input
    size_t n_embd = 0;

    struct token {
        llama_token  id = LLAMA_TOKEN_NULL;
        bool         has_embd = false;
        size_t       embd_off = 0; // index offset in the embd array
        bool         has_state = false; // whether state_off is set
        size_t       state_off = 0; // index offset in the state array
        int32_t      embd_row = -1; // row of ctx_other's layer input device buffer used as embd, -1 if none
        int32_t      state_row = -1; // row of ctx_state_src's h_nextn device buffer used as state, -1 if none
        bool         output = false; // TODO: have dedicated output flags
        int32_t      span = 0; // see llama_batch_ext_set_pool_span()
        int32_t      attn_scope = 0; // see llama_batch_ext_set_attn_scope()
        int32_t      tree_parent = -1; // see llama_batch_ext_set_tree_parent()
        std::unordered_set<llama_seq_id> seq_ids;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos = {0, 0, 0, 0};
    };
    std::vector<token> tokens;
    ggml_backend_dev_t embd_dev = nullptr;
    ggml_context_ptr embd_ctx;
    ggml_backend_buffer_ptr embd_buf;
    ggml_tensor * embd_tensor = nullptr;

    bool has_device_embd() const {
        return embd_tensor && ggml_backend_buffer_get_type(embd_buf.get()) != ggml_backend_cpu_buffer_type();
    }
    std::vector<float> embd;
    std::vector<float> state;
    std::unordered_map<int32_t, int32_t> span_types; // span id -> llama_pool_span_type, default if missing

    llama_batch_ext(llama_context * ctx);

    // build without a llama_context, used by tests
    llama_batch_ext(
            size_t n_tokens_max,
            size_t n_embd_inp,
            size_t n_embd_inp_enc,
            llama_seq_id n_seq_max,
            llama_memory_i * mem,
            llama_token n_vocab,
            size_t n_pos_per_embd);

    void clear();

    // add an entry with an undefined position
    // the caller must set it explicitly via set_token_pos()
    int32_t add_token(llama_seq_id seq_id);

    bool add_seq(int32_t idx, llama_seq_id seq_id);
    bool set_token_id(int32_t idx, llama_token id);
    bool set_token_embd(int32_t idx, llama_embd embd_in);
    bool set_token_state(int32_t idx, llama_embd state_in);
    bool set_token_embd_row(int32_t idx, int32_t row);
    bool set_token_state_row(int32_t idx, int32_t row);
    bool set_token_pos(int32_t idx, const llama_pos * pos_in);
    bool set_output(int32_t idx, bool output_last);
    bool set_span(int32_t idx, int32_t span);
    bool set_span_type(int32_t span, int32_t type);
    bool set_attn_scope(int32_t idx, int32_t scope);
    bool set_tree_parent(int32_t idx, int32_t parent);
};

// a helper for sanitizing, fulfilling and splitting a batch
class llama_batch_allocr {
public:
    llama_batch_allocr(uint32_t n_pos_per_embd, bool allow_mixed = false);

    // convert a llama_batch_ext to internal llama_batch and sanitize it
    bool init(
            const llama_batch_ext & batch_inp,
            const llama_vocab & vocab,
            bool output_all);

    const llama_batch & get_batch() const;

    uint32_t get_n_tokens()  const;
    uint32_t get_n_outputs() const;
    uint32_t get_n_used()    const;

    bool     has_spans()   const;
    uint32_t get_n_spans() const;

    // the array of output indices in the order they were encountered during the ubatch splitting
    std::vector<int32_t> & get_out_ids();

    // min/max positions of each sequence in the current ubatch
    llama_pos seq_pos_min(llama_seq_id seq_id) const;
    llama_pos seq_pos_max(llama_seq_id seq_id) const;

    // call once before splitting the batch to reset the internal state
    // n_seqs_max  = largest number of sequence sets in one ubatch of split_equal, 0 = no limit
    // n_rows_last = split_equal takes the sequence sets with 2 to n_rows_last tokens after all others, the shortest at the end, 0 = batch order
    void split_reset(uint32_t n_seqs_max = 0, uint32_t n_rows_last = 0);

    // batch indices at which the state of the batch's sequence is read inside the decode, as at a batch end (in-call
    // checkpoints): the DeepSeek-V4.1 prompt prune keeps the rows before each one like the rows before the batch end
    std::vector<int32_t> state_reads;

    // simple split, unknown number of sequence sets of unequal lengths
    llama_ubatch split_simple(uint32_t n_ubatch);

    // make ubatches of equal-length sequences sets
    // if sequential == true, the tokens in the ubatch will have increasing sequential sequence ids
    // n_keep_tail = minimum trailing tokens of a seq that must land in the same ubatch
    llama_ubatch split_equal(uint32_t n_ubatch, bool sequential, uint32_t n_keep_tail);

    // sequence-set-wise split - each ubatch contains a single sequence-set
    // TODO: extend to support multiple _full_ sequences in the ubatch
    llama_ubatch split_seq(uint32_t n_ubatch);

    // split a batch of one sequence set as if it had been submitted in pieces of n_stride tokens (0 = off); init() resets it.
    // The ubatches (n_keep_tail included) are those of the pieces, so a caller that grows n_batch to a multiple of the old one
    // keeps the old ubatch boundaries (common_fit_apply_lm_batch, LLAMA_MOE_LAYER_MAJOR_STRIDE). Other batches are not changed.
    void set_ubatch_stride(uint32_t n_stride) { ubatch_stride = n_stride; }
    uint32_t get_ubatch_stride() const { return ubatch_stride; }

    // split a batch of one sequence set as if it had been submitted in two pieces, [0, n_cut) and [n_cut, n_tokens)
    // (0 = off); init() resets it. The ubatches, n_keep_tail included, are those the two batches gave one by one, so a
    // caller that merges two batches into one decode keeps their ubatch boundaries and outputs bit-identical
    // (llama_set_ubatch_cut, LLAMA_SERVER_LM_TAIL_MERGE). Batches of several sequence sets are not changed.
    void     set_ubatch_cut(uint32_t n_cut) { ubatch_cut = n_cut; }
    // LLAMA_BATCH_CUTS_BALANCE: with n > 0 the first piece of the cut ends without a ubatch of fewer than n tokens after a
    // full one (its last two ubatches in halves instead), so the piece does not leave a layer-major group; 0 = the two-batch split
    void     set_ubatch_cut_min_piece(uint32_t n) { ubatch_cut_min_piece = n; }
    uint32_t get_ubatch_cut() const { return ubatch_cut; }

    // the batch index of the token of seq_id at position pos when the batch holds one sequence set and that token is
    // not its first one, else 0; passed is set when the batch holds seq_id at pos or later
    uint32_t find_cut(llama_seq_id seq_id, llama_pos pos, bool & passed) const;

    // a helper method for creating a well-defined ubatch of tokens
    // TODO: support embeddings if needed in the future
    llama_ubatch ubatch_reserve(uint32_t n_seq_tokens, uint32_t n_seqs);

    // forced ubatch boundaries (llama_set_batch_cuts): batch indices, strictly increasing, in (0, n_tokens)
    // every split sees the batch as ending at the next cut, so [0, c0), [c0, c1), ... split as separate batches would
    // the cuts last until the next init()
    void set_cuts(const std::vector<int32_t> & cuts);

    // the same boundaries wherever more than n_max sequences would come together, for a memory that cannot hold more at a time
    void set_seq_limit(uint32_t n_max);
    uint32_t n_seqs() const; // sequences of the batch

private:
    void clear();

    // with a cut: the n_ubatch and n_keep_tail that give the next ubatch of the first piece (false: the cut does not apply)
    bool cut_limit(uint32_t & n_ubatch, uint32_t & n_keep_tail) const;

    uint32_t ubatch_cut = 0;
    uint32_t ubatch_cut_min_piece = 0; // see set_ubatch_cut_min_piece()

    // create the next ubatch based on the provided batch indices (idxs) and the number of sequence sets (n_seqs)
    // return llama_ubatch.n_tokens == 0 if the entire batch was consumed
    llama_ubatch ubatch_add(const std::vector<int32_t> & idxs, uint32_t n_seqs, bool equal_seqs);

    // with a stride: the n_ubatch and n_keep_tail that give the ubatch of the current piece (false: the stride does not apply)
    bool stride_limit(uint32_t & n_ubatch, uint32_t & n_keep_tail) const;

    uint32_t ubatch_stride = 0;

    // for debugging, start with LLAMA_BATCH_DEBUG=2
    void ubatch_print(const llama_ubatch & ubatch, int debug);

    llama_batch batch;

    // only for debugging purposes
    const llama_vocab * vocab;

    // TODO: this is more of a temporary solution until we have a better way to handle multiple positions per token/embd
    //       ref: https://github.com/ggml-org/llama.cpp/issues/13694#issuecomment-2983871762
    const uint32_t n_pos_per_embd;

    const bool allow_mixed;

    uint32_t n_embd;
    uint32_t n_embd_state;
    uint32_t n_seq_max;
    uint32_t n_outputs;

    std::vector<llama_token>    token_vec;    // owned token IDs built from llama_batch_ext
    std::vector<float>          embd_vec;     // owned embeddings built from llama_batch_ext
    const ggml_tensor *         embd_tensor = nullptr;
    std::vector<int8_t>         is_embd_vec;  // mixed batch only (= 1 if embd, 0 if text token)
    std::vector<float>          state_vec;    // owned state embeddings built from llama_batch_ext, llama_batch has no slot for them
    std::vector<int32_t>        embd_row_vec; // owned embd rows built from llama_batch_ext, llama_batch has no slot for them
    std::vector<int32_t>        state_row_vec; // owned state rows built from llama_batch_ext, llama_batch has no slot for them
    std::vector<llama_seq_id>   seq_id_data;  // flat storage for seq_id pointers below

    std::vector<llama_pos>      pos;
    std::vector<int32_t>        n_seq_id;
    std::vector<llama_seq_id *> seq_id;
    std::vector<llama_seq_id>   seq_id_unq;
    std::vector<int32_t>        seq_idx;
    std::vector<int8_t>         output;
    std::vector<int32_t>        span;       // empty if no entry has one
    uint32_t                    n_spans = 0;
    std::vector<int32_t>        span_type;  // empty if no entry has a span
    std::vector<int32_t>        attn_scope;  // empty if no entry has one
    std::vector<int32_t>        tree_parent; // empty if no entry has one

    using pos_set_t = std::set<llama_pos>;
    using seq_cpl_t = std::vector<bool>;

    // helper flag to quickly determine if there are any coupled sequences in the batch
    bool has_cpl = false;

    std::vector<pos_set_t> seq_pos; // seq_pos[s]: the set of positions in sequence s
    std::vector<seq_cpl_t> seq_cpl; // seq_cpl[s0][s1]: if sequence s0 is coupled to sequence s1

    using idx_vec_t = std::vector<int32_t>;
    using seq_set_t = std::bitset<LLAMA_MAX_SEQ>;

    std::vector<seq_set_t> seq_set; // seq_set[i]: the sequence set of token i

    std::unordered_map<seq_set_t, idx_vec_t> seq_set_map; // the indices at which the sequence set appears

    // batch indices of the output
    std::vector<int32_t> out_ids;

    uint32_t n_used;
    uint32_t n_seqs_max = 0; // see split_reset

    // the sequence sets that split_equal takes last, the longest first. Their tokens are marked as used until their turn, see split_reset
    std::vector<idx_vec_t> sets_last;
    uint32_t               n_last = 0; // tokens in sets_last

    // used[i] indicates if token i has already been used in a previous ubatch
    std::vector<bool> used;

    // forced ubatch boundaries, see set_cuts()
    std::vector<int32_t> cuts;

    // the end of the segment the next ubatch is taken from: the first cut past the first unused token, else n_tokens
    uint32_t split_limit() const;

    int debug;
};

// RAII translation layer: converts a llama_batch (old API) into a llama_batch_ext
struct llama_batch_compat {
    llama_batch_ext * batch_ext;

    // n_embd_row is the embd row width of batch_inp, 0 = use the decoder width
    llama_batch_compat(llama_context * ctx, const llama_batch & batch_inp, size_t n_embd_row = 0);
    ~llama_batch_compat();

    // fill an existing llama_batch_ext from a llama_batch (old API)
    // note: this is called directly by the tests, skipping llama_context creation
    static void init(llama_batch_ext & batch_ext, const llama_batch & batch_inp, size_t n_embd_row = 0);
};
