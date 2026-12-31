#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
#
# LLAMA_QSA_COMPACT_INDEXER=1 must not change a single logit: run test-qsa-compact-indexer with the switch unset and =1,
# compare the logit hashes, and check that =1 really scored ubatches in chunks.
#
# The same for LLAMA_QSA_PROMPT_RANGE=1, the range mask in the ubatches of a prompt only: no chunks there, and the dense mask in short ubatches.
#
# usage: tests/test-qsa-compact-indexer.sh <path/to/test-qsa-compact-indexer> <qwen4exp model.gguf>
# A tiny qwen4exp model works (test-llama-archs -a qwen4exp -o <dir> saves one).
set -u
bin=${1:?test binary}
model=${2:?model}

unset LLAMA_QSA_PROMPT_RANGE
out_off=$(env -u LLAMA_QSA_COMPACT_INDEXER "$bin" "$model" 2>&1) || { echo "FAIL: unset run failed"; echo "$out_off" | tail -20; exit 1; }
out_on=$(env LLAMA_QSA_COMPACT_INDEXER=1 "$bin" "$model" 2>&1)   || { echo "FAIL: =1 run failed";    echo "$out_on"  | tail -20; exit 1; }

h_off=$(echo "$out_off" | grep '^qsa-compact-indexer-test:')
h_on=$(echo "$out_on"   | grep '^qsa-compact-indexer-test:')
eng_on=$(echo "$out_on" | grep -c 'compact QSA indexer: chunked ubatch')
eng_off=$(echo "$out_off" | grep -c 'compact QSA indexer')

echo "unset: $h_off"
echo "=1:    $h_on (chunked-ubatch log lines: $eng_on)"
echo "$out_on" | grep 'compact QSA indexer' | head -4

[ -n "$h_off" ] || { echo "FAIL: no hash"; exit 1; }
[ "$h_off" = "$h_on" ] || { echo "FAIL: =1 changed the logits"; exit 1; }
[ "$eng_off" = "0" ]   || { echo "FAIL: the unset run used the compact indexer"; exit 1; }
use_on=$(echo "$out_on" | grep -c 'compact QSA indexer in use')
[ "$use_on" -gt 0 ]    || { echo "FAIL: =1 never used the compact indexer (path not engaged)"; exit 1; }
if [ "${QSA_COMPACT_REQUIRE_CHUNKS:-0}" = 1 ]; then # a backend that scores in chunks (not every one does)
[ "$eng_on" -gt 0 ]    || { echo "FAIL: =1 never scored a ubatch in chunks (path not engaged)"; exit 1; }
fi

out_pr=$(env -u LLAMA_QSA_COMPACT_INDEXER LLAMA_QSA_PROMPT_RANGE=1 "$bin" "$model" 2>&1) || { echo "FAIL: LLAMA_QSA_PROMPT_RANGE=1 run failed"; echo "$out_pr" | tail -20; exit 1; }
h_pr=$(echo "$out_pr" | grep '^qsa-compact-indexer-test:')
echo "LLAMA_QSA_PROMPT_RANGE=1: $h_pr"
[ "$h_off" = "$h_pr" ] || { echo "FAIL: LLAMA_QSA_PROMPT_RANGE=1 changed the logits"; exit 1; }
echo "$out_pr"  | grep -q 'LLAMA_QSA_PROMPT_RANGE=1' || { echo "FAIL: LLAMA_QSA_PROMPT_RANGE=1 never used the range mask"; exit 1; }
echo "$out_off" | grep -q 'LLAMA_QSA_PROMPT_RANGE=1' && { echo "FAIL: the unset run used the range mask"; exit 1; }
echo "$out_pr"  | grep -q 'compact QSA indexer' && { echo "FAIL: LLAMA_QSA_PROMPT_RANGE=1 scored in chunks"; exit 1; }
echo "PASS"
