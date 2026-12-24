#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
#
# LLAMA_QSA_POOL_LISTS_KEEP must not change a single logit: run the decode schedule of test-qsa-kpool-reuse with the
# switch unset (default on) and =0, with one and with two keys per cell, and compare the logit hashes.
#
# usage: tests/test-qsa-pool-lists.sh <path/to/test-qsa-kpool-reuse> <k-pool model.gguf>
# A tiny qwen4exp model works (e.g. the one test-llama-archs saves for qwen4exp MoE).
set -u
bin=${1:?test binary}
model=${2:?model}

for keys in 0 1; do
    on=$(env -u LLAMA_QSA_POOL_LISTS_KEEP LLAMA_QSA_POOL_INPLACE=$keys "$bin" "$model" 60 2>&1)   || { echo "FAIL: default run failed"; echo "$on"  | tail -20; exit 1; }
    off=$(env LLAMA_QSA_POOL_LISTS_KEEP=0 LLAMA_QSA_POOL_INPLACE=$keys "$bin" "$model" 60 2>&1) || { echo "FAIL: =0 run failed";      echo "$off" | tail -20; exit 1; }

    h_on=$(echo "$on"   | grep '^kpool-reuse-test:')
    h_off=$(echo "$off" | grep '^kpool-reuse-test:')
    echo "LLAMA_QSA_POOL_INPLACE=$keys on:  $h_on"
    echo "LLAMA_QSA_POOL_INPLACE=$keys off: $h_off"

    [ -n "$h_on" ] || { echo "FAIL: no hash"; exit 1; }
    [ "$h_on" = "$h_off" ] || { echo "FAIL: the lists changed the logits"; exit 1; }
    echo "$on"  | grep -q 'k-pool lists are kept' || { echo "FAIL: the default did not keep the lists"; exit 1; }
    echo "$off" | grep -q 'k-pool lists are kept' && { echo "FAIL: =0 kept the lists"; exit 1; }
done
echo "PASS"
