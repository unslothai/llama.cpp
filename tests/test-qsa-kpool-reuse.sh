#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
#
# LLAMA_QSA_KPOOL_REUSE must not change a single logit: run the fixed decode schedule of test-qsa-kpool-reuse with the
# switch unset (default on), =0 (off) and =1, compare the logit hashes, and check that unset and =1 actually reused the
# k-pool scratch while =0 did not.
#
# usage: tests/test-qsa-kpool-reuse.sh <path/to/test-qsa-kpool-reuse> <k-pool model.gguf>
# A tiny qwen4exp model works (e.g. the one test-llama-archs saves for qwen4exp MoE).
set -u
bin=${1:?test binary}
model=${2:?model}

run() { env "$@" "$bin" "$model" 60 2>&1; }

unset LLAMA_QSA_KPOOL_REUSE
out_unset=$(run -u LLAMA_QSA_KPOOL_REUSE) || { echo "FAIL: unset run failed"; echo "$out_unset" | tail -20; exit 1; }
out_off=$(run LLAMA_QSA_KPOOL_REUSE=0)    || { echo "FAIL: =0 run failed";    echo "$out_off"   | tail -20; exit 1; }
out_on=$(run LLAMA_QSA_KPOOL_REUSE=1)     || { echo "FAIL: =1 run failed";    echo "$out_on"    | tail -20; exit 1; }

h_unset=$(echo "$out_unset" | grep '^kpool-reuse-test:')
h_off=$(echo "$out_off"     | grep '^kpool-reuse-test:')
h_on=$(echo "$out_on"       | grep '^kpool-reuse-test:')
eng_on=$(echo "$out_on"     | grep -o 'k-pool scratch reused by [0-9]* of [0-9]*' | head -1)
eng_unset=$(echo "$out_unset" | grep -o 'k-pool scratch reused by [0-9]* of [0-9]*' | head -1)
eng_off=$(echo "$out_off"   | grep -c 'k-pool scratch reused by')

echo "unset: $h_unset ($eng_unset)"
echo "=0:    $h_off"
echo "=1:    $h_on ($eng_on)"

[ -n "$h_unset" ] || { echo "FAIL: no hash"; exit 1; }
[ "$h_unset" = "$h_off" ] || { echo "FAIL: =0 differs from unset"; exit 1; }
[ "$h_unset" = "$h_on" ]  || { echo "FAIL: =1 changed the logits"; exit 1; }
[ "$eng_off" = "0" ]      || { echo "FAIL: =0 reported reuse"; exit 1; }
n_reuse=$(echo "$eng_on" | awk '{print $5}')
[ -n "$n_reuse" ] && [ "$n_reuse" -gt 0 ] || { echo "FAIL: =1 never reused the scratch (path not engaged)"; exit 1; }
n_reuse=$(echo "$eng_unset" | awk '{print $5}')
[ -n "$n_reuse" ] && [ "$n_reuse" -gt 0 ] || { echo "FAIL: the default (unset) never reused the scratch"; exit 1; }
echo "PASS"
