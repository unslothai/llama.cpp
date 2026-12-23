#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
#
# LLAMA_QSA_POOL_INPLACE=1 must not change a single logit and must halve the indexer cache: runs the schedule of
# test-qsa-pool-inplace with the switch unset, =0 and =1, with and without flash attention, F16 and Q8_0
# keys, one cache for all sequences and one per sequence.
#
# usage: tests/test-qsa-pool-inplace.sh <path/to/test-qsa-pool-inplace> <qwen4exp model.gguf>
set -u
bin=${1:?test binary}; model=${2:?model}; rc=0
for c in '1 f16 1' '1 q8_0 1' '0 f16 1' '1 f16 0'; do # flash attention, key type, unified cache (quantized values need flash attention)
    for m in unset 0 1; do
        if [ $m = unset ]; then out=$(env -u LLAMA_QSA_POOL_INPLACE "$bin" "$model" $c 2>&1); else out=$(LLAMA_QSA_POOL_INPLACE=$m "$bin" "$model" $c 2>&1); fi || { echo "FAIL: $c =$m did not finish"; echo "$out" | grep -v '^llama_model_loader\|^load' | tail -5; exit 1; }
        h=$(echo "$out" | sed -n 's/^qsa-pool-inplace-test: .*hash=//p')
        # the cache after "creating indexer KV cache" is the indexer's
        sz=$(echo "$out" | awk '/creating indexer KV cache/ {f = 1} f && /llama_kv_cache: size =/ {print $4; exit}')
        eng=$(echo "$out" | grep -c 'one key per cell (LLAMA_QSA_POOL_INPLACE=1)'); warn=$(echo "$out" | grep -c 'was regrouped')
        echo "$c INPLACE=$m hash=$h indexer_MiB=$sz engaged=$eng regroup_warnings=$warn"
        [ -n "$h" ] && [ "$warn" = 0 ] || rc=1
        case $m in
            unset) h0=$h; s0=$sz; echo "$out" | grep -q '^mid-sequence removal: done' || rc=1; [ "$eng" = 0 ] || rc=1 ;;
            0)     [ "$h" = "$h0" ] && [ "$eng" = 0 ] || { echo "FAIL: =0 differs from unset"; rc=1; } ;;
            1)     echo "$out" | grep -q '^mid-sequence removal: refused' || { echo "FAIL: a mid-sequence removal was not refused"; rc=1; }
                   [ "$h" = "$h0" ] || { echo "FAIL: the logits changed"; rc=1; }
                   [ "$eng" -ge 1 ] || { echo "FAIL: not engaged"; rc=1; }
                   awk -v a="$s0" -v b="$sz" 'BEGIN { exit !(b > 0 && b <= 0.55*a) }' || { echo "FAIL: the indexer cache is not half the size (printed with two decimals)"; rc=1; } ;;
        esac
    done
done
[ $rc = 0 ] && echo PASS || echo FAIL
exit $rc
