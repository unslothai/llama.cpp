#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# LLAMA_KV_LEND and layer-major prompt groups on CPU: a local ggml-rpc-server is the "GPU" (it holds the MoE cache and the lent KV), the
# experts stay in host RAM. The compute buffers of a lent context start smaller, so a group grows them by more than without lending, and a
# limit counted from the current size (LLAMA_KV_LEND_GROUP_GROW=0) splits groups that an unlent context runs in one graph.
# PASS: tokens and top-5 probabilities are identical in the three arms, both lent arms grow the KV, the default runs the first two prompts
# in as many graphs as BASE and says so, LLAMA_KV_LEND_GROUP_GROW=0 needs more (else the limit GROW_MIB does not fit the model: VOID).
# usage: [LLAMA_ARGS="..."] test-kv-lend-group.sh BIN_DIR MODEL [GROW_MIB] [CTX] [CACHE_MIB]     MODEL: a MoE model whose experts are larger than the cache
set -u
B=${1:?bin dir}; M=${2:?model}; GROW=${3:-8}; CTX=${4:-65536}; MIB=${5:-24}
O=$(mktemp -d "${TMPDIR:-/tmp}/kvgroup.XXXXXX")
RP=$((20000 + RANDOM % 20000)); SP=$((RP + 1)); SPID=; RPID=
trap 'kill $RPID $SPID 2>/dev/null' EXIT
run_arm() {
    local arm=$1; shift
    "$B/ggml-rpc-server" -H 127.0.0.1 -p $RP > "$O/rpc_$arm.log" 2>&1 & RPID=$!
    sleep 2
    env LLAMA_MOE_LAYER_MAJOR_LOG=1 LLAMA_MOE_LAYER_MAJOR_GROW_MIB=$GROW "$@" "$B/llama-server" -m "$M" --rpc 127.0.0.1:$RP -ngl 99 --cpu-moe --moe-cache-mib $MIB \
        --fit off -c $CTX -np 1 -b 2048 -ub 512 --flash-attn on --load-mode none --port $SP --host 127.0.0.1 --no-warmup -t 4 -tb 4 --verbosity 4 ${LLAMA_ARGS:-} > "$O/$arm.log" 2>&1 & SPID=$!
    for i in $(seq 1 600); do curl -sf "http://127.0.0.1:$SP/health" > /dev/null && break; kill -0 $SPID 2>/dev/null || break; sleep 0.5; done
    python3 - "$O/$arm.json" $SP <<'PY'
import json, random, sys, urllib.request
rnd, out = random.Random(7), []
for n in (3000, 6200, 2100):
    body = {"prompt": [rnd.randrange(10, 128) for _ in range(n)], "n_predict": 24, "temperature": 0, "n_probs": 5, "cache_prompt": False, "return_tokens": True}
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{sys.argv[2]}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800)
    j = json.loads(r.read())
    out.append({"tokens": j["tokens"], "probs": j["completion_probabilities"]})
json.dump(out, open(sys.argv[1], "w"), sort_keys=True)
PY
    kill $SPID; wait $SPID 2>/dev/null; kill $RPID; wait $RPID 2>/dev/null
}
run_arm BASE LLAMA_KV_LEND=0
run_arm OLD  LLAMA_KV_LEND=4096 LLAMA_KV_LEND_GROUP_GROW=0
run_arm LEND LLAMA_KV_LEND=4096
splits() { grep -c 'would grow the compute buffers.*split at' "$O/$1.log"; }
grows()  { grep -c 'KV lend: growth [0-9]' "$O/$1.log"; }
fail=0
for a in BASE OLD LEND; do echo "$a: $(md5sum < "$O/$a.json" | cut -c1-12) growths=$(grows $a) groups split=$(splits $a)"; done
[ -s "$O/BASE.json" ] || { echo "FAIL: no output"; fail=1; }
cmp -s "$O/BASE.json" "$O/OLD.json"  || { echo "FAIL: OLD output differs from BASE"; fail=1; }
cmp -s "$O/BASE.json" "$O/LEND.json" || { echo "FAIL: LEND output differs from BASE"; fail=1; }
[ "$(grows LEND)" -ge 1 ] && [ "$(grows OLD)" -ge 1 ] && [ "$(grows BASE)" = 0 ] || { echo "FAIL: growths"; fail=1; }
[ "$(splits OLD)" -gt "$(splits BASE)" ] || { echo "VOID: the limit of $GROW MiB splits no group in OLD"; fail=1; }
[ "$(splits LEND)" = "$(splits BASE)" ] || { echo "FAIL: LEND splits groups that BASE does not"; fail=1; }
grep -q 'KV lend: a group of' "$O/LEND.log" || { echo "FAIL: LEND did not use the lent share"; fail=1; }
grep -h -E 'KV lend: (a group|growth|device compute)|split at' "$O/OLD.log" "$O/LEND.log" | sed 's/^[0-9. ]*I //' | cut -c1-220
echo "logs: $O"
[ $fail = 0 ] && echo PASS || echo FAIL
exit $fail
