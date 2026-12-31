#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# LLAMA_KV_LEND_CARRY on CPU: a local ggml-rpc-server is the "GPU" (it holds the MoE cache and the lent KV), the experts stay in
# host RAM (-ot exps=CPU). Three arms run the same greedy conversation whose turns cross the lent cells (growths):
#   BASE  (no KV lend), LEND (LLAMA_KV_LEND=CELLS), CARRY (LEND + LLAMA_KV_LEND_CARRY=1 + LLAMA_KV_LEND_CARRY_VERIFY=1).
# PASS: the token ids and top-5 probabilities of every turn are byte-identical in the three arms, LEND and CARRY grow the KV,
# CARRY carries experts at every growth and its carry check finds 0 differing bank copies, BASE / LEND log no carry.
# usage: test-kv-lend-carry.sh BIN_DIR MODEL [CACHE_MIB] [CELLS]
set -u
B=${1:?bin dir}; M=${2:?model}; MIB=${3:-12}; CELLS=${4:-256}
O=$(mktemp -d "${TMPDIR:-/tmp}/kvcarry.XXXXXX")
RP=$((20000 + RANDOM % 20000)); SP=$((RP + 1))
"$B/ggml-rpc-server" -H 127.0.0.1 -p $RP > "$O/rpc.log" 2>&1 &
RPID=$!
trap 'kill $RPID 2>/dev/null; kill $SPID 2>/dev/null' EXIT
sleep 2
python3 - "$O/turns.json" <<'PY'
import json, random, sys
random.seed(7)
turns, hist = [], []
for n in (200, 180, 420, 700):           # the conversation grows past 256, 512 and 1024 cells
    hist = hist + [random.randrange(1, 127) for _ in range(n)]
    turns.append(list(hist))
json.dump(turns, open(sys.argv[1], "w"))
PY
run_arm() {
    local arm=$1; shift
    env "$@" "$B/llama-server" -m "$M" --rpc 127.0.0.1:$RP -ngl 99 -ot exps=CPU --moe-cache-mib $MIB --fit off \
        -c 4096 -np 1 -b 512 -ub 128 --port $SP --host 127.0.0.1 --no-warmup -t 4 --kv-unified --verbosity 4 > "$O/$arm.log" 2>&1 &
    SPID=$!
    for i in $(seq 1 120); do curl -sf "http://127.0.0.1:$SP/health" > /dev/null && break; sleep 0.5; done
    python3 - "$O/turns.json" "$O/$arm.json" $SP <<'PY'
import json, sys, urllib.request
turns, out, port = json.load(open(sys.argv[1])), [], sys.argv[3]
for t in turns:
    body = {"prompt": t, "n_predict": 24, "temperature": 0, "top_k": 1, "n_probs": 5, "cache_prompt": True, "seed": 1}
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(),
                               {"Content-Type": "application/json"}), timeout=600)
    j = json.loads(r.read())
    out.append({"tokens": j.get("tokens"), "probs": j.get("completion_probabilities")})
json.dump(out, open(sys.argv[2], "w"), sort_keys=True)
PY
    kill $SPID; wait $SPID 2>/dev/null
}
run_arm BASE  LLAMA_KV_LEND_CARRY_VERIFY=1
run_arm LEND  LLAMA_KV_LEND=$CELLS LLAMA_KV_LEND_CARRY_VERIFY=1
run_arm CARRY LLAMA_KV_LEND=$CELLS LLAMA_KV_LEND_CARRY=1 LLAMA_KV_LEND_CARRY_VERIFY=1
fail=0
for a in BASE LEND CARRY; do echo "$a: $(md5sum < "$O/$a.json" | cut -c1-12) growths=$(grep -c 'KV lend: growth' "$O/$a.log") carried=$(grep -c 'carried into the new MoE cache' "$O/$a.log")"; done
cmp -s "$O/BASE.json" "$O/LEND.json"  || { echo "FAIL: LEND output differs from BASE"; fail=1; }
cmp -s "$O/BASE.json" "$O/CARRY.json" || { echo "FAIL: CARRY output differs from BASE"; fail=1; }
g=$(grep -c 'KV lend: growth' "$O/CARRY.log"); c=$(grep -c 'carried into the new MoE cache' "$O/CARRY.log")
[ "$g" -ge 1 ] && [ "$g" = "$(grep -c 'KV lend: growth' "$O/LEND.log")" ] || { echo "FAIL: growths CARRY $g"; fail=1; }
[ "$c" = "$g" ] || { echo "FAIL: $c carries for $g growths"; fail=1; }
grep -q -E ' [1-9][0-9]* cached experts .* carried' "$O/CARRY.log" || { echo "FAIL: no expert carried"; fail=1; }
grep 'carry check' "$O/CARRY.log" | grep -v ', 0 bank copies differ' && { echo "FAIL: carried bank copies differ"; fail=1; }
[ "$(grep -c 'carry check' "$O/CARRY.log")" = "$g" ] || { echo "FAIL: carry check missing"; fail=1; }
grep -q -E 'carried into|carry check' "$O/BASE.log" "$O/LEND.log" && { echo "FAIL: carry outside CARRY"; fail=1; }
grep -h -E 'KV lend: growth|carried into|carry check|llama_moe_cache: ubatch' "$O/CARRY.log" | sed 's/^[0-9. ]*I //' | cut -c1-220
echo "logs: $O"
[ $fail = 0 ] && echo PASS || echo FAIL
exit $fail
