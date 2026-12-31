#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
#
# --fit with user tensor overrides (-ot, --cpu-moe): the fit keeps them as constraints and places the rest around them instead of aborting,
# LLAMA_FIT_USER_OVERRIDES=0 restores the abort. Runs on the CPU only: a local rpc-server stands in for a small GPU, its reported
# memory faked with an LD_PRELOAD sysconf shim, so the fit has to move layers off the device.
#
# usage: tests/test-fit-user-overrides.sh BIN_DIR   (BIN_DIR holds llama-fit-params and rpc-server, built with -DGGML_RPC=ON)
# needs: Linux, cc, python3 with numpy (the model is a tiny random llama written with gguf-py from this tree)

set -u
BIN=${1:?usage: $0 BIN_DIR}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
FIT=$BIN/llama-fit-params
RPC=$BIN/rpc-server
[ -x "$RPC" ] || RPC=$BIN/ggml-rpc-server
for f in "$FIT" "$RPC"; do
    [ -x "$f" ] || { echo "FAIL: $f not found (build with -DGGML_RPC=ON)"; exit 1; }
done

TMP=$(mktemp -d)
RPID=
cleanup() {
    [ -n "$RPID" ] && kill "$RPID" 2>/dev/null
    rm -rf "${TMP:?}"
}
trap cleanup EXIT

# the shim: sysconf reports FAKE_MEM_MIB of RAM, which the CPU device of the rpc-server reports as its free memory
cat > "$TMP/fakemem.c" <<'EOF'
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>
#include <unistd.h>
long sysconf(int name) {
    static long (*real)(int) = 0;
    if (!real) real = (long (*)(int)) dlsym(RTLD_NEXT, "sysconf");
    const char * e = getenv("FAKE_MEM_MIB");
    if (e && (name == _SC_PHYS_PAGES || name == _SC_AVPHYS_PAGES)) {
        return atol(e) * 1024L * 1024L / real(_SC_PAGE_SIZE);
    }
    return real(name);
}
EOF
cc -shared -fPIC -O2 -o "$TMP/fakemem.so" "$TMP/fakemem.c" -ldl || { echo "FAIL: cannot build the sysconf shim"; exit 1; }

# a tiny random llama (4 layers, ~50 MiB of F32 weights), no tokenizer
PYTHONPATH="$ROOT/gguf-py" python3 - "$TMP/tiny.gguf" <<'EOF' || { echo "FAIL: cannot write the test model"; exit 1; }
import sys
import numpy as np
import gguf

n_embd, n_ff, n_layer, n_vocab, n_head = 512, 2048, 4, 256, 8
w = gguf.GGUFWriter(sys.argv[1], "llama")
w.add_context_length(4096)
w.add_embedding_length(n_embd)
w.add_block_count(n_layer)
w.add_feed_forward_length(n_ff)
w.add_head_count(n_head)
w.add_head_count_kv(n_head)
w.add_rope_dimension_count(n_embd // n_head)
w.add_layer_norm_rms_eps(1e-5)
w.add_vocab_size(n_vocab)
w.add_tokenizer_model("none")
rng = np.random.default_rng(0)
t = lambda *shape: (rng.standard_normal(shape) * 0.02).astype(np.float32)
w.add_tensor("token_embd.weight", t(n_vocab, n_embd))
w.add_tensor("output_norm.weight", np.ones(n_embd, dtype=np.float32))
w.add_tensor("output.weight", t(n_vocab, n_embd))
for i in range(n_layer):
    w.add_tensor(f"blk.{i}.attn_norm.weight", np.ones(n_embd, dtype=np.float32))
    for n in ("attn_q", "attn_k", "attn_v", "attn_output"):
        w.add_tensor(f"blk.{i}.{n}.weight", t(n_embd, n_embd))
    w.add_tensor(f"blk.{i}.ffn_norm.weight", np.ones(n_embd, dtype=np.float32))
    w.add_tensor(f"blk.{i}.ffn_gate.weight", t(n_ff, n_embd))
    w.add_tensor(f"blk.{i}.ffn_up.weight", t(n_ff, n_embd))
    w.add_tensor(f"blk.{i}.ffn_down.weight", t(n_embd, n_ff))
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
EOF

# a tiny random MoE (12 layers, ~50 MiB of dense F32 weights and 12 MiB of experts), for --cpu-moe with --moe-cache-mib auto
PYTHONPATH="$ROOT/gguf-py" python3 - "$TMP/moe.gguf" <<'EOF' || { echo "FAIL: cannot write the MoE test model"; exit 1; }
import sys
import numpy as np
import gguf

n_embd, n_ff, n_layer, n_vocab, n_head, n_expert = 512, 128, 12, 256, 8, 2
w = gguf.GGUFWriter(sys.argv[1], "llama")
w.add_context_length(4096)
w.add_embedding_length(n_embd)
w.add_block_count(n_layer)
w.add_feed_forward_length(n_ff)
w.add_head_count(n_head)
w.add_head_count_kv(n_head)
w.add_rope_dimension_count(n_embd // n_head)
w.add_layer_norm_rms_eps(1e-5)
w.add_vocab_size(n_vocab)
w.add_expert_count(n_expert)
w.add_expert_used_count(1)
w.add_tokenizer_model("none")
rng = np.random.default_rng(0)
t = lambda *shape: (rng.standard_normal(shape) * 0.02).astype(np.float32)
w.add_tensor("token_embd.weight", t(n_vocab, n_embd))
w.add_tensor("output_norm.weight", np.ones(n_embd, dtype=np.float32))
w.add_tensor("output.weight", t(n_vocab, n_embd))
for i in range(n_layer):
    w.add_tensor(f"blk.{i}.attn_norm.weight", np.ones(n_embd, dtype=np.float32))
    for n in ("attn_q", "attn_k", "attn_v", "attn_output"):
        w.add_tensor(f"blk.{i}.{n}.weight", t(n_embd, n_embd))
    w.add_tensor(f"blk.{i}.ffn_norm.weight", np.ones(n_embd, dtype=np.float32))
    w.add_tensor(f"blk.{i}.ffn_gate_inp.weight", t(n_expert, n_embd))
    w.add_tensor(f"blk.{i}.ffn_gate_exps.weight", t(n_expert, n_ff, n_embd))
    w.add_tensor(f"blk.{i}.ffn_up_exps.weight", t(n_expert, n_ff, n_embd))
    w.add_tensor(f"blk.{i}.ffn_down_exps.weight", t(n_expert, n_embd, n_ff))
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
EOF

# start_rpc MEM_MIB LOG: starts an rpc-server with MEM_MIB of reported memory on a free port, sets PORT and the pid in RPC_PID
start_rpc() {
    local try
    for try in 1 2 3 4 5 6 7 8; do
        PORT=$((20000 + RANDOM % 40000))
        FAKE_MEM_MIB=$1 LD_PRELOAD="$TMP/fakemem.so" "$RPC" -p "$PORT" -d CPU > "$2" 2>&1 &
        RPC_PID=$!
        for _ in $(seq 50); do
            grep -q "Failed to create server socket" "$2" && break
            (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null && return 0
            sleep 0.2
        done
        kill "$RPC_PID" 2>/dev/null
        wait "$RPC_PID" 2>/dev/null
    done
    echo "FAIL: cannot start $RPC"
    exit 1
}

# 1024 MiB is the default --fit-target margin: a 1050 MiB device leaves ~26 MiB, less than the ~64 MiB of weights
start_rpc 1050 "$TMP/rpc.log"
RPID=$RPC_PID

fails=0
fit() { # fit NAME ENV... -- ARGS...: runs llama-fit-params, output in $TMP/NAME.log, sets rc
    local name=$1; shift
    local envs=()
    while [ "$1" != "--" ]; do envs+=("$1"); shift; done
    shift
    env "${envs[@]}" "$FIT" -m "${MODEL:-$TMP/tiny.gguf}" -c 512 -t 2 -v --rpc "127.0.0.1:$PORT" --fit on "$@" > "$TMP/$name.log" 2>&1
    rc=$?
}
check() { # check NAME COND MESSAGE
    if eval "$2"; then
        echo "ok   $1: $3"
    else
        echo "FAIL $1: $3"
        tail -n 15 "$TMP/$1.log" | sed 's/^/    /'
        fails=$((fails + 1))
    fi
}
ngl() { grep -E '^-c ' "$TMP/$1.log" | tail -n 1 | grep -oE -- '-ngl -?[0-9]+' | awk '{print $2}'; }

# no override: the fit moves layers off the device (the setup must need a change, or the cases below prove nothing)
fit plain --
check plain '[ $rc = 0 ] && [ -n "$(ngl plain)" ] && [ "$(ngl plain)" -ge 0 ] && [ "$(ngl plain)" -lt 5 ]' "fit without -ot moves layers (-ngl $(ngl plain))"

# -ot to the CPU: the fit keeps it and still fits the rest
fit ot_cpu -- -ot 'blk\.0\.ffn_down\.weight=CPU'
check ot_cpu '[ $rc = 0 ] && ! grep -q "already set by user" "$TMP/ot_cpu.log"' "fit with -ot ...=CPU succeeds"
check ot_cpu 'grep -qE "^-c .*-ngl [0-9]+ .*-ot \"blk.*ffn_down.*=CPU\"" "$TMP/ot_cpu.log"' "the fitted arguments keep the user -ot"
# every load the fit makes applies the user override (first matching pattern wins)
n_load=$(grep -c 'load_tensors: offloaded' "$TMP/ot_cpu.log")
n_ovr=$(grep -c 'tensor blk.0.ffn_down.weight .* buffer type overridden to CPU' "$TMP/ot_cpu.log")
check ot_cpu '[ "$n_load" -gt 1 ] && [ "$n_ovr" = "$n_load" ]' "every fit pass keeps blk.0.ffn_down on the CPU ($n_ovr of $n_load loads)"

# -ot to the RPC device: kept as well
fit ot_rpc -- -ot "blk\.3\.ffn_down\.weight=RPC0[127.0.0.1:$PORT]"
check ot_rpc '[ $rc = 0 ] && ! grep -q "already set by user" "$TMP/ot_rpc.log"' "fit with -ot ...=RPC0 succeeds"
n_load=$(grep -c 'load_tensors: offloaded' "$TMP/ot_rpc.log")
n_ovr=$(grep -c 'tensor blk.3.ffn_down.weight .* buffer type overridden to RPC0' "$TMP/ot_rpc.log")
check ot_rpc '[ "$n_load" -gt 1 ] && [ "$n_ovr" = "$n_load" ]' "every fit pass keeps blk.3.ffn_down on RPC0 ($n_ovr of $n_load loads)"

# a user -ot that puts more on the device than its margin allows: the fit keeps it and warns
fit ot_margin -- -ot "blk\..*=RPC0[127.0.0.1:$PORT]"
check ot_margin '[ $rc = 0 ] && grep -q "the tensor overrides set by the user put .* MiB margin" "$TMP/ot_margin.log"' "an -ot over the margin warns"
check ot_margin 'grep -q "loading anyway: the tensor overrides are set by the user" "$TMP/ot_margin.log"' "such a launch still loads"
fit ot_refuse LLAMA_FIT_ALLOW_SHORTFALL=0 -- -ot "blk\..*=RPC0[127.0.0.1:$PORT]"
check ot_refuse '[ $rc != 0 ]' "LLAMA_FIT_ALLOW_SHORTFALL=0 refuses it"
n_bad=$(grep -cE 'tensor blk\.[0-9]+\..* buffer type overridden to CPU' "$TMP/ot_margin.log")
check ot_margin '[ "$n_bad" = 0 ]' "no blk tensor was moved to the CPU against the user -ot"

# a user -ot that puts more on a device than it holds at all: a clear error from the fit, not a failed allocation at load
PORT1=$PORT
start_rpc 48 "$TMP/rpc2.log"
RPID2=$RPC_PID
PORT2=$PORT
PORT=$PORT1
"$FIT" -m "$TMP/tiny.gguf" -c 512 -t 2 --rpc "127.0.0.1:$PORT2" --fit on -ot "blk\..*=RPC0[127.0.0.1:$PORT2]" > "$TMP/ot_too_big.log" 2>&1
rc=$?
kill "$RPID2" 2>/dev/null
check ot_too_big '[ $rc != 0 ] && grep -q "the tensor overrides set by the user put .* MiB of weights on .*, more than its .* MiB of free memory, abort" "$TMP/ot_too_big.log"' "an -ot that cannot fit on its device fails the fit with a message"

# kill switch: the old abort
fit kill LLAMA_FIT_USER_OVERRIDES=0 -- -ot 'blk\.0\.ffn_down\.weight=CPU'
check kill '[ $rc != 0 ] && grep -q "tensor_buft_overrides already set by user, abort" "$TMP/kill.log"' "LLAMA_FIT_USER_OVERRIDES=0 restores the abort"

# --cpu-moe with --moe-cache-mib auto, dense weights too large for the device: the fit keeps --cpu-moe and moves layers, as without auto
MODEL=$TMP/moe.gguf
fit cmoe_auto -- --cpu-moe --moe-cache-mib auto
check cmoe_auto '[ $rc = 0 ] && ! grep -q "already set by user" "$TMP/cmoe_auto.log"' "--cpu-moe with --moe-cache-mib auto does not abort the fit"
check cmoe_auto '[ -n "$(ngl cmoe_auto)" ] && [ "$(ngl cmoe_auto)" -ge 0 ] && [ "$(ngl cmoe_auto)" -lt 13 ]' "it moves layers (-ngl $(ngl cmoe_auto))"
n_bad=$(grep -E 'tensor blk\.[0-9]+\.ffn_(gate|up|down)_exps.* buffer type overridden to' "$TMP/cmoe_auto.log" | grep -vc 'overridden to CPU')
check cmoe_auto 'grep -q "ffn_gate_exps.* buffer type overridden to CPU" "$TMP/cmoe_auto.log" && [ "$n_bad" = 0 ]' "every expert stays on the CPU"
fit cmoe -- --cpu-moe
check cmoe '[ $rc = 0 ] && [ "$(ngl cmoe)" = "$(ngl cmoe_auto)" ]' "the same layers as without auto (-ngl $(ngl cmoe))"
MODEL=

[ $fails = 0 ] && echo "all passed" || echo "$fails failed"
exit $((fails != 0))
