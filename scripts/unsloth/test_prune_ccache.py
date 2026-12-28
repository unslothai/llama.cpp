#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Tests for prune_ccache.sh. Run: python3 scripts/unsloth/test_prune_ccache.py

gh is a stand-in on PATH that answers from a JSON file and notes every delete; bash, awk, sort and jq are the real tools.
"""
import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAILS = []

GH = r'''#!/usr/bin/env python3
import json, os, re, subprocess, sys
st = json.load(open(os.environ["FAKE_STATE"]))
args, path, q, method, f = sys.argv[2:], None, None, "GET", {}
i = 0
while i < len(args):
    a = args[i]
    if a in ("-q", "--jq"): q = args[i + 1]; i += 2
    elif a == "-X": method = args[i + 1]; i += 2
    elif a == "-f": k, v = args[i + 1].split("=", 1); f[k] = v; i += 2
    elif a.startswith("-"): i += 1
    else: path = a; i += 1
sys.stdin.read()                       # like the real gh would: a missing </dev/null shows up as a short sweep
def die(code):
    print(f"gh: error (HTTP {code})", file=sys.stderr); sys.exit(1)
for pat in st.get("fail", []):
    if re.search(pat, path + " " + json.dumps(f)): die(500)
path, _, query = path.partition("?")
f.update(dict(p.split("=", 1) for p in query.split("&") if p))
rel = path[len("repos/o/r"):]
if method == "DELETE":
    open(os.environ["FAKE_LOG"], "a").write(rel.rsplit("/", 1)[1] + "\n"); sys.exit(0)
if rel == "": out = {"default_branch": "master"}
elif rel == "/actions/caches": out = {"actions_caches": st["caches"]}
elif rel == "/actions/runs": out = {"workflow_runs": [{"head_branch": b} for b, s in st.get("runs", []) if s == f["status"]]}
elif rel == "/pulls":
    out = [{"state": p["state"]} for p in st.get("pulls", [])
           if f["state"] in ("all", p["state"]) and f.get("head", "o:" + p["head"]) == "o:" + p["head"] and f.get("base", p["base"]) == p["base"]]
    if "--paginate" not in args: out = out[:30]
elif rel.startswith("/pulls/"):
    m = [p for p in st.get("pulls", []) if str(p["number"]) == rel[7:]]
    if not m: die(404)
    out = {"state": m[0]["state"], "head": {"ref": m[0]["head"]}}
elif rel.startswith("/git/matching-refs/heads/"):
    out = [{"ref": "refs/heads/" + b} for b in st.get("branches", []) if b.startswith(rel[25:])]
else: die(404)
sys.exit(subprocess.run(["jq", "-r", q], input=json.dumps(out), text=True).returncode)
'''


def check(name, cond, extra=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  :: {extra}" if extra and not cond else ""))
    if not cond:
        FAILS.append(name)


def cache(i, ref, key, day=1, size=10**9):
    return {"id": i, "created_at": f"2026-12-{day:02d}T00:00:00Z", "size_in_bytes": size, "ref": ref, "version": "v", "key": key}


def prune(state, *args, ref="refs/heads/release", summary=None):
    with tempfile.TemporaryDirectory(prefix="prune_") as t:
        t = Path(t)
        (t / "gh").write_text(GH)
        (t / "gh").chmod((t / "gh").stat().st_mode | stat.S_IEXEC)
        (t / "state.json").write_text(json.dumps(state))
        (t / "log").touch()
        env = dict(os.environ, PATH=f"{t}:{os.environ['PATH']}", FAKE_STATE=str(t / "state.json"), FAKE_LOG=str(t / "log"),
                   GITHUB_REPOSITORY="o/r", GITHUB_REF=ref, NET_RETRY_SLEEP="0", GH_TOKEN="x")
        env.pop("GITHUB_STEP_SUMMARY", None)
        if summary:
            env["GITHUB_STEP_SUMMARY"] = str(t / "summary")
        r = subprocess.run(["bash", str(HERE / "prune_ccache.sh"), *args], env=env, capture_output=True, text=True)
        out = r.stdout + r.stderr + ((t / "summary").read_text() if summary else "")
        return r.returncode, sorted(map(int, (t / "log").read_text().split())), out


KEY = "ccache-cpu-linux-x64-b{}-mix-0a1b2c3-{}-1"
FINISHED = "refs/heads/finished"
BASE = {
    "caches": [
        cache(1, "refs/heads/master", KEY.format(100, 11), 1),
        cache(2, "refs/heads/release", KEY.format(101, 12), 2),
        cache(3, FINISHED, KEY.format(99, 10), 3),
        cache(4, FINISHED, "ccache-shard1-cuda-13.3-x64-cuda13-newer-b99-mix-0a1b2c3-10-1", 3),
        cache(5, FINISHED, "toolkit-13.3", 3),
    ],
    "branches": ["master", "release", "finished"],
    "pulls": [{"number": 1, "state": "closed", "head": "finished", "base": "master"},
              {"number": 2, "state": "open", "head": "release", "base": "master"}],
    "runs": [["release", "in_progress"]],
}


def state(**kw):
    return {**json.loads(json.dumps(BASE)), **kw}


rc, gone, out = prune(BASE, summary=True)
check("a finished branch loses every cache, the default and the running branch none", (rc, gone) == (0, [3, 4, 5]), f"{rc} {gone} {out}")
check("the summary names the finished branches", "| finished branches pruned | 1 (2.8 GiB) |" in out and "2 GB" not in out, out)

rc, gone, out = prune(BASE, "--dry-run")
check("a dry run deletes nothing and names each entry", (rc, gone) == (0, []) and out.count("would delete") == 3, out)

for s in ("in_progress", "queued", "waiting", "pending", "requested"):
    rc, gone, out = prune(state(runs=[["finished", s]]))
    check(f"a branch with a run that is {s} keeps its caches", (rc, gone) == (0, []), f"{gone} {out}")

rc, gone, out = prune(state(pulls=BASE["pulls"] + [{"number": 3, "state": "open", "head": "finished", "base": "master"}]))
check("a branch with a second, open pull request keeps its caches", (rc, gone) == (0, []), f"{gone} {out}")

rc, gone, out = prune(state(pulls=[BASE["pulls"][0]] * 30 + [{"number": 3, "state": "open", "head": "finished", "base": "master"}]))
check("also when the open one is on the second page", (rc, gone) == (0, []), f"{gone} {out}")

rc, gone, out = prune(state(pulls=BASE["pulls"] + [{"number": 3, "state": "open", "head": "fix", "base": "finished"}]))
check("a branch that an open pull request is based on keeps its caches", (rc, gone) == (0, []), f"{gone} {out}")

rc, gone, out = prune(state(pulls=[]))
check("a branch that exists and never had a pull request keeps its caches", (rc, gone) == (0, []), f"{gone} {out}")

rc, gone, out = prune(state(pulls=[], branches=["master", "release", "finished-2"]))
check("a deleted branch loses them, also when a longer name exists", (rc, gone) == (0, [3, 4, 5]), f"{gone} {out}")

rc, gone, out = prune(BASE, ref=FINISHED)
check("the run's own branch is never finished", (rc, gone) == (0, []), f"{gone} {out}")

pr = [cache(6, "refs/pull/1/merge", KEY.format(99, 9)), cache(7, "refs/pull/2/merge", KEY.format(99, 9))]
rc, gone, out = prune(state(caches=pr))
check("only a closed pull request's own caches go", (rc, gone) == (0, [6]), f"{gone} {out}")
rc, gone, out = prune(state(caches=pr, runs=[["finished", "in_progress"]]))
check("a closed pull request with an unfinished run keeps its caches", (rc, gone) == (0, []), f"{gone} {out}")

for what, pat in (("the unfinished runs", "actions/runs"), ("the default branch", r"^repos/o/r \{"), ("the pull requests", "/pulls")):
    rc, gone, out = prune(state(fail=[pat]))
    check(f"no answer about {what}: every branch keeps its caches", (rc, gone) == (0, []) and "::warning::" in out, f"{rc} {gone} {out}")

old = [cache(8, "refs/heads/master", KEY.format(98, 8), 1), cache(9, "refs/heads/master", KEY.format(99, 9), 2),
       cache(10, "refs/heads/master", KEY.format(100, 10), 3), cache(11, "refs/heads/master", "toolkit-1", 1)]
rc, gone, out = prune(state(caches=old))
check("the default branch keeps its newest generation and every other key", (rc, gone) == (0, [8, 9]), f"{gone} {out}")
rc, gone, out = prune(state(caches=old, fail=["actions/runs"]))
check("old generations still go when finished branches cannot be told", (rc, gone) == (0, [8, 9]), f"{gone} {out}")
rc, gone, out = prune(state(caches=old), "--keep", "2")
check("--keep 2 keeps two", (rc, gone) == (0, [8]), f"{gone} {out}")

print(f"{len(FAILS)} failed" if FAILS else "all passed")
sys.exit(1 if FAILS else 0)
