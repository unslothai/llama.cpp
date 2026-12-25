#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Tests for merge_pins.py on real repositories, with github.com redirected to local ones.

Run: python3 scripts/unsloth/test_merge_pins.py
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "merge_pins.py"
FAILS = []


def check(name, cond, extra=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  :: {extra}" if extra and not cond else ""))
    if not cond:
        FAILS.append(name)


def git(repo, *args):
    r = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, capture_output=True, text=True)
    return r.stdout.strip()


TOP = Path(tempfile.mkdtemp(prefix="mp_"))
ENUM = "enum arch {\n    ARCH_LLAMA,\n    ARCH_UNKNOWN,\n};\n"
fork = TOP / "fork"
fork.mkdir()
git(fork, "init", "-q", "-b", "main")
git(fork, "config", "uploadpack.allowAnySHA1InWant", "true")
(fork / "arch.h").write_text(ENUM)
(fork / "line.txt").write_text("one\ntwo\nthree\n")
git(fork, "add", "-A")
git(fork, "commit", "-qm", "base")
git(fork, "tag", "b1")


def branch(name, path, body):
    git(fork, "checkout", "-qb", name, "b1")
    (fork / path).write_text(body)
    git(fork, "add", "-A")
    git(fork, "commit", "-qm", name)
    return git(fork, "rev-parse", "HEAD")


INKLING = branch("p1", "arch.h", ENUM.replace("    ARCH_UNKNOWN", "    ARCH_INKLING,\n    ARCH_UNKNOWN"))
NEMO = branch("p2", "arch.h", ENUM.replace("    ARCH_UNKNOWN", "    ARCH_NEMO,\n    ARCH_UNKNOWN"))
NEWFILE = branch("p3", "new.txt", "new\n")
EDIT_A = branch("p4", "line.txt", "one\n2 from a\nthree\n")
EDIT_B = branch("p5", "line.txt", "one\n2 from b\nthree\n")
# force-pushed away from its PR, kept only by the refs/pins mirror
GONE = branch("p6", "gone.txt", "gone\n")
git(fork, "checkout", "-q", "main")
mirror = TOP / "mirror"
git(TOP, "clone", "-q", "--mirror", str(fork), str(mirror))
git(mirror, "update-ref", f"refs/pins/{GONE}", GONE)
git(fork, "branch", "-qD", "p6")
git(fork, "reflog", "expire", "--expire=now", "--all")
git(fork, "gc", "-q", "--prune=now")


def run(*shas):
    d = Path(tempfile.mkdtemp(prefix="mpw_"))
    git(d, "init", "-q", "-b", "main")
    git(d, "remote", "add", "origin", str(mirror))
    git(d, "config", f"url.{fork}.insteadOf", "https://github.com/unslothai/llama.cpp.git")
    git(d, "fetch", "-q", "--no-tags", str(fork), "refs/tags/b1:refs/tags/b1")
    git(d, "checkout", "-q", "--detach", "b1")
    pins = [{"repo": "unslothai/llama.cpp", "number": i, "sha": s} for i, s in enumerate(shas, 1)]
    env = {**os.environ, "GITHUB_STEP_SUMMARY": str(d / ".git" / "summary")}
    # the retry waits are not under test
    code = f"import runpy, sys, time; time.sleep = lambda s: None; sys.argv = [{str(SCRIPT)!r}, '--base', 'b1']; runpy.run_path({str(SCRIPT)!r}, run_name='__main__')"
    p = subprocess.run([sys.executable, "-c", code], cwd=d, input=json.dumps(pins), capture_output=True, text=True, env=env)
    return p.returncode, d, p.stdout + p.stderr


rc, d, out = run(INKLING, NEWFILE)
check("pins are merged in order, one merge commit each",
      rc == 0 and git(d, "log", "--first-parent", "--format=%s", "b1..HEAD").split("\n")
      == [f"Merge unslothai/llama.cpp#2 @ {NEWFILE}", f"Merge unslothai/llama.cpp#1 @ {INKLING}"], out)
check("the merged tree has both", "ARCH_INKLING" in (d / "arch.h").read_text() and (d / "new.txt").exists())
rc, d, out = run(INKLING, NEMO, INKLING)
check("a pure add/add keeps both sides and says so", rc == 0 and "needed an additive merge" in out
      and all(a in (d / "arch.h").read_text() for a in ("ARCH_INKLING", "ARCH_NEMO")), out)
check("a pin that is in the tree already adds no merge", len(git(d, "rev-list", "--first-parent", "b1..HEAD").split()) == 2, out)
rc, d, out = run(INKLING, EDIT_A, EDIT_B, NEWFILE)
check("a real conflict stops, names the pin and leaves no conflicted tree",
      rc == 1 and "#3 (" + EDIT_B in out and not git(d, "status", "--porcelain") and not (d / "new.txt").exists(), out)
check("and is written to the run summary", "does not merge onto `b1`" in (d / ".git" / "summary").read_text())
rc, d, out = run(INKLING, GONE, NEWFILE)
check("a pin that is gone from its PR comes from the mirror", rc == 0 and (d / "gone.txt").exists() and (d / "new.txt").exists(), out)
rc, d, out = run(INKLING, "f" * 40)
check("a commit nobody has stops before any merge", rc == 1 and "could not fetch commit " + "f" * 40 in out
      and not git(d, "rev-list", "b1..HEAD"), out)
rc, d, out = run()
check("no pins, nothing to do", rc == 0, out)

# a recorded answer: named in the log, in the summary and in the line for the release notes, never called "both sides kept"
own = Path(tempfile.mkdtemp(prefix="mpr_"))
for n in ("merge_pins.py", "additive_merge.py"):
    (own / n).write_text((SCRIPT.parent / n).read_text())
sys.path.insert(0, str(SCRIPT.parent))
import additive_merge as am  # noqa: E402
w = Path(tempfile.mkdtemp(prefix="mpc_")); git(w, "clone", "-q", str(fork), "."); git(w, "checkout", "-q", "--detach", EDIT_A)
subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "merge.conflictStyle=diff3", "merge", "-q", EDIT_B], cwd=w, capture_output=True)
path = subprocess.run(["git", "diff", "--name-only", "--diff-filter=U"], cwd=w, capture_output=True, text=True).stdout.strip()
(_, _, o, _, t), = am.parse_conflicts((w / path).read_text().splitlines(keepends=True))
entry = {"file": path, "base": "b1", "upstream": "u", "pin": "p", "why": "w", "date": "d", "ours": "".join(o).rstrip("\n").split("\n"),
         "theirs": "".join(t).rstrip("\n").split("\n"), "resolution": ["THE_RECORDED_ANSWER"]}
(own / "merge-resolutions.json").write_text(json.dumps({"resolutions": [entry, {**entry, "file": "never.h"}]}))
real, SCRIPT = SCRIPT, own / "merge_pins.py"
rc, d, out = run(EDIT_A, EDIT_B)
line = f"recorded answer used for {path}, pins unslothai#2"
check("a recorded answer is used and named with file and pin", rc == 0 and "THE_RECORDED_ANSWER" in (d / path).read_text() and line in out, out)
check("and in the run summary", line in (d / ".git" / "summary").read_text())
check("it is never called a pure add/add", "both sides" not in out, out)
check("an entry nobody used is a warning", out.count("::warning::entry 2 of") == 1 and "never.h" in out, out)
SCRIPT = real

print(f"\n{len(FAILS)} failure(s)")
sys.exit(1 if FAILS else 0)
