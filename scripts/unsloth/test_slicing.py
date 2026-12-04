#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Tests for slice_objects.sh, slice_costs.sh, wait_for_jobs.sh, run_jobs.sh, release_draft.sh and prune_ccache.sh. Run: python3 scripts/unsloth/test_slicing.py

ninja and gh are stand-in scripts on PATH; everything else (bash, awk, sort, xargs) is the real tool.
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


def check(name, cond, extra=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  :: {extra}" if extra and not cond else ""))
    if not cond:
        FAILS.append(name)


def stub(dirpath, name, body):
    p = Path(dirpath) / name
    p.write_text("#!/usr/bin/env bash\n" + body)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)


def run(args, env, stdin=None):
    return subprocess.run(["bash", *map(str, args)], env=env, capture_output=True, text=True, input=stdin)


# `ninja -t commands all` as gcc, nvcc and MSVC print it, including Windows backslash paths.
COMMANDS = "\n".join(
    [f"/usr/bin/c++ -O3 -o common/CMakeFiles/common.dir/f{i}.cpp.o -c /s/f{i}.cpp" for i in range(20)]
    + [f'"C:\\nvcc.exe" -x cu -c C:\\s\\k{i}.cu -o ggml\\src\\ggml-cuda\\CMakeFiles\\ggml-cuda.dir\\k{i}.cu.obj' for i in range(9)]
    + [f"cl.exe /nologo /Foggml\\src\\CMakeFiles\\ggml-cpu.dir\\c{i}.c.obj /FS -c C:\\s\\c{i}.c" for i in range(6)]
    + ["/usr/bin/c++ -shared -o bin/libllama.so a.o b.o"]
)
EXPECTED = sorted({f"common/CMakeFiles/common.dir/f{i}.cpp.o" for i in range(20)}
                  | {f"ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/k{i}.cu.obj" for i in range(9)}
                  | {f"ggml/src/CMakeFiles/ggml-cpu.dir/c{i}.c.obj" for i in range(6)})

with tempfile.TemporaryDirectory(prefix="slice_") as t:
    t = Path(t)
    (t / "bin").mkdir()
    (t / "commands.txt").write_text(COMMANDS + "\n")
    stub(t / "bin", "ninja", f'cat "{t}/commands.txt"\n')
    env = dict(os.environ, PATH=f"{t / 'bin'}:{os.environ['PATH']}")
    so, sc = HERE / "slice_objects.sh", HERE / "slice_costs.sh"

    # Round-robin: disjoint, complete, deterministic, forward slashes.
    for n in (1, 2, 3, 4):
        parts = [run([so, t, k, n], env).stdout.split() for k in range(n)]
        flat = [o for p in parts for o in p]
        check(f"round-robin N={n}: complete and disjoint", sorted(flat) == EXPECTED, f"{len(flat)} vs {len(EXPECTED)}")
    check("no backslashes survive", all("\\" not in o for o in run([so, t, 0, 1], env).stdout.split()))
    check("the link command is not an object", "bin/libllama.so" not in run([so, t, 0, 1], env).stdout)
    check("deterministic", run([so, t, 1, 3], env).stdout == run([so, t, 1, 3], env).stdout)
    r = run([so, t, 3, 3], env)
    check("slice outside 0..N-1 refused", r.returncode == 2, r.stderr)
    r = run([so, t, "x", 3], env)
    check("non-integer slice refused", r.returncode == 2, r.stderr)
    (t / "empty.txt").write_text("")
    stub(t / "bin", "ninja", f'cat "{t}/empty.txt"\n')
    r = run([so, t, 0, 2], env)
    check("no objects refused (never an empty slice list)", r.returncode == 1, r.stderr)
    stub(t / "bin", "ninja", f'cat "{t}/commands.txt"\n')

    # xargs -d '\n' (as the workflows read slice lists) keeps every path intact.
    lst = run([so, t, 0, 1], env).stdout
    echoed = subprocess.run(["xargs", "-d", "\n", "printf", "%s\n"], input=lst, capture_output=True, text=True).stdout
    check("xargs -d newline round-trips the slice list", echoed.split() == lst.split())

    # Cost-balanced dealing: one heavy object per slice, the light ones spread, estimates equal.
    costs = t / "costs.tsv"
    heavy = set(run([so, t, 0, 3], env).stdout.split()[:3])  # round-robin puts all three in slice 0
    weights = {o: (60000 if o in heavy else 1000) for o in EXPECTED}
    costs.write_text("".join(f"{w}\t{o}\n" for o, w in sorted(weights.items())))
    parts = [run([so, t, k, 3, costs], env).stdout.split() for k in range(3)]
    check("costed N=3: complete and disjoint", sorted(o for p in parts for o in p) == EXPECTED)
    loads = [sum(weights[o] for o in p) for p in parts]
    check("costed N=3: loads balanced", max(loads) - min(loads) <= 1000, str(loads))
    check("costed N=3: one heavy object per slice",
          all(sum(weights[o] == 60000 for o in p) == 1 for p in parts), str(parts))
    rr = [run([so, t, k, 3], env).stdout.split() for k in range(3)]
    check("round-robin is less balanced here (the case costs fix)",
          max(sum(weights[o] for o in p) for p in rr) > max(loads))
    partial = t / "partial.tsv"
    partial.write_text(f"90000\t{EXPECTED[0]}\n")
    parts = [run([so, t, k, 2, partial], env).stdout.split() for k in range(2)]
    check("objects without a cost still dealt (complete)", sorted(o for p in parts for o in p) == EXPECTED)
    r = run([so, t, 0, 2, t / "missing.tsv"], env)
    check("missing costs file falls back to round-robin", r.returncode == 0 and "round-robin" in r.stderr
          and r.stdout == run([so, t, 0, 2], env).stdout)

    # slice_costs.sh export: last record per object wins, backslashes normalised, non-objects dropped.
    b = t / "build"
    b.mkdir()
    (b / ".ninja_log").write_text("# ninja log v7\n"
                                  "0\t5000\t1\tggml\\src\\a.cpp.obj\th\n"
                                  "0\t100\t1\tbin\\llama.dll\th\n"
                                  "10\t7010\t2\tggml\\src\\a.cpp.obj\th\n"
                                  "0\t250\t1\tcommon/b.cpp.o\th\n")
    r = run([sc, "export", b, t / "out.tsv"], env)
    check("export: last record wins, slashes normalised, objects only",
          (t / "out.tsv").read_text() == "250\tcommon/b.cpp.o\n7000\tggml/src/a.cpp.obj\n", (t / "out.tsv").read_text())
    r = run([sc, "export", t / "nobuild", t / "none.tsv"], env)
    check("export without a log writes an empty file, exit 0", r.returncode == 0 and (t / "none.tsv").read_text() == "")

    # slice_costs.sh merge: a ccache hit never replaces a real compile time; objects not built drop out.
    c = t / "c.tsv"
    c.write_text("60000\theavy.o\n40000\tgone.o\n5000\tlight.o\n")
    (t / "leg.tsv").write_text("120\theavy.o\n150\tlight.o\n90\tnew.o\n")
    (t / "warm.tsv").write_text("9000\tlight.o\n")
    run([sc, "merge", c, t / "leg.tsv", t / "warm.tsv"], env)
    got = dict(reversed(line.split("\t")) for line in c.read_text().splitlines())
    check("merge: hit timing keeps the old cost", got.get("heavy.o") == "60000", str(got))
    check("merge: a real compile replaces the cost", got.get("light.o") == "9000", str(got))
    check("merge: a new object takes its only timing", got.get("new.o") == "90", str(got))
    check("merge: objects absent from the timings keep their cost", got.get("gone.o") == "40000", str(got))
    empty = t / "empty_timings.tsv"
    empty.write_text("")
    before = c.read_text()
    run([sc, "merge", c, empty], env)
    check("merge: a failed build (no timings) leaves the costs intact", c.read_text() == before)
    fresh = t / "fresh.tsv"
    run([sc, "merge", fresh, t / "leg.tsv"], env)
    check("merge into a missing costs file", fresh.exists() and len(fresh.read_text().splitlines()) == 3)

    # wait_for_jobs.sh against a stand-in `gh api` (one TSV record per job, as --jq prints).
    wj = HERE / "wait_for_jobs.sh"
    jobs = t / "jobs.tsv"
    stub(t / "bin", "gh", f'[ -f "{t}/fail" ] && exit 1; cat "{jobs}"\n')
    wenv = dict(env, GITHUB_REPOSITORY="o/r", GITHUB_RUN_ID="1", GH_TOKEN="x")
    jobs.write_text("CUDA / warm linux-x64/p 1/3\tcompleted\tsuccess\n"
                    "CUDA / warm linux-x64/p 2/3\tcompleted\tfailure\n"
                    "CUDA / x64/p\tin_progress\tnone\n")
    r = run([wj, "--match", " / warm linux-x64/p ", "--expect", 2, "--poll", 1, "--out", t / "o.tsv"], wenv)
    check("wait: all matching completed -> 0", r.returncode == 0, r.stdout + r.stderr)
    check("wait: --out lists the matching jobs", (t / "o.tsv").read_text().count("\n") == 2)
    r = run([wj, "--exclude", "CUDA / x64/p", "--poll", 1], wenv)
    check("wait: --exclude drops the caller", r.returncode == 0, r.stdout)
    r = run([wj, "--match", " / warm linux-x64/p ", "--expect", 3, "--deadline-min", 0, "--poll", 1], wenv)
    check("wait: fewer records than --expect -> deadline exit 3", r.returncode == 3, r.stdout)
    r = run([wj, "--deadline-min", 0, "--poll", 1], wenv)
    check("wait: a pending job at the deadline -> 3", r.returncode == 3, r.stdout)
    r = run([wj, "--require", "CUDA / warm linux-x64/p 1/3", "--match", " / warm ", "--poll", 1], wenv)
    check("wait: --require met -> 0", r.returncode == 0, r.stdout)
    r = run([wj, "--require", "Assemble", "--match", " / warm ", "--deadline-min", 0, "--poll", 1], wenv)
    check("wait: all completed but a required job absent -> deadline exit 3", r.returncode == 3, r.stdout)
    (t / "fail").write_text("")
    r = run([wj, "--poll", 0], wenv)
    check("wait: 30 API failures in a row -> 4", r.returncode == 4, r.stdout)
    (t / "fail").unlink()

    # run_jobs.sh: the jobs endpoint answers 502, the head commit's check runs answer (run 47230734467).
    cr = t / "cr.tsv"
    cr.write_text("CUDA / x64/p\tcompleted\tfailure\t10\n"     # the first attempt of a rerun leg
                  "CUDA / x64/p\tcompleted\tsuccess\t20\n"
                  "Assemble metadata + publish\tin_progress\tnone\t30\n")
    for b in ("bin2", "bin3", "bin4"):
        (t / b).mkdir(exist_ok=True)
    stub(t / "bin2", "gh", 'case "$*" in *"/jobs?"*) echo "HTTP 502: Server Error" >&2; exit 1 ;; '
         '*"/jobs/"*) echo "HTTP 404: Not Found" >&2; exit 1 ;; '
         f'*check-runs*) [ -f "{t}/crfail" ] && exit 1; cat "{cr}" ;; esac\n')
    renv = dict(wenv, PATH=f"{t / 'bin2'}:{env['PATH']}", GITHUB_SHA="abc")
    rj = HERE / "run_jobs.sh"
    r = run([rj, "1", "abc"], renv)
    check("run_jobs: jobs 502 -> check runs, newest per name",
          r.returncode == 0 and r.stdout.splitlines() == ["Assemble metadata + publish\tin_progress\tnone\t30",
                                                          "CUDA / x64/p\tcompleted\tsuccess\t20"], r.stdout + r.stderr)
    r = run([rj, "1"], renv)
    check("run_jobs: jobs 502 and no head sha -> 1", r.returncode == 1, r.stdout + r.stderr)
    r = run([wj, "--exclude", "Assemble", "--poll", 1], renv)
    check("wait: jobs 502, check runs complete -> 0", r.returncode == 0, r.stdout + r.stderr)
    (t / "crfail").write_text("")
    r = run([rj, "1", "abc"], renv)
    check("run_jobs: both endpoints fail -> 1", r.returncode == 1, r.stdout + r.stderr)
    stub(t / "bin3", "gh", 'echo "HTTP 403: Resource not accessible" >&2; exit 1\n')
    r = run([rj, "1", "abc"], dict(renv, PATH=f"{t / 'bin3'}:{env['PATH']}"))
    check("run_jobs: a 403 on the jobs endpoint is retried through check runs, not refused", r.returncode == 1, r.stderr)
    stub(t / "bin4", "gh", 'echo "HTTP 404: Not Found" >&2; exit 1\n')
    r = run([rj, "1", "abc"], dict(renv, PATH=f"{t / 'bin4'}:{env['PATH']}"))
    check("run_jobs: a 404 on the jobs endpoint -> 3", r.returncode == 3, r.stderr)
    r = run([wj, "--expect", "x"], wenv)
    check("wait: bad integer argument -> 2", r.returncode == 2, r.stderr)

# release_draft.sh: gh is a stub that answers `release view` from release.json through the real jq
# (the --jq filter included) and `api .../runs/N` from runs/N; a missing runs/N file is a 404.
with tempfile.TemporaryDirectory(prefix="draft_") as t:
    t = Path(t)
    (t / "bin").mkdir()
    (t / "runs").mkdir()
    stub(t / "bin", "gh", f"""
jqf=""; prev=""; for a in "$@"; do [ "$prev" = --jq ] && jqf="$a"; prev="$a"; done
echo "$*" >> "{t}/calls"
case "$1 $2" in
  "release view")
    [ -f "{t}/view_err" ] && {{ cat "{t}/view_err" >&2; exit 1; }}
    [ -f "{t}/release.json" ] || {{ echo "release not found" >&2; exit 1; }}
    jq -r "$jqf" "{t}/release.json" ;;
  "api repos/"*)
    n="${{2##*/}}"
    [ -f "{t}/runs/$n" ] || {{ echo "gh: Not Found (HTTP 404)" >&2; exit 1; }}
    head -1 "{t}/runs/$n"; tail -n +2 "{t}/runs/$n" > "{t}/runs/$n.next"; [ -s "{t}/runs/$n.next" ] && mv "{t}/runs/$n.next" "{t}/runs/$n" || rm -f "{t}/runs/$n.next" ;;
esac
""")
    denv = dict(os.environ, PATH=f"{t / 'bin'}:{os.environ['PATH']}", GITHUB_REPOSITORY="o/r", NET_RETRY_SLEEP="0")
    rd = HERE / "release_draft.sh"
    notes = "Automated build.\n\nCUDA note."

    def release(draft, owner=None):
        body = notes + (f"\n\n<!-- unsloth-prebuilt-run: {owner} -->" if owner else "")
        (t / "release.json").write_text(json.dumps({"isDraft": draft, "body": body}))

    r = run([rd, "b1-mix-x", "100", 0, 0], denv)
    check("release_draft: no release -> create", r.returncode == 0 and r.stdout == "create\n", r.stdout + r.stderr)
    release(False, 99)
    r = run([rd, "b1-mix-x", "100", 0, 0], denv)
    check("release_draft: published release -> published", r.returncode == 0 and r.stdout == "published\n", r.stdout + r.stderr)
    release(True)
    r = run([rd, "b1-mix-x", "100", 0, 0], denv)
    check("release_draft: unmarked draft -> delete", r.returncode == 0 and r.stdout == "delete\n", r.stdout + r.stderr)
    release(True, 100)
    r = run([rd, "b1-mix-x", "100", 0, 0], denv)
    check("release_draft: this run's draft -> delete", r.returncode == 0 and r.stdout == "delete\n", r.stdout + r.stderr)
    release(True, 99)
    (t / "runs" / "99").write_text("completed\n")
    r = run([rd, "b1-mix-x", "100", 0, 0], denv)
    check("release_draft: draft of a finished run -> delete", r.returncode == 0 and r.stdout == "delete\n", r.stdout + r.stderr)
    (t / "runs" / "99").write_text("in_progress\n")
    r = run([rd, "b1-mix-x", "100", 0, 0], denv)
    check("release_draft: draft of a live run -> 1, never delete",
          r.returncode == 1 and "delete" not in r.stdout and "not deleting" in r.stderr, r.stdout + r.stderr)
    (t / "runs" / "99").write_text("in_progress\nqueued\ncompleted\n")
    r = run([rd, "b1-mix-x", "100", 1, 0], denv)
    check("release_draft: waits for the draft's run to finish -> delete", r.returncode == 0 and r.stdout == "delete\n",
          r.stdout + r.stderr)
    (t / "runs" / "99").unlink()
    r = run([rd, "b1-mix-x", "100", 0, 0], denv)
    check("release_draft: draft of a deleted run (404) -> delete", r.returncode == 0 and r.stdout == "delete\n", r.stdout + r.stderr)
    (t / "view_err").write_text("HTTP 502: Bad Gateway\n")
    r = run([rd, "b1-mix-x", "100", 0, 0], denv)
    check("release_draft: release lookup 502 -> 1 after retries",
          r.returncode == 1 and r.stdout == "" and (t / "calls").read_text().count("release view") >= 4, r.stdout + r.stderr)

# prune_ccache.sh: gh answers the cache list from caches.tsv and records each DELETE.
with tempfile.TemporaryDirectory(prefix="prune_") as t:
    t = Path(t)
    (t / "bin").mkdir()
    stub(t / "bin", "gh", f"""case "$*" in
  *"-X DELETE"*) echo "${{4##*/}}" >> "{t}/deleted" ;;
  *actions/caches*) cat "{t}/caches.tsv" ;;
esac
""")
    penv = dict(os.environ, PATH=f"{t / 'bin'}:{os.environ['PATH']}", GITHUB_REPOSITORY="o/r", NET_RETRY_SLEEP="0")
    penv.pop("GITHUB_STEP_SUMMARY", None)
    P = "ccache-cuda-12.8.0-x64-cuda12-portable"
    MB = 1048576

    def prune(rows):
        """rows: (id, created, size, key) on refs/heads/master; returns the deleted ids."""
        (t / "caches.tsv").write_text("".join(f"{i}\t{c}\t{sz}\trefs/heads/master\tv1\t{k}\n" for i, c, sz, k in rows))
        (t / "deleted").write_text("")
        r = run([HERE / "prune_ccache.sh", "--keep", 1, "--limit-gb", 100], penv)
        return r, sorted((t / "deleted").read_text().split())

    # 12-04: run 47230734467's complete save, then the cancelled hedge's partial one a minute later.
    r, gone = prune([("1", "2026-12-04T01:55:00Z", 1381 * MB, f"{P}-ok-b12966-mix-e49c75f-47230734467-1"),
                     ("2", "2026-12-04T01:56:00Z", 300 * MB, f"{P}-b12966-mix-e49c75f-47240660588-1")])
    check("prune: a complete -ok save survives a newer partial; the partial goes", r.returncode == 0 and gone == ["2"],
          r.stdout + r.stderr + str(gone))
    r, gone = prune([("1", "2026-12-03T01:00:00Z", MB, f"{P}-ok-b12960-mix-aaaaaaa-100-1"),
                     ("2", "2026-12-04T01:00:00Z", MB, f"{P}-ok-b12966-mix-e49c75f-200-1"),
                     ("3", "2026-12-04T02:00:00Z", MB, f"{P}-b12966-mix-e49c75f-300-2")])
    check("prune: newest -ok kept, older -ok and newer legacy deleted", gone == ["1", "3"], r.stdout + r.stderr + str(gone))
    r, gone = prune([("1", "2026-12-03T01:00:00Z", MB, f"{P}-b12960-mix-aaaaaaa-100-1"),
                     ("2", "2026-12-04T01:00:00Z", MB, f"{P}-b12966-mix-e49c75f-200-1"),
                     ("3", "2026-12-04T01:00:00Z", MB, "sccache-other-key")])
    check("prune: legacy only -> newest kept as before, non-ccache untouched", gone == ["1"], r.stdout + r.stderr + str(gone))
    r, gone = prune([("1", "2026-12-04T01:55:00Z", MB, f"{P}-ok-b12966-mix-e49c75f-1-1"),
                     ("2", "2026-12-04T01:00:00Z", MB, "ccache-cpu-linux-x64-b12966-mix-e49c75f-1-1"),
                     ("3", "2026-12-04T01:56:00Z", MB, "ccache-shard1-cuda-12.8.0-x64-cuda12-portable-b12966-mix-e49c75f-1-1")])
    check("prune: families are independent (an -ok one never removes another family's legacy)", gone == [],
          r.stdout + r.stderr + str(gone))

print(f"\n{len(FAILS)} failure(s)" if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)
