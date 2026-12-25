#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Tests for additive_merge.py. Run: python3 scripts/unsloth/test_additive_merge.py

Every case builds a real git conflict rather than a hand-written one, so the
markers are exactly what git produces.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "additive_merge.py"
FAILS = []


def check(name, cond, extra=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  :: {extra}" if extra and not cond else ""))
    if not cond:
        FAILS.append(name)


def git(repo, *args, **kw):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          cwd=repo, capture_output=True, text=True, **kw)


def make_conflict(base_txt, ours_txt, theirs_txt):
    """Build a real git conflict, return (repo, conflicted file path)."""
    d = Path(tempfile.mkdtemp(prefix="am_"))
    git(d, "init", "-q", "-b", "main")
    f = d / "f.c"
    f.write_text(base_txt)
    git(d, "add", "-A"); git(d, "commit", "-qm", "base")
    git(d, "checkout", "-qb", "side")
    f.write_text(theirs_txt)
    git(d, "add", "-A"); git(d, "commit", "-qm", "theirs")
    git(d, "checkout", "-q", "main")
    f.write_text(ours_txt)
    git(d, "add", "-A"); git(d, "commit", "-qm", "ours")
    git(d, "-c", "merge.conflictStyle=diff3", "merge", "side")
    return d, f


def run(repo, *extra):
    rep = repo / "r.json"
    p = subprocess.run([sys.executable, str(SCRIPT), "--repo", str(repo), "--report", str(rep), *extra],
                       capture_output=True, text=True)
    return p.returncode, json.loads(rep.read_text()) if rep.exists() else {}


# --- 1. pure add/add: the real recurring shape ------------------------------
base = "switch (arch) {\n    case A:\n        break;\n}\n"
ours = "switch (arch) {\n    case A:\n    case LLM_ARCH_INKLING:\n        break;\n}\n"
theirs = "switch (arch) {\n    case A:\n    case LLM_ARCH_DEEPSEEK4:\n        break;\n}\n"
repo, f = make_conflict(base, ours, theirs)
rc, rep = run(repo)
txt = f.read_text()
check("add/add resolves", rc == 0 and rep["ok"], rep)
check("add/add unions both labels",
      "LLM_ARCH_DEEPSEEK4" in txt and "LLM_ARCH_INKLING" in txt and "<<<<" not in txt, txt)
check("add/add puts upstream first (matches hand repin)",
      txt.index("DEEPSEEK4") < txt.index("INKLING"), txt)
check("add/add stages the file",
      git(repo, "diff", "--name-only", "--diff-filter=U").stdout.strip() == "")

# --- 2. edit/edit on a shared line: must refuse -----------------------------
base = "if (a == X || a == Y) {\n"
ours = "if (a == X || a == Y || a == KIMI) {\n"
theirs = "if (a == X || a == Y || a == MINIMAX) {\n"
repo, f = make_conflict(base, ours, theirs)
rc, rep = run(repo)
check("edit/edit refuses", rc == 1 and not rep["ok"])
check("edit/edit says why", "base is not empty" in (rep["refused"][0]["reason"] if rep["refused"] else ""),
      rep)
check("edit/edit leaves markers in place", "<<<<" in f.read_text())

# --- 3. same line added twice: must refuse, not duplicate -------------------
base = "a\nz\n"
ours = "a\ncase FOO:\n    break;\nz\n"
theirs = "a\ncase FOO:\n    break;\nz\n"
repo, f = make_conflict(base, ours, theirs)
rc, rep = run(repo)
check("identical add/add is not a conflict at all", rc == 1 and "no conflicted files" in json.dumps(rep))

base = "a\nz\n"
ours = "a\nstatic void helper() {\n    log(\"same\");\n}\nz\n"
theirs = "a\nstatic void helper2() {\n    log(\"same\");\n}\nz\n"
repo, f = make_conflict(base, ours, theirs)
rc, rep = run(repo)
check("overlapping add/add refuses on shared CONTENT",
      rc == 1 and "made twice" in json.dumps(rep), rep)
reason = rep["refused"][0]["reason"] if rep.get("refused") else ""
check("overlapping add/add names the content line, not the braces",
      reason.endswith('twice: log("same");'), reason)

# --- 3b. two independent case arms: braces are shared, content is not -------
# The real tools/mtmd/clip.cpp shape. Refusing this on `{` and `} break;` is
# what took the 09-02 nightly's last pin down.
base = "switch (t) {\n}\n"
ours = ("switch (t) {\n    case PROJECTOR_TYPE_KIMIK3:\n        {\n"
        "            builder = std::make_unique<clip_graph_kimik3>(ctx, img);\n"
        "        } break;\n}\n")
theirs = ("switch (t) {\n    case PROJECTOR_TYPE_DEEPSEEK4V:\n        {\n"
          "            builder = std::make_unique<clip_graph_deepseek4v>(ctx, img);\n"
          "        } break;\n}\n")
repo, f = make_conflict(base, ours, theirs)
rc, rep = run(repo)
txt = f.read_text()
check("independent case arms resolve despite shared braces", rc == 0 and rep["ok"], rep)
check("independent case arms keep both", "KIMIK3" in txt and "DEEPSEEK4V" in txt and "<<<<" not in txt, txt)
check("independent case arms keep both bodies once",
      txt.count("} break;") == 2 and txt.count("clip_graph_kimik3") == 1, txt)

# --- 3b2. two case arms that share a body line, which is a coincidence ------
# The clip.cpp shape after upstream landed DEEPSEEK4V: both arms set the same
# rope_theta, and refusing on that is the shared-line check backwards.
base = "switch (t) {\n}\n"
ours = ("switch (t) {\n    case PROJECTOR_TYPE_KIMIK3:\n        {\n"
        "            hparams.image_resize_algo = RESIZE_ALGO_BILINEAR;\n"
        "            hparams.rope_theta = 10000.0f;\n        } break;\n}\n")
theirs = ("switch (t) {\n    case PROJECTOR_TYPE_DEEPSEEK4V:\n        {\n"
          "            hparams.image_resize_algo = RESIZE_ALGO_BICUBIC;\n"
          "            hparams.rope_theta = 10000.0f;\n        } break;\n}\n")
repo, f = make_conflict(base, ours, theirs)
rc, rep = run(repo)
txt = f.read_text()
check("case arms with a coincidentally shared body line resolve", rc == 0 and rep["ok"], rep)
check("case arms with a shared body line keep both arms",
      txt.count("rope_theta") == 2 and "KIMIK3" in txt and "DEEPSEEK4V" in txt, txt)

# --- 3b3. the SAME arm added twice keeps its label, so it still refuses -----
base = "switch (t) {\n}\n"
ours = ("switch (t) {\n    case PROJECTOR_TYPE_KIMIK3:\n        {\n"
        "            hparams.rope_theta = 10000.0f;\n        } break;\n}\n")
theirs = ("switch (t) {\n    case PROJECTOR_TYPE_KIMIK3:\n        {\n"
          "            hparams.rope_theta = 50000.0f;\n        } break;\n}\n")
repo, f = make_conflict(base, ours, theirs)
rc, rep = run(repo)
check("the same case label on both sides still refuses",
      rc == 1 and "made twice" in json.dumps(rep), rep)

# --- 3b4. only one side is case arms: no label proof, ordinary rules apply --
base = "a\nz\n"
ours = "a\ncase FOO:\n    f(1);\n    break;\nz\n"
theirs = "a\nstatic void helper() { f(1); }\nz\n"
repo, f = make_conflict(base, ours, theirs)
rc, rep = run(repo)
check("one side not a case arm falls back to the shared-line check",
      rc == 0 and rep["ok"], rep)

base = "a\nz\n"
ours = "a\ncase FOO:\n    f(1);\n    break;\nz\n"
theirs = "a\nstatic void helper();\n    f(1);\nz\n"
repo, f = make_conflict(base, ours, theirs)
rc, rep = run(repo)
check("one side not a case arm still refuses on a shared content line",
      rc == 1 and "made twice" in json.dumps(rep), rep)

# --- 3c. one side adds only scaffolding: nothing distinguishes the two ------
base = "a\nz\n"
ours = "a\n}\nz\n"
theirs = "a\ncase BAR:\n    break;\nz\n"
repo, f = make_conflict(base, ours, theirs)
rc, rep = run(repo)
check("scaffolding-only addition refuses",
      rc == 1 and "scaffolding" in json.dumps(rep), rep)

# --- 3d. two distinct struct definitions sharing an override: union ---------
# The real tools/mtmd/mtmd-audio.h collision: Inkling and Muse Spark each add an
# audio preprocessor at the same spot, and both declare the same preprocess()
# override, which the shared-line check read as one change made twice.
base = "struct a {\n};\n\nstruct z {\n};\n"
ours = ("struct a {\n};\n\n"
        "// Inkling dMel: 100 ms Slaney-mel magnitude windows at a 50 ms hop.\n"
        "struct mtmd_audio_preprocessor_inkling : mtmd_audio_preprocessor {\n"
        "    void initialize() override;\n"
        "    bool preprocess(const float * samples, size_t n_samples) const override;\n"
        "private:\n    mtmd_audio_cache cache;\n};\n\n"
        "struct z {\n};\n")
theirs = ("struct a {\n};\n\n"
          "struct mtmd_audio_preprocessor_muse_spark_audio : mtmd_audio_preprocessor {\n"
          "    void initialize() override {}\n"
          "    bool preprocess(const float * samples, size_t n_samples) const override;\n"
          "};\n\n"
          "struct z {\n};\n")
repo, f = make_conflict(base, ours, theirs)
rc, rep = run(repo)
txt = f.read_text()
check("distinct struct definitions with a shared override resolve", rc == 0 and rep["ok"], rep)
check("distinct struct definitions keep both, upstream first",
      "muse_spark_audio" in txt and "inkling" in txt and txt.count("preprocess(") == 2
      and txt.index("muse_spark_audio") < txt.index("inkling") and "<<<<" not in txt, txt)

# --- 3e. the same struct added on both sides still refuses ------------------
ours = "struct a {\n};\n\nstruct foo {\n    int x;\n    int y;\n};\n\nstruct z {\n};\n"
theirs = "struct a {\n};\n\nstruct foo {\n    int x;\n};\n\nstruct z {\n};\n"
repo, f = make_conflict(base, ours, theirs)
rc, rep = run(repo)
check("the same struct name on both sides still refuses",
      rc == 1 and "made twice" in json.dumps(rep), rep)

# --- 4. one file good, one file bad: refuse the whole merge ----------------
d = Path(tempfile.mkdtemp(prefix="am_"))
git(d, "init", "-q", "-b", "main")
(d / "good.c").write_text("x\ny\n")
(d / "bad.c").write_text("if (a || b) {\n")
git(d, "add", "-A"); git(d, "commit", "-qm", "base")
git(d, "checkout", "-qb", "side")
(d / "good.c").write_text("x\ncase UP:\ny\n")
(d / "bad.c").write_text("if (a || b || up) {\n")
git(d, "add", "-A"); git(d, "commit", "-qm", "theirs")
git(d, "checkout", "-q", "main")
(d / "good.c").write_text("x\ncase MINE:\ny\n")
(d / "bad.c").write_text("if (a || b || mine) {\n")
git(d, "add", "-A"); git(d, "commit", "-qm", "ours")
git(d, "-c", "merge.conflictStyle=diff3", "merge", "side")
rc, rep = run(d)
check("mixed: overall refuses", rc == 1 and not rep["ok"])
check("mixed: both files still unmerged in the index",
      {ln.split("\t")[-1] for ln in git(d, "ls-files", "-u").stdout.splitlines()} == {"good.c", "bad.c"},
      git(d, "ls-files", "-u").stdout)
check("mixed: the resolvable file is NOT half-written",
      "<<<<" in (d / "good.c").read_text(), (d / "good.c").read_text())

# --- 5. dry-run writes nothing --------------------------------------------
base = "switch (arch) {\n    case A:\n        break;\n}\n"
ours = "switch (arch) {\n    case A:\n    case MINE:\n        break;\n}\n"
theirs = "switch (arch) {\n    case A:\n    case UP:\n        break;\n}\n"
repo, f = make_conflict(base, ours, theirs)
before = f.read_text()
rc, rep = run(repo, "--dry-run")
check("dry-run reports ok", rc == 0 and rep["ok"])
check("dry-run does not touch the file", f.read_text() == before)

# --- 6. merge-resolutions.json: an answer a person gave, for exactly that text in exactly that file -----
sys.path.insert(0, str(SCRIPT.parent))
import additive_merge as am  # noqa: E402

UP, OLD, END = "int k = 2; // upstream\n", "int k = 1; // upstream\n", "#endif\n"
ONE = {"file": "s/x.comp", "base": "b1", "upstream": "https://github.com/ggml-org/llama.cpp/pull/1", "pin": "unslothai#1", "why": "test", "date": "2026-12-24",
       "ours": [UP[:-1]], "theirs": [OLD[:-1], END[:-1]], "resolution": [UP[:-1], END[:-1]]}


def conflict(*regions, base=OLD):
    p = Path(tempfile.mkdtemp(prefix="amr_")) / "x"
    p.write_text("a\n" + "".join(f"<<<<<<< HEAD\n{o}||||||| base\n{base}=======\n{t}>>>>>>> pin\nz\n" for o, t in regions))
    return p


def decide(p, name="s/x.comp", entries=(ONE,)):
    d = p.parent / "merge-resolutions.json"
    d.write_text(json.dumps({"resolutions": list(entries)}))
    try:
        return am.decide_file(p, name, am.load_recorded(d))
    except (am.Unresolvable, ValueError) as e:
        return str(e)


got = decide(conflict((UP, OLD + END)))
check("a recorded conflict gets the recorded answer", got[0] == f"a\n{UP}{END}z\n" and got[1][0]["recorded"] == 1, got)
check("whatever base git made up", decide(conflict((UP, OLD + END), base=OLD + ">>>>>>>>> Temporary merge branch 2\n"))[0] == f"a\n{UP}{END}z\n")
for what, o, t, name in (("one character more on our side", UP.replace("2", "22"), OLD + END, "s/x.comp"),
                         ("one character more on theirs", UP, OLD + END.replace("f", "f "), "s/x.comp"),
                         ("one line more", UP + "int more;\n", OLD + END, "s/x.comp"),
                         ("the sides swapped", OLD + END, UP, "s/x.comp"), ("the same text in another file", UP, OLD + END, "t/x.comp")):
    got = decide(conflict((o, t)), name)
    check(f"{what}: refused as before", isinstance(got, str) and "not empty" in got, got)
got = decide(conflict((UP, OLD + END), (UP, OLD + "int unknown;\n")))
check("half known: the file is refused as a whole", isinstance(got, str) and "not empty" in got, got)
for k in am.FIELDS:
    got = decide(conflict((UP, OLD + END)), entries=[{**ONE, k: "" if isinstance(ONE[k], str) else []}])
    check(f"an entry without {k} is an error", isinstance(got, str) and f"entry 1 has no {k}" in got, got)
# an answer that keeps less than both sides: the removal is only right on the text it was written for, so the entry names the base
GONE = {**ONE, "ours": UP.splitlines(), "theirs": [], "resolution": UP.splitlines(), "base_lines": OLD.splitlines()}
got = decide(conflict((UP, "")), entries=[GONE])
check("an empty side with the recorded base gets the answer", got[0] == f"a\n{UP}z\n" and got[1][0]["recorded"] == 1, got)
got = decide(conflict((UP, ""), base=OLD + "int more;\n"), entries=[GONE])
check("an empty side with another base: refused", isinstance(got, str) and "not empty" in got, got)
got = decide(conflict((UP, "")), entries=[{k: v for k, v in GONE.items() if k != "base_lines"}])
check("an empty side without base_lines is an error", isinstance(got, str) and "entry 1 has no theirs" in got, got)
check("two entries for the same text are an error", "entries 1 and 2 answer the same text" in str(decide(conflict((UP, OLD)), entries=[ONE, {**ONE, "resolution": ["x"]}])))
check("no file, no answers", am.load_recorded(Path("/nonexistent/r.json")) == {} and am.stale("", Path("/nonexistent/r.json")) == [])
check("the shipped file is valid", all(am.load_recorded().values()))

# the script as a whole, beside its own copy of the file, in a tree that has no scripts/unsloth
own = Path(tempfile.mkdtemp(prefix="amo_")); (own / "additive_merge.py").write_text(SCRIPT.read_text())
b, o, t = f"x\n{OLD}y\n", f"x\n{UP}y\n", f"x\n{OLD}{END}y\n"
def whole(second=None):
    repo, f = make_conflict(b, o, t)
    if second:                      # a second conflicted file that nobody has an answer for
        git(repo, "merge", "--abort"); g = repo / "g.c"
        git(repo, "checkout", "-q", "side"); g.write_text(b.replace("1", "7")); git(repo, "add", "-A"); git(repo, "commit", "-qm", "g")
        git(repo, "checkout", "-q", "main"); g.write_text(b.replace("1", "8")); git(repo, "add", "-A"); git(repo, "commit", "-qm", "g")
        git(repo, "-c", "merge.conflictStyle=diff3", "merge", "side")
    return repo, f, subprocess.run([sys.executable, str(own / "additive_merge.py")], cwd=repo, capture_output=True, text=True)
(own / "merge-resolutions.json").write_text(json.dumps({"resolutions": [{**ONE, "file": "f.c"}, {**ONE, "file": "other.c"}]}))
repo, f, r = whole()
check("the script finds the file beside itself and says what it used", r.returncode == 0 and f.read_text() == f"x\n{UP}{END}y\n" and "recorded answer 1 used for f.c" in r.stdout, r.stdout + r.stderr)
log = own / "log"; log.write_text(r.stdout)
r = subprocess.run([sys.executable, str(own / "additive_merge.py"), "--stale", str(log)], capture_output=True, text=True)
check("an unused entry is a warning, not a failure", r.returncode == 0 and r.stdout.count("::warning::") == 1 and "entry 2" in r.stdout and "other.c" in r.stdout, r.stdout)
repo, f, r = whole(second=True)
check("half known across files: nothing is written, nothing is reported as used", r.returncode == 1 and "<<<<<<<" in f.read_text() and "used for" not in r.stdout, r.stdout + r.stderr)

print()
print(f"{len(FAILS)} failure(s)" + (": " + ", ".join(FAILS) if FAILS else ""))
sys.exit(1 if FAILS else 0)
