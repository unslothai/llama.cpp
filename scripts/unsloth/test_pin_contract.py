#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Tests for pin_contract.py. Run: python3 scripts/unsloth/test_pin_contract.py

Every case builds a real repository with a real base tag, a real pin branch and
a real merge, then damages the merged tree the way a bad resolution damages it.
A hand-written fixture would only prove the checker reads its own output format.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import license_header  # noqa: E402

SCRIPT = Path(__file__).resolve().parent / "pin_contract.py"
FAILS = []


def check(name, cond, extra=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  :: {extra}" if extra and not cond else ""))
    if not cond:
        FAILS.append(name)


def git(repo, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          cwd=repo, capture_output=True, text=True)


ARCH_H_BASE = """\
enum llm_arch {
    LLM_ARCH_LLAMA,
    LLM_ARCH_UNKNOWN,
};
"""
MODEL_CPP_BASE = """\
void build_model(llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_LLAMA:
            build_llama();
            break;
    }
}
"""


def make_repo():
    """A base tag `b1` plus a pin branch adding one architecture, merged."""
    d = Path(tempfile.mkdtemp(prefix="pc_"))
    git(d, "init", "-q", "-b", "main")
    (d / "src").mkdir()
    (d / "src" / "llama-arch.h").write_text(ARCH_H_BASE)
    (d / "src" / "llama-model.cpp").write_text(MODEL_CPP_BASE)
    git(d, "add", "-A"); git(d, "commit", "-qm", "base")
    git(d, "tag", "b1")

    git(d, "checkout", "-qb", "pin")
    (d / "src" / "llama-arch.h").write_text(
        ARCH_H_BASE.replace("    LLM_ARCH_UNKNOWN,",
                            "    LLM_ARCH_INKLING,\n    LLM_ARCH_UNKNOWN,"))
    (d / "src" / "llama-model.cpp").write_text(
        MODEL_CPP_BASE.replace("    }\n}",
                               "        case LLM_ARCH_INKLING:\n"
                               "            build_inkling_with_banded_bias();\n"
                               "            break;\n    }\n}"))
    (d / "src" / "inkling.cpp").write_text(
        "void build_inkling_with_banded_bias() { do_the_banded_thing(); }\n")
    git(d, "add", "-A"); git(d, "commit", "-qm", "add inkling")
    sha = git(d, "rev-parse", "HEAD").stdout.strip()

    git(d, "checkout", "-q", "main")
    git(d, "merge", "-q", "--no-ff", "--no-edit", "-m", "merge pin", "pin")

    # Outside the work tree on purpose: a test that commits after this would
    # otherwise sweep the pin file into the pin's own diff.
    pr_set = Path(tempfile.mkdtemp(prefix="pcset_")) / "pr-set.json"
    pr_set.write_text(json.dumps({"prs": [
        f"https://github.com/unslothai/llama.cpp/pull/1/commits/{sha}"]}))
    return d, pr_set, sha


def run_once(repo, pr_set, *extra):
    rep = repo / "r.json"
    rep.unlink(missing_ok=True)
    p = subprocess.run([sys.executable, str(SCRIPT), "--root", str(repo),
                        "--pr-set", str(pr_set), "--base", "b1",
                        "--report", str(rep), *extra],
                       capture_output=True, text=True)
    return p.returncode, rep.read_text() if rep.exists() else "{}", p.stdout, p.stderr


def run(repo, pr_set, *extra):
    """Every case runs in one process and in three; both must say exactly the same."""
    one, many = (run_once(repo, pr_set, *extra, "--jobs", n) for n in ("1", "3"))
    if one != many:
        check("--jobs does not change the verdict, the report or the log", False, (one, many))
    return one[0], json.loads(one[1]), one[3]


# --- 1. an intact merge passes -------------------------------------------
repo, pr_set, sha = make_repo()
rc, rep, err = run(repo, pr_set)
check("intact merge passes", rc == 0 and rep["ok"], err)
check("intact merge finds the new arch",
      "LLM_ARCH_INKLING" in json.dumps(rep["pins"][0]["symbols"]), rep)
check("intact merge reports no notices", rep["notices"] == [], rep)

# --- 2. the arm is dropped from ONE file: a tree-wide grep would pass ------
# The real shape: LLM_ARCH_INKLING survives in the enum and the dispatch arm
# that makes it do anything is gone.
repo, pr_set, sha = make_repo()
p = repo / "src" / "llama-model.cpp"
p.write_text(MODEL_CPP_BASE)
rc, rep, err = run(repo, pr_set)
check("a dropped dispatch arm fails", rc == 1 and not rep["ok"], err)
check("the failure names the file, not just the symbol",
      any("llama-model.cpp" in x for x in rep["pins"][0]["problems"]), rep)
check("the enum copy of the symbol does not rescue it",
      "LLM_ARCH_INKLING" in (repo / "src" / "llama-arch.h").read_text())

# --- 3. a whole added file goes missing ----------------------------------
repo, pr_set, sha = make_repo()
(repo / "src" / "inkling.cpp").unlink()
rc, rep, err = run(repo, pr_set)
check("a missing added file fails", rc == 1, err)
check("the failure names the file",
      any("inkling.cpp" in x for x in rep["pins"][0]["problems"]), rep)

# --- 4. a hunk is eaten without touching a symbol -------------------------
repo, pr_set, sha = make_repo()
(repo / "src" / "inkling.cpp").write_text(
    "void build_inkling_with_banded_bias() { }\n")   # body gone, name kept
rc, rep, err = run(repo, pr_set)
check("an eaten body fails on line survival", rc == 1, err)
check("line survival names what went missing",
      any("do_the_banded_thing" in x for x in rep["pins"][0]["problems"]), rep)

# --- 5. redundancy: the base already has everything the pin adds ----------
# Built the way it happens for real: upstream lands the same work, so the base
# tag has it and the pin is not an ancestor of anything.
d = Path(tempfile.mkdtemp(prefix="pc_"))
git(d, "init", "-q", "-b", "main")
(d / "src").mkdir()
(d / "src" / "f.cpp").write_text("int a() { return 1; }\n")
git(d, "add", "-A"); git(d, "commit", "-qm", "root")
git(d, "checkout", "-qb", "pin")
(d / "src" / "f.cpp").write_text(
    "int a() { return 1; }\nint the_new_helper() { return 42; }\n")
git(d, "add", "-A"); git(d, "commit", "-qm", "pin work")
sha5 = git(d, "rev-parse", "HEAD").stdout.strip()
git(d, "checkout", "-q", "main")
(d / "src" / "f.cpp").write_text(                    # upstream squashed the same work
    "int a() { return 1; }\nint the_new_helper() { return 42; }\n")
git(d, "add", "-A"); git(d, "commit", "-qm", "upstream squash of the same change")
git(d, "tag", "b1")
ps5 = Path(tempfile.mkdtemp(prefix="pcset_")) / "pr-set.json"
ps5.write_text(json.dumps({"prs": [
    f"https://github.com/unslothai/llama.cpp/pull/1/commits/{sha5}"]}))
rc, rep, err = run(d, ps5)
check("a pin the base already carries is reported", rep["notices"], rep)
check("redundancy says to delete the entry",
      "deleted from pr-set.json" in " ".join(rep["notices"]), rep)
check("redundancy is NOT fatal", rc == 0, err)

# --- 6. --emit checks nothing ---------------------------------------------
repo, pr_set, sha = make_repo()
(repo / "src" / "inkling.cpp").unlink()
rc, rep, err = run(repo, pr_set, "--emit")
check("--emit does not check", rc == 0 and rep["ok"], err)
check("--emit still derives the contract",
      rep["pins"][0]["added_files"] == ["src/inkling.cpp"], rep)

# --- 7. a comment is not a contract ---------------------------------------
# unslothai#70 has a comment naming GGML_OP_SSM_SCAN to say it does NOT use it.
# Holding comment wording would fail the moment upstream rewords it.
repo, pr_set, sha = make_repo()
git(repo, "checkout", "-q", "pin")
(repo / "src" / "note.cpp").write_text(
    "// unlike LLM_ARCH_MISTRAL this one does its own thing\nint g() { return 0; }\n")
git(repo, "add", "-A"); git(repo, "commit", "-qm", "comment")
sha7 = git(repo, "rev-parse", "HEAD").stdout.strip()
git(repo, "checkout", "-q", "main")
git(repo, "merge", "-q", "--no-ff", "--no-edit", "-m", "m2", "pin")
(repo / "src" / "note.cpp").write_text(              # comment reworded, code kept
    "// this one does its own thing\nint g() { return 0; }\n")
pr_set.write_text(json.dumps({"prs": [
    f"https://github.com/unslothai/llama.cpp/pull/1/commits/{sha7}"]}))
rc, rep, err = run(repo, pr_set)
check("a reworded comment does not fail the pin", rc == 0, err)
check("no symbol was harvested from the comment",
      "LLM_ARCH_MISTRAL" not in json.dumps(rep["pins"][0]["symbols"]), rep)

d = Path(tempfile.mkdtemp(prefix="pc_"))
git(d, "init", "-q", "-b", "main")
(d / "ggml").mkdir()
OPS_BASE = ('#define RPC_PROTO_PATCH_VERSION    0\n'
            'enum ggml_op {\n    GGML_OP_NONE,\n    GGML_OP_COUNT,\n};\nstatic_assert(GGML_OP_COUNT == 1, "GGML_OP_COUNT != 1");\n')
(d / "ggml" / "ggml.c").write_text(OPS_BASE)
git(d, "add", "-A"); git(d, "commit", "-qm", "base"); git(d, "tag", "b1")
shas = []
for op in ("GGML_OP_BANDED", "GGML_OP_MOE_CACHE"):
    git(d, "checkout", "-qb", op, "b1")
    (d / "ggml" / "ggml.c").write_text(
        OPS_BASE.replace("    GGML_OP_COUNT,", f"    {op},\n    GGML_OP_COUNT,")
        .replace("== 1, \"GGML_OP_COUNT != 1\"", "== 2, \"GGML_OP_COUNT != 2\"")
        .replace("VERSION    0", "VERSION    1"))
    (d / "ggml" / f"{op.lower()}.c").write_text(f"int {op.lower()}_kernel_entry(void) {{ return 7; }}\n")
    git(d, "add", "-A"); git(d, "commit", "-qm", op)
    shas.append(git(d, "rev-parse", "HEAD").stdout.strip())
git(d, "checkout", "-q", "main")
for op in ("GGML_OP_BANDED", "GGML_OP_MOE_CACHE"):
    r = git(d, "merge", "-q", "--no-ff", "--no-edit", "-m", f"merge {op}", op)
    if r.returncode:
        (d / "ggml" / "ggml.c").write_text(
            OPS_BASE.replace("    GGML_OP_COUNT,", "    GGML_OP_BANDED,\n    GGML_OP_MOE_CACHE,\n    GGML_OP_COUNT,")
            .replace("== 1, \"GGML_OP_COUNT != 1\"", "== 2, \"GGML_OP_COUNT != 2\"")
        .replace("VERSION    0", "VERSION    1"))
        git(d, "add", "-A"); git(d, "commit", "-qm", f"merge {op}")
c = d / "ggml" / "ggml.c"
c.write_text(c.read_text().replace("== 2, \"GGML_OP_COUNT != 2\"", "== 3, \"GGML_OP_COUNT != 3\"")
             .replace("VERSION    1", "VERSION    2"))
ps8 = Path(tempfile.mkdtemp(prefix="pcset_")) / "pr-set.json"
ps8.write_text(json.dumps({"prs": [
    f"https://github.com/unslothai/llama.cpp/pull/{i}/commits/{s}" for i, s in enumerate(shas, 1)]}))
rc, rep, err = run(d, ps8)
check("a reconciled op-count assert does not fail the pins", rc == 0, err)
check("the pins still own their new op symbols",
      all(any("GGML_OP_" in x for x in p["symbols"].get("ggml/ggml.c", [])) for p in rep["pins"]), rep)
(d / "ggml" / "ggml_op_banded.c").write_text("int other(void) { return 0; }\n")
rc, rep, err = run(d, ps8)
check("any other lost line still fails", rc == 1 and "ggml_op_banded_kernel_entry" in err, err)

d = Path(tempfile.mkdtemp(prefix="pc_"))
git(d, "init", "-q", "-b", "main")
(d / "ggml").mkdir()
(d / "ggml" / "ggml.c").write_text(OPS_BASE)
git(d, "add", "-A"); git(d, "commit", "-qm", "base"); git(d, "tag", "b1")
git(d, "checkout", "-qb", "rpc", "b1")
(d / "ggml" / "ggml.c").write_text(OPS_BASE.replace("VERSION    0", "VERSION    1")
                                   + "int rpc_new_command_handler(void) { return 3; }\n")
git(d, "add", "-A"); git(d, "commit", "-qm", "rpc change")
sha9 = git(d, "rev-parse", "HEAD").stdout.strip()
git(d, "checkout", "-q", "main")
git(d, "merge", "-q", "--no-ff", "--no-edit", "-m", "merge rpc", "rpc")
ps9 = Path(tempfile.mkdtemp(prefix="pcset_")) / "pr-set.json"
ps9.write_text(json.dumps({"prs": [f"https://github.com/unslothai/llama.cpp/pull/9/commits/{sha9}"]}))
rc, rep, err = run(d, ps9)
check("a non-op PATCH bump that survived passes", rc == 0, err)
c = d / "ggml" / "ggml.c"
c.write_text(c.read_text().replace("VERSION    1", "VERSION    0"))
rc, rep, err = run(d, ps9)
check("a non-op PATCH bump that was lost fails the pin",
      rc == 1 and "RPC_PROTO_PATCH_VERSION" in err, err)

UN_BASE = OPS_BASE + 'static_assert(GGML_UNARY_OP_COUNT == 1, "GGML_UNARY_OP_COUNT != 1");\n'
d = Path(tempfile.mkdtemp(prefix="pc_"))
git(d, "init", "-q", "-b", "main")
(d / "ggml").mkdir()
(d / "ggml" / "ggml.c").write_text(UN_BASE)
git(d, "add", "-A")
git(d, "commit", "-qm", "base")
git(d, "tag", "b1")
git(d, "checkout", "-qb", "unary", "b1")
(d / "ggml" / "ggml.c").write_text(UN_BASE.replace("VERSION    0", "VERSION    1")
                                   .replace("UNARY_OP_COUNT == 1, \"GGML_UNARY_OP_COUNT != 1",
                                            "UNARY_OP_COUNT == 2, \"GGML_UNARY_OP_COUNT != 2"))
git(d, "add", "-A")
git(d, "commit", "-qm", "unary op")
sha10 = git(d, "rev-parse", "HEAD").stdout.strip()
git(d, "checkout", "-q", "main")
git(d, "merge", "-q", "--no-ff", "--no-edit", "-m", "merge unary", "unary")
ps10 = Path(tempfile.mkdtemp(prefix="pcset_")) / "pr-set.json"
ps10.write_text(json.dumps({"prs": [f"https://github.com/unslothai/llama.cpp/pull/10/commits/{sha10}"]}))
c = d / "ggml" / "ggml.c"
c.write_text(c.read_text().replace("UNARY_OP_COUNT == 2, \"GGML_UNARY_OP_COUNT != 2",
                                   "UNARY_OP_COUNT == 3, \"GGML_UNARY_OP_COUNT != 3"))
rc, rep, err = run(d, ps10)
check("a rewritten unary assert does not fail the pin", rc == 0, err)
c.write_text(c.read_text().replace("VERSION    1", "VERSION    0"))
rc, rep, err = run(d, ps10)
check("a unary-only pin whose PATCH bump was lost fails",
      rc == 1 and "RPC_PROTO_PATCH_VERSION" in err, err)

RPC_H = ("#define RPC_PROTO_MAJOR_VERSION    3\n#define RPC_PROTO_MINOR_VERSION    6\n"
         "#define RPC_PROTO_PATCH_VERSION    {p}\n\n\n\n"
         'static_assert(GGML_OP_COUNT == {n}, "GGML_OP_COUNT has changed - update RPC_PROTO_PATCH_VERSION");\n')
ENUM_C = "enum ggml_op {{\n    GGML_OP_NONE,\n{ops}    GGML_OP_COUNT,\n}};\n"
d = Path(tempfile.mkdtemp(prefix="pc_"))
git(d, "init", "-q", "-b", "main")
(d / "ggml").mkdir()
(d / "ggml" / "ggml-rpc.h").write_text(RPC_H.format(p=0, n=1))
(d / "ggml" / "ggml.c").write_text(ENUM_C.format(ops=""))
git(d, "add", "-A"); git(d, "commit", "-qm", "base"); git(d, "tag", "b1")
shas = []
git(d, "checkout", "-qb", "rpconly", "b1")
(d / "ggml" / "ggml-rpc.h").write_text(RPC_H.format(p=1, n=1))
(d / "ggml" / "rpc.c").write_text("int rpc_new_command_handler(void) { return 3; }\n")
git(d, "add", "-A"); git(d, "commit", "-qm", "rpc only"); shas.append(git(d, "rev-parse", "HEAD").stdout.strip())
for op in ("GGML_OP_BANDED", "GGML_OP_MOE_CACHE"):
    git(d, "checkout", "-qb", op, "b1")
    (d / "ggml" / "ggml-rpc.h").write_text(RPC_H.format(p=1, n=2))
    (d / "ggml" / "ggml.c").write_text(ENUM_C.format(ops=f"    {op},\n"))
    git(d, "add", "-A"); git(d, "commit", "-qm", op); shas.append(git(d, "rev-parse", "HEAD").stdout.strip())
git(d, "checkout", "-q", "main")
for b in ("rpconly", "GGML_OP_BANDED", "GGML_OP_MOE_CACHE"):
    if git(d, "merge", "-q", "--no-ff", "--no-edit", b).returncode:
        (d / "ggml" / "ggml.c").write_text(ENUM_C.format(ops="    GGML_OP_BANDED,\n    GGML_OP_MOE_CACHE,\n"))
        git(d, "add", "-A"); git(d, "commit", "-qm", f"merge {b}")
rpc = d / "ggml" / "ggml-rpc.h"
check("(fixture) the three PATCH bumps merged into one", "PATCH_VERSION    1\n" in rpc.read_text(), rpc.read_text())
rpc.write_text(RPC_H.format(p=2, n=3))
ps11 = Path(tempfile.mkdtemp(prefix="pcset_")) / "pr-set.json"
ps11.write_text(json.dumps({"prs": [
    f"https://github.com/unslothai/llama.cpp/pull/{i}/commits/{s}" for i, s in enumerate(shas, 11)]}))
rc, rep, err = run(d, ps11)
check("an RPC-only pin whose PATCH reconcile raised past it passes", rc == 0, err)
rpc.write_text(RPC_H.format(p=0, n=3))
rc, rep, err = run(d, ps11)
check("the RPC-only pin with PATCH back below its bump still fails",
      rc == 1 and "RPC_PROTO_PATCH_VERSION" in err, err)
rpc.write_text(RPC_H.format(p=2, n=3).replace("MINOR_VERSION    6", "MINOR_VERSION    7"))
rc, rep, err = run(d, ps11)
check("a higher PATCH under a different MINOR does not count as the pin's bump",
      rc == 1 and "RPC_PROTO_PATCH_VERSION" in err, err)


def pin_repo(base_files, pin_files, num):
    d = Path(tempfile.mkdtemp(prefix="pc_"))
    git(d, "init", "-q", "-b", "main")
    for files in (base_files, pin_files):
        for rel, body in files.items():
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            (d / rel).write_text(body)
        git(d, "add", "-A")
        git(d, "commit", "-qm", "c")
        if files is base_files:
            git(d, "tag", "b1")
            git(d, "checkout", "-qb", "pin")
    sha = git(d, "rev-parse", "HEAD").stdout.strip()
    git(d, "checkout", "-q", "main")
    git(d, "merge", "-q", "--no-ff", "--no-edit", "-m", "merge pin", "pin")
    ps = Path(tempfile.mkdtemp(prefix="pcset_")) / "pr-set.json"
    ps.write_text(json.dumps({"prs": [f"https://github.com/unslothai/llama.cpp/pull/{num}/commits/{sha}"]}))
    return d, ps


RPC_V = ("#define RPC_PROTO_MAJOR_VERSION    3\n#define RPC_PROTO_MINOR_VERSION    {mi}\n"
         "#define RPC_PROTO_PATCH_VERSION    {p}\n")
OP_H = "enum ggml_op {{\n    GGML_OP_NONE,\n{ops}    GGML_OP_COUNT,\n}};\n"
HANDLER = "int rpc_new_command_handler(void) { return 3; }\n"

d, ps = pin_repo({"ggml/include/ggml-rpc.h": RPC_V.format(mi=6, p=0)},
                 {"ggml/include/ggml-rpc.h": RPC_V.format(mi=6, p=1), "ggml/src/rpc.c": HANDLER}, 12)
h = d / "ggml/include/ggml-rpc.h"
h.write_text("/* a later revision:\n#define RPC_PROTO_PATCH_VERSION    2\n*/\n" + RPC_V.format(mi=6, p=0))
rc, rep, err = run(d, ps)
check("a PATCH named only in a comment does not cover a lost bump",
      rc == 1 and "RPC_PROTO_PATCH_VERSION" in err, err)

ASSERT_C = 'static_assert(GGML_OP_COUNT == 1, "{msg}");\n'
d, ps = pin_repo({"ggml/include/ggml.h": OP_H.format(ops=""), "ggml/include/ggml-rpc.h": RPC_V.format(mi=6, p=0),
                  "ggml/src/ggml.c": ASSERT_C.format(msg="GGML_OP_COUNT != 1")},
                 {"ggml/include/ggml-rpc.h": RPC_V.format(mi=6, p=1), "ggml/src/rpc.c": HANDLER,
                  "ggml/src/ggml.c": ASSERT_C.format(msg="op count changed: update the tables")}, 13)
h = d / "ggml/include/ggml-rpc.h"
h.write_text(RPC_V.format(mi=6, p=0))
rc, rep, err = run(d, ps)
check("an assert-message edit does not drop an RPC-only pin's PATCH bump",
      rc == 1 and "RPC_PROTO_PATCH_VERSION" in err, err)
h.write_text(RPC_V.format(mi=7, p=0))
rc, rep, err = run(d, ps)
check("nor lets a newer MINOR stand in for it", rc == 1 and "RPC_PROTO_PATCH_VERSION" in err, err)

ML = 'static_assert(GGML_OP_COUNT == {n},\n    "GGML_OP_COUNT != {n}");\nint keep_this_line_of_code(void);\n'
d, ps = pin_repo({"ggml/include/ggml.h": OP_H.format(ops=""), "ggml/src/ggml.c": ML.format(n=1)},
                 {"ggml/include/ggml.h": OP_H.format(ops="    GGML_OP_BANDED,\n"),
                  "ggml/src/ggml.c": ML.format(n=2) + "int banded_kernel_entry_point(void);\n"}, 14)
c = d / "ggml/src/ggml.c"
c.write_text(c.read_text().replace("== 2", "== 3").replace("!= 2", "!= 3"))
rc, rep, err = run(d, ps)
check("a reconciled multiline op-count assert does not fail the pin", rc == 0, err)
c.write_text(ML.format(n=3))
rc, rep, err = run(d, ps)
check("the multiline exemption covers only the assert", rc == 1 and "banded_kernel_entry_point" in err, err)

d, ps = pin_repo({"ggml/include/ggml.h": OP_H.format(ops=""), "ggml/include/ggml-rpc.h": RPC_V.format(mi=6, p=0),
                  "ggml/src/ggml.c": ASSERT_C.format(msg="GGML_OP_COUNT != 1")},
                 {"ggml/include/ggml.h": OP_H.format(ops="    GGML_OP_BANDED,\n"),
                  "ggml/include/ggml-rpc.h": RPC_V.format(mi=6, p=2),
                  "ggml/src/ggml.c": ASSERT_C.format(msg="GGML_OP_COUNT != 2").replace("== 1", "== 2")}, 15)
h = d / "ggml/include/ggml-rpc.h"
for v, want, name in ((RPC_V.format(mi=6, p=1), 1, "an op pin's PATCH left below its bump fails"),
                      (RPC_V.format(mi=6, p=3), 0, "an op pin's PATCH raised past its bump passes"),
                      (RPC_V.format(mi=7, p=0), 0, "an op pin under a newer MINOR passes"),
                      (RPC_V.format(mi=5, p=9), 1, "an op pin under an older MINOR fails")):
    h.write_text(v)
    rc, rep, err = run(d, ps)
    check(name, rc == want and (want == 0 or "RPC_PROTO_PATCH_VERSION" in err), err)

SHARED ='static_assert(GGML_OP_COUNT == 1, "count"); int required_kernel_entry = 1;\n'
OUTSIDE = 'static_assert(GGML_OP_COUNT == 1, "tools guard on the op count");\n'
BASE_C = "extern int required_kernel_entry; int count = GGML_OP_COUNT;\n"
BASE_T = "int tool_ops = GGML_OP_COUNT;\n"
d, ps = pin_repo({"ggml/include/ggml.h": OP_H.format(ops=""), "ggml/src/ggml.c": BASE_C, "tools/t.cpp": BASE_T},
                 {"ggml/src/ggml.c": BASE_C + SHARED, "tools/t.cpp": BASE_T + OUTSIDE}, 16)
rc, rep, err = run(d, ps)
check("(fixture) an intact merge with both lines passes", rc == 0, err)
(d / "ggml/src/ggml.c").write_text(BASE_C)
rc, rep, err = run(d, ps)
check("code after an op-count assert on the same line is still owed", rc == 1 and "ggml/src/ggml.c" in err, err)
(d / "ggml/src/ggml.c").write_text(BASE_C + SHARED.replace("== 1", "== 2"))
rc, rep, err = run(d, ps)
check("a reconciled assert sharing a line with kept code does not fail the pin", rc == 0, err)
(d / "ggml/src/ggml.c").write_text(BASE_C + SHARED)
(d / "tools/t.cpp").write_text(BASE_T)
rc, rep, err = run(d, ps)
check("an op-count assert outside ggml/ is still owed", rc == 1 and "tools/t.cpp" in err, err)

MID = 'int checked_count() { static_assert(GGML_OP_COUNT == 1, "op count"); return GGML_OP_COUNT; }\n'
TAIL = 'static_assert(GGML_OP_COUNT == 1, "c"); f();\n'
d, ps = pin_repo({"ggml/include/ggml.h": OP_H.format(ops=""), "ggml/src/ggml.c": BASE_C + "void f(void);\n"},
                 {"ggml/src/ggml.c": BASE_C + "void f(void);\n" + MID + TAIL}, 17)
rc, rep, err = run(d, ps)
check("an assert between code on one line passes intact", rc == 0, err)
(d / "ggml/src/ggml.c").write_text(BASE_C + "void f(void);\n" + MID.replace("== 1", "== 2").replace("count\")", "count\")") + TAIL.replace("== 1", "== 2"))
rc, rep, err = run(d, ps)
check("and passes with its count reconciled", rc == 0, err)
(d / "ggml/src/ggml.c").write_text(BASE_C + "void f(void);\n" + MID + 'static_assert(GGML_OP_COUNT == 1, "c");\n')
rc, rep, err = run(d, ps)
check("a short call dropped after an assert still fails", rc == 1, err)

WIDE = 'static_assert(GGML_OP_COUNT == 99, "count 99"); int required_kernel_entry = 1;\n'
d, ps = pin_repo({"ggml/include/ggml.h": OP_H.format(ops=""), "ggml/src/ggml.c": BASE_C},
                 {"ggml/src/ggml.c": BASE_C + WIDE}, 18)
(d / "ggml/src/ggml.c").write_text(BASE_C + WIDE.replace("99", "100"))
rc, rep, err = run(d, ps)
check("a shared-line assert reconciled from 99 to 100 does not fail the pin", rc == 0, err)
d, ps = pin_repo({"ggml/include/ggml-rpc.h": RPC_V.format(mi=6, p=0)},
                 {"ggml/include/ggml-rpc.h": RPC_V.format(mi=6, p=1), "ggml/src/rpc.c": HANDLER}, 19)
(d / "ggml/include/ggml-rpc.h").write_text(
    "/* was:\n#define RPC_PROTO_PATCH_VERSION    1\n*/\n" + RPC_V.format(mi=6, p=0))
rc, rep, err = run(d, ps)
check("the pin's PATCH line kept only in a comment fails", rc == 1 and "RPC_PROTO_PATCH_VERSION" in err, err)

d, ps = pin_repo({"ggml/include/ggml.h": OP_H.format(ops=""), "ggml/src/ggml.c": BASE_C},
                 {"ggml/include/ggml.h": OP_H.format(ops="    GGML_OP_BANDED,\n"),
                  "ggml/src/ggml.c": BASE_C + ASSERT_C.format(msg="GGML_OP_COUNT != 2").replace("== 1", "== 2")}, 20)
c = d / "ggml/src/ggml.c"
c.write_text(c.read_text().replace("2", "3"))
rc, rep, err = run(d, ps)
check("a reconciled whole-line assert passes", rc == 0, err)
c.write_text(BASE_C)
rc, rep, err = run(d, ps)
check("a whole-line op-count assert the merge deleted fails the pin", rc == 1 and "ggml/src/ggml.c" in err, err)

d, ps = pin_repo({"ggml/include/ggml-rpc.h": RPC_V.format(mi=6, p=0)},
                 {"ggml/include/ggml-rpc.h": RPC_V.format(mi=6, p=1), "ggml/src/rpc.c": HANDLER}, 21)
(d / "ggml/include/ggml-rpc.h").write_text(
    RPC_V.format(mi=6, p=0).replace("#define RPC_PROTO_PATCH_VERSION    0\n",
                                    "#if 0\n#define RPC_PROTO_PATCH_VERSION    1\n#else\n#define RPC_PROTO_PATCH_VERSION    0\n#endif\n"))
rc, rep, err = run(d, ps)
check("a PATCH bump only under #if 0 fails the pin", rc == 1 and "RPC_PROTO_PATCH_VERSION" in err, err)

# --- a later pin that contains this one rewords its line --------------------
OLD, NEW = "void build_inkling_with_banded_bias() { do_the_banded_thing(); }", "void build_inkling_with_banded_bias() { do_the_banded_thing(2); }"


def two_pins(first_sha=None, by_merge=False, keep=False, side_removes=False, old_head=False):
    """make_repo() plus pin 2 on top of pin 1; pin 2 rewords pin 1's line in a commit, or only in a merge."""
    d, ps, sha = make_repo()
    f = d / "src" / "inkling.cpp"
    git(d, "checkout", "-qb", "pin2", "pin")
    if first_sha == "newer":            # pin 2 holds an older head of pin 1 than the one in the set
        git(d, "checkout", "-q", "pin"); (d / "src" / "more.cpp").write_text("void more_of_inkling() {}\n")
        git(d, "add", "-A"); git(d, "commit", "-qm", "more"); sha = git(d, "rev-parse", "HEAD").stdout.strip()
        git(d, "checkout", "-q", "pin2")
    if first_sha in ("header", "header and code", "header, merge", "header, merge with code"):   # pin 1 got a last commit with our license header after pin 2 was made
        git(d, "checkout", "-q", "pin"); a = d / "src" / "llama-arch.h"
        t = license_header.put(a.read_bytes(), [(1, 2, "".join(f"// {x}\n" for x in license_header.MARK).encode(), f"// {license_header.END}\n".encode())])
        a.write_bytes(license_header.add("a.h", t).replace(b"UNKNOWN", b"UNKNOWN /* */" if first_sha == "header and code" else b"UNKNOWN"))
        git(d, "commit", "-qam", "header"); sha = git(d, "rev-parse", "HEAD").stdout.strip()
        if "merge" in first_sha:           # the branch of pin 1 stands on the base; its pin is a merge of that head and the header commit
            git(d, "checkout", "-qb", "head1", "b1"); (d / "src" / "head1.cpp").write_text("void head_one_function() {}\n")
            git(d, "add", "-A"); git(d, "commit", "-qm", "head 1"); git(d, "merge", "-q", "--no-ff", "--no-commit", "pin")
            git(d, "rm", "-qf", "src/head1.cpp")
            if first_sha.endswith("code"):
                a.write_bytes(a.read_bytes().replace(b"UNKNOWN", b"UNKNOWN /* */"))
            git(d, "add", "-A"); git(d, "commit", "-qm", "merge"); sha = git(d, "rev-parse", "HEAD").stdout.strip()
            git(d, "branch", "-qf", "pin", sha)
        git(d, "checkout", "-q", "pin2")
    if by_merge:
        git(d, "checkout", "-qb", "side", "b1" if side_removes else "pin2"); (d / "src" / "side.cpp").write_text("void side_of_pin_two() {}\n")
        git(d, "add", "-A"); git(d, "commit", "-qm", "side")
        if side_removes:                # the side branch never held pin 1, adds the same line itself and removes it again
            f.write_text(OLD + "\n"); git(d, "add", "-A"); git(d, "commit", "-qm", "side adds the line")
            f.unlink(); git(d, "add", "-A"); git(d, "commit", "-qm", "side removes the line")
        git(d, "checkout", "-q", "pin2")
        git(d, "merge", "-q", "--no-ff", "--no-commit", "side"); f.write_text(NEW + "\n")
        git(d, "add", "-A"); git(d, "commit", "-qm", "merge side")
    else:
        f.write_text((OLD if keep else NEW) + "\nvoid pin_two_function() {}\n"); git(d, "add", "-A"); git(d, "commit", "-qm", "pin 2")
    if old_head:                       # the open branch of pin 2 never held pin 1 and has the same file already; the pin is a merge of both
        text = f.read_text(); git(d, "checkout", "-qb", "old2", "b1"); f.write_text(text); git(d, "add", "-A"); git(d, "commit", "-qm", "old head of pin 2")
        git(d, "merge", "-q", "--no-ff", "--no-commit", "pin2"); git(d, "checkout", "-q", "pin2", "--", "."); git(d, "commit", "-qm", "merge"); git(d, "branch", "-qf", "pin2", "HEAD")
    sha2 = git(d, "rev-parse", "HEAD").stdout.strip()
    git(d, "checkout", "-q", "main"); git(d, "merge", "-q", "--no-edit", "pin"); git(d, "merge", "-q", "--no-ff", "--no-edit", "pin2")
    f.write_text(f.read_text().replace(OLD, NEW))
    ps.write_text(json.dumps({"prs": [f"https://github.com/unslothai/llama.cpp/pull/{n}/commits/{s}" for n, s in ((1, sha), (2, sha2))]}))
    return d, ps


def declare(lines, pin="unslothai#2", old="unslothai#1"):
    f = Path(tempfile.mkdtemp(prefix="pcrep_")) / "pin-replacements.json"
    f.write_text(json.dumps({"replacements": [{"pin": pin, "replaces": old, "lines": lines, "why": "test"}] if lines is not None else []}))
    return ["--replacements", str(f)]


d, ps = two_pins()
rc, rep, err = run(d, ps, *declare(1))
check("a declared line that a later pin on top reworded is not lost", rc == 0, err)
check("and the report names that pin", rep["pins"][0]["replaced"][0][1] == "unslothai#2", rep)
rc, rep, err = run(d, ps, *declare(None))
check("the same line without a declaration fails", rc == 1 and "does not say so" in err, err)
rc, rep, err = run(d, ps, *declare(0))
check("more replaced lines than declared fail", rc == 1 and "a line was lost inside unslothai#2" in err, err)
rc, rep, err = run(d, ps, *declare(2))
check("fewer replaced lines than declared fail", rc == 1 and "out of date" in err, err)
swap = json.loads(ps.read_text()); swap["prs"].reverse(); ps.write_text(json.dumps(swap))
rc, rep, err = run(d, ps, *declare(1))
check("a pin that comes earlier in the set explains nothing", rc == 1 and "FAIL unslothai#1" in err, err)
d, ps = two_pins(keep=True)
rc, rep, err = run(d, ps, *declare(1))
check("a line the later pin still has was lost by the merge", rc == 1 and "FAIL unslothai#1" in err, err)
d, ps = two_pins(by_merge=True)
rc, rep, err = run(d, ps, *declare(1))
check("a line that only a merge commit of the later pin dropped is lost", rc == 1 and "FAIL unslothai#1" in err, err)
d, ps = two_pins(by_merge=True, side_removes=True)
rc, rep, err = run(d, ps, *declare(1))
check("a removal on a side branch that never held the earlier pin does not count", rc == 1 and "FAIL unslothai#1" in err, err)
d, ps = two_pins(first_sha="newer")
rc, rep, err = run(d, ps, *declare(1))
check("a later pin with an older head of this one explains nothing", rc == 1 and "FAIL unslothai#1" in err, err)
d, ps = two_pins(first_sha="header")
rc, rep, err = run(d, ps, *declare(1))
check("a last commit with a header and marks only does not make the pinned head newer", rc == 0 and rep["pins"][0]["replaced"][0][1] == "unslothai#2", err)
d, ps = two_pins(first_sha="header and code")
rc, rep, err = run(d, ps, *declare(1))
check("a header commit that also changes code does", rc == 1 and "FAIL unslothai#1" in err, err)
d, ps = two_pins(first_sha="header, merge")
rc, rep, err = run(d, ps, *declare(1))
check("nor does a merge of another head with that commit, if it has the files of that commit", rc == 0 and rep["pins"][0]["replaced"][0][1] == "unslothai#2", err)
d, ps = two_pins(first_sha="header, merge with code")
rc, rep, err = run(d, ps, *declare(1))
check("a merge with a change of its own does", rc == 1 and "FAIL unslothai#1" in err, err)
d, ps = two_pins(old_head=True)
rc, rep, err = run(d, ps, *declare(1))
check("a later pin that is a merge with its older head, which has the same file, still explains the line", rc == 0 and rep["pins"][0]["replaced"][0][1] == "unslothai#2", err)
d, ps = two_pins()
rc, rep, err = run(d, ps, *declare(1, old="unslothai#9"))
check("a pair with a pin outside the set does not cover for one inside it", rc == 1 and "does not say so" in err and "#9" not in err, err)
repo, pr_set, sha = make_repo()
rc, rep, err = run(repo, pr_set, *declare(None))
check("a set without replacements passes with an empty file", rc == 0 and rep["pins"][0]["replaced"] == [], err)
rc, rep, err = run(repo, pr_set, *declare(3))
check("a declared pair whose pins are not in the set is left alone", rc == 0, err)

def file_gone(how):
    d, ps, sha = make_repo()
    f = d / "src" / "inkling.cpp"
    git(d, "checkout", "-qb", "pin2", "pin"); (d / "src" / "two.cpp").write_text("void pin_two_function() {}\n")
    if how == "commit":
        f.unlink()
    git(d, "add", "-A"); git(d, "commit", "-qm", "pin 2")
    if how == "merge":
        git(d, "checkout", "-qb", "side"); (d / "src" / "side.cpp").write_text("void side_of_pin_two() {}\n"); git(d, "add", "-A"); git(d, "commit", "-qm", "side")
        git(d, "checkout", "-q", "pin2"); git(d, "merge", "-q", "--no-ff", "--no-commit", "side"); f.unlink(); git(d, "add", "-A"); git(d, "commit", "-qm", "merge side")
    sha2 = git(d, "rev-parse", "HEAD").stdout.strip()
    git(d, "checkout", "-q", "main"); git(d, "merge", "-q", "--no-edit", "pin"); git(d, "merge", "-q", "--no-ff", "--no-edit", "pin2")
    f.unlink(missing_ok=True)
    ps.write_text(json.dumps({"prs": [f"https://github.com/unslothai/llama.cpp/pull/{n}/commits/{s}" for n, s in ((1, sha), (2, sha2))]}))
    return d, ps


d, ps = file_gone("commit")
rc, rep, err = run(d, ps, *declare(1))
check("a declared file that a later pin deleted is not lost, it counts as one line", rc == 0, err)
check("and the report names that pin and the file", rep["pins"][0]["replaced"][0][1:3] == ["unslothai#2", "src/inkling.cpp"], rep)
rc, rep, err = run(d, ps, *declare(None))
check("the same file without a declaration fails", rc == 1 and "does not say so" in err, err)
swap = json.loads(ps.read_text()); swap["prs"].reverse(); ps.write_text(json.dumps(swap))
rc, rep, err = run(d, ps, *declare(1))
check("a pin that comes earlier in the set explains no deleted file", rc == 1 and "FAIL unslothai#1" in err, err)
for how, what in (("lost", "a file the later pin still has was lost by the merge"), ("merge", "a file that only a merge commit of the later pin deleted is lost")):
    d, ps = file_gone(how)
    rc, rep, err = run(d, ps, *declare(1))
    check(what, rc == 1 and "src/inkling.cpp is added by the pin and missing" in err, err)

# --- a line of upstream that the pin's diff only lists again ----------------
# The pin puts new functions before an upstream function, and git diff shows that function as added.
OWN = "    int upstream_value = compute_upstream_value();"
KEEP = f"void keep() {{\n{OWN}\n}}\n"
BODY = "".join(f"void f() {{\n    call_number_{i}();\n}}\n" for i in range(3))


def upstream_line(pin_copies_it, upstream_drops_it, other_pin=False, pin_text=None):
    d = Path(tempfile.mkdtemp(prefix="pcu_"))
    git(d, "init", "-q", "-b", "main")
    (d / "a.cpp").write_text(KEEP + BODY)
    git(d, "add", "-A"); git(d, "commit", "-qm", "root")
    git(d, "checkout", "-qb", "pin")
    (d / "a.cpp").write_text(pin_text or BODY + KEEP + (OWN + "\n" if pin_copies_it else ""))
    git(d, "commit", "-qam", "pin")
    shas = [git(d, "rev-parse", "HEAD").stdout.strip()]
    git(d, "checkout", "-q", "main")
    gone = KEEP.replace("compute_upstream_value", "read_it_from_the_batch")
    if upstream_drops_it:
        (d / "a.cpp").write_text(gone + BODY); git(d, "commit", "-qam", "upstream rewrote it")
    git(d, "tag", "b1")
    if other_pin:
        git(d, "checkout", "-qb", "other", "b1"); (d / "a.cpp").write_text(gone + BODY); git(d, "commit", "-qam", "other pin")
        shas.append(git(d, "rev-parse", "HEAD").stdout.strip())
        git(d, "checkout", "-q", "main")
    (d / "a.cpp").write_text(BODY + (gone if upstream_drops_it or other_pin else KEEP.replace(OWN, "    ;")))   # the merged tree
    ps = Path(tempfile.mkdtemp(prefix="pcset_")) / "pr-set.json"
    ps.write_text(json.dumps({"prs": [f"https://github.com/unslothai/llama.cpp/pull/{i}/commits/{s}" for i, s in enumerate(shas, 1)]}))
    return run(d, ps)


rc, rep, err = upstream_line(False, True)
check("a line upstream wrote and upstream dropped is not the pin's loss", rc == 0, err)
rc, rep, err = upstream_line(True, True)
check("a copy the pin itself wrote is still owed", rc == 1 and "compute_upstream_value" in err, err)
for how, text in (("moved into its own code", KEEP.replace(OWN + "\n", "") + BODY.replace("    call_number_1();", OWN)),
                  ("indented anew", BODY + KEEP.replace(OWN, "    " + OWN))):
    rc, rep, err = upstream_line(False, True, pin_text=text)
    check(f"a line of upstream the pin {how} is still owed", rc == 1 and "compute_upstream_value" in err, err)
rc, rep, err = upstream_line(False, False)
check("a line the base tag still has and the merge lost is still a loss", rc == 1 and "compute_upstream_value" in err, err)
rc, rep, err = upstream_line(False, False, other_pin=True)
check("a line another pin dropped is still a loss", rc == 1 and "compute_upstream_value" in err, err)

# --- a license file of master replaces the one a pin carries ---------------
repo, pr_set, sha = make_repo()
git(repo, "checkout", "-q", "pin")
(repo / "licenses").mkdir()
(repo / "licenses" / "README.md").write_text("the text that the pin has for the licenses\n")
(repo / "licenses" / "other.md").write_text("another text that the pin has\n")
git(repo, "add", "-A"); git(repo, "commit", "-qm", "license text")
sha = git(repo, "rev-parse", "HEAD").stdout.strip()
git(repo, "checkout", "-q", "-B", "licensed", "b1"); git(repo, "merge", "-q", "--no-ff", "-m", "merge", "pin")
pr_set.write_text(json.dumps({"prs": [f"https://github.com/unslothai/llama.cpp/pull/1/commits/{sha}"]}))
previous = lambda: subprocess.run([sys.executable, str(SCRIPT.with_name("pin_contract_previous.py")), "--root", str(repo), "--pr-set", str(pr_set), "--base", "b1"],
                                  capture_output=True, text=True).returncode
(repo / "licenses" / "README.md").write_text("the text of master\n")
rc, rep, err = run(repo, pr_set)
check("the text of master may replace a license file of a pin", rc == 0 and previous() == 0, err)
(repo / "licenses" / "other.md").write_text("changed\n")
rc, rep, err = run(repo, pr_set)
check("any other file beside it is still owed", rc == 1 and "licenses/other.md kept 0/1" in err and previous() == 1, err)
git(repo, "checkout", "-q", "licenses/other.md")
(repo / "licenses" / "README.md").unlink()
rc, rep, err = run(repo, pr_set)
check("a license file that is gone still fails", rc == 1 and "licenses/README.md is added by the pin and missing" in err and previous() == 1, err)

# --- the parallel run and the shared object reader --------------------------
repo, pr_set, sha = make_repo()
fake = "f" * 40
urls = [f"https://github.com/unslothai/llama.cpp/pull/{i}/commits/{s}" for i, s in ((8, fake), (1, sha), (9, fake))]
pr_set.write_text(json.dumps({"prs": urls}))
rc, rep, err = run(repo, pr_set)
check("a pin whose commit does not exist fails and names it", rc == 1 and err.count(f"merge-base {fake} b1") == 2, err)
check("the pins around it are still checked, in list order",
      [p["pin"] for p in rep["pins"]] == ["unslothai#8", "unslothai#1", "unslothai#9"]
      and [bool(p["problems"]) for p in rep["pins"]] == [True, False, True], rep)

sys.path.insert(0, str(SCRIPT.parent))
import pin_contract as pc  # noqa: E402

lines = pc.Lines("  int alpha = 1;  \nfoo(int beta_value); // tail\n")
check("Lines finds a whole line and a part of one, and nothing else",
      "int alpha = 1;" in lines and "int beta_value);" in lines and "int gamma_value;" not in lines
      and "int gamma_value;" not in lines)
(repo / "crlf.txt").write_bytes(b"one\r\ntwo\rthree\n")
(repo / "sub").mkdir()
(repo / "sub" / "f.txt").write_text("x\n")
git(repo, "add", "-A"); git(repo, "commit", "-qm", "odd files")
for path in ("crlf.txt", "sub", "missing.txt", "src/llama-arch.h"):
    check(f"text_at({path}) is what git show prints",
          pc.text_at("HEAD", path, repo) == pc.git(["show", f"HEAD:{path}"], repo, check=False))

g = pc.Graph([sha, fake], "b1", repo)
check("the graph gives the same fork and the same history as git",
      g.fork(sha) == git(repo, "merge-base", sha, "b1").stdout.strip()
      and set(g.bit) == set(git(repo, "rev-list", sha, "^b1").stdout.split()) and fake not in g.known)
# two merge bases: the graph must leave the choice to git
git(repo, "checkout", "-qb", "side", "b1"); git(repo, "commit", "-q", "--allow-empty", "-m", "side")
side = git(repo, "rev-parse", "HEAD").stdout.strip()
git(repo, "checkout", "-qb", "base2", "b1"); git(repo, "commit", "-q", "--allow-empty", "-m", "base work")
other = git(repo, "rev-parse", "HEAD").stdout.strip()
git(repo, "merge", "-q", "--no-ff", "-m", "base takes side", side); git(repo, "tag", "b2")
git(repo, "checkout", "-qb", "criss", side); git(repo, "merge", "-q", "--no-ff", "-m", "pin takes base work", other)
criss = git(repo, "rev-parse", "HEAD").stdout.strip()
check("a pin with two merge bases is left to git", pc.Graph([criss], "b2", repo).fork(criss) is None
      and pc.fork_point(criss, "b2", repo) == git(repo, "merge-base", criss, "b2").stdout.strip())

print()
print(f"{len(FAILS)} failure(s)" + (": " + ", ".join(FAILS) if FAILS else ""))
sys.exit(1 if FAILS else 0)
