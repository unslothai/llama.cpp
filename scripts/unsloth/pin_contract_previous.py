#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Assert the merged tree still contains what each pin carries.

The nightly proves the pins MERGED. That is not the same as proving they are in
the release, and the difference has cost us three outages:

  * ggml-org#28133 was squash-merged upstream. The pinned commit stopped being
    an ancestor of the base tag, so the merge was not a no-op -- it re-applied
    code the base already had. It happened to conflict, which is the only
    reason anybody noticed. A pin in that state that merges quietly ships
    nothing and nothing says so.
  * an additive resolution can keep the wrong side, or a later pin can land on
    top of an earlier one, and the arch registration the pin exists for is
    simply not in the tree any more. It still compiles.
  * a pin can rot into contributing nothing at all while its entry stays in
    pr-set.json for weeks.

So: derive from each pin's OWN diff what it puts in the tree, then check the
merged tree still has it. Nothing to maintain -- the expectation comes out of
the commit, so a repin regenerates it.

Four assertions per pin, cheapest first:

  symbols   every LLM_ARCH_/GGML_OP_/PROJECTOR_TYPE_/... name the pin
            introduces, in each file it introduces it to. Per FILE, not per
            tree: LLM_ARCH_INKLING surviving in llama-arch.h while its arm was
            dropped from llama-model.cpp is exactly the failure being looked
            for, and a tree-wide grep passes it.
  files     every file the pin adds still exists.
  lines     every non-comment code line the pin adds is still in that file.
            Catches a resolution that ate a hunk without touching a symbol.
  redundancy
            a pin whose added lines the BASE TAG already has is work upstream
            took. Reported, never fatal -- upstream landing a feature overnight
            must not stop that night's release.

What this CANNOT do, stated plainly so nobody reads more into a pass than is
there: the contract is re-derived from the pin, so it can only ever prove the
MERGE did not lose something. A regression inside the pin itself regenerates a
smaller contract that passes. Proving a feature works is feature_matrix.py's
job, and it needs a build.
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reconcile_op_count import (  # noqa: E402
    FAMILIES, HEADER, RPC_PARTS, SCAN_SUFFIXES, LayoutError, assert_re, blank_comments_and_strings, enum_count,
    rpc_version_matches,
)

PIN_RE = re.compile(
    r"^https://github\.com/([^/]+)/llama\.cpp/pull/(\d+)/commits/([0-9a-f]{40})/?$"
)

# Identifier families that name a FEATURE. Deliberately not "every new symbol":
# a helper function renamed by a later upstream commit is not a lost feature,
# but a missing LLM_ARCH_ entry always is. These are the tables that decide
# whether an architecture, an op, a projector or a quant type exists at all.
SYMBOL_FAMILIES = (
    "LLM_ARCH_", "LLM_TENSOR_", "LLM_KV_", "LLM_TYPE_",
    "PROJECTOR_TYPE_", "GGML_OP_", "GGML_TYPE_", "LLAMA_FTYPE_",
)
SYMBOL_RE = re.compile(r"\b(?:" + "|".join(SYMBOL_FAMILIES) + r")[A-Z0-9_]+\b")

# The subset that names a whole feature rather than one of its tensors. Used
# only to keep --emit readable; the check itself uses all of SYMBOL_FAMILIES.
HEADLINE = ("LLM_ARCH_", "GGML_OP_", "GGML_TYPE_", "PROJECTOR_TYPE_", "LLAMA_FTYPE_")

# A line worth tracking for survival. Comments and short punctuation drift with
# every reformat and would make the check noise; a substantial code line does
# not move on its own.
TRIVIAL_RE = re.compile(r"^\s*(?://|/\*|\*|\*/|#\s|$)")
MIN_LINE = 12

# Comments are stripped before anything is read off a line. A pin that merely
# NAMES an arch in a comment has not registered it, and holding the comment's
# wording as a contract fails the moment upstream rewords it. Observed on
# unslothai#70, whose comment mentions GGML_OP_SSM_SCAN to explain why it does
# NOT use it.
COMMENT_RE = re.compile(r"//.*$|/\*.*?\*/|(?<!\S)#(?!\s*(?:include|define|if|el|endif|pragma)).*$")

RPC_PATCH_RE = re.compile(r"^#\s*define\s+RPC_PROTO_PATCH_VERSION\b")

# Binary and generated paths whose "lines" are meaningless.
SKIP_SUFFIXES = (".npy", ".png", ".jpg", ".gguf", ".bin", ".safetensors", ".ico", ".pdf")

# add_license_files.py replaces these with the text of master after the merge, so their lines are not owed. The files still are.
SYNC = json.loads(Path(__file__).with_name("upstream-sync.json").read_text())
MASTER_FILES = {*SYNC["added_ok"], *SYNC["replaced_ok"]}


class Failure(Exception):
    """A pin whose contract the merged tree does not satisfy."""


def git(args: list[str], cwd: Path | None = None, check: bool = True) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])}...: {r.stderr.strip()[:300]}")
    return r.stdout


def blob(rev: str, path: str, cwd: Path) -> str | None:
    """The tree entry as "mode oid", or None if the rev has no such path.

    Lifted from carry_vintage.py, mode included for the same reason: a change
    that only chmods a file it otherwise took verbatim has identical content,
    and an oid-only comparison would call that "contributed nothing".
    """
    r = subprocess.run(["git", "ls-tree", "--full-tree", "-z", rev, "--", path],
                       cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        return None
    mode, _type, oid = r.stdout.split("\0")[0].split("\t", 1)[0].split()
    return f"{mode} {oid}"


def load_effective(prs_json: str) -> list[dict]:
    """The pin list the resolve step actually merged.

    Not the same as pr-set.json: resolve drops an optional pin once its PR is
    no longer open, and re-reading the file would then check a pin that is not
    in the tree and report it missing. The step already has the effective list
    as an output, so take it rather than recomputing the filter here and
    getting it subtly different.
    """
    return [{"url": p.get("url", ""), "src": p["repo"].split("/")[0],
             "num": int(p["number"]), "sha": p["sha"], "required": True}
            for p in json.loads(prs_json)]


def load_pins(pr_set: Path) -> list[dict]:
    data = json.loads(pr_set.read_text())
    pins = []
    for entry in data["prs"]:
        url = entry if isinstance(entry, str) else entry["url"]
        m = PIN_RE.match(url)
        if not m:
            raise SystemExit(f"malformed pin: {url}")
        pins.append({"url": url, "src": m.group(1), "num": int(m.group(2)),
                     "sha": m.group(3),
                     "required": True if isinstance(entry, str)
                     else entry.get("required", True)})
    return pins


def _op_assert_spans(text: str) -> list[range]:
    joined = blank_comments_and_strings(text)
    spans = []
    for count, _, _ in FAMILIES:
        for m in assert_re(count).finditer(joined):
            end = joined.find(";", m.end())
            spans.append(range(m.start(), end + 1 if end >= 0 else m.end()))
    return spans


def normalize_op_asserts(text: str) -> str:
    for span in sorted(_op_assert_spans(text), key=lambda r: r.start, reverse=True):
        text = text[:span.start] + re.sub(r"\d+", "#", text[span.start:span.stop]) + text[span.stop:]
    return text


def op_assert_lines(text: str) -> dict[str, str]:
    """Stripped op-count assert lines -> their normalize_op_asserts form: owed, with only the count free."""
    hit = [False] * len(text)
    for span in _op_assert_spans(text):
        for i in span:
            hit[i] = True
    out, pos = {}, 0
    # only digits change, so the normalized text keeps its lines.
    for line, norm_line in zip(text.split("\n"), normalize_op_asserts(text).split("\n")):
        span = range(pos, pos + len(line))
        if line.strip() and any(hit[i] for i in span):
            out[line.strip()] = norm_line.strip()
        pos += len(line) + 1
    return out


def op_count(rev: str, cwd: Path) -> int | None:
    text = git(["show", f"{rev}:{HEADER}"], cwd, check=False)
    try:
        return enum_count(text, blank_comments_and_strings(text), "ggml_op", "GGML_OP_COUNT")[0]
    except LayoutError:
        return None


def derive(pin: dict, base: str, cwd: Path) -> dict:
    """What this pin puts in the tree, read off its own diff against the base.

    The fork point is merge-base(pin, base), not the pin's parent: a pin that
    has already had the base merged into it (which repin.py and every carry
    branch produce) would otherwise look like it contributed all of upstream.
    """
    fork = git(["merge-base", pin["sha"], base], cwd).strip()
    diff = git(["diff", "--no-renames", fork, pin["sha"]], cwd)

    symbols: dict[str, set[str]] = defaultdict(set)
    lines: dict[str, list[str]] = defaultdict(list)
    added: list[tuple[str, str]] = []
    cur = None
    for ln in diff.split("\n"):
        if ln.startswith("+++ b/"):
            cur = ln[6:]
        elif ln.startswith("+++ "):
            cur = None                       # /dev/null: a deletion
        elif cur and ln.startswith("+") and not ln.startswith("+++"):
            added.append((cur, ln[1:]))
    asserts = {path: op_assert_lines(git(["show", f"{pin['sha']}:{path}"], cwd, check=False))
               for path in {p for p, _ in added}
               if path.startswith(("ggml/", "tests/")) and Path(path).suffix in SCAN_SUFFIXES}
    # main_op_pin reads the enum, not an assert line the pin may only have reworded.
    pin_n = op_count(pin["sha"], cwd)
    main_op_pin = pin_n is not None and pin_n != op_count(fork, cwd)
    for cur, text in added:
        stripped = text.strip()
        owed = asserts.get(cur, {}).get(stripped, stripped)
        if len(owed) >= MIN_LINE and not TRIVIAL_RE.match(owed):
            lines[cur].append(owed)
        code = COMMENT_RE.sub("", text).strip()
        if code:
            symbols[cur].update(SYMBOL_RE.findall(code))

    # Only symbols the base does not ALREADY have in that file are evidence of
    # this pin. Upstream naming an arch in a file the pin also touches is not
    # something the pin is owed.
    new_symbols: dict[str, list[str]] = {}
    for path, names in symbols.items():
        fresh = sorted(n for n in names
                       if n not in git(["show", f"{base}:{path}"], cwd, check=False))
        if fresh:
            new_symbols[path] = fresh

    status = git(["diff", "--name-status", "--no-renames", fork, pin["sha"]], cwd)
    added, owned = [], []
    for ln in status.split("\n"):
        if not ln.strip():
            continue
        code, path = ln.split("\t", 1)
        owned.append(path)
        if code.startswith("A"):
            added.append(path)

    return {
        "fork": fork,
        "symbols": new_symbols,
        "added_files": added,
        "owned_paths": owned,
        "main_op_pin": main_op_pin,
        "lines": {p: v for p, v in lines.items()
                  if not p.endswith(SKIP_SUFFIXES) and p not in MASTER_FILES},
    }


def redundancy(contract: dict, base: str, cwd: Path) -> tuple[int, int]:
    """How much of what this pin adds the base tag already has.

    This is the pr-set.json retirement rule, mechanised: "delete the entry once
    a base tag carries the work". Upstream almost always SQUASHES, so the
    pinned commit never becomes an ancestor and no ancestry test will ever say
    the work landed; comparing the text is the only thing that can.

    Measured on the real set at b10775, the separation is not close: the pin
    that upstream had already absorbed (ggml-org#28133) scored 99%, and the
    highest live pin scored 33%.
    """
    total = hit = 0
    for path, wanted in contract["lines"].items():
        text = git(["show", f"{base}:{path}"], cwd, check=False)
        if path.startswith(("ggml/", "tests/")) and Path(path).suffix in SCAN_SUFFIXES:
            text = normalize_op_asserts(text)
        total += len(wanted)
        hit += sum(1 for w in wanted if w in text)
    return hit, total


def rpc_raised(pin_text: str, text: str, allow_newer_series: bool = False) -> bool:
    try:
        found = [rpc_version_matches(t) for t in (pin_text, text)]
    except LayoutError:
        return False
    v = [{p: (m[p].group(1) if p in m else None) for p in RPC_PARTS} for m in found]
    series = [(v[i]["MAJOR"], v[i]["MINOR"]) for i in (0, 1)]
    if (allow_newer_series and None not in series[0] + series[1]
            and tuple(map(int, series[1])) > tuple(map(int, series[0]))):
        return True
    return (v[0]["PATCH"] is not None and v[1]["PATCH"] is not None
            and all(v[0][p] == v[1][p] for p in ("MAJOR", "MINOR"))
            and int(v[1]["PATCH"]) >= int(v[0]["PATCH"]))


def later_pins(pins: list[dict], pin: dict) -> list[dict]:
    """The pins merged after `pin`, in merge order."""
    return pins[[p["sha"] for p in pins].index(pin["sha"]) + 1:]


REPLACEMENTS = Path(__file__).resolve().parent / "pin-replacements.json"


def load_replacements(path: Path) -> dict[tuple[str, str], int]:
    """{(pin, pin it changes): lines} from pin-replacements.json; no file declares nothing."""
    if not path.is_file():
        return {}
    out: dict[tuple[str, str], int] = {}
    for e in json.loads(path.read_text())["replacements"]:
        key = (e["pin"], e["replaces"])
        if key in out or not e["why"].strip():
            raise SystemExit(f"{path.name}: {key[0]} -> {key[1]} is listed twice or has no reason")
        out[key] = int(e["lines"])
    return out


def replacement_problems(replaced: list[tuple[str, str, str, str]],
                         declared: dict[tuple[str, str], int]) -> list[str]:
    """What differs between the lines later pins replaced and the declared pairs.

    `replaced` holds (pin that adds the line, later pin, path, line) in set order.
    A line is counted once, for the first pin of the set that adds it; other pins
    that carry a copy of it need no entry of their own.
    """
    first: dict[tuple[str, str, str], str] = {}
    for old, new, path, line in replaced:
        first.setdefault((new, path, line), old)
    found: dict[tuple[str, str], int] = {}
    for (new, _, _), old in first.items():
        found[(new, old)] = found.get((new, old), 0) + 1
    out = []
    for new, old in sorted(found.keys() | declared.keys()):
        have, want = found.get((new, old), 0), declared.get((new, old))
        if want is None:
            out.append(f"{new} replaces {have} line(s) of {old} and pin-replacements.json does not say so")
        elif have > want:
            out.append(f"{new} replaces {have} line(s) of {old}, declared are {want}: a line was lost inside {new}")
        elif have < want:
            out.append(f"{new} replaces {have} line(s) of {old}, declared are {want}: the entry is out of date")
    return out


@functools.lru_cache(maxsize=None)
def history(sha: str, base: str, cwd: Path) -> frozenset[str]:
    """Every commit that `sha` contains and the base tag does not."""
    return frozenset(git(["rev-list", sha, f"^{base}"], cwd).split())


@functools.lru_cache(maxsize=256)
def text_at(sha: str, path: str, cwd: Path) -> str:
    return git(["show", f"{sha}:{path}"], cwd, check=False)


@functools.lru_cache(maxsize=None)
def removals(base: str, sha: str, path: str, line: str, cwd: Path) -> frozenset[str]:
    """Ordinary (non-merge) commits in base..sha after which `path` no longer has `line`."""
    commits = git(["log", "--no-merges", "--format=%H", f"-S{line}", f"{base}..{sha}", "--", path], cwd).split()
    return frozenset(c for c in commits if line not in text_at(c, path, cwd) and line in text_at(f"{c}^", path, cwd))


def replaced_by(pin: dict, path: str, line: str, later: list[dict], base: str, cwd: Path) -> str | None:
    """The later pin that removed `line` on purpose, if there is one.

    A pin may extend an earlier pin of the set and reword its lines. Three things
    must hold, or the line counts as lost by the merge:
      * the later pin CONTAINS the exact commit pinned here (not an older head),
      * its own tree, before any merge of the set, no longer has the line,
      * an ordinary commit on top of that pinned commit removed the line. A removal by
        a merge commit does not count (that is how a bad resolution looks), nor one on a
        side branch that never held this pin.
    """
    for other in later:
        if (pin["sha"] in history(other["sha"], base, cwd)
                and line not in text_at(other["sha"], path, cwd)
                and any(pin["sha"] in history(c, base, cwd) for c in removals(base, other["sha"], path, line, cwd))):
            return f"{other['src']}#{other['num']}"
    return None


def check(pin: dict, contract: dict, root: Path, base: str, cwd: Path,
          threshold: float, later: list[dict] | None = None,
          replaced: list[tuple[str, str, str, str]] | None = None) -> list[str]:
    problems = []

    for path, names in sorted(contract["symbols"].items()):
        target = root / path
        text = target.read_text(errors="replace") if target.is_file() else ""
        for name in names:
            if name not in text:
                problems.append(
                    f"{name} is missing from {path}; the pin adds it there and "
                    "the merged tree does not have it")

    for path in contract["added_files"]:
        if not (root / path).exists():
            problems.append(f"{path} is added by the pin and missing from the merged tree")

    for path, wanted in sorted(contract["lines"].items()):
        target = root / path
        if not target.is_file():
            continue                          # already reported, or a deletion
        text = target.read_text(errors="replace")
        if path.startswith(("ggml/", "tests/")) and Path(path).suffix in SCAN_SUFFIXES:
            text = normalize_op_asserts(text)
        # PATCH lines are judged by rpc_raised (comment-blanked), never by raw text.
        patch = [w for w in wanted if RPC_PATCH_RE.match(w)]
        lost = [w for w in wanted if not RPC_PATCH_RE.match(w) and w not in text]
        if patch and not rpc_raised(git(["show", f"{pin['sha']}:{path}"], cwd, check=False), text,
                                    allow_newer_series=contract.get("main_op_pin", False)):
            lost += patch
        kept_out = []
        for w in lost:
            by = replaced_by(pin, path, w, later or [], base, cwd)
            if by is None:
                kept_out.append(w)
            elif replaced is not None:
                replaced.append((f"{pin['src']}#{pin['num']}", by, path, w))
        lost = kept_out
        if not lost:
            continue
        kept = len(wanted) - len(lost)
        ratio = kept / len(wanted)
        if ratio < threshold:
            problems.append(
                f"{path} kept {kept}/{len(wanted)} of the lines this pin adds "
                f"({ratio:.0%}); first missing: {lost[0][:90]}")

    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=".", help="the merged tree to check")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pr-set", help="scripts/unsloth/pr-set.json")
    src.add_argument("--prs-json", help="the resolve step's `prs` output: the pins it "
                                        "actually merged, optional ones already dropped")
    ap.add_argument("--base", required=True, help="upstream base tag the mix was built on")
    ap.add_argument("--git-dir", help="repo the pin commits are reachable from "
                                      "(default: --root)")
    ap.add_argument("--threshold", type=float, default=1.0,
                    help="fraction of a pin's added lines that must survive per file")
    ap.add_argument("--redundant-at", type=float, default=0.95,
                    help="report a pin whose added lines the base tag already has "
                         "at this fraction or more (never fatal)")
    ap.add_argument("--replacements", default=str(REPLACEMENTS),
                    help="the declared pairs of a pin and the earlier pin whose lines it changes")
    ap.add_argument("--report", help="write a JSON report here")
    ap.add_argument("--emit", action="store_true",
                    help="print the derived contracts and check nothing")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    cwd = Path(args.git_dir).resolve() if args.git_dir else root
    pins = (load_pins(Path(args.pr_set)) if args.pr_set
            else load_effective(args.prs_json))

    report: dict = {"base": args.base, "ok": False, "pins": [], "notices": []}
    failed = 0
    notices: list[str] = []
    all_replaced: list[tuple[str, str, str, str]] = []

    for pin in pins:
        name = f"{pin['src']}#{pin['num']}"
        try:
            contract = derive(pin, args.base, cwd)
        except RuntimeError as e:
            report["pins"].append({"pin": name, "sha": pin["sha"], "problems": [str(e)]})
            print(f"ERROR {name}: {e}", file=sys.stderr)
            failed += 1
            continue

        entry = {
            "pin": name,
            "sha": pin["sha"],
            "fork": contract["fork"],
            "symbols": contract["symbols"],
            "added_files": contract["added_files"],
            "line_count": sum(len(v) for v in contract["lines"].values()),
            "problems": [],
        }

        if args.emit:
            report["pins"].append(entry)
            # Only the families that NAME a feature are printed. Every symbol
            # is still checked; a new file legitimately contributes a hundred
            # LLM_TENSOR_ names and listing them buries the one that matters.
            sym = sorted({s for v in contract["symbols"].values() for s in v
                          if s.startswith(HEADLINE)})
            print(f"{name:>18}  {entry['line_count']:>5} lines, "
                  f"{len(contract['added_files'])} new files, symbols: "
                  f"{', '.join(sym) if sym else '-'}")
            continue

        replaced: list[tuple[str, str, str, str]] = []
        problems = check(pin, contract, root, args.base, cwd, args.threshold,
                         later_pins(pins, pin), replaced)
        entry["replaced"] = replaced
        all_replaced += replaced
        hit, total = redundancy(contract, args.base, cwd)
        entry["problems"] = problems
        entry["redundant_lines"] = [hit, total]

        if total and hit / total >= args.redundant_at:
            note = (f"the base tag already has {hit}/{total} ({hit / total:.0%}) of the "
                    "lines this pin adds; upstream has taken this work and the entry "
                    "should be deleted from pr-set.json")
            entry["notices"] = [note]
            notices.append(f"{name}: {note}")

        report["pins"].append(entry)
        if problems:
            failed += 1
            print(f"FAIL {name}", file=sys.stderr)
            for p in problems:
                print(f"     {p}", file=sys.stderr)
        else:
            print(f"ok   {name}: {len(contract['symbols'])} file(s) with new symbols, "
                  f"{entry['line_count']} line(s) accounted for"
                  + (f", {len(replaced)} of them replaced by a later pin" if replaced else ""))
            for _, by, path, line in replaced:
                print(f"     {path}: replaced by {by}: {line[:90]}")

    listed = {f"{p['src']}#{p['num']}" for p in pins}
    declared = {k: n for k, n in load_replacements(Path(args.replacements)).items() if listed.issuperset(k)}  # a pair whose pin is not in this set says nothing about it
    undeclared = [] if args.emit else replacement_problems(all_replaced, declared)
    report["replacement_problems"] = undeclared
    for u in undeclared:
        print(f"FAIL {u}", file=sys.stderr)
    report["ok"] = (failed == 0 and not undeclared) or args.emit
    report["notices"] = notices
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2))
    if args.emit:
        return 0

    # Notices after the verdict lines, never mixed into them: "upstream took
    # this, drop the entry" is housekeeping and must not read as a failure.
    for n in notices:
        print(f"note {n}")
    if failed:
        print(f"\n{failed} pin(s) are not intact in the merged tree", file=sys.stderr)
        return 1
    if undeclared:
        print(f"\n{len(undeclared)} replacement(s) differ from pin-replacements.json", file=sys.stderr)
        return 1
    print(f"\nall {len(pins)} pins are intact in the merged tree"
          + (f", {len(notices)} can be retired" if notices else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
