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
  files     every file the pin adds still exists, or a later pin of the set
            deleted it in an ordinary commit and says so.
  lines     every non-comment code line the pin adds is still in that file.
            Catches a resolution that ate a hunk without touching a symbol.
            Two exceptions: a later pin of the set replaced the line and
            says so, or the line is upstream's and upstream dropped it.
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
import locale
import multiprocessing
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import license_header  # noqa: E402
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


class Objects:
    """Two long-lived `git cat-file` processes that answer every object read."""

    def __init__(self, cwd: Path):
        self.cwd = cwd
        self.names = self._start("--batch-check")
        self.contents = self._start("--batch")

    def _start(self, mode: str) -> subprocess.Popen:
        return subprocess.Popen(["git", "cat-file", mode], cwd=self.cwd,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def _ask(self, proc: subprocess.Popen, name: str) -> tuple[str, str, int] | None:
        """(oid, type, size) of the object `name`, or None if there is no such object."""
        proc.stdin.write(name.encode("utf-8", "surrogateescape") + b"\n")
        proc.stdin.flush()
        head = proc.stdout.readline()
        if not head.endswith(b"\n"):
            raise RuntimeError(f"git cat-file ended while it was asked for {name[:200]}")
        m = re.fullmatch(rb"([0-9a-f]{40,64}) (blob|tree|commit|tag) (\d+)\n", head)
        return (m[1].decode(), m[2].decode(), int(m[3])) if m else None

    def name(self, name: str) -> tuple[str, str, int] | None:
        return self._ask(self.names, name)

    def read(self, oid: str) -> str:
        found = self._ask(self.contents, oid)
        if found is None:
            raise RuntimeError(f"git cat-file cannot read {oid}")
        data = self.contents.stdout.read(found[2] + 1)
        if len(data) != found[2] + 1:
            raise RuntimeError(f"git cat-file ended inside {oid}")
        # what subprocess does for text=True, so this is the text `git show` gave
        return data[:-1].decode(locale.getpreferredencoding(False)).replace("\r\n", "\n").replace("\r", "\n")


@functools.lru_cache(maxsize=None)
def _objects(cwd: Path, pid: int) -> Objects:
    return Objects(cwd)


def objects(cwd: Path) -> Objects:
    # by process id: a forked worker must not share the pipes of its parent.
    return _objects(cwd, os.getpid())


@functools.lru_cache(maxsize=1024)
def text_of(oid: str, cwd: Path) -> str:
    return objects(cwd).read(oid)


@functools.lru_cache(maxsize=65536)
def blob_id(rev: str, path: str, cwd: Path) -> str | None:
    """The oid of the file, "" if the rev has no such path, None if it is not a file."""
    found = objects(cwd).name(f"{rev}:{path}")
    return "" if found is None else found[0] if found[1] == "blob" else None


def text_at(sha: str, path: str, cwd: Path) -> str:
    """The text of `git show sha:path`, empty if the rev has no such path."""
    oid = blob_id(sha, path, cwd)
    if oid is None:                          # a directory or a submodule
        return git(["show", f"{sha}:{path}"], cwd, check=False)
    return text_of(oid, cwd) if oid else ""


class Lines:
    """`line in Lines(text)` is `line in text` for a line without a newline; the set only answers most of them faster."""

    def __init__(self, text: str):
        self.text = text
        self.whole = {ln.strip() for ln in text.split("\n")}
        self.seen: dict[str, bool] = {}

    def __contains__(self, line: str) -> bool:
        if line in self.whole:
            return True
        if line not in self.seen:
            self.seen[line] = line in self.text
        return self.seen[line]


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
    # Blanking cannot create these names, so without them there is no assert to find.
    if "static_assert" not in text or not any(count in text for count, _, _ in FAMILIES):
        return []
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


@functools.lru_cache(maxsize=4096)
def op_assert_lines(text: str) -> dict[str, str]:
    """Stripped op-count assert lines -> their normalize_op_asserts form: owed, with only the count free."""
    spans = _op_assert_spans(text)
    if not spans:
        return {}
    hit = [False] * len(text)
    for span in spans:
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
    return op_count_of(text_at(rev, HEADER, cwd))


@functools.lru_cache(maxsize=None)
def op_count_of(text: str) -> int | None:
    try:
        return enum_count(text, blank_comments_and_strings(text), "ggml_op", "GGML_OP_COUNT")[0]
    except LayoutError:
        return None


def tracked(line: str) -> str:
    """The stripped line if its survival is worth tracking, else nothing."""
    return line if len(line) >= MIN_LINE and not TRIVIAL_RE.match(line) else ""


@functools.lru_cache(maxsize=1 << 19)
def line_facts(text: str) -> tuple[str, tuple[str, ...] | None]:
    """(the line a pin that adds `text` is owed, the feature names in its code; None if it is all comment)."""
    code = COMMENT_RE.sub("", text).strip()
    return tracked(text.strip()), tuple(SYMBOL_RE.findall(code)) if code else None


def derive(pin: dict, base: str, cwd: Path) -> dict:
    """What this pin puts in the tree, read off its own diff against the base.

    The fork point is merge-base(pin, base), not the pin's parent: a pin that
    has already had the base merged into it (which repin.py and every carry
    branch produce) would otherwise look like it contributed all of upstream.
    """
    fork = fork_point(pin["sha"], base, cwd)
    # --raw puts one ":mode mode oid oid status<TAB>path" line per file before the patch.
    diff = git(["diff", "--raw", "--patch", "--no-renames", fork, pin["sha"]], cwd)
    status, _, diff = diff.partition("\n\n") if diff.startswith(":") else ("", "", diff)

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
    asserts = {path: op_assert_lines(text_at(pin["sha"], path, cwd))
               for path in {p for p, _ in added}
               if in_op_scan(path)}
    # main_op_pin reads the enum, not an assert line the pin may only have reworded.
    pin_n = op_count(pin["sha"], cwd)
    main_op_pin = pin_n is not None and pin_n != op_count(fork, cwd)
    for cur, text in added:
        owed, names = line_facts(text)
        if cur in asserts and text.strip() in asserts[cur]:
            owed = tracked(asserts[cur][text.strip()])
        if owed:
            lines[cur].append(owed)
        if names is not None:
            symbols[cur].update(names)

    # Only symbols the base does not ALREADY have in that file are evidence of
    # this pin. Upstream naming an arch in a file the pin also touches is not
    # something the pin is owed.
    new_symbols: dict[str, list[str]] = {}
    for path, names in symbols.items():
        fresh = sorted(n for n in names
                       if n not in text_at(base, path, cwd))
        if fresh:
            new_symbols[path] = fresh

    added, owned = [], []
    for ln in status.split("\n"):
        if not ln.strip():
            continue
        code, path = ln.split("\t", 1)
        owned.append(path)
        if code.split(" ")[-1].startswith("A"):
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


def in_op_scan(path: str) -> bool:
    return path.startswith(("ggml/", "tests/")) and Path(path).suffix in SCAN_SUFFIXES


@functools.lru_cache(maxsize=4096)
def base_lines(base: str, path: str, cwd: Path) -> Lines:
    text = text_at(base, path, cwd)
    return Lines(normalize_op_asserts(text) if in_op_scan(path) else text)


@functools.lru_cache(maxsize=4096)
def merged_text(root: Path, path: str) -> str | None:
    target = root / path
    return target.read_text(errors="replace") if target.is_file() else None


@functools.lru_cache(maxsize=4096)
def merged_lines(root: Path, path: str) -> Lines:
    text = merged_text(root, path)
    return Lines(normalize_op_asserts(text) if in_op_scan(path) else text)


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
        text = base_lines(base, path, cwd)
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


class Graph:
    """The commits the pins contain and the base tag does not, read once.

    `inside[c]` has the bit of every such commit that `c` contains, itself included.
    `forks[c]` has the bit of every commit of the base that a commit of `c` sits on.
    """

    def __init__(self, shas: list[str], base: str, cwd: Path):
        known = [s for s in dict.fromkeys(shas) if (objects(cwd).name(s) or ("", ""))[1] == "commit"]
        self.known = frozenset(known)
        self.bit: dict[str, int] = {}
        self.inside: dict[str, int] = {}
        self.forks: dict[str, int] = {}
        self.fork_names: list[str] = []
        fork_bit: dict[str, int] = {}
        r = subprocess.run(["git", "rev-list", "--topo-order", "--reverse", "--parents", "--stdin"], cwd=cwd,
                           input="\n".join([*known, f"^{base}"]) + "\n", capture_output=True, text=True)
        if r.returncode != 0:                # the per-pin calls below report it
            self.known = frozenset()
            return
        for row in r.stdout.splitlines():    # parents before children
            sha, *parents = row.split()
            self.bit[sha] = len(self.bit)
            inside, forks = 1 << self.bit[sha], 0
            for p in parents:
                if p in self.inside:
                    inside |= self.inside[p]
                    forks |= self.forks[p]
                else:
                    if p not in fork_bit:
                        fork_bit[p] = len(self.fork_names)
                        self.fork_names.append(p)
                    forks |= 1 << fork_bit[p]
            self.inside[sha], self.forks[sha] = inside, forks

    def fork(self, sha: str) -> str | None:
        """The merge base with the base tag if there is a single fork; with more than one, git has to choose."""
        forks = self.forks.get(sha, 0)
        return self.fork_names[forks.bit_length() - 1] if forks and forks & (forks - 1) == 0 else None


WHOLE_FILE = "(the whole file)"             # counts as one line in pin-replacements.json
GRAPH: Graph | None = None


def fork_point(sha: str, base: str, cwd: Path) -> str:
    return (GRAPH.fork(sha) if GRAPH else None) or git(["merge-base", sha, base], cwd).strip()


@functools.lru_cache(maxsize=None)
def history(sha: str, base: str, cwd: Path) -> frozenset[str]:
    """Every commit that `sha` contains and the base tag does not."""
    return frozenset(git(["rev-list", sha, f"^{base}"], cwd).split())


@functools.lru_cache(maxsize=None)
def contains(sha: str, pinned: str, base: str, cwd: Path) -> bool:
    """`pinned` is in `sha` and not in the base tag."""
    if GRAPH and sha in GRAPH.inside:
        return pinned in GRAPH.bit and bool(GRAPH.inside[sha] >> GRAPH.bit[pinned] & 1)
    if GRAPH and sha in GRAPH.known:
        return False                         # the base tag has all of it
    return pinned in history(sha, base, cwd)


@functools.lru_cache(maxsize=1024)
def changes(base: str, sha: str, path: str, cwd: Path) -> tuple[tuple[str, str, str], ...]:
    """(commit, text oid before, text oid after) for the ordinary (non-merge) commits of base..sha that change `path`."""
    # --full-history: the pin may be a merge of an older head with the same file, and git would follow that side only
    fields = git(["log", "--full-history", "--no-merges", "--format=%x01%H", "--raw", "--no-abbrev", "--no-renames", "-z",
                  f"{base}..{sha}", "--", path], cwd).split("\0")
    out, commit = [], ""
    for i, f in enumerate(fields):
        f = f.lstrip("\n")
        if f.startswith("\x01"):
            commit = f[1:].strip()
        elif f.startswith(":") and fields[i + 1] == path:
            old_mode, new_mode, old, new, _ = f[1:].split(" ")
            is_file = lambda mode: mode[:2] in ("10", "12")  # noqa: E731 - not a submodule
            out.append((commit, old if is_file(old_mode) else "", new if is_file(new_mode) else ""))
    return tuple(out)


@functools.lru_cache(maxsize=None)
def removals(base: str, sha: str, path: str, line: str, cwd: Path) -> frozenset[str]:
    """Ordinary (non-merge) commits in base..sha after which `path` no longer has `line`."""
    def has(oid: str) -> bool:
        return bool(oid) and line in text_of(oid, cwd)
    return frozenset(c for c, old, new in changes(base, sha, path, cwd) if has(old) and not has(new))


@functools.lru_cache(maxsize=None)
def code_commit(sha: str, cwd: Path) -> str:
    """The commit below `sha` if `sha` only adds license lines of ours to files, else `sha`: a later pin was made from the code.

    A merge that has exactly the files of one of its parents adds nothing, so that parent counts."""
    row = git(["rev-list", "--parents", "-n1", sha], cwd).split()
    if len(row) > 2:
        tree, *trees = git(["rev-parse", *(f"{c}^{{tree}}" for c in row)], cwd).split()
        return code_commit(row[1 + trees.index(tree)], cwd) if tree in trees else sha
    if len(row) != 2:
        return sha
    raw = git(["diff-tree", "-r", "--raw", "--no-abbrev", "--no-renames", row[1], sha], cwd).splitlines()
    for ln in raw:
        meta, path = ln.split("\t", 1)
        old_mode, new_mode, old, new, status = meta[1:].split(" ")
        if status != "M" or old_mode != new_mode:
            return sha
        try:
            before, after = (license_header.code(path, text_of(o, cwd).encode()) for o in (old, new))
        except ValueError:
            return sha
        if before != after:
            return sha
    return row[1] if raw else sha


def replaced_by(pin: dict, path: str, line: str, later: list[dict], base: str, cwd: Path) -> str | None:
    """The later pin that removed `line` on purpose, if there is one.

    A pin may extend an earlier pin of the set and reword its lines. Three things
    must hold, or the line counts as lost by the merge:
      * the later pin CONTAINS the exact commit pinned here (not an older head; a last commit that only adds
        license lines, or a merge with the files of one parent, does not count),
      * its own tree, before any merge of the set, no longer has the line,
      * an ordinary commit on top of that pinned commit removed the line. A removal by
        a merge commit does not count (that is how a bad resolution looks), nor one on a
        side branch that never held this pin.
    """
    sha = code_commit(pin["sha"], cwd) if later else ""
    for other in later:
        if (contains(other["sha"], sha, base, cwd)
                and line not in text_at(other["sha"], path, cwd)
                and any(contains(c, sha, base, cwd) for c in removals(base, other["sha"], path, line, cwd))):
            return f"{other['src']}#{other['num']}"
    return None


def removed_file_by(pin: dict, path: str, later: list[dict], base: str, cwd: Path) -> str | None:
    sha = code_commit(pin["sha"], cwd) if later else ""
    for other in later:
        if (contains(other["sha"], sha, base, cwd)
                and blob(other["sha"], path, cwd) is None
                and any(old and not new and contains(c, sha, base, cwd)
                        for c, old, new in changes(base, other["sha"], path, cwd))):
            return f"{other['src']}#{other['num']}"
    return None


def dropped_upstream(pin: dict, fork: str, path: str, line: str, base: str, cwd: Path) -> bool:
    """Upstream wrote `line` and upstream took it out again, so its absence is not the pin's loss.

    `git diff` lists an unchanged line as removed and added again when the pin puts new code around it. Once upstream
    drops that line the merge rightly drops it too (b13685: 4 lines of server-context.cpp, 63 pins). Both must hold:
      * every copy at the pin is at its fork point too, with the same indentation and the same line before and after
        it: a line the pin wrote, moved into other code or indented anew is the pin's own,
      * the base tag no longer has it. If the base still does, a merge of this set lost it.
    """
    def copies(rev: str) -> Counter:
        lines = ["", *text_at(rev, path, cwd).split("\n"), ""]
        return Counter(c for c in zip(lines, lines[1:], lines[2:]) if c[1].strip() == line)
    at_pin = copies(pin["sha"])
    return line not in base_lines(base, path, cwd) and bool(at_pin) and not at_pin - copies(fork)


def check(pin: dict, contract: dict, root: Path, base: str, cwd: Path,
          threshold: float, later: list[dict] | None = None,
          replaced: list[tuple[str, str, str, str]] | None = None) -> list[str]:
    problems = []

    gone = {}
    for path in contract["added_files"]:
        if not (root / path).exists() and (by := removed_file_by(pin, path, later or [], base, cwd)):
            gone[path] = by
            if replaced is not None:
                replaced.append((f"{pin['src']}#{pin['num']}", by, path, WHOLE_FILE))

    for path, names in sorted(contract["symbols"].items()):
        if path in gone:
            continue
        text = merged_text(root, path) or ""
        for name in names:
            if name not in text:
                problems.append(
                    f"{name} is missing from {path}; the pin adds it there and "
                    "the merged tree does not have it")

    for path in contract["added_files"]:
        if path not in gone and not (root / path).exists():
            problems.append(f"{path} is added by the pin and missing from the merged tree")

    for path, wanted in sorted(contract["lines"].items()):
        if merged_text(root, path) is None:
            continue                          # already reported, or a deletion
        text = merged_lines(root, path)
        # PATCH lines are judged by rpc_raised (comment-blanked), never by raw text.
        patch = [w for w in wanted if RPC_PATCH_RE.match(w)]
        lost = [w for w in wanted if not RPC_PATCH_RE.match(w) and w not in text]
        if patch and not rpc_raised(text_at(pin["sha"], path, cwd), text.text,
                                    allow_newer_series=contract.get("main_op_pin", False)):
            lost += patch
        kept_out = []
        for w in lost:
            by = replaced_by(pin, path, w, later or [], base, cwd)
            if by is None:
                if not dropped_upstream(pin, contract["fork"], path, w, base, cwd):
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


def judge(i: int, pins: list[dict], root: Path, cwd: Path, args: argparse.Namespace) -> dict:
    """Everything one pin adds to the report and the log. Reads only; safe in any order."""
    pin = pins[i]
    name = f"{pin['src']}#{pin['num']}"
    out: dict = {"stdout": [], "stderr": [], "failed": False, "notice": None}
    try:
        contract = derive(pin, args.base, cwd)
    except RuntimeError as e:
        out["entry"] = {"pin": name, "sha": pin["sha"], "problems": [str(e)]}
        out["stderr"].append(f"ERROR {name}: {e}")
        out["failed"] = True
        return out

    entry = out["entry"] = {
        "pin": name,
        "sha": pin["sha"],
        "fork": contract["fork"],
        "symbols": contract["symbols"],
        "added_files": contract["added_files"],
        "line_count": sum(len(v) for v in contract["lines"].values()),
        "problems": [],
    }

    if args.emit:
        # Only the families that NAME a feature are printed. Every symbol
        # is still checked; a new file legitimately contributes a hundred
        # LLM_TENSOR_ names and listing them buries the one that matters.
        sym = sorted({s for v in contract["symbols"].values() for s in v
                      if s.startswith(HEADLINE)})
        out["stdout"].append(f"{name:>18}  {entry['line_count']:>5} lines, "
                             f"{len(contract['added_files'])} new files, symbols: "
                             f"{', '.join(sym) if sym else '-'}")
        return out

    replaced: list[tuple[str, str, str, str]] = []
    problems = check(pin, contract, root, args.base, cwd, args.threshold,
                     later_pins(pins, pin), replaced)
    entry["replaced"] = replaced
    hit, total = redundancy(contract, args.base, cwd)
    entry["problems"] = problems
    entry["redundant_lines"] = [hit, total]

    if total and hit / total >= args.redundant_at:
        note = (f"the base tag already has {hit}/{total} ({hit / total:.0%}) of the "
                "lines this pin adds; upstream has taken this work and the entry "
                "should be deleted from pr-set.json")
        entry["notices"] = [note]
        out["notice"] = f"{name}: {note}"

    if problems:
        out["failed"] = True
        out["stderr"] += [f"FAIL {name}", *(f"     {p}" for p in problems)]
    else:
        out["stdout"].append(
            f"ok   {name}: {len(contract['symbols'])} file(s) with new symbols, "
            f"{entry['line_count']} line(s) accounted for"
            + (f", {len(replaced)} of them replaced by a later pin" if replaced else ""))
        out["stdout"] += [f"     {path}: replaced by {by}: {line[:90]}" for _, by, path, line in replaced]
    return out


def judge_all(pins: list[dict], root: Path, cwd: Path, args: argparse.Namespace):
    """One judge() result per pin, in list order whatever the number of processes."""
    global GRAPH
    GRAPH = Graph([p["sha"] for p in pins], args.base, cwd)
    job = functools.partial(judge, pins=pins, root=root, cwd=cwd, args=args)
    if args.jobs < 2 or len(pins) < 2:
        yield from map(job, range(len(pins)))
        return
    # fork, so the workers have GRAPH. Not a Pool: that waits for ever if a worker is killed. Last pins first: they are the largest.
    with ProcessPoolExecutor(min(args.jobs, len(pins)), multiprocessing.get_context("fork")) as pool:
        futures = [pool.submit(job, i) for i in reversed(range(len(pins)))]
        for f in reversed(futures):
            yield f.result()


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
    ap.add_argument("--jobs", type=int, default=1,
                    help="processes to check with; the verdict, the report and the log do not depend on it")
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

    for result in judge_all(pins, root, cwd, args):
        entry = result["entry"]
        report["pins"].append(entry)
        all_replaced += entry.get("replaced", [])
        failed += result["failed"]
        if result["notice"]:
            notices.append(result["notice"])
        for ln in result["stdout"]:
            print(ln)
        for ln in result["stderr"]:
            print(ln, file=sys.stderr)
    if len(report["pins"]) != len(pins):
        raise SystemExit(f"checked {len(report['pins'])} of {len(pins)} pins")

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
