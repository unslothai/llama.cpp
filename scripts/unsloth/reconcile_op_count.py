#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Reconcile the hand-written ggml op counts after the pins are merged.

Two pins that each add an op both take `GGML_OP_COUNT`'s assert to N+1; git merges the identical edits silently, leaving N+2 entries under N+1 asserts that do not compile.
"""

from __future__ import annotations

import argparse
import functools
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge_checks import _raw_delim  # noqa: E402

HEADER = "ggml/include/ggml.h"
SOURCE = "ggml/src/ggml.c"
RPC_HEADER = "ggml/include/ggml-rpc.h"
RPC_PARTS = ("MAJOR", "MINOR", "PATCH")
FAMILIES = (
    ("GGML_OP_COUNT", "ggml_op", ("GGML_OP_NAME", "GGML_OP_SYMBOL")),
    ("GGML_UNARY_OP_COUNT", "ggml_unary_op", ("GGML_UNARY_OP_NAME",)),
    ("GGML_GLU_OP_COUNT", "ggml_glu_op", ("GGML_GLU_OP_NAME",)),
)
SCAN_SUFFIXES = {".h", ".c", ".cpp", ".hpp", ".cu", ".cuh", ".m", ".mm"}


class LayoutError(Exception):
    """A layout this tool cannot read, or a git lookup it needs, failed."""


# The only places where something can start that has to be blanked.
START_RE = re.compile(r"""R"|//|/\*|["']""")
QUOTE_END = {q: re.compile(r"\\|" + q) for q in "\"'"}


@functools.lru_cache(maxsize=256)
def blank_comments_and_strings(text: str) -> str:
    """Same length as text, comments blanked to spaces, string and char literals to 'S'."""
    out, done = [], 0
    i, n = 0, len(text)
    while m := START_RE.search(text, i):
        i = m.start()
        c = text[i]
        delim = _raw_delim(text, i)
        fill = "S"
        if delim is not None:
            end = text.find(")" + delim + '"', i + len(delim) + 3)
            j = n if end < 0 else end + len(delim) + 2
        elif text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            fill = " "
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            fill = " "
        elif c == "R" or c == "'" and re.search(r"(?<![\w.])\.?\d[\w.']*$", text[max(0, i - 64):i]):
            i += 1      # not a raw string, or a C++14 digit separator and not a char literal
            continue
        else:
            j = i + 1
            while (q := QUOTE_END[c].search(text, j)) and q[0] == "\\":
                j = q.end() + 1
            j = q.end() if q else n
        out += (text[done:i], re.sub(r"[^\n]", fill, text[i:j]))
        i = done = j
    out.append(text[done:])
    return "".join(out)


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def braced_body(clean: str, open_pos: int) -> tuple[int, int]:
    depth = 0
    for i in range(open_pos, len(clean)):
        if clean[i] == "{":
            depth += 1
        elif clean[i] == "}":
            depth -= 1
            if depth == 0:
                return open_pos + 1, i
    raise LayoutError("unbalanced braces")


def item_spans(body: str) -> list[tuple[int, int]]:
    spans, depth, st = [], 0, 0
    for i, c in enumerate(body + ","):
        if c in "({[":
            depth += 1
        elif c in ")}]":
            depth -= 1
        elif c == "," and depth == 0:
            if body[st:i].strip():
                spans.append((st, i))
            st = i + 1
    return spans


def top_level_items(body: str) -> list[str]:
    return [body[a:b].strip() for a, b in item_spans(body)]


def enum_count(text: str, clean: str, enum: str, count: str) -> tuple[int, int]:
    n, line, _ = enum_entries(text, clean, enum, count)
    return n, line


def enum_entries(text: str, clean: str, enum: str, count: str) -> tuple[int, int, list[str]]:
    m = re.search(r"\benum\s+" + re.escape(enum) + r"\s*\{", clean)
    if not m:
        raise LayoutError(f"enum {enum} not found in {HEADER}")
    start, end = braced_body(clean, m.end() - 1)
    if re.search(r"^\s*#", clean[start:end], re.M):
        raise LayoutError(f"enum {enum} ({HEADER}:{line_of(text, m.start())}) has preprocessor lines")
    value, names = 0, []
    for item in top_level_items(clean[start:end]):
        name, _, init = (x.strip() for x in item.partition("="))
        if init:
            if not re.fullmatch(r"\d+", init):
                raise LayoutError(f"enum {enum}: {name} = {init} is not a plain integer")
            if int(init) != value:
                # tables are indexed by enum value, so a gap or alias breaks them
                raise LayoutError(f"enum {enum}: {name} = {init}, expected the sequential value {value}")
        if name == count:
            return value, line_of(text, m.start()), names
        names.append(name)
        value += 1
    raise LayoutError(f"{count} is not in enum {enum} ({HEADER}:{line_of(text, m.start())})")


def table_count(text: str, clean: str, table: str) -> tuple[int, int]:
    items, line = table_entries(text, clean, table)
    return len(items), line


def table_entries(text: str, clean: str, table: str) -> tuple[list[tuple[str, int]], int]:
    m = re.search(r"\bstatic\s+const\s+char\s*\*\s*" + re.escape(table) + r"\s*\[[^\]]*\]\s*=\s*\{", clean)
    if not m:
        raise LayoutError(f"table {table} not found in {SOURCE}")
    start, end = braced_body(clean, m.end() - 1)
    if re.search(r"^\s*#", clean[start:end], re.M):
        raise LayoutError(f"table {table} ({SOURCE}:{line_of(text, m.start())}) has preprocessor lines")
    items = []
    for a, b in item_spans(clean[start:end]):
        a, b = start + a, start + b
        raw = "".join(t for t, c in zip(text[a:b], clean[a:b]) if c == t or c == "S")
        items.append((" ".join(raw.split()), line_of(text, a + len(clean[a:b]) - len(clean[a:b].lstrip()))))
    return items, line_of(text, m.start())


def check_order(names: list[str], prefix: str, table: str, entries: list[tuple[str, int]]) -> list[str]:
    bad = []
    for i, (name, (entry, eline)) in enumerate(zip(names, entries)):
        want = '"' + (name[len(prefix):] if name.startswith(prefix) else name) + '"'
        if entry != want:
            bad.append(f"{SOURCE}:{eline}: {table}[{i}] is {entry}, enum entry {i} is {name} (expected {want})")
    return bad


def git_text(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                          encoding="utf-8", errors="surrogateescape")


def git_lines(root: Path, *args: str) -> list[str]:
    """stdout lines; `git grep` exits 1 for no match, anything else nonzero (a bad ref) is an error."""
    r = git_text(root, *args)
    if r.returncode == 1 and args[0] == "grep":
        return []
    if r.returncode:
        raise LayoutError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.splitlines()


def base_has_assert(root: Path, ref: str, count: str) -> bool:
    pat = assert_re(count)
    for path in git_lines(root, "grep", "-l", "-F", count, ref, "--", "ggml"):
        path = path.split(":", 1)[1] if path.startswith(ref + ":") else path
        if Path(path).suffix in SCAN_SUFFIXES and pat.search(blank_comments_and_strings(git_show(root, ref, path))):
            return True
    return False


def check_symbols(root: Path, ref: str, names: list[str], entries: list[tuple[str, int]]) -> list[str]:
    bh, bs = git_show(root, ref, HEADER), git_show(root, ref, SOURCE)
    _, _, bnames = enum_entries(bh, blank_comments_and_strings(bh), "ggml_op", "GGML_OP_COUNT")
    bentries, _ = table_entries(bs, blank_comments_and_strings(bs), "GGML_OP_SYMBOL")
    if len(bnames) != len(bentries):
        raise LayoutError(f"GGML_OP_SYMBOL at {ref} has {len(bentries)} entries for {len(bnames)} ops")
    base = dict(zip(bnames, (e for e, _ in bentries)))
    return [f"{SOURCE}:{eline}: GGML_OP_SYMBOL[{i}] is {entry}, but {name} has {base[name]} at {ref}; "
            "a symbol line is out of place"
            for i, (name, (entry, eline)) in enumerate(zip(names, entries))
            if name in base and entry != base[name]]


def assert_re(count: str) -> re.Pattern:
    return re.compile(r"\bstatic_assert\s*\(\s*" + re.escape(count) + r"\s*==\s*(\d+)\s*,")


def find_asserts(root: Path, count: str) -> list[tuple[Path, int, int, int, int]]:
    pat = assert_re(count)
    hits = []
    # tests/test-backend-ops/common.h asserts GGML_OP_COUNT too, so two op pins break it the same way
    for p in sorted(q for d in ("ggml", "tests") for q in (root / d).rglob("*")):
        if p.suffix not in SCAN_SUFFIXES or not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="surrogateescape")
        if count not in text:
            continue
        for m in pat.finditer(blank_comments_and_strings(text)):
            hits.append((p, line_of(text, m.start()), int(m.group(1)), m.start(1), m.end(1)))
    return hits


def rewrite_assert(text: str, start: int, end: int, old: int, new: int) -> str:
    clean = blank_comments_and_strings(text)
    text = text[:start] + str(new) + text[end:]
    clean = clean[:start] + str(new) + clean[end:]
    comma = clean.find(",", start)
    s = comma + 1
    while 0 < s < len(clean) and clean[s].isspace():
        s += 1
    if comma >= 0 and s < len(text) and text[s] == '"':
        e = s
        while e < len(clean) and clean[e] == "S":
            e += 1
        text = text[:s] + re.sub(r"(?<!\d)" + str(old) + r"(?!\d)", str(new), text[s:e]) + text[e:]
    return text


def rpc_version_matches(text: str) -> dict[str, re.Match]:
    clean = blank_comments_and_strings(text)
    found = {}
    for part in RPC_PARTS:
        prefix = r"^[ \t]*#[ \t]*define[ \t]+RPC_PROTO_" + part + r"_VERSION\b"
        ms = list(re.finditer(prefix + r"[^\n]*", clean, re.M))
        if not ms:
            continue
        if len(ms) > 1:
            raise LayoutError(f"{len(ms)} RPC_PROTO_{part}_VERSION definitions in {RPC_HEADER}")
        # the whole value must be a plain integer ("1 - 1" is 0)
        ms = [re.compile(prefix + r"[ \t]+(\d+)[ \t\r]*", re.M).fullmatch(clean, ms[0].start(), ms[0].end())]
        if ms[0] is None:
            raise LayoutError(f"RPC_PROTO_{part}_VERSION is not a plain integer in {RPC_HEADER}")
        depth = sum(-1 if d == "endif" else 1
                    for d in re.findall(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|endif)\b", clean[:ms[0].start()], re.M))
        if depth:
            raise LayoutError(f"RPC_PROTO_{part}_VERSION is defined under a conditional in {RPC_HEADER}")
        found[part] = ms[0]
    return found


def rpc_version(text: str) -> tuple[dict[str, int], dict[str, tuple[int, int]]]:
    found = rpc_version_matches(text)
    vals, spans = {}, {}
    for part in RPC_PARTS:
        if part not in found:
            raise LayoutError(f"RPC_PROTO_{part}_VERSION not found in {RPC_HEADER}")
        vals[part], spans[part] = int(found[part].group(1)), found[part].span(1)
    return vals, spans


def git_show(root: Path, ref: str, path: str) -> str:
    r = git_text(root, "show", f"{ref}:{path}")
    if r.returncode:
        raise LayoutError(f"cannot read {path} at {ref}: {r.stderr.strip()}")
    return r.stdout


def base_has_file(root: Path, ref: str, path: str) -> bool:
    return bool(git_lines(root, "ls-tree", "--name-only", ref, "--", path))


def is_ancestor(root: Path, a: str, b: str) -> bool:
    r = git_text(root, "merge-base", "--is-ancestor", a, b)
    if r.returncode not in (0, 1):
        raise LayoutError(f"git merge-base --is-ancestor {a} {b} failed: {r.stderr.strip()}")
    return r.returncode == 0


def merged_pins(root: Path, base_ref: str) -> list[str]:
    """Pins merged onto base_ref: a repin.py merge takes the pin as first parent."""
    pins = []
    for line in git_lines(root, "rev-list", "--first-parent", "--parents", f"{base_ref}..HEAD"):
        parents = line.split()[1:]
        if len(parents) < 2:
            continue
        side = [p for p in parents[1:] if not is_ancestor(root, p, base_ref)]
        if side and not is_ancestor(root, base_ref, parents[0]):
            past = [p for p in side if past_base(root, base_ref, p)]
            for p in past:
                check_past_base(root, base_ref, "HEAD", line.split()[0], p)
            if past:
                # HEAD is a pin whose op enum and RPC version match the upstream it merged: nothing of its own
                break
        if side:
            pins += side
        else:
            pins.append(parents[0])
            break
    return pins


def op_entries_at(root: Path, ref: str) -> list[str]:
    text = git_show(root, ref, HEADER)
    return enum_entries(text, blank_comments_and_strings(text), "ggml_op", "GGML_OP_COUNT")[2]


def past_base(root: Path, base_ref: str, commit: str) -> bool:
    return is_ancestor(root, base_ref, commit) and not is_ancestor(root, commit, base_ref)


def op_rpc_at(root: Path, ref: str) -> tuple[list[str], tuple[int, ...]]:
    v, _ = rpc_version(git_show(root, ref, RPC_HEADER))
    return op_entries_at(root, ref), tuple(v[p] for p in RPC_PARTS)


def check_past_base(root: Path, base_ref: str, tip: str, merge: str, parent: str) -> None:
    """A pin that merged upstream past the base tag: fine when it changes no op and no RPC version of its own.

    Its own change is what the tip holds over the upstream commit it merged. When that moved the op enum or the
    RPC version, the pin's bump cannot be told from upstream's past the tag, so refuse rather than guess.
    """
    if op_rpc_at(root, tip) == op_rpc_at(root, parent):
        return
    raise LayoutError(f"{merge[:12]} merges {parent[:12]}, upstream past base {base_ref}, and the pin's op enum or "
                      f"RPC version differs from that upstream commit, so its own RPC bump cannot be checked against "
                      f"{base_ref}; pin a head of this PR whose upstream merges are all at or below {base_ref} "
                      f"(repin.py can merge {base_ref} into such a head), or keep the set on a base that contains "
                      f"{parent[:12]}")


def pin_before_base_merge(root: Path, base_ref: str, pin: str) -> str | None:
    """The pin, or the commit below the base merge repin.py made into it when nothing after moved the op count or RPC.

    Otherwise the fork point is the base, which already holds upstream's PATCH bump, so an identical bump reads as none.
    None: the pin merged upstream past the base and changes no op and no RPC version over it, so it has nothing to check.
    """
    for line in git_lines(root, "rev-list", "--first-parent", "--parents", f"{base_ref}..{pin}"):
        commit, *parents = line.split()
        if len(parents) < 2:
            continue
        past = [p for p in parents[1:] if past_base(root, base_ref, p)]
        for p in past:
            check_past_base(root, base_ref, pin, commit, p)
        if past:
            return None
        if (all(is_ancestor(root, p, base_ref) for p in parents[1:])
                and op_entries_at(root, pin) == op_entries_at(root, commit)
                and rpc_version(git_show(root, pin, RPC_HEADER))[0]
                == rpc_version(git_show(root, commit, RPC_HEADER))[0]):
            return pin_before_base_merge(root, base_ref, parents[0])
        break
    return pin


def unbumped_pins(root: Path, base_ref: str) -> tuple[list[str], int]:
    """Check each pin against its own fork point: the merged RPC version can hide a missing bump."""
    bad, bumped = [], 0
    for pin in merged_pins(root, base_ref):
        pin = pin_before_base_merge(root, base_ref, pin)
        if pin is None:
            continue
        fork = git_lines(root, "merge-base", base_ref, pin)[0]
        ph, fh = git_show(root, pin, HEADER), git_show(root, fork, HEADER)
        pn, _ = enum_count(ph, blank_comments_and_strings(ph), "ggml_op", "GGML_OP_COUNT")
        fn, _ = enum_count(fh, blank_comments_and_strings(fh), "ggml_op", "GGML_OP_COUNT")
        if pn == fn:
            continue
        pv, _ = rpc_version(git_show(root, pin, RPC_HEADER))
        fv, _ = rpc_version(git_show(root, fork, RPC_HEADER))
        if tuple(pv[p] for p in RPC_PARTS) <= tuple(fv[p] for p in RPC_PARTS):
            bad.append(f"merged pin {pin[:12]} changed GGML_OP_COUNT by {pn - fn:+d} versus its fork point "
                       f"{fork[:12]} without bumping RPC_PROTO_*_VERSION")
        else:
            bumped += 1
    return bad, bumped


def check_rpc(root: Path, base_ref: str | None, n: int, has_assert: bool = True) -> tuple[str, int | None]:
    if not base_ref:
        return ("refuse: the RPC assert guards RPC_PROTO_*_VERSION and can only be rewritten "
                "against the base tag; pass --base-ref", None)
    try:
        bh = git_show(root, base_ref, HEADER)
        base_n, _ = enum_count(bh, blank_comments_and_strings(bh), "ggml_op", "GGML_OP_COUNT")
        base_rpc = git_show(root, base_ref, RPC_HEADER)
        base_v, _ = rpc_version(base_rpc)
        cur_v, _ = rpc_version((root / RPC_HEADER).read_text(encoding="utf-8", errors="surrogateescape"))
        unbumped, bumped = unbumped_pins(root, base_ref)
    except (LayoutError, OSError) as e:
        return (f"refuse: {e}", None)
    if not has_assert and assert_re("GGML_OP_COUNT").search(blank_comments_and_strings(base_rpc)):
        return (f"refuse: the GGML_OP_COUNT static_assert that {RPC_HEADER} has at {base_ref} is gone from the "
                "merged tree (deleted or commented out); it is what makes an op change bump RPC_PROTO_*_VERSION", None)
    fmt = lambda v: ".".join(str(v[p]) for p in RPC_PARTS)  # noqa: E731
    if (cur_v["MAJOR"], cur_v["MINOR"]) < (base_v["MAJOR"], base_v["MINOR"]):
        return (f"refuse: RPC_PROTO_*_VERSION regressed from {fmt(base_v)} at {base_ref} to {fmt(cur_v)} "
                "in the merged tree", None)
    delta = n - base_n
    print(f"rpc  GGML_OP_COUNT {base_n} at {base_ref} -> {n}; RPC_PROTO {fmt(base_v)} -> {fmt(cur_v)}")
    if unbumped:
        return ("refuse: " + "; ".join(unbumped) + "; a pin added or removed an op without bumping the RPC "
                "protocol", None)
    if delta and cur_v == base_v and not bumped:
        return (f"refuse: GGML_OP_COUNT changed by {delta:+d} versus {base_ref} but RPC_PROTO_*_VERSION "
                f"is still {fmt(base_v)}; a pin added or removed an op without bumping the RPC protocol", None)
    same_mm = all(cur_v[p] == base_v[p] for p in ("MAJOR", "MINOR"))
    if same_mm and not delta and cur_v["PATCH"] < base_v["PATCH"]:
        return (f"refuse: RPC_PROTO_*_VERSION regressed from {fmt(base_v)} at {base_ref} to {fmt(cur_v)} "
                "in the merged tree", None)
    # removed ops count like added ones; identical PATCH bumps merge to one in either direction
    if delta and same_mm and cur_v["PATCH"] - base_v["PATCH"] < abs(delta):
        return ("ok", base_v["PATCH"] + abs(delta))
    return ("ok", None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=".", help="the merged llama.cpp tree")
    ap.add_argument("--base-ref", help="git ref of the tag the pins were merged onto; required to "
                    "rewrite the RPC op-count assert")
    ap.add_argument("--dry-run", action="store_true", help="report, change nothing")
    args = ap.parse_args()
    root = Path(args.root).resolve()

    try:
        htext = (root / HEADER).read_text(encoding="utf-8", errors="surrogateescape")
        stext = (root / SOURCE).read_text(encoding="utf-8", errors="surrogateescape")
    except OSError as e:
        print(f"reconcile_op_count: {e}", file=sys.stderr)
        return 2
    hclean, sclean = blank_comments_and_strings(htext), blank_comments_and_strings(stext)
    rpc_path = root / RPC_HEADER

    plan: dict[Path, list[tuple[int, int, int, int, bool]]] = {}
    bad = layout = 0
    for count, enum, tables in FAMILIES:
        asserts = find_asserts(root, count)
        rpc_check = count == "GGML_OP_COUNT" and bool(args.base_ref) and (
            rpc_path.is_file() or base_has_file(root, args.base_ref, RPC_HEADER))
        # before parsing: an unreadable layout must not hide a deleted last assert
        if not asserts and args.base_ref:
            try:
                had = base_has_assert(root, args.base_ref, count)
            except LayoutError as e:
                print(f"ERROR {count}: {e}", file=sys.stderr)
                bad += 1
                continue
            if had:
                print(f"{count}: {args.base_ref} has a static_assert({count} == ...) under ggml/ and the merged "
                      "tree has none (deleted or commented out); restore it", file=sys.stderr)
                bad += 1
                continue
        try:
            n, eline, names = enum_entries(htext, hclean, enum, count)
            entries = {t: table_entries(stext, sclean, t) for t in tables}
        except LayoutError as e:
            if not asserts and not rpc_check and not re.search(r"\benum\s+" + re.escape(enum) + r"\b", hclean):
                print(f"skip {count}: no static_assert in the tree and {e}")
                continue
            print(f"ERROR {count}: {e}", file=sys.stderr)
            layout += 1
            continue
        wrong = {t: (len(v[0]), v[1]) for t, v in entries.items() if len(v[0]) != n}
        if wrong:
            for t, (k, tline) in wrong.items():
                print(f"{SOURCE}:{tline}: {t} has {k} entries, enum {enum} has {n} before {count} "
                      f"({HEADER}:{eline}); a merge dropped or duplicated an entry", file=sys.stderr)
            bad += 1
            continue
        order = check_order(names, count[:-len("COUNT")], tables[0], entries[tables[0]][0])
        if count == "GGML_OP_COUNT" and args.base_ref:
            try:
                order += check_symbols(root, args.base_ref, names, entries["GGML_OP_SYMBOL"][0])
            except LayoutError as e:
                order.append(f"cannot check GGML_OP_SYMBOL order: {e}")
        if order:
            for x in order[:10]:
                print(x, file=sys.stderr)
            print(f"{count}: {len(order)} table entr{'y is' if len(order) == 1 else 'ies are'} out of enum order",
                  file=sys.stderr)
            bad += 1
            continue
        if not asserts and not rpc_check:
            print(f"ok   {count} = {n}: enum and {', '.join(tables)} agree; no static_assert in the tree")
            continue
        stale = [a for a in asserts if a[2] != n]
        # checked against the base even when current: a pin may have edited it
        rpc_assert = any(p == rpc_path for p, *_ in asserts)
        rpc_stale = any(p == rpc_path for p, *_ in stale)
        if rpc_assert and not args.base_ref and not rpc_stale:
            print(f"note {RPC_HEADER}: RPC_PROTO_*_VERSION not checked (no --base-ref); the assert already says {n}")
        elif rpc_assert or rpc_check:
            verdict, patch = check_rpc(root, args.base_ref, n, rpc_assert)
            if verdict != "ok":
                print(f"{RPC_HEADER}: {verdict[len('refuse: '):]}", file=sys.stderr)
                bad += 1
                continue
            if patch is not None:
                vals, spans = rpc_version(rpc_path.read_text(encoding="utf-8", errors="surrogateescape"))
                old = vals["PATCH"]
                plan.setdefault(rpc_path, []).append((*spans["PATCH"], old, patch, False))
                print(f"fix  {RPC_HEADER}: RPC_PROTO_PATCH_VERSION {old} -> {patch} (the op count changed by "
                      f"more than PATCH moved: identical bumps from several pins merged into one)")
        if not stale:
            print(f"ok   {count} = {n}: enum and {', '.join(tables)} agree, {len(asserts)} assert(s) already say {n}")
            continue
        for p, i, v, st, en in stale:
            plan.setdefault(p, []).append((st, en, v, n, True))
            print(f"fix  {p.relative_to(root).as_posix()}:{i}: {count} == {v} -> {n}")
        print(f"ok   {count} = {n}: enum and {', '.join(tables)} agree; {len(stale)} of {len(asserts)} "
              f"assert(s) {'would be ' if args.dry_run else ''}rewritten")

    if bad or layout:
        print(f"\nreconcile_op_count: {bad} mismatch(es) or unbumped RPC version(s), {layout} unreadable "
              "layout(s); nothing rewritten", file=sys.stderr)
        return 1 if bad else 2
    if not args.dry_run:
        for p, edits in plan.items():
            text = p.read_text(encoding="utf-8", errors="surrogateescape")
            for st, en, old, new, is_assert in sorted(edits, reverse=True):
                if is_assert:
                    text = rewrite_assert(text, st, en, old, new)
                else:
                    text = text[:st] + str(new) + text[en:]
            p.write_text(text, encoding="utf-8", errors="surrogateescape")
    nfix = sum(map(len, plan.values()))
    print(f"reconcile_op_count: {'clean' if not plan else ('would rewrite ' if args.dry_run else 'rewrote ') + str(nfix) + ' line(s)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
