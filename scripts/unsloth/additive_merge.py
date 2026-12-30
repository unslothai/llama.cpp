#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Resolve merge conflicts that are provably pure add/add, and only those.

The conflict that keeps breaking the nightly is always the same shape: upstream
registers a new architecture in a fallthrough group and one of our pinned PRs
registers another one at the same spot. Neither side changed a line the other
side touched -- both only added, at a place where the merge base had nothing.
The union of the two additions is the resolution, and it is mechanical.

Anything else is left conflicted and reported. In particular a conflict where
the merge base is non-empty means at least one side *edited* shared text, and
picking a side or unioning them is a guess. This script never guesses.

The two additions are compared on their CONTENT, not on the braces around it.
A case arm is `case X:`, a body, and `} break;`, and two arms for different
architectures share that last part whatever they do. Treating the scaffolding
as evidence that the same change was made twice refuses exactly the conflict
this script exists for; see STRUCTURAL below.

The one exception: a conflict recorded word for word in merge-resolutions.json gets its recorded answer.

Our license lines (license_header.py: the header and the marks around our blocks) are no content: where a side has them, the file is merged
again without them, then the header is put back once and each mark at its block. A line with any other text is content like every other line.
Every merge of pins runs with merge_args(): for a file with marks git asks this script (license_merge.sh) in place of its own text merge. Git alone
does not always stop there: in a merge with several bases it once kept a function twice, without a conflict.

Reads a conflicted work tree, writes resolutions in place, exits 0 if every
conflict in every file was resolved and 1 otherwise. `--report` emits JSON
describing what it did for the caller to quote in a PR body.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import license_header

OURS = "<<<<<<< "
BASE = "||||||| "
SEP = "======="
THEIRS = ">>>>>>> "


RECORDED = Path(__file__).resolve().parent / "merge-resolutions.json"


HERE = Path(__file__).resolve().parent


def merge_args(here: Path = HERE) -> list[str]:
    """Options of git for a merge of pins; `here` is the folder of these scripts for as long as the merge runs. diff3 shows the base to this script."""
    return ["-c", "merge.conflictStyle=diff3", "-c", f"core.attributesFile={here / 'license.gitattributes'}",
            "-c", f"merge.license.driver=sh {shlex.quote(str(here / 'license_merge.sh'))} %O %A %B %L %S %X %Y %P",
            "-c", "merge.license.recursive=text"]    # between several merge bases git's own merge: thousands of calls, and only the base text comes from it


class Unresolvable(Exception):
    """A conflict this script is not allowed to decide."""


FIELDS = ("file", "base", "upstream", "pin", "why", "date", "ours", "theirs", "resolution")


def load_recorded(path: Path = RECORDED) -> dict[tuple[str, str, str], tuple]:
    """{(file, ours, theirs): (entry number, resolution, base or None)} from merge-resolutions.json; no file records nothing.

    The base is not in the key: with several merge bases git makes one up, and its text may hold markers of its own.
    """
    if not path.exists():
        return {}
    out: dict = {}
    for n, e in enumerate(json.loads(path.read_text(encoding="utf-8"))["resolutions"], 1):
        gone = [k for k in FIELDS if not e.get(k) and not (e.get("base_lines") and isinstance(e.get(k), list))]
        if gone:
            raise ValueError(f"{path.name}: entry {n} has no {', '.join(gone)}")
        key = (e["file"], "\n".join(e["ours"]), "\n".join(e["theirs"]))
        if not (nonblank(e["ours"]) and nonblank(e["theirs"])) and not nonblank(e.get("base_lines", [])):
            raise ValueError(f"{path.name}: entry {n} has an empty side and no base_lines")
        if key in out:
            raise ValueError(f"{path.name}: entries {out[key][0]} and {n} answer the same text")
        out[key] = (n, e["resolution"], "\n".join(e["base_lines"]) if e.get("base_lines") else None)
    return out


USED = re.compile(r"^recorded answer (\d+) used for (.+)$", re.M)
UNION = re.compile(r"^both sides kept in ", re.M)


def stale(log: str, path: Path = RECORDED) -> list[str]:
    if not path.exists():
        return []
    used = {int(m[1]) for m in USED.finditer(log)}
    return [f"entry {n} of {path.name} ({e['file']}, {e['pin']}, made for {e['base']}) was not used on this base; "
            "delete it once no base we may fall back to needs it"
            for n, e in enumerate(json.loads(path.read_text(encoding="utf-8"))["resolutions"], 1) if n not in used]


def parse_conflicts(lines: list[str]) -> list[tuple[int, int, list[str], list[str], list[str]]]:
    """Split diff3-style content into (start, end, ours, base, theirs) regions.

    Raises Unresolvable if the markers do not nest as diff3 promises, which
    means the file is not in the state we think it is.
    """
    regions = []
    i = 0
    n = len(lines)
    while i < n:
        if not lines[i].startswith(OURS):
            i += 1
            continue
        start = i
        ours: list[str] = []
        base: list[str] = []
        theirs: list[str] = []
        cur = ours
        seen_base = False
        i += 1
        while True:
            if i >= n:
                raise Unresolvable(f"unterminated conflict starting at line {start + 1}")
            ln = lines[i]
            if ln.startswith(OURS):
                raise Unresolvable(f"nested conflict marker at line {i + 1}")
            if ln.startswith(BASE):
                cur = base
                seen_base = True
            elif ln.rstrip("\n") == SEP:
                cur = theirs
            elif ln.startswith(THEIRS):
                i += 1
                break
            else:
                cur.append(ln)
            i += 1
        if not seen_base:
            # Without the base section we cannot tell add/add from edit/edit.
            raise Unresolvable(
                f"conflict at line {start + 1} has no base section; "
                "re-checkout with --conflict=diff3"
            )
        regions.append((start, i, ours, base, theirs))
    return regions


def nonblank(lines: list[str]) -> list[str]:
    return [ln.strip() for ln in lines if ln.strip()]


# A line that closes or opens a block and nothing else. Two INDEPENDENT case
# arms in the same switch share these by construction -- `{`, `} break;`, `}`
# are what a case arm is made of, not what makes it that case arm -- so finding
# them on both sides says nothing about whether the two sides added the same
# construct. Matching them as "shared" is what refused the real add/add of
# PROJECTOR_TYPE_KIMIK3 next to PROJECTOR_TYPE_DEEPSEEK4V in tools/mtmd/clip.cpp
# with "one change made twice: {, } break;", when the two arms had no line of
# actual content in common.
#
# Deliberately narrow: braces, brackets, parens, semicolons and commas, around
# at most one bare block-terminating keyword. `break;` matches, `return true;`
# does not, and anything naming a type, a constant or a function does not.
STRUCTURAL = re.compile(r"^[\s{}()\[\];,]*(?:break|continue|return|pass)?[\s{}()\[\];,]*$")


def identifying(lines: list[str]) -> set[str]:
    """The lines that say WHICH construct this is, ignoring block scaffolding."""
    return {ln for ln in nonblank(lines) if not STRUCTURAL.match(ln)}


# `case FOO:`, `case FOO :`, `default:`. A fallthrough label may carry no body
# at all, which is the shape the nightly hits most often.
CASE_LABEL = re.compile(r"^(?:case\s+[^:]+|default\s*):")


def case_arms(lines: list[str]) -> set[str] | None:
    """The case labels this side adds, or None if it is not a run of case arms.

    None, not an empty set: "adds no case arm" and "adds case arms, none of
    which the other side adds" have to be told apart, and only the second one
    licenses the union below.
    """
    ident = [ln for ln in nonblank(lines) if not STRUCTURAL.match(ln)]
    if not ident or not CASE_LABEL.match(ident[0]):
        return None
    return {ln for ln in ident if CASE_LABEL.match(ln)}


# `struct Foo : Base {`, `class Foo final {`, `enum class Foo {`. Only a definition
# that opens with its name counts; a forward declaration or a use does not.
TYPE_DECL = re.compile(r"^(?:struct|class|union|enum(?:\s+class)?)\s+([A-Za-z_]\w*)\b[^;]*$")
# A comment line above a definition (`// Inkling dMel: ...`) says nothing about which
# construct follows, so it does not decide whether a side opens with one.
COMMENT = re.compile(r"^(?://|/\*|\*)")


def type_defs(lines: list[str]) -> set[str] | None:
    """The type names this side defines, or None if it does not open with a type definition.

    The same reasoning as case_arms: two independent types added at one spot share
    method signatures by construction (two audio preprocessors both override
    `preprocess(...)`), which says nothing about the two additions being one change.
    """
    ident = [ln for ln in nonblank(lines) if not STRUCTURAL.match(ln) and not COMMENT.match(ln)]
    if not ident or not TYPE_DECL.match(ident[0]):
        return None
    return {m.group(1) for ln in ident if (m := TYPE_DECL.match(ln))}


def resolve_region(ours: list[str], base: list[str], theirs: list[str]) -> list[str]:
    """Return the union, or raise if this region is not a pure add/add."""
    if nonblank(base):
        raise Unresolvable(
            "merge base is not empty, so at least one side edited existing text"
        )
    if not nonblank(ours) or not nonblank(theirs):
        # One side added and the other added nothing: git would not have
        # conflicted, so seeing this means the region is not what we expect.
        raise Unresolvable("one side of the conflict is empty")
    if ours == theirs:
        # Both sides added byte-identical text; one copy is the resolution.
        return list(ours)
    ours_arms, theirs_arms = case_arms(ours), case_arms(theirs)
    if ours_arms and theirs_arms and ours_arms.isdisjoint(theirs_arms):
        # Both sides added case arms, and not one label is on both sides. Two
        # arms of the same switch labelled differently are two constructs, so
        # any line they happen to share is body text, not a duplicate: the real
        # tools/mtmd/clip.cpp collision has a KIMIK3 arm and a DEEPSEEK4V arm
        # that both set `hparams.rope_theta = 10000.0f;`, and refusing on that
        # coincidence is what the shared-line check is for, backwards.
        #
        # The same change made twice would keep its label, so it lands in the
        # check below instead. This is the one place where a shared line is
        # allowed, and it is allowed because the labels prove the arms are
        # distinct -- a duplicated label would not even compile.
        return list(theirs) + list(ours)
    ours_types, theirs_types = type_defs(ours), type_defs(theirs)
    if ours_types and theirs_types and ours_types.isdisjoint(theirs_types):
        # Both sides define new types, and no type name is on both sides. Two
        # differently named definitions are two constructs, so a shared member
        # declaration is a coincidence of the interface they implement. The
        # same type added twice keeps its name and is refused below.
        return list(theirs) + list(ours)
    shared = identifying(ours) & identifying(theirs)
    if shared:
        # Overlapping content is the signature of one construct added twice,
        # not two independent additions. Unioning it would duplicate code.
        # Scaffolding lines are excluded above, so what is left is content both
        # sides genuinely wrote, which is the thing that makes this a duplicate.
        raise Unresolvable(
            "both sides add the same line(s), so this is one change made twice: "
            + ", ".join(sorted(shared)[:3])
        )
    if not identifying(ours) or not identifying(theirs):
        # Everything one side added is scaffolding, so there is no content to
        # tell the two additions apart and the exclusion above has nothing left
        # to work with. Refuse rather than union braces onto braces.
        raise Unresolvable(
            "one side adds only block scaffolding, so the two additions cannot "
            "be told apart"
        )
    # Upstream first, then ours: the same order a human repin produces.
    return list(theirs) + list(ours)


def decide_file(path: Path, name: str = "", recorded: dict | None = None) -> tuple[str, list[dict]]:
    """Return the resolved content and a per-hunk record, without writing."""
    return decide_text(path.read_text(encoding="utf-8", errors="surrogateescape"), name, recorded)


def merge_text(name: str, sides: list[bytes], *marker: str) -> tuple[bool, str, bool, list] | None:
    """(clean, text with diff3 markers if not, header?, the sides for carry()) of a merge without our license lines; None if no side has any."""
    head = any(license_header.has(name, t) for t in sides)
    try:
        split = [license_header.marks(name, license_header.strip(name, t)) for t in sides[1:]]
    except ValueError as e:
        raise Unresolvable(str(e)) from None
    if not head and not any(pairs for _, pairs in split):
        return None
    # A base that git made of several can have half a mark: there the lines only go out.
    sides = [license_header.unmarked(name, license_header.strip(name, sides[0])), *(t for t, _ in split)]
    if any(license_header.foreign(t) for t in sides):
        raise Unresolvable("two different license headers")
    with tempfile.TemporaryDirectory() as tmp:
        files = [Path(tmp) / n for n in ("base", "ours", "theirs")]
        for f, t in zip(files, sides):
            f.write_bytes(t)
        for how in (["--diff-algorithm=histogram"], []):      # git before 2.44 does not know the option
            r = subprocess.run(["git", "merge-file", "-p", "--diff3", *how, *marker, str(files[1]), str(files[0]), str(files[2])], capture_output=True)
            if r.returncode != 129:
                break
    if r.returncode > 127:                   # else the number of conflicts
        raise Unresolvable(f"git merge-file: {r.stderr.decode(errors='replace').strip()}")
    return r.returncode == 0, r.stdout.decode("utf-8", "surrogateescape"), head, split


def with_license(name: str, content: str, head: bool, sides: list) -> bytes:
    out, gone = license_header.carry(content.encode("utf-8", "surrogateescape"), sides)
    if gone:
        print(f"{name}: {gone} block(s) of ours are gone, their marks too", file=sys.stderr)
    return license_header.add(name, out) if head else out


def driver(base: str, ours: str, theirs: str, size: str, base_label: str, ours_label: str, theirs_label: str, name: str) -> int:
    """The git merge driver: the result goes to `ours`; 1 means conflicts, which main() then reads from the index."""
    labels = ("-L", ours_label, "-L", base_label, "-L", theirs_label)
    try:
        clean, text, head, sides = merge_text(name, [Path(p).read_bytes() for p in (base, ours, theirs)], f"--marker-size={size}", *labels)
    except Unresolvable as e:
        print(f"{name}: {e}", file=sys.stderr)
        subprocess.run(["git", "merge-file", "--diff3", f"--marker-size={size}", *labels, ours, base, theirs])
        return 1
    Path(ours).write_bytes(with_license(name, text, head, sides) if clean else text.encode("utf-8", "surrogateescape"))
    return 0 if clean else 1


def without_license(repo: Path, name: str) -> tuple[bool, str, bool, list] | None:
    """merge_text() of a conflicted file of the index."""
    sides = []
    for stage in (1, 2, 3):
        r = subprocess.run(["git", "show", f":{stage}:{name}"], cwd=repo, capture_output=True)
        if r.returncode and stage != 1:      # deleted or renamed on one side
            return None
        sides.append(r.stdout if r.returncode == 0 else b"")
    return merge_text(name, sides)


def decide(repo: Path, name: str, recorded: dict | None = None) -> tuple[str, list[dict]]:
    """decide_file(), and for a file with license lines of ours the same on its text without them."""
    merged = without_license(repo, name)
    if merged is None:
        return decide_file(repo / name, name, recorded)
    clean, text, head, sides = merged
    content, hunks = (text, []) if clean else decide_text(text, name, recorded)
    return with_license(name, content, head, sides).decode("utf-8", "surrogateescape"), hunks


def decide_text(text: str, name: str = "", recorded: dict | None = None) -> tuple[str, list[dict]]:
    lines = text.splitlines(keepends=True)
    regions = parse_conflicts(lines)
    if not regions:
        raise Unresolvable("no conflict markers found")

    out: list[str] = []
    prev = 0
    hunks = []
    for start, end, ours, base, theirs in regions:
        known = (recorded or {}).get((name, *("".join(side).rstrip("\n") for side in (ours, theirs))))
        if known and len(known) > 2 and known[2] is not None and known[2] != "".join(base).rstrip("\n"):
            known = None
        resolution = resolve_region(ours, base, theirs) if known is None else [f"{ln}\n" for ln in known[1]]
        out.extend(lines[prev:start])
        out.extend(resolution)
        prev = end
        hunks.append(
            {
                "recorded": known and known[0],
                "ours": "".join(ours),
                "theirs": "".join(theirs),
                "resolution": "".join(resolution),
            }
        )
    out.extend(lines[prev:])
    return "".join(out), hunks


def conflicted_files(repo: Path) -> list[str]:
    r = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=U"],
        cwd=repo, capture_output=True, text=True, check=True,
    )
    return [f for f in r.stdout.splitlines() if f]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=".", help="conflicted work tree")
    ap.add_argument("--report", help="write a JSON report here")
    ap.add_argument("--dry-run", action="store_true", help="decide, but do not write")
    ap.add_argument("--stale", metavar="LOG", help="only warn about recorded answers that the merges in LOG did not use")
    ap.add_argument("--driver", nargs=8, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.driver:
        return driver(*args.driver)
    if args.stale:
        load_recorded()
        for line in stale(Path(args.stale).read_text(encoding="utf-8")):
            print(f"::warning::{line}")
        return 0

    repo = Path(args.repo).resolve()
    files = conflicted_files(repo)
    report: dict = {"resolved": [], "refused": [], "ok": False}

    if not files:
        report["refused"].append({"file": "-", "reason": "no conflicted files"})

    # Decide every file before writing any of them. A refusal on the second
    # file must not leave the first one already rewritten on disk: the caller
    # would then be looking at a tree that is neither the conflict nor the
    # resolution.
    pending: list[tuple[Path, str]] = []
    recorded = load_recorded()
    for f in files:
        try:
            content, hunks = decide(repo, f, recorded)
            pending.append((repo / f, content))
            report["resolved"].append({"file": f, "hunks": hunks})
        except Unresolvable as e:
            report["refused"].append({"file": f, "reason": str(e)})
        except OSError as e:
            report["refused"].append({"file": f, "reason": f"cannot read: {e}"})

    report["ok"] = bool(files) and not report["refused"]

    if report["ok"] and not args.dry_run:
        for p, content in pending:
            p.write_text(content, encoding="utf-8", errors="surrogateescape")
        subprocess.run(["git", "add", "--"] + files, cwd=repo, check=True)

    for r in report["resolved"] if report["ok"] else []:
        print(f"resolved {r['file']}")
        if any(not h["recorded"] for h in r["hunks"]):
            print(f"both sides kept in {r['file']}")
        for n in sorted({h["recorded"] for h in r["hunks"] if h["recorded"]}):
            print(f"recorded answer {n} used for {r['file']}")
    for r in report["refused"]:
        print(f"refused  {r['file']}: {r['reason']}", file=sys.stderr)

    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
