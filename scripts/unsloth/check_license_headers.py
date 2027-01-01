#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Check the license lines of the merged tree against the base tag.

New files are ours and start with `SPDX-License-Identifier: AGPL-3.0-only`, unless license-headers.json names them with a reason.
A copyright line of ours in them says 2026-present.
Files of upstream that a pin changes have the two lines of license_header.py ("AGPL-3.0-only AND MIT") once, unless license-headers.json
names them; no pin removes a copyright or license line there. The marks of license_header.py around our blocks there come in pairs, never
one inside another. Large new blocks without marks are counted in a warning.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import license_header  # noqa: E402

OURS = "SPDX-License-Identifier: AGPL-3.0-only"
NOTICE = re.compile(rb"^[^\w\n]{0,8}(?:SPDX-|Copyright\b|\(c\) (?:19|20)\d\d|MIT licen[cs]e|Licensed under|Part of the LLVM Project"
                    rb"|Permission is hereby granted|Redistributions?\b|The above copyright|(?:THE|THIS) SOFTWARE IS ).*$", re.M | re.I)
BLOCK = 30      # from this many lines a block of ours gets marks (50 inside a function of upstream)
YEAR = re.compile(rb"Copyright (?!2026-present )[^\n]{0,40}the Unsloth AI Inc\. team[^\n]*")
HEAD_LINES = 3  # a script starts with #!, a shader may start with #version


def git(root: str, *args: str) -> bytes:
    return subprocess.run(["git", "-C", root, *args], check=True, stdout=subprocess.PIPE).stdout


def changed(root: str, base: str, kind: str) -> list[str]:
    out = git(root, "diff", "--no-renames", "-z", "--name-only", f"--diff-filter={kind}", base, "HEAD")
    return [f.decode() for f in out.split(b"\0") if f]


def unmarked(root: str, base: str, path: str) -> list[tuple[int, int]]:
    """[(lines, first line)] of the runs of at least BLOCK new lines that no mark covers."""
    text = git(root, "show", f"HEAD:{path}").split(b"\n")
    new, on, run, out = set(), False, [], []
    for m in re.finditer(rb"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", git(root, "diff", "-U0", "--no-renames", base, "HEAD", "--", path), re.M):
        new.update(range(int(m[1]), int(m[1]) + int(m[2] or 1)))
    for n, ln in enumerate([*text, b""], 1):
        on = on or b"SPDX-SnippetBegin" in ln
        if n in new and not on and ln.strip():
            run.append(n)
        elif on or n not in new:
            out += [(len(run), run[0])] if len(run) >= BLOCK else []
            run = []
        on = on and b"SPDX-SnippetEnd" not in ln
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=".", help="the merged tree, committed")
    ap.add_argument("--base", required=True, help="the upstream tag the pins were merged onto")
    ap.add_argument("--allow", type=Path, default=Path(__file__).with_name("license-headers.json"))
    a = ap.parse_args()
    lists = json.loads(a.allow.read_text())
    allow, mit = lists["files"], lists.get("upstream_files", {})
    errors = []

    new = changed(a.root, a.base, "A")
    text = {f: git(a.root, "show", f"HEAD:{f}") for f in new}
    without = [f for f, t in text.items() if OURS.encode() not in b"\n".join(t.split(b"\n", HEAD_LINES)[:HEAD_LINES])]
    errors += [f"{f} has another year than 2026-present in our copyright line: {m[0].decode(errors='replace')}"
               for f, t in text.items() if (m := YEAR.search(t))]
    for f in without:
        if f not in allow:
            errors.append(f"{f} is new and has no `{OURS}` in its first lines; add it, or name the file in {a.allow.name} with the reason")
    for f in sorted(set(allow) - set(without)):
        print(f"::warning::{a.allow.name} names {f}, which is not in the tree without a header; delete the entry")

    edited = changed(a.root, a.base, "M")
    for f in sorted(set(mit) - set(edited)):
        print(f"::warning::{a.allow.name} names {f}, which no pin changes; delete the entry")
    count = blocks = 0
    bare = []
    for f in edited:
        old, text = (git(a.root, "show", f"{r}:{f}") for r in (a.base, "HEAD"))
        try:
            text, pairs = license_header.marks(f, text)
            blocks += len(pairs)
        except ValueError as e:
            errors.append(str(e))
        if (n := text.count(b"SPDX-Snippet") - old.count(b"SPDX-Snippet")) > 0:
            errors.append(f"{f} has {n} SPDX-Snippet line(s) that are no mark of license_header.py")
        if f not in mit and license_header.comment(f):
            bare += [(n, f, at) for n, at in unmarked(a.root, a.base, f)]
        before, after = (NOTICE.findall(t) for t in (old, text))
        if lost := [x for x in before if x not in after]:
            errors.append(f"{f} is a file of upstream and lost the line: {lost[0].decode(errors='replace').strip()}")
        lines = sum(OURS.encode() in x for x in after)
        count += license_header.has(f, text)
        if f in mit or not license_header.header(f):
            if lines:
                errors.append(f"{f} is a file of upstream that has no header of ours: {mit.get(f, 'no such header in this kind of file')}")
        elif not license_header.has(f, text) or lines != 1:
            errors.append(f"{f} is a file of upstream that a pin changes; its first lines must be the header of license_header.py, once "
                          f"(python3 scripts/unsloth/license_header.py --root TREE --base {a.base})")

    if bare:
        print(f"::warning::{len(bare)} blocks of {BLOCK} or more new lines have no marks ({sum(n for n, *_ in bare)} lines), the largest: "
              + ", ".join(f"{f}:{at} ({n})" for n, f, at in sorted(bare, reverse=True)[:5]))
    for e in errors:
        print(f"::error::{e}")
    print(f"{len(new)} new files, {len(new) - len(without)} with the header, {len(without)} without; "
          f"{len(edited)} changed files of upstream, {count} with the header, {blocks} marked blocks; {len(errors)} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
