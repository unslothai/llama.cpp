#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Check the license lines of the merged tree against the base tag.

New files are ours and start with `SPDX-License-Identifier: AGPL-3.0-only`, unless license-headers.json names them with a reason.
Files of upstream keep their copyright and license lines. The header of our changes there is `AGPL-3.0-only AND MIT`, never AGPL alone.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

OURS = "SPDX-License-Identifier: AGPL-3.0-only"
ALONE = re.compile(OURS.encode() + rb"(?! AND MIT\b)")
NOTICE = re.compile(rb"^[^\w\n]{0,8}(?:SPDX-|Copyright\b|\(c\) (?:19|20)\d\d|MIT licen[cs]e|Licensed under|Part of the LLVM Project"
                    rb"|Permission is hereby granted|Redistributions?\b|The above copyright|(?:THE|THIS) SOFTWARE IS ).*$", re.M | re.I)
HEAD_LINES = 3  # a script starts with #!, a shader may start with #version


def git(root: str, *args: str) -> bytes:
    return subprocess.run(["git", "-C", root, *args], check=True, stdout=subprocess.PIPE).stdout


def changed(root: str, base: str, kind: str) -> list[str]:
    out = git(root, "diff", "--no-renames", "-z", "--name-only", f"--diff-filter={kind}", base, "HEAD")
    return [f.decode() for f in out.split(b"\0") if f]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=".", help="the merged tree, committed")
    ap.add_argument("--base", required=True, help="the upstream tag the pins were merged onto")
    ap.add_argument("--allow", type=Path, default=Path(__file__).with_name("license-headers.json"))
    a = ap.parse_args()
    allow = json.loads(a.allow.read_text())["files"]
    errors = []

    new = changed(a.root, a.base, "A")
    without = [f for f in new if OURS.encode() not in b"\n".join(git(a.root, "show", f"HEAD:{f}").split(b"\n", HEAD_LINES)[:HEAD_LINES])]
    for f in without:
        if f not in allow:
            errors.append(f"{f} is new and has no `{OURS}` in its first lines; add it, or name the file in {a.allow.name} with the reason")
    for f in sorted(set(allow) - set(without)):
        print(f"::warning::{a.allow.name} names {f}, which is not in the tree without a header; delete the entry")

    for f in changed(a.root, a.base, "M"):
        before, after = (NOTICE.findall(git(a.root, "show", f"{r}:{f}")) for r in (a.base, "HEAD"))
        if lost := [x for x in before if x not in after]:
            errors.append(f"{f} is a file of upstream and lost the line: {lost[0].decode(errors='replace').strip()}")
        if any(ALONE.search(x) for x in after) and not any(ALONE.search(x) for x in before):
            errors.append(f"{f} is a file of upstream and keeps its MIT license; the header there is `{OURS} AND MIT`")

    for e in errors:
        print(f"::error::{e}")
    print(f"{len(new)} new files, {len(new) - len(without)} with the header, {len(without)} without, {len(errors)} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
