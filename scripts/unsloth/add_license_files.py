#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Put the license files of master into a source tree made of an upstream tag and the pins, and stage them.

COPYING, NOTICE, AGENTS.md, CLAUDE.md and the files of licenses/ that belong to code of the pins (added_ok of upstream-sync.json, not master_only_ok) are copied, README.md gets
the footer. The packages take COPYING, NOTICE and licenses/ from that tree.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

SYNC = json.loads(Path(__file__).with_name("upstream-sync.json").read_text())
FILES = [*SYNC["added_ok"], *SYNC["replaced_ok"]]
FOOTER = Path(__file__).with_name("readme-footer.md")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("master", type=Path, help="the folder with the files of master")
    ap.add_argument("tree", type=Path, help="the merged source tree, a git checkout")
    a = ap.parse_args()
    (a.tree / "licenses").mkdir(exist_ok=True)
    for f in FILES:
        shutil.copyfile(a.master / f, a.tree / f)
    readme, footer = a.tree / "README.md", FOOTER.read_bytes()
    text = readme.read_bytes()
    if not text.endswith(footer):
        readme.write_bytes(text + (b"" if text.endswith(b"\n") else b"\n") + footer)
    subprocess.run(["git", "-C", str(a.tree), "add", "--", *FILES, "README.md"], check=True)
    print(f"added {', '.join(FILES)} and the footer of README.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
