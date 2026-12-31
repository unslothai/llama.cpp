#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Check that master differs from its upstream sync point only in .github/, scripts/unsloth/ and the paths upstream-sync.json names.

Reads the answer of GitHub's compare API (sync point...master) on stdin, run in a checkout of master.
upstream-sync.json: removed_ok = may be deleted, added_ok and master_only_ok = may be new, replaced_ok = the text is ours, footer_ok = upstream's file with
the named text appended at its end and no other change.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

CONFIG = "scripts/unsloth/upstream-sync.json"


def allowed(f: dict, cfg: dict, root: Path) -> bool:
    name, status = f["filename"], f["status"]
    if re.match(r"\.github/|scripts/unsloth/", name):
        return True
    if footer := cfg.get("footer_ok", {}).get(name):
        text = (root / footer).read_bytes()
        return status == "modified" and f["deletions"] == 0 and f["additions"] == text.count(b"\n") and (root / name).read_bytes().endswith(text)
    return (status == "removed" and name in cfg.get("removed_ok", [])
            or status == "added" and name in [*cfg.get("added_ok", []), *cfg.get("master_only_ok", [])]
            or status in ("added", "modified") and name in cfg.get("replaced_ok", []))


def main() -> int:
    root = Path(".")
    cfg, files = json.loads((root / CONFIG).read_text()), json.load(sys.stdin)["files"]
    if len(files) >= 300:  # the API cuts the list there
        print(f"::error file={CONFIG}::compare returned {len(files)} files, at or over the API cap, so this check cannot be trusted")
        return 1
    stray = [f["filename"] for f in files if not allowed(f, cfg, root)]
    if stray:
        print(f"::error file={CONFIG}::the fork now diverges from upstream outside .github/ and scripts/unsloth/: {', '.join(stray)}")
        print("::error::Syncs are provably additive only while this fork owns no llama.cpp source. Land source changes upstream, or pin them "
              "through scripts/unsloth/pr-set.json, rather than carrying them on master.")
        return 1
    print(f"fork delta is {len(files)} path(s), all in .github/, scripts/unsloth/ or named in {CONFIG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
