#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Tests for check_hipblaslt_waits.py. Run: python3 scripts/unsloth/test_check_hipblaslt_waits.py"""
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "check_hipblaslt_waits.py"
WAIT = b"\x9e\xff\x88\xbf"
NOP = b"\x00\x00\x80\xbf"
FAILS = []


def run(files, *args):
    with tempfile.TemporaryDirectory() as d:
        for name, body in files.items():
            f = Path(d) / "hipblaslt" / "library" / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(body)
        return subprocess.run([sys.executable, str(SCRIPT), "--bundle", d, *args], capture_output=True, text=True)


def check(name, r, code, text):
    ok = r.returncode == code and text in r.stdout
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"  :: rc={r.returncode} {r.stdout}{r.stderr}"))
    if not ok:
        FAILS.append(name)


def both(a, b, per_arch=True):
    return {f"{g + '/' if per_arch else ''}extop_{g}.co": c for g, c in (("gfx1200", a), ("gfx1201", b))}


check("fixed build", run(both(NOP + WAIT, WAIT)), 0, "1 register waits")
check("fixed build, files side by side", run(both(WAIT, WAIT, per_arch=False)), 0, "1 register waits")
check("older build", run(both(NOP, NOP)), 1, "::error::")
check("one card without waits", run(both(WAIT, NOP)), 1, "extop_gfx1201.co has no register waits")
check("wait bytes that are not on an instruction", run(both(WAIT, b"\0\0\0\x88\xbf\0\0\0\x88\xbf\0\0")), 1, "::error::")
check("missing file fails instead of passing", run({"other.co": WAIT}), 1, "no extop_gfx1200.co")
check("--warn reports and passes", run(both(NOP, NOP), "--warn"), 0, "::warning::")
sys.exit(1 if FAILS else 0)
