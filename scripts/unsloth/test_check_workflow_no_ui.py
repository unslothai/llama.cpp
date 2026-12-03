#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Tests for check_workflow_no_ui.py, in the self-running style the sibling tests use."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FAILS: list[str] = []

sys.path.insert(0, str(HERE))
from check_workflow_no_ui import check_doc


def check(name: str, ok: bool) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        FAILS.append(name)


def job(script: str) -> dict:
    return {"jobs": {"build": {"steps": [{"run": script}]}}}


check("a bash configure without the flags fails",
      bool(check_doc(job("cmake -S . -B build -G Ninja \\\n  -DGGML_NATIVE=OFF \\\n  -DLLAMA_BUILD_SERVER=ON\n"))))
check("a PowerShell configure with the flags passes",
      not check_doc(job("cmake -S . -B build -G Ninja `\n  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF `\n  -DGGML_NATIVE=OFF\n")))
check("a cmd configure from the build dir with one flag missing fails",
      bool(check_doc(job("cmake .. -G Ninja ^\n  -DLLAMA_USE_PREBUILT_UI=OFF ^\n  -DGGML_HIP=ON\n"))))
check("the examples re-configure keeps the cached options and is not counted",
      not check_doc(job("cmake -S . -B build -DLLAMA_BUILD_EXAMPLES=ON \\\n  || { echo skip; exit 0; }\n")))
check("a configure with the server off is not counted",
      not check_doc(job("cmake -B gate -DGGML_CUDA=OFF -DLLAMA_BUILD_SERVER=OFF\n")))
check("another source tree (shaderc) is not counted",
      not check_doc(job('cmake -S "$source" -B "$source/build" -G Ninja \\\n  -DSHADERC_SKIP_TESTS=ON\n')))
check("cmake --build is not a configure",
      not check_doc(job("cmake --build build --config Release -j 4\n")))

r = subprocess.run([sys.executable, str(HERE / "check_workflow_no_ui.py"), "--root", str(REPO)],
                   capture_output = True, text = True)
check("the repository's prebuilt workflows pass", r.returncode == 0)
if r.returncode:
    print(r.stdout + r.stderr)

if FAILS:
    print(f"{len(FAILS)} failed")
    sys.exit(1)
print("all passed")
