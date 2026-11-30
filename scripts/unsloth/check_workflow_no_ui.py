#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Fail when a prebuilt leg configures llama.cpp without turning the embedded web UI off.

llama.cpp's server embeds a chat UI. Two CMake options decide it: LLAMA_USE_PREBUILT_UI (default ON) downloads
the built UI from a Hugging Face bucket at configure time, and LLAMA_BUILD_UI (default OFF) builds it with npm.
Unsloth ships llama-server as a backend for Studio, which has its own UI, so the prebuilts carry neither: the
download is a network step a release can fail on (b12372's asset was missing upstream) and the bundle gets smaller.

Every `cmake` configure of the llama.cpp tree in the prebuilt workflows and their composite actions must pass
-DLLAMA_USE_PREBUILT_UI=OFF and -DLLAMA_BUILD_UI=OFF. Not counted as such a configure:
  - a re-configure of an existing build directory whose only define is LLAMA_BUILD_EXAMPLES (the cache keeps
    the UI options from the first configure);
  - a configure with -DLLAMA_BUILD_SERVER=OFF (no server, so no UI);
  - a configure whose -S names another source tree (shaderc, ROCr).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

REQUIRED = ("-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_UI=OFF")
LLAMA_SOURCES = {".", "src", '"."', "'.'"}
_CONTINUATION = re.compile(r"[ \t]*(?:\\|`|\^)[ \t]*\n[ \t]*")
_CONFIGURE = re.compile(r"^\s*(?:if\s+!\s*)?cmake\s+(?!--build\b|--install\b|-E\b|-P\b|--version\b)(.*)$")


def run_scripts(node):
    """Every `run:` string in the document."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "run" and isinstance(v, str):
                yield v
            else:
                yield from run_scripts(v)
    elif isinstance(node, list):
        for v in node:
            yield from run_scripts(v)


def configures(script: str):
    """Each cmake configure command in a script, with its continuation lines joined."""
    for line in _CONTINUATION.sub(" ", script).split("\n"):
        m = _CONFIGURE.match(line)
        if m:
            yield m.group(1)


def needs_no_ui(args: str) -> bool:
    if "-DLLAMA_BUILD_SERVER=OFF" in args:
        return False
    src = re.search(r"(?:^|\s)-S\s+(\S+)", args)
    if src and src.group(1) not in LLAMA_SOURCES:
        return False
    defines = re.findall(r"-D\s*([A-Za-z_][A-Za-z0-9_]*)=", args)
    if defines and set(defines) <= {"LLAMA_BUILD_EXAMPLES"} and "-G" not in args.split():
        return False
    return True


def check_doc(doc) -> list[str]:
    problems = []
    for script in run_scripts(doc):
        for args in configures(script):
            if needs_no_ui(args):
                missing = [f for f in REQUIRED if f not in args]
                if missing:
                    problems.append(f"cmake {args[:120]}... is missing {' '.join(missing)}")
    return problems


def files(root: Path):
    yield from sorted((root / ".github" / "workflows").glob("unsloth-prebuilt*.yml"))
    yield from sorted((root / ".github" / "actions").glob("unsloth-*/action.yml"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    ap.add_argument("--root", default = ".", type = Path)
    args = ap.parse_args(argv)
    bad = 0
    seen = 0
    for path in files(args.root):
        doc = yaml.safe_load(path.read_text(encoding = "utf-8"))
        for problem in check_doc(doc):
            print(f"{path.relative_to(args.root)}: {problem}")
            bad += 1
        seen += sum(1 for s in run_scripts(doc) for a in configures(s) if needs_no_ui(a))
    if not seen:
        print("no llama.cpp configure found: the scan matched nothing, so it proves nothing")
        return 1
    if bad:
        print(f"{bad} configure(s) would embed the web UI; pass {' '.join(REQUIRED)}")
        return 1
    print(f"ok: {seen} llama.cpp configure(s), each with the web UI off")
    return 0


if __name__ == "__main__":
    sys.exit(main())
