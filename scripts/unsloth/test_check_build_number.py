#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Tests for check_build_number.py on small made-up bundles, and on real shared libraries made with gcc.

Run: python3 scripts/unsloth/test_check_build_number.py
"""
import io
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

CHECK = Path(__file__).resolve().parent / "check_build_number.py"
MARK = b"Compiled by the Unsloth team"
FAILS = []


def program(number, commit, magic=b"\x7fELF"):
    data = magic.ljust(16, b"\0") + struct.pack("<i", number)
    return data + b"text" + commit.encode() + b"\0Linux x86_64 (" + MARK + b")\0"


def library(d, number):
    """A real library whose symbol holds `number`, with 13559 elsewhere in the file."""
    src, out = d / f"lib{number}.c", d / f"lib{number}.so"
    src.write_text(f'int LLAMA_BUILD_NUMBER = {number}; int other[] = {{13559, 1}};\n'
                   f'const char * commit = "abc1234"; const char * target = "{MARK.decode()}";\n')
    subprocess.run(["gcc", "-shared", "-fPIC", "-o", out, src], check=True)
    return out.read_bytes()


def bundle(path, files):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path, "w") as z:
            for name, data in files.items():
                z.writestr(name, data)
    else:
        with tarfile.open(path, "w:gz") as t:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
    return path


def run(name, expect_ok, *archives, number="13559", commit="abc1234", programs="", texts=()):
    p = subprocess.run([sys.executable, str(CHECK), "--number", number, "--commit", commit, "--programs", programs,
                        *(x for t in texts for x in ("--text", t)), *map(str, archives)],
                       capture_output=True, text=True)
    ok = (p.returncode == 0) == expect_ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"  :: {p.stdout}{p.stderr}"))
    if not ok:
        FAILS.append(name)


with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    good = bundle(d / "good.tar.gz", {"llama-server": program(13559, "abc1234"), "README": b"text"})
    win = bundle(d / "good.zip", {"llama-server.exe": program(13559, "abc1234", b"MZ")})
    longer = bundle(d / "longer.tar.gz", {"llama-server": program(13559, "abc12345f")})
    one = bundle(d / "one.tar.gz", {"llama-server": program(1, "abc1234")})
    other = bundle(d / "other.zip", {"llama-server.exe": program(13559, "fff0000", b"MZ")})
    mixed = bundle(d / "mixed.tar.gz", {"llama-server": program(13559, "abc1234"), "libllama-common.so": program(0, "unknown")})
    empty = bundle(d / "empty.tar.gz", {"README": MARK})
    lib = bundle(d / "lib.tar.gz", {"libllama-common.so": library(d, 13559)})
    stale = bundle(d / "stale.tar.gz", {"libllama-common.so": library(d, 13171)})
    run("right number and commit", True, good, win)
    run("a real library with the right symbol", True, lib)
    run("another number in the symbol is refused although 13559 is in the file", False, stale)
    run("a longer commit hash is fine", True, longer)
    run("build 1 is refused", False, one)
    run("another commit is refused", False, other)
    run("one stale library is refused", False, mixed)
    run("a bundle without a program is refused", False, empty)
    run("one bad bundle among good ones is refused", False, good, one, win)
    text = bundle(d / "text.tar.gz", {"b/llama-server": program(13559, "abc1234"), "b/llama-cli": b"not a program"})
    run("all named programs are there, with and without .exe", True, good, win, programs="llama-server")
    run("a missing program is refused", False, good, programs="llama-server llama-cli")
    run("a text that Studio needs is found", True, good, win, texts=["Compiled by the Unsloth team"])
    run("a lost text is refused", False, good, texts=["Compiled by the Unsloth team", "keeps its cache"])
    run("a text file is not a program", False, text, programs="llama-server llama-cli")
    run("number 0 is refused", False, good, number="0")
    run("an empty commit is refused", False, good, commit="")

if FAILS:
    sys.exit(f"{len(FAILS)} failed")
print("all passed")
