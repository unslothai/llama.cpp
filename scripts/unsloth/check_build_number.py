#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Every bundle must report the build number and the commit of the release.

llama-server --version prints the number that cmake compiled into build-info.cpp, and
Studio plans memory by it: a bundle with "build 0" or "build 1" is treated as an old
build. Windows, ROCm and arm64 programs cannot run on the publishing runner, so read the
bytes: each program or library that carries the Unsloth fingerprint must also hold the
short commit as a string and the build number: the value of the LLAMA_BUILD_NUMBER symbol
on Linux, elsewhere any aligned 32-bit integer with that value. By chance that integer can
also be in a file with another number; then the commit still has to match.

--programs also names what every bundle must contain. Some programs, for example the
DiffusionGemma server, are built as "best effort", so a build error only leaves them out.

--text (may be repeated) is a text that Studio searches for to see whether a build has a fix or a
feature. If it is lost, Studio silently leaves the feature out.

check_build_number.py --number 13559 --commit SHORT [--programs "A B"] [--text T]... ARCHIVE...
"""
import argparse
import re
import struct
import sys
import tarfile
import zipfile

MARK = b"Compiled by the Unsloth team"
MAGIC = (b"\x7fELF", b"MZ", b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe")


def binaries(path):
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if not n.endswith("/"):
                    yield n, z.read(n)
    else:
        with tarfile.open(path) as t:
            for m in t:
                if m.isfile():
                    yield m.name, t.extractfile(m).read()


def elf_number(data):
    """Value of the exported int LLAMA_BUILD_NUMBER in a 64-bit little-endian ELF file, else None."""
    if data[:6] != b"\x7fELF\x02\x01":
        return None
    offset, = struct.unpack_from("<Q", data, 40)
    size, count = struct.unpack_from("<HH", data, 58)
    # name, type, flags, address, offset, size, link
    sections = [struct.unpack_from("<IIQQQQI", data, offset + size * i) for i in range(count)]
    for _, kind, _, _, start, length, link in sections:
        if kind != 11:  # SHT_DYNSYM
            continue
        for at in range(start, start + length, 24):
            name, _, _, _, address, _ = struct.unpack_from("<IBBHQQ", data, at)
            name += sections[link][4]
            if address and data[name:name + 19] == b"LLAMA_BUILD_NUMBER\0":
                for _, k, _, base, off, n, _ in sections:
                    if k == 1 and base <= address < base + n:  # SHT_PROGBITS
                        return struct.unpack_from("<i", data, off + address - base)[0]
    return None


def has_number(data, number):
    if (value := elf_number(data)) is not None:
        return value == number
    word, at = struct.pack("<i", number), -1
    while (at := data.find(word, at + 1)) >= 0:
        if at % 4 == 0:
            return True
    return False


def check(path, number, commit, programs=(), texts=()):
    """Return (files with build info, errors)."""
    seen, errors, missing, lost = [], [], set(programs), set(texts)
    # git may print more digits than the release job did, so accept a longer hash; MSVC may put
    # the string right behind another one, so only its end is checked
    whole = re.compile(commit.encode() + rb"[0-9a-f]*\x00")
    for name, data in binaries(path):
        if data.startswith(MAGIC):
            missing.discard(name.rsplit("/", 1)[-1].removesuffix(".exe"))
            lost -= {t for t in lost if t.encode() in data}
        if not data.startswith(MAGIC) or MARK not in data:
            continue
        seen.append(name)
        if not whole.search(data):
            errors.append(f"{name}: commit {commit} is missing")
        if not has_number(data, number):
            errors.append(f"{name}: build number {number} is missing")
    if missing:
        errors.append("programs missing: " + ", ".join(sorted(missing)))
    for t in sorted(lost):
        errors.append(f"no program or library contains the text {t!r}")
    if not seen:
        errors.append("no program carries the build information")
    return seen, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--number", type=int, required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--programs", default="")
    ap.add_argument("--text", action="append", default=[])
    ap.add_argument("archives", nargs="+")
    a = ap.parse_args()
    if a.number <= 1 or not re.fullmatch(r"[0-9a-f]{7,40}", a.commit):
        sys.exit(f"ERROR: not a release build: number {a.number}, commit {a.commit!r}")
    bad = 0
    for path in a.archives:
        seen, errors = check(path, a.number, a.commit, a.programs.split(), a.text)
        for e in errors:
            print(f"ERROR: {path}: {e}", file=sys.stderr)
        bad += bool(errors)
        if not errors:
            print(f"{path}: build {a.number}, commit {a.commit} in {len(seen)} files")
    if bad:
        sys.exit(f"ERROR: {bad} bundles are not complete or do not report build {a.number}")
    print(f"build number verified in {len(a.archives)} bundles")


if __name__ == "__main__":
    main()
