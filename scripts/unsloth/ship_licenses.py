#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Put the licenses of a bundle next to its binaries: LICENSE (llama.cpp), COPYING and NOTICE (this fork), THIRD_PARTY_LICENSES.txt (all).

AMD's archive has no license text for the libraries it builds itself (librocm_sysdeps_*): --debian takes them from the Ubuntu
packages of the same projects. The CUDA bundles write the same file in package_bundle.py.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

OUT = "THIRD_PARTY_LICENSES.txt"
SHARE = Path("/usr/share")
ROCM_NOTE = """=== libraries of the ROCm bundle ===
Built by AMD: https://github.com/ROCm/TheRock (librocm_sysdeps_*: folder third-party/sysdeps).
libomp and amd_comgr are parts of LLVM: Apache-2.0 WITH LLVM-exception, text below under amd_comgr.
"""


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").strip()


def rocm(root: Path) -> list[str]:
    """One section per different text: most ROCm projects have the same MIT license."""
    owners: dict[str, list[str]] = {}
    for f in sorted((root / "share" / "doc").glob("*/*")):
        if f.is_file() and re.match(r"(licen[cs]e|copying)", f.name, re.I):
            owners.setdefault(text(f), []).append(f.parent.name)
    if not any("rocblas" in names for names in owners.values()):
        sys.exit(f"ERROR: no license of rocBLAS below {root}/share/doc")
    return [ROCM_NOTE] + [f"=== ROCm: {', '.join(names)} ===\n{t}\n" for t, names in owners.items()]


def debian(packages: list[str], share: Path = SHARE) -> list[str]:
    out, named = [], set()
    for p in packages:
        f = share / "doc" / p / "copyright"
        if not f.is_file():
            sys.exit(f"ERROR: {f} is missing")
        t = text(f)
        out.append(f"=== {p} (copyright file of the Ubuntu package) ===\n{t}\n")
        links = re.findall(r"/usr/share/common-licenses/((?:L?GPL|Apache)(?:-[\d.]*\d)?)", t)
        named |= {(share / "common-licenses" / n).resolve().name for n in links}  # GPL -> GPL-3
    return out + [f"=== {n} ===\n{text(share / 'common-licenses' / n)}\n" for n in sorted(named)]


def own_files(src: Path, bundle: Path) -> None:
    """A tree without code of this fork (no pins) has only LICENSE."""
    fork = any((src / f).exists() for f in ("COPYING", "NOTICE", "licenses/LICENSE-Unsloth-AGPL-3.0"))
    for f in ("LICENSE", "COPYING", "NOTICE") if fork else ("LICENSE",):
        if not (src / f).is_file():
            sys.exit(f"ERROR: {src / f} is missing")
        shutil.copyfile(src / f, bundle / f)


def ship(src: Path, bundle: Path, more: list[str]) -> None:
    own_files(src, bundle)
    files = sorted(f for f in (src / "licenses").glob("*") if f.is_file())
    out = bundle / OUT
    old = out.read_text(encoding="utf-8") if out.is_file() else ""   # linux_host_libs.py writes there too
    new = [s for s in [f"=== {f.name} ===\n{text(f)}\n" for f in files] + more if s not in old]
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join([*([old] if old else []), *new]))
    print(f"{out}: {len(new)} sections added, {out.stat().st_size} bytes")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", type=Path, help="the llama.cpp source tree; every file of its licenses/ is added")
    ap.add_argument("bundle", type=Path, help="the folder that is packed")
    ap.add_argument("--rocm", type=Path, help="the unpacked ROCm archive; adds the licenses below share/doc")
    ap.add_argument("--debian", nargs="*", default=[], metavar="PACKAGE",
                    help="adds the copyright files of these packages, with the GPL / LGPL / Apache texts they name")
    a = ap.parse_args()
    ship(a.src, a.bundle, (rocm(a.rocm) if a.rocm else []) + debian(a.debian))
    return 0


if __name__ == "__main__":
    sys.exit(main())
