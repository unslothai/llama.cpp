#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Keep a Linux CPU, Vulkan or CUDA bundle independent of what the build machine has installed.

  linux_host_libs.py add DIR             copy libgomp.so.1 into DIR if a file there needs it, and append its
                                         license and source to DIR/THIRD_PARTY_LICENSES.txt
  linux_host_libs.py check DIR|ARCHIVE   fail if a file needs a library that is neither in the bundle
                                         nor on a plain Ubuntu (HOST_LIBS)

libgomp (GCC's OpenMP runtime) only comes with a compiler, so on a plain Ubuntu (a fresh WSL, for example)
llama-server stopped with "libgomp.so.1: cannot open shared object file". Every runner has it, so ldd cannot
see the gap: `check` reads the NEEDED entries and compares names. ROCm bundles have their own check.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

LIBGOMP = "libgomp.so.1"
LICENSES = "THIRD_PARTY_LICENSES.txt"
# In the ubuntu:22.04 and ubuntu:24.04 images, or from the GPU: driver, Vulkan loader, CUDA runtime.
HOST_LIBS = re.compile(
    r"^(ld-linux[\w-]*|libc|libm|libdl|librt|libpthread|libgcc_s|libstdc\+\+|libssl|libcrypto"
    r"|libvulkan|libcuda|libcudart|libcublas|libcublasLt)\.so\.\d+$")
_C_ENV = {**os.environ, "LC_ALL": "C"}


def _run(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, env=_C_ENV)
    if r.returncode:
        sys.exit(f"ERROR: {' '.join(cmd)} failed (rc={r.returncode}): {r.stderr.strip()}")
    return r.stdout


def needed(root: Path) -> dict[str, list[str]]:
    """{library: [files that need it]} over every ELF file below root."""
    out: dict[str, list[str]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_symlink() or not p.is_file():
            continue
        with p.open("rb") as fh:
            if fh.read(4) != b"\x7fELF":
                continue
        for lib in re.findall(r"\(NEEDED\)[^\[]*\[([^\]]+)\]", _run(["readelf", "-d", str(p)])):
            out.setdefault(lib, []).append(p.name)
    return out


def host_libgomp() -> Path:
    path = Path(f"/usr/lib/{os.uname().machine}-linux-gnu/{LIBGOMP}")
    if not path.is_file():
        sys.exit(f"ERROR: the bundle needs {LIBGOMP}, and this machine has no {path}")
    return path.resolve()


def libgomp_notice() -> str:
    copyright_file = Path("/usr/share/doc/libgomp1/copyright")
    if not copyright_file.is_file():
        sys.exit(f"ERROR: {copyright_file} is missing: {LIBGOMP} cannot ship without its license")
    # One line per installed architecture, all of the same version.
    query = _run(["dpkg-query", "-W", "-f=${source:Package} ${source:Version}\n", "libgomp1"])
    source, version = query.splitlines()[0].split()
    return (f"=== {LIBGOMP} (GCC's OpenMP runtime, GPL-3.0 with the GCC Runtime Library Exception) ===\n"
            f"Unmodified file of the package libgomp1, source package {source}, version {version}.\n"
            f"Source: https://launchpad.net/ubuntu/+source/{source}/{version}\n"
            "or, for a version not listed there, the toolchain PPA of the build machine:\n"
            "https://launchpad.net/~ubuntu-toolchain-r/+archive/ubuntu/test/+packages"
            f"?field.name_filter={source}\n"
            "Upstream: https://gcc.gnu.org (directory libgomp)\n\n"
            f"{copyright_file.read_text(encoding='utf-8', errors='replace').strip()}\n")


def add(root: Path) -> int:
    if LIBGOMP not in needed(root) or (root / LIBGOMP).exists():
        print(f"{root}: nothing to add")
        return 0
    source, notice = host_libgomp(), libgomp_notice()
    shutil.copy2(source, root / LIBGOMP)
    old = (root / LICENSES).read_text(encoding="utf-8").rstrip() + "\n\n" if (root / LICENSES).is_file() else ""
    (root / LICENSES).write_text(old + notice, encoding="utf-8")
    print(f"{root}: added {LIBGOMP} from {source}")
    return 0


def check(bundle: Path) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = bundle
        if not bundle.is_dir():
            root = Path(tmp)
            with tarfile.open(bundle) as tar:
                tar.extractall(root, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        have = {p.name for p in root.rglob("*")}
        need = needed(root)
    if not need:
        print(f"::error::{bundle}: no Linux program or library in it")
        return 1
    lacking = {k: v for k, v in need.items() if k not in have and not HOST_LIBS.match(k)}
    for lib, files in sorted(lacking.items()):
        print(f"::error::{bundle}: {lib} is not in the bundle and a plain Ubuntu lacks it; "
              f"needed by {len(files)} file(s): {', '.join(files[:4])}")
    if not lacking:
        print(f"{bundle}: from the host: {', '.join(sorted(k for k in need if k not in have))}")
    return 1 if lacking else 0


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] not in ("add", "check"):
        print(__doc__)
        return 2
    return (add if sys.argv[1] == "add" else check)(Path(sys.argv[2]))


if __name__ == "__main__":
    raise SystemExit(main())
