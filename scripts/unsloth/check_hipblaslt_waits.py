#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Check that the hipBLASLt kernels of a gfx12 ROCm bundle carry AMD's register waits.

On gfx1200 / gfx1201 a register that a vector instruction has read must be waited for before it is
written and read again. hipBLASLt emits these waits (`s_wait_alu`) since ROCm/rocm-libraries#16097
(2026-11-24). `extop_<gfx>.co` is a small uncompressed code object from the same generator: it has the
waits in a build with that change and none before it, so it shows which kind of build was bundled.

ROCm 7.13 gives rare wrong 16-bit matrix products on an R9700 (ROCm/rocm-libraries#17314). The waits are
AMD's repair of a hazard, not a proven cure of those products: nightlies from 20261107 and 20261125 have
none and gave no wrong product in our test either.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ARCHS = ("gfx1200", "gfx1201")
S_WAIT_ALU = b"\x88\xbf"  # upper half of the little-endian SOPP word


def count_waits(code: bytes) -> int:
    return sum(code[i + 2:i + 4] == S_WAIT_ALU for i in range(0, len(code) - 3, 4))


def problems(bundle: Path) -> list[str]:
    library = bundle / "hipblaslt" / "library"
    found = []
    for arch in ARCHS:
        # Older dists keep the file in library/, newer ones in library/<arch>/.
        files = [f for f in (library / f"extop_{arch}.co", library / arch / f"extop_{arch}.co") if f.is_file()]
        if not files:
            found.append(f"no extop_{arch}.co under {library}")
        for f in files:
            waits = count_waits(f.read_bytes())
            print(f"hipBLASLt {f.relative_to(bundle)}: {waits} register waits")
            if not waits:
                found.append(f"{f.relative_to(bundle)} has no register waits (needs a ROCm nightly from 20261126 on)")
    return found


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bundle", required=True, type=Path, help="flat bundle dir holding hipblaslt/library")
    p.add_argument("--warn", action="store_true", help="report, but do not fail the build")
    a = p.parse_args()
    found = problems(a.bundle)
    for line in found:
        print(f"::{'warning' if a.warn else 'error'}::{line}")
    return 1 if found and not a.warn else 0


if __name__ == "__main__":
    sys.exit(main())
