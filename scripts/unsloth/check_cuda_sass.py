#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Fail a CUDA build whose guarded kernels contain P2R.B1/B2/B3 in their SASS.

ptxas from CUDA 12.8 miscompiles flash_attn_mask_{count,compact}_chunks<8,...,true> for sm_75..sm_90,
packing predicates into byte 1 with P2R.B1; CUDA 13 and the fixed source emit no P2R.Bn there.

Usage: check_cuda_sass.py [--cuobjdump PATH] [--allow-no-match] LIB [LIB ...]
Exit 0 clean, 1 P2R.Bn found, 2 no guarded kernel found or cuobjdump failed.
Use the cuobjdump of the toolkit that built LIB (13.x cannot disassemble sm_70).
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

# Kernels to check, as regexes searched in the mangled name. Extend here.
GUARDED_KERNELS = [
    r"flash_attn_mask_",
]
BAD_INSN = re.compile(r"\bP2R\.B[1-3]\b")
ARCH = re.compile(r"(?:arch = |code for )(sm_\d+a?)")
FUNC = re.compile(r"^\s*Function : (\S+)")


def disasm(cuobjdump, path):
    r = subprocess.run([cuobjdump, "-sass", path], capture_output=True, text=True)
    if r.returncode:
        # e.g. cuobjdump 13.x cannot disassemble sm_70 cubins: use the toolkit that built the lib.
        raise RuntimeError(f"{cuobjdump} -sass {os.path.basename(path)} failed: {r.stderr.strip()}")
    return r.stdout


def check(lib, cuobjdump, guarded):
    """Return {(arch, function): bad_count} for guarded functions in lib."""
    found = {}
    with tempfile.TemporaryDirectory() as tmp:
        # Extracting the cubins is instant; disassembling the whole library takes minutes,
        # so only cubins whose string table names a guarded kernel are disassembled.
        subprocess.run([cuobjdump, "-xelf", "all", os.path.abspath(lib)], cwd=tmp, check=True,
                       stdout=subprocess.DEVNULL)
        name_bytes = re.compile("|".join(guarded).encode())
        cubins = []
        for cubin in sorted(os.listdir(tmp)):
            with open(os.path.join(tmp, cubin), "rb") as f:
                if name_bytes.search(f.read()):
                    cubins.append(os.path.join(tmp, cubin))
        with ThreadPoolExecutor(os.cpu_count() or 2) as pool:
            outs = list(pool.map(lambda c: disasm(cuobjdump, c), cubins))
        for out in outs:
            arch, func = "sm_?", None
            for line in out.splitlines():
                if m := ARCH.search(line):
                    arch = m.group(1)
                elif m := FUNC.match(line):
                    name = m.group(1)
                    func = name if any(re.search(p, name) for p in guarded) else None
                    if func:
                        found.setdefault((arch, func), 0)
                elif func and BAD_INSN.search(line):
                    found[(arch, func)] += 1
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("libs", nargs="+", help="libggml-cuda.so / ggml-cuda.dll")
    ap.add_argument("--cuobjdump", default=shutil.which("cuobjdump") or "cuobjdump")
    ap.add_argument("--allow-no-match", action="store_true",
                    help="pass when no guarded kernel exists (builds without CUDA flash attention)")
    args = ap.parse_args()

    rc = 0
    for lib in args.libs:
        try:
            found = check(lib, args.cuobjdump, GUARDED_KERNELS)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as e:
            print(f"ERROR: {lib}: {e}", file=sys.stderr)
            rc = rc or 2
            continue
        per_arch = defaultdict(int)
        for (arch, func), n in sorted(found.items()):
            per_arch[arch] += n
            if n:
                print(f"{lib}: {arch} {func}: {n} x P2R.B[1-3]")
        bad = sum(per_arch.values())
        archs = ", ".join(f"{a}={n}" for a, n in sorted(per_arch.items())) or "none"
        print(f"{lib}: {len(found)} guarded kernel(s) checked, P2R.B[1-3] per arch: {archs}")
        if bad:
            print(f"ERROR: {lib}: {bad} P2R.B[1-3] in guarded kernels (ptxas 12.8 miscompile)",
                  file=sys.stderr)
            rc = 1
        elif not found and not args.allow_no_match:
            print(f"ERROR: {lib}: no kernel matches {GUARDED_KERNELS}; renamed kernel or no "
                  "SASS? Pass --allow-no-match for builds without CUDA flash attention.",
                  file=sys.stderr)
            rc = rc or 2
    return rc


if __name__ == "__main__":
    sys.exit(main())
