#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Tests for check_license_headers.py. Run: python3 scripts/unsloth/test_check_license_headers.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "check_license_headers.py"
OURS = "SPDX-License-Identifier: AGPL-3.0-only"
MIT = "// Copyright (c) 2025 Somebody\n// SPDX-License-Identifier: MIT\nint a;\n"
FAILS = []


def check(name, cond, extra=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  :: {extra}" if not cond else ""))
    if not cond:
        FAILS.append(name)


def run(files, allow=None, base={}):
    """The check on `base` with mit.c and plain.c, and a commit on it that writes `files`."""
    with tempfile.TemporaryDirectory(prefix="lic_") as tmp:
        d = Path(tmp) / "r"
        d.mkdir()
        git = ["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        def commit(what):
            for f, text in what.items():
                (d / f).parent.mkdir(parents=True, exist_ok=True)
                (d / f).write_bytes(text if isinstance(text, bytes) else text.encode())
            subprocess.run([*git, "add", "-A"], check=True)
            subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "x"], check=True)
        subprocess.run([*git, "init", "-q"], check=True)
        commit({"mit.c": MIT, "plain.c": "int b;\n", **base})
        subprocess.run([*git, "tag", "b1"], check=True)
        commit(files)
        (Path(tmp) / "allow.json").write_text(json.dumps({"files": allow or {}}))
        r = subprocess.run([sys.executable, str(SCRIPT), "--root", str(d), "--base", "b1", "--allow", str(Path(tmp) / "allow.json")],
                           capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr


rc, out = run({"new.cpp": f"// {OURS}\nint c;\n", "new.py": f"#!/usr/bin/env python3\n# {OURS}\n", "new.comp": f"#version 450\n// {OURS}\n"})
check("new files with the header pass", rc == 0 and "3 new files, 3 with the header" in out, out)

rc, out = run({"ok.cpp": f"// {OURS}\n", "sub/bad name.cu": "int c;\n"})
check("a new file without the header fails", rc == 1 and "sub/bad name.cu is new" in out and "ok.cpp" not in out, out)

rc, out = run({"late.cpp": "int c;\n" * 9 + f"// {OURS}\n"})
check("a header far down does not count", rc == 1 and "late.cpp is new" in out, out)

rc, out = run({"mit2.cpp": "// SPDX-License-Identifier: MIT\n"})
check("another license needs an entry", rc == 1 and "mit2.cpp is new" in out, out)

rc, out = run({"t.npy": b"\x93NUMPY\x00\xff"}, {"t.npy": "binary"})
check("a named file passes", rc == 0 and "0 errors" in out and "warning" not in out, out)

rc, out = run({"t.cpp": f"// {OURS}\n"}, {"t.cpp": "model template", "gone.npy": "binary"})
check("an entry without a use is a warning only", rc == 0 and out.count("::warning::") == 2, out)

rc, out = run({"mit.c": MIT.replace("int a", "int d"), "plain.c": "int e;\n"})
check("a changed upstream file passes", rc == 0, out)

rc, out = run({"mit.c": MIT.split("\n", 1)[1]})
check("a lost copyright line fails", rc == 1 and "mit.c is a file of upstream and lost the line: // Copyright (c) 2025 Somebody" in out, out)

rc, out = run({"block.c": "// Copyright (c) 2024 A\nint a;\n"}, base={"block.c": "// Copyright (c) 2024 A\n// Permission is hereby granted, free\nint a;\n"})
check("a lost license text fails, also when the copyright line stays", rc == 1 and "lost the line: // Permission is hereby" in out, out)

rc, out = run({"plain.c": f"// {OURS}\nint b;\n"})
check("our header on an upstream file fails", rc == 1 and "plain.c is a file of upstream and keeps" in out, out)

rc, out = run({"plain.c": f"// {OURS} AND MIT\nint c;\n", "mit.c": f"// {OURS} AND MIT\n{MIT}int c;\n"})
check("the header for our changes in an upstream file passes", rc == 0, out)

rc, out = run({"plain.c": f"// {OURS} AND Apache-2.0\nint b;\n"})
check("a header without MIT on an upstream file fails", rc == 1, out)

allow = json.loads((HERE / "license-headers.json").read_text())["files"]
check("every entry has a reason", all(isinstance(v, str) and v for v in allow.values()))

print(f"\n{len(FAILS)} failure(s)")
sys.exit(1 if FAILS else 0)
