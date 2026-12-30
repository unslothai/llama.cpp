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
sys.path.insert(0, str(HERE))
import license_header as lh  # noqa: E402

OURS = "SPDX-License-Identifier: AGPL-3.0-only"
MIT = "// Copyright (c) 2025 Somebody\n// SPDX-License-Identifier: MIT\nint a;\n"
FAILS = []


def check(name, cond, extra=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  :: {extra}" if not cond else ""))
    if not cond:
        FAILS.append(name)


def run(files, allow=None, base={}, upstream={}, add=False):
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
        (Path(tmp) / "allow.json").write_text(json.dumps({"files": allow or {}, "upstream_files": upstream}))
        if add:
            subprocess.run([sys.executable, str(HERE / "license_header.py"), "--root", str(d), "--base", "b1", "--allow", str(Path(tmp) / "allow.json")], check=True)
            subprocess.run([*git, "commit", "-qm", "header"], check=True)
        r = subprocess.run([sys.executable, str(SCRIPT), "--root", str(d), "--base", "b1", "--allow", str(Path(tmp) / "allow.json")],
                           capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr


rc, out = run({"new.cpp": f"// {OURS}\nint c;\n", "new.py": f"#!/usr/bin/env python3\n# {OURS}\n", "new.comp": f"#version 450\n// {OURS}\n"})
check("new files with the header pass", rc == 0 and "3 new files, 3 with the header" in out, out)

rc, out = run({"ok.cpp": f"// {OURS}\n", "sub/bad name.cu": "int c;\n"})
check("a new file without the header fails", rc == 1 and "sub/bad name.cu is new" in out and "ok.cpp" not in out, out)

OWNED = "// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.\n"
rc, out = run({"new.cpp": f"// {OURS}\n{OWNED}int c;\n"})
check("our copyright line passes", rc == 0, out)
for year in ("2025-present", "2026", "2027-present"):
    rc, out = run({"new.cpp": f"// {OURS}\n{OWNED.replace('2026-present', year)}int c;\n"})
    check(f"our copyright line with {year} fails", rc == 1 and "new.cpp has another year" in out, out)

rc, out = run({"late.cpp": "int c;\n" * 9 + f"// {OURS}\n"})
check("a header far down does not count", rc == 1 and "late.cpp is new" in out, out)

rc, out = run({"mit2.cpp": "// SPDX-License-Identifier: MIT\n"})
check("another license needs an entry", rc == 1 and "mit2.cpp is new" in out, out)

rc, out = run({"t.npy": b"\x93NUMPY\x00\xff"}, {"t.npy": "binary"})
check("a named file passes", rc == 0 and "0 errors" in out and "warning" not in out, out)

rc, out = run({"t.cpp": f"// {OURS}\n"}, {"t.cpp": "model template", "gone.npy": "binary"})
check("an entry without a use is a warning only", rc == 0 and out.count("::warning::") == 2, out)

H = lh.header("x.c").decode()
rc, out = run({"mit.c": H + MIT.replace("int a", "int d"), "plain.c": H + "int e;\n"})
check("a changed upstream file with the header passes", rc == 0 and "2 changed files of upstream, 2 with the header" in out, out)

rc, out = run({"plain.c": "int e;\n"})
check("a changed upstream file without the header fails", rc == 1 and "plain.c is a file of upstream that a pin changes" in out, out)

rc, out = run({"plain.c": H + H + "int e;\n"})
check("the header twice fails", rc == 1 and "plain.c is a file of upstream that a pin changes" in out, out)

rc, out = run({"plain.c": f"// {OURS}\nint b;\n"})
check("the header of a new file on an upstream file fails", rc == 1 and "plain.c is a file of upstream that a pin changes" in out, out)

BEG, FIN = "".join(f"// {t}\n" for t in lh.MARK), f"// {lh.END}\n"
OWN = "".join(f"int o{i};\n" for i in range(30))
rc, out = run({"plain.c": H + "int b;\n" + BEG + OWN + FIN})
check("a marked block passes, its license line is no second header", rc == 0 and "1 marked blocks" in out and "warning" not in out, out)

rc, out = run({"plain.c": H + "int b;\n" + OWN})
check("30 new lines without marks are a warning", rc == 0 and "::warning::1 blocks of 30 or more new lines have no marks (30 lines), the largest: plain.c:4 (30)" in out, out)

rc, out = run({"plain.c": H + "int b;\n" + OWN.replace("int o7;\n", "")})
check("29 new lines are none", rc == 0 and "warning" not in out, out)

for name, text in (("nested marks", BEG + BEG + OWN + FIN + FIN), ("a mark without an end", BEG + OWN), ("an end without a mark", OWN + FIN)):
    rc, out = run({"plain.c": H + "int b;\n" + text})
    check(f"{name}: an error", rc == 1 and "plain.c: a mark " in out, out)

rc, out = run({"plain.c": H + "int b;\n" + (BEG + OWN + FIN).replace("2026", "2027")})
check("a mark with another text is an error", rc == 1 and "a mark ends, but none began" in out, out)

rc, out = run({"plain.c": H + "int b;\n// SPDX-SnippetBegin\n"})
check("a part of a mark is an error", rc == 1 and "1 SPDX-Snippet line(s) that are no mark" in out, out)

rc, out = run({"plain.c": BEG + OWN + FIN + "int b;\n"})
check("marks do not stand for the header", rc == 1 and "plain.c is a file of upstream that a pin changes" in out, out)

rc, out = run({"plain.c": H.replace("2026", "2027") + "int e;\n"})
check("another text of the header fails", rc == 1, out)

rc, out = run({"plain.c": "int e;\n"}, upstream={"plain.c": "offered to upstream", "gone.c": "x"})
check("a named upstream file passes, an entry without a use is a warning", rc == 0 and out.count("::warning::") == 1 and "gone.c" in out, out)

rc, out = run({"plain.c": H + "int e;\n"}, upstream={"plain.c": "offered to upstream"})
check("a named upstream file with our header fails", rc == 1 and "offered to upstream" in out, out)

rc, out = run({"r.md": "b\n"}, base={"r.md": "a\n"})
check("a changed document needs none", rc == 0, out)

rc, out = run({"mit.c": H + MIT.split("\n", 1)[1]})
check("a lost copyright line fails", rc == 1 and "mit.c is a file of upstream and lost the line: // Copyright (c) 2025 Somebody" in out, out)

rc, out = run({"block.c": H + "// Copyright (c) 2024 A\nint a;\n"}, base={"block.c": "// Copyright (c) 2024 A\n// Permission is hereby granted, free\nint a;\n"})
check("a lost license text fails, also when the copyright line stays", rc == 1 and "lost the line: // Permission is hereby" in out, out)

rc, out = run({"plain.c": "int e;\n", "s.comp": "#version 450\nint n;\n", "r.md": "b\n", "mit.c": MIT + "int z;\n"}, base={"s.comp": "#version 450\n", "r.md": "a\n"},
              upstream={"mit.c": "offered"}, add=True)
check("license_header.py adds what is missing, and only that", rc == 0 and "4 changed files of upstream, 2 with the header" in out, out)

rc, out = run({"plain.c": f"// {OURS} AND MIT\nint c;\n"})
check("one line of the header is not enough", rc == 1 and "plain.c is a file of upstream that a pin changes" in out, out)

rc, out = run({"plain.c": f"// {OURS} AND Apache-2.0\nint b;\n"})
check("a header without MIT on an upstream file fails", rc == 1, out)

allow = json.loads((HERE / "license-headers.json").read_text())["files"]
upstream = json.loads((HERE / "license-headers.json").read_text())["upstream_files"]
check("every entry has a reason", all(isinstance(v, str) and v for v in [*allow.values(), *upstream.values()]))

print(f"\n{len(FAILS)} failure(s)")
sys.exit(1 if FAILS else 0)
