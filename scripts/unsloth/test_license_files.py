#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Tests for the license files of master, add_license_files.py and check_fork_delta.py. Run: python3 scripts/unsloth/test_license_files.py"""
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SYNC = json.loads((HERE / "upstream-sync.json").read_text(encoding="utf-8"))
PORTED = ("DeepSeek-V4.1", "PolyStrata", "Strata", "chonk.cpp", "glimmer-turbo", "llama-cpp-rdna-boosts", "llama.cpp-LXD-8", "llama.cpp-potto007", "mlx")   # MIT code in the pins
KEPT = {"exllamav3": "MIT License", "llama.cpp": "The ggml authors", "llamacpp-rocm": "MIT License", "pytorch": "From PyTorch:", "sglang": "Apache License",
        "vllm": "Apache License"}
FILES = ("COPYING", "NOTICE", "AGENTS.md", "CLAUDE.md", "licenses/README.md", "licenses/LICENSE-Unsloth-AGPL-3.0",
         "licenses/LICENSE-transformers", *(f"licenses/LICENSE-{p}" for p in PORTED))
AGPL = "0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0"  # https://www.gnu.org/licenses/agpl-3.0.txt


def read(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


class Master(unittest.TestCase):
    def test_texts(self):
        self.assertEqual(hashlib.sha256(read(ROOT / "COPYING")).hexdigest(), AGPL)
        self.assertEqual(read(ROOT / "AGENTS.md"), read(ROOT / "CLAUDE.md"))
        for f in ("NOTICE", "AGENTS.md", "README.md"):
            self.assertIn(b"https://github.com/unslothai/llama.cpp", read(ROOT / f), f)
        self.assertTrue(read(ROOT / "README.md").endswith(read(HERE / "readme-footer.md")))
        self.assertIn(re.search(rb"Copyright \(c\) .*", read(ROOT / "LICENSE"))[0].strip(), read(ROOT / "NOTICE"))

    def test_the_release_source_gets_them(self):
        text = (ROOT / ".github/workflows/unsloth-prebuilt.yml").read_text(encoding="utf-8")
        copy, merge, header, add, commit = (text.index(s) for s in ("cp -r COPYING NOTICE AGENTS.md CLAUDE.md licenses ", "us/merge_pins.py", "us/license_header.py", "us/add_license_files.py", "git diff --quiet HEAD || "))
        self.assertTrue(copy < merge < header < add < commit)

    def test_licenses_of_ported_code(self):
        for p in PORTED:
            text = read(ROOT / "licenses" / f"LICENSE-{p}").decode()
            self.assertRegex(text, r"Copyright (\(c\)|\u00a9) 20\d\d\S* \S+", p)
            self.assertIn("Permission is hereby granted, free of charge", text, p)

    def test_licenses_kept_in_the_repository(self):
        files = [f"licenses/LICENSE-{p}" for p in KEPT] + ["licenses/NOTICE-pytorch"]
        self.assertEqual(sorted(SYNC["master_only_ok"]), sorted(files))
        self.assertFalse(set(files) & {*SYNC["added_ok"]})
        self.assertIn("Apache License", read(ROOT / "licenses/LICENSE-transformers").decode())   # gguf-py/gguf/vocab.py has code of it
        for p, name in KEPT.items():
            self.assertIn(name, read(ROOT / "licenses" / f"LICENSE-{p}").decode(), p)
        self.assertEqual(read(ROOT / "licenses/LICENSE-llama.cpp"), read(ROOT / "LICENSE"))

    def test_every_file_is_in_one_list(self):
        named = {f for f in (*SYNC["added_ok"], *SYNC["master_only_ok"]) if f.startswith("licenses/") and f != "licenses/README.md"}
        self.assertEqual(named | {"licenses/LICENSE-jsonhpp"}, {f"licenses/{f.name}" for f in (ROOT / "licenses").glob("*-*")})


class Add(unittest.TestCase):
    def test_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp)
            git = lambda *a: subprocess.run(["git", "-C", tmp, "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True, text=True).stdout
            git("init", "-q")
            (tree / "README.md").write_bytes(b"# llama.cpp\nlast line")
            (tree / "AGENTS.md").write_bytes(b"rules of upstream\n")
            (tree / "licenses").mkdir()
            (tree / "licenses/LICENSE-jsonhpp").write_bytes(b"newer than on master\n")
            git("add", "-A")
            git("commit", "-qm", "base")
            for _ in range(2):  # the second run changes nothing
                subprocess.run([sys.executable, str(HERE / "add_license_files.py"), str(ROOT), tmp], check=True, capture_output=True)
                self.assertEqual((tree / "README.md").read_bytes(), b"# llama.cpp\nlast line\n" + (HERE / "readme-footer.md").read_bytes())
                for f in FILES:
                    self.assertEqual((tree / f).read_bytes(), (ROOT / f).read_bytes())
                git("commit", "-qam", "files", "--allow-empty")
            self.assertEqual(sorted(git("ls-files").split()), sorted([*FILES, "README.md", "licenses/LICENSE-jsonhpp"]))
            self.assertEqual((tree / "licenses/LICENSE-jsonhpp").read_bytes(), b"newer than on master\n")
            self.assertEqual(git("status", "--porcelain"), "")


class Delta(unittest.TestCase):
    def run_it(self, *files):
        answer = {"files": [{"filename": f, "status": s, "additions": a, "deletions": d} for f, s, a, d in files]}
        r = subprocess.run([sys.executable, str(HERE / "check_fork_delta.py")], input=json.dumps(answer), capture_output=True, text=True, cwd=ROOT)
        return r.returncode, r.stdout

    def test_master_as_it_is(self):
        lines = read(HERE / "readme-footer.md").count(b"\n")
        rc, out = self.run_it(("COPYING", "added", 661, 0), ("NOTICE", "added", 9, 0), ("AGENTS.md", "modified", 9, 251), ("CLAUDE.md", "added", 9, 0),
                              ("CODEOWNERS", "removed", 0, 9), ("README.md", "modified", lines, 0), ("licenses/README.md", "added", 9, 0), ("licenses/LICENSE-Strata", "added", 9, 0), ("licenses/LICENSE-vllm", "added", 9, 0),
                              (".github/workflows/x.yml", "removed", 0, 9), ("scripts/unsloth/a.py", "added", 1, 0))
        self.assertEqual(rc, 0, out)

    def test_everything_else_is_refused(self):
        lines = read(HERE / "readme-footer.md").count(b"\n")
        for case in (("README.md", "modified", lines, 1), ("README.md", "modified", lines + 1, 0), ("README.md", "removed", 0, 900),
                     ("src/llama.cpp", "modified", 1, 0), ("COPYING", "modified", 1, 1), ("COPYING", "removed", 0, 1), ("CODEOWNERS", "modified", 1, 0),
                     ("AGENTS.md", "removed", 0, 9), ("LICENSE", "modified", 1, 0), ("scripts/other.py", "added", 1, 0)):
            rc, out = self.run_it(case)
            self.assertEqual(rc, 1, case)
            self.assertIn(case[0], out)

    def test_a_cut_list_is_refused(self):
        self.assertEqual(self.run_it(*[(".github/x", "added", 1, 0)] * 300)[0], 1)


if __name__ == "__main__":
    unittest.main()
