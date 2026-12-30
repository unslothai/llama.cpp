#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Tests for ship_licenses.py. Run: python3 scripts/unsloth/test_ship_licenses.py"""
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ship_licenses as lib  # noqa: E402


class ShipLicenses(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.src, self.bin, self.rocm = (self.tmp / n for n in ("src", "bin", "rocm"))
        self.write("src/LICENSE", "MIT of llama.cpp\n")
        self.write("src/licenses/LICENSE-jsonhpp", "MIT of json\n")
        self.write("src/licenses/LICENSE-Unsloth-AGPL-3.0", "AGPL text\n")
        self.write("src/COPYING", "AGPL\n")
        self.write("src/NOTICE", "Based on unslothai/llama.cpp\n")
        self.bin.mkdir()

    def write(self, name, content):
        p = self.tmp / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    def out(self):
        return (self.bin / lib.OUT).read_text(encoding="utf-8")

    def run_it(self, *args):
        return subprocess.run([sys.executable, str(HERE / "ship_licenses.py"), str(self.src), str(self.bin), *args], capture_output=True, text=True)

    def test_every_license_of_the_source(self):
        self.assertEqual(self.run_it().returncode, 0)
        self.assertEqual((self.bin / "LICENSE").read_text(), "MIT of llama.cpp\n")
        for part in ("=== LICENSE-Unsloth-AGPL-3.0 ===\nAGPL text\n", "=== LICENSE-jsonhpp ===\nMIT of json\n"):
            self.assertIn(part, self.out())

    def test_the_files_of_this_fork(self):
        self.assertEqual(self.run_it().returncode, 0)
        for f in ("LICENSE", "COPYING", "NOTICE"):
            self.assertEqual((self.bin / f).read_text(), (self.src / f).read_text())
        (self.src / "NOTICE").unlink()
        r = self.run_it()
        self.assertEqual(r.returncode, 1)
        self.assertIn("NOTICE is missing", r.stderr)

    def test_the_cuda_packager_reads_and_writes_utf8(self):
        """Windows has another default encoding, so no file may be read or written without a named one: Python warns with the line."""
        holder = "Copyright \u00a9 2023 J\u00fcrgen \u5f20 Inc.\n"
        self.write("src/licenses/LICENSE-mlx", holder)
        self.write("src/UNSLOTH_BASE_FALLBACK.txt", "older base\n")
        cfg = dict.fromkeys(("tag", "source_repo", "commit", "source_ref_kind", "arch", "profile", "klass", "toolkit_line", "docker_image"), "x")
        cfg |= {"src_dir": str(self.src), "bin_dir": str(self.bin), "line": "cuda13", "rank": "1"}
        code = f"import pathlib, package_bundle as pb; pb.write_metadata(pathlib.Path({str(self.bin)!r}), pb.STRATEGIES['linux'], {cfg!r}, ['75'])"
        r = subprocess.run([sys.executable, "-X", "warn_default_encoding", "-W", "always", "-c", code], cwd=HERE, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotRegex(r.stderr, r"(read_text|write_text|open)\(")
        self.assertIn(holder, self.out())
        self.assertIn("base-tag fallback: older base\n", (self.bin / "BUILD_INFO.txt").read_text(encoding="utf-8"))
        self.assertEqual(self.run_it().returncode, 0)

    def test_the_cuda_packager_ships_them_too(self):
        import package_bundle as pb
        cfg = dict.fromkeys(("tag", "source_repo", "commit", "source_ref_kind", "arch", "profile", "klass", "toolkit_line", "docker_image"), "x")
        pb.write_metadata(self.bin, pb.STRATEGIES["linux"], {**cfg, "src_dir": str(self.src), "bin_dir": str(self.bin), "line": "cuda13", "rank": "1"}, ["75"])
        for f in ("LICENSE", "COPYING", "NOTICE"):
            self.assertEqual((self.bin / f).read_text(), (self.src / f).read_text())
        self.assertIn("AGPL text", self.out())

    def test_a_tree_without_our_code(self):
        for f in ("licenses/LICENSE-Unsloth-AGPL-3.0", "COPYING", "NOTICE"):
            (self.src / f).unlink()
        self.assertEqual(self.run_it().returncode, 0)
        self.assertEqual(sorted(p.name for p in self.bin.iterdir()), ["LICENSE", lib.OUT])

    def test_twice_and_beside_another_notice(self):
        self.write(f"bin/{lib.OUT}", "=== libgomp.so.1 ===\nGPL\n")
        self.run_it()
        once = self.out()
        self.run_it()
        self.assertEqual(self.out(), once)
        self.assertTrue(once.startswith("=== libgomp.so.1 ===\nGPL\n"))
        self.assertEqual(once.count("AGPL text"), 1)

    def test_rocm_groups_equal_texts(self):
        self.write("rocm/share/doc/hip/LICENSE.md", "MIT of AMD\n")
        self.write("rocm/share/doc/hipblas/LICENSE.md", "MIT of AMD\n")
        self.write("rocm/share/doc/rocblas/LICENSE.md", "rocBLAS and BSD\n")
        self.write("rocm/share/doc/rocr/License.txt", "NCSA\n")
        self.write("rocm/share/doc/hip/index.html", "no license\n")
        self.assertEqual(self.run_it("--rocm", str(self.rocm)).returncode, 0)
        for part in ("=== ROCm: hip, hipblas ===\nMIT of AMD\n", "=== ROCm: rocblas ===\nrocBLAS and BSD\n", "=== ROCm: rocr ===\nNCSA\n"):
            self.assertIn(part, self.out())
        self.assertNotIn("no license", self.out())

    def test_a_rocm_archive_without_licenses_fails(self):
        self.write("rocm/share/doc/hip/index.html", "")
        r = self.run_it("--rocm", str(self.rocm))
        self.assertEqual(r.returncode, 1)
        self.assertIn("no license of rocBLAS", r.stderr)

    def test_debian_brings_the_named_texts(self):
        self.write("share/doc/libnuma1/copyright", "On Debian: /usr/share/common-licenses/LGPL-2.1.\n")
        self.write("share/doc/zlib1g/copyright", "zlib\n")
        self.write("share/doc/libomp5-19/copyright", "found in the `/usr/share/common-licenses/Apache-2.0' file.\n")
        self.write("share/doc/libdrm2/copyright", "See /usr/share/common-licenses/LGPL.\n")
        self.write("share/common-licenses/LGPL-2.1", "LESSER\n")
        self.write("share/common-licenses/LGPL-3", "LESSER 3\n")
        if sys.platform != "win32":
            (self.tmp / "share/common-licenses/LGPL").symlink_to("LGPL-3")
            self.assertIn("=== LGPL-3 ===\nLESSER 3\n", "".join(lib.debian(["libdrm2"], self.tmp / "share")))
        self.write("share/common-licenses/Apache-2.0", "APACHE\n")
        self.write("share/common-licenses/GPL-3", "not named\n")
        got = "".join(lib.debian(["libnuma1", "zlib1g", "libomp5-19"], self.tmp / "share"))
        self.assertIn("=== LGPL-2.1 ===\nLESSER\n", got)
        self.assertIn("=== Apache-2.0 ===\nAPACHE\n", got)
        self.assertIn("zlib\n", got)
        self.assertNotIn("not named", got)
        with self.assertRaises(SystemExit):
            lib.debian(["libelf1"], self.tmp / "share")

    def test_every_package_step_ships_them(self):
        workflows = HERE.parents[1] / ".github" / "workflows"
        steps = 0
        for f in sorted(workflows.glob("unsloth-prebuilt*.yml")):
            for step in re.split(r"\n(?= +- (?:name|uses|run):)", f.read_text(encoding="utf-8")):
                if re.match(r" +- name: Package bundle", step):
                    steps += 1
                    self.assertRegex(step, r"ship_licenses\.py|package_bundle\.py", f"{f.name}: {step.strip().splitlines()[0]}")
        self.assertGreaterEqual(steps, 9)

    def test_the_arm64_bundles_name_the_libomp_they_copy(self):
        cpu = (HERE.parents[1] / ".github" / "workflows" / "unsloth-prebuilt-cpu.yml").read_text(encoding="utf-8")
        copies = re.findall(r"cp /usr/lib/llvm-(\d+)/lib/libomp", cpu)
        self.assertEqual(re.findall(r"arch == 'arm64' && '--debian libomp5-(\d+)'", cpu), copies)
        self.assertEqual(len(copies), 2)


if __name__ == "__main__":
    unittest.main()
