#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Tests for linux_host_libs.py with real OpenMP programs, also through package_bundle.py.

Needs gcc, readelf and the libgomp1 package. Run: python3 scripts/unsloth/test_linux_host_libs.py
"""
import contextlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import linux_host_libs as lib  # noqa: E402

TOOLS = ("llama-server", "llama-cli", "llama-quantize")


def quiet(fn, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = fn(*args)
    return rc, out.getvalue()


@unittest.skipUnless(shutil.which("gcc") and shutil.which("readelf"), "needs gcc and readelf")
@unittest.skipUnless(Path("/usr/share/doc/libgomp1/copyright").is_file(), "needs the libgomp1 package")
class HostLibs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        (self.tmp / "omp.c").write_text("#include <omp.h>\nint main(void){return omp_get_max_threads() < 1;}\n")
        (self.tmp / "plain.c").write_text("int main(void){return 0;}\n")
        for name in TOOLS:
            self.build(name, openmp=True)

    def build(self, name, openmp):
        source = self.tmp / ("omp.c" if openmp else "plain.c")
        subprocess.run(["gcc", *(["-fopenmp"] if openmp else []), "-Wl,-rpath,$ORIGIN", str(source),
                        "-o", str(self.bin / name)], check=True)

    def test_add_then_check(self):
        rc, out = quiet(lib.check, self.bin)
        self.assertEqual(rc, 1)
        self.assertIn("libgomp.so.1 is not in the bundle", out)
        self.assertEqual(quiet(lib.add, self.bin)[0], 0)
        self.assertFalse((self.bin / lib.LIBGOMP).is_symlink())
        self.assertEqual(quiet(lib.check, self.bin)[0], 0)
        # The program loads this copy, not the system's.
        ldd = subprocess.run(["ldd", str(self.bin / "llama-server")], capture_output=True, text=True,
                             env={"PATH": os.environ["PATH"]}).stdout
        self.assertIn(str(self.bin / lib.LIBGOMP), ldd)
        notice = (self.bin / lib.LICENSES).read_text(encoding="utf-8")
        self.assertIn("GCC Runtime Library Exception", notice)
        self.assertIn("=== GPL-3 ===\nGNU GENERAL PUBLIC LICENSE\n", notice)
        self.assertRegex(notice, r"https://launchpad\.net/ubuntu/\+source/gcc-\d+/\d\S+\n")
        self.assertIn("nothing to add", quiet(lib.add, self.bin)[1])
        self.assertEqual((self.bin / lib.LICENSES).read_text(encoding="utf-8"), notice)

    def test_a_build_without_openmp_stays_as_it_is(self):
        for name in TOOLS:
            self.build(name, openmp=False)
        quiet(lib.add, self.bin)
        self.assertEqual(sorted(p.name for p in self.bin.iterdir()), sorted(TOOLS))
        self.assertEqual(quiet(lib.check, self.bin)[0], 0)

    def test_check_refuses_other_libraries_and_an_empty_bundle(self):
        with mock.patch.object(lib, "needed", return_value={"libnuma.so.1": ["llama-server"], "libc.so.6": ["x"]}):
            rc, out = quiet(lib.check, self.bin)
        self.assertEqual(rc, 1)
        self.assertIn("libnuma.so.1", out)
        empty = self.tmp / "empty"
        empty.mkdir()
        self.assertEqual(quiet(lib.check, empty)[0], 1)

    def test_add_refuses_a_missing_license(self):
        debian = lib.debian
        with mock.patch.object(lib, "debian", lambda names: debian(names, self.tmp)), self.assertRaisesRegex(SystemExit, "libgomp1/copyright is missing"):
            lib.libgomp_notice()

    def test_cuda_bundle_carries_the_library_and_its_license(self):
        quiet(lib.add, self.bin)
        (self.tmp / "LICENSE").write_text("MIT\n")
        env = {**os.environ, "PLATFORM": "linux", "ARCH": "x64", "BIN_DIR": str(self.bin), "SRC_DIR": str(self.tmp),
               "OUT_DIR": str(self.tmp / "out"), "TAG": "b1-mix-test", "SOURCE_COMMIT": "0" * 40,
               "PROFILE": "cuda13-newer", "LINE": "cuda13", "KLASS": "newer", "RANK": "1", "TOOLKIT_LINE": "13.3",
               "ARCHS": "120-real"}
        subprocess.run([sys.executable, str(HERE / "package_bundle.py")], check=True, capture_output=True, env=env)
        archive = self.tmp / "out/app-b1-mix-test-linux-x64-cuda13-newer.tar.gz"
        self.assertEqual(quiet(lib.check, archive)[0], 0)
        with tarfile.open(archive) as tar:
            self.assertTrue(tar.getmember(f"./{lib.LIBGOMP}").isfile())
            self.assertIn("GCC Runtime Library Exception", tar.extractfile(f"./{lib.LICENSES}").read().decode())


if __name__ == "__main__":
    unittest.main()
