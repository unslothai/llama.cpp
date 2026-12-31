#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Cross-platform packager for Unsloth llama.cpp prebuilt bundles.

Curates the shipped executables, their local dynamic-library closure, and the
dynamically-loaded ggml backend modules; writes the in-bundle metadata
(BUILD_INFO.txt / UNSLOTH_PREBUILT_INFO.json); archives the result.

The curation and archive engine is OS-generic: adding a new OS means
implementing one PlatformStrategy (its dependency-walk tool, lib-name
convention, backend glob, and archive format), not writing a new packaging
script.

The installer normally uses PyTorch's CUDA runtime, selected by runtime_line.
BUNDLE_CUDA_RUNTIME=1 includes cudart/cublas DLLs for Windows ARM64, where
PyTorch has no CUDA build. Every other CUDA bundle needs the runtime from the
host; BUILD_INFO.txt and UNSLOTH_PREBUILT_INFO.json say which case a bundle is
and name the libraries it needs.

Linux is the CI-validated path. macOS/Windows strategies follow the correct
platform conventions (otool/@loader_path/tar.gz; dir-local DLLs/zip) but have
not yet been exercised on their runners.

Configuration is read from the environment (see read_config). Runs both inside
the build workflow and standalone for local testing.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from ship_licenses import own_files

# Force C locale so tool output (readelf/otool) is not localized.
_C_ENV = {**os.environ, "LC_ALL": "C", "LANG": "C"}


def _run(cmd: list[str]) -> str:
    # Fail loudly: a missing/erroring readelf|otool would otherwise yield an
    # empty closure and silently ship a bundle with missing libraries.
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=_C_ENV)
    except FileNotFoundError:
        sys.exit(f"ERROR: required tool '{cmd[0]}' not found")
    if r.returncode != 0:
        sys.exit(f"ERROR: {' '.join(cmd)} failed (rc={r.returncode}): {r.stderr.strip()}")
    return r.stdout


# CUDA toolkit libraries a ggml-cuda build can link; the driver (libcuda.so.1) is not one.
CUDA_RUNTIME_SONAME_RE = re.compile(
    r"^lib(cudart|cublas|cublasLt|nvrtc|nvJitLink|cufft|curand|cusparse|cusolver)\.so\.\d+$"
)


class PlatformStrategy:
    name = "generic"
    # Whether BUNDLE_CUDA_RUNTIME=1 makes this strategy ship the runtime (local_needed).
    honours_bundle_cuda_runtime = False
    runtime_search_path = "on the library path"
    exe_suffix = ""
    archive_ext = ".tar.gz"
    rpath = ""
    # Required core: these must exist or packaging fails loudly. Every other
    # executable the build produced is discovered and shipped too (see curate).
    binaries = ["llama-server", "llama-cli", "llama-quantize"]
    lib_suffix_re = r"\.so(\.\d+)*$"  # POSIX shared-lib suffix to exclude; Windows keys on .exe

    def shipped_binaries(self) -> list[str]:
        return [b + self.exe_suffix for b in self.binaries]

    def is_executable(self, path: Path) -> bool:
        """True if `path` is a program to ship (not a shared library)."""
        if not path.is_file():
            return False
        if self.exe_suffix:  # Windows: an executable is exactly a .exe
            return path.suffix.lower() == self.exe_suffix
        return not re.search(self.lib_suffix_re, path.name) and os.access(path, os.X_OK)

    def local_needed(self, path: Path, bin_dir: Path) -> list[str]:
        """Names of dynamic libs `path` needs that are *local* (live in bin_dir)."""
        raise NotImplementedError

    def backend_patterns(self) -> list[str]:
        """Globs for the dlopen'd ggml backend modules (not found via the walk)."""
        raise NotImplementedError

    def supports_symlinks(self) -> bool:
        return True

    def cuda_runtime_names(self, stage: Path, major: str) -> list[str]:
        """CUDA runtime libraries the staged ggml-cuda backend loads; empty without one."""
        return []

    def archive(self, stage: Path, out_path: Path) -> None:
        raise NotImplementedError


class LinuxStrategy(PlatformStrategy):
    name = "linux"
    rpath = "$ORIGIN"

    def local_needed(self, path: Path, bin_dir: Path) -> list[str]:
        # Locale-independent: key only on the (NEEDED) tag and the [name].
        needed = re.findall(r"\(NEEDED\)[^\[]*\[([^\]]+)\]", _run(["readelf", "-d", str(path)]))
        return [n for n in needed if (bin_dir / n).exists() or (bin_dir / n).is_symlink()]

    def backend_patterns(self) -> list[str]:
        return ["libggml-cpu-*.so*", "libggml-cuda.so*", "libggml-rpc.so*"]

    def cuda_runtime_names(self, stage: Path, major: str) -> list[str]:
        names: list[str] = []
        for backend in sorted(stage.glob("libggml-cuda.so*")):
            if backend.is_file() and not backend.is_symlink():
                for n in re.findall(r"\(NEEDED\)[^\[]*\[([^\]]+)\]", _run(["readelf", "-d", str(backend)])):
                    if CUDA_RUNTIME_SONAME_RE.match(n) and n not in names:
                        names.append(n)
        return names

    def archive(self, stage: Path, out_path: Path) -> None:
        with tarfile.open(out_path, "w:gz") as tar:
            tar.add(stage, arcname=".")


class MacOSStrategy(PlatformStrategy):
    name = "macos"
    rpath = "@loader_path"
    lib_suffix_re = r"\.dylib$"

    def local_needed(self, path: Path, bin_dir: Path) -> list[str]:
        out = _run(["otool", "-L", str(path)])
        deps: list[str] = []
        for line in out.splitlines()[1:]:  # first line echoes the file path
            m = re.match(r"\s+(\S+)\s+\(", line)
            if not m:
                continue
            ref = m.group(1)
            base = os.path.basename(ref)
            # @rpath/@loader_path/relative refs that exist locally are "ours"
            if (ref.startswith("@") or not ref.startswith("/")) and (bin_dir / base).exists():
                deps.append(base)
        return deps

    def backend_patterns(self) -> list[str]:
        return ["libggml-*.dylib"]

    def archive(self, stage: Path, out_path: Path) -> None:
        with tarfile.open(out_path, "w:gz") as tar:
            tar.add(stage, arcname=".")


class WindowsStrategy(PlatformStrategy):
    name = "windows"
    exe_suffix = ".exe"
    archive_ext = ".zip"
    rpath = ""  # Windows resolves DLLs from the executable's directory

    # No portable readelf/otool equivalent; the project's own DLLs live beside
    # the binaries in build/bin/Release, so bundle those by name convention.
    # libomp: the Windows arm64 CPU bundle is a clang build with GGML_OPENMP=ON
    # and carries LLVM's libomp.dll (GGML_OPENMP_FETCH) beside the binaries.
    # ggml-cpu.dll imports it by name, so a curated bundle built from that tree
    # (the arm64 CUDA leg) has to keep it or nothing in the bundle loads.
    LOCAL_DLL_PREFIXES = ("ggml", "llama", "mtmd", "libomp")
    honours_bundle_cuda_runtime = True
    runtime_search_path = "on PATH or beside the binaries"
    CUDA_RUNTIME_DLL_PREFIXES = ("cudart64_", "cublas64_", "cublaslt64_")

    def local_needed(self, path: Path, bin_dir: Path) -> list[str]:
        prefixes = self.LOCAL_DLL_PREFIXES
        if os.environ.get("BUNDLE_CUDA_RUNTIME") == "1":
            prefixes += self.CUDA_RUNTIME_DLL_PREFIXES
        return [
            p.name for p in bin_dir.glob("*.dll")
            if p.name.lower().startswith(prefixes)
        ]

    def backend_patterns(self) -> list[str]:
        return ["ggml-cpu-*.dll", "ggml-cuda.dll", "ggml-rpc.dll"]

    def cuda_runtime_names(self, stage: Path, major: str) -> list[str]:
        # No PE import walk here: what ggml-cuda.dll loads for a CUDA `major` build.
        if not (stage / "ggml-cuda.dll").is_file():
            return []
        return [f"cudart64_{major}.dll", f"cublas64_{major}.dll", f"cublasLt64_{major}.dll"]

    def supports_symlinks(self) -> bool:
        return False

    def archive(self, stage: Path, out_path: Path) -> None:
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(stage.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(stage).as_posix())


STRATEGIES = {s.name: s for s in (LinuxStrategy(), MacOSStrategy(), WindowsStrategy())}


def _copy_one(strategy: PlatformStrategy, bin_dir: Path, stage: Path, name: str) -> None:
    src, dst = bin_dir / name, stage / name
    if dst.exists() or dst.is_symlink():
        return
    if strategy.supports_symlinks() and src.is_symlink():
        target = os.readlink(src)
        os.symlink(target, dst)
        _copy_one(strategy, bin_dir, stage, os.path.basename(target))
    elif src.exists():
        shutil.copy2(src, dst, follow_symlinks=True)


def curate(strategy: PlatformStrategy, bin_dir: Path, stage: Path) -> None:
    roots: list[Path] = []
    required = strategy.shipped_binaries()
    for b in required:
        if not (bin_dir / b).exists():
            sys.exit(f"ERROR: missing {bin_dir / b}")
        shutil.copy2(bin_dir / b, stage / b)
        roots.append(stage / b)

    # Ship every other executable the build produced, so a curated GPU bundle
    # carries the same tool set as the full-build cpu/macos/rocm tarballs (which
    # tar all of build/bin). Each becomes a root too, so any library only it
    # needs is pulled into the closure. Runtime libraries that live outside
    # bin_dir (e.g. the CUDA runtime) are never pulled in: the walk stays local.
    required_set = set(required)
    for p in sorted(bin_dir.iterdir()):
        if p.name in required_set or not strategy.is_executable(p):
            continue
        _copy_one(strategy, bin_dir, stage, p.name)
        roots.append(stage / p.name)

    # Backend modules are dlopen'd, so they never appear in the NEEDED graph;
    # copy them explicitly and treat them as extra roots so their own local
    # dependencies get pulled into the closure too.
    for pat in strategy.backend_patterns():
        for match in sorted(bin_dir.glob(pat)):
            _copy_one(strategy, bin_dir, stage, match.name)
            roots.append(stage / match.name)

    # Walk the local NEEDED closure from every root, scanning each lib once.
    queue = list(roots)
    while queue:
        for need in strategy.local_needed(queue.pop(), bin_dir):
            if not (stage / need).exists() and not (stage / need).is_symlink():
                _copy_one(strategy, bin_dir, stage, need)
                queue.append(stage / need)


def cuda_runtime_record(strategy: PlatformStrategy, cfg: dict, stage: Path) -> dict:
    """Whether this bundle ships its CUDA runtime and, if not, what the host must provide."""
    m = re.fullmatch(r"cuda(\d+)", cfg["line"])
    names = strategy.cuda_runtime_names(stage, m.group(1)) if m else []
    if not names:
        return {}
    major = m.group(1)
    bundled = strategy.honours_bundle_cuda_runtime and os.environ.get("BUNDLE_CUDA_RUNTIME") == "1"
    libs = ", ".join(names)
    if bundled:
        present = {p.name.lower() for p in stage.iterdir()}
        missing = [n for n in names if n.lower() not in present]
        if missing:
            sys.exit(f"ERROR: BUNDLE_CUDA_RUNTIME=1 but the bundle lacks {', '.join(missing)}")
        text = f"bundled ({libs})"
    else:
        text = (f"not bundled; requires {libs} (a CUDA {major}.x toolkit, or NVIDIA's CUDA {major} "
                f"runtime and cuBLAS pip wheels as PyTorch installs them) {strategy.runtime_search_path}")
    print(f"cuda runtime: {text}")
    return {"bundled": bundled, "libraries": names, "text": text}


def detect_nvcc_sms() -> tuple[str, list[str], str]:
    if not shutil.which("nvcc"):
        return "unavailable", [], "nvcc not found"
    r = subprocess.run(["nvcc", "--list-gpu-arch"], capture_output=True, text=True, env=_C_ENV)
    if r.returncode != 0:
        return "unavailable", [], f"nvcc failed (rc={r.returncode})"
    sms = sorted(set(re.findall(r"compute_(\d+)", r.stdout)), key=int)
    return "available", sms, f"detected {len(sms)} SM targets"


def write_metadata(stage: Path, strategy: PlatformStrategy, cfg: dict, sms: list[str],
                   runtime: dict | None = None) -> None:
    short = cfg["commit"][:7]
    min_sm, max_sm = min(map(int, sms)), max(map(int, sms))
    nvcc_status, nvcc_sms, nvcc_msg = detect_nvcc_sms()
    # sm_103 (B300 / GB300 Blackwell Ultra) has no native build, but it JIT-runs
    # on the bundled compute_100 PTX, so any bundle that ships sm_100 also covers
    # it. Declare it in supported_sms (not the native nvcc build) so every
    # platform's manifest agrees -- Windows and arm64 reuse these x64 profiles.
    supported_sms = list(sms)
    if "100" in supported_sms and "103" not in supported_sms:
        supported_sms = sorted([*supported_sms, "103"], key=int)
    note = f"CUDA {cfg['line'].removeprefix('cuda')} {cfg['klass']} bundle."

    licenses = [f"Third-party licenses bundled with this llama.cpp prebuilt ({cfg['tag']}).",
                f"Source: https://github.com/{cfg['source_repo']} @ {cfg['commit']}", ""]
    src = Path(cfg["src_dir"])
    own_files(src, stage)
    licenses += ["=== llama.cpp LICENSE ===", (src / "LICENSE").read_text(encoding="utf-8"), ""]
    lic_dir = src / "licenses"
    if lic_dir.is_dir():
        for lic in sorted(lic_dir.glob("*")):
            if lic.is_file():
                licenses += [f"=== {lic.name} ===", lic.read_text(encoding="utf-8"), ""]
    # Written by linux_host_libs.py for a library it added beside the build's own.
    added = Path(cfg["bin_dir"]) / "THIRD_PARTY_LICENSES.txt"
    if added.is_file():
        licenses += [added.read_text(encoding="utf-8"), ""]
    # A bundle composed from the Windows CPU bundle ships that build's libomp.dll.
    omp_license = Path(cfg["bin_dir"]) / "LICENSE-LLVM-OpenMP"
    if omp_license.is_file():
        licenses += ["=== LLVM OpenMP (libomp) ===", omp_license.read_text(encoding="utf-8"), ""]
    (stage / "THIRD_PARTY_LICENSES.txt").write_text("\n".join(licenses), encoding="utf-8")

    info = {
        "upstream_tag": cfg["tag"],
        "source_repo": cfg["source_repo"],
        "source_repo_url": f"https://github.com/{cfg['source_repo']}",
        "source_ref_kind": cfg["source_ref_kind"],
        "requested_source_ref": cfg["tag"],
        "resolved_source_ref": cfg["tag"],
        "source_commit": cfg["commit"],
        "source_commit_short": short,
        "platform": f"{strategy.name}-{cfg['arch']}-cuda",
        "bundle_profile": cfg["profile"],
        "runtime_line": cfg["line"],
        "coverage_class": cfg["klass"],
        "bundle_rank": int(cfg["rank"]),
        "toolkit_line": cfg["toolkit_line"],
        "docker_image": cfg["docker_image"],
        "supported_sms": supported_sms,
        "nvcc_validation_status": nvcc_status,
        "nvcc_detected_sms": nvcc_sms,
        "nvcc_validation_message": nvcc_msg,
        "min_sm": min_sm,
        "max_sm": max_sm,
        "notes": note,
        "build_shared_libs": True,
        "ggml_backend_dl": True,
        "ggml_cpu_all_variants": True,
        "rpath": strategy.rpath,
    }
    if runtime:
        info["cuda_runtime_bundled"] = runtime["bundled"]
        info["cuda_runtime_libraries"] = runtime["libraries"]
        info["cuda_runtime"] = runtime["text"]
    (stage / "UNSLOTH_PREBUILT_INFO.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    build_info = [
        f"llama.cpp version: {cfg['tag']}",
        f"requested source ref: {cfg['tag']}",
        f"resolved source ref: {cfg['tag']}",
        f"variant: {cfg['profile']}",
        f"runtime line: {cfg['line']}",
        f"coverage class: {cfg['klass']}",
        f"bundle rank: {cfg['rank']}",
        f"docker image: {cfg['docker_image']}",
        "backend: CUDA",
        f"toolkit version: {cfg['toolkit_line']}",
        f"supported sms: {','.join(supported_sms)}",
        f"nvcc validation: {nvcc_status}",
        f"min sm: {min_sm}",
        f"max sm: {max_sm}",
        f"os: {strategy.name}",
        f"arch: {cfg['arch']}",
        "build_shared_libs: ON",
        "ggml_backend_dl: ON",
        "ggml_cpu_all_variants: ON",
        "ggml_cuda_nccl: OFF",
        f"rpath: {strategy.rpath}",
        "llama_openssl: ON",
        "openssl_linkage: dynamic",
        "cxx_runtime: dynamic",
        f"source commit: {cfg['commit']}",
        f"source commit short: {short}",
        f"built at (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        f"notes: {note}",
    ]
    # Written by the resolve step only when it built an older base than the newest aged tag (pick_base.py).
    fallback = Path(cfg["src_dir"]) / "UNSLOTH_BASE_FALLBACK.txt"
    if fallback.is_file():
        build_info.append(f"base-tag fallback: {fallback.read_text(encoding='utf-8').strip()}")
    if runtime:
        build_info.append(f"cuda runtime: {runtime['text']}")
    (stage / "BUILD_INFO.txt").write_text("\n".join(build_info) + "\n", encoding="utf-8")


def read_config() -> dict:
    def need(k: str) -> str:
        v = os.environ.get(k)
        if not v:
            sys.exit(f"ERROR: missing required env {k}")
        return v

    return {
        "bin_dir": need("BIN_DIR"),
        "src_dir": need("SRC_DIR"),
        "out_dir": need("OUT_DIR"),
        "tag": need("TAG"),
        "commit": need("SOURCE_COMMIT"),
        "profile": need("PROFILE"),
        "line": need("LINE"),
        "klass": need("KLASS"),
        "rank": need("RANK"),
        "toolkit_line": need("TOOLKIT_LINE"),
        "archs": need("ARCHS"),
        # Advertised compute capabilities; optional (empty -> derived from ARCHS in main()).
        "sms": os.environ.get("SMS", ""),
        "platform": os.environ.get("PLATFORM", "linux"),
        "arch": os.environ.get("ARCH", "x64"),
        "docker_image": os.environ.get("DOCKER_IMAGE", ""),
        "source_repo": os.environ.get("SOURCE_REPO", "ggml-org/llama.cpp"),
        "source_ref_kind": os.environ.get("SOURCE_REF_KIND", "tag"),
    }


def main() -> int:
    cfg = read_config()
    strategy = STRATEGIES.get(cfg["platform"])
    if strategy is None:
        sys.exit(f"ERROR: unknown PLATFORM '{cfg['platform']}' (have {sorted(STRATEGIES)})")

    # supported_sms is the concrete coverage, which for a PTX floor (e.g. the
    # cuda12-legacy "50-virtual 61-virtual") is wider than the arch int itself.
    # So suffixed profiles declare it via SMS; all-real profiles fall back to
    # each ARCHS entry's leading SM number.
    if cfg["sms"]:
        sms = [s for s in re.split(r"[ ;,]+", cfg["sms"]) if s]
    else:
        sms = [re.match(r"\d+", a).group() for a in re.split(r"[ ;,]+", cfg["archs"]) if a]
    bin_dir = Path(cfg["bin_dir"])
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    stage = Path(tempfile.mkdtemp())
    try:
        curate(strategy, bin_dir, stage)
        write_metadata(stage, strategy, cfg, sms, cuda_runtime_record(strategy, cfg, stage))

        asset = f"app-{cfg['tag']}-{strategy.name}-{cfg['arch']}-{cfg['profile']}{strategy.archive_ext}"
        out_path = out_dir / asset
        strategy.archive(stage, out_path)

        print(f"wrote {out_path}")
        for p in sorted(stage.iterdir()):
            print(f"  {p.name}")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
