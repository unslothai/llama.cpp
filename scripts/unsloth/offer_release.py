#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Offer the newest llama.cpp prebuilt to users once a whisper.cpp release pairs with it.

The whisper.cpp bundles Studio installs for dictation ship no ggml of their own: they run on the
libraries of the installed llama.cpp and are accepted only when their `requires_ggml_tree` is that
release's `ggml_tree`. whisper.cpp can only be built once the llama.cpp release is public, which
takes from minutes to hours, so every install in between got no whisper.cpp at all.

unsloth-prebuilt.yml therefore publishes as a pre-release. Studio's installer and update check skip
pre-releases, so users keep the previous, paired release. whisper.cpp publishes the partner as a
pre-release too, because as the latest release it would not fit that previous llama.cpp. This script
clears both marks when the partner is there. All state is on the two release pages, so running it
twice, or for a release that is already offered, does nothing.

To keep a release back on purpose, for example for a test of the public packages, put a line
`hold: <reason>` into its release notes, or set the repository variable RELEASE_HOLD to the reason
before it is published. The script then leaves both marks alone and succeeds; the hourly run offers
the release after the line or the variable is gone.

A release that waits is dropped for good once a newer release is offered.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import zipfile

LLAMA_REPO = "unslothai/llama.cpp"
WHISPER_REPO = "unslothai/whisper.cpp"
LLAMA_MANIFEST = "llama-prebuilt-manifest.json"
WHISPER_MANIFEST = "whisper-prebuilt-manifest.json"
# Every platform whisper.cpp is published for. One missing here means users without dictation there.
PLATFORMS = frozenset(
    (os_, arch) for os_ in ("linux", "macos", "windows") for arch in ("arm64", "x64")
)
CPU_ASSETS = {
    "linux": "app-{tag}-linux-{arch}-cpu.tar.gz",
    "windows": "app-{tag}-windows-{arch}-cpu.zip",
    "macos": "llama-{tag}-bin-macos-{arch}.tar.gz",
}
ATTEMPTS = 4
HOLD = re.compile(r"^\s*hold:[ \t]*(.*?)\s*$", re.IGNORECASE | re.MULTILINE)


def gh(*args: str, token: str | None = None) -> bytes:
    env = {**os.environ, "GH_TOKEN": token} if token else None
    for attempt in range(1, ATTEMPTS + 1):
        done = subprocess.run(["gh", *args], capture_output=True, env=env)
        if done.returncode == 0:
            return done.stdout
        if attempt < ATTEMPTS:
            time.sleep(5 * attempt)
    raise RuntimeError(
        f"gh {' '.join(args[:3])} failed: {done.stderr.decode('utf-8', 'replace').strip()}"
    )


def releases(repo: str) -> list[dict]:
    """Public releases, newest first by publish time, which is the order Studio uses."""
    listed = json.loads(gh("api", f"repos/{repo}/releases?per_page=30"))
    public = [r for r in listed if not r["draft"] and r.get("published_at")]
    return sorted(public, key=lambda r: r["published_at"], reverse=True)


def asset(repo: str, tag: str, name: str) -> bytes:
    return gh("release", "download", tag, "--repo", repo, "--pattern", name, "--output", "-")


def waiting_release(llama: list[dict]) -> dict | None:
    """The newest llama.cpp release, if it is not offered yet."""
    return llama[0] if llama and llama[0]["prerelease"] else None


def hold_reason(release: dict) -> str | None:
    """Why somebody keeps this release back, or None."""
    if (variable := os.environ.get("RELEASE_HOLD", "").strip()):
        return f"{variable} (repository variable RELEASE_HOLD)"
    line = HOLD.search(release.get("body") or "")
    return (line.group(1) or "no reason given") + " (release notes)" if line else None


def missing_libraries(tag: str, artifacts: list[dict]) -> list[str]:
    """Libraries the whisper.cpp bundles load that llama.cpp release `tag` does not ship."""
    missing = []
    for art in artifacts:
        name = CPU_ASSETS[art["os"]].format(tag=tag, arch=art["arch"])
        data = io.BytesIO(asset(LLAMA_REPO, tag, name))
        if name.endswith(".zip"):
            members = zipfile.ZipFile(data).namelist()
        else:
            members = tarfile.open(fileobj=data, mode="r:gz").getnames()
        # Windows resolves DLL names without regard to case.
        fold = str.lower if art["os"] == "windows" else str
        shipped = {fold(m.rstrip("/").rsplit("/", 1)[-1]) for m in members}
        missing += [
            f"{art['os']}-{art['arch']}: {lib}"
            for lib in art.get("requires_ggml_sonames") or []
            if fold(lib) not in shipped
        ]
    return missing


def why_not_paired(tag: str, tree: str, manifest: dict) -> str | None:
    """None when this whisper.cpp release works with llama.cpp `tag` on every platform."""
    slim = [a for a in manifest.get("artifacts") or [] if a.get("install_kind") == "slim"]
    fits = [
        a
        for a in slim
        if a.get("requires_llama_tag") == tag or a.get("requires_ggml_tree") == tree
    ]
    absent = PLATFORMS - {(a.get("os"), a.get("arch")) for a in fits}
    if absent:
        return "no bundle for " + ", ".join("-".join(p) for p in sorted(absent))
    # Same ggml, other release: a library can still have been renamed in between.
    reused = [a for a in fits if a.get("requires_llama_tag") != tag]
    missing = missing_libraries(tag, reused)
    return "missing libraries: " + ", ".join(missing) if missing else None


def check(tag: str, tree: str, seen: dict[str, str]) -> dict | None:
    """The whisper.cpp release Studio would install after the switch, if it pairs with `tag`."""
    public = releases(WHISPER_REPO)
    if not public:
        return None
    # Only the newest counts: outside macOS the installer looks at no other.
    newest = public[0]["tag_name"]
    if newest not in seen:
        manifest = json.loads(asset(WHISPER_REPO, newest, WHISPER_MANIFEST))
        seen[newest] = why_not_paired(tag, tree, manifest) or ""
        print(f"{newest}: {seen[newest] or 'pairs with ' + tag}", flush=True)
    return public[0] if not seen[newest] else None


def offer(tag: str, partner: dict | None) -> None:
    clear = ("--prerelease=false", "--latest")
    # whisper.cpp first: in the seconds in between macOS still finds an older partner, and a refused
    # token leaves both releases as they were.
    if partner and partner["prerelease"]:
        token = os.environ.get("WHISPER_TOKEN")
        gh("release", "edit", partner["tag_name"], "--repo", WHISPER_REPO, *clear, token=token)
    gh("release", "edit", tag, "--repo", LLAMA_REPO, *clear)


def run(wait_minutes: float, poll_seconds: float, force: bool, dry_run: bool) -> int:
    deadline = time.monotonic() + wait_minutes * 60
    current, tree, seen = None, "", {}
    while True:
        # Read again every round: a newer release replaces the one being waited for.
        release = waiting_release(releases(LLAMA_REPO))
        if release is None:
            print("every llama.cpp release is offered already; nothing to do")
            return 0
        tag = release["tag_name"]
        if (reason := hold_reason(release)) is not None:
            print(f"::notice::{tag} is held on purpose: {reason}")
            return 0
        if tag != current:
            tree = json.loads(asset(LLAMA_REPO, tag, LLAMA_MANIFEST)).get("ggml_tree") or ""
            if not tree and not force:
                print(f"::error::{tag} publishes no ggml_tree, so no pairing can be checked")
                return 1
            current, seen = tag, {}
            print(f"{tag} waits until a whisper.cpp release pairs with it", flush=True)
        partner = None if force else check(tag, tree, seen)
        if partner or force:
            name = partner["tag_name"] if partner else "no partner checked"
            if dry_run:
                print(f"dry run: would offer {tag} ({name})")
                return 0
            offer(tag, partner)
            if force:
                print(f"::warning::{tag} offered without checking for a whisper.cpp partner")
            else:
                print(f"offered {tag}; {name} pairs with it")
            return 0
        if time.monotonic() >= deadline:
            print(
                f"::error::{tag} is not offered: no whisper.cpp release pairs with it. "
                f"Check the prebuilt runs of {WHISPER_REPO}. To offer it without dictation, "
                "run this workflow by hand with offer_without_whisper."
            )
            return 1
        time.sleep(poll_seconds)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--wait-minutes", type=float, default=0)
    ap.add_argument("--poll-seconds", type=float, default=60)
    ap.add_argument("--force", action="store_true", help="offer without a whisper.cpp partner")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    return run(a.wait_minutes, a.poll_seconds, a.force, a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
