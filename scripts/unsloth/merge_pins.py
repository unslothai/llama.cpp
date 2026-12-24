#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Fetch every pinned commit and merge the pins, in order, onto the checked-out base tag.

One fetch per repository brings all pins at once. A pin that is gone from its repository makes the whole fetch fail, so then
each pin is fetched on its own, with our refs/pins mirror as the second source: that is the
only copy left once an author force-pushes the reviewed commit out of the PR.

The merges stay one after the other. A later pin sees the tree the earlier ones made.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BOT = ["-c", "user.name=github-actions[bot]",
       "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com"]


def git(*args: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], **kw)


def retry(*args: str, tries: int = 3) -> bool:
    """`git args`, up to 3 times, 15 and 30 s apart: a dropped fetch must not cost the nightly."""
    for i in range(1, tries + 1):
        if git(*args, stderr=subprocess.DEVNULL if i < tries else None).returncode == 0:
            return True
        if i < tries:
            time.sleep(15 * i)
    return False


def have(sha: str) -> bool:
    return git("rev-parse", "--verify", "-q", f"{sha}^{{commit}}", stdout=subprocess.DEVNULL).returncode == 0


def summary(text: str) -> None:
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")


def url_of(repo: str) -> str:
    return f"https://github.com/{repo}.git"


def fetch(pins: list[dict]) -> None:
    for repo in dict.fromkeys(p["repo"] for p in pins):
        shas = list(dict.fromkeys(p["sha"] for p in pins if p["repo"] == repo))
        if git("fetch", "-q", "--no-tags", "--no-write-fetch-head", url_of(repo), *shas).returncode:
            print(f"could not fetch all {len(shas)} pins of {repo} at once; fetching them one by one", flush=True)
    for p in pins:
        sha, name = p["sha"], f"{p['repo']}#{p['number']}"
        if have(sha):
            continue
        if not (retry("fetch", "-q", "--no-tags", url_of(p["repo"]), sha)
                or retry("fetch", "-q", "--no-tags", "origin", f"refs/pins/{sha}")):
            raise SystemExit(f"could not fetch commit {sha} for {name}; it is gone from {p['repo']} and was never "
                             "mirrored to refs/pins -- update or remove the pin in scripts/unsloth/pr-set.json")
        if not have(sha):
            raise SystemExit(f"fetched something for {name} but {sha} is still missing")


def index_history(pins: list[dict], base: str) -> None:
    """Write a commit-graph, so that looking for a merge base does not read every commit since the fork.

    It only makes git faster, so a failure is not one of ours.
    """
    tips = [p["sha"] for p in pins]
    tips.append(git("rev-parse", f"{base}^{{commit}}", capture_output=True, text=True, check=True).stdout.strip())
    git("commit-graph", "write", "--stdin-commits", "--no-progress", input="\n".join(tips) + "\n", text=True)


def merge(pin: dict, base: str) -> None:
    sha, name = pin["sha"], f"{pin['repo']}#{pin['number']}"
    # diff3 so additive_merge.py can see the merge base and refuse anything that is not a pure add/add.
    if git(*BOT, "-c", "merge.conflictStyle=diff3", "merge", "--no-ff", "--no-edit", "--no-stat",
           "-m", f"Merge {name} @ {sha}", sha).returncode == 0:
        return
    # The recurring conflict is two PRs adding a line to the same architecture table, where the answer is always
    # "keep both". additive_merge.py resolves only that and refuses when either side edited existing text, so a
    # real disagreement still fails here rather than being papered over.
    if subprocess.run([sys.executable, str(Path(__file__).with_name("additive_merge.py"))]).returncode == 0:
        left = git("diff", "--name-only", "--diff-filter=U", capture_output=True, text=True, check=True).stdout
        if not left.strip():
            git(*BOT, "commit", "-q", "--no-edit", check=True)
            print(f"::warning::{name} needed an additive merge; every conflict was a pure add/add and both sides "
                  "were kept", flush=True)
            return
    git("merge", "--abort", stderr=subprocess.DEVNULL)
    summary(f"- pin `{name}` (`{sha}`) does not merge onto `{base}` + the pins before it")
    raise SystemExit(f"{name} ({sha}) does not merge cleanly onto {base} + the PRs listed before it; reorder or "
                     "drop it in scripts/unsloth/pr-set.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="the base tag, checked out already")
    a = ap.parse_args()
    pins = json.load(sys.stdin)                # the resolve step's `prs`: repo, number, sha
    # no housekeeping between two merges
    os.environ.update(GIT_CONFIG_COUNT="2", GIT_CONFIG_KEY_0="gc.auto", GIT_CONFIG_VALUE_0="0",
                      GIT_CONFIG_KEY_1="maintenance.auto", GIT_CONFIG_VALUE_1="false")
    t = time.time()
    fetch(pins)
    index_history(pins, a.base)
    print(f"fetched {len(pins)} pins in {time.time() - t:.0f} s", flush=True)
    t = time.time()
    for pin in pins:
        merge(pin, a.base)
    print(f"merged {len(pins)} pins in {time.time() - t:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
