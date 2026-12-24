#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Check the pins of pr-set.json against GitHub with a handful of requests.

  read_pins.py meta  [--pr-set FILE] --out PRS.json    what the resolve step builds: [{repo, number, sha, title}] in listed order
  read_pins.py lint  [--pr-set FILE]                   the same checks for the lint: reports every bad entry, not only the first

`meta` and `lint` used to ask the REST API twice per pin, one pin after another. With 310 pins that took 4 minutes, and with
357 pins it is more than 600 of the 1000 calls an hour that all runs of a repository share. One GraphQL query answers for 50
pins, so 357 pins take 8 queries. A pin the query cannot answer for (a pull request that does not exist, a commit older than
the last 100 of a long pull request) is asked for over REST as before, so a refusal still names the entry and the reason.

The rules a pin has to meet are in the comments of the resolve step in unsloth-prebuilt.yml.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PR_SET = Path(__file__).resolve().parent / "pr-set.json"
PIN = re.compile(r"https://github\.com/(ggml-org|unslothai)/llama\.cpp/pull/([0-9]+)/commits/([0-9a-f]{40})/?")
PER_QUERY = 50     # pull requests in one GraphQL query
LISTED = 100       # commits of a pull request that query lists, newest last
REST_CAP = 250     # the REST listing of a pull request's commits stops here
FINAL = re.compile(r"HTTP (400|401|404|410|422)\b|[Nn]ot [Ff]ound|Could not resolve to")


def gh(*args: str, partial: bool = False) -> str | None:
    """Output of `gh args`: 3 retries, 15/30/60 s apart, none for a definitive answer (net_retry.sh's gh_retry).

    partial: a GraphQL answer that carries data is taken even if gh reports errors for some of its fields.
    """
    pause = float(os.environ.get("NET_RETRY_SLEEP", "15"))
    for i in range(4):
        r = subprocess.run(["gh", *args], capture_output=True, text=True)
        if r.returncode == 0 or (partial and '"data":{' in r.stdout):
            return r.stdout
        print(r.stderr.strip(), file=sys.stderr)
        if FINAL.search(r.stderr) or i == 3:
            return None
        time.sleep(pause * 2**i)
    return None


def read(path: Path) -> list[dict] | str:
    """The entries of pr-set.json, or why the file is refused."""
    pins = json.loads(path.read_text()).get("prs")
    ok = isinstance(pins, list) and all(
        isinstance(p, str) or (isinstance(p, dict) and isinstance(p.get("url"), str)
                               and isinstance(True if p.get("required") is None else p["required"], bool)) for p in pins)
    if not ok:
        return ".prs must be an array of PR url strings, or {url, required} objects"
    return [{"url": p, "required": True} if isinstance(p, str) else {"url": p["url"], "required": p.get("required") is not False}
            for p in pins]


def ask(pins: list[dict]) -> None:
    """Adds state, head, commits, merged_at, title and listed (the last commits) to every pin GitHub answers for."""
    for at in range(0, len(pins), PER_QUERY):
        part = pins[at:at + PER_QUERY]
        fields = f"title state mergedAt headRefOid commits(last:{LISTED}){{totalCount nodes{{commit{{oid}}}}}}"
        query = "{" + " ".join(f'p{i}:repository(owner:"{p["repo"].split("/")[0]}",name:"llama.cpp")'
                               f'{{pullRequest(number:{p["number"]}){{{fields}}}}}' for i, p in enumerate(part)) + "}"
        out = gh("api", "graphql", "-f", f"query={query}", partial=True)
        if out is None:
            print("GraphQL does not answer; asking for the remaining pins over REST", file=sys.stderr)
            return
        data = json.loads(out).get("data") or {}
        for i, p in enumerate(part):
            pr = (data.get(f"p{i}") or {}).get("pullRequest")
            if pr:
                p.update(title=pr["title"], state="open" if pr["state"] == "OPEN" else "closed", merged_at=pr["mergedAt"] or "",
                         head=pr["headRefOid"], commits=pr["commits"]["totalCount"],
                         listed={c["commit"]["oid"] for c in pr["commits"]["nodes"]})


def ask_one(p: dict) -> bool:
    out = gh("api", f"repos/{p['repo']}/pulls/{p['number']}")
    if not out:
        return False
    pr = json.loads(out)
    p.update(title=pr["title"], state=pr["state"], merged_at=pr["merged_at"] or "", head=pr["head"]["sha"],
             commits=pr["commits"], listed=set())
    return True


def judge(p: dict) -> tuple[str, list[str]]:
    """("ok" | "skip" | why the pin is refused, the lines to log)"""
    name, sha, log = f"{p['repo']}#{p['number']}", p["sha"], []
    if "state" not in p and not ask_one(p):
        return (f"could not fetch PR metadata of {name} (nonexistent PR number in '{p['url']}', or a transient API failure); "
                "fix the pin in scripts/unsloth/pr-set.json or retry"), log
    if p["state"] != "open":
        if not p["required"]:
            return "skip", [f"::warning::skipping optional pin {name} ({p['state']}): {p['url']}"]
        if p["merged_at"]:
            log.append(f"::warning::{name} merged upstream at {p['merged_at']}; still mixing its pinned commit until a base tag contains it")
        else:
            log.append(f"::warning::{name} is closed without being merged (upstream declined it); still mixing its pinned commit because the entry is required")
    if sha != p["head"] and sha not in p["listed"]:
        if p["commits"] > REST_CAP:
            log.append(f"note: {name} has {p['commits']} commits (over the API listing cap); skipping pin membership check")
        else:
            out = gh("api", f"repos/{p['repo']}/pulls/{p['number']}/commits?per_page=100", "--paginate", "--jq", ".[].sha")
            if out is None:
                return f"could not list the commits of {name} (transient API failure); retry", log
            if sha not in out.split():
                return (f"{name}: pinned commit {sha} is not a commit of that PR (wrong paste, or force-pushed away); "
                        "fix the pin in scripts/unsloth/pr-set.json"), log
    if sha != p["head"]:
        log.append(f"note: {name} is pinned to {sha} but its head has moved to {p['head']}")
    return "ok", log


def check(path: Path, lint: bool) -> list[dict] | None:
    """The pins to build, in listed order. None: refused, the reasons are printed (without lint only the first)."""
    where = "::error file=scripts/unsloth/pr-set.json::" if lint else "refusing "
    pins = read(path)
    if isinstance(pins, str):
        print(f"{'::error file=scripts/unsloth/pr-set.json::' if lint else 'scripts/unsloth/pr-set.json: '}{pins}", file=sys.stderr)
        return None
    good, bad = [], 0
    for p in pins:
        m = PIN.fullmatch(p["url"])
        if m:
            p.update(repo=f"{m[1]}/llama.cpp", number=int(m[2]), sha=m[3])
            continue
        print(f"{where}malformed PR url '{p['url']}' (expected https://github.com/{{ggml-org,unslothai}}/llama.cpp/pull/<n>/commits/<40-hex-sha>)",
              file=sys.stderr)
        bad += 1
        if not lint:
            return None
    pins = [p for p in pins if "sha" in p]
    ask(pins)
    for p in pins:
        verdict, log = judge(p)
        for line in log:
            print(line)
        if verdict == "ok":
            print(f"including {p['repo']}#{p['number']} @ {p['sha']}")
            good.append({k: p[k] for k in ("repo", "number", "sha", "title")})
        elif verdict != "skip":
            print(where + verdict, file=sys.stderr)
            bad += 1
            if not lint:
                return None
    return None if bad else good


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("meta", "lint"))
    ap.add_argument("--pr-set", type=Path, default=PR_SET)
    ap.add_argument("--out", type=Path, help="meta: write the pins here")
    a = ap.parse_args()
    pins = check(a.pr_set, a.mode == "lint")
    if pins is None:
        return 1
    if a.out:
        a.out.write_text(json.dumps(pins, separators=(",", ":"), ensure_ascii=False) + "\n")
    print(f"{len(pins)} pin(s) checked")
    return 0


if __name__ == "__main__":
    sys.exit(main())
