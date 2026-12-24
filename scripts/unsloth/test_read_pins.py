#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Tests for read_pins.py. Run: python3 scripts/unsloth/test_read_pins.py

A small `gh` stands in for GitHub: GraphQL and REST answer from the same table, and every call is counted.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "read_pins.py"
FAILS = []
sha = lambda c: c * 40
U = "https://github.com/{}/llama.cpp/pull/{}/commits/{}"

GH = '''#!/usr/bin/env python3
import json, os, re, sys
db = json.load(open(os.environ["FAKE_DB"])); a = sys.argv[1:]
open(os.environ["FAKE_DB"] + ".log", "a").write(a[1] + "\\n")
if db.get("down"): print("gh: HTTP 502", file=sys.stderr); sys.exit(1)
if a[1] == "graphql":
    if db.get("no_graphql"): print("gh: HTTP 502", file=sys.stderr); sys.exit(1)
    out, bad = {}, False
    for alias, owner, n in re.findall(r'(p\\d+):repository\\(owner:"([\\w-]+)",name:"llama.cpp"\\)\\{pullRequest\\(number:(\\d+)\\)', a[3]):
        p = db["prs"].get(owner + "/" + n)
        if not p or p.get("hidden"): out[alias] = {"pullRequest": None}; bad = True; continue
        out[alias] = {"pullRequest": {"title": p["title"], "state": p["state"], "mergedAt": p.get("merged"), "headRefOid": p["commits"][-1],
                      "commits": {"totalCount": len(p["commits"]), "nodes": [{"commit": {"oid": c}} for c in p["commits"][-100:]]}}}
    print(json.dumps({"data": out}, separators=(",", ":")))
    if bad: print("gh: Could not resolve to a PullRequest", file=sys.stderr)
    sys.exit(bad)
m = re.match(r"repos/([\\w-]+)/llama.cpp/pulls/(\\d+)(/commits)?", a[1]); p = db["prs"].get(m[1] + "/" + m[2])
if not p: print("gh: Not Found (HTTP 404)", file=sys.stderr); sys.exit(1)
if m[3]: print("\\n".join(p["commits"]))
else: print(json.dumps({"title": p["title"], "state": "open" if p["state"] == "OPEN" else "closed", "merged_at": p.get("merged"),
                        "head": {"sha": p["commits"][-1]}, "commits": len(p["commits"])}))
'''


def check(name, cond, extra=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  :: {extra}" if extra and not cond else ""))
    if not cond:
        FAILS.append(name)


def run(mode, pins, prs, **db):
    d = Path(tempfile.mkdtemp(prefix="rp_"))
    (d / "gh").write_text(GH)
    (d / "gh").chmod(0o755)
    (d / "db").write_text(json.dumps({"prs": prs, **db}))
    (d / "set.json").write_text(json.dumps({"prs": pins}))
    r = subprocess.run([sys.executable, str(SCRIPT), mode, "--pr-set", str(d / "set.json"), "--out", str(d / "out.json")],
                       capture_output=True, text=True,
                       env={**os.environ, "PATH": f"{d}:{os.environ['PATH']}", "FAKE_DB": str(d / "db"), "NET_RETRY_SLEEP": "0"})
    out = json.loads((d / "out.json").read_text()) if (d / "out.json").exists() else None
    calls = (d / "db.log").read_text().split() if (d / "db.log").exists() else []
    return r.returncode, out, r.stdout + r.stderr, calls


def main():
    one = {"title": 'a "quoted" title $(x)', "state": "OPEN", "commits": [sha("a"), sha("b")]}
    prs = {"unslothai/1": one, "ggml-org/2": {"title": "two", "state": "MERGED", "merged": "2026-01-01T00:00:00Z", "commits": [sha("c")]},
           "unslothai/3": {"title": "three", "state": "CLOSED", "commits": [sha("d")]}}
    pins = [U.format("unslothai", 1, sha("b")), U.format("ggml-org", 2, sha("c")), {"url": U.format("unslothai", 3, sha("d"))}]
    rc, out, log, calls = run("meta", pins, prs)
    check("listed order, fields and titles", rc == 0 and out == [
        {"repo": "unslothai/llama.cpp", "number": 1, "sha": sha("b"), "title": one["title"]},
        {"repo": "ggml-org/llama.cpp", "number": 2, "sha": sha("c"), "title": "two"},
        {"repo": "unslothai/llama.cpp", "number": 3, "sha": sha("d"), "title": "three"}], log)
    check("one request for all of them", calls == ["graphql"], calls)
    check("a merged and a declined pin stay in, with a warning each", "merged upstream at 2026-01-01" in log and "is closed without being merged" in log, log)

    rc, out, log, _ = run("meta", [pins[0], {"url": pins[2]["url"], "required": False}], prs)
    check("an optional pin that is not open is left out", rc == 0 and [p["number"] for p in out] == [1] and "skipping optional pin" in log, log)

    rc, out, log, calls = run("meta", [U.format("unslothai", 1, sha("a"))], prs)
    check("a pin behind its head is accepted and noted", rc == 0 and "its head has moved to " + sha("b") in log, log)
    rc, out, log, _ = run("meta", [pins[1], U.format("unslothai", 1, sha("e"))], prs)
    check("a commit of another PR is refused", rc == 1 and out is None and "unslothai/llama.cpp#1: pinned commit" in log, log)
    rc, out, log, calls = run("meta", [pins[0], U.format("unslothai", 9, sha("e"))], prs)
    check("a PR that does not exist is refused by name", rc == 1 and "unslothai/llama.cpp#9 (nonexistent" in log, log)
    check("and asked for over REST once, without retries", calls == ["graphql", "repos/unslothai/llama.cpp/pulls/9"], calls)

    long = {"title": "long", "state": "OPEN", "commits": [f"{i:040x}" for i in range(1, 181)]}
    rc, out, log, calls = run("meta", [U.format("unslothai", 4, f"{1:040x}")], {"unslothai/4": long})
    check("an old commit of a long PR is found over REST", rc == 0 and len(calls) == 2, log)
    rc, out, log, calls = run("meta", [U.format("unslothai", 4, sha("e"))], {"unslothai/4": {**long, "commits": [f"{i:040x}" for i in range(1, 300)]}})
    check("over 250 commits the check is skipped and said so", rc == 0 and "skipping pin membership check" in log, log)
    rc, out, log, calls = run("meta", pins, {k: {**p, "hidden": True} for k, p in prs.items()})
    check("REST answers when GraphQL does not", rc == 0 and len(out) == 3, log)
    rc, out, log, calls = run("meta", pins, prs, down=True)
    check("GitHub down: refused after the retries", rc == 1 and calls.count("graphql") == 4 and "transient API failure" in log, log)

    rc, rest, log, calls = run("meta", pins, prs, no_graphql=True)
    check("GraphQL down: REST gives the same list", rc == 0 and rest == run("meta", pins, prs)[1] and calls.count("graphql") == 4, log)
    rc, part, log, calls = run("meta", pins, {k: {**p, "hidden": k == "ggml-org/2"} for k, p in prs.items()})
    check("a pin GraphQL leaves out is asked for over REST", part == rest and calls == ["graphql", "repos/ggml-org/llama.cpp/pulls/2"], calls)
    many = {f"unslothai/{i}": {"title": str(i), "state": "OPEN", "commits": [f"{i:040x}"]} for i in range(1, 121)}
    rc, out, log, calls = run("meta", [U.format("unslothai", i, f"{i:040x}") for i in range(1, 121)], many, no_graphql=True)
    check("and the retry waits are paid once, not per query", rc == 0 and len(out) == 120 and calls.count("graphql") == 4, calls)

    for bad in ("https://github.com/evil/llama.cpp/pull/1/commits/" + sha("a"), U.format("unslothai", 1, "abc"), pins[0] + "\n", pins[0] + "?x"):
        rc, out, log, calls = run("meta", [bad], prs)
        check(f"malformed url refused: {bad[:60]!r}", rc == 1 and "malformed PR url" in log and not calls, log)
    rc, out, log, _ = run("meta", [{"url": pins[0], "required": "no"}], prs)
    check("wrong schema refused", rc == 1 and "must be an array" in log, log)
    rc, out, log, _ = run("lint", ["x", U.format("unslothai", 1, sha("e")), U.format("unslothai", 9, sha("e")), pins[0]], prs)
    check("lint reports every bad entry", rc == 1 and log.count("::error file=") == 3 and "including unslothai/llama.cpp#1" in log, log)
    many = {f"unslothai/{i}": {"title": str(i), "state": "OPEN", "commits": [f"{i:040x}"]} for i in range(1, 121)}
    rc, out, log, calls = run("meta", [U.format("unslothai", i, f"{i:040x}") for i in range(1, 121)], many)
    check("120 pins: 3 requests, order kept", rc == 0 and calls == ["graphql"] * 3 and [p["number"] for p in out] == list(range(1, 121)), calls)

    print(f"\n{len(FAILS)} failure(s)" if FAILS else "\nall read_pins tests passed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
