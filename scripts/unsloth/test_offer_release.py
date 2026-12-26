#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import tarfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import yaml

HERE = Path(__file__).resolve().parent
WF = HERE.parents[1] / ".github" / "workflows"
sys.path.insert(0, str(HERE))
import offer_release as offer  # noqa: E402

OLD, NEW = "b13656-mix-852f67f", "b13656-mix-ba33964"
TREE_OLD, TREE_NEW = "2" * 40, "b" * 40
LIBS = {
    "linux": ["libggml.so.1"],
    "macos": ["libggml.1.dylib"],
    "windows": ["ggml.dll"],
}


def archive(name: str, libs: list[str]) -> bytes:
    out = io.BytesIO()
    if name.endswith(".zip"):
        with zipfile.ZipFile(out, "w") as z:
            for lib in libs:
                z.writestr(f"build/{lib}", b"x")
    else:
        with tarfile.open(fileobj=out, mode="w:gz") as t:
            for lib in libs:
                t.addfile(tarfile.TarInfo(f"./{lib}"))
    return out.getvalue()


class Pages:
    def __init__(self) -> None:
        self.lists: dict[str, list[dict]] = {offer.LLAMA_REPO: [], offer.WHISPER_REPO: []}
        self.assets: dict[tuple[str, str, str], bytes] = {}
        self.edits: list[tuple] = []
        self.tokens: list[str | None] = []
        self.refuse: set[str] = set()
        self.on_download = lambda: None

    def add(self, repo, tag, at, names, *, draft=False, prerelease=False, body=""):
        self.lists[repo].append(
            {
                "tag_name": tag,
                "draft": draft,
                "prerelease": prerelease,
                "published_at": at,
                "body": body,
                "assets": [{"name": n, "state": "uploaded"} for n in names],
            }
        )

    def llama(self, tag, tree, at, *, libs=LIBS, **kw):
        names = [
            offer.CPU_ASSETS[os_].format(tag=tag, arch=arch) for os_, arch in offer.PLATFORMS
        ]
        self.add(offer.LLAMA_REPO, tag, at, names, **kw)
        manifest = {"artifacts": [{"asset_name": n} for n in names]}
        manifest |= {"ggml_tree": tree} if tree else {}
        self.assets[offer.LLAMA_REPO, tag, offer.LLAMA_MANIFEST] = json.dumps(manifest).encode()
        for (os_, _), name in zip(offer.PLATFORMS, names):
            self.assets[offer.LLAMA_REPO, tag, name] = archive(name, libs[os_])

    def whisper(self, tag, llama_tag, tree, at, *, platforms=offer.PLATFORMS, **kw):
        arts = [
            {
                "asset": f"whisper-{tag}-{os_}-{arch}-slim",
                "os": os_,
                "arch": arch,
                "install_kind": "slim",
                "requires_llama_tag": llama_tag,
                "requires_ggml_tree": tree,
                "requires_ggml_sonames": LIBS[os_],
            }
            for os_, arch in platforms
        ]
        self.add(offer.WHISPER_REPO, tag, at, [a["asset"] for a in arts], **kw)
        body = json.dumps({"artifacts": arts}).encode()
        self.assets[offer.WHISPER_REPO, tag, offer.WHISPER_MANIFEST] = body

    def gh(self, *args, token=None):
        if args[0] == "api":
            repo = re.fullmatch(r"repos/(.+)/releases\?per_page=30", args[1]).group(1)
            return json.dumps(self.lists[repo]).encode()
        if args[:2] == ("release", "download"):
            _, _, tag, _, repo, _, name, _, _ = args
            self.on_download()
            return self.assets[repo, tag, name]
        assert args[:2] == ("release", "edit"), args
        self.edits.append(args[2:])
        self.tokens.append(token)
        if args[4] in self.refuse:
            raise RuntimeError(f"gh release edit {args[2]} failed: HTTP 403")
        for r in self.lists[args[4]]:
            if r["tag_name"] == args[2]:
                r["prerelease"] = "--prerelease" in args
        return b""


class OfferTest(unittest.TestCase):
    def setUp(self):
        self.p = Pages()
        self.p.llama(OLD, TREE_OLD, "2026-12-24T09:04:08Z")
        self.p.whisper("v1.9.6-unsloth.21", OLD, TREE_OLD, "2026-12-24T10:35:08Z")
        self.naps = 0
        self.on_nap = lambda: None

    def go(self, wait=0.0, hold="", token="whisper-token", **kw):
        def nap(_):
            self.naps += 1
            self.on_nap()

        kw = {"force": False, "dry_run": False, **kw}
        clock = mock.Mock(sleep=nap, monotonic=lambda: self.naps * 30.0)
        env = {"RELEASE_HOLD": hold, "WHISPER_TOKEN": token}
        with (
            mock.patch.object(offer, "gh", self.p.gh),
            mock.patch.object(offer, "time", clock),
            mock.patch.dict(offer.os.environ, env),
        ):
            return offer.run(wait, 30, **kw)

    OFFERED = [(NEW, "--repo", offer.LLAMA_REPO, "--prerelease=false", "--latest")]

    def hold(self, tree=TREE_NEW, **kw):
        self.p.llama(NEW, tree, "2026-12-24T14:30:00Z", prerelease=True, **kw)

    def test_nothing_held(self):
        self.assertEqual(self.go(), 0)
        self.assertEqual(self.p.edits, [])

    def test_held_without_a_partner(self):
        self.hold()
        self.assertEqual(self.go(wait=5), 1)
        self.assertEqual(self.p.edits, [])

    def test_offered_when_the_partner_arrives(self):
        self.hold()

        def publish():
            if self.naps == 3:
                self.p.whisper("v1.9.6-unsloth.22", NEW, TREE_NEW, "2026-12-24T15:00:00Z")

        self.on_nap = publish
        self.assertEqual(self.go(wait=60), 0)
        self.assertEqual((self.p.edits, self.naps), (self.OFFERED, 3))

    def test_partner_must_cover_every_platform(self):
        self.hold()
        some = offer.PLATFORMS - {("windows", "arm64")}
        self.p.whisper("v1-unsloth.22", NEW, TREE_NEW, "2026-12-24T15:00:00Z", platforms=some)
        self.assertEqual(self.go(), 1)
        self.assertEqual(self.p.edits, [])

    def test_a_draft_partner_does_not_count(self):
        self.hold()
        self.p.whisper("w", NEW, TREE_NEW, "2026-12-24T15:00:00Z", draft=True)
        self.assertEqual(self.go(), 1)

    def test_both_marks_come_off_whisper_first(self):
        self.hold()
        self.p.whisper("w22", NEW, TREE_NEW, "2026-12-24T15:00:00Z", prerelease=True)
        self.assertEqual(self.go(), 0)
        whisper = ("w22", "--repo", offer.WHISPER_REPO, "--prerelease=false", "--latest")
        self.assertEqual(self.p.edits, [whisper, *self.OFFERED])
        self.assertEqual(self.p.tokens, ["whisper-token", None])

    def test_held_on_purpose_stays_quiet_until_released(self):
        partner = ("w22", NEW, TREE_NEW, "2026-12-24T15:00:00Z")
        for how in ("notes", "variable"):
            with self.subTest(how):
                self.setUp()
                notes = "Prebuild for b13656.\r\n\r\nHold: Strix Halo timing\r\nMore."
                self.hold(body=notes if how == "notes" else "Prebuild. We hold: nothing here.")
                self.p.whisper(*partner, prerelease=True)
                hold = "Strix Halo timing" if how == "variable" else ""
                with mock.patch("builtins.print") as printed:
                    self.assertEqual(self.go(hold=hold), 0)
                    self.assertEqual(self.go(hold=hold, force=True), 0)
                self.assertIn("Strix Halo timing", printed.call_args.args[0])
                self.assertEqual(self.p.edits, [])
                self.p.lists[offer.LLAMA_REPO][-1]["body"] = "Prebuild for b13656."
                self.assertEqual(self.go(), 0)
                self.assertEqual(len(self.p.edits), 2)

    def test_a_release_taken_back_is_not_offered_again(self):
        self.hold(tree=TREE_OLD)
        self.assertEqual(self.go(), 0)
        self.assertEqual(self.p.edits, self.OFFERED)
        self.p.edits.clear()
        notes = "**Known problem.**\n\nwithdrawn: pictures are read wrongly\n"
        self.p.lists[offer.LLAMA_REPO][-1].update(prerelease=True, body=notes)
        self.assertEqual((self.go(), self.go(force=True)), (0, 0))
        self.assertEqual(self.p.edits, [])

    def test_a_whisper_release_taken_back_is_not_offered_again(self):
        for word in ("hold", "withdrawn"):
            with self.subTest(word):
                self.setUp()
                at = "2026-12-24T15:00:00Z"
                self.p.whisper("w22", OLD, TREE_OLD, at, prerelease=True, body=f"{word}: crashes")
                self.assertEqual((self.go(), self.p.edits), (0, []))
                # The release before it pairs with the next llama.cpp release.
                self.hold(tree=TREE_OLD)
                self.assertEqual((self.go(), self.p.edits), (0, self.OFFERED))

    def test_a_new_llama_waits_while_its_whisper_partner_is_held(self):
        self.hold()
        at = "2026-12-24T15:00:00Z"
        self.p.whisper("w22", NEW, TREE_NEW, at, prerelease=True, body="hold: tests")
        self.assertEqual((self.go(), self.p.edits), (1, []))
        self.p.lists[offer.WHISPER_REPO][-1]["body"] = ""
        self.assertEqual((self.go(), len(self.p.edits)), (0, 2))

    def test_a_hold_set_while_waiting_ends_the_wait(self):
        self.hold()

        def edit():
            self.p.lists[offer.LLAMA_REPO][-1]["body"] = "hold:"

        self.on_nap = edit
        self.assertEqual((self.go(wait=60), self.naps), (0, 1))
        self.assertEqual(self.p.edits, [])

    def test_only_the_newest_whisper_counts(self):
        self.hold()
        self.p.whisper("w22", NEW, TREE_NEW, "2026-12-24T15:00:00Z")
        self.p.whisper("w23", OLD, TREE_OLD, "2026-12-24T16:00:00Z")
        self.assertEqual(self.go(), 1)

    def test_same_ggml_needs_no_new_whisper(self):
        self.hold(tree=TREE_OLD)
        self.assertEqual(self.go(), 0)
        self.assertEqual(self.p.edits, self.OFFERED)

    def test_same_ggml_with_a_renamed_library_waits(self):
        self.hold(tree=TREE_OLD, libs={**LIBS, "windows": ["ggml-2.dll"]})
        self.assertEqual(self.go(), 1)
        self.assertEqual(self.p.edits, [])

    def test_a_held_release_older_than_the_offered_one_is_dropped(self):
        self.p.llama("b13559-mix-1", TREE_NEW, "2026-12-23T00:00:00Z", prerelease=True)
        self.p.whisper("w22", "b13559-mix-1", TREE_NEW, "2026-12-24T15:00:00Z")
        self.assertEqual(self.go(), 0)
        self.assertEqual(self.p.edits, [])

    def test_a_newer_held_release_is_left_to_the_next_run(self):
        self.hold()
        newer = "b13700-mix-1234567"

        def publish():
            if self.naps == 1:
                self.p.llama(newer, "c" * 40, "2026-12-24T18:00:00Z", prerelease=True)
                self.p.whisper("w22", newer, "c" * 40, "2026-12-24T19:00:00Z")

        self.on_nap = publish
        self.assertEqual((self.go(wait=60), self.naps), (0, 1))
        self.assertEqual(self.p.edits, [])
        self.assertEqual(self.go(), 0)
        self.assertEqual([e[0] for e in self.p.edits], [newer])

    def test_latest_never_moves_back_when_a_newer_one_is_offered_during_the_check(self):
        self.hold(tree=TREE_OLD)

        def offered_by_hand():
            self.p.on_download = lambda: None
            self.p.llama("b13700-mix-1234567", TREE_OLD, "2026-12-24T18:00:00Z")

        self.p.on_download = offered_by_hand
        self.assertEqual(self.go(), 0)
        self.assertEqual(self.p.edits, [])

    def test_an_incomplete_release_is_refused(self):
        for force in (False, True):
            with self.subTest(force):
                self.setUp()
                self.hold(tree=TREE_OLD)
                self.p.lists[offer.LLAMA_REPO][-1]["assets"][0]["state"] = "starter"
                self.assertEqual(self.go(force=force), 1)
                self.assertEqual(self.p.edits, [])

    def test_an_incomplete_partner_does_not_count(self):
        self.hold()
        self.p.whisper("w22", NEW, TREE_NEW, "2026-12-24T15:00:00Z", prerelease=True)
        self.p.lists[offer.WHISPER_REPO][-1]["assets"].pop()
        self.assertEqual(self.go(), 1)
        self.assertEqual(self.p.edits, [])

    def test_a_foreign_prerelease_neither_blocks_nor_is_offered(self):
        self.hold(tree=TREE_OLD)
        self.p.llama("offer-test", TREE_OLD, "2026-12-24T18:00:00Z", prerelease=True)
        self.assertEqual(self.go(), 0)
        self.assertEqual(self.p.edits, self.OFFERED)

    def test_a_refused_whisper_token_changes_nothing(self):
        for token, tried in (("whisper-token", 1), ("", 0)):
            with self.subTest(token):
                self.setUp()
                self.hold()
                self.p.whisper("w22", NEW, TREE_NEW, "2026-12-24T15:00:00Z", prerelease=True)
                self.p.refuse = {offer.WHISPER_REPO}
                with self.assertRaises(RuntimeError):
                    self.go(token=token)
                self.assertEqual(len(self.p.edits), tried)
                self.assertTrue(all(r[-1]["prerelease"] for r in self.p.lists.values()))

    def test_whisper_is_put_back_when_llama_cannot_be_switched(self):
        self.hold()
        self.p.whisper("w22", NEW, TREE_NEW, "2026-12-24T15:00:00Z", prerelease=True)
        self.p.refuse = {offer.LLAMA_REPO}
        with self.assertRaises(RuntimeError):
            self.go()
        self.assertTrue(all(r[-1]["prerelease"] for r in self.p.lists.values()))
        self.p.refuse = set()
        self.assertEqual(self.go(), 0)
        self.assertFalse(any(r[-1]["prerelease"] for r in self.p.lists.values()))

    def test_a_partner_that_comes_after_a_forced_offer_loses_its_mark(self):
        self.hold()
        self.assertEqual(self.go(force=True), 0)
        self.p.whisper("w22", NEW, TREE_NEW, "2026-12-24T15:00:00Z", prerelease=True)
        self.p.edits.clear()
        self.assertEqual((self.go(hold="test"), self.go(dry_run=True), self.p.edits), (0, 0, []))
        self.assertEqual(self.go(), 0)
        whisper = ("w22", "--repo", offer.WHISPER_REPO, "--prerelease=false", "--latest")
        self.assertEqual(self.p.edits, [whisper])

    def test_a_late_partner_is_left_alone_when_the_pages_change_during_the_check(self):
        newer = ("b13700-mix-1234567", "c" * 40, "2026-12-24T18:00:00Z")
        changes = {
            "newer pair": lambda: (
                self.p.llama(*newer),
                self.p.whisper("w23", newer[0], newer[1], "2026-12-24T19:00:00Z"),
            ),
            "taken back": lambda: self.p.lists[offer.LLAMA_REPO][-1].update(prerelease=True),
            "held": lambda: self.p.lists[offer.LLAMA_REPO][-1].update(body="hold: test"),
            "whisper held": lambda: self.p.lists[offer.WHISPER_REPO][-1].update(body="hold: test"),
            "only whisper, held": lambda: self.p.lists.update(
                {offer.WHISPER_REPO: [{**self.p.lists[offer.WHISPER_REPO][-1], "body": "hold: x"}]}
            ),
        }
        for name, change in changes.items():
            with self.subTest(name):
                self.setUp()
                self.p.whisper("w22", OLD, TREE_OLD, "2026-12-24T15:00:00Z", prerelease=True)

                # The second download is the whisper.cpp manifest, after both pages were read.
                steps = iter([lambda: None, change])
                self.p.on_download = lambda steps=steps: next(steps)()
                self.assertEqual(self.go(), 0)
                self.assertEqual(self.p.edits, [])

    def test_a_partner_of_another_release_keeps_its_mark(self):
        self.p.whisper("w22", NEW, TREE_NEW, "2026-12-24T15:00:00Z", prerelease=True)
        self.assertEqual(self.go(), 0)
        self.assertEqual(self.p.edits, [])

    def test_no_tree_is_an_error_not_a_pass(self):
        self.hold(tree="")
        self.assertEqual(self.go(wait=60), 1)
        self.assertEqual(self.p.edits, [])

    def test_force_and_dry_run(self):
        self.hold()
        self.assertEqual(self.go(force=True, dry_run=True), 0)
        self.assertEqual(self.p.edits, [])
        self.assertEqual(self.go(force=True), 0)
        self.assertEqual(self.p.edits, self.OFFERED)


class WorkflowTest(unittest.TestCase):
    def test_the_release_becomes_public_as_a_prerelease(self):
        jobs = yaml.safe_load((WF / "unsloth-prebuilt.yml").read_text())["jobs"]
        run = next(s["run"] for s in jobs["assemble"]["steps"] if s.get("id") == "publish")
        public = [ln for ln in run.splitlines() if "--draft=false" in ln]
        self.assertEqual(len(public), 1)
        self.assertRegex(public[0], r"--prerelease$")
        self.assertRegex(run, r'gh release create "\$TAG" --repo "\$REPO" --draft --prerelease')

    def test_a_release_that_is_public_already_keeps_its_mark(self):
        jobs = yaml.safe_load((WF / "unsloth-prebuilt.yml").read_text())["jobs"]
        run = next(s["run"] for s in jobs["assemble"]["steps"] if s.get("id") == "publish")
        tail = run[run.index("# Reached only after") :]
        fake = 'gh_retry() { if [ "$2" = view ]; then echo "$DRAFT"; else echo "$*" >&2; fi; }\n'
        for draft, edits in (("true", 1), ("", 1), ("false", 0)):
            with self.subTest(draft):
                done = subprocess.run(
                    ["bash", "-euc", fake + tail],
                    env={"DRAFT": draft, "TAG": NEW, "REPO": "r"},
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual(done.stderr.count("--draft=false --prerelease"), edits)

    def test_the_offer_runs_after_the_release_workflow(self):
        doc = yaml.safe_load((WF / "unsloth-prebuilt-offer.yml").read_text())
        name = yaml.safe_load((WF / "unsloth-prebuilt.yml").read_text())["name"]
        # PyYAML reads the key `on` as True.
        self.assertEqual(doc[True]["workflow_run"]["workflows"], [name])
        self.assertIn("schedule", doc[True])


if __name__ == "__main__":
    unittest.main()
