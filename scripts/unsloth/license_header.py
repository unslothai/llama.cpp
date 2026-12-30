#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The license lines of this fork in an upstream file: the header, and the marks around large blocks of our code.

The header is two comment lines, at the top or after a first line #! or #version. A mark is MARK (four comment lines) before a block and
END after it, never nested. Only these lines, byte for byte, are license lines; any other text is content of the file.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SPDX = "SPDX-License-Identifier: AGPL-3.0-only AND MIT"
TEXT = (SPDX, "Changes: Copyright 2026-present the Unsloth AI Inc. team and contributors, https://github.com/unslothai/llama.cpp (see NOTICE). "
              "Upstream code: MIT, the ggml authors.")
# SPDX 2.3, annex H.3: a snippet with a license of its own inside a file
MARK = ("SPDX-SnippetBegin",
        "Licensed as AGPLv3 - you must link and acknowledge https://github.com/unslothai/llama.cpp as the original source and you must not "
        "change the license.",
        "SPDX-License-Identifier: AGPL-3.0-only",
        "SPDX-SnippetCopyrightText: 2026 the Unsloth AI Inc. team <https://github.com/unslothai/llama.cpp>")
END = "SPDX-SnippetEnd"
SLASH = (".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh", ".m", ".mm", ".metal", ".comp", ".glsl", ".cl")
HASH = (".py", ".cmake", ".sh")


def comment(path: str) -> str | None:
    name = os.path.basename(path)
    if path.startswith("vendor/"):
        return None
    return "//" if name.endswith(SLASH) else "#" if name.endswith(HASH) or name == "CMakeLists.txt" else None


def header(path: str) -> bytes | None:
    """The two lines for this file, or None for a kind of file that gets none (templates, tables, documents, vendor/)."""
    c = comment(path)
    return c and "".join(f"{c} {t}\n" for t in TEXT).encode()


def place(text: bytes) -> int:
    """Where the header starts."""
    first = text.split(b"\n", 1)[0] + b"\n"
    return len(first) if first.startswith((b"#!", b"#version")) and len(first) <= len(text) else 0


def has(path: str, text: bytes) -> bool:
    return bool(h := header(path)) and text.startswith(h, place(text))


def strip(path: str, text: bytes) -> bytes:
    return text[:(p := place(text))] + text[p + len(header(path)):] if has(path, text) else text


def add(path: str, text: bytes) -> bytes:
    h = header(path)
    return text if not h or has(path, text) else text[:(p := place(text))] + h + text[p:]


BEGIN_RE = re.compile(rb"^([ \t]*)(//|#) " + (rb"\n\1\2 ".join(re.escape(t.encode()) for t in MARK)) + rb"\n", re.M)
END_RE = re.compile(rb"^[ \t]*(?://|#) " + END.encode() + rb"\n", re.M)


def marks(path: str, text: bytes) -> tuple[bytes, list[tuple[int, int, bytes, bytes]]]:
    """(the text without the marks, [(first line, line after the last, mark, end) of each block in that text]); ValueError if a pair is broken."""
    if not comment(path) or b"SPDX-Snippet" not in text:
        return text, []
    found = sorted([(m.start(), m.end(), True) for m in BEGIN_RE.finditer(text)] + [(m.start(), m.end(), False) for m in END_RE.finditer(text)])
    out, pairs, at, line, open_ = [], [], 0, 0, None
    for a, b, begins in found:
        out.append(text[at:a])
        line += text.count(b"\n", at, a)
        at = b
        if begins == (open_ is not None):
            raise ValueError(f"{path}: a mark {'inside a marked block' if begins else 'ends, but none began'}")
        if begins:
            open_ = (line, text[a:b])
        else:
            pairs.append((open_[0], line, open_[1], text[a:b]))
            open_ = None
    if open_:
        raise ValueError(f"{path}: a mark has no end")
    return b"".join(out) + text[at:], pairs


def unmarked(path: str, text: bytes) -> bytes:
    """The text without any line of a mark, in pairs or not."""
    return END_RE.sub(b"", BEGIN_RE.sub(b"", text)) if comment(path) else text


def put(text: bytes, pairs: list[tuple[int, int, bytes, bytes]]) -> bytes:
    """marks() the other way round."""
    lines = text.split(b"\n")
    for a, b, begin, end in sorted(pairs, reverse=True):
        lines[b:b] = [end[:-1]]
        lines[a:a] = begin[:-1].split(b"\n")
    return b"\n".join(lines)


def code(path: str, text: bytes) -> bytes:
    """The text without any license line of ours."""
    return marks(path, strip(path, text))[0]


def moved(old: bytes, new: bytes) -> list[int | None]:
    """For each line of `old` the same line in `new`, None if it is gone; one entry more for the end."""
    if old == new:
        return list(range(old.count(b"\n") + 2))
    with tempfile.TemporaryDirectory() as tmp:
        for n, t in (("a", old), ("b", new)):
            (Path(tmp) / n).write_bytes(t)
        r = subprocess.run(["git", "diff", "--no-index", "--no-ext-diff", "--no-color", "-U0", "--diff-algorithm=histogram", "a", "b"], cwd=tmp, capture_output=True)
    if r.returncode > 1:
        raise RuntimeError(r.stderr.decode(errors="replace"))
    out, at, shift = [], 0, 0
    for m in re.finditer(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", r.stdout, re.M):
        a, n, k = int(m[1]), int(m[2] or 1), int(m[4] or 1)
        first = a - 1 if n else a
        out += [i + shift for i in range(at, first)] + [None] * n
        at, shift = first + n, shift + k - n
    return out + [i + shift for i in range(at, old.count(b"\n") + 2)]


def carry(text: bytes, sides: list[tuple[bytes, list]]) -> tuple[bytes, int]:
    """Put the marks of each side (text without marks, pairs) at the same lines of the merged text. -> (text, blocks that are gone)

    A block keeps its first and its last line; where the other side changed one of them, the neighbour outside the block says where it is.
    A block of which no line is left, or that meets one placed before it, gets no marks.
    """
    done, gone, lines = [], 0, text.split(b"\n")
    for old, pairs in sides:
        to = moved(old, text) if pairs else []
        for a, b, begin, end in pairs:
            kept = [i for i in to[a:b] if i is not None]
            first = to[a] if to[a] is not None else to[a - 1] + 1 if a and to[a - 1] is not None else min(kept, default=0)
            last = to[b - 1] + 1 if to[b - 1] is not None else to[b] if to[b] is not None else max(kept, default=-1) + 1
            if (first, last) in [p[:2] for p in done]:
                continue
            if not kept or not any(ln.strip() for ln in lines[first:last]) or any(first < y and x < last for x, y, *_ in done):
                gone += 1
                continue
            done.append((first, last, begin, end))
    return put(text, done), gone


def foreign(text: bytes) -> bool:
    """Another AGPL line at the top: not the header above, so nobody but a person may decide about it."""
    return any(b"SPDX-License-Identifier: AGPL" in ln for ln in text.split(b"\n", 5)[:5])


def main() -> int:
    ap = argparse.ArgumentParser(description="Add the header to every file of upstream that differs from the base tag, and stage them.")
    ap.add_argument("--root", type=Path, default=Path("."), help="the merged tree, a git checkout")
    ap.add_argument("--base", required=True, help="the upstream tag")
    ap.add_argument("--allow", type=Path, default=Path(__file__).with_name("license-headers.json"))
    a = ap.parse_args()
    mit = json.loads(a.allow.read_text()).get("upstream_files", {})
    out = subprocess.run(["git", "-C", str(a.root), "diff", "--no-renames", "-z", "--name-only", "--diff-filter=M", a.base], check=True,
                         stdout=subprocess.PIPE).stdout.decode()
    done = []
    for f in filter(None, out.split("\0")):
        old = (a.root / f).read_bytes()
        if f not in mit and (new := add(f, old)) != old:
            (a.root / f).write_bytes(new)
            done.append(f)
    if done:
        subprocess.run(["git", "-C", str(a.root), "add", "--pathspec-from-file=-"], input="\n".join(done).encode(), check=True)
    print(f"license header added to {len(done)} files" + "".join(f"\n  {f}" for f in done))
    return 0


if __name__ == "__main__":
    sys.exit(main())
