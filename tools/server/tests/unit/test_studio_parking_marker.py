# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Studio reads one error text in the server binary to decide whether parking (--preempt-ram) is on by default.
# Do not reword it: builds with the parking fixes say NEW. Studio releases from 2026-12-21 on park when they find OLD, so OLD
# must not come back, else a llama.cpp update alone switches parking on in a Studio that does not know the fixed builds.
# No server and no model needed: this test only reads the sources, so it never skips.
from pathlib import Path

NEW = "recurrent state rows in parallel; this server keeps"
OLD = "recurrent state rows at once, but this server keeps"
# Hybrid models park only on builds that say this: before it, a saved chat was loaded without a free recurrent state row, and the server stood still.
ROW = "no recurrent state row is free: the saved chat is loaded when the request starts"

_ROOT = Path(__file__).resolve().parents[4]


def _sources():
    for top in ("src", "common", "tools"):
        for path in (_ROOT / top).rglob("*"):
            if path.suffix in (".c", ".cc", ".cpp", ".h", ".hpp") and path.is_file():
                yield path, path.read_text(encoding="utf-8", errors="replace")


def test_the_refusal_keeps_the_text_studio_reads():
    server = _ROOT / "tools" / "server" / "server-context.cpp"
    code = [line for line in server.read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("//")]
    # in one piece, inside a string literal of the refusal
    assert sum(NEW in line and '"n_cmpl = %d' in line for line in code) == 1


def test_the_text_that_lets_hybrid_models_park_stays():
    server = _ROOT / "tools" / "server" / "server-context.cpp"
    code = [line for line in server.read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("//")]
    assert sum('"' + ROW in line for line in code) == 1


def test_the_text_older_studio_releases_look_for_stays_gone():
    found = [str(path.relative_to(_ROOT)) for path, text in _sources() if OLD in text]
    assert found == []
