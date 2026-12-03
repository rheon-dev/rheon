"""The scripts CI runs on Windows print non-ASCII text whatever the
console's encoding.

Release 2.1.0's first run failed its Windows comparison with the last
release on its report, not on what it reported: `compare_release.py`
printed a CHANGELOG reason holding ``λ`` to a console whose encoding,
cp1252, has no ``λ``, and ``print`` raised ``UnicodeEncodeError``. Each
script here runs its own entry point under ``PYTHONIOENCODING=cp1252``,
which poses as that console on any platform, with the work it prints stubbed
out, so the test reaches the printer and nothing else (task 585)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

TIER = "essential"

REPO = Path(__file__).resolve().parents[1]
TEXT = "λ ≥ 0 — σ²"

_LOAD = f"""
import importlib.util, sys
SCRIPTS = {str(REPO / "scripts")!r}
def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS + "/" + name + ".py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m
TEXT = {TEXT!r}
"""


def _run(code: str, stdin: str = "") -> subprocess.CompletedProcess[bytes]:
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    env.pop("PYTHONUTF8", None)
    return subprocess.run(
        [sys.executable, "-c", _LOAD + code],
        input=stdin.encode("ascii"),
        capture_output=True,
        env=env,
        cwd=REPO,
        timeout=120,
    )


def _shows(res: subprocess.CompletedProcess[bytes]) -> None:
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")
    assert TEXT in res.stdout.decode("utf-8"), res.stdout


def test_the_premise_a_plain_print_fails_under_cp1252():
    """Without the scripts' fix the same print fails, so the tests below
    pose as the console that failed."""
    res = _run("print(TEXT)")
    assert res.returncode != 0
    assert b"UnicodeEncodeError" in res.stderr


def test_compare_release_prints_a_report_quoting_non_ascii():
    res = _run(
        """
import polars as pl
m = load("compare_release")
m.CACHE = __import__("pathlib").Path(__import__("tempfile").mkdtemp())
m.released_python = lambda version: None
m.probe = lambda python, tag: (pl.DataFrame(), {})
def compare(version, old, old_meta, new, new_meta, out, declared, errors):
    out.append("CHANGELOG.md:1: " + TEXT)
    return 0
m.compare = compare
sys.argv = ["compare_release.py", "--against", "2.0.0"]
sys.exit(m.main())
"""
    )
    _shows(res)


def test_oracles_prints_a_report_quoting_non_ascii():
    res = _run(
        """
m = load("oracles")
def check(args):
    print(TEXT)
    return 0
m._cmd_check = check
sys.exit(m.main(["check", "records.jsonl"]))
"""
    )
    _shows(res)


def test_cpu_paths_prints_a_path_holding_non_ascii():
    artifact = (
        '{"reason": "compiler-artifact", "executable": "/t/\\u03bb \\u2265 0 \\u2014 '
        '\\u03c3\\u00b2", "target": {"kind": ["lib"]}}\n'
    )
    res = _run(
        """
m = load("cpu_paths")
sys.exit(m.main(["lib-tests"]))
""",
        stdin=artifact,
    )
    _shows(res)
    assert b"\r" not in res.stdout, "a line a step appends to $GITHUB_ENV ends in \\n alone"
