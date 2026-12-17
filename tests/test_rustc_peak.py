"""The release's macOS memory guard (``scripts/rustc_peak.sh`` and
``scripts/rustc_peak_report.py``): the wrapper records a compile's peak
memory, and the report fails a build that comes within a margin of the
machine's memory."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

TIER = "essential"

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "rustc_peak_report", REPO / "scripts" / "rustc_peak_report.py"
)
assert _spec and _spec.loader
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)

GB = 10**9


def _log(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "peaks.log"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_the_report_passes_below_the_margin_and_names_the_largest(tmp_path, capsys):
    log = _log(tmp_path, f"small 3 {GB}", f"_rheon 200 {8 * GB}", f"_rheon 150 {5 * GB}")
    assert report.main([str(log), "--memory-bytes", str(14 * 1024**3)]) == 0
    out = capsys.readouterr().out
    assert "| _rheon | 8.00 | 200 |" in out  # the worst compile of the crate
    assert out.index("_rheon") < out.index("small")
    assert "within the limit" in out


def test_the_report_fails_within_the_margin_of_the_memory(tmp_path, capsys):
    log = _log(tmp_path, f"_rheon 200 {8_640_000_000}")
    # 7 GiB runner: 8.64 GB is over it outright; a 10 GiB one leaves under 2 GiB of room.
    assert report.main([str(log), "--memory-bytes", str(7 * 1024**3)]) == 1
    assert report.main([str(log), "--memory-bytes", str(10 * 1024**3)]) == 1
    assert report.main([str(log), "--memory-bytes", str(14 * 1024**3)]) == 0
    assert report.main([str(log), "--memory-bytes", str(7 * 1024**3), "--warn-only"]) == 0
    assert "OVER the limit" in capsys.readouterr().out


def test_the_report_refuses_a_missing_or_empty_log(tmp_path):
    assert report.main([str(tmp_path / "none.log"), "--memory-bytes", str(GB)]) == 2
    assert report.main([str(_log(tmp_path, "")), "--memory-bytes", str(GB)]) == 2


@pytest.mark.skipif(sys.platform != "darwin", reason="/usr/bin/time -l is BSD's")
def test_the_wrapper_records_a_compile_and_passes_everything_else_through(tmp_path):
    fake = tmp_path / "rustc"
    fake.write_text('#!/bin/bash\necho "warning: seen" >&2\necho out\nexit 3\n', encoding="utf-8")
    fake.chmod(0o755)
    wrapper = REPO / "scripts" / "rustc_peak.sh"
    log = tmp_path / "log"
    env = {"RUSTC_PEAK_LOG": str(log), "PATH": "/usr/bin:/bin"}
    run = subprocess.run(
        [str(wrapper), str(fake), "--crate-name", "foo", "x.rs"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert run.returncode == 3 and run.stdout == "out\n"
    assert "warning: seen" in run.stderr and "maximum resident" not in run.stderr
    crate, seconds, peak = log.read_text(encoding="utf-8").split()
    assert crate == "foo" and int(seconds) >= 0 and int(peak) > 0
    # A query is not a compile: run as it is, nothing recorded.
    log.unlink()
    query = subprocess.run(
        [str(wrapper), str(fake), "-vV"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert query.returncode == 3 and not log.exists()
