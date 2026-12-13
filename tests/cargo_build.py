"""The binaries the tests build with cargo: one lock across processes, one
build at a time.

The gate and CI run pytest in several processes (pytest-xdist), and each is
a session of its own, so each builds what its tests run: the command line
(``conftest.py``'s ``rheon_cli``) and the examples ``root_black76``,
``ensemble_e1``, ``ensemble_stream``, ``pool_calibrator``, ``invert_rows`` and
``rheon_bank_driver``. Two hazards, one lock:

- After the caches were cleared, one process ran the executable while
  another's build replaced it, and the run failed with FileNotFoundError
  (2026-10-13). So each process copies the built file under the lock and
  runs its copy.
- On CI's Windows runner, with two xdist workers, rustc failed with "memory
  allocation of 5308432 bytes failed" building ``root_black76`` (CI on
  ecf36f0a4), while the two workers' interpreters held their memory. So CI
  builds every binary of ``BINARIES`` before the run (``python
  tests/cargo_build.py``, ci.yml's "build the test binaries"), and each
  fixture's build is then cargo's freshness check alone. Every build here
  takes the same lock, so no two run at once whatever cargo's own locks do.

Windows has no ``flock``; there a byte of the file is locked, polling, since
``msvcrt.locking`` gives up after ten seconds and a cold build takes minutes.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

#: The one lock every cargo build of the suite takes.
LOCK = REPO / "target" / ".rheon-test-build.lock"

#: Every binary a fixture builds: (package, name, is an example). CI builds
#: them all before pytest starts; `tests/test_ci_cost_policy.py` holds every
#: call of `built_executable` in the suite to this list.
BINARIES = (
    ("rheon-cli", "rheon", False),
    ("rheon-core", "root_black76", True),
    ("rheon-core", "ensemble_e1", True),
    ("rheon-core", "ensemble_stream", True),
    ("rheon-core", "pool_calibrator", True),
    ("rheon-polars", "invert_rows", True),
    ("rheon-bank", "rheon_bank_driver", True),
)


@contextlib.contextmanager
def build_lock(path: Path = LOCK) -> Iterator[None]:
    """An exclusive lock across processes: ``flock``, or Windows' ``msvcrt.locking``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        import msvcrt

        with open(path, "a+", encoding="utf-8") as f:
            f.seek(0)
            while True:
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.5)
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        with open(path, "w", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)


def _build(package: str, name: str, *, example: bool) -> subprocess.CompletedProcess[str]:
    """``cargo build`` of one binary, its messages as JSON on stdout."""
    target = ["--example", name] if example else []
    cmd = ["cargo", "build", "-q", "-p", package, *target]
    cmd.append("--message-format=json-render-diagnostics")
    return subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", cwd=str(REPO), check=False
    )


def built_executable(
    tmp_path_factory: pytest.TempPathFactory,
    package: str,
    name: str,
    *,
    example: bool,
) -> Path:
    """Build ``package``'s binary or example ``name`` under the lock and
    return this process's own copy of it.

    The path comes from cargo's own artifact message rather than being
    guessed, so ``CARGO_TARGET_DIR`` and the ``.exe`` suffix are cargo's
    problem."""
    import without_extension

    if without_extension.active():
        pytest.fail(
            f"the static checks build nothing ({package} {name}): a test that runs a "
            "binary belongs out of tests/static_checks.py"
        )
    with build_lock():
        try:
            res = _build(package, name, example=example)
        except FileNotFoundError:
            pytest.fail("cargo is not on PATH; `source scripts/env.sh` first")
        assert res.returncode == 0, res.stderr
        kind = "example" if example else "bin"
        exes = [
            msg["executable"]
            for line in res.stdout.splitlines()
            if line.startswith("{")
            and (msg := json.loads(line)).get("reason") == "compiler-artifact"
            and msg.get("executable")
            and kind in msg["target"]["kind"]
            and msg["target"]["name"] == name
        ]
        assert len(exes) == 1, f"expected one {kind} artifact, got {exes}:\n{res.stdout}"
        own = tmp_path_factory.mktemp(name) / Path(exes[0]).name
        shutil.copy2(exes[0], own)
    return own


def main() -> int:
    """Build every binary of ``BINARIES``, one at a time: CI's step before
    the parallel run."""
    for package, name, example in BINARIES:
        with build_lock():
            res = _build(package, name, example=example)
        if res.returncode != 0:
            print(res.stderr, file=sys.stderr)
            return res.returncode
        print(f"built {package} {'example ' if example else ''}{name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
