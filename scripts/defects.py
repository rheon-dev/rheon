"""The confirmed defects the suite holds as passing tests, counted.

A test that pins a known wrong answer -- a Rust ``#[should_panic]`` or a
strict ``xfail`` running the real assertion -- passes while the defect
stands and fails once it is fixed. That is honest, but invisible: no count,
gate or release sees it. So each such test carries the marker ``DEFECT:``
followed by its id (in the test's doc comment, or at the start of the xfail's
reason), ``tests/test_defect_pins.py`` holds every pin to carrying it, and
``release_version.py --publish`` refuses while any remains: past a release
a pinned defect is a shipped one.

    python3 scripts/defects.py        # every pin, one a line; exits 1 if any

Standard library only: the release's first job runs it with no environment.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
#: The marker, spelled in two parts here so this file and its test do not
#: count as pins.
MARK = "DEFECT" + ":"
_PIN = re.compile(re.escape(MARK) + r"\s*([A-Za-z0-9_.\-()]+)")
#: Where pins live: the Rust crates' sources and tests, and pytest's.
ROOTS = ("crates", "tests")
SUFFIXES = (".rs", ".py")
#: Files that name the marker to check it, not to pin anything.
CHECKERS = ("tests/test_defect_pins.py",)


def pins(root: Path = REPO) -> list[str]:
    """Every ``DEFECT:`` marker under ``ROOTS``, as ``path:line id``."""
    out = []
    for top in ROOTS:
        for path in sorted((root / top).rglob("*")):
            if path.suffix not in SUFFIXES or "target" in path.parts:
                continue
            rel = path.relative_to(root).as_posix()
            if rel in CHECKERS:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if MARK not in text:
                continue
            for i, line in enumerate(text.splitlines(), 1):
                for m in _PIN.finditer(line):
                    out.append(f"{rel}:{i} {m.group(1).rstrip('.')}")
    return out


def main() -> int:
    found = pins()
    for p in found:
        print(p)
    print(f"{len(found)} pinned defects", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
