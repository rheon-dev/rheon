"""The version of Polars or NumPy a leg of ``suites.yml`` is for.

    python3 scripts/leg_version.py want polars-next      # prints version=2.2.0
    python3 scripts/leg_version.py uncap numpy           # edits pyproject.toml
    python scripts/leg_version.py check numpy-next 2.6.0rc1

``want`` reads the version from PyPI's index, not from uv, so that a leg is
held to what its name says and not to whatever uv resolved. ``newest`` is the
highest version that is no prerelease; for Polars, inside the range
``pyproject.toml`` declares. ``next`` is the highest version of all, which is
a prerelease while one newer than the newest release is out. ``floor`` is the
range's floor. A yanked version is none of these, nor is one that does not
run on the floor Python, which the legs use.

``uncap`` adds a uv override that lifts every bound on NumPy. The test
libraries carry caps of their own: numba 0.68.1 declares ``numpy<2.6``, so uv
answered ``--prerelease=allow --upgrade-package numpy`` with 2.5.5 while
2.6.0rc1 was out, and said nothing. The tests that need numba skip where its
cap excludes the NumPy installed (``tests/numba_version.py``).

``check`` imports the package and exits 1 unless it is that version: each leg
runs it before its tests and again after them. Standard library only, but for
the package it imports.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars_floor

REPO = Path(__file__).resolve().parents[1]
FLOOR = (3, 12)
LEGS = ("polars-newest", "polars-next", "polars-floor", "numpy-newest", "numpy-next")
OVERRIDE = 'override-dependencies = ["numpy"]'

#: ``1.2.3`` with an optional ``a1``, ``b1`` or ``rc1``. A post or
#: development release is none of a leg's versions.
VERSION = re.compile(r"(\d+(?:\.\d+)*)(?:(a|b|rc)(\d+))?")
Key = tuple[tuple[int, ...], int, int]


def key(version: str) -> Key | None:
    """Where a version stands in PEP 440's order: 2.0.0b1, 2.0.0rc1, 2.0.0."""
    m = VERSION.fullmatch(version)
    if m is None:
        return None
    numbers = tuple(int(n) for n in m[1].split("."))
    stage = {"a": 0, "b": 1, "rc": 2, None: 3}[m[2]]
    return numbers + (0,) * (4 - len(numbers)), stage, int(m[3] or 0)


def _runs_on_the_floor(requires: str | None) -> bool:
    m = re.match(r">=\s*(\d+)\.(\d+)", requires or "")
    return m is None or (int(m[1]), int(m[2])) <= FLOOR


def index(package: str) -> dict[str, Any]:
    """The project's page of PyPI's index, as JSON (PEP 691)."""
    request = urllib.request.Request(
        f"https://pypi.org/simple/{package}/",
        headers={"Accept": "application/vnd.pypi.simple.v1+json"},
    )
    with urllib.request.urlopen(request, timeout=60) as answer:
        page: dict[str, Any] = json.load(answer)
    return page


def versions(package: str, page: dict[str, Any]) -> list[str]:
    """Every version with a wheel that is not yanked and runs on the floor
    Python, in order."""
    found: dict[str, Key] = {}
    for file in page["files"]:
        m = re.match(rf"{package}-([^-]+)-.*\.whl$", file["filename"])
        at = key(m[1]) if m else None
        usable = not file.get("yanked") and _runs_on_the_floor(file.get("requires-python"))
        if m and at and usable:
            found[m[1]] = at
    return sorted(found, key=lambda v: found[v])


def ceiling(root: Path) -> int:
    """The major version the declared Polars range ends below."""
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'"polars>=[\d.]+,\s*<(\d+)"', text)
    if m is None:
        sys.exit("pyproject.toml declares no polars range with a major ceiling")
    return int(m[1])


def want(leg: str, root: Path = REPO, ask: Callable[[str], dict[str, Any]] = index) -> str:
    """The version ``leg`` is for."""
    if leg == "polars-floor":
        return polars_floor.version(root)
    package, which = leg.split("-")
    known = versions(package, ask(package))
    if which == "newest":
        known = [v for v in known if VERSION.fullmatch(v)[2] is None]  # type: ignore[index]
        if package == "polars":
            below = ceiling(root)
            known = [v for v in known if int(v.split(".")[0]) < below]
    if not known:
        sys.exit(f"PyPI lists no version for the leg {leg}")
    return known[-1]


def uncapped(text: str) -> str:
    """``pyproject.toml`` with the override that lifts NumPy's bounds."""
    if "override-dependencies" in text or text.count("\n[tool.uv]\n") != 1:
        raise RuntimeError("pyproject.toml's [tool.uv] table moved; fix this edit")
    return text.replace("\n[tool.uv]\n", f"\n[tool.uv]\n{OVERRIDE}\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="The version a leg of suites.yml is for.")
    do = ap.add_subparsers(dest="do", required=True)
    do.add_parser("want").add_argument("leg", choices=LEGS)
    do.add_parser("uncap").add_argument("package", choices=["numpy"])
    check = do.add_parser("check")
    check.add_argument("leg", choices=LEGS)
    check.add_argument("version")
    args = ap.parse_args(argv)
    if args.do == "want":
        print(f"version={want(args.leg)}")
    elif args.do == "uncap":
        project = REPO / "pyproject.toml"
        text = uncapped(project.read_text(encoding="utf-8"))
        project.write_text(text, encoding="utf-8")
    else:
        package = args.leg.split("-")[0]
        got = importlib.import_module(package).__version__
        print(f"{args.leg}: {package} {got}")
        if key(args.version) is None or got != args.version:
            print(f"::error::{args.leg} is for {package} {args.version}, and {got} is installed")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
