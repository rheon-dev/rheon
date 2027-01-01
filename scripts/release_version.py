"""The version a release would publish, checked before anything is built.

Usage: uv run --no-project --python 3.12 python scripts/release_version.py [--publish]
       python3 scripts/release_version.py --push

The version lives in six places (docs/contributing/cut-a-release.md, step
5): pyproject.toml, the workspace Cargo.toml's version and its two
path-dependency pins, python/rheon/__init__.py and the generated
docs/VALIDATION.md. They must agree, and CHANGELOG.md must have a section for
it. The example pin in docs/VERSIONS.md, ``rheon~=X.Y.0`` under *This
package's own versioning*, must name the version's minor, so a minor release
cannot leave it telling readers to stay on the last one.

With ``--publish``, no confirmed defect may be held as a passing test
(``scripts/defects.py`` counts the ``DEFECT:`` markers), the version's
release notes must fit in what a GitHub release shows
(``scripts/release_notes.py``), and nothing may be left under the CHANGELOG's
``[Unreleased]``: the tag's notes are the version's section, so an entry left
behind would ship without its line. And the tag ``v<version>`` must not exist
yet: release tags are immutable (the ruleset "release tags are immutable"),
so a version whose tag exists can never be released again, and finding that
out after the builds wastes their hour and a half. And no version named in
``tests/test_released_state.py``'s ``PARAMETER_INTRODUCED`` or ``INTRODUCED``
may be newer than the one published: a spec or kind is entered there under
the next minor release when it is added, and publishing an older version
would ship a release that test then believes builds it. And the schema the
build writes must be the last entry of ``RELEASED_SCHEMA_VERSIONS`` in
rheon-core: a state of a schema no release carried is refused, so a release
that left its own schema out would refuse the files it writes once the next
layout change lands, and that change would keep no frozen set for it. The
same holds for the window run's own state version: ``WINDOWS_VERSION`` in
rheon-polars must be the last entry of ``RELEASED_WINDOWS_VERSIONS`` beside
it, since a window state of a version no release wrote is refused too.

Prints ``version=<X.Y.Z>``, ``tag=v<X.Y.Z>`` and ``schema=<N>``, the state
schema the build writes (``SCHEMA_VERSION`` in ``crates/rheon-core``),
which the release's ``verify`` job holds the installed package to: the
lines ``release.yml`` appends to ``$GITHUB_OUTPUT``; exits 1 naming every disagreement. Standard
library only, so it runs before any environment is built.

With ``--push``, says instead whether the run it is in is a release's push: a
push to ``main`` whose version has no tag yet, so the commit a release will be
dispatched on. It writes ``release=true`` or ``release=false`` to
``$GITHUB_OUTPUT``, which ``ci.yml`` and ``suites.yml`` read to run in full,
so that the release can take their runs (``scripts/accepted_run.py``), and
``mutants.yml`` and ``benchmark.yml`` to start nothing, so that those have the
machines. Whatever cannot be read is ``false``, with a warning, and exit 0:
the push is then an ordinary one, and the release runs its checks itself.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _sibling(name: str):
    """A module beside this one, whether this runs as a script or is loaded
    by path from a test."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


release_notes = _sibling("release_notes")
defects = _sibling("defects")


def versions(root: Path = REPO) -> dict[str, str | None]:
    """Each place the version is written, and what it says there."""
    cargo = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    deps = cargo.get("workspace", {}).get("dependencies", {})
    init = (root / "python/rheon/__init__.py").read_text(encoding="utf-8")
    validation = (root / "docs/VALIDATION.md").read_text(encoding="utf-8")

    def match(pattern: str, text: str) -> str | None:
        m = re.search(pattern, text, re.M)
        return m.group(1) if m else None

    return {
        "pyproject.toml": tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))[
            "project"
        ]["version"],
        "Cargo.toml [workspace.package]": cargo.get("workspace", {})
        .get("package", {})
        .get("version"),
        "Cargo.toml rheon-core pin": deps.get("rheon-core", {}).get("version"),
        "Cargo.toml rheon-polars pin": deps.get("rheon-polars", {}).get("version"),
        "Cargo.toml rheon-codec pin": deps.get("rheon-codec", {}).get("version"),
        "Cargo.toml rheon-load pin": deps.get("rheon-load", {}).get("version"),
        "Cargo.toml rheon-bank pin": deps.get("rheon-bank", {}).get("version"),
        "python/rheon/__init__.py": match(r'^__version__ = "([^"]+)"', init),
        "docs/VALIDATION.md": match(r"rheon (\d+\.\d+\.\d+\S*)", validation),
    }


def schema(root: Path = REPO) -> int:
    """The state schema this build writes, ``SCHEMA_VERSION`` in rheon-core."""
    text = (root / "crates/rheon-core/src/lib.rs").read_text(encoding="utf-8")
    (found,) = re.findall(r"^pub const SCHEMA_VERSION: u32 = (\d+);$", text, re.M)
    return int(found)


def released_schemas(root: Path = REPO) -> list[int]:
    """The schemas a release carried, ``RELEASED_SCHEMA_VERSIONS`` in
    rheon-core, oldest first."""
    text = (root / "crates/rheon-core/src/lib.rs").read_text(encoding="utf-8")
    (body,) = re.findall(
        r"^pub const RELEASED_SCHEMA_VERSIONS: &\[u32\] = &\[([^\]]*)\];$", text, re.M
    )
    return [int(v) for v in body.split(",") if v.strip()]


#: Where the window run's state version and its released list are written.
WINDOWS = "crates/rheon-polars/src/windows_frame.rs"


def windows_version(root: Path = REPO) -> int:
    """The window run's state version this build writes, ``WINDOWS_VERSION``
    in rheon-polars."""
    text = (root / WINDOWS).read_text(encoding="utf-8")
    (found,) = re.findall(r"^const WINDOWS_VERSION: u32 = (\d+);$", text, re.M)
    return int(found)


def released_windows_versions(root: Path = REPO) -> list[int]:
    """The window run's state versions a release wrote,
    ``RELEASED_WINDOWS_VERSIONS`` in rheon-polars, oldest first."""
    text = (root / WINDOWS).read_text(encoding="utf-8")
    (body,) = re.findall(
        r"^const RELEASED_WINDOWS_VERSIONS: &\[u32\] = &\[([^\]]*)\];$", text, re.M
    )
    return [int(v) for v in body.split(",") if v.strip()]


#: docs/VERSIONS.md's example pin: ``rheon~=0.13.0`` names the 0.13 series.
VERSIONS = "docs/VERSIONS.md"
PIN = re.compile(r"rheon~=(\d+\.\d+\.\d+)")


def unreleased(changelog: str) -> str:
    """What the CHANGELOG's ``[Unreleased]`` section holds; empty when the
    section is empty or absent, as release day leaves it."""
    m = re.search(r"^## \[Unreleased\][^\n]*\n(.*?)(?=^## \[|\Z)", changelog, re.M | re.S)
    return m.group(1).strip() if m else ""


#: Where the released-state test names the first release that builds each
#: newer spec (``PARAMETER_INTRODUCED``) and each newer kind (``INTRODUCED``).
RELEASED_STATE = "tests/test_released_state.py"
INTRODUCED_TABLES = ("PARAMETER_INTRODUCED", "INTRODUCED")


def _key(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in re.findall(r"\d+", version))


def introduced(root: Path = REPO) -> dict[str, dict[str, str]]:
    """Each table of ``INTRODUCED_TABLES`` in the released-state test, read as
    the literal it must be (``ast.literal_eval``): name -> first version."""
    tree = ast.parse((root / RELEASED_STATE).read_text(encoding="utf-8"))
    out: dict[str, dict[str, str]] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        for t in targets:
            if isinstance(t, ast.Name) and t.id in INTRODUCED_TABLES:
                out[t.id] = ast.literal_eval(value)
    missing = sorted(set(INTRODUCED_TABLES) - set(out))
    if missing:
        raise ValueError(f"{RELEASED_STATE} assigns no literal {', '.join(missing)}")
    return out


def newer_than(version: str, root: Path = REPO) -> list[str]:
    """The entries of the released-state test's tables that name a version
    newer than ``version``."""
    return [
        f"{table}[{name!r}] = {first!r}"
        for table, entries in introduced(root).items()
        for name, first in entries.items()
        if _key(first) > _key(version)
    ]


def problems(root: Path = REPO, *, publish: bool = False, tag_exists=None) -> list[str]:
    """Every reason the version cannot be released; empty when it can."""
    found = versions(root)
    out = []
    distinct = {v for v in found.values()}
    if len(distinct) != 1 or None in distinct:
        out.append(
            "the version disagrees across its places: "
            + ", ".join(f"{k} = {v}" for k, v in found.items())
        )
        return out
    (version,) = distinct
    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    if not re.search(rf"^## \[{re.escape(version)}\] ", changelog, re.M):
        out.append(f"CHANGELOG.md has no `## [{version}]` section")
    major, minor = version.split(".")[:2]
    want = f"{major}.{minor}.0"
    pins = PIN.findall((root / VERSIONS).read_text(encoding="utf-8"))
    wrong = sorted({p for p in pins if p != want})
    if not pins or wrong:
        out.append(
            f"{VERSIONS}'s example pin must be `rheon~={want}`, the minor of "
            f"{version}; it names {', '.join(f'`~={p}`' for p in wrong) or 'none'} "
            "(update the example under *This package's own versioning*)"
        )
    if publish and unreleased(changelog):
        out.append(
            "CHANGELOG.md has entries under `## [Unreleased]`: move them to "
            f"`## [{version}]` before publishing, since the tag's notes are that section"
        )
    if publish:
        try:
            size = len(release_notes.notes(changelog, version))
        except KeyError:
            size = 0
        if size > release_notes.LIMIT:
            out.append(
                f"the release notes of {version} are {size:,} characters even as a digest, "
                f"past the {release_notes.LIMIT:,} a GitHub release shows"
            )
        pinned = defects.pins(root)
        if pinned:
            out.append(
                f"{len(pinned)} confirmed defects are held as passing tests "
                f"(`{defects.MARK}` markers): "
                + ", ".join(pinned)
                + "; a pinned defect past the release is a shipped one: fix them first"
            )
        ahead = newer_than(version, root)
        if ahead:
            out.append(
                f"{RELEASED_STATE} names a release newer than {version}: "
                + ", ".join(ahead)
                + "; a spec is entered under the release that first builds it, "
                "so publish that release, or correct the entry"
            )
        writes, released = schema(root), released_schemas(root)
        if released[-1:] != [writes]:
            out.append(
                f"the build writes schema {writes}, but the last schema in "
                f"RELEASED_SCHEMA_VERSIONS (crates/rheon-core/src/lib.rs) is "
                f"{released[-1] if released else 'none'}: append {writes}, or this "
                "release's state files are refused once the schema moves on"
            )
        writes, released = windows_version(root), released_windows_versions(root)
        if released[-1:] != [writes]:
            out.append(
                f"the build writes window state version {writes}, but the last version in "
                f"RELEASED_WINDOWS_VERSIONS ({WINDOWS}) is "
                f"{released[-1] if released else 'none'}: append {writes}, or this "
                "release's window states are refused once the version moves on"
            )
        exists = tag_exists if tag_exists is not None else _remote_tag_exists
        if exists(f"v{version}"):
            out.append(
                f"tag v{version} exists already, and release tags are immutable: raise the version"
            )
    return out


def _remote_tag_exists(tag: str) -> bool:
    out = subprocess.run(
        ["git", "ls-remote", "--tags", "origin", f"refs/tags/{tag}"],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    return bool(out.strip())


def release_push(
    event: str, ref: str, root: Path = REPO, *, tag_exists=None, pause: float = 3
) -> tuple[bool, str]:
    """Whether a run is of a release's push, and why. A question that could
    not be answered raises."""
    if event != "push" or ref != "refs/heads/main":
        return False, f"a {event} on {ref} is no push to main"
    found = versions(root)
    distinct = set(found.values())
    if len(distinct) != 1 or None in distinct:
        raise ValueError(f"the version disagrees across its places: {found}")
    tag = f"v{found['pyproject.toml']}"
    exists = tag_exists if tag_exists is not None else _remote_tag_exists
    for attempt in range(3):
        try:
            tagged = exists(tag)
            break
        except (OSError, subprocess.CalledProcessError):
            if attempt == 2:
                raise
            time.sleep(pause * (attempt + 1))
    return not tagged, f"{tag} {'exists' if tagged else 'has no tag yet'}"


#: What a release's push says in each run's summary.
RELEASE_PUSH = """### A release's push: {why}

CI runs macOS too and the suites on other versions run, so that the release can
take this push's runs of CI, Suites, Budgets and Oracles. Mutants and Benchmark
start nothing. Once those four are green, run both by hand, and read the
mutants' report before the release is dispatched. The mutants are those of the
lines changed since the last release, named by its full sha:

    gh workflow run mutants.yml --ref main -f base=<the last release's sha>
    gh workflow run benchmark.yml --ref main
"""


def _push() -> int:
    try:
        release, why = release_push(
            os.environ.get("GITHUB_EVENT_NAME", ""), os.environ.get("GITHUB_REF", "")
        )
    except Exception as error:  # whatever went wrong, the push is an ordinary one
        release, why = False, f"{type(error).__name__}: {error}"
        print(f"::warning::whether this is a release's push could not be read: {why}")
    for variable, text in (
        ("GITHUB_OUTPUT", f"release={str(release).lower()}\n"),
        ("GITHUB_STEP_SUMMARY", RELEASE_PUSH.format(why=why) if release else ""),
    ):
        if path := os.environ.get(variable):
            with open(path, "a", encoding="utf-8") as f:
                f.write(text)
    print(f"release={str(release).lower()}: {why}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--publish", action="store_true", help="also require a new tag")
    parser.add_argument("--push", action="store_true", help="whether this run is a release's push")
    args = parser.parse_args(argv)
    if args.push:
        return _push()
    bad = problems(publish=args.publish)
    if bad:
        for b in bad:
            print(f"error: {b}", file=sys.stderr)
        return 1
    version = versions()["pyproject.toml"]
    print(f"version={version}")
    print(f"tag=v{version}")
    print(f"schema={schema()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
