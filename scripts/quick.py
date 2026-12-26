"""The tests for what a branch changed, and nothing else: the loop inside a task.

    scripts/quick.sh                  # changes since the merge-base with main
    scripts/quick.sh --base HEAD~1    # changes since another commit
    scripts/quick.sh --dry-run        # print the plan, run nothing
    scripts/quick.sh --extended       # the mapped files' extended tests too

First, on every run, the static checks: the tests that need no build
(`tests/static_checks.py`), with the extension unimportable, as
`scripts/gate.sh` runs them first; the later runs leave them out.

Reads the changed paths -- `git diff --name-only` against the base, the
working tree's edits and untracked files included -- and maps each to the
tests that cover it (`plan`). A source change in a crate the extension
links rebuilds the extension before pytest, since pytest would otherwise
test the old binary. Whether it does is read from the build itself, not from
the changed paths: each build is stamped, in the venv, with a hash of the
working tree's linked crates, and the extension is built when the stamp is
missing, is of another tree, or describes a file that something else has
replaced since. A slot reused for a new branch is so never tested on the last
branch's extension, and a tree already built is not built again. A change
in a crate with Rust tests runs that crate's `cargo test`. Python test files
run at the essentials tier unless `--extended` is given. `--extended` builds
its Rust tests with the gate's `test-opt` profile (opt-level 1): at the dev
profile's opt-level 0 a Monte Carlo test of the ignored tier ran past 36
minutes. Without it they stay on dev, whose rebuild is the faster.

It never replaces the test gate. Working alone, `scripts/gate.sh` (the
essentials) runs before each commit; with several branches in flight, it
runs once on each wave of two or more merged branches; and `scripts/gate.sh
--extended` runs before each push: a change can break a test this map does
not reach, and only those find it.

How a path maps, first rule that applies:

| a changed path | runs |
|---|---|
| `tests/test_*.py` | that file |
| `tests/conftest.py`, `tests/tiers.py`, `tests/_site/*` | every test file |
| another `tests/*.py` helper | the test files that import it |
| `crates/<crate>/src/<module>...` | the crate's `cargo test`, a rebuild, the files named after it |
| `crates/rheon-core/src/...` | also `rheon-polars`' state tests (`STATE_TESTS`) |
| `crates/<crate>/tests/...` | the crate's `cargo test` |
| `crates/rheon-cli/...` | also the test files that run the CLI |
| `python/rheon/<module>.py` | the test files named after the module |
| `python/rheon/_spec_<kind>.py` | also the test files named after the kind |
| a model's or the plumbing's source | also the cross-cutting files (`cross_cutting`) |
| a file `scripts/mutants_equivalent/` names | also `tests/test_mutants_report.py` |
| any path | also the test files that name it, by path or by a distinctive file name |

A model's source (a Rust crate the extension links, `python/rheon`)
and a test file that registers oracle groups also run the oracle ledger's
hash guard (docs/TESTING.md, "The oracle ledger") for the groups they can
move: those whose id names the module, or one of its `ALIASES`, as a word
(`kmeans.rs` the `kmeans_*` groups, `spec_regimes.py` the `hmm_*`,
`kmeans_*` and `micro_*` ones); a source module that names none, such as
`solve.rs`, every group; a test file its own groups. Seconds, and a moved
hash names the oracle runs the change needs.

A test file is named after a module when its name, underscores dropped,
starts with the module's (`ewcov.rs` runs `test_ew_cov.py` and
`test_ew_cov_bias.py`); `ALIASES` holds the modules whose Python name is
another word.

A name does not reach the tests that read every kind, or a page's printed
output: a change to `kalman.rs` can break `test_common_parameters.py`'s
weight-`k` contract or a figure `docs/HIGHLIGHTS.md` prints, and neither file
is named after `kalman` (review 584, X5-12: 75 failures a merge found that
every branch's run had passed). So the source of a crate the extension links,
and every `python/rheon` module, also runs the cross-cutting files, found by
what they do rather than listed: the sweeps over every kind (the files that
take the kinds from `test_model_registry`, the sweeps it holds to the
registry, and the files that run `scripts/release_probe.py`'s spec of every
kind), the pages and docstrings whose code runs (`exec(compile(...))`) or
whose figures a `scripts/*_experiments.py` prints, and `ALSO_CROSS_CUTTING`.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_impact  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
TESTS = REPO / "tests"

#: Helpers every test runs under: a change to one can move any test.
EVERYWHERE = {"tests/conftest.py", "tests/tiers.py"}

#: The crates with Rust tests; `rheon-py` has none (its test binaries
#: would link libpython), so a change there rebuilds the extension only.
RUST_TESTED = {
    "rheon-core",
    "rheon-polars",
    "rheon-codec",
    "rheon-cli",
    "rheon-bench",
    "rheon-bank",
}

#: A crate whose change runs another crate's tests too: `rheon-testkit`,
#: the state decoding of rheon-core's tests, and `rheon-codec` and
#: `rheon-load`, the save and load that rheon-polars' integration tests call.
TESTS_OF = {
    "rheon-testkit": "rheon-core",
    "rheon-codec": "rheon-polars",
    "rheon-load": "rheon-polars",
}

#: The crates the extension links, so a source change there rebuilds it.
IN_THE_EXTENSION = {"rheon-core", "rheon-polars", "rheon-codec", "rheon-load", "rheon-py"}

#: A Rust or Python module whose test files carry another word.
ALIASES = {
    "margbins": ["marginal_bins"],
    "marglag": ["marginal_lags"],
    "ewclass": ["ew_class"],
    "gramfit": ["gram"],
    "windows_frame": ["windows"],
    "resid_window": ["window"],
    "spec_audit": ["audit"],
    "spec_bandit": ["bandit"],
    "spec_anomaly": ["half_space_trees", "random_cut_forest"],
    "spec_changepoint": ["bocpd", "corrchange", "seqtest"],
    "hst": ["half_space_trees"],
    "rcf": ["random_cut_forest"],
    "philox": ["bandit", "half_space_trees", "random_cut_forest"],
    "spec_regimes": ["hmm", "kmeans", "micro"],
    "spec_words": ["spec_words"],
    "frame": ["frame", "unnest"],
    "formula": ["formula_targets", "window"],
    "renamed": ["renames", "deprecation"],
    "rheon": ["api_surface", "kwargs_typing"],
    "init": ["api_surface"],
    "bank": ["bank"],
    "cluster": ["kmeans", "micro"],
    "stats": ["eval"],
}

#: The `rheon-polars` test targets that hold every model's state: a bank
#: fixture, frozen bytes, embeds each `rheon-core` model's state, so a
#: change to a model's source can move them while every `rheon-core` test
#: passes.
STATE_TESTS = ("state_fixtures", "state_portability")

#: The extension's build in the loop: release's numbers, built in a
#: fraction of its time (Cargo.toml, `[profile.dev-wheel]`).
PROFILE = ["--profile", "dev-wheel"]

#: Where a build's stamp is kept: in the venv the extension was installed
#: into, never in the tracked tree. A venv made anew takes it away with the
#: install it described.
STAMP = REPO / ".venv" / "rheon-extension-stamp.json"

#: What the extension is built from, besides each linked crate's `src/`,
#: `Cargo.toml` and `build.rs`: the files that fix the versions, the
#: profiles and the compiler.
BUILT_FROM = ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml")


def _linked_files(repo: Path) -> list[Path]:
    """The files the extension is built from, as paths from the repo's root."""
    files = [Path(f) for f in BUILT_FROM]
    for crate in sorted(IN_THE_EXTENSION):
        root = Path("crates") / crate
        files += [root / "Cargo.toml", root / "build.rs"]
        files += sorted(
            f.relative_to(repo) for f in (repo / root / "src").rglob("*") if f.is_file()
        )
    return [f for f in files if (repo / f).is_file()]


def linked_tree_hash(repo: Path = REPO) -> str:
    """A hash of the working tree's copy of what the extension is built from:
    the linked crates' sources and manifests, edits not yet committed and new
    files included, so a stamp names the tree that is tested, not a commit."""
    digest = hashlib.sha256(repr(PROFILE).encode())
    for rel in _linked_files(repo):
        digest.update(f"\0{rel.as_posix()}\0".encode())
        digest.update(hashlib.sha256((repo / rel).read_bytes()).digest())
    return digest.hexdigest()


def extension_file(repo: Path = REPO) -> Path | None:
    """The built extension the package imports, if there is one."""
    found = sorted((repo / "python" / "rheon").glob("_rheon.*"))
    found = [f for f in found if f.suffix in {".so", ".pyd", ".dylib"}]
    return found[0] if found else None


def _identity(binary: Path) -> list[int]:
    st = binary.stat()
    return [st.st_size, st.st_mtime_ns]


def stale_reason(tree: str, repo: Path = REPO, stamp: Path = STAMP) -> str | None:
    """Why the installed extension is not the build of `tree`, or None when it
    is. A build is the tree's when its stamp names the tree's hash and the
    file it describes is the one installed now: a later build by anything
    else (the gate's `maturin develop`, another branch in a reused slot)
    changes the file, and the stamp no longer describes it."""
    binary = extension_file(repo)
    if binary is None:
        return "no extension is built here"
    try:
        saved = json.loads(stamp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "it carries no stamp: something else built it, perhaps for another branch"
    if saved.get("file") != _identity(binary):
        return "it is not the build the stamp describes: something built it since"
    if saved.get("tree") != tree:
        return "the linked crates differ from the ones it was built from"
    return None


def write_stamp(tree: str, repo: Path = REPO, stamp: Path = STAMP) -> None:
    """Record that the extension now installed was built from `tree`. `tree`
    is hashed before the build, so an edit made while it ran leaves a stamp
    that differs from the tree, and the next run builds again."""
    binary = extension_file(repo)
    if binary is None:
        return
    stamp.parent.mkdir(parents=True, exist_ok=True)
    entry = {"tree": tree, "file": _identity(binary), "profile": PROFILE}
    stamp.write_text(json.dumps(entry), encoding="utf-8")


#: Past this many test files, pytest runs them in several processes.
PARALLEL_FROM = 8

#: A Rust test binary with more single tests selected than this runs whole:
#: a command line of thousands of names saves nothing over the binary.
WHOLE_BINARY_FROM = 400

#: Where each run's selection is logged, one JSON line a run, for the
#: comparison with CI's failures (`scripts/test_impact_misses.py`); in the
#: main checkout, whichever worktree runs it.
LOG = "RHEON_TEST_IMPACT_LOG"

#: The oracle ledger's hash guard, one test a group (`[<group id>]`).
GUARD = "tests/test_oracle_ledger.py::TestTheHashGuard::test_our_outputs_on_the_cases_inputs_hold"

#: Cross-cutting files no rule in `cross_cutting` finds: the diagnostics,
#: robust standard errors, clock health and `lf.rheon.predict`, which read
#: every model's outputs through the bank, and the regimes' second opinion,
#: which reads the cluster and `hmm` kinds through the plumbing.
ALSO_CROSS_CUTTING = {
    "tests/test_second_opinion_regimes.py",
    "tests/test_online_diagnostics.py",
    "tests/test_robust_se_types.py",
    "tests/test_clock_health.py",
    "tests/test_predict.py",
}

#: The registry of every kind, which the every-kind sweeps read.
REGISTRY = "test_model_registry"

#: The mutation survivors' ledger and the test that finds each entry's line.
MUTANTS_EQUIVALENT = "scripts/mutants_equivalent"
MUTANTS_REPORT = "tests/test_mutants_report.py"

#: File names too common to say which file a test means.
GENERIC = {"lib.rs", "mod.rs", "main.rs", "tests.rs", "__init__.py", "Cargo.toml", "README.md"}


@dataclass
class Plan:
    """What to run for a set of changed paths."""

    crates: set[str] = field(default_factory=set)
    #: Single test targets, as `(crate, target)`, of a crate not run whole.
    targets: set[tuple[str, str]] = field(default_factory=set)
    rebuild: bool = False
    tests: set[str] = field(default_factory=set)
    guards: set[str] = field(default_factory=set)
    unmapped: list[str] = field(default_factory=list)
    #: Single Rust tests, by nextest's binary id (`rheon-polars::bank`,
    #: `rheon-core` for a crate's own unit tests), of a crate not run whole:
    #: those the test-impact map says ran a changed function.
    rust_tests: dict[str, set[str]] = field(default_factory=dict)
    #: Single Python tests (node ids without parameters) of a file not run
    #: whole, from the map.
    nodes: set[str] = field(default_factory=set)
    #: Why each test file, crate, target or test runs.
    reasons: dict[str, list[str]] = field(default_factory=dict)
    #: Every test runs, and why (`test_impact.select`'s fallbacks).
    everything: list[str] = field(default_factory=list)

    def why(self, unit: str, reason: str) -> None:
        self.reasons.setdefault(unit, [])
        if reason not in self.reasons[unit] and len(self.reasons[unit]) < 3:
            self.reasons[unit].append(reason)

    def pytest_args(self) -> list[str]:
        """The test files, the single tests of the files not run whole, and
        the guard's groups unless its file runs whole."""
        guards = [] if GUARD.split("::")[0] in self.tests else sorted(self.guards)
        nodes = sorted(n for n in self.nodes if n.split("::")[0] not in self.tests)
        return sorted(self.tests) + nodes + [f"{GUARD}[{g}]" for g in guards]


@functools.cache
def _test_files() -> list[str]:
    return sorted(f"tests/{p.name}" for p in TESTS.glob("test_*.py"))


@functools.cache
def _text(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def _flat(name: str) -> str:
    return name.replace("_", "").lower()


def _words(module: str) -> list[str]:
    """`module`'s name, its `ALIASES`, and for a spec builder's module
    (`_spec_dependence`, `spec_regimes`) the kind it builds."""
    bare = module.strip("_")
    words = [bare, *ALIASES.get(bare, [])]
    if bare.startswith("spec_"):
        words.append(bare.removeprefix("spec_"))
    return [w for w in words if w]


def named_after(module: str) -> set[str]:
    """The test files named after `module` (see the module's docstring)."""
    words = _words(module)
    found = set()
    for test in _test_files():
        stem = _flat(Path(test).stem.removeprefix("test_"))
        if any(stem.startswith(_flat(w)) for w in words if w):
            found.add(test)
    return found


def importers(helper: str) -> set[str]:
    """The test files that import the helper module `helper`."""
    pattern = re.compile(rf"^\s*(import {helper}\b|from {helper} import)", re.M)
    return {t for t in _test_files() if pattern.search(_text(t))}


def cross_cutting() -> set[str]:
    """The test files a change to any model or to the plumbing can break
    though none is named after it (see the module's docstring)."""
    files = _test_files()
    registry = f"tests/{REGISTRY}.py"
    sweeps = {f"tests/{m}.py" for m in re.findall(r"^import (test_\w+)$", _text(registry), re.M)}
    every_kind = importers(REGISTRY) | (sweeps & set(files)) | {registry}
    loads_the_probe = re.compile(r'"release_probe"|"release_probe\.py"')
    every_kind |= {t for t in files if loads_the_probe.search(_text(t))}
    runs_a_page = re.compile(r'\bexec\(\s*compile\(|spec_from_file_location\(\s*"\w+_experiments"')
    pages = {t for t in files if runs_a_page.search(_text(t))}
    return every_kind | pages | (ALSO_CROSS_CUTTING & set(files))


def mutants_named() -> set[str]:
    """The source files `scripts/mutants_equivalent/` names."""
    return {
        name
        for file in (REPO / MUTANTS_EQUIVALENT).glob("*.toml")
        for name in re.findall(r'^file = "([^"]+)"', file.read_text(encoding="utf-8"), re.M)
    }


def naming(path: str) -> set[str]:
    """The test files that name `path`: its repo path, or its file name when
    that is distinctive."""
    name = Path(path).name
    needles = [path]
    if name not in GENERIC and len(Path(name).stem) >= 4:
        needles.append(name)
    return {t for t in _test_files() if t != path and any(n in _text(t) for n in needles)}


@functools.cache
def _rust_targets() -> list[tuple[str, str]]:
    return sorted(
        (p.parts[-3], p.stem)
        for p in (REPO / "crates").glob("*/tests/*.rs")
        if p.parts[-3] in RUST_TESTED
    )


def rust_naming(path: str) -> set[tuple[str, str]]:
    """The Rust test targets that name a file that is not Rust, by its repo
    path or its path in the crate (`include_str!`, a fixture read by path):
    the coverage map cannot see a test read a file."""
    if path.endswith(".rs"):
        return set()
    parts = Path(path).parts
    found = set()
    for crate, target in _rust_targets():
        rel = f"crates/{crate}/tests/{target}.rs"
        needles = [path]
        if parts[:2] == ("crates", crate):
            needles.append("/".join(parts[2:]))
        if any(n in _text(rel) for n in needles):
            found.add((crate, target))
    return found


_GUARD_CALL = re.compile(r"""^ledger\.guard\(\s*["']([a-z0-9_]+)["']""", re.M)


def ledger_groups() -> dict[str, str]:
    """Every oracle group's id and the test file that registers it, read
    from the source as `tests/ledger.py`'s `registered_modules` reads it."""
    out = {}
    for test in _test_files():
        short = Path(test).stem.removeprefix("test_")
        for name in _GUARD_CALL.findall(_text(test)):
            out[f"{short}.{name}"] = test
    return out


def guards_for(module: str) -> set[str]:
    """The oracle groups a change to `module` can move: those whose id has
    the module, or one of its aliases, as a word; every group when none
    does."""
    groups = ledger_groups()
    words = {_flat(w) for w in _words(module)}
    named = {g for g in groups if words & {_flat(t) for t in re.split(r"[._]", g)}}
    return named or set(groups)


def _module(parts: tuple[str, ...]) -> str | None:
    """The module a source path belongs to: its first part under `src/`,
    or the file's own stem; `None` for a crate's root."""
    if "src" not in parts:
        return None
    rest = parts[parts.index("src") + 1 :]
    if not rest:
        return None
    first = rest[0].removesuffix(".rs")
    return None if first in {"lib", "main", "mod"} else first


def _one(path: str) -> Plan:
    """What covers one changed path."""
    out = Plan()
    parts = Path(path).parts
    if path in EVERYWHERE or path.startswith("tests/_site/"):
        out.tests.update(_test_files())
    elif re.fullmatch(r"tests/test_\w+\.py", path):
        if (REPO / path).exists():
            out.tests.add(path)
            out.guards.update(g for g, t in ledger_groups().items() if t == path)
    elif re.fullmatch(r"tests/\w+\.py", path):
        out.tests.update(importers(Path(path).stem))
    elif parts[:1] == ("crates",) and len(parts) > 2:
        crate = parts[1]
        if crate in RUST_TESTED:
            out.crates.add(crate)
        if crate in TESTS_OF:
            out.crates.add(TESTS_OF[crate])
        if crate == "rheon-core" and "src" in parts:
            out.targets.update(("rheon-polars", t) for t in STATE_TESTS)
        in_source = "src" in parts or parts[-1] in {"Cargo.toml", "build.rs"}
        if in_source and crate in IN_THE_EXTENSION:
            out.rebuild = True
        if in_source and (module := _module(parts)):
            out.tests.update(named_after(module))
        if in_source and crate in IN_THE_EXTENSION:
            out.guards.update(guards_for(_module(parts) or crate))
            out.tests.update(cross_cutting())
        if crate == "rheon-cli":
            out.tests.update(t for t in _test_files() if "rheon_cli" in _text(t))
    elif parts[:2] == ("python", "rheon"):
        stem = Path(path).stem
        module = "rheon" if stem in {"__init__", "_rheon"} else stem
        out.tests.update(named_after(module))
        out.guards.update(guards_for(module))
        if path.endswith(".py"):
            out.tests.update(cross_cutting())
    if path in mutants_named():
        out.tests.add(MUTANTS_REPORT)
    if path in {"Cargo.toml", "Cargo.lock"}:
        out.crates.update(RUST_TESTED)
        out.rebuild = True
    out.tests.update(naming(path))
    out.targets.update(rust_naming(path))
    return out


def plan(paths: list[str]) -> Plan:
    """Map changed repo-relative paths to what covers them. A path that
    maps to nothing is listed in `unmapped`, whatever the others map to."""
    out = Plan()
    for path in paths:
        one = _one(path)
        if not (one.crates or one.rebuild or one.tests):
            out.unmapped.append(path)
        for unit in [*one.crates, *(f"{c} --test {t}" for c, t in one.targets), *one.tests]:
            out.why(unit, f"the name map of {path}")
        out.crates |= one.crates
        out.targets |= one.targets
        out.rebuild |= one.rebuild
        out.tests |= one.tests
        out.guards |= one.guards
    # A crate run whole runs its targets already.
    out.targets = {(c, t) for c, t in out.targets if c not in out.crates}
    return out


def _defined(nodeid: str) -> bool:
    """Whether the test a node id names (without parameters) is still
    defined in its file, as a `def` of that name."""
    path, _, rest = nodeid.partition("::")
    name = rest.rsplit("::", 1)[-1]
    return (REPO / path).exists() and bool(
        re.search(rf"^\s*(async )?def {re.escape(name)}\(", _text(path), re.M)
    )


def with_impact(p: Plan, impact: test_impact.Impact) -> Plan:
    """`p`, the name map's plan, with what the test-impact map adds: never
    fewer tests. Every test for a fallback; otherwise each test that ran a
    changed function, unless its crate or file runs whole already."""
    p.everything = list(impact.everything)
    if p.everything:
        p.crates |= RUST_TESTED
        p.targets.clear()
        p.rebuild = True
        p.tests |= set(_test_files())
        for unit in [*RUST_TESTED, *_test_files()]:
            p.why(unit, "every test: " + p.everything[0])
        return p
    if impact.state:
        for crate, targets in test_impact.STATE_TESTS.items():
            for t in targets:
                if (
                    crate not in p.crates
                    and (REPO / "crates" / crate / "tests" / f"{t}.rs").exists()
                ):
                    p.targets.add((crate, t))
                    p.why(f"{crate} --test {t}", "a layout or serde change in the crates")
        for t in _test_files():
            if test_impact.STATE_PYTHON.match(t):
                p.tests.add(t)
                p.why(t, "a layout or serde change in the crates")
    for tid, reasons in impact.tests.items():
        kind, _, rest = tid.partition(":")
        if kind == "rust":
            binary, _, name = rest.partition(" ")
            crate, _, target = binary.partition("::")
            if crate in p.crates or (crate, target) in p.targets:
                continue
            p.rust_tests.setdefault(binary, set()).add(name)
            p.why(f"{binary} {name}", reasons[0])
        elif kind == "pyfile":
            if rest not in p.tests and (REPO / rest).exists():
                p.tests.add(rest)
                p.why(rest, "its Rust " + reasons[0])
        elif kind == "py":
            if rest.split("::")[0] in p.tests:
                continue
            if _defined(rest):
                p.nodes.add(rest)
                p.why(rest, reasons[0])
            elif (REPO / rest.split("::")[0]).exists():
                p.tests.add(rest.split("::")[0])
                p.why(rest.split("::")[0], f"{rest} is gone from it; " + reasons[0])
    return p


# The cargo profile of `--extended`'s Rust tests: the gate's (scripts/gate.sh's
# `test_profile`), so a worker's run matches the gate's. At the dev profile's
# opt-level 0 a Monte Carlo test of the ignored tier (garch's
# `vol02_iid_heavy_tail_start_rate_respects_fable_f5_bound`) ran past 36
# minutes; the essentials tier stays on dev, whose rebuild is the faster.
TEST_PROFILE = "test-opt"


def cargo_test(*, extended: bool) -> list[str]:
    """The `cargo test` command's head: the gate's profile under `--extended`."""
    return ["cargo", "test", *(["--profile", TEST_PROFILE] if extended else [])]


def rust_steps(p: Plan, *, extended: bool) -> list[list[str]]:
    """`cargo test` for the single Rust tests, one run a test binary; a
    binary with more than `WHOLE_BINARY_FROM` of them runs whole."""
    steps = []
    for binary in sorted(p.rust_tests):
        crate, _, target = binary.partition("::")
        if not target:
            which = ["--lib"]
        elif target.startswith("bin/"):
            which = ["--bin", target.removeprefix("bin/")]
        elif "/" in target:
            continue
        else:
            which = ["--test", target]
        names = sorted(p.rust_tests[binary])
        flags = ["--include-ignored"] if extended else []
        filters = [] if len(names) > WHOLE_BINARY_FROM else ["--exact", *names]
        steps.append([*cargo_test(extended=extended), "-p", crate, *which, "--", *flags, *filters])
    return steps


def changed(base: str) -> list[str]:
    """The paths changed since `base`: committed, staged, edited and untracked."""

    def git(*args: str) -> list[str]:
        res = subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, encoding="utf-8", check=True
        )
        return [line for line in res.stdout.splitlines() if line]

    return sorted(
        set(git("diff", "--name-only", base))
        | set(git("ls-files", "--others", "--exclude-standard"))
    )


def default_base() -> str:
    """The merge-base with the branch's upstream when that is a `main`
    (a slot's branch tracks `rheon/main`), else with `main`."""
    up = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}"],
        cwd=REPO, capture_output=True, text=True, encoding="utf-8", check=False,
    ).stdout.strip()  # fmt: skip
    other = up if up.endswith("/main") else "main"
    res = subprocess.run(
        ["git", "merge-base", "HEAD", other],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return res.stdout.strip()


def log_path() -> Path:
    """`.claude/coord/test-impact/selections.jsonl` in the main checkout."""
    if os.environ.get(LOG):
        return Path(os.environ[LOG])
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=REPO, capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout.strip()  # fmt: skip
    return Path(common).parent / ".claude" / "coord" / "test-impact" / "selections.jsonl"


def record(entry: dict) -> None:
    """Append one run's selection to the log; a log that cannot be written
    costs the run nothing."""
    try:
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
    except OSError as e:
        print(f"quick: could not log the selection: {e}")


def _marks(extended: bool) -> str:
    return (
        "not soak and not oracle_grid"
        if extended
        else "not extended and not soak and not oracle_grid"
    )


def static_files() -> list[str]:
    """The test files holding the static checks (`tests/static_checks.py`)."""
    res = subprocess.run(
        [sys.executable, str(TESTS / "static_checks.py")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return res.stdout.split()


def static_step(*, extended: bool) -> tuple[list[str], dict[str, str]]:
    """The static checks, as `gate.sh` runs them first: the tests that need
    no build, with the extension unimportable (`RHEON_STATIC_CHECKS=1`) in
    their process and in every interpreter they start (`tests/_site/static`
    first on PYTHONPATH), on every run whatever the branch changed. The command and the
    environment it adds."""
    cmd = ["uv", "run", "--no-sync", "pytest", "-q", "-n", "4", "--dist", "worksteal"]
    cmd += ["-m", f"{_marks(extended)} and static", *static_files()]
    path = [str(TESTS / "_site" / "static"), os.environ.get("PYTHONPATH", "")]
    return cmd, {"RHEON_STATIC_CHECKS": "1", "PYTHONPATH": os.pathsep.join(p for p in path if p)}


def pytest_steps(p: Plan, *, extended: bool, workers: str) -> list[tuple[list[str], set[int]]]:
    """The pytest runs for `p`, each with the exit codes that pass. Past
    `PARALLEL_FROM` files the tests run in `workers` processes, and the
    `serial` ones, which measure their own process's memory, are left out
    of that run and run afterwards in one process, as `gate.sh` runs them;
    that run passes when it selects none (pytest's exit 5). The static
    checks ran first (`static_step`), so these leave them out; a run that
    selects nothing else passes too."""
    marks = f"{_marks(extended)} and not static"
    pytest = ["uv", "run", "--no-sync", "pytest", "-q"]
    if len(p.tests) + len(p.nodes) <= PARALLEL_FROM:
        return [([*pytest, "-m", marks, *p.pytest_args()], {0, 5})]
    parallel = ["-n", workers, "--dist", "worksteal"]
    return [
        ([*pytest, *parallel, "-m", f"{marks} and not serial", *p.pytest_args()], {0, 5}),
        ([*pytest, "-m", f"{marks} and serial", *p.pytest_args()], {0, 5}),
    ]


def find_map(args: argparse.Namespace, base: str) -> tuple[test_impact.Map | None, str]:
    """The test-impact map for `base`, and where it came from."""
    if args.no_map:
        return None, "not asked for (--no-map)"
    path = args.map or test_impact.fetch(base, quiet=True)
    if path is None:
        return None, "none reachable for the base: the name map alone"
    try:
        return test_impact.Map.load(Path(path)), str(path)
    except (OSError, ValueError) as e:
        return None, f"unreadable ({e}): the name map alone"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", help="the commit to diff against; default the merge-base with main")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and run nothing")
    ap.add_argument(
        "--extended", action="store_true", help="the extended tests of the mapped files too"
    )
    ap.add_argument("--map", type=Path, help="a test-impact map file, in place of the newest one")
    ap.add_argument("--no-map", action="store_true", help="the name map alone")
    ap.add_argument("paths", nargs="*", help="paths to map instead of the branch's changes")
    args = ap.parse_args()
    started = time.time()
    base = subprocess.run(
        ["git", "rev-parse", args.base or default_base()],
        cwd=REPO, capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout.strip()  # fmt: skip
    paths = args.paths or changed(base)
    p = plan(paths)
    impact_map, source = find_map(args, base)
    impact = None
    if impact_map is not None:
        impact = test_impact.select(impact_map, base, paths)
        p = with_impact(p, impact)
    print(f"quick: {len(paths)} changed paths since {base[:9]}")
    print(f"quick: the test-impact map: {source}")
    if impact is not None and impact.stale_commits is not None:
        print(
            f"quick: the map is {impact.stale_commits} commits touching these files from the base"
        )
    for why in p.everything[:5]:
        print(f"quick: every test: {why}")
    print(f"quick: the static checks first ({len(static_files())} files; tests/static_checks.py)")
    if args.extended:
        print(f"quick: the Rust tests build with the gate's profile, {TEST_PROFILE}")
    for crate in sorted(p.crates):
        print(f"quick: cargo test -p {crate}" + _why(p, crate, args.dry_run))
    for crate, target in sorted(p.targets):
        print(
            f"quick: cargo test -p {crate} --test {target}"
            + _why(p, f"{crate} --test {target}", args.dry_run)
        )
    for binary in sorted(p.rust_tests):
        print(f"quick: {len(p.rust_tests[binary])} tests of {binary}")
        if args.dry_run:
            for name in sorted(p.rust_tests[binary]):
                print(f"quick:     {name}" + _why(p, f"{binary} {name}", True))
    if needs_extension(p):
        why = stale_reason(linked_tree_hash())
        if why is None:
            print("quick: the extension is built from this tree's linked crates: no rebuild")
        else:
            print(f"quick: rebuild the extension: {why}")
    print(f"quick: {len(p.tests)} test files and {len(p.nodes)} single tests")
    if args.dry_run:
        for unit in [*sorted(p.tests), *sorted(p.nodes)]:
            print(f"quick:     {unit}" + _why(p, unit, True))
    if p.guards:
        print(
            f"quick: the oracle hash guard for {len(p.guards)} groups: {' '.join(sorted(p.guards))}"
        )
    for path in p.unmapped:
        print(f"quick: no test maps to {path}; the essentials before the commit cover it")
    if impact is not None:
        for note in impact.notes[:20]:
            print(f"quick: {note}")
    entry = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base": base,
        "head": _head(),
        "changed": paths,
        "extended": args.extended,
        "dry_run": args.dry_run,
        "map": impact_map.commit if impact_map else None,
        "map_source": source,
        "stale_commits": impact.stale_commits if impact else None,
        "everything": p.everything,
        "crates": sorted(p.crates),
        "targets": sorted(f"{c}::{t}" for c, t in p.targets),
        "rust_tests": {b: sorted(n) for b, n in sorted(p.rust_tests.items())},
        "py_files": sorted(p.tests),
        "py_nodes": sorted(p.nodes),
        "static": static_files(),
        "suite": _suite(impact_map),
    }
    if args.dry_run:
        record({**entry, "result": "dry run", "secs": round(time.time() - started, 1)})
        return 0
    rc = run(p, args)
    record(
        {**entry, "result": "pass" if rc == 0 else "fail", "secs": round(time.time() - started, 1)}
    )
    return rc


def _why(p: Plan, unit: str, show: bool) -> str:
    reasons = p.reasons.get(unit)
    return f"  ({'; '.join(reasons)})" if show and reasons else ""


def _head() -> str:
    out = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=REPO, capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout.strip()  # fmt: skip
    return out + ("+dirty" if dirty else "")


def _suite(m: test_impact.Map | None) -> dict[str, int]:
    """How many tests the full suite has, by the map."""
    if m is None:
        return {}
    kinds: dict[str, int] = {}
    for t in m.tests:
        kind = t["id"].split(":", 1)[0]
        kinds[kind] = kinds.get(kind, 0) + 1
    return kinds


def needs_extension(p: Plan) -> bool:
    """Whether a pytest step of the plan imports the extension. The static
    checks do not: they run with it unimportable."""
    return bool(p.tests or p.guards or p.nodes)


def runs_a_binary(p: Plan) -> bool:
    """Whether a test file of the plan runs a binary cargo builds: the command
    line (`rheon_cli`) or an example (`built_executable`). They are built once
    before several processes start, which would else wait for one build's lock."""
    files = {*p.tests, *(n.split("::")[0] for n in p.nodes)}
    return any(re.search(r"\brheon_cli\b|\bbuilt_executable\b", _text(f)) for f in files)


def run(p: Plan, args: argparse.Namespace) -> int:
    """Run the plan: the static checks, the Rust tests, the extension's
    build, pytest. 1 on the first failure."""
    env = dict(os.environ)
    if not args.extended:
        env.setdefault("HYPOTHESIS_PROFILE", "essential")
        env.setdefault("PROPTEST_CASES", "32")
    steps: list[list[str]] = []
    tier = ["--", "--include-ignored"] if args.extended else []
    if p.crates:
        crates = [a for c in sorted(p.crates) for a in ("-p", c)]
        steps.append([*cargo_test(extended=args.extended), *crates, *tier])
    for crate in sorted({c for c, _ in p.targets}):
        targets = [a for c, t in sorted(p.targets) if c == crate for a in ("--test", t)]
        steps.append([*cargo_test(extended=args.extended), "-p", crate, *targets, *tier])
    steps += rust_steps(p, extended=args.extended)
    # The tree is hashed before the build: an edit made while it runs leaves
    # the stamp behind the tree, and the next run builds again.
    tree = linked_tree_hash() if needs_extension(p) else None
    build: list[str] | None = None
    if tree is not None and stale_reason(tree) is not None:
        build = [
            "uv",
            "run",
            "--no-sync",
            "maturin",
            "develop",
            *PROFILE,
            "-m",
            "crates/rheon-py/Cargo.toml",
        ]
        steps.append(build)
    static, static_env = static_step(extended=args.extended)
    runs: list[tuple[list[str], set[int], dict[str, str]]] = [(static, {0}, static_env)]
    runs += [(step, {0}, {}) for step in steps]
    if p.tests or p.guards or p.nodes:
        workers = ""
        if len(p.tests) + len(p.nodes) > PARALLEL_FROM:
            workers = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "workers.py")],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            ).stdout.strip()
        if workers and runs_a_binary(p):
            runs.append((["uv", "run", "--no-sync", "python", "tests/cargo_build.py"], {0}, {}))
        runs += [(s, ok, {}) for s, ok in pytest_steps(p, extended=args.extended, workers=workers)]
    for step, ok, extra in runs:
        shown = "".join(f"{k}={v} " for k, v in extra.items())
        print(f"quick: $ {shown}" + " ".join(step), flush=True)
        if subprocess.run(step, cwd=REPO, env={**env, **extra}, check=False).returncode not in ok:
            print("quick: FAIL")
            return 1
        if step is build and tree is not None:
            write_stamp(tree)
    print("quick: PASS (the mapped tests only; the essentials gate runs on the merged wave)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
