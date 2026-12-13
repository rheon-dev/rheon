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
test the old binary, and a change in a crate with Rust tests runs that
crate's `cargo test`. Python test files run at the essentials tier unless
`--extended` is given.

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
| a file `scripts/mutants_equivalent.toml` names | also `tests/test_mutants_report.py` |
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
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TESTS = REPO / "tests"

#: Helpers every test runs under: a change to one can move any test.
EVERYWHERE = {"tests/conftest.py", "tests/tiers.py"}

#: The crates with Rust tests; `rheon-py` has none (its test binaries
#: would link libpython), so a change there rebuilds the extension only.
RUST_TESTED = {"rheon-core", "rheon-polars", "rheon-cli", "rheon-bench", "rheon-bank"}

#: A crate whose only user is another crate's tests: a change to it runs
#: those tests (`rheon-testkit`, the state decoding of rheon-core's tests).
TESTS_OF = {"rheon-testkit": "rheon-core"}

#: The crates the extension links, so a source change there rebuilds it.
IN_THE_EXTENSION = {"rheon-core", "rheon-polars", "rheon-py"}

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

#: Past this many test files, pytest runs them in several processes.
PARALLEL_FROM = 8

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
MUTANTS_EQUIVALENT = "scripts/mutants_equivalent.toml"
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

    def pytest_args(self) -> list[str]:
        """The test files, and the guard's groups unless its file runs whole."""
        guards = [] if GUARD.split("::")[0] in self.tests else sorted(self.guards)
        return sorted(self.tests) + [f"{GUARD}[{g}]" for g in guards]


def _test_files() -> list[str]:
    return sorted(f"tests/{p.name}" for p in TESTS.glob("test_*.py"))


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
    """The source files `scripts/mutants_equivalent.toml` names."""
    return set(re.findall(r'^file = "([^"]+)"', _text(MUTANTS_EQUIVALENT), re.M))


def naming(path: str) -> set[str]:
    """The test files that name `path`: its repo path, or its file name when
    that is distinctive."""
    name = Path(path).name
    needles = [path]
    if name not in GENERIC and len(Path(name).stem) >= 4:
        needles.append(name)
    return {t for t in _test_files() if t != path and any(n in _text(t) for n in needles)}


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
    return out


def plan(paths: list[str]) -> Plan:
    """Map changed repo-relative paths to what covers them. A path that
    maps to nothing is listed in `unmapped`, whatever the others map to."""
    out = Plan()
    for path in paths:
        one = _one(path)
        if not (one.crates or one.rebuild or one.tests):
            out.unmapped.append(path)
        out.crates |= one.crates
        out.targets |= one.targets
        out.rebuild |= one.rebuild
        out.tests |= one.tests
        out.guards |= one.guards
    # A crate run whole runs its targets already.
    out.targets = {(c, t) for c, t in out.targets if c not in out.crates}
    return out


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
    res = subprocess.run(
        ["git", "merge-base", "HEAD", "main"],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return res.stdout.strip()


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
    cmd = ["uv", "run", "pytest", "-q", "-n", "4", "--dist", "worksteal"]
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
    pytest = ["uv", "run", "pytest", "-q"]
    if len(p.tests) <= PARALLEL_FROM:
        return [([*pytest, "-m", marks, *p.pytest_args()], {0, 5})]
    parallel = ["-n", workers, "--dist", "worksteal"]
    return [
        ([*pytest, *parallel, "-m", f"{marks} and not serial", *p.pytest_args()], {0, 5}),
        ([*pytest, "-m", f"{marks} and serial", *p.pytest_args()], {0, 5}),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", help="the commit to diff against; default the merge-base with main")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and run nothing")
    ap.add_argument(
        "--extended", action="store_true", help="the extended tests of the mapped files too"
    )
    ap.add_argument("paths", nargs="*", help="paths to map instead of the branch's changes")
    args = ap.parse_args()
    paths = args.paths or changed(args.base or default_base())
    p = plan(paths)
    print(f"quick: {len(paths)} changed paths")
    print(f"quick: the static checks first ({len(static_files())} files; tests/static_checks.py)")
    for crate in sorted(p.crates):
        print(f"quick: cargo test -p {crate}")
    for crate, target in sorted(p.targets):
        print(f"quick: cargo test -p {crate} --test {target}")
    if p.rebuild:
        print("quick: rebuild the extension")
    print(
        f"quick: {len(p.tests)} test files" + (": " + " ".join(sorted(p.tests)) if p.tests else "")
    )
    if p.guards:
        print(
            f"quick: the oracle hash guard for {len(p.guards)} groups: {' '.join(sorted(p.guards))}"
        )
    for path in p.unmapped:
        print(f"quick: no test maps to {path}; the essentials before the commit cover it")
    if args.dry_run:
        return 0

    env = dict(os.environ)
    if not args.extended:
        env.setdefault("HYPOTHESIS_PROFILE", "essential")
        env.setdefault("PROPTEST_CASES", "32")
    steps: list[list[str]] = []
    tier = ["--", "--include-ignored"] if args.extended else []
    if p.crates:
        crates = [a for c in sorted(p.crates) for a in ("-p", c)]
        steps.append(["cargo", "test", *crates, *tier])
    for crate in sorted({c for c, _ in p.targets}):
        targets = [a for c, t in sorted(p.targets) if c == crate for a in ("--test", t)]
        steps.append(["cargo", "test", "-p", crate, *targets, *tier])
    if p.rebuild and (p.tests or p.guards):
        steps.append(
            ["uv", "run", "maturin", "develop", *PROFILE, "-m", "crates/rheon-py/Cargo.toml"]
        )
    static, static_env = static_step(extended=args.extended)
    runs: list[tuple[list[str], set[int], dict[str, str]]] = [(static, {0}, static_env)]
    runs += [(step, {0}, {}) for step in steps]
    if p.tests or p.guards:
        workers = ""
        if len(p.tests) > PARALLEL_FROM:
            workers = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "workers.py")],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            ).stdout.strip()
        runs += [(s, ok, {}) for s, ok in pytest_steps(p, extended=args.extended, workers=workers)]
    for step, ok, extra in runs:
        shown = "".join(f"{k}={v} " for k, v in extra.items())
        print(f"quick: $ {shown}" + " ".join(step), flush=True)
        if subprocess.run(step, cwd=REPO, env={**env, **extra}, check=False).returncode not in ok:
            print("quick: FAIL")
            return 1
    print("quick: PASS (the mapped tests only; the essentials gate runs on the merged wave)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
