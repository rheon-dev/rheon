"""The tools of the development loop (docs/TESTING.md, "Iterating"): the
compiler cache, the extension's dev build, the parallel gate and
`scripts/quick.sh`. Each is a dev tool on a contributor's machine, so these
hold that none of them reaches what ships or what CI runs, and that each
does what the guide says.
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import time
import tomllib
import uuid
from pathlib import Path

import pytest
import yaml

TIER = "essential"

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((REPO / ".github" / "workflows").glob("*.yml"))
ACTIONS = sorted((REPO / ".github" / "actions").glob("*/action.yml"))
CARGO = tomllib.loads((REPO / "Cargo.toml").read_text(encoding="utf-8"))
GATE = (REPO / "scripts" / "gate.sh").read_text(encoding="utf-8")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # a dataclass looks its module up there
    spec.loader.exec_module(module)
    return module


# --- sccache ---------------------------------------------------------------


def _env_sh(tmp_path: Path, **env: str) -> str:
    """What `source scripts/env.sh` leaves in RUSTC_WRAPPER and
    SCCACHE_CACHE_SIZE, with a stand-in `sccache` first on the PATH."""
    fake = tmp_path / "bin"
    fake.mkdir(exist_ok=True)
    (fake / "sccache").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (fake / "sccache").chmod(0o755)
    base = {
        k: v
        for k, v in os.environ.items()
        if k not in {"CI", "RUSTC_WRAPPER", "SCCACHE_CACHE_SIZE", "RHEON_SCCACHE"}
    }
    base["PATH"] = f"{fake}{os.pathsep}{base['PATH']}"
    script = (
        "source scripts/env.sh >/dev/null 2>&1; "
        'printf "%s|%s" "${RUSTC_WRAPPER-unset}" "${SCCACHE_CACHE_SIZE-unset}"'
    )
    res = subprocess.run(
        ["bash", "-c", script],
        cwd=REPO,
        env={**base, **env},
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return res.stdout


posix_shell = pytest.mark.skipif(
    sys.platform == "win32",
    reason="scripts/env.sh is the POSIX shells' file; Windows sources env.ps1, with no wrapper",
)


@posix_shell
def test_env_sh_turns_sccache_on_when_asked(tmp_path):
    assert _env_sh(tmp_path, RHEON_SCCACHE="1") == "sccache|10G"
    capped = _env_sh(tmp_path, RHEON_SCCACHE="1", SCCACHE_CACHE_SIZE="3G")
    assert capped == "sccache|3G"


@posix_shell
@pytest.mark.parametrize(
    ("env", "why"),
    [
        ({}, "off unless asked: from a new worktree's path it is slower than no cache"),
        ({"RHEON_SCCACHE": "0"}, "the switch, set off"),
        ({"RHEON_SCCACHE": "1", "CI": "true"}, "every CI service sets CI"),
        ({"RHEON_SCCACHE": "1", "RUSTC_WRAPPER": ""}, "a wrapper already chosen"),
    ],
)
def test_env_sh_leaves_sccache_off(tmp_path, env, why):
    wrapper, _ = _env_sh(tmp_path, **env).split("|")
    assert wrapper == env.get("RUSTC_WRAPPER", "unset"), why


def _envs(doc: dict):
    """Every `env:` mapping in a workflow or action: top, jobs and steps."""
    yield doc.get("env") or {}
    for job in (doc.get("jobs") or {}).values():
        yield job.get("env") or {}
        for step in job.get("steps") or []:
            yield step.get("env") or {}
    for step in (doc.get("runs") or {}).get("steps") or []:
        yield step.get("env") or {}


def _steps(doc: dict):
    for job in (doc.get("jobs") or {}).values():
        yield from job.get("steps") or []
    yield from (doc.get("runs") or {}).get("steps") or []


#: The one place a workflow names sccache, and it is not this repository's:
#: maturin-action's own cache of the release wheel's build, on GitHub's
#: runners, which it exports as RUSTC_WRAPPER for that job only (the CLI's
#: step clears it). It predates the local cache and does not read it.
MATURIN_ACTION_CACHE = ("release.yml", "build the wheel")
#: The same step on macOS, with the cache off and the memory guard's wrapper
#: in its place (`scripts/rustc_peak.sh`, which records each rustc's peak).
MATURIN_ACTION_MACOS = ("release.yml", "build the wheel (macOS, each rustc's memory recorded)")


def test_no_workflow_turns_the_local_compiler_cache_on():
    """The cache is for a contributor's machine. A workflow never sets
    RUSTC_WRAPPER to anything, sets no SCCACHE_ variable, installs no
    sccache and runs no script that would turn it on: the scripts CI runs
    source env.sh, which stays off under CI (above)."""
    found = []
    for path in [*WORKFLOWS, *ACTIONS]:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        for env in _envs(doc):
            for key, value in env.items():
                if key == "RUSTC_WRAPPER" and value != "" and "scripts/rustc_peak.sh" not in value:
                    found.append(f"{path.name}: RUSTC_WRAPPER={value!r}")
                if key.startswith("SCCACHE"):
                    found.append(f"{path.name}: {key}")
        for step in _steps(doc):
            text = f"{step.get('uses', '')} {step.get('run', '')}".lower()
            if "sccache" in text:
                found.append(f"{path.name}: {step.get('name')!r} runs or uses sccache")
            where = (path.name, step.get("name"))
            if "sccache" in step.get("with", {}) and where not in (
                MATURIN_ACTION_CACHE,
                MATURIN_ACTION_MACOS,
            ):
                found.append(f"{path.name}: {step.get('name')!r} asks for sccache")
    assert not found, found


# --- the dev-wheel profile ---------------------------------------------------


def test_the_dev_wheel_profile_is_release_without_its_slow_parts():
    dev = CARGO["profile"]["dev-wheel"]
    assert dev == {
        "inherits": "release",
        "lto": False,
        "codegen-units": 256,
        "incremental": True,
        "strip": "none",
    }
    # What the shipped wheel is built with does not move: thin LTO, one
    # codegen unit for every crate (no per-package override), symbols stripped.
    release = dict(CARGO["profile"]["release"])
    assert release == {"lto": "thin", "codegen-units": 1, "strip": "symbols"}


#: A build with the dev profile, as a command line or an argument list.
BUILDS_DEV = re.compile(r"""--profile["',\s]+dev-wheel""")


def test_what_ships_and_what_gates_a_push_build_release():
    """The dev build is for the loop inside a task alone: the gate's own
    build, every workflow and the release build the extension `--release`,
    and nothing but `scripts/quick.py` builds with the dev profile."""
    assert "maturin develop --release" in GATE
    for path in [*WORKFLOWS, *ACTIONS]:
        assert "dev-wheel" not in path.read_text(encoding="utf-8"), path.name
    named = sorted(
        p.relative_to(REPO).as_posix()
        for p in (REPO / "scripts").glob("*")
        if p.is_file() and BUILDS_DEV.search(p.read_text(encoding="utf-8", errors="replace"))
    )
    # quick.py (iteration loop), main_wheel.sh (shared local baseline wheel),
    # and test_impact.py (instrumented coverage-map wheel) are local/map tools,
    # never shipped or used by the release or pre-push gate.
    assert set(named) <= {"scripts/main_wheel.sh", "scripts/quick.py", "scripts/test_impact.py"}, (
        named
    )


# --- the Rust tests' profiles -------------------------------------------------


def test_the_rust_test_profiles_are_dev_at_opt_level_one():
    """`test-opt` is dev with this workspace's crates at opt-level 1 (the
    dependencies are at 1 under dev already). `mutants` is dev itself, at
    opt-level 0, with incremental builds and no debuginfo: on CI's runners a
    mutant cost the same at opt-level 1, whose baseline took twice as long
    and ran the runner to its memory's edge. Neither changes what decides a
    number: overflow checks and debug assertions stay on."""
    assert CARGO["profile"]["test-opt"] == {"inherits": "dev", "opt-level": 1}
    assert CARGO["profile"]["mutants"] == {
        "inherits": "dev",
        "incremental": True,
        "debug": 0,
    }
    assert CARGO["profile"]["dev"]["incremental"] is False
    for name in ("test-opt", "mutants"):
        for key in ("overflow-checks", "debug-assertions", "lto", "codegen-units"):
            assert key not in CARGO["profile"][name], (name, key)


def test_the_gate_and_ci_build_the_rust_tests_at_opt_level_one_and_the_loop_does_not():
    """The gate, CI's test job and the canary build the Rust tests with
    `--profile test-opt`; `scripts/quick.py`, the loop inside a task, whose
    rebuild after an edit is what it spends its time on, stays on dev, except
    under `--extended`, whose ignored Monte Carlos need the gate's profile."""
    assert "test_profile=test-opt" in GATE
    for name in ("ci.yml", "polars-canary.yml"):
        text = (REPO / ".github" / "workflows" / name).read_text(encoding="utf-8")
        runs = [
            line
            for line in text.splitlines()
            if re.search(r"cargo test\b[^\n]*--workspace", line)
            and not line.lstrip().startswith("#")
        ]
        assert runs and all("--profile test-opt" in line for line in runs), (name, runs)
    quick = (REPO / "scripts" / "quick.py").read_text(encoding="utf-8")
    # Only --extended names the profile (tests/test_test_impact.py holds that the
    # essentials' command carries none).
    assert 'TEST_PROFILE = "test-opt"' in quick


# --- the parallel gate -------------------------------------------------------


@pytest.mark.parametrize(
    ("cores", "load", "expected"),
    [
        (14, 0.3, 8),  # an idle machine: at most eight
        (14, 11.4, 3),  # the other user's jobs on eleven cores
        (14, 13.9, 2),  # a full machine: still two
        (14, 30.0, 2),
        (8, None, 4),  # no load average (Windows): half the cores
        (2, None, 2),
    ],
)
def test_the_worker_count_follows_the_free_cores(cores, load, expected):
    assert _load("workers").workers(cores, load) == expected


def test_the_gate_runs_in_parallel_and_keeps_a_serial_switch():
    assert "--serial) serial=1" in GATE
    assert "python3 scripts/workers.py" in GATE
    # The Python tests: the parallel run leaves the `serial` ones out, and
    # they run afterwards in one process, so between them every test runs.
    assert '-n "$workers" --dist worksteal -m "$marks and not static and not serial"' in GATE
    assert 'pytest_or_none -q -m "$marks and not static and serial"' in GATE
    # nextest where installed, with cargo's doctests beside it, which
    # nextest does not run; `cargo test` otherwise.
    assert (
        'cargo nextest run --cargo-profile "$test_profile" --workspace --exclude rheon-py' in GATE
    )
    assert 'cargo test --profile "$test_profile" --workspace --exclude rheon-py --doc' in GATE


def test_nextest_starts_the_slowest_tests_first():
    """.config/nextest.toml parses and puts the slowest Rust tests first:
    the run lasts at least as long as its slowest test."""
    config = tomllib.loads((REPO / ".config" / "nextest.toml").read_text(encoding="utf-8"))
    overrides = config["profile"]["default"]["overrides"]
    assert [o["priority"] for o in overrides] == [100, 50, 90]
    assert "pool_tests" in overrides[0]["filter"]
    # The four longest of the extended run (2026-12-11, PLAN 592).
    for name in ("hmm::tests_", "a_few_rows_at_a_time", "dist_fit_recovers_from_bounded_extremes"):
        assert name in overrides[2]["filter"], name


def test_the_memory_tests_run_alone():
    """The tests that read their process's memory carry `serial`, so the
    gate runs them after the parallel run, in one process."""
    for path, needle in [
        ("tests/test_ffi_memory.py", "pytest.mark.serial,"),
        ("tests/test_gbdt.py", "@pytest.mark.serial\ndef test_many_builds_do_not_leak"),
    ]:
        assert needle in (REPO / path).read_text(encoding="utf-8"), path


def test_a_cached_download_is_written_whole_or_not_at_all(tmp_path):
    """Several processes share `.cache/`: a reader must never see a file
    another is still writing. The write goes to a file of the writer's own,
    and a failure leaves neither that file nor the cached one behind."""
    import data

    target = tmp_path / "day.parquet"
    seen = []

    def write(tmp: Path) -> None:
        tmp.write_bytes(b"half")
        seen.append(target.exists())
        tmp.write_bytes(b"whole")

    data.write_atomically(target, write)
    assert seen == [False] and target.read_bytes() == b"whole"

    def fails(tmp: Path) -> None:
        tmp.write_bytes(b"half")
        raise OSError("disk full")

    other = tmp_path / "other.parquet"
    with pytest.raises(OSError, match="disk full"):
        data.write_atomically(other, fails)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["day.parquet"]


# --- the static checks --------------------------------------------------------


def _static():
    import static_checks

    return static_checks


def test_the_gate_runs_the_static_checks_first_and_stops_when_they_fail():
    """Before any Rust build or lint, with the extension unimportable, in
    both tiers; a failure ends the gate there. The later pytest runs leave
    the mark out, so between the runs every test runs once."""
    static = GATE.index('step "static checks"')
    assert GATE.index('step "uv lock"') < static
    for later in ('step "cargo fmt"', 'step "cargo clippy"', "maturin=(", 'step "pytest"'):
        assert static < GATE.index(later), later
    assert 'env RHEON_STATIC_CHECKS=1 PYTHONPATH="$PWD/tests/_site/static' in GATE
    assert '-m "$marks and static" "${static_files[@]}"' in GATE
    assert "python3 tests/static_checks.py" in GATE
    stop = GATE.index("stopped before the build", static)
    assert stop < GATE.index('step "cargo fmt"')
    # Every later pytest run leaves the static checks out.
    for run in re.findall(r'^\s*step "pytest[^"]*".*$', GATE, re.M):
        assert "not static" in run, run


def test_every_static_check_exists_and_none_is_serial():
    """A name in the list that matches no test would quietly drop nothing
    and check nothing; a `serial` test would run under xdist."""
    static = _static()
    for path in static.FILES:
        text = (REPO / path).read_text(encoding="utf-8")
        assert not re.search(r"^\s*(@pytest\.mark\.serial|pytestmark\b.*\bserial\b)", text, re.M), (
            path
        )
        for name in static.NEEDS_THE_BUILD.get(path, ()):
            assert re.search(rf"^def {re.escape(name.split('[')[0])}\(", text, re.M), name
    assert set(static.NEEDS_THE_BUILD) <= set(static.FILES)
    assert tuple(sorted(set(static.FILES))) == static.FILES
    assert static.is_static("tests/test_tiers.py::test_x")
    assert static.is_static("tests/test_writing_checks.py::test_writing_ratchet_toml_holds[prose]")
    assert not static.is_static(
        "tests/test_writing_checks.py::test_writing_ratchet_toml_holds[docstrings]"
    )
    assert not static.is_static("tests/test_holt.py::test_x")


def test_the_static_checks_cannot_import_the_extension():
    """Under RHEON_STATIC_CHECKS=1 the extension is unimportable in a child
    interpreter too (tests/_site/sitecustomize.py), and without it nothing
    changes."""
    import child

    on = subprocess.run(
        [sys.executable, "-c", "import rheon._rheon"],
        env=child.env(RHEON_STATIC_CHECKS="1"),
        capture_output=True, text=True, encoding="utf-8", check=False,
    )  # fmt: skip
    assert on.returncode != 0 and "tests/static_checks.py" in on.stderr, on.stderr
    # A child started without tests/child.py's environment, as the gate's
    # static step starts it: tests/_site/static on its path.
    plain = subprocess.run(
        [sys.executable, "-c", "import rheon._rheon"],
        env={**os.environ, "RHEON_STATIC_CHECKS": "1",
             "PYTHONPATH": str(REPO / "tests" / "_site" / "static")},
        capture_output=True, text=True, encoding="utf-8", check=False,
    )  # fmt: skip
    assert plain.returncode != 0 and "tests/static_checks.py" in plain.stderr, plain.stderr
    off = subprocess.run(
        [sys.executable, "-c", "import without_extension as w; print(w.active())"],
        env={**child.env(), "RHEON_STATIC_CHECKS": "0"},
        capture_output=True, text=True, encoding="utf-8", check=True,
    )  # fmt: skip
    assert off.stdout.strip() == "False"


@pytest.mark.parametrize("extended", [False, True])
def test_quick_runs_the_static_checks_first(extended):
    quick = _load("quick")
    cmd, env = quick.static_step(extended=extended)
    assert env["RHEON_STATIC_CHECKS"] == "1"
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(REPO / "tests" / "_site" / "static")
    marks = cmd[cmd.index("-m") + 1]
    assert marks.endswith(" and static") and ("not extended" in marks) != extended
    assert set(_static().FILES) <= set(cmd)


# --- scripts/quick.sh ----------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "crates", "rebuild", "must_run"),
    [
        (
            "crates/rheon-core/src/kalman.rs",
            {"rheon-core"},
            True,
            {"tests/test_kalman.py", "tests/test_kalman_revert.py"},
        ),
        (
            "crates/rheon-core/src/ewcov/par.rs",
            {"rheon-core"},
            True,
            {"tests/test_ew_cov.py", "tests/test_ew_cov_bias.py"},
        ),
        (
            "crates/rheon-core/src/margbins.rs",
            {"rheon-core"},
            True,
            {"tests/test_marginal_bins.py"},
        ),
        ("crates/rheon-polars/src/bank.rs", {"rheon-polars"}, True, {"tests/test_bank.py"}),
        ("crates/rheon-core/tests/golden.rs", {"rheon-core"}, False, set()),
        ("crates/rheon-testkit/src/lib.rs", {"rheon-core"}, False, set()),
        ("crates/rheon-cli/src/main.rs", {"rheon-cli"}, False, {"tests/test_cli_terminal.py"}),
        (
            "python/rheon/gram.py",
            set(),
            False,
            {"tests/test_gram.py", "tests/test_gram_page.py"},
        ),
        ("tests/test_holt.py", set(), False, {"tests/test_holt.py"}),
        ("tests/data.py", set(), False, {"tests/test_data_and_reference.py"}),
        ("docs/TESTING.md", set(), False, {"tests/test_tiers.py"}),
    ],
)
def test_quick_maps_a_changed_path_to_its_tests(path, crates, rebuild, must_run):
    plan = _load("quick").plan([path])
    assert plan.crates == crates
    assert plan.rebuild == rebuild
    assert must_run <= plan.tests, sorted(plan.tests)
    assert not plan.unmapped


@pytest.mark.parametrize("extended", [False, True])
def test_quick_runs_the_serial_tests_alone_after_a_parallel_run(extended):
    """As the gate does: a parallel run leaves the `serial` tests out, and
    they run afterwards in one process, where an empty selection (pytest's
    exit 5) passes (review 2026-12-05, IMP-26 (3): `--extended` ran the
    memory tests under xdist beside other workers)."""
    quick = _load("quick")
    many = quick.plan(["tests/conftest.py"])
    assert len(many.tests) > quick.PARALLEL_FROM
    steps = quick.pytest_steps(many, extended=extended, workers="4")
    (par, par_ok), (alone, alone_ok) = steps
    assert "-n" in par and par[par.index("-m") + 1].endswith(" and not serial")
    assert "-n" not in alone and alone[alone.index("-m") + 1].endswith(" and serial")
    assert par[par.index("-m") + 1].removesuffix(" and not serial") == alone[
        alone.index("-m") + 1
    ].removesuffix(" and serial")
    # The static checks ran first, so a run of nothing else passes.
    assert (par_ok, alone_ok) == ({0, 5}, {0, 5})
    assert " and not static" in par[par.index("-m") + 1]
    few = quick.plan(["tests/test_holt.py"])
    ((one, one_ok),) = quick.pytest_steps(few, extended=extended, workers="4")
    assert "-n" not in one and "serial" not in one[one.index("-m") + 1]
    assert one[one.index("-m") + 1].endswith(" and not static")
    assert one_ok == {0, 5}


def test_the_binaries_the_tests_run_are_built_once_before_several_processes_start():
    """Built by the first test that asks, they keep every other process at
    one lock: 639 s from an empty `target/debug` (2026-12-25)."""
    quick = _load("quick")
    assert quick.runs_a_binary(quick.Plan(tests={"tests/test_holt.py", "tests/test_group_flag.py"}))
    assert quick.runs_a_binary(quick.Plan(nodes={"tests/test_rust_bank.py::test_one"}))
    assert not quick.runs_a_binary(quick.Plan(tests={"tests/test_holt.py"}))
    build = GATE.index("python tests/cargo_build.py")
    assert GATE.index('step "maturin develop"') < build < GATE.index('step "pytest" ')


def test_waiting_openmp_threads_sleep():
    """XGBoost's and LightGBM's would spin, and several processes' hold each
    other up; `tests/conftest.py` says so before either library loads."""
    assert os.environ["OMP_WAIT_POLICY"].upper() == "PASSIVE"


def test_quick_runs_everything_for_a_helper_every_test_runs_under():
    quick = _load("quick")
    every = set(quick._test_files())
    assert quick.plan(["tests/conftest.py"]).tests == every
    assert len(every) > 100


def test_quick_maps_each_path_on_its_own():
    """A path whose tests another path already brought in is mapped, not
    reported as unmapped (the first version compared the plan's size)."""
    plan = _load("quick").plan(["tests/conftest.py", "tests/test_holt.py", "scripts/env.sh"])
    assert plan.unmapped == []
    assert "tests/test_dev_loop.py" in plan.tests  # it names scripts/env.sh


def test_quick_names_what_it_cannot_map():
    # A name made here, so not even this file names it.
    page = f"docs/{uuid.uuid4().hex}.md"
    plan = _load("quick").plan([page])
    assert plan.unmapped == [page] and not plan.tests


def test_quick_runs_the_banks_state_tests_for_a_models_source():
    """A bank fixture freezes every model's state, so a change to a model's
    source in `rheon-core` can move `rheon-polars`' state tests while every
    `rheon-core` test passes (an `sgd` change moved `bank_refit` and the loop
    passed). Its source runs them; its own tests do not, and a run of
    `rheon-polars` whole needs no target besides."""
    quick = _load("quick")
    want = {("rheon-polars", t) for t in quick.STATE_TESTS}
    assert ("rheon-polars", "state_fixtures") in want
    for target in want:
        assert (REPO / "crates" / target[0] / "tests" / f"{target[1]}.rs").exists(), target
    assert quick.plan(["crates/rheon-core/src/sgd.rs"]).targets == want
    assert quick.plan(["crates/rheon-core/src/solve/condition.rs"]).targets == want
    assert not quick.plan(["crates/rheon-core/tests/golden.rs"]).targets
    both = quick.plan(["crates/rheon-core/src/sgd.rs", "crates/rheon-polars/src/bank.rs"])
    assert both.crates == {"rheon-core", "rheon-polars"} and not both.targets


def test_quick_runs_the_oracle_hash_guard_for_the_groups_a_change_can_move():
    """A model's source runs the guard for the groups whose id names it; a
    source module that names none, every group; a test file, its own; a
    page, none."""
    quick = _load("quick")
    groups = set(quick.ledger_groups())
    kmeans = quick.plan(["crates/rheon-core/src/kmeans.rs"]).guards
    assert kmeans and all("kmeans" in g for g in kmeans), kmeans
    assert quick.plan(["python/rheon/spec_regimes.py"]).guards >= kmeans
    assert quick.plan(["crates/rheon-core/src/solve.rs"]).guards == groups
    own = quick.plan(["tests/test_truth_recovery.py"]).guards
    assert own and all(g.startswith("truth_recovery.") for g in own), own
    assert not quick.plan(["docs/TESTING.md"]).guards
    args = quick.plan(["crates/rheon-core/src/kmeans.rs"]).pytest_args()
    assert f"{quick.GUARD}[truth_recovery.kmeans_blobs]" in args, args
    whole = quick.plan(["crates/rheon-core/src/kmeans.rs", "tests/test_oracle_ledger.py"])
    assert not [a for a in whole.pytest_args() if "::" in a], "its file runs whole"


def test_quick_runs_the_cross_cutting_files_for_a_model_or_the_plumbing():
    """A change to a model or to the plumbing runs the files that read every
    kind or a page's printed output, which no file name ties to it: a
    `kalman.rs` change broke `test_common_parameters.py`'s weight-`k`
    contract and every branch's run passed (review 584, X5-12). They are
    found by what they do: a sweep of every kind takes the registry's kinds,
    is held to it, or runs the release probe's spec of each; a page's code
    runs under `exec` or its figures come from a
    `scripts/*_experiments.py`."""
    quick = _load("quick")
    cross = quick.cross_cutting()
    every_kind = {
        "tests/test_common_parameters.py",
        "tests/test_weight_scale.py",
        "tests/test_semantics_all_models.py",
        "tests/test_clock_events_every_kind.py",
    }
    pages = {
        "tests/test_docstring_examples.py",
        "tests/test_highlights_page.py",
        "tests/test_kind_pages.py",
        "tests/test_regimes_doc.py",
    }
    assert every_kind | pages | quick.ALSO_CROSS_CUTTING <= cross, sorted(cross)
    for path in [
        "crates/rheon-core/src/kalman.rs",
        "crates/rheon-polars/src/stream/build.rs",
        "crates/rheon-py/src/lib.rs",
        "python/rheon/polars/_bank.py",
    ]:
        assert cross <= quick.plan([path]).tests, path
    # Not for a test of its own, a page, or a Rust test file.
    for path in ["crates/rheon-core/tests/golden.rs", "tests/test_holt.py", "docs/MODELS.md"]:
        assert not cross <= quick.plan([path]).tests, path


def test_quick_maps_a_spec_builders_module_to_its_kinds_tests():
    """`python/rheon/_spec_<kind>.py` builds the kind its name ends in, so
    it runs that kind's tests and its oracle groups, not every group."""
    quick = _load("quick")
    dep = quick.plan(["python/rheon/_spec_dependence.py"])
    assert "tests/test_dependence.py" in dep.tests
    assert dep.guards and dep.guards != set(quick.ledger_groups()), dep.guards
    assert "tests/test_hmm.py" in quick.plan(["python/rheon/_spec_regimes.py"]).tests


def test_quick_runs_the_mutants_report_for_a_file_its_ledger_names():
    """An equivalent mutant's entry finds its line by the code on it, so a
    change to a file `scripts/mutants_equivalent/` names can lapse an
    entry: `tests/test_mutants_report.py` checks every entry still finds
    its line."""
    quick = _load("quick")
    named = quick.mutants_named()
    assert "crates/rheon-polars/src/span.rs" in named
    for path in sorted(named)[:5]:
        assert quick.MUTANTS_REPORT in quick.plan([path]).tests, path
    assert quick.MUTANTS_REPORT not in quick.plan(["crates/rheon-core/tests/golden.rs"]).tests


def test_quick_is_not_the_gate():
    """It says so when it passes, so a green loop is not read as a check."""
    text = (REPO / "scripts" / "quick.py").read_text(encoding="utf-8")
    assert re.search(
        r"PASS \(the mapped tests only; the essentials gate runs on the merged wave\)", text
    )


# --- the extension's stamp (what a reused slot's build was built from) ----------


def _built_tree(tmp_path: Path) -> tuple[Path, Path]:
    """A repository of its own with the files a build is made from, a built
    extension, and a place for the stamp."""
    repo = tmp_path / "repo"
    for crate in sorted(_load("quick").IN_THE_EXTENSION | {"rheon-cli", "rheon-bank"}):
        src = repo / "crates" / crate / "src"
        src.mkdir(parents=True)
        (src / "lib.rs").write_text("fn a() {}\n", encoding="utf-8")
        (repo / "crates" / crate / "Cargo.toml").write_text("[package]\n", encoding="utf-8")
    for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml"):
        (repo / name).write_text("x\n", encoding="utf-8")
    (repo / "python" / "rheon").mkdir(parents=True)
    (repo / "python" / "rheon" / "_rheon.abi3.so").write_bytes(b"built from tree one")
    return repo, tmp_path / "venv" / "stamp.json"


def test_a_fresh_slot_builds_once_and_an_unchanged_one_does_not(tmp_path):
    quick = _load("quick")
    repo, stamp = _built_tree(tmp_path)
    tree = quick.linked_tree_hash(repo)
    assert "no stamp" in quick.stale_reason(tree, repo, stamp)
    quick.write_stamp(tree, repo, stamp)
    assert quick.stale_reason(quick.linked_tree_hash(repo), repo, stamp) is None
    assert quick.stale_reason(quick.linked_tree_hash(repo), repo, stamp) is None


def test_the_extension_is_rebuilt_when_a_linked_crate_changes_even_uncommitted(tmp_path):
    quick = _load("quick")
    repo, stamp = _built_tree(tmp_path)
    quick.write_stamp(quick.linked_tree_hash(repo), repo, stamp)
    lib = repo / "crates" / "rheon-core" / "src" / "lib.rs"
    lib.write_text("fn a() { 1; }\n", encoding="utf-8")
    assert "differ" in quick.stale_reason(quick.linked_tree_hash(repo), repo, stamp)
    quick.write_stamp(quick.linked_tree_hash(repo), repo, stamp)
    assert quick.stale_reason(quick.linked_tree_hash(repo), repo, stamp) is None
    # a new file, one deeper down, and a removed one each change it too
    new = repo / "crates" / "rheon-polars" / "src" / "deep" / "x.rs"
    new.parent.mkdir()
    new.write_text("fn b() {}\n", encoding="utf-8")
    assert quick.stale_reason(quick.linked_tree_hash(repo), repo, stamp)
    quick.write_stamp(quick.linked_tree_hash(repo), repo, stamp)
    new.unlink()
    assert quick.stale_reason(quick.linked_tree_hash(repo), repo, stamp)


@pytest.mark.parametrize(
    "path",
    [
        "crates/rheon-cli/src/lib.rs",
        "crates/rheon-bank/src/lib.rs",
        "crates/rheon-core/tests/golden.rs",
        "scripts/quick.py",
        "docs/TESTING.md",
        "tests/test_holt.py",
        "python/rheon/gram.py",
    ],
)
def test_a_change_outside_the_linked_crates_leaves_the_stamp_current(tmp_path, path):
    quick = _load("quick")
    repo, stamp = _built_tree(tmp_path)
    quick.write_stamp(quick.linked_tree_hash(repo), repo, stamp)
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text("changed\n", encoding="utf-8")
    assert quick.stale_reason(quick.linked_tree_hash(repo), repo, stamp) is None


def test_a_build_by_something_else_voids_the_stamp(tmp_path):
    """The gate's `maturin develop`, or another branch's, replaces the file the
    stamp describes: the tree is the same and the build is not its."""
    quick = _load("quick")
    repo, stamp = _built_tree(tmp_path)
    tree = quick.linked_tree_hash(repo)
    quick.write_stamp(tree, repo, stamp)
    (repo / "python" / "rheon" / "_rheon.abi3.so").write_bytes(b"another branch's build!")
    assert "built it since" in quick.stale_reason(tree, repo, stamp)
    (repo / "python" / "rheon" / "_rheon.abi3.so").unlink()
    assert "no extension" in quick.stale_reason(tree, repo, stamp)
    stamp.write_text("{not json", encoding="utf-8")
    (repo / "python" / "rheon" / "_rheon.abi3.so").write_bytes(b"x")
    assert quick.stale_reason(tree, repo, stamp)


def test_an_edit_made_during_a_build_is_not_taken_as_built(tmp_path):
    quick = _load("quick")
    repo, stamp = _built_tree(tmp_path)
    before = quick.linked_tree_hash(repo)  # hashed before the build starts
    (repo / "crates" / "rheon-py" / "src" / "lib.rs").write_text("edited\n", encoding="utf-8")
    quick.write_stamp(before, repo, stamp)  # the build finishes
    assert quick.stale_reason(quick.linked_tree_hash(repo), repo, stamp)


def test_the_stamp_covers_exactly_the_crates_the_extension_links():
    """`IN_THE_EXTENSION` is rheon-py and what it links by path, and the stamp
    is kept out of the tracked tree."""
    quick = _load("quick")
    deps = CARGO["workspace"]["dependencies"]

    def linked(crate: str) -> set[str]:
        manifest = tomllib.loads((REPO / "crates" / crate / "Cargo.toml").read_text("utf-8"))
        out = {crate}
        for name in manifest.get("dependencies", {}):
            if name in deps and "path" in deps[name]:
                out |= linked(name)
        return out

    assert linked("rheon-py") == quick.IN_THE_EXTENSION
    assert quick.STAMP.is_relative_to(REPO / ".venv")


@pytest.mark.parametrize(("stale", "builds"), [(None, False), ("it carries no stamp", True)])
def test_quick_builds_the_extension_when_its_stamp_says_so_and_stamps_the_build(
    monkeypatch, stale, builds
):
    quick = _load("quick")
    ran: list[list[str]] = []
    stamped: list[str] = []

    class Done:
        returncode = 0
        stdout = ""

    monkeypatch.setattr(quick.subprocess, "run", lambda cmd, **_: ran.append(cmd) or Done())
    monkeypatch.setattr(quick, "linked_tree_hash", lambda *_: "tree")
    monkeypatch.setattr(quick, "stale_reason", lambda *_: stale)
    monkeypatch.setattr(quick, "write_stamp", lambda tree, *_: stamped.append(tree))
    plan = quick.plan(["tests/test_holt.py"])  # no source of a linked crate changed
    args = quick.argparse.Namespace(extended=False)
    assert quick.run(plan, args) == 0
    assert any("maturin" in cmd for cmd in ran) == builds
    assert stamped == (["tree"] if builds else [])
    # a plan that runs no pytest imports no extension: nothing to build or stamp
    ran.clear()
    stamped.clear()
    assert quick.run(quick.Plan(crates={"rheon-core"}), args) == 0
    assert not any("maturin" in cmd for cmd in ran) and not stamped


# --- scripts/clear_caches.sh ----------------------------------------------------


def _sandbox(tmp_path: Path) -> tuple[Path, dict[str, str], list[Path], list[Path]]:
    """A copy of the script in a repository of its own, a HOME of its own
    and a stand-in `sccache` that records its calls: the caches it may
    clear, and the files beside them it must not touch."""
    repo, home, bin_ = tmp_path / "repo", tmp_path / "home", tmp_path / "bin"
    (repo / "scripts").mkdir(parents=True)
    script = (REPO / "scripts" / "clear_caches.sh").read_text(encoding="utf-8")
    (repo / "scripts" / "clear_caches.sh").write_text(script, encoding="utf-8")
    bin_.mkdir()
    calls = tmp_path / "sccache-calls"
    (bin_ / "sccache").write_text(f'#!/bin/sh\necho "$@" >> "{calls}"\n', encoding="utf-8")
    (bin_ / "sccache").chmod(0o755)
    sccache_dir = home / "sccache-cache"
    caches = [
        repo / "target" / "debug" / "a.rlib",
        repo / "target" / "dev-wheel" / "b.so",
        sccache_dir / "0" / "entry",
    ]
    kept = [
        repo / ".cache" / "BTCUSDT.parquet",
        repo / ".hypothesis" / "examples" / "x",
        repo / "src.rs",
        home / "Library" / "Caches" / "other" / "y",
        tmp_path / "outside",
    ]
    for f in [*caches, *kept]:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * 2048)
    env = {
        "PATH": f"{bin_}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(home),
        "SCCACHE_DIR": str(sccache_dir),
    }
    return repo, env, caches, kept


def _clear(repo: Path, env: dict[str, str], *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(repo / "scripts" / "clear_caches.sh"), *args],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


@posix_shell
def test_clear_caches_dry_run_removes_nothing(tmp_path):
    repo, env, caches, kept = _sandbox(tmp_path)
    res = _clear(repo, env, "--dry-run")
    assert res.returncode == 0, res.stderr
    assert all(f.exists() for f in [*caches, *kept])
    assert "dry run: nothing removed" in res.stdout
    assert "would free" in res.stdout and str(repo / "target") in res.stdout
    assert not (tmp_path / "sccache-calls").exists(), "a dry run stops no server"


@posix_shell
def test_clear_caches_removes_its_list_and_nothing_else(tmp_path):
    repo, env, caches, kept = _sandbox(tmp_path)
    res = _clear(repo, env)
    assert res.returncode == 0, res.stderr
    assert not any(f.exists() for f in caches), res.stdout
    assert all(f.exists() for f in kept), res.stdout
    assert (tmp_path / "sccache-calls").read_text(encoding="utf-8").split() == ["--stop-server"]
    assert "clear_caches: freed" in res.stdout


@posix_shell
def test_clear_caches_takes_the_test_data_only_when_asked(tmp_path):
    repo, env, _, kept = _sandbox(tmp_path)
    res = _clear(repo, env, "--test-data")
    assert res.returncode == 0, res.stderr
    assert not (repo / ".cache").exists() and not (repo / ".hypothesis").exists()
    rest = [f for f in kept if ".cache" not in f.parts and ".hypothesis" not in f.parts]
    assert all(f.exists() for f in rest)


@posix_shell
def test_clear_caches_stale_removes_only_what_no_build_has_read(tmp_path):
    repo, env, caches, kept = _sandbox(tmp_path)
    old = repo / "target" / "debug" / "deps" / "old-test-binary"
    new = repo / "target" / "debug" / "deps" / "libcurrent.rlib"
    session = repo / "target" / "debug" / "incremental" / "crate-abc" / "s-1" / "dep-graph.bin"
    for f in (old, new, session):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x", encoding="utf-8")
    for f in (old, session):
        os.utime(f, (1_000_000_000, time.time()))  # read long ago, written just now
    res = _clear(repo, env, "--stale", "3")
    assert res.returncode == 0, res.stderr
    assert not old.exists() and not session.exists(), res.stdout
    assert not session.parent.exists(), "an emptied session directory goes too"
    assert new.exists(), "a file a build read lately stays"
    assert all(f.exists() for f in [*caches, *kept]), "--stale touches no whole cache"
    assert "unread for 3 days" in res.stdout
    assert not (tmp_path / "sccache-calls").exists(), "--stale stops no server"


@posix_shell
def test_clear_caches_refuses_a_cache_directory_that_is_not_sccaches(tmp_path):
    repo, env, caches, kept = _sandbox(tmp_path)
    res = _clear(repo, {**env, "SCCACHE_DIR": env["HOME"]})
    assert res.returncode == 2 and "refusing" in res.stderr
    assert all(f.exists() for f in [*caches, *kept])


# --- scripts/slot.sh ------------------------------------------------------------


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout.strip()


def _slot_repo(tmp_path: Path) -> Path:
    """A repository of its own, two commits on `main`, with the slot and
    cache scripts copied in."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    for name in ("slot.sh", "clear_caches.sh"):
        text = (REPO / "scripts" / name).read_text(encoding="utf-8")
        (repo / "scripts" / name).write_text(text, encoding="utf-8")
    (repo / ".gitignore").write_text("/target/\n/.claude/slots/\n", encoding="utf-8")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "one")
    (repo / "a.txt").write_text("two\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "two")
    return repo


def _slot(repo: Path, *args: str, slots: int = 4) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(repo / "scripts" / "slot.sh"), *args],
        cwd=repo,
        env={**os.environ, "RHEON_SLOTS": str(slots)},
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


@posix_shell
def test_a_slot_is_taken_on_its_branch_given_back_and_reused_warm(tmp_path):
    """`take` makes a worktree on a new branch from the base and prints it;
    a second task takes the next slot; past the cap it refuses; `give`
    detaches the slot, and the next `take` reuses it with its target/ --
    the warm build a slot is for -- and the task's branch free to delete."""
    repo = _slot_repo(tmp_path)
    first = _slot(repo, "take", "task-a", "main~1", slots=2)
    assert first.returncode == 0, first.stderr
    one = Path(first.stdout.strip())
    assert one == repo / ".claude" / "slots" / "1"
    assert _git(one, "rev-parse", "--abbrev-ref", "HEAD") == "task-a"
    assert _git(one, "rev-parse", "HEAD") == _git(repo, "rev-parse", "main~1")
    assert _git(repo, "status", "--porcelain") == "", "the slots never show in main"
    (one / "target" / "debug").mkdir(parents=True)
    (one / "target" / "debug" / "warm.rlib").write_bytes(b"x")

    second = _slot(repo, "take", "task-b", slots=2)
    assert Path(second.stdout.strip()) == repo / ".claude" / "slots" / "2"
    full = _slot(repo, "take", "task-c", slots=2)
    assert full.returncode == 1 and "all 2 slots are taken" in full.stderr
    listed = _slot(repo, "list", slots=2).stdout
    assert "1 taken by task-a" in listed and "2 taken by task-b" in listed

    gave = _slot(repo, "give", "1", slots=2)
    assert gave.returncode == 0, gave.stderr
    _git(repo, "branch", "-D", "task-a")  # detached, so the branch can go
    again = _slot(repo, "take", "task-c", slots=2)
    assert Path(again.stdout.strip()) == one
    assert _git(one, "rev-parse", "--abbrev-ref", "HEAD") == "task-c"
    assert _git(one, "rev-parse", "HEAD") == _git(repo, "rev-parse", "main")
    assert (one / "target" / "debug" / "warm.rlib").exists(), "the build stays warm"


@posix_shell
def test_a_branch_taken_again_keeps_its_commits(tmp_path):
    """A task resumed in a slot after its slot was given back gets its
    branch where it stands, not reset to the base (2026-11-16: `-B` reset a
    retaken branch to main and its commits had to be recovered)."""
    repo = _slot_repo(tmp_path)
    one = Path(_slot(repo, "take", "task-a", "main~1").stdout.strip())
    (one / "b.txt").write_text("work\n", encoding="utf-8")
    _git(one, "add", "-A")
    _git(one, "commit", "-q", "-m", "work")
    work = _git(one, "rev-parse", "HEAD")
    assert _slot(repo, "give", "1").returncode == 0
    again = _slot(repo, "take", "task-a", "main")
    assert again.returncode == 0, again.stderr
    there = Path(again.stdout.strip())
    assert _git(there, "rev-parse", "--abbrev-ref", "HEAD") == "task-a"
    assert _git(there, "rev-parse", "HEAD") == work


@posix_shell
def test_a_slot_with_uncommitted_work_is_neither_given_back_nor_taken_over(tmp_path):
    repo = _slot_repo(tmp_path)
    one = Path(_slot(repo, "take", "task-a").stdout.strip())
    (one / "a.txt").write_text("edited\n", encoding="utf-8")
    res = _slot(repo, "give", "1")
    assert res.returncode == 1 and "uncommitted work" in res.stderr
    assert "1 taken by task-a" in _slot(repo, "list").stdout
    # Freed by hand with the edit still there: a new task does not take it over.
    lock = Path(_git(repo, "rev-parse", "--git-common-dir"))
    lock = (repo / lock if not lock.is_absolute() else lock) / "slots" / "1"
    lock.unlink()
    res = _slot(repo, "take", "task-b", slots=1)
    assert res.returncode == 1 and "uncommitted work" in res.stderr
    assert (one / "a.txt").read_text(encoding="utf-8") == "edited\n"


@posix_shell
def test_clear_caches_keeps_the_slots_warm_unless_asked(tmp_path):
    repo = _slot_repo(tmp_path)
    one = Path(_slot(repo, "take", "task-a").stdout.strip())
    other = tmp_path / "other"
    _git(repo, "worktree", "add", "-q", "--detach", str(other), "main")
    slot_build, other_build = one / "target" / "x.rlib", other / "target" / "y.rlib"
    for f in (slot_build, other_build):
        f.parent.mkdir(parents=True)
        f.write_bytes(b"x" * 2048)
    env = {**os.environ, "SCCACHE_DIR": str(tmp_path / "sccache")}
    run = lambda *a: subprocess.run(  # noqa: E731
        ["bash", str(repo / "scripts" / "clear_caches.sh"), *a],
        cwd=repo, env=env, capture_output=True, text=True, encoding="utf-8", check=False,
    )  # fmt: skip
    res = run("--worktrees")
    assert res.returncode == 0, res.stderr
    assert not other_build.exists() and slot_build.exists(), res.stdout
    res = run("--slots")
    assert res.returncode == 0, res.stderr
    assert not slot_build.exists(), res.stdout


@posix_shell
def test_a_slot_is_never_taken_on_a_branch_another_worktree_holds(tmp_path):
    """`git checkout -B` does not refuse a branch checked out elsewhere, as a
    plain checkout does, so two worktrees could share one branch and a
    commit in either leave the other's tree behind its HEAD (review 8, E-1).
    `take` refuses the branch, names the worktree that holds it and leaves
    no lock behind."""
    repo = _slot_repo(tmp_path)
    held = tmp_path / "wt-x"
    _git(repo, "worktree", "add", "-q", "-b", "task-x", str(held), "main")
    common = Path(_git(repo, "rev-parse", "--git-common-dir"))
    locks = (common if common.is_absolute() else repo / common) / "slots"
    for branch, holder in (("task-x", held), ("main", repo)):
        res = _slot(repo, "take", branch)
        assert res.returncode == 1, (branch, res.stdout, res.stderr)
        assert f"{branch} is checked out at {holder.resolve()}" in res.stderr, res.stderr
        assert not any(locks.glob("*")), f"{branch}: a lock was left behind"
        assert not (repo / ".claude" / "slots" / "1" / ".git").exists(), branch
    # A slot's own branch: given back without detaching (the lock removed by
    # hand), the slot may be taken again on the branch it holds.
    one = Path(_slot(repo, "take", "task-a").stdout.strip())
    (locks / "1").unlink()
    again = _slot(repo, "take", "task-a")
    assert again.returncode == 0, again.stderr
    assert Path(again.stdout.strip()) == one
    # And another slot's branch is refused, naming that slot.
    res = _slot(repo, "take", "task-a")
    assert res.returncode == 1 and f"is checked out at {one.resolve()}" in res.stderr


@posix_shell
def test_clear_caches_run_from_a_slot_keeps_the_other_slots_warm(tmp_path):
    """Run from inside a slot, `--worktrees` once took every other slot for
    an ordinary worktree, since it matched the slots against its own
    checkout (review 8, E-3: 186 GB of warm builds on this machine). The
    slots belong to the main checkout wherever the script runs from."""
    repo = _slot_repo(tmp_path)
    one = Path(_slot(repo, "take", "task-a").stdout.strip())
    two = Path(_slot(repo, "take", "task-b").stdout.strip())
    other = tmp_path / "other"
    _git(repo, "worktree", "add", "-q", "--detach", str(other), "main")
    for wt in (repo, one, two, other):
        (wt / "target").mkdir()
        (wt / "target" / "x.rlib").write_bytes(b"x" * 2048)
    env = {**os.environ, "SCCACHE_DIR": str(tmp_path / "sccache")}

    def listed(*args: str) -> set[Path]:
        res = subprocess.run(
            ["bash", str(one / "scripts" / "clear_caches.sh"), "--dry-run", *args],
            cwd=one, env=env, capture_output=True, text=True, encoding="utf-8", check=False,
        )  # fmt: skip
        assert res.returncode == 0, res.stderr
        return {
            Path(line.split()[-1]).parent
            for line in res.stdout.splitlines()
            if line.startswith("would free") and line.split()[-1].endswith("/target")
        }

    # Nor the main checkout's, where the coordinator's gate builds (task 269,
    # the second look): only a run from the main checkout clears it.
    assert listed("--worktrees") == {one, other}
    assert listed("--slots") == {one, two}
    assert listed("--worktrees", "--slots") == {one, two, other}
    assert all((wt / "target" / "x.rlib").exists() for wt in (repo, one, two, other))


@posix_shell
@pytest.mark.parametrize(("tier", "rc"), [("essentials", 0), ("extended", 5)])
def test_an_empty_serial_selection_passes_only_in_the_essentials(tmp_path, tier, rc):
    """pytest exits 5 when no test is selected. The essentials hold no
    `serial` test, so there that is no failure; the extended tier holds the
    memory tests, where an empty selection is a mark gone wrong (review 8,
    E-8). The gate's own function, run with a stand-in `uv` that selects
    nothing."""
    m = re.search(r"^pytest_or_none\(\) \{\n.*?^\}\n", GATE, re.M | re.S)
    assert m, "the gate defines pytest_or_none"
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "uv").write_text("#!/bin/sh\nexit 5\n", encoding="utf-8")
    (fake / "uv").chmod(0o755)
    res = subprocess.run(
        ["bash", "-c", f'tier={tier}\n{m.group(0)}pytest_or_none -q -m serial; echo "rc=$?"'],
        env={**os.environ, "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True, text=True, encoding="utf-8", check=False,
    )  # fmt: skip
    assert res.stdout.strip().splitlines()[-1] == f"rc={rc}", (res.stdout, res.stderr)


# --- scripts/coord_check.sh and the root-sync hook -------------------------------


def _coord_repo(tmp_path: Path) -> Path:
    """A main checkout with a bare `rheon` remote, on `main` at rheon/main,
    with slot.sh, coord_check.sh and the root-sync hook copied in."""
    repo = _slot_repo(tmp_path)
    for name in ("slot.sh", "coord_check.sh"):
        (repo / "scripts" / name).write_text(
            (REPO / "scripts" / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    (repo / ".claude" / "hooks").mkdir(parents=True)
    hook = repo / ".claude" / "hooks" / "root_sync.sh"
    hook.write_text(
        (REPO / ".claude" / "hooks" / "root_sync.sh").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (repo / "CLAUDE.md").write_text("rules\n", encoding="utf-8")
    (repo / ".gitignore").write_text(
        "/target/\n/.claude/slots/\n/.claude/hooks/\n", encoding="utf-8"
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "claude md")
    remote = tmp_path / "rheon.git"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    _git(repo, "remote", "add", "rheon", str(remote))
    _git(repo, "push", "-q", "rheon", "main")
    _git(repo, "fetch", "-q", "rheon")
    return repo


def _coord(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(cwd / "scripts" / "coord_check.sh"), *args],
        cwd=cwd, capture_output=True, text=True, encoding="utf-8", check=False,
    )  # fmt: skip


def _findings(res: subprocess.CompletedProcess) -> list[str]:
    return [ln for ln in res.stdout.splitlines() if ln.startswith("finding: ")]


def _snapshot(repo: Path) -> tuple[str, str, str]:
    return (
        _git(repo, "for-each-ref"),
        _git(repo, "worktree", "list", "--porcelain"),
        _git(repo, "status", "--porcelain", "--ignored"),
    )


@posix_shell
def test_coord_check_passes_a_clean_setup_and_changes_nothing(tmp_path):
    repo = _coord_repo(tmp_path)
    one = Path(_slot(repo, "take", "task-a").stdout.strip())
    (repo / "scratch.txt").write_text("untracked\n", encoding="utf-8")
    before = _snapshot(repo)
    res = _coord(one, "--no-fetch")  # from a slot: the main checkout is the first worktree
    assert res.returncode == 0, res.stdout + res.stderr
    assert "coord_check: clean" in res.stdout and _findings(res) == []
    assert "note: main checkout has untracked: " in res.stdout and "scratch.txt" in res.stdout
    assert _snapshot(repo) == before, "a check leaves every ref, worktree and file as it was"
    assert _coord(repo).returncode == 0, "and with the fetch, the same"


@posix_shell
def test_coord_check_finds_a_branch_in_two_worktrees(tmp_path):
    repo = _coord_repo(tmp_path)
    _slot(repo, "take", "task-a")
    other = tmp_path / "other"
    _git(
        repo, "worktree", "add", "-q", "-f", str(other), "task-a"
    )  # -f: git's own refusal, overridden
    res = _coord(repo, "--no-fetch")
    assert res.returncode == 1
    assert any("branch task-a is checked out in two worktrees" in f for f in _findings(res)), (
        res.stdout
    )


@posix_shell
def test_coord_check_finds_a_branch_ref_moved_under_a_worktree(tmp_path):
    """A second worktree reset the branch a slot holds: the slot's HEAD is now
    a newer commit while its index and files are still the old one, so every
    change between them reads as staged."""
    repo = _coord_repo(tmp_path)
    one = Path(_slot(repo, "take", "task-a").stdout.strip())
    other = tmp_path / "other"
    _git(repo, "worktree", "add", "-q", "--detach", str(other), "main")
    for i in range(250):
        (other / f"f{i}.txt").write_text("x\n", encoding="utf-8")
    _git(other, "add", "-A")
    _git(other, "commit", "-q", "-m", "many files")
    _git(repo, "update-ref", "refs/heads/task-a", _git(other, "rev-parse", "HEAD"))
    assert len(_git(one, "diff", "--cached", "--name-only").splitlines()) == 250
    res = _coord(repo, "--no-fetch")
    assert res.returncode == 1
    assert any("suspicious" in f and "250 staged" in f and "task-a" in f for f in _findings(res)), (
        res.stdout
    )


@posix_shell
def test_coord_check_finds_a_slot_record_that_does_not_match_its_checkout(tmp_path):
    repo = _coord_repo(tmp_path)
    one = Path(_slot(repo, "take", "task-a").stdout.strip())
    two = Path(_slot(repo, "take", "task-b").stdout.strip())
    locks = repo / ".git" / "slots"
    (locks / "1").write_text("task-x 2026-01-01T00:00:00Z\n", encoding="utf-8")
    _git(two, "checkout", "-q", "--detach")  # task-b's slot, left detached by hand
    res = _coord(repo, "--no-fetch")
    found = _findings(res)
    assert res.returncode == 1
    assert any("slot 1: record says task-x, checked out is task-a" in f for f in found), res.stdout
    assert any("slot 2: record says task-b, checked out is a detached HEAD" in f for f in found), (
        res.stdout
    )
    # `list` marks the same two.
    listed = _slot(repo, "list").stdout
    assert "MISMATCH: the record says task-x" in listed and "now: task-a @ " in listed
    assert "MISMATCH: the record says task-b" in listed and "now: detached @ " in listed
    # A free slot with a branch checked out is drift too.
    (locks / "1").unlink()
    assert any("slot 1 has no record" in f for f in _findings(_coord(repo, "--no-fetch")))
    assert "MISMATCH: free, but a branch is checked out" in _slot(repo, "list").stdout
    assert one.exists()


@posix_shell
def test_coord_check_finds_a_main_checkout_off_rheon_main(tmp_path):
    repo = _coord_repo(tmp_path)
    (repo / "CLAUDE.md").write_text("changed\n", encoding="utf-8")
    res = _coord(repo, "--no-fetch")
    assert res.returncode == 1 and any("1 tracked change" in f for f in _findings(res)), res.stdout
    _git(repo, "commit", "-q", "-am", "work in the root")
    found = _findings(_coord(repo, "--no-fetch"))
    assert any("not rheon/main" in f and "0 behind, 1 ahead" in f for f in found), found
    _git(repo, "switch", "-q", "-c", "side")
    assert any("is on side (" in f for f in _findings(_coord(repo, "--no-fetch")))


@posix_shell
def test_coord_check_finds_a_taken_slot_behind_on_claude_md(tmp_path):
    repo = _coord_repo(tmp_path)
    merged = Path(_slot(repo, "take", "task-merged").stdout.strip())
    behind = Path(_slot(repo, "take", "task-behind").stdout.strip())
    (behind / "work.txt").write_text("work\n", encoding="utf-8")
    _git(behind, "add", "-A")
    _git(behind, "commit", "-q", "-m", "unmerged work")
    # rheon/main moves on, with a new rule.
    (repo / "CLAUDE.md").write_text("a new rule\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "a rule")
    _git(repo, "push", "-q", "rheon", "main")
    res = _coord(repo)  # with the fetch
    found = _findings(res)
    assert res.returncode == 1
    assert any("slot 2 (task-behind) is behind on CLAUDE.md" in f for f in found), res.stdout
    # A slot whose branch is merged is not "behind": it is a note, to give back.
    assert not any("task-merged" in f and "CLAUDE.md" in f for f in found)
    assert "note: slot 1 (task-merged) is merged into rheon/main and clean" in res.stdout
    assert merged.exists()


@posix_shell
def test_coord_check_takes_a_slot_that_changes_claude_md_as_ahead_not_behind(tmp_path):
    # A wave branch carries new rules on top of rheon/main: its CLAUDE.md
    # differs from main's, but it lacks nothing of main's.
    repo = _coord_repo(tmp_path)
    ahead = Path(_slot(repo, "take", "wave-ahead").stdout.strip())
    (ahead / "CLAUDE.md").write_text("main's rules and a new one\n", encoding="utf-8")
    _git(ahead, "commit", "-q", "-am", "a new rule on the wave")
    res = _coord(repo)
    assert not any("CLAUDE.md" in f for f in _findings(res)), res.stdout
    # Once main changes CLAUDE.md again, the same slot is behind.
    (repo / "CLAUDE.md").write_text("a later rule\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "a later rule")
    _git(repo, "push", "-q", "rheon", "main")
    found = _findings(_coord(repo))
    assert any("slot 1 (wave-ahead) is behind on CLAUDE.md" in f for f in found), found


@posix_shell
def test_coord_check_finds_untracked_files_in_a_taken_slots_source_dirs(tmp_path):
    """Scratch left untracked under crates/ is compiled by the next gate's clippy;
    an ignored file, or one outside the source dirs, is not a finding."""
    repo = _coord_repo(tmp_path)
    one = Path(_slot(repo, "take", "task-a").stdout.strip())
    (one / "crates").mkdir()
    (one / "crates" / "p746.rs").write_text("fn main() {}\n", encoding="utf-8")
    res = _coord(repo, "--no-fetch")
    assert res.returncode == 1
    assert any(
        "slot 1 (task-a) has 1 untracked file(s)" in f and "crates/p746.rs" in f
        for f in _findings(res)
    ), res.stdout
    (one / "crates" / "p746.rs").unlink()
    (one / "target").mkdir()
    (one / "target" / "x.rs").write_text("x\n", encoding="utf-8")  # ignored: /target/
    (one / ".gitignore").write_text("/target/\n", encoding="utf-8")
    (one / "notes.txt").write_text("outside\n", encoding="utf-8")  # untracked, not a source dir
    res = _coord(repo, "--no-fetch")
    assert not any("untracked file(s)" in f for f in _findings(res)), res.stdout


@posix_shell
def test_the_root_sync_hook_fast_forwards_a_clean_main_and_warns_otherwise(tmp_path):
    repo = _coord_repo(tmp_path)
    hook = repo / ".claude" / "hooks" / "root_sync.sh"
    env = {**os.environ, "CLAUDE_PROJECT_DIR": str(repo)}

    def run(cwd: Path, project: Path = repo) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(hook)], input="{}", cwd=cwd,
            env={**env, "CLAUDE_PROJECT_DIR": str(project)},
            capture_output=True, text=True, encoding="utf-8", check=False,
        )  # fmt: skip

    # Nothing to do: silent, exit 0.
    res = run(repo)
    assert (res.returncode, res.stdout, res.stderr) == (0, "", "")
    # rheon/main moves: a clean root on main fast-forwards, and says when CLAUDE.md changed.
    pusher = tmp_path / "pusher"
    _git(tmp_path, "clone", "-q", str(tmp_path / "rheon.git"), str(pusher))
    (pusher / "CLAUDE.md").write_text("a new rule\n", encoding="utf-8")
    _git(pusher, "commit", "-q", "-am", "a rule")
    _git(pusher, "push", "-q", "origin", "HEAD:main")
    res = run(repo)
    assert res.returncode == 0 and "CLAUDE.md changed" in res.stdout, res
    assert _git(repo, "rev-parse", "HEAD") == _git(pusher, "rev-parse", "HEAD")
    # In a slot (not the first worktree) it does nothing and says nothing.
    one = Path(_slot(repo, "take", "task-a").stdout.strip())
    (pusher / "b.txt").write_text("b\n", encoding="utf-8")
    _git(pusher, "add", "-A")
    _git(pusher, "commit", "-q", "-m", "b")
    _git(pusher, "push", "-q", "origin", "HEAD:main")
    before = _git(repo, "rev-parse", "HEAD")
    res = run(one, project=one)
    assert (res.returncode, res.stdout) == (0, "") and _git(repo, "rev-parse", "HEAD") == before
    # A root with tracked changes, or off main, is warned about and left alone.
    (repo / "CLAUDE.md").write_text("dirty\n", encoding="utf-8")
    res = run(repo)
    assert res.returncode == 0 and "tracked changes" in res.stdout and res.stdout.count("\n") == 1
    assert _git(repo, "rev-parse", "HEAD") == before
    _git(repo, "checkout", "-q", "--", "CLAUDE.md")
    _git(repo, "switch", "-q", "-c", "side")
    res = run(repo)
    assert (
        res.returncode == 0 and "is on side, not main" in res.stdout and res.stdout.count("\n") == 1
    )
    # An untracked file at a path rheon/main adds blocks the fast-forward: it is
    # named, left alone, and the root moves once it is out of the way.
    _git(repo, "switch", "-q", "main")
    (pusher / "hook.py").write_text("tracked\n", encoding="utf-8")
    _git(pusher, "add", "-A")
    _git(pusher, "commit", "-q", "-m", "hook")
    _git(pusher, "push", "-q", "origin", "HEAD:main")
    (repo / "hook.py").write_text("an older copy\n", encoding="utf-8")
    res = run(repo)
    assert res.returncode == 0 and res.stdout.count("\n") == 1, res
    assert "untracked files at paths it adds: hook.py" in res.stdout, res
    assert (repo / "hook.py").read_text(encoding="utf-8") == "an older copy\n"
    assert _git(repo, "rev-parse", "HEAD") == before
    (repo / "hook.py").unlink()
    res = run(repo)
    assert res.returncode == 0 and _git(repo, "rev-parse", "HEAD") == _git(
        pusher, "rev-parse", "HEAD"
    )
    # A failed fetch never fails the session.
    _git(repo, "remote", "set-url", "rheon", str(tmp_path / "nowhere.git"))
    res = run(repo)
    assert res.returncode == 0 and "fetch rheon failed" in res.stdout
