"""The two tiers hold together (docs/TESTING.md, "Two tiers"; PLAN task 210).

The essentials gate each commit while a task is in progress; everything runs
before every push, in CI and before a release. These checks keep the split
honest without timing anything (timing is the machine's; the gate prints
it):

- every test module says which tier it is in, and says it truly;
- every ``extended`` mark, and every Rust ``#[ignore]``, gives its reason;
- every hard rule names tests that run in the essentials;
- a plain ``pytest`` is the full run, and every place that runs the full
  tier asks for all of it, the Rust tests the essentials leave out included.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml
from hypothesis import settings

import tiers

TIER = "mixed"

REPO = Path(__file__).resolve().parents[1]
TIERS = {"essential", "extended", "mixed", "soak", "oracle_grid"}
WORKFLOWS = REPO / ".github" / "workflows"
#: What the essentials gate passes pytest; no workflow passes it.
ESSENTIALS_MARKERS = '-m "not extended and not soak and not oracle_grid"'


def _modules() -> list[Path]:
    return sorted((REPO / "tests").glob("test_*.py"))


def _is_mark(node: ast.AST, name: str) -> bool:
    """``pytest.mark.<name>``, called or not."""
    if isinstance(node, ast.Call):
        node = node.func
    return (
        isinstance(node, ast.Attribute)
        and node.attr == name
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "mark"
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "pytest"
    )


def _module_marks(tree: ast.Module) -> list[ast.AST]:
    """The marks of a module's ``pytestmark``, one or a list."""
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
        ):
            value = node.value
            return list(value.elts) if isinstance(value, (ast.List, ast.Tuple)) else [value]
    return []


def _tier(tree: ast.Module) -> object:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "TIER" for t in node.targets
        ):
            return node.value.value if isinstance(node.value, ast.Constant) else node.value
    return None


def _uses(tree: ast.Module, name: str) -> list[ast.AST]:
    """Every ``pytest.mark.<name>`` in a module: each call, and each use
    that is not called."""
    nodes = list(ast.walk(tree))
    calls = [n for n in nodes if isinstance(n, ast.Call) and _is_mark(n.func, name)]
    called = {id(c.func) for c in calls}
    bare = [
        n
        for n in nodes
        if isinstance(n, ast.Attribute) and _is_mark(n, name) and id(n) not in called
    ]
    return calls + bare


@pytest.fixture(scope="module")
def trees() -> dict[str, ast.Module]:
    return {p.name: ast.parse(p.read_text(encoding="utf-8")) for p in _modules()}


def test_every_test_module_declares_its_tier(trees):
    """A module-level ``TIER``, so a new module cannot land in no tier: one
    without it would run in the essentials however slow it is."""
    missing = sorted(name for name, tree in trees.items() if _tier(tree) not in TIERS)
    assert not missing, f"no TIER, or not one of {sorted(TIERS)}: {missing}"


def test_each_modules_tier_is_what_its_marks_make_it(trees):
    wrong = {}
    for name, tree in trees.items():
        module = _module_marks(tree)
        if any(_is_mark(m, "soak") for m in module):
            want = "soak"
        elif any(_is_mark(m, "extended") for m in module):
            want = "extended"
        elif any(_is_mark(m, "oracle_grid") for m in module):
            want = "oracle_grid"
        elif _uses(tree, "extended") or _uses(tree, "oracle_grid"):
            want = "mixed"
        else:
            want = "essential"
        if _tier(tree) != want:
            wrong[name] = (_tier(tree), want)
    assert not wrong, f"TIER against what the marks make it: {wrong}"


def test_every_extended_mark_says_why(trees):
    """``pytest.mark.extended(reason="...")``, the reason a sentence and
    nothing positional, so the tier can be read off the source; and so for
    ``pytest.mark.oracle_grid``."""
    bad = []
    for name, tree in trees.items():
        for use in [*_uses(tree, "extended"), *_uses(tree, "oracle_grid")]:
            reason = None
            if isinstance(use, ast.Call) and not use.args:
                reason = next((k.value for k in use.keywords if k.arg == "reason"), None)
            ok = isinstance(reason, ast.Constant) and isinstance(reason.value, str)
            if not ok or len(reason.value.split()) < 2:
                bad.append(f"{name}:{use.lineno}")
    assert not bad, f"an extended mark without a reason: {bad}"


def _rust_sources() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "-z", "crates"],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return [REPO / p for p in out.stdout.split("\0") if p.endswith(".rs")]


IGNORE = re.compile(r"#\[ignore\b[^\]]*\]")
EXTENDED_IGNORE = re.compile(r'#\[ignore = "extended: ([^"]+)"\]')


def test_every_ignored_rust_test_is_extended_and_says_why():
    """``#[ignore = "extended: <reason>"]`` and nothing else: an ignored test
    that is not the extended tier's would run nowhere, since every place
    that runs the full tier passes ``--include-ignored``."""
    seen, bad = 0, []
    for path in _rust_sources():
        text = path.read_text(encoding="utf-8")
        for m in IGNORE.finditer(text):
            seen += 1
            ok = EXTENDED_IGNORE.fullmatch(m.group(0))
            if not ok or len(ok.group(1).split()) < 2:
                line = text.count("\n", 0, m.start()) + 1
                bad.append(f"{path.relative_to(REPO)}:{line}: {m.group(0)}")
    assert not bad, "\n".join(bad)
    assert seen, "the extended tier has Rust tests; the pattern found none"


# --- every hard rule names a test the essentials run -------------------------

#: The hard rules a test can hold (CLAUDE.md): 1, no data files; 2, out of
#: sample; 3, chunk invariance; 5, the frozen fixtures; 8, `n_eff`; 9, a zero
#: weight.
HELD_RULES = {1, 2, 3, 5, 8, 9}


def _hard_rule_table() -> dict[int, list[str]]:
    """The rows of the table under "Two tiers" whose first cell is a rule,
    each with the tests its second cell names in backticks."""
    doc = (REPO / "docs" / "TESTING.md").read_text(encoding="utf-8")
    section = doc.split("\n### Two tiers\n", 1)[1].split("\n### ", 1)[0]
    rows = re.findall(r"^\| (\d+), [^|]+\| (.+) \|$", section, flags=re.M)
    table = {}
    for rule, cell in rows:
        tests = re.findall(r"`((?:tests|crates)/[^`]+::[^`]+)`", cell)
        table.setdefault(int(rule), []).extend(tests)
    return table


def _python_test_is_essential(spec: str) -> str | None:
    """None if ``spec`` names a test the essentials run, else why not."""
    path, *names = spec.split("::")
    file = REPO / path
    if not file.exists():
        return "no such file"
    tree = ast.parse(file.read_text(encoding="utf-8"))
    if _tier(tree) == "extended" or any(_is_mark(m, "extended") for m in _module_marks(tree)):
        return "its module is extended"
    body = tree.body
    for name in names:
        node = next(
            (
                n
                for n in body
                if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name.split("[")[0]
            ),
            None,
        )
        if node is None:
            return f"no {name}"
        if any(_is_mark(d, "extended") for d in node.decorator_list):
            return f"{name} is extended"
        body = node.body if isinstance(node, ast.ClassDef) else []
    return None


def _rust_test_is_essential(spec: str) -> str | None:
    path, name = spec.split("::", 1)
    file = REPO / path
    if not file.exists():
        return "no such file"
    lines = file.read_text(encoding="utf-8").splitlines()
    at = [i for i, ln in enumerate(lines) if re.match(rf"\s*fn {re.escape(name)}\s*[(<]", ln)]
    if not at:
        return f"no fn {name}"
    for i in at:
        j = i - 1
        while j >= 0 and lines[j].strip().startswith(("#[", "//")):
            if lines[j].strip().startswith("#[ignore"):
                return f"fn {name} is ignored"
            j -= 1
    return None


def test_every_hard_rule_names_a_test_the_essentials_run():
    """docs/TESTING.md's table, rule by rule: each names tests that exist and
    that the essentials run, so a commit gated by the essentials alone
    still checked every hard rule a test can hold."""
    table = _hard_rule_table()
    assert set(table) >= HELD_RULES, f"rules with no row: {sorted(HELD_RULES - set(table))}"
    bad = {}
    for rule, specs in table.items():
        assert specs, f"hard rule {rule} names no test"
        for spec in specs:
            check = (
                _python_test_is_essential if spec.startswith("tests/") else _rust_test_is_essential
            )
            why = check(spec)
            if why:
                bad[spec] = why
    assert not bad, f"named for a hard rule, but not an essentials test: {bad}"


# --- a plain run is the full one, and the full tier is asked for in full -----


def test_a_plain_pytest_is_the_full_run(monkeypatch):
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    ini = pyproject["tool"]["pytest"]["ini_options"]
    assert "extended" not in ini["addopts"], ini["addopts"]
    assert any(m.startswith("extended:") for m in ini["markers"])
    monkeypatch.delenv(tiers.PROFILE_VARIABLE, raising=False)
    assert tiers.profile() == "extended"
    assert tiers.examples(150, essential=15) == 150
    monkeypatch.setenv(tiers.PROFILE_VARIABLE, "essential")
    assert tiers.examples(150, essential=15) == 15
    assert tiers.examples(30) == tiers.ESSENTIAL_EXAMPLES
    monkeypatch.setenv(tiers.PROFILE_VARIABLE, "everything")
    with pytest.raises(ValueError, match="essential, extended"):
        tiers.profile()


def test_this_session_runs_the_profile_the_environment_names():
    assert settings.get_current_profile_name() == os.environ.get(tiers.PROFILE_VARIABLE, "extended")


def _gate() -> str:
    return (REPO / "scripts" / "gate.sh").read_text(encoding="utf-8")


def test_the_gate_runs_the_essentials_by_default_and_everything_when_asked():
    gate = _gate()
    assert "cargo_tier=(-- --include-ignored)" in gate
    assert f"marks={ESSENTIALS_MARKERS.removeprefix('-m ')}" in gate
    assert re.search(r"export PROPTEST_CASES=\d+\n", gate)
    assert "export HYPOTHESIS_PROFILE=essential" in gate
    assert "export HYPOTHESIS_PROFILE=extended" in gate
    assert "--extended) tier=extended" in gate
    # The verdict names the tier, and the essentials' says it is not the
    # pre-push check (the user, 2026-10-08).
    assert "not the pre-push check: run scripts/gate.sh --extended before every push" in gate


def _steps(workflow: str):
    wf = yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))
    for job_name, job in wf["jobs"].items():
        for step in job.get("steps", []):
            yield job_name, step


def test_every_workflow_runs_the_full_tier_and_none_the_essentials():
    """CI on every push and pull request, the release and the canary run
    every Rust test (``--include-ignored``) and never leave the Python
    extended tier out. No workflow runs the essentials, not even to time
    them: the gate does that locally, where they run, and CI's minutes go
    to the full tier alone (the user, 2026-10-08: "Do the work before the
    push just to save ci time")."""
    workflows = sorted(WORKFLOWS.glob("*.yml"))
    assert {w.name for w in workflows} >= {"ci.yml", "release.yml", "polars-canary.yml"}
    tier_settings = ("HYPOTHESIS_PROFILE", "PROPTEST_CASES")
    for workflow in workflows:
        wf = yaml.safe_load(workflow.read_text(encoding="utf-8"))
        # The mutation runs set `PROPTEST_CASES=32` (2026-12-07): they run no
        # tier, and a mutant needs one failing case of a property, not the
        # input space. Every other setting stays out of every workflow.
        settings_here = (
            tuple(n for n in tier_settings if n != "PROPTEST_CASES")
            if workflow.name == "mutants.yml"
            else tier_settings
        )
        envs = [wf.get("env") or {}]
        for job in wf["jobs"].values():
            envs.append(job.get("env") or {})
            envs.extend(step.get("env") or {} for step in job.get("steps", []))
        for env in envs:
            assert not set(settings_here) & set(env), (workflow.name, env)
        for job, step in _steps(workflow.name):
            run = str(step.get("run", ""))
            assert not any(f"{name}=" in run for name in settings_here), (workflow.name, job)
            if re.search(r"\bcargo test\b", run):
                assert "-- --include-ignored" in run, (workflow.name, job, run)
            if "pytest" in run:
                assert "extended" not in run, (workflow.name, job, run)


def test_mutation_testing_runs_the_extended_rust_tests_too():
    """A test runner skips an ignored test, so a mutant only an extended
    test catches would count as a survivor. The workflow's runs test under
    nextest, and ask it with ``--run-ignored=all``, which cargo-mutants
    hands to ``cargo nextest run``; ``scripts/mutants.sh`` runs ``cargo
    test``, and asks it with ``-- -- --include-ignored``. A listing
    (``--list``) runs no test: the job that sizes the changed lines' pass
    only lists (task 219), and every job that tests mutants asks."""
    testing: set[str] = set()
    listing: set[str] = set()
    for job, step in _steps("mutants.yml"):
        run = str(step.get("run", ""))
        lines = [ln for ln in run.replace("\\\n", " ").splitlines() if "cargo mutants" in ln]
        calls = [line for line in lines if "--list" not in line]
        asks = ("--test-tool nextest", "--cargo-test-arg=--run-ignored=all")
        assert all(all(a in line for a in asks) for line in calls), calls
        if calls:
            testing.add(job)
        elif lines:
            listing.add(job)
    assert testing == {"changed", "rest", "weekly"}, testing
    assert listing == {"changed-list"}, listing
    script = (REPO / "scripts" / "mutants.sh").read_text(encoding="utf-8")
    assert 'cargo mutants "${args[@]}" -- -- --include-ignored' in script


# --- the mutants profile's selection ------------------------------------------

NEXTEST = REPO / ".config" / "nextest.toml"
#: `binary_id(=X)` opens a group; each `test(=Y)` that follows belongs to it.
FILTER_TOKEN = re.compile(r"binary_id\(=([^)\s]+)\)|test\(=([^)\s]+)\)")


def _mutants_leave_out() -> list[tuple[str, str]]:
    """`(binary id, test name)` for every test the `mutants` profile's
    default filter leaves out, in the file's order."""
    profile = tomllib.loads(NEXTEST.read_text(encoding="utf-8"))["profile"]["mutants"]
    return _named_in(profile["default-filter"])


def _named_in(expression: str) -> list[tuple[str, str]]:
    """`(binary id, test name)` for every test a filter names."""
    named, binary = [], None
    for m in FILTER_TOKEN.finditer(expression):
        if m.group(1):
            binary = m.group(1)
        else:
            assert binary, f"a test before any binary_id: {m.group(2)}"
            named.append((binary, m.group(2)))
    return named


def _binary_sources(binary_id: str) -> tuple[list[Path], Path]:
    """The source files a nextest binary's tests are written in, and its
    crate's `src`: a crate's own id is its unit tests (`src`), and
    `crate::name` an integration test (`tests/name.rs`, or `tests/name/`)."""
    crate, _, target = binary_id.partition("::")
    root = REPO / "crates" / crate
    if not target:
        return sorted((root / "src").rglob("*.rs")), root / "src"
    files = [
        root / "tests" / f"{target}.rs",
        *sorted((root / "tests" / target).rglob("*.rs")),
        *sorted((root / "tests" / f"{target}_extra").rglob("*.rs")),  # by `#[path]`
    ]
    return [f for f in files if f.exists()], root / "tests"


def _test_exists(binary_id: str, name: str) -> str | None:
    """None if the binary's sources hold `fn <leaf>` and each module of the
    path is a module (`mod x`, or a file or directory of that name) there,
    else why not. It reads the sources, so no build stands between this test
    and the gate; the names themselves were checked against `cargo nextest
    list` when the filter was written."""
    *modules, leaf = name.split("::")
    files, base = _binary_sources(binary_id)
    if not files:
        return f"no sources for {binary_id}"
    texts = {f: f.read_text(encoding="utf-8") for f in files}
    holders = [f for f, t in texts.items() if re.search(rf"\bfn {re.escape(leaf)}\s*[(<]", t)]
    if not holders:
        return f"no fn {leaf} in {binary_id}"
    paths = {part for f in files for part in f.relative_to(base).with_suffix("").parts}
    alltext = "\n".join(texts.values())
    for module in modules:
        stems = {p.removesuffix("_tests") for p in paths} | paths
        if module not in stems and not re.search(rf"\bmod {re.escape(module)}\b", alltext):
            return f"no module {module} in {binary_id}"
    return None


def test_every_test_the_mutants_profile_leaves_out_exists():
    """The profile names its tests, so a renamed test that stayed in the
    list would be selected back in, silently (slower, never wrong), and a
    misspelt one would select nothing. Every name is a `fn` of its binary."""
    named = _mutants_leave_out()
    assert len(named) > 40, f"the filter names {len(named)} tests: it did not parse"
    assert len(set(named)) == len(named), "a test named twice"
    bad = {f"{b} {n}": why for b, n in named if (why := _test_exists(b, n))}
    assert not bad, "\n".join(f"{k}: {v}" for k, v in bad.items())


def test_the_mutants_profile_starts_its_slow_tests_last():
    """The two overrides of the `mutants` profile name the tests over 20 s
    (last) and of 5 to 20 s (before them). Each name is a `fn` of its binary,
    none is a test the profile leaves out, and none is in both."""
    profile = tomllib.loads(NEXTEST.read_text(encoding="utf-8"))["profile"]["mutants"]
    assert [o["priority"] for o in profile["overrides"]] == [-100, -50]
    assert all(set(o) == {"filter", "priority"} for o in profile["overrides"])
    last, late = (_named_in(o["filter"]) for o in profile["overrides"])
    assert len(last) > 40 and len(late) > 80, (len(last), len(late))
    named = last + late
    assert len(set(named)) == len(named), "a test named twice"
    assert not set(named) & set(_mutants_leave_out())
    bad = {f"{b} {n}": why for b, n in named if (why := _test_exists(b, n))}
    assert not bad, "\n".join(f"{k}: {v}" for k, v in bad.items())


def test_the_meta_test_fails_on_a_misspelt_name():
    assert (
        _test_exists(
            "rheon-core", "hmm::tests_factor::the_factor_holds_the_exact_recursion_over_the_grid"
        )
        is None
    )
    assert "no fn" in _test_exists(
        "rheon-core", "hmm::tests_factor::the_factor_holds_the_exact_recursion_over_the_grids"
    )
    assert "no module" in _test_exists(
        "rheon-core", "hmn::tests_factor::the_factor_holds_the_exact_recursion_over_the_grid"
    )
    assert "no sources" in _test_exists("rheon-core::no_such_binary", "x")
    assert (
        _test_exists(
            "rheon-polars::window_plain",
            "the_plain_loop_gives_push_every_bit_and_every_state_byte_in_every_case",
        )
        is None
    )


def test_the_mutants_profile_leaves_out_no_test_a_hard_rule_names():
    """A hard rule's holder is a test the essentials run; a mutation run
    that left it out would let a mutant against that rule pass."""
    held = {spec.split("::")[-1] for tests in _hard_rule_table().values() for spec in tests}
    left_out = {name.split("::")[-1] for _, name in _mutants_leave_out()}
    assert not held & left_out, sorted(held & left_out)


def test_the_mutants_profiles_end_a_run_at_its_first_failure():
    profiles = tomllib.loads(NEXTEST.read_text(encoding="utf-8"))["profile"]
    for name in ("mutants", "mutants-full"):
        assert profiles[name]["fail-fast"] == {"max-fail": 1, "terminate": "immediate"}, name
    assert "default-filter" not in profiles["mutants-full"], "mutants-full runs every test"


# --- the shards: on CI, every test in exactly one shard ----------------------


def test_the_shards_deal_every_test_exactly_once():
    from conftest import shard

    ids = [f"tests/test_x.py::test_{i}[{i % 5}]" for i in range(37)]
    for n in (1, 2, 3, 4, 12):
        shards = [shard(f"{i}/{n}", ids) for i in range(1, n + 1)]
        assert sum(len(s) for s in shards) == len(ids)
        assert set().union(*shards) == set(ids)
        assert max(len(s) for s in shards) - min(len(s) for s in shards) <= 1
    for bad in ("0/12", "13/12"):
        with pytest.raises(pytest.UsageError):
            shard(bad, ids)


def _collected(*args: str) -> list[str]:
    """The node ids ``pytest --collect-only`` keeps, in a child process."""
    import sys

    import child

    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=child.env(),
        check=False,
    )
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    return [line for line in out.stdout.splitlines() if "::" in line]


@pytest.mark.extended(reason="four collections of a test module, each a child interpreter")
def test_the_shards_partition_what_pytest_collects():
    """End to end, through the hook ``ci.yml``'s and ``oracles.yml``'s jobs
    call: the shards of a collection are disjoint and together are the
    collection, after the run's own ``-m`` selection, so no test is lost to
    every job and none runs in two."""
    files = ("tests/test_tiers.py", "tests/test_offline_skips.py")
    whole = _collected(*files)
    assert len(whole) > 20, whole
    shards = [_collected(*files, "--shard", f"{i}/3") for i in (1, 2, 3)]
    assert sorted(t for s in shards for t in s) == sorted(whole)
    assert all(shards), [len(s) for s in shards]


def test_the_oracle_workflow_runs_every_shard_of_the_grids():
    """`.github/workflows/oracles.yml` deals `-m oracle_grid` into N shards
    and runs shards 1 to N, so no grid is left out of every job."""
    wf = yaml.safe_load((WORKFLOWS / "oracles.yml").read_text(encoding="utf-8"))
    job = wf["jobs"]["grid"]
    shards = job["strategy"]["matrix"]["shard"]
    n = len(shards)
    assert shards == list(range(1, n + 1)), shards
    (run,) = [s["run"] for s in job["steps"] if "--shard" in str(s.get("run", ""))]
    assert "-m oracle_grid" in run, run
    assert f"--shard ${{{{ matrix.shard }}}}/{n}" in run, run
    assert f"of {n}" in job["name"], job["name"]
    # workflow_call: a release runs the grids on its own sha (release.yml).
    assert set(wf[True] if True in wf else wf["on"]) == {
        "push",
        "schedule",
        "workflow_dispatch",
        "workflow_call",
    }
