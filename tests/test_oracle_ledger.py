"""The oracle ledger and the gate's hash guard (``oracles.toml``,
``oracle_hashes.toml``, ``tests/ledger.py``, ``scripts/oracles.py``).

The heavy grids against a third-party oracle run on CI. The ledger holds
each case's error against its oracle and only tightens; these hold the file
to its rules (past the ledger fails, under it fails naming the number,
every raise answered by a ``[[raised]]`` entry quoting the CHANGELOG), the
registrations to the modules, and -- the guard -- this library's outputs on
each group's inputs to the hash the last passing oracle run left. While a
hash holds, the comparison still holds: the oracle's answer is fixed by its
pinned version, which is checked beside it.
"""

from __future__ import annotations

import ast
import datetime as dt
import importlib.util
import json
import os
import re
import sys
import tomllib
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

import ledger

TIER = "essential"
REPO = Path(__file__).resolve().parent.parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # a dataclass looks its module up there
    spec.loader.exec_module(module)
    return module


oracles = _load("oracles")
DOC = oracles.load()
HASHES = tomllib.loads(oracles.HASHES.read_text(encoding="utf-8"))
REGISTERED = ledger.registered_modules()
GROUP_IDS = sorted(ledger.group_id(m, n) for m, names in REGISTERED.items() for n in names)
MODULE_OF = {ledger.group_id(m, n): m for m, names in REGISTERED.items() for n in names}

#: Set to ``enforce`` or ``report`` to override where the guard fails.
MODE_VARIABLE = "RHEON_ORACLE_HASHES"


def enforced() -> bool:
    """Where a moved hash fails: on the platform the hashes were written on,
    off CI. CI runs the oracles themselves on every push, and the hashes are
    the gate's early word, so elsewhere a moved hash is reported, not
    failed. One set of the 24-bit hashes serves every platform CI runs, with
    the odd value on a rounding boundary (on 2026-10-26 one group of 42 on
    one Windows image); a hash of every bit is compared only here."""
    mode = os.environ.get(MODE_VARIABLE)
    if mode in ("enforce", "report"):
        return mode == "enforce"
    return not os.environ.get("CI") and ledger.platform_tag() == HASHES["meta"]["platform"]


# --- the guard -----------------------------------------------------------------


@pytest.mark.pins
class TestTheHashGuard:
    """Each group's outputs, quantized, with its tests' source, against the
    committed hash, and its oracle libraries against the ledger's versions.
    A moved hash names the command that re-runs exactly the moved groups'
    oracle grids and, if they pass, records them."""

    @pytest.mark.parametrize("gid", GROUP_IDS)
    def test_our_outputs_on_the_cases_inputs_hold(self, gid):
        group = ledger.load(MODULE_OF[gid])[gid]
        entry = DOC.get("group", {}).get(gid, {})
        problems = []
        try:
            got = ledger.digest(group, entry.get("tests", []))
        except KeyError as e:
            # A test the ledger names is gone, renamed or removed: the group
            # must run again, which records the tests it has now.
            got = None
            problems.append(f"a test the ledger names is gone ({e})")
        want = HASHES.get("hashes", {}).get(gid)
        installed = ledger.versions(group.oracles)
        # A hash of every bit is the processor's: elsewhere it moves with no
        # change at all (12 of the 17 on Linux, up to 15 on Windows, and 3
        # on GitHub's arm64 Macs, 2026-10-26), so only where it was written
        # does comparing it say anything.
        compared = group.bits < 52 or enforced()
        if want is None:
            problems.append("no hash yet: a new group")
        elif got is not None and got != want and compared:
            problems.append("this library's outputs on its inputs, or its tests, changed")
        if installed != entry.get("oracles", {}):
            problems.append(
                f"its oracles are {installed}, the ledger measured {entry.get('oracles', {})}"
            )
        cases = [c for c in DOC.get("case", {}) if c.rsplit(".", 1)[0] == gid]
        if not cases:
            problems.append("no case in the ledger")
        out = os.environ.get(oracles.HASHES_OUT)
        if out:
            with open(out, "a", encoding="utf-8") as fh:
                line = {
                    "group": gid,
                    "module": MODULE_OF[gid],
                    "hash": got,
                    "holds": not problems,
                    "platform": ledger.platform_tag(),
                }
                fh.write(json.dumps(line) + "\n")
        if not problems:
            return
        message = (
            f"{gid}: {'; '.join(problems)}. Its oracle comparison must run again before "
            f"the ledger can vouch for it: `uv run python scripts/oracles.py rerun {gid}` "
            "(or `rerun` alone for every moved group) runs its oracle grids, and records the "
            "ledger and the hash if they pass."
        )
        if enforced():
            pytest.fail(message)
        warnings.warn(f"{message} (reported, not failed, on {ledger.platform_tag()})", stacklevel=1)
        path = os.environ.get("GITHUB_STEP_SUMMARY")
        if path:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(f"- oracle hash on {ledger.platform_tag()}: {message}\n")


# --- the registrations against the modules ---------------------------------------


def _is_grid_mark(node: ast.AST) -> bool:
    f = node.func if isinstance(node, ast.Call) else node
    return isinstance(f, ast.Attribute) and f.attr == "oracle_grid"


def _grid_tests(tree: ast.Module) -> list[ast.FunctionDef]:
    """The test functions a module marks for the grid tier: on the function,
    its class, or one of its parameters -- directly, or through a
    module-level name the decorator reaches (``marks=_GRID``, or a function
    that builds the parameters with it)."""
    out = []
    top: dict[str, list[ast.stmt]] = {}
    for stmt in tree.body:
        for name in ledger._defines(stmt):
            top.setdefault(name, []).append(stmt)

    def marks(node: ast.AST, seen: set[str]) -> bool:
        for n in ast.walk(node):
            if _is_grid_mark(n):
                return True
            if isinstance(n, ast.Name) and n.id in top and n.id not in seen:
                seen.add(n.id)
                if any(marks(s, seen) for s in top[n.id]):
                    return True
        return False

    def visit(body: list[ast.stmt], inherited: bool) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                visit(node.body, inherited or any(_is_grid_mark(d) for d in node.decorator_list))
            elif (
                isinstance(node, ast.FunctionDef)
                and node.name.startswith("test")
                and (inherited or any(marks(d, set()) for d in node.decorator_list))
            ):
                out.append(node)

    module_mark = any(
        _is_grid_mark(n)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", "") == "pytestmark" for t in node.targets)
        for n in ast.walk(node.value)
    )
    visit(tree.body, module_mark)
    return out


def _records(node: ast.AST) -> bool:
    return any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "record"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "ledger"
        for n in ast.walk(node)
    )


def _trees() -> dict[str, ast.Module]:
    return {
        p.stem: ast.parse(p.read_text(encoding="utf-8"))
        for p in sorted((REPO / "tests").glob("test_*.py"))
    }


def test_every_grid_of_a_registered_module_records():
    """A module that registers records every grid it holds, directly or
    through a module-level helper, so a grid cannot be left out of the
    ledger beside its neighbours."""
    trees = _trees()
    bare = []
    for module in REGISTERED:
        tree = trees[module]
        helpers = {n.name for n in tree.body if isinstance(n, ast.FunctionDef) and _records(n)}
        for test in _grid_tests(tree):
            calls = {
                n.func.id
                for n in ast.walk(test)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            }
            if not (_records(test) or calls & helpers):
                bare.append(f"{module}::{test.name}")
    assert not bare, f"a grid of a registered module records nothing: {bare}"


def test_every_module_with_a_grid_registers_or_is_pending():
    trees = _trees()
    with_grids = {m for m, t in trees.items() if _grid_tests(t)}
    unaccounted = sorted(with_grids - set(REGISTERED) - set(ledger.PENDING))
    assert not unaccounted, (
        f"modules with oracle grids that neither register with the ledger nor are listed in "
        f"ledger.PENDING: {unaccounted}"
    )
    stale = sorted(m for m in ledger.PENDING if m in REGISTERED or m not in with_grids)
    assert not stale, f"ledger.PENDING lists modules that register or hold no grid: {stale}"


#: Kinds with no ledger group, each with why: where the oracle agrees to
#: rounding, a tight fixed bound in the test does the ledger's job, since
#: no drift fits under it.
LEDGER_EXEMPT: dict[str, str] = {
    "ar": "statsmodels' AutoReg and WLS agree to rounding: a fixed tight bound",
    "spectral": "scipy's periodogram and lombscargle agree to rounding",
    "ewm_moments": "scipy, pandas and Polars agree to rounding",
    "hawkes": "the fit is held to tick's to rounding; its statistical cases are seeds",
    "power_variation": "the realized measures are closed forms held to rounding",
    "seqtest": "no library computes it; the longhand is the definition",
    "knn_regressor": "scikit-learn's, river's and scipy's agree to rounding: a fixed tight bound",
    "knn_classifier": "scikit-learn's KNeighborsClassifier agrees to rounding",
    "fm": "its equations written longhand in numpy agree row for row to rounding, and river's "
    "machines score its coefficients alike",
}
#: Kinds whose oracle is statistical, so a bound has room, and that have no
#: 50-seed twin in `test_second_opinion_grids.py` yet (review X5-9). Only
#: shrinks: a kind leaves once its group is in the ledger.
LEDGER_PENDING: frozenset[str] = frozenset({"gmm"})


def _kinds() -> list[str]:
    text = (REPO / "crates/rheon-polars/src/spec/kind.rs").read_text(encoding="utf-8")
    body = re.search(r"KINDS: &'static \[&'static str\] = &\[(.*?)\];", text, re.S)
    assert body, "ModelKind::KINDS"
    return re.findall(r'"([a-z_]+)"', body.group(1))


def test_every_kind_has_a_ledger_group_or_says_why_not():
    """Drift inside a statistical oracle's bound is visible only in the
    ledger: each kind has a group named for it, or an exemption whose
    oracle agrees to rounding, or is pending its grid (review X5-9)."""
    kinds = _kinds()
    assert len(kinds) > 40, kinds
    groups = list(DOC["group"])

    def has_group(k: str) -> bool:
        longer = [o for o in kinds if o != k and re.search(rf"(^|_){re.escape(k)}($|_)", o)]
        pat = re.compile(rf"(^|[._]){re.escape(k)}($|[._])")
        for g in groups:
            cleaned = g
            for o in longer:
                cleaned = cleaned.replace(o, "")
            if pat.search(cleaned):
                return True
        return False

    missing = [
        k for k in kinds if not has_group(k) and k not in LEDGER_EXEMPT.keys() | LEDGER_PENDING
    ]
    assert not missing, missing
    stale = sorted(
        k for k in LEDGER_EXEMPT.keys() | LEDGER_PENDING if has_group(k) or k not in kinds
    )
    assert not stale, f"has a group now, or no such kind: drop it from the lists: {stale}"
    assert len(LEDGER_PENDING) <= 1


def test_the_ledger_the_hashes_and_the_guards_name_the_same_groups():
    ledger_groups = set(DOC.get("group", {}))
    hashed = set(HASHES.get("hashes", {}))
    guards = set(GROUP_IDS)
    assert ledger_groups <= guards, f"in the ledger with no guard: {sorted(ledger_groups - guards)}"
    assert hashed <= guards, f"hashed with no guard: {sorted(hashed - guards)}"
    assert len(GROUP_IDS) == len(set(GROUP_IDS)), "a group registered twice"


def test_every_dataset_a_group_names_is_one_ci_fetches():
    """CI's `datasets` job fetches what the groups name, by
    `public_benchmarks.fetch`: a group naming a source it has no loader for
    would leave its grid to download, and skip, on its own."""
    import public_benchmarks

    for gid, g in DOC.get("group", {}).items():
        for part in filter(None, g.get("dataset", "").split(";")):
            source, _, names = part.partition(":")
            assert source in public_benchmarks.SOURCES and names, (gid, part)


def test_the_ledger_is_well_formed_and_every_raise_quotes_the_changelog():
    changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    assert oracles.check_file(DOC, changelog) == []
    assert HASHES["meta"]["platform"]


# --- the rules -------------------------------------------------------------------

SMALL = """
[meta]
tolerance = 0.02
tolerance_elsewhere = 0.05
drift_signoff = 0.1
platform = "linux-x86_64"

[group."m.g"]
tests = []
oracles = { "scikit-learn" = "1.9.1" }
dataset = ""

[case."m.g.err"]
ideal = 0.0
worst = 0.1
p95 = 0.05
n = 50

[case."m.g.ari"]
ideal = 1.0
worst = 0.9
p95 = 0.95
n = 50

[case."m.g.tiny"]
ideal = 0.0
worst = 1e-14
p95 = 1e-15
n = 50
floor = 1e-12

# --- raises
"""


def _m(case: str, worst: float, p95: float, ideal: float = 0.0, n: int = 50) -> dict:
    return {
        "case": case,
        "group": "m.g",
        "worst": worst,
        "p95": p95,
        "n": n,
        "ideal": ideal,
        "floor": 0.0,
        "test": "",
        "oracles": {"scikit-learn": "1.9.1"},
        "dataset": "",
    }


def _status(doc: dict, *measured: dict) -> dict[str, str]:
    cases = {m["case"]: m for m in measured}
    groups = {"m.g": {"oracles": measured[0]["oracles"], "dataset": "", "tests": []}}
    return {v.key: v.status for v in oracles.judge_all(doc, cases, groups)}


class TestTheRules:
    doc = tomllib.loads(SMALL)

    def test_a_worse_error_fails_and_a_better_one_asks_to_tighten(self):
        s = _status(self.doc, _m("m.g.err", 0.103, 0.05))
        assert s == {"m.g.err.worst": "over", "m.g.err.p95": "ok"}
        s = _status(self.doc, _m("m.g.err", 0.1019, 0.0485))
        assert s == {"m.g.err.worst": "ok", "m.g.err.p95": "under"}

    def test_a_score_is_judged_by_its_gap_from_its_ideal(self):
        # ARI 0.9 is a gap of 0.1: 0.897 is 3% worse, 0.9025 2.5% better.
        s = _status(self.doc, _m("m.g.ari", 0.897, 0.95, ideal=1.0))
        assert s["m.g.ari.worst"] == "over"
        s = _status(self.doc, _m("m.g.ari", 0.9025, 0.95, ideal=1.0))
        assert s["m.g.ari.worst"] == "under"

    def test_a_gap_under_its_floor_is_round_off(self):
        s = _status(self.doc, _m("m.g.tiny", 9e-13, 1e-16))
        assert set(s.values()) == {"ok"}
        assert _status(self.doc, _m("m.g.tiny", 2e-12, 1e-16))["m.g.tiny.worst"] == "over"

    def test_a_new_case_fails_nothing_and_a_moved_oracle_fails(self):
        m = _m("m.g.other", 0.5, 0.4)
        assert _status(self.doc, m) == {"m.g.other": "new"}
        m = _m("m.g.err", 0.1, 0.05)
        m["oracles"] = {"scikit-learn": "1.9.2"}
        assert _status(self.doc, m)["m.g.oracles"] == "version"

    def test_a_case_the_run_did_not_measure_fails(self):
        cases = {"m.g.err": _m("m.g.err", 0.1, 0.05)}
        missed = {v.key for v in oracles.missing(self.doc, cases)}
        assert missed == {"m.g.ari", "m.g.tiny"}

    def test_apply_writes_new_and_tightened_numbers_and_never_a_raise(self):
        measured = [_m("m.g.err", 0.2, 0.04), _m("m.g.new", 0.3, 0.2)]
        cases = {m["case"]: m for m in measured}
        groups = {"m.g": {"oracles": {"scikit-learn": "1.9.2"}, "dataset": "", "tests": ["t"]}}
        verdicts = oracles.judge_all(self.doc, cases, groups)
        text, done = oracles.apply(SMALL, self.doc, cases, groups, verdicts)
        new = tomllib.loads(text)
        assert new["case"]["m.g.err"]["worst"] == 0.1, "a raise needs a reason, not apply"
        assert new["case"]["m.g.err"]["p95"] == 0.04
        assert new["case"]["m.g.new"] == {"ideal": 0.0, "worst": 0.3, "p95": 0.2, "n": 50}
        assert new["group"]["m.g"]["oracles"] == {"scikit-learn": "1.9.2"}
        assert new["group"]["m.g"]["tests"] == ["t"]
        # A test renamed since: the run's tests replace the ledger's.
        renamed = SMALL.replace("tests = []", 'tests = ["gone"]')
        text, _ = oracles.apply(renamed, tomllib.loads(renamed), cases, groups, verdicts)
        assert tomllib.loads(text)["group"]["m.g"]["tests"] == ["t"]
        assert text.index('[case."m.g.new"]') < text.index("# --- raises")

    def test_every_raise_in_the_history_needs_an_entry(self):
        raised = SMALL.replace("worst = 0.1\n", "worst = 0.2\n")
        errors = oracles.check_history([("a" * 40, SMALL)], raised)
        assert len(errors) == 1 and "m.g.err.worst" in errors[0]
        entry = (
            '\n[[raised]]\nkey = "m.g.err.worst"\nfrom = 0.1\nto = 0.2\ndate = 2026-10-26\n'
            'reason = "the price of a change worth having"\nchangelog = "worth having"\n'
        )
        assert oracles.check_history([("a" * 40, SMALL)], raised + entry) == []
        # A score raises when it moves away from its ideal: 0.9 -> 0.85.
        worse = SMALL.replace("worst = 0.9\n", "worst = 0.85\n")
        assert "m.g.ari.worst" in oracles.check_history([("a" * 40, SMALL)], worse)[0]
        better = SMALL.replace("worst = 0.9\n", "worst = 0.92\n")
        assert oracles.check_history([("a" * 40, SMALL)], better) == []
        doc = tomllib.loads(raised + entry)
        assert oracles.check_file(doc, "- the price of a change worth having") == []
        assert oracles.check_file(doc, "nothing")[0].endswith("'worth having'")
        assert isinstance(doc["raised"][0]["date"], dt.date)

    def test_an_entry_answers_one_raise_not_a_return_to_its_number(self):
        """Review S2: worst 0.1, 0.2 with its entry, back to 0.1, then 0.2
        again: the entry was spent on the first raise."""
        entry = (
            '\n[[raised]]\nkey = "m.g.err.worst"\nfrom = 0.1\nto = 0.2\ndate = 2026-10-26\n'
            'reason = "the price of a change worth having"\nchangelog = "worth having"\n'
        )
        up = SMALL.replace("worst = 0.1\n", "worst = 0.2\n") + entry
        down = SMALL + entry
        versions = [("a" * 40, SMALL), ("b" * 40, up), ("c" * 40, down)]
        (error,) = oracles.check_history(versions, up)
        assert error.startswith("working tree: m.g.err.worst: 0.1 -> 0.2"), error
        assert "answered earlier raises" in error
        assert oracles.check_history(versions, up + entry) == []
        assert oracles.check_history(versions[:2], None) == []

    def test_a_wider_tolerance_elsewhere_is_a_raise(self):
        """Review S3: what a rerun on another platform is held to rose with
        no entry."""
        assert "tolerance_elsewhere = 0.05\n" in SMALL
        wider = SMALL.replace("tolerance_elsewhere = 0.05\n", "tolerance_elsewhere = 0.49\n")
        (error,) = oracles.check_history([("a" * 40, SMALL)], wider)
        assert error.startswith("working tree: tolerance_elsewhere: 0.05 -> 0.49"), error
        entry = (
            '\n[[raised]]\nkey = "tolerance_elsewhere"\nfrom = 0.05\nto = 0.49\n'
            'date = 2026-10-26\nreason = "another platform rounds it twice as far"\n'
            'changelog = "twice as far"\n'
        )
        assert oracles.check_history([("a" * 40, SMALL)], wider + entry) == []
        assert oracles.check_file(tomllib.loads(wider + entry), "twice as far") == []

    def test_a_floor_raised_or_added_needs_an_entry_and_answers_for_its_case(self):
        # A wider floor lifts the case's worst and p95 to it: the floor's
        # entry answers for all three.
        wider = SMALL.replace("floor = 1e-12", "floor = 2e-12")
        errors = oracles.check_history([("a" * 40, SMALL)], wider)
        assert len(errors) == 1 and "m.g.tiny.floor" in errors[0], errors
        entry = (
            '\n[[raised]]\nkey = "m.g.tiny.floor"\nfrom = 1e-12\nto = 2e-12\n'
            'date = 2026-10-26\nreason = "another platform rounds it twice as far"\n'
            'changelog = "twice as far"\n'
        )
        assert oracles.check_history([("a" * 40, SMALL)], wider + entry) == []
        # A floor where there was none is a raise from 0.
        added = SMALL.replace("p95 = 0.05\nn = 50\n", "p95 = 0.05\nn = 50\nfloor = 0.2\n")
        errors = oracles.check_history([("a" * 40, SMALL)], added)
        assert len(errors) == 1 and "m.g.err.floor: 0 -> 0.2" in errors[0], errors

    def test_a_raise_answered_before_its_case_had_a_floor_stays_answered(self):
        # The worst raised from 0.1 to 0.11 with its entry, then a floor of
        # 0.2 added over both ends: the entry still answers the first step,
        # as the number stood then, and is no entry that asks nothing.
        raise_ = (
            '\n[[raised]]\nkey = "m.g.err.worst"\nfrom = 0.1\nto = 0.11\n'
            'date = 2026-10-26\nreason = "a change worth its error"\nchangelog = "its error"\n'
        )
        raised = SMALL.replace("worst = 0.1\n", "worst = 0.11\n", 1)
        floor = (
            '\n[[raised]]\nkey = "m.g.err.floor"\nfrom = 0.0\nto = 0.2\n'
            'date = 2026-10-27\nreason = "the rounding of a number of the level\'s size"\n'
            'changelog = "its error"\n'
        )
        floored = raised.replace("p95 = 0.05\nn = 50\n", "p95 = 0.05\nn = 50\nfloor = 0.2\n")
        versions = [("a" * 40, SMALL), ("b" * 40, raised + raise_)]
        assert oracles.check_history(versions, floored + raise_ + floor) == []
        assert oracles.check_file(tomllib.loads(floored + raise_ + floor), "its error") == []
        # Without its entry the first step is still a raise to answer.
        (error,) = oracles.check_history(versions, floored + floor)
        assert "m.g.err.worst: 0.1 -> 0.11" in error, error

    def test_a_count_is_held_exactly_however_large(self):
        # 2% of a delay of 333 rows is 6.7 rows; a count holds to the row.
        count = '[case."m.g.delay"]\nideal = 0.0\nworst = 333.0\np95 = 277.0\nn = 200\n'
        doc = tomllib.loads(
            SMALL.replace("# --- raises", count + "tolerance = 0.0\n\n# --- raises")
        )
        assert _status(doc, _m("m.g.delay", 334.0, 277.0, n=200))["m.g.delay.worst"] == "over"
        assert _status(doc, _m("m.g.delay", 332.0, 277.0, n=200))["m.g.delay.worst"] == "under"
        assert set(_status(doc, _m("m.g.delay", 333.0, 277.0, n=200)).values()) == {"ok"}
        loose = tomllib.loads(SMALL.replace("# --- raises", count + "\n# --- raises"))
        assert _status(loose, _m("m.g.delay", 339.0, 277.0, n=200))["m.g.delay.worst"] == "ok"
        # The test's mark holds it before the ledger carries it, and `apply`
        # writes it: on a new case, and on one the test now says is a count.
        marked = {**_m("m.g.delay", 334.0, 277.0, n=200), "tolerance": 0.0}
        assert _status(loose, marked)["m.g.delay.worst"] == "over"
        cases = {
            "m.g.new": {**_m("m.g.new", 70.0, 60.0), "tolerance": 0.0},
            "m.g.err": {**_m("m.g.err", 0.1, 0.05), "tolerance": 0.0},
        }
        groups = {"m.g": {"oracles": {"scikit-learn": "1.9.1"}, "dataset": "", "tests": []}}
        verdicts = oracles.judge_all(self.doc, cases, groups)
        text, _ = oracles.apply(SMALL, self.doc, cases, groups, verdicts)
        new = tomllib.loads(text)["case"]
        assert new["m.g.new"]["tolerance"] == 0.0 and new["m.g.err"]["tolerance"] == 0.0
        assert oracles.check_history([("a" * 40, SMALL)], text) == [], "a tightening"

    def test_another_platform_is_held_wider_and_writes_no_number(self):
        # The ledger is Linux's; a Mac reads its last bits differently.
        mac = {**_m("m.g.err", 0.104, 0.0485), "platform": "darwin-arm64-py3.12"}
        s = _status(self.doc, mac)
        assert s == {"m.g.err.worst": "ok", "m.g.err.p95": "elsewhere"}, s
        assert _status(self.doc, {**mac, "worst": 0.106})["m.g.err.worst"] == "over"
        # The same numbers on the ledger's own platform: 2%.
        assert _status(self.doc, {**mac, "platform": "linux-x86_64"}) == {
            "m.g.err.worst": "over",
            "m.g.err.p95": "under",
        }
        # A count is held exactly everywhere.
        count = '[case."m.g.delay"]\nideal = 0.0\nworst = 333.0\np95 = 277.0\nn = 200\n'
        doc = tomllib.loads(
            SMALL.replace("# --- raises", count + "tolerance = 0.0\n\n# --- raises")
        )
        delay = {**_m("m.g.delay", 334.0, 277.0, n=200), "platform": "darwin-arm64"}
        assert _status(doc, delay)["m.g.delay.worst"] == "over"
        # `apply` keeps none of it: no tightening, and a new case without numbers.
        cases = {
            "m.g.err": mac,
            "m.g.new": {**_m("m.g.new", 0.3, 0.2), "platform": "darwin-arm64"},
        }
        groups = {"m.g": {"oracles": {"scikit-learn": "1.9.1"}, "dataset": "", "tests": []}}
        verdicts = oracles.judge_all(self.doc, cases, groups)
        assert not [v for v in verdicts if v.failed]
        text, _ = oracles.apply(SMALL, self.doc, cases, groups, verdicts)
        new = tomllib.loads(text)["case"]
        assert new["m.g.err"]["p95"] == 0.05
        assert new["m.g.new"] == {"ideal": 0.0, "n": 50}
        assert (
            oracles.judge_all(tomllib.loads(text), {"m.g.new": cases["m.g.new"]}, groups)[0].status
            == "new"
        )
        # CI's run then writes the numbers.
        linux = {"m.g.new": {**_m("m.g.new", 0.31, 0.21), "platform": "linux-x86_64-py3.12"}}
        doc = tomllib.loads(text)
        text, _ = oracles.apply(text, doc, linux, groups, oracles.judge_all(doc, linux, groups))
        assert tomllib.loads(text)["case"]["m.g.new"]["worst"] == 0.31

    def test_moving_the_ledger_to_another_platform_raises_within_the_tolerance(self):
        mac = SMALL.replace('platform = "linux-x86_64"', 'platform = "darwin-arm64"')
        moved = SMALL.replace("worst = 0.1\n", "worst = 0.1019\n")
        assert oracles.check_history([("a" * 40, mac)], moved), "no [[rebased]] entry"
        entry = (
            '\n[[rebased]]\nfrom = "darwin-arm64"\nto = "linux-x86_64"\ndate = 2026-10-26\n'
            'reason = "the numbers CI judges are measured on Linux"\nchangelog = "on Linux"\n'
        )
        assert oracles.check_history([("a" * 40, mac)], moved + entry) == []
        too_far = SMALL.replace("worst = 0.1\n", "worst = 0.103\n")
        errors = oracles.check_history([("a" * 40, mac)], too_far + entry)
        assert len(errors) == 1 and "m.g.err.worst" in errors[0]
        # A floor is no platform's last bits: it needs a [[raised]] entry.
        floor = SMALL.replace("floor = 1e-12", "floor = 1.01e-12")
        assert oracles.check_history([("a" * 40, mac)], floor + entry)
        # Without a move of platform, the entry excuses nothing.
        assert oracles.check_history([("a" * 40, SMALL)], moved + entry)
        doc = tomllib.loads(moved + entry)
        assert oracles.check_file(doc, "- measured on Linux") == []
        assert oracles.check_file(doc, "nothing")[0].endswith("'on Linux'")

    def test_the_tests_floor_is_checked_against_the_ledgers_and_never_widens_it(self):
        # The ledger's floor of 1e-12 judges: a test asking for 1e-11 fails,
        # where it would have lifted the gap of 9e-12 to its floor and passed.
        wide = {**_m("m.g.tiny", 9e-12, 1e-16), "floor": 1e-11}
        assert _status(self.doc, wide) == {"m.g.tiny": "over"}
        narrow = {**_m("m.g.tiny", 9e-13, 1e-16), "floor": 1e-13}
        assert set(_status(self.doc, narrow).values()) == {"ok"}
        # `apply` writes nothing of it; a new case takes the test's floor.
        derived = {"floor": 1e-11, "floor_derived": "a test's stated rounding bound"}
        cases = {"m.g.tiny": wide, "m.g.new": {**_m("m.g.new", 1e-14, 1e-15), **derived}}
        groups = {"m.g": {"oracles": {"scikit-learn": "1.9.1"}, "dataset": "", "tests": []}}
        verdicts = oracles.judge_all(self.doc, cases, groups)
        new = tomllib.loads(oracles.apply(SMALL, self.doc, cases, groups, verdicts)[0])["case"]
        assert new["m.g.tiny"] == self.doc["case"]["m.g.tiny"]
        assert new["m.g.new"]["floor"] == 1e-11

    def test_a_floor_is_measured_or_derived(self):
        """A floor more than eight times the gap measured on the ledger's
        platform lets the error grow that far unseen: refused, for a case in
        the ledger and a new one, unless the test names the bound it is."""
        loose = _m("m.g.tiny", 1e-14, 1e-15)
        assert _status(self.doc, loose) == {"m.g.tiny": "over"}
        assert set(_status(self.doc, _m("m.g.tiny", 2e-13, 1e-15)).values()) == {"ok"}
        derived = {**loose, "floor_derived": "n u for a sum of n terms"}
        assert set(_status(self.doc, derived).values()) == {"ok"}
        # Another platform's run is not the measurement the rule reads.
        assert set(_status(self.doc, {**loose, "platform": "darwin-arm64"}).values()) == {"ok"}
        new = {**_m("m.g.new", 1e-14, 1e-15), "floor": 1e-12}
        groups = {"m.g": {"oracles": {"scikit-learn": "1.9.1"}, "dataset": "", "tests": []}}
        verdicts = oracles.judge_all(self.doc, {"m.g.new": new}, groups)
        assert [v.status for v in verdicts if v.key == "m.g.new"] == ["over"]
        text, _ = oracles.apply(SMALL, self.doc, {"m.g.new": new}, groups, verdicts)
        assert "m.g.new" not in tomllib.loads(text)["case"]

    def test_a_floor_is_held_to_the_largest_gap_measured(self):
        """One CI runner reads a round-off case several times under another,
        so the gap is the larger of this run's and the ledger's: a floor 7x
        the recorded gap but 12x this run's passes; one 9x the recorded gap
        and more of this run's fails, whichever run is smaller."""
        floor = 1e-12

        def ledger(worst: float) -> dict:
            return tomllib.loads(SMALL.replace("worst = 1e-14\n", f"worst = {worst!r}\n"))

        run = _m("m.g.tiny", floor / 12, 1e-15)
        assert set(_status(ledger(floor / 7), run).values()) == {"ok"}
        assert _status(ledger(floor / 9), run) == {"m.g.tiny": "over"}
        # This run's gap justifies it alone where the ledger's is smaller.
        assert set(_status(ledger(floor / 12), _m("m.g.tiny", floor / 7, 1e-15)).values()) == {"ok"}
        # The message names both gaps and the largest one the floor is held to.
        doc = ledger(floor / 9)
        cases = {"m.g.tiny": run}
        groups = {"m.g": {"oracles": run["oracles"], "dataset": "", "tests": []}}
        (why,) = [v.message for v in oracles.judge_all(doc, cases, groups) if v.status == "over"]
        assert "9 times the largest gap measured" in why
        assert f"this run's, {oracles._fmt(floor / 12)}" in why
        assert f"the ledger's, {oracles._fmt(floor / 9)}" in why

    def test_the_pending_loose_floors_only_shrink(self):
        """Each pending case is still in the ledger with a floor past the
        multiple: one tightened or derived leaves the list, and the list
        never grows past the 108 it began with."""
        assert len(oracles.LOOSE_FLOORS_PENDING) <= 105
        for case in sorted(oracles.LOOSE_FLOORS_PENDING):
            e = DOC["case"].get(case)
            assert e is not None and "worst" in e, f"{case}: gone from the ledger; drop it"
            gap = abs(e["worst"] - e.get("ideal", 0.0))
            assert e.get("floor", 0.0) > oracles.FLOOR_MULTIPLE * gap, f"{case}: fixed; drop it"

    def test_a_case_tolerance_added_or_widened_needs_an_entry(self):
        # A case with no tolerance has the file's: one of its own above it is
        # a raise, and so is a wider one; a narrower one is a tightening.
        own = SMALL.replace("p95 = 0.05\nn = 50\n", "p95 = 0.05\nn = 50\ntolerance = 0.06\n")
        errors = oracles.check_history([("a" * 40, SMALL)], own)
        assert errors == [
            "working tree: m.g.err.tolerance: 0.02 -> 0.06 with no [[raised]] entry for it"
        ]
        entry = (
            '\n[[raised]]\nkey = "m.g.err.tolerance"\nfrom = 0.02\nto = 0.06\n'
            'date = 2026-10-28\nreason = "it moves with the runner\'s CPU"\n'
            'changelog = "the runner"\n'
        )
        assert oracles.check_history([("a" * 40, SMALL)], own + entry) == []
        assert oracles.check_file(tomllib.loads(own + entry), "- the runner") == []
        wider = own.replace("tolerance = 0.06", "tolerance = 0.08")
        assert oracles.check_history([("a" * 40, own + entry)], wider + entry)
        count = own.replace("tolerance = 0.06", "tolerance = 0.0")
        assert oracles.check_history([("a" * 40, own + entry)], count + entry) == []
        # Raising the file's tolerance is the file's raise alone.
        both = SMALL.replace("tolerance = 0.02", "tolerance = 0.03")
        errors = oracles.check_history([("a" * 40, SMALL)], both)
        assert len(errors) == 1 and "working tree: tolerance: 0.02 -> 0.03" in errors[0]
        # A case's tolerance is a share from 0 to below 0.5.
        for bad in ("0.5", "-0.01"):
            doc = tomllib.loads(own.replace("tolerance = 0.06", f"tolerance = {bad}"))
            assert any("m.g.err.tolerance" in e for e in oracles.check_file(doc, "")), bad

    def test_an_ideal_moved_either_way_needs_an_entry(self):
        # The ideal moved to the measured worst would make the gap 0, a
        # tightening by every other rule.
        for ideal in ("-0.1", "0.1"):
            moved = SMALL.replace("ideal = 0.0\nworst = 0.1\n", f"ideal = {ideal}\nworst = 0.1\n")
            errors = oracles.check_history([("a" * 40, SMALL)], moved)
            assert any(f"m.g.err.ideal: 0 -> {ideal}" in e for e in errors), errors
        entry = (
            '\n[[raised]]\nkey = "m.g.err.ideal"\nfrom = 0.0\nto = 0.1\ndate = 2026-10-31\n'
            'reason = "the test now measures the error from its bias"\nchangelog = "its bias"\n'
        )
        assert oracles.check_history([("a" * 40, SMALL)], moved + entry) == []
        assert not [
            e for e in oracles.check_file(tomllib.loads(moved + entry), "- its bias") if "[[" in e
        ]
        same = entry.replace("to = 0.1", "to = 0.0")
        doc = tomllib.loads(SMALL + same)
        assert "asks no more of the ledger" in oracles.check_file(doc, "- its bias")[0]

    def test_a_case_or_group_dropped_needs_a_retired_entry(self):
        start = SMALL.index('[case."m.g.ari"]')
        dropped = SMALL[:start] + SMALL[SMALL.index('[case."m.g.tiny"]') :]
        errors = oracles.check_history([("a" * 40, SMALL)], dropped)
        assert errors and all("m.g.ari." in e and "[[retired]]" in e for e in errors), errors
        assert {e.split(":")[0].rsplit(".", 1)[1] for e in errors} == {
            "worst",
            "p95",
            "floor",
            "tolerance",
            "ideal",
            "n",
        }
        retired = '\n[[retired]]\nkey = "m.g.ari"\ndate = 2026-10-31\nreason = "{}"\n'
        why = "renamed to m.g.score with its test"
        assert oracles.check_history([("a" * 40, SMALL)], dropped + retired.format(why)) == []
        assert oracles.check_file(tomllib.loads(dropped + retired.format(why)), "") == []
        # A group's key retires its every case; a retired key still in the
        # file, or a reason of a word or two, is refused.
        group = retired.replace('"m.g.ari"', '"m.g"').format(why)
        assert oracles.check_history([("a" * 40, SMALL)], dropped + group) == []
        assert "still has it" in oracles.check_file(tomllib.loads(dropped + group), "")[0]
        short = oracles.check_file(tomllib.loads(dropped + retired.format("renamed")), "")
        assert "says too little" in short[0]
        # A raise the case took before it was dropped stays as history.
        raised = SMALL.replace("worst = 0.9\n", "worst = 0.85\n")
        entry = (
            '\n[[raised]]\nkey = "m.g.ari.worst"\nfrom = 0.9\nto = 0.85\ndate = 2026-10-26\n'
            'reason = "the price of a change worth having"\nchangelog = "worth having"\n'
        )
        history = [("a" * 40, SMALL), ("b" * 40, raised + entry)]
        final = dropped + entry + retired.format(why)
        assert oracles.check_history(history, final) == []
        assert oracles.check_file(tomllib.loads(final), "- worth having") == []

    def test_fewer_values_than_the_ledgers_fail_and_apply_writes_none_of_them(self):
        # 40 seeds of the 50 the ledger summarized: a lower worst is no gain.
        fewer = _m("m.g.err", 0.09, 0.04, n=40)
        assert _status(self.doc, fewer) == {"m.g.err": "fewer"}
        assert _status(self.doc, {**fewer, "platform": "darwin-arm64"}) == {"m.g.err": "fewer"}
        cases = {"m.g.err": fewer}
        groups = {"m.g": {"oracles": {"scikit-learn": "1.9.1"}, "dataset": "", "tests": []}}
        verdicts = oracles.judge_all(self.doc, cases, groups)
        assert [v.failed for v in verdicts] == [True]
        text, done = oracles.apply(SMALL, self.doc, cases, groups, verdicts)
        assert tomllib.loads(text)["case"]["m.g.err"] == self.doc["case"]["m.g.err"]
        assert not done
        # More values are written.
        more = {"m.g.err": _m("m.g.err", 0.1, 0.05, n=60)}
        verdicts = oracles.judge_all(self.doc, more, groups)
        text, _ = oracles.apply(SMALL, self.doc, more, groups, verdicts)
        assert tomllib.loads(text)["case"]["m.g.err"]["n"] == 60
        # In the file's history, a count cut by hand needs an entry.
        cut = SMALL.replace("p95 = 0.05\nn = 50\n", "p95 = 0.05\nn = 40\n")
        errors = oracles.check_history([("a" * 40, SMALL)], cut)
        assert errors == ["working tree: m.g.err.n: 50 -> 40 with no [[raised]] entry for it"]

    def test_the_history_is_mains_first_parents(self, monkeypatch):
        calls = []

        def git(*args: str) -> str:
            calls.append(args)
            return "false" if args[0] == "rev-parse" else ""

        monkeypatch.setattr(oracles, "_git", git)
        oracles.history()
        assert calls[1][:3] == ("log", "--first-parent", "--reverse"), calls

    def test_a_version_that_does_not_parse_is_skipped_only_by_name(self, monkeypatch):
        """A committed version that does not parse fails ``history`` unless
        ``UNPARSABLE_VERSIONS`` names it with a reason; a named one is left
        out and the rest are read."""
        broken = SMALL + '\nkey = "m.g.err.worst"\nkey = "twice"\n'
        with pytest.raises(tomllib.TOMLDecodeError):
            tomllib.loads(broken)
        texts = {"a" * 40: SMALL, "b" * 40: broken, "c" * 40: SMALL}

        def git(*args: str) -> str:
            if args[0] == "rev-parse":
                return "false"
            if args[0] == "log":
                return "\n".join(texts)
            return texts[args[1].split(":")[0]]

        monkeypatch.setattr(oracles, "_git", git)
        with pytest.raises(oracles.UnparsableVersion, match="bbbbbbbbbb"):
            oracles.history()
        monkeypatch.setitem(oracles.UNPARSABLE_VERSIONS, "b" * 40, "a test's broken version")
        versions, _ = oracles.history()
        assert [s for s, _ in versions] == ["a" * 40, "c" * 40]
        # A version that parses is read even when named.
        monkeypatch.setitem(oracles.UNPARSABLE_VERSIONS, "a" * 40, "named but whole")
        assert len(oracles.history()[0]) == 2
        for sha, reason in oracles.UNPARSABLE_VERSIONS.items():
            assert len(sha) == 40 and reason.strip(), sha

    def test_a_release_signs_off_the_drift_since_the_last_release(self):
        """Each raise had its entry; the release holds their sum: a number
        worse by more than ``drift_signoff`` since the last release needs a
        ``[[signoff]]`` for the version, and one within it or better does
        not."""
        released = tomllib.loads(SMALL)
        within = tomllib.loads(SMALL.replace("worst = 0.1\n", "worst = 0.109\n"))
        assert oracles.signoff_failures(released, within, "9.9.0", "v9.8.0") == []
        past = SMALL.replace("worst = 0.1\n", "worst = 0.2\n")
        (error,) = oracles.signoff_failures(released, tomllib.loads(past), "9.9.0", "v9.8.0")
        assert error.startswith("m.g.err.worst: 0.1 -> 0.2 (+100%) since v9.8.0"), error
        entry = (
            '\n[[signoff]]\nkey = "m.g.err.worst"\nversion = "9.9.0"\n'
            'reason = "the price of a change worth having"\n'
        )
        signed = tomllib.loads(past + entry)
        assert oracles.signoff_failures(released, signed, "9.9.0", "v9.8.0") == []
        assert oracles.signoff_failures(released, signed, "9.10.0", "v9.8.0"), "one version's"
        better = tomllib.loads(SMALL.replace("worst = 0.1\n", "worst = 0.05\n"))
        assert oracles.signoff_failures(released, better, "9.9.0", "v9.8.0") == []
        assert oracles.check_file(signed, "") == []
        bad = tomllib.loads(past + entry.replace("m.g.err.worst", "m.g.nothing"))
        assert any("no such number" in e for e in oracles.check_file(bad, ""))
        # A wider share is a raise of its own.
        wider = SMALL.replace("drift_signoff = 0.1\n", "drift_signoff = 0.5\n")
        (error,) = oracles.check_history([("a" * 40, SMALL)], wider)
        assert error.startswith("working tree: drift_signoff: 0.1 -> 0.5"), error

    def test_a_rerun_on_another_platform_reruns_every_group(self, tmp_path, monkeypatch):
        hashes = tmp_path / "hashes.toml"
        hashes.write_text('[meta]\nplatform = "darwin-arm64"\n\n[hashes]\n', encoding="utf-8")
        monkeypatch.setattr(oracles, "HASHES", hashes)
        found = {g: {"platform": "linux-x86_64"} for g in ("m.a", "m.b")}
        assert "re-runs every group (1 not chosen: m.b)" in oracles._other_platform(found, ["m.a"])
        assert oracles._other_platform(found, ["m.a", "m.b"]) == ""
        here = {g: {"platform": "darwin-arm64"} for g in ("m.a", "m.b")}
        assert oracles._other_platform(here, ["m.a"]) == ""

    def test_records_are_the_worst_seed_and_the_nearest_rank_p95(self):
        values = np.r_[np.arange(1, 101) / 100.0]
        worst, p95, n = ledger.summarize(values)
        assert (worst, p95, n) == (1.0, 0.95, 100)
        worst, p95, _ = ledger.summarize(values, ideal=1.0)
        assert (worst, p95) == (0.01, 0.06)
        with pytest.raises(ValueError, match="not finite"):
            ledger.summarize([0.1, np.nan])


def _check(tmp_path, *lines: dict, args: tuple[str, ...] = ()) -> tuple[int, str]:
    """``oracles.py check`` on records holding ``lines``, against SMALL."""
    import subprocess

    (tmp_path / "ledger.toml").write_text(SMALL, encoding="utf-8")
    records = tmp_path / "records"
    records.mkdir(exist_ok=True)
    (records / "records-1.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
    )
    res = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "oracles.py"),
            "check",
            str(records),
            "--ledger",
            str(tmp_path / "ledger.toml"),
            *args,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    return res.returncode, res.stdout


class TestTheCheckCommand:
    """The command CI's ledger job runs, end to end on records as
    ``ledger.record`` writes them: a case 3% worse than the ledger fails,
    one 3% better fails naming the number to tighten to, and one within 2%
    passes."""

    rest = (_m("m.g.ari", 0.9, 0.95, ideal=1.0), _m("m.g.tiny", 2e-13, 1e-15))

    def test_within_the_tolerance_passes(self, tmp_path):
        code, out = _check(tmp_path, _m("m.g.err", 0.101, 0.0495), *self.rest)
        assert code == 0, out

    def test_a_worse_case_fails(self, tmp_path):
        code, out = _check(tmp_path, _m("m.g.err", 0.103, 0.05), *self.rest)
        assert code == 1 and "::error::m.g.err.worst: 0.103" in out, out
        assert "past the ledger's 0.1" in out

    def test_a_better_case_fails_asking_to_tighten(self, tmp_path):
        code, out = _check(tmp_path, _m("m.g.err", 0.097, 0.05), *self.rest)
        assert code == 1 and "tighten it to 0.097 (`apply`)" in out, out

    def test_a_case_a_complete_run_left_out_fails_and_so_does_an_incomplete_run(self, tmp_path):
        one = _m("m.g.err", 0.1, 0.05)
        code, out = _check(tmp_path, one, args=("--expect-shards", "1"))
        assert code == 1 and "0 of 1 shards finished" in out, out
        assert "m.g.ari" not in out, "an incomplete run is not judged on what it left out"
        (tmp_path / "records" / "done").touch()
        code, out = _check(tmp_path, one, args=("--expect-shards", "1"))
        assert code == 1 and "::error::m.g.ari: in the ledger, and the run did not" in out, out


class TestTheHash:
    def test_the_last_bits_do_not_move_it_and_a_real_change_does(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(10_000) * 10.0 ** rng.uniform(-6, 6, 10_000)
        base = ledger.canonical(x).hexdigest()
        # Every value moved by up to 1e-12 relative, as another libm's last
        # bits can: the chance that one of 10,000 straddles a 24-bit
        # rounding boundary is about 10,000 x 1e-12 / 6e-8, 1.7e-1 at most
        # here -- so the seed is one where none does, and the 1e-15 moves
        # the usual differences make never do.
        for scale in (1e-15, 1e-13):
            moved = x * (1 + scale * rng.uniform(-1, 1, x.size))
            assert ledger.canonical(moved).hexdigest() == base, scale
        changed = x.copy()
        changed[17] *= 1 + 1e-6
        assert ledger.canonical(changed).hexdigest() != base
        assert ledger.canonical(x, bits=52).hexdigest() != base

    def test_round_off_about_zero_and_minus_zero_hash_as_zero(self):
        a = np.array([1.0, 3e-17, -0.0, 2.0])
        b = np.array([1.0, -2e-17, 0.0, 2.0])
        assert ledger.canonical(a).hexdigest() == ledger.canonical(b).hexdigest()

    def test_a_value_at_a_power_of_two_does_not_straddle(self):
        # 1.0 and the doubles either side of it round to the same 24 bits.
        a = np.array([1.0, 0.5])
        b = np.array([np.nextafter(1.0, 0.0), np.nextafter(0.5, 1.0)])
        assert ledger.canonical(a).hexdigest() == ledger.canonical(b).hexdigest()

    def test_frames_and_nested_outputs_hash_by_kind_shape_and_nulls(self):
        f = pl.DataFrame({"a": [1.0, None, 3.0], "b": [1, 2, 3]})
        g = pl.DataFrame({"a": [1.0, 0.0, 3.0], "b": [1, 2, 3]})
        assert ledger.canonical(f).hexdigest() != ledger.canonical(g).hexdigest()
        assert (
            ledger.canonical([1.0, 2.0]).hexdigest() != ledger.canonical([[1.0], [2.0]]).hexdigest()
        )
        assert ledger.canonical({"x": 1}).hexdigest() == ledger.canonical({"x": 1}).hexdigest()

    def test_a_tests_source_counts_and_its_docstring_does_not(self, tmp_path, monkeypatch):
        src = 'def test_a():\n    """Prose."""\n    assert 1 < 2\n'
        (tmp_path / "t.py").write_text(src, encoding="utf-8")
        monkeypatch.setattr(ledger, "REPO", tmp_path)
        a = ledger.source_of("t.py::test_a[x]")
        (tmp_path / "t.py").write_text(src.replace("Prose.", "Other prose."), encoding="utf-8")
        assert ledger.source_of("t.py::test_a") == a
        (tmp_path / "t.py").write_text(src.replace("1 < 2", "1 < 3"), encoding="utf-8")
        assert ledger.source_of("t.py::test_a") != a


# --- the workflow ------------------------------------------------------------------


def test_the_oracle_workflow_records_every_shard_and_checks_the_ledger():
    wf = yaml.safe_load((REPO / ".github/workflows/oracles.yml").read_text(encoding="utf-8"))
    on = wf.get(True, wf.get("on"))
    assert "schedule" in on, "the weekly full sweep"
    # Every push to main runs every case, so a bump of an oracle library or
    # a dataset's loader re-runs everything on the push that carries it.
    assert on["push"] == {"branches": ["main"]}, on["push"]
    assert "github.event_name" in wf["concurrency"]["group"], "a push cannot cancel the sweep"
    # One job fetches every dataset, failing on any it cannot get, and
    # hands them to every shard, which downloads none.
    fetch = wf["jobs"]["datasets"]
    # How the job survives an outage at a source (the cache, the last run's
    # artifact, the weekly fresh fetch): tests/test_data_and_reference.py.
    assert "oracles.py fetch" in " ".join(str(s.get("run", "")) for s in fetch["steps"])
    grid = wf["jobs"]["grid"]
    assert grid["needs"] == "datasets"
    assert not [s for s in grid["steps"] if "actions/cache" in str(s.get("uses", ""))]
    assert any(
        "download-artifact" in str(s.get("uses", ""))
        and s.get("with", {}).get("name") == "oracle-datasets"
        for s in grid["steps"]
    )
    # A skip's reason shows in the log (`s` in `-r`).
    assert "-rfEsxX" in " ".join(str(s.get("run", "")) for s in grid["steps"])
    assert grid["env"][oracles.OUT_VARIABLE]
    n = len(grid["strategy"]["matrix"]["shard"])
    uploads = [s for s in grid["steps"] if "upload-artifact" in str(s.get("uses", ""))]
    # The records whatever became of the shard, and what it was built from,
    # which a release reads, only where its tests passed.
    records, account = uploads
    assert records["if"] == "always()" and records["with"]["path"] == "records"
    assert "if" not in account and account["with"]["path"] == "built-by.json"
    job = wf["jobs"]["ledger"]
    assert job["needs"] == "grid" and "always()" in job["if"]
    assert job["steps"][0]["with"]["fetch-depth"] == 0, "the raise rule reads the whole history"
    runs = " ".join(str(s.get("run", "")) for s in job["steps"])
    assert "oracles.py raises" in runs
    assert f"oracles.py check records --expect-shards {n} --measured measured.json" in runs
    assert "uv " not in runs, "the check needs no project environment"


def test_every_kind_has_a_row_in_the_oracle_coverage_inventory():
    """The coverage record is kept by hand, which is how three kinds landed
    without a row (review X5-15): each kind has one in its inventory."""
    lines = (REPO / "docs/records/ORACLE-COVERAGE.md").read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("## 2. Inventory"))
    end = next(i for i, ln in enumerate(lines) if ln.startswith("### 2.11"))
    firsts = [
        ln.split("|")[1] for ln in lines[start:end] if ln.startswith("|") and ln.count("|") > 3
    ]
    missing = [
        k
        for k in _kinds()
        if not any(re.search(rf"`(po\.|rp\.)?{re.escape(k)}[(`]", f) for f in firsts)
    ]
    assert not missing, missing
