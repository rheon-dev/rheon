"""`scripts/mutants_report.py`, `scripts/mutants_equivalent/` and
`scripts/mutants_tolerated/`: the report the mutation-testing jobs print,
and the mutants it does not count (task 158). And
`scripts/mutants_shards.py`, which sizes the changed lines' pass (task 219),
`scripts/mutants_listed.py`, which leaves the listed mutants out of it, and
`scripts/mutants_rest.py`, which runs again what its shards did not reach."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path

import pytest

TIER = "essential"

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("mutants_report", REPO / "scripts/mutants_report.py")
assert _spec and _spec.loader
report_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report_mod)
_spec = importlib.util.spec_from_file_location("mutants_shards", REPO / "scripts/mutants_shards.py")
assert _spec and _spec.loader
shards_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(shards_mod)
sys.path.insert(0, str(REPO / "scripts"))
import mutants_listed as listed_mod  # noqa: E402
import mutants_rest as rest_mod  # noqa: E402


def test_every_equivalent_still_finds_its_line():
    """An entry lapses when its line changes, and this says so: a lapsed
    entry would let a real survivor on a rewritten line be reported, which
    is the safe side, but the list should not carry dead entries."""
    entries = report_mod.load_equivalents()
    assert entries, "the list is empty"
    for e in entries:
        assert {"file", "function", "mutation", "line_has", "why"} <= set(e), e
        assert set(e) <= {"file", "function", "mutation", "line_has", "why", "columns"}, e
        # cargo-mutants' two kinds: an operator or a body replaced, and a match
        # arm or an operator deleted (task 158 named the first `delete`).
        assert re.fullmatch(r"replace .+ with .+|delete .+", e["mutation"]), e["mutation"]
        source = (REPO / e["file"]).read_text(encoding="utf-8")
        assert e["line_has"] in source, f"{e['file']}: no line has {e['line_has']!r}"
        # A generic function is `fn name<'a>(`, so the name ends at `<` or `(`.
        name = re.escape(e["function"].rsplit("::", 1)[-1])
        assert re.search(rf"\bfn {name}\s*[<(]", source), e["function"]
        if "columns" in e:
            # As a tolerated entry's: each column holds the operator replaced.
            end = source.index(e["line_has"]) + len(e["line_has"])
            line = source[source.rfind("\n", 0, end) + 1 : source.find("\n", end)]
            operator = e["mutation"].split()[1]
            for column in e["columns"]:
                assert line[column - 1 :].startswith(operator), (e["line_has"], column)


@pytest.mark.parametrize("which", ["EQUIVALENTS", "TOLERATED"])
def test_every_entry_is_in_its_modules_file(which):
    """A file is named by its entries' crate and first path under ``src/``,
    so an entry is found, and added, in one place."""
    files = sorted(getattr(report_mod, which).glob("*.toml"))
    assert files
    for f in files:
        for name in re.findall(r'^file = "([^"]+)"', f.read_text(encoding="utf-8"), re.M):
            crate, module = re.fullmatch(r"crates/([^/]+)/src/([^/.]+).*\.rs", name).groups()
            assert f.stem == f"{crate}-{module}", (f.name, name)


#: The reasons the comment on `mutants_report.TOLERATED` gives for keeping a
#: survivor; an entry names one of them.
KINDS = {"rounding", "below-error", "tie", "test-build", "input-bound", "slow", "loop"}


def test_every_tolerated_entry_still_finds_its_line_and_column():
    """As an equivalent does, and each of its `columns` holds the operator the
    mutation replaces, so a column cannot drift off the operator it names."""
    entries = report_mod.load_tolerated()
    assert entries, "the list is empty"
    script = (REPO / "scripts/mutants_report.py").read_text(encoding="utf-8")
    assert all(f"#:   {k} " in script for k in KINDS), "the comment on TOLERATED names each kind"
    for e in entries:
        assert {"file", "function", "mutation", "line_has", "kind", "why"} <= set(e), e
        assert set(e) <= {"file", "function", "mutation", "line_has", "kind", "why", "columns"}, e
        assert e["kind"] in KINDS, e["kind"]
        assert re.fullmatch(r"replace .+ with .+|delete .+", e["mutation"]), e["mutation"]
        source = (REPO / e["file"]).read_text(encoding="utf-8")
        # Unique in its file, so the entry cannot cover a twin a test catches;
        # a `line_has` over two lines tells such twins apart.
        found = source.count(e["line_has"])
        assert found == 1, f"{e['file']}: {found} places have {e['line_has']!r}"
        name = re.escape(e["function"].rsplit("::", 1)[-1])
        assert re.search(rf"\bfn {name}\s*[<(]", source), e["function"]
        end = source.index(e["line_has"]) + len(e["line_has"])
        line = source[source.rfind("\n", 0, end) + 1 : source.find("\n", end)]
        operator = e["mutation"].split()[1]
        for column in e.get("columns", []):
            assert line[column - 1 :].startswith(operator), (e["line_has"], column)


def test_no_mutant_is_both_equivalent_and_tolerated():
    """An entry in both lists would be counted as an equivalent and its
    tolerance never read: a mutant belongs to one."""
    keys = {
        (e["file"], e["function"], e["mutation"], e["line_has"])
        for e in report_mod.load_equivalents()
    }
    both = [
        e
        for e in report_mod.load_tolerated()
        if (e["file"], e["function"], e["mutation"], e["line_has"]) in keys
    ]
    assert not both, both


def test_each_list_names_a_mutant_once():
    """An entry written twice -- two reasons for one mutant -- leaves a reader
    to wonder which one holds, and one of them can go stale unseen. A mutant
    is its file, function, mutation, line and columns."""
    for entries in (report_mod.load_equivalents(), report_mod.load_tolerated()):
        keys = [
            (e["file"], e["function"], e["mutation"], e["line_has"], tuple(e.get("columns", [])))
            for e in entries
        ]
        twice = sorted({k for k in keys if keys.count(k) > 1})
        assert not twice, twice


def _run(tmp_path: Path, missed: list[tuple[str, int, str]]) -> Path:
    """A mutants.out with a caught mutant and the given missed ones."""

    def outcome(line: int, what: str, summary: str) -> dict:
        return {
            "scenario": {
                "Mutant": {
                    "name": f"src/m.rs:{line}:9: {what} in f",
                    "file": "src/m.rs",
                    "function": {"function_name": "f"},
                    "span": {"start": {"line": line, "column": 9}},
                }
            },
            "summary": summary,
        }

    run = tmp_path / "mutants.out"
    run.mkdir()
    outcomes = [{"scenario": "Baseline", "summary": "Success"}]
    outcomes += [outcome(1, "replace + with -", "CaughtMutant")]
    outcomes += [outcome(line, what, "MissedMutant") for _, line, what in missed]
    (run / "outcomes.json").write_text(json.dumps({"outcomes": outcomes}), encoding="utf-8")
    return run


EQUIVALENT = {
    "file": "src/m.rs",
    "function": "f",
    "mutation": "replace > with >=",
    "line_has": "if w > 0.0 {",
    "why": "w is positive here",
}


def test_an_equivalent_is_not_counted_and_follows_its_line(tmp_path):
    (tmp_path / "src").mkdir()
    # The line the entry names has moved from 2 to 4, and a second missed
    # mutant sits on a line no entry names.
    (tmp_path / "src/m.rs").write_text(
        "a\nb\nc\n    if w > 0.0 {\nlet x = y < z;\n", encoding="utf-8"
    )
    run = _run(tmp_path, [("", 4, "replace > with >="), ("", 5, "replace < with <=")])
    text, missed = report_mod.report([run], root=tmp_path, equivalents=[EQUIVALENT])
    assert missed == 1
    assert "3 mutants: 1 caught, 1 survived, 1 equivalent" in text
    assert "src/m.rs:5:9" in text.split("### Equivalent")[0]
    assert "w is positive here" in text


def test_a_survivor_outside_any_function_is_reported_beside_list_entries(tmp_path):
    """A mutant cargo-mutants makes outside a function -- a constant's value,
    as `PAR_MIN_ENTRIES`' -- has no `function` in its outcome. In a file the
    lists name, the report read `function_name` from it and crashed (task
    234); it is a survivor no entry can name."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src/m.rs").write_text(
        "a\n    if w > 0.0 {\nconst N: u32 = 1 << 3;\n", encoding="utf-8"
    )
    run = _run(tmp_path, [("", 3, "replace << with >>")])
    data = json.loads((run / "outcomes.json").read_text(encoding="utf-8"))
    data["outcomes"][-1]["scenario"]["Mutant"]["function"] = None
    (run / "outcomes.json").write_text(json.dumps(data), encoding="utf-8")
    text, missed = report_mod.report([run], root=tmp_path, equivalents=[EQUIVALENT])
    assert missed == 1
    assert "src/m.rs:3:9" in text


def test_an_equivalent_lapses_when_its_line_changes(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/m.rs").write_text("a\n    if w >= 1.0 {\n", encoding="utf-8")
    run = _run(tmp_path, [("", 2, "replace > with >=")])
    _, missed = report_mod.report([run], root=tmp_path, equivalents=[EQUIVALENT])
    assert missed == 1


def test_a_change_with_no_mutable_code_is_reported_as_such(tmp_path):
    empty = tmp_path / "mutants.out"
    empty.mkdir()
    text, missed = report_mod.report([empty], root=tmp_path, equivalents=[])
    assert missed == 0 and "No mutants" in text


def _listed(run: Path, n: int) -> None:
    """The run's list of the mutants it was given, as the jobs write it."""
    lines = "".join(f"src/m.rs:{i}:9: replace + with - in f\n" for i in range(n))
    (run / "listed.txt").write_text(lines, encoding="utf-8")


def test_a_run_that_stopped_early_is_incomplete(tmp_path):
    """A shard stopped at its time limit tests fewer mutants than it was
    given, and its outcomes stop where it stopped. The report counted what
    it found, so a shard cut short read as a smaller clean one (task 155)."""
    run = _run(tmp_path, [("", 2, "replace > with >=")])
    _listed(run, 5)
    assert report_mod.incomplete([run]) == ["mutants.out: tested 2 of the 5 mutants it was given"]
    text, _ = report_mod.report([run], root=tmp_path, equivalents=[])
    assert "### Incomplete" in text and "tested 2 of the 5" in text


def test_a_run_that_sent_nothing_is_missing(tmp_path):
    """A shard killed outright uploads nothing: the report knows how many
    runs to expect, and a path that is not a directory is not one."""
    run = _run(tmp_path, [])
    _listed(run, 1)
    assert report_mod.incomplete([run, tmp_path / "absent"], expect_runs=3) == [
        "2 of the 3 runs reported nothing"
    ]


def test_completeness_and_survivors_set_the_exit_apart(tmp_path):
    """The weekly report fails on an incomplete pass, never on a survivor;
    the job on a change's lines fails on both."""
    run = _run(tmp_path, [("", 2, "replace < with <=")])
    _listed(run, 2)
    assert report_mod.incomplete([run], expect_runs=1) == []
    env = {k: v for k, v in os.environ.items() if k != "GITHUB_STEP_SUMMARY"}

    def exit_code(*flags: str) -> int:
        script = str(REPO / "scripts/mutants_report.py")
        cmd = [sys.executable, script, str(run), *flags]
        return subprocess.run(cmd, capture_output=True, env=env, check=False).returncode

    assert exit_code("--expect-runs", "1", "--fail-on-incomplete") == 0
    assert exit_code("--fail-on-missed") == 1
    _listed(run, 3)
    assert exit_code("--fail-on-incomplete") == 1
    assert exit_code() == 0


TOLERATED = {
    "file": "src/m.rs",
    "function": "f",
    "mutation": "replace < with <=",
    "line_has": "let x = y < z;",
    "kind": "rounding",
    "why": "y and z are never equal here",
}


def test_a_tolerated_survivor_is_shown_apart_and_fails_nothing(tmp_path):
    """A tolerated mutant is listed under its kind with its reason, counted
    apart from the survivors, and leaves `missed` -- what `--fail-on-missed`
    reads -- at the survivors alone (task 158)."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src/m.rs").write_text(
        "a\nb\nc\n    if w > 0.0 {\nlet x = y < z;\n", encoding="utf-8"
    )
    run = _run(tmp_path, [("", 5, "replace < with <="), ("", 4, "replace > with >=")])
    text, missed = report_mod.report([run], root=tmp_path, equivalents=[], tolerated=[TOLERATED])
    assert missed == 1
    assert "3 mutants: 1 caught, 1 survived, 0 equivalent, 1 tolerated" in text
    survivors, kept = text.split("### Tolerated")
    assert "src/m.rs:4:9" in survivors and "src/m.rs:5:9" not in survivors
    assert "**rounding** (1)" in kept and "y and z are never equal here" in kept
    only = tmp_path / "only"  # a run whose one missed mutant is tolerated
    only.mkdir()
    run = _run(only, [("", 5, "replace < with <=")])
    _, missed = report_mod.report([run], root=tmp_path, equivalents=[], tolerated=[TOLERATED])
    assert missed == 0


def test_a_loop_entry_sets_its_timeout_apart_and_excuses_no_survivor(tmp_path):
    """A `loop` entry names a mutant that makes a loop endless, which times
    out rather than survives: the report lists that timeout under the kind
    with its reason, and a timeout no entry names under the timeouts, where
    it fails the report as a survivor does. The same entry does not excuse a
    survivor on its line (task 250)."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src/m.rs").write_text(
        "a\nb\nc\n    if w > 0.0 {\nlet x = y < z;\n", encoding="utf-8"
    )
    run = _run(tmp_path, [("", 5, "replace < with <=")])
    data = json.loads((run / "outcomes.json").read_text(encoding="utf-8"))
    hung = json.loads(json.dumps(data["outcomes"][-1]))
    hung["summary"] = "Timeout"
    other = json.loads(json.dumps(hung))
    other["scenario"]["Mutant"]["name"] = "src/m.rs:4:9: replace > with >= in f"
    other["scenario"]["Mutant"]["span"]["start"]["line"] = 4
    data["outcomes"] += [hung, other]
    (run / "outcomes.json").write_text(json.dumps(data), encoding="utf-8")
    loop = {**TOLERATED, "kind": "loop", "why": "the loop never ends"}
    text, missed = report_mod.report([run], root=tmp_path, equivalents=[], tolerated=[loop])
    # The survivor and the timeout no entry names (PLAN 578j, CI-3: the
    # timeout once passed the report green).
    assert missed == 2, text
    assert (
        "4 mutants: 1 caught, 1 survived, 0 equivalent, 1 tolerated, 2 timed out (1 untolerated)"
        in text
    )
    survivors, rest = text.split("### Timed out")
    timeouts, kept = rest.split("### Tolerated")
    assert "src/m.rs:5:9" in survivors
    assert "src/m.rs:4:9" in timeouts and "src/m.rs:5:9" not in timeouts
    assert "**loop** (1)" in kept and "src/m.rs:5:9" in kept and "the loop never ends" in kept


def test_a_timeout_alone_fails_the_report(tmp_path):
    """The workflow maps cargo-mutants' exit 3 (timeouts) to 0 and leaves the
    verdict to the report, so a mutant that hangs every test and that no
    `loop` entry names must fail it: it is a mutant no test caught. Before,
    a run whose only uncaught mutant timed out passed (PLAN 578j, CI-3)."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src/m.rs").write_text("a\nb\nc\nd\nlet x = y < z;\n", encoding="utf-8")
    run = _run(tmp_path, [("", 5, "replace < with <=")])
    data = json.loads((run / "outcomes.json").read_text(encoding="utf-8"))
    data["outcomes"][-1]["summary"] = "Timeout"
    (run / "outcomes.json").write_text(json.dumps(data), encoding="utf-8")
    text, missed = report_mod.report([run], root=tmp_path, equivalents=[], tolerated=[])
    assert missed == 1, text
    assert "0 survived" in text and "(1 untolerated)" in text, text
    loop = {**TOLERATED, "kind": "loop", "why": "the loop never ends"}
    _, missed = report_mod.report([run], root=tmp_path, equivalents=[], tolerated=[loop])
    assert missed == 0


def test_a_tolerated_entry_with_columns_holds_only_there(tmp_path):
    """`columns` limits an entry to the operators it names: the same mutation
    one column along, on the same line, is a survivor."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src/m.rs").write_text("let x = y < z && u < v;\n", encoding="utf-8")
    run = tmp_path / "mutants.out"
    run.mkdir()

    def outcome(column: int) -> dict:
        name = f"src/m.rs:1:{column}: replace < with <= in f"
        mutant = {
            "name": name,
            "file": "src/m.rs",
            "function": {"function_name": "f"},
            "span": {"start": {"line": 1, "column": column}},
        }
        return {"scenario": {"Mutant": mutant}, "summary": "MissedMutant"}

    (run / "outcomes.json").write_text(
        json.dumps({"outcomes": [outcome(11), outcome(20)]}), encoding="utf-8"
    )
    entry = {**TOLERATED, "line_has": "let x = y < z && u < v;", "columns": [11]}
    text, missed = report_mod.report([run], root=tmp_path, equivalents=[], tolerated=[entry])
    assert missed == 1
    assert "src/m.rs:1:20" in text.split("### Tolerated")[0]


def test_a_line_has_over_two_lines_holds_only_where_both_are(tmp_path):
    """Two lines alike in one function, one tolerated and one not: a
    `line_has` that takes in the line before tells them apart."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src/m.rs").write_text(
        "let c = a();\nlet f = s > c;\nlet c = b();\nlet f = s > c;\n",
        encoding="utf-8",
    )
    run = _run(tmp_path, [("", 2, "replace > with >="), ("", 4, "replace > with >=")])
    entry = {
        **TOLERATED,
        "mutation": "replace > with >=",
        "line_has": "let c = a();\nlet f = s > c;",
    }
    text, missed = report_mod.report([run], root=tmp_path, equivalents=[], tolerated=[entry])
    assert missed == 1
    survivors, kept = text.split("### Tolerated")
    assert "src/m.rs:4:9" in survivors and "src/m.rs:2:9" in kept


#: The shard size the changed-lines pass runs at, read from the workflow so
#: the tests below hold the value CI uses (review 7 D-3: the workflow moved
#: to 30 while every test still said 40).
PER_SHARD = int(
    re.search(
        r"--per-shard (\d+)", (REPO / ".github/workflows/mutants.yml").read_text(encoding="utf-8")
    ).group(1)
)


def test_the_workflow_sizes_its_shards_at_thirty():
    """The comment beside the listing job counts from this: 256 shards of 30
    is 7,680, past which a shard is dealt more."""
    assert PER_SHARD == 30
    text = (REPO / ".github/workflows/mutants.yml").read_text(encoding="utf-8")
    assert f"past {256 * PER_SHARD:,} mutants a shard is dealt" in text


@pytest.mark.parametrize(
    ("mutants", "shards"),
    [
        (0, 1),
        (1, 1),
        (PER_SHARD, 1),
        (PER_SHARD + 1, 2),
        (2 * PER_SHARD, 2),
        (2 * PER_SHARD + 1, 3),
        (1_346, math.ceil(1_346 / PER_SHARD)),
        (256 * PER_SHARD, 256),
        (256 * PER_SHARD + 1, 256),
        (11_138, 256),
    ],
)
def test_a_shard_for_every_per_shard_mutants_at_least_one_and_at_most_256(mutants, shards):
    """The changed lines' pass takes as many shards as its mutants need at
    ``PER_SHARD`` a shard (task 219; 1,346, the push of 103d721, was 34 at
    40). A change with nothing to mutate still runs one, which reports;
    GitHub's matrix takes at most 256 jobs, so past ``256 * PER_SHARD`` a
    shard is dealt more."""
    assert shards_mod.shards(mutants, per_shard=PER_SHARD) == shards
    assert shards_mod.MOST_SHARDS == 256


def test_slices_deal_no_shard_past_its_share_and_none_nothing():
    """cargo-mutants deals the listing in runs of `ceil(n / k)`. Below the cap no
    shard is dealt more than ``PER_SHARD``, and none is dealt nothing but
    the one shard of a change with nothing to mutate, so no runner sets up
    a build to test nothing."""
    p = PER_SHARD
    for n in [*range(0, 2_000, 7), p, p + 1, 1_345, 1_346, 1_347, 256 * p - 1, 256 * p]:
        k = shards_mod.shards(n, per_shard=p)
        run = -(-n // k)
        dealt = Counter(i // run for i in range(n))
        assert sum(dealt.values()) == n, n
        assert max(dealt.values(), default=0) <= p, (n, k)
        assert len(dealt) == k or n == 0, (n, k)


def _shards_cli(listing: Path) -> subprocess.CompletedProcess[str]:
    script = str(REPO / "scripts/mutants_shards.py")
    cmd = [sys.executable, script, str(listing), "--per-shard", str(PER_SHARD)]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True)


def test_the_listing_job_reads_its_outputs_from_the_script(tmp_path):
    """The lines the listing job appends to `$GITHUB_OUTPUT`: the count of
    mutants, the shard count, and the shards' indices as the JSON list the
    matrix takes. A blank line in the listing is not a mutant."""
    listing = tmp_path / "listed.txt"
    names = "".join(f"crates/x.rs:{i}:9: replace + with - in f\n" for i in range(41))
    listing.write_text(names + "\n", encoding="utf-8")
    done = _shards_cli(listing)
    assert done.stdout == "mutants=41\nshards=2\nmatrix=[0,1]\n"
    assert done.stderr == "mutants: 41, shards: 2, the most a shard is dealt: 21\n"
    listing.write_text("", encoding="utf-8")
    assert _shards_cli(listing).stdout == "mutants=0\nshards=1\nmatrix=[0]\n"


def test_testing_md_counts_the_lists_it_describes():
    """``docs/TESTING.md`` states how many entries the equivalent list holds
    and how many mutants the tolerated list names, in how many entries;
    each is read from the list it describes, so a removed entry (task 243
    took ``Bocpd::prune``'s with its line and left 226 standing, review 7
    D-2) fails here, not in a reader's arithmetic."""
    text = (REPO / "docs/TESTING.md").read_text(encoding="utf-8")
    n_eq = len(report_mod.load_equivalents())
    assert f"Those files hold {n_eq}\nentries" in text, n_eq
    entries = report_mod.load_tolerated()
    # An entry names one mutant per column it gives, else the one on its line.
    named = sum(len(e["columns"]) if isinstance(e.get("columns"), list) else 1 for e in entries)
    assert f"names {named}, in {len(entries)} entries" in text, (named, len(entries))


def _strict(tmp_path: Path, summary: str, log: str, clean: list[list[str]] | None) -> dict:
    """The verdict on a file of two mutants: one caught as it should be, and
    one with this outcome and log."""
    run = tmp_path / "shard"
    (run / "log").mkdir(parents=True)
    ok = "        FAIL [   0.016s] ( 527/6054) rheon-core x::tests::good\n"
    names = [f"crates/x.rs:{i}:9: replace + with - in f" for i in (1, 2)]
    span = {"start": {"line": 1, "column": 9}}
    found = []
    for i, (what, text) in enumerate([("CaughtMutant", ok), (summary, log)]):
        (run / f"log/{i}").write_text(text, encoding="utf-8")
        mutant = {"name": names[i], "file": "crates/x.rs", "function": None, "span": span}
        found.append({"scenario": {"Mutant": mutant}, "summary": what, "log_path": f"log/{i}"})
    (run / "outcomes.json").write_text(json.dumps({"outcomes": found}), encoding="utf-8")
    if clean is not None:
        (run / "clean.json").write_text(json.dumps({"passed": clean}), encoding="utf-8")
    failed: set[str] = set()
    kwargs = {"root": tmp_path, "equivalents": [], "tolerated": []}
    text, _ = report_mod.report([run], expected=names, failed=failed, **kwargs)
    doubts = report_mod.untested([run], names)
    assert ("Incomplete" in text) == bool(doubts), text
    return report_mod.verdict(names, failed, doubts)["files"]["crates/x.rs"]


GOOD = ["rheon-core", "x::tests::good"]
FAILS = "\x1b[31;1m  FAIL\x1b[0m [   0.016s] ( 5/60) \x1b[35mrheon-core::golden\x1b[0m g\n"
STOPPED = "     SIGTERM [ 173.730s] ( 528/6054) rheon-core slow::one\n"
KILLED = (
    "error: could not compile `rheon-core` (lib)\n  process didn't exit successfully (signal: 9)\n"
)
FULL = "error: failed to write x.rlib: No space left on device (os error 28)\n"
TYPES = "error[E0277]: no `Default`\n   --> crates/rheon-core/src/spectral.rs:313:5\n    |\n"
NOTED = "error: a message\n of two lines\n --> crates/x.rs:3:5\n"


@pytest.mark.parametrize(
    ("summary", "log", "clean", "failed", "untested"),
    [
        ("CaughtMutant", FAILS + STOPPED, [GOOD, ["rheon-core::golden", "g"]], 0, 0),
        # Its killer was not seen to pass on this runner's unmutated tree.
        ("CaughtMutant", FAILS + STOPPED, [GOOD, ["rheon-core", "slow::one"]], 0, 1),
        ("CaughtMutant", FAILS, None, 0, 2),
        # Only tests that nextest stopped, or none: nothing caught it.
        ("CaughtMutant", STOPPED, [GOOD, ["rheon-core", "slow::one"]], 0, 1),
        ("CaughtMutant", "", [GOOD], 0, 1),
        ("Unviable", TYPES, [GOOD], 0, 0),
        ("Unviable", NOTED, [GOOD], 0, 0),
        ("Unviable", KILLED, [GOOD], 0, 1),
        ("Unviable", FULL, [GOOD], 0, 1),
        ("Unviable", TYPES + KILLED, [GOOD], 0, 1),
        ("MissedMutant", "", [GOOD], 1, 0),
        ("Timeout", "", [GOOD], 1, 0),
        ("Failure", "", [GOOD], 0, 1),
    ],
)
def test_each_mutant_needs_an_outcome_its_run_supports(
    tmp_path, summary, log, clean, failed, untested
):
    """What `--expected` asks, where no baseline ran on the shard: a survivor
    and a timeout are failures, and an outcome the logs do not bear out is no
    outcome. Any of them keeps the file."""
    f = _strict(tmp_path, summary, log, clean)
    assert (f["mutants"], f["failed"], f["untested"]) == (2, failed, untested)
    assert f["done"] is (failed == untested == 0)


def test_a_tolerated_or_reported_only_survivor_holds_no_file_back(tmp_path):
    names = ["crates/rheon-polars/src/bank.rs:1:9: replace + with - in f"]
    span = {"start": {"line": 1, "column": 9}}
    mutant = {"name": names[0], "file": names[0].split(":")[0], "function": None, "span": span}
    found = [{"scenario": {"Mutant": mutant}, "summary": "MissedMutant", "log_path": "x"}]
    (tmp_path / "outcomes.json").write_text(json.dumps({"outcomes": found}), encoding="utf-8")
    failed: set[str] = set()
    report_mod.report([tmp_path], expected=names, failed=failed)
    f = report_mod.verdict(names, failed, report_mod.untested([tmp_path], names))["files"]
    assert f[mutant["file"]]["done"] is True


def test_a_shard_that_sent_nothing_leaves_its_mutants_untested(tmp_path, monkeypatch, capsys):
    """The report's exit, and the verdict it writes for the ledger, where one
    of two shards is missing: its file stays, and the other's is done."""
    names = [f"crates/{f}.rs:1:9: replace + with - in f" for f in "ab"]
    span = {"start": {"line": 1, "column": 9}}
    run = tmp_path / "shards" / "mutants-changed-0"
    (run / "log").mkdir(parents=True)
    (run / "log/0").write_text(FAILS, encoding="utf-8")
    mutant = {"name": names[0], "file": "crates/a.rs", "function": None, "span": span}
    found = [{"scenario": {"Mutant": mutant}, "summary": "CaughtMutant", "log_path": "log/0"}]
    (run / "outcomes.json").write_text(json.dumps({"outcomes": found}), encoding="utf-8")
    (run / "clean.json").write_text(json.dumps({"passed": [["rheon-core::golden", "g"]]}), "utf-8")
    expected, verdict = tmp_path / "expected.txt", tmp_path / "verdict.json"
    expected.write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
    argv = ["mutants_report.py", str(run), "--expect-runs", "2", "--expected", str(expected)]
    argv += ["--verdict", str(verdict), "--fail-on-missed", "--fail-on-incomplete"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert report_mod.main() == 1
    files = json.loads(verdict.read_text(encoding="utf-8"))["files"]
    assert {f: v["done"] for f, v in files.items()} == {"crates/a.rs": True, "crates/b.rs": False}
    out = capsys.readouterr().out
    assert "1 of the 2 runs reported nothing" in out and "no shard reported an outcome" in out


def test_a_single_downloaded_shard_is_one_run_whose_files_sit_in_the_shards_directory(tmp_path):
    """``download-artifact`` extracts a lone artifact's files straight into the
    directory, so ``shards/*`` names ``shards/listed.txt`` (a file): the run is
    its directory, once, and a shard dealt nothing reports "no mutants" instead
    of "reported nothing" (the push of 3a29ecf failed its report on this)."""
    flat = tmp_path / "shards"
    flat.mkdir()
    (flat / "listed.txt").write_text("", encoding="utf-8")
    assert report_mod.run_dirs([flat / "listed.txt"]) == [flat]
    # Both files of a shard that did run name the one directory once.
    (flat / "outcomes.json").write_text('{"outcomes": []}', encoding="utf-8")
    assert report_mod.run_dirs([flat / "listed.txt", flat / "outcomes.json"]) == [flat]
    # The ordinary layout is unchanged: one directory a shard.
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    assert report_mod.run_dirs([a, b]) == [a, b]
    # And a run that was given nothing is complete, not "reported nothing".
    assert report_mod.incomplete(report_mod.run_dirs([flat / "listed.txt"]), expect_runs=1) == []


def test_rheon_polars_survivors_are_reported_apart_and_span_rs_fails(tmp_path):
    """The changed lines' pass mutates rheon-polars; much of it is held by
    pytest alone, so its survivors are listed apart and fail nothing,
    except `span.rs`, which its own Rust tests pin."""
    run = _run(tmp_path, [("", 3, "replace < with <=")])
    data = json.loads((run / "outcomes.json").read_text(encoding="utf-8"))
    polars = data["outcomes"][-1]["scenario"]["Mutant"]
    span = json.loads(json.dumps(polars))
    polars["file"] = "crates/rheon-polars/src/stream.rs"
    polars["name"] = "crates/rheon-polars/src/stream.rs:3:9: replace < with <= in f"
    span["file"] = "crates/rheon-polars/src/span.rs"
    span["name"] = "crates/rheon-polars/src/span.rs:3:9: replace < with <= in f"
    data["outcomes"].append({"scenario": {"Mutant": span}, "summary": "MissedMutant"})
    (run / "outcomes.json").write_text(json.dumps(data), encoding="utf-8")
    text, missed = report_mod.report([run], root=tmp_path, equivalents=[], tolerated=[])
    assert missed == 1
    assert "1 survived where only reported" in text
    apart = text.split("### Survivors reported, not yet failing")[1]
    assert "stream.rs:3:9" in apart and "span.rs" not in apart
    assert "span.rs:3:9" in text.split("### Survivors reported")[0]
    workflow = (Path(report_mod.REPO) / ".github/workflows/mutants.yml").read_text(encoding="utf-8")
    assert "--file crates/rheon-polars/src/**" in workflow


def test_a_rheon_polars_timeout_fails_though_its_survivors_are_apart(tmp_path):
    """The decision on review 2026-12-05, IMP-26 (1): a `rheon-polars`
    mutant that times out fails the report, though its survivors are listed
    apart. Survivors are apart because much of the crate is held by pytest
    alone, which cargo-mutants cannot run; a timeout means a Rust test did
    reach the mutated line and hung or slowed tenfold on it, which that
    reason does not cover. A `loop` entry excuses one, as anywhere."""
    run = _run(tmp_path, [("", 3, "replace < with <=")])
    data = json.loads((run / "outcomes.json").read_text(encoding="utf-8"))
    m = data["outcomes"][-1]["scenario"]["Mutant"]
    m["file"] = "crates/rheon-polars/src/stream.rs"
    m["name"] = "crates/rheon-polars/src/stream.rs:3:9: replace < with <= in f"
    data["outcomes"][-1]["summary"] = "Timeout"
    (run / "outcomes.json").write_text(json.dumps(data), encoding="utf-8")
    text, missed = report_mod.report([run], root=tmp_path, equivalents=[], tolerated=[])
    assert missed == 1, text


def test_every_mutants_listing_in_ci_checks_its_exit_code():
    """Each `cargo mutants --list` in a step under `set +e` is followed by a
    check of its exit code (the others stop on a failure by GitHub's default
    `bash -e`): a listing that failed wrote an empty `listed.txt`, which
    reads as a shard dealt nothing (review 2026-12-05, IMP-26 (2): the
    weekly pass had no check)."""
    lines = (REPO / ".github/workflows/mutants.yml").read_text(encoding="utf-8").splitlines()
    listings = [i for i, line in enumerate(lines) if "cargo mutants --list" in line]
    unchecked = 0
    for i in listings:
        start = max(j for j in range(i) if lines[j].strip() == "run: |")
        if not any(line.strip() == "set +e" for line in lines[start:i]):
            continue  # the step's shell stops on a failed command
        unchecked += 1
        after = "\n".join(lines[i + 1 : i + 4])
        assert "code=$?" in after and 'exit "$code"' in after, lines[i]
    assert unchecked >= 2


LOOP = {**EQUIVALENT, "mutation": "replace < with <=", "line_has": "y < z", "kind": "loop"}
M = "src/m.rs"


def _mutant(line: int, what: str, column: int = 9, **more: object) -> dict:
    return {
        "name": f"{M}:{line}:{column}: {what} in f",
        "file": M,
        "function": {"function_name": "f"},
        "span": {"start": {"line": line, "column": column}},
        "genre": "BinaryOperator",
        **more,
    }


#: Which of `src/m.rs`'s mutants a list names, both sides of each condition
#: `matching_entry` reads. Line 2 is the equivalent's, line 3 the loop's.
MATCHES = [
    (_mutant(2, "replace > with >="), "equivalent"),
    (_mutant(3, "replace < with <="), "loop"),
    (_mutant(2, "replace > with <"), None),  # another mutation
    (_mutant(1, "replace > with >="), None),  # another line
    (_mutant(2, "replace > with >=", function={"function_name": "g"}), None),
    (_mutant(2, "replace > with >=", function=None), None),
    (_mutant(2, "replace > with >=", file="src/n.rs"), None),
    # cargo-mutants would run it whatever its configuration says.
    (_mutant(2, "replace > with >=", genre="StructField"), None),
]


@pytest.mark.parametrize(("mutant", "kind"), MATCHES)
def test_a_listed_mutant_is_left_out_and_any_other_runs(tmp_path, mutant, kind):
    (tmp_path / "src").mkdir()
    for file in ("m.rs", "n.rs"):
        (tmp_path / "src" / file).write_text("a\nif w > 0.0 {\nlet x = y < z;\n", "utf-8")
    name = mutant["name"]
    run, out = listed_mod.split([mutant], [name], [EQUIVALENT], [LOOP], tmp_path)
    if kind is None:
        assert (run, out) == ([name], [])
    else:
        assert run == [] and [(m["name"], m["kind"]) for m in out] == [(name, kind)]
        assert out[0]["why"] == "w is positive here"


def test_a_listed_entry_holds_a_column_and_lapses_with_its_line(tmp_path):
    """The two ways an entry comes to name one mutant and not its twin, and
    the one in which it goes stale: each is the report's own match."""
    (tmp_path / "src").mkdir()
    (tmp_path / M).write_text("a\nif w > 0.0 {\n", encoding="utf-8")
    entry = {**EQUIVALENT, "columns": [9]}
    twins = [_mutant(2, "replace > with >=", column=c) for c in (9, 15)]
    names = [m["name"] for m in twins]
    run, out = listed_mod.split(twins, names, [entry], [], tmp_path)
    assert run == [names[1]] and [m["name"] for m in out] == [names[0]]
    report_mod._lines.cache_clear()
    listed_mod.mutants_report._lines.cache_clear()
    (tmp_path / M).write_text("a\nif w > 1.0 {\n", encoding="utf-8")
    assert listed_mod.split(twins, names, [entry], [], tmp_path) == (names, [])


def test_empty_lists_and_names_outside_the_listing_leave_every_mutant_to_run(tmp_path):
    names = ["src/m.rs:2:9: replace > with >= in f", "src/m.rs:7:9: not listed in f"]
    mutants = [_mutant(2, "replace > with >=")]
    assert listed_mod.split(mutants, names, [], [], tmp_path) == (names, [])
    assert listed_mod.split([], [], [EQUIVALENT], [], tmp_path) == ([], [])


def test_the_configuration_leaves_out_each_name_and_no_other():
    """Read back as cargo-mutants reads it: every regular expression matches
    its own name whole, and none of the names beside it."""
    names = [
        "crates/a.rs:12:3: replace * with + in <impl X for Y<'_>>::f",
        "crates/a.rs:12:3: replace * with / in <impl X for Y<'_>>::f",
        "crates/a.rs:12:3: replace f -> Option<(f64, [u8; 3])> with Some((0.0, [0; 3])) in f",
        'crates/a.rs:12:3: replace f -> &str with "" in f',
        "crates/a.rs:112:3: replace * with + in <impl X for Y<'_>>::f",
        "crates/abrs:12:3: replace * with + in <impl X for Y<'_>>::f",
        "crates/a.rs:12:3: replace * with + in <impl X for Y<'_>>::f2",
        "crates/a.rs:9:3: replace | with ^ in f$g{x}\\",
    ]
    out = [{"name": n, "list": "equivalent", "kind": "equivalent", "why": ""} for n in names]
    patterns = tomllib.loads(listed_mod.config(out))["exclude_re"]
    assert [[n for n in names if re.search(p, n)] for p in patterns] == [[n] for n in names]
    assert tomllib.loads(listed_mod.config([])) == {"exclude_re": []}


def _listing(tmp_path: Path, monkeypatch, mutants: list[dict], *flags: str) -> Path:
    """The listing job's step over these mutants, with `EQUIVALENT` listed."""
    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / M).write_text("a\nif w > 0.0 {\n", encoding="utf-8")
    out = tmp_path / "pass"
    out.mkdir(exist_ok=True)
    listing = tmp_path / "listed.json"
    # cargo-mutants writes no byte where the diff is empty.
    listing.write_text(json.dumps(mutants) if mutants else "", encoding="utf-8")
    names = report_mod.names(listing)
    assert names == [m["name"] for m in mutants]
    (out / "expected.txt").write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
    monkeypatch.setattr(listed_mod.mutants_report, "REPO", tmp_path)
    monkeypatch.setattr(listed_mod.mutants_report, "load_equivalents", lambda: [EQUIVALENT])
    monkeypatch.setattr(listed_mod.mutants_report, "load_tolerated", lambda: [])
    argv = ["mutants_listed.py", str(listing), "--expected", str(out / "expected.txt")]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(out), *flags])
    assert listed_mod.main() == 0
    return out


def test_a_pass_whose_every_mutant_is_listed_runs_none_and_reports_them(
    tmp_path, monkeypatch, capsys
):
    """One shard, dealt nothing. The report passes, says the mutant was not
    run, and counts none caught; the file is through."""
    out = _listing(tmp_path, monkeypatch, [_mutant(2, "replace > with >=")])
    assert (out / "to_run.txt").read_text(encoding="utf-8") == ""
    assert _shards_cli(out / "to_run.txt").stdout == "mutants=0\nshards=1\nmatrix=[0]\n"
    shard = tmp_path / "shards"
    shard.mkdir()
    (shard / "listed.txt").write_text("", encoding="utf-8")
    argv = ["mutants_report.py", str(shard / "listed.txt"), "--expect-runs", "1"]
    argv += ["--expected", str(out / "expected.txt"), "--not-run", str(out / "not_run.json")]
    argv += ["--verdict", str(tmp_path / "v.json"), "--fail-on-missed", "--fail-on-incomplete"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    capsys.readouterr()
    assert report_mod.main() == 0
    text = capsys.readouterr().out
    assert "No mutant was run: 1 are listed, not run." in text and "caught" not in text
    assert "- `src/m.rs:2:9` replace > with >= in f (equivalent): w is positive here" in text
    files = json.loads((tmp_path / "v.json").read_text(encoding="utf-8"))["files"]
    assert files == {M: {"mutants": 1, "untested": 0, "failed": 0, "done": True}}


def test_the_backlog_pass_and_an_empty_listing_leave_nothing_out(tmp_path, monkeypatch):
    out = _listing(tmp_path, monkeypatch, [_mutant(2, "replace > with >=")], "--run-listed")
    assert (out / "to_run.txt").read_bytes() == (out / "expected.txt").read_bytes() != b""
    for mutants in ([_mutant(2, "replace > with >=")], []):
        flags = ["--run-listed"] if mutants else []
        out = _listing(tmp_path, monkeypatch, mutants, *flags)
        assert json.loads((out / "not_run.json").read_text(encoding="utf-8")) == []
        assert tomllib.loads((out / "mutants.toml").read_text("utf-8")) == {"exclude_re": []}


def test_a_listed_mutant_is_counted_apart_and_a_lost_one_is_still_untested(tmp_path):
    """Beside a caught mutant: the one left out owes no outcome, another
    without one is untested, and one left out that ran all the same is
    counted by its outcome alone."""
    run = _run(tmp_path, [])
    caught = f"{M}:1:9: replace + with - in f"
    out = [{"name": f"{M}:2:9: x in f", "list": "tolerated", "kind": "tie", "why": "a tie"}]
    kwargs = {"root": tmp_path, "equivalents": [], "tolerated": [], "not_run": out}
    text, missed = report_mod.report([run], **kwargs)
    assert missed == 0 and "1 mutants: 1 caught" in text
    assert "1 more are listed, not run." in text and "- `src/m.rs:2:9` x in f (tie): a tie" in text
    lost = f"{M}:3:9: y in f"
    text, _ = report_mod.report([run], expected=[lost], **kwargs)
    assert f"`{lost}`: no shard reported an outcome" in text
    text, _ = report_mod.report([run], **{**kwargs, "not_run": [{**out[0], "name": caught}]})
    assert "1 mutants: 1 caught" in text and "listed, not run" not in text


def _shard(folder: Path, given: list[str], reached: int) -> Path:
    """A shard's directory: the names it was given, and the first `reached`
    of them caught by a test that passes on its unmutated tree."""
    (folder / "log").mkdir(parents=True)
    (folder / "log/0").write_text(FAILS, encoding="utf-8")
    (folder / "listed.txt").write_text("".join(f"{n}\n" for n in given), encoding="utf-8")
    span = {"start": {"line": 1, "column": 9}}
    found = [
        {
            "scenario": {
                "Mutant": {"name": n, "file": "crates/a.rs", "function": None, "span": span}
            },
            "summary": "CaughtMutant",
            "log_path": "log/0",
        }
        for n in given[:reached]
    ]
    (folder / "outcomes.json").write_text(json.dumps({"outcomes": found}), encoding="utf-8")
    clean = json.dumps({"passed": [["rheon-core::golden", "g"]]})
    (folder / "clean.json").write_text(clean, encoding="utf-8")
    return folder


def test_a_shard_cut_short_leaves_its_rest_to_a_second_round_and_the_report_fails_without_it(
    tmp_path, monkeypatch, capsys
):
    """Two shards of three, the second stopped after one. The second round
    takes the two it did not reach, by their places in the listing. Until
    each has an outcome the report fails and names it; then it passes,
    although a shard of the first round tested fewer than it was given."""
    names = [f"crates/a.rs:{i}:9: replace + with - in f" for i in range(6)]
    shards = tmp_path / "shards"
    _shard(shards / "mutants-changed-0", names[:3], 3)
    _shard(shards / "mutants-changed-1", names[3:], 1)
    listing = tmp_path / "to_run.txt"
    listing.write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)

    def report() -> tuple[int, str]:
        runs = [str(p) for p in sorted(shards.iterdir())]
        argv = ["mutants_report.py", *runs, "--expect-runs", "2", "--expected", str(listing)]
        monkeypatch.setattr(sys, "argv", [*argv, "--fail-on-missed", "--fail-on-incomplete"])
        return report_mod.main(), capsys.readouterr().out

    def second_round() -> str:
        runs = [str(p) for p in sorted(shards.iterdir())]
        monkeypatch.setattr(sys, "argv", ["mutants_rest.py", *runs, "--to-run", str(listing)])
        assert rest_mod.main() == 0
        return capsys.readouterr().out

    assert second_round() == "left=2\nmatrix=[4,5]\n"
    code, text = report()
    assert code == 1 and "tested 1 of the 3 mutants it was given" in text
    assert [f"`{n}`: no shard reported an outcome" in text for n in names] == 4 * [False] + 2 * [
        True
    ]
    _shard(shards / "mutants-changed-rest-4", [names[4]], 1)
    code, text = report()
    assert code == 1 and f"`{names[5]}`: no shard reported" in text and names[4] not in text
    _shard(shards / "mutants-changed-rest-5", [names[5]], 1)
    code, text = report()
    assert code == 0 and "Incomplete" not in text and "6 mutants: 6 caught" in text
    assert second_round() == "left=0\nmatrix=[]\n"


def test_the_second_round_is_bounded_and_does_not_repeat_a_pass_that_ran_nothing(
    tmp_path, monkeypatch, capsys
):
    """256 is GitHub's limit on a matrix. Where no shard gave an outcome, what
    broke them would break these too. The report still fails on both."""
    names = [f"crates/a.rs:{i}:9: replace + with - in f" for i in range(300)]
    listing = tmp_path / "to_run.txt"
    listing.write_text("".join(f"{n}\n" for n in names), encoding="utf-8")

    def left(*runs: str) -> list[int]:
        monkeypatch.setattr(sys, "argv", ["mutants_rest.py", *runs, "--to-run", str(listing)])
        assert rest_mod.main() == 0
        said, matrix = capsys.readouterr().out.splitlines()
        places = json.loads(matrix.removeprefix("matrix="))
        assert said == f"left={len(places)}"
        return places

    # What the shell passes where the pattern matches nothing.
    assert left(str(tmp_path / "shards/*")) == left() == []
    assert left(str(_shard(tmp_path / "a", names, 44))) == list(range(44, 300))
    assert left(str(_shard(tmp_path / "b", names, 43))) == list(range(43, 299))
    assert len(report_mod.untested([tmp_path / "b"], names)) == 257
