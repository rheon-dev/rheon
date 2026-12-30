"""What a cargo-mutants run left uncaught, less the mutants no test can catch.

    python3 scripts/mutants_report.py mutants.out [more mutants.out ...]
        [--fail-on-missed] [--expect-runs N] [--fail-on-incomplete]

Reads each run's `outcomes.json` (several, for a sharded pass), drops the
missed mutants `scripts/mutants_equivalent/` names, sets apart those
`scripts/mutants_tolerated/` names, and prints a Markdown report: the
counts, then every remaining survivor by file with the line it mutates, then
every timeout, then the tolerated ones by kind. A timeout a `loop` entry of the
tolerated list names, a mutant that makes a loop endless, is listed with the
tolerated ones rather than with the timeouts. The report is also appended to
`$GITHUB_STEP_SUMMARY` when that is set. `--fail-on-missed` exits 1 if a
survivor remains, never for a tolerated one; that is for the job on a
change's own lines. The weekly pass reports its survivors and exits 0.

It also says when a run did not finish (task 155). A run that writes
`listed.txt` beside its outcomes, the mutants it was given one per line, is
incomplete when it tested fewer: cargo-mutants keeps the outcomes it
finished when it is stopped. `--expect-runs N` counts a run that sent no
directory at all. `--fail-on-incomplete` exits 1 on either, so a pass cut
short at its time limit cannot read as a smaller clean one.

`--expected FILE`, the changed lines' pass, asks for more, since its shards
run no baseline of their own. FILE is the pass's whole listing, and each
mutant in it needs, by name, an outcome that the run itself supports:

- a caught one names the test that failed, and that test passed on the
  unmutated tree on the same runner after the mutants (`clean.json`, which
  `scripts/mutants_clean_check.py` writes): a runner on which a test fails
  whatever the code would otherwise report every mutant caught;
- an unviable one shows the compiler's own error at a source line: a build the
  kernel killed for memory, or that ran out of disk, says nothing of the mutant.

Any other is untested. `--not-run FILE` names the mutants of that listing the
pass left out because a list names them (`scripts/mutants_listed.py`): they
owe no outcome, and are counted as "listed, not run", never as caught.

`--verdict FILE` then writes, for each file of the
listing, whether every one of its mutants was tested with none left surviving
or timed out, which is what lets `scripts/mutants_ledger.py` advance it.

An entry of either list matches by file, function, the mutation as
cargo-mutants names it, and code the mutated line must contain, and a
tolerated entry by its `columns` where it gives them. A `line_has` with a
newline in it is matched against the mutated line and the lines just before
it, for a line whose twin elsewhere in the function is caught. So an entry follows its
line when code above it moves, and lapses when the line itself changes.

Standard library only, so a CI job runs it with the runner's own Python.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
#: Files whose survivors are reported but fail nothing yet. rheon-polars is
#: in the changed lines' scope since 2026-12-02: its windows engine, formula
#: reader, bars, merge, spec layer and stream grew Rust tests of their own,
#: which only a mutation pass can hold to their lines. Much of the crate is
#: still held by the pytest suite alone, which cargo-mutants cannot run, so
#: its survivors are listed apart until a pass over the crate has sized the
#: backlog and each that only pytest kills has its `pytest` entry in the
#: tolerated list; `span.rs`, pinned by its own Rust tests from the start,
#: fails as rheon-core does.
ADVISORY = ("crates/rheon-polars/src/",)
FAILING_IN_ADVISORY = ("crates/rheon-polars/src/span.rs",)
#: The mutants no test can catch: on every input the code can receive, the
#: mutated line computes what the original does. One file a module, named by
#: its crate and its first path under `src/`.
#:
#: Each entry names the file, the function, the mutation as cargo-mutants
#: spells it, and code the mutated line must contain, and, where a line holds
#: the same operator twice and only some of them are equivalent, the
#: `columns` the mutation may sit at. So an entry follows its line when code
#: above it moves, and lapses when the line itself changes. Add one only with
#: the reason no input can tell the two apart (docs/TESTING.md, "Mutation
#: survivors").
EQUIVALENTS = REPO / "scripts" / "mutants_equivalent"
#: Survivors kept on purpose: a test could tell each from the original, but
#: only by a difference no caller can act on, or only where no test build can
#: go. One file a module, as the equivalents are; the report shows them apart
#: from the survivors and fails on none of them (task 158).
#:
#: An entry matches as an equivalent does (scripts/mutants_equivalent/):
#: by file, function, the mutation as cargo-mutants spells it, and code the
#: mutated line must contain. `columns`, where given, are the columns the
#: mutation may sit at, for a line holding the same operator at a column a
#: test does catch; a `line_has` over two lines takes in the line before,
#: for a line whose twin in the same function a test does catch. `kind` says
#: why the survivor is kept:
#:
#:   rounding     the two differ only in a result's last bits
#:   below-error  the two differ by less than the computation's own error:
#:                its grid's, or its stopping tolerance
#:   tie          the two part only at an exact equality of two continuous
#:                statistics, which no input can be built to reach
#:   test-build   the line runs only where no test build gets: after a
#:                debug_assert! has failed, or on a platform the mutation runs
#:                are not on
#:   input-bound  the two part only past the documented input bound
#:   slow         the line runs only where one call costs about 30 s in a
#:                debug build, too slow for the suite
#:   loop         the mutant makes a loop endless: an iteration that changes
#:                nothing repeats for ever, so the test hangs at the time
#:                limit rather than fails, and only a bound on the iterations
#:                in the code itself would make it fail. The report sets such
#:                a timeout apart as it sets a tolerated survivor apart
#:
#: tests/test_mutants_report.py checks every entry still finds its line. Add
#: one only with the measured size of the difference.
TOLERATED = REPO / "scripts" / "mutants_tolerated"
#: cargo-mutants and nextest colour what they print when CARGO_TERM_COLOR is
#: `always`, in a file too.
ANSI = re.compile(r"\x1b\[[0-9;]*m")
#: nextest's line for a finished test: its status, time, place in the run,
#: binary and name. `FAIL [   0.016s] ( 527/6054) rheon-core glm::tests::x`.
TEST_LINE = re.compile(
    r"^\s*([A-Z][A-Z-]*)\s+\[\s*[\d.]+s\]\s+(?:\(\s*\d+/\d+\)\s+)?(\S+)\s+(\S+)\s*$"
)
#: The statuses of a test that passed, and the one nextest gives the tests it
#: stops when another has failed; every other status is a failure.
PASSED = {"PASS", "LEAK"}
STOPPED = {"SIGTERM"}
#: What a build log holds when the machine, not the mutant, ended the build.
MACHINE = re.compile(r"signal: \d+|No space left on device|Disk quota exceeded|os error 12\b")
#: The compiler's own error, at a line of the source.
COMPILER_ERROR = re.compile(r"^error(?:\[E\d+\])?: .*\n(?:.+\n)*?\s*--> \S+\.rs:\d+:\d+", re.M)


def load_equivalents(path: Path = EQUIVALENTS) -> list[dict]:
    return [
        entry
        for file in sorted(path.glob("*.toml"))
        for entry in tomllib.loads(file.read_text(encoding="utf-8")).get("equivalent", [])
    ]


def load_tolerated(path: Path = TOLERATED) -> list[dict]:
    return [
        entry
        for file in sorted(path.glob("*.toml"))
        for entry in tomllib.loads(file.read_text(encoding="utf-8")).get("tolerated", [])
    ]


def mutation_of(name: str) -> str:
    """`crates/x.rs:70:27: replace < with <= in F` -> `replace < with <=`."""
    text = name.split(": ", 1)[-1]
    return text.rsplit(" in ", 1)[0]


@functools.cache
def _lines(path: Path) -> tuple[str, ...]:
    """A source file's lines, read once a run: every entry reads them."""
    try:
        return tuple(path.read_text(encoding="utf-8").splitlines())
    except OSError:
        return ()


def source_line(root: Path, file: str, line: int, before: int = 0) -> str:
    """Line `line` of the file, with the `before` lines above it, joined."""
    lines = _lines(root / file)
    if not 0 < line <= len(lines):
        return ""
    return "\n".join(lines[max(line - 1 - before, 0) : line])


def matching_entry(mutant: dict, entries: list[dict], root: Path) -> dict | None:
    """The first entry of an equivalent or tolerated list that names the mutant."""
    start = mutant["span"]["start"]
    # A mutant outside any function (a constant's value) has none, and no
    # entry names it.
    function = (mutant.get("function") or {}).get("function_name")
    for e in entries:
        before = e["line_has"].count("\n")
        if (
            e["file"] == mutant["file"]
            and e["function"] == function
            and e["mutation"] == mutation_of(mutant["name"])
            and e["line_has"] in source_line(root, mutant["file"], start["line"], before)
            and start["column"] in e.get("columns", [start["column"]])
        ):
            return e
    return None


def outcomes(runs: list[Path]) -> list[dict]:
    """Every mutant's outcome across the runs; the unmutated baseline is not one."""
    found = []
    for run in runs:
        path = run / "outcomes.json"
        if path.exists():  # a change that touched no mutable code writes none
            data = json.loads(path.read_text(encoding="utf-8"))
            found += [o for o in data["outcomes"] if "Mutant" in o["scenario"]]
    return found


def listed(run: Path) -> int | None:
    """How many mutants the run was given, if it wrote its list."""
    path = run / "listed.txt"
    if not path.exists():
        return None
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def listed_json(listing: Path) -> list[dict]:
    """The mutants of a `cargo mutants --list --json`, which writes nothing at
    all where the diff is empty."""
    return json.loads(listing.read_text(encoding="utf-8").strip() or "[]")


def names(listing: Path) -> list[str]:
    """The mutants a listing names: one a line, without the colours, or, in a
    `.json` one, the name of each."""
    if listing.suffix == ".json":
        return [m["name"] for m in listed_json(listing)]
    lines = (ANSI.sub("", ln).strip() for ln in listing.read_text(encoding="utf-8").splitlines())
    return [ln for ln in lines if ln]


def finished_tests(log: str) -> list[tuple[str, str, str]]:
    """`(status, binary, test)` for each finished test a nextest log names."""
    found = []
    for line in log.splitlines():
        m = TEST_LINE.match(ANSI.sub("", line))
        if m:
            found.append((m.group(1), m.group(2), m.group(3)))
    return found


def killers(log: str) -> set[tuple[str, str]]:
    """The tests that failed in a mutant's log, less those nextest stopped
    because of it."""
    return {(b, t) for s, b, t in finished_tests(log) if s not in PASSED | STOPPED}


def _log(run: Path, outcome: dict) -> str:
    path = run / str(outcome.get("log_path"))
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def _clean(run: Path) -> set[tuple[str, str]]:
    """The tests that passed on the unmutated tree on this run's machine."""
    path = run / "clean.json"
    if not path.exists():
        return set()
    return {(b, t) for b, t in json.loads(path.read_text(encoding="utf-8"))["passed"]}


def doubt(run: Path, outcome: dict, clean: set[tuple[str, str]]) -> str | None:
    """Why an outcome does not show that its mutant was tested, or None."""
    summary = outcome["summary"]
    if summary in ("MissedMutant", "Timeout"):
        return None  # reported, and left outstanding, by what it is
    if summary == "CaughtMutant":
        failed = killers(_log(run, outcome))
        if not failed:
            return "caught, but its log names no failing test"
        if not failed & clean:
            which = ", ".join(sorted(t for _, t in failed))
            return f"caught by {which}, not shown to pass on the clean tree of that runner"
        return None
    if summary == "Unviable":
        text = ANSI.sub("", _log(run, outcome))
        if MACHINE.search(text) or not COMPILER_ERROR.search(text):
            return "unviable, but its build did not end in a compiler error at a source line"
        return None
    return f"an outcome this report does not know, {summary}"


def untested(runs: list[Path], expected: list[str]) -> dict[str, str]:
    """Each mutant of the pass's listing that the runs do not show to have
    been tested, and why."""
    seen: dict[str, str | None] = {}
    for run in runs:
        clean = _clean(run)
        for o in outcomes([run]):
            name = o["scenario"]["Mutant"]["name"]
            # Two outcomes for one mutant: the doubtful one stands.
            seen[name] = seen.get(name) or doubt(run, o, clean)
    return {
        name: why
        for name in expected
        if (why := seen.get(name, "no shard reported an outcome")) is not None
    }


def file_of(name: str) -> str:
    """`crates/x.rs:70:27: replace < with <= in F` -> `crates/x.rs`."""
    return name.split(":", 1)[0]


def incomplete(
    runs: list[Path], expect_runs: int | None = None, expected: list[str] | None = None
) -> list[str]:
    """Each way the runs fell short of what they were given, in words. With
    `expected`, each mutant's own outcome decides: a run that stopped early or
    sent nothing is no shortfall where another run gave its mutants one."""
    present = [run for run in runs if run.is_dir()]
    problems = []
    for run in present:
        given = listed(run)
        tested = len(outcomes([run]))
        if given is not None and tested < given:
            problems.append(f"{run.name}: tested {tested} of the {given} mutants it was given")
    if expect_runs is not None and len(present) < expect_runs:
        problems.append(f"{expect_runs - len(present)} of the {expect_runs} runs reported nothing")
    if expected is not None:
        lost = [f"`{n}`: {why}" for n, why in untested(runs, expected).items()]
        return problems + lost if lost else []
    return problems


def report(
    runs: list[Path],
    root: Path = REPO,
    equivalents: list[dict] | None = None,
    expect_runs: int | None = None,
    tolerated: list[dict] | None = None,
    expected: list[str] | None = None,
    failed: set[str] | None = None,
    not_run: list[dict] | None = None,
) -> tuple[str, int]:
    """The Markdown report, and how many survivors are neither equivalent nor
    tolerated. `failed`, where given, takes each of those mutants' names.
    `not_run` holds the listed mutants the pass left out; `expected` is then
    the mutants it did not."""
    equivalents = load_equivalents() if equivalents is None else equivalents
    tolerated = load_tolerated() if tolerated is None else tolerated
    results = outcomes(runs)
    ran = {o["scenario"]["Mutant"]["name"] for o in results}
    skipped = [m for m in not_run or [] if m["name"] not in ran]
    short = incomplete(runs, expect_runs, expected)
    failed = set() if failed is None else failed
    counts = Counter(o["summary"] for o in results)
    survivors: dict[str, list[str]] = defaultdict(list)
    excused: list[str] = []
    kept: dict[str, list[str]] = defaultdict(list)
    advisory: dict[str, list[str]] = defaultdict(list)
    # A `loop` entry names a mutant that hangs, so it matches a timeout and
    # nothing else; every other kind matches a survivor.
    loops = [t for t in tolerated if t["kind"] == "loop"]
    kept_kinds = [t for t in tolerated if t["kind"] != "loop"]
    hung: list[str] = []
    for o in results:
        if o["summary"] == "Timeout":
            m = o["scenario"]["Mutant"]
            where = f"`{m['name'].split(': ', 1)[0]}`"
            what = m["name"].split(": ", 1)[-1]
            t = matching_entry(m, loops, root)
            if t is not None:
                kept["loop"].append(f"- {where} {what}: {' '.join(t['why'].split())}")
            else:
                hung.append(f"- {where} {what}")
                failed.add(m["name"])
        if o["summary"] != "MissedMutant":
            continue
        m = o["scenario"]["Mutant"]
        where = f"`{m['name'].split(': ', 1)[0]}`"
        what = m["name"].split(": ", 1)[-1]
        e = matching_entry(m, equivalents, root)
        t = None if e is not None else matching_entry(m, kept_kinds, root)
        if e is not None:
            excused.append(f"- {where} {what}: {' '.join(e['why'].split())}")
        elif t is not None:
            kept[t["kind"]].append(f"- {where} {what}: {' '.join(t['why'].split())}")
        elif m["file"].startswith(ADVISORY) and m["file"] not in FAILING_IN_ADVISORY:
            advisory[m["file"]].append(f"- {where} {what}")
        else:
            survivors[m["file"]].append(f"- {where} {what}")
            failed.add(m["name"])
    # A timeout no `loop` entry names fails as a survivor does: a mutant that
    # hangs every test, or slows it tenfold, is one no test caught. In
    # rheon-polars too, where survivors are only listed (decided 2026-12-05,
    # review IMP-26 (1), beside task 527): those are apart because pytest,
    # which cargo-mutants cannot run, holds much of the crate, but a timeout
    # means a Rust test reached the mutated line and hung on it.
    missed = sum(len(v) for v in survivors.values()) + len(hung)
    n_kept = sum(len(v) for v in kept.values())
    n_advisory = sum(len(v) for v in advisory.values())
    lines = [
        "## Mutation testing",
        "",
        f"{len(results)} mutants: {counts['CaughtMutant']} caught, "
        f"{missed - len(hung)} survived, {len(excused)} equivalent, {n_kept} tolerated, "
        + (f"{n_advisory} survived where only reported, " if n_advisory else "")
        + f"{counts['Timeout']} timed out ({len(hung)} untolerated), "
        f"{counts['Unviable']} unviable."
        + (f" {len(skipped)} more are listed, not run." if skipped else ""),
    ]
    if not results and not short and skipped:
        lines[-1] = f"No mutant was run: {len(skipped)} are listed, not run."
    elif not results and not short:
        lines[-1] = "No mutants: the code examined has nothing cargo-mutants can change."
    if short:
        lines += [
            "",
            "### Incomplete: these counts leave mutants out",
            "",
            *(f"- {s}" for s in short),
        ]
    if survivors:
        lines += ["", "### Survivors: a change here would pass every test", ""]
        for file in sorted(survivors):
            lines += [f"**{file}** ({len(survivors[file])})", *sorted(survivors[file]), ""]
    if advisory:
        lines += [
            "",
            "### Survivors reported, not yet failing (rheon-polars, held mostly by pytest)",
            "",
        ]
        for file in sorted(advisory):
            lines += [f"**{file}** ({len(advisory[file])})", *sorted(advisory[file]), ""]
    if hung:
        lines += [
            "",
            "### Timed out: a test hung at the time limit, counted as a survivor",
            "",
            *sorted(hung),
        ]
    if kept:
        lines += ["", "### Tolerated, not counted (scripts/mutants_tolerated/)", ""]
        for kind in sorted(kept):
            lines += [f"**{kind}** ({len(kept[kind])})", *sorted(kept[kind]), ""]
    if excused:
        lines += ["", "### Equivalent, not counted (scripts/mutants_equivalent/)", "", *excused]
    if skipped:
        lines += [
            "",
            "### Listed, not run: a list names each, so this pass did not test it",
            "",
            *(
                f"- `{m['name'].split(': ', 1)[0]}` {m['name'].split(': ', 1)[-1]} "
                f"({m['kind']}): {m['why']}"
                for m in skipped
            ),
        ]
    return "\n".join(lines).rstrip() + "\n", missed


def verdict(expected: list[str], failed: set[str], doubts: dict[str, str]) -> dict:
    """For each file of the listing: its mutants, how many were left untested
    and how many survived or timed out, and `done` where both are none."""
    files: dict[str, dict] = {}
    for name in expected:
        f = files.setdefault(file_of(name), {"mutants": 0, "untested": 0, "failed": 0})
        f["mutants"] += 1
        f["untested"] += name in doubts
        f["failed"] += name in failed
    for f in files.values():
        f["done"] = not f["untested"] and not f["failed"]
    return {"files": files}


def run_dirs(args: list[Path]) -> list[Path]:
    """The run directories the arguments name. ``shards/*`` expands to one
    directory a shard, except when exactly one artifact was downloaded:
    ``actions/download-artifact`` then extracts its files straight into
    ``shards/``, and the glob names ``shards/listed.txt``, a file. A file is
    its own directory's run (a change that touched no mutable code is one
    shard dealt nothing, so this is the usual small push; the 2026-10-12
    push of 3a29ecf failed its report on it: "1 of the 1 runs reported
    nothing"). Each run once, in the order given."""
    out: list[Path] = []
    for arg in args:
        run = arg.parent if arg.is_file() else arg
        if run not in out:
            out.append(run)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", type=Path, help="mutants.out directories")
    ap.add_argument("--fail-on-missed", action="store_true", help="exit 1 if a survivor remains")
    ap.add_argument("--expect-runs", type=int, help="how many runs should have reported")
    ap.add_argument(
        "--fail-on-incomplete", action="store_true", help="exit 1 if a run tested fewer than given"
    )
    ap.add_argument(
        "--expected", type=Path, help="the pass's whole listing: each mutant in it needs an outcome"
    )
    ap.add_argument(
        "--not-run",
        type=Path,
        help="with --expected: the listed mutants the pass left out (mutants_listed.py)",
    )
    ap.add_argument("--verdict", type=Path, help="with --expected: write each file's verdict here")
    args = ap.parse_args()
    if args.verdict and not args.expected:
        ap.error("--verdict needs --expected")
    if args.not_run and not args.expected:
        ap.error("--not-run needs --expected")
    args.runs = run_dirs(args.runs)
    expected = names(args.expected) if args.expected else None
    not_run = json.loads(args.not_run.read_text(encoding="utf-8")) if args.not_run else []
    # What the runs owe an outcome: the listing, less what was left out of it.
    left_out = {m["name"] for m in not_run}
    owed = None if expected is None else [n for n in expected if n not in left_out]
    failed: set[str] = set()
    text, missed = report(
        args.runs, expect_runs=args.expect_runs, expected=owed, failed=failed, not_run=not_run
    )
    if args.verdict and expected is not None and owed is not None:
        found = verdict(expected, failed, untested(args.runs, owed))
        args.verdict.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(text)
    if args.fail_on_incomplete and incomplete(args.runs, args.expect_runs, owed):
        return 1
    return 1 if args.fail_on_missed and missed else 0


if __name__ == "__main__":
    sys.exit(main())
