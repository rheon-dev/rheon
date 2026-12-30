"""Leave out of a pass the mutants a list already names.

    python3 scripts/mutants_listed.py listed.json --expected pass/expected.txt --out pass
        [--run-listed]

A mutant that `scripts/mutants_equivalent/` or `scripts/mutants_tolerated/`
names is one no test is meant to catch: running it costs the whole suite, or
the whole time limit where it hangs, and the report then sets it apart. The
changed lines' pass runs this on its listing instead, so that those mutants
are not run. It reads the listing (`cargo mutants --list --json`) and the
names the pass takes (`expected.txt`, from `scripts/mutants_ledger.py
select`), and writes into `--out`:

- `not_run.json`: each mutant left out, with the list that names it, its kind
  and its reason, for `scripts/mutants_report.py --not-run` to count apart;
- `to_run.txt`: the names left, which size the pass;
- `mutants.toml`: a cargo-mutants configuration that leaves out exactly the
  names in `not_run.json`, for each shard's `--config`.

`expected.txt` keeps every name. The report asks an outcome of each that is
not in `not_run.json`, so a mutant that the configuration left out by mistake
is reported untested rather than lost.

The match is `mutants_report.matching_entry`, the report's own, so an entry
whose line has changed names nothing here either, and its mutant runs.
`--run-listed` leaves nothing out: the passes over the backlog
(`continue=true`) still run every listed mutant, as the monthly pass does.

Standard library only, so a CI job runs it with the runner's own Python.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mutants_report

#: The genres `exclude_re` does not reach: cargo-mutants 27.1.0 lists a
#: "delete field" mutant whatever the expression, so a listed one runs still.
NOT_EXCLUDABLE = {"StructField"}


def naming(
    mutant: dict, equivalents: list[dict], tolerated: list[dict], root: Path
) -> dict[str, str] | None:
    """The list, kind and reason of the entry that names the mutant, or None.
    The equivalents first, as the report reads them."""
    for which, entries in (("equivalent", equivalents), ("tolerated", tolerated)):
        e = mutants_report.matching_entry(mutant, entries, root)
        if e is not None:
            return {
                "name": mutant["name"],
                "list": which,
                "kind": e.get("kind", which),
                "why": " ".join(e["why"].split()),
            }
    return None


def split(
    mutants: list[dict],
    expected: list[str],
    equivalents: list[dict],
    tolerated: list[dict],
    root: Path,
) -> tuple[list[str], list[dict[str, str]]]:
    """The expected names left to run, in their order, and the mutants not to
    run. An expected name the listing lacks is left to run, as is a mutant
    cargo-mutants cannot leave out."""
    by_name = {m["name"]: m for m in mutants}
    run, left_out = [], []
    for name in expected:
        mutant = by_name.get(name)
        found = None
        if mutant is not None and mutant.get("genre") not in NOT_EXCLUDABLE:
            found = naming(mutant, equivalents, tolerated, root)
        if found is None:
            run.append(name)
        else:
            left_out.append(found)
    return run, left_out


def exactly(name: str) -> str:
    """A regular expression, in Rust's syntax, that matches this name alone.
    `re.escape` also escapes characters that are ordinary there."""
    return "^" + re.sub(r"[\\.+*?()|\[\]{}^$]", r"\\\g<0>", name) + "$"


def config(left_out: list[dict[str, str]]) -> str:
    """The cargo-mutants configuration. A JSON string is a TOML one."""
    lines = [f"  {json.dumps(exactly(m['name']), ensure_ascii=False)},\n" for m in left_out]
    return "exclude_re = [\n" + "".join(lines) + "]\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("listing", type=Path, help="`cargo mutants --list --json` output")
    ap.add_argument("--expected", type=Path, required=True, help="the names the pass takes")
    ap.add_argument("--out", type=Path, required=True, help="the pass's directory")
    ap.add_argument("--run-listed", action="store_true", help="leave no mutant out")
    args = ap.parse_args()
    expected = mutants_report.names(args.expected)
    run, left_out = expected, []
    if not args.run_listed:
        run, left_out = split(
            mutants_report.listed_json(args.listing),
            expected,
            mutants_report.load_equivalents(),
            mutants_report.load_tolerated(),
            mutants_report.REPO,
        )
    (args.out / "not_run.json").write_text(json.dumps(left_out, indent=1) + "\n", encoding="utf-8")
    (args.out / "to_run.txt").write_text("".join(f"{n}\n" for n in run), encoding="utf-8")
    (args.out / "mutants.toml").write_text(config(left_out), encoding="utf-8")
    print(f"{len(expected)} mutants: {len(run)} to run, {len(left_out)} listed and not run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
