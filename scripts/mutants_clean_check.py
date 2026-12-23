"""Run the tests that caught a shard's mutants on the unmutated tree, there.

    python3 scripts/mutants_clean_check.py mutants-out/mutants.out --archives baseline

The changed lines' shards run no baseline: one job tests the clean tree for
them all, on its own machine. A shard whose machine fails a test whatever the
code (a full disk, a CPU path the baseline's machine lacks) would therefore
report each of its mutants caught. So after its mutants the shard reads which
test failed for each caught one, runs those tests again from the binaries the
baseline job built from the unmutated tree (`cargo nextest archive`, one file
a crate, `<crate>.tar.zst`), which builds nothing, and writes `clean.json`
beside the outcomes: the tests that passed. `scripts/mutants_report.py
--expected` counts a mutant as caught only by a test named there.

It exits 0 when a test fails here, since the report says which mutants that
leaves untested, and 1 when an archive a killer needs is missing.

Standard library only, so a CI job runs it with the runner's own Python.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mutants_report

REPO = Path(__file__).resolve().parents[1]


def caught_by(run: Path) -> set[tuple[str, str]]:
    """Every test that failed for a mutant the run reports caught."""
    found: set[tuple[str, str]] = set()
    for o in mutants_report.outcomes([run]):
        if o["summary"] == "CaughtMutant":
            log = run / o["log_path"]
            if log.is_file():
                found |= mutants_report.killers(log.read_text(encoding="utf-8", errors="replace"))
    return found


def filter_of(tests: set[tuple[str, str]]) -> str:
    """The nextest filter that selects exactly these tests."""
    return " | ".join(f"(binary_id(={b}) & test(={t}))" for b, t in sorted(tests))


def command(archive: Path, tests: set[tuple[str, str]]) -> list[str]:
    """Every selected test, to its end: one that fails must not stop the rest."""
    return [
        *("cargo", "nextest", "run", "--archive-file", str(archive)),
        *("--workspace-remap", str(REPO), "--run-ignored=all", "--no-fail-fast"),
        *("--status-level", "all", "--final-status-level", "none", "-E", filter_of(tests)),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path, help="the shard's mutants.out")
    ap.add_argument("--archives", type=Path, required=True, help="the baseline's archives")
    args = ap.parse_args()
    by_crate: dict[str, set[tuple[str, str]]] = {}
    for binary, test in caught_by(args.run):
        by_crate.setdefault(binary.split("::")[0], set()).add((binary, test))
    passed: set[tuple[str, str]] = set()
    code = 0
    for crate, tests in sorted(by_crate.items()):
        archive = args.archives / f"{crate}.tar.zst"
        if not archive.is_file():
            print(f"no archive {archive} for {len(tests)} tests", file=sys.stderr)
            code = 1
            continue
        done = subprocess.run(
            command(archive, tests), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False
        )
        text = done.stdout.decode("utf-8", errors="replace")
        print(text)
        ran = mutants_report.finished_tests(text)
        failed = {(b, t) for s, b, t in ran if s not in mutants_report.PASSED}
        passed |= ({(b, t) for s, b, t in ran if s in mutants_report.PASSED} - failed) & tests
    wanted = set().union(*by_crate.values())
    out = {"passed": sorted(map(list, passed)), "not_shown": sorted(map(list, wanted - passed))}
    (args.run / "clean.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"{len(passed)} of the {len(wanted)} tests that caught a mutant pass on the clean tree")
    return code


if __name__ == "__main__":
    sys.exit(main())
