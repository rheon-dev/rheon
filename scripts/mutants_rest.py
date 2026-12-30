"""What the changed lines' shards did not reach, one mutant a shard.

    python3 scripts/mutants_rest.py shards/* --to-run pass/to_run.txt >> "$GITHUB_OUTPUT"

A shard stops at its time limit, and one that is dealt several survivors, each
of which runs the whole suite, stops with mutants left. This reads what the
shards sent and the names the pass runs (`scripts/mutants_listed.py`), and
prints the two lines the second round takes: `left`, how many have no outcome,
and `matrix`, their places in the listing. The listing dealt into as many
slices as it has mutants puts mutant `i` alone in shard `i`, so a second-round
shard runs `--shard i/<mutants>` over the same listing and has the whole time
limit for the one.

At most 256, GitHub's limit on a matrix, and none where no shard reported any
outcome, since what broke them all would break these. A mutant this leaves out
still has no outcome, and `scripts/mutants_report.py --expected` fails on it.

Standard library only, so a CI job runs it with the runner's own Python.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mutants_report
from mutants_shards import MOST_SHARDS


def left(runs: list[Path], to_run: list[str]) -> list[int]:
    """The places in the listing of the mutants no run gives an outcome."""
    seen = {o["scenario"]["Mutant"]["name"] for o in mutants_report.outcomes(runs)}
    return [i for i, name in enumerate(to_run) if name not in seen]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="*", type=Path, help="the shards' mutants.out directories")
    ap.add_argument("--to-run", type=Path, required=True, help="the names the pass runs")
    args = ap.parse_args()
    to_run = mutants_report.names(args.to_run)
    places = left(mutants_report.run_dirs(args.runs), to_run)
    again = [] if len(places) == len(to_run) else places[:MOST_SHARDS]
    print(f"left={len(again)}")
    print(f"matrix={json.dumps(again, separators=(',', ':'))}")
    print(f"{len(places)} of {len(to_run)} have no outcome, {len(again)} run now", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
