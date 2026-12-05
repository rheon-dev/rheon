"""PLAN 586 I0: the case table (cases.tsv) and its shards, shared by the I1/I2 scripts.

    python3 cases.py check                       the table's form, and each id's presence in the harness
    python3 cases.py list --build v210 --shard 2/6 --part c
    python3 cases.py rss-matrix                  the I3 shas (rss-shas.txt) as a JSON matrix

A shard is every N-th line of the table, so each shard mixes cheap and dear cases.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TABLE = HERE / "cases.tsv"
HARNESS = ROOT / "crates" / "rheon-bench" / "examples" / "perf586.rs"
BUILDS = ("v200", "pre584", "v210")
#: The full shas of the three builds (plan section 0's table).
SHAS = {
    "v200": "5122b435eab9430d7c721b846835df143b4f933c",
    "pre584": "3d174eac1d2d5b8647c4909ad56c5da9caaeaa0f",
    "v210": "143eb1f238eb69f7cec3bf71f7c1ad2a5ab08f83",
}


@dataclass(frozen=True)
class Case:
    index: int
    id: str
    base: str
    rows: int
    entry: str
    parts: str

    def at(self, build: str) -> bool:
        """Whether the case runs at a build: a 2.0.0 case at all three, a new one from pre584."""
        return build != "v200" or self.base == "v200"


def load(path: Path = TABLE) -> list[Case]:
    cases: list[Case] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) != 5:
            raise SystemExit(f"{path}:{n}: 5 tab-separated columns, got {len(cols)}: {line!r}")
        cid, base, rows, entry, parts = cols
        if base not in ("v200", "pre584") or parts not in ("c", "ct") or not rows.isdigit():
            raise SystemExit(f"{path}:{n}: bad base/rows/parts: {line!r}")
        if not re.fullmatch(r"[a-z0-9_]+", cid) or not re.fullmatch(r"[A-Za-z0-9_]+", entry):
            raise SystemExit(f"{path}:{n}: bad id or entry: {line!r}")
        cases.append(Case(len(cases), cid, base, int(rows), entry, parts))
    ids = [c.id for c in cases]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise SystemExit(f"{path}: duplicate ids {dup}")
    return cases


def shard(cases: list[Case], spec: str) -> list[Case]:
    i, n = (int(x) for x in spec.split("/"))
    if not 1 <= i <= n:
        raise SystemExit(f"shard {spec}: want i/N with 1 <= i <= N")
    return [c for c in cases if c.index % n == i - 1]


def select(build: str, spec: str, part: str, path: Path = TABLE) -> list[Case]:
    """The shard's cases that run at `build`, for `part` c (counts) or t (time)."""
    return [c for c in shard(load(path), spec) if c.at(build) and (part == "c" or "t" in c.parts)]


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    ls = sub.add_parser("list")
    ls.add_argument("--build", choices=BUILDS, required=True)
    ls.add_argument("--shard", default="1/1")
    ls.add_argument("--part", choices=("c", "t"), default="c")
    ls.add_argument("--base", choices=("v200", "pre584"), help="only the cases with this base")
    sub.add_parser("rss-matrix")
    args = ap.parse_args()

    if args.cmd == "check":
        cases = load()
        print(
            f"{len(cases)} cases: {sum(c.base == 'v200' for c in cases)} from 2.0.0, "
            f"{sum('t' in c.parts for c in cases)} timed"
        )
        if not HARNESS.exists():
            print(
                f"::error::no harness at {HARNESS.relative_to(ROOT)}: P0 commits it before the push"
            )
            sys.exit(1)
        src = HARNESS.read_text(encoding="utf-8")
        missing = [
            c.id
            for c in cases
            if c.base == "pre584" and c.entry == "perf586_block_rows" and c.id not in src
        ]
        for cid in missing:
            print(
                f"::warning::{cid} is not spelled in perf586.rs; its runs will fail (cases.tsv and the harness disagree)"
            )
        entries = sorted({c.entry for c in cases if c.entry.startswith("perf586_")})
        for e in entries:
            if e not in src:
                print(f"::error::Callgrind entry {e} is not in perf586.rs")
                sys.exit(1)
        return
    if args.cmd == "list":
        for c in select(args.build, args.shard, args.part):
            if args.base is None or c.base == args.base:
                print(c.id)
        return
    if args.cmd == "rss-matrix":
        rows = []
        for line in (HERE / "rss-shas.txt").read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                n, sha = line.split()[:2]
                rows.append({"n": n, "sha": sha, "short": sha[:9]})
        print(json.dumps({"include": rows}))


if __name__ == "__main__":
    main()
