"""PLAN 586 I1: Callgrind with cache and branch simulation, one case at a time.

    python3 counts.py --bin perf586.v210.default --build v210 --shard 2/6 --out DIR

For each case of the shard that runs at the build:

    valgrind --tool=callgrind --collect-atstart=no --toggle-collect=<entry>
             --cache-sim=yes --branch-sim=yes <bin> time 1 <case>

under RHEON_MAX_THREADS=1, POLARS_MAX_THREADS=1 and the frozen clock budgets.yml uses
(LD_PRELOAD=libfaketime, from the job's environment). `<entry>` is the case's measured
function (cases.tsv), so the count is the block alone, as gungraun's entry point makes
CI's Budgets count. The harness's contract: `time 1 <case>` runs one setup and one call
of the block.

Writes DIR/counts.jsonl (one object a case: every event in total and per row, the top
functions), DIR/<case>.annotate.{self,incl}.txt (callgrind_annotate, exclusive and
inclusive) and DIR/<case>.callgrind.out.gz (for re-annotating later). A case that fails,
or whose entry is never reached (Ir 0), is a line with its error; the next case runs.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import cases as table

EVENTS_WANTED = (
    "Ir",
    "I1mr",
    "ILmr",
    "Dr",
    "D1mr",
    "DLmr",
    "Dw",
    "D1mw",
    "DLmw",
    "Bc",
    "Bcm",
    "Bi",
    "Bim",
)
TOP = 10


def totals(out: Path) -> dict[str, int]:
    events: list[str] = []
    summary: list[int] = []
    for line in out.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("events:"):
            events = line.split()[1:]
        elif line.startswith(("summary:", "totals:")):
            summary = [int(x) for x in line.split()[1:]]
    return dict(zip(events, summary))


NUMERIC = re.compile(r"^(?:[\d,]+|\.|\([\d.]+%\))$")


def top_functions(text: str, n: int = TOP) -> list[dict[str, object]]:
    """The first `n` function lines of a callgrind_annotate listing: the first event's count
    (Ir) and the function's `file:function [object]` name. A function line is a run of
    counts (`1,234`, `.`, `(12.3%)`) and then the name, which may hold spaces."""
    rows: list[dict[str, object]] = []
    in_list = False
    for line in text.splitlines():
        if "file:function" in line:
            in_list = True
            continue
        if not in_list or set(line.strip()) <= {"-"}:
            continue
        toks = line.split()
        k = 0
        while k < len(toks) and NUMERIC.match(toks[k]):
            k += 1
        if k == 0 or k == len(toks) or not toks[0].replace(",", "").isdigit():
            continue
        rows.append({"Ir": int(toks[0].replace(",", "")), "fn": " ".join(toks[k:])})
        if len(rows) >= n:
            break
    return rows


def run_case(
    binary: str, case: table.Case, build: str, out: Path, timeout: int
) -> dict[str, object]:
    raw = out / f"{case.id}.callgrind.out"
    cmd = [
        "valgrind", "--tool=callgrind", "--collect-atstart=no", f"--toggle-collect={case.entry}",
        "--cache-sim=yes", "--branch-sim=yes", f"--callgrind-out-file={raw}",
        binary, "time", "1", case.id,
    ]  # fmt: skip
    env = dict(os.environ, RHEON_MAX_THREADS="1", POLARS_MAX_THREADS="1", PERF586_BUILD=build)
    rec: dict[str, object] = {
        "case": case.id,
        "build": build,
        "base": case.base,
        "entry": case.entry,
        "rows": case.rows,
    }
    t0 = time.monotonic()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        rec["error"] = f"timeout after {timeout} s"
        return rec
    rec["seconds"] = round(time.monotonic() - t0, 1)
    (out / f"{case.id}.stdout.txt").write_text(
        r.stdout + "\n--- stderr ---\n" + r.stderr[-20000:], encoding="utf-8"
    )
    if r.returncode != 0 or not raw.exists():
        rec["error"] = (
            f"exit {r.returncode}: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ''}"
        )
        return rec
    tot = totals(raw)
    rec["total"] = {k: tot.get(k) for k in EVENTS_WANTED}
    if not tot.get("Ir"):
        rec["error"] = (
            f"Ir 0: the entry {case.entry} was never called (a wrong entry in cases.tsv?)"
        )
    elif case.rows:
        rec["per_row"] = {k: round(v / case.rows, 3) for k, v in tot.items() if k in EVENTS_WANTED}
    rec["harness_line"] = next((ln for ln in r.stdout.splitlines() if " best " in ln), "")
    for mode in ("self", "incl"):
        ann = subprocess.run(
            ["callgrind_annotate", f"--inclusive={'yes' if mode == 'incl' else 'no'}", "--threshold=99.5", str(raw)],
            capture_output=True, text=True,
        )  # fmt: skip
        (out / f"{case.id}.annotate.{mode}.txt").write_text(
            ann.stdout + ann.stderr, encoding="utf-8"
        )
        rec[f"top_{mode}"] = top_functions(ann.stdout)
    with open(raw, "rb") as src, gzip.open(f"{raw}.gz", "wb") as dst:
        shutil.copyfileobj(src, dst)
    raw.unlink()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--build", choices=table.BUILDS, required=True)
    ap.add_argument("--shard", default="1/1")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--timeout", type=int, default=1500, help="seconds a case may take under Callgrind"
    )
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chosen = table.select(args.build, args.shard, "c")
    print(f"{len(chosen)} cases at {args.build}, shard {args.shard}", flush=True)
    with open(out / "counts.jsonl", "a", encoding="utf-8") as f:
        for case in chosen:
            rec = run_case(os.path.abspath(args.bin), case, args.build, out, args.timeout)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            pr = rec.get("per_row") or rec.get("total") or {}
            print(
                f"{case.id:<44} {rec.get('seconds', '-'):>7}s  Ir/row {pr.get('Ir', '-')}  "
                f"D1mr {pr.get('D1mr', '-')}  Bcm {pr.get('Bcm', '-')}  {rec.get('error', '')}",
                flush=True,
            )


if __name__ == "__main__":
    main()
