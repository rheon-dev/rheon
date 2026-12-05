"""PLAN 586 I2: ABBA timing of two perf586 binaries with an identical-binary control.

    python3 ab_586.py --a perf586.v200.default --b perf586.v210.default --pair v200 \
        --rounds 6 --reps 5 --out DIR case1 case2 ...

stage2-583's ab_583.py --mode bin, for the perf586 harness: each round runs A, B, A' (a
copy of A) in that order on even rounds and B, A', A on odd ones; each run is one
process, `<bin> time <reps> <cases...>`, whose line per case gives the best of `reps`
fresh setups (and its p25 and digest). Per case:

- min and p25 ns/row of A and of B over the rounds' bests (B's is the absolute v210 figure);
- B/A per round: median and range; A'/A per round, the control: median and range;
- a flag, SLOWER / FASTER only outside both the control's range and 3%, else level.
  It is one job's reading: a slowdown counts only if both layouts and both replicas
  agree (the summary job and part F read across them).

The load (`uptime`) is logged before every round, and the CPU model heads the file.
Raw per-round lines go to DIR/ab-<pair>.rounds.jsonl as they come, so a job cut short
keeps what it measured; the table goes to DIR/ab-<pair>.txt and DIR/ab-<pair>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LINE = re.compile(r"^(\S+)\s+best\s+([\d.]+)\s+ns/row(.*?)digest\s+([0-9a-f]+)\s*$")
P25 = re.compile(r"p25\s+([\d.]+)")


def cpu_model() -> str:
    try:
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
            ).stdout.strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def load() -> str:
    try:
        return " ".join(f"{x:.2f}" for x in os.getloadavg())
    except OSError:
        return "unknown"


def run(binary: str, reps: int, cases: list[str], build: str) -> dict[str, dict[str, object]]:
    env = dict(os.environ, RHEON_MAX_THREADS="1", POLARS_MAX_THREADS="1", PERF586_BUILD=build)
    r = subprocess.run([binary, "time", str(reps), *cases], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-4000:])
    got: dict[str, dict[str, object]] = {}
    for line in r.stdout.splitlines():
        m = LINE.match(line.strip())
        if m:
            p25 = P25.search(m.group(3))
            got[m.group(1)] = {
                "best": float(m.group(2)),
                "p25": float(p25.group(1)) if p25 else None,
                "digest": m.group(4),
            }
    return got


def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--pair", required=True, help="the base build's name: v200 or pre584")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="", help="runner / layout / replica, for the file's head")
    ap.add_argument("cases", nargs="+")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tmp = Path(tempfile.mkdtemp())
    bins = {"A": tmp / "binA", "B": tmp / "binB", "A2": tmp / "binC"}
    shutil.copy2(args.a, bins["A"])
    shutil.copy2(args.b, bins["B"])
    shutil.copy2(args.a, bins["A2"])
    builds = {"A": args.pair, "B": "v210", "A2": args.pair}
    head = {
        "pair": f"{args.pair} vs v210",
        "label": args.label,
        "cpu": cpu_model(),
        "machine": platform.platform(),
        "rounds": args.rounds,
        "reps": args.reps,
        "load_before": load(),
        "a": args.a,
        "b": args.b,
    }
    runs: dict[str, list[dict[str, dict[str, object]]]] = {"A": [], "B": [], "A2": []}
    loads: list[str] = []
    with open(out / f"ab-{args.pair}.rounds.jsonl", "w", encoding="utf-8") as raw:
        raw.write(json.dumps({"head": head}) + "\n")
        for r in range(args.rounds):
            order = ["A", "B", "A2"] if r % 2 == 0 else ["B", "A2", "A"]
            loads.append(load())
            for who in order:
                t0 = time.monotonic()
                res = run(str(bins[who]), args.reps, args.cases, builds[who])
                runs[who].append(res)
                raw.write(
                    json.dumps(
                        {
                            "round": r + 1,
                            "who": who,
                            "load": loads[-1],
                            "seconds": round(time.monotonic() - t0, 1),
                            "cases": res,
                        }
                    )
                    + "\n"
                )
                raw.flush()
            print(
                f"round {r + 1}/{args.rounds} done, load {loads[-1]}", file=sys.stderr, flush=True
            )
    shutil.rmtree(tmp, ignore_errors=True)
    head["load_after"] = load()
    head["load_per_round"] = loads

    rows = []
    for c in args.cases:
        if not all(c in x for who in runs for x in runs[who]):
            rows.append({"case": c, "error": "missing from some run (failed at a build?)"})
            continue
        a = [x[c]["best"] for x in runs["A"]]
        b = [x[c]["best"] for x in runs["B"]]
        a2 = [x[c]["best"] for x in runs["A2"]]
        ratio = [bi / ai for ai, bi in zip(a, b)]
        ctl = [ci / ai for ai, ci in zip(a, a2)]
        med = statistics.median(ratio)
        lo, hi = min(ctl), max(ctl)
        flag = "SLOWER" if med > max(hi, 1.03) else ("FASTER" if med < min(lo, 0.97) else "level")
        da, db, dc = (runs[w][0][c]["digest"] for w in ("A", "B", "A2"))
        rows.append({
            "case": c, "a_min": min(a), "a_p25": pct(a, 0.25), "b_min": min(b), "b_p25": pct(b, 0.25),
            "ratio_med": med, "ratio_lo": min(ratio), "ratio_hi": max(ratio),
            "ctl_med": statistics.median(ctl), "ctl_lo": lo, "ctl_hi": hi, "flag": flag,
            "control_digest_same": da == dc, "output": "same" if da == db else "moved",
        })  # fmt: skip
    (out / f"ab-{args.pair}.json").write_text(
        json.dumps({"head": head, "cases": rows}, indent=1), encoding="utf-8"
    )

    lines = [f"# {head['pair']}  {args.label}", f"# cpu: {head['cpu']}", f"# {head['machine']}",
             f"# load before {head['load_before']}, after {head['load_after']}; per round {', '.join(loads)}",
             f"{'case':<44} {'A min':>9} {'A p25':>9} {'B min':>9} {'B p25':>9} {'B/A med':>8} {'B/A range':>15} "
             f"{'ctl med':>8} {'ctl range':>15}  flag"]  # fmt: skip
    for x in rows:
        if "error" in x:
            lines.append(f"{x['case']:<44} {x['error']}")
            continue
        warn = "" if x["control_digest_same"] else " CONTROL-DIGEST-DIFFERS"
        lines.append(
            f"{x['case']:<44} {x['a_min']:>9.1f} {x['a_p25']:>9.1f} {x['b_min']:>9.1f} {x['b_p25']:>9.1f} "
            f"{x['ratio_med']:>8.3f} {x['ratio_lo']:>7.3f}-{x['ratio_hi']:<7.3f} {x['ctl_med']:>8.3f} "
            f"{x['ctl_lo']:>7.3f}-{x['ctl_hi']:<7.3f}  {x['flag']} {x['output']}{warn}"
        )
    text = "\n".join(lines) + "\n"
    (out / f"ab-{args.pair}.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
