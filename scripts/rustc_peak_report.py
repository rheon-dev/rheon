#!/usr/bin/env python3
"""Print the peak memory of each rustc of a build, and fail if one came near the machine's.

The input is the log `scripts/rustc_peak.sh` appends to: one line a compile,
``<crate> <wall seconds> <peak resident bytes>``. The table goes to stdout and
to the job summary (``$GITHUB_STEP_SUMMARY``). The exit status is 1 when the
largest peak is within ``--margin-gb`` of the physical memory (``sysctl -n
hw.memsize`` on macOS, or ``--memory-bytes``), 2 when the log is missing or empty.

``--warn-only`` prints the verdict and exits 0, for a build that cannot move.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

GIB = 1024**3


def memory_bytes() -> int:
    out = subprocess.run(
        ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, encoding="utf-8", check=True
    )
    return int(out.stdout.strip())


def read_log(path: Path) -> dict[str, tuple[int, int]]:
    """Each crate's worst compile: (peak bytes, seconds)."""
    worst: dict[str, tuple[int, int]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        crate, seconds, peak = parts[0], int(parts[1]), int(parts[2])
        if crate not in worst or peak > worst[crate][0]:
            worst[crate] = (peak, seconds)
    return worst


def table(worst: dict[str, tuple[int, int]], top: int) -> str:
    rows = sorted(worst.items(), key=lambda kv: -kv[1][0])[:top]
    lines = ["| crate | peak (GB) | seconds |", "|---|---:|---:|"]
    lines += [f"| {c} | {p / 1e9:.2f} | {s} |" for c, (p, s) in rows]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", type=Path)
    ap.add_argument("--margin-gb", type=float, default=2.0)
    ap.add_argument("--memory-bytes", type=int)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--warn-only", action="store_true")
    args = ap.parse_args(argv)
    if not args.log.is_file() or not args.log.read_text(encoding="utf-8").strip():
        print(f"rustc_peak_report: no compile was recorded in {args.log}", file=sys.stderr)
        return 2
    worst = read_log(args.log)
    memory = args.memory_bytes or memory_bytes()
    limit = memory - int(args.margin_gb * GIB)
    crate, (peak, _) = max(worst.items(), key=lambda kv: kv[1][0])
    ok = peak <= limit
    text = table(worst, args.top)
    verdict = (
        f"the largest compile, {crate}, peaked at {peak / 1e9:.2f} GB on a machine of "
        f"{memory / 1e9:.2f} GB: "
        + (
            f"within the limit of {limit / 1e9:.2f} GB ({args.margin_gb} GiB below the memory)"
            if ok
            else f"OVER the limit of {limit / 1e9:.2f} GB ({args.margin_gb} GiB below the memory)"
        )
    )
    print(text)
    print(verdict)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(f"### rustc peak memory\n\n{text}\n\n{verdict}\n")
    if not ok and not args.warn_only:
        print(f"::error::{verdict}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
