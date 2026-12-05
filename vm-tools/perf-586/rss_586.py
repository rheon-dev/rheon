"""PLAN 586 I3: the peak resident memory of the bank's standard runs at one sha.

    <src>/.venv/bin/python rss_586.py --src <checkout of the sha> --repeats 3 --out rss.json

Runs the sha's own `tests/test_budgets_memory.py` standard runs (its `_spec` and
`_peak`: each run a child interpreter, the peak over the baseline after the input is
read, sampled every 2 ms), each case `--repeats` times, so every sha is measured by the
code that held its budget. Records the versions that could move the peak beside the
code: polars, numpy, Python and glibc.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

CASES = ("bocpd_runs", "ew_cov_wide", "ewridge_10_targets", "ewridge_window")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("cases", nargs="*", default=list(CASES))
    args = ap.parse_args()
    src = Path(args.src).resolve()
    sys.path.insert(0, str(src / "tests"))
    os.chdir(src)
    import numpy as np
    import polars as pl

    import rheon
    import test_budgets_memory as tbm

    rec: dict[str, object] = {
        "label": args.label,
        "sha": os.environ.get("PERF586_SHA", ""),
        "versions": {"rheon": getattr(rheon, "__version__", "?"), "polars": pl.__version__, "numpy": np.__version__,
                     "python": platform.python_version(), "libc": " ".join(platform.libc_ver())},
        "machine": platform.platform(),
        "cases": {},
    }  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        for case in args.cases:
            spec, df = tbm._spec(case)
            s, d = Path(tmp) / f"{case}.parquet", Path(tmp) / f"{case}.out.parquet"
            df.write_parquet(s)
            peaks = []
            for _ in range(args.repeats):
                t0 = time.monotonic()
                peaks.append(tbm._peak(case, spec, s, d, df.height))
                print(f"{case}: {peaks[-1]:.2f} MiB ({time.monotonic() - t0:.1f} s)", flush=True)
            rec["cases"][case] = {
                "mib": peaks,
                "min": min(peaks),
                "median": statistics.median(peaks),
            }
            s.unlink()
    Path(args.out).write_text(json.dumps(rec, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
