"""PLAN 586 I3: Massif on one bank standard run, to name what the Linux memory step allocates.

    python massif_586.py prepare --src <checkout> --case ewridge_10_targets --dir D
    valgrind --tool=massif --pages-as-heap=yes ... python massif_586.py run --dir D
    python3 massif_586.py diff <old massif.out> <new massif.out> > diff.md

`prepare` writes the sha's own input frame and spec (its tests/test_budgets_memory.py
`_spec`) to D, outside Valgrind. `run` is the child's work alone: read the frame, then
one `ModelBank([spec]).fit_predict`. `--pages-as-heap=yes`, because Polars allocates
through jemalloc on Linux, which takes its pages by mmap where Massif's malloc hooks
never see them; the price is that every mapping counts, the libraries' code included,
so only the difference between two shas is read.

`diff` reads each file's peak snapshot tree and sums the bytes under every function
name (each frame of each path, counted once a path), then lists the names whose bytes
moved most between the two.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path


def prepare(src: Path, case: str, d: Path) -> None:
    sys.path.insert(0, str(src / "tests"))
    import test_budgets_memory as tbm

    spec, df = tbm._spec(case)
    d.mkdir(parents=True, exist_ok=True)
    df.write_parquet(d / "input.parquet")
    (d / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    (d / "case.txt").write_text(case, encoding="utf-8")


def run(d: Path) -> None:
    import gc

    import polars as pl

    import rheon.polars as po

    spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
    df = pl.read_parquet(d / "input.parquet")
    gc.collect()
    out = po.ModelBank([spec]).fit_predict(df)
    print(json.dumps({"rows": out.height}))


NODE = re.compile(r"^(\s*)n(\d+): (\d+) (.*)$")


def peak_sites(path: Path) -> tuple[int, dict[str, int]]:
    """The peak snapshot's total and the bytes under each function name in its tree."""
    snaps: list[list[str]] = []
    cur: list[str] | None = None
    peak_idx = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("snapshot="):
            cur = []
            snaps.append(cur)
        elif cur is not None:
            cur.append(line)
            if line.strip() == "heap_tree=peak":
                peak_idx = len(snaps) - 1
    if peak_idx is None:
        # No detailed peak: the largest detailed snapshot.
        best = -1
        for i, s in enumerate(snaps):
            if any(x.strip() == "heap_tree=detailed" for x in s):
                size = next((int(x.split("=")[1]) for x in s if x.startswith("mem_heap_B=")), 0)
                if size > best:
                    best, peak_idx = size, i
    if peak_idx is None:
        return 0, {}
    snap = snaps[peak_idx]
    total = next((int(x.split("=")[1]) for x in snap if x.startswith("mem_heap_B=")), 0)
    sites: dict[str, int] = defaultdict(int)
    stack: list[str] = []
    for line in snap:
        m = NODE.match(line)
        if not m:
            continue
        depth = len(m.group(1))
        nbytes = int(m.group(3))
        label = m.group(4)
        # "0x4C2DB8F: malloc (vg_replace_malloc.c:299)" -> "malloc"
        fn = re.sub(r"^0x[0-9A-Fa-f]+: ", "", label)
        fn = re.sub(r" \([^()]*\)$", "", fn).strip()
        del stack[depth:]
        stack.append(fn)
        if fn not in stack[:-1] and not fn.startswith("in "):
            sites[fn] += nbytes
    return total, dict(sites)


def diff(old: Path, new: Path, top: int = 40) -> str:
    t0, a = peak_sites(old)
    t1, b = peak_sites(new)
    rows = sorted(set(a) | set(b), key=lambda k: -abs(b.get(k, 0) - a.get(k, 0)))[:top]
    out = [f"peak {t0 / 2**20:.2f} -> {t1 / 2**20:.2f} MiB ({(t1 - t0) / 2**20:+.2f})", "",
           "| MiB old | MiB new | change | function |", "|---:|---:|---:|---|"]  # fmt: skip
    for k in rows:
        x, y = a.get(k, 0), b.get(k, 0)
        out.append(f"| {x / 2**20:.3f} | {y / 2**20:.3f} | {(y - x) / 2**20:+.3f} | `{k[:160]}` |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--src", required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--dir", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dir", required=True)
    d = sub.add_parser("diff")
    d.add_argument("old")
    d.add_argument("new")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare(Path(args.src).resolve(), args.case, Path(args.dir))
    elif args.cmd == "run":
        run(Path(args.dir))
    else:
        sys.stdout.write(diff(Path(args.old), Path(args.new)))


if __name__ == "__main__":
    main()
