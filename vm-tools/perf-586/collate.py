"""PLAN 586 I0: collate every job's artifact into one markdown summary.

    python3 collate.py --in DIR [--calibration measured.json] [--budgets budgets.toml] > SUMMARY.md

DIR holds one folder per artifact (actions/download-artifact without merge-multiple):
perf586-counts-<build>-s<i>, perf586-time-<os>-<layout>-r<replica>-s<i>, perf586-rss-<n>-<sha>,
perf586-massif-<build>-<case>, perf586-manifest-<os>-<build>-<layout>.

It reads, it does not judge: a timing "counts" column says only whether every job of a
runner (both layouts, both replicas) read SLOWER or FASTER beyond its control; part F
reads the causes.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import cases as table
import massif_586

PER_ROW = ("Ir", "D1mr", "DLmr", "Bc", "Bcm", "Bim")


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def fmt(x: object, nd: int = 1) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    if isinstance(x, int):
        return f"{x:,}"
    return str(x)


def budgets_ir(path: Path | None) -> dict[str, int]:
    if path is None or not path.exists():
        return {}
    got: dict[str, int] = {}
    key = None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\[instructions\.([a-z0-9_]+)\]", line)
        if m:
            key = m.group(1)
            continue
        if line.startswith("["):
            key = None
        m = re.match(r"^budget\s*=\s*(\d+)", line)
        if key and m:
            got[key] = int(m.group(1))
    return got


def calibration(path: Path | None) -> dict[str, int]:
    """CI's Budgets `measured.json` (key `instructions.<case>`, or a flat map), if given."""
    if path is None or not path.exists():
        return {}
    doc = json.loads(path.read_text(encoding="utf-8"))
    flat: dict[str, int] = {}
    items = doc.items() if isinstance(doc, dict) else []
    for k, v in items:
        if isinstance(v, dict):
            v = v.get("value", v.get("measured"))
        if isinstance(v, (int, float)):
            flat[k.removeprefix("instructions.")] = int(v)
    return flat


def section_manifest(root: Path) -> list[str]:
    out = ["## The binaries", "", "| build | layout | sha | rustc | rustflags | os | build time | sha256 |",
           "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for f in sorted(root.glob("perf586-manifest-*/manifest.*.tsv")):
        cols = f.read_text(encoding="utf-8").strip().split("\t")
        out.append("| " + " | ".join(c[:16] if i == 7 else c for i, c in enumerate(cols)) + " |")
    for f in sorted(root.glob("perf586-manifest-*/alignment.*.txt")):
        out.append(f"\n{f.parent.name}: {f.read_text(encoding='utf-8').strip()}")
    return out + [""]


def section_counts(root: Path, budget: dict[str, int], calib: dict[str, int]) -> list[str]:
    recs: dict[tuple[str, str], dict] = {}
    for f in root.glob("perf586-counts-*/counts.jsonl"):
        for r in jsonl(f):
            recs[(r["case"], r["build"])] = r
    if not recs:
        return ["## I1, Callgrind counts", "", "No counts artifact.", ""]
    out = ["## I1, Callgrind counts (ubuntu-24.04, cache and branch simulation, one thread)", "",
           "Per row of the measured block (per block where rows is 0). `vs base` is v210 against the case's base",
           "(v200 for a 2.0.0 case, pre584 for a new one). `calib` is v210's Ir against CI's Budgets count",
           "(measured.json when the run found it, else the budget in budgets.toml).", "",
           "| case | base | Ir v200 | Ir pre584 | Ir v210 | Ir vs base | D1mr base / v210 | DLmr base / v210 "
           "| Bcm base / v210 | Bim v210 | calib | top self function at v210 |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]  # fmt: skip
    errors = []
    for c in table.load():
        got = {b: recs.get((c.id, b)) for b in table.BUILDS}
        if not any(got.values()):
            continue

        def ev(b: str, k: str) -> float | None:
            r = got.get(b)
            if not r or "error" in r:
                return None
            src = r.get("per_row") if c.rows else r.get("total")
            return (src or {}).get(k)

        for b, r in got.items():
            if r and "error" in r:
                errors.append(f"- {c.id} at {b}: {r['error']}")
        base, new = ev(c.base, "Ir"), ev("v210", "Ir")
        vs = f"{(new / base - 1) * 100:+.1f}%" if base and new else "-"
        r210 = got.get("v210") or {}
        tot = (r210.get("total") or {}).get("Ir")
        ref = calib.get(c.id) or budget.get(c.id)
        cal = f"{(tot / ref - 1) * 100:+.2f}%" if tot and ref else "-"
        top = (r210.get("top_self") or [{}])[0].get("fn", "-")
        top = re.sub(r" \[[^\]]*\]$", "", str(top))[-90:]
        out.append(
            f"| {c.id} | {c.base} | {fmt(ev('v200', 'Ir'))} | {fmt(ev('pre584', 'Ir'))} | {fmt(new)} | {vs} "
            f"| {fmt(ev(c.base, 'D1mr'), 2)} / {fmt(ev('v210', 'D1mr'), 2)} "
            f"| {fmt(ev(c.base, 'DLmr'), 2)} / {fmt(ev('v210', 'DLmr'), 2)} "
            f"| {fmt(ev(c.base, 'Bcm'), 2)} / {fmt(ev('v210', 'Bcm'), 2)} | {fmt(ev('v210', 'Bim'), 2)} | {cal} | `{top}` |"
        )
    if errors:
        out += ["", "Failed or empty counts:", *errors]
    return out + [""]


def section_time(root: Path) -> list[str]:
    # (case) -> {(os, layout, replica, shard): row}
    cells: dict[str, dict[tuple[str, str, str], dict]] = defaultdict(dict)
    machines: list[str] = []
    for f in sorted(root.glob("perf586-time-*/ab-*.json")):
        m = re.match(r"perf586-time-(.+)-(default|aligned)-r(\d+)-s\d+$", f.parent.name)
        if not m:
            continue
        os_, layout, rep = m.groups()
        doc = json.loads(f.read_text(encoding="utf-8"))
        h = doc["head"]
        machines.append(
            f"| {f.parent.name} | {h['pair']} | {h['cpu']} | {h['load_before']} / {h.get('load_after', '-')} |"
        )
        for row in doc["cases"]:
            row = dict(row, pair=h["pair"], cpu=h["cpu"])
            cells[row["case"]][(os_, layout, rep)] = row
    if not cells:
        return ["## I2, ABBA timing", "", "No timing artifact.", ""]
    keys = sorted({k for v in cells.values() for k in v})
    oses = sorted({k[0] for k in keys})
    out = ["## I2, ABBA timing (B/A median, identical-binary control range, flag)", "",
           "Each cell: B/A median (control A'/A range) and the job's flag. `counts` per runner: every one of",
           "its jobs (2 layouts x 2 replicas) beyond its control the same way. ns/row is v210's minimum.", "",
           "| case | pair | " + " | ".join(f"{o} {l} r{r}" for o, l, r in keys) + " | "
           + " | ".join(f"counts {o}" for o in oses) + " | " + " | ".join(f"v210 ns/row {o}" for o in oses) + " |",
           "|---|---|" + "---|" * len(keys) + "---|" * len(oses) * 2]  # fmt: skip
    for c in table.load():
        v = cells.get(c.id)
        if not v:
            continue
        row = [c.id, next(iter(v.values())).get("pair", "")]
        for k in keys:
            x = v.get(k)
            if not x:
                row.append("-")
            elif "error" in x:
                row.append("err")
            else:
                row.append(
                    f"{x['ratio_med']:.3f} ({x['ctl_lo']:.3f}-{x['ctl_hi']:.3f}) {x['flag'][0]}"
                )
        for o in oses:
            flags = {x.get("flag") for k, x in v.items() if k[0] == o}
            n = sum(1 for k in v if k[0] == o)
            row.append(
                next(iter(flags)) if len(flags) == 1 and n == 4 and flags != {"level"} else "no"
            )
        for o in oses:
            mins = [x["b_min"] for k, x in v.items() if k[0] == o and "b_min" in x]
            row.append(f"{min(mins):,.1f}" if mins else "-")
        out.append("| " + " | ".join(row) + " |")
    out += ["", "The machines (each figure belongs to its job's CPU):", "",
            "| job | pair | cpu | load before / after |", "|---|---|---|---|", *machines]  # fmt: skip
    perf = sorted(root.glob("perf586-time-*/perfstat/perfstat.txt"))
    if perf:
        out += [
            "",
            "perf stat: "
            + "; ".join(f"{p.parent.parent.name} {p.read_text().splitlines()[0]}" for p in perf),
        ]
    return out + [""]


def section_rss(root: Path) -> list[str]:
    subjects = {}
    for line in (table.HERE / "rss-shas.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            n, sha, *rest = line.split()
            subjects[sha[:9]] = (n, " ".join(rest))
    docs = []
    for f in sorted(root.glob("perf586-rss-*/rss.json")):
        m = re.match(r"perf586-rss-(\d+)-([0-9a-f]+)$", f.parent.name)
        if m:
            docs.append((m.group(1), m.group(2), json.loads(f.read_text(encoding="utf-8"))))
    if not docs:
        return ["## I3, Linux peak memory", "", "No rss artifact.", ""]
    names = sorted({c for _, _, d in docs for c in d["cases"]})
    out = ["## I3, Linux peak memory over review 584's merges (ubuntu-24.04, MiB over the baseline)", "",
           "Each cell: the median of the repeats (min-max). A jump of a median beyond the previous row's range is bold.", "",
           "| n | sha | subject | " + " | ".join(names) + " | polars |", "|---|---|---|" + "---:|" * len(names) + "---|"]  # fmt: skip
    prev: dict[str, list[float]] = {}
    have = {sha[:9] for _, sha, _ in docs}
    # A sha with no rss.json (its job failed before writing one) keeps its row, in order.
    rows: list[tuple[str, str, dict | None]] = [(n, sha, d) for n, sha, d in docs]
    rows += [(n, sha9, None) for sha9, (n, _) in subjects.items() if sha9 not in have]
    for n, sha, d in sorted(rows, key=lambda r: r[0]):
        subj = subjects.get(sha[:9], ("", ""))[1][:60]
        if d is None or d.get("build"):  # "does not build": the bisect reads around it
            word = d["build"] if d else "no result"
            cells = " | ".join(word for _ in names)
            out.append(f"| {n} | {sha[:9]} | {subj} | {cells} | - |")
            continue
        cells = []
        for c in names:
            x = d["cases"].get(c)
            if not x:
                cells.append("-")
                continue
            s = f"{x['median']:.2f} ({min(x['mib']):.2f}-{max(x['mib']):.2f})"
            p = prev.get(c)
            if (
                p
                and (x["median"] > max(p) or x["median"] < min(p))
                and abs(x["median"] - sum(p) / len(p)) > 0.5
            ):
                s = f"**{s}**"
            prev[c] = x["mib"]
            cells.append(s)
        subj = subjects.get(sha[:9], ("", ""))[1][:60]
        out.append(
            f"| {n} | {sha[:9]} | {subj} | "
            + " | ".join(cells)
            + f" | {d['versions'].get('polars', '?')} |"
        )
    return out + [""]


def section_massif(root: Path) -> list[str]:
    runs: dict[str, dict[str, Path]] = defaultdict(dict)
    for f in root.glob("perf586-massif-*/massif.out"):
        m = re.match(r"perf586-massif-(pre584|v210)-(.+)$", f.parent.name)
        if m:
            runs[m.group(2)][m.group(1)] = f
    if not runs:
        return ["## I3, Massif", "", "No massif artifact.", ""]
    out = ["## I3, Massif at the endpoints (pages as heap: only the difference is read)", ""]
    for case in sorted(runs):
        r = runs[case]
        out.append(f"### {case}")
        out.append("")
        if "pre584" in r and "v210" in r:
            out.append(massif_586.diff(r["pre584"], r["v210"], top=25))
        else:
            out.append(f"only {sorted(r)}")
        out.append("")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="root", required=True)
    ap.add_argument("--calibration")
    ap.add_argument("--budgets", default=str(table.ROOT / "budgets.toml"))
    args = ap.parse_args()
    root = Path(args.root)
    calib = calibration(Path(args.calibration)) if args.calibration else {}
    lines = ["# PLAN 586, the Intel side (perf-586.yml)", ""]
    lines += section_manifest(root)
    lines += section_counts(root, budgets_ir(Path(args.budgets)), calib)
    lines += section_time(root)
    lines += section_rss(root)
    lines += section_massif(root)
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
