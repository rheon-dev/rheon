"""Summarise a cargo-mutants outcomes.json: per-phase wall time (PLAN 684 M6)."""

import json
import statistics
import sys

data = json.load(open(sys.argv[1]))
phases: dict[str, list[float]] = {}
for o in data["outcomes"]:
    kind = "baseline" if o["scenario"] == "Baseline" else "mutant"
    for p in o["phase_results"]:
        phases.setdefault(f"{kind} {p['phase']}", []).append(p["duration"])
for k, v in sorted(phases.items()):
    print(f"{k:22s} n={len(v):3d} mean={statistics.mean(v):7.1f}s max={max(v):7.1f}s")
print(
    f"caught={data['caught']} missed={data['missed']} timeout={data['timeout']} "
    f"unviable={data['unviable']} total={data['total_mutants']}"
)
