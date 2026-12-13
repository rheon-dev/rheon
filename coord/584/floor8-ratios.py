"""Per case with a floor: floor / gap for each run, and floor / ledger worst gap."""
import json, sys, tomllib
from pathlib import Path
slot = Path(sys.argv[1])
doc = tomllib.loads((slot / "oracles.toml").read_text())
runs = [json.loads(Path(p).read_text())["cases"] for p in sys.argv[2:]]
rows = []
for case, e in doc["case"].items():
    fl = float(e.get("floor", 0))
    if fl <= 0 or "worst" not in e:
        continue
    ideal = float(e.get("ideal", 0))
    led = abs(float(e["worst"]) - ideal)
    gaps = [abs(float(r[case]["worst"]) - ideal) if case in r else None for r in runs]
    derived = any(r.get(case, {}).get("floor_derived") for r in runs[:1])
    allg = [g for g in gaps if g is not None] + [led]
    mx = max(allg)
    rows.append((fl / mx if mx else float("inf"), case, fl, led, gaps, derived))
rows.sort(reverse=True)
for ratio, case, fl, led, gaps, der in rows:
    if ratio > 6:
        print(f"{ratio:10.2f} {case} floor={fl:g} ledger={led:g} runs={[f'{g:g}' if g is not None else None for g in gaps]} derived={bool(der)}")
