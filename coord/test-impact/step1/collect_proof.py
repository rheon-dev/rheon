"""The gate's pytest selections before and after step 1, by node id, both tiers."""
import os, subprocess, sys, json
from pathlib import Path
SLOT = Path(sys.argv[1]); OUT = Path(__file__).parent
PY = str(SLOT / ".venv/bin/python")
STATIC = subprocess.run([PY, "tests/static_checks.py"], cwd=SLOT, capture_output=True, text=True, check=True).stdout.split()

def collect(marks, files=(), static_env=False):
    env = dict(os.environ)
    if static_env: env["RHEON_STATIC_CHECKS"] = "1"
    r = subprocess.run([PY, "-m", "pytest", "--collect-only", "-q", "-p", "no:randomly", "-m", marks, *files],
                       cwd=SLOT, env=env, capture_output=True, text=True)
    ids = [l for l in r.stdout.splitlines() if "::" in l and not l.startswith(" ")]
    if r.returncode not in (0, 5): print("collect rc", r.returncode, marks, r.stdout[-2000:], file=sys.stderr)
    return ids

report = {}
for tier, marks in [("essentials", "not extended and not soak and not oracle_grid"), ("extended", "not soak and not oracle_grid")]:
    before = collect(f"{marks} and not serial") + collect(f"{marks} and serial")
    static = collect(f"{marks} and static", STATIC, static_env=True)
    main = collect(f"{marks} and not static and not serial")
    serial = collect(f"{marks} and not static and serial")
    after = static + main + serial
    r = {"before": len(before), "before_unique": len(set(before)), "static": len(static), "main": len(main), "serial": len(serial),
         "after": len(after), "after_unique": len(set(after)), "identical": set(before) == set(after),
         "only_before": sorted(set(before) - set(after))[:20], "only_after": sorted(set(after) - set(before))[:20],
         "overlap_static_main": len(set(static) & set(main + serial))}
    report[tier] = r
    (OUT / f"{tier}_before.txt").write_text("\n".join(sorted(before)) + "\n")
    (OUT / f"{tier}_after.txt").write_text("\n".join(sorted(after)) + "\n")
print(json.dumps(report, indent=1))
(OUT / "collect_proof.json").write_text(json.dumps(report, indent=1))
