"""Which tests/test_*.py does scripts/quick.py reach from at least one source path?"""
import subprocess, sys
from pathlib import Path
WT = Path(".claude/coord/584/wt-X5").resolve()
sys.path.insert(0, str(WT / "scripts"))
import quick  # noqa: E402
src = subprocess.run(["git", "ls-files", "crates", "python"], cwd=WT, capture_output=True, text=True).stdout.split()
src = [s for s in src if ("/src/" in s and s.endswith(".rs")) or (s.startswith("python/rheon") and s.endswith(".py"))]
reached = {}
for s in src:
    p = quick._one(s)
    for t in p.tests:
        reached.setdefault(t, []).append(s)
allt = quick._test_files()
un = [t for t in allt if t not in reached]
print(len(src), "source files;", len(allt), "test files;", len(reached), "reached;", len(un), "unreached")
so = [t for t in allt if "second_opinion" in t or "oracles" in t or "oracle" in t]
print("oracle-named files:", len(so), "unreached:", len([t for t in so if t not in reached]))
for t in so:
    print(("  REACHED  " if t in reached else "  UNREACHED"), t, (sorted(set(reached.get(t, [])))[:2]))
print("--- other unreached model/feature test files")
for t in un:
    if t not in so:
        print("  ", t)
