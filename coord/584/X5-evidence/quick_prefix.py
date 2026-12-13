"""Which model source modules quick.py maps to no Python test file, and how many
oracle files a prefix-stripping rule (second_opinion_, oracles_, reference_) would reach."""
import subprocess, sys, re
from pathlib import Path
WT = Path(".claude/coord/584/wt-X5").resolve()
sys.path.insert(0, str(WT / "scripts"))
import quick  # noqa: E402
src = subprocess.run(["git", "ls-files", "crates/rheon-core/src", "crates/rheon-polars/src"], cwd=WT, capture_output=True, text=True).stdout.split()
src = [s for s in src if s.endswith(".rs") and not re.search(r"tests?(_\w+)?\.rs$|/tests/", s)]
mods = {}
for s in src:
    m = quick._module(Path(s).parts)
    if m:
        mods.setdefault(m, []).append(s)
PREF = ("second_opinion_", "oracles_", "reference_", "convergence_")
def named2(module):
    words = [module.lstrip("_"), *quick.ALIASES.get(module.strip("_"), [])]
    found = set()
    for t in quick._test_files():
        stem = Path(t).stem.removeprefix("test_")
        for p in PREF:
            stem = stem.removeprefix(p)
        if any(quick._flat(stem).startswith(quick._flat(w)) for w in words if w):
            found.add(t)
    return found
zero = []
gain = {}
for m, files in sorted(mods.items()):
    reached = set()
    for f in files:
        reached |= quick._one(f).tests
    extra = named2(m) - reached
    if not reached:
        zero.append((m, len(files)))
    if extra:
        gain[m] = sorted(extra)
print("modules with source files:", len(mods))
print("modules quick maps to NO python test file (any of its files):", len(zero))
for m, n in zero:
    print(f"   {m} ({n} files)", "-> prefix rule adds:", gain.get(m, []))
print("--- modules where the prefix rule adds oracle files:")
for m, e in gain.items():
    print(f"   {m}: {e}")
