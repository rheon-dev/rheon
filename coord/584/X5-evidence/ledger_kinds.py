import tomllib, re, sys
from pathlib import Path
wt = Path(sys.argv[1])
doc = tomllib.loads((wt / "oracles.toml").read_text())
groups = doc["group"]
kinds = list(dict.fromkeys(Path(".claude/coord/584/X5-evidence/kinds.txt").read_text().split()))
alias = {"ew_cov": ["ew_cov", "ewcov"], "ew_class": ["ew_class", "ewclass"], "pca": ["pca"], "hoeffding_tree_classifier": ["hoeffding_tree_classifier"], "ewridge": ["ewridge", "ridge"]}
for k in kinds:
    words = alias.get(k, [k])
    hits = [g for g, e in groups.items() if any(w in g for w in words) or any(any(w in t for w in words) for t in e.get("tests", []))]
    libs = sorted({l for g in hits for l in groups[g].get("oracles", {})})
    ncase = sum(1 for c in doc["case"] if c.rsplit(".", 1)[0] in hits)
    print(f"{k:28s} groups={len(hits):3d} cases={ncase:4d} libs={','.join(libs)[:110]}")
