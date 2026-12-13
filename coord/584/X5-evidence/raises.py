import tomllib, collections, sys
from pathlib import Path
wt = Path(sys.argv[1])
for name in ("oracles.toml", "budgets.toml"):
    d = tomllib.loads((wt / name).read_text())
    r = d.get("raised", [])
    print(name, "raised:", len(r), "retired:", len(d.get("retired", [])), "rebased:", len(d.get("rebased", [])))
    by = collections.Counter(str(e.get("date"))[:7] for e in r)
    print("  by month:", dict(sorted(by.items())))
    kinds = collections.Counter()
    ratios = []
    for e in r:
        k = e.get("key", "")
        tail = k.rsplit(".", 1)[-1]
        kinds[tail if tail in ("floor", "tolerance", "ideal", "n", "worst", "p95", "budget") else "other"] += 1
        f, t = e.get("from"), e.get("to")
        if isinstance(f, (int, float)) and isinstance(t, (int, float)) and f not in (0, 0.0):
            ratios.append((abs(t / f), k, str(e.get("date"))))
    print("  key tails:", dict(kinds))
    ratios.sort(reverse=True)
    print("  largest to/from:", [(round(a, 2), k[-70:], d) for a, k, d in ratios[:8]])
    # keys raised more than once
    c = collections.Counter(e.get("key") for e in r)
    multi = {k: v for k, v in c.items() if v > 1}
    print("  keys raised more than once:", len(multi), sorted(multi.items(), key=lambda kv: -kv[1])[:8])
    print("  meta:", {k: v for k, v in d.get("meta", {}).items() if not isinstance(v, (dict, list))})
