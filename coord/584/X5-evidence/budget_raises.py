import tomllib, collections, sys
from pathlib import Path
d = tomllib.loads((Path(sys.argv[1]) / "budgets.toml").read_text())
r = d["raised"]
by = collections.defaultdict(list)
for e in r:
    by[e["key"]].append(e)
print("meta", d["meta"])
rows = []
for k, es in by.items():
    es.sort(key=lambda e: str(e["date"]))
    first, last = es[0]["from"], es[-1]["to"]
    cur = None
    sec, name = k.split(".", 1)
    try:
        node = d[sec]
        for part in name.split("."):
            node = node[part]
        cur = node.get("budget") if isinstance(node, dict) else node
    except Exception:
        pass
    rows.append((last / first if first else float("nan"), k, len(es), first, last, cur, [str(e["date"]) for e in es]))
rows.sort(reverse=True)
for ratio, k, n, f, l, cur, dates in rows[:25]:
    print(f"{ratio:6.3f}x  {k:45s} raises={n} first_from={f} last_to={l} now={cur} {dates}")
print("keys raised:", len(rows), " cumulative >10%:", sum(1 for r in rows if r[0] > 1.10))
