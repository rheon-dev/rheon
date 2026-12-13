import tomllib, re, sys, collections
from pathlib import Path
wt = Path(sys.argv[1])
doc = tomllib.loads((wt / "oracles.toml").read_text())
cases, groups = doc.get("case", {}), doc.get("group", {})
print("groups", len(groups), "cases", len(cases))
no_numbers = [c for c, e in cases.items() if "worst" not in e]
print("cases with no numbers:", len(no_numbers), no_numbers[:12])
empty_oracles = [g for g, e in groups.items() if not e.get("oracles")]
print("groups naming no oracle library:", len(empty_oracles))
print("  ", sorted(empty_oracles))
# registered in tests
G = re.compile(r"""^ledger\.guard\(\s*["']([a-z0-9_]+)["']""", re.M)
reg = {}
grid_modules = []
for p in sorted((wt / "tests").glob("test_*.py")):
    t = p.read_text()
    short = p.stem.removeprefix("test_")
    for n in G.findall(t):
        reg[f"{short}.{n}"] = p.name
    if "oracle_grid" in t:
        grid_modules.append(p.name)
print("registered groups", len(reg), "in", len(set(reg.values())), "modules; modules mentioning oracle_grid:", len(grid_modules))
print("registered, not in ledger:", sorted(set(reg) - set(groups)))
print("in ledger, not registered:", sorted(set(groups) - set(reg)))
print("modules with oracle_grid and no guard:", sorted(set(grid_modules) - set(reg.values())))
h = tomllib.loads((wt / "oracle_hashes.toml").read_text())
hk = {k for k in h if k not in ("meta",)}
hh = h.get("hash", h)
print("hash file top keys:", list(h)[:5], "n hashes:", len(h.get("hash", {})) or len(hk))
# floors: how many cases carry a floor, and how the floor compares to worst
fl = [(c, e["floor"], e.get("worst")) for c, e in cases.items() if "floor" in e and "worst" in e]
print("cases with a floor:", len(fl))
big = [(c, f, w) for c, f, w in fl if w is not None and abs(w - e.get('ideal', 0)) < f / 20]
ratio = sorted(((f / max(abs(w), 1e-300)), c, f, w) for c, f, w in fl if w not in (None, 0))
print("floor/|worst| quantiles:", [round(ratio[int(q * (len(ratio) - 1))][0], 2) for q in (0, .25, .5, .75, .9, 1)])
print("largest floor/worst:", [(round(r, 1), c[-60:], f, w) for r, c, f, w in ratio[-6:]])
tol = collections.Counter(e.get("tolerance") for e in cases.values())
print("tolerances:", dict(tol))
n = collections.Counter(e.get("n") for e in cases.values())
print("n values:", sorted(n.items(), key=lambda kv: -kv[1])[:8])
