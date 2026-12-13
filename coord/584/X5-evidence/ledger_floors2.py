import tomllib, sys, math, collections, subprocess
from pathlib import Path
wt = Path(sys.argv[1])
doc = tomllib.loads((wt / "oracles.toml").read_text())
old = tomllib.loads(subprocess.run(["git","show","v2.0.0:oracles.toml"],cwd=wt,capture_output=True,text=True).stdout)
oldc = old["case"]
rows=[]
for c,e in doc["case"].items():
    if "floor" in e and "worst" in e:
        gap = abs(e["worst"]-e.get("ideal",0.0))
        r = e["floor"]/gap if gap else math.inf
        if r >= 10:
            rows.append((r,c,e["floor"],e["worst"], c in oldc))
rows.sort(reverse=True)
new = [r for r in rows if not r[4]]
print(">=10x floors:", len(rows), " of them new since v2.0.0:", len(new))
grp = collections.Counter(r[1].rsplit(".",1)[0] for r in rows)
print("by group (top 20):", grp.most_common(20))
for r in rows:
    if math.isfinite(r[0]) and r[0] >= 100:
        print("  %9.0fx %-75s floor=%-8g worst=%-10g %s" % (r[0], r[1][:75], r[2], r[3], "new" if not r[4] else "2.0.0"))
