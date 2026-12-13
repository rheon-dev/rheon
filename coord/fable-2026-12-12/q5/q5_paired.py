"""Paired-by-stream differences of per-seed log loss (the 50 E1 streams are the same in every run)."""
import math, sys
def load(path):
    out = {}
    for line in open(path):
        if line.startswith("#lls"):
            t = line.split()
            if t[1] == "river": out[("river", t[2], "r", t[3])] = [float(v) for v in t[4:]]
            elif t[1] == "poollean": out[("poollean", t[2], t[3], "x")] = [float(v) for v in t[5:]]
            else: out[(t[1], t[2], t[3], t[4])] = [float(v) for v in t[5:]]
    return out
d = {}
for f in sys.argv[1:]: d.update(load(f))
def cmp(a, b, label):
    x, y = d[a], d[b]; n = len(x); diff = [p - q for p, q in zip(x, y)]
    m = sum(diff) / n; se = math.sqrt(sum((v - m) ** 2 for v in diff) / (n - 1) / n)
    print(f"{label:74s} {sum(x)/n:.4f} - {sum(y)/n:.4f} = {m:+.4f}  (paired se {se:.4f}, {(m/se if se > 0 else 0.0):+.1f} se)")
R = {"oza_bag": "bagging", "lev_bag": "lev_bag", "oza_boost": "adaboost", "bole": "bole", "single": "single"}
print("== rheon river-rule (pre=0) minus river, same leaf")
for w in R:
    for lf in ("mc", "nb", "nba"):
        cmp(("base", w, "0", lf), ("river", R[w], "r", lf), f"{w} {lf}: rheon(pre=0) - river")
print("== rheon default (pre=1, nba) minus river nba")
for w in R: cmp(("base", w, "1", "nba"), ("river", R[w], "r", "nba"), f"{w}: default - river")
print("== default: adaptive minus naive Bayes only; minus majority")
for w in R:
    cmp(("base", w, "1", "nba"), ("base", w, "1", "nb"), f"{w}: nba - nb (pre=1)")
    cmp(("base", w, "1", "nba"), ("base", w, "1", "mc"), f"{w}: nba - mc (pre=1)")
print("== variants minus default (pre=1, nba)")
for tag in ("rowonce", "switch", "inherit", "ntot"):
    for w in R: cmp((tag, w, "1", "nba"), ("base", w, "1", "nba"), f"{w}: {tag} - as it stands")
print("== pool-level lean minus the better pure pool, minus member-level lean, minus river")
for w in ("oza_bag", "lev_bag", "oza_boost", "bole"):
    best = min(("mc", "nb"), key=lambda lf: sum(d[("base", w, "1", lf)]))
    cmp(("poollean", w, "1", "x"), ("base", w, "1", best), f"{w}: pool lean - {best} pool")
    cmp(("poollean", w, "1", "x"), ("base", w, "1", "nba"), f"{w}: pool lean - member lean")
    cmp(("poollean", w, "1", "x"), ("river", R[w], "r", "nba"), f"{w}: pool lean - river nba")
print("== honest count at delta 0.01 minus river (delta 1e-4)")
for lf in ("nb", "nba"): cmp(("d0.01", "lev_bag", "1", lf), ("river", "lev_bag", "r", lf), f"lev_bag {lf}: default at delta=0.01 - river")
for lf in ("nb", "nba"): cmp(("ntot", "lev_bag", "1", lf), ("river", "lev_bag", "r", lf), f"lev_bag {lf}: default with river's n - river")
