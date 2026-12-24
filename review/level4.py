"""A state saved by 2.2.0 under a known start, n0 rows after the start, read by the new form: u = A/W (author) or u = 1 - lam^T (the clock since the start).
Ratios of rms forecast error to the never-stopped fit's over rows 1-10 / 11-50 / 51-200 after the load."""
import sys, numpy as np
sys.path.insert(0, "/Users/hgilde/rheon/.claude/coord/fable-holt-review/sim")
from level2 import *
def b3(p, ref, lv, n0):
    return " / ".join(f"{np.sqrt(np.mean((p[n0+a:n0+b] - lv[n0+a:n0+b])**2) / np.mean((ref[n0+a:n0+b] - lv[n0+a:n0+b])**2)):.2f}" for a, b in ((0, 10), (10, 50), (50, 200)))
print(__doc__)
print(f"{'clock':8s} {'first':>8s} {'weights':8s} {'hl':>3s} {'n0':>4s} | {'2.2.0 going on':18s} | {'u = A/W':18s} | {'u = 1 - lam^T':18s} | {'A/u never stopped':18s} | max |u=A/W forecast - 2.2.0 forecast| at the first row after the load")
def scale(c):
    def post(s, w): w *= c
    return post
for ck, first, wk, hl, n0, post, note in [("even",1,"unit",20,100,None,""),("even",1/3600,"unit",20,10,None,""),("even",1/3600,"unit",20,40,None,""),("even",1/3600,"unit",20,100,None,""),
                              ("even",1/3600,"unit",50,100,None,""),("poisson",1/3600,"unit",50,100,None,""),("even",60,"unit",20,10,None,""),
                              ("even",1,"unit",20,10,scale(1000.0),"every weight 1,000"),("even",1,"unit",20,60,scale(1000.0),"every weight 1,000"),("even",1,"unit",20,60,scale(0.001),"every weight 0.001"),
                              ("even",1,"logn2",20,60,None,""),("int3",1,"third",20,60,None,"")]:
    rng = np.random.default_rng([len(ck), int(first * 3600), len(wk), hl, n0, len(note)])
    s, w, lv, y, (r, ql, qb) = make(ck, wk, hl, rng, post=post)
    # the truth's noise is r / w: undo the scale there so that only the fit sees it
    ref = run(s, y, w, hl, first, "ref"); lvB = lv[B:]
    rel = run(s, y, w, hl, first, "rel"); au = run(s, y, w, hl, first, "Au")
    aw = run(s, y, w, hl, first, "Au", load=(n0, "AW")); tt = run(s, y, w, hl, first, "Au", load=(n0, "T"))
    print(f"{ck:8s} {first:8.2g} {wk:8s} {hl:3d} {n0:4d} | {b3(rel, ref, lvB, n0):18s} | {b3(aw, ref, lvB, n0):18s} | {b3(tt, ref, lvB, n0):18s} | {b3(au, ref, lvB, n0):18s} | {np.abs(aw[n0] - rel[n0]).max():.1e}   {note}", flush=True)
