import sys, numpy as np
sys.path.insert(0, "/Users/hgilde/rheon/.claude/coord/fable-holt-review/sim")
from level2 import *
print(__import__("level2").__doc__)
import os
FORMS = ("rel", "Au", "capmean", "held", "heldcap") if os.environ.get("NEWFORMS") else ("rel", "onestep", "Au", "Au_prev", "Au_stamp")
print(f"{'clock':8s} {'first':>8s} {'weights':8s} {'hl':>3s} | " + " | ".join(f"{f:25s}" for f in (("2.2.0", "A/u (author)", "mean on A/u, capped", "held", "held, capped") if os.environ.get("NEWFORMS") else ("2.2.0", "one step", "A/u (author)", "A/u of rows before", "A/u at a clock move"))) + " | never stopped / exact")
def heavy(at, v):
    def post(s, w): w[B + at] = v
    return post
def gap(at, g):
    def post(s, w): s[B + at] = g
    return post
def rate(at, f):
    def post(s, w): s[B + at:] *= f
    return post
def ramp(s, w):
    k = np.arange(len(s) - B); s[B:] *= (0.25 ** np.minimum(k / 400, 1.0))[:, None]
def tied_first(s, w): s[B + 1:B + 5] = 0.0
cases = [("even",1,"unit",20,None,""),("even",1/3600,"unit",20,None,""),("even",1/3600,"unit",50,None,""),("even",60,"unit",20,None,""),
         ("poisson",1,"unit",50,None,""),("poisson",1/3600,"unit",50,None,""),("bursty",1,"unit",20,None,""),("five",1/3600,"unit",50,None,""),("five",5,"unit",20,None,""),
         ("int3",1,"third",20,None,""),("int3",1/3600,"third",20,None,""),("int3",1,"logn1",20,None,""),
         ("even",1,"logn1",20,None,""),("even",1,"logn2",20,None,""),("poisson",1,"logn2",20,None,""),("even",1/3600,"logn2",20,None,""),
         ("even",1,"unit",20,heavy(0,100.0),"first row weight 100"),("even",1,"unit",20,heavy(0,0.01),"first row weight 0.01"),("even",1,"unit",20,heavy(4,100.0),"fifth row weight 100"),
         ("even",1/3600,"unit",20,heavy(0,100.0),"first row weight 100"),
         ("even",1,"unit",20,tied_first,"rows 2-5 at the first row's stamp"),("even",1/3600,"unit",20,tied_first,"rows 2-5 at the first row's stamp"),
         ("even",1,"unit",20,gap(30,200.0),"a gap of 10 half-lives before row 31"),("even",1/3600,"unit",20,gap(5,40.0),"a gap of 2 half-lives before row 6"),
         ("even",1,"unit",20,rate(100,0.1),"ten times the rows from row 101"),("even",1,"unit",20,ramp,"the rate rises fourfold over 400 rows"),
         ("even",1,"zero20",20,None,"a fifth of rows at weight 0")]
for ck, first, wk, hl, post, note in cases:
    rng = np.random.default_rng([len(ck), int(first * 3600), len(wk), hl, len(note)])
    s, w, lv, y, (r, ql, qb) = make(ck, wk, hl, rng, post=post)
    ref = run(s, y, w, hl, first, "ref"); kfp = exact(s, y, w, r, ql, qb); lvB = lv[B:]
    line = f"{ck:8s} {first:8.2g} {wk:8s} {hl:3d} | "
    line += " | ".join(f"{bands(run(s, y, w, hl, first, f), ref, lvB):25s}" for f in FORMS)
    print(line + " | " + bands(ref, kfp, lvB) + ("   " + note if note else ""), flush=True)
