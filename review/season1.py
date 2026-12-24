import sys
sys.path.insert(0, "/Users/hgilde/rheon/.claude/coord/fable-holt-review/sim")
from season import *
print("seasons 1 / 2-3 / 4-10 / 11-40 after the start; columns " + ", ".join(FORMS))
for hs in (3.0, 10.0):
    for case, per, wn in [("even", 1, "unit"), ("even", 1, "logn1"), ("even", 1, "x1000"), ("even", 1, "x0.001"), ("even", 3, "unit"), ("even", 3, "logn1"),
                          ("even", 12, "unit"), ("even", 12, "logn1"), ("stamps", 3, "unit"), ("poisson", 3, "unit"), ("poisson", 1, "logn1")]:
        o = run(case, per, wn, hs)
        print(f"{case:8s} {per:2d} {wn:7s} hs {hs:4.0f} | " + line(o["all"]), flush=True)
