"""B1f acceptance: every case of the canonical grid on the built wheel, 20 seeds."""
import sys, pickle
from multiprocessing import Pool
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np
import test_second_opinion_glm_canonical as t
import ledger

def one(arg):
    name, seed, cap = arg
    return arg, t.gap(name, seed, cap)

if __name__ == "__main__":
    jobs = [(n, s, None) for n in t.CASES for s in range(20)] + [("first_y_huge", s, t.CAP_512) for s in range(20)] + [("rare_category_near_0", 16, None)]
    with Pool(4) as p:
        res = dict(p.map(one, jobs))
    pickle.dump(res, open("/Users/hgilde/dev/polars-online/.claude/coord/584/b1f/accept.pkl", "wb"))
    for name in list(t.CASES) + ["cap512"]:
        cap = t.CAP_512 if name == "cap512" else None
        nm = "first_y_huge" if name == "cap512" else name
        a = np.array([res[(nm, s, cap)] for s in range(20)])
        w, p95, _ = ledger.summarize(a[:, 0], 0.0)
        dw, dp, _ = ledger.summarize(a[:, 3], 0.0)
        print(f"{name:24s} gap worst {w:.3f} p95 {p95:.3f} median {np.median(a[:,0]):.3f} | drift median {np.median(a[:,3]):.3f} worst {dw:.3f} p95 {dp:.3f} | unpredicted worst {int(a[:,1].max())} nulls {int(a[:,2].max())}")
    print("essential rare 16:", res[("rare_category_near_0", 16, None)])
