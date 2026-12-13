"""river 0.26.1 on E1 with the leaf varied (mc / nb / nba), plus Brier, confidence,
tree sizes and leveraging bagging's resets. Usage: river_q5.py <n_seeds> <workers>"""
import json, math, sys
from concurrent.futures import ProcessPoolExecutor
from river import ensemble, tree

MASK = (1 << 64) - 1
class SplitMix64:
    def __init__(self, seed): self.s = seed & MASK
    def next_u64(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & MASK
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)
    def next_u01(self): return (self.next_u64() >> 11) / float(1 << 53)

def base(leaf): return tree.HoeffdingTreeClassifier(grace_period=50, delta=1e-4, leaf_prediction=leaf)
def make(name, leaf, seed):
    if name == "bagging": return ensemble.BaggingClassifier(model=base(leaf), n_models=10, seed=seed)
    if name == "lev_bag": return ensemble.LeveragingBaggingClassifier(model=base(leaf), n_models=10, w=6, seed=seed)
    if name == "adaboost": return ensemble.AdaBoostClassifier(model=base(leaf), n_models=10, seed=seed)
    if name == "bole": return ensemble.BOLEClassifier(model=base(leaf), n_models=10, seed=seed)
    return base(leaf)

def run(args):
    name, leaf, seed = args
    rng = SplitMix64(618_001 + seed)
    m = make(name, leaf, seed)
    c = ll = br = cf = 0.0
    for i in range(2000):
        x = [rng.next_u01() * 2.0 - 1.0 for _ in range(4)]
        y = int(x[0] * x[1] + 0.6 * x[2] - 0.3 * x[3] > 0.0)
        if rng.next_u01() < 0.05: y = 1 - y
        xd = dict(enumerate(x))
        if i >= 500:
            p = m.predict_proba_one(xd)
            pred = max(p, key=p.get) if p else 0
            py = p.get(y)
            py = 0.5 if py is None or not math.isfinite(py) else min(max(py, 1e-15), 1 - 1e-15)
            c += pred == y; ll += -math.log(py); br += 2 * (1 - py) ** 2; cf += max(py, 1 - py)
        m.learn_one(xd, y)
    leaves = (sum(t.n_leaves for t in m) / 10) if name != "single" else m.n_leaves
    drifts = getattr(m, "n_detected_changes", 0)
    return name, leaf, seed, c / 1500, ll / 1500, br / 1500, cf / 1500, leaves, drifts

if __name__ == "__main__":
    n, workers = int(sys.argv[1]), int(sys.argv[2])
    names = sys.argv[3].split(",") if len(sys.argv) > 3 else ["single", "bagging", "lev_bag", "adaboost", "bole"]
    jobs = [(nm, lf, s) for nm in names for lf in ("mc", "nb", "nba") for s in range(n)]
    with ProcessPoolExecutor(workers) as ex: out = list(ex.map(run, jobs))
    per = {}
    for r in out: per.setdefault((r[0], r[1]), []).append(r[2:])
    for (nm, lf), v in per.items():
        k = len(v); mean = lambda j: sum(r[j] for r in v) / k
        mu = mean(2); se = math.sqrt(sum((r[2] - mu) ** 2 for r in v) / (k - 1) / k)
        print(f"river {nm:9s} leaf={lf:3s} acc={mean(1):.4f} ll={mu:.4f} (se {se:.4f}) brier={mean(3):.4f} conf={mean(4):.4f} leaves={mean(5):.1f} drifts={mean(6):.2f}", flush=True)
        print("#lls river", nm, lf, " ".join(f"{r[2]:.5f}" for r in sorted(v)))
