import math, sys
import numpy as np
from scipy import stats
sys.path.insert(0, sys.argv[1])
from clf_port import Tree, Obs, merit, entropy

print("== (a) every feature constant over the first grace period: root deactivated for good ==")
for k in (1, 2):
    rng = np.random.default_rng(0)
    t = Tree(k)                                  # the defaults
    for i in range(200):                         # warm-up rows: features filled with 0.0, labels mixed
        t.learn([0.0] * k, i % 2)
    for i in range(20000):                       # then a clean, perfectly separable signal
        x = rng.standard_normal(k); t.learn(list(x), int(x[0] > 0))
    print(f" k={k}: log={t.log[:3]} leaves={len(t.leaves)} root active={t.leaves[0].active}")
try:
    from river.tree import HoeffdingTreeClassifier
    rng = np.random.default_rng(0)
    r = HoeffdingTreeClassifier()                # river defaults (merit_preprune=True, max_share 0.99)
    for i in range(200): r.learn_one({0: 0.0}, i % 2)
    for i in range(20000):
        x = float(rng.standard_normal()); r.learn_one({0: x}, int(x > 0))
    print(" river 0.26.1, same stream, k=1: n_leaves =", r.n_leaves, "n_inactive =", r.n_inactive_leaves)
except Exception as e:
    print(" river check failed:", repr(e))

print("== (b) gini: the null split at merit 0.0 never competes; one noise feature splits at the first attempt ==")
for crit in ("info_gain", "gini"):
    rng = np.random.default_rng(1)
    t = Tree(1, crit=crit)
    for i in range(3000):
        t.learn([float(rng.standard_normal())], int(rng.integers(0, 2)))
    print(f" {crit}: first events {t.log[:2]} leaves={len(t.leaves)}")
print("  eps at n=200, R=1, delta=1e-7:", math.sqrt(math.log(1e7) / 400), "; least gini merit of any binary split: 0.5")

print("== (c) info_gain, one noise feature, the defaults: the tie-break splits on noise once eps < tau ==")
print("  eps < tau first at n >", math.log(1e7) / (2 * 0.05 ** 2))
for seed in range(3):
    rng = np.random.default_rng(seed)
    t = Tree(1)
    for i in range(30000):
        t.learn([float(rng.standard_normal())], int(rng.integers(0, 2)))
    print(f"  seed {seed}: leaves={len(t.leaves)} events={[(e[0], round(e[-1])) for e in t.log[:6]]}")

print("== (d) max_share_to_split=0.99 on a rare class: P(root permanently deactivated) ==")
def p_dead(p, grace=200, share=0.99, attempts=40):
    # exact by dynamic programming over attempts at n = grace, 2*grace, ...
    # state: number of positives so far; dead when 1 <= pos and (n-pos)/n > share; retry when pos == 0
    alive = {0: 1.0}; dead = 0.0; split_possible = 0.0
    for a in range(1, attempts + 1):
        n = a * grace; nxt = {}
        for pos, pr in alive.items():
            for add, q in enumerate(stats.binom.pmf(np.arange(0, 60), grace, p)):
                if q < 1e-15: continue
                nxt[pos + add] = nxt.get(pos + add, 0.0) + pr * q
        alive = {}
        for pos, pr in nxt.items():
            if pos == 0: alive[pos] = alive.get(pos, 0.0) + pr      # observed < 2: try again
            elif (n - pos) / n > share: dead += pr                  # deactivated for good
            else: split_possible += pr                              # reaches the split test (stop tracking)
    return dead, split_possible
for p in (0.001, 0.005, 0.01, 0.02):
    d, s = p_dead(p)
    print(f"  positive rate {p}: P(dead) = {d:.3f}, P(reaches a split test first) = {s:.3f}")
rng = np.random.default_rng(5); dead = 0
for rep in range(200):
    t = Tree(2, crit="hellinger")
    for i in range(1000):
        x = rng.standard_normal(2); y = int(x[0] > 2.576)      # 0.5% positives, perfectly separable on x0
        t.learn(list(x), y)
    dead += any(e[0] == "deactivated_max_share" and e[1] == 0 for e in t.log) and len(t.leaves) == 1
print(f"  port, 200 streams of a separable 0.5% class (hellinger, defaults): root dead in {dead}/200")

print("== (e) inherited counts in the parent entropy and in eps: a child is settled at its first attempt ==")
leafcounts = [9500.0 + 120.0, 500.0 + 80.0]     # inherited [9500, 500] (Gaussian estimate) + observed [120, 80]
tot = sum(leafcounts); eps = math.sqrt(math.log(1e7) / (2 * tot))
# observers hold only the 200 new rows; a feature that separates them fairly well:
left, right = [100.0, 20.0], [20.0, 60.0]
m_code = merit(leafcounts, left, right, 120.0, 80.0, "info_gain")
m_obs = merit([120.0, 80.0], left, right, 120.0, 80.0, "info_gain")
print(f"  eps (n = {tot:.0f}, inherited included) = {eps:.4f} < tau 0.05; eps on the 200 rows the merit is from = {math.sqrt(math.log(1e7)/400):.4f}")
print(f"  merit as coded (parent entropy of inherited+observed) = {m_code:.4f}; merit on the observers' own rows = {m_obs:.4f}")
print("  -> best < null (0.0) and eps < tau: 'null split won', leaf deactivated for good, on a feature worth", round(m_obs, 3), "bits")

print("== (f) hellinger: the merit's range ==")
print("  merit at a perfect split:", merit([50.0, 50.0], [50.0, 0.0], [0.0, 50.0], 50.0, 50.0, "hellinger"), "(sqrt 2); R used in eps: 1")
print("  delta at which R = sqrt(2) gives the eps the code computes at delta = 1e-7:", 10 ** (-7 / 2))
