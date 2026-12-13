"""M20 evidence: under the memory cap, a classifier leaf the cap manager reactivates is
deactivated for good on its first learned row. Port of the cap path of
hoeffding_tree_classifier.rs at 3d174eac1 (clf_struct_bytes, clf_obs_reserve, may_grow,
enforce_cap, recheck cadence) on top of clf_port.Tree. A port read from the source."""
import math, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import clf_port
from clf_port import Tree, Leaf

def struct_bytes(nc, L, B): return 40 + 8 * nc + 20 * B + (27 + 8 * nc) * L
def obs_reserve(k, nc): return 40 * k * nc

class CappedTree(Tree):
    def __init__(self, k, cap, **kw):
        super().__init__(k, **kw); self.cap = cap; self.rows = 0
        self.reactivated_at = {}      # leaf -> rows_learned when the cap manager reactivated it
        self.killed_after_reactivation = []
    def promise(self, lf): return sum(lf.counts) - max(lf.counts)
    def enforce_cap(self):
        sb = struct_bytes(self.nc, len(self.leaves), len(self.branches))
        max_active = max(self.cap - sb, 0) // obs_reserve(self.k, self.nc)
        elig = [i for i, l in enumerate(self.leaves) if l.active or getattr(l, "capped", False)]
        elig.sort(key=lambda i: self.promise(self.leaves[i]))
        cutoff = max(len(elig) - max_active, 0)
        for i in elig[:cutoff]:
            lf = self.leaves[i]
            if lf.active: lf.active = False; lf.capped = True; lf.obs = None
        for i in elig[cutoff:]:
            lf = self.leaves[i]
            if getattr(lf, "capped", False):
                lf.active = True; lf.capped = False; lf.obs = None
                self.reactivated_at[i] = self.rows
    def attempt_split(self, li, parent, went_right):
        if struct_bytes(self.nc, len(self.leaves) + 1, len(self.branches) + 1) > self.cap:
            # may_grow is tested after the decision in the source; emulate by deciding first
            pass
        n_before = len(self.log)
        was_react = li in self.reactivated_at
        obs_w = sum(o.n for o in self.leaves[li].obs) / self.k if self.leaves[li].obs else 0.0
        ok = super().attempt_split(li, parent, went_right)
        if len(self.log) > n_before and self.log[-1][0] == "deactivated_null_won" and was_react:
            self.killed_after_reactivation.append((li, self.rows - self.reactivated_at[li], obs_w, sum(self.leaves[li].counts)))
        if was_react: del self.reactivated_at[li]
        if ok: self.enforce_cap()
        return ok
    def learn(self, x, c, w=1.0):
        self.rows += 1
        gp = math.ceil(self.grace)
        if self.rows % gp == 0 and any(getattr(l, "capped", False) for l in self.leaves):
            active = max(sum(1 for l in self.leaves if l.active), 1)
            if self.rows % (gp * active) == 0: self.enforce_cap()
        super().learn(x, c, w)

# the Rust unit test's own capped stream shape (k = 5, 2 classes, cap 1500, grace 30, tau 0.1)
for seed in range(3):
    rng = np.random.default_rng(seed)
    t = CappedTree(5, 1500, grace=30.0, tau=0.1)
    for i in range(20000):
        x = rng.uniform(-1, 1, 5)
        y = int((x[0] > 0) ^ (x[1] > 0) ^ (x[2] > 0.2))
        t.learn(list(x), y)
    n_react = sum(1 for e in t.killed_after_reactivation)
    dead = sum(1 for l in t.leaves if not l.active and not getattr(l, "capped", False))
    capped = sum(1 for l in t.leaves if getattr(l, "capped", False))
    active = sum(1 for l in t.leaves if l.active)
    print(f"seed {seed}: leaves={len(t.leaves)} active={active} capped={capped} dead for good={dead}; "
          f"reactivated leaves killed at their first attempt: {n_react}; "
          f"(leaf, rows since reactivation, observer weight at the kill, leaf weight) first 4: {t.killed_after_reactivation[:4]}")
