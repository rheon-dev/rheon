"""M20 evidence: a line-by-line Python port of the split path of
crates/rheon-core/src/hoeffding_tree_classifier.rs (+ observer.rs) at 3d174eac1:
GaussianObs::update/var/cdf, best_candidate, split_merit, attempt_split (null split,
max_share_to_split, permanent deactivation). No memory cap, majority prediction only.
It is a port, read from the source, not the built library."""
import math

class Obs:
    __slots__ = ("n", "mean", "s", "min", "max")
    def __init__(self): self.n = 0.0; self.mean = 0.0; self.s = 0.0; self.min = 0.0; self.max = 0.0
    def update(self, x, w):
        if self.n == 0.0: self.min = x; self.max = x
        else:
            if x < self.min: self.min = x
            if x > self.max: self.max = x
        m_old = self.mean; n = self.n + w; self.n = n
        self.mean = m_old + (w / n) * (x - m_old)
        c = w * (x - m_old) * (x - self.mean)
        if c > 0.0: self.s += c
    def var(self):
        if self.n > 1.0:
            v = self.s / (self.n - 1.0)
            return v if v > 0.0 else 0.0
        return 0.0
    def cdf(self, x):
        sd = math.sqrt(self.var())
        return 0.5 * (1.0 + math.erf((x - self.mean) / sd / math.sqrt(2.0))) if sd > 0.0 else 0.0

def entropy(c):
    e = 0.0; t = 0.0
    for v in c:
        if v > 0.0: e -= v * math.log2(v); t += v
    return 0.0 if t == 0.0 else (e + t * math.log2(t)) / t

def gini_imp(c):
    t = sum(c)
    if t == 0.0: return 1.0
    return 1.0 - sum((v / t) ** 2 for v in c)

def merit(counts, left, right, lw, rw, crit):
    tot = lw + rw
    if tot <= 0.0: return 0.0
    if crit == "info_gain": return entropy(counts) - (lw * entropy(left) + rw * entropy(right)) / tot
    if crit == "gini": return 1.0 - (lw * gini_imp(left) + rw * gini_imp(right)) / tot
    tn = left[0] + right[0]; tp = left[1] + right[1]
    if tn <= 0.0 or tp <= 0.0: return 0.0
    a = math.sqrt(left[0] / tn) - math.sqrt(left[1] / tp); b = math.sqrt(right[0] / tn) - math.sqrt(right[1] / tp)
    return math.sqrt(a * a + b * b)

class Leaf:
    def __init__(self, depth, counts):
        self.counts = counts; self.obs = None; self.depth = depth; self.last = sum(counts); self.active = True

class Tree:
    def __init__(self, k, nc=2, grace=200.0, delta=1e-7, tau=0.05, crit="info_gain", n_splits=10,
                 min_branch_fraction=0.01, max_share=0.99, preprune=True):
        self.k = k; self.nc = nc; self.grace = grace; self.delta = delta; self.tau = tau; self.crit = crit
        self.n_splits = n_splits; self.mbf = min_branch_fraction; self.max_share = max_share; self.preprune = preprune
        self.leaves = [Leaf(0, [0.0] * nc)]; self.branches = []; self.root = ("L", 0); self.log = []
    def best_candidate(self, leaf, f):
        nc = self.nc; obs = leaf.obs[f * nc:(f + 1) * nc]
        lo = math.inf; hi = -math.inf
        for o in obs:
            if o.n > 0.0:
                lo = min(lo, o.min); hi = max(hi, o.max)
        if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo: return None
        bin_size = (hi - lo) / (self.n_splits + 1); best = None
        for i in range(1, self.n_splits + 1):
            t = lo + bin_size * i; left = [0.0] * nc; right = [0.0] * nc
            for ci, o in enumerate(obs):
                wt = o.n
                if wt == 0.0: continue
                if t < o.min: right[ci] = wt
                elif t >= o.max: left[ci] = wt
                else:
                    lw_c = o.cdf(t) * wt; left[ci] = lw_c; right[ci] = wt - lw_c
            lw = sum(left); rw = sum(right); tot = lw + rw
            if tot <= 0.0 or lw / tot <= self.mbf or rw / tot <= self.mbf: continue
            m = merit(leaf.counts, left, right, lw, rw, self.crit)
            if math.isfinite(m) and (best is None or m > best[0]): best = (m, f, t, left, right)
        return best
    def attempt_split(self, li, parent, went_right):
        leaf = self.leaves[li]; nc = self.nc; tot = sum(leaf.counts)
        if tot <= 0.0: return False
        maj = max(leaf.counts); observed = sum(1 for v in leaf.counts if v > 0.0)
        if observed < 2: return False
        if maj / tot > self.max_share:
            leaf.active = False; leaf.obs = None; self.log.append(("deactivated_max_share", li, tot)); return False
        sugg = []
        if self.preprune: sugg.append((0.0, None))
        for f in range(self.k):
            if leaf.obs is not None and any(o.n > 0.0 for o in leaf.obs[f * nc:(f + 1) * nc]):
                c = self.best_candidate(leaf, f)
                sugg.append((c[0], c) if c is not None else (-math.inf, None))
        sugg.sort(key=lambda s: s[0])   # stable, like sort_by(total_cmp)
        if len(sugg) < 2: should = len(sugg) > 0
        else:
            best_m = sugg[-1][0]; second_m = sugg[-2][0]
            rng = 1.0 if self.crit == "gini" else math.log2(max(observed, 2))
            eps = math.sqrt(rng * rng * math.log(1.0 / self.delta) / (2.0 * tot))
            should = (best_m - second_m) > eps or eps < self.tau
        if not should: return False
        best = sugg.pop()[1]
        if best is None:
            leaf.active = False; leaf.obs = None; self.log.append(("deactivated_null_won", li, tot)); return False
        m, f, t, left, right = best
        nd = leaf.depth + 1; ri = len(self.leaves)
        self.leaves[li] = Leaf(nd, left); self.leaves.append(Leaf(nd, right))
        bid = len(self.branches); self.branches.append([f, t, ("L", li), ("L", ri)])
        if parent is None: self.root = ("B", bid)
        elif went_right: self.branches[parent][3] = ("B", bid)
        else: self.branches[parent][2] = ("B", bid)
        self.log.append(("split", f, t, m, tot)); return True
    def learn(self, x, c, w=1.0):
        node = self.root; parent = None; went_right = False
        while node[0] == "B":
            f, t, le, ri = self.branches[node[1]]; parent = node[1]
            if x[f] <= t: node = le; went_right = False
            else: node = ri; went_right = True
        li = node[1]; leaf = self.leaves[li]
        leaf.counts[c] += w
        if leaf.active:
            if leaf.obs is None: leaf.obs = [Obs() for _ in range(self.k * self.nc)]
            for f in range(self.k): leaf.obs[f * self.nc + c].update(x[f], w)
        if leaf.active and (sum(leaf.counts) - leaf.last) >= self.grace and not self.attempt_split(li, parent, went_right):
            self.leaves[li].last = sum(self.leaves[li].counts)
