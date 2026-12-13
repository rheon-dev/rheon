# Python port of crates/rheon-core/src/dist_fit/trusted.rs (3d174eac1), for review experiments.
import numpy as np, itertools
CHI2_95 = [3.841458820694124, 5.991464547107979, 7.814727903251178, 9.487729036781154]
TRUST_RADIUS2 = 0.2

def solve_free(m, b, free):
    idx = [i for i, f in enumerate(free) if f]
    x = np.zeros(len(b))
    if not idx:
        return x
    try:
        sol = np.linalg.solve(m[np.ix_(idx, idx)], b[idx])
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(sol)):
        return None
    x[idx] = sol
    return x

class Trusted:
    def __init__(self, theta, radius2=TRUST_RADIUS2, radius_fn=None):
        n = len(theta)
        self.anchor = np.array(theta, float); self.g = np.zeros(n); self.c = np.zeros((n, n)); self.w = 0.0
        self.radius2 = radius2; self.radius_fn = radius_fn; self.reanchors = 0
    def decay(self, lam):
        self.g *= lam; self.c *= lam; self.w *= lam
    def restart(self, theta):
        self.anchor = np.array(theta, float); self.g[:] = 0; self.c[:] = 0; self.w = 0.0; self.reanchors += 1
    def take(self, d, w, score, curv, theta, info, moved=None, info_anchor_fn=None):
        if moved is None:
            cd = self.c @ d
        else:
            i_new, i_old = moved
            c_before = self.c.copy()
            self.c = self.c + (i_new - i_old)
            cd = 0.5 * ((c_before + self.c) @ d)
        self.g = self.g + w * score - cd
        self.c = self.c + w * curv
        self.w += w
        da = theta - self.anchor
        if self.radius_fn is not None:
            r2 = self.radius_fn(theta, self.anchor, info)
        else:
            r2 = da @ info @ da
        if not (r2 <= self.radius2):
            self.restart(theta); return True
        return False

def box_step(g_t, w_t, info, w_sum, theta, lo, hi):
    n = len(theta)
    m = info * w_sum
    g = g_t * (w_sum / w_t)
    def allowed(k, s):
        if s == 0: return lo[k] < hi[k]
        if s == 1: return np.isfinite(lo[k])
        return np.isfinite(hi[k]) and lo[k] < hi[k]
    def step(states):
        free = [s == 0 for s in states]
        if not any(free): return None
        shift = np.array([0.0 if s == 0 else (lo[k] - theta[k] if s == 1 else hi[k] - theta[k]) for k, s in enumerate(states)])
        rhs = g - m @ shift
        x = solve_free(m, rhs, free)
        if x is None: return None
        d = x + shift
        for k in range(n):
            if free[k] and not (lo[k] <= theta[k] + d[k] <= hi[k]): return None
        return free, shift, d
    gain = lambda d: 2.0 * g @ d - d @ m @ d
    open_ = [0 if allowed(k, 0) else 1 for k in range(n)]
    r = step(open_)
    if r is not None:
        return r[0], r[1], gain(r[2])
    best = None
    for states in itertools.product(range(3), repeat=n):
        if any(not allowed(k, states[k]) for k in range(n)): continue
        r = step(states)
        if r is not None:
            v = gain(r[2])
            if best is None or v > best[2]: best = (r[0], r[1], v)
    return best

def stat_in(g_t, w_t, info, w_sum, theta, lo, hi):
    """(statistic, p) of converged_in; None if no step."""
    r = box_step(g_t, w_t, info, w_sum, theta, lo, hi)
    if r is None: return None
    free, shift, stat = r
    return stat, sum(free)

def converged_in(g_t, w_t, info, w_sum, w2, theta, lo, hi):
    if not (w_sum > 0) or w_t < 0.5 * w_sum: return False
    r = stat_in(g_t, w_t, info, w_sum, theta, lo, hi)
    if r is None: return False
    stat, p = r
    return not (np.isnan(stat) or stat > w2 / w_sum * CHI2_95[p - 1])

def exact_stat(G, info, w_sum, theta, lo, hi):
    """box decrement from the exact whole-sample score G (sum of omega*g) -> (stat, p)."""
    return stat_in(G, w_sum, info, w_sum, theta, lo, hi)
