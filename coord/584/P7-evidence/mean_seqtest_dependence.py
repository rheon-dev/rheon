"""P7: mean_seqtest's docstring says the test of E[d_t] is "valid under optional stopping at every
row" and names no condition. The betting e-process is a supermartingale only where each d_t has
conditional mean 0 given the rows before it. Here: mean-zero d, independent against AR(1) at 0.9
(two equally accurate specs whose errors persist), and against an h = 5 overlap (a look-ahead
target). The recursion is `_eval_compare.py:1037-1053` line for line (method="betting")."""
import math
import numpy as np

def betting_rejects(d, bound, alpha=0.05):
    thresh = math.log(2.0 / alpha)
    t = 0; s = 0.0; ss = 0.0; lp = 0.0; ln_ = 0.0
    for dv in d:
        dv = max(-bound, min(bound, dv))          # clip=True
        u = dv / bound
        mu_prev = s / t if t > 0 else 0.0
        var_prev = (ss / t - mu_prev * mu_prev) if t > 1 else 0.25
        denom = var_prev + mu_prev * mu_prev + 1e-12
        lam_pos = min(max(mu_prev / denom, 0.0), 0.5)
        lam_neg = min(max(-mu_prev / denom, 0.0), 0.5)
        lp += math.log1p(lam_pos * u)
        ln_ += math.log1p(-lam_neg * u)
        t += 1; s += u; ss += u * u
        if lp >= thresh or ln_ >= thresh:
            return True                            # reject_<t> true on some row
    return False

rng = np.random.default_rng(7)
n, reps = 5000, 400
def iid():
    return rng.standard_normal(n)
def ar(phi=0.9):
    e = rng.standard_normal(n) * math.sqrt(1 - phi * phi)
    x = np.empty(n); x[0] = rng.standard_normal()
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x
def overlap(h=5):
    e = rng.standard_normal(n + h)
    c = np.cumsum(e)
    return (c[h:] - c[:-h]) / math.sqrt(h)

for name, gen in (("independent", iid), ("AR(1) at 0.9", ar), ("h=5 overlap", overlap)):
    share = sum(betting_rejects(gen(), bound=6.0) for _ in range(reps)) / reps
    print(f"{name:14s}: reject_<t> true on some row of {n} on {share:.1%} of {reps} mean-zero streams (alpha=0.05)")
