"""X2 evidence: the numbers quoted in REVIEW-X2.md. Run from the repo root:
uv run --no-sync python -I .claude/coord/584/X2-evidence/numbers.py"""
import math
import numpy as np
from scipy import stats

print("== breaks.rs SCALE_ROWS = 10: z = v/s is t_nu, read as N(0,1)")
for kish in (3, 10, 14.45, 30, 100):
    nu = kish - 1.0
    var = nu / (nu - 2.0) if nu > 2 else float("inf")
    p196 = 2 * stats.t.sf(1.96, nu)
    p3 = 2 * stats.t.sf(3.0, nu)
    # a CUSUM of such z over its nominal sd: sd inflates by sqrt(var)
    cus = 2 * stats.norm.sf(1.96 / math.sqrt(var)) if math.isfinite(var) else float("nan")
    print(f"  Kish {kish:6.2f}: Var z = {var:.3f}; P(|z|>1.96) = {p196:.4f} (normal 0.0500); "
          f"P(|z|>3) = {p3:.5f} (normal 0.00270); a sum of them read at sd 1 passes 1.96 with p = {cus:.4f}")
# probability integral transform: exact N(0,1) at every nu
rng = np.random.default_rng(584)
for nu in (2, 9, 13.45):
    t = stats.t.rvs(nu, size=400_000, random_state=rng)
    z = stats.norm.isf(stats.t.sf(t, nu))
    print(f"  PIT at nu = {nu}: var {z.var():.4f}, P(|z|>1.96) = {(abs(z) > 1.96).mean():.4f}, kurt {stats.kurtosis(z):+.3f}")
# the half-life below which Kish's limit (1+lam)/(1-lam) never reaches 10
h = math.log(2) / math.log(11 / 9)
print(f"  unit weights: Kish limit < 10 for every half-life below {h:.3f} rows; at half-life 5 it is "
      f"{(1 + 0.5 ** 0.2) / (1 - 0.5 ** 0.2):.2f}")

print("== kmeans RADIUS_ROWS = 10: relative s.e. of a radius^2 that is a mean of R chi2_p / p")
for p in (1, 2, 10, 50):
    print(f"  p = {p:3d}: rel s.e. at 10 rows = {math.sqrt(2 / (p * 10)):.3f}; rows for 0.3 = {2 / (p * 0.09):.1f}")

print("== default min_weight = k (+1) in weight units")
for k, w in ((5, 1.0), (5, 100.0), (5, 0.01), (20, 1e6)):
    need = k + 1
    print(f"  k+1 = {need}, constant weight {w:g}: gate opens when the weight before the row reaches it, "
          f"after {math.ceil(need / w)} learned row(s); Kish size then {math.ceil(need / w)}")
print("  20 features, half-life 5 rows, unit weights: weight limit 1/(1-lam) = "
      f"{1 / (1 - 0.5 ** 0.2):.2f} < 21, so the default never opens; half-life 14: "
      f"{1 / (1 - 0.5 ** (1 / 14)):.2f}")

print("== robust WARM_ROWS = 3 rows a coefficient: least-squares fit's error inflation sqrt(1 + k/n)")
for k in (2, 10, 50):
    n = 3 * k
    print(f"  k = {k}: n = {n}, edf/n = {k / n:.3f}, inflation = {math.sqrt(1 + k / (n - k)):.3f} (ewridge's gate: sqrt(2) = 1.414 at n = 2k)")

print("== EDDM: 30 errors; relative s.e. of the s.d. of geometric distances ~ sqrt((kurt-1)/(4k))")
for p in (0.2, 0.01):
    # geometric(p): excess kurtosis 6 + p^2/(1-p)
    kurt = 9 + p * p / (1 - p)
    for kk in (30, 100):
        print(f"  error rate {p}: rel s.e. of s' at {kk} distances = {math.sqrt((kurt - 1) / (4 * kk)):.3f}")

print("== ADWIN: grace_period 10, min_window_length 5 (river's): the cut's bound at the smallest split")
for delta in (0.002,):
    for width in (11, 32, 64):
        d = math.log(2 * math.log(width) / delta)
        l = 5
        n0 = n1 = width / 2
        m = 1 / (n0 - l + 1) + 1 / (n1 - l + 1)
        for var in (0.25,):
            eps = math.sqrt(2 * m * var * d) + 2 / 3 * d * m * 1.0
            print(f"  width {width}: eps = {eps:.3f} on values in [0,1] (range 1), var {var}")

print("== dependence default bin_warm_rows = max(62.5 B, 5 Bx By): expected count in the lightest cell")
for B in (4, 16, 64):
    w = max(math.ceil(62.5 * B), 5 * B * B)
    print(f"  {B}x{B} bins: {w} rows; under independence each cell expects {w / B / B:.2f}; "
          f"under rho = 0.9 Gaussian margins the corner cell (first x-bin, last y-bin) expects "
          f"{w * float(stats.multivariate_normal([0,0],[[1,-0.9],[-0.9,1]]).cdf([stats.norm.ppf(1/B), stats.norm.ppf(1/B)])):.4f}")

print("== huber bin refit: 30 rows a bin of the widest feature, equal-count bins")
for B in (16, 64):
    n = max(500, 30 * B)
    print(f"  {B} bins: {n} rows, {n / B:.1f} a bin; P(a bin holds < 10 of them) = {stats.binom.cdf(9, n, 1 / B):.4f}")

print("== check(): KISH_PER_COEF = 10; s.e. of ln VIF_j ~ sqrt(2 R2... ) -> F test of R_j^2")
for k in (5, 20):
    n = 10 * (k + 1)
    # VIF 30 <=> R2 = 1 - 1/30; under R2_true = 0 the F stat (R2/(k-1))/((1-R2)/(n-k))
    r2 = 1 - 1 / 30
    F = (r2 / (k - 1)) / ((1 - r2) / (n - k))
    print(f"  k = {k}, n_kish = {n}: VIF 30 has F({k-1},{n-k}) = {F:.0f}; the same VIF at n = k + 2: "
          f"F = {(r2 / (k - 1)) / ((1 - r2) / 2):.1f}, p = {stats.f.sf((r2 / (k - 1)) / ((1 - r2) / 2), k - 1, 2):.3f}")
