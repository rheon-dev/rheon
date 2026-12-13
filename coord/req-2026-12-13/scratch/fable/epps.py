"""Fable scratch: entity regressed on a last-observed anchor's increment over the entity's own
inter-tick interval. Is the loading unbiased ("avoids Epps")? True beta = 1.5.
Anchor A is a Brownian motion seen at Poisson ticks (rate ra); entity y = beta*A + own BM, seen at
Poisson ticks (rate re). da_i = carried anchor at t_i minus carried anchor at t_{i-1}."""
import numpy as np
rng = np.random.default_rng(11)
beta, T = 1.5, 200_000.0
def run(ra, re):
    ta = np.sort(rng.uniform(0, T, rng.poisson(ra * T)))
    te = np.sort(rng.uniform(0, T, rng.poisson(re * T)))
    # exact BM values at the union of times
    tu = np.unique(np.concatenate([ta, te]))
    A = np.cumsum(rng.normal(0, np.sqrt(np.diff(tu, prepend=0.0))))
    E = np.cumsum(rng.normal(0, np.sqrt(np.diff(tu, prepend=0.0))))
    Aat = dict(zip(tu, A)); 
    ia = np.searchsorted(tu, ta); ie = np.searchsorted(tu, te)
    y = beta * A[ie] + E[ie]
    # last observed anchor at each entity tick, and its age
    j = np.searchsorted(ta, te, side="right") - 1
    ok = j >= 0
    te2, y2, j2 = te[ok], y[ok], j[ok]
    carried = A[ia][j2]; age = te2 - ta[j2]
    dy, da, dt = np.diff(y2), np.diff(carried), np.diff(te2)
    b_plain = (da @ dy) / (da @ da)
    # age gate: keep rows whose anchor age is under a fraction of the entity's own step
    keep = (age[1:] < 0.1 * dt) & (age[:-1] < 0.1 * dt)
    b_gate = (da[keep] @ dy[keep]) / (da[keep] @ da[keep])
    # Dimson: add the next interval's anchor increment (the stale part shows up there); sum the two
    X = np.column_stack([da[:-1], da[1:]]); b2 = np.linalg.lstsq(X, dy[:-1], rcond=None)[0]
    # Hayashi-Yoshida pairing: anchor increment from the last tick at or before t_{i-1} to the first at or after t_i
    jn = np.minimum(np.searchsorted(ta, te2, side="left"), len(ta) - 1)
    da_hy = A[ia][jn][1:] - carried[:-1]
    # HY covariance over the anchor's own realized variance
    rv_a = np.sum(np.diff(A[ia]) ** 2); b_hy = (da_hy @ dy) / rv_a * (ta[-1] - ta[0]) / (te2[-1] - te2[0])
    print(f"anchor rate/entity rate {ra/re:6.1f}: beta_hat/beta  plain {b_plain/beta:.3f}  (ra/(ra+re) = {ra/(ra+re):.3f})"
          f" | age gate 0.1 of the step {b_gate/beta:.3f} (kept {keep.mean():.0%})"
          f" | with the next step's anchor increment, coefficients summed {b2.sum()/beta:.3f}"
          f" | Hayashi-Yoshida / anchor RV {b_hy/beta:.3f}")
for ra, re in ((100.0, 1.0), (10.0, 1.0), (3.0, 1.0), (1.0, 1.0), (0.3, 1.0)):
    run(ra, re)
