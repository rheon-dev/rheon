"""Two checks on the replica.
(a) The docs: 'the refit commits only with every leverage at most 1/16, so a cap of 1 binds only on a
    target about 17 or more times its mean ... calm data never meets the cap'. Count the calm rows after
    the default commit whose own Fisher step moves eta by more than 1, and the largest y/mu among them.
(b) The plateau rule (n_kish grew by at most 15% over a doubling) with no decay and heavy-tailed weights."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from glm_replica import Glm, working

def calm(fam, b, feat, N, seed, weights=None):
    rng = np.random.default_rng(seed)
    k = len(b)
    Z = rng.standard_normal((N, k - 1)) if feat == "normal" else rng.standard_t(3, (N, k - 1)) / np.sqrt(3)
    X = np.column_stack([np.ones(N), Z])
    mu = np.exp(X @ b)
    y = rng.poisson(mu).astype(float) if fam == "poisson" else rng.gamma(2.0, mu / 2.0)
    m = Glm(fam, k)
    past, ratios, after = 0, [], 0
    for i in range(N):
        w = 1.0 if weights is None else weights[i]
        if m.done:
            after += 1
            e = X[i] @ m.b
            mu_i, W, z, ec = working(fam, e, y[i])
            c = w * W
            G = m.G + c * np.outer(X[i], X[i])
            d = np.linalg.solve(G + np.eye(k), c * (z - ec) * X[i])
            if abs(X[i] @ d) > 1:
                past += 1
                ratios.append(y[i] / mu_i)
        m.step(X[i], y[i], w)
    return m.commit_row, m.commit_why, past, after, ratios, getattr(m, "last", {})

print("(a) calm streams, default spec, 4000 rows, 20 seeds: rows after the commit whose own step passes 1")
for fam, b, feat in [("poisson", [0.5, 0.3, -0.2], "normal"), ("poisson", [0.5, 0.3, -0.2], "t3"),
                     ("poisson", [-3.0, 0.3, -0.2], "normal"), ("poisson", [-3.0, 0.3, -0.2], "t3"),
                     ("gamma", [0.5, 0.3, -0.2], "t3")]:
    tot, n_after, rs, whys, rows = 0, 0, [], [], []
    for s in range(20):
        r, why, past, after, ratios, _ = calm(fam, np.array(b), feat, 4000, s)
        tot += past; n_after += after; rs += ratios; whys.append(why); rows.append(r)
    print(f"  {fam:8s} intercept {b[0]:5.1f} features {feat:6s} commits at {sorted(set(rows))} by {sorted(set(whys))}: "
          f"{tot} rows of {n_after} step past 1; their y/mu: " + (f"min {min(rs):.1f} median {np.median(rs):.1f}" if rs else "-"))

print("(b) no decay, weights lognormal(sigma): the row the default commits at, why, and h_max there (k = 3, Poisson)")
for sigma in (0.0, 1.0, 1.5, 2.0, 2.5):
    rows, whys, hm = [], [], []
    for s in range(40):
        rng = np.random.default_rng(1000 + s)
        w = np.exp(sigma * rng.standard_normal(4000))
        r, why, _, _, _, last = calm("poisson", np.array([0.5, 0.3, -0.2]), "normal", 4000, s, w)
        rows.append(r); whys.append(why); hm.append(last.get("hmax", np.nan))
    pl = [h for h, y in zip(hm, whys) if y == "plateau"]
    print(f"  sigma {sigma}: commit median {int(np.median(rows))} min {min(rows)}; by plateau on {whys.count('plateau')} of 40 seeds"
          + (f", h_max at those commits median {np.median(pl):.2f} max {max(pl):.2f}" if pl else ""))
