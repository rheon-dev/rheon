"""replica.py's recursion with decay (row clock, half-life h) and the proposed term's
variance in three forms. mode:
  "built"  s = y - mu
  "q"      y_eff = y - (1/2) mu min(q, 1/16),          q = x'(lam G + P)^-1 x
  "rho"    y_eff = y - (1/2) mu min(rho v, 1/16),      v = q - sum_i P_i a_i^2 (a = (lam G + P)^-1 x),
           rho = (decayed sum of squared decay weights)/(decayed sum of weights), 1 without decay
The start is the adaptive commit of replica.py without decay; under decay a penalized
decayed-weights fit of the first `start` rows (many half-lives before any cut read here)."""
import numpy as np
import replica as rp

R = 1.0
CAP = 1.0 / 16.0


def wfit(X, y, v, pen):
    b = np.zeros(X.shape[1]); b[0] = np.log((v * y).sum() / v.sum())
    for _ in range(200):
        mu = np.exp(X @ b)
        g = X.T @ (v * (y - mu)) - pen * b
        H = (X * (v * mu)[:, None]).T @ X + np.diag(pen)
        d = np.linalg.solve(H, g)
        b = b + d
        if np.max(np.abs(d)) < 1e-13:
            break
    return b


def run(streams, cuts, half_life=np.inf, mode="built", start=512):
    S = len(streams); n = len(streams[0][1]); k = streams[0][0].shape[1]
    X = np.stack([s[0] for s in streams]); Y = np.stack([s[1] for s in streams])
    lam = 1.0 if np.isinf(half_life) else 0.5 ** (1.0 / half_life)
    G = np.zeros((S, k, k)); B = np.zeros((S, k)); n0 = np.zeros(S, dtype=int)
    # running mean squares, n_eff and the squared-weights sum, as learn_scales has them
    msq_path = np.zeros((S, n, k - 1)); neff_path = np.zeros(n); d2_path = np.zeros(n)
    msq = np.zeros((S, k - 1)); neff = 0.0; d2 = 0.0
    for t in range(n):
        tot = lam * neff + 1.0
        msq = msq + (1.0 / tot) * (X[:, t, 1:] ** 2 - msq)
        neff = tot; d2 = lam * lam * d2 + 1.0
        msq_path[:, t] = msq; neff_path[t] = neff; d2_path[t] = d2
    for i in range(S):
        if np.isinf(half_life):
            n0[i], G[i], B[i] = rp.commit_state(X[i], Y[i])
        else:
            n0[i] = start
            v = lam ** (start - 1 - np.arange(start))
            pen = np.concatenate([[0.0], R * (v[:, None] * X[i, :start, 1:] ** 2).sum(0) / v.sum()])
            B[i] = wfit(X[i, :start], Y[i, :start], v, pen)
            mu = np.exp(X[i, :start] @ B[i])
            G[i] = (X[i, :start] * (v * mu)[:, None]).T @ X[i, :start]
    out = np.zeros((S, len(cuts), k)); eye0 = np.zeros((k, k)); eye0[0, 0] = 1.0; I = np.eye(k)
    for t in range(int(n0.min()), n):
        act = t >= n0
        x = X[:, t]; y = Y[:, t]
        Gd = G * lam
        pen_b = np.concatenate([np.zeros((S, 1)), R * msq_path[:, t - 1]], axis=1)
        pen_a = np.concatenate([np.zeros((S, 1)), R * msq_path[:, t]], axis=1)
        Pa = np.einsum("si,ij->sij", pen_a, I)
        H = R * R / (R + np.maximum(Gd[:, 0, 0], 0.0))
        Bn = B - rp.solve3(Gd + Pa + H[:, None, None] * eye0, (pen_a - pen_b) * B)
        eta = np.einsum("si,si->s", x, Bn); mu = np.exp(eta)
        a = rp.solve3(Gd + Pa, x)
        q = np.einsum("si,si->s", x, a)
        if mode == "built":
            yeff = y
        elif mode == "q":
            yeff = y - 0.5 * mu * np.minimum(q, CAP)
        else:
            rho = (lam * lam * d2_path[t - 1]) / (lam * neff_path[t - 1])
            v = np.clip(rho * (q - (pen_a * a * a).sum(axis=1)), 0.0, CAP)
            yeff = y - 0.5 * mu * v
        Gn = Gd + mu[:, None, None] * np.einsum("si,sj->sij", x, x)
        Ax = rp.solve3(Gn + Pa, x)
        qp = np.einsum("si,si->s", x, Ax)
        delta = (yeff - mu) * qp
        up = yeff > mu
        if up.any():
            qq = q[up]; ee = eta[up]; yy = yeff[up]
            dd = np.minimum(np.log(yy) - ee, qq * (yy - mu[up]))
            for _ in range(60):
                dd = dd - (dd - qq * (yy - np.exp(ee + dd))) / (1.0 + qq * np.exp(ee + dd))
            delta[up] = dd
        Bn = Bn + (delta / qp)[:, None] * Ax
        G = np.where(act[:, None, None], Gn, np.where((t < n0)[:, None, None], G, Gd))
        B = np.where(act[:, None], Bn, B)
        if (t + 1) in cuts:
            out[:, cuts.index(t + 1)] = B
    return out, n0
