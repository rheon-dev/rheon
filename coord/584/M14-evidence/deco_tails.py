"""M14: deco's level, the ratio of the EW means of A and V (the 2026-11-22
decision), against the EW mean of the self-normalised row estimate u read back
through its exact expectation, rho = g_n^{-1}(mean u). Rows standardised against
pre-row EW moments at the same half-life, level learning once Kish's n_e > 5, as
the model does. A numpy replica, not the Rust build."""
import numpy as np
from scipy import integrate, optimize, stats

def eu(n, rho):
    lam1 = 1 + (n - 1) * rho
    f = lambda b: lam1 * b / (lam1 * b + (1 - rho) * (1 - b)) * stats.beta.pdf(b, 0.5, (n - 1) / 2)
    return n / (n - 1) * integrate.quad(f, 0, 1, limit=400)[0] - 1 / (n - 1)

def g_inv_table(n):
    grid = np.linspace(-1 / (n - 1) + 1e-6, 1 - 1e-6, 400)
    return np.array([eu(n, r) for r in grid]), grid

def run(x, hl, table):
    T, n = x.shape
    lam = 0.5 ** (1 / hl)
    m = np.zeros(n); v = np.zeros(n); W = 0.0; q = 1.0
    sa = sv = su = sw = 0.0
    out_ratio = np.full(T, np.nan); out_inv = np.full(T, np.nan); out_u = np.full(T, np.nan)
    for t in range(T):
        if sw > 0:
            out_ratio[t] = sa / sv; out_u[t] = su / sw
        if W > 0 and np.all(v > 0):
            r = (x[t] - m) / np.sqrt(v)
            s1, s2 = r.sum(), (r * r).sum()
            A = (s1 * s1 - s2) / (n * (n - 1)); V = s2 / n
            if 5 * q < 1:
                sa = lam * sa + A; sv = lam * sv + V; su = lam * su + A / V; sw = lam * sw + 1
        Wn = lam * W + 1; b = 1 / Wn; a = lam * W / Wn
        q = a * a * q + b * b
        d = x[t] - m; m = m + b * d; v = (1 - b) * (v + b * d * d); W = Wn
    out_inv = np.interp(out_u, table[0], table[1])
    return out_ratio, out_inv, out_u

def streams(kind, T, n, rho, rng):
    f = rng.standard_normal(T)
    z = np.sqrt(rho) * f[:, None] + np.sqrt(1 - rho) * rng.standard_normal((T, n))
    if kind == "gaussian":
        return z
    if kind.startswith("t"):                       # multivariate t: one scale per row
        nu = float(kind[1:])
        s = np.sqrt(nu / rng.chisquare(nu, T))
        return z * s[:, None]
    if kind == "garch":                           # common volatility clustering: row scale an AR(1) in logs
        h = np.zeros(T)
        e = rng.standard_normal(T)
        for t in range(1, T): h[t] = 0.97 * h[t - 1] + 0.25 * e[t]
        return z * np.exp(h)[:, None]
    if kind == "spikes":                          # 0.5% of cells are a 15-sd print in one column
        hit = rng.random((T, n)) < 0.005
        return z + hit * 15.0 * rng.choice([-1.0, 1.0], size=(T, n))
    raise ValueError(kind)

rng = np.random.default_rng(584)
n, rho, hl, T, reps = 10, 0.5, 100, 6000, 30
table = g_inv_table(n)
print(f"n={n} series, true rho={rho}, half_life={hl}, rows 1000..{T} of {reps} streams")
print(f"{'rows':10s} {'ratio level: mean / rmse / worst':38s} {'g^-1(mean u): mean / rmse / worst':38s}")
for kind in ("gaussian", "t5", "t4", "t3", "garch", "spikes"):
    R, I = [], []
    for _ in range(reps):
        x = streams(kind, T, n, rho, rng)
        r, i, _ = run(x, hl, table)
        R.append(r[1000:]); I.append(i[1000:])
    R, I = np.concatenate(R), np.concatenate(I)
    row = lambda e: f"{e.mean():+.3f} / {np.sqrt(np.mean((e - rho) ** 2)):.3f} / {np.max(np.abs(e - rho)):.3f}"
    print(f"{kind:10s} {row(R):38s} {row(I):38s}")
