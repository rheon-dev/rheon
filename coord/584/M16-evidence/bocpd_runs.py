"""Replica of bocpd's diagonal NIG recursion (Adams & MacKay Alg. 1 as bocpd.rs
has it: prior from the first d+2 rows, kappa0=1, nu0=3, hazard_rows=250,
prune_below=1e-6, max_run=10_000) on a stationary N(0,1) stream, to count the
live runs against the run cap: 8*(3+3d) bytes a run under diag, default cap
262,144 bytes (bocpd/extras.rs run_bytes, run_cap)."""
import sys
import numpy as np
from scipy.special import gammaln, logsumexp

def run(d, rows, seed, hazard=250.0, prune_below=1e-6, max_run=10_000):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((rows, d))
    warm = d + 2
    mu0 = X[:warm].mean(0)
    psi0 = X[:warm].var(0, ddof=1)
    k0, nu0 = 1.0, 3.0
    lnH, ln1H = np.log(1 / hazard), np.log1p(-1 / hazard)
    ln_n = np.zeros(1); n = np.zeros(1); mean = np.zeros((1, d)); m2 = np.zeros((1, d))
    joint = np.zeros(1)
    per_run = 8 * (3 + 3 * d)
    cap_runs = 262_144 // per_run
    first_over = None
    out = {}
    for t in range(rows):
        x = X[t]
        kn = k0 + n; nun = nu0 + n
        dm = mean - mu0
        psin = psi0 + m2 + (k0 * n / kn)[:, None] * dm * dm
        var = psin * ((kn + 1) / (nun * kn))[:, None]
        mun = mu0 + (n / kn)[:, None] * dm
        z2 = (x - mun) ** 2 / var
        lp = (d * (gammaln((nun + 1) / 2) - gammaln(nun / 2))
              - 0.5 * np.log(nun[:, None] * np.pi * var).sum(1)
              - 0.5 * (nun + 1) * np.log1p(z2 / nun[:, None]).sum(1))
        base = joint + lp
        new = np.concatenate([[logsumexp(base + lnH)], base + ln1H])
        # the row would take the state to len(new) runs before the prune;
        # the model's exact check counts the runs after prune and fold.
        # learn: empty run at the front, the row into every other run
        n_new = n + 1.0
        dev = x - mean
        m2 = m2 + (n / n_new)[:, None] * dev * dev
        mean = mean + dev / n_new[:, None]
        n = n_new
        ln_n = ln_n + 1.0
        n = np.concatenate([[0.0], n]); ln_n = np.concatenate([[0.0], ln_n])
        mean = np.vstack([np.zeros((1, d)), mean]); m2 = np.vstack([np.zeros((1, d)), m2])
        joint = new
        zt = logsumexp(joint)
        keep = (joint - zt) >= np.log(prune_below)
        keep[0] = True
        joint, n, ln_n, mean, m2 = joint[keep], n[keep], ln_n[keep], mean[keep], m2[keep]
        capl = max_run - 1
        tail = ln_n >= capl
        if tail.any():
            kept = int((~tail).sum())
            mass = logsumexp(joint[kept:])
            h = kept + int(np.argmax(joint[kept:]))
            s = capl / ln_n[h]
            joint = np.concatenate([joint[:kept], [mass]])
            n = np.concatenate([n[:kept], [n[h] * s]]); ln_n = np.concatenate([ln_n[:kept], [capl]])
            mean = np.vstack([mean[:kept], mean[h:h + 1]]); m2 = np.vstack([m2[:kept], m2[h:h + 1] * s])
        runs = len(joint)
        if first_over is None and runs > cap_runs:
            first_over = t + 1
        if (t + 1) in (1000, 2000, 3000, 5000, 6000, 8000, 10000, 15000, 20000):
            out[t + 1] = runs
    return per_run, cap_runs, first_over, out

for d, rows in ((1, 20000), (2, 8000), (3, 6000), (5, 4000), (10, 3000)):
    for seed in (1, 2, 3):
        per_run, cap_runs, first_over, out = run(d, rows, seed)
        print(f"d={d} seed={seed}: {per_run} bytes a run, cap {cap_runs} runs; "
              f"first row past the cap: {first_over}; runs held at rows {out}")
        sys.stdout.flush()
