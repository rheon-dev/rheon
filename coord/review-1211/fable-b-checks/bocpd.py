# REG-01: Adams-MacKay BOCPD, 1-d normal-inverse-gamma, prior from the first 9 rows (a numpy model of bocpd.rs's "diag").
# mode "fixed": one prior mean for life.  mode "birth": a run born after row t takes the mixture's posterior mean at t.
import numpy as np, sys
from scipy.special import gammaln
def bocpd(x, kappa0, mode, hazard=250.0, warm=9, prune=1e-6):
    T = len(x); H = 1.0 / hazard
    mu0 = x[:warm].mean(); S = x[:warm].var(ddof=1)
    a0 = 1.5; b0 = S * (a0 - 1.0)
    # runs: arrays over run index (0 = newest)
    n = np.array([0.0]); mu = np.array([mu0]); kap = np.array([kappa0]); al = np.array([a0]); be = np.array([b0])
    m0 = np.array([mu0])                      # each run's prior mean
    logj = np.array([0.0])
    run_mode = np.zeros(T, int); pch = np.zeros(T); nruns = np.zeros(T, int)
    for t in range(T):
        xt = x[t]
        sc2 = be * (kap + 1.0) / (al * kap); nu = 2.0 * al
        lp = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi * sc2) - (nu + 1) / 2 * np.log1p((xt - mu) ** 2 / (nu * sc2))
        grow = logj + lp + np.log1p(-H)
        cp = np.logaddexp.reduce(logj + lp) + np.log(H)
        # posterior update of each run with xt
        be_n = be + 0.5 * kap * (xt - mu) ** 2 / (kap + 1.0)
        mu_n = (kap * mu + xt) / (kap + 1.0)
        kap_n = kap + 1.0; al_n = al + 0.5; n_n = n + 1.0
        post = np.exp(grow - np.logaddexp.reduce(grow))
        level = (post * mu_n).sum()            # the mixture's posterior mean after row t (pre-change runs only)
        birth = level if mode == "birth" else mu0
        logj = np.concatenate([[cp], grow]); n = np.concatenate([[0.0], n_n]); mu = np.concatenate([[birth], mu_n])
        kap = np.concatenate([[kappa0], kap_n]); al = np.concatenate([[a0], al_n]); be = np.concatenate([[b0], be_n])
        norm = np.logaddexp.reduce(logj); p = np.exp(logj - norm)
        keep = p > prune; keep[0] = True
        logj, n, mu, kap, al, be = logj[keep] - norm, n[keep], mu[keep], kap[keep], al[keep], be[keep]
        p = p[keep]
        run_mode[t] = int(n[np.argmax(p)]); pch[t] = p[n <= 1].sum(); nruns[t] = len(p)
    return run_mode, pch, nruns
def stairs(kappa0, mode, reps, rng, step=5.0, every=200, nsteps=12):
    dated = np.zeros(nsteps)
    for _ in range(reps):
        T = every * (nsteps + 1)
        x = rng.standard_normal(T) + step * (np.arange(T) // every)
        rm, pch, _ = bocpd(x, kappa0, mode)
        for s in range(1, nsteps + 1):
            t0 = s * every
            tt = np.arange(t0 + 1, t0 + 50)
            start = tt - rm[tt]                     # the dated start of the current run
            dated[s - 1] += np.any(np.abs(start - t0) <= 2)
    return dated / reps
def quiet(kappa0, mode, reps, rng, T=3000):
    restarts = 0; pc = 0; rows = 0
    for _ in range(reps):
        x = rng.standard_normal(T)
        rm, pch, nr = bocpd(x, kappa0, mode)
        d = np.diff(rm[50:])
        restarts += (d < -10).sum(); pc += (pch[50:] > 0.5).sum(); rows += T - 50
    return 1000 * restarts / rows, 1000 * pc / rows
def single(kappa0, mode, reps, rng, L, shift=4.0):
    hit = 0
    for _ in range(reps):
        x = rng.standard_normal(700); x[20:] += L; x[320:] += shift
        rm, pch, _ = bocpd(x, kappa0, mode)
        tt = np.arange(321, 420); hit += np.any(np.abs((tt - rm[tt]) - 320) <= 2)
    return hit / reps
if __name__ == "__main__":
    reps = int(sys.argv[1])
    for k0, mode in [(1.0, "fixed"), (0.01, "fixed"), (1e-4, "fixed"), (1.0, "birth"), (0.1, "birth"), (0.01, "birth"), (1e-4, "birth")]:
        rng = np.random.default_rng(5)
        st = stairs(k0, mode, reps, rng)
        q = quiet(k0, mode, max(reps // 2, 4), rng)
        sg = [single(k0, mode, reps, rng, L) for L in (0, 10, 30, 100, 1000)]
        sm = [single(k0, mode, reps, rng, 0.0, shift=s) for s in (1.0, 2.0)]
        print(f"kappa0 {k0:g} {mode:5s}: stairs " + " ".join(f"{v:.2f}" for v in st) + f" | quiet restarts/1000 {q[0]:.2f}, p_change>0.5 rows/1000 {q[1]:.2f} | 4sd shift at L=0,10,30,100,1000: " + " ".join(f"{v:.2f}" for v in sg) + " | 1sd, 2sd shift at L=0: " + " ".join(f"{v:.2f}" for v in sm), flush=True)
