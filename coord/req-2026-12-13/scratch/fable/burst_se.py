"""Fable scratch: SE of the log ratio of two decayed Poisson counts read at a fixed time T.
Compares the research's sqrt(1/(2 lf) + 1/(2 ls)) with the form that keeps the covariance,
and with the plug-in from sums of squared weights (Kish), at a stationary T and at a short T."""
import numpy as np
rng = np.random.default_rng(3)
ln2 = np.log(2)
def run(r, hf, hs, T, reps=20000):
    af, as_ = ln2 / hf, ln2 / hs
    lf = np.empty(reps); ls = np.empty(reps); v = np.empty(reps)
    for i in range(reps):
        n = rng.poisson(r * T)
        age = rng.uniform(0, T, n)          # ages of events before the read at T
        wf, ws = np.exp(-af * age), np.exp(-as_ * age)
        Sf, Ss = wf.sum(), ws.sum()
        lf[i], ls[i] = Sf, Ss
        # plug-in variance of log(Sf/Ss): sums of squared weights and the cross sum
        v[i] = (wf**2).sum() / Sf**2 + (ws**2).sum() / Ss**2 - 2 * (wf * ws).sum() / (Sf * Ss) if n else np.nan
    ok = (lf > 0) & (ls > 0)
    emp = np.std(np.log(lf[ok] / ls[ok]))
    research = np.sqrt(1 / (2 * lf[ok].mean()) + 1 / (2 * ls[ok].mean()))
    rho = hs / hf
    nf = r / af
    exact_stationary = (rho - 1) / np.sqrt(2 * nf * rho * (rho + 1))
    print(f"r={r} hf={hf} hs={hs} T={T}: E lf={lf.mean():.2f} E ls={ls.mean():.2f} | sd log ratio: empirical {emp:.4f}"
          f" | research {research:.4f} ({research/emp:.2f}x) | with covariance, stationary {exact_stationary:.4f} ({exact_stationary/emp:.2f}x)"
          f" | plug-in (median) {np.sqrt(np.nanmedian(v[ok])):.4f} ({np.sqrt(np.nanmedian(v[ok]))/emp:.2f}x)")
    # single decayed count: rel sd vs 1/sqrt(2 lambda) and vs Kish
    print(f"      one count, fast: rel sd empirical {lf.std()/lf.mean():.4f}, 1/sqrt(2 lambda) {1/np.sqrt(2*lf.mean()):.4f}")
for hf, hs in ((10, 20), (10, 40), (10, 100), (10, 1000)):
    run(5.0, hf, hs, T=20 * hs)
print("short stretch (T = one fast half-life):")
run(5.0, 10, 100, T=10)
run(5.0, 10, 100, T=2)
