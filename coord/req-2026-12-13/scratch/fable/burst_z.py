"""Fable scratch: false-alarm rate of two burst statistics on a steady Poisson stream, by expected
events per fast half-life. z_plug = ln(rate_f/rate_s)/se, se from sums of squared weights;
z_null = (S_f - r_s M_f) / sqrt(r_s * V_f), the fast count against what the slow rate predicts."""
import numpy as np
rng = np.random.default_rng(5)
ln2 = np.log(2)
def run(nf, rho=10.0, reps=200000):
    hf = 1.0; hs = rho * hf; af, as_ = ln2 / hf, ln2 / hs
    r = nf * af                     # expected fast decayed count = r/af = nf
    T = 30 * hs
    Mf, Ms = (1 - np.exp(-af * T)) / af, (1 - np.exp(-as_ * T)) / as_
    Vf = (1 - np.exp(-2 * af * T)) / (2 * af)
    zp = np.full(reps, np.nan); zn = np.full(reps, np.nan)
    n = rng.poisson(r * T, reps)
    for i in range(reps):
        age = rng.uniform(0, T, n[i])
        wf, ws = np.exp(-af * age), np.exp(-as_ * age)
        Sf, Ss = wf.sum(), ws.sum()
        if Ss > 0:
            rs = Ss / Ms
            # null variance of S_f - r_s M_f, keeping the slow sum's noise and the covariance
            var0 = rs * (Vf + (Mf / Ms) ** 2 * (1 - np.exp(-2 * as_ * T)) / (2 * as_) - 2 * (Mf / Ms) * (1 - np.exp(-(af + as_) * T)) / (af + as_))
            zn[i] = (Sf - rs * Mf) / np.sqrt(var0)
            if Sf > 0:
                v = (wf**2).sum() / Sf**2 + (ws**2).sum() / Ss**2 - 2 * (wf * ws).sum() / (Sf * Ss)
                if v > 0: zp[i] = np.log((Sf / Mf) / rs) / np.sqrt(v)
    f = lambda z, c: np.nanmean(z > c)
    g = lambda z, c: np.nanmean(z < -c)
    print(f"events per fast half-life {nf:5.1f}: plug-in  P(z>3) {f(zp,3):.5f} P(z<-3) {g(zp,3):.5f} sd {np.nanstd(zp):.2f} |"
          f" against the slow rate  P(z>3) {f(zn,3):.5f} P(z<-3) {g(zn,3):.5f} sd {np.nanstd(zn):.2f}   (normal: 0.00135)")
for nf in (0.3, 1.0, 3.0, 10.0, 30.0):
    run(nf, reps=40000)
