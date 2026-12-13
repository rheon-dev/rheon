"""Replica of bocpd's known-variance emission (bocpd/extras.rs
log_predictive_known_var, known_var_mean_at) with the prior the default
warm-up sets (bocpd.rs DataPrior::of over warm_rows = 2 rows: mu0 = their mean,
tau0^2 = their sample variance, floored at 2^-52 max(mean^2, 1)), hazard_rows =
250, prune_below = 1e-6. A level shift of 5 sigma at row 300 of 600.
Against tau0^2 = s^2 / kappa0 at kappa0 = 1 (the normal-inverse-gamma prior's
conditional at the known variance), same mu0."""
import numpy as np
from scipy.special import logsumexp

def bocpd_kv(x, mu0, tau2, s2, hazard=250.0, pb=1e-6):
    lnH, ln1H = np.log(1 / hazard), np.log1p(-1 / hazard)
    n = np.zeros(1); mean = np.zeros(1); ln = np.zeros(1); joint = np.zeros(1)
    run_mode, pred = [], []
    for xt in x:
        denom = s2 + n * tau2
        pv = tau2 * s2 / denom + s2
        m = np.where(n == 0, mu0, mu0 + (n * tau2 / denom) * (mean - mu0))
        lp = -0.5 * (np.log(2 * np.pi * pv) + (xt - m) ** 2 / pv)
        pre = np.exp(joint - logsumexp(joint))
        k = int(np.argmax(pre)); run_mode.append(ln[k]); pred.append(float(pre @ m))
        base = joint + lp
        joint = np.concatenate([[logsumexp(base + lnH)], base + ln1H])
        mean = np.concatenate([[0.0], mean + (xt - mean) / (n + 1)])
        n = np.concatenate([[0.0], n + 1]); ln = np.concatenate([[0.0], ln + 1])
        keep = joint - logsumexp(joint) >= np.log(pb); keep[0] = True
        joint, n, mean, ln = joint[keep], n[keep], mean[keep], ln[keep]
    return np.array(run_mode), np.array(pred)

def warm_prior(x):
    m = x[:2].mean(); v = x[:2].var(ddof=1)
    if not v > 0: v = 2.0 ** -52 * max(m * m, 1.0)
    return m, v

def show(name, x, s2=1.0):
    mu0, tau2 = warm_prior(x)
    for label, t2 in (("warm-up's tau0^2", tau2), ("tau0^2 = s^2/kappa0", s2)):
        rm, pred = bocpd_kv(x, mu0, t2, s2)
        found = next((i for i in range(300, len(x)) if rm[i] < i - 290), None)
        print(f"{name}: {label} = {t2:.3g}: run_mode at rows 299/320/400/599 = "
              f"{rm[299]:.0f}/{rm[320]:.0f}/{rm[400]:.0f}/{rm[599]:.0f}; pred at 299/320/400/599 = "
              f"{pred[299]:.2f}/{pred[320]:.2f}/{pred[400]:.2f}/{pred[599]:.2f}; "
              f"first row whose run_mode dates the run to the break: {found}")

rng = np.random.default_rng(7)
base = np.concatenate([rng.normal(10, 1, 300), rng.normal(15, 1, 300)])
# (a) the first two rows equal, as on rounded data (prices in ticks, counts)
a = base.copy(); a[:2] = 10.0
show("first two rows equal", a)
# (b) the first two rows 0.03 sigma apart
b = base.copy(); b[:2] = [10.0, 10.03]
show("first two rows 0.03 apart", b)
# (c) the first two rows 0.3 sigma apart
c = base.copy(); c[:2] = [10.0, 10.3]
show("first two rows 0.3 apart", c)
# (d) as drawn
show("first two rows as drawn (%.2f apart)" % abs(base[0] - base[1]), base)
# how often: tau0^2 / s^2 is chi-square(1)
from scipy.stats import chi2
for q in (0.001, 0.01, 0.1):
    print(f"P(tau0^2 < {q} s^2) = {chi2.cdf(q, 1):.3f}")
# rounded data: N(10,1) rounded to integers, P(first two equal)
r = np.round(np.random.default_rng(1).normal(10, 1, (200000, 2)))
print("P(first two rows equal | N(10,1) rounded to integers) =", float((r[:, 0] == r[:, 1]).mean()))
