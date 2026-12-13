# ewm_moments' se_<term> is sqrt(r_2 E[IF^2]) (independent rows). On an AR(1) stream the
# rows are not independent: compare it with the estimate's own spread over replications.
import numpy as np
rng = np.random.default_rng(584)
phi, n, reps = 0.6, 4000, 600
r1s, ses, means, mses = [], [], [], []
for _ in range(reps):
    e = rng.standard_normal(n + 200); x = np.zeros(n + 200)
    for t in range(1, n + 200): x[t] = phi * x[t - 1] + e[t]
    x = x[200:]
    a, b = x[1:], x[:-1]
    d1, d2 = a - a.mean(), b - b.mean()
    s1, s2 = np.sqrt((d1**2).mean()), np.sqrt((d2**2).mean())
    rho = (d1 * d2).mean() / (s1 * s2)
    IF = d1 * d2 / (s1 * s2) - rho - 0.5 * rho * (d1**2 / s1**2 - 1) - 0.5 * rho * (d2**2 / s2**2 - 1)
    r1s.append(rho); ses.append(np.sqrt((IF**2).mean() / len(a)))
    means.append(x.mean()); mses.append(np.sqrt(x.var() / n))
print(f"lag-1 autocorrelation: spread over replications {np.std(r1s):.5f}, mean se_<term> {np.mean(ses):.5f}, ratio {np.std(r1s)/np.mean(ses):.2f}")
print(f"mean: spread {np.std(means):.5f}, mean se {np.mean(mses):.5f}, ratio {np.std(means)/np.mean(mses):.2f}")
print("Bartlett for r1 of an AR(1):", np.sqrt((1 - phi**2) / n), " mean's:", np.sqrt((1 + phi) / (1 - phi)))
