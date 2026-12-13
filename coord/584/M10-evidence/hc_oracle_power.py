import numpy as np, statsmodels.api as sm
def frame(seed, n=3000, k=3):
    rng = np.random.default_rng(10_512 + seed)
    x = rng.normal(size=(n, k)); beta = np.linspace(1.5, -0.8, k)
    sigma = 0.4 + 0.8 * np.abs(x[:, 0]) + 0.3 * x[:, 1] ** 2
    return x, 0.5 + x @ beta + sigma * rng.normal(size=n)
worst = 0
for seed in range(50):
    x, y = frame(seed); X = sm.add_constant(x)
    b = {t: sm.OLS(y, X).fit(cov_type=t).bse for t in ("HC0", "HC1", "HC2", "HC3")}
    worst = max(worst, float(np.max(np.abs(b["HC3"] - b["HC0"]) / b["HC0"])))
print("statsmodels, the test's 50 frames: the largest relative gap between HC3 and HC0 standard errors:", worst)
