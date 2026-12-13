# A row lag counts learned rows: a row the stream skips (a null in any feature of the spec)
# is not in the lag buffer, so "ar@1" pairs a row with the last learned one, whatever its distance.
# AR(1) at 0.6, the spec's other column null on half the rows at random.
import numpy as np
rng = np.random.default_rng(584)
n, phi = 200_000, 0.6
e = rng.standard_normal(n); ar = np.zeros(n)
for t in range(1, n): ar[t] = phi * ar[t - 1] + e[t]
other_null = rng.random(n) < 0.5
kept = ar[~other_null]                       # the rows the stream learns
print("lag-1 autocorrelation of every row:", round(np.corrcoef(ar[1:], ar[:-1])[0, 1], 4))
print("of the learned rows, each paired with the learned row before:", round(np.corrcoef(kept[1:], kept[:-1])[0, 1], 4))
print("expected (1-q) phi / (1 - q phi):", round(0.5 * phi / (1 - 0.5 * phi), 4))
both = ~other_null[1:] & ~other_null[:-1]    # pairs of adjacent rows, both with a value
print("of adjacent rows where both are present (pandas shift, statsmodels missing='conservative'):", round(np.corrcoef(ar[1:][both], ar[:-1][both])[0, 1], 4))
