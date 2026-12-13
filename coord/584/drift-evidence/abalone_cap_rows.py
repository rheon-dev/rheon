"""How many abalone rows would the cap bind on: q = lr_n (1 + |z|^2) > 1, lr_n = 0.5 / sqrt(1 + n),
z standardized at the whole set's moments (an approximation of the running scaler's)."""
import numpy as np
text = open("/Users/hgilde/dev/polars-online/.cache/benchmarks/libsvm-regression-abalone").read()
rows = [l.split() for l in text.splitlines() if l.strip()]
x = np.zeros((len(rows), 8))
for i, r in enumerate(rows):
    for item in r[1:]:
        j, v = item.split(":"); x[i, int(j) - 1] = float(v)
z = (x - x.mean(0)) / x.std(0)
w = 1 + (z ** 2).sum(1)
print("1 + |z|^2: mean %.2f median %.2f p90 %.1f p99 %.1f max %.1f" % (w.mean(), np.median(w), np.quantile(w, .9), np.quantile(w, .99), w.max()))
ev = np.linalg.eigvalsh(np.corrcoef(x.T)); print("correlation eigenvalues", ev.round(4))
for s in (0, 3, 9):
    order = np.random.default_rng(s).permutation(len(w)); ww = w[order]
    out = []
    for p in range(4):
        n = p * len(w) + np.arange(len(w)); q = 0.5 * ww / np.sqrt(1 + n)
        out.append((int((q > 1).sum()), int((q > 2).sum()), float(q.max())))
    print("order", s, "rows with q>1, q>2, largest q by pass:", out, " first row with q<=1:", int(np.argmax(0.5 * ww / np.sqrt(1 + np.arange(len(w))) <= 1)))
