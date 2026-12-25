"""Rule D raises the loss of a leaf whose rows have two scores; rule E does not. Exact to 40 digits."""
from mpmath import mp, mpf, exp, log, tanh
mp.dps = 40
rows = [(mpf("1.8"), 0, mpf("0.6")), (mpf(0), 1, mpf("0.4"))]  # margin, share of class 0, weight
loss = lambda s: sum(w * (log(1 + exp(m + s)) - y * (m + s)) for m, y, w in rows)
g = H = D = E = 0
for m, y, w in rows:
    p = 1 / (1 + exp(-m)); h = p * (1 - p); c = tanh(m / 2) / (2 * m) if m else mpf(1) / 4
    g += w * (p - y); H += w * h; away = m <= 0  # the step is down, and from 0 any step leads away
    D += w * (h if away else 2 * c); E += w * (h if away else c)
print("gradient", float(g), "mean h", float(H), "| before", float(loss(0)))
for name, d in (("D", H if H >= D / 2 else D), ("E", H if H >= E else 2 * E - H)):
    print(name, "both trees step", float(g / d), "| after", float(loss(-2 * g / d)))
