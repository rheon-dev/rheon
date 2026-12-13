"""P7: with half_life, diebold_mariano / clark_west / giacomini_white read a statistic only where
Kish's size n_eff = (sum w)^2 / sum w^2 >= min_samples and n_eff / (lags + 1) >= 4 (eval.py:4819-4835,
_eval_compare.py:442-444). With weights lam^age, n_eff rises to (1 + lam) / (1 - lam) and never
passes it, so some (half_life, min_samples, lags) calls are null on every row of any stream."""
import math

def n_eff(lam, n):
    w1 = (1 - lam**n) / (1 - lam)
    w2 = (1 - lam ** (2 * n)) / (1 - lam * lam)
    return w1 * w1 / w2

print("half_life  sup n_eff  first row live at min_samples=30, lags=0 | lags=4")
for h in (2, 5, 8, 10, 10.39, 10.5, 12, 20, 50, 100):
    lam = 0.5 ** (1 / h)
    sup = (1 + lam) / (1 - lam)
    def first(lags, ms=30):
        if sup < ms or sup / (lags + 1) < 4:
            return "never"
        n = 1
        while not (n_eff(lam, n) >= ms and n_eff(lam, n) / (lags + 1) >= 4):
            n += 1
            if n > 10_000_000:
                return "never (rounding)"
        return n
    print(f"{h:9}  {sup:9.2f}  {first(0)!s:>8} | {first(4)!s:>8}")
print("least half_life that can pass min_samples=30:", math.log(2) / math.log((30 + 1) / (30 - 1)))
print("v2.0.0's gate was n >= min_samples and n > 4 (lags + 1): row 30 at every half_life")
