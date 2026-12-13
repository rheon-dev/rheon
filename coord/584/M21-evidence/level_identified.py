"""level_identified(p, n) = p*(n+1) >= 1 and (1-p)*(n+1) >= 1 (tdigest_model.rs:155) in f64,
for equal-weight rows (n whole): the first n at which p and its mirror 1-p are reported.
Exact rule: n >= ceil(1/min(p,1-p)) - 1, the same for p and 1-p."""
from fractions import Fraction
from decimal import Decimal
def ident(p, n): return p * (n + 1.0) >= 1.0 and (1.0 - p) * (n + 1.0) >= 1.0
def alt(p, n):   return p * (n + 1.0) >= 1.0 and p * (n + 1.0) <= n   # upper edge without forming 1 - p
def first(f, p):
    n = 0
    while not f(p, float(n)): n += 1
    return n
def exact(ptxt):
    p = Fraction(Decimal(ptxt)); m = min(p, 1 - p); n = 0
    while not (m * (n + 1) >= 1): n += 1
    return n
print("level    exact  code(p) code(1-p)  alt(p) alt(1-p)")
bad = 0
for ptxt in ["0.1","0.2","0.25","0.05","0.01","0.001","0.02","0.04","0.125","0.4","0.3","0.025","0.005","0.0001","0.002","0.008","0.0625","0.0005","0.004"]:
    lo = float(ptxt); hi = float(str(1 - Decimal(ptxt)))
    e = exact(ptxt); a, b = first(ident, lo), first(ident, hi); c, d = first(alt, lo), first(alt, hi)
    flag = "  <-- asymmetric" if a != b or a != e else ""
    bad += bool(flag)
    print(f"{ptxt:>7} {e:6d} {a:7d} {b:9d} {c:7d} {d:8d}{flag}")
