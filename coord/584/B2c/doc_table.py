"""B2c: the monitor docstring's size table and power at the table's critical value (port)."""
import numpy as np
exec(open("/Users/hgilde/dev/polars-online/.claude/coord/584/B2c/size_check.py").read().split('if __name__')[0])

def rows_of(rng, N, T, rho, kind, jump=None, at=0.5):
    a = rng.standard_normal((N, T)); e = rng.standard_normal((N, T))
    r = np.full(T, rho)
    if jump is not None:
        r[int(at * T):] = jump
    x = a; y = r * a + np.sqrt(1 - r ** 2) * e
    if kind == "t5":
        g = np.sqrt(rng.chisquare(5, (N, T)) / 5); x = x / g; y = y / g
    if kind == "double":
        x = x.copy(); y = y.copy(); x[:, T // 2:] *= 2; y[:, T // 2:] *= 2
    return x, y

def xi_d(x, y):
    dx = x - x.mean(1, keepdims=True); dy = y - y.mean(1, keepdims=True)
    u = dx / np.sqrt((dx * dx).mean(1, keepdims=True)); v = dy / np.sqrt((dy * dy).mean(1, keepdims=True))
    r = (u * v).mean(1)
    return u * v - 0.5 * r[:, None] * (u * u + v * v), u * u - v * v

def share(T, rho, kind, jump=None, N=10000, at=0.5):
    rng = np.random.default_rng(31 + T)
    g = max(int(np.floor(np.log(T))), 1)
    c = crit(T, g, 0.05)
    x, y = rows_of(rng, N, T, rho, kind, jump, at)
    xi, d = xi_d(x, y)
    q = bartlett_stat(xi, g); rq = bartlett_stat(d, g)
    return np.mean((q > c) & ~(rq > c))

for name, rho, kind in (("gauss 0", 0.0, "g"), ("gauss 0.6", 0.6, "g"), ("gauss 0.9", 0.9, "g"),
                        ("t5 0.9", 0.9, "t5"), ("double 0.6", 0.6, "double")):
    print(name, [round(share(T, rho, kind), 3) for T in (8, 20, 50, 100, 200, 1000)], flush=True)
for a, b in ((0.5, 0.7), (0.9, 0.7), (0.0, 0.3)):
    print("power", a, b, [round(share(T, a, "g", b, 4000), 2) for T in (100, 200, 500)], flush=True)
print("power ends 0->0.8 T=500 at 0.1/0.9:", round(share(500, 0.0, "g", 0.8, 4000, 0.05), 2), round(share(500, 0.0, "g", 0.8, 4000, 0.95), 2))
