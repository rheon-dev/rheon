import numpy as np
rng = np.random.default_rng(3)
n, lag = 300, 2
x = 50 + np.cumsum(rng.standard_normal(n)); y = -30 + 0.5 * x + np.cumsum(rng.standard_normal(n))
present = rng.random(n) > 0.15; present[0] = True
breaks = {120, 200}                      # ring cleared before these rows
rx, ry = x[0], y[0]
W = 0.0
C = dict(xx=0.0, yy=0.0, xy=0.0, yx=0.0); bx = by = ax = ayx = wx = ay = wy = axy = 0.0
mx = my = 0.0
ring = []                                # rows since last break: (x, y or None)
rows = []                                # (i, x_lag or None, y_lag or None) for the target's rows
for i in range(n):
    if i in breaks: ring = []
    if present[i]:
        Wn = W + 1; a, b = W / Wn, 1 / Wn
        back = ring[-lag] if len(ring) >= lag else None
        dx, dy = x[i] - rx, y[i] - ry
        for k in C: C[k] *= a
        bx *= a; by *= a; ax *= a; ayx *= a; wx *= a; ay *= a; wy *= a; axy *= a
        if back is not None:
            xl, yl = back
            C["xx"] += b * dx * (xl - rx); bx += b * (xl - rx)
            C["yx"] += b * dy * (xl - rx)
            ax += b * dx; ayx += b * dy; wx += b
            if yl is not None:
                C["yy"] += b * dy * (yl - ry); by += b * (yl - ry)
                C["xy"] += b * dx * (yl - ry)
                ay += b * dy; wy += b; axy += b * dx
        rows.append((i, None if back is None else back[0], None if back is None else back[1]))
        mx = a * mx + b * x[i]; my = a * my + b * y[i]; W = Wn
    ring.append((x[i], y[i] if present[i] else None))
ex, ey = mx - rx, my - ry
new = dict(xx=C["xx"] - ex * bx + ex * (ex * wx - ax), yy=C["yy"] - ey * by + ey * (ey * wy - ay),
           xy=C["xy"] - ex * by + ey * (ex * wy - axy), yx=C["yx"] - ey * bx + ex * (ey * wx - ayx))
old = dict(xx=C["xx"] - ex * bx, yy=C["yy"] - ey * by, xy=C["xy"] - ex * by, yx=C["yx"] - ey * bx)
N = len(rows)
d = dict(xx=sum((x[i] - mx) * (xl - mx) for i, xl, yl in rows if xl is not None) / N,
         yy=sum((y[i] - my) * (yl - my) for i, xl, yl in rows if yl is not None) / N,
         xy=sum((x[i] - mx) * (yl - my) for i, xl, yl in rows if yl is not None) / N,
         yx=sum((y[i] - my) * (xl - mx) for i, xl, yl in rows if xl is not None) / N)
for k in C: print(k, "definition %.6f new %.6f old %.6f" % (d[k], new[k], old[k]))
