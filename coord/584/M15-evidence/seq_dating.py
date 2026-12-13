"""sequential_since_change (W&G Eq. 8 over prefix correlations) vs the influence-sum argmax.
Port of sequential_stats + sequential_since_change at 3d174eac1; one pair, boundary_gamma 0 and 0.45-free (crit at gamma 0)."""
import numpy as np
from seq_size import q0, bartlett_sd

def cycle(rng, m, K, r0, r1, kstar):
    n = m + K
    a = rng.standard_normal(n); e = rng.standard_normal(n)
    rho = np.where(np.arange(n) < m + kstar, r0, r1)
    x, y = a, rho * a + np.sqrt(1 - rho**2) * e
    hx, hy = x[:m], y[:m]
    u = (hx - hx.mean()) / hx.std(); v = (hy - hy.mean()) / hy.std()
    rh = (u * v).mean()
    xi = u * v - 0.5 * rh * (u * u + v * v)
    sd = bartlett_sd(xi[None, :], max(int(np.log(m)), 1))[0]
    mx, my = x[m:], y[m:]
    k = np.arange(1, K + 1)
    cx, cy = np.cumsum(mx), np.cumsum(my)
    saa = np.cumsum(mx * mx) - cx * cx / k; sbb = np.cumsum(my * my) - cy * cy / k
    sab = np.cumsum(mx * my) - cx * cy / k
    with np.errstate(all="ignore"):
        rk = np.clip(sab / np.sqrt(saa * sbb), -1, 1)
        b = (k - 3.0) / (m - 3.0)
        V = (k - 3.0) / np.sqrt(m - 3.0) * np.abs(np.arctanh(rk) - np.arctanh(rh)) * (1 - rh * rh) / sd / (1 + b)
    V[:3] = -1
    T = (K - 3) / (m - 3)
    crit = np.sqrt(T / (1 + T)) * q0(0.95)
    hit = np.nonzero(V > crit)[0]
    if len(hit) == 0:
        return None
    tau = hit[0] + 1                      # the flag's monitored row (1-based)
    pre = rk[: tau - 1]                   # prefix correlations of rows before the flag
    last = pre[-1]
    score = np.arange(1, tau) * np.abs(pre - last)
    score = np.where(np.isfinite(score), score, -np.inf)
    khat = int(np.argmax(score)) + 1
    # the influence-sum argmax over the same rows (standardised by those rows' own moments)
    px, py = mx[: tau - 1], my[: tau - 1]
    uu = (px - px.mean()) / px.std(); vv = (py - py.mean()) / py.std()
    rr = (uu * vv).mean()
    s = np.cumsum(uu * vv - 0.5 * rr * (uu * uu + vv * vv))
    klin = int(np.argmax(np.abs(s))) + 1
    return tau, khat, klin

if __name__ == "__main__":
    rng = np.random.default_rng(11)
    for (m, K, r0, r1, ks) in ((250, 250, 0.0, 0.5, 62), (250, 250, 0.9, 0.7, 62), (100, 100, 0.0, 0.6, 30), (100, 100, 0.3, 0.8, 30)):
        res = [c for c in (cycle(rng, m, K, r0, r1, ks) for _ in range(3000)) if c and c[0] > ks]
        tau, kh, kl = map(np.array, zip(*res))
        print(f"m={m} K={K} {r0}->{r1} at monitored row {ks}: flags after the break={len(res)}; "
              f"Eq.8 on prefix correlations: khat<=3 in {np.mean(kh<=3):.3f}, median |khat-k*|={np.median(np.abs(kh-ks)):.0f}, mean abs err={np.mean(np.abs(kh-ks)):.1f}; "
              f"influence-sum argmax: k<=3 in {np.mean(kl<=3):.3f}, median |k-k*|={np.median(np.abs(kl-ks)):.0f}, mean abs err={np.mean(np.abs(kl-ks)):.1f}")
