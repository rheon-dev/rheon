# REG-02: false flags in the first rows of a stream (sigma from few rows), capped score, by the Kish size at which scoring starts
import numpy as np
def early(h, S, cap, delta, thr, start_kish, dist="n", seed=0, T=None):
    rng = np.random.default_rng(seed); lam = 2.0 ** (-1.0 / h); T = T or 3 * h
    sw = np.zeros(S); sq = np.zeros(S); s2 = np.zeros(S)
    w = np.zeros(S); mean = np.zeros(S); cum = np.zeros(S); mn = np.zeros(S)
    flagged = np.zeros(S, bool); when = []
    for t in range(T):
        r = rng.standard_normal(S) if dist == "n" else rng.standard_t(3.0, S) / np.sqrt(3.0)
        nk = np.where(sq > 0, sw * sw / np.maximum(sq, 1e-300), 0.0)
        ok = nk >= start_kish
        sig = np.sqrt(np.where(ok, s2 / np.maximum(sw, 1e-300), 1.0))
        e = np.minimum(np.abs(r) / sig, cap)
        wn = lam * w + 1.0; meann = mean + (e - mean) / wn; cumn = cum + (e - meann - delta)
        w = np.where(ok, wn, w); mean = np.where(ok, meann, mean); cum = np.where(ok, cumn, cum)
        mn = np.minimum(mn, cum)
        f = (cum - mn) > thr
        when += [t] * int((f & ~flagged).sum()); flagged |= f
        w[f] = 0; mean[f] = 0; cum[f] = 0; mn[f] = 0
        sw = lam * sw + 1.0; sq = lam * lam * sq + 1.0; s2 = lam * s2 + r * r
    return flagged.mean(), (np.median(when) if when else np.nan)
print("share of healthy streams flagged within the first 3h rows (median row of the flag); cap 4, delta 0.5")
for thr in (8.0, 6.0):
    for dist in ("n", "t3"):
        for h in (50, 200):
            out = []
            for sk in (2, 5, 9, 20, 33):
                p, md = early(h, 40000, 4.0, 0.5, thr, sk, dist, seed=4)
                out.append(f"start at kish {sk}: {p:.5f} ({md:.0f})")
            print(f"  thr {thr} {dist} h={h}: " + "  ".join(out), flush=True)
