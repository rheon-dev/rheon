"""Composition with (a), on one chain: the branch's own pooled shares and pooled naive Bayes."""
import glob, re, sys
import numpy as np
from calib import M, ll_rows, score
from final import calibrate, calibrate_multi, lean
from o4_table import calz, ece  # noqa
D2 = __file__.rsplit("/", 1)[0] + "/data2"

def load2(stream, wrapper):
    (path,) = glob.glob(f"{D2}/{stream}__{wrapper}__pair__k*_r*_s*.f32")
    k, r, s = map(int, re.search(r"k(\d+)_r(\d+)_s(\d+)", path).groups())
    a = np.fromfile(path, dtype="<f4").astype(np.float64).reshape(s, r, 2 + k + M * (k + 1) + 2 * k)
    mem = a[:, :, 2 + k : 2 + k + M * (k + 1)].reshape(s, r, M, k + 1)
    return dict(k=k, y=a[:, :, 0].astype(int), w=a[:, :, 1], emitted=a[:, :, 2 : 2 + k], mp=mem[..., :k], vote=mem[..., k],
                sh=a[:, :, -2 * k : -k], nb=a[:, :, -k:])

def own_pool(d):
    mp, vote = d["mp"], d["vote"]
    ok = np.isfinite(mp).all(-1)
    v = np.where(ok, vote, 0.0); tot = v.sum(-1)
    use = np.where((tot > 0)[..., None], v, ok.astype(float)); den = use.sum(-1)
    p = (np.nan_to_num(mp) * use[..., None]).sum(-2) / np.where(den > 0, den, 1.0)[..., None]
    p[den == 0] = np.nan
    return p

def line(name, q, y, w, ref=None, first=None):
    per, cf, ac = score(q, y, w); zs, zp = calz(q, y, w)
    s = f"   {name:38s} ll={per.mean():.4f}"
    if ref is not None:
        d = per - ref; s += f" ({d.mean():+.4f}, se {d.std(ddof=1)/np.sqrt(len(d)):.4f})"
    else:
        s += " " * 22
    if first is not None:
        d = per - first; s += f" vs first {d.mean():+.4f} ({d.std(ddof=1)/np.sqrt(len(d)):.4f})"
    print(s + f" conf-acc={np.mean(cf-ac):+.4f} ece={ece(q, y):.4f} z>3: {(np.abs(zs)>3).sum()}/{len(zs)} max|z|={np.abs(zs).max():.1f}")
    return per

if __name__ == "__main__":
    streams, wrappers = (a.split(",") for a in sys.argv[1:3])
    for st in streams:
        for wr in wrappers:
            d = load2(st, wr); y, w = d["y"], d["w"]
            first, _, _ = score(d["mp"][:, :, 0, :], y, w)
            print(f"{st} {wr}   (first member {first.mean():.4f})")
            own = own_pool(d)
            r0 = line("members' own leans, pooled", own, y, w)
            ra = line("(a) as built: pool lean", d["emitted"], y, w, r0)
            line("pooled shares", d["sh"], y, w, r0); line("pooled naive Bayes", d["nb"], y, w, r0)
            q, _, _ = calibrate(own, y, w); c0 = line("own leans + calibration", q, y, w, r0, first)
            q, mb, mg = calibrate(d["emitted"], y, w); ca = line("(a) + calibration [lean, then calibrate]", q, y, w, c0, first)
            q, _, _ = calibrate(d["sh"], y, w); line("shares + calibration", q, y, w, c0)
            qn, _, _ = calibrate(d["nb"], y, w); line("naive Bayes + calibration", qn, y, w, c0)
            qs, _, _ = calibrate(d["sh"], y, w)
            ql, la = lean(qs, qn, y, w); line("calibrate each, then lean", ql, y, w, c0, first)
            qj, src = calibrate_multi([d["sh"], d["nb"]], y, w); line("joint: one mixture over both pools", qj, y, w, c0, first)
            print(f"      (a)'s lean {np.nanmean(la[:, 500:]):.3f} (of the calibrated pair); joint posterior mass on naive Bayes at end {np.nanmean(src[:, -1, 1]):.3f}; beta {np.nanmean(mb[:, -1]):.2f} gamma {np.nanmean(mg[:, -1]):.3f}")
