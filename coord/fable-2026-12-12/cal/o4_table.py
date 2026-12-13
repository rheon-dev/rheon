"""The chosen calibrator (temperature x ceiling mixture, share w/W) over every stream, wrapper and base."""
import sys
import numpy as np
from calib import load, pool, score
from online2 import mix2

streams, wrappers, bases = (a.split(",") for a in sys.argv[1:4]) if __name__ == "__main__" else ([], [], [])
raw_expert = len(sys.argv) > 4 and sys.argv[4] == "raw"
START = 500

def calz(q, y, w, start=START):
    qq = np.nan_to_num(q[:, start:], nan=1.0 / q.shape[-1]); ww = w[:, start:]
    conf = qq.max(-1); corr = (qq.argmax(-1) == y[:, start:]).astype(float)
    num = (ww * (corr - conf)).sum(1); den = np.sqrt((ww * ww * conf * (1 - conf)).sum(1))
    return num / den, num.sum() / np.sqrt((den ** 2).sum())

def ece(q, y, start=START, B=15):
    qq = np.nan_to_num(q[:, start:], nan=1.0 / q.shape[-1]).reshape(-1, q.shape[-1]); yy = y[:, start:].ravel()
    conf = qq.max(-1); corr = (qq.argmax(-1) == yy).astype(float)
    idx = np.clip((conf * B).astype(int), 0, B - 1)
    return sum((idx == b).mean() * abs(conf[idx == b].mean() - corr[idx == b].mean()) for b in range(B) if (idx == b).any())

if __name__ == "__main__": print("stream wrapper base | raw ll conf/acc ece z>3 | cal ll (vs raw, se) conf-acc ece z>3 max|z| pooled | first (cal - first, se) | argmax kept | mean gamma, beta at end")
for st in (streams if __name__ == "__main__" else []):
    for wr in wrappers:
        for base in bases:
            d = load(st, wr, base)
            k, y, w = d["k"], d["y"], d["w"]
            z = d["emitted"]
            raw, conf, acc = score(z, y, w)
            first, _, _ = score(d["mp"][:, :, 0, :], y, w)
            zr, _ = calz(z, y, w)
            q, mb, mg = mix2(z, y, w, raw_expert=raw_expert)
            per, cf, ac = score(q, y, w)
            zs, zp = calz(q, y, w)
            ok = np.isfinite(z).all(-1)
            zz = np.where(ok[..., None], z, 0.0); qq = np.where(ok[..., None], q, 0.0)
            # argmax kept wherever the pool's top is unique
            top = np.sort(zz, -1)
            uniq = ok & (top[..., -1] > top[..., -2])
            kept = (zz.argmax(-1) == qq.argmax(-1))[uniq].mean()
            dr = per - raw; df = per - first
            print(f"{st:8s} {wr:11s} {base:3s} | {raw.mean():.4f} {conf.mean():.3f}/{acc.mean():.3f} {ece(z, y):.3f} {(np.abs(zr) > 3).sum():2d}/{len(zr)} | {per.mean():.4f} ({dr.mean():+.4f}, {dr.std(ddof=1)/np.sqrt(len(dr)):.4f}) {np.mean(cf-ac):+.4f} {ece(q, y):.4f} {(np.abs(zs) > 3).sum():2d}/{len(zs)} {np.abs(zs).max():.1f} {zp:+.1f} | {first.mean():.4f} ({df.mean():+.4f}, {df.std(ddof=1)/np.sqrt(len(df)):.4f}) | {kept:.4f} | {np.nanmean(mg[:, -1]):.3f} {np.nanmean(mb[:, -1]):.1f}")
