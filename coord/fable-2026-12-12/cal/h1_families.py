"""Hindsight (in-sample, per seed) fits of each calibration family: what each family can reach."""
import sys

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from calib import TINY, apply, fmt, load, pool, score, softmax_fit, ll_rows

streams = sys.argv[1].split(",") if len(sys.argv) > 1 else ["e1"]
wrappers = sys.argv[2].split(",") if len(sys.argv) > 2 else ["oza_boost", "adwin_boost", "bole", "bole_adwin"]
bases = sys.argv[3].split(",") if len(sys.argv) > 3 else ["mc", "nb", "nba", "ew"]
START = 500

for st in streams:
    for wr in wrappers:
        for base in bases:
            d = load(st, wr, base)
            k, y, w = d["k"], d["y"], d["w"]
            p, tot = pool(d)
            em = d["emitted"]
            raw, conf, acc = score(em, y, w)
            first, _, _ = score(d["mp"][:, :, 0, :], y, w)
            best_member = min(score(d["mp"][:, :, j, :], y, w)[0].mean() for j in range(10))
            # discrete votes
            mp = np.nan_to_num(d["mp"], nan=1.0 / k)
            hard = np.eye(k)[mp.argmax(-1)]
            v = np.where(np.isfinite(d["mp"]).all(-1), d["vote"], 0.0)
            vs = (hard * v[..., None]).sum(-2)
            vshare = vs / np.where(tot > 0, tot, 1.0)[..., None]
            vshare = np.where((tot > 0)[..., None], vshare, hard.mean(-2))
            lp = np.log(np.clip(mp, 1e-6, 1.0))
            logpool = (lp * v[..., None]).sum(-2) / np.where(tot > 0, tot, 1.0)[..., None]
            logpool = np.where((tot > 0)[..., None], logpool, lp.mean(-2))
            pc = np.nan_to_num(p, nan=1.0 / k)
            fams = {
                "P  b logp": np.log(np.clip(pc, 1e-6, 1.0)),
                "S  b p": pc,
                "U  b A p": pc * tot[..., None],
                "V  b vote": vshare,
                "VU b A vote": vs,
                "L  b logpool": logpool,
            }
            res = {}
            betas = {}
            for name, z in fams.items():
                for bias in (False, True):
                    per = []
                    bb = []
                    for s in range(d["seeds"]):
                        zz, yy, ww = z[s, START:], y[s, START:], w[s, START:]
                        beta, b = softmax_fit(zz, yy, ww, bias)
                        q = apply(zz, beta, b)
                        per.append((ll_rows(q, yy) * ww).sum() / ww.sum())
                        bb.append(beta)
                    res[name + (" +bias" if bias else "")] = np.mean(per)
                    betas[name + (" +bias" if bias else "")] = (np.mean(bb), np.std(bb))
            extra = ""
            if k == 2:
                iso, stk = [], []
                for s in range(d["seeds"]):
                    zz, yy, ww = pc[s, START:, 1], y[s, START:], w[s, START:]
                    ir = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(zz, yy, sample_weight=ww)
                    q1 = ir.predict(zz)
                    q = np.stack([1 - q1, q1], -1)
                    iso.append((ll_rows(q, yy) * ww).sum() / ww.sum())
                    X = np.log(np.clip(mp[s, START:, :, 1], 1e-6, 1)) - np.log(np.clip(mp[s, START:, :, 0], 1e-6, 1))
                    lr = LogisticRegression(C=1e6, max_iter=2000).fit(X, yy, sample_weight=ww)
                    stk.append((ll_rows(lr.predict_proba(X), yy) * ww).sum() / ww.sum())
                extra = f" iso={np.mean(iso):.4f} stack={np.mean(stk):.4f}"
            print(f"\n{st} {wr} {base}: raw={fmt(raw)} conf={conf.mean():.3f} acc={acc.mean():.3f} first={fmt(first)} best_member={best_member:.4f}{extra}")
            for name in res:
                print(f"   {name:22s} ll={res[name]:.4f}  beta={betas[name][0]:.2f} (sd {betas[name][1]:.2f})")
