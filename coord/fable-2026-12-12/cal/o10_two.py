"""Boosting: one calibrator over two pools (the leaned pool of (a), and the pool of the members' own reads)."""
import sys
import numpy as np
from calib import score
from final import calibrate, calibrate_multi
from o4_table import calz, ece  # noqa
from o9_pairs import load2, own_pool

streams, wrappers = (a.split(",") for a in sys.argv[1:3])
agg = []
for st in streams:
    for wr in wrappers:
        d = load2(st, wr); y, w = d["y"], d["w"]
        own = own_pool(d)
        first, _, _ = score(d["mp"][:, :, 0, :], y, w)
        raw_a, _, _ = score(d["emitted"], y, w)
        qa, _, _ = calibrate(d["emitted"], y, w); pa, cfa, aca = score(qa, y, w); za, _ = calz(qa, y, w)
        qo, _, _ = calibrate(own, y, w); po, _, _ = score(qo, y, w)
        q2, src = calibrate_multi([d["emitted"], own], y, w); p2, cf2, ac2 = score(q2, y, w); z2, _ = calz(q2, y, w)
        best = np.where(pa.mean() <= po.mean(), pa, po)
        dd = p2 - best; df = p2 - first; dr = p2 - raw_a
        agg.append((st, wr, pa.mean(), po.mean(), p2.mean()))
        print(f"{st:8s} {wr:11s} (a)+cal {pa.mean():.4f} [conf-acc {np.mean(cfa-aca):+.4f}, z>3 {(np.abs(za)>3).sum()}/{len(za)}]  own+cal {po.mean():.4f}  two-pool {p2.mean():.4f} (vs better {dd.mean():+.4f}, se {dd.std(ddof=1)/np.sqrt(len(dd)):.4f}; vs (a) uncalibrated {dr.mean():+.4f}; vs first {df.mean():+.4f}, se {df.std(ddof=1)/np.sqrt(len(df)):.4f})"
              f" conf-acc {np.mean(cf2-ac2):+.4f} ece {ece(q2, y):.4f} z>3 {(np.abs(z2)>3).sum()}/{len(z2)} max {np.abs(z2).max():.1f}  mass on (a) pool {np.nanmean(src[:, -1, 0]):.2f}")
