"""REVIEW-3's failing inputs: a known start, 60 rows a unit, targets that begin with nulls, saved by 2.2.0 15 learned rows on."""
import sys; sys.path.insert(0, "sim")
import numpy as np
from lib import call
from models import matched, llt_paths
r, ql, qb = matched(20.); K = 24
for lead in map(int, sys.argv[1:]):
    acc = []; first = 0
    for seed in range(4):
        rng = np.random.default_rng([seed, lead]); cut = lead + 15; n = cut + 600
        s = np.ones(n); s[0] = 0; l, b, y = llt_paths(s, K, r, ql, qb, rng); t = np.cumsum(s) / 60
        l -= l[lead]; y = y - 0; y = l + rng.normal(0, np.sqrt(r), l.shape)
        null = np.zeros(y.shape, bool); null[:lead, :K // 2] = True
        kw = dict(half_life=20 / 60, trend_half_life=80 / 60, start="known", initial_level=[0.] * K, initial_trend=[0.] * K, min_weight=0.)
        st = f"tmp/n{lead}{seed}.state"
        call("rel", "run", t[:cut], y[:cut], w=np.ones(cut), kw=dict(kw), y_null=null[:cut], state_out=st)
        p = [call(x, "run", t[cut:], y[cut:], w=np.ones(n - cut), kw=dict(kw), state_in=st)["pred"] for x in ("rel", "new")]
        p.append(call("new", "run", t, y, w=np.ones(n), kw=dict(kw), y_null=null)["pred"][cut:])
        first = max(first, abs(p[0][0] - p[1][0]).max())
        h = K // 2
        acc.append([np.nanmean((q[i:j, :h] - l[cut + i:cut + j, :h]) ** 2) for q in p for i, j in ((10, 50), (50, 200), (200, 600))])
    m = np.sqrt(np.mean(acc, 0)); print(f"{lead:5d} nulls | 2.2.0 {m[:3].round(3)} | loaded {m[3:6].round(3)} | never {m[6:].round(3)} | first {first:.1g}", flush=True)
