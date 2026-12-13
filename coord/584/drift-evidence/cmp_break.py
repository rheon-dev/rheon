import json, numpy as np
import sys
P = sys.argv[1] if len(sys.argv) > 1 else "break_level"
o = json.load(open(f"old-{P}.json")); n = json.load(open(f"new-{P}.json"))
def s(v):
    v = np.asarray(v); return f"worst {v.max():8.5f} (seed {int(v.argmax()):2d})  p95 {np.quantile(v, .95):8.5f}  median {np.median(v):8.5f}  mean {v.mean():8.5f}"
print("sgd quantile(0.5), inv_scaling power 1 rate 2, half-life 200; a level break at row 4,000; gap to the decayed QuantReg at k half-lives past it")
for k in o:
    a, b = np.asarray(o[k]["to_oracle"]), np.asarray(n[k]["to_oracle"]); r = b / a
    print(f"k={k:>2s} old {s(a)}\n     new {s(b)}\n     new/old per seed: median {np.median(r):.3f}, quartiles {np.quantile(r,.25):.3f} {np.quantile(r,.75):.3f}, min {r.min():.3f} max {r.max():.3f}, worse {int((r>1).sum())}/50, identical {int((a==b).sum())}/50, corr of old and new {np.corrcoef(a,b)[0,1]:.2f}")
a, b = np.asarray(o["12"]["to_oracle"]), np.asarray(n["12"]["to_oracle"])
print("top five seeds at 12, old:", [(int(i), round(float(a[i]), 5)) for i in np.argsort(a)[::-1][:5]])
print("top five seeds at 12, new:", [(int(i), round(float(b[i]), 5)) for i in np.argsort(b)[::-1][:5]])
# the sampling error of a p95 over 50 seeds, by bootstrap on the pooled old and new values at 12, 24 and 48 half-lives
rng = np.random.default_rng(0)
pool = np.concatenate([np.asarray(d[k]["to_oracle"]) for d in (o, n) for k in ("12", "24", "48") if k in d])
bs = np.array([np.quantile(rng.choice(pool, 50), .95) for _ in range(20000)])
print(f"pooled steady-state values (300): mean {pool.mean():.5f}; p95 of 50 draws: mean {bs.mean():.5f}, sd {bs.std():.5f} ({bs.std()/bs.mean()*100:.0f}% of it), 2.5%..97.5% {np.quantile(bs,.025):.5f}..{np.quantile(bs,.975):.5f}")
