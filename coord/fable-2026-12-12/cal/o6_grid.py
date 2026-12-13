"""The power-and-ceiling mixture: grid coarseness and the share rule."""
import sys
import numpy as np
from calib import load, score
from online2 import mix2, betas_default
from o4_table import calz, ece  # noqa

def logt(p):
    with np.errstate(divide="ignore"):
        return np.log(p)

G7 = np.concatenate([[0.0], 2.0 ** np.arange(-6, -0.99, 1.0)])
G4 = np.array([0.0, 1 / 32, 1 / 8, 1 / 2])
B8 = 2.0 ** np.arange(-2, 5.01, 1.0)
B15 = 2.0 ** np.arange(-2, 5.01, 0.5)
streams, wrappers, bases = (a.split(",") for a in sys.argv[1:4])
tot = {}
for st in streams:
    for wr in wrappers:
        for base in bases:
            d = load(st, wr, base)
            k, y, w = d["k"], d["y"], d["w"]
            z = d["emitted"]
            raw, conf, acc = score(z, y, w)
            print(f"{st} {wr} {base}: raw={raw.mean():.4f} conf/acc={conf.mean():.3f}/{acc.mean():.3f}")
            rules = {
                "b x sqrt2 (15), g 7": lambda: mix2(z, y, w, betas=B15, gammas=G7, transform=logt),
                "b x2 (8), g 7": lambda: mix2(z, y, w, betas=B8, gammas=G7, transform=logt),
                "b x2 (8), g 4": lambda: mix2(z, y, w, betas=B8, gammas=G4, transform=logt),
                "b x2, g 7, w/(W+w)": lambda: mix2(z, y, w, betas=B8, gammas=G7, transform=logt, share_rule="w/(W+w)"),
                "b x2, g 7, w/2W": lambda: mix2(z, y, w, betas=B8, gammas=G7, transform=logt, share_rule="half"),
                "b x2, g 7, no share": lambda: mix2(z, y, w, betas=B8, gammas=G7, transform=logt, share=False),
                "b x2, g 7, no uniform": lambda: mix2(z, y, w, betas=B8, gammas=G7, transform=logt, uniform_expert=False),
            }
            for name, f in rules.items():
                q, mb, mg = f()
                per, cf, ac = score(q, y, w)
                early, _, _ = score(q[:, :500], y[:, :500], w[:, :500], start=0)
                rawe, _, _ = score(z[:, :500], y[:, :500], w[:, :500], start=0)
                zs, zp = calz(q, y, w)
                dr = per - raw
                tot.setdefault(name, []).append((per.mean(), early.mean(), (np.abs(zs) > 3).mean(), abs(np.mean(cf - ac))))
                print(f"   {name:22s} ll={per.mean():.4f} vs raw {dr.mean():+.4f} first 500 rows: {early.mean():.4f} (raw {rawe.mean():.4f}) conf-acc={np.mean(cf-ac):+.4f} ece={ece(q, y):.4f} z>3: {(np.abs(zs)>3).sum()}/{len(zs)} max|z|={np.abs(zs).max():.1f}")
print("\nmeans over the configurations: ll, first-500 ll, share of seeds with |z|>3, |conf-acc|")
for name, v in tot.items():
    a = np.array(v).mean(0)
    print(f"   {name:22s} {a[0]:.4f} {a[1]:.4f} {a[2]:.3f} {a[3]:.4f}")
