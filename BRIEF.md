# PLAN 1129: a feature that had one value and then moves throws `quantile` (not for merging)

1017 is merged with your corrections and the owner's yes; this branch now stands on the merged code, Rust 1.101.0. Go on with part 2, the design only:

In 2.2.0 too, at every cadence: REPRO-1129.py is at the end of this file; the figures are in PLAN 1129. An indicator that turns on for good is ordinary data, so this is worth
having in 2.3.0 if the cure is contained.
- First the cause, traced on one stream row by row: what holds the fit still for 400 rows (the review of 1017 says a nudge on a column with no spread in the band
  steps 0), and what throws it after. `huber` learns the same streams to 0.19: say what it does that `quantile` does not.
- Then the design, before any build: DESIGN-1129.md on this branch, with the rule, why it is right on both sides of every condition, what it does to ordinary streams (bits
  kept where?), to saved states (rule 5's tiers, any fixture that would move), its cost in instructions a row, and what you tried and refused. No row count as the
  cure, no state that grows, no schema change if one can be avoided. Push it with "Design: 1129" at the head of the message and stop there: it is reviewed before
  you build. If the cure turns out wide, say so plainly and what a user can do until then: it then waits for the release after.

Push at least every 30 minutes, `(wip)` until done. Delete this file in the last commit.

---- REPRO-1129.py ----

"""An indicator that turns on for good at row 1,500 (0 before, 1 after), its
effect 5 on a noise of 0.5, on an installed build: the default cadence and a
solve on every row. If a solve on every row is thrown too, the fault is not
the sum of steps between two solves, and 1017's bound does not reach it."""
import warnings, numpy as np, polars as pl, rheon
from rheon import polars as rp
warnings.simplefilter("ignore")
F = ["x0", "x1", "x2"]
def run(s, effect, tau, hl, kind="quantile", n=3000, at=1500, **kw):
    rng = np.random.default_rng(100 + s)
    x = rng.standard_normal((n, 3)); x[:, 0] = 0.0; x[at:, 0] = 1.0
    line = 1.0 + effect * x[:, 0] - 0.5 * x[:, 1] + 0.3 * x[:, 2]
    y = line + 0.5 * rng.standard_normal(n)
    df = pl.DataFrame({f: x[:, i] for i, f in enumerate(F)} | {"y": y})
    lv = {"quantile": tau} if kind == "quantile" else {}
    spec = getattr(rp.spec, kind)("m", targets=["y"], features=F, half_life=hl, **lv, **kw)
    p = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_y").to_numpy()
    off = np.abs(p - line)
    return off, at
print(rheon.__version__, rheon.__file__)
for hl in (500.0, float("inf")):
    for name, kw in (("default cadence", {}), ("a solve every row", {"max_rows_between_solves": 1})):
        for effect in (1.0, 2.0, 5.0):
            w = []
            for s in range(10):
                off, at = run(s, effect, 0.5, hl, **kw)
                w.append((np.nanmax(off[at + 50:]), np.nanmean(off[-300:]), int(np.isnan(off[at:]).sum())))
            w = np.array(w)
            print(f"quantile 0.5, half-life {hl}, {name}, effect {effect}: past 50 on {int((~(w[:,0] < 50)).sum())}/10; worst {np.nanmax(w[:,0]):.3g}; mean error last 300 rows, median stream {np.nanmedian(w[:,1]):.3g}; nulls after {int(w[:,2].max())}")
off, at = run(0, 5.0, 0.5, 500.0)
print("stream 0, default, effect 5: |error| at rows after the switch", {k: float("%.3g" % off[at + k]) for k in (0, 1, 5, 10, 20, 50, 100, 200, 400, 700, 1000, 1499)})
w = [np.nanmax(run(s, 5.0, 0.5, 500.0, kind="huber")[0][1550:]) for s in range(10)]
print("huber, same streams, effect 5: worst", "%.3g" % max(w))
