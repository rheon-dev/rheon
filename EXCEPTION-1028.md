# 1028: what a saved 2.2.0 `kalman` reads otherwise

**The change.** Under the log and logit links the mean is flat past `|η| = 30`. The row's step now minimizes the
objective as it is there: a step past the bound is held to it, a prior past it is searched from it inward, and a
row whose least is on the flat side leaves `P` as it was. The unscented step stands only where the index before
and after it is inside. A first observation past every mean the link gives leaves the level open.

**Which saved models.** `kalman` with `filter="ekf"` or `"ukf"` and the log or logit link (`poisson`, `binomial`,
`gamma` and `tweedie` by default, `gaussian` with either link), saved by 2.2.0 or any release that has the
nonlinear filters. Every other `kalman` (linear, `inverse`, `power`) continues to the bit. The layout is unchanged.

**What moves on ordinary streams.** Nothing on a stream whose index stays inside the clip. Measured against
2.2.0, 3,000 rows, 3 features, two seeds, `standardize` on and off, both filters: Poisson, Gamma and Tweedie do not
move by this change. Of the binomial's eight streams two do, both under `standardize`: one `ekf` by at most 512
ulps (8e-15 of the value), as its first steps now try the bound where they tried past it; one `ukf` from its row 9,
whose wide first prior put the index past −30, by up to 3.5 times the probability on one row. Against the truth its
log loss is 1.186 for 1.163 over rows 9 to 29, 0.750 for 0.763 over rows 30 to 99, and equal to four digits after.

**What it cures** (medians of 20 Poisson streams of mean 5 with one count of 1e14 at row 500):

| | +2 rows | +10 | +50 | +100 | +200 | +500 | +1,000 |
|---|---|---|---|---|---|---|---|
| 2.2.0, both filters | 1.07e13 | 1.07e13 | 1.07e13 | 1.07e13 | 1.07e13 | 1.07e13 | 1.07e13 |
| `ekf` now | 630 | 816 | 134 | 40 | 16 | 5.7 | 5.1 |
| `ukf` now | 1.8e7 | 1.1e5 | 394 | 75 | 20 | 5.9 | 5.0 |

A count of 1e12, inside the clip, stopped 2.2.0 the same way and comes back at the same speed.

**What gets worse, or stays bad.**

- A stream whose first observations are all past the clip (counts over 1.07e13 on every row) was served the clip's
  1.07e13. It is now withheld until an observation inside the clip comes.
- A state 2.2.0 saved after its index had run away stays lost. Its coefficients are by then of the order of 1e4 to
  1e5 with next to no variance, so on most rows the flat side is the objective's least and the row teaches nothing.
  Of 40 such states, continued for 2,300 rows, 8 came back, all `ukf`; 2.2.0 brings back none. The prediction it
  is stuck at changes, from 1.07e13 to 9.4e-14 on most rows. The cure is to start the model again.
- For some tens of rows after the outlier the prediction swings, below the mean as well as above it, as the slopes
  took their share of the jump.

**Fixtures.** None was regenerated. See the last commit's message for what the fixture tests print.
