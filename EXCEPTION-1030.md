# 1030: what a saved 2.2.0 `kalman` reads otherwise

**The change.** The iterated step of a row ends at a minimum of the row's objective, the one downhill of the prior.
Where Newton's steps reach their cap, or the objective has too few digits to show a next decrease of more than a
thousandth of the posterior's standard deviation, the sign change of its slope is bracketed and bisected. A row can have two minima where the family's deviance is not convex
in the index (Tweedie above a power of 2 under the log link, a Gaussian target under the log or logit link). The
nearer is taken, as 2.2.0 did.

**Which saved models.** `kalman` with `filter="ekf"`, or `"ukf"` on the rows it hands to the iterated step, any
family and link, saved by 2.2.0. The layout is unchanged; the state holds nothing of the step.

**What moves on ordinary streams.** Nothing seen. Against 2.2.0, no stream of 64 moves by this change (3,000 rows, 3
features, eight pairs of family and link, both filters, `standardize` on and off, two seeds).

2.2.0 stops short of the mode by some 1e-8 of a standard deviation on about 1 Poisson row in 1,000 at wide priors, and
this build keeps that index too. An earlier form finished those rows as well: nearer the mode, but it moved the states
2.2.0 saved by 7e-10 of a prediction (`bank_kalman_extras`, of the kept set of schema 75 as well), for a gain the
coefficients' own uncertainty hides.

**What it cures.** Of 1.1 million random rows over eleven families and links, 7 ended off the mode and
none does now, by more than a thousandth of a standard deviation. One such row is a test: a Tweedie target of power 2.5 far below its mean, 2.93 for a mode at −1.279.

**What gets worse.** Nothing found.

**The worst row.** At the ends of the doubles (weights of 1e100, a variance of 1e308) a row can take 78,059
evaluations of its objective, as before: a step of 1e308 is halved down to the index's rounding, up to 100 times.
The bracket itself ends within some 2,200 (a doubling and a halving over the doubles' whole range).

**Fixtures.** No `kalman` fixture of `rheon-core` moves. No fixture of `rheon-polars` moves (59 of 59 pass, the kept set of
schema 75 included).
