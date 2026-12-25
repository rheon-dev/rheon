# 1030: what a saved 2.2.0 `kalman` reads otherwise

**The change.** The iterated step of a row ends at a minimum of the row's objective, the one downhill of the prior.
Where Newton's steps reach their cap, or the objective has too few digits to show the next decrease, the sign
change of its slope is bracketed and bisected. A row can have two minima where the family's deviance is not convex
in the index (Tweedie above a power of 2 under the log link, a Gaussian target under the log or logit link). The
nearer is taken, as 2.2.0 did.

**Which saved models.** `kalman` with `filter="ekf"`, or `"ukf"` on the rows it hands to the iterated step, any
family and link, saved by 2.2.0. The layout is unchanged; the state holds nothing of the step.

**What moves on ordinary streams.** Rarely, and by little. Against 2.2.0 (3,000 rows, 3 features, two seeds each,
`standardize` on and off): of 16 Tweedie streams of power 1.5, two `ekf` under the log link and one `ukf` under the
power link had one row where 2.2.0 stopped short of the mode, and differ from it on, by at most 1.2e-8 of the prediction.
The Poisson, Gamma and
Tweedie of power 2.5 streams do not move. That is these streams, not a rule: at wide priors about 1 Poisson row in
1,000 moves, by at most 5e-9 of the index in a review of 40,000 random rows, each toward the mode.

**What it cures.** Of 1.1 million random rows over eleven families and links, 7 ended off the mode and
none does now. One such row is a test: a Tweedie target of power 2.5 far below its mean, 2.93 for a mode at −1.279.

**What gets worse.** Nothing found.

**The worst row.** At the ends of the doubles (weights of 1e100, a variance of 1e308) a row can take 78,059
evaluations of its objective, as before: a step of 1e308 is halved down to the index's rounding, up to 100 times.
The bracket itself ends within some 2,200 (a doubling and a halving over the doubles' whole range).

**Fixtures.** No `kalman` fixture of `rheon-core` moves. @@POLARS@@
