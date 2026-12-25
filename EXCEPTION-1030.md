# 1030: what a saved 2.2.0 `kalman` reads otherwise

**The change.** The iterated step of a row ends at its posterior's mode. Where Newton's steps reach their cap, or
the objective has too few digits to show the next decrease, the sign change of its slope is bracketed and bisected.

**Which saved models.** `kalman` with `filter="ekf"`, or `"ukf"` on the rows it hands to the iterated step, any
family and link, saved by 2.2.0. The layout is unchanged; the state holds nothing of the step.

**What moves on ordinary streams.** Rarely, and by little. Against 2.2.0 (3,000 rows, 3 features, two seeds each,
`standardize` on and off): of 16 Tweedie streams of power 1.5, two `ekf` under the log link and one `ukf` under the
power link had one row where 2.2.0 stopped short of the mode, and differ from it on, by at most 1.2e-8 of the prediction.
Poisson, Gamma and Tweedie of power 2.5 do not move.

**What it cures.** Of 1.1 million random rows over eleven families and links, 7 ended off the mode and
none does now. One such row is a test: a Tweedie target of power 2.5 far below its mean, 2.93 for a mode at −1.279.

**What gets worse.** Nothing found.

**Fixtures.** None was regenerated.
