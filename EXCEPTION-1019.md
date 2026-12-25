Draft, for the owner (rule 5, tier (c); the number is the coordinator's to give). It begins "The Nth":

The Nth, **to be granted by the user** (PLAN 1019, where a bounded solve starts): `ewridge` under `coef_min`, `coef_max` or
`coef_sum` starts a solve from its last fit only where the Hessian, each coordinate scaled to a diagonal of 1, has
its smallest eigenvalue above `sqrt(4e-11) = 6.3e-6`, the square root of the solver's tolerance on its gradient.
Elsewhere it starts from the point the ridge and the priors pull to, or from zero. A singular system under
`ridge_scale="mean"` with a ridge of 0 already started from zero; `ridge_scale="sum"`, a prior, and a system that is
nearly singular did not, and kept a part of the last fit that the rows do not decide. A change of definition
(tier (c)): wherever the solve converges, the fit is now a function of the moments alone. A solve that fails still
serves the fit before it, and one stopped at its cap returns where it got to; both are counted, and neither is new. No
field is added and no schema moves.
What may move, from the first solve after the load: `coef`, `pred_*` and what is read from the residuals, where
features are collinear or nearly so. The start changes for two features correlated above about 0.99999 (or, under `ridge_scale="sum"` or
without an intercept, for features whose means are some hundreds of times their spreads); the answer changes only much
nearer to collinear, in the review's 5,280 pairs of solves at a smallest eigenvalue under about `1e-11`. And under
`ridge_scale="sum"` with a ridge of 0 the count `solve_failures`, which now counts each solve of a singular
system, as `"mean"` does.
A second cause in the same fits (PLAN 1070): with a fixed sum and collinear features the solver now takes the sum out
about its largest coefficient, and so the first solve after the load may also split those features differently, toward
the equal split, while the predictions on the rows seen stay the same to rounding.
What continues: every other bounded fit, to the bit, and every fit without bounds or a fixed sum. One start above
the threshold did change, a target's first solve under `prior_from` with a ridge above 0: it began at the prior and
begins at the weighted mean of the ridge's point and the prior; its bits are expected to hold, since the answer is a
direct solve on the final working set, and no fixture moves. What restarts:
nothing. The saved coefficients are served until the next solve, which reads the saved moments. There is an
alternative, to keep the old start for old states, but it would need a mark in the file, and the old answer is one
that a second solve of the same moments does not give.
Measured: two equal features, `y = 2a` for 200 rows and then `0.1a` for 200, a half-life of 20, slopes at most
`[0.1, 10]`, `ridge_scale="sum"`: `(0.1, 0.0019)` before, `(0.0510, 0.0510)` now, as `gram.solve` reads. The
predictions of both are the same wherever the two features are equal. Of 28,800 solves of 3, 8, 20 and 50 features
correlated 0 to 0.75, warm-started along decayed streams, none differs in a bit from the solver before.
The relaxation: none. No kept or current fixture moves.
`crates/rheon-core/src/ewridge/bounded_start_tests.rs` solves one state from fits it never had, on every path;
`crates/rheon-core/tests/bounded_start.rs` holds the model to a fresh solve of moments summed from the rows.
`crates/rheon-core/src/qp_start_tests.rs` holds the condition on both sides of its turn, in any units of the features.
