Q6 evidence (Fable, 2026-12-12). Nothing here is built by the repo.

estimators.py        numpy/scipy only: Pearson, mean deviance and the Gamma's likelihood shape at a known mean,
                     20,000 replicates at n = 4..80 (run: <a venv with scipy>/python -I estimators.py)
closed_form.py/.log  the closed form for the Gamma's shape against the root, and the information a row carries
q6_main.rs, q6_Cargo.toml, scratch-switches.patch
                     the scratch copy: branch glm-gate-fable at 1c1f110ab (slot 7), crates/rheon-core alone in a
                     trimmed workspace outside the repo, glm.rs patched by scratch-switches.patch, a bin q6.
                     Built with cargo build --release --offline -p q6 (4 jobs, niced), then deleted.
                     Switches: Q6_EST 0 Pearson as built | 1 mean deviance | 2 max(Pearson, deviance) |
                     3 the family's estimate (Gamma: shape from the deviance; Tweedie: mean deviance) |
                     4 max(Pearson, 3) | 5 estimate 3 at its bound over a floor of Pearson's sums from the
                     precise rows and the refits | 9 phi = 1. Q6_UCB c: a chi-square upper bound at confidence c
                     in place of nu/(nu - 2). Q6_WH: Wilson and Hilferty's closed form for that bound.
                     Q6_NOREFIT: adaptive_refit off (the level's start). Q6_LATE: bins of the count to 3,000.
                     Q6_COST 0/1/2: none / the deviance sum / every new per-row step.
calib_<variant>.log  the worker's calibration at the start (same generator and seed 69313; 1,000 streams of 120
                     rows a family), each row also judged against the gate at the true phi
long_<variant>.log   200 streams of 3,000 rows, no decay
hl50_<variant>.log   200 streams of 1,000 rows under a half-life of 50
lognormal_start_*, lognormal_long_*
                     a Gamma fit to log-normal amounts of the same cv (the variance function right, the shape wrong)
level_<variant>.log  adaptive_refit off: 300 streams of 1,000 rows
outlier.log          one Gamma target at 1000 times its mean at row 300 or 2,000 of 4,000 (200 streams), with the
                     clean run of the same streams beside it
bench.log            ns a row, one stream of 1e6 rows under a half-life of 200, five interleaved rounds (load 3.5-4.2)
table.py, summary.py one line a variant from the logs (python3 -I summary.py calib pearson floor_ucb95 ...)

Variants: phi1, pearson (as built), pearson_ucb95, dev, max_dev, ml, ml_ucb80/90/95, max_ml, max_ml_ucb95,
floor_ucb95, floor_ucb9, floor_wh95 (the recommended form with the closed-form bound).
The as-built figures here (Gamma cv 2: 71,278 served; 3.76 / 2.91 / 1.81) differ a little from the worker's
calibration-2.log (71,522; 4.15 / 3.15 / 1.89): that log is from 11:03, the commit read here is from 13:08.
