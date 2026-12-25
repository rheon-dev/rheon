# Batch EK's correction (tests and lists only, as before)

The batch is read and merged, thank you. One must below: the four list entries go, and one test takes their place. The test file offered (start_cost_tests.rs, at the end of this brief) was not compiled: check it, run it and the four mutants, and say so if the finding is wrong. Then the counts in docs/TESTING.md. The ewridge tests, tests/test_mutants_report.py, fmt and Clippy are enough. Delete this file; push "Done: EK corrections".

# Review p, batch EK: e5d8014e8..b0ad52b56

Read whole: the five test files, the four list entries, and in the crate bounded.rs, prior.rs 950-1530, the start's code in qp.rs, next_bytes / window_could_outgrow. By git, Python and `rustfmt --check` (all five clean): nothing compiled, no test run, no mutant run.
Not read: the ring's own byte count (window.rs), Acc::snapshot_bytes, the pseudoinverse path beyond its cuts, the "caught" logs (the 102 are the session's word).

Production code: `#[cfg(test)] mod` lines only. Kind 2: none. Kind 3: none. No fault in the crate.

## Must (1, for all four list entries)
1. scripts/mutants_equivalent/rheon-core-ewridge.toml (3 new) and mutants_tolerated/rheon-core-ewridge.toml (1 new) | none belongs in a list: each mutant only loses or adds the `k^3/3` elimination of `forgets_its_start`, which a `cfg(test)` count sees. The brief's own rule says so, and qp_start_choice_tests.rs (`a_solve_asks_of_the_start_only_where_the_answer_chooses_one`) already holds the same `asked` line in qp.rs that way. Drop the four entries and add the count and the test below.
   - `asked`, `&&` to `||`: a ridge without a coef_prior, or the reverse, now eliminates (0 becomes 1).
   - `asked`, `>` to `>=`: ridge 0 with a coef_prior eliminates (0 becomes 1).
   - `pull`, `+` to `-`: a prior heavier than the ridge makes the shift negative, the shortcut is lost (0 becomes 1).
   - `i + off` to `i * off`: under ridge_relative the first feature reads the intercept's ridge, 0; with a small prior_weight the shortcut is lost (0 becomes 1).

   In qp.rs, beside `MAX_ITER_CAP`, inside the same `thread_local!`:
   ```rust
       /// The eliminations [`forgets_its_start`] made on this thread: the fit
       /// does not show one made for nothing.
       pub(crate) static ELIMINATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
   ```
   First lines of `forgets_its_start`'s body:
   ```rust
       #[cfg(test)]
       ELIMINATIONS.set(ELIMINATIONS.get() + 1);
   ```
   In ewridge.rs:
   ```rust
   #[cfg(test)]
   mod start_cost_tests;
   ```
   The file crates/rheon-core/src/ewridge/start_cost_tests.rs is ready to copy: .claude/coord/survivors/test-review/p-ek/start_cost_tests.rs (formatted, NOT compiled). Run it, then the four mutants, before the entries go.

## If the entries stay instead
- Entries 1 and 2: the reasoning on the answer is right (same start, same count of failures); they are wrong only in leaving out the cost.
- Entry 3: "the matrix being the rows' moments, which are semidefinite" is not so for every loaded state. `restore` checks shapes, not definiteness, and `shifts_forget`'s own comment allows a bad entry from a file. An edited file with an indefinite Gram takes the earlier fit in one form and the centre in the other.
- Tolerated entry: the conclusion holds and its bound is loose. The two forms can part only under prior_include_intercept (the means' part of the matrix). The solver's cut is a pivot of 1e-13, not the last bit; by my estimate of the least pivot, 2 sqrt((2c)^(n-1)), that takes six features, not four.

## Merge onto wave-2026-12-23-4
- No file or module of a same name; ewridge.rs, bounded.rs and prior.rs are unchanged on the wave since the base, so no entry or test is of a gone line. Only docs/TESTING.md conflicts: take the WAVE's lines. With the must done the counts stay as the wave has them (2540; 984 in 940 entries). If the entries stay: 2543; 985 in 941.
- EK and EU also conflict with each other at the end of ewridge.rs: keep both sides' `mod` lines.

## Optional
1. split_weight_tests.rs `RIDGE = 1e-15` | on the mean scale the pivot between the equal columns is up to 6.6e-14 against the strict Cholesky's floor of 1e-13: 1.5 times under it. It is the same on every platform, but a change of the floor turns the test into one of rounding. 1e-16 leaves ten times more; run it once.
2. bounded_asked_tests.rs `equal_columns_under_the_smallest_ridge_count_as_on_the_mean_scale` | it compares two counts and never says what they are. State the number too.
3. bounded_asked_tests.rs, two comments | "though the penalty's centre be the solution itself" -> "even where the penalty's centre is the solution itself"; "are counted no oftener on the sum scale than on the mean" -> "are counted as often on the sum scale as on the mean".

## Checked
- `assert_eq!(s, 0.4)`, exact after `0.4 * e / e` with `e = sqrt(H_ii)` from sines: at this stream's e (1.762) no double within 200,000 ulps gives less than 0.4, and more is clamped to the bound. Safe on every platform.
- ill_start: shares recomputed from its own generator: the sum 8.0e-17, the product 4.0e-5, the bound 1.26e-5. The original's start does not depend on the earlier fit at all, so the equality in bits is safe. The mutant is on the other side by 3 times.
- The split's 24 targets (-0.2, -0.3, -0.4 in 8 forms) follow from the objective; the weights 25.687 (rows), 0.1204 (variance), 0.1209 (raw), 0.1294 (decays' product) recomputed. The centre's 2.5, 3.5, 0 and -0.5 by hand.
- window_bytes: the bound's expected value is `next_bytes` of a grown model, which another test of the file holds to what the ring really adds: not circular.
- Names and comments that do not state the behaviour: 2 (optional 3).

## start_cost_tests.rs

```rust
//! What a bounded solve pays to choose its start (`qp.rs`, "Where a solve
//! starts"). Whether the answer forgets its start costs an elimination,
//! `k^3 / 3`. It is made only where the answer chooses something, and not
//! where every diagonal entry's own penalties already settle it. Neither
//! shows in the fit, so the eliminations are counted.

use super::*;
use crate::Constraint;
use crate::qp::ELIMINATIONS;

fn cfg(ridge: f64, sum_scale: bool) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Lam(1.0),
        ridge: vec![ridge],
        standardize: false,
        ridge_scale: sum_scale,
        min_weight: 0.0,
        constraint: Some(Constraint {
            lo: vec![-20.0; 2],
            hi: vec![20.0; 2],
            sum: None,
        }),
        prior_weight: None,
        feature_sets: vec![],
        session_shrink: None,
        long_half_life: None,
        coef_prior: None,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        prior_include_intercept: true,
    }
}

/// The eliminations of one more solve of a model of 40 rows, features of
/// variance about 1/8, from its earlier fit or from none.
fn eliminations(cfg: EwRidgeCfg, relative: bool, earlier: bool) -> u64 {
    let prior = cfg.prior_weight.map(|_| vec![vec![0.0; 3]]);
    let mut m = EwRidge::new(cfg).unwrap();
    m.set_ridge_relative(relative).unwrap();
    for i in 0..40 {
        if prior.is_some() {
            m.set_dynamic_prior(prior.clone()).unwrap();
        }
        let a = (i as f64 * 0.7).sin() * 0.5;
        let b = (i as f64 * 1.9).cos() * 0.5;
        let d = if i == 0 { 0.0 } else { 1.0 };
        m.step(&[a, b], &[Some(0.9 * a - 0.2 * b)], d, 1.0);
    }
    if prior.is_some() {
        m.set_dynamic_prior(prior).unwrap();
    }
    assert!(m.beta.is_some(), "the premise: it has solved");
    if !earlier {
        m.beta = None;
    }
    let before = ELIMINATIONS.get();
    m.solve();
    ELIMINATIONS.get() - before
}

/// On the sum scale with no earlier fit, only a ridge and a `coef_prior`
/// together leave a start to choose; an earlier fit always does.
#[test]
fn a_sum_scale_solve_asks_of_its_start_only_where_there_is_one_to_choose() {
    for (ridge, prior, earlier, want) in [
        (0.0, false, false, 0),
        (0.0, true, false, 0),
        (1e-9, false, false, 0),
        (1e-9, true, false, 1),
        (0.0, false, true, 1),
    ] {
        let mut c = cfg(ridge, true);
        c.coef_prior = prior.then(|| vec![vec![0.0, 0.3, -0.1]]);
        assert_eq!(
            eliminations(c, false, earlier),
            want,
            "ridge {ridge}, prior {prior}, earlier fit {earlier}"
        );
    }
}

/// With a prior, a feature's ridge and prior are weighed together, each
/// against that feature's own diagonal entry: where their sum is a visible
/// share of every one, no elimination is made.
#[test]
fn a_solve_with_a_prior_eliminates_only_where_the_penalties_do_not_settle_it() {
    for (ridge, tau, relative, want) in [
        // The prior outweighs the ridge, 10 rows to 4.
        (0.1, 10.0, false, 0),
        // The features' relative ridges alone: the intercept has none.
        (1e-2, 1e-6, true, 0),
        // Both lost beside the rows.
        (1e-9, 1e-9, false, 1),
    ] {
        let mut c = cfg(ridge, false);
        c.prior_weight = Some(tau);
        assert_eq!(
            eliminations(c, relative, true),
            want,
            "ridge {ridge}, prior weight {tau}, relative {relative}"
        );
    }
}
```
