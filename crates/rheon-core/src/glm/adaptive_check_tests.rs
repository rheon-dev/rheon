//! The adaptive check on a buffer set by hand: what a row may bar, what the
//! first check may commit, and what a check may write where it does not
//! commit.

use super::super::tests::cfg_of;
use super::*;
use crate::GlmCfg;

/// A model of one feature and an intercept, its refit adaptive.
fn model(family: GlmFamily) -> Glm {
    let c = GlmCfg {
        adaptive_refit: true,
        ..cfg_of(family, 1, 0)
    };
    let mut m = Glm::new(c).unwrap();
    m.work.x = vec![1.0; 2];
    m
}

/// The buffer holding `rows`, each `(x, y, weight)`, after `tried` rows were
/// learned at the last check.
fn held(m: &mut Glm, rows: &[(f64, f64, f64)], tried: u32) {
    let r = &mut m.refit[0];
    r.rows = rows.iter().flat_map(|&(x, y, w)| [x, y, w]).collect();
    r.decay = 1.0;
    r.learned = rows.len() as u32;
    r.tried = tried;
}

/// A check at the batch fit `b`: whether it committed, the reading of the
/// replay, and whether the check's own rules allowed a commit.
fn check(m: &mut Glm, b: [f64; 2]) -> (bool, f64, bool) {
    let cfg = m.cfg_at(m.ridge_row(0));
    let fit = (b.to_vec(), 1, true);
    let (committed, replay) = m.adaptive_check(0, &cfg, Some(&fit), false);
    let allowed = m.work.checks.last().unwrap().commit;
    (committed, replay, allowed)
}

/// Rows of one value, `n` of them of weight 1.
fn ones(n: usize) -> Vec<(f64, f64, f64)> {
    vec![(0.0, 1.0, 1.0); n]
}

/// The first check has no last check to read its replay from, and does not
/// commit; the next one reads it.
#[test]
fn the_first_check_reads_no_replay() {
    let mut m = model(GlmFamily::Poisson);
    held(&mut m, &ones(40), 0);
    let (committed, replay, allowed) = check(&mut m, [0.0, 0.0]);
    assert!(allowed && !committed, "{replay}");
    assert_eq!(replay, f64::INFINITY);
    held(&mut m, &ones(80), 40);
    let (committed, replay, _) = check(&mut m, [0.0, 0.0]);
    assert!(committed && replay.is_finite());
}

/// A row the link clips at the batch fit says the fit has not found its
/// mean: the check neither commits nor installs it. A clipped row of no
/// weight says nothing.
#[test]
fn a_clipped_row_of_weight_bars_the_fit() {
    for (weight, installed) in [(1.0, false), (0.0, true)] {
        let mut m = model(GlmFamily::Poisson);
        let mut rows = ones(40);
        // `η = x` at 40 is past the clip of 30.
        rows.push((40.0, 1.0, weight));
        held(&mut m, &rows, 0);
        let (_, _, allowed) = check(&mut m, [0.0, 1.0]);
        assert_eq!(allowed, installed, "weight {weight}");
        let want = if installed { [0.0, 1.0] } else { [0.0, 0.0] };
        assert_eq!(m.beta[0], want, "weight {weight}");
    }
}

/// The bulk's rule asks at most one row in 20 above half the leverage cut,
/// and a row at half the cut exactly is not above it. With `b = 0`, each
/// row's Poisson mean is 1 and, `x = 0` throughout, its leverage is its
/// weight over the weight of 64: 1/32, half the cut, for the 28 rows of
/// weight 2, and 1/8, past it, for the one of weight 8.
#[test]
fn a_row_at_half_the_cut_is_in_the_bulk() {
    let mut m = model(GlmFamily::Poisson);
    let mut rows = vec![(0.0, 1.0, 2.0); 28];
    rows.push((0.0, 1.0, 8.0));
    held(&mut m, &rows, 0);
    let (_, _, allowed) = check(&mut m, [0.0, 0.0]);
    assert!(allowed);
}

/// A check that installs its fit without committing leaves the dispersion to
/// the rows the recursion takes, unless the start fell back and took none:
/// then it seeds it from the buffer.
#[test]
fn an_uncommitted_check_seeds_the_dispersion_only_after_a_fallback() {
    let rows: Vec<_> = (0..40)
        .map(|i| (0.0, if i % 2 == 0 { 0.5 } else { 1.5 }, 1.0))
        .collect();
    for (fallback, seeded) in [(false, false), (true, true)] {
        // Standardized, so that the gate keeps a dispersion.
        let c = GlmCfg {
            adaptive_refit: true,
            standardize: Some(true),
            ..cfg_of(GlmFamily::Gamma, 1, 0)
        };
        let mut m = Glm::new(c).unwrap();
        m.work.x = vec![1.0; 2];
        assert_eq!(m.dispersion.len(), 4);
        held(&mut m, &rows, 0);
        m.refit[0].fallback = fallback;
        let (committed, _, _) = check(&mut m, [0.0, 0.0]);
        assert!(!committed);
        assert_eq!(m.beta[0], [0.0, 0.0]);
        // Twenty rows of 1/2 and twenty of 3/2 at a mean of 1, whose unit
        // deviance is `2 ((y − 1) − ln y)` and squared residual over the
        // mean squared 1/4; `edf` is the intercept's 1.
        let deviance = 40.0 * ((-0.5 - 0.5_f64.ln()) + (0.5 - 1.5_f64.ln()));
        let want = if seeded {
            [deviance, 39.0, 10.0, 39.0]
        } else {
            [0.0; 4]
        };
        for (got, want) in m.dispersion.iter().zip(want) {
            assert!((got - want).abs() < 1e-12 * want.max(1.0), "{got} {want}");
        }
    }
}

/// A cheap penalty on the features alone, in raw units.
fn raw(family: GlmFamily, nf: usize, link: GlmLink, ridge: f64) -> Glm {
    let c = GlmCfg {
        adaptive_refit: true,
        standardize: Some(false),
        ridge,
        link,
        ..cfg_of(family, nf, 0)
    };
    let mut m = Glm::new(c).unwrap();
    m.work.x = vec![1.0; nf + 1];
    m
}

/// The replay is read at `u φ`, `φ` Pearson's sum over the weight less
/// `edf` for a Gamma target: `L² = Δ'(G + P)Δ / (u φ)`, at `u = 1`.
#[test]
fn the_replay_is_read_at_pearsons_dispersion() {
    let rows: Vec<_> = (0..40)
        .map(|i| {
            let x = (i % 5) as f64 / 2.0 - 1.0;
            let y = [0.5, 1.5, 2.5, 0.25][i % 4];
            (x, y, 1.0 + (i % 2) as f64 / 2.0)
        })
        .collect();
    let ridge = 3.0;
    let mut m = raw(GlmFamily::Gamma, 1, GlmLink::Log, ridge);
    held(&mut m, &rows, 20);
    m.beta[0] = vec![0.3, -0.2];
    let (_, replay, _) = check(&mut m, [0.0, 0.0]);
    // At `b = 0` every mean is 1, so each row's Fisher weight is 1.
    let (mut g, mut w, mut pearson) = ([0.0; 4], 0.0, 0.0);
    for &(x, y, v) in &rows {
        for (i, a) in [1.0, x].iter().enumerate() {
            for (j, b) in [1.0, x].iter().enumerate() {
                g[i * 2 + j] += v * a * b;
            }
        }
        w += v;
        pearson += v * (y - 1.0) * (y - 1.0);
    }
    let a = [g[0], g[1], g[2], g[3] + ridge];
    let inv = crate::oracle::solve_columns(&a, &[1.0, 0.0, 0.0, 1.0], 2);
    // `edf = k − Σ P_e [(G + P)⁻¹]_ee`.
    let edf = 2.0 - ridge * inv[3];
    let phi = pearson / (w - edf);
    let d = [0.3, -0.2];
    let quad: f64 = (0..2)
        .map(|i| d[i] * (a[i * 2] * d[0] + a[i * 2 + 1] * d[1]))
        .sum();
    let want = (quad / phi).sqrt();
    assert!((replay - want).abs() < 1e-12 * want, "{replay} {want}");
}

/// A commit asks Kish's count of the rows to be at least `edf / CUT`, 32 for
/// two coefficients: 20 rows that determine the level and 20 of weight
/// `1e-6` that determine the slope are 20 by Kish's count, though every
/// leverage is under the cut.
#[test]
fn a_commit_asks_kishs_count_of_edf_over_the_cut() {
    let mut m = raw(GlmFamily::Gamma, 1, GlmLink::Inverse, 1e-12);
    let mut rows = vec![(0.0, 1.0, 1.0); 20];
    rows.extend((0..20).map(|i| (if i % 2 == 0 { 1.0 } else { -1.0 }, 1.0, 1e-6)));
    held(&mut m, &rows, 0);
    let (_, _, allowed) = check(&mut m, [1.0, 0.0]);
    assert!(!allowed);
}

/// A check installs its fit without committing only where the rows of low
/// leverage determine at least half of its `edf`: here they determine the
/// level alone, 1 of 3.
#[test]
fn a_fit_the_bulk_does_not_determine_is_not_installed() {
    let mut m = raw(GlmFamily::Poisson, 2, GlmLink::Log, 1e-9);
    let mut rows = vec![0.0; 0];
    let mut add = |x: [f64; 2]| rows.extend([x[0], x[1], 1.0, 1.0]);
    for _ in 0..40 {
        add([0.0, 0.0]);
    }
    for x in [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]] {
        add(x);
    }
    let r = &mut m.refit[0];
    r.rows = rows;
    r.decay = 1.0;
    r.learned = 44;
    r.tried = 0;
    let cfg = m.cfg_at(m.ridge_row(0));
    let fit = (vec![0.1, 0.1, 0.1], 1, true);
    let (committed, _) = m.adaptive_check(0, &cfg, Some(&fit), false);
    assert!(!committed);
    assert_eq!(m.beta[0], [0.0; 3]);
}

/// Under the inverse link the row watched is the one of the largest Cook's
/// distance, `(v s)² q / (1 − h)²`, and the check reads how far the fit
/// moves without it: `d = (G + P)⁻¹ x̃ v s / (1 − h)`, the largest move of
/// `ln μ` over the rows. At `b = (1, 0)` each row's mean is 1, its Fisher
/// weight 1 and its score `1 − y`.
#[test]
fn the_row_watched_is_the_one_of_the_largest_cooks_distance() {
    let mut rows: Vec<(f64, f64, f64)> =
        (0..200).map(|i| ((i % 3) as f64 - 1.0, 1.0, 1.0)).collect();
    // A large residual at the centre, a smaller one far out: the far row's
    // distance is the larger.
    rows.push((0.0, 2.0, 1.0));
    rows.push((2.0, 1.6, 1.0));
    let ridge = 1.0;
    let mut m = raw(GlmFamily::Gamma, 1, GlmLink::Inverse, ridge);
    held(&mut m, &rows, 0);
    let (_, _, allowed) = check(&mut m, [1.0, 0.0]);
    assert!(allowed);
    let moved = m.work.checks.last().unwrap().moved;
    let mut a = [0.0, 0.0, 0.0, ridge];
    for &(x, _, v) in &rows {
        for (i, p) in [1.0, x].iter().enumerate() {
            for (j, q) in [1.0, x].iter().enumerate() {
                a[i * 2 + j] += v * p * q;
            }
        }
    }
    let (x, y, v) = rows[201];
    let u = crate::oracle::solve(&a, &[1.0, x]);
    let h = v * (u[0] + x * u[1]);
    let pull = v * (1.0 - y) / (1.0 - h);
    let want = rows
        .iter()
        .map(|&(z, _, _)| (pull * (u[0] + z * u[1])).abs())
        .fold(0.0, f64::max);
    assert!((moved - want).abs() < 1e-9 * want, "{moved} {want}");
}

/// Where the weight is not above `u edf`, Pearson's dispersion is unknown and
/// no row is precise: 100 rows of weight 1/100 weigh 1 for two coefficients.
#[test]
fn weights_under_edf_leave_the_dispersion_unknown() {
    let mut m = raw(GlmFamily::Gamma, 1, GlmLink::Log, 1e-9);
    let rows: Vec<_> = (0..100)
        .map(|i| {
            let x = if i % 2 == 0 { 1.0 } else { -1.0 };
            (x, if i % 4 < 2 { 0.5 } else { 1.5 }, 0.01)
        })
        .collect();
    held(&mut m, &rows, 0);
    let (_, _, allowed) = check(&mut m, [0.0, 0.0]);
    assert!(!allowed);
}

/// Five rows that no rule lets commit, one of which would move the fit.
fn few_rows() -> Vec<(f64, f64, f64)> {
    vec![
        (-1.0, 1.0, 1.0),
        (0.0, 2.0, 1.0),
        (1.0, 0.5, 1.0),
        (2.0, 1.5, 1.0),
        (3.0, 1.2, 1.0),
    ]
}

/// The row that would move the fit is looked for only where the check's own
/// rules allow a commit.
#[test]
fn a_check_that_may_not_commit_reads_no_deletion_move() {
    let mut m = raw(GlmFamily::Gamma, 1, GlmLink::Inverse, 1.0);
    held(&mut m, &few_rows(), 0);
    let (_, _, allowed) = check(&mut m, [1.0, 0.0]);
    assert!(!allowed);
    assert_eq!(m.work.checks.last().unwrap().moved, 0.0);
}

/// A replay that passes is latched, whether or not the check commits.
#[test]
fn a_passed_replay_is_latched_without_a_commit() {
    let mut m = raw(GlmFamily::Gamma, 1, GlmLink::Inverse, 1.0);
    held(&mut m, &few_rows(), 2);
    m.beta[0] = vec![1.0, 0.0];
    let (committed, replay, allowed) = check(&mut m, [1.0, 0.0]);
    assert!(!allowed && !committed);
    assert_eq!(replay, 0.0);
    assert!(m.refit[0].replayed);
}

/// While the buffer slides the replay is read at `u φ` too, `φ` from the rows
/// held's Pearson sum over their weight less `edf`: with no intercept, one
/// row of weight 1, `x = 1` and `y = 2` at `b = 0`, a ridge of 1 and nothing
/// frozen, `edf = 1/2`, `φ = 2` and `L² = (1/2)² (1 + 1) / 2`.
#[test]
fn a_sliding_buffers_replay_is_read_at_its_dispersion() {
    let c = GlmCfg {
        adaptive_refit: true,
        standardize: Some(false),
        fit_intercept: false,
        ridge: 1.0,
        link: GlmLink::Log,
        ..cfg_of(GlmFamily::Gamma, 1, 0)
    };
    let mut m = Glm::new(c).unwrap();
    m.work.x = vec![1.0];
    held(&mut m, &[(1.0, 2.0, 1.0)], 1);
    let r = &mut m.refit[0];
    r.frozen = 1;
    r.frozen_gram = vec![0.0];
    r.frozen_score = vec![0.0];
    m.beta[0] = vec![0.5];
    let cfg = m.cfg_at(m.ridge_row(0));
    let fit = (vec![0.0], 1, true);
    let (_, replay) = m.adaptive_check(0, &cfg, Some(&fit), false);
    assert!((replay - 0.5).abs() < 1e-12, "{replay}");
}

/// A fit no row weighs on at all is not installed: under a ridge of `1e300`
/// rows of weight `1e-100` have leverages that are 0 in a double.
#[test]
fn a_fit_no_row_weighs_on_is_not_installed() {
    let c = GlmCfg {
        adaptive_refit: true,
        standardize: Some(false),
        fit_intercept: false,
        ridge: 1e300,
        ..cfg_of(GlmFamily::Poisson, 1, 0)
    };
    let mut m = Glm::new(c).unwrap();
    m.work.x = vec![1.0];
    held(&mut m, &[(1.0, 1.0, 1e-100); 40], 0);
    let cfg = m.cfg_at(m.ridge_row(0));
    let fit = (vec![0.5], 1, true);
    let (committed, _) = m.adaptive_check(0, &cfg, Some(&fit), false);
    assert!(!committed);
    assert_eq!(m.beta[0], [0.0]);
}

/// A second check of `rows` (`[x.., y, w]` each) at the batch fit `b`, the
/// recursion there already, so that the replay passes.
fn check_again(m: &mut Glm, rows: Vec<f64>, b: Vec<f64>) -> (bool, f64) {
    let n = rows.len() / (m.cfg.n_features + 2);
    let r = &mut m.refit[0];
    r.rows = rows;
    r.decay = 1.0;
    r.learned = n as u32;
    r.tried = n as u32 / 2;
    m.beta[0].clone_from(&b);
    let cfg = m.cfg_at(m.ridge_row(0));
    let fit = (b, 1, true);
    let (committed, _) = m.adaptive_check(0, &cfg, Some(&fit), false);
    (committed, m.work.checks.last().unwrap().moved)
}

/// A fit is owned past a move of 1/4, not at it. 64 rows at `x = 0`, one of
/// `y = 67/4` and the rest of `y = 1`, at `b = (1, 0)`: each mean is 1, the
/// leverage of each row `1/64`, the far row's pull `(1 − 67/4) / (63/64) =
/// −16` and its deletion moves the intercept by `16/64`, a `ln μ` of exactly
/// 1/4 at every row. All of it is exact in a double.
#[test]
fn a_move_of_exactly_a_quarter_is_not_ownership() {
    let mut m = raw(GlmFamily::Gamma, 1, GlmLink::Inverse, 1.0);
    let mut rows = vec![0.0, 1.0 + 63.0 / 4.0, 1.0];
    for _ in 0..63 {
        rows.extend([0.0, 1.0, 1.0]);
    }
    let (committed, moved) = check_again(&mut m, rows, vec![1.0, 0.0]);
    assert_eq!(moved, 0.25);
    assert!(committed);
}

/// Two rows of the same Cook's distance to the bit, `(2, 0)` and `(0, 2)`
/// over a design symmetric in the two features: the one that comes first is
/// watched. Deleting it moves the fit by under 1/4 at every row, and the
/// check commits; deleting the other moves a row at `(0, 1000)`, of weight
/// `1e-30`, past it by far. Which of two tied rows is watched is not a
/// promise: this holds the rule as it is.
#[test]
fn of_two_rows_tied_in_cooks_distance_the_first_is_watched() {
    let mut xs = vec![[2.0, 0.0], [0.0, 2.0]];
    for _ in 0..30 {
        xs.extend([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]);
    }
    xs.push([0.0, 1000.0]);
    let mut rows = Vec::new();
    for (i, x) in xs.iter().enumerate() {
        let y = if i < 2 { 1.5 } else { 1.0 };
        let w = if i + 1 == xs.len() { 1e-30 } else { 1.0 };
        rows.extend([x[0], x[1], y, w]);
    }
    let mut m = raw(GlmFamily::Gamma, 2, GlmLink::Inverse, 1.0);
    let (committed, moved) = check_again(&mut m, rows, vec![1.0, 0.0, 0.0]);
    assert!(committed);
    // From the definition: `(G + P) d = x̃ v s / (1 − h)`, each Fisher weight
    // 1 and the score `1 − y`, and the move the largest `|x̃'d|` over the rows.
    let z: Vec<[f64; 3]> = xs.iter().map(|x| [1.0, x[0], x[1]]).collect();
    let mut a = vec![0.0; 9];
    a[4] = 1.0;
    a[8] = 1.0;
    for (n, z) in z.iter().enumerate() {
        let w = if n + 1 == xs.len() { 1e-30 } else { 1.0 };
        for i in 0..3 {
            for j in 0..3 {
                a[i * 3 + j] += w * z[i] * z[j];
            }
        }
    }
    let move_without = |row: usize| {
        let u = crate::oracle::solve(&a, &z[row]);
        let h: f64 = z[row].iter().zip(&u).map(|(z, u)| z * u).sum();
        let pull = (1.0 - 1.5) / (1.0 - h);
        z.iter()
            .map(|z| (pull * (z[0] * u[0] + z[1] * u[1] + z[2] * u[2])).abs())
            .fold(0.0_f64, f64::max)
    };
    let (first, second) = (move_without(0), move_without(1));
    assert!(first < 0.25 && second > 1.0, "{first} {second}");
    assert!((moved - first).abs() < 1e-9 * first, "{moved} {first}");
}
