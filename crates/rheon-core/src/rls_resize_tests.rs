//! `rls`'s prior taken down to the rows' own size in a state saved before
//! the size was kept, whose prior is worth rows of weight 1 beside rows of
//! `1e-16` and less.

use super::*;
use crate::OnlineModel;
use crate::own_size::{hidden, rows_of, unresolved};

const TRUTH: [f64; 3] = [2.0, -1.0, 0.5];

/// A number in `(-1, 1)`.
fn draw(s: &mut u64) -> f64 {
    *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (*s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// A row of the truth under noise of 0.1.
fn row(s: &mut u64) -> ([f64; 2], f64) {
    let x = [2.0 * draw(s), 2.0 * draw(s)];
    let y = TRUTH[0] * x[0] + TRUTH[1] * x[1] + TRUTH[2] + 0.1 * draw(s);
    (x, y)
}

/// `rows` rows of weight `w` under a prior of one row of weight 1, with no
/// mean kept: a model whose prior is worth `1 / w` of its own rows holds the
/// same factor, and is then given the state's own `delta`.
fn saved(w: f64, rows: usize, half_life: f64, prior: Option<[f64; 3]>, s: &mut u64) -> Rls {
    let cfg = RlsCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(half_life),
        delta: 1.0 / w,
        coef_prior: prior.map(|p| vec![vec![p[2], p[0], p[1]]]),
        min_weight: 0.0,
        constraints: None,
    };
    let mut m = Rls::new(cfg).unwrap();
    for _ in 0..rows {
        let (x, y) = row(s);
        m.step(&x, &[Some(y)], 1.0, w);
    }
    m.cfg.delta = 1.0;
    m.prior_unit = None;
    m
}

/// The furthest a coefficient of `m` is outside the range from its prior to
/// the truth, and the furthest from the truth.
fn off(m: &Rls, prior: Option<[f64; 3]>) -> (f64, f64) {
    let p = prior.unwrap_or([0.0; 3]);
    let b = &m.coefficients()[0];
    let b = [b[1], b[2], b[0]];
    let mut worst = (0.0_f64, 0.0_f64);
    for i in 0..3 {
        let (lo, hi) = (p[i].min(TRUTH[i]), p[i].max(TRUTH[i]));
        assert!(b[i].is_finite());
        worst.0 = worst.0.max(lo - b[i]).max(b[i] - hi);
        worst.1 = worst.1.max((b[i] - TRUTH[i]).abs());
    }
    worst
}

/// The rows were folded below the prior's last digit, their right-hand sides
/// were not: taking the prior down to their size left a factor of rounding
/// under them, and coefficients of 10 to 6,000, or a prior that never came
/// down and a fit that stayed at it. The coefficients now stay by the range
/// from the prior to the truth, and 300 rows on are at the truth.
#[test]
fn a_prior_that_hid_its_rows_comes_down_to_a_fit() {
    for prior in [None, Some([0.5, 0.3, -0.2])] {
        for half_life in [f64::INFINITY, 200.0, 20.0] {
            for w in [1e-12, 3e-14, 1e-15, 1e-16, 1e-18, 1e-30] {
                for rows in [40, 1000] {
                    let mut s = 7;
                    let mut m = saved(w, rows, half_life, prior, &mut s);
                    let what = format!("{prior:?} {half_life} {w:e} {rows}");
                    for i in 0..300 {
                        let (x, y) = row(&mut s);
                        m.step(&x, &[Some(y)], 1.0, w * (1.0 + 0.5 * draw(&mut s)));
                        let out = off(&m, prior).0;
                        assert!(out < 1.5, "{what} row {i}: {out} past the range");
                    }
                    let end = off(&m, prior).1;
                    assert!(end < 0.3, "{what}: {end} from the truth");
                }
            }
        }
    }
}

/// Both sides of the condition, at the first row after the load: rows the
/// prior left digits of are kept, and the fit is halfway to theirs at once,
/// the prior worth the 41 rows the mean first counts; rows it hid leave the
/// prior.
#[test]
fn rows_the_factor_resolves_are_kept_and_the_rest_leave_the_prior() {
    for (w, kept) in [(1e-10, true), (1e-13, true), (1e-17, false), (1e-40, false)] {
        let mut s = 7;
        let mut m = saved(w, 40, f64::INFINITY, None, &mut s);
        assert!(off(&m, None).1 > 1.9, "the prior held the fit");
        let (x, y) = row(&mut s);
        m.step(&x, &[Some(y)], 1.0, w);
        let end = off(&m, None).1;
        assert_eq!(end < 1.2, kept, "{w:e}: {end}");
        let unit = m.prior_unit();
        assert_eq!(unit.0, unit.1, "the prior is sized at the mean");
        let alone = m.r[0] == (m.cfg.delta * unit.0).sqrt() && m.r[1] == 0.0;
        assert_eq!(alone, !kept, "{w:e}");
    }
}

/// `4u · rows` of the pivot's square is the line, the line itself within it.
#[test]
fn a_pivot_within_its_rounding_is_unresolved() {
    let line = 2.0 * f64::EPSILON * 8.0 * 3.0;
    assert!(unresolved(line, 3.0, 8.0));
    assert!(!unresolved(line.next_up(), 3.0, 8.0));
    assert!(unresolved(0.0, 3.0, 0.0) && !unresolved(1e-300, 3.0, 0.0));
}

/// Rows are hidden where a row's weight is within the rounding of the folds
/// at the old size and no pivot holds more of them than of the prior: each
/// of the two on its line and just past it.
#[test]
fn rows_are_hidden_by_a_prior_that_outweighs_them() {
    let line = 2.0 * f64::EPSILON * 8.0 * 3.0;
    let at = |typical: f64, r: f64| hidden(8.0 * typical, 8.0, 3.0, 2.0, [1.0, r].into_iter());
    assert!(at(line, 2.0));
    assert!(!at(line.next_up(), 2.0));
    assert!(!at(line, 2.0_f64.next_up()));
    assert!(!at(line, f64::NAN));
    // A count of 1 is one row's, and one under it is no rows'.
    assert_eq!(rows_of(1.0, 6.0, 2.0), 1.0);
    assert_eq!(rows_of(1.0_f64.next_down(), 6.0, 2.0), 3.0);
}

/// Weights of 1 and of `1e-20` in turn, with the mean kept: the prior is
/// re-sized at rows of either and hides none, so the rows learned stay in
/// the factor and the fit is the truth.
#[test]
fn a_light_row_among_heavy_ones_leaves_them_in_the_factor() {
    for half_life in [f64::INFINITY, 20.0] {
        let mut s = 7;
        let mut m = saved(1.0, 0, half_life, None, &mut s);
        for i in 0..200 {
            let (x, y) = row(&mut s);
            m.step(&x, &[Some(y)], 1.0, if i % 2 == 0 { 1.0 } else { 1e-20 });
            assert!(m.r[1] != 0.0, "{half_life} row {i}: the prior alone");
        }
        let end = off(&m, None).1;
        assert!(end < 0.1, "{half_life}: {end}");
    }
}

/// One coordinate of `R = diag(2)`: what is taken out leaves a pivot past
/// the line, on it, or was no number.
#[test]
fn a_downdate_says_what_it_left() {
    let take = |rii: f64, z: f64, rows: f64| {
        let (mut r, mut z) = (vec![rii], [z]);
        let (mut u, mut y) = (vec![vec![1.0]], [0.0]);
        downdate(&mut r, &mut z, &mut u, &mut y, 0, rows)
    };
    let eps = f64::EPSILON;
    // `(2 − z)(2 + z)` at `z = 2 − 16ε` is `64ε` of 4 to the first order.
    let z = 2.0 - 16.0 * eps;
    assert_eq!(take(2.0, z, 7.0), TakenOut::Whole);
    assert_eq!(take(2.0, z, 9.0), TakenOut::Unresolved);
    assert_eq!(take(2.0, 2.0, 1.0), TakenOut::Unresolved);
    assert_eq!(take(2.0, 3.0, 1.0), TakenOut::Unresolved);
    assert_eq!(take(2.0, f64::NAN, 1.0), TakenOut::Refused);
    assert_eq!(take(0.0, 1.0, 1.0), TakenOut::Refused);
    assert_eq!(take(f64::INFINITY, 1.0, 1.0), TakenOut::Refused);
}

/// The prior that replaces a factor is the one a fresh model starts from.
#[test]
fn the_prior_alone_is_a_fresh_models() {
    let prior = Some([0.5, 0.3, -0.2]);
    let mut s = 7;
    let mut m = saved(1e-18, 40, f64::INFINITY, prior, &mut s);
    assert!(m.prior_alone(0.25, 4.0));
    let fresh = Rls::new(m.cfg.clone()).unwrap();
    assert_eq!((&m.r, &m.u), (&fresh.r, &fresh.u));
    for (t, w) in [(0.0, 1.0), (f64::INFINITY, 1.0), (1.0, f64::NAN)] {
        assert!(!m.prior_alone(t, w));
        assert_eq!((&m.r, &m.u), (&fresh.r, &fresh.u), "nothing changed");
    }
}
