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
/// the prior worth the 41 rows the mean first counts; where it hid them the fit
/// starts again.
#[test]
fn rows_the_factor_resolves_are_kept_and_the_rest_start_again() {
    for (w, kept) in [(1e-10, true), (1e-13, true), (1e-17, false), (1e-40, false)] {
        let mut s = 7;
        let mut m = saved(w, 40, f64::INFINITY, None, &mut s);
        assert!(off(&m, None).1 > 1.9, "the prior held the fit");
        let (x, y) = row(&mut s);
        m.step(&x, &[Some(y)], 1.0, w);
        let end = off(&m, None).1;
        assert!(!kept || end < 1.2, "{w:e}: {end}");
        let unit = m.prior_unit();
        assert_eq!(unit.0, unit.1, "the prior is sized at the mean");
        assert_eq!(m.take_started_again(), !kept, "{w:e}");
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

/// A number's bits, one NaN for all.
fn bits(v: &[f64]) -> Vec<u64> {
    let one = |v: &f64| if v.is_nan() { f64::NAN } else { *v }.to_bits();
    v.iter().map(one).collect()
}

/// The restart is whole: from the row that starts the fit again the model is
/// a new one fed that row first, to the bit of its state and of all it
/// reports, so `weight_sum`, a floor of either kind and the noise gate count
/// that row and the ones after it alone. The row before it on the scale,
/// whose rows the factor resolves, keeps every sum.
#[test]
fn a_fit_that_starts_again_is_a_new_model_from_that_row() {
    let prior = Some([0.5, 0.3, -0.2]);
    for (half_life, form, kish) in [
        (f64::INFINITY, crate::InflationForm::Bound, true),
        (f64::INFINITY, crate::InflationForm::InSample, false),
        (20.0, crate::InflationForm::Bound, false),
        (20.0, crate::InflationForm::InSample, true),
    ] {
        let w = 1e-17;
        let mut s = 7;
        let mut m = saved(w, 40, half_life, prior, &mut s);
        m.cfg.min_weight = if kish { 3.0 } else { 3.0 * w };
        m.set_min_weight_kish(kish);
        m.set_inflation_form(form);
        m.set_inflation_limit(1.5);
        if form.is_bound() {
            m.start.open(0);
        }
        let mut fresh = Rls::new(m.cfg.clone()).unwrap();
        fresh.set_min_weight_kish(kish);
        fresh.set_inflation_form(form);
        fresh.set_inflation_limit(1.5);
        let what = format!("{half_life} {form:?} {kish}");
        for i in 0..60 {
            let (x, y) = row(&mut s);
            let got = m.step(&x, &[Some(y)], 1.0, w);
            let want = fresh.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, w);
            assert_eq!(m.take_started_again(), i == 0, "{what} row {i}");
            assert!(!fresh.take_started_again());
            assert_eq!(m, fresh, "{what} row {i}");
            if i == 0 {
                assert!(got.n_eff > 15.0 * w, "{what}: the rows before it");
                assert!(got.pred[0].is_finite(), "{what}: served by them");
                assert_eq!(m.n_eff(), w, "{what}: the row alone");
                assert_eq!(m.start.is_closed(0), form.is_bound(), "{what}");
                continue;
            }
            assert_eq!(got.n_eff.to_bits(), want.n_eff.to_bits());
            assert_eq!(bits(&got.pred), bits(&want.pred), "{what} row {i}");
            // The floor of 3 rows, read before the row: withheld on the two
            // rows after the first, served with 3 or more held.
            if i < 3 {
                assert!(got.pred[0].is_nan(), "{what} row {i}");
            }
            if half_life.is_infinite() && i >= 3 {
                assert!(got.pred[0].is_finite(), "{what} row {i}");
            }
        }
    }
}

/// The other side: a fit whose rows the factor resolves keeps every sum.
#[test]
fn a_fit_that_goes_on_keeps_its_weight() {
    let w = 1e-13;
    let mut s = 7;
    let mut m = saved(w, 40, f64::INFINITY, None, &mut s);
    let held = m.held_rows();
    let (x, y) = row(&mut s);
    m.step(&x, &[Some(y)], 1.0, w);
    assert!(!m.take_started_again());
    assert!((m.n_eff() / (41.0 * w) - 1.0).abs() < 1e-14);
    assert!((m.held_rows() - held - 1.0).abs() < 1e-12);
    assert!(m.seen);
}

/// A row with no number for the prior it would start from leaves the model
/// going on, where the row twice its weight starts it again.
#[test]
fn a_prior_that_is_no_number_starts_nothing() {
    // `delta * w` is under the least double, or twice it.
    let tiny = f64::from_bits(1);
    for (w, again) in [(0.4e-100, false), (2e-100, true)] {
        let mut s = 7;
        let mut m = saved(1e-90, 3, f64::INFINITY, None, &mut s);
        m.cfg.delta = tiny / 1e-100;
        m.r.fill(0.0);
        for i in 0..3 {
            m.r[base(3, i) + i] = m.cfg.delta.sqrt();
        }
        assert_eq!(m.resize(1.0, 0.5, 1.0, w) == Resized::StartAgain, again);
    }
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

/// The features of a stream, and the truth its targets are of.
#[derive(Debug, Clone, Copy)]
enum Kind {
    /// Both features of size 1.
    Even,
    /// Features of 300 and 0.03, their coefficients to match.
    Scales,
    /// The second the first plus a hundredth of its own.
    Collinear,
}

impl Kind {
    fn truth(self) -> [f64; 3] {
        match self {
            Kind::Scales => [0.5, 2.0 / 300.0, -1.0 / 0.03],
            Kind::Even | Kind::Collinear => [0.5, 2.0, -1.0],
        }
    }

    /// `[1, x_1, x_2]` and the target, under noise of 0.1.
    fn row(self, s: &mut u64) -> ([f64; 3], f64) {
        let (a, b) = (2.0 * draw(s), 2.0 * draw(s));
        let z = match self {
            Kind::Even => [1.0, a, b],
            Kind::Scales => [1.0, 300.0 * a, 0.03 * b],
            Kind::Collinear => [1.0, a, a + 0.01 * b],
        };
        let t = self.truth();
        (z, z[0] * t[0] + z[1] * t[1] + z[2] * t[2] + 0.1 * draw(s))
    }
}

/// What a state saved without its mean predicts over the 300 rows after it.
struct After {
    /// The fit started again, at a row learned.
    again: bool,
    /// The furthest a prediction is from the least squares of every row
    /// under the prior the model says it holds, over the targets' own size.
    off: f64,
    /// The furthest a coefficient is from that fit's, over the truth's.
    coef: f64,
}

/// `rows` rows of weight `w` under a prior of one row of weight 1, saved
/// without a mean, then 300 more: the fit after each held to the normal
/// equations of the same rows at weights over `w`, which `f64` holds well
/// and `crate::oracle`'s LU solves.
fn after(kind: Kind, w: f64, rows: usize, half_life: f64, seed: u64) -> After {
    let mut s = seed;
    let mut m = saved(w, 0, half_life, None, &mut s);
    m.cfg.delta = 1.0 / w;
    m = Rls::new(m.cfg.clone()).unwrap();
    let lam = 0.5_f64.powf(1.0 / half_life);
    let (mut a, mut b) = ([0.0; 9], [0.0; 3]);
    let mut out = After {
        again: false,
        off: 0.0,
        coef: 0.0,
    };
    let mut size = 0.0_f64;
    for n in 0..rows + 300 {
        if n == rows {
            m.cfg.delta = 1.0;
            m.prior_unit = None;
        }
        let (z, y) = kind.row(&mut s);
        m.step(&z[1..], &[Some(y)], 1.0, w);
        for i in 0..3 {
            for j in 0..3 {
                a[3 * i + j] = lam * a[3 * i + j] + z[i] * z[j];
            }
            b[i] = lam * b[i] + z[i] * y;
        }
        size = size.max(y.abs());
        if n < rows {
            continue;
        }
        if m.take_started_again() {
            out.again = true;
            return out;
        }
        let prior = m.faded.unwrap() * m.prior_unit().1 / w;
        let mut p = a;
        for i in 0..3 {
            p[4 * i] += prior;
        }
        let want = crate::oracle::solve(&p, &b);
        let (z, _) = kind.row(&mut s.clone());
        let got = &m.coefficients()[0];
        let d: f64 = (0..3).map(|i| z[i] * (got[i] - want[i])).sum();
        out.off = out.off.max(d.abs() / size);
        for i in 0..3 {
            let c = (got[i] - want[i]).abs() / kind.truth()[i].abs();
            out.coef = out.coef.max(c);
        }
    }
    out
}

/// Both sides of the line on features of size 1, of sizes four decades
/// apart, and collinear to a hundredth, and under a decay: just past it the
/// rows are kept and the fit is the exact one's to the digits the old prior
/// left it (`w / 2e-16` of them), and under it every stream starts again,
/// where at 40 rows of `1e-14` and at a half-life of 200 rows the factor
/// still held some of them. The line grows with the rows held.
#[test]
fn both_sides_of_the_line_on_features_of_any_shape() {
    let inf = f64::INFINITY;
    for (kind, rows, half_life, kept, digits, lost) in [
        (Kind::Even, 40, inf, 3e-14, 0.02, 1e-14),
        (Kind::Even, 1000, inf, 1e-12, 2e-4, 3e-13),
        (Kind::Even, 1000, 200.0, 1e-12, 2e-5, 3e-13),
        (Kind::Even, 1000, 200.0, 1e-12, 2e-5, 3e-14),
        (Kind::Even, 1000, 20.0, 1e-14, 1e-13, 1e-18),
        (Kind::Scales, 40, inf, 3e-14, 0.02, 1e-14),
        (Kind::Scales, 1000, inf, 1e-12, 1e-2, 3e-13),
        (Kind::Collinear, 40, inf, 3e-14, 0.04, 1e-15),
        (Kind::Collinear, 1000, inf, 1e-12, 3e-3, 3e-13),
    ] {
        for seed in [7, 1007, 2007] {
            let what = format!("{kind:?} {rows} {half_life} {seed}");
            let on = after(kind, kept, rows, half_life, seed);
            assert!(!on.again, "{what} at {kept:e}");
            assert!(on.coef < digits, "{what} at {kept:e}: {}", on.coef);
            assert!(on.off < digits, "{what} at {kept:e}: {}", on.off);
            assert!(after(kind, lost, rows, half_life, seed).again, "{what}");
        }
    }
}
