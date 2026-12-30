//! A singular system is solved raised, and withheld where the raise shows
//! (`raised`'s module docs). The fits are checked against an LU of the
//! system's independent columns (`oracle`).

use super::*;
use crate::{Reason, oracle};

const HUBER: RobustLoss = RobustLoss::Huber { delta: 1.345 };
const MEDIAN: RobustLoss = RobustLoss::Quantile { tau: 0.5 };

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// Every row solves, at a ridge of 0.
fn cfg(k: usize, loss: RobustLoss) -> RobustCfg {
    RobustCfg {
        n_features: k,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(200.0),
        loss,
        ridge: 0.0,
        standardize: false,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        quantile_eps: 1e-3,
        huber_scale: HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows: 0,
        mad_anchor: false,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: crate::HuberNorm::Huber,
    }
}

type Row = (Vec<f64>, f64);

/// `x0`, `x0 + gap z` and a column of scale `small`; the target `x0 + load z
/// + x2 / (2 small)` and noise.
fn rows(n: usize, (gap, load, small): (f64, f64, f64), seed: u64) -> Vec<Row> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let [a, z, c, e] = std::array::from_fn(|_| lcg(&mut s));
            (
                vec![a, a + gap * z, small * c],
                a + load * z + 0.5 * c + 0.2 * e,
            )
        })
        .collect()
}

fn fed(cfg: &RobustCfg, rows: &[Row]) -> (Robust, Vec<Step>) {
    let mut m = Robust::new(cfg.clone()).unwrap();
    let steps = rows
        .iter()
        .map(|(x, y)| m.step(x, &[Some(*y)], 1.0, 1.0))
        .collect();
    (m, steps)
}

fn step_bits(steps: &[Step]) -> Vec<(u64, Reason)> {
    steps
        .iter()
        .map(|s| (s.pred[0].to_bits(), s.withheld))
        .collect()
}

fn reloaded(m: &Robust) -> Robust {
    let bytes = rmp_serde::to_vec(&m.state()).unwrap();
    let mut back = Robust::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
    back.set_min_weight_kish(m.min_weight_kish());
    back
}

/// A copied pair is fitted as the one column it is, beside a column whose
/// scale is far under its own, in every form the solve takes.
#[test]
fn a_copied_pair_takes_nothing_from_a_column_of_small_scale() {
    for loss in [HUBER, MEDIAN] {
        for form in 0..4 {
            let mut c = cfg(3, loss);
            match form {
                1 => c.standardize = true,
                2 => c.fit_intercept = false,
                // `quantile` has no ridge on the sums.
                3 if loss == HUBER => c.ridge_scale = true,
                3 => continue,
                _ => {}
            }
            let what = format!("{loss:?}, form {form}");
            let (m, steps) = fed(&c, &rows(400, (0.0, 0.0, 1e-7), 5));
            assert!(steps[50..].iter().all(|s| s.pred[0].is_finite()), "{what}");
            assert!(m.solve_failures > 0, "{what}: solved as given");
            // The system's own columns but the copy, raw or centred.
            let (cov, off) = (&m.cov[0], usize::from(c.fit_intercept));
            let at = |i: usize, j: usize| {
                if off == 1 {
                    cov.cov(i, j)
                } else {
                    cov.raw(i, j)
                }
            };
            let keep = [off, off + 2];
            let a: Vec<f64> = (0..4).map(|e| at(keep[e / 2], keep[e % 2])).collect();
            let b: Vec<f64> = keep
                .iter()
                .map(|&i| {
                    m.cross[0][i]
                        + if off == 1 {
                            0.0
                        } else {
                            cov.mean(i) * m.ybar[0]
                        }
                })
                .collect();
            let want = oracle::solve(&a, &b);
            let got = &m.coefficients().unwrap()[0][off..];
            let sum = got[0] + got[1];
            assert!((sum - want[0]).abs() < 1e-7, "{what}: {got:?} {want:?}");
            assert!((got[2] / want[1] - 1.0).abs() < 1e-7, "{what}: {got:?}");
            assert!((got[0] - got[1]).abs() < 1e-3, "{what}: split {got:?}");
            // Half of a copy's weight is the data's, all of the other's.
            let shares = m.support_coef().unwrap();
            assert!((shares[0][off + 2] - 1.0).abs() < 1e-3, "{what}");
            assert!((shares[0][off] - 0.5).abs() < 1e-3, "{what}: {shares:?}");
        }
    }
}

/// A target that needs what the raise drops is withheld by name, its
/// coefficients and shares with it, while the model learns on: the residual
/// scale is the withheld fit's own.
#[test]
fn a_needed_difference_past_the_condition_is_withheld_by_name() {
    for loss in [HUBER, MEDIAN] {
        let near = rows(400, (8e-8, 0.6, 1.0), 9);
        let (m, steps) = fed(&cfg(3, loss), &near);
        let late = &steps[100..];
        assert!(
            late.iter()
                .all(|s| s.pred[0].is_nan() && s.withheld == Reason::IllConditioned),
            "{loss:?}"
        );
        assert!(m.coefficients().unwrap()[0].iter().all(|b| b.is_finite()));
        let mut served = vec![0.0; 4];
        assert!(m.served_row_into(0, &mut served));
        assert!(served.iter().all(|b| b.is_nan()), "{loss:?}");
        assert!(m.support_coef().unwrap()[0].iter().all(|s| s.is_nan()));
        // The pooled fit's noise: `0.6 z + 0.2 e`, not the target's.
        let s = m.residual_scale(0).unwrap();
        assert!((0.3..0.55).contains(&s), "{loss:?}: {s}");
        let read = m.predict(&near[0].0, 1.0);
        assert!(read.pred[0].is_nan() && read.withheld == Reason::IllConditioned);

        // The same pair where the target does not need it is served.
        let (_, steps) = fed(&cfg(3, loss), &rows(400, (0.0, 0.6, 1.0), 9));
        assert!(steps[100..].iter().all(|s| s.pred[0].is_finite()));
    }
}

/// Below `min_weight` the row is `min_weight`'s, whatever the fit.
#[test]
fn a_row_short_of_min_weight_names_no_condition() {
    let mut c = cfg(3, HUBER);
    c.min_weight = 200.0;
    c.decay = Decay::Halflife(f64::INFINITY);
    let (_, steps) = fed(&c, &rows(300, (8e-8, 0.6, 1.0), 9));
    assert!(steps[..200].iter().all(|s| s.withheld == Reason::None));
    assert!(
        steps[201..]
            .iter()
            .all(|s| s.withheld == Reason::IllConditioned)
    );
}

/// A state saved while a fit is raised or withheld goes on to the bit, and a
/// row of weight 0 anywhere moves nothing.
#[test]
fn a_raised_and_a_withheld_fit_survive_a_save_and_a_row_of_no_weight() {
    for loss in [HUBER, MEDIAN] {
        for shape in [(0.0, 0.0, 1e-7), (8e-8, 0.6, 1.0), (1e-7, 0.05, 1.0)] {
            let mut c = cfg(3, loss);
            c.max_rows_between_solves = 7;
            let rows = rows(260, shape, 21);
            let (whole, want) = fed(&c, &rows);
            let mut m = Robust::new(c.clone()).unwrap();
            let mut got = Vec::new();
            for (i, (x, y)) in rows.iter().enumerate() {
                if i % 13 == 6 {
                    m = reloaded(&m);
                }
                if i % 9 == 4 {
                    let idle = m.step(x, &[Some(1e3)], 1.0, 0.0);
                    assert_eq!(idle.pred[0].to_bits(), want[i].pred[0].to_bits());
                    assert_eq!(idle.withheld, want[i].withheld);
                    // The step over it is the next row's.
                    got.push(m.step(x, &[Some(*y)], 0.0, 1.0));
                    continue;
                }
                if i % 5 == 0 {
                    m.settle_readiness();
                }
                got.push(m.step(x, &[Some(*y)], 1.0, 1.0));
            }
            assert_eq!(step_bits(&got), step_bits(&want), "{loss:?} {shape:?}");
            let bytes = |m: &Robust| rmp_serde::to_vec(&m.state()).unwrap();
            assert_eq!(bytes(&reloaded(&whole)), bytes(&whole));
        }
    }
}

/// The fit is withheld where its loss passes a tenth of a standard error,
/// `rise ν = 0.01 p V`, and not a bit of the scale sooner.
#[test]
fn the_scale_a_loss_is_withheld_at_is_the_comparisons_own() {
    let mut c = cfg(3, HUBER);
    c.huber_scale = HuberScale::Rms;
    let (mut m, _) = fed(&c, &rows(400, (8e-8, 0.6, 1.0), 9));
    let (a, keep, _) = m.band_system(0, 0);
    let b: Vec<f64> = keep.iter().map(|&i| m.cross[0][i + 1]).collect();
    let judged = FactorWork::default().factor_judged(&a, 3, None, &mut Vec::new());
    let f = judged.factor.unwrap();
    let sol = f.solve(&b, 3, 1);
    // The rise by its definition, through an LU.
    let r: Vec<f64> = (0..3).map(|i| judged.raise * a[i * 4]).collect();
    let mut full: Vec<f64> = (0..9)
        .map(|e| a[(e / 3).max(e % 3) * 3 + (e / 3).min(e % 3)])
        .collect();
    (0..3).for_each(|i| full[i * 4] += r[i]);
    let rb: Vec<f64> = r.iter().zip(&sol).map(|(r, b)| r * b).collect();
    let d = oracle::solve(&full, &rb);
    let rise = oracle::sum((0..3).map(|i| r[i] * d[i] * (sol[i] + d[i])));
    let nu = m.cov[0].n_kish().unwrap() - 4.0;

    let mut ill = |s2: f64| {
        m.sig2[0] = s2;
        let mut sys = SolvedSystem::as_given(f.clone(), 0.0);
        m.judge_raised(
            0,
            &mut sys,
            judged.refused,
            judged.raise,
            (&a, &b, &sol),
            1.0,
        );
        sys.ill
    };
    let (mut lo, mut hi) = (1e-12f64.to_bits(), 1e12f64.to_bits());
    assert!(ill(f64::from_bits(lo)) && !ill(f64::from_bits(hi)));
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if ill(f64::from_bits(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let want = rise * nu / (0.01 * 4.0);
    let got = f64::from_bits(hi);
    // The LU's own error at the raised system's condition, about 1e12.
    assert!((got / want - 1.0).abs() < 1e-3, "{got} for {want}");
    // No scale, no error to measure by.
    assert!(!ill(0.0));
}

/// `V`, the variance of a fitted value times its rows over its leverage, is
/// the quantile's own at normal errors, `τ(1 − τ) / φ(z_τ)²`.
#[test]
fn a_quantile_fits_variance_is_its_sandwichs() {
    for (tau, want) in [(0.5, std::f64::consts::FRAC_PI_2), (0.9, 2.9222)] {
        let mut c = cfg(2, RobustLoss::Quantile { tau });
        c.decay = Decay::Halflife(f64::INFINITY);
        let mut m = Robust::new(c).unwrap();
        let mut s = 77;
        for _ in 0..20_000 {
            let e: f64 = (0..12).map(|_| 0.5 * lcg(&mut s)).sum();
            let x = [lcg(&mut s), lcg(&mut s)];
            m.step(&x, &[Some(x[0] - x[1] + 3.0 * e)], 1.0, 1.0);
        }
        // `e` has variance 12 · (1/4) · (1/3) = 1.
        let v = m.unit_variance(0).unwrap() / 9.0;
        assert!((v / want - 1.0).abs() < 0.1, "{tau}: {v} for {want}");
    }
}

/// A state saved before the fit learned from its own prediction learns from
/// the output's: it withholds nothing.
#[test]
fn a_fit_that_learns_from_its_output_is_not_withheld() {
    let mut c = cfg(3, HUBER);
    c.min_weight_holds_learning = true;
    let (_, steps) = fed(&c, &rows(300, (8e-8, 0.6, 1.0), 9));
    assert!(steps[100..].iter().all(|s| s.pred[0].is_finite()));
}

/// Of two feature sets, only the one that holds the pair is withheld.
#[test]
fn a_set_without_the_pair_is_served() {
    let mut c = cfg(3, HUBER);
    c.feature_sets = vec![("pair".into(), vec![0, 1, 2]), ("one".into(), vec![0, 2])];
    let (_, steps) = fed(&c, &rows(400, (8e-8, 0.6, 1.0), 9));
    for s in &steps[100..] {
        assert!(s.pred[0].is_nan() && s.pred[1].is_finite());
        assert_eq!(s.withheld, Reason::IllConditioned);
    }
}

/// The ridge's shortcut answers as the long way does, whatever the scales
/// the system is divided by.
#[test]
fn the_ridges_shortcut_changes_no_answer() {
    use crate::solve::condition_switches::{SHORTCUT_OFF, SHORTCUTS};
    for loss in [HUBER, MEDIAN] {
        for (standardize, ridge) in [(false, 1e-6), (true, 1e-6), (true, 1e-13)] {
            for shape in [(0.0, 0.0, 1e-3), (1e-7, 0.5, 1.0), (0.3, 0.5, 1.0)] {
                let mut c = cfg(3, loss);
                (c.standardize, c.ridge) = (standardize, ridge);
                let rows = rows(300, shape, 31);
                SHORTCUTS.with(|n| n.set(0));
                let (a, short) = fed(&c, &rows);
                if ridge == 1e-6 {
                    assert!(SHORTCUTS.with(std::cell::Cell::get) > 200);
                }
                SHORTCUT_OFF.with(|o| o.set(true));
                let (b, long) = fed(&c, &rows);
                SHORTCUT_OFF.with(|o| o.set(false));
                assert_eq!(step_bits(&short), step_bits(&long), "{loss:?} {shape:?}");
                assert!(a == b);
            }
        }
    }
}
