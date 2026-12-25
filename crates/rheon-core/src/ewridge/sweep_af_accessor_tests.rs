//! The model's small reads: residual moments, Kish's size per target, the
//! memory it says it will take, and the trait's forwarding of each.

use super::sweep_af_support_tests::*;
use super::*;
use crate::OnlineModel;

/// The working space a model keeps between rows holds nothing of the fit:
/// it compares equal, whatever it holds, and prints as its name.
#[test]
fn the_working_space_is_no_part_of_a_model() {
    assert!(SystemKept::default() == SystemKept::default());
    assert_eq!(format!("{:?}", SystemKept::default()), "SystemKept");
    let mut m = EwRidge::new(cfg(2, 1)).unwrap();
    feed(&mut m, &rows(30, 2, 1, 1));
    assert!(m.clone() == m);
}

/// The residual moments are the weighted mean of the prequential squared
/// residuals and its weight: each row with a target and a prediction adds
/// `e²` at its decayed weight, and the weight ages on every row. Setting
/// them replaces both.
#[test]
fn the_residual_moments_are_the_weighted_mean_of_squared_errors() {
    let data = rows(60, 2, 2, 2);
    let mut m = EwRidge::new(cfg(2, 2)).unwrap();
    let out = feed(&mut m, &data);
    let aged = aged_weights(&data, 8.0);
    let (wsig, sig2) = m.residual_moments();
    let (wsig, sig2) = (wsig.to_vec(), sig2.to_vec());
    for t in 0..2 {
        let (mut sw, mut swe) = (0.0, 0.0);
        for ((r, o), a) in data.iter().zip(&out).zip(&aged) {
            if let Some(y) = r.y[t]
                && o.pred[t].is_finite()
            {
                let e = y - o.pred[t];
                sw += a;
                swe += a * e * e;
            }
        }
        assert_close(wsig[t], sw, 1e-12, "weight");
        assert_close(sig2[t], swe / sw, 1e-12, "mean square");
    }
    m.set_residual_moments(vec![2.0, 3.0], vec![5.0, 7.0]);
    let (wsig, sig2) = m.residual_moments();
    assert_eq!(wsig, [2.0, 3.0]);
    assert_eq!(sig2, [5.0, 7.0]);
}

/// Kish's size of a target's errors is `(Σw)² / Σw²` over the rows it is
/// present on, at their decayed weights, and `None` for a target with no
/// row. The wrappers' trait read is the same list.
#[test]
#[allow(clippy::needless_range_loop)]
fn a_targets_kish_size_is_over_its_own_rows() {
    let mut data = rows(60, 2, 3, 3);
    for r in &mut data {
        r.y[2] = None;
    }
    let mut m = EwRidge::new(cfg(2, 3)).unwrap();
    feed(&mut m, &data);
    let aged = aged_weights(&data, 8.0);
    let got = m.target_kish();
    assert_eq!(got.len(), 3);
    for t in 0..2 {
        let (mut s, mut q) = (0.0, 0.0);
        for (r, a) in data.iter().zip(&aged) {
            if r.y[t].is_some() {
                s += a;
                q += a * a;
            }
        }
        assert_close(got[t].unwrap(), s * s / q, 1e-12, "kish");
    }
    assert_eq!(got[2], None);
    assert_eq!(OnlineModel::support_kish(&m), Some(got));
}

/// The noise-gate form set through the model's trait is the one it reads,
/// and only the bound has a spread deflator to hand back.
#[test]
fn the_trait_sets_the_form_and_the_bound_alone_deflates_the_spread() {
    let mut m = EwRidge::new(cfg(2, 1)).unwrap();
    feed(&mut m, &rows(30, 2, 1, 4));
    let mut eps = Vec::new();
    assert!(!OnlineModel::spread_inflation_into(&m, &mut eps));
    OnlineModel::set_inflation_form(&mut m, crate::InflationForm::Bound);
    assert_eq!(m.inflation_form(), crate::InflationForm::Bound);
    assert!(OnlineModel::spread_inflation_into(&m, &mut eps));
    assert_eq!(eps.len(), 1);
}

/// A fit solved past the condition at which a solve keeps a digit is the
/// model's own reason for having no number; any other fit has none.
#[test]
fn an_ill_conditioned_fit_is_the_models_own_reason() {
    let mut c = cfg(3, 1);
    c.ridge = vec![0.0];
    c.decay = Decay::Halflife(f64::INFINITY);
    let mut m = EwRidge::new(c).unwrap();
    assert_eq!(OnlineModel::own_reason(&m), crate::Reason::None);
    let mut s = 278u64;
    let mut ill = false;
    // `x1 = x0 + 1e-11 b`: a correlation matrix conditioned past `1/u`, so
    // the solve that rounding lets through is withheld.
    for i in 0..800 {
        let (a, b, d) = (lcg(&mut s), lcg(&mut s), lcg(&mut s));
        let x = [2.0 + a, 2.0 + a + 1e-11 * b, -1.0 + d];
        let y = 0.7 + x[0] - 2.0 * x[1] + 0.5 * x[2] + 0.1 * lcg(&mut s);
        m.step(&x, &[Some(y)], f64::from(u8::from(i > 0)), 1.0);
        if m.ill_conditioned() {
            ill = true;
            break;
        }
    }
    assert!(ill, "no solve was withheld");
    assert_eq!(OnlineModel::own_reason(&m), crate::Reason::IllConditioned);
}

/// A window's bytes are what its ring of snapshots holds, growing with the
/// rows in it, and 0 with no window; a window whose every row has aged out
/// says it has emptied.
#[test]
fn a_window_counts_its_bytes_and_says_when_it_has_emptied() {
    let mut plain = EwRidge::new(cfg(2, 1)).unwrap();
    let mut c = cfg(2, 1);
    c.window = Some(100.0);
    let mut m = EwRidge::new(c).unwrap();
    let data = rows(20, 2, 1, 6);
    feed(&mut plain, &data);
    assert_eq!(plain.window_bytes(), 0);
    let mut sizes = Vec::new();
    for (i, r) in data.iter().enumerate() {
        m.stamp_next(crate::Stamp::from(i as f64));
        m.step(&r.x, &r.y, f64::from(u8::from(i > 0)), r.w);
        sizes.push(m.window_bytes());
        assert!(!m.window_emptied());
    }
    assert!(sizes[4] > 1);
    assert!(sizes[19] > sizes[4]);
    m.stamp_next(crate::Stamp::from(1000.0));
    assert!(m.window_emptied());
}

/// The bytes a first solve adds: for each slot the coefficients, the
/// support and `edf` and the system's index (`2k + 2` numbers of 9 bytes and
/// two headers of 5); under `evidence` the posterior covariance and
/// `3k + 4` more with five headers; under a kept factor each system's
/// `k² + 3k + 4` numbers and five headers; and five headers for the lists.
/// Nothing once solved.
#[test]
fn the_first_solves_bytes_are_counted_per_slot() {
    // k = 3 (two features and the intercept), two targets, three ridges.
    let mut c = cfg(2, 2);
    c.ridge = vec![0.1, 1.0, 10.0];
    c.solve_every = 1e9;
    let m = EwRidge::new(c.clone()).unwrap();
    let slot = (2 * 3 + 2) * 9 + 2 * 5;
    assert_eq!(m.unsolved_fit_bytes(), 6 * slot + 5 * 5);

    let mut kept = EwRidge::new(c.clone()).unwrap();
    kept.set_keep_factor(true);
    let system = (3 * 3 + 3 * 3 + 4) * 9 + 5 * 5;
    assert_eq!(kept.unsolved_fit_bytes(), 6 * slot + 5 * 5 + 2 * 3 * system);

    let mut ev = c.clone();
    ev.ridge = vec![0.0];
    ev.evidence = Some(EvidenceCfg::ml2());
    let ev = EwRidge::new(ev).unwrap();
    let per_slot = slot + (3 * 3 + 3 * 3 + 4) * 9 + 5 * 5;
    assert_eq!(ev.unsolved_fit_bytes(), 2 * per_slot + 5 * 5);
}

/// The count is at least what the first solve adds to the saved state, and
/// is 0 once it has solved.
#[test]
fn the_counted_bytes_cover_what_the_first_solve_adds() {
    for (keep, evidence) in [(false, false), (true, false), (false, true)] {
        let mut c = cfg(3, 2);
        c.ridge = if evidence { vec![0.0] } else { vec![0.1, 1.0] };
        c.evidence = evidence.then(EvidenceCfg::ml2);
        c.min_weight = 6.0;
        let mut m = EwRidge::new(c).unwrap();
        m.set_keep_factor(keep);
        let data = rows(40, 3, 2, 7);
        let size = |m: &EwRidge| rmp_serde::to_vec(&m.state()).unwrap().len() as u64;
        let mut before = (size(&m), m.unsolved_fit_bytes());
        for (i, r) in data.iter().enumerate() {
            m.step(&r.x, &r.y, f64::from(u8::from(i > 0)), r.w);
            if m.beta.is_some() {
                break;
            }
            before = (size(&m), m.unsolved_fit_bytes());
        }
        assert!(m.beta.is_some(), "solved");
        assert_eq!(m.unsolved_fit_bytes(), 0);
        assert!(
            size(&m) <= before.0 + before.1,
            "keep {keep} evidence {evidence}: {} > {} + {}",
            size(&m),
            before.0,
            before.1
        );
    }
}
