//! The coefficients as the next row is served, the share of a band's rows
//! a CUSUM is told of, and what a loaded state keeps.

use super::*;
use crate::OnlineModel;

fn cfg(refit_rows: u32) -> RobustCfg {
    RobustCfg {
        n_features: 2,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(60.0),
        loss: RobustLoss::Quantile { tau: 0.8 },
        ridge: 1e-3,
        standardize: false,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        quantile_eps: 0.2,
        huber_scale: HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows,
        mad_anchor: true,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: crate::HuberNorm::Huber,
    }
}

fn stream(n: usize) -> Vec<([f64; 2], [Option<f64>; 2])> {
    let mut s = 19u64;
    let mut u = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let x = [2.0 * u() - 1.0, 3.0 * u()];
            let y = [
                Some(1.0 + 2.0 * x[0] - x[1] - u().ln()),
                Some(-2.0 + x[1] - 3.0 * u().ln()),
            ];
            (x, y)
        })
        .collect()
}

/// A slot's served coefficients give the next row's prediction, its target's
/// level in the intercept. A row of the wrong length, and a model with no fit,
/// give nothing and leave the row as it was.
#[test]
fn a_slots_served_coefficients_give_the_next_rows_prediction() {
    let c = cfg(0);
    let mut m = Robust::new(c.clone()).unwrap();
    let mut untouched = [7.0; 3];
    assert!(!m.served_row_into(0, &mut untouched));
    assert_eq!(untouched, [7.0; 3]);
    for (x, y) in stream(200) {
        m.step(&x, &y, 1.0, 1.0);
    }
    assert!(!m.served_row_into(0, &mut untouched[..2]));
    assert!(!m.served_row_into(2, &mut untouched));
    assert_eq!(untouched, [7.0; 3]);
    let rows: Vec<[f64; 3]> = (0..2)
        .map(|slot| {
            let mut row = [f64::NAN; 3];
            assert!(m.served_row_into(slot, &mut row), "{slot}");
            row
        })
        .collect();
    let levels: Vec<f64> = (0..2)
        .map(|slot| rows[slot][0] - m.coefficients().expect("a fit")[slot][0])
        .collect();
    assert!(levels.iter().all(|l| l.abs() > 1e-6), "{levels:?}");
    assert!((levels[0] - levels[1]).abs() > 1e-6, "{levels:?}");
    let x = [0.4, 1.3];
    let out = m.step(&x, &[None, None], 1.0, 1.0);
    for (slot, row) in rows.iter().enumerate() {
        let want = row[0] + row[1] * x[0] + row[2] * x[1];
        assert!((out.pred[slot] - want).abs() < 1e-9, "{slot}: {want}");
    }
}

/// A CUSUM is told `p / (12 τ (1 − τ))` of each row absorbed, no more than
/// all of it: `p` the band's share of the target's weight, over least-squares
/// rows no more than twice the shorter side of the quantile; 0 where the level
/// is read from every row, and for a target of no weight.
#[test]
fn a_cusum_is_told_the_bands_share_of_a_row() {
    let of = |scale: HuberScale, tau: f64, refit: u32, newton: bool| {
        let mut c = cfg(refit);
        (c.huber_scale, c.loss) = (scale, RobustLoss::Quantile { tau });
        let mut m = Robust::new(c).unwrap();
        for (x, y) in stream(if newton { 200 } else { 2 }) {
            m.step(&x, &y, 1.0, 1.0);
        }
        assert_eq!(m.row_band(0, 1.0).is_some(), newton, "{tau} {newton}");
        m
    };
    let near = |got: f64, want: f64| assert!((got - want).abs() < 1e-12, "{got} against {want}");
    let q = |tau: f64| 12.0 * tau * (1.0 - tau);
    // Newton rows: the band's share as it is.
    for (scale, refit) in [(HuberScale::Rms, 0), (HuberScale::Mad, 100_000)] {
        for tau in [0.2, 0.8] {
            let mut m = of(scale, tau, refit, true);
            (m.wobs[0], m.wband[0]) = (100.0, 30.0);
            near(m.band_smoothing(0), 0.3 / q(tau));
            (m.wobs[0], m.wband[0]) = (100.0, 90.0);
            near(m.band_smoothing(0), 0.9 / q(tau));
        }
    }
    // Held to 1.
    let mut m = of(HuberScale::Rms, 0.02, 0, true);
    (m.wobs[0], m.wband[0]) = (100.0, 90.0);
    assert_eq!(m.band_smoothing(0), 1.0);
    // Least-squares rows: at most twice the shorter side of the quantile.
    for (tau, share) in [(0.8, 0.4_f64), (0.1, 0.2), (0.5, 0.9)] {
        let mut m = of(HuberScale::Rms, tau, 0, false);
        (m.wobs[0], m.wband[0]) = (2.0, 1.8);
        near(m.band_smoothing(0), share.min(0.9) / q(tau));
    }
    // Every row's level, and no weight.
    let mut m = of(HuberScale::Mad, 0.8, 0, true);
    (m.wobs[0], m.wband[0]) = (100.0, 30.0);
    assert_eq!(m.band_smoothing(0), 0.0);
    for rows in [0.0, -1.0, f64::NAN] {
        let mut m = of(HuberScale::Rms, 0.8, 0, true);
        (m.wobs[0], m.wband[0]) = (rows, 30.0);
        assert_eq!(m.band_smoothing(0), 0.0, "{rows}");
    }
}

/// A state saved now loads as the model it was, and one with its level's
/// stores gone is refused: they are not built again from an older state's
/// sums.
#[test]
fn a_state_saved_now_keeps_its_stores_or_is_refused() {
    let mut m = Robust::new(cfg(0)).unwrap();
    for (x, y) in stream(200) {
        m.step(&x, &y, 1.0, 1.0);
    }
    assert!(Robust::restore(&m.state()).unwrap() == m);
    let mut st = m.state();
    let crate::ModelState::Robust(r) = &mut st.model else {
        unreachable!()
    };
    r.level.clear();
    let refused = Robust::restore(&st).map(|_| ()).unwrap_err();
    assert!(refused.to_string().contains("level"), "{refused}");
}

/// A row withheld by `min_weight` teaches its level what a served row would:
/// the fit's stores are those of a fit with no `min_weight`, row for row.
#[test]
fn a_withheld_row_teaches_the_level_as_a_served_one_does() {
    let open = cfg(0);
    let mut held = open.clone();
    held.min_weight = 1e12;
    let mut a = Robust::new(open).unwrap();
    let mut b = Robust::new(held).unwrap();
    for (i, (x, y)) in stream(300).into_iter().enumerate() {
        let out = b.step(&x, &y, 1.0, 1.0);
        a.step(&x, &y, 1.0, 1.0);
        assert!(out.pred.iter().all(|p| p.is_nan()));
        assert!(a.level == b.level, "row {i}");
    }
}

/// While a level is read from the rows the refit holds, its store takes none;
/// at the 500th row, the refit's own default, the store holds every row held,
/// and goes on from there.
#[test]
fn a_store_takes_the_rows_held_when_the_level_goes_over_to_it() {
    let mut c = cfg(100_000);
    c.n_targets = 1;
    c.decay = Decay::Halflife(1e12);
    let mut m = Robust::new(c).unwrap();
    for (i, (x, y)) in stream(520).into_iter().enumerate() {
        m.step(&x, &y[..1], 1.0, 1.0);
        let rows = i + 1;
        let held = m.level[0].held();
        let want = if rows < 500 { 0.0 } else { rows as f64 };
        assert!((held - want).abs() <= 1e-6 * want, "row {rows}: {held}");
    }
}

/// The rows by Kish's size from which a quantile fit of `k` coefficients is
/// served: the larger root of `n² − (2k + 1) n + c (k + 1) = 0`, `c` 1 with
/// an intercept and 0 through the origin.
#[test]
fn the_rows_needed_are_the_root_of_the_leaning_condition() {
    for k in 1..=40 {
        for intercept in [true, false] {
            let (k_, c) = (k as f64, f64::from(u8::from(intercept)));
            let b = 2.0 * k_ + 1.0;
            let want = (b + (b * b - 4.0 * c * (k_ + 1.0)).sqrt()) / 2.0;
            let got = Robust::quantile_rows_needed(k, intercept);
            assert!(
                (got - want).abs() <= 1e-9 * want,
                "{k} {intercept}: {got} against {want}"
            );
        }
    }
}
