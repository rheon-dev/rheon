//! What a model says of itself, and what a row reports before it is learned,
//! against the fit's numbers by their definitions.

use super::tests::{cfg, stream};
use super::*;
use crate::OnlineModel;
use crate::model::Extra;

/// Two targets and an offset column, both started.
fn two_targets(rows: usize) -> Tobit {
    let c = TobitCfg {
        n_targets: 2,
        offset: true,
        ..cfg(2, Some(0.0), None)
    };
    let mut m = Tobit::new(c).unwrap();
    for (i, (x, y)) in stream(2, rows, 3, Some(0.0), None).into_iter().enumerate() {
        let x = [x[0], x[1], 0.1 * (i % 5) as f64];
        let second = if i % 4 == 0 { None } else { Some(0.5 * y) };
        m.step(&x, &[Some(y), second], 1.0, 2.0);
    }
    assert!(m.started(0) && m.started(1));
    m
}

fn values(s: &Step) -> Vec<f64> {
    match &s.extra {
        Some(Extra::Tobit { values }) => values.clone(),
        _ => panic!("no tobit extra"),
    }
}

/// `Φ` by the C library's complementary error function.
fn phi_cdf(a: f64) -> f64 {
    0.5 * libm::erfc(-a / std::f64::consts::SQRT_2)
}

fn phi_pdf(a: f64) -> f64 {
    (-0.5 * a * a).exp() / (std::f64::consts::TAU).sqrt()
}

/// Per target `[μ, P(censored), σ, z]` laid out by target, `μ = x̃'β + o`
/// from the reported coefficients, `pred` the censored mean, and `z` only
/// where the target is exact.
#[test]
fn a_row_reports_each_targets_mean_chance_spread_and_residual() {
    let m = two_targets(400);
    let beta = m.coefficients();
    let (x, o) = ([0.4, -1.1], 0.7);
    for y in [1.5, 0.0] {
        let got = m.predict_with(&[x[0], x[1], o], &[Some(y), Some(y)], 1.0);
        let extra = values(&got);
        assert_eq!(extra.len(), 8);
        for j in 0..2 {
            let b = &beta[j];
            let (mu, sigma) = (b[0] + b[1] * x[0] + b[2] * x[1] + o, b[3]);
            let a = (0.0 - mu) / sigma;
            let close = |got: f64, want: f64, what: &str| {
                assert!(
                    (got - want).abs() < 1e-10 * (1.0 + want.abs()),
                    "target {j}, y {y}, {what}: {got} {want}"
                );
            };
            close(extra[j], mu, "mu");
            close(extra[2 + j], phi_cdf(a), "P");
            close(extra[4 + j], sigma, "sigma");
            close(
                got.pred[j],
                mu + sigma * (a * phi_cdf(a) + phi_pdf(a)),
                "mean",
            );
            if y > 0.0 {
                close(extra[6 + j], (y - mu) / sigma, "z");
            } else {
                assert!(extra[6 + j].is_nan(), "a censored target has no residual");
            }
        }
    }
}

/// A row past what a double holds is not read, and a row whose limits are
/// not ordered is withheld by name.
#[test]
fn a_row_with_no_mean_is_not_read() {
    // A slope so large that `x̃'β` overflows on a row the model takes.
    let mut m = two_targets(400);
    m.psi[0] = vec![0.0, 1e250, 0.0, 1.0];
    let got = m.predict_with(&[1e90, 0.0, 0.0], &[], 1.0);
    assert!(
        got.pred[0].is_nan() && got.pred[1].is_finite(),
        "{:?}",
        got.pred
    );
    let extra = values(&got);
    assert!([0, 2, 4, 6].iter().all(|&i| extra[i].is_nan()), "{extra:?}");
    assert_eq!(got.withheld, Reason::None);

    let c = TobitCfg {
        left: None,
        right: None,
        left_column: true,
        right_column: true,
        ..cfg(1, None, None)
    };
    let mut m = Tobit::new(c).unwrap();
    for (x, y) in stream(1, 200, 8, Some(0.0), None) {
        m.step(&[x[0], 0.0, 50.0], &[Some(y)], 1.0, 1.0);
    }
    assert!(m.started(0));
    for (lo, hi, ordered) in [(0.0, 1.0, true), (1.0, 1.0, false), (2.0, 1.0, false)] {
        let got = m.predict(&[0.3, lo, hi], 1.0);
        assert_eq!(got.pred[0].is_nan(), !ordered, "{lo} {hi}");
        assert_eq!(
            got.withheld == Reason::OutsideLinkRange,
            !ordered,
            "{lo} {hi}"
        );
    }
}

/// The accessors read the settings, the fit and the weights as they stand.
#[test]
fn a_model_says_its_settings_fit_and_weights() {
    let c = TobitCfg {
        n_targets: 2,
        ..cfg(2, Some(0.0), None)
    };
    let mut m = Tobit::new(c.clone()).unwrap();
    assert_eq!(m.cfg(), &c);
    assert!(!m.has_fit());
    assert_eq!(m.olsen(), &[Vec::<f64>::new(), Vec::new()]);
    assert_eq!(m.n_eff(), 0.0);
    assert_eq!(m.target_weights(), &[0.0, 0.0]);
    let (mut all, mut second) = (0.0, 0.0);
    for (i, (x, y)) in stream(2, 300, 12, Some(0.0), None).into_iter().enumerate() {
        let w = 1.0 + (i % 3) as f64;
        let other = if i % 3 == 0 { None } else { Some(y) };
        m.step(&x, &[Some(y), other], 1.0, w);
        all += w;
        if other.is_some() {
            second += w;
        }
    }
    assert!(m.has_fit());
    assert_eq!(m.n_eff(), all);
    assert_eq!(m.target_weights(), &[all, second]);
    // ψ = (γ, θ): the coefficients are γ/θ, then σ = 1/θ.
    for j in 0..2 {
        let psi = &m.olsen()[j];
        let beta = &m.coefficients()[j];
        assert_eq!(psi.len(), 4);
        assert!(psi[3] > 0.0);
        for i in 0..3 {
            assert!((beta[i] - psi[i] / psi[3]).abs() < 1e-12 * (1.0 + beta[i].abs()));
        }
        assert!((beta[3] - 1.0 / psi[3]).abs() < 1e-12 * beta[3]);
    }
}

/// A row of coefficients is written only into a slice of its own length, for
/// a target that exists and has a fit; anything else leaves it as it was.
#[test]
fn coefficients_go_only_where_they_fit() {
    let m = two_targets(400);
    let waiting = Tobit::new(cfg(2, Some(0.0), None)).unwrap();
    let mut row = vec![7.0; 4];
    assert!(m.coefficient_row_into(1, &mut row));
    assert_eq!(row, m.coefficients()[1]);
    for (model, j, len) in [(&m, 2, 4), (&m, 0, 5), (&m, 0, 3), (&waiting, 0, 4)] {
        let mut row = vec![7.0; len];
        assert!(!model.coefficient_row_into(j, &mut row), "{j} {len}");
        assert_eq!(row, vec![7.0; len], "{j} {len}");
    }
}

/// The buffer's bytes are 8 a number held, on top of the fixed part, and
/// never past the room the cap leaves. The room a fit reaches before it
/// commits is said once, for the target whose buffer filled.
#[test]
fn the_buffers_bytes_and_the_room() {
    let c = TobitCfg {
        n_targets: 2,
        max_state_bytes: Some(1 << 13),
        ..cfg(2, Some(0.0), None)
    };
    let fixed = c.fixed_bytes().unwrap();
    let rows = c.room_rows() as usize;
    let mut m = Tobit::new(c).unwrap();
    // A row of two features, its `t`, censoring and weight.
    let width = 5;
    assert_eq!(m.refit_reservation(), 2 * 8 * rows * width);
    assert_eq!(m.state_bytes(), fixed);
    assert_eq!(m.take_room_notice(), None);
    let mut said = Vec::new();
    // Only the second target is fed, so only its buffer fills.
    for (x, y) in stream(2, 4000, 9, Some(0.0), None) {
        m.step(&x, &[None, Some(y)], 1.0, 1.0);
        let held: usize = m.start.iter().map(|s| s.rows.len()).sum();
        assert_eq!(m.state_bytes(), fixed + 8 * held as u64);
        assert!(held * 8 <= m.refit_reservation());
        if let Some(j) = m.take_room_notice() {
            said.push(j);
            assert_eq!(m.take_room_notice(), None);
        }
    }
    assert_eq!(said, [1]);
    assert!(m.refit_status()[1].at_room && !m.refit_status()[0].at_room);
}

/// The model's answers to the bank: its shape, the bytes it has grown to,
/// each target's weight, the Kish floor's switch and the state's cap.
#[test]
fn the_model_answers_for_the_bank() {
    let mut m = two_targets(400);
    assert_eq!((m.n_targets(), m.n_features()), (2, 2));
    assert_eq!(m.grown_bytes(), Some(m.state_bytes()));
    assert!(m.state_bytes() > 1);
    let mut out = vec![9.0];
    assert!(m.target_n_eff_into(&mut out));
    assert_eq!(out, m.target_weights());
    assert!(!m.min_weight_kish());
    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
    m.set_min_weight_kish(false);
    assert!(!m.min_weight_kish());
    m.set_state_cap(Some(4321));
    assert_eq!(m.cfg().max_state_bytes, Some(4321));
}

/// A read at a floor of its own holds it for that read alone.
#[test]
fn a_read_at_a_floor_leaves_the_models_floor() {
    let mut m = two_targets(400);
    let x = [0.2, 0.1, 0.0];
    let own = m.predict(&x, 1.0);
    assert!(own.pred.iter().all(|p| p.is_finite()));
    let high = m.predict_with_floor(&x, &[], 1.0, 1e9);
    assert_eq!(high.pred.len(), 2);
    assert!(high.pred.iter().all(|p| p.is_nan()), "{:?}", high.pred);
    let low = m.predict_with_floor(&x, &[], 1.0, 0.0);
    assert_eq!(low.pred, own.pred);
    assert_eq!(m.cfg().min_weight, 0.0);
}
