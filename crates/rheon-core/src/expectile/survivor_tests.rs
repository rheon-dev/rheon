//! The refit buffer's lazy decay and giving a refit up.

use super::tests::{cfg_of, stream_of};
use super::*;
use crate::OnlineModel;

/// One row of a buffer of one feature: `[x, y, weight / decay]`.
const WIDTH: usize = 3;

/// Every buffered row's current weight, `stored * decay`.
fn weights(r: &Refit) -> Vec<f64> {
    r.rows
        .chunks_exact(WIDTH)
        .map(|row| row[WIDTH - 1] * r.decay)
        .collect()
}

fn assert_weights(r: &Refit, want: &[f64], what: &str) {
    let got = weights(r);
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= 1e-12 * w.abs(), "{what}, row {i}: {g} {w}");
    }
}

fn push(r: &mut Refit, weight: f64) {
    let sw = r.scaled_weight(weight, WIDTH);
    r.rows.extend_from_slice(&[0.25, -1.0, sw]);
}

/// A buffered row's weight is its own times every decay since it came,
/// through decays that take the buffer's running scale below `1e-150` and
/// back, and a decay of 0.
#[test]
fn a_buffered_weight_is_its_own_times_every_decay_since() {
    let mut r = Refit::new();
    let mut want: Vec<f64> = Vec::new();
    for (lam, weight) in [
        (1.0, 1.0),
        (0.5, 3.0),
        (1e-100, 2.0),
        // The running scale would be 1e-160 here: the stored weights take it.
        (1e-60, 5.0),
        (0.25, 7.0),
        (1e-200, 1e40),
        (0.5, 1e-100),
        (0.0, 4.0),
        (0.875, 2.0),
    ] {
        r.age_weights(lam, WIDTH);
        for w in &mut want {
            *w *= lam;
        }
        assert_weights(&r, &want, &format!("after ageing by {lam}"));
        push(&mut r, weight);
        want.push(weight);
        assert_weights(&r, &want, &format!("after a row of weight {weight}"));
        assert!(r.decay >= 1e-150, "scale {}", r.decay);
    }
}

/// A buffer read from a saved state may run at any scale above 0. A row whose
/// scaled weight `weight / scale` would pass `1e300` (or overflow) takes the
/// scale back to 1 first; one under it is stored scaled. Every row keeps its
/// weight either way.
#[test]
fn a_scaled_weight_past_1e300_takes_the_scale_back_to_one() {
    let scale = 1e-280;
    for (weight, renormalised) in [(1e15, false), (1e25, true), (1e50, true)] {
        let mut r = Refit::new();
        r.decay = scale;
        r.rows = vec![0.25, -1.0, 3.0 / scale, -0.5, 2.0, 0.5 / scale];
        let before = weights(&r);
        let stored = r.scaled_weight(weight, WIDTH);
        assert!(stored.is_finite() && stored <= 1e300, "{weight}: {stored}");
        assert_eq!(r.decay == 1.0, renormalised, "{weight}: scale {}", r.decay);
        assert!(
            (stored * r.decay - weight).abs() <= 1e-12 * weight,
            "{weight}: {stored} at {}",
            r.decay
        );
        assert_weights(&r, &before, &format!("beside a row of weight {weight}"));
    }
}

/// An ageing row that comes before a target's first learned row leaves its
/// empty buffer at scale 1: the state loads, under either refit.
#[test]
fn a_clock_step_before_the_first_row_leaves_an_empty_buffer_unscaled() {
    for adaptive in [false, true] {
        let mut c = cfg_of(2, 0.8);
        c.decay = Decay::Halflife(5.0);
        c.refit_rows = if adaptive { 0 } else { 10 };
        c.adaptive_refit = adaptive;
        let mut m = Expectile::new(c).unwrap();
        m.step(&[0.5, 1.0], &[None], 1.0, 1.0);
        m.step(&[0.25, -1.0], &[None], 2.0, 1.0);
        assert_eq!(m.refit[0].decay, 1.0, "adaptive {adaptive}");
        let restored = Expectile::restore(&m.state());
        assert!(restored.is_ok(), "adaptive {adaptive}: {restored:?}");
    }
}

/// Giving the refit up frees each unfinished target's rows and keeps its
/// one-pass fit: from then on the model predicts as one with no refit, and
/// nothing more is buffered. A target whose refit has run keeps its fit and
/// its status.
#[test]
fn giving_the_refit_up_keeps_the_one_pass_fit() {
    let mut c = cfg_of(2, 0.8);
    c.decay = Decay::Halflife(40.0);
    c.n_targets = 2;
    c.refit_rows = 12;
    let plain = ExpectileCfg {
        refit_rows: 0,
        ..c.clone()
    };
    let rows = stream_of(2, 60, 31);
    let (mut m, mut p) = (Expectile::new(c).unwrap(), Expectile::new(plain).unwrap());
    let y = |i: usize, t: f64| [Some(t), (i >= 8).then_some(-t)];
    for (i, (x, t)) in rows.iter().enumerate().take(14) {
        m.step(x, &y(i, *t), 1.0, 1.0);
        p.step(x, &y(i, *t), 1.0, 1.0);
    }
    let before = m.refit_status();
    assert!(before[0].done && !before[1].done, "{before:?}");
    assert!(!m.refit[1].rows.is_empty() && m.refit[1].decay < 1.0);
    m.refit_give_up();
    let after = m.refit_status();
    assert_eq!(after[0], before[0]);
    assert!(after[1].done && after[1].over_budget && !after[1].failed);
    assert!(m.refit[1].rows.is_empty() && m.refit[1].decay == 1.0);
    assert!(Expectile::restore(&m.state()).is_ok());
    // Target 1 has no refit, and goes as the model with none; target 0 kept
    // the fit its refit gave.
    for (i, (x, t)) in rows.iter().enumerate().skip(14) {
        let (a, b) = (
            m.step(x, &y(i, *t), 1.0, 1.0),
            p.step(x, &y(i, *t), 1.0, 1.0),
        );
        assert_eq!(a.pred[1].to_bits(), b.pred[1].to_bits(), "row {i}");
        assert!(m.refit[1].rows.is_empty(), "row {i}");
    }
}
