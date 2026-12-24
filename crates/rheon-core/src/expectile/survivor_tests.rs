//! The refit buffer's lazy decay and giving a refit up.

use super::tests::{cfg_of, stream_of};
use super::*;
use crate::OnlineModel;

/// One row of a buffer of one feature: `[x, y, weight / decay]`.
const WIDTH: usize = 3;

/// Every buffered row's current weight, `stored * decay`.
fn weights(r: &Refit) -> Vec<f64> {
    r.rows
        .as_chunks::<WIDTH>()
        .0
        .iter()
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

/// A row of three features and a target, and its weight.
fn three(i: usize) -> ([f64; 3], f64) {
    let v = i as f64;
    (
        [v.sin(), (1.7 * v).cos(), 0.25 * v - 1.0],
        0.5 + (0.9 * v).sin(),
    )
}

/// Three features, so the buffer's rows are five numbers wide, with a
/// half-life of one clock unit: a gap of `d` units scales every weight by
/// `2^-d`.
fn wide_cfg() -> ExpectileCfg {
    let mut c = cfg_of(3, 0.8);
    c.decay = Decay::Halflife(1.0);
    c.refit_rows = 100;
    c
}

/// Each buffered row is the row as fed, its weight its own times every decay
/// since, whether or not the rows that age it carry the target, through gaps
/// that take the buffer's running scale below `1e-150`.
#[test]
fn a_buffer_of_wide_rows_ages_whole() {
    let mut m = Expectile::new(wide_cfg()).unwrap();
    let mut fed: Vec<([f64; 3], f64, f64)> = Vec::new();
    // `(halvings of age before the row, does the row carry its target)`.
    for (i, &(d, carries)) in [
        (0.0, true),
        (1.0, true),
        (2.0, true),
        (332.0, false),
        // The scale would be `2^-664` here, on a row without the target.
        (332.0, false),
        (1.0, true),
        (332.0, true),
        // And here on a row with it.
        (332.0, true),
        (1.0, true),
    ]
    .iter()
    .enumerate()
    {
        let (x, t) = three(i);
        for r in &mut fed {
            r.2 *= 0.5f64.powf(d);
        }
        m.step(&x, &[carries.then_some(t)], d, 1.0);
        if carries {
            fed.push((x, t, 1.0));
        }
        let r = &m.refit[0];
        assert_eq!(r.rows.len(), 5 * fed.len(), "row {i}");
        for (row, (x, t, w)) in r.rows.as_chunks::<5>().0.iter().zip(&fed) {
            assert_eq!(&row[..3], x, "row {i}: features");
            assert_eq!(row[3], *t, "row {i}: target");
            let got = row[4] * r.decay;
            assert!((got - w).abs() <= 1e-12 * w, "row {i}: weight {got} {w}");
        }
    }
}

/// A loaded buffer whose running scale is tiny takes a heavy row by taking
/// the scale back to 1, every row kept whole.
#[test]
fn a_heavy_row_on_a_loaded_tiny_scale_keeps_the_rows_whole() {
    let mut m = Expectile::new(wide_cfg()).unwrap();
    for i in 0..3 {
        let (x, t) = three(i);
        m.step(&x, &[Some(t)], f64::from(u8::from(i > 0)), 1.0);
    }
    let scale = 1e-280;
    let mut state = m.state();
    let crate::ModelState::Expectile(inner) = &mut state.model else {
        unreachable!()
    };
    let r = &mut inner.refit[0];
    let old = r.decay;
    for row in r.rows.as_chunks_mut::<5>().0 {
        row[4] = row[4] * old / scale;
    }
    r.decay = scale;
    let mut loaded = Expectile::restore(&state).unwrap();
    // No time passes: the row's scaled weight, `1e25 / 1e-280`, is past
    // `1e300`.
    let (x, t) = three(3);
    loaded.step(&x, &[Some(t)], 0.0, 1e25);
    let r = &loaded.refit[0];
    assert_eq!(r.decay, 1.0);
    for (i, row) in r.rows.as_chunks::<5>().0.iter().enumerate() {
        let (x, t) = three(i);
        // The first three rows' weights after two halvings, one and none.
        let w = [0.25, 0.5, 1.0, 1e25][i];
        assert_eq!(&row[..3], &x, "row {i}");
        assert_eq!(row[3], t, "row {i}");
        assert!((row[4] - w).abs() <= 1e-12 * w, "row {i}: {} {w}", row[4]);
    }
}

/// A slide freezes the oldest rows as sums at the sides of the try's fit
/// `b`: `G = Σ c z z'` (a lower triangle), then `h = Σ c z y`, `Σ c y²` and
/// `Σ c`, with `z = [1, x]` and `c` the row's current weight times the
/// expectile's side weight, `τ` above the fit and `1 − τ` otherwise.
#[test]
fn a_slide_freezes_its_rows_sums_at_their_current_weights() {
    let tau = 0.8;
    let mut c = cfg_of(2, tau);
    c.decay = Decay::Halflife(3.0);
    c.adaptive_refit = true;
    let mut m = Expectile::new(c).unwrap();
    let mut fed: Vec<([f64; 3], f64, f64)> = Vec::new();
    for i in 0..10 {
        let v = i as f64;
        let x = [(0.7 * v).sin(), (1.3 * v).cos()];
        let t = 0.3 + x[0] - 0.5 * x[1] + (2.9 * v).sin();
        let w = 1.0 + 0.5 * (0.4 * v).cos();
        let d = if i == 0 { 0.0 } else { 1.0 };
        for r in &mut fed {
            r.2 *= 0.5f64.powf(d / 3.0);
        }
        m.step(&x, &[Some(t)], d, w);
        fed.push(([1.0, x[0], x[1]], t, w));
    }
    assert_eq!(m.refit[0].rows.len(), 4 * fed.len(), "none refit yet");
    let b = [0.2, 0.9, -0.4];
    m.slide(0, &b);
    let (mut g, mut h) = ([0.0; 6], [0.0; 5]);
    let (mut above, mut below) = (0, 0);
    for (z, t, w) in &fed {
        let fit: f64 = z.iter().zip(&b).map(|(z, b)| z * b).sum();
        let side = if *t > fit {
            above += 1;
            tau
        } else {
            below += 1;
            1.0 - tau
        };
        let c = w * side;
        let mut at = 0;
        for i in 0..3 {
            for j in 0..=i {
                g[at] += c * z[i] * z[j];
                at += 1;
            }
            h[i] += c * z[i] * t;
        }
        h[3] += c * t * t;
        h[4] += c;
    }
    assert!(above > 0 && below > 0, "{above} {below}");
    let r = &m.refit[0];
    assert_eq!((r.rows.len(), r.frozen, r.decay), (0, 10, 1.0));
    for (got, want) in r
        .frozen_gram
        .iter()
        .chain(&r.frozen_cross)
        .zip(g.iter().chain(&h))
    {
        assert!(
            (got - want).abs() <= 1e-12 * want.abs().max(1.0),
            "{got} {want}"
        );
    }
    assert_eq!((r.frozen_gram.len(), r.frozen_cross.len()), (6, 5));
}
