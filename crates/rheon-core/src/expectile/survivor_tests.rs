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

/// A refit's rows: `x̃` row by row, each at weight 1.
fn fit_of(z: &[&[f64]], y: &[f64]) -> Fit {
    Fit {
        z: z.concat(),
        y: y.to_vec(),
        v: vec![1.0; y.len()],
        ..Fit::default()
    }
}

/// Whether `b` is the expectile of `fit_of`'s rows by its definition, the
/// minimum of `sum a r^2` (`a` the side's weight): the gradient, `sum a r x`,
/// is nothing beside the targets. The loss is strictly convex on these rows.
fn is_expectile(z: &[&[f64]], y: &[f64], tau: f64, b: &[f64]) -> bool {
    let top = y.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    (0..b.len()).all(|j| {
        let g: f64 = z
            .iter()
            .zip(y)
            .map(|(z, y)| {
                let r = y - z.iter().zip(b).map(|(z, b)| z * b).sum::<f64>();
                let a = if r > 0.0 { tau } else { 1.0 - tau };
                a * r * z[j]
            })
            .sum();
        g.abs() <= 1e-9 * tau.min(1.0 - tau) * top
    })
}

/// A case of the passes' stop rules: the rows, the level, the fit they
/// start from, and the passes they take.
struct Case {
    name: &'static str,
    z: &'static [&'static [f64]],
    y: &'static [f64],
    tau: f64,
    warm: Option<&'static [f64]>,
    passes: u32,
}

const ONE: &[f64] = &[1.0];

/// The refit's passes end at the expectile, after as many passes as its stop
/// rules give. A pass whose full step raises the loss is cut back until it
/// does not; a pass stops where no row changes side, where the fit moves by
/// under 1e-12 residual scales (or its own rounding), or where the rows'
/// sides come back with no lower loss. Each case stops by one of these, and
/// takes another count of passes under a rule read any other way.
#[test]
fn a_refit_reaches_the_expectile_by_its_stop_rules() {
    let cases = [
        // The first full step, to 2, raises the loss: half of it is taken.
        Case {
            name: "overshoot",
            z: &[ONE, ONE],
            y: &[7.0, -3.0],
            tau: 0.99,
            warm: Some(&[8.0]),
            passes: 2,
        },
        // A row exactly on the warm start is below it, as `side_weight` reads
        // it, so its turning above is a change of side.
        Case {
            name: "row on the warm start",
            z: &[ONE, ONE, ONE],
            y: &[0.0, 5.0, 1.0],
            tau: 0.1,
            warm: Some(&[1.0]),
            passes: 2,
        },
        // A row 1e-12 above the warm start's side changes side on a move of
        // 0.65e-12 residual scales: that is under the stop's 1e-12.
        Case {
            name: "move under the tolerance",
            z: &[ONE, ONE, ONE],
            y: &[0.0, 1.0 + 1e-12, 5.0],
            tau: 0.2,
            warm: Some(&[1.0 + 2e-12]),
            passes: 1,
        },
        // And on a move of 1.6e-12 residual scales: that is over it.
        Case {
            name: "move over the tolerance",
            z: &[ONE, ONE, ONE],
            y: &[0.0, 1.0 + 2.5e-12, 5.0],
            tau: 0.2,
            warm: Some(&[1.0 + 5e-12]),
            passes: 2,
        },
        Case {
            name: "several overshoots",
            z: &[&[1.0, 3.0], &[1.0, 4.0], &[1.0, 5.0], &[1.0, 0.0]],
            y: &[-1.0, -1.0, 2.0, 3.0],
            tau: 0.001,
            warm: Some(&[-8.0, -4.0]),
            passes: 6,
        },
        Case {
            name: "a lower loss on sides seen before",
            z: &[&[1.0, 2.0], &[1.0, 2.0], &[1.0, 5.0]],
            y: &[-9.0, -9.0, -3.0],
            tau: 0.05,
            warm: Some(&[6.0, -6.0]),
            passes: 3,
        },
        // Rows on a line: the loss ends at its rounding floor.
        Case {
            name: "exact fit",
            z: &[&[1.0, -5.0], &[1.0, -4.0], &[1.0, -3.0]],
            y: &[0.0, -3.0, -6.0],
            tau: 0.1,
            warm: None,
            passes: 3,
        },
        Case {
            name: "two rows at one point, far tail",
            z: &[&[1.0, 0.0], &[1.0, 5.0], &[1.0, 5.0]],
            y: &[-7.0, 0.0, 0.0],
            tau: 0.001,
            warm: None,
            passes: 3,
        },
        Case {
            name: "two rows at one point",
            z: &[&[1.0, -3.0], &[1.0, -2.0], &[1.0, -3.0]],
            y: &[2.0, 5.0, 2.0],
            tau: 0.75,
            warm: None,
            passes: 3,
        },
        // Squared residuals past the doubles: every loss is infinite, none
        // is cut back, and no scale reads the move.
        Case {
            name: "targets whose squares overflow",
            z: &[ONE, ONE],
            y: &[7e200, -3e200],
            tau: 0.99,
            warm: Some(&[8e200]),
            passes: 2,
        },
    ];
    for c in cases {
        let got = fit_of(c.z, c.y).refit(c.z[0].len(), c.tau, c.warm).unwrap();
        assert!(got.converged, "{}: {got:?}", c.name);
        assert!(
            is_expectile(c.z, c.y, c.tau, &got.beta),
            "{}: {got:?}",
            c.name
        );
        assert_eq!(got.passes, c.passes, "{}", c.name);
        // The expectile is of its targets' scale, and every stop rule reads
        // its sizes against that scale: targets scaled by a power of two,
        // which rounds nothing, give the same passes and the fit so scaled.
        if c.y.iter().all(|y| y.abs() < 1e100) {
            let unit = 2f64.powi(-150);
            let y: Vec<f64> = c.y.iter().map(|v| v * unit).collect();
            let warm = c
                .warm
                .map(|b| b.iter().map(|v| v * unit).collect::<Vec<_>>());
            let small = fit_of(c.z, &y)
                .refit(c.z[0].len(), c.tau, warm.as_deref())
                .unwrap();
            let want: Vec<f64> = got.beta.iter().map(|v| v * unit).collect();
            assert_eq!(
                (small.passes, small.converged, small.beta),
                (got.passes, got.converged, want),
                "{} at a smaller scale",
                c.name
            );
        }
    }
}

/// A pass whose weighted solve fails keeps the fit of lowest loss reached,
/// and says it did not converge: at a level of 1e-13 the rows above the fit
/// weigh nothing beside the one below it.
#[test]
fn a_pass_that_cannot_be_solved_keeps_the_lowest_loss_fit() {
    let z: &[&[f64]] = &[&[1.0, 4.0], &[1.0, 3.0], &[1.0, -3.0], &[1.0, 0.0]];
    let y = [9.0, 5.0, 10.0, 8.0];
    let (tau, warm) = (1e-13, [5.0, -2.0]);
    let mut fit = fit_of(z, &y);
    let got = fit.refit(2, tau, Some(&warm)).unwrap();
    assert!(!got.converged && got.passes == 4, "{got:?}");
    // By the definition: `sum a (y - x'b)^2`, `a` the side's weight.
    let loss = |b: &[f64]| -> f64 {
        z.iter()
            .zip(y)
            .map(|(z, y)| {
                let r = y - z[0] * b[0] - z[1] * b[1];
                let a = if r > 0.0 { tau } else { 1.0 - tau };
                a * r * r
            })
            .sum()
    };
    assert!(loss(&got.beta) < 0.5 * loss(&warm), "{got:?}");

    // Where every loss is past the doubles none is lower than the start's,
    // which stands.
    let z: &[&[f64]] = &[&[1.0, -2.0], &[1.0, 1.0], &[1.0, -1.0]];
    let got = fit_of(z, &[9e200, -2e200, -6e200])
        .refit(2, 1e-13, Some(&[0.0, 0.0]))
        .unwrap();
    assert!(!got.converged && got.beta == [0.0, 0.0], "{got:?}");
}

/// Whether `cfg` validates, and its refusal where it does not.
fn refusal(change: impl FnOnce(&mut ExpectileCfg)) -> Option<String> {
    let mut c = cfg_of(2, 0.9);
    change(&mut c);
    c.validate().err()
}

/// The ridge is finite and at least 0, a clock window's span finite and
/// above 0, a row window at least a row a coefficient.
#[test]
fn each_setting_is_refused_just_past_its_bound() {
    let ridge = |v: f64| refusal(move |c| c.ridge = v);
    assert_eq!(ridge(0.0), None);
    assert_eq!(ridge(2.0), None);
    for bad in [-1.0, f64::INFINITY, f64::NAN] {
        assert!(ridge(bad).is_some_and(|e| e.contains("ridge")), "{bad}");
    }

    let span = |v: f64| refusal(move |c| c.window_clock = Some(v));
    assert_eq!(span(1e-300), None);
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(
            span(bad).is_some_and(|e| e.contains("clock window")),
            "{bad}"
        );
    }

    // Two features and an intercept: three coefficients.
    let rows = |n: usize| refusal(move |c| c.window_rows = Some(n));
    assert_eq!(rows(3), None);
    assert!(rows(2).is_some_and(|e| e.contains("window_rows")));
}

/// The state's fixed bytes may fill `max_state_bytes` and no more, and the
/// refusal says what they are: the sums, and the refit buffer where there is
/// one.
#[test]
fn the_fixed_bytes_may_reach_the_cap_and_the_refusal_names_them() {
    for refit_rows in [0, 40] {
        let mut c = cfg_of(2, 0.9);
        c.refit_rows = refit_rows;
        let bytes = c.fixed_bytes();
        c.max_state_bytes = Some(bytes);
        assert_eq!(c.validate(), Ok(()));
        c.max_state_bytes = Some(bytes - 1);
        let e = c.validate().unwrap_err();
        assert!(e.contains(&format!("{bytes} bytes a group")), "{e}");
        assert!(e.contains("bytes of sums for 1 target"), "{e}");
        assert_eq!(
            e.contains("a refit buffer of 40 rows of 4 numbers"),
            refit_rows > 0,
            "{e}"
        );
        assert_eq!(e.contains("a refit buffer"), refit_rows > 0, "{e}");
    }
}

/// A span's moments need weight: where the rows' weights sum to nothing, or
/// past the doubles, there are none and `out` is left as it was.
#[test]
fn rows_without_a_finite_weight_have_no_moments() {
    let z: &[&[f64]] = &[&[1.0, 2.0], &[1.0, 5.0]];
    let mut fit = fit_of(z, &[1.0, 2.0]);
    fit.icpt = true;
    let mut out = vec![7.0];
    assert_eq!(fit.moments_into(2, &mut out), Some(2.0));
    assert_eq!(out, [3.5, 2.25]);
    for v in [[0.0, 0.0], [f64::INFINITY, 1.0]] {
        fit.v = v.to_vec();
        let mut out = vec![7.0];
        assert_eq!(fit.moments_into(2, &mut out), None, "{v:?}");
        assert_eq!(out, [7.0], "{v:?}");
    }
}

/// A buffer's frozen sums age with its weights.
#[test]
fn frozen_sums_age_with_the_buffer() {
    let mut r = Refit::new();
    r.frozen_gram = vec![8.0, -2.0, 6.0];
    r.frozen_cross = vec![4.0, 10.0];
    r.age_frozen(0.25);
    assert_eq!(r.frozen_gram, [2.0, -0.5, 1.5]);
    assert_eq!(r.frozen_cross, [1.0, 2.5]);
}

/// A window's columns each hold its rows: two features, one target and a
/// flag a row, a weight, and a stamp only under a clock window.
#[test]
fn a_windows_columns_hold_its_rows() {
    let window = || {
        let mut w = RowWindow::new();
        w.x.extend([1.0, 2.0, 3.0, 4.0]);
        w.y.extend([1.0, 2.0]);
        w.present.extend([true, true]);
        w.w.extend([1.0, 1.0]);
        w
    };
    assert!(window().has_shape(2, 1, false));
    assert!(!window().has_shape(2, 1, true));
    for change in [
        (|w: &mut RowWindow| {
            w.x.pop_back();
        }) as fn(&mut RowWindow),
        |w| {
            w.y.pop_back();
        },
        |w| {
            w.present.pop_back();
        },
        |w| w.stamp.push_back(Stamp::Ns(0)),
    ] {
        let mut w = window();
        change(&mut w);
        assert!(!w.has_shape(2, 1, false), "{w:?}");
    }
    let mut w = window();
    w.pop_front(2, 1);
    assert_eq!(w.x, [3.0, 4.0]);
    assert_eq!(
        (w.y, w.present, w.w),
        ([2.0].into(), [true].into(), [1.0].into())
    );
}

/// Under a window the sums are `8 (p + 3)` a target, `8 · 6` and two stamps.
#[test]
fn a_windows_sums_are_counted_by_coefficient() {
    let stamp = std::mem::size_of::<Option<Stamp>>() as u64;
    // Four features and an intercept: p = 5.
    assert_eq!(
        Expectile::sums_bytes(4, 2, true, true),
        8 * (2 * 8 + 6) + 2 * stamp
    );
    assert_eq!(
        Expectile::sums_bytes(4, 2, false, true),
        8 * (2 * 7 + 6) + 2 * stamp
    );
}

/// The sums at a sliding buffer's refit are those of every row, frozen and
/// held, each at its side's weight: the mean form, centred beside an
/// intercept.
#[test]
fn the_sums_beside_frozen_rows_are_every_rows() {
    let tau = 0.8;
    let beta = [0.5, 1.0, -0.5];
    // `[1, x1, x2]` and the target.
    let frozen: [([f64; 3], f64); 3] = [
        ([1.0, 1.0, 2.0], 3.0),
        ([1.0, -2.0, 0.5], -1.0),
        ([1.0, 0.5, -1.0], 0.0),
    ];
    let held: [([f64; 3], f64); 3] = [
        ([1.0, 2.0, 1.0], 4.0),
        ([1.0, -1.0, -1.0], -2.0),
        ([1.0, 3.0, 0.0], 1.0),
    ];
    let weight = |z: &[f64; 3], y: f64| {
        let r = y - z.iter().zip(&beta).map(|(z, b)| z * b).sum::<f64>();
        if r > 0.0 { tau } else { 1.0 - tau }
    };
    let mut fit = Fit {
        icpt: true,
        frozen_g: vec![0.0; 6],
        frozen_c: vec![0.0; 5],
        ..Fit::default()
    };
    for (z, y) in &frozen {
        let c = weight(z, *y);
        for t in 0..3 {
            for u in 0..=t {
                fit.frozen_g[at(t, u)] += c * z[t] * z[u];
            }
            fit.frozen_c[t] += c * z[t] * y;
        }
        fit.frozen_c[3] += c * y * y;
        fit.frozen_c[4] += c;
    }
    for (z, y) in &held {
        fit.z.extend_from_slice(z);
        fit.y.push(*y);
        fit.v.push(1.0);
    }
    let (s, g, c) = sums_at(&fit, &beta, 3, tau);

    let rows: Vec<_> = frozen
        .iter()
        .chain(&held)
        .map(|(z, y)| (z, *y, weight(z, *y)))
        .collect();
    let total: f64 = rows.iter().map(|(_, _, c)| c).sum();
    let mean = |f: &dyn Fn(&[f64; 3], f64) -> f64| {
        rows.iter().map(|(z, y, c)| c * f(z, *y)).sum::<f64>() / total
    };
    let m: [f64; 3] = std::array::from_fn(|i| mean(&|z, _| z[i]));
    let ybar = mean(&|_, y| y);
    let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
    assert!(close(s, total), "{s} {total}");
    assert!(close(g[0], 1.0) && close(c[0], ybar), "{g:?} {c:?}");
    for i in 1..3 {
        assert!(close(g[at(i, 0)], m[i]), "mean {i}: {g:?}");
        let cross = mean(&|z, y| (z[i] - m[i]) * (y - ybar));
        assert!(close(c[i], cross), "cross {i}: {c:?} {cross}");
        for k in 1..=i {
            let co = mean(&|z, _| (z[i] - m[i]) * (z[k] - m[k]));
            assert!(close(g[at(i, k)], co), "{i} {k}: {g:?} {co}");
        }
    }
}

/// A model with no row has no fit, no failure and no weight; its targets'
/// weights are those of the rows each has learned.
#[test]
fn a_models_counts_are_of_the_rows_it_has_seen() {
    let mut c = cfg_of(1, 0.9);
    c.n_targets = 2;
    let mut m = Expectile::new(c).unwrap();
    assert!(!m.has_fit());
    assert_eq!(m.solve_failures(), 0);
    assert_eq!(m.target_weights(), [0.0, 0.0]);
    m.step(&[1.0], &[Some(2.0), None], 1.0, 3.0);
    m.step(&[2.0], &[Some(1.0), Some(0.0)], 1.0, 4.0);
    assert_eq!(m.target_weights(), [7.0, 4.0]);
    assert!(m.has_fit());
    assert_eq!(m, m.clone());
}

/// A refit that finds no fit, and one that stops short of converging, each
/// count one solve failure.
#[test]
fn a_refit_that_fails_or_does_not_converge_counts_once() {
    let run = |rows: &[f64], warm: [f64; 2]| {
        let mut c = cfg_of(1, 0.01);
        c.refit_rows = 100;
        let mut m = Expectile::new(c).unwrap();
        m.refit[0].rows = rows.to_vec();
        m.refit[0].learned = 3;
        m.fitted[0] = true;
        m.beta[0] = warm.to_vec();
        m.run_refit(0, None);
        let status = m.refit_status()[0];
        assert!(status.done);
        (m.solve_failures(), status.failed, status.passes)
    };
    // Rows `[x, y, weight]`. One row: no slope is determined.
    assert_eq!(run(&[3.0, 2.0, 1.0], [7.0, -7.0]), (1, true, 0));
    // One feature value is the intercept's own column: a fit, its slope 0.
    let flat = [3.0, 2.0, 1.0, 3.0, -1.0, 1.0, 3.0, -1.0, 1.0];
    assert_eq!(run(&flat, [7.0, -7.0]), (0, false, 1));
    // Two rows at one point, which the passes never settle beside: they
    // stop at their cap.
    let cycling = [3.0, 2.0, 1.0, -4.0, -1.0, 1.0, -4.0, -1.0, 1.0];
    assert_eq!(
        run(&cycling, [7.0, -7.0]),
        (1, false, EXPECTILE_REFIT_PASSES)
    );
}

/// A row whose weight underflows at its side's level teaches nothing: it is
/// not a row the fit has learned, and moves no sum.
#[test]
fn a_row_whose_weight_underflows_teaches_nothing() {
    let mut c = cfg_of(1, 1e-300);
    c.ridge = 0.0;
    let mut m = Expectile::new(c).unwrap();
    for (x, y) in [(0.0, 1.0), (1.0, 3.0), (2.0, 2.0)] {
        m.step(&[x], &[Some(y)], 1.0, 1.0);
    }
    assert!(m.has_fit());
    let before = (m.rows[0], m.gram[0].clone(), m.cross[0].clone());
    // Above the fit, so at weight `1e-30 · 1e-300`, which is 0.
    m.step(&[3.0], &[Some(100.0)], 1.0, 1e-30);
    assert_eq!((m.rows[0], m.gram[0].clone(), m.cross[0].clone()), before);
}

/// Without a ridge the first fit comes with the row that gives a row a
/// coefficient, and not before.
#[test]
fn the_first_fit_without_a_ridge_is_at_one_row_a_coefficient() {
    let mut m = Expectile::new(cfg_of(2, 0.9)).unwrap();
    for (x, y) in [([0.0, 0.0], 1.0), ([1.0, 0.0], 2.0)] {
        m.step(&x, &[Some(y)], 1.0, 1.0);
        assert!(!m.has_fit());
    }
    m.step(&[0.0, 1.0], &[Some(4.0)], 1.0, 1.0);
    assert!(m.has_fit());
}

/// A caller's floor on a read holds for that read alone.
#[test]
fn a_read_with_a_floor_is_the_read_under_it() {
    let mut c = cfg_of(1, 0.9);
    c.min_weight = 1.0;
    let mut m = Expectile::new(c).unwrap();
    for (x, y) in &stream_of(1, 6, 4) {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let fit = m.predict(&[0.5], 1.0);
    assert!(fit.pred[0].is_finite());
    let under = m.predict_with_floor(&[0.5], &[None], 1.0, 100.0);
    assert!(
        under.pred[0].is_nan() && under.n_eff == fit.n_eff,
        "{under:?}"
    );
    assert_eq!(m.predict(&[0.5], 1.0).pred, fit.pred);
}

/// A saved refit buffer is `n_features + 2` numbers a row, and a saved
/// window holds columns of its rows' shape, no more rows than it keeps.
#[test]
fn a_saved_states_buffers_are_read_at_their_width() {
    let restored = |m: &Expectile, change: &dyn Fn(&mut Expectile)| {
        let mut st = m.state();
        let ModelState::Expectile(inner) = &mut st.model else {
            unreachable!()
        };
        change(inner);
        Expectile::restore(&st)
    };
    let filled = |c: ExpectileCfg| {
        let mut m = Expectile::new(c).unwrap();
        for (x, y) in &stream_of(3, 5, 8) {
            m.step(x, &[Some(*y)], 1.0, 1.0);
        }
        m
    };
    let mut c = cfg_of(3, 0.9);
    c.refit_rows = 20;
    let waiting = filled(c);
    assert_eq!(waiting.refit[0].rows.len(), 5 * 5);
    assert_eq!(restored(&waiting, &|_| {}).unwrap(), waiting);
    // A weight no stream writes, at the row's last number.
    assert!(restored(&waiting, &|m| m.refit[0].rows[4] = -1.0).is_err());

    let mut c = cfg_of(3, 0.9);
    c.window_rows = Some(5);
    let window = filled(c);
    assert_eq!(restored(&window, &|_| {}).unwrap(), window);
    let damaged: [&dyn Fn(&mut Expectile); 2] = [
        &|m| {
            m.window.as_mut().unwrap().x.pop_back();
        },
        // Five rows of the right shape, where the window keeps four.
        &|m| m.cfg.window_rows = Some(4),
    ];
    for change in damaged {
        match restored(&window, change) {
            Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{e}"),
            other => panic!("{other:?}"),
        }
    }
}

/// One row cannot determine two coefficients, whatever its scale: at a
/// feature scale of 1e-155 the rounding of its squares leaves a second pivot
/// a solve would pass.
#[test]
fn a_row_of_subnormal_squares_determines_no_two_coefficients() {
    let z: &[&[f64]] = &[&[1.3363376364685246e-159, 1.1908972179234676e-155]];
    assert!(fit_of(z, &[1.0]).refit(2, 0.5, None).is_none());
}

/// A system with no positive, finite diagonal has no factor: one of no
/// columns among them, and one whose diagonal is 0 or infinite.
#[test]
fn a_system_with_no_positive_finite_diagonal_has_no_factor() {
    let mut l = Vec::new();
    for (a, k) in [(&[][..], 0), (&[0.0][..], 1), (&[f64::INFINITY][..], 1)] {
        assert!(!chol_factor_floor::<false>(a, k, &mut l), "{a:?}");
        assert!(!chol_factor_floor::<true>(a, k, &mut l), "{a:?}");
    }
    assert!(chol_factor_floor::<false>(&[4.0], 1, &mut l));
    assert_eq!(l, [2.0]);
}

/// A row of weight 0 counts in no clock, to the bit: the next row's decay is
/// taken once from the stamp of the last row that counted, not summed over
/// the steps, which rounds otherwise (from 0.1 by way of 0.2 to 5.3).
#[test]
fn the_gap_over_a_row_of_weight_zero_is_taken_once_from_the_stamps() {
    let mut c = cfg_of(1, 0.7);
    c.decay = crate::Decay::Halflife(1.0);
    c.min_weight = 0.0;
    let fed = |rows: &[(f64, f64)]| {
        let mut m = Expectile::new(c.clone()).unwrap();
        let mut last = None;
        for &(at, w) in rows {
            m.stamp_next(Stamp::from(at));
            m.step(&[at], &[Some(2.0 * at)], at - last.unwrap_or(at), w);
            last = Some(at);
        }
        m.n_eff()
    };
    assert_ne!((0.2 - 0.1) + (5.3 - 0.2), 5.3 - 0.1);
    let without = fed(&[(0.1, 1.0), (5.3, 0.01)]);
    let with = fed(&[(0.1, 1.0), (0.2, 0.0), (5.3, 0.01)]);
    assert_eq!(with.to_bits(), without.to_bits(), "{with} {without}");
}
