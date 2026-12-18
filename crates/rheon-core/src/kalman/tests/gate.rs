//! The noise gate's bound on the filter's own Kish size (`kalman/gate.rs`):
//! the sums against what they are of, the statistic against the bound, and
//! the sums through a save, a gap, rows that observe nothing and the
//! square-root form.

use super::*;

/// A filter as the bank builds it (in units of the noise, the noise
/// calibrated), its gate on the bound.
fn bound(n_feat: usize, coef_hl: f64) -> Kalman {
    bound_with(n_feat, coef_hl, true)
}

fn bound_with(n_feat: usize, coef_hl: f64, standardize: bool) -> Kalman {
    let mut c = cfg(n_feat, 1, vec![coef_hl]);
    c.standardize = standardize;
    c.noise_units = true;
    c.calibrated_noise = true;
    c.min_weight = 0.0;
    let mut m = Kalman::new(c).unwrap();
    m.set_inflation_form(crate::InflationForm::Bound);
    m
}

fn row(s: &mut u64, n_feat: usize) -> (Vec<f64>, f64) {
    let x: Vec<f64> = (0..n_feat).map(|_| normal(s)).collect();
    let y = 0.5
        + x.iter()
            .enumerate()
            .map(|(j, v)| (1.0 - j as f64) * v)
            .sum::<f64>()
        + normal(s);
    (x, y)
}

fn gate(m: &Kalman) -> f64 {
    let mut out = Vec::new();
    assert!(m.error_inflation_into(&mut out));
    out[0]
}

/// With no forgetting every learned row keeps its weight: at unit weights
/// the size is the count of rows learned, to the bit, and the gate reads
/// `sqrt(1 + k / (n - k - 1))`, infinite through `n = k + 1` and shut at
/// `√2` through `n = 2k + 1`, open on the next row. The per-row form reads
/// otherwise, so the two are not one statistic.
#[test]
fn without_forgetting_the_size_is_the_rows_learned() {
    let mut m = bound(4, f64::INFINITY);
    let k = 5.0;
    let mut s = 3u64;
    for i in 0..40usize {
        let n = m.gate.kish(0);
        assert_eq!(n, i as f64, "row {i}");
        let want = crate::bound_ratio(k, n);
        assert_eq!(gate(&m).to_bits(), want.to_bits(), "row {i}");
        assert_eq!(gate(&m) >= 2f64.sqrt(), i <= 11, "row {i}: {}", gate(&m));
        let (x, y) = row(&mut s, 4);
        let mut by_row = Vec::new();
        let mut at_gate = Vec::new();
        m.error_inflation_gate_into(&x, 1.0, &mut at_gate, 2f64.sqrt());
        assert_eq!(at_gate, vec![want], "the gate reads the stream's bound");
        m.row_error_inflation_into(&x, 1.0, &mut by_row);
        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
}

/// Under a scalar `coef_half_life` the retention is the discount, `λ =
/// 2^(-1/h)` a row once the prior's cap no longer binds, so a long stream's
/// size settles at the geometric ceiling `(1 + λ)/(1 − λ)` (28.9, 57.7 and
/// 144.3 at `h` = 10, 20 and 50), where the sums aged at the spec's
/// half-life of 200 would read 577.
#[test]
fn under_a_half_life_the_size_settles_at_the_memorys_ceiling() {
    for h in [10.0, 20.0, 50.0] {
        let mut m = bound(4, h);
        let mut s = 11u64;
        for i in 0..3_000usize {
            let (x, y) = row(&mut s, 4);
            m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let lam = (-1.0 / h).exp2();
        let ceiling = (1.0 + lam) / (1.0 - lam);
        let n = m.gate.kish(0);
        assert!(
            (n / ceiling - 1.0).abs() < 1e-6,
            "h {h}: {n} against {ceiling}"
        );
    }
}

/// Rows that observe nothing, and rows of weight 0, age `P` and the sums
/// alike and add nothing: the size after them is the size after one step
/// of their whole span, to the rounding of the ratios' product. (On raw
/// features: a null target's row moves the standardizer's moments, which
/// the stream with one step does not see.)
#[test]
fn rows_that_observe_nothing_age_the_sums_as_one_step_of_their_span() {
    let (mut one, mut cut) = (bound_with(3, 20.0, false), bound_with(3, 20.0, false));
    let mut s = 5u64;
    for i in 0..300usize {
        let (x, y) = row(&mut s, 3);
        let d = if i == 0 { 0.0 } else { 1.0 };
        if i % 7 == 3 {
            // A span of 4 clock units: one step, or four cut by a null
            // target, a zero weight and a null again.
            one.step(&x, &[Some(y)], 4.0, 1.0);
            cut.step(&x, &[None], 1.0, 1.0);
            cut.step(&x, &[Some(y)], 1.0, 0.0);
            cut.step(&x, &[None], 1.0, 1.0);
            cut.step(&x, &[Some(y)], 1.0, 1.0);
        } else {
            one.step(&x, &[Some(y)], d, 1.0);
            cut.step(&x, &[Some(y)], d, 1.0);
        }
        let (a, b) = (one.gate.kish(0), cut.gate.kish(0));
        assert!(
            (a - b).abs() <= 1e-9 * a.max(1.0),
            "row {i}: {a} against {b}"
        );
    }
}

/// The size is of the weights' shape, not their unit: weights times 1e-3
/// and 1e3 read the same size and the same gate as weights of 1, to the
/// rounding.
#[test]
fn the_size_is_the_same_at_every_scale_of_the_weights() {
    let mut ms = [bound(3, 30.0), bound(3, 30.0), bound(3, 30.0)];
    let mut s = 13u64;
    for i in 0..400usize {
        let (x, y) = row(&mut s, 3);
        let w = 0.5 + lcg(&mut s).abs();
        let d = if i == 0 { 0.0 } else { 1.0 };
        for (m, scale) in ms.iter_mut().zip([1.0, 1e-3, 1e3]) {
            m.step(&x, &[Some(y)], d, w * scale);
        }
        let n = ms[0].gate.kish(0);
        for m in &ms[1..] {
            let o = m.gate.kish(0);
            assert!(
                (o - n).abs() <= 1e-9 * n.max(1.0),
                "row {i}: {o} against {n}"
            );
        }
    }
}

/// The square-root form reads the same traces, and so the same size.
#[test]
fn the_square_root_form_reads_the_same_size() {
    let a = bound(3, 15.0);
    let mut b = a
        .clone()
        .with_covariance_form(CovarianceForm::SquareRoot)
        .unwrap();
    let mut a = a;
    let mut s = 17u64;
    for i in 0..500usize {
        let (x, y) = row(&mut s, 3);
        let d = if i == 0 { 0.0 } else { 1.0 + (i % 3) as f64 };
        a.step(&x, &[Some(y)], d, 1.0);
        b.step(&x, &[Some(y)], d, 1.0);
        let (na, nb) = (a.gate.kish(0), b.gate.kish(0));
        assert!(
            (na - nb).abs() <= 1e-9 * na.max(1.0),
            "row {i}: {na} against {nb}"
        );
    }
}

/// The sums are the state's: saved, loaded and stepped on, a filter
/// continues to the bit and saves the bytes it loaded; a filter that reads
/// the per-row form writes none.
#[test]
fn the_sums_save_and_continue_and_the_per_row_form_writes_none() {
    let mut m = bound(3, 25.0);
    let mut s = 23u64;
    let rows: Vec<_> = (0..200).map(|_| row(&mut s, 3)).collect();
    for (i, (x, y)) in rows[..100].iter().enumerate() {
        m.step(x, &[Some(*y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let mut back = Kalman::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
    assert!(back.gate.is_on());
    assert_eq!(rmp_serde::to_vec_named(&back.state()).unwrap(), bytes);
    for (x, y) in &rows[100..] {
        let a = m.step(x, &[Some(*y)], 1.0, 1.0).pred;
        let b = back.step(x, &[Some(*y)], 1.0, 1.0).pred;
        assert_eq!(a, b);
        assert_eq!(gate(&m).to_bits(), gate(&back).to_bits());
    }
    let mut c = cfg(3, 1, vec![25.0]);
    c.noise_units = true;
    let mut plain = Kalman::new(c).unwrap();
    for (i, (x, y)) in rows.iter().enumerate() {
        plain.step(x, &[Some(*y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let v = rmpv::decode::read_value(&mut &rmp_serde::to_vec_named(&plain.state()).unwrap()[..])
        .unwrap();
    assert!(!format!("{v}").contains("\"gate\""), "{v}");
    // The per-row form's gate reads the row.
    let (x, _) = &rows[0];
    let (mut at_gate, mut by_row) = (Vec::new(), Vec::new());
    plain.error_inflation_gate_into(x, 1.0, &mut at_gate, 2f64.sqrt());
    plain.row_error_inflation_into(x, 1.0, &mut by_row);
    assert_eq!(at_gate, by_row);
}

/// A loaded state whose sums are not a pair a covariance, or not numbers
/// of at least 0, is refused.
#[test]
fn a_damaged_set_of_sums_is_refused() {
    let mut m = bound(2, 25.0);
    let mut s = 29u64;
    for i in 0..30usize {
        let (x, y) = row(&mut s, 2);
        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let mut bad = m.clone();
    bad.gate.set_on(false, 1);
    bad.gate.set_on(true, 2);
    let bytes = rmp_serde::to_vec_named(&bad.state()).unwrap();
    let loaded = rmp_serde::from_slice::<State>(&bytes);
    assert!(loaded.is_err() || Kalman::restore(&loaded.unwrap()).is_err());
}

/// Under `share_p` one covariance learns each row once, whatever the
/// targets it observes, and both targets read its size.
#[test]
fn shared_covariance_counts_each_row_once() {
    let mut c = cfg(2, 2, vec![f64::INFINITY]);
    c.noise_units = true;
    c.calibrated_noise = true;
    c.share_p = true;
    c.min_weight = 0.0;
    let mut m = Kalman::new(c).unwrap();
    m.set_inflation_form(crate::InflationForm::Bound);
    let mut s = 31u64;
    for i in 0..30usize {
        let (x, y) = row(&mut s, 2);
        let ys = [Some(y), (i % 2 == 0).then_some(2.0 * y)];
        m.step(&x, &ys, if i == 0 { 0.0 } else { 1.0 }, 1.0);
        assert_eq!(m.gate.kish(0), (i + 1) as f64);
    }
    let mut out = Vec::new();
    m.error_inflation_into(&mut out);
    assert_eq!(out[0], out[1]);
}
