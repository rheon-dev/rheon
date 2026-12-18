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
/// `sqrt(1 + e / (n - e - 1))` at the coefficients the rows have determined,
/// `e` at most `k`: infinite through `n = k + 1`, and at `p0 = 1`, a prior of
/// a row a slope, shut at `√2` through `n = 2k` and open from `n = 2k + 2`,
/// where the count opened. At the gate, a ratio of the count's below `√2`
/// stands in for `e`'s. The per-row form reads otherwise, so the two are
/// not one statistic.
#[test]
fn without_forgetting_the_size_is_the_rows_learned() {
    let mut m = bound(4, f64::INFINITY);
    let k = 5.0;
    let sq2 = 2f64.sqrt();
    let mut s = 3u64;
    for i in 0..40usize {
        let n = m.gate.kish(0);
        assert_eq!(n, i as f64, "row {i}");
        let e = m.gate_count(0);
        assert!(e <= k && e >= 1.0, "row {i}: {e}");
        let want = crate::bound_ratio(e, n);
        assert_eq!(gate(&m).to_bits(), want.to_bits(), "row {i}");
        if i <= 10 {
            assert!(gate(&m) >= sq2, "row {i}: {}", gate(&m));
        } else if i >= 12 {
            assert!(gate(&m) < sq2, "row {i}: {}", gate(&m));
        }
        let (x, y) = row(&mut s, 4);
        let mut by_row = Vec::new();
        let mut at_gate = Vec::new();
        m.error_inflation_gate_into(&x, 1.0, &mut at_gate, sq2);
        let by_count = crate::bound_ratio(k, n);
        let stood = if by_count < sq2 { by_count } else { want };
        assert_eq!(at_gate, vec![stood], "the gate reads the stream's bound");
        assert_eq!(at_gate[0] < sq2, want < sq2, "row {i}: the gate's side");
        m.row_error_inflation_into(&x, 1.0, &mut by_row);
        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
}

/// The posterior, in the caller's units, of a filter that forgets nothing:
/// the prior as the filter sizes it on the row `t0` its slopes' scales are
/// first usable -- each slope `N(0, p0)` on the anchor's standardized
/// feature, the intercept with the information `t0` rows of unit weight
/// gave it, independent of them -- carried to raw coordinates, plus every
/// row from `t0` on, `[1, x]` raw. Returns `A`, row-major.
fn raw_posterior_information(
    rows: &[(Vec<f64>, f64)],
    t0: usize,
    p0: f64,
    anchor_mean: &[f64],
    anchor_scale: &[f64],
) -> Vec<f64> {
    let k = anchor_mean.len() + 1;
    // b = T c: b_0 = c_0 + Σ c_i m_i, b_i = s_i c_i.
    let mut t = vec![0.0; k * k];
    t[0] = 1.0;
    for i in 1..k {
        t[i] = anchor_mean[i - 1];
        t[i * k + i] = anchor_scale[i - 1];
    }
    let prior: Vec<f64> = (0..k)
        .map(|i| if i == 0 { t0 as f64 } else { 1.0 / p0 })
        .collect();
    let mut a = vec![0.0; k * k];
    for r in 0..k {
        for c in 0..k {
            a[r * k + c] = (0..k).map(|l| t[l * k + r] * prior[l] * t[l * k + c]).sum();
        }
    }
    for (x, _) in &rows[t0..] {
        let z: Vec<f64> = std::iter::once(1.0).chain(x.iter().copied()).collect();
        for r in 0..k {
            for c in 0..k {
                a[r * k + c] += z[r] * z[c];
            }
        }
    }
    a
}

/// Each slope's share is `s₁ P_ii` in the current standardized coordinates:
/// `s₁ s_i² Var(c_i)`, `s_i` the feature's scale as it stands and `Var(c_i)`
/// the posterior variance of its coefficient in the caller's units, read
/// here from faer's LU on the information summed independently of the
/// filter, at priors of 1, 0.1 and 0.01 rows' uncertainty. `e` is that
/// sum, each share at most 1 and the intercept 1. A prior of a row a slope
/// earns nothing on these rows (the rows' own centred spread is under
/// `s₁`); tighter ones earn more, and less as the rows come.
#[test]
fn the_credit_is_each_slopes_posterior_share_by_faers_lu() {
    let nf = 3;
    let mut last = Vec::new();
    for p0 in [1.0, 0.1, 0.01] {
        let mut c = cfg(nf, 1, vec![f64::INFINITY]);
        c.noise_units = true;
        c.calibrated_noise = true;
        c.min_weight = 0.0;
        c.p0 = p0;
        let mut m = Kalman::new(c).unwrap();
        m.set_inflation_form(crate::InflationForm::Bound);
        let mut s = 41u64;
        let rows: Vec<_> = (0..60).map(|_| row(&mut s, nf)).collect();
        let mut sized_at = None;
        let mut anchor = (Vec::new(), Vec::new());
        for (i, (x, y)) in rows.iter().enumerate() {
            // The moments as they stand before the row: what a slot sized
            // on it is anchored at.
            let (mean, lo, _) = m.stats.parts();
            let before = (
                (1..=nf).map(|j| mean[j] + lo[j]).collect::<Vec<_>>(),
                (1..=nf).map(|j| m.current_scale(j).0).collect::<Vec<_>>(),
            );
            m.step(x, &[Some(*y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            if sized_at.is_none() && (1..=nf).all(|j| m.sized::<false>(0, j)) {
                sized_at = Some(i);
                anchor = before;
            }
            let Some(t0) = sized_at else { continue };
            let a = raw_posterior_information(&rows[..=i], t0, p0, &anchor.0, &anchor.1);
            let inv = crate::oracle::inverse(&a);
            let s1 = m.gate.s1[0];
            let k = nf + 1;
            let want: f64 = 1.0
                + (1..k)
                    .map(|j| {
                        let sc = m.current_scale(j).0;
                        (s1 * sc * sc * inv[j * k + j]).min(1.0)
                    })
                    .sum::<f64>();
            let got = m.gate_count(0);
            assert!(
                (got - want).abs() <= 1e-9 * want,
                "p0 {p0}, row {i}: {got} against {want}"
            );
        }
        // The third row sizes the slopes: the moments' first usable variance.
        assert_eq!(sized_at, Some(2), "p0 {p0}");
        last.push(m.gate_count(0));
    }
    assert_eq!(last[0], 4.0, "{last:?}");
    assert!(last[2] < last[1] && last[1] < 4.0, "{last:?}");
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

/// A filter as the bank builds it at a prior `p0`.
fn bound_p0(n_feat: usize, coef_hl: f64, p0: f64) -> Kalman {
    let mut c = cfg(n_feat, 1, vec![coef_hl]);
    c.noise_units = true;
    c.calibrated_noise = true;
    c.min_weight = 0.0;
    c.p0 = p0;
    let mut m = Kalman::new(c).unwrap();
    m.set_inflation_form(crate::InflationForm::Bound);
    m
}

/// The prior's credit ages with the rows: under a discount the cap holds
/// at `p0`, the retention ages `s₁` and what is left of the prior alike, so
/// a settled filter counts every coefficient again (`e` within 1% of
/// `k_total` at 20 features, `coef_half_life = 10`, `p0 = 0.01`), where
/// on its eleventh row the same prior counted for about two in five. Read
/// as `1 - P_ii / p0`, the prior would count whole for good.
#[test]
fn a_settled_capped_filter_counts_every_coefficient() {
    let nf = 19;
    let mut m = bound_p0(nf, 10.0, 0.01);
    let mut s = 47u64;
    let mut early = f64::NAN;
    for i in 0..1_000usize {
        let (x, y) = row(&mut s, nf);
        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        if i == 10 {
            early = m.gate_count(0);
        }
    }
    let k = (nf + 1) as f64;
    let e = m.gate_count(0);
    assert!(early < 0.75 * k, "early {early}");
    assert!(e >= 0.99 * k && e <= k, "settled {e} of {k}");
}

/// Without `standardize` the features' scales are not in the state, and
/// the gate counts every coefficient whatever the prior; the square-root
/// form reads the same `e` as the covariance form; and `e` is the same at
/// every scale of the weights, the prior being `p0 / w̄`.
#[test]
fn the_credit_needs_the_scales_is_one_in_either_form_and_is_scale_free() {
    let mut raw = bound_with(3, f64::INFINITY, false);
    raw.cfg.p0 = 0.01;
    let cov = bound_p0(3, 30.0, 0.05);
    let mut root = cov
        .clone()
        .with_covariance_form(CovarianceForm::SquareRoot)
        .unwrap();
    let mut ms = [cov.clone(), cov.clone(), cov];
    let mut s = 53u64;
    for i in 0..200usize {
        let (x, y) = row(&mut s, 3);
        let w = 0.5 + lcg(&mut s).abs();
        let d = if i == 0 { 0.0 } else { 1.0 };
        raw.step(&x, &[Some(y)], d, 1.0);
        assert_eq!(raw.gate_count(0), 4.0, "row {i}");
        root.step(&x, &[Some(y)], d, w);
        for (m, scale) in ms.iter_mut().zip([1.0, 1e-3, 1e3]) {
            m.step(&x, &[Some(y)], d, w * scale);
        }
        let e = ms[0].gate_count(0);
        assert!(e < 4.0 || !(2..=20).contains(&i), "row {i}: {e}");
        for o in ms[1..].iter().chain([&root]) {
            let eo = o.gate_count(0);
            assert!((eo - e).abs() <= 1e-9 * e, "row {i}: {eo} against {e}");
        }
    }
}

/// Against the true mean, a truth drawn from the prior the filter states
/// (each slope `N(0, p0)` on unit-variance features, unit noise): on the
/// rows the credit serves and the count withholds, the realized estimation
/// error over the noise is under 1 on average and at most the gate's own
/// claim, `e / (n - e - 1)`, read before the row (400 streams a cell, `p0`
/// 0.1 and 0.01, 5 and 10 features, with and without a `coef_half_life`).
#[test]
fn on_the_rows_the_credit_adds_the_claim_bounds_the_error_given_the_prior() {
    let sq2 = 2f64.sqrt();
    for nf in [5usize, 10] {
        let k = (nf + 1) as f64;
        for coef_hl in [f64::INFINITY, 50.0] {
            for p0 in [0.1, 0.01] {
                let (mut real, mut claim, mut added) = (0.0, 0.0, 0usize);
                let mut s = 61u64 + nf as u64;
                for _ in 0..400 {
                    let mut m = bound_p0(nf, coef_hl, p0);
                    let b: Vec<f64> = (0..nf).map(|_| normal(&mut s) * p0.sqrt()).collect();
                    for i in 0..(2 * nf + 4) {
                        let x: Vec<f64> = (0..nf).map(|_| normal(&mut s)).collect();
                        let mu = 0.5 + x.iter().zip(&b).map(|(a, c)| a * c).sum::<f64>();
                        let y = mu + normal(&mut s);
                        let n = m.gate.kish(0);
                        let by_count = crate::bound_ratio(k, n);
                        let stat = gate(&m);
                        let pred = m
                            .step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0)
                            .pred[0];
                        if stat < sq2 && by_count >= sq2 {
                            added += 1;
                            real += (pred - mu) * (pred - mu);
                            claim += stat * stat - 1.0;
                        }
                    }
                }
                let (real, claim) = (real / added as f64, claim / added as f64);
                assert!(added >= 400, "{nf} {coef_hl} {p0}: {added} rows added");
                assert!(
                    real < 1.0 && real <= claim,
                    "{nf} features, coef_half_life {coef_hl}, p0 {p0}: {real} against a claim of {claim} over {added} rows"
                );
            }
        }
    }
}
