//! The noise gate's two statistics (PLAN 763): the bound a spec's model
//! reads, against `bound_ratio` at Kish's size of the learned rows, and
//! the in-sample form a state saved before schema 76 keeps, to its bits.

use super::*;
use crate::OnlineModel;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn cfg(hl: f64) -> RlsCfg {
    RlsCfg {
        n_features: 4,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(hl),
        delta: 1.0,
        coef_prior: None,
        min_weight: 0.0,
        constraints: None,
    }
}

fn gate(m: &Rls) -> f64 {
    let mut out = Vec::new();
    assert!(m.error_inflation_into(&mut out));
    assert_eq!(out[0].to_bits(), out[1].to_bits());
    out[0]
}

/// Under the bound the gate reads `sqrt(1 + e / (n - e - 1))` at `n =
/// s₁² / s₂` and `e = gate_count()` (equal to `k` when the prior is
/// negligible); in-sample it reads `sqrt(1 + k s₂ / s₁²)` as before,
/// bit-for-bit unchanged. With no decay and unit weights `n` is the rows
/// learned: without a prior the bound shuts `√2` through `2k + 1` rows and
/// the in-sample form through `k` (a row with a null target learns nothing,
/// and counts in neither).
#[test]
fn the_bound_and_the_in_sample_form_read_their_own_statistics() {
    let mut no_prior_cfg = cfg(f64::INFINITY);
    // Below machine epsilon relative to tr(A), so `e == k` even at the exact
    // `learned = 2k + 1` tie where `bound_ratio(k, 2k + 1) == sqrt(2)`.
    no_prior_cfg.delta = 1e-18;
    let mut no_prior = Rls::new(no_prior_cfg).unwrap();
    no_prior.set_inflation_form(crate::InflationForm::Bound);
    let mut bound = Rls::new(cfg(f64::INFINITY)).unwrap();
    bound.set_inflation_form(crate::InflationForm::Bound);
    let mut kept = Rls::new(cfg(f64::INFINITY)).unwrap();
    let k = 5.0;
    let limit = 2f64.sqrt();
    let mut s = 5u64;
    let mut learned = 0.0;
    for i in 0..30usize {
        let g_np = gate(&no_prior);
        let want_k = crate::bound_ratio(k, learned);
        assert!(
            g_np == want_k || (g_np - want_k).abs() <= 1e-10 * want_k,
            "{i}: {g_np} vs {want_k}"
        );
        assert_eq!(g_np >= limit, learned <= 2.0 * k + 1.0, "{i}");

        let g_b = gate(&bound);
        let want_e = crate::bound_ratio(bound.gate_count(), learned);
        assert_eq!(g_b.to_bits(), want_e.to_bits(), "{i}");
        // Fast-path `error_inflation_gate_into` agrees with `error_inflation_into`
        // on which side of `limit` every row sits.
        let mut g_fast = Vec::new();
        assert!(bound.error_inflation_gate_into(&[], 0.0, &mut g_fast, limit));
        assert_eq!(g_fast[0] >= limit, g_b >= limit, "{i}");

        let want = if learned > 0.0 {
            (1.0 + k * (learned / learned) / learned).sqrt()
        } else {
            f64::INFINITY
        };
        assert_eq!(gate(&kept), want, "{i}");
        assert_eq!(gate(&kept) >= limit, learned <= k, "{i}");

        let x: Vec<f64> = (0..4).map(|_| lcg(&mut s)).collect();
        let y = if i % 5 == 4 { None } else { Some(x[0] - x[2]) };
        for m in [&mut no_prior, &mut bound, &mut kept] {
            m.step(&x, &[y, y], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        learned += f64::from(u8::from(y.is_some()));
    }
}

/// Under decay and uneven weights the bound reads Kish's size of the
/// decayed weights, the recursion by hand, at `e = gate_count()` (and at
/// `k` once the prior is negligible), to a few roundings.
#[test]
fn under_decay_the_bound_reads_kish_of_the_decayed_weights() {
    let mut m = Rls::new(cfg(20.0)).unwrap();
    m.set_inflation_form(crate::InflationForm::Bound);
    let mut np_cfg = cfg(20.0);
    np_cfg.delta = 1e-12;
    let mut m_np = Rls::new(np_cfg).unwrap();
    m_np.set_inflation_form(crate::InflationForm::Bound);
    let lam = (-1.0f64 / 20.0).exp2();
    let (mut s1, mut s2) = (0.0, 0.0);
    let mut s = 9u64;
    for i in 0..300usize {
        let n = if s2 > 0.0 { s1 * s1 / s2 } else { 0.0 };
        let want = crate::bound_ratio(m.gate_count(), n);
        let got = gate(&m);
        assert!(
            got == want || (got - want).abs() <= 1e-12 * want,
            "{i}: {got} against {want}"
        );
        let want_k = crate::bound_ratio(5.0, n);
        let got_np = gate(&m_np);
        assert!(
            got_np == want_k || (got_np - want_k).abs() <= 1e-10 * want_k,
            "{i}: no-prior {got_np} against {want_k}"
        );
        let x: Vec<f64> = (0..4).map(|_| lcg(&mut s)).collect();
        let w = 0.2 + 3.0 * lcg(&mut s);
        let d = if i == 0 { 0.0 } else { 1.0 };
        let l = if i == 0 { 1.0 } else { lam };
        m.step(&x, &[Some(x[1]), Some(x[3])], d, w);
        m_np.step(&x, &[Some(x[1]), Some(x[3])], d, w);
        s1 = l * s1 + w;
        s2 = l * l * s2 + w * w;
    }
}

/// Oracle against faer's partial-pivot LU on an independently summed Gram
/// `A = G + α I`: `gate_count()` is at or above the exact hat trace
/// `tr(G A⁻¹) = k - α tr(A⁻¹)` on every row (Cauchy-Schwarz upper bound),
/// and equals `tr(G A⁻¹)` to machine precision on an isotropic design `A ∝ I`.
#[test]
fn the_credit_bounds_the_hat_trace_by_faers_lu_and_is_exact_when_isotropic() {
    for hl in [f64::INFINITY, 25.0] {
        for delta in [1.0, 10.0, 100.0] {
            let mut c = cfg(hl);
            c.delta = delta;
            let k = c.k_total();
            let mut m = Rls::new(c).unwrap();
            m.set_inflation_form(crate::InflationForm::Bound);
            let lam = (-1.0f64 / hl).exp2();
            let mut g = vec![0.0; k * k];
            let mut faded = 1.0;
            let mut s = 17u64 ^ delta.to_bits();
            for i in 0..40usize {
                let (_, sized) = m.prior_unit();
                let alpha = delta * faded * sized;
                let mut a = g.clone();
                for d in 0..k {
                    a[d * k + d] += alpha;
                }
                let a_inv = crate::oracle::inverse(&a);
                let tr_a: f64 = (0..k).map(|d| a[d * k + d]).sum();
                let tr_a_inv: f64 = (0..k).map(|d| a_inv[d * k + d]).sum();
                let tr_h = k as f64 - alpha * tr_a_inv;
                let want_e = (k as f64 * (1.0 - k as f64 * alpha / tr_a)).clamp(0.0, k as f64);
                let got_e = m.gate_count();
                assert!(
                    (got_e - want_e).abs() <= 1e-11 * (k as f64),
                    "hl={hl} delta={delta} i={i}: got {got_e} vs formula {want_e}"
                );
                assert!(
                    got_e + 1e-11 >= tr_h,
                    "hl={hl} delta={delta} i={i}: got {got_e} < hat trace {tr_h}"
                );
                assert!(got_e <= k as f64);

                let x: Vec<f64> = (0..4).map(|_| 2.0 * lcg(&mut s) - 1.0).collect();
                let w = 0.4 + 2.5 * lcg(&mut s);
                let d_clk = if i == 0 { 0.0 } else { 1.0 };
                let l = if i == 0 { 1.0 } else { lam };
                m.step(&x, &[Some(x[0] + x[1]), Some(x[2])], d_clk, w);
                faded *= l;
                for v in &mut g {
                    *v *= l;
                }
                let z = [1.0, x[0], x[1], x[2], x[3]];
                for r in 0..k {
                    for col in 0..k {
                        g[r * k + col] += w * z[r] * z[col];
                    }
                }
            }
        }
    }

    // Isotropic design (`fit_intercept = false`, cycling standard basis vectors):
    // after every full cycle of `k` unit-weight rows, `G = c I`, `A = (c + α) I`,
    // and `gate_count()` equals `tr(G A⁻¹)` to machine precision.
    let k = 4usize;
    let delta = 12.0;
    let mut m = Rls::new(RlsCfg {
        n_features: k,
        n_targets: 1,
        fit_intercept: false,
        decay: Decay::Halflife(f64::INFINITY),
        delta,
        coef_prior: None,
        min_weight: 0.0,
        constraints: None,
    })
    .unwrap();
    m.set_inflation_form(crate::InflationForm::Bound);
    let mut g = vec![0.0; k * k];
    for cycle in 0..8usize {
        for axis in 0..k {
            let mut x = vec![0.0; k];
            x[axis] = 1.0;
            m.step(&x, &[Some(0.5)], 1.0, 1.0);
            g[axis * k + axis] += 1.0;
        }
        let mut a = g.clone();
        for d in 0..k {
            a[d * k + d] += delta;
        }
        let a_inv = crate::oracle::inverse(&a);
        let tr_h = k as f64 - delta * (0..k).map(|d| a_inv[d * k + d]).sum::<f64>();
        let got_e = m.gate_count();
        assert!(
            (got_e - tr_h).abs() < 1e-12,
            "cycle {cycle}: isotropic got {got_e} vs tr(H) {tr_h}"
        );
    }
}

/// First-principles catch on linear equality constraints (`q > 0`):
/// `k = 2, q = 1, C = [1, 0], alpha = 100, A = diag(100, 200)` (so `G =
/// diag(0, 100)`). The true constrained hat trace is `tr(H_c) = 100 / 200 =
/// 0.5`, while the naive formula `(k - q) * (1 - k * alpha / tr(A)) = 1 *
/// (1 - 200 / 300) = 1/3 < 0.5` under-counts. `gate_count()` returns the
/// conservative free count `k - q = 1.0`.
#[test]
fn constraints_return_conservative_free_count_avoiding_undercount() {
    let lc = LinearConstraints {
        matrix: vec![vec![1.0, 0.0]],
        rhs: vec![0.0],
    };
    let mut m = Rls::new(RlsCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: false,
        decay: Decay::Halflife(f64::INFINITY),
        delta: 100.0,
        coef_prior: None,
        min_weight: 0.0,
        constraints: Some(lc),
    })
    .unwrap();
    m.set_inflation_form(crate::InflationForm::Bound);
    for i in 0..100usize {
        m.step(
            &[0.0, 1.0],
            &[Some(1.0)],
            if i == 0 { 0.0 } else { 1.0 },
            1.0,
        );
    }
    let tr_a: f64 = m.r.iter().map(|v| v * v).sum();
    assert!((tr_a - 300.0).abs() < 1e-10, "tr(A) = {tr_a}");
    let tr_h_constrained = 100.0 / 200.0;
    let naive = (2.0 - 1.0) * (1.0 - 2.0 * 100.0 / tr_a);
    assert!(
        naive < tr_h_constrained - 0.16,
        "naive {naive} vs {tr_h_constrained}"
    );
    assert_eq!(m.gate_count(), 1.0);
    assert!(m.gate_count() >= tr_h_constrained);
}

/// Pre-`faded` saved states (`faded == None`) receive no credit (`e = k`),
/// a strong prior (`delta = 100`) still withholds through 1 learned row and
/// serves from 2 learned rows, and multiplying all weights by `1e-3` or
/// `1e3` leaves `gate_count()` and the bound statistic invariant.
#[test]
fn faded_none_two_row_floor_and_weight_scale_invariance() {
    let mut c = cfg(f64::INFINITY);
    c.delta = 100.0;
    let mut strong = Rls::new(c.clone()).unwrap();
    strong.set_inflation_form(crate::InflationForm::Bound);
    let limit = 2f64.sqrt();
    // 0 learned rows: infinite.
    assert!(gate(&strong).is_infinite());
    strong.step(&[0.2, -0.3, 0.5, -0.1], &[Some(0.4), Some(0.1)], 0.0, 1.0);
    // 1 learned row: still infinite (one formula everywhere, >= 2 learned rows).
    assert!(gate(&strong).is_infinite());
    strong.step(&[-0.4, 0.7, -0.2, 0.3], &[Some(-0.2), Some(0.5)], 1.0, 1.0);
    // 2 learned rows with a 100-row prior: served (< sqrt(2)).
    assert!(gate(&strong) < limit, "row 2: {}", gate(&strong));

    // `faded == None` returns `k_total` (no credit).
    let mut pre_faded = strong.clone();
    pre_faded.faded = None;
    assert_eq!(pre_faded.gate_count(), c.k_total() as f64);

    // Weight-scale invariance across 1e-3, 1, 1e3 under uneven weights and decay.
    let mut base_c = cfg(30.0);
    base_c.delta = 25.0;
    let mut ms: Vec<Rls> = [1e-3, 1.0, 1e3]
        .into_iter()
        .map(|_| {
            let mut r = Rls::new(base_c.clone()).unwrap();
            r.set_inflation_form(crate::InflationForm::Bound);
            r
        })
        .collect();
    let scales = [1e-3_f64, 1.0, 1e3];
    let mut s = 29u64;
    for i in 0..40usize {
        let x: Vec<f64> = (0..4).map(|_| lcg(&mut s) - 0.5).collect();
        let w = 0.3 + 2.7 * lcg(&mut s);
        let d = if i == 0 { 0.0 } else { 1.0 };
        let e0 = ms[0].gate_count();
        let g0 = gate(&ms[0]);
        for m in &ms[1..] {
            assert!(
                (m.gate_count() - e0).abs() <= 1e-11,
                "i={i}: {} vs {e0}",
                m.gate_count()
            );
            let gm = gate(m);
            assert!(
                gm == g0 || (gm - g0).abs() <= 1e-11 * g0,
                "i={i}: {gm} vs {g0}"
            );
        }
        for (m, sc) in ms.iter_mut().zip(scales) {
            m.step(&x, &[Some(x[0]), Some(x[1])], d, w * sc);
        }
    }
}

/// The form is the state's: `Bound` is written and loads as itself;
/// `InSample` is not written, so a state saved before the field loads as
/// it, and a state of the in-sample form saves the bytes it did.
#[test]
fn the_form_travels_with_the_state() {
    let mut m = Rls::new(cfg(30.0)).unwrap();
    m.set_inflation_form(crate::InflationForm::Bound);
    let mut plain = Rls::new(cfg(30.0)).unwrap();
    let mut s = 13u64;
    for i in 0..50usize {
        let x: Vec<f64> = (0..4).map(|_| lcg(&mut s)).collect();
        for r in [&mut m, &mut plain] {
            r.step(
                &x,
                &[Some(x[0]), Some(x[1])],
                if i == 0 { 0.0 } else { 1.0 },
                1.0,
            );
        }
    }
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let back = Rls::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
    assert_eq!(gate(&back).to_bits(), gate(&m).to_bits());
    assert_eq!(rmp_serde::to_vec_named(&back.state()).unwrap(), bytes);
    let named = rmp_serde::to_vec_named(&plain.state()).unwrap();
    let v = rmpv::decode::read_value(&mut &named[..]).unwrap();
    assert!(!format!("{v}").contains("inflation_form"), "{v}");
    assert!(
        format!("{}", rmpv::decode::read_value(&mut &bytes[..]).unwrap())
            .contains("inflation_form")
    );
}

/// The count's ratio, `O(1)`, decides a row where it is under the gate's
/// limit: `gate_count()`, `O(k²)`, is at most the count's `k`, so it could
/// only read the ratio lower still. It is read on the rows the count would
/// withhold, those at or past the limit, and on no other.
#[test]
fn the_determined_count_is_read_only_where_the_count_would_withhold() {
    let reads = || GATE_COUNTS.with(std::cell::Cell::get);
    let mut m = Rls::new(cfg(f64::INFINITY)).unwrap();
    m.set_inflation_form(crate::InflationForm::Bound);
    let mut s = 3u64;
    let mut out = Vec::new();
    for rows in 1..=40 {
        let x: Vec<f64> = (0..4).map(|_| lcg(&mut s)).collect();
        m.step(&x, &[Some(x[0]), Some(x[1])], 1.0, 1.0);
        let by_count = crate::bound_ratio(5.0, f64::from(rows));
        for limit in [1.01, 1.2, by_count, by_count.next_up(), f64::INFINITY] {
            let n = reads();
            assert!(m.error_inflation_gate_into(&[], 0.0, &mut out, limit));
            let read = usize::from(by_count >= limit);
            assert_eq!(reads() - n, read, "{rows} rows, limit {limit}");
        }
    }
}
