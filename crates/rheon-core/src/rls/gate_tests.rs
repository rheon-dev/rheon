//! The noise gate's two forms: the start gate a spec's model reads, against
//! `bound_ratio` at the rows learned since the start, and the in-sample form
//! a state saved before schema 76 keeps, to its bits.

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

/// `m` on the bound, with a limit no ratio is under, so its gate never
/// opens and its statistic can be read past where it would have.
fn held(mut m: Rls) -> Rls {
    m.set_inflation_form(crate::InflationForm::Bound);
    m.set_inflation_limit(1.0);
    m
}

const SQ2: f64 = std::f64::consts::SQRT_2;

/// The size the gate reads while it is closed.
fn counted(m: &Rls) -> Option<f64> {
    m.start.counted(0, m.prior_unit().0)
}

/// While its gate is closed the bound reads `sqrt(1 + e / (N - e - 1))` at
/// `N` the rows learned and `e = gate_count()` (equal to `k` when the prior
/// is negligible); in-sample it reads `sqrt(1 + k s₂ / s₁²)`, bit for bit.
/// Without a prior the bound shuts `√2` through `2k + 1` rows and the
/// in-sample form through `k` (a row with a null target learns nothing, and
/// counts in neither).
#[test]
fn the_bound_and_the_in_sample_form_read_their_own_statistics() {
    let mut no_prior_cfg = cfg(f64::INFINITY);
    // Below machine epsilon relative to tr(A), so `e == k` even at the exact
    // `learned = 2k + 1` tie where `bound_ratio(k, 2k + 1) == sqrt(2)`.
    no_prior_cfg.delta = 1e-18;
    let mut no_prior = held(Rls::new(no_prior_cfg).unwrap());
    let mut bound = held(Rls::new(cfg(f64::INFINITY)).unwrap());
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
        // A closed gate's row reads the stream's statistic.
        let mut at_gate = Vec::new();
        assert!(bound.error_inflation_gate_into(&[], 0.0, &mut at_gate, limit));
        assert_eq!(at_gate, vec![g_b; 2], "{i}");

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

/// At unit weights the gate opens on the same row at every memory, once
/// `N > 2 e + 1`: a half-life of one row, whose Kish size tops out at 3,
/// and no decay alike. Once open its rows read 1 at the gate and the stream
/// the in-sample form's statistic, to the bit; and it stays open through a
/// row a thousand times the others' weight, a gap of 50 half-lives, a row
/// of weight 0 and one with a null target.
#[test]
fn it_opens_past_two_rows_a_coefficient_at_any_memory_and_stays_open() {
    for hl in [1.0, 5.0, 50.0, f64::INFINITY] {
        let mut m = Rls::new(cfg(hl)).unwrap();
        m.set_inflation_form(crate::InflationForm::Bound);
        let mut in_sample = Rls::new(cfg(hl)).unwrap();
        let mut opened = None;
        let mut s = 5u64;
        for i in 0..60usize {
            let mut at_gate = Vec::new();
            assert!(m.error_inflation_gate_into(&[], 0.0, &mut at_gate, SQ2));
            if m.start.is_closed(0) {
                assert!(opened.is_none() && at_gate[0] >= SQ2, "row {i}");
            } else {
                opened.get_or_insert(i);
                assert_eq!(at_gate, vec![1.0; 2]);
                assert_eq!(gate(&m).to_bits(), gate(&in_sample).to_bits());
            }
            let x: Vec<f64> = (0..4).map(|_| 4.0 * lcg(&mut s) - 2.0).collect();
            let (d, w, seen) = match i {
                0 => (0.0, 1.0, true),
                40 => (1.0, 1e3, true),
                44 if hl.is_finite() => (50.0 * hl, 1.0, true),
                48 => (1.0, 0.0, true),
                52 => (1.0, 1.0, false),
                _ => (1.0, 1.0, true),
            };
            for m in [&mut m, &mut in_sample] {
                m.step(&x, &[Some(x[0]), seen.then_some(x[1])], d, w);
            }
        }
        let at = opened.expect("opens");
        assert!((10..=12).contains(&at), "half-life {hl}: row {at}");
    }
}

/// A row counts for its weight over the decayed mean weight, its own in it,
/// and for one row at most, and the rows so capped for no more than they
/// weigh against the mean now, summed here by hand from the weights; a row
/// of weight 0 or with a null target for nothing; free of the weights' unit.
#[test]
fn a_row_counts_for_its_share_of_the_mean_weight_and_once_at_most() {
    let lam = 0.5f64.powf(1.0 / 20.0);
    for heavy in [true, false] {
        let mut ms = [1.0, 1e-3, 1e3].map(|c| (c, held(Rls::new(cfg(20.0)).unwrap())));
        let (mut sum, mut rows, mut n, mut kept) = (0.0, 0.0, 0.0, 0.0);
        let mut want = 0.0f64;
        let mut s = 9u64;
        for i in 0..300usize {
            let x: Vec<f64> = (0..4).map(|_| lcg(&mut s)).collect();
            let w = match (i, heavy) {
                (0, true) => 100.0,
                (_, true) => 1.0,
                _ => 0.2 + 3.0 * lcg(&mut s),
            };
            let w = if i % 11 == 7 { 0.0 } else { w };
            let y = (i % 13 != 4).then_some(x[3]);
            let (d, l) = if i == 0 { (0.0, 1.0) } else { (1.0, lam) };
            (sum, rows) = (l * sum, l * rows);
            if w > 0.0 && y.is_some() {
                (sum, rows) = (sum + w, rows + 1.0);
                n += (w * rows / sum).min(1.0);
                kept += w.min(sum / rows);
                want = f64::min(n, kept * rows / sum);
            }
            for (c, m) in &mut ms {
                m.step(&x, &[Some(x[1]), y], d, w * *c);
                let got = counted(m).unwrap();
                assert!(
                    (got - want).abs() <= 1e-9 * want,
                    "heavy {heavy}, unit {c}, row {i}: {got} against {want}"
                );
                let ratio = crate::bound_ratio(m.gate_count(), got.max(m.held_rows()));
                assert_eq!(gate(m).to_bits(), ratio.to_bits());
            }
        }
        assert!(want > 150.0 && want < 260.0, "{want}");
    }
}

/// A row learned late, handed at its weight times the decay it has already
/// taken, counts at its own weight: rows of weight 1 count one each.
#[test]
fn a_late_row_counts_at_its_own_weight() {
    let mut m = held(Rls::new(cfg(20.0)).unwrap());
    let mut s = 21u64;
    for i in 0..30usize {
        let x: Vec<f64> = (0..4).map(|_| lcg(&mut s)).collect();
        let (d, w) = if i % 3 == 2 {
            m.hold_row_age(0.25, 40.0);
            (0.0, 0.25)
        } else {
            (1.0, 1.0)
        };
        m.step(&x, &[Some(x[0]), Some(x[1])], d, w);
        let got = counted(&m).unwrap();
        assert!((got - (i + 1) as f64).abs() < 1e-12, "row {i}: {got}");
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
    let m = Rls::new(RlsCfg {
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
    let mut m = held(m);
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
    // 0 learned rows: infinite.
    assert!(gate(&strong).is_infinite());
    strong.step(&[0.2, -0.3, 0.5, -0.1], &[Some(0.4), Some(0.1)], 0.0, 1.0);
    // 1 learned row: still infinite (one formula everywhere, >= 2 learned rows).
    assert!(gate(&strong).is_infinite());
    assert!(strong.start.is_closed(0));
    let mut weak = strong.clone();
    weak.faded = None;
    for m in [&mut strong, &mut weak] {
        m.step(&[-0.4, 0.7, -0.2, 0.3], &[Some(-0.2), Some(0.5)], 1.0, 1.0);
    }
    // 2 learned rows with a 100-row prior open the gate; without the
    // prior's share kept in the state, they do not.
    assert!(!strong.start.is_closed(0));
    assert_eq!(counted(&weak), Some(2.0));

    // `faded == None` returns `k_total` (no credit).
    let mut pre_faded = strong.clone();
    pre_faded.faded = None;
    assert_eq!(pre_faded.gate_count(), c.k_total() as f64);

    // Weight-scale invariance across 1e-3, 1, 1e3 under uneven weights and decay.
    let mut base_c = cfg(30.0);
    base_c.delta = 25.0;
    let mut ms: Vec<Rls> = [1e-3, 1.0, 1e3]
        .into_iter()
        .map(|_| held(Rls::new(base_c.clone()).unwrap()))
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

/// The gate is the state's: saved closed or open, loaded and stepped on, a
/// fit continues to the bit and saves the bytes it loaded; the in-sample
/// form writes neither the form nor the gate, so a state saved before them
/// loads as it.
#[test]
fn it_saves_and_continues_on_both_sides_of_the_opening() {
    let mut s = 13u64;
    let rows: Vec<Vec<f64>> = (0..60)
        .map(|_| (0..4).map(|_| lcg(&mut s)).collect())
        .collect();
    let step = |m: &mut Rls, i: usize| {
        let x = &rows[i];
        let d = if i == 0 { 0.0 } else { 1.0 };
        m.step(x, &[Some(x[0]), Some(x[1])], d, 1.0).pred
    };
    for at in [6usize, 40] {
        let mut m = Rls::new(cfg(5.0)).unwrap();
        m.set_inflation_form(crate::InflationForm::Bound);
        for i in 0..at {
            step(&mut m, i);
        }
        assert_eq!(counted(&m), (at == 6).then_some(6.0));
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        let mut back = Rls::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        assert_eq!(rmp_serde::to_vec_named(&back.state()).unwrap(), bytes);
        for i in at..60 {
            assert_eq!(step(&mut m, i), step(&mut back, i));
            assert_eq!(gate(&back).to_bits(), gate(&m).to_bits());
            assert_eq!(m.start, back.start);
        }
        assert!(!back.start.is_closed(0));
    }
    let mut plain = Rls::new(cfg(5.0)).unwrap();
    for i in 0..60 {
        step(&mut plain, i);
    }
    let named = rmp_serde::to_vec_named(&plain.state()).unwrap();
    let v = format!("{}", rmpv::decode::read_value(&mut &named[..]).unwrap());
    assert!(!v.contains("inflation_form") && !v.contains("start"), "{v}");
}

/// A state on the bound without its gate, as a development build wrote it,
/// one with a gate too many or a count below 0, and an in-sample one with a
/// gate, are refused.
#[test]
fn a_damaged_gate_is_refused() {
    let mut m = Rls::new(cfg(30.0)).unwrap();
    m.set_inflation_form(crate::InflationForm::Bound);
    m.step(&[0.1, 0.2, 0.3, 0.4], &[Some(1.0), Some(2.0)], 0.0, 1.0);
    let loads = |m: &Rls| Rls::restore(&m.state()).is_ok();
    assert!(loads(&m));
    let mut bad = m.clone();
    bad.start = StartGate::default();
    assert!(!loads(&bad));
    bad.start.set_on(true, 2);
    assert!(!loads(&bad));
    bad.start = StartGate::default();
    bad.start.set_on(true, 1);
    bad.start.count(0, -1.0, 1.0);
    assert!(!loads(&bad));
    let mut bad = m.clone();
    bad.inflation_form = crate::InflationForm::InSample;
    assert!(!loads(&bad));
}

/// The count's ratio, `O(1)`, opens the gate where it is under the limit;
/// `gate_count()`, `O(k²)`, is read on a row the count leaves shut, once,
/// and never once the gate is open.
#[test]
fn the_determined_count_is_read_only_while_the_gate_is_closed() {
    let reads = || GATE_COUNTS.with(std::cell::Cell::get);
    let mut m = Rls::new(cfg(f64::INFINITY)).unwrap();
    m.set_inflation_form(crate::InflationForm::Bound);
    let mut s = 3u64;
    let mut open_rows = 0;
    for rows in 1..=40 {
        let x: Vec<f64> = (0..4).map(|_| lcg(&mut s)).collect();
        let (n, closed) = (reads(), m.start.is_closed(0));
        m.step(&x, &[Some(x[0]), Some(x[1])], 1.0, 1.0);
        let by_count = crate::bound_ratio(5.0, f64::from(rows)) < SQ2;
        assert_eq!(reads() - n, usize::from(closed && !by_count), "{rows}");
        open_rows += usize::from(!closed);
    }
    assert!(open_rows > 25);
}

/// Shards of an undecayed stream merge to a gate at the sum of their
/// counts, open where that opens it or where any shard's is, in any order.
#[test]
fn a_merge_pools_the_counts() {
    let mut s = 31u64;
    let mut shard = |rows: usize| {
        let mut m = Rls::new(cfg(f64::INFINITY)).unwrap();
        m.set_inflation_form(crate::InflationForm::Bound);
        for i in 0..rows {
            let x: Vec<f64> = (0..4).map(|_| 4.0 * lcg(&mut s) - 2.0).collect();
            m.step(
                &x,
                &[Some(x[0]), Some(x[1])],
                if i == 0 { 0.0 } else { 1.0 },
                1.0,
            );
        }
        m
    };
    let (a, b, c, open) = (shard(3), shard(4), shard(6), shard(30));
    let merged = |of: &[&Rls]| counted(&crate::gramfit::shard_merge::merge_rls(of).unwrap());
    assert_eq!(merged(&[&a, &b]), Some(7.0));
    assert_eq!(merged(&[&a, &b, &c]), None);
    assert_eq!(merged(&[&c, &a, &b]), None);
    assert!(!open.start.is_closed(0));
    assert_eq!(merged(&[&a, &open]), None);
}

/// A shard of rows a millionth of the others' weight adds nothing to the
/// size the merged gate reads: five of them beside five usual rows count
/// for five, at the pooled mean weight, in either order.
#[test]
fn a_merge_counts_a_light_shard_at_the_pooled_weight() {
    let mut s = 37u64;
    let mut shard = |rows: usize, w: f64| {
        let mut m = held(Rls::new(cfg(f64::INFINITY)).unwrap());
        for i in 0..rows {
            let x: Vec<f64> = (0..4).map(|_| lcg(&mut s)).collect();
            let d = if i == 0 { 0.0 } else { 1.0 };
            m.step(&x, &[Some(x[0]), Some(x[1])], d, w);
        }
        m
    };
    let (light, usual) = (shard(5, 1e-6), shard(5, 1.0));
    assert_eq!((counted(&light), counted(&usual)), (Some(5.0), Some(5.0)));
    for of in [[&light, &usual], [&usual, &light]] {
        let m = crate::gramfit::shard_merge::merge_rls(&of).unwrap();
        // The pooled mean is `5.000005 / 10`: a usual row counts once, a
        // light one 2e-6.
        assert!((counted(&m).unwrap() - 5.00001).abs() < 1e-8);
    }
}

/// Weights that rise after the first rows do not open the gate on the rows
/// before the rise. By a step (8 rows of weight 1e-6, then weight 1), by
/// the count of each row at its own time alone it opened with 5 of those;
/// it opens now only once the rows of weight 1 alone would
/// carry it, `n > 2 e + 1` with the light ones worth nothing. By a ratio, it
/// opens where past rows still hold their weight: at 2% a row on the count,
/// which goes up to about 50, and at 12%, where the count stops near 9 of the
/// 11 it needs, on Kish's size of the rows the fit holds (17.7 undecayed,
/// 13.5 at a half-life of 20). At 50% that stops at 5 for 5 coefficients,
/// and it never opens.
#[test]
fn weights_that_rise_do_not_open_it_on_the_rows_before() {
    let opens = |hl: f64, weight: &dyn Fn(usize) -> f64| {
        let mut m = Rls::new(cfg(hl)).unwrap();
        m.set_inflation_form(crate::InflationForm::Bound);
        let mut s = 41u64;
        (0..300usize).find(|&i| {
            let x: Vec<f64> = (0..4).map(|_| 4.0 * lcg(&mut s) - 2.0).collect();
            let d = if i == 0 { 0.0 } else { 1.0 };
            m.step(&x, &[Some(x[0]), Some(x[1])], d, weight(i));
            !m.start.is_closed(0)
        })
    };
    for hl in [20.0, f64::INFINITY] {
        // Rows of weight 1 learned when it opens.
        let heavy = opens(hl, &|i| if i < 8 { 1e-6 } else { 1.0 }).unwrap() - 7;
        assert!((11..=40).contains(&heavy), "half-life {hl}: {heavy}");
        assert!(opens(hl, &|i| 1.02f64.powi(i as i32)).is_some());
        assert!(opens(hl, &|i| 1.12f64.powi(i as i32)).is_some());
        assert_eq!(opens(hl, &|i| 1.5f64.powi(i as i32)), None);
    }
}

/// The gate reads the larger of the two sizes, whichever it is: at equal
/// weights the count, at weights that rise or fall row by row Kish's size of
/// the rows the fit holds, `(Σ λ^age w)² / Σ λ^(2 age) w²` summed here from
/// the rows themselves.
#[test]
fn the_gate_reads_the_larger_of_the_count_and_the_rows_held() {
    for (hl, growth) in [
        (20.0, 1.05),
        (f64::INFINITY, 1.07),
        (20.0, 0.98),
        (20.0, 1.0),
    ] {
        let mut m = held(Rls::new(cfg(hl)).unwrap());
        let lam: f64 = (-1.0 / hl).exp2();
        let mut ws: Vec<f64> = Vec::new();
        let mut s = 47u64;
        let mut by_held = 0;
        for i in 0..120i32 {
            let x: Vec<f64> = (0..4).map(|_| 4.0 * lcg(&mut s) - 2.0).collect();
            let w = f64::powi(growth, i);
            m.step(
                &x,
                &[Some(x[0]), Some(x[1])],
                if i == 0 { 0.0 } else { 1.0 },
                w,
            );
            ws.push(w);
            let sum = |p: i32| -> f64 {
                ws.iter()
                    .rev()
                    .zip(0..)
                    .map(|(w, age)| (lam.powi(age) * w).powi(p))
                    .sum()
            };
            let want = sum(1).powi(2) / sum(2);
            assert!((m.held_rows() - want).abs() <= 1e-9 * want, "row {i}");
            let n = counted(&m).unwrap();
            by_held += i32::from(want > n * (1.0 + 1e-9));
            let ratio = crate::bound_ratio(m.gate_count(), n.max(m.held_rows()));
            assert_eq!(gate(&m).to_bits(), ratio.to_bits(), "row {i}");
        }
        assert_eq!(by_held > 60, growth != 1.0, "{hl} {growth}: {by_held}");
        assert_eq!(by_held == 0, growth == 1.0, "{hl} {growth}: {by_held}");
    }
}
