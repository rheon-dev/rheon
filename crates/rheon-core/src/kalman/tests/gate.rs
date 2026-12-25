//! The start gate (`kalman/gate.rs`): what it counts, the statistic it reads
//! against the bound, where it opens, and that it stays open, through a
//! save, rows that observe nothing, a covariance sized again and the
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

/// The rows target `j`'s closed gate has counted since the start.
fn counted(m: &Kalman, j: usize) -> Option<f64> {
    m.gate.start.counted(j, m.own_mean_weight(j))
}

/// `m` with a limit no ratio is under, so its gate never opens and the
/// count can be read past where it would have.
fn held(mut m: Kalman) -> Kalman {
    m.set_inflation_limit(1.0);
    m
}

const SQ2: f64 = std::f64::consts::SQRT_2;

/// At unit weights the count is the rows learned, to the bit, whatever the
/// memory, and the closed gate reads `sqrt(1 + e / (n - e - 1))` at the
/// coefficients the rows have determined, `e` at most `k`: shut at `√2`
/// through `n = 2k` and open by `n = 2k + 2` at `p0 = 1`, a prior of a row a
/// slope, at memories of one row and of every row alike (the size of a
/// memory of one row tops out at 3). Once open it reads 1 at the gate, and
/// the summary the per-row form's mean over the design.
#[test]
fn it_opens_past_two_rows_a_coefficient_at_any_memory() {
    for coef_hl in [1.0, 5.0, 50.0, f64::INFINITY] {
        let mut m = bound(4, coef_hl);
        let mut never = held(m.clone());
        let mut per_row = m.clone();
        per_row.set_inflation_form(crate::InflationForm::InSample);
        let (k, mut opened) = (5.0, None);
        let mut s = 3u64;
        for i in 0..40usize {
            assert_eq!(counted(&never, 0), Some(i as f64), "row {i}");
            let mut at_gate = Vec::new();
            assert!(m.bound_gate_into(&mut at_gate));
            if let Some(n) = counted(&m, 0) {
                let e = m.gate_count(0);
                assert!((1.0..=k).contains(&e), "row {i}: {e}");
                let want = crate::bound_ratio(e, n);
                assert_eq!(gate(&m).to_bits(), want.to_bits(), "row {i}");
                assert_eq!(at_gate, vec![want], "row {i}");
                assert!(want >= SQ2, "row {i}: closed at {want}");
            } else {
                opened.get_or_insert(i);
                assert_eq!(at_gate, vec![1.0], "row {i}");
                assert_eq!(gate(&m).to_bits(), gate(&per_row).to_bits(), "row {i}");
            }
            let (x, y) = row(&mut s, 4);
            for m in [&mut m, &mut never, &mut per_row] {
                m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            }
        }
        let at = opened.expect("opens");
        assert!((11..=12).contains(&at), "half-life {coef_hl}: row {at}");
    }
}

/// Once open the gate stays open: through a row a thousand times the
/// others' weight, a gap of 50 half-lives, rows of weight 0 and null
/// targets.
#[test]
fn it_stays_open() {
    let mut m = bound(4, 10.0);
    let mut s = 7u64;
    for i in 0..30usize {
        let (x, y) = row(&mut s, 4);
        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    assert_eq!(counted(&m, 0), None);
    for (d, w, seen) in [
        (1.0, 1e3, true),
        (1.0, 1e-6, true),
        (500.0, 1.0, true),
        (1.0, 0.0, true),
        (1.0, 1.0, false),
        (1.0, 1.0, true),
    ] {
        let (x, y) = row(&mut s, 4);
        m.step(&x, &[seen.then_some(y)], d, w);
        assert_eq!(counted(&m, 0), None, "gap {d}, weight {w}");
        let mut out = Vec::new();
        m.bound_gate_into(&mut out);
        assert_eq!(out, vec![1.0]);
    }
}

/// A covariance sized again has lost its fit: its gate closes and counts
/// from 0, the other target's stays open, and it opens again on the rows
/// after.
#[test]
fn a_covariance_sized_again_starts_its_gate_again() {
    let mut c = cfg(3, 2, vec![20.0]);
    c.noise_units = true;
    c.calibrated_noise = true;
    c.min_weight = 0.0;
    let mut m = Kalman::new(c).unwrap();
    m.set_inflation_form(crate::InflationForm::Bound);
    let mut s = 37u64;
    let mut step = |m: &mut Kalman, i: usize| {
        let (x, y) = row(&mut s, 3);
        m.step(
            &x,
            &[Some(y), Some(-y)],
            if i == 0 { 0.0 } else { 1.0 },
            1.0,
        );
    };
    for i in 0..40 {
        step(&mut m, i);
    }
    assert_eq!((counted(&m, 0), counted(&m, 1)), (None, None));
    // A diagonal entry no covariance has: the next row sizes it again.
    m.p[1][5] = -1.0;
    step(&mut m, 40);
    assert_eq!((counted(&m, 0), counted(&m, 1)), (None, Some(0.0)));
    assert!(gate(&m).is_finite());
    let mut opened = None;
    for i in 1..20 {
        step(&mut m, 40 + i);
        if counted(&m, 1).is_none() {
            opened.get_or_insert(i);
        }
    }
    assert!((9..=10).contains(&opened.unwrap()), "{opened:?}");
}

/// The posterior, in the caller's units, of a filter that forgets nothing:
/// the prior as the filter sizes it on the row `t0` its slopes' scales are
/// first usable -- each slope `N(0, p0)` on the anchor's standardized
/// feature, the intercept with the information `t0` rows of unit weight
/// gave it, independent of them -- carried to raw coordinates, plus every
/// row from `t0` on, `[1, x]` raw. Returns `A`, row-major.
pub(super) fn raw_posterior_information(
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
        let mut m = held(Kalman::new(c).unwrap());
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
            let s1 = (i + 1) as f64;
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

/// Rows that observe nothing, and rows of weight 0, count for nothing, and
/// open nothing: the count after them is the rows that taught the filter.
#[test]
fn rows_that_teach_nothing_count_for_nothing() {
    let mut m = held(bound(3, 20.0));
    let mut plain = held(bound(3, 20.0));
    let mut s = 5u64;
    let mut learned = 0.0;
    for i in 0..60usize {
        let (x, y) = row(&mut s, 3);
        let (seen, w) = match i % 5 {
            1 => (false, 1.0),
            3 => (true, 0.0),
            _ => (true, 1.0),
        };
        m.step(&x, &[seen.then_some(y)], if i == 0 { 0.0 } else { 1.0 }, w);
        if seen && w > 0.0 {
            learned += 1.0;
            plain.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, w);
        }
        assert_eq!(counted(&m, 0), Some(learned), "row {i}");
        assert_eq!(counted(&plain, 0), Some(learned), "row {i}");
    }
}

/// A row counts for its weight over the decayed mean weight, its own in it,
/// and for one row at most, and the rows so capped for no more than they
/// weigh against the mean now, summed here by hand from the weights; free of
/// the weights' unit. A first row of weight 100 counts once, and those after
/// it for little until the mean has come down to them.
#[test]
fn a_row_counts_for_its_share_of_the_mean_weight_and_once_at_most() {
    // The spec's `half_life`, which the mean weight is decayed at.
    let lam = 0.5f64.powf(1.0 / 200.0);
    let heavy: fn(usize, &mut u64) -> f64 = |i, _| if i == 0 { 100.0 } else { 1.0 };
    let uneven: fn(usize, &mut u64) -> f64 = |_, s| normal(s).exp();
    for (which, weight) in [heavy, uneven].into_iter().enumerate() {
        let mut ms = [1.0, 1e-3, 1e3].map(|c| (c, held(bound(3, 30.0))));
        assert_eq!(ms[0].1.cfg.decay, Decay::Halflife(200.0));
        let mut s = 13u64;
        let (mut sum, mut rows, mut n, mut kept) = (0.0, 0.0, 0.0, 0.0);
        let mut want = 0.0f64;
        for i in 0..300usize {
            let (x, y) = row(&mut s, 3);
            let w = weight(i, &mut s);
            let (d, l) = if i == 0 { (0.0, 1.0) } else { (1.0, lam) };
            sum = l * sum + w;
            rows = l * rows + 1.0;
            n += (w * rows / sum).min(1.0);
            kept += w.min(sum / rows);
            want = f64::min(n, kept * rows / sum);
            for (c, m) in &mut ms {
                m.step(&x, &[Some(y)], d, w * *c);
                let got = counted(m, 0).unwrap();
                assert!(
                    (got - want).abs() <= 1e-9 * want,
                    "shape {which}, unit {c}, row {i}: {got} against {want}"
                );
            }
        }
        assert!(want < 300.0 && want > 100.0, "shape {which}: {want}");
    }
}

/// One early row a hundred times the rest does not hold the gate shut for
/// long: Kish's size of the whole history stays under `2k + 1 = 9` until
/// row 197, the count passes it by row 45.
#[test]
fn one_heavy_first_row_does_not_hold_it_shut() {
    let mut m = bound(3, f64::INFINITY);
    let mut s = 19u64;
    let mut opened = None;
    for i in 0..200usize {
        let (x, y) = row(&mut s, 3);
        let w = if i == 0 { 100.0 } else { 1.0 };
        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, w);
        if counted(&m, 0).is_none() {
            opened.get_or_insert(i);
        }
    }
    assert!((20..=60).contains(&opened.unwrap()), "{opened:?}");
}

/// The square-root form counts the same rows and opens on the same one.
#[test]
fn the_square_root_form_opens_on_the_same_row() {
    let mut a = bound(3, 15.0);
    let mut b = a
        .clone()
        .with_covariance_form(CovarianceForm::SquareRoot)
        .unwrap();
    let mut s = 17u64;
    let mut open = 0;
    for i in 0..60usize {
        let (x, y) = row(&mut s, 3);
        let d = if i == 0 { 0.0 } else { 1.0 + (i % 3) as f64 };
        a.step(&x, &[Some(y)], d, 1.0);
        b.step(&x, &[Some(y)], d, 1.0);
        assert_eq!(counted(&a, 0), counted(&b, 0), "row {i}");
        open += usize::from(counted(&a, 0).is_none());
    }
    assert!(open > 40);
}

/// The gate is the state's: saved closed or open, loaded and stepped on, a
/// filter continues to the bit and saves the bytes it loaded; a filter that
/// reads the per-row form writes none.
#[test]
fn it_saves_and_continues_on_both_sides_of_the_opening() {
    let mut s = 23u64;
    let rows: Vec<_> = (0..60).map(|_| row(&mut s, 3)).collect();
    for at in [5usize, 40] {
        let mut m = bound(3, 5.0);
        for (i, (x, y)) in rows[..at].iter().enumerate() {
            m.step(x, &[Some(*y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        assert_eq!(counted(&m, 0), (at == 5).then_some(5.0));
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        let mut back = Kalman::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        assert_eq!(back.gate, m.gate);
        assert_eq!(rmp_serde::to_vec_named(&back.state()).unwrap(), bytes);
        for (x, y) in &rows[at..] {
            let a = m.step(x, &[Some(*y)], 1.0, 1.0).pred;
            let b = back.step(x, &[Some(*y)], 1.0, 1.0).pred;
            assert_eq!(a, b);
            assert_eq!(gate(&m).to_bits(), gate(&back).to_bits());
            assert_eq!(m.gate, back.gate);
        }
        assert_eq!(counted(&back, 0), None);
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
    plain.error_inflation_gate_into(x, 1.0, &mut at_gate, SQ2);
    plain.row_error_inflation_into(x, 1.0, &mut by_row);
    assert_eq!(at_gate, by_row);
}

/// A loaded state whose gate is not one a target, or not at counts of at
/// least 0, is refused; so is the pair of sums a development build
/// wrote under the same name.
#[test]
fn a_damaged_gate_is_refused() {
    let mut m = bound(2, 25.0);
    let mut s = 29u64;
    for i in 0..4usize {
        let (x, y) = row(&mut s, 2);
        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let refused = |gate: rmpv::Value| {
        let mut v =
            rmpv::decode::read_value(&mut &rmp_serde::to_vec_named(&m.state()).unwrap()[..])
                .unwrap();
        let mut at = &mut v;
        for key in ["model", "Kalman", "gate"] {
            let rmpv::Value::Map(fields) = at else {
                panic!()
            };
            at = &mut fields
                .iter_mut()
                .find(|(k, _)| k.as_str() == Some(key))
                .unwrap()
                .1;
        }
        *at = gate;
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &v).unwrap();
        rmp_serde::from_slice::<State>(&bytes).map_or(true, |s| Kalman::restore(&s).is_err())
    };
    // A count `n` and the weights `m` it kept, equal at weights of 1, and
    // the sums of the rows held, `n` too.
    let gate_held =
        |start: Vec<Option<(f64, f64)>>, weight: Vec<f64>, rows: Vec<Option<(f64, f64, i32)>>| {
            let list = |v: Vec<rmpv::Value>| rmpv::Value::Array(v);
            rmpv::Value::Map(vec![
                (
                    "held".into(),
                    list(
                        rows.iter()
                            .map(|r| {
                                r.map_or(rmpv::Value::Nil, |(a, b, s)| {
                                    list(vec![a.into(), b.into(), s.into()])
                                })
                            })
                            .collect(),
                    ),
                ),
                (
                    "start".into(),
                    list(
                        start
                            .iter()
                            .map(|r| {
                                r.map_or(rmpv::Value::Nil, |(n, m)| list(vec![n.into(), m.into()]))
                            })
                            .collect(),
                    ),
                ),
                (
                    "weight".into(),
                    list(weight.into_iter().map(Into::into).collect()),
                ),
            ])
        };
    let gate = |start: Vec<Option<(f64, f64)>>, weight: Vec<f64>| {
        let rows = start.iter().map(|r| r.map(|_| (4.0, 4.0, 0))).collect();
        gate_held(start, weight, rows)
    };
    let one = Some((4.0, 4.0));
    assert!(!refused(gate(vec![one], vec![4.0])));
    assert!(!refused(gate(vec![None], vec![0.0])));
    assert!(refused(gate(vec![one; 2], vec![4.0; 2])));
    assert!(refused(gate(vec![one; 2], vec![4.0])));
    assert!(refused(gate(vec![one], vec![])));
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(refused(gate(vec![Some((bad, 4.0))], vec![4.0])));
        assert!(refused(gate(vec![Some((4.0, bad))], vec![4.0])));
        assert!(refused(gate(vec![one], vec![bad])));
    }
    assert!(refused(gate(vec![], vec![4.0])));
    // The rows held: beside a closed gate and no other, each a number.
    let whole = Some((4.0, 4.0, 0));
    assert!(!refused(gate_held(vec![one], vec![4.0], vec![whole])));
    assert!(refused(gate_held(vec![one], vec![4.0], vec![None])));
    assert!(refused(gate_held(vec![None], vec![0.0], vec![whole])));
    assert!(refused(gate_held(vec![one], vec![4.0], vec![])));
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        for h in [(bad, 4.0, 0), (4.0, bad, 0)] {
            assert!(refused(gate_held(vec![one], vec![4.0], vec![Some(h)])));
        }
    }
    let far = Some((4.0, 4.0, 1201));
    assert!(refused(gate_held(vec![one], vec![4.0], vec![far])));
    let list = |x: f64| rmpv::Value::Array(vec![x.into()]);
    assert!(refused(rmpv::Value::Map(vec![
        ("s1".into(), list(4.0)),
        ("s2".into(), rmpv::Value::Map(vec![("q".into(), list(4.0))])),
    ])));
}

/// Weights that rise after the first rows do not open the gate on the rows
/// before the rise, whatever the spec's `half_life`, at which the mean is
/// decayed: after 8 rows of weight 1e-6 it opens once the rows of weight 1
/// alone would carry it. Growth of 2% a row leaves past rows their weight,
/// and it opens on the count; at 12% it opens on Kish's size of the rows the
/// filter holds, the count stopping near 9; at 50% that stops at 5, and it
/// never does.
#[test]
fn weights_that_rise_do_not_open_it_on_the_rows_before() {
    let opens = |hl: f64, weight: &dyn Fn(usize) -> f64| {
        let mut c = cfg(4, 1, vec![20.0]);
        c.decay = Decay::Halflife(hl);
        c.noise_units = true;
        c.calibrated_noise = true;
        c.min_weight = 0.0;
        let mut m = Kalman::new(c).unwrap();
        m.set_inflation_form(crate::InflationForm::Bound);
        let mut s = 43u64;
        (0..300usize).find(|&i| {
            let (x, y) = row(&mut s, 4);
            let d = if i == 0 { 0.0 } else { 1.0 };
            m.step(&x, &[Some(y)], d, weight(i));
            counted(&m, 0).is_none()
        })
    };
    for hl in [20.0, 1000.0] {
        // Rows of weight 1 learned when it opens.
        let heavy = opens(hl, &|i| if i < 8 { 1e-6 } else { 1.0 }).unwrap() - 7;
        assert!((11..=40).contains(&heavy), "half-life {hl}: {heavy}");
        assert!(opens(hl, &|i| 1.02f64.powi(i as i32)).is_some());
        assert!(opens(hl, &|i| 1.12f64.powi(i as i32)).is_some());
        assert_eq!(opens(hl, &|i| 1.5f64.powi(i as i32)), None);
    }
}

fn shared(n_targets: usize, coef_hl: f64) -> Kalman {
    let mut c = cfg(2, n_targets, vec![coef_hl]);
    c.noise_units = true;
    c.calibrated_noise = true;
    c.share_p = true;
    c.min_weight = 0.0;
    let mut m = Kalman::new(c).unwrap();
    m.set_inflation_form(crate::InflationForm::Bound);
    m
}

/// Under a scalar `coef_half_life` the retention is the discount, `λ =
/// 2^(-1/h)` a row once the prior's cap no longer binds, so a long stream's
/// size settles at the geometric ceiling `(1 + λ)/(1 − λ)` (28.9 and 57.7 at
/// `h` = 10 and 20), where sums aged at the spec's half-life would not; and
/// under `share_p` a target seen on every third row settles at the same
/// ceiling of `λ³`, its own rows alone. In both forms of the covariance.
#[test]
fn the_rows_held_settle_at_the_memorys_ceiling_for_each_target() {
    for h in [10.0, 20.0] {
        let cov = held(shared(2, h));
        let root = cov
            .clone()
            .with_covariance_form(CovarianceForm::SquareRoot)
            .unwrap();
        for mut m in [cov, root] {
            let mut s = 11u64;
            for i in 0..1_501usize {
                let (x, y) = row(&mut s, 2);
                let ys = [Some(y), (i % 3 == 0).then_some(-y)];
                m.step(&x, &ys, if i == 0 { 0.0 } else { 1.0 }, 1.0);
            }
            for (j, every) in [(0, 1.0), (1, 3.0)] {
                let lam: f64 = (-every / h).exp2();
                let ceiling = (1.0 + lam) / (1.0 - lam);
                let n = m.held_rows(j);
                assert!(
                    (n / ceiling - 1.0).abs() < 1e-6,
                    "h {h}, target {j}: {n} against {ceiling}"
                );
            }
        }
    }
}

/// Rows that observe nothing, and rows of weight 0, age `P` and the rows
/// held alike and add nothing: the size after them is the size after one
/// step of their whole span, to the rounding of the ratios' product. (On raw
/// features: a null target's row moves the standardizer's moments, which
/// the stream with one step does not see.)
#[test]
fn rows_that_observe_nothing_age_the_rows_held_as_one_step_of_their_span() {
    let mut one = held(bound_with(3, 20.0, false));
    let mut cut = one.clone();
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
        let (a, b) = (one.held_rows(0), cut.held_rows(0));
        assert!(
            (a - b).abs() <= 1e-9 * a.max(1.0),
            "row {i}: {a} against {b}"
        );
        assert!(a > 1.5 || i < 2, "row {i}: {a}");
    }
}

/// The gate reads the larger of the two sizes, a target's own: at weights
/// that rise 5% a row the rows held pass the count, of a target seen on
/// every row and of one seen on every second alike, `(Σ w)² / Σ w²` over its
/// own rows under a memory that forgets nothing, at every unit of weight.
#[test]
fn the_gate_reads_the_larger_size_of_a_targets_own_rows() {
    for unit in [1.0, 1e-3, 1e3] {
        let mut m = held(shared(2, f64::INFINITY));
        let mut s = 37u64;
        let mut sums = [(0.0f64, 0.0f64); 2];
        for i in 0..90i32 {
            let (x, y) = row(&mut s, 2);
            let w = unit * 1.05f64.powi(i);
            let ys = [Some(y), (i % 2 == 0).then_some(2.0 * y)];
            m.step(&x, &ys, if i == 0 { 0.0 } else { 1.0 }, w);
            let e = m.gate_count(0);
            let mut out = Vec::new();
            m.error_inflation_into(&mut out);
            for j in 0..2 {
                if ys[j].is_some() {
                    sums[j] = (sums[j].0 + w, sums[j].1 + w * w);
                }
                let (want, n) = (sums[j].0.powi(2) / sums[j].1, counted(&m, j).unwrap());
                let got = m.held_rows(j);
                assert!((got - want).abs() <= 1e-9 * want, "row {i}, target {j}");
                assert_eq!(m.gate_size(j), Some(got.max(n)));
                assert_eq!(out[j], crate::bound_ratio(e, got.max(n)), "row {i}");
                assert!(got > 1.2 * n || i < 60, "row {i}: {got} against {n}");
            }
        }
    }
}

/// Under `share_p` each target counts the rows of its own: one seen on
/// every second row has half the other's, and its ratio reads them at the
/// shared covariance's `e`.
#[test]
fn a_target_of_a_shared_covariance_counts_its_own_rows() {
    let mut m = held(shared(2, f64::INFINITY));
    let mut s = 31u64;
    for i in 0..30usize {
        let (x, y) = row(&mut s, 2);
        let ys = [Some(y), (i % 2 == 0).then_some(2.0 * y)];
        m.step(&x, &ys, if i == 0 { 0.0 } else { 1.0 }, 1.0);
        assert_eq!(counted(&m, 0), Some((i + 1) as f64));
        assert_eq!(counted(&m, 1), Some((i / 2 + 1) as f64));
        let e = m.gate_count(0);
        let mut out = Vec::new();
        m.error_inflation_into(&mut out);
        let want = [0, 1].map(|j| crate::bound_ratio(e, counted(&m, j).unwrap()));
        assert_eq!(out, want);
    }
}

/// The sparse target opens on its own rows, later than the other, with the
/// covariance's weight kept until the last of them has opened; a target
/// never seen stays closed. A covariance sized again closes every target's.
#[test]
fn a_sparse_target_of_a_shared_covariance_opens_on_its_own_rows() {
    let mut m = shared(3, 30.0);
    let mut s = 33u64;
    let (mut opened, mut own) = ([None; 3], [0usize; 3]);
    for i in 0..60usize {
        let (x, y) = row(&mut s, 2);
        let ys = [Some(y), (i % 4 == 0).then_some(-y), None];
        m.step(&x, &ys, if i == 0 { 0.0 } else { 1.0 }, 1.0);
        for j in 0..3 {
            own[j] += usize::from(ys[j].is_some());
            if counted(&m, j).is_none() {
                opened[j].get_or_insert(own[j]);
            }
        }
        assert_eq!(m.gate.weight, [(i + 1) as f64]);
    }
    // `e` is at most 3, and near it.
    assert!((6..=8).contains(&opened[0].unwrap()), "{opened:?}");
    assert!((6..=8).contains(&opened[1].unwrap()), "{opened:?}");
    assert_eq!(opened[2], None);
    let mut two = shared(2, 30.0);
    for i in 0..60usize {
        let (x, y) = row(&mut s, 2);
        let d = if i == 0 { 0.0 } else { 1.0 };
        two.step(&x, &[Some(y), (i % 4 == 0).then_some(y)], d, 1.0);
        for j in 0..2 {
            assert_eq!(two.gate.held[j].is_none(), counted(&two, j).is_none());
        }
        let all = (0..2).all(|j| counted(&two, j).is_none());
        assert_eq!(two.gate.weight[0] == 0.0, all, "row {i}");
    }
    assert_eq!(two.gate.weight, [0.0]);
    two.size_again(0);
    assert_eq!([counted(&two, 0), counted(&two, 1)], [Some(0.0); 2]);
    assert_eq!([two.held_rows(0), two.held_rows(1)], [0.0; 2]);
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

/// Without `standardize` the features' scales are not in the state, and
/// the gate counts every coefficient whatever the prior; the square-root
/// form reads the same `e` as the covariance form; and `e` is the same at
/// every scale of the weights, the prior being `p0 / w̄`.
#[test]
fn the_credit_needs_the_scales_is_one_in_either_form_and_is_scale_free() {
    let mut raw = held(bound_with(3, f64::INFINITY, false));
    raw.cfg.p0 = 0.01;
    let cov = held(bound_p0(3, 30.0, 0.05));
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
        assert!(e < 4.0 || !(2..=12).contains(&i), "row {i}: {e}");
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
                    let mut never = held(m.clone());
                    let b: Vec<f64> = (0..nf).map(|_| normal(&mut s) * p0.sqrt()).collect();
                    for i in 0..(2 * nf + 4) {
                        let x: Vec<f64> = (0..nf).map(|_| normal(&mut s)).collect();
                        let mu = 0.5 + x.iter().zip(&b).map(|(a, c)| a * c).sum::<f64>();
                        let y = mu + normal(&mut s);
                        let by_count = crate::bound_ratio(k, i as f64);
                        let stat = match m.start_ratio(0) {
                            Some(r) => r,
                            // Open: what it read had it stayed closed.
                            None => crate::bound_ratio(never.gate_count(0), i as f64),
                        };
                        let pred = m
                            .step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0)
                            .pred[0];
                        never.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
                        if stat < sq2 && by_count >= sq2 {
                            added += 1;
                            real += (pred - mu) * (pred - mu);
                            claim += stat * stat - 1.0;
                        }
                    }
                }
                let (real, claim) = (real / added as f64, claim / added as f64);
                assert!(added >= 300, "{nf} {coef_hl} {p0}: {added} rows added");
                assert!(
                    real < 1.0 && real <= claim,
                    "{nf} features, coef_half_life {coef_hl}, p0 {p0}: {real} against a claim of {claim} over {added} rows"
                );
            }
        }
    }
}

/// Coefficients that walk are what a short memory is for: on 20 features
/// each stepping `sd` a row, a filter whose half-life suits the walk is
/// served from row `2k + 4` at the latest, and its forecasts from there on
/// have a root mean squared error within 10% of the Bayes filter's at the
/// truth's own variances ([`crate::oracle::walk_filter`]). Kish's size of
/// each memory but the last two is under the `2k + 1` it would need.
fn follows_a_walk(sd: f64, coef_hl: f64) {
    const F: usize = 20;
    let (mut own, mut bayes, mut served) = (0.0, 0.0, 0usize);
    for stream in 0..4u64 {
        let mut s = 91 + stream;
        let mut beta: Vec<f64> = (0..=F).map(|_| normal(&mut s)).collect();
        let rows: Vec<(Vec<f64>, f64)> = (0..250)
            .map(|_| {
                let mut z = vec![1.0];
                z.extend((0..F).map(|_| normal(&mut s)));
                let y = z.iter().zip(&beta).map(|(a, b)| a * b).sum::<f64>() + normal(&mut s);
                for b in &mut beta[1..] {
                    *b += sd * normal(&mut s);
                }
                (z, y)
            })
            .collect();
        let mut q = vec![sd * sd; F + 1];
        q[0] = 0.0;
        let best = crate::oracle::walk_filter(&rows, &q, 1.0, 1.0);
        let mut m = bound(F, coef_hl);
        let mut pred = Vec::new();
        for (i, ((z, y), best)) in rows.iter().zip(&best).enumerate() {
            m.bound_gate_into(&mut pred);
            let open = pred[0] < SQ2;
            assert!(open || i < 2 * (F + 1) + 2, "half-life {coef_hl}: row {i}");
            let d = if i == 0 { 0.0 } else { 1.0 };
            let got = m.step(&z[1..], &[Some(*y)], d, 1.0).pred[0];
            if open {
                own += (got - y).powi(2);
                bayes += (best - y).powi(2);
                served += 1;
            }
        }
    }
    assert!(served >= 4 * (250 - 2 * (F + 1) - 2), "{served} rows");
    let ratio = (own / bayes).sqrt();
    assert!(
        (1.0..1.1).contains(&ratio),
        "sd {sd}, half-life {coef_hl}: {ratio}"
    );
}

#[test]
fn a_filter_that_follows_a_walk_of_0_3_a_row_at_a_half_life_of_3_is_near_bayes() {
    follows_a_walk(0.3, 3.0);
}

#[test]
fn a_filter_that_follows_a_walk_of_0_3_a_row_at_a_half_life_of_5_is_near_bayes() {
    follows_a_walk(0.3, 5.0);
}

#[test]
fn a_filter_that_follows_a_walk_of_0_1_a_row_at_a_half_life_of_14_is_near_bayes() {
    follows_a_walk(0.1, 14.0);
}

#[test]
fn a_filter_that_follows_a_walk_of_0_1_a_row_at_a_half_life_of_15_is_near_bayes() {
    follows_a_walk(0.1, 15.0);
}

#[test]
fn a_filter_that_follows_a_walk_of_0_05_a_row_at_a_half_life_of_20_is_near_bayes() {
    follows_a_walk(0.05, 20.0);
}

#[test]
fn a_filter_that_follows_a_walk_of_0_05_a_row_at_a_half_life_of_30_is_near_bayes() {
    follows_a_walk(0.05, 30.0);
}
