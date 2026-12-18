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

/// Under the bound the gate reads `sqrt(1 + k / (n - k - 1))` at `n =
/// s₁² / s₂`; in-sample it reads `sqrt(1 + k s₂ / s₁²)` as before. With no
/// decay and unit weights `n` is the rows learned: the bound shuts `√2`
/// through `2k + 1` rows, the in-sample form through `k` (a row with a null
/// target learns nothing, and counts in neither).
#[test]
fn the_bound_and_the_in_sample_form_read_their_own_statistics() {
    let mut bound = Rls::new(cfg(f64::INFINITY)).unwrap();
    bound.set_inflation_form(crate::InflationForm::Bound);
    let mut kept = Rls::new(cfg(f64::INFINITY)).unwrap();
    let k = 5.0;
    let mut s = 5u64;
    let mut learned = 0.0;
    for i in 0..30usize {
        assert_eq!(
            gate(&bound).to_bits(),
            crate::bound_ratio(k, learned).to_bits(),
            "{i}"
        );
        let want = if learned > 0.0 {
            (1.0 + k * (learned / learned) / learned).sqrt()
        } else {
            f64::INFINITY
        };
        assert_eq!(gate(&kept), want, "{i}");
        assert_eq!(gate(&bound) >= 2f64.sqrt(), learned <= 2.0 * k + 1.0, "{i}");
        assert_eq!(gate(&kept) >= 2f64.sqrt(), learned <= k, "{i}");
        let x: Vec<f64> = (0..4).map(|_| lcg(&mut s)).collect();
        let y = if i % 5 == 4 { None } else { Some(x[0] - x[2]) };
        for m in [&mut bound, &mut kept] {
            m.step(&x, &[y, y], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        learned += f64::from(u8::from(y.is_some()));
    }
}

/// Under decay and uneven weights the bound reads Kish's size of the
/// decayed weights, the recursion by hand, to a few roundings.
#[test]
fn under_decay_the_bound_reads_kish_of_the_decayed_weights() {
    let mut m = Rls::new(cfg(20.0)).unwrap();
    m.set_inflation_form(crate::InflationForm::Bound);
    let lam = (-1.0f64 / 20.0).exp2();
    let (mut s1, mut s2) = (0.0, 0.0);
    let mut s = 9u64;
    for i in 0..300usize {
        let n = if s2 > 0.0 { s1 * s1 / s2 } else { 0.0 };
        let want = crate::bound_ratio(5.0, n);
        let got = gate(&m);
        assert!(
            got == want || (got - want).abs() <= 1e-12 * want,
            "{i}: {got} against {want}"
        );
        let x: Vec<f64> = (0..4).map(|_| lcg(&mut s)).collect();
        let w = 0.2 + 3.0 * lcg(&mut s);
        let d = if i == 0 { 0.0 } else { 1.0 };
        let l = if i == 0 { 1.0 } else { lam };
        m.step(&x, &[Some(x[1]), Some(x[3])], d, w);
        s1 = l * s1 + w;
        s2 = l * l * s2 + w * w;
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
