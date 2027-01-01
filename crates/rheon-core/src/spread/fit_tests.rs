//! The two models that draw a tube, `sgd` under `epsilon_insensitive` and
//! `pa`, on streams with wild targets ([`super`]'s module docs, *The tube's
//! spread*). The truth moves after the last wild row in each: a fit a wide
//! tube has stopped is as right as any other until then, and fails after.

use crate::constraint::Constraint;
use crate::{
    Decay, HuberScale, LearningRate, OnlineModel, Pa, PaCfg, PaMode, Sgd, SgdCfg, SgdLoss,
};

fn normal(state: &mut u64) -> f64 {
    let mut draw = || {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..12).map(|_| draw()).sum::<f64>() - 6.0
}

fn sgd(half_life: f64) -> Sgd {
    sgd_at(half_life, 0.01)
}

fn sgd_at(half_life: f64, learning_rate: f64) -> Sgd {
    Sgd::new(sgd_cfg(half_life, learning_rate)).unwrap()
}

fn sgd_cfg(half_life: f64, learning_rate: f64) -> SgdCfg {
    SgdCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(half_life),
        loss: SgdLoss::EpsilonInsensitive { eps: 0.1 },
        learning_rate,
        schedule: LearningRate::Constant,
        l2: 0.0,
        min_weight: 0.0,
        clip_gradient: 1e3,
        constraint: None::<Constraint>,
        standardize: true,
        strict_binary: false,
        huber_scale: HuberScale::Rms,
        huber_scale_decay: None,
        refit_rows: 0,
        target_spread: true,
        mad_anchor: false,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        average: false,
        invariant: false,
        l1: 0.0,
        start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    }
}

fn pa(half_life: f64) -> Pa {
    pa_at(half_life, 0.01)
}

fn pa_at(half_life: f64, c: f64) -> Pa {
    Pa::new(pa_cfg(half_life, c)).unwrap()
}

fn pa_cfg(half_life: f64, c: f64) -> PaCfg {
    PaCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(half_life),
        mode: PaMode::Pa1,
        c,
        eps: 0.1,
        min_weight: 0.0,
        constraint: None,
        standardize: true,
        average: false,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    }
}

/// Both models at the threshold `t`.
fn at_threshold(half_life: f64, t: f64) -> (Sgd, Pa) {
    let (mut sgd, mut pa) = (sgd_cfg(half_life, 0.01), pa_cfg(half_life, 0.01));
    (sgd.eps_outlier_threshold, pa.eps_outlier_threshold) = (t, t);
    (Sgd::new(sgd).unwrap(), Pa::new(pa).unwrap())
}

/// `y = 2 + 2 x0 − x1` and unit noise, `1 − x0 + x1` from row `turn` on,
/// and `far` more on the `wild` rows: the root mean square distance from the
/// true line over the last 1,000 of `n` rows.
fn late_error<M: OnlineModel>(m: M, n: usize, turn: usize, wild: &[usize], far: f64) -> f64 {
    let (mut m, mut s, mut sum) = (m, 7, 0.0);
    for i in 0..n {
        let x = [normal(&mut s), normal(&mut s)];
        let line = if i < turn {
            2.0 + 2.0 * x[0] - x[1]
        } else {
            1.0 - x[0] + x[1]
        };
        let noise = normal(&mut s);
        let y = line + if wild.contains(&i) { far } else { noise };
        let p = m.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
        if i + 1_000 >= n {
            sum += (p - line).powi(2);
        }
    }
    (sum / 1_000.0).sqrt()
}

/// One wild target, young or old, leaves the fit learning, with decay and
/// without. Learned whole it held the tube over the stream for good.
#[test]
fn one_wild_target_does_not_stop_the_fit() {
    for half_life in [f64::INFINITY, 1_000.0] {
        let run = |at: &[usize], far| {
            [
                late_error(sgd(half_life), 6_000, 2_500, at, far),
                late_error(pa(half_life), 6_000, 2_500, at, far),
            ]
        };
        let clean = run(&[], 0.0);
        assert!(clean[0] < 0.3 && clean[1] < 0.3, "{clean:?}");
        for at in [1, 4, 15, 100, 1_500] {
            for far in [1e6, -1e9] {
                let got = run(&[at], far);
                for (g, c) in got.iter().zip(clean) {
                    assert!(*g < c + 0.1, "{half_life} {at} {far}: {got:?} {clean:?}");
                }
            }
        }
    }
}

/// The cover is a number of wild rows: without decay seven of them, at one
/// spacing and at another, leave the fit learning at `eps` of 0.1, and
/// thirty stop it, each having doubled the sum of squares.
#[test]
fn a_few_wild_targets_are_covered_and_a_stream_of_them_is_not() {
    let every = |n: usize, gap: usize| (1..=n).map(|i| 100 + i * gap).collect::<Vec<_>>();
    let run = |wild: &[usize]| {
        [
            late_error(sgd(f64::INFINITY), 8_000, 4_000, wild, 1e6),
            late_error(pa(f64::INFINITY), 8_000, 4_000, wild, 1e6),
        ]
    };
    let clean = run(&[]);
    for gap in [1, 500] {
        let got = run(&every(7, gap));
        for (g, c) in got.iter().zip(clean) {
            assert!(*g < c + 0.25, "every {gap}: {got:?}, {clean:?} clean");
        }
    }
    let got = run(&every(30, 100));
    assert!(got[0] > 1.0 && got[1] > 1.0, "{got:?}");
}

/// Under a half-life the cover is a spacing: one wild row every four
/// half-lives is absorbed however many there are, and one every half of one
/// is not.
#[test]
fn wild_targets_a_few_half_lives_apart_are_absorbed() {
    let run = |gap: usize| {
        let wild: Vec<_> = (0..12_000).skip(gap).step_by(gap).collect();
        [
            late_error(sgd(250.0), 16_000, 12_000, &wild, 1e6),
            late_error(pa(250.0), 16_000, 12_000, &wild, 1e6),
        ]
    };
    let (clean, apart) = (run(11_999), run(1_000));
    for (g, c) in apart.iter().zip(clean) {
        assert!(*g < c + 0.1, "{apart:?}, {clean:?}");
    }
    let width = |gap: usize| {
        let (mut m, mut s) = (pa(250.0), 3);
        for i in 1..12_000 {
            let x = [normal(&mut s), normal(&mut s)];
            let y = if i % gap == 0 { 1e6 } else { normal(&mut s) };
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        m.target_variance()[0].sqrt()
    };
    assert!(width(1_000) < 2.0, "{}", width(1_000));
    assert!(width(125) > 1e3, "{}", width(125));
}

/// At half-lives whose count never settles the spread, 3 to 8 rows, a far
/// target 10 rows before the truth turns is absorbed like any other: the
/// error over the 100 rows after the turn is the clean stream's.
#[test]
fn a_short_half_life_absorbs_a_far_target_too() {
    fn error<M: OnlineModel>(mut m: M, far: f64) -> f64 {
        let (mut s, mut sum) = (7, 0.0);
        for i in 0..1_100 {
            let x = [normal(&mut s), normal(&mut s)];
            let line = if i < 1_000 {
                2.0 + 2.0 * x[0] - x[1]
            } else {
                -2.0 - 2.0 * x[0] + x[1]
            };
            let noise = normal(&mut s);
            let y = line + if i == 990 { far } else { noise };
            let p = m.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            if i >= 1_000 {
                sum += (p - line).powi(2);
            }
        }
        (sum / 100.0).sqrt()
    }
    for half_life in [3.0, 5.0, 8.0] {
        let run = |far| {
            [
                error(sgd_at(half_life, 0.1), far),
                error(pa_at(half_life, 0.1), far),
            ]
        };
        let (clean, got) = (run(0.0), run(1e6));
        for (g, c) in got.iter().zip(clean) {
            assert!(*g < 1.2 * c, "{half_life}: {got:?}, {clean:?} clean");
        }
    }
}

/// So it is where heavy rows recur, each of which outweighs the rows since
/// the last: weights of 100 and 1 in turn, and a row of 60 every tenth, a far
/// target on a light row ten rows before the truth turns.
#[test]
fn recurring_heavy_rows_leave_a_far_target_absorbed() {
    fn error<M: OnlineModel>(m: M, every: usize, heavy: f64, far: f64) -> f64 {
        let (mut m, mut s, mut sum) = (m, 7, 0.0);
        for i in 0..1_400 {
            let x = [normal(&mut s), normal(&mut s)];
            let line = if i < 1_000 {
                2.0 + 2.0 * x[0] - x[1]
            } else {
                -2.0 - 2.0 * x[0] + x[1]
            };
            let noise = normal(&mut s);
            let y = line + if i == 990 { far } else { noise };
            let w = if i % every == 1 { heavy } else { 1.0 };
            let p = m.step(&x, &[Some(y)], 1.0, w).pred[0];
            if i >= 1_000 {
                sum += (p - line).powi(2);
            }
        }
        (sum / 400.0).sqrt()
    }
    for (half_life, every, heavy) in [(30.0, 2, 100.0), (30.0, 10, 60.0), (5.0, 2, 10.0)] {
        let run = |far| {
            [
                error(sgd_at(half_life, 0.1), every, heavy, far),
                error(pa_at(half_life, 0.1), every, heavy, far),
            ]
        };
        let (clean, got) = (run(0.0), run(1e6));
        for (g, c) in got.iter().zip(clean) {
            assert!(
                *g < 1.2 * c,
                "{half_life} {every}: {got:?}, {clean:?} clean"
            );
        }
    }
}

/// What the clamp does not cover: a target at one value has a spread of 0,
/// which holds no row to anything, and the first far one stops the fit.
#[test]
fn a_far_target_after_one_value_is_believed_whole() {
    let spread = |before: f64| {
        let (mut m, mut s) = (pa(f64::INFINITY), 3);
        for i in 0..1_000 {
            let x = [normal(&mut s), normal(&mut s)];
            let noise = normal(&mut s);
            let y = match i {
                0..300 => before * noise,
                300 => 1e6,
                _ => noise,
            };
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        m.target_variance()[0].sqrt()
    };
    assert!(spread(0.0) > 1e4 && spread(1.0) < 2.0);
}

/// A state saved on any row, among them each young one and the settled ones
/// after, reads back from its bytes as it was, every field it holds with it,
/// and goes on as the model that was not saved, to the bit.
#[test]
fn a_save_on_any_row_goes_on_to_the_bit() {
    fn check<M: OnlineModel + Clone>(m: M) {
        let (mut m, mut s) = (m, 5);
        for i in 0..60 {
            let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
            let mut loaded = M::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
            let again = rmp_serde::to_vec_named(&loaded.state()).unwrap();
            assert_eq!(again, bytes, "saved at {i}");
            let mut ahead = m.clone();
            let mut after = s;
            for j in i..i + 40 {
                let x = [normal(&mut after), normal(&mut after)];
                let y = if j % 17 == 3 { 1e5 } else { normal(&mut after) };
                let (a, b) = (
                    ahead.step(&x, &[Some(y)], 1.0, 1.0).pred[0],
                    loaded.step(&x, &[Some(y)], 1.0, 1.0).pred[0],
                );
                assert_eq!(a.to_bits(), b.to_bits(), "saved at {i}, row {j}");
            }
            let x = [normal(&mut s), normal(&mut s)];
            let y = if i % 17 == 3 { 1e5 } else { normal(&mut s) };
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
    }
    for t in [crate::EPS_OUTLIER_THRESHOLD, 12.0, f64::INFINITY] {
        let (sgd, pa) = at_threshold(40.0, t);
        check(sgd);
        check(pa);
    }
}

/// A `pa` saved by a build that held no far target goes on as one told to
/// hold none, from its first row on (`sgd`'s is held beside its start's).
#[test]
fn a_pa_state_from_before_the_held_rows_holds_none() {
    let none = Pa::new(PaCfg {
        eps_outlier_threshold: f64::INFINITY,
        ..pa_cfg(40.0, 0.01)
    });
    let mut none = none.unwrap();
    // That build's file is this one's without the setting.
    let mut old = pa(40.0).state();
    old.schema_version = crate::spread::HELD_FROM_SCHEMA - 1;
    let mut old = Pa::restore(&old).unwrap();
    let mut s = 11;
    for i in 0..60 {
        let x = [normal(&mut s), normal(&mut s)];
        let y = if i % 17 == 3 { 1e5 } else { normal(&mut s) };
        let a = old.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
        let b = none.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
        assert_eq!(a.to_bits(), b.to_bits(), "row {i}");
    }
    assert_eq!(old, none);
}

/// The threshold's two sides, at a half-life of 10 rows. A target near one
/// value on 19 rows in 20, never at it, keeps the plain spread at a threshold
/// of 30, where the default's falls to a small part of it; and after one wild
/// target the default's is its own again at once, where the wider one stands
/// wide for some 40 rows and an unheld one for some 300.
#[test]
fn a_wider_threshold_keeps_a_spread_near_one_value_and_forgets_a_wild_row_later() {
    let usual = crate::EPS_OUTLIER_THRESHOLD;
    let near = |t: f64| {
        let (mut sgd, mut pa) = at_threshold(10.0, t);
        let (mut s, mut out) = (5, Vec::new());
        for i in 0..20_000 {
            let x = [normal(&mut s), normal(&mut s)];
            let off = if i % 20 == 7 { 1.0 } else { 1e-6 };
            let y = Some(off * normal(&mut s));
            sgd.step(&x, &[y], 1.0, 1.0);
            pa.step(&x, &[y], 1.0, 1.0);
            assert_eq!(sgd.target_variance(), pa.target_variance());
            out.push(pa.target_variance()[0].sqrt());
        }
        out.sort_by(f64::total_cmp);
        out[out.len() / 2]
    };
    let whole = near(f64::INFINITY);
    assert!(near(usual) < 0.2 * whole, "{} {whole}", near(usual));
    assert!(near(30.0) > 0.9 * whole, "{} {whole}", near(30.0));
    let wide = |t: f64| {
        let (_, mut pa) = at_threshold(10.0, t);
        let (mut s, mut rows) = (6, 0);
        for i in 0..1_500 {
            let x = [normal(&mut s), normal(&mut s)];
            let y = if i == 500 { 1e6 } else { normal(&mut s) };
            pa.step(&x, &[Some(y)], 1.0, 1.0);
            rows += usize::from(i >= 500 && pa.target_variance()[0].sqrt() > 2.5);
        }
        rows
    };
    let rows = [usual, 30.0, f64::INFINITY].map(wide);
    assert!(
        rows[0] < 10 && (20..80).contains(&rows[1]) && rows[2] > 200,
        "{rows:?}"
    );
}

/// The threshold is above 0, and a state says it only where it is not the
/// default. At `inf` a state has no more to write than one that draws no
/// tube, and one that holds young rows or repeats is no state a stream writes.
#[test]
fn a_state_says_the_threshold_where_it_is_not_the_default() {
    let usual = crate::EPS_OUTLIER_THRESHOLD;
    for t in [0.0, -0.0, -1.0, f64::NAN, f64::NEG_INFINITY] {
        let (mut sgd, mut pa) = (sgd_cfg(5.0, 0.1), pa_cfg(5.0, 0.1));
        (sgd.eps_outlier_threshold, pa.eps_outlier_threshold) = (t, t);
        for e in [Sgd::new(sgd).unwrap_err(), Pa::new(pa).unwrap_err()] {
            assert!(e.contains("eps_outlier_threshold must be above 0"), "{e}");
        }
    }
    for loss in [SgdLoss::Squared, SgdLoss::Quantile { tau: 0.5 }] {
        let of = |t| SgdCfg {
            loss,
            eps_outlier_threshold: t,
            ..sgd_cfg(5.0, 0.1)
        };
        Sgd::new(of(usual)).unwrap();
        for t in [10.0, f64::INFINITY] {
            let e = Sgd::new(of(t)).unwrap_err();
            assert!(e.contains("eps_outlier_threshold applies only"), "{e}");
        }
    }
    fn check<M: OnlineModel>(mut m: M, t: f64) -> (u64, Vec<u8>) {
        let usual = crate::EPS_OUTLIER_THRESHOLD;
        let save = |m: &M| rmp_serde::to_vec_named(&m.state()).unwrap();
        let has = |b: &[u8], name: &str| b.windows(name.len()).any(|w| w == name.as_bytes());
        let before = m.unsolved_fit_bytes();
        for (i, y) in [0.5, 2.0, 2.0, -1.0].into_iter().enumerate() {
            m.step(&[i as f64, 1.0], &[Some(y)], 1.0, 1.0);
        }
        let bytes = save(&m);
        assert_eq!(has(&bytes, "eps_outlier_threshold"), t != usual, "{t}");
        for name in ["young_spread", "repeats"] {
            assert_eq!(has(&bytes, name), t.is_finite(), "{t}: {name}");
        }
        (before, bytes)
    }
    let of = |t: f64| {
        let (sgd, pa) = at_threshold(5.0, t);
        [check(sgd, t), check(pa, t)]
    };
    let (usual, wide, none) = (of(usual), of(12.0), of(f64::INFINITY));
    for i in 0..2 {
        assert_eq!(usual[i].0, wide[i].0);
        // 24 pairs of numbers, each pair its header and two doubles of 9 bytes.
        assert!(none[i].0 + 24 * 19 < usual[i].0, "{i}");
        // A kept state of the default, told that it holds none, is refused.
        let mut state = rmpv::decode::read_value(&mut &wide[i].1[..]).unwrap();
        set(&mut state, "eps_outlier_threshold", f64::INFINITY);
        let mut edited = Vec::new();
        rmpv::encode::write_value(&mut edited, &state).unwrap();
        // Refused as it is read, or as it is restored.
        let e = match rmp_serde::from_slice(&edited) {
            Err(e) => format!("{e:?}"),
            Ok(state) if i == 0 => format!("{:?}", Sgd::restore(&state).unwrap_err()),
            Ok(state) => format!("{:?}", Pa::restore(&state).unwrap_err()),
        };
        assert!(e.contains("the first rows it holds"), "{e}");
    }
}

/// The bytes the young rows hold are counted as the state's own growth in
/// both models, a pair more a row, and none once the spread is settled.
#[test]
fn the_bytes_held_are_what_the_young_rows_add_to_a_state() {
    fn check<M: OnlineModel>(mut m: M, name: &str) {
        let young = |m: &M| m.grown_bytes().unwrap();
        // The bytes the field holds in the file, found by its own name.
        let file = |m: &M| {
            let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
            let state = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
            field(&state, "young_spread").map_or(0, |v| {
                let mut b = Vec::new();
                rmpv::encode::write_value(&mut b, v).unwrap();
                b.len() as u64
            })
        };
        assert_eq!((young(&m), file(&m)), (0, 0), "{name}");
        let (mut s, mut before, mut settled) = (7, 0, false);
        for i in 0..60u64 {
            let x = [normal(&mut s), normal(&mut s)];
            m.step(&x, &[Some(normal(&mut s))], 1.0, 1.0);
            let (held, file) = (young(&m), file(&m));
            settled |= file == 0;
            if settled {
                assert_eq!((held, file), (0, 0), "{name}, row {i}");
            } else {
                assert!(held >= file, "{name}, row {i}: {held} {file}");
                // A pair's header and two doubles; the second row, as heavy as
                // the first, starts the pairs over.
                if i > 1 {
                    assert_eq!(held, before + 5 + 2 * 9, "{name}, row {i}");
                }
            }
            before = held;
        }
        assert!(settled, "{name}");
    }
    // Started at the mean, `sgd` holds no rows of its level's.
    let mean = SgdCfg {
        start_outlier_threshold: f64::INFINITY,
        ..sgd_cfg(1e6, 0.01)
    };
    check(Sgd::new(mean).unwrap(), "sgd");
    check(pa(1e6), "pa");
}

/// The value of field `name`, where `v` has one.
fn field<'a>(v: &'a rmpv::Value, name: &str) -> Option<&'a rmpv::Value> {
    match v {
        rmpv::Value::Map(fields) => fields.iter().find_map(|(key, of)| {
            if key.as_str() == Some(name) {
                Some(of)
            } else {
                field(of, name)
            }
        }),
        rmpv::Value::Array(items) => items.iter().find_map(|v| field(v, name)),
        _ => None,
    }
}

/// Every field `name` of `v` is `to`.
fn set(v: &mut rmpv::Value, name: &str, to: f64) {
    match v {
        rmpv::Value::Map(fields) => {
            for (key, of) in fields {
                if key.as_str() == Some(name) {
                    *of = rmpv::Value::F64(to);
                } else {
                    set(of, name, to);
                }
            }
        }
        rmpv::Value::Array(items) => items.iter_mut().for_each(|v| set(v, name, to)),
        _ => {}
    }
}
