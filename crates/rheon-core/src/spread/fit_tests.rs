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
    Sgd::new(SgdCfg {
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
    })
    .unwrap()
}

fn pa(half_life: f64) -> Pa {
    pa_at(half_life, 0.01)
}

fn pa_at(half_life: f64, c: f64) -> Pa {
    Pa::new(PaCfg {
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
    })
    .unwrap()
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
/// error over the 100 rows after the turn is the clean stream's. So it is in
/// a fit that loads a memory and no young rows, as a file of an earlier
/// schema has it.
#[test]
fn a_short_half_life_absorbs_a_far_target_too() {
    fn without_young_rows(v: &mut rmpv::Value) {
        match v {
            rmpv::Value::Map(fields) => {
                fields.retain(|(name, _)| name.as_str() != Some("young_spread"));
                fields.iter_mut().for_each(|f| without_young_rows(&mut f.1));
            }
            rmpv::Value::Array(items) => items.iter_mut().for_each(without_young_rows),
            _ => {}
        }
    }
    fn error<M: OnlineModel>(m: M, far: f64, old: bool) -> f64 {
        let (mut m, mut s, mut sum) = (m, 7, 0.0);
        for i in 0..1_100 {
            if i == 10 && old {
                let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
                let mut state = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
                without_young_rows(&mut state);
                let mut edited = Vec::new();
                rmpv::encode::write_value(&mut edited, &state).unwrap();
                assert!(edited.len() + 100 < bytes.len());
                m = M::restore(&rmp_serde::from_slice(&edited).unwrap()).unwrap();
            }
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
                error(sgd_at(half_life, 0.1), far, false),
                error(pa_at(half_life, 0.1), far, false),
                error(sgd_at(half_life, 0.1), far, true),
                error(pa_at(half_life, 0.1), far, true),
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

/// A state saved on any row, among them each young one, goes on as the model
/// that was not, to the bit.
#[test]
fn a_save_on_any_row_goes_on_to_the_bit() {
    fn check<M: OnlineModel + Clone>(m: M) {
        let (mut m, mut s) = (m, 5);
        for i in 0..60 {
            let mut loaded = M::restore(&m.state()).unwrap();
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
    check(sgd(40.0));
    check(pa(40.0));
}
