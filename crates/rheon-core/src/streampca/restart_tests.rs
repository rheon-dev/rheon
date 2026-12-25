//! A state of 2.2.0 or before on load: a fourth moment that no direction of
//! its variance can have starts again at one row's.

use super::*;
use crate::{Decay, OnlineModel};

fn uniform(s: &mut u64) -> f64 {
    *s ^= *s >> 12;
    *s ^= *s << 25;
    *s ^= *s >> 27;
    let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
    (v as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (u1, u2) = (uniform(s), uniform(s));
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn model(k: usize, r: usize, method: PcaMethod, decay: Decay) -> StreamPca {
    StreamPca::new(StreamPcaCfg {
        n_features: k,
        n_components: r,
        method,
        decay,
        min_weight: 0.0,
        learning_rate: None,
        max_state_bytes: None,
    })
    .unwrap()
}

fn saved_at(schema_version: u32, m: &StreamPca) -> State {
    State {
        schema_version,
        ..m.state()
    }
}

/// A row as 2.2.0 learned it: its mean, directions and variances are this
/// build's, and each slot's fourth moment took `a f + a b p^4` along the
/// direction the slot held before the row.
fn step_of_2_2_0(m: &mut StreamPca, x: &[f64]) {
    let lam = m.cfg.decay.factor(1.0);
    let (old, held, w) = (m.rows.clone(), m.fourth.clone(), lam * m.moments.n_eff());
    let d: Vec<f64> = x
        .iter()
        .zip(m.moments.means())
        .map(|(x, c)| x - c)
        .collect();
    m.step(x, &[], 1.0, 1.0);
    let (a, b) = (w / (w + 1.0), 1.0 / (w + 1.0));
    for ((f, h), e) in m.fourth.iter_mut().zip(held).zip(old.chunks_exact(x.len())) {
        let p: f64 = e.iter().zip(&d).map(|(e, d)| e * d).sum();
        *f = a * h + a * b * p.powi(4);
    }
    assert_eq!(m.fourth_scale, 0);
}

/// Six columns, factors of variance 8 and 4 on the first two over unit noise,
/// and at `far_at` a row of `size` along the last.
fn stream(n: usize, far_at: usize, size: f64, mut s: u64) -> Vec<[f64; 6]> {
    (0..n)
        .map(|i| {
            let mut x = [0.0; 6];
            for (x, l) in x.iter_mut().zip([8.0_f64, 4.0, 1.0, 1.0, 1.0, 1.0]) {
                *x = l.sqrt() * normal(&mut s);
            }
            if i == far_at {
                x = [0.0, 0.0, 0.0, 0.0, 0.0, size];
            }
            x
        })
        .collect()
}

/// The rows of `rows` on which a loading is written that lies along the last
/// column.
fn far_written(m: &mut StreamPca, rows: &[[f64; 6]]) -> usize {
    rows.iter()
        .filter(|x| {
            let out = m.step(&x[..], &[], 1.0, 1.0).pred;
            (0..2).any(|j| out[j * 9 + 2 + 5].abs() > 0.9)
        })
        .count()
}

/// Saved by 2.2.0 twenty rows after a row 10,000 times the others, whose
/// direction took the first slot: the moment there never saw the row and is
/// far below the variance squared. Read as it stands it leaves the gap no
/// error, and the row's own direction is written. Loaded, it is written on no
/// row, as when this build runs from the first.
#[test]
fn a_far_rows_direction_in_a_saved_state_is_not_written() {
    for method in [PcaMethod::Svd, PcaMethod::Ccipca] {
        let mut unrepaired = 0;
        for decay in [
            Decay::Halflife(60.0),
            Decay::Halflife(250.0),
            Decay::Halflife(f64::INFINITY),
        ] {
            for seed in [3, 4, 5] {
                let what = format!("{method:?} {decay:?} seed {seed}");
                let rows = stream(2_500, 480, 1e4, seed);
                let mut m = model(6, 2, method, decay);
                let mut fresh = m.clone();
                for x in &rows[..500] {
                    step_of_2_2_0(&mut m, x);
                    fresh.step(x, &[], 1.0, 1.0);
                }
                assert!(m.rows[5].abs() > 0.9, "{what}: {:?}", &m.rows[..6]);
                let held = m.fourth[0] / m.vals[0].powi(2);
                assert!(held < 0.99, "{what}: {held}");
                assert_eq!((&m.rows, &m.vals), (&fresh.rows, &fresh.vals), "{what}");
                let mut as_saved = m.clone();
                let mut back = StreamPca::restore(&saved_at(75, &m)).unwrap();
                unrepaired += far_written(&mut as_saved, &rows[500..]);
                assert_eq!(far_written(&mut fresh, &rows[500..]), 0, "{what}");
                assert_eq!(far_written(&mut back, &rows[500..]), 0, "{what}");
            }
        }
        assert!(unrepaired > 5_000, "{method:?}: {unrepaired}");
    }
}

/// A model of three kept directions at hand-set variances and moments, Kish's
/// size 16.
fn set(vals: [f64; 3], fourth: [f64; 3], fourth_scale: i32) -> StreamPca {
    let mut m = model(4, 2, PcaMethod::Svd, Decay::Lam(1.0));
    let mut s = 9;
    for _ in 0..16 {
        let x: Vec<f64> = (0..4).map(|_| normal(&mut s)).collect();
        m.step(&x, &[], 1.0, 1.0);
    }
    assert_eq!(m.n_kish(), 16.0);
    m.vals = vals.to_vec();
    m.fourth = fourth.to_vec();
    m.fourth_scale = fourth_scale;
    m
}

/// The moments a state of schema 75 loads with, and tier (a) for it: saved
/// again, the bytes load back the same state.
fn loaded(m: &StreamPca) -> (Vec<f64>, i32) {
    let back = StreamPca::restore(&saved_at(75, m)).unwrap();
    assert_eq!((&back.rows, &back.vals), (&m.rows, &m.vals));
    let bytes = |m: &StreamPca| rmp_serde::to_vec_named(&m.state()).unwrap();
    let saved = bytes(&back);
    let again = StreamPca::restore(&rmp_serde::from_slice(&saved).unwrap()).unwrap();
    assert_eq!(again, back);
    assert_eq!(bytes(&again), saved);
    (back.fourth, back.fourth_scale)
}

/// Each side of the condition. A moment below its variance squared starts at
/// `N l^2`; one at it, or below it by the rounding a stream leaves, stays, as
/// does every moment of a state of this build's schema, and a direction of no
/// variance has none to start.
#[test]
fn only_a_moment_below_its_variance_squared_starts_again() {
    let m = set([4.0, 2.0, 0.0], [8.0, 12.0, 0.0], 0);
    assert_eq!(loaded(&m), (vec![16.0 * 16.0, 12.0, 0.0], 0));
    let own = StreamPca::restore(&saved_at(76, &m)).unwrap();
    assert_eq!(own.fourth, m.fourth);
    let below = |by: f64| set([4.0, 2.0, 1.0], [16.0, 4.0 * (1.0 - by), 3.0], 0);
    for by in [0.0, 1e-10, 1e-9] {
        assert_eq!(loaded(&below(by)).0, below(by).fourth);
    }
    assert_eq!(loaded(&below(1e-8)).0, [16.0, 64.0, 3.0]);
    // A state edited to hold variances and no weight reads one row.
    let mut none = m.clone();
    none.q_sum = 0.0;
    assert_eq!(loaded(&none).0, [16.0, 12.0, 0.0]);
    // Schema 72, 2.1.0's.
    let old = StreamPca::restore(&saved_at(72, &m)).unwrap();
    assert_eq!(old.fourth, [256.0, 12.0, 0.0]);
}

/// The same decisions at a scale above 0, where the moments are kept as
/// `fourth · 16^s`, and in any unit: `2^e` of the variance is `4^e` of the
/// moment.
#[test]
fn a_moment_starts_again_the_same_in_every_unit() {
    let two = |n: i64| crate::sqsum::ldexp(1.0, n);
    for (e, s) in [(0, 3), (-400, 0), (300, 0), (300, 40), (900, 250), (-1, 1)] {
        let f = |v: f64| crate::sqsum::ldexp(v, 2 * e - 4 * i64::from(s));
        let l = two(e);
        let m = set([4.0 * l, 2.0 * l, l], [f(8.0), f(12.0), f(0.5)], s);
        assert_eq!(
            loaded(&m),
            (vec![f(256.0), f(12.0), f(16.0)], s),
            "2^{e} at scale {s}"
        );
    }
}

/// `N l^2` past the doubles at the scale held: the scale moves up by powers of
/// 16, exactly, and every moment with it.
#[test]
fn a_moment_that_starts_past_the_doubles_moves_the_scale() {
    // `l = 2^700`: `N l^2 = 2^1404`, kept below `2^900`, so at `16^127`.
    let l = crate::sqsum::ldexp(1.0, 700);
    let m = set([l, 2.0, 1.0], [1.0, 12.0, 3.0], 0);
    let (fourth, scale) = loaded(&m);
    assert_eq!(scale, 127);
    let at = |v: f64, n: i64| crate::sqsum::ldexp(v, n);
    assert_eq!(fourth, [at(1.0, 896), at(12.0, -508), at(3.0, -508)]);
    // `2^900` itself takes one step, and anything below it none.
    let of = |l: f64| loaded(&set([l, 2.0, 1.0], [1.0, 12.0, 3.0], 0));
    let l = at(1.0, 448);
    let sixteenth = vec![at(1.0, 896), 12.0 / 16.0, 3.0 / 16.0];
    assert_eq!(of(l), (sixteenth, 1));
    let l = l.next_down();
    assert_eq!(of(l), (vec![16.0 * (l * l), 12.0, 3.0], 0));
}

/// Where the variance squared is itself below the normal doubles the moment
/// has rounded, to 0 at the last, and tells nothing: it stays.
#[test]
fn a_moment_below_the_normal_doubles_is_left_alone() {
    let least = f64::MIN_POSITIVE.sqrt();
    let under = set([1.0, 0.5 * least, 0.0], [3.0, 0.0, 0.0], 0);
    assert_eq!(loaded(&under).0, [3.0, 0.0, 0.0]);
    let at = set([1.0, least, 0.0], [3.0, 0.0, 0.0], 0);
    assert_eq!(loaded(&at).0, [3.0, 16.0 * f64::MIN_POSITIVE, 0.0]);
    // The same where the scale, not the variance, takes it there.
    let l = crate::sqsum::ldexp(1.0, -511 + 80);
    let under = set([1.0, 0.5 * l, 0.0], [1.0, 0.0, 0.0], 40);
    assert_eq!(loaded(&under).0, [1.0, 0.0, 0.0]);
    let at = set([1.0, l, 0.0], [1.0, 0.0, 0.0], 40);
    assert_eq!(loaded(&at).0, [1.0, 16.0 * f64::MIN_POSITIVE, 0.0]);
}
