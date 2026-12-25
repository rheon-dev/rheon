//! A constant regressor's coefficient is a level's, and is held to its root
//! mean square whatever constant it is (PLAN 1108): `m2/W - (m1/W)^2` rounds
//! above 0 for most constants, and the start then read its standard error in
//! that rounding and stopped checking it.

use super::super::est_tests::{estimated, normal, opened, run as rows, some};
use super::super::{Sarima, SarimaCfg};
use super::*;
use crate::Decay;

/// An AR(1) of 0.8 about 0.5, `n` values.
fn level_series(n: usize) -> Vec<f64> {
    let (mut rng, mut u) = (7, 0.0);
    (0..n + 200)
        .map(|_| {
            u = 0.8 * u + normal(&mut rng);
            0.5 + u
        })
        .skip(200)
        .collect()
}

fn ar1() -> Shape {
    Shape {
        k: 1,
        p: 1,
        q: 0,
        sp: 0,
        sq: 0,
        s: 0,
        stationary: true,
        invertible: true,
    }
}

/// The buffer of `ys` at the weights `wt`, its one regressor's values `x`.
fn buffer(ys: &[f64], x: &[f64], wt: impl Fn(usize) -> f64) -> Buffer {
    let mut buf = Buffer::default();
    for (i, (y, x)) in ys.iter().zip(x).enumerate() {
        buf.push(*y, wt(i), Some(&[*x]), 1);
    }
    buf
}

fn started(ys: &[f64], c: f64) -> Result<Accepted, SarimaWait> {
    let x = vec![c; ys.len()];
    fit(&ar1(), &buffer(ys, &x, |_| 1.0), MAX_SE, 1)
}

/// The constants the fault was found on, and the two that never had it: at
/// 100 rows and at 250 the level's standard error is about `1 / (0.2
/// sqrt(n))` innovations, 0.5 and 0.3, so every one of them waits at a
/// `max_se` of 0.1.
#[test]
fn a_start_waits_for_the_level_whatever_constant_carries_it() {
    let ys = level_series(250);
    for n in [100, 250] {
        for c in [0.25, 1.0, 0.1, 0.3, -0.7, 1e-3, 1234.56] {
            assert_eq!(
                started(&ys[..n], c).err(),
                Some(SarimaWait::NotIdentified),
                "a constant of {c} over {n} rows"
            );
        }
    }
}

/// The other side: once the rows place the level the start opens, the same
/// for each constant, its coefficient the level over the constant.
#[test]
fn a_start_opens_once_the_rows_place_the_level() {
    let ys = level_series(4_000);
    let one = started(&ys, 1.0).ok().expect("4,000 rows place the level");
    // The level's standard error in innovations, `1 / ((1 - phi) sqrt(n))`.
    assert!(1.0 / ((1.0 - one.par[1]) * 4_000f64.sqrt()) < MAX_SE);
    for c in [0.25, 0.1, 0.3, -0.7, 1234.56] {
        let a = started(&ys, c).ok().expect("as at 1");
        let level = a.par[0] * c;
        assert!((level - one.par[0]).abs() < 1e-6, "{c}: {level}");
        assert!((a.par[1] - one.par[1]).abs() < 1e-6, "{c}");
        assert_eq!(a.moments, [c, c * c], "{c}");
    }
}

fn model(order: [usize; 3], decay: Decay) -> Sarima {
    Sarima::new(SarimaCfg {
        decay,
        ..estimated(order, [0, 0, 0, 0], 1)
    })
    .unwrap()
}

/// Through the model: the start opens on the row it opens on at 1.
#[test]
fn a_model_opens_on_the_same_row_at_every_constant() {
    let ys = level_series(4_000);
    let at = |c: f64| {
        let mut m = model([1, 0, 0], Decay::Halflife(f64::INFINITY));
        let n = ys.len();
        opened(&rows(&mut m, &some(&ys), &vec![c; n], &vec![1.0; n]))
    };
    let one = at(1.0).expect("opens");
    assert!(one > 250, "at row {one}");
    for c in [0.25, 0.1, 0.3] {
        assert_eq!(at(c), Some(one), "a constant of {c}");
    }
}

/// Under a decay the running gate reads the constant so too: after a gap the
/// rows' count falls, and the same rows are withheld at 0.1 as at 1, among
/// them rows the polynomial's own standard error would pass.
#[test]
fn a_decayed_run_holds_the_level_at_every_constant() {
    let ys = level_series(9_000);
    let served = |c: f64| {
        let mut m = model([1, 0, 0], Decay::Halflife(1_500.0));
        let mut out = crate::Step::default();
        let mut served = Vec::new();
        for (i, y) in ys.iter().enumerate() {
            let gap = if i == 6_000 { 15_000.0 } else { 1.0 };
            crate::OnlineModel::step_into(&mut m, &[c], &[Some(*y)], gap, 1.0, &mut out);
            served.push(out.pred[0].is_finite());
        }
        served
    };
    let one = served(1.0);
    let withheld = one[6_001..].iter().filter(|s| !**s).count();
    assert!(one[5_999] && withheld > 1_000, "{withheld}");
    for c in [0.25, 0.1, 0.3] {
        assert!(served(c) == one, "a constant of {c}");
    }
}

/// A trend's step under `d = 1` is a constant but for the rounding of the
/// trend it is taken from: `0.1 t` steps by 0.1 to one part in 1e12 or so,
/// and waits as `t` does, whose step is 1.
#[test]
fn a_trends_step_is_a_constant() {
    let mut sum = 0.0;
    let ys: Vec<f64> = level_series(4_000)
        .iter()
        .map(|v| {
            sum += v;
            sum
        })
        .collect();
    let at = |by: f64| {
        let mut m = model([1, 1, 0], Decay::Halflife(f64::INFINITY));
        let x: Vec<f64> = (0..ys.len()).map(|t| by * (50_000 + t) as f64).collect();
        opened(&rows(&mut m, &some(&ys), &x, &vec![1.0; ys.len()]))
    };
    let one = at(1.0).expect("opens");
    assert!(one > 250, "at row {one}");
    assert_eq!(at(0.1), Some(one));
}

/// A regressor is a constant where its squares about its mean are up to
/// `2^-53` of its squares, and not past it.
#[test]
fn a_constant_ends_at_the_last_place_of_its_squares() {
    let half = 0.5 * f64::EPSILON;
    for m2 in [1.0, 4.0, 3e10] {
        assert!(is_constant(0.0, m2));
        assert!(is_constant(half * m2, m2));
        assert!(!is_constant((half * m2).next_up(), m2));
    }
    assert!(is_constant(0.0, 0.0));
}

/// What `spreads` reads of a buffer of one regressor: its deviation, and its
/// mean and mean square.
fn read(x: &[f64], wt: impl Fn(usize) -> f64) -> (f64, Vec<f64>) {
    let ys: Vec<f64> = (0..x.len()).map(|i| i as f64).collect();
    let (sd, _, _, _, moments) = spreads(&ar1(), &buffer(&ys, x, wt));
    (sd[0], moments)
}

/// A regressor that varies by one part in 1e7 has the deviation it had: only
/// one no double's square can tell from a constant is one. Its level moves
/// neither.
#[test]
fn a_small_spread_is_a_spread() {
    let x = |by: f64| -> Vec<f64> {
        (0..64)
            .map(|i| if i % 2 == 0 { 1.0 + by } else { 1.0 - by })
            .collect()
    };
    let (sd, moments) = read(&x(1e-7), |_| 1.0);
    // The two roundings of a mean square of 1 are 1e-16 each of 1e-14.
    assert!((sd - 1e-7).abs() < 5e-9, "{sd}");
    assert!((moments[1] - moments[0] * moments[0] - 1e-14).abs() < 1e-15);
    let (sd, moments) = read(&x(1e-9), |_| 1.0);
    assert_eq!((sd, moments), (0.0, vec![1.0, 1.0]));
}

/// The weights are the buffer's: an old value the decay has left almost no
/// weight does not make a regressor vary, one it has left some does, and the
/// mean kept is the constant's.
#[test]
fn a_constant_is_one_at_the_weights_the_rows_have() {
    let x: Vec<f64> = (0..100).map(|i| if i == 0 { 5.0 } else { 0.1 }).collect();
    let old = |w: f64| move |i: usize| if i == 0 { w } else { 0.7 };
    let (sd, moments) = read(&x, old(1e-25));
    assert_eq!((sd, moments), (0.0, vec![0.1, 0.1 * 0.1]));
    let (sd, _) = read(&x, old(1e-9));
    // `sqrt(w / W) (5 - 0.1)`.
    let want = (1e-9_f64 / (99.0 * 0.7)).sqrt() * 4.9;
    assert!((sd - want).abs() < 1e-3 * want, "{sd} {want}");
}

/// A buffer with nothing observed has no spread and no mean.
#[test]
fn a_buffer_with_no_row_observed_reads_as_nothing() {
    assert_eq!(read(&[], |_| 1.0), (0.0, vec![0.0, 0.0]));
}
