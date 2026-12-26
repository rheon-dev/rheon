//! `sarima` withholds a fit whose features cannot be told apart (PLAN 1133):
//! two features that are nearly equal, or one that is nearly a constant
//! beside a constant, leave how the effect divides between them unknown.
//! The rows seen are predicted well all the same, so no error on them shows
//! it: the first row where one of the two moves alone is off by as much as
//! the division is, hundreds of innovations where they differ by one part in
//! 10,000. Such a start stays `NotIdentified`, whatever the features' mean,
//! and under a decay a run whose features become so is withheld.

use rheon_core::{Decay, OnlineModel, Sarima, SarimaCfg, SarimaEstimate, SarimaWait, Step};

const ROWS: usize = 3_000;

/// Standard normals from a linear congruential stream.
struct Normals(u64);

impl Normals {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn next(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// An autoregression of order 1 with `k` features, at the default `max_se`.
fn model_k(k: usize, half_life: f64) -> Sarima {
    Sarima::new(SarimaCfg {
        n_targets: 1,
        n_features: k,
        order: [1, 0, 0],
        seasonal_order: [0; 4],
        params: vec![],
        spacing: 1.0,
        min_weight: 0.0,
        max_state_bytes: Some(4 << 20),
        estimate: Some(SarimaEstimate::default()),
        decay: Decay::Halflife(half_life),
    })
    .expect("a valid configuration")
}

/// An autoregression of order 1 with two features, at the default `max_se`.
fn model(half_life: f64) -> Sarima {
    model_k(2, half_life)
}

/// Whether each of `rows` rows is predicted: an AR(1) of `phi` about half the
/// sum of the features `x(t, normals)`.
fn served_k<const K: usize>(
    m: &mut Sarima,
    rows: usize,
    seed: u64,
    phi: f64,
    x: impl Fn(usize, &mut Normals) -> [f64; K],
) -> Vec<bool> {
    let (mut rng, mut u, mut out) = (Normals(seed), 0.0, Step::default());
    (0..rows)
        .map(|t| {
            let x = x(t, &mut rng);
            u = phi * u + rng.next();
            let y = u + 0.5 * x.iter().sum::<f64>();
            m.step_into(&x, &[Some(y)], 1.0, 1.0, &mut out);
            out.pred[0].is_finite()
        })
        .collect()
}

/// Whether each of `rows` rows is predicted: an AR(1) of 0.8 about half the
/// sum of the two features `x(t, normals)`.
fn served(
    m: &mut Sarima,
    rows: usize,
    seed: u64,
    x: impl Fn(usize, &mut Normals) -> [f64; 2],
) -> Vec<bool> {
    served_k(m, rows, seed, 0.8, x)
}

/// No row of three streams is predicted, and the reason is the features'.
fn stays_not_identified(x: impl Fn(usize, &mut Normals) -> [f64; 2]) {
    for seed in [1, 2, 3] {
        let mut m = model(f64::INFINITY);
        let first = served(&mut m, ROWS, seed, &x).iter().position(|s| *s);
        assert_eq!(first, None, "seed {seed}: the first row predicted");
        assert_eq!(m.wait(0), Some(SarimaWait::NotIdentified), "seed {seed}");
    }
}

/// `1` and `-1` by turns: a mean of 0 at every even count of rows.
fn turns(t: usize) -> f64 {
    if t.is_multiple_of(2) { 1.0 } else { -1.0 }
}

/// Two features near 1 carry the level between them. Read in its deviation,
/// each coefficient passed: the start opened at row 62, and was 192
/// innovations off (median of 16 streams, 617 at most) where one moved by 1.
#[test]
fn two_features_near_one_constant_are_not_told_apart() {
    stays_not_identified(|_, r| [1.0 + 1e-4 * r.next(), 1.0 + 1e-4 * r.next()]);
}

#[test]
fn a_feature_near_a_constant_is_not_told_from_one() {
    stays_not_identified(|_, r| [1.0, 1.0 + 1e-4 * r.next()]);
}

/// With no mean there is no level for the two to share: what is known of the
/// level says nothing of how they divide the effect. Held by its variance
/// given the level alone, the start opened at row 62, and was 219 innovations
/// off (median of 16 streams, 692 at most) where the copy moved by 1.
#[test]
fn a_copy_of_a_balanced_feature_is_not_told_from_it() {
    for by in [1e-4, 1e-2] {
        stays_not_identified(|t, r| [turns(t), turns(t) + by * r.next()]);
    }
}

/// A sine of period 12 is balanced over each period only.
#[test]
fn a_copy_of_a_sine_is_not_told_from_it() {
    for by in [1e-4, 1e-2] {
        stays_not_identified(|t, r| {
            let v = (std::f64::consts::TAU * t as f64 / 12.0).sin();
            [v, v + by * r.next()]
        });
    }
}

/// Two sensors of one quantity, a fixed offset apart: their difference is
/// nearly a constant, which carries the level on a tenth of its size.
#[test]
fn a_copy_at_an_offset_is_not_told_from_its_feature() {
    stays_not_identified(|_, r| {
        let v = r.next();
        [v, v + 0.1 + 1e-4 * r.next()]
    });
}

/// The other side: features that vary apart are told apart, at a mean of 0
/// and beside a constant.
#[test]
fn features_that_vary_apart_open() {
    for seed in [1, 2, 3] {
        let last = |x: &dyn Fn(usize, &mut Normals) -> [f64; 2]| {
            let mut m = model(f64::INFINITY);
            served(&mut m, 2 * ROWS, seed, x)[2 * ROWS - 1]
        };
        assert!(last(&|t, r| [turns(t), r.next()]), "seed {seed}");
        assert!(last(&|_, r| [1.0, r.next()]), "seed {seed}");
    }
}

/// Under a decay the rows that told two features apart leave: from row 1,000
/// the second is a copy of the first but for 1e-4, and 20 half-lives on what
/// is left of the first rows is a millionth of their weight.
#[test]
fn a_run_whose_features_become_one_is_withheld() {
    for seed in [1, 2, 3] {
        let mut m = model(100.0);
        let on = served(&mut m, 5_000, seed, |t, r| {
            let v = r.next();
            let own = if t < 1_000 { v } else { turns(t) + 1e-4 * v };
            [turns(t), own]
        });
        assert!(on[900..1_000].iter().all(|s| *s), "seed {seed}: apart");
        assert!(on[3_000..].iter().all(|s| !*s), "seed {seed}: a copy");
    }
}

/// Exact collinear designs have singular information matrices whose zero
/// eigenvalue rounds negative roughly half the time under LU inversion; none
/// may ever open across 20 seeds (through `ROWS` rows on the first three seeds
/// and through multiple startup retries on all 20), while adding an independent
/// perturbation breaks collinearity and opens normally.
#[test]
fn exact_collinear_features_never_open() {
    let check2 = |name: &str, x: fn(usize, &mut Normals) -> [f64; 2]| {
        for seed in 1..=20 {
            let rows = if seed <= 3 { ROWS } else { 600 };
            let mut m = model_k(2, f64::INFINITY);
            let first = served_k(&mut m, rows, seed, 0.5, x).iter().position(|s| *s);
            assert_eq!(first, None, "{name}, seed {seed}: opened");
            assert_eq!(
                m.wait(0),
                Some(SarimaWait::NotIdentified),
                "{name}, seed {seed}"
            );
        }
    };
    check2("two constants [0.3, 0.7]", |_, _| [0.3, 0.7]);
    check2("proportional [v, 0.3*v]", |_, r| {
        let v = r.next();
        [v, 0.3 * v]
    });
    check2("shifted proportional [1+v, 0.3*(1+v)]", |_, r| {
        let v = 1.0 + r.next();
        [v, 0.3 * v]
    });
    for seed in 1..=20 {
        let rows = if seed <= 3 { ROWS } else { 600 };
        let mut m = model_k(3, f64::INFINITY);
        let first = served_k(&mut m, rows, seed, 0.5, |_, r| {
            let v = r.next();
            [1.0, v, 0.3 + 0.7 * v]
        })
        .iter()
        .position(|s| *s);
        assert_eq!(first, None, "collinear triple, seed {seed}: opened");
        assert_eq!(
            m.wait(0),
            Some(SarimaWait::NotIdentified),
            "collinear triple, seed {seed}"
        );
    }
    // Non-collinear counterparts on the PD side of the boundary open normally.
    let mut m2 = model_k(2, f64::INFINITY);
    assert!(
        served_k(&mut m2, ROWS, 1, 0.5, |_, r| {
            let v = 1.0 + r.next();
            [v, 0.3 * v + 0.5 * r.next()]
        })[ROWS - 1]
    );
    let mut m3 = model_k(3, f64::INFINITY);
    assert!(
        served_k(&mut m3, ROWS, 1, 0.5, |_, r| {
            let v = r.next();
            [1.0, v, 0.3 + 0.7 * v + 0.5 * r.next()]
        })[ROWS - 1]
    );
}
