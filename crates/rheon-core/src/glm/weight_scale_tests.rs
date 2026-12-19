//! A factor on every weight moves nothing (PLAN 782): the gate, the refit's
//! checks, the dispersion and the second-order term read the rows at their
//! weights over their own size `u = Q/d`, and the ridge is `R` pseudo-rows
//! of the rows' mean weight `m`, `R m` (PLAN 788), so weights times `c` (the same rows in other units)
//! give the same predictions, nulls and `se_eta`, the ridge as given. At weights times `1e-3` the gate
//! read every row's error 1,000 times too large before (2,518 to 3,000 of
//! 3,000 rows withheld at the bank, against 15 to 51 at weights of 1).

use super::tests::{cfg_of, stream_of};
use super::*;

/// The four families' streams: the Poisson's and the Gamma's as drawn, the
/// binomial's the Poisson's draw capped at 1, and the Tweedie's the Gamma's
/// with every third target 0.
fn rows(family: GlmFamily, n: usize, seed: u64) -> Vec<(Vec<f64>, f64)> {
    match family {
        GlmFamily::Poisson | GlmFamily::Gamma => stream_of(family, 4, n, seed),
        GlmFamily::NegativeBinomial => stream_of(GlmFamily::Poisson, 4, n, seed),
        GlmFamily::Binomial => stream_of(GlmFamily::Poisson, 4, n, seed)
            .into_iter()
            .map(|(x, y)| (x, y.min(1.0)))
            .collect(),
        GlmFamily::Tweedie => stream_of(GlmFamily::Gamma, 4, n, seed)
            .into_iter()
            .enumerate()
            .map(|(i, (x, y))| (x, if i % 3 == 0 { 0.0 } else { y }))
            .collect(),
    }
}

/// Uneven weights, from 0.1 to about 7, a zero among them.
fn weight(i: usize) -> f64 {
    if i % 17 == 5 {
        0.0
    } else {
        0.1 * (1.0 + (i as f64 * 0.618_033_988_749_895).fract() * 4.2).exp()
    }
}

/// Each row's `(pred, se_eta)` from a gated model of `family` (an intercept,
/// `standardize`, the adaptive refit, `se_eta` emitted) at the weights
/// times `c`, the ridge as given.
fn run(family: GlmFamily, half_life: f64, c: f64, unit: bool) -> Vec<(f64, f64)> {
    let base = cfg_of(family, 3, 0);
    let cfg = GlmCfg {
        decay: if half_life.is_finite() {
            Decay::Halflife(half_life)
        } else {
            Decay::Lam(1.0)
        },
        standardize: Some(true),
        adaptive_refit: true,
        emit_se_eta: true,
        ..base
    };
    let mut m = Glm::new(cfg).unwrap();
    rows(family, 1500, 782)
        .iter()
        .enumerate()
        .map(|(i, (x, y))| {
            let w = if unit {
                f64::from(i % 17 != 5)
            } else {
                weight(i)
            };
            let out = m.step(x, &[Some(*y)], 1.0, w * c);
            let se = match &out.extra {
                Some(crate::Extra::Glm { se_eta }) => se_eta[0],
                _ => f64::NAN,
            };
            (out.pred[0], se)
        })
        .collect()
}

const FAMILIES: [GlmFamily; 4] = [
    GlmFamily::Poisson,
    GlmFamily::Binomial,
    GlmFamily::Gamma,
    GlmFamily::Tweedie,
];

/// **Weights times `2^±10` give the same doubles.** Every sum, `u`, `m` and
/// so the ridge `R m`, every solve and ratio then scales by an exact power of
/// two, so each row's prediction, its null and its `se_eta` are those at a
/// factor of 1 to the bit, under each family, with and without a half-life.
#[test]
fn a_power_of_two_on_the_weights_moves_no_bit() {
    for family in FAMILIES {
        for half in [f64::INFINITY, 200.0] {
            let one = run(family, half, 1.0, false);
            let served = one.iter().filter(|r| r.0.is_finite()).count();
            let withheld = one.len() - served;
            assert!(
                served > 1000 && withheld > 0,
                "{family:?} {half}: {withheld} withheld"
            );
            for c in [2f64.powi(-10), 2f64.powi(10)] {
                for (i, (a, b)) in one.iter().zip(run(family, half, c, false)).enumerate() {
                    assert_eq!(
                        (a.0.to_bits(), a.1.to_bits()),
                        (b.0.to_bits(), b.1.to_bits()),
                        "{family:?} half-life {half} x{c} row {i}: {a:?} vs {b:?}"
                    );
                }
            }
        }
    }
}

/// **Weights times `1e-3` or `1e3` withhold the same rows**, the ridge as
/// given. Not a power of two, so the doubles move by roundings, but no
/// row's null does, and the predictions served and their `se_eta` agree
/// to 1e-9. With the ridge read in the weights' units (`R`, not `R m`) the
/// weights times `1e-3` made it a thousand rows' worth: every row served at
/// a coverage of 61% to 72%.
#[test]
fn a_factor_on_the_weights_withholds_the_same_rows() {
    for family in FAMILIES {
        for half in [f64::INFINITY, 200.0] {
            let one = run(family, half, 1.0, false);
            for c in [1e-3, 1e3] {
                for (i, (a, b)) in one.iter().zip(run(family, half, c, false)).enumerate() {
                    assert_eq!(
                        a.0.is_finite(),
                        b.0.is_finite(),
                        "{family:?} half-life {half} x{c} row {i}: {a:?} vs {b:?}"
                    );
                    if a.0.is_finite() {
                        assert!(
                            (a.0 - b.0).abs() <= 1e-9 * a.0.abs().max(1.0)
                                && (a.1 - b.1).abs() <= 1e-9 * a.1.abs().max(1.0),
                            "{family:?} half-life {half} x{c} row {i}: {a:?} vs {b:?}"
                        );
                    }
                }
            }
        }
    }
}

/// **Weights of 0 and 1 keep no squares**, so their state is written as
/// before them and every reading is the weights' own: `u` is 1 to the bit.
/// The first weight of another value starts the squares from `d`, the same
/// sum to the bit, and then keeps `Σ λ^(2 age) w²`.
#[test]
fn weights_of_zero_and_one_keep_no_squares() {
    for half in [f64::INFINITY, 30.0] {
        let cfg = GlmCfg {
            decay: if half.is_finite() {
                Decay::Halflife(half)
            } else {
                Decay::Lam(1.0)
            },
            standardize: Some(true),
            ..cfg_of(GlmFamily::Poisson, 3, 0)
        };
        let lam = cfg.decay.factor(1.0);
        let mut m = Glm::new(cfg).unwrap();
        let data = rows(GlmFamily::Poisson, 80, 3);
        for (i, (x, y)) in data[..60].iter().enumerate() {
            m.step(x, &[Some(*y)], 1.0, f64::from(i % 7 != 2));
        }
        assert!(!m.w_target_sq.is_on());
        assert_eq!(m.weight_unit(0).to_bits(), 1.0_f64.to_bits());
        let text = serde_json::to_string(&m).unwrap();
        assert!(!text.contains("w_target_sq"), "{text}");
        // The other side: a weight of 3 starts the squares.
        let d = m.w_target_d2[0];
        m.step(&data[60].0, &[Some(data[60].1)], 1.0, 3.0);
        assert!(m.w_target_sq.is_on());
        assert!(serde_json::to_string(&m).unwrap().contains("w_target_sq"));
        let q = lam * lam * d + 9.0;
        let u = m.weight_unit(0);
        assert!((u - q / m.w_target_d2[0]).abs() <= 1e-15 * u, "{u}");
        assert!(u > 1.0);
    }
}

/// **At weights of 0 and 1 the model is the one it was**: weights of 1
/// times 1 (no squares) and times 2^-10 beside the ridge give the same
/// predictions to the bit, so `u` scales with the weights there too.
#[test]
fn unit_weights_scaled_by_a_power_of_two_move_no_bit() {
    for family in FAMILIES {
        let one = run(family, 200.0, 1.0, true);
        let scaled = run(family, 200.0, 2f64.powi(-10), true);
        for (i, (a, b)) in one.iter().zip(&scaled).enumerate() {
            assert_eq!(a.0.to_bits(), b.0.to_bits(), "{family:?} row {i}");
        }
    }
}

/// **The floor's sums are the gate's.** With the default floor reading
/// Kish's size the model keeps `Σ λ^(2 age) w²` once, in `kish`, and `u`
/// reads it: the same sums, to the bit, as the gate's own where the floor
/// reads the weight, so every prediction and `se_eta` agrees. A state saved
/// with the floor's sums goes on at its history's `u` (not 1); the sums pass
/// to the gate's own when the floor drops them and back when it takes them
/// up; and at weights of 0 and 1 the floor's sums are `d` itself, so `u` is
/// 1 to the bit there under decay too.
#[test]
fn the_floor_and_the_gate_keep_one_sum_of_squares() {
    for half in [f64::INFINITY, 30.0] {
        let cfg = GlmCfg {
            decay: if half.is_finite() {
                Decay::Halflife(half)
            } else {
                Decay::Lam(1.0)
            },
            standardize: Some(true),
            adaptive_refit: true,
            emit_se_eta: true,
            ..cfg_of(GlmFamily::Poisson, 3, 0)
        };
        let data = rows(GlmFamily::Poisson, 400, 5);
        let step = |m: &mut Glm, i: usize, w: f64| {
            let out = m.step(&data[i].0, &[Some(data[i].1)], 1.0, w);
            let se = match &out.extra {
                Some(crate::Extra::Glm { se_eta }) => se_eta[0],
                _ => f64::NAN,
            };
            (out.pred[0].to_bits(), se.to_bits())
        };
        let mut own = Glm::new(cfg.clone()).unwrap();
        let mut floor = Glm::new(cfg.clone()).unwrap();
        floor.set_min_weight_kish(true);
        // Unit weights first: the floor's sums are `d` to the bit.
        for i in 0..50 {
            let w = f64::from(i % 9 != 4);
            assert_eq!(
                step(&mut own, i, w),
                step(&mut floor, i, w),
                "{half}: row {i}"
            );
        }
        assert!(floor.kish.is_weights(&floor.w_target_d2), "{half}");
        assert_eq!(floor.weight_unit(0).to_bits(), 1.0_f64.to_bits());
        for i in 50..250 {
            let w = weight(i);
            assert_eq!(
                step(&mut own, i, w),
                step(&mut floor, i, w),
                "{half}: row {i}"
            );
        }
        assert!(own.w_target_sq.is_on() && !own.kish.is_on());
        assert!(floor.kish.is_on() && !floor.w_target_sq.is_on());
        let u = floor.weight_unit(0);
        assert!(u > 1.0, "{half}: {u}");
        assert_eq!(own.weight_unit(0).to_bits(), u.to_bits());
        // Saved and loaded, the floor's state reads its own `u`.
        let back: Glm = serde_json::from_str(&serde_json::to_string(&floor).unwrap()).unwrap();
        assert_eq!(back.weight_unit(0).to_bits(), u.to_bits());
        // The floor dropped: the sums pass to the gate's own, and back.
        floor.set_min_weight_kish(false);
        assert!(floor.w_target_sq.is_on() && !floor.kish.is_on());
        assert_eq!(floor.weight_unit(0).to_bits(), u.to_bits());
        floor.set_min_weight_kish(true);
        assert!(floor.kish.is_on() && !floor.w_target_sq.is_on());
        for i in 250..400 {
            let w = weight(i);
            assert_eq!(
                step(&mut own, i, w),
                step(&mut floor, i, w),
                "{half}: row {i}"
            );
        }
        // Dropped at weights of 0 and 1, the floor's sums say nothing `d`
        // does not, and none are kept.
        let mut unit = Glm::new(cfg).unwrap();
        unit.set_min_weight_kish(true);
        for i in 0..40 {
            step(&mut unit, i, 1.0);
        }
        unit.set_min_weight_kish(false);
        assert!(!unit.kish.is_on() && !unit.w_target_sq.is_on());
    }
}
