//! The inverses of the incomplete gamma and beta start close enough to their
//! roots that Halley or Newton reaches them in few steps: the steps in all,
//! over probabilities on both sides of each choice of start, stay at their
//! budgets. A start is a guess, so a wrong one still ends at the root,
//! slowly; only the count shows it.

use super::gamma::costs;
use super::*;

const PROBABILITIES: [f64; 12] = [
    1e-300,
    1e-10,
    9e-4,
    1e-3,
    0.05,
    0.2,
    0.45,
    0.5,
    0.7,
    0.93,
    0.999,
    1.0 - 1e-9,
];

#[test]
fn the_gamma_inverses_start_near_their_roots() {
    // (a, steps of `gamma_p_inv`, steps of `gamma_q_inv`)
    const BUDGET: &[(f64, u32, u32)] = &[
        (0.01, 67, 65),
        (0.3, 59, 66),
        (0.9, 51, 53),
        (1.0, 51, 44),
        (1.001, 43, 36),
        (1.5, 40, 42),
        (3.0, 44, 45),
        (10.0, 44, 46),
        (100.0, 43, 44),
        (1000.0, 50, 47),
    ];
    for &(a, lower, upper) in BUDGET {
        for (name, inv, budget) in [
            ("p", gamma_p_inv as fn(f64, f64) -> f64, lower),
            ("q", gamma_q_inv, upper),
        ] {
            costs::take_steps();
            for p in PROBABILITIES {
                let x = inv(a, p);
                assert!(x >= 0.0, "{name} {a} {p}: {x}");
            }
            let steps = costs::take_steps();
            assert!(steps <= budget, "{name} {a}: {steps} steps of {budget}");
        }
    }
}

/// Points where the small shapes' power-law start and `a = 1`'s exponential
/// one decide the count.
#[test]
fn a_small_shape_is_inverted_from_its_power_law() {
    // (a, p, upper tail, steps)
    const BUDGET: &[(f64, f64, bool, u32)] = &[
        (0.01, 0.7, false, 4),
        (0.01, 0.7, true, 4),
        (0.01, 0.8, true, 4),
        (0.01, 0.9, true, 7),
        (0.010_964_781_961_431_85, 0.7, true, 4),
        (1.0, 0.02, false, 6),
    ];
    for &(a, p, upper, budget) in BUDGET {
        costs::take_steps();
        let _ = if upper {
            gamma_q_inv(a, p)
        } else {
            gamma_p_inv(a, p)
        };
        let steps = costs::take_steps();
        assert!(
            steps <= budget,
            "{a} {p} {upper}: {steps} steps of {budget}"
        );
    }
}

#[test]
fn the_beta_inverse_starts_near_its_roots() {
    // (a, b, steps)
    const BUDGET: &[(f64, f64, u32)] = &[
        (0.01, 0.05, 660),
        (0.01, 0.7, 671),
        (0.01, 1.0, 675),
        (0.01, 2.0, 675),
        (0.01, 30.0, 681),
        (0.01, 500.0, 684),
        (0.3, 0.05, 342),
        (0.3, 0.7, 364),
        (0.3, 1.0, 356),
        (0.3, 2.0, 360),
        (0.3, 30.0, 364),
        (0.3, 500.0, 369),
        (0.9, 0.05, 344),
        (0.9, 0.7, 355),
        (0.9, 1.0, 342),
        (0.9, 2.0, 349),
        (0.9, 30.0, 349),
        (0.9, 500.0, 359),
        (1.0, 0.05, 51),
        (1.0, 0.7, 49),
        (1.0, 1.0, 78),
        (1.0, 2.0, 78),
        (1.0, 30.0, 83),
        (1.0, 500.0, 79),
        (1.5, 0.05, 48),
        (1.5, 0.7, 44),
        (1.5, 1.0, 73),
        (1.5, 2.0, 71),
        (1.5, 30.0, 75),
        (1.5, 500.0, 83),
        (3.0, 0.05, 52),
        (3.0, 0.7, 43),
        (3.0, 1.0, 70),
        (3.0, 2.0, 58),
        (3.0, 30.0, 87),
        (3.0, 500.0, 91),
        (10.0, 0.05, 48),
        (10.0, 0.7, 42),
        (10.0, 1.0, 72),
        (10.0, 2.0, 57),
        (10.0, 30.0, 69),
        (10.0, 500.0, 74),
        (100.0, 0.05, 49),
        (100.0, 0.7, 46),
        (100.0, 1.0, 67),
        (100.0, 2.0, 53),
        (100.0, 30.0, 47),
        (100.0, 500.0, 51),
        (1000.0, 0.05, 49),
        (1000.0, 0.7, 46),
        (1000.0, 1.0, 68),
        (1000.0, 2.0, 55),
        (1000.0, 30.0, 41),
        (1000.0, 500.0, 48),
    ];
    for &(a, b, budget) in BUDGET {
        costs::take_steps();
        for p in PROBABILITIES {
            let x = beta_inc_inv(a, b, p);
            assert!((0.0..=1.0).contains(&x), "{a} {b} {p}: {x}");
        }
        let steps = costs::take_steps();
        assert!(steps <= budget, "{a} {b}: {steps} steps of {budget}");
    }
}

/// Newton from `√(−2 lp)` with the bracket's own derivative reaches the root
/// of the log tail in a few steps: each point's count is its budget.
#[test]
fn the_log_quantile_newton_takes_few_steps() {
    // (lp, steps)
    const BUDGET: &[(f64, u32)] = &[
        (-764.656_157_517_228, 4),
        (-9_703.578_481_967_594, 3),
        (-9_769.597_507_031_838, 3),
        (-10_272.159_823_457_821, 3),
        (-10_349.529_836_426_169, 3),
    ];
    let mut out = Vec::new();
    for &(lp, _) in BUDGET {
        costs::take_steps();
        let z = ndtri_ln(lp);
        out.push((lp, costs::take_steps()));
        assert!(z < -37.0, "{lp}: {z}");
    }
    for ((lp, steps), &(_, budget)) in out.iter().zip(BUDGET) {
        assert!(*steps <= budget, "{lp}: {steps} steps of {budget}: {out:?}");
    }
}
