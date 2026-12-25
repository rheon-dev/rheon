//! The variant state's own functions (mutation testing of `sgd/variants.rs`):
//! the average's ageing guard, the shapes a saved state must have, the L1
//! penalty's reset and the invariant step's factor.

use super::variants::{AvgState, EnetState, invariant_scale};

/// A row that teaches nothing -- a weight of 0, or one that is not a
/// positive finite number -- ages the average's weight and moves no slope.
#[test]
fn a_row_of_no_usable_weight_only_ages_the_average() {
    for weight in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let mut a = AvgState::new(&[vec![1.0, 2.0]]);
        a.w[0] = 8.0;
        a.learn(0, 0.5, weight, &[5.0, 5.0]);
        assert_eq!((a.w[0], &a.beta[0]), (4.0, &vec![1.0, 2.0]), "{weight}");
    }
}

/// A saved average is one whose shape is the model's and whose weights are
/// finite and not negative.
#[test]
fn an_averages_shape_refuses_a_weight_no_stream_writes() {
    let ok = AvgState::new(&[vec![0.0; 3], vec![0.0; 3]]);
    assert!(ok.has_shape(2, 3));
    for w in [-1.0, f64::INFINITY, f64::NAN] {
        let mut a = ok.clone();
        a.w[1] = w;
        assert!(!a.has_shape(2, 3), "{w}");
    }
    assert!(!ok.has_shape(1, 3) && !ok.has_shape(2, 2));
}

/// A saved penalty state has the model's shape, `u` finite and not negative,
/// `q` finite of either sign.
#[test]
fn a_penalty_states_shape_refuses_what_no_stream_writes() {
    for per_coord in [false, true] {
        let ok = EnetState::new(2, 3, per_coord);
        assert!(ok.has_shape(2, 3, per_coord));
        assert!(!ok.has_shape(2, 3, !per_coord));
        let mut signed = ok.clone();
        signed.q[0][1] = -2.0;
        assert!(signed.has_shape(2, 3, per_coord), "q may be negative");
        let spoiled: [fn(&mut EnetState); 7] = [
            |e| e.u[1][0] = -1.0,
            |e| e.u[1][0] = f64::INFINITY,
            |e| e.q[1][0] = f64::INFINITY,
            |e| e.u[1].push(0.0),
            |e| e.q[1].push(0.0),
            |e| {
                e.u.pop();
            },
            |e| {
                e.q.pop();
            },
        ];
        for (i, spoil) in spoiled.iter().enumerate() {
            let mut e = ok.clone();
            spoil(&mut e);
            assert!(
                !e.has_shape(2, 3, per_coord),
                "per_coord {per_coord}, case {i}"
            );
        }
    }
}

/// A reset forgets one target's penalty and leaves the others'.
#[test]
fn a_reset_zeroes_one_targets_penalty() {
    let mut e = EnetState::new(2, 2, true);
    e.u.iter_mut().chain(&mut e.q).for_each(|v| v.fill(3.0));
    e.reset_target(1);
    assert_eq!(e.u, [vec![3.0; 2], vec![0.0; 2]]);
    assert_eq!(e.q, [vec![3.0; 2], vec![0.0; 2]]);
}

/// `(1 - exp(-lr w zz)) / zz` for positive finite arguments, and 0 for any
/// other: a factor that steps nothing.
#[test]
fn the_invariant_factor_is_zero_off_the_positive_finite_arguments() {
    let got = invariant_scale(0.5, 2.0, 3.0);
    assert!((got - (1.0 - (-3.0f64).exp()) / 3.0).abs() < 1e-15, "{got}");
    // A product past the doubles contracts all the way.
    assert_eq!(invariant_scale(1e200, 1e200, 4.0), 0.25);
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert_eq!(invariant_scale(bad, 1.0, 2.0), 0.0, "lr {bad}");
        assert_eq!(invariant_scale(0.5, bad, 2.0), 0.0, "weight {bad}");
        assert_eq!(invariant_scale(0.5, 1.0, bad), 0.0, "zz {bad}");
    }
}
