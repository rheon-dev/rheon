use super::*;

/// What a state holds of `n` rows of weight 1, one step apart at the decay
/// `lam` a row, with `Σ v²` of them. No row is held for the refit, and the
/// Gram holds nothing.
fn even(n: i32, lam: f64, per_unit: f64) -> (Held, f64) {
    // `Σ_{a < n} q^a`.
    let sum = |q: f64| (0..n).map(|a| q.powi(a)).sum::<f64>();
    let held = Held {
        weight: sum(lam),
        rows: sum(lam),
        squares: sum(lam),
        lam: per_unit,
        refit: (0.0, 0.0),
        gram: (0.0, 0.0, 0),
    };
    (held, sum(lam * lam))
}

/// The module's `Σ v² = Σ λᵃ ω² · (1 + λⁿ)/(1 + λ)` is exact where the step is
/// read right. A clock of 60 units a row makes one unit no row's step; where
/// the Gram has taken all `n` rows (and holds only part of their weight, as a
/// band does), the counts give the step of the rows: the one at which `n` of
/// them add up to `Σ λᵃ`. The search for it ends where the bracket's ends are
/// neighbouring doubles, under 110 passes, and does not run on to its cap.
#[test]
fn a_gram_that_took_every_row_gives_the_step_of_a_clock_of_other_units() {
    for n in [2, 5, 40, 500] {
        for rows_in_half_life in [3.0, 40.0, 1000.0] {
            let lam = 0.5_f64.powf(1.0 / rows_in_half_life);
            let (held, want) = even(n, lam, 0.5_f64.powf(1.0 / (60.0 * rows_in_half_life)));
            let gram = (0.5 * held.weight, 0.25 * want, n as u64);
            PASSES.set(0);
            let got = sum_of_squares(&Held { gram, ..held });
            assert!(
                (got / want - 1.0).abs() < 1e-9,
                "n {n} half-life {rows_in_half_life}: {got} {want}"
            );
            let passes = PASSES.get();
            assert!(
                (1..110).contains(&passes),
                "n {n} half-life {rows_in_half_life}: {passes} passes"
            );
        }
    }
}

/// With no decay the squares aged once and twice are the same sum, so the
/// state's `Σ λᵃ ω²` is `Σ v²`, to the bit.
#[test]
fn with_no_decay_the_states_squares_are_the_sum() {
    for n in [3, 100, 5000] {
        let (held, want) = even(n, 1.0, 1.0);
        let gram = (0.5 * held.weight, 0.5 * want, (n / 2) as u64);
        assert_eq!(sum_of_squares(&Held { gram, ..held }), want, "n {n}");
    }
}

/// No weight, or no rows, is no rows at all, whatever else the state says.
#[test]
fn a_state_of_no_weight_or_no_rows_has_no_sum() {
    let held = |weight, rows| Held {
        weight,
        rows,
        squares: 1.0,
        lam: 0.9,
        refit: (0.0, 0.0),
        gram: (0.0, 1.0, 1),
    };
    for (weight, rows) in [(0.0, 1.0), (1.0, 0.0), (0.0, 0.0)] {
        assert_eq!(sum_of_squares(&held(weight, rows)), 0.0, "{weight} {rows}");
    }
}

/// A Gram of all the weight that kept no sum of squares (0, as a state from
/// before the Gram counted them reads) does not say: the sum is the one the
/// counts give, here one row's.
#[test]
fn a_gram_that_kept_no_squares_is_not_read() {
    let (held, want) = even(1, 0.9, 0.9);
    let gram = (held.weight, 0.0, 1);
    assert_eq!(sum_of_squares(&Held { gram, ..held }), want);
}

/// The Gram's weight is all of the rows' where it is that to `1e-9` of it, at
/// any size of the weight: its sum of squares is then the rows'. Further off,
/// the sum comes from the counts instead.
#[test]
fn a_grams_weight_is_all_of_the_rows_to_a_share_of_it() {
    for weight in [1e-6, 1.0, 1e6] {
        let (near, far) = (weight * (1.0 - 1e-10), weight * (1.0 - 1e-7));
        for (of_gram, every) in [(near, true), (far, false)] {
            // One row in the counts, so that they give `squares` itself.
            let held = Held {
                weight,
                rows: 1.0,
                squares: 0.75 * weight * weight,
                lam: 0.9,
                refit: (0.0, 0.0),
                gram: (of_gram, 0.25 * weight * weight, 0),
            };
            let want = if every { held.gram.1 } else { held.squares };
            let got = sum_of_squares(&held);
            assert!((got / want - 1.0).abs() < 1e-12, "{weight} {every}: {got}");
        }
    }
}
