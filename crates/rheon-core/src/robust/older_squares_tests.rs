use super::*;
use crate::Decay;

/// A stream's rows, `(weight, clock step, in the Gram)`, and what a state
/// after them holds, with the sum it does not.
fn held(rows: &[(f64, f64, bool)], half_life: f64) -> (Held, f64) {
    let decay = Decay::Halflife(half_life);
    let mut h = Held {
        weight: 0.0,
        rows: 0.0,
        squares: 0.0,
        lam: decay.factor(1.0),
        refit: (0.0, 0.0),
        gram: (0.0, 0.0, 0),
    };
    let mut both = 0.0;
    for &(w, d, inside) in rows {
        let lam = decay.factor(d);
        h.weight = lam * h.weight + w;
        h.rows = lam * h.rows + 1.0;
        h.squares = lam * h.squares + w * w;
        both = lam * lam * both + w * w;
        h.gram.0 *= lam;
        h.gram.1 *= lam * lam;
        if inside {
            h.gram = (h.gram.0 + w, h.gram.1 + w * w, h.gram.2 + 1);
        }
    }
    (h, both)
}

/// Weights over a factor of about a thousand, their logarithm even.
fn uneven(i: usize) -> f64 {
    let u = (i as f64 * 0.618_033_988_749_895).fract();
    (7.0 * u - 3.5).exp()
}

fn close(got: f64, want: f64, by: f64) {
    assert!((got / want - 1.0).abs() <= by, "{got} {want}");
}

#[test]
fn rows_of_one_weight_and_one_step_apart_have_the_sum_exactly() {
    for half_life in [2.0, 12.0, 100.0, 5000.0, f64::INFINITY] {
        for n in [1, 2, 7, 60, 3000] {
            for weight in [1.0, 40.0] {
                // A third of the rows in the Gram: it does not say.
                let rows: Vec<_> = (0..n).map(|i| (weight, 1.0, i % 3 == 1)).collect();
                let (h, want) = held(&rows, half_life);
                close(sum_of_squares(&h), want, 1e-9);
            }
        }
    }
}

#[test]
fn every_row_held_gives_the_sum_at_any_weights_and_clock() {
    for half_life in [2.0, 100.0, f64::INFINITY] {
        for n in [1, 7, 900] {
            let mut rows: Vec<_> = (0..n)
                .map(|i| (uneven(i), [0.2, 3.0, 40.0][i % 3], true))
                .collect();
            let (h, want) = held(&rows, half_life);
            assert_eq!(sum_of_squares(&h), h.gram.1);
            close(sum_of_squares(&h), want, 1e-12);
            // The last row out of it, at a weight a rounding does not reach.
            rows.push((1e-3 * h.weight, 1.0, false));
            let (h, _) = held(&rows, half_life);
            assert!(sum_of_squares(&h) >= h.gram.1);
            // And every one held for the refit.
            let (h, want) = held(&rows, half_life);
            let refit = (h.weight, want);
            assert_eq!(sum_of_squares(&Held { refit, ..h }), want);
        }
    }
}

/// One unit of the clock is no row's step here: 60 units on a clock of
/// seconds, 0.01 on one of days. The Gram has taken two rows in three, and
/// where 3,000 rows are not yet without end the count is known as 2,000 or
/// more.
#[test]
fn a_clock_of_other_units_reads_the_step_from_the_counts() {
    for step in [60.0, 0.01] {
        for in_half_life in [5.0, 60.0, 400.0] {
            let half_life = step * in_half_life;
            let rows: Vec<_> = (0..3000).map(|i| (1.0, step, i % 3 != 1)).collect();
            let (h, want) = held(&rows, half_life);
            close(sum_of_squares(&h), want, 0.03);
        }
    }
}

/// With nothing out of the Gram's count to bound them, few rows of a long
/// half-life are not read as many of a short one.
#[test]
fn few_rows_under_a_long_half_life_are_not_read_as_a_steady_state() {
    let rows: Vec<_> = (0..40).map(|i| (1.0, 1.0, i % 3 != 1)).collect();
    let (h, want) = held(&rows, 1e4);
    close(sum_of_squares(&h), want, 1e-9);
    assert!(h.squares / want < 1.01);
}

#[test]
fn the_sum_is_no_less_than_the_grams_and_no_more_than_one_rows() {
    // A heavy row just in, in the Gram: its square is nearly all there is, and
    // the ratio at one weight would leave half of it out.
    let mut rows: Vec<_> = (0..600).map(|i| (1.0, 1.0, i % 3 != 1)).collect();
    rows.push((1e3, 1.0, true));
    let (h, want) = held(&rows, 12.0);
    assert_eq!(sum_of_squares(&h), h.gram.1);
    close(sum_of_squares(&h), want, 1e-4);
    // One long gone: the state's squares are aged once, and pass the square of
    // all the weight there is.
    rows.extend((0..200).map(|i| (1.0, 1.0, i % 3 != 1)));
    let (h, _) = held(&rows, 12.0);
    let squares = h.squares;
    assert!(sum_of_squares(&h) <= h.weight * h.weight);
    let far = Held {
        squares: 1e6 * squares,
        ..h
    };
    assert_eq!(sum_of_squares(&far), far.weight * far.weight);
}

#[test]
fn no_rows_have_none() {
    let (h, _) = held(&[], 12.0);
    assert_eq!(sum_of_squares(&h), 0.0);
}
