//! [`fold`] against its definition: each slot's score is the decayed,
//! weighted mean of its squared residuals, its weight and count of rows the
//! decayed sums beside it.

use super::*;

/// What a row left in one slot's sums, decayed since it came.
struct Term {
    weight: f64,
    square: f64,
    rows: f64,
}

/// Rows in order and late, with and without a residual or a weight: a row
/// learned late counts as much as one `age` further back, and one with no
/// residual or weight only ages what is held.
#[test]
fn a_slots_score_is_the_decayed_weighted_mean_of_its_squared_residuals() {
    let decay = Decay::Halflife(4.0);
    let mut scores = vec![Score::default(); 2];
    let mut terms: [Vec<Term>; 2] = [Vec::new(), Vec::new()];
    // (the clock's step, the slots' residuals, the weight, the age)
    let rows: [(f64, [f64; 2], f64, f64); 8] = [
        (0.0, [1.0, 2.0], 1.0, 0.0),
        (1.0, [3.0, f64::NAN], 2.0, 0.0),
        (2.5, [0.5, 1.5], 0.0, 0.0),
        (0.5, [2.0, -1.0], 3.0, 6.0),
        (1.0, [f64::NAN, 4.0], 0.5, 1.5),
        (4.0, [1.0, 1.0], 1.0, 0.0),
        (0.0, [-2.0, 3.0], 1.0, 2.0),
        (3.0, [0.25, 0.75], 2.5, 0.0),
    ];
    for (i, &(d_clock, r, w, age)) in rows.iter().enumerate() {
        fold(&mut scores, decay, d_clock, &r, (w, age));
        let lam = 0.5_f64.powf(d_clock / 4.0);
        let late = 0.5_f64.powf(age / 4.0);
        for (slot, held) in terms.iter_mut().enumerate() {
            for t in held.iter_mut() {
                t.weight *= lam;
                t.rows *= lam;
            }
            if r[slot].is_finite() && w > 0.0 {
                held.push(Term {
                    weight: w * late,
                    square: r[slot] * r[slot],
                    rows: late,
                });
            }
            let weight: f64 = held.iter().map(|t| t.weight).sum();
            let mean = held.iter().map(|t| t.weight * t.square).sum::<f64>() / weight;
            let count: f64 = held.iter().map(|t| t.rows).sum();
            let got = scores[slot];
            for (got, want, what) in [
                (got.0, mean, "score"),
                (got.1, weight, "weight"),
                (got.2, count, "count"),
            ] {
                assert!(
                    (got - want).abs() <= 1e-12 * want,
                    "row {i} slot {slot} {what}: {got} against {want}"
                );
            }
        }
    }
}
