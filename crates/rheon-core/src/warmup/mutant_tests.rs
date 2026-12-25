//! The warm-up's thresholds, reads and saved forms, each at its value.

use super::*;

/// The target's spread is unsettled while `(count − 1) ρ² < 2`, ρ the
/// precision: the normal law's variance over `count` rows has relative
/// variance `2 / (count − 1)`, so about 23.2 rows. Settled at the threshold
/// itself.
#[test]
fn the_level_settles_where_its_relative_variance_reaches_the_precision() {
    let at = 1.0 + 2.0 / (WARMUP_PRECISION * WARMUP_PRECISION);
    assert!((at - 23.222).abs() < 1e-3, "{at}");
    for n in [1.0, 2.0, 11.0, 23.0, at] {
        assert!(level_unsettled(n), "{n}");
    }
    // The next double puts the product at exactly 2.
    assert!(!level_unsettled(at.next_up()));
    for n in [24.0, 100.0, 1e9] {
        assert!(!level_unsettled(n), "{n}");
    }
}

/// A warm-up of rows of weight 3 in all and `Σw² = 5`, `rows` weighted rows.
fn warmup(rows: f64, switched: bool) -> Warmup {
    Warmup {
        w: 3.0,
        w2: 5.0,
        switched,
        rows,
        ..Warmup::default()
    }
}

/// Kish's count is `(Σw)² / Σw²`, 0 before any row.
#[test]
fn the_count_is_kishs() {
    assert_eq!(warmup(2.0, false).count(), 9.0 / 5.0);
    assert_eq!(Warmup::default().count(), 0.0);
    assert!(!warmup(2.0, false).switched());
    assert!(warmup(2.0, true).switched());
}

/// One row's weight is `W / N`, and 1 while either the weighted rows or the
/// scaler's weight is 0.
#[test]
fn a_rows_weight_is_one_until_both_sums_are_held() {
    assert_eq!(warmup(2.0, false).row_weight(1.0), 0.5);
    assert_eq!(warmup(2.0, false).row_weight(0.0), 1.0);
    assert_eq!(warmup(0.0, false).row_weight(5.0), 1.0);
    assert_eq!(warmup(0.0, false).row_weight(0.0), 1.0);
}

/// Before the switch a row is read at one row's weight, `W / N`, whatever its
/// own, and the history keeps `n / (n + 1)` of one row's, `n` Kish's count;
/// after it, at the smaller of its own weight and one row's, the history
/// keeping one row's.
#[test]
fn a_read_is_one_rows_weight_and_its_floor() {
    let n = 9.0 / 5.0;
    let want = (0.5, 0.5 * (n / (n + 1.0)));
    for weight in [0.25, 10.0, f64::INFINITY] {
        assert_eq!(warmup(2.0, false).read(1.0, weight), want, "{weight}");
        assert_eq!(warmup(2.0, false).read_in_moments(1.0), want);
    }
    assert_eq!(warmup(2.0, true).read(1.0, 0.25), (0.25, 0.5));
    assert_eq!(warmup(2.0, true).read(1.0, 10.0), (0.5, 0.5));
}

/// A term's sums are saved only where they are numbers no row can make
/// negative: each of them, alone, is refused.
#[test]
fn a_damaged_term_is_refused() {
    for (s1, s2) in [
        (-1.0, 1.0),
        (f64::INFINITY, 1.0),
        (f64::NAN, 1.0),
        (1.0, -1.0),
        (1.0, f64::INFINITY),
        (1.0, f64::NAN),
    ] {
        let mut bad = warmup(2.0, false);
        bad.terms = vec![Terms {
            s1,
            s2,
            s2_scale: 0,
        }];
        let bytes = rmp_serde::to_vec_named(&bad).unwrap();
        assert!(
            rmp_serde::from_slice::<Warmup>(&bytes).is_err(),
            "{s1} {s2}"
        );
    }
}

/// The fields a warm-up writes: the three of before while it has learned
/// nothing; the rows' count, with the scale, as soon as any of the weight,
/// the rows' count or the terms holds something, each of them alone enough,
/// and the terms while there are any.
#[test]
fn a_warm_up_writes_what_it_holds() {
    let fields = |w: &Warmup| -> Vec<String> {
        let bytes = rmp_serde::to_vec_named(w).unwrap();
        let value = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
        value
            .as_map()
            .unwrap()
            .iter()
            .map(|(k, _)| k.as_str().unwrap().to_string())
            .collect()
    };
    let old = ["w", "w2", "switched"];
    let counted = ["w", "w2", "switched", "w2_scale", "rows"];
    let termed = ["w", "w2", "switched", "w2_scale", "rows", "terms"];
    assert_eq!(fields(&Warmup::default()), old);
    let weight = Warmup {
        w: 3.0,
        w2: 5.0,
        ..Warmup::default()
    };
    let rows = Warmup {
        rows: 2.0,
        ..Warmup::default()
    };
    let terms = Warmup {
        terms: vec![Terms::default()],
        ..Warmup::default()
    };
    assert_eq!(fields(&weight), counted);
    assert_eq!(fields(&rows), counted);
    assert_eq!(fields(&terms), termed);
    for w in [weight, rows, terms] {
        let bytes = rmp_serde::to_vec_named(&w).unwrap();
        assert_eq!(rmp_serde::from_slice::<Warmup>(&bytes).unwrap(), w);
    }
}

/// Once switched, a row joins no count and no term: the terms stay gone.
#[test]
fn a_switched_warm_up_takes_no_more_terms() {
    let mut sc = EwDiag::new(2);
    let mut w = Warmup::default();
    assert!(!w.is_switched());
    let mut i = 0;
    while !w.learn_row(&mut sc, &[1.0, f64::from(i % 5)], 1, 1.0, (1.0, None), 0.0) {
        i += 1;
        assert!(i < 200, "the switch never came");
    }
    assert!(w.is_switched() && w.switched());
    assert!(!w.learn_row(&mut sc, &[1.0, 3.0], 1, 1.0, (1.0, None), 0.0));
    assert!(w.terms.is_empty() && w.is_switched());
}

/// The weighted rows take the scaler's factor and count a row of weight
/// above 0, and no other.
#[test]
fn a_counted_row_joins_the_decayed_rows() {
    for (weight, want) in [(2.0, 2.5), (0.0, 1.5)] {
        let mut w = warmup(3.0, true);
        w.count_row(0.5, weight, None);
        assert_eq!(w.rows, want, "{weight}");
    }
}

/// Without an intercept a feature's term is `w x²`, the weights' term `w`,
/// their sums kept with their squares.
#[test]
fn without_an_intercept_a_term_is_the_weighted_square() {
    let mut sc = EwDiag::new(1);
    let mut w = Warmup::default();
    let rows = [(3.0, 2.5), (-4.0, 0.5), (2.0, 1.5)];
    for &(x, weight) in &rows {
        w.learn_row(&mut sc, &[x], 0, 1.0, (weight, None), 0.0);
    }
    let [weights, feature] = w.terms[..] else {
        panic!("{:?}", w.terms)
    };
    let sums = |t: &dyn Fn(f64, f64) -> f64| -> (f64, f64) {
        rows.iter().fold((0.0, 0.0), |(s1, s2), &(x, wt)| {
            let v = t(x, wt);
            (s1 + v, s2 + v * v)
        })
    };
    assert_eq!((weights.s1, weights.s2), sums(&|_, wt| wt));
    assert_eq!((feature.s1, feature.s2), sums(&|x, wt| wt * x * x));
}

/// The switch's test at its own numbers: `n = 24` rows of unit weight and a
/// feature whose terms' Kish count is `24 / (1 + r)` give `max(r, 2) / 23`,
/// within `ρ² = 0.09` at `r = 2` and past it at `r = 2.1`.
#[test]
fn a_feature_is_settled_where_its_relative_variance_is_within_the_precision() {
    for (r, settled) in [(2.0, true), (2.1, false)] {
        let n: f64 = 24.0;
        let w = Warmup {
            w: n,
            w2: n,
            terms: vec![
                Terms {
                    s1: n,
                    s2: n,
                    s2_scale: 0,
                },
                Terms {
                    s1: n,
                    s2: n * (1.0 + r),
                    s2_scale: 0,
                },
            ],
            ..Warmup::default()
        };
        assert_eq!(w.settled(), settled, "r = {r}");
    }
}
