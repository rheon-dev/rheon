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
