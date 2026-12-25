//! The settings' own arithmetic: where each value of a row sits, what a
//! bracket records, the state's bytes and what `validate` refuses.

use super::tests::cfg;
use super::*;

fn three(brackets: &[bool]) -> TobitCfg {
    TobitCfg {
        n_targets: 3,
        brackets: brackets.to_vec(),
        ..cfg(2, Some(0.0), None)
    }
}

/// A bracketed target's two ends follow every target's value, in the order of
/// the bracketed targets.
#[test]
fn a_brackets_ends_follow_the_targets_values() {
    let c = three(&[true, false, true]);
    assert_eq!(c.bracket_slot(0), Some(3));
    assert_eq!(c.bracket_slot(1), None);
    assert_eq!(c.bracket_slot(2), Some(5));
    let c = three(&[false, true, true]);
    assert_eq!(c.bracket_slot(1), Some(3));
    assert_eq!(c.bracket_slot(2), Some(5));
    assert_eq!(three(&[]).bracket_slot(0), None);
}

/// A plain target records its value; a bracket the value its ends meet at,
/// held to the limits; a set, nothing.
#[test]
fn a_row_records_the_value_its_target_is() {
    let c = three(&[false, true, false]);
    let y = |a: f64, lo: f64, hi: f64| [Some(a), Some(9.0), Some(2.5), Some(lo), Some(hi)].to_vec();
    let at = |y: &[Option<f64>], j: usize| c.recorded(j, y, Some(0.0), None);
    assert_eq!(at(&y(1.5, 2.0, 4.0), 0), Some(1.5));
    assert_eq!(at(&y(1.5, 2.0, 4.0), 2), Some(2.5));
    // The bracket's ends sit past the three values.
    assert_eq!(at(&y(1.5, 2.0, 4.0), 1), None);
    assert_eq!(at(&y(1.5, 3.0, 3.0), 1), Some(3.0));
    let none = [Some(f64::INFINITY), Some(9.0), None, None, None];
    assert_eq!(c.recorded(0, &none, Some(0.0), None), None);
}

/// A row carries after its features its offset and each limit the settings
/// read from a column.
#[test]
fn a_row_carries_one_value_a_column_setting() {
    for offset in [false, true] {
        for left_column in [false, true] {
            for right_column in [false, true] {
                let c = TobitCfg {
                    offset,
                    left_column,
                    right_column,
                    left: (!left_column).then_some(0.0),
                    ..cfg(2, None, None)
                };
                let want = [offset, left_column, right_column]
                    .iter()
                    .filter(|&&b| b)
                    .count();
                assert_eq!(
                    c.row_extras(),
                    want,
                    "{offset} {left_column} {right_column}"
                );
            }
        }
    }
}

/// The start's buffer must hold `max(2(k + 2), 16)` rows a target: a cap one
/// byte short of them is refused, and names the bytes needed.
#[test]
fn the_cap_holds_the_rows_the_first_doubling_needs() {
    for (k, first) in [(2usize, 16u64), (10, 24)] {
        let at = |cap: u64| TobitCfg {
            n_targets: 2,
            max_state_bytes: Some(cap),
            ..cfg(k, Some(0.0), None)
        };
        let fixed = at(1 << 20).fixed_bytes().unwrap();
        // A row of `k` features, its `t`, censoring and weight, a target.
        let need = fixed + 8 * (k as u64 + 3) * 2 * first;
        assert_eq!(u64::from(at(need).room_rows()), first, "k {k}");
        at(need).validate().unwrap();
        let e = at(need - 1).validate().unwrap_err();
        assert!(e.contains(&format!("room for {first} rows")), "{e}");
        assert!(e.contains(&need.to_string()), "{e}");
    }
}
