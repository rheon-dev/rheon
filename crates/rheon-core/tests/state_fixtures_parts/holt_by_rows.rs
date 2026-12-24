//! The forms of `holt`'s trend weight (schema 76): a span of clock, above 0,
//! and a count by rows a release before kept, held below 0 until the target
//! learns a row. Each case that holds one holds it for every target, and no
//! other case does.

use super::*;

#[test]
fn a_holts_trend_weight_is_written_on_the_clock_and_by_rows() {
    if regenerating() {
        return;
    }
    let mut seen = [0, 0];
    for f in frozen::ALL.iter().filter(|f| f.variant == "Holt") {
        let v = rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap();
        let read = |field: &str| at(&v, &["model", "Holt", field]).cloned();
        let numbers = |v: &rmpv::Value| -> Vec<f64> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        };
        let warm = numbers(&read("w_trend").unwrap());
        let fixed: Vec<f64> = read("gain_w").map_or(Vec::new(), |g| {
            g.as_array()
                .unwrap()
                .iter()
                .map(|pair| numbers(pair)[1])
                .collect()
        });
        let by_rows = f.name.ends_with("slopes_by_rows");
        let of = if fixed.is_empty() { &warm } else { &fixed };
        assert!(
            of.iter().all(|w| (*w < 0.0) == by_rows),
            "{}: {of:?}",
            f.name
        );
        if by_rows {
            seen[usize::from(!fixed.is_empty())] += 1;
        }
    }
    assert_eq!(seen, [1, 1], "a warm start's and a fixed one's");
}
