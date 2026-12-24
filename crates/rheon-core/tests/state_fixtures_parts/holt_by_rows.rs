//! The forms of `holt`'s trend weight (schema 76): a span of clock, above 0,
//! and a count by rows a release before kept, held below 0 until the target
//! learns a row: the warm start's the count itself, a fixed form's minus the
//! share of a settled clock it stands for, 1 under a known start and less
//! under a heuristic one fitted a few half-lives ago. Each case that holds one
//! holds it for every target, and no other case does.

use super::*;

#[test]
fn a_holts_trend_weight_is_written_on_the_clock_and_by_rows() {
    if regenerating() {
        return;
    }
    let mut seen = [0; 3];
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
            let of_a_clock = |share: std::ops::Range<f64>| of.iter().all(|w| share.contains(&-w));
            seen[if fixed.is_empty() {
                0
            } else if of_a_clock(1.0..1.0f64.next_up()) {
                1
            } else {
                assert!(of_a_clock(0.1..0.9), "{}: {of:?}", f.name);
                2
            }] += 1;
        }
    }
    assert_eq!(seen, [1, 1, 1], "warm, known, and a young heuristic");
}
