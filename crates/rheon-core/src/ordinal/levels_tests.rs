use super::*;

/// The rule as the docs state it: a binomial of `w` of the weight `total`,
/// with squares `w2`, has the counts `m = w W/w2` and `M − m` of the
/// `M = W²/w2`, each above a half, and `1/(m − ½) + 1/(M − m − ½) ≤ cut²`.
fn binomial(w: f64, total: f64, w2: f64, cut: f64) -> bool {
    let m = w * total / w2;
    let rest = total * total / w2 - m;
    m > 0.5 && rest > 0.5 && 1.0 / (m - 0.5) + 1.0 / (rest - 0.5) <= cut * cut
}

/// Every class's own binomial and every threshold's cumulative one.
fn placed_by_the_rule(class_w: &[f64], w2: f64, cut: f64) -> bool {
    let total: f64 = class_w.iter().sum();
    if !(total > 0.0 && total.is_finite() && w2 > 0.0) {
        return false;
    }
    let classes = class_w.iter().all(|&w| binomial(w, total, w2, cut));
    let cumulative =
        (1..class_w.len()).all(|j| binomial(class_w[..j].iter().sum(), total, w2, cut));
    classes && cumulative
}

/// Against the rule over many weights, counts and limits, on both sides.
#[test]
fn the_levels_are_placed_by_each_class_and_each_cumulative_share() {
    let mut s = 3u64;
    let mut next = move |n: u64| {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 33) % n
    };
    let (mut yes, mut no) = (0, 0);
    for _ in 0..20_000 {
        let nc = 2 + next(4) as usize;
        let class_w: Vec<f64> = (0..nc)
            .map(|_| next(5) as f64 * [0.25, 1.0, 4.0][next(3) as usize])
            .collect();
        let w2 = (1 + next(40)) as f64 * 0.25;
        let cut = (1 + next(24)) as f64 * 0.125;
        let want = placed_by_the_rule(&class_w, w2, cut);
        assert_eq!(
            levels_placed(&class_w, w2, cut),
            want,
            "{class_w:?} {w2} {cut}"
        );
        if want {
            yes += 1;
        } else {
            no += 1;
        }
    }
    assert!(yes > 500 && no > 500, "{yes} {no}");
}

/// At the limit the levels are placed, and one bit past it they are not:
/// two classes of 2.5 counts each have a variance of `1/2 + 1/2`.
#[test]
fn a_variance_at_the_limit_places_the_levels() {
    assert!(levels_placed(&[1.0, 1.0], 0.8, 1.0));
    assert!(!levels_placed(&[1.0, 1.0], 0.8, 1.0 - 1e-12));
}

/// A count of exactly half is no count, whatever the limit; nor is a weight
/// that is not one, or no weight at all.
#[test]
fn a_share_without_counts_is_not_placed() {
    // `m = w W / w2 = 0.5` for the first class: 1 of 4 at squares of 8.
    assert!(!levels_placed(&[1.0, 3.0], 8.0, f64::INFINITY));
    // And for the rest of the weight, of the second class.
    assert!(!levels_placed(&[3.0, 1.0], 8.0, f64::INFINITY));
    // Above a half on both sides, any limit places them.
    assert!(levels_placed(&[1.0, 3.0], 4.0, f64::INFINITY));
    assert!(!levels_placed(&[0.0, 3.0], 1.0, f64::INFINITY));
    assert!(!levels_placed(&[0.0, 0.0], 1.0, f64::INFINITY));
    assert!(!levels_placed(&[1.0, 3.0], 0.0, f64::INFINITY));
    assert!(!levels_placed(&[f64::INFINITY, 1.0], 1.0, f64::INFINITY));
}

/// Each class's own binomial reads both its counts: a middle class fails on
/// the term of the rest of the weight while every threshold passes, and a
/// class of half a count is not placed even where the limit is none.
#[test]
fn a_middle_class_is_judged_on_both_its_counts() {
    // Counts 40, 20, 40 of 100: the middle's `1/19.5 + 1/79.5 = 0.06386`,
    // over `0.0638`; each threshold's `1/39.5 + 1/59.5 = 0.042`.
    let cut = 0.0638_f64.sqrt();
    assert!(!levels_placed(&[4.0, 2.0, 4.0], 1.0, cut));
    assert!(levels_placed(&[4.0, 2.0, 4.0], 1.0, 0.0639_f64.sqrt()));
    // Counts 1.5, 0.5, 2: the middle class has half a count.
    assert!(!levels_placed(&[3.0, 1.0, 4.0], 16.0, f64::INFINITY));
}
