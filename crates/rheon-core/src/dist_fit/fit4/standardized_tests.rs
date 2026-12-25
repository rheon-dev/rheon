//! The standardized third and fourth moments, `S = c₃/c₂^{3/2}` and `R =
//! c₄/c₂²`, that the shape's score test reads, against their definition over
//! the weighted sample.

use super::*;

/// The weighted `(c₂, S, R)` of `(value, weight)` pairs, as the definition
/// has them.
fn defined(points: &[(f64, f64)]) -> (f64, f64, f64) {
    let w: f64 = points.iter().map(|p| p.1).sum();
    let mean = points.iter().map(|p| p.0 * p.1).sum::<f64>() / w;
    let central = |k: i32| {
        points
            .iter()
            .map(|p| p.1 * (p.0 - mean).powi(k))
            .sum::<f64>()
            / w
    };
    let c2 = central(2);
    (c2, central(3) / c2.powf(1.5), central(4) / (c2 * c2))
}

/// The accumulator holding `points`, and their moments.
fn taken(points: &[(f64, f64)]) -> (EwDiag, f64, f64) {
    let mut m = EwDiag::new(1);
    for &(y, w) in points {
        m.update_one(y, 1.0, w);
    }
    let (_, s3, s4) = defined(points);
    (m, s3, s4)
}

fn close(got: f64, want: f64) -> bool {
    (got - want).abs() <= 1e-11 * want.abs().max(1.0)
}

/// A skewed, heavy sample of uneven weights: no term of the update is zero.
const SAMPLE: [(f64, f64); 5] = [(0.0, 1.0), (1.0, 2.0), (1.5, 0.5), (6.0, 1.5), (-0.5, 1.0)];

#[test]
fn one_row_moves_the_moments_to_those_of_the_sample_with_it() {
    let (m, s3, s4) = taken(&SAMPLE);
    // A row above the mean and one below, at unlike weights and decays.
    for &(x, lam, w) in &[(7.5, 0.7, 1.3), (-4.0, 0.9, 2.5), (0.25, 0.4, 0.1)] {
        let mut all: Vec<(f64, f64)> = SAMPLE.iter().map(|&(y, om)| (y, lam * om)).collect();
        all.push((x, w));
        let (_, want3, want4) = defined(&all);
        let (got3, got4) = standardized_after(s3, s4, &m, x, lam, w);
        assert!(close(got3, want3), "S at {x}: {got3} != {want3}");
        assert!(close(got4, want4), "R at {x}: {got4} != {want4}");
    }
}

/// After a gap of hundreds of half-lives the old rows are worth a share `a` of
/// the whole below `2^-682`, where the variance ratio `q = c₂/c₂'`, about
/// `1/a`, has a `q^{3/2}` past the largest double while the moments themselves,
/// about `1/√a` and `1/a`, are not. Factoring `a` out of the sums of the
/// definition, with `b = w/(λW + w)`, the old sample's central moments `mₖ`
/// and the row's distance `d` from its mean:
/// `S = (m₃ − 3bd c₂ − b³d³ + ba²d³)/(√a (c₂ + bd²)^{3/2})`,
/// `R = (m₄ − 4bd m₃ + 6b²d²c₂ + b⁴d⁴ + ba³d⁴)/(a (c₂ + bd²)²)`.
#[test]
fn a_long_gap_leaves_the_large_moments_the_definition_has() {
    let (m, s3, s4) = taken(&SAMPLE);
    let (c2, ..) = defined(&SAMPLE);
    let weight: f64 = SAMPLE.iter().map(|p| p.1).sum();
    let mean = SAMPLE.iter().map(|p| p.0 * p.1).sum::<f64>() / weight;
    let (m3, m4) = (s3 * c2.powf(1.5), s4 * c2 * c2);
    for &(x, lam, w) in &[(7.5, 2f64.powi(-700), 1.0), (-4.0, 2f64.powi(-900), 1.7)] {
        let a = lam * weight / (lam * weight + w);
        let b = w / (lam * weight + w);
        let d = x - mean;
        let spread = c2 + b * d * d;
        let want3 = (m3 - 3.0 * b * d * c2 - (b * d).powi(3) + b * a * a * d.powi(3))
            / (a.sqrt() * spread.powf(1.5));
        let want4 = (m4 - 4.0 * b * d * m3
            + 6.0 * b * b * d * d * c2
            + (b * d).powi(4)
            + b * a.powi(3) * d.powi(4))
            / (a * spread * spread);
        assert!(want3.is_finite() && want4.is_finite() && want4 > 1e200);
        let (got3, got4) = standardized_after(s3, s4, &m, x, lam, w);
        assert!(close(got3 / want3, 1.0), "S at {x}: {got3} != {want3}");
        assert!(close(got4 / want4, 1.0), "R at {x}: {got4} != {want4}");
    }
}

/// Where one of the two is past the largest double and the other is not,
/// neither is kept: the state is never left holding one that is not finite.
#[test]
fn a_fourth_moment_no_double_holds_starts_both_again() {
    let (m, ..) = taken(&SAMPLE);
    // The third is about `s3 q^{1/2}`, the fourth `s4 q`, with `q` near
    // `2^500`: the first about `1e177`, the second past `1e308`.
    let got = standardized_after(1e102, 1e205, &m, 7.5, 2f64.powi(-500), 1.0);
    assert_eq!(got, (0.0, 0.0));
}

/// A third moment near the largest double, which no sample's is (its fourth
/// would be past a double) but which a saved state can hold. The sum the
/// update forms first overflows where the moments themselves do not; the
/// result is still the definition's, whose leading terms are `a s₃ q^{3/2}`
/// and `−4abd s₃ c₂^{3/2}/c₂'²`, everything else 1e290 times smaller.
#[test]
fn a_third_moment_near_the_largest_double_is_not_lost() {
    let (m, ..) = taken(&SAMPLE);
    let (c2, ..) = defined(&SAMPLE);
    let weight: f64 = SAMPLE.iter().map(|p| p.1).sum();
    let mean = SAMPLE.iter().map(|p| p.0 * p.1).sum::<f64>() / weight;
    let (s3, x, w) = (1e308, 1000.0, weight);
    let (a, b, d) = (0.5, 0.5, x - mean);
    let after = a * c2 + a * b * d * d;
    let q = c2 / after;
    let want3 = a * s3 * q * q.sqrt();
    let want4 = -4.0 * a * b * d * (s3 * (c2.powf(1.5) / (after * after)));
    assert!(want3.is_finite() && want4.is_finite() && want4.abs() > 1e290);
    let (got3, got4) = standardized_after(s3, 1.0, &m, x, 1.0, w);
    assert!(close(got3 / want3, 1.0), "S: {got3} != {want3}");
    assert!(close(got4 / want4, 1.0), "R: {got4} != {want4}");
}

/// The same overflow with the decay at 1, where the two shares are alike,
/// `a = 5/9` and `b = 4/9`, rather than `b = 1`: the sample's values at
/// 1e-5 of their size, a saved third moment of 1.7e308, a fourth of 1, and a
/// row at 1e100. Here `q` is about 1e-209 and `r` about 4.05, so every factor
/// of the second sums that is not beside `q` shows in the result.
///
/// The expected values are the definition of the two moments after the row,
/// with `m₃ = s₃ c₂^{3/2}`, `m₄ = s₄ c₂²` and `d` the row's distance from
/// the mean,
/// `c₂' = a c₂ + ab d²`,
/// `c₃' = a m₃ − 3ab d c₂ + ab(a² − b²) d³`,
/// `c₄' = a m₄ − 4ab d m₃ + 6ab² d² c₂ + ab(a³ + b³) d⁴`,
/// `S = c₃'/c₂'^{3/2}` and `R = c₄'/c₂'²`, computed from these doubles in
/// Python: the sample's sums, `a`, `b` and `d` in exact `fractions`, the
/// rest in `decimal` at 60 digits.
#[test]
fn a_large_third_moment_at_even_shares_keeps_every_term() {
    let points = SAMPLE.map(|(y, w)| (y * 1e-5, w));
    let (m, ..) = taken(&points);
    let weight: f64 = SAMPLE.iter().map(|p| p.1).sum();
    let (got3, got4) = standardized_after(1.7e308, 1.0, &m, 1e100, 1.0, 0.8 * weight);
    let (want3, want4) = (0.223_618_243_794_679_68, 1.049_959_049_388_560_5);
    assert!(close(got3, want3), "S: {got3} != {want3}");
    assert!(close(got4, want4), "R: {got4} != {want4}");
}

#[test]
fn restored_moments_that_are_not_finite_begin_again_and_others_stay() {
    let again = |s3: f64, s4: f64| {
        let mut f = Fit4::new();
        f.set_standardized(s3, s4);
        f.begin_overflowed_again();
        (f.s3, f.s4)
    };
    assert_eq!(again(1.5, 7.0), (1.5, 7.0));
    assert_eq!(again(f64::INFINITY, 7.0), (0.0, 0.0));
    assert_eq!(again(1.5, f64::NAN), (0.0, 0.0));
    assert_eq!(again(f64::NEG_INFINITY, f64::INFINITY), (0.0, 0.0));
}
