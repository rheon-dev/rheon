//! The gamma functions' internal edges: the expansion's coefficients, its
//! domain's two edges, the logarithm helper's two forms and the root
//! finder's bracketing.

use super::gamma::{bisect, log1pmx, temme_pq};

/// The distance of `got` from `want` in units of `want`'s last place.
fn ulps(got: f64, want: f64) -> f64 {
    if got == want {
        return 0.0;
    }
    let ulp = (want.abs().next_up() - want.abs()).max(f64::MIN_POSITIVE * f64::EPSILON);
    (got - want).abs() / ulp
}

/// `ln(1 + t) − t` at 50 digits (mpmath), `(t, value)`.
const LOG1PMX: [(f64, f64); 24] = [
    (-0.499, -0.192_149_177_897_272_25),
    (-0.4, -0.110_825_623_765_990_7),
    (-0.25, -0.037_682_072_451_780_93),
    (-0.1, -0.005_360_515_657_826_302),
    (-0.01, -0.000_050_335_853_501_441_19),
    (-0.0001, -5.000_333_358_335_334e-9),
    (0.0001, -4.999_666_691_664_667e-9),
    (0.01, -0.000_049_669_146_831_917_15),
    (0.1, -0.004_689_820_195_675_14),
    (0.25, -0.026_856_448_685_790_244),
    (0.4, -0.063_527_763_378_787_08),
    (0.499, -0.094_201_780_879_539_35),
    (0.3333333333333333, -0.045_651_260_881_552_4),
    (-0.45, -0.147_837_000_755_620_46),
    (-0.17616723516683763, -0.017_620_489_803_601_822),
    (-0.3491508260754981, -0.080_326_521_220_600_1),
    (0.15093447303985374, -0.010_360_275_381_304_558),
    (-0.42756371333245724, -0.130_290_126_078_12),
    (0.0358820043066892, -0.000_628_762_412_841_669_9),
    (-0.13431108308741446, -0.009_918_570_212_396_657),
    (-0.4420010752252932, -0.141_397_168_304_438_2),
    (0.007435733189420257, -0.000_027_508_782_883_377_35),
    (-0.4625043415580151, -0.158_330_254_772_163_2),
    (-0.06635431633761413, -0.002_303_950_069_019_489_3),
];

/// `ln(1 + t) − t` is held to its true value to the last bit or two over
/// `|t| < ½`, each step of its series counted: a series stopped a term early
/// (a looser stopping test) is several ulps off.
#[test]
fn log1pmx_is_the_logarithm_less_its_argument() {
    for (t, want) in LOG1PMX {
        let got = log1pmx(t);
        assert!(ulps(got, want) <= 1.0, "t {t}: {got:e} vs {want:e}");
    }
}

/// From `|t| = ½` it is `ln(1 + t) − t` as written, to the bit; and a NaN
/// is NaN.
#[test]
fn log1pmx_past_a_half_is_the_logarithm_as_written() {
    for t in [
        0.5,
        -0.5,
        0.7,
        -0.7,
        0.93,
        3.0,
        -0.9,
        12.5,
        1e6,
        0.6180339887498949,
    ] {
        assert_eq!(
            log1pmx(t).to_bits(),
            (libm::log1p(t) - t).to_bits(),
            "t = {t}"
        );
    }
    assert!(log1pmx(f64::NAN).is_nan());
}

/// `Q(a, x)` for `a = 30000` at `η = 0.21` and `P` at `η = −0.21`, 60-digit
/// mpmath, `(a, x, the smaller tail)`. Where `y = a η²/2 = 661`, the
/// expansion's own rounding is 738 and 407 ulps; a coefficient of the
/// fifth, seventh or eighth power of `η` with its sign changed moves them
/// by 80,000 to 150 million, and `c₁`'s fourth by 600,000.
const TEMME_EDGE: [(f64, f64, f64); 2] = [
    (30000.0, 36748.504384195476, 5.298005317465001e-290),
    (30000.0, 24133.063739440437, 6.094729433966105e-290),
];

#[test]
fn the_expansion_keeps_its_coefficients_at_the_edge_of_its_domain() {
    for (a, x, want) in TEMME_EDGE {
        let (p, q) = temme_pq(a, x);
        let got = if x < a { p } else { q };
        let y = a * (x / a - 1.0 - libm::log(x / a));
        assert!(
            ulps(got, want) <= 8.0 + 2.0 * y,
            "a {a} x {x}: {got:e} vs {want:e} ({} ulps)",
            ulps(got, want)
        );
    }
}

/// `|η| = 0.3` exactly is in the expansion's domain (its tails underflow
/// there, to 0 and 1), and the last of its four terms in `1/a` is read
/// against `ε/2` of the sum: at `a = 20,000` it is `2.4ε` of it, over, and
/// at `a = 30,000` `0.7ε`, under.
#[test]
fn the_expansion_reads_its_two_edges() {
    // x = 21876.584588008085 is the double whose η is 0.3 to the bit.
    let (p, q) = temme_pq(30000.0, 21876.584588008085);
    assert_eq!((p, q), (0.0, 1.0));
    assert!(temme_pq(20_000.0, 20_000.0).0.is_nan());
    assert!(!temme_pq(30_000.0, 30_000.0).0.is_nan());
}

/// The bracket's next point: the midpoint where it spans a factor of 2 or
/// less, the geometric mean beyond it, a step of a factor of 2 from the
/// iterate where an end is open.
#[test]
fn the_next_point_is_the_midpoint_or_the_geometric_mean() {
    assert_eq!(bisect(1.0, 2.0, 1.2), 1.5, "a factor of exactly 2");
    assert_eq!(bisect(1.0, 1.5, 1.2), 1.25);
    assert_eq!(bisect(1.0, 100.0, 5.0), 10.0);
    assert_eq!(bisect(1.0, 2.5, 1.2), 2.5f64.sqrt(), "past 2, past 2 + lo");
    // `2 lo` and not `2 / lo` or `2 + lo`: 7 is under 8 and over 6.
    assert_eq!(bisect(4.0, 7.0, 5.0), 5.5);
    assert_eq!(bisect(4.0, 9.0, 5.0), 6.0);
    assert_eq!(bisect(0.0, 3.0, 1.0), 0.5, "an open end at 0 halves x");
    assert_eq!(
        bisect(2.0, f64::INFINITY, 3.0),
        6.0,
        "an open end doubles x"
    );
    // The geometric mean is `√(lo hi)` to the bit, not `lo √(hi/lo)`.
    for (lo, hi) in [
        (7.873971570789526, 112.73800002146892),
        (8.521885935278828, 194.55075758829508),
        (9.112847118503351, 32.489671024617266),
        (1.2290127489411473, 34.45372240157656),
    ] {
        assert_eq!(bisect(lo, hi, lo).to_bits(), (lo * hi).sqrt().to_bits());
    }
    // Where `lo hi` overflows or underflows, `lo √(hi/lo)`: inside the bracket.
    for (lo, hi, want) in [(1e160, 1e170, 1e165), (1e-170, 1e-160, 1e-165)] {
        let g = bisect(lo, hi, lo);
        assert!((g / want - 1.0).abs() < 1e-14 && g > lo && g < hi, "{g:e}");
    }
}

/// `ln(1 + u) − u` from its series below `|u| = 10⁻³` and the incomplete
/// gamma function's helper above it, each to a few ulps of the 50-digit
/// value.
#[test]
fn ln_1p_minus_u_is_the_logarithm_less_its_argument_on_both_sides_of_its_switch() {
    for (u, want) in LOG1PMX {
        let got = super::ln_1p_minus_u(u);
        assert!(ulps(got, want) <= 3.0, "u {u}: {got:e} vs {want:e}");
    }
    // The series at the switch's near side and the other form at its far
    // side agree where they meet: `ln(1 + u) − u` at `u = ±1e-3`.
    for u in [0.00099999, -0.00099999, 0.001, -0.001] {
        let want = log1pmx(u);
        assert!(ulps(super::ln_1p_minus_u(u), want) <= 4.0, "u {u}");
    }
    assert_eq!(super::ln_1p_minus_u(0.0), 0.0);
}

/// At `x = a` the upper tail is `½ + r`, rounded once, on the grid of a
/// number under ½ (2⁻⁵⁴), and the lower is its complement: not the lower
/// rounded on the grid of a number over ½ and the upper its complement,
/// which has no odd multiple of 2⁻⁵⁴.
#[test]
fn at_x_equal_a_the_upper_tail_is_rounded_once_and_the_lower_is_its_complement() {
    for a in [1e5, 1e6, 12_345_678.0] {
        let (p, q) = temme_pq(a, a);
        assert_eq!(p, 1.0 - q, "a {a}");
        assert_eq!((q * 2f64.powi(54)) % 2.0, 1.0, "a {a}: {q}");
    }
}
