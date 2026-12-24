//! The conjugate-mixture empirical Bernstein boundary and the two
//! functions it reads, the gamma prefactor and the log of the lower
//! incomplete gamma, against mpmath at fifty digits.
//!
//! The boundary's definition is Howard, Ramdas, McAuliffe and Sekhon's
//! (2021) gamma-exponential mixture with scale 1: with `ρ = v_opt /
//! (2 L + ln(1 + 2 L))`, `L = ln(1/α)`, `a = v + ρ`, `x = s + a`,
//!
//! ```text
//! ln M(s, v) = ρ ln ρ − ln Γ(ρ) − ln P(ρ, ρ) + ln Γ(a) + ln P(a, x) − a ln x + x − ρ
//! ```
//!
//! and the bound at `v` is the `s` where `ln M(s, v) = ln(1/α_side)`. The
//! numbers below are mpmath's `gammainc` and `loggamma` of that expression,
//! bisected to 170 steps.

use super::*;

const EPS: f64 = f64::EPSILON;

fn near(got: f64, want: f64, tol: f64, at: impl std::fmt::Debug) {
    assert!(
        (got - want).abs() <= tol,
        "{at:?}: {got:.17e} vs {want:.17e}"
    );
}

/// From `a = 20` up the prefactor `−x + a ln x − ln Γ(a)` is Stirling's
/// form, whose terms of size `a ln a` never form: to the last bits at
/// `x = a`, where every term of the series counts (its fifth is 15 ulps of
/// the value at `a = 20`), and relative to the value away from it.
#[test]
fn the_gamma_prefactor_is_mpmaths_on_both_sides_of_twenty() {
    const AT_A: &[(f64, f64, f64)] = &[
        (20.0, 20.0, 0.574_761_283_880_325_8),
        (20.0, 21.0, 0.550_564_567_268_965_9),
        (20.0, 19.5, 0.568_405_124_194_528_3),
        (20.0, 25.0, 0.037_632_310_164_520_95),
        (100.0, 100.0, 1.382_813_229_233_738),
        (100.0, 101.0, 1.377_846_314_550_546_3),
        // Below 20 the direct form, `ln Γ` by its recurrence.
        (5.0, 7.0, -0.448_503_085_071_379_1),
        (0.5, 3.0, -3.023_058_798_590_645_2),
        (19.0, 19.0, 0.548_895_396_129_315_2),
    ];
    for &(a, x, want) in AT_A {
        let tol = if a >= 20.0 { 8.0 * EPS } else { 1e-13 };
        near(ln_gamma_prefactor(a, x), want, tol, (a, x));
    }
    near(
        ln_gamma_prefactor(25.0, 30.0),
        0.245_205_143_441_565_2,
        16.0 * EPS,
        (25.0, 30.0),
    );
    near(
        ln_gamma_prefactor(20.0, 10.0),
        -3.288_182_327_318_580_4,
        1e-14,
        (20.0, 10.0),
    );
    // Far under `a`, where `(x − a)/a` rounds to −1, `ln(1 + u) − u` has no
    // value: the direct form there.
    near(
        ln_gamma_prefactor(20.0, 1e-30),
        -1_420.890_939_983_627,
        1e-12,
        (20.0, 1e-30),
    );
}

/// `ln P(a, x)`, by the series below `x = a + 1` and the log of `P` above,
/// and `−∞` where `P` is 0, NaN outside `a > 0`.
#[test]
fn the_log_of_the_lower_incomplete_gamma_is_mpmaths() {
    const ROWS: &[(f64, f64, f64)] = &[
        (0.126_005_609_8, 0.126_005_609_8, -0.214_335_687_183_324_37),
        (2.0, 1.5, -0.816_050_453_120_104_4),
        (30.0, 25.0, -1.703_177_787_935_834_2),
        (150.0, 1e-6, -2_677.346_690_537_442_3),
        (63.0, 63.5, -0.612_973_322_661_261_5),
        (2.0, 5.0, -0.041_267_595_863_406_31),
        (0.5, 40.0, -3.744_097_384_202_899e-19),
        (0.5, 1.0, -0.171_143_315_241_040_96),
        (1000.0, 990.0, -0.968_844_350_299_750_6),
    ];
    for &(a, x, want) in ROWS {
        // The series' prefactor −x + a ln x − ln Γ(a) cancels to the last
        // bits of a ln a: 7·10⁻¹³ at a = 1000.
        let tol = if a > 100.0 { 2e-12 } else { 1e-13 } * want.abs().max(1.0);
        near(ln_gammainc(a, x), want, tol, (a, x));
    }
    for x in [0.0, -1.0] {
        assert_eq!(ln_gammainc(2.0, x), f64::NEG_INFINITY, "{x}");
    }
    // `P(0, x) = 1` is the incomplete gamma's limit, and this is no log of
    // it: a shape of 0 is outside the domain.
    assert!(ln_gammainc(0.0, 2.0).is_nan());
    assert!(ln_gammainc(-1.0, 0.5).is_nan());
}

/// Where the series has not met its stop test within its cap of terms, the
/// answer is NaN: at `a = x = 10¹²` it would need some nine million.
#[test]
fn a_series_that_has_not_converged_in_its_cap_is_not_a_number() {
    assert!(ln_gammainc(1e12, 1e12).is_nan());
}

/// The bound at `v` for `v_opt` and two-sided `α` (each side at `α/2`), to
/// the bisection's own `10⁻¹²` of `max(b, 1)`, at shapes on both sides of
/// Stirling's switch at 20.
#[test]
fn the_bound_is_mpmaths_boundary() {
    const ROWS: &[(f64, f64, f64, f64)] = &[
        (0.0, 1.0, 0.05, 3.912_017_732_043_633_7),
        (0.5, 1.0, 0.05, 6.078_777_566_772_291),
        (3.0, 1.0, 0.05, 9.977_043_313_820_218),
        (30.0, 1.0, 0.05, 24.683_120_881_595_8),
        (1000.0, 1.0, 0.05, 135.345_487_665_822_45),
        (0.0, 500.0, 0.05, 21.628_669_943_118_764),
        (20.0, 500.0, 0.05, 25.109_548_099_477_534),
        (400.0, 500.0, 0.05, 63.798_171_906_391_5),
        (100.0, 100.0, 1e-6, 67.874_712_989_337_16),
        (5.0, 20.0, 0.5, 6.177_530_261_288_754),
        (0.0, 1.0, 0.999, 11.834_599_978_837_178),
        (2.0, 1000.0, 1e-12, 52.976_028_497_697_41),
    ];
    for &(v, v_opt, alpha, want) in ROWS {
        let got = cm_eb_bound(v, v_opt, alpha);
        near(got, want, 2e-12 * want.max(1.0), (v, v_opt, alpha));
    }
}

/// A boundary beyond the first bracket `max(v, 1)` is found by doubling it:
/// at `v = 1`, `v_opt = 10⁶` it is some `950`, ten doublings past 1.
#[test]
fn the_bracket_doubles_until_it_holds_the_bound() {
    let got = cm_eb_bound(1.0, 1e6, 1e-6);
    let c = CmEbConst::new(1e6, 1e-6).unwrap();
    assert!(got > 900.0 && got < 1000.0, "{got}");
    assert!(c.log_supermg(got, 1.0) - libm::log(2e6) < 1e-6);
    assert!(libm::log(2e6) - c.log_supermg(got, 1.0) < 1e-6);
}

/// The bisection stops at its relative width, in the thirty to fifty steps
/// that halving down to `10⁻¹²` of the bound takes, not at its cap of 200.
#[test]
fn the_bisection_stops_at_its_width() {
    use gamma::costs;
    for (v, v_opt) in [(0.0, 1.0), (1000.0, 1.0), (0.0, 500.0), (100.0, 100.0)] {
        costs::take_steps();
        let b = cm_eb_bound(v, v_opt, 0.05);
        let steps = costs::take_steps();
        assert!(
            b > 0.0 && (30..=50).contains(&steps),
            "{v} {v_opt}: {steps}"
        );
    }
}

/// A variance that is not finite or negative, a level outside `(0, 1)`, and
/// a `v_opt` that is not positive have no bound.
#[test]
fn outside_the_domain_the_bound_is_not_a_number() {
    let c = CmEbConst::new(1.0, 0.05).unwrap();
    for v in [-0.05, -1.0, f64::INFINITY, f64::NAN] {
        assert!(c.bound(v, 0.025).is_nan(), "v = {v}");
    }
    for side in [0.0, 1.0, -0.5, 1.5, f64::NAN] {
        assert!(c.bound(1.0, side).is_nan(), "side = {side}");
    }
    for (v_opt, alpha) in [(0.0, 0.05), (-1.0, 0.05), (1.0, 0.0), (1.0, 1.0)] {
        assert!(cm_eb_bound(1.0, v_opt, alpha).is_nan(), "{v_opt} {alpha}");
        let mut st = CmEbState::default();
        let (lo, hi) = cm_eb_chunk(&[0.5, 0.6], v_opt, alpha, true, &mut st);
        assert!(lo.len() == 2 && hi.len() == 2 && lo[0].is_nan() && hi[1].is_nan());
    }
}

/// The confidence sequence over 80 observations in `[0, 1]`, one of them not
/// a number: `V_t = Σ (r_i − μ_{i−1})²` with `μ_0 = ½`, the interval
/// `μ_t ∓ b(V_t)/t` clipped to `[0, 1]`, intersected with the earlier ones or
/// not, each number mpmath's.
#[test]
fn the_sequence_is_mpmaths_recursion() {
    let base = [0.5, 0.55, 0.45, 0.6, 0.4];
    let mut rs: Vec<f64> = (0..60).map(|i| base[i % 5]).collect();
    rs.push(f64::NAN);
    rs.extend([0.9; 20]);
    // (row, running intersection, its lower and upper, the plain ones)
    const ROWS: &[(usize, f64, f64, f64, f64)] = &[
        (0, 0.0, 1.0, 0.0, 1.0),
        (
            9,
            0.307_545_239_755_812_4,
            0.692_454_760_244_187_6,
            0.307_545_239_755_812_4,
            0.692_454_760_244_187_6,
        ),
        (
            29,
            0.429_332_390_065_780_2,
            0.572_438_901_624_030_3,
            0.427_561_098_375_969_75,
            0.572_438_901_624_030_3,
        ),
        (
            59,
            0.459_884_636_929_619_05,
            0.541_441_835_264_331_3,
            0.458_558_164_735_668_7,
            0.541_441_835_264_331_3,
        ),
        (
            61,
            0.461_127_428_199_393_4,
            0.541_441_835_264_331_3,
            0.461_127_428_199_393_4,
            0.551_987_325_898_967_2,
        ),
        (
            70,
            0.495_248_681_933_276_4,
            0.541_441_835_264_331_3,
            0.495_248_681_933_276_4,
            0.619_037_032_352_437_9,
        ),
        (
            80,
            0.533_952_752_085_784_8,
            0.541_441_835_264_331_3,
            0.533_952_752_085_784_8,
            0.666_047_247_914_215_2,
        ),
    ];
    let mut st = CmEbState::default();
    let (lo_i, hi_i) = cm_eb_chunk(&rs, 1.0, 0.5, true, &mut st);
    let mut plain = CmEbState::default();
    let (lo_p, hi_p) = cm_eb_chunk(&rs, 1.0, 0.5, false, &mut plain);
    assert!(lo_i.len() == 81 && hi_i.len() == 81 && lo_p.len() == 81 && hi_p.len() == 81);
    for &(k, li, ui, lp, up) in ROWS {
        near(lo_i[k], li, 1e-11, ("lo ∩", k));
        near(hi_i[k], ui, 1e-11, ("hi ∩", k));
        near(lo_p[k], lp, 1e-11, ("lo", k));
        near(hi_p[k], up, 1e-11, ("hi", k));
    }
    assert!(lo_i[60].is_nan() && hi_i[60].is_nan() && lo_p[60].is_nan() && hi_p[60].is_nan());
    // The row that is not a number moved nothing.
    assert_eq!(st.t, 80);
    near(st.v, 2.755_801_098_550_03, 1e-12, "V");
    near(st.mu_prev, st.s / 80.0, 0.0, "mu");
}
