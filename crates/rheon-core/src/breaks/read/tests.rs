//! The breaks' reads under a horizon (`breaks/read.rs`): each tail against a
//! second route to the same number, and, where a value cannot tell which route
//! formed it, the counts of Halley steps, of general reads and of the `t`
//! tail's route (a broken fast path with an exact fallback gives the same
//! numbers).

use super::*;
use crate::special::{chi2_sf, f_sf, ln_gamma, ln_gamma_p};

fn close(got: f64, want: f64, tol: f64) -> bool {
    got == want || (got - want).abs() <= tol * want.abs()
}

/// `ln` of the `chi2(k)` density.
fn ln_density(k: usize, x: f64) -> f64 {
    let a = 0.5 * k as f64;
    (a - 1.0) * x.ln() - 0.5 * x - a * std::f64::consts::LN_2 - ln_gamma(a)
}

const KS: [usize; 9] = [3, 4, 5, 6, 9, 10, 21, 40, 101];

/// `chi2(k)`'s closed-form tails give `ln Q` and `ln P` as the incomplete
/// gamma function does, and their derivatives are the density over the tail.
#[test]
fn the_chi2_logs_are_the_incomplete_gamma_functions_and_their_slopes_its_density() {
    for k in KS.into_iter().chain([1, 2]) {
        let a = 0.5 * k as f64;
        for share in [0.05, 0.3, 0.8, 1.0, 1.4, 2.5, 4.0] {
            let x = share * k as f64;
            // `ln Q`'s closed form is read for `k ≥ 3` alone.
            if k >= 3 {
                let (lq, dq) = chi2_ln_q(k, x).unwrap();
                let want = chi2_sf(x, k as f64).ln();
                assert!(
                    (lq - want).abs() <= 1e-12 * want.abs().max(1.0),
                    "{k} {x}: {lq} against {want}"
                );
                let slope = -(ln_density(k, x) - lq).exp();
                assert!(close(dq, slope, 1e-11), "{k} {x}: {dq} against {slope}");
            }
            let (lp, dp) = chi2_ln_p(k, x, gamma_half_int(k)).unwrap();
            let want = ln_gamma_p(a, 0.5 * x);
            assert!(
                (lp - want).abs() <= 1e-12 * want.abs().max(1.0),
                "{k} {x}: {lp} against {want}"
            );
            let slope = (ln_density(k, x) - lp).exp();
            assert!(close(dp, slope, 1e-11), "{k} {x}: {dp} against {slope}");
        }
    }
}

/// A term that has left the normal doubles has lost its digits, so the tail is
/// given up (`None`) for the general route rather than read from it: the last
/// term of `Q`'s sum at a tiny `x`, and `e^{-x/2}` at a large one.
#[test]
fn a_chi2_tail_with_a_factor_below_the_normal_doubles_is_not_read() {
    assert!(chi2_ln_q(8, 1e-90).is_some());
    assert_eq!(chi2_ln_q(8, 2e-110), None, "the last term");
    // e^{-720} is subnormal, the tail and the density normal.
    assert_eq!(chi2_ln_q(401, 1440.0), None, "Q's exponential");
    assert_eq!(chi2_ln_p(200, 1440.0, gamma_half_int(200)), None, "P's");
}

/// `Γ(k/2 + 1)` is `m!` for `k = 2m` and `(2m + 2)! √π / (4^{m+1} (m + 1)!)`
/// for `k = 2m + 1`.
#[test]
fn gamma_of_a_half_integer_is_its_factorial_form() {
    let factorial = |n: usize| (1..=n).map(|i| i as f64).product::<f64>();
    for k in 1..=40 {
        let m = k / 2;
        let want = if k % 2 == 0 {
            factorial(m)
        } else {
            factorial(2 * m + 2) * std::f64::consts::PI.sqrt()
                / (4f64.powi(m as i32 + 1) * factorial(m + 1))
        };
        let got = gamma_half_int(k);
        assert!(close(got, want, 1e-14), "{k}: {got} against {want}");
    }
}

/// `1 / B(k/2, ν/2)` built from `t`'s by the ratios is the gamma functions'.
#[test]
fn the_beta_inverse_built_by_ratios_is_the_logarithms() {
    for k in 1..=12 {
        for nu in [0.5, 3.0, 12.5, 40.0, 1000.0] {
            let got = f_inv(&mut Reads::new(nu, k), k, 0.5 * nu);
            let want = (-crate::special::ln_beta(0.5 * k as f64, 0.5 * nu)).exp();
            assert!(close(got, want, 1e-11), "{k} {nu}: {got} against {want}");
        }
    }
}

/// `F(k, ν)`'s tail from the pairs kept is [`f_sf`]'s, into the far tail, and
/// at the ends: 1 at `w ≤ 0`, 0 at `∞`, NaN at NaN.
#[test]
fn the_f_tail_from_the_kept_pairs_is_the_distributions() {
    for k in [1, 2, 3, 4, 7, 12, 40] {
        for nu in [0.7, 3.0, 12.5, 185.0, 1e4] {
            for w in [1e-9, 1e-3, 0.3, 1.0, 5.0, 40.0, 1e3, 1e8, 1e12] {
                let kf = k as f64;
                let got = f_upper(&mut Reads::new(nu, k), w * kf, kf, nu);
                let want = f_sf(w, kf, nu);
                assert!(
                    close(got, want, 1e-11),
                    "{k} {nu} {w}: {got:e} against {want:e}"
                );
            }
        }
    }
    let at = |w: f64| f_upper(&mut Reads::new(8.0, 3), w, 3.0, 8.0);
    assert_eq!(at(0.0), 1.0);
    assert_eq!(at(-2.0), 1.0);
    assert_eq!(at(f64::INFINITY), 0.0);
    assert!(at(f64::NAN).is_nan());
}

/// The mapped Wald read is `chi2_k⁻¹` of the `F` tail at every `k`, `ν` and
/// `w`, the reads of one `ν` following one another at every `k`, so a pair
/// kept for another `k` would show. Up to ten times `k`, a `k ≥ 3` read closes
/// in a few Halley steps without the general route (the steps of each `ν`
/// summed, held to their count: a worse start or step costs more), `k = 1`
/// and `2` take none, and `k = 1` reads the general route from the median
/// down.
#[test]
fn a_wald_read_is_chi2_of_the_f_tail_in_few_steps() {
    let mut reads = 0;
    let mut lower = 0;
    for (nu, most) in [
        (0.7, 247),
        (3.0, 229),
        (12.5, 186),
        (40.0, 169),
        (185.0, 146),
        (1e4, 89),
    ] {
        let mut steps = 0;
        for k in [1, 2, 3, 4, 5, 6, 9, 10, 21, 40, 101] {
            let kf = k as f64;
            for share in [1e-3, 0.05, 0.3, 0.8, 1.0, 1.5, 3.0, 10.0, 100.0, 1e4] {
                let w = share * kf;
                let sf = f_sf(w / kf, kf, nu);
                if !(f64::MIN_POSITIVE..1.0).contains(&sf) {
                    continue;
                }
                let (s0, g0) = (STEPS.get(), GENERAL.get());
                let got = wald_on_chi2(w, k, nu).unwrap();
                let (s, g) = (STEPS.get() - s0, GENERAL.get() - g0);
                let want = crate::special::chi2_isf(sf, kf);
                assert!(close(got, want, 1e-9), "{k} {nu} {w}: {got} against {want}");
                match k {
                    1 => assert_eq!((s, g), (0, usize::from(sf >= 0.5)), "{nu} {w} {sf}"),
                    2 => assert_eq!((s, g), (0, 0), "{nu} {w}"),
                    _ if share <= 10.0 => {
                        assert_eq!(g, 0, "{k} {nu} {w}: the general route");
                        assert!((1..=8).contains(&s), "{k} {nu} {w}: {s} steps");
                        steps += s;
                        reads += 1;
                        lower += usize::from(sf >= 0.5);
                    }
                    _ => {}
                }
            }
        }
        assert!(steps <= most, "{nu}: {steps} steps");
    }
    assert!(reads > 300 && lower > 100, "{reads} {lower}");
}

/// At a few thousandths of a degree of freedom a Halley step of the lower
/// tail's can pass 0; the next is then a quarter of the last, and the read
/// still closes, without the general route.
#[test]
fn a_step_past_0_is_quartered_and_the_read_closes() {
    for (k, nu, w, most) in [
        (3, 3.5671504871272587e-4, 3.0578102410546165e-1, 6),
        (4, 4.579250023054444e-4, 4.253746681866418, 5),
        (3, 4.374260457872116e-4, 8.723110223809843e-1, 6),
        (3, 2.5748131826452167e-4, 2.072358846826411e1, 8),
        (4, 2.2558315507801161e-4, 2.4525532714080085, 5),
        (3, 1.3336870051362524e-3, 2.7664927469264283e-1, 5),
    ] {
        let kf = k as f64;
        let (s0, g0) = (STEPS.get(), GENERAL.get());
        let got = wald_on_chi2(w, k, nu).unwrap();
        let (s, g) = (STEPS.get() - s0, GENERAL.get() - g0);
        let want = crate::special::chi2_isf(f_sf(w / kf, kf, nu), kf);
        assert!(close(got, want, 1e-9), "{k} {nu}: {got} against {want}");
        assert_eq!(g, 0, "{k} {nu} {w}: the general route");
        assert!(s <= most, "{k} {nu} {w}: {s} steps");
    }
}

/// A tail below the smallest normal double reads as `chi2(k)`'s value of that
/// tail; a Wald statistic of 0 reads 0, with its sign.
#[test]
fn a_wald_read_past_the_doubles_or_at_0_is_the_general_routes() {
    for k in [1, 2, 3, 8] {
        let floor = crate::special::chi2_isf(f64::MIN_POSITIVE, k as f64);
        let got = wald_on_chi2(1e300, k, 5000.0).unwrap();
        assert_eq!(got.to_bits(), floor.to_bits(), "{k}");
        // A `w` whose tail rounds to 1 reads 0 too.
        for w in [0.0, 1e-300] {
            let zero = wald_on_chi2(w, k, 20.0).unwrap();
            assert_eq!(zero.to_bits(), 0.0f64.to_bits(), "{k} {w}: {zero}");
        }
    }
}

/// `t`'s tail is [`student_t_sf`]'s by whichever route forms it: the central
/// mass inside `x² < ν`, the tail's pair past it, and past `ν = 5·10⁵` the
/// distribution function itself. Both boundaries are strict.
#[test]
fn the_t_tail_takes_the_route_its_argument_and_degrees_call_for() {
    let cases: [(f64, f64, u8); 14] = [
        (4.0, 20.0, 1),
        (5.0, 20.0, 2),
        (0.1, 0.05, 1),
        (19.0, 400.0, 1),
        (21.0, 400.0, 2),
        // At x² = ν exactly the tail's pair.
        (2.0, 4.0, 2),
        (1.0, 4e5, 1),
        (1000.0, 4e5, 2),
        // At ν = 5·10⁵ exactly, and past it.
        (1.0, 5e5, 3),
        (800.0, 5e5, 3),
        (1.0, 1e6, 3),
        (1500.0, 1e6, 3),
        (30.0, 25.0, 2),
        (1e200, 5.0, 2),
    ];
    for (x, nu, route) in cases {
        T_ROUTE.set(0);
        let got = t_upper(&mut Reads::new(nu, 0), x, nu);
        assert_eq!(T_ROUTE.get(), route, "{x} {nu}");
        let want = student_t_sf(x, nu);
        assert!(
            close(got, want, 1e-11),
            "{x} {nu}: {got:e} against {want:e}"
        );
    }
    // Where the tail has a closed form: ν = 1 (Cauchy) and ν = 2.
    for x in [1e-3, 0.5, 0.9, 1.3, 2.0, 7.0, 1e3] {
        let got = t_upper(&mut Reads::new(1.0, 0), x, 1.0);
        let want = (1.0 / x).atan() / std::f64::consts::PI;
        assert!(close(got, want, 1e-13), "{x}: {got} against {want}");
        let got = t_upper(&mut Reads::new(2.0, 0), x, 2.0);
        let s = (2.0 + x * x).sqrt();
        let want = 1.0 / (s * (s + x));
        assert!(close(got, want, 1e-13), "{x}: {got} against {want}");
    }
}

/// `Φ⁻¹(F_ν(x))` at the ends: NaN outside the domain, 0 and `±∞` themselves
/// (signs kept), and a tail below the normal doubles read through its
/// logarithm, still growing with `|x|` and odd in `x`.
#[test]
fn the_exact_t_read_at_the_ends_of_its_domain() {
    for (x, nu) in [
        (f64::NAN, 5.0),
        (f64::NAN, 1e6),
        (1.0, f64::NAN),
        (0.0, f64::NAN),
        (0.0, 0.0),
        (0.0, -1.0),
    ] {
        assert!(t_exact(x, nu).is_nan(), "{x} {nu}");
    }
    assert_eq!(t_exact(0.0, 5.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(t_exact(-0.0, 5.0).to_bits(), (-0.0f64).to_bits());
    assert_eq!(t_exact(f64::INFINITY, 5.0), f64::INFINITY);
    assert_eq!(t_exact(f64::NEG_INFINITY, 5.0), f64::NEG_INFINITY);
    // Tails of about 10⁻⁵⁰⁰ and 10⁻¹⁰⁰⁰ at ν = 5.
    let near = t_exact(1e100, 5.0);
    let far = t_exact(1e200, 5.0);
    assert!(near > 37.0 && far > near, "{near} {far}");
    assert_eq!(t_exact(-1e200, 5.0), -far);
    let want = -crate::special::ndtri_ln(ln_student_t_sf(1e200, 5.0));
    assert!(close(far, want, 1e-12), "{far} against {want}");
}
