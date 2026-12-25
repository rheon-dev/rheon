//! The range of the absorbed diffusion's arguments, and the Student mixture
//! of the sup law against its definition as an integral.

use super::*;
use std::time::Duration;

/// What `f` answers, on a thread of its own with a minute to do it: a search
/// that no longer ends fails its test rather than hanging it.
fn within_a_minute<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let thread = std::thread::spawn(f);
    for _ in 0..6000 {
        if thread.is_finished() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(thread.is_finished(), "no answer within a minute");
    thread.join().expect("the search does not panic")
}

/// The quantile read off the solve, from a bracket below it, is the series'
/// at `γ = 0`, to the solve's tolerance, and in a minute.
#[test]
fn the_search_for_a_quantile_ends() {
    let want = sup_abs_bm_quantile(0.95);
    // The second start is below 0, so the bracket is first widened from
    // below 0.
    for start in [want - 0.7, want - 5.0] {
        let got = within_a_minute(move || solved_quantile(0.95, 0.0, start));
        assert!((got - want).abs() < 1e-4, "{start}: {got} against {want}");
    }
}

/// No law outside `0 <= γ < 1/2`, nor for a NaN boundary. Neither `γ` here
/// would leave the solve running for ever, as `γ = 1/2` would if it were let
/// through.
#[test]
fn an_argument_outside_its_range_is_refused_before_the_solve() {
    for gamma in [-0.1, 0.7] {
        assert!(boundary_cdf(2.0, gamma).is_nan(), "{gamma}");
    }
    assert!(boundary_cdf(f64::NAN, 0.2).is_nan());
}

/// `P(sup|W| / S > c)`, `S² ~ χ²_ν / ν`, as the integral of the normal sup
/// law's tail over `S`: the density of `u = ln S` is `2 (ν/2)^(ν/2) /
/// Γ(ν/2) · e^(νu − ν e^(2u) / 2)`, summed on a fine grid from where its
/// left tail is under `e^-40` to where the right one is.
fn mixture(c: f64, nu: f64) -> f64 {
    let h = 1e-3;
    let lo = -40.0 / nu - 2.0;
    let hi = 0.5 * (1.0 + 80.0 / nu).ln() + 1.0;
    let norm = 2f64.ln() + 0.5 * nu * (0.5 * nu).ln() - libm::lgamma(0.5 * nu);
    let steps = ((hi - lo) / h).ceil() as usize;
    let mut sum = 0.0;
    for i in 0..=steps {
        let u = lo + h * i as f64;
        let density = (norm + nu * u - 0.5 * nu * (2.0 * u).exp()).exp();
        sum += density * sup_abs_bm_sf(c * u.exp());
    }
    h * sum
}

/// The alternating Student series equals the mixture integral, across small
/// and large degrees of freedom and from the body into the tail.
#[test]
fn the_student_mixture_is_its_integral() {
    for nu in [1.0, 2.5, 7.0, 40.0] {
        for c in [0.02, 0.05, 0.1, 0.3, 0.9, 1.6, 2.5, 4.0, 8.0] {
            let (got, want) = (sup_t_sf(c, nu), mixture(c, nu));
            assert!(
                (got - want).abs() <= 1e-11 * want,
                "nu {nu}, c {c}: {got:e} against {want:e}"
            );
        }
    }
    // At infinitely many degrees of freedom the scale is known.
    assert_eq!(sup_t_sf(1.3, f64::INFINITY), sup_abs_bm_sf(1.3));
    assert_eq!(sup_t_sf(0.0, 3.0), 1.0);
    assert_eq!(sup_t_sf(-1.0, 3.0), 1.0);
    assert_eq!(sup_t_sf(f64::INFINITY, 3.0), 0.0);
    for (c, nu) in [(f64::NAN, 3.0), (1.0, f64::NAN), (1.0, 0.0), (1.0, -2.0)] {
        assert!(sup_t_sf(c, nu).is_nan(), "c {c} nu {nu}");
    }
}

/// The critical value solves the mixture's tail at the level asked, from a
/// starting quantile below it, above it, and far either way.
#[test]
fn the_critical_value_solves_the_tail_from_any_start() {
    for nu in [1.0, 3.0, 30.0] {
        for alpha in [0.5, 0.05, 1e-3, 1e-7] {
            let root = mixture_crit_exact(nu, alpha, sup_abs_bm_isf(alpha));
            assert!(root.is_finite() && root > 0.0, "nu {nu} alpha {alpha}");
            for start in [1e-6, 0.3 * root, 0.999 * root, 1.001 * root, 40.0 * root] {
                let got = within_a_minute(move || mixture_crit_exact(nu, alpha, start));
                let tail = sup_t_sf(got, nu);
                assert!(
                    (tail - alpha).abs() <= 1e-12 * alpha,
                    "nu {nu}, alpha {alpha}, start {start}: tail {tail:e} at {got}"
                );
                assert!((got - root).abs() <= 1e-11 * root, "{got} {root}");
            }
        }
    }
}

/// Where the tail at the start, or at twice the start, is the level to the
/// bit, that point is the answer.
#[test]
fn a_start_on_the_level_is_the_answer() {
    for nu in [1.0, 3.0, 30.0] {
        for start in [0.7, 1.9, 3.1] {
            let level = sup_t_sf(start, nu);
            assert_eq!(mixture_crit_exact(nu, level, start), start, "nu {nu}");
            let level = sup_t_sf(2.0 * start, nu);
            assert_eq!(mixture_crit_exact(nu, level, start), 2.0 * start, "nu {nu}");
        }
    }
}

/// There is no critical value for degrees of freedom, a level or a start
/// outside their ranges, nor where the root is past the range of a double.
#[test]
fn a_critical_value_outside_its_range_is_refused() {
    let ok = (5.0, 0.05, 2.0);
    assert!(mixture_crit_exact(ok.0, ok.1, ok.2).is_finite());
    for nu in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(mixture_crit_exact(nu, ok.1, ok.2).is_nan(), "nu {nu}");
    }
    for alpha in [0.0, 1.0, -0.5, 1.5, f64::NAN] {
        assert!(
            mixture_crit_exact(ok.0, alpha, ok.2).is_nan(),
            "alpha {alpha}"
        );
    }
    for q0 in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let got = within_a_minute(move || mixture_crit_exact(ok.0, ok.1, q0));
        assert!(got.is_nan(), "q0 {q0}");
    }
    // `P(sup > c)` falls like `c^-nu`: at `nu = 0.01` the root of 1e-8 is
    // near `10^800`.
    assert!(mixture_crit_exact(0.01, 1e-8, 2.0).is_nan());
}

/// The sup law's quantile has no value at a level outside `(0, 1)`.
#[test]
fn a_tail_level_outside_the_unit_interval_has_no_quantile() {
    for alpha in [0.0, 1.0, -0.5, 1.5, f64::NAN] {
        assert!(sup_abs_bm_isf(alpha).is_nan(), "{alpha}");
    }
}

fn curve(alpha: f64) -> SupInflationCurve {
    SupInflationCurve::build(alpha).expect("a level in (0, 1)")
}

/// The four panels in `ln ν` are `[1/2, 2, 8, 32, 128]`, the fifth is in
/// `1/ν` past 128, and each is fitted at the levels in use, so a value is
/// read off a panel and not solved for again.
#[test]
fn every_panel_of_the_curve_is_fitted() {
    for (edge, nu) in SupInflationCurve::LOG_EDGES
        .iter()
        .zip([0.5, 2.0, 8.0, 32.0, 128.0f64])
    {
        assert!((edge - nu.ln()).abs() < 1e-14, "{edge} {nu}");
    }
    for alpha in [0.05, 1e-3, 1e-8] {
        let c = curve(alpha);
        assert!(c.log_panels.iter().all(Option::is_some), "{alpha}");
        assert!(c.top_panel.is_some(), "{alpha}");
    }
}

/// The curve read at any `ν` is the critical value solved for there, over
/// the quantile.
#[test]
fn the_curve_is_the_solved_value_over_the_quantile() {
    for alpha in [0.05, 1e-3] {
        let c = curve(alpha);
        for nu in [
            0.5, 0.7, 1.9, 2.0, 5.0, 8.0, 20.0, 32.0, 60.0, 127.9, 128.0, 200.0, 1e3, 1e6,
        ] {
            let want = mixture_crit_exact(nu, alpha, c.q0) / c.q0;
            let got = c.eval(nu);
            assert!(
                (got - want).abs() <= 1e-12 * want,
                "alpha {alpha}, nu {nu}: {got} against {want}"
            );
        }
    }
}

/// Two curves are the same where their levels are.
#[test]
fn a_curve_is_its_level() {
    let (a, b) = (curve(0.05), curve(0.01));
    assert!(a == curve(0.05));
    assert!(a != b);
}

/// There is no curve for a level outside `(0, 1)`.
#[test]
fn a_level_outside_the_unit_interval_has_no_curve() {
    for alpha in [0.0, 1.0, -0.5, 2.0, f64::NAN] {
        assert!(SupInflationCurve::build(alpha).is_none(), "{alpha}");
    }
}

/// A root just below the headroom the series needs is found; one past it is
/// refused rather than returned from beyond.
#[test]
fn a_root_past_the_headroom_is_refused() {
    let max = f64::MAX / 64.0;
    let nu = 0.01;
    let level = sup_t_sf(0.9 * max, nu);
    let got = within_a_minute(move || mixture_crit_exact(nu, level, 1.0));
    assert!((got - 0.9 * max).abs() <= 1e-9 * max, "{got:e}");
    // The root at `1.05 max`, still where the series is whole, from a start
    // whose doublings step over `max`.
    let level = sup_t_sf(1.05 * max, nu);
    let got = within_a_minute(move || mixture_crit_exact(nu, level, 1.1));
    assert!(got.is_nan(), "{got:e}");
}

/// At a level so deep that the tail at the bracket's far end underflows to 0,
/// no secant can be drawn, and the bisection still finds the root.
#[test]
fn a_level_whose_brackets_far_end_underflows_is_still_solved() {
    for (nu, alpha) in [(1e4, 1e-300), (1e3, 1e-200)] {
        let q = sup_abs_bm_isf(alpha);
        assert_eq!(sup_t_sf(2.0 * q, nu), 0.0, "the far end underflows");
        let got = within_a_minute(move || mixture_crit_exact(nu, alpha, q));
        let tail = sup_t_sf(got, nu);
        assert!(
            (tail - alpha).abs() <= 1e-10 * alpha,
            "nu {nu}, alpha {alpha:e}: {tail:e} at {got}"
        );
    }
}

/// Far in the lower tail, with `γ` near a half, where the law is flat below
/// the quantile, the search still finds it.
#[test]
#[ignore = "extended: a solve in the far tail"]
fn a_far_lower_tail_quantile_near_gamma_a_half_is_found() {
    let (p, gamma) = (1e-4, 0.45);
    let q = boundary_quantile(p, gamma);
    assert!(q.is_finite(), "{q}");
    let got = boundary_cdf(q, gamma);
    assert!((got - p).abs() < 1e-9, "P(Z <= {q}) = {got}");
}
