//! The gate's quadratures ([`super`]) against their definitions, integrated
//! here: the divergence between two censored normals, and its expectation
//! over the fit's two errors.

use super::super::fit;
use super::*;
use crate::special::norm_cdf;

/// `KL(p ‖ q)` of the recorded target `clamp(W*, lo, hi)`, `W* ~ N(m, sd²)`
/// under `p` and `N(0, 1)` under `q`: the two point masses, and the density
/// between them by Simpson's rule in steps of `fine · sd`. With no limit it
/// is the textbook divergence of two normals.
fn censored_kl(m: f64, sd: f64, lo: Option<f64>, hi: Option<f64>, fine: f64) -> f64 {
    if lo.is_none() && hi.is_none() {
        return -sd.ln() + 0.5 * (sd * sd + m * m) - 0.5;
    }
    let mass = |p_at: f64, q_at: f64| {
        let p = norm_cdf(p_at);
        if p > 0.0 {
            p * (fit::ln_cdf(p_at) - fit::ln_cdf(q_at))
        } else {
            0.0
        }
    };
    let mut kl = 0.0;
    if let Some(l) = lo {
        kl += mass((l - m) / sd, l);
    }
    if let Some(u) = hi {
        kl += mass((m - u) / sd, -u);
    }
    let a = lo.unwrap_or(f64::NEG_INFINITY).max(m - 9.0 * sd);
    let b = hi.unwrap_or(f64::INFINITY).min(m + 9.0 * sd);
    if b > a {
        let n = 2 * ((b - a) / (fine * sd)).ceil() as usize;
        let h = (b - a) / n as f64;
        let f = |w: f64| {
            let z = (w - m) / sd;
            let p = fit::density(z) / sd;
            p * (-sd.ln() - 0.5 * z * z + 0.5 * w * w)
        };
        let mut s = f(a) + f(b);
        for i in 1..n {
            s += if i % 2 == 1 { 4.0 } else { 2.0 } * f(a + i as f64 * h);
        }
        kl += s * h / 3.0;
    }
    kl
}

/// The points and weights of a standard normal's expectation scaled to
/// spread `s`, by the trapezoid rule, which for a Gaussian weight converges
/// faster than any power of the step (at most `step` in the variable's own
/// units).
fn normal_grid(s: f64, step: f64) -> Vec<(f64, f64)> {
    if s == 0.0 {
        return vec![(0.0, 1.0)];
    }
    let h = (step / s).min(0.25);
    let n = (7.5 / h).ceil() as i64;
    let pts: Vec<(f64, f64)> = (-n..=n)
        .map(|i| {
            let z = i as f64 * h;
            (s * z, fit::density(z))
        })
        .collect();
    let total: f64 = pts.iter().map(|p| p.1).sum();
    pts.into_iter().map(|(x, w)| (x, w / total)).collect()
}

/// `2 E[KL]` over `δ ~ N(0, s_d²)` and `ε ~ N(0, s_c²)`, the gate's row
/// statistic as the module docs define it: `θ = θ̂ e^δ` and `η = ẑ − θ̂ c_p
/// (e^δ − 1) + ε`, so under `ψ` the standardized latent `W* = θ̂ y* − ẑ` is
/// `N((ε − (r − 1) a_p)/r, 1/r²)`, `r = e^δ`, `a_p = ẑ + θ̂ c_p`.
fn two_r_by_definition(s_c: f64, s_d: f64, a_p: f64, lo: Option<f64>, hi: Option<f64>) -> f64 {
    let mut total = 0.0;
    for (delta, wd) in normal_grid(s_d, 0.1) {
        let r = delta.exp();
        for &(eps, we) in &normal_grid(s_c, 0.2) {
            let m = (eps - (r - 1.0) * a_p) / r;
            total += wd * we * censored_kl(m, 1.0 / r, lo, hi, 0.2);
        }
    }
    2.0 * total
}

/// One point of the divergence, `KL(p_ψ ‖ p_ψ̂)` at `(δ, ε)`, is the
/// censored normals' own, on one limit, on two (the exact region straddling
/// 0, or on one side of it), and on none: a region 6 to 8 spreads out in
/// either tail keeps its digits, which `1 − P(below) − P(above)` would not.
#[test]
fn a_point_of_the_gates_divergence_is_the_censored_normals() {
    // (δ, ε, lo, hi, a_p)
    let cases: [(f64, f64, Option<f64>, Option<f64>, f64); 11] = [
        (0.1, 0.5, Some(7.0), Some(9.0), 1.0),
        (0.1, 0.5, Some(-6.0), Some(-4.0), 1.0),
        (-0.3, -1.0, Some(7.0), Some(9.0), 0.5),
        (0.2, 0.3, Some(6.0), Some(8.0), 1.0),
        (0.2, 0.3, Some(0.5), Some(2.0), 1.0),
        (0.2, 0.3, Some(-2.0), Some(-0.5), 1.0),
        (0.2, 0.3, Some(-1.0), Some(1.0), 1.0),
        (0.4, -0.7, None, Some(0.3), 1.5),
        (0.4, -0.7, Some(0.3), None, 1.5),
        (0.0, 0.8, None, None, 1.5),
        (-0.2, 0.4, Some(-7.0), Some(-6.0), 2.0),
    ];
    for (delta, eps, lo, hi, a_p) in cases {
        let r = delta.exp();
        let got = kl_point(
            delta,
            r,
            (-delta).exp(),
            delta.exp_m1(),
            (-delta).exp_m1(),
            eps,
            lo,
            hi,
            a_p,
            lo.map_or(0.0, fit::ln_cdf),
            hi.map_or(0.0, |u| fit::ln_cdf(-u)),
        );
        let want = censored_kl((eps - (r - 1.0) * a_p) / r, 1.0 / r, lo, hi, 0.001);
        assert!(
            (got - want).abs() <= 1e-5 * want,
            "δ={delta} ε={eps} [{lo:?}, {hi:?}] a_p={a_p}: {got:e}, defined {want:e}"
        );
    }
}

/// The uncensored closed form is `2 E[KL]` of the two normals, on both sides
/// of the series it takes below `s_d² = 1e-4` (`s_d` of 0.009 against
/// 0.011, at an `a_p` that makes the series' second term 1 part in 7,000),
/// and `s_c²` at `s_d = 0`.
#[test]
fn the_uncensored_form_is_twice_the_expected_divergence() {
    for (s_c, s_d, a_p) in [
        (0.0, 0.009, 10.0),
        (0.0, 0.011, 10.0),
        (0.5, 0.009, 10.0),
        (0.7, 0.2, 2.0),
        (2.0, 0.6, -1.0),
        (1.3, 0.0, 2.5),
    ] {
        let got = two_r_uncensored(s_c, s_d, a_p);
        let want = two_r_by_definition(s_c, s_d, a_p, None, None);
        assert!(
            (got - want).abs() <= 1e-6 * want,
            "s_c={s_c} s_d={s_d} a_p={a_p}: {got}, defined {want}"
        );
        // With no limit the row statistic is this form.
        assert_eq!(two_r_tobit(s_c, s_d, a_p, None, None), got);
    }
}

/// A scale no number stands for reads `∞` whichever of the three it is, and
/// so does a variance that overflows.
#[test]
fn a_spread_with_no_value_reads_infinite() {
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert_eq!(two_r_uncensored(bad, 0.1, 1.0), f64::INFINITY);
        assert_eq!(two_r_uncensored(1.0, bad, 1.0), f64::INFINITY);
        assert_eq!(two_r_uncensored(1.0, 0.1, bad), f64::INFINITY);
    }
    // `s_c²` alone overflows, at `s_d = 0` and past it.
    assert_eq!(two_r_uncensored(1e200, 0.0, 0.0), f64::INFINITY);
    assert_eq!(two_r_uncensored(1e200, 0.1, 0.0), f64::INFINITY);
    assert_eq!(two_r_uncensored(1.0, 30.0, 0.0), f64::INFINITY);
}

/// The row statistic is the definition's, on a left limit, a right one and
/// both, through each of the rules it takes: the point at `δ = 0` below
/// `s_d = 1e-4`, five and seven Gauss-Hermite points either side of 0.3, the
/// panels over `ε`, split at the limits' transitions, and the single point at
/// `s_c = 0`. Each case is held to about three times what its rule leaves:
/// a few parts in 10⁶ where the panels alone decide, up to 3 in 10⁴ where
/// the spread of `θ` is large and the Gauss-Hermite points are few.
#[test]
fn the_row_statistic_is_its_definition_on_each_of_its_rules() {
    // (s_c, s_d, a_p, lo, hi, relative tolerance)
    let cases = [
        (0.5, 0.0, 0.3, Some(-1.0), None, 5e-6),
        (0.5, 0.00009, 3.0, Some(-1.0), None, 5e-6),
        (1.0, 0.00011, 3.0, Some(-1.0), None, 5e-6),
        (8.0, 0.0001, 1.0, Some(-4.0), Some(5.0), 2e-5),
        (1.5, 0.25, 0.6, Some(0.5), None, 2e-6),
        (1.5, 0.25, -0.6, None, Some(0.5), 2e-6),
        (0.7, 0.1, 0.4, Some(-1.0), Some(1.0), 5e-6),
        (0.7, 0.1, 0.4, Some(0.5), Some(2.0), 5e-6),
        (0.7, 0.1, 0.4, Some(-2.0), Some(-0.5), 5e-6),
        (0.3, 0.6, 1.0, Some(0.0), None, 8e-4),
        (0.3, 0.6, -1.0, None, Some(0.0), 8e-4),
        (0.3, 0.29, 2.0, Some(0.0), None, 9e-4),
        (0.3, 0.31, 2.0, Some(0.0), None, 1.5e-4),
        (0.0, 0.2, 1.0, Some(0.0), None, 2e-6),
        (0.0, 0.5, 1.0, Some(0.0), None, 8e-4),
        (1.0, 1.0, 1.0, Some(0.0), None, 8e-4),
        (3.0, 0.4, 0.5, Some(-3.0), Some(3.0), 8e-6),
        (15.0, 0.2, 0.0, Some(10.0), None, 1.5e-5),
        (11.0, 0.1, 0.0, Some(30.0), None, 3e-5),
        (6.0, 0.05, 1.0, Some(4.0), None, 4e-6),
    ];
    for (s_c, s_d, a_p, lo, hi, tol) in cases {
        let got = two_r_tobit(s_c, s_d, a_p, lo, hi);
        let want = two_r_by_definition(s_c, s_d, a_p, lo, hi);
        assert!(
            (got - want).abs() <= tol * want,
            "s_c={s_c} s_d={s_d} a_p={a_p} [{lo:?}, {hi:?}]: {got}, defined {want}"
        );
    }
}
