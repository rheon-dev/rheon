//! The gate's quadratures ([`super`]) against their definitions, integrated
//! here: the divergence between two censored normals, and its expectation
//! over the fit's two errors.

use super::super::fit;
use super::super::{Tobit, TobitCfg};
use super::*;
use crate::OnlineModel;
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
#[allow(clippy::type_complexity)]
fn a_point_of_the_gates_divergence_is_the_censored_normals() {
    // (δ, ε, lo, hi, a_p)
    let cases: [(f64, f64, Option<f64>, Option<f64>, f64); 13] = [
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
        // An exact region of 3 × 10⁻¹⁴, 7.5 spreads out, on either side.
        (0.0, 0.3, Some(7.8), Some(9.0), 1.0),
        (0.0, -0.3, Some(-9.0), Some(-7.8), 1.0),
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
        // At `s_d = 0` the form is `s_c²` alone, and `a_p` still has to
        // be a number.
        assert_eq!(two_r_uncensored(1.0, 0.0, bad), f64::INFINITY);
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

/// A limit so far that its tail has no logarithm, `ln Φ(−10²⁰⁰) = −∞`, is no
/// limit: no mass lies past it, so it adds no term, where `0 · (−∞ + ∞)`
/// would be no number.
#[test]
fn a_limit_past_every_tail_is_no_limit() {
    let far = 1e200;
    assert_eq!(fit::ln_cdf(-far), f64::NEG_INFINITY);
    let at = |lo: Option<f64>, hi: Option<f64>| {
        let (delta, eps): (f64, f64) = (0.2, 0.4);
        kl_point(
            delta,
            delta.exp(),
            (-delta).exp(),
            delta.exp_m1(),
            (-delta).exp_m1(),
            eps,
            lo,
            hi,
            0.5,
            lo.map_or(0.0, fit::ln_cdf),
            hi.map_or(0.0, |u| fit::ln_cdf(-u)),
        )
    };
    let none = at(None, None);
    assert!(none > 0.0 && none.is_finite());
    assert_eq!(at(Some(-far), None), none);
    assert_eq!(at(None, Some(far)), none);
    assert_eq!(at(Some(-far), Some(far)), none);
}

/// A tobit state written by hand: one feature, `G̃ = I`, `ψ = (0, 0, 1)`, a
/// weight and a sum of squares that make `n_eff = w²/w₂` whatever the Fisher
/// count, with `nₑ` exact weight and the score `h`.
fn state_at(w: f64, exact: f64, h: [f64; 3]) -> Tobit {
    let mut m = Tobit::new(super::super::tests::cfg(1, Some(0.0), None)).unwrap();
    m.start[0].done = true;
    m.psi[0] = vec![0.0, 0.0, 1.0];
    m.gram[0] = vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    m.score[0] = h.to_vec();
    m.exact[0] = exact;
    m.w_target[0] = w;
    m.w2[0] = w;
    m.work.fac_ok[0] = false;
    m
}

/// The stream's bound is `q/(n_eff − q − 1)` only past `n_eff = q + 1`
/// (`q = 3` here), and infinite from `q + 1` down: below it the formula is
/// negative, which would serve any fit. The Fisher count is held far above
/// by `nₑ`, so `n_eff` is the Kish count `w`.
#[test]
fn the_bound_is_infinite_up_to_one_row_past_the_fit_numbers() {
    let bound = |w: f64| gate_bound(&state_at(w, 1e12, [0.0; 3]), 0);
    for w in [2.5, 3.0, 3.5, 4.0] {
        assert_eq!(bound(w), f64::INFINITY, "n_eff {w}");
    }
    assert_eq!(bound(7.0), 1.0);
    assert!((bound(4.5) - 3.0 / 0.5).abs() < 1e-12);
}

/// With no exact row the sums have a maximum at a `θ > 0` only where
/// `(L⁻¹h)_θ > 0`: at 0 the maximum is at `θ = 0`, so no fit is served, and
/// just above it the bound is the Fisher count's, `θ² L_pp²/(2u)`, here
/// `G̃_θθ/2`: 20 of the 100 rows' weight at `G̃_θθ = 40`, so `3/(20 − 4)`.
#[test]
fn with_no_exact_row_a_score_that_does_not_raise_theta_is_withheld() {
    let bound = |h_theta: f64| {
        let mut m = state_at(100.0, 0.0, [0.0, 0.0, h_theta]);
        m.gram[0][5] = 40.0;
        gate_bound(&m, 0)
    };
    assert_eq!(bound(0.0), f64::INFINITY);
    assert_eq!(bound(-1.0), f64::INFINITY);
    let got = bound(1e-9);
    assert!((got - 3.0 / 16.0).abs() < 1e-12, "{got}");
}

/// Below `s_d² = 1e-4` the form's `a_p²` coefficient, `E[(1 − e^{−δ})²]`, is
/// taken by its series, and is the Gaussian moment `(e^{2d} − 1) − 2(e^{d/2}
/// − 1)`, `d = s_d²`, to 1 part in 10¹¹: at `a_p = 10⁴` the coefficient is
/// the whole of the value, and the series' third term is 1 part in 10⁸.
#[test]
fn the_small_spread_series_is_the_moment_it_stands_for() {
    let (s_d, a_p) = (0.0099_f64, 1e4);
    let d = s_d * s_d;
    let want = (2.0 * d).exp_m1() + a_p * a_p * ((2.0 * d).exp_m1() - 2.0 * (0.5 * d).exp_m1());
    let got = two_r_uncensored(0.0, s_d, a_p);
    assert!((got - want).abs() <= 1e-11 * want, "{got}, moment {want}");
}

/// The row's `2 R_Tobit` with an offset and two limits is the definition's
/// at the fit's covariance `u I⁻¹` of `(z'γ, ln θ)`, read here by LU
/// ([`crate::oracle`]) rather than the gate's own Cholesky: `e_L = θ(L − o)
/// − z'γ` and `e_U` likewise, with `o` the row's offset.
#[test]
fn a_row_reads_its_offset_and_both_limits() {
    let c = TobitCfg {
        offset: true,
        ..super::super::tests::cfg(2, Some(-0.5), Some(1.5))
    };
    let mut m = Tobit::new(c).unwrap();
    let mut s = 0x6A7E_u64;
    let (mut w, mut w2) = (0.0, 0.0);
    for _ in 0..300 {
        let x0 = super::super::tests::normal(&mut s);
        let x1 = super::super::tests::normal(&mut s);
        let o = 0.5 * super::super::tests::normal(&mut s);
        let y = 0.4 + 0.8 * x0 - 0.5 * x1 + o + super::super::tests::normal(&mut s);
        m.step(&[x0, x1, o], &[Some(y.clamp(-0.5, 1.5))], 1.0, 1.0);
        (w, w2) = (w + 1.0, w2 + 1.0);
    }
    let psi = m.psi[0].clone();
    let (theta, u) = (psi[3], w2 / w);
    let mut info = vec![0.0; 16];
    for r in 0..4 {
        for col in 0..4 {
            info[r * 4 + col] = m.gram[0][fit::at(r.max(col), r.min(col))];
        }
    }
    info[15] += m.exact[0] / (theta * theta);
    for (x, o) in [([0.3, -1.1], 0.7), ([2.0, 0.5], -1.3), ([-1.5, 1.0], 0.0)] {
        let g1 = [1.0, x[0], x[1], 0.0];
        let g2 = [0.0, 0.0, 0.0, 1.0 / theta];
        let (i1, i2) = (
            crate::oracle::solve(&info, &g1),
            crate::oracle::solve(&info, &g2),
        );
        let dot = |a: &[f64; 4], b: &[f64]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f64>();
        let (var_g, var_d, cov) = (u * dot(&g1, &i1), u * dot(&g2, &i2), u * dot(&g1, &i2));
        let slope = cov / var_d;
        let s_c = (var_g - slope * cov).max(0.0).sqrt();
        let zg = psi[0] + x[0] * psi[1] + x[1] * psi[2];
        let e_lo = theta * (-0.5 - o) - zg;
        let e_hi = theta * (1.5 - o) - zg;
        let want =
            (1.0 + two_r_tobit(s_c, var_d.sqrt(), zg - slope, Some(e_lo), Some(e_hi))).sqrt();
        let mut got = Vec::new();
        assert!(m.row_error_inflation_into(&[x[0], x[1], o], 1.0, &mut got));
        assert!(
            (got[0] - want).abs() <= 1e-9 * want,
            "x={x:?} o={o}: {}, defined {want}",
            got[0]
        );
    }
}

/// A state written by hand (one feature, `θ` as given, the information
/// `[[1, 0, g], [0, 1, 0], [g, 0, 2g² + 1]]`, whose factor has `c_p = g`
/// and `L_pp² = g² + 1`), with limits `lo` and `hi`, its row statistic read
/// at feature 0.
fn row_at(theta: f64, g: f64, exact: f64, lo: Option<f64>, hi: Option<f64>) -> f64 {
    let mut m = Tobit::new(super::super::tests::cfg(1, lo, hi)).unwrap();
    m.start[0].done = true;
    m.psi[0] = vec![0.0, 0.0, theta];
    m.gram[0] = vec![1.0, 0.0, 1.0, g, 0.0, 2.0 * g * g + 1.0];
    m.score[0] = vec![0.0, 0.0, 1.0];
    m.exact[0] = exact;
    m.w_target[0] = 100.0;
    m.w2[0] = 100.0;
    m.work.fac_ok[0] = false;
    gate_row(&m, 0, &[0.0], 0.0, lo, hi)
}

/// A scale of the row that no double holds withholds it: a distance to a
/// limit `θ(U − o)`, the mean `a_p = z'γ + θ c_p`, or the information on the
/// scale `L_pp² + nₑ/θ²`, past the largest one. Read on regardless, a
/// `0 · ∞` or a `NaN` inside the divergence reads as no divergence at all,
/// and `∞` information on the scale as none of its error.
#[test]
fn a_row_past_what_a_double_holds_is_withheld() {
    // `θ(L − o) = ∞` on a left limit, `θ(U − o) = −∞` on a right one.
    assert_eq!(row_at(1e250, 0.0, 0.0, Some(1e100), None), f64::INFINITY);
    assert_eq!(row_at(1e250, 0.0, 0.0, None, Some(-1e100)), f64::INFINITY);
    // `a_p = θ c_p = ∞` while the distances `θ(L − o)`, `θ(U − o)` are not.
    assert_eq!(
        row_at(1e200, 1e120, 0.0, Some(0.0), Some(1.0)),
        f64::INFINITY
    );
    // `nₑ/θ² = ∞`.
    assert_eq!(
        row_at(1e-200, 0.0, 1.0, Some(0.0), Some(1.0)),
        f64::INFINITY
    );
    // An ordinary state of the same shape reads a number.
    assert!(row_at(1.0, 0.5, 1.0, Some(0.0), Some(1.0)).is_finite());
}

/// A spread of `ln θ` so large that `e^{±δ}` leaves the doubles at the
/// outermost points reads `∞`, the expectation it stands for.
#[test]
fn a_spread_past_the_exponentials_range_reads_infinite() {
    // `3.75 s_d` in (709.8, 745]: `e^δ = ∞` while `e^{−δ}` is still above 0.
    assert_eq!(
        two_r_tobit(0.0, 190.0, 1.0, Some(0.5), Some(1.0)),
        f64::INFINITY
    );
}

/// At a large `s_c` a censoring transition is narrow beside the panels of the
/// `ε` integral, `1/s_c` of it wide, so the panels are split where each limit
/// is crossed, at `ε = e_L(δ)` and `e_U(δ)`, `e(δ) = r e + (r − 1) a_p`; the
/// integral then keeps its accuracy, a few parts in 10⁶, where without a split
/// there it is wrong by parts in 10³.
#[test]
#[allow(clippy::type_complexity)]
fn the_panels_are_split_where_a_limit_is_crossed() {
    let cases: [(f64, f64, f64, Option<f64>, Option<f64>); 4] = [
        (0.5, 40.0, 20.0, Some(10.0), None),
        (0.3, 40.0, 30.0, Some(10.0), Some(12.0)),
        (0.3, 40.0, 30.0, None, Some(10.0)),
        (0.4, 40.0, 30.0, Some(-5.0), Some(8.0)),
    ];
    for (delta, s_c, a_p, lo, hi) in cases {
        let got = inner_gl12(
            delta,
            s_c,
            a_p,
            lo,
            hi,
            lo.map_or(0.0, fit::ln_cdf),
            hi.map_or(0.0, |u| fit::ln_cdf(-u)),
        );
        let r = delta.exp();
        let want: f64 = normal_grid(s_c, 0.1)
            .iter()
            .map(|&(eps, we)| we * censored_kl((eps - (r - 1.0) * a_p) / r, 1.0 / r, lo, hi, 0.1))
            .sum();
        assert!(
            (got - want).abs() <= 1e-5 * want,
            "δ={delta} s_c={s_c} a_p={a_p} [{lo:?}, {hi:?}]: {got}, defined {want}"
        );
    }
}
