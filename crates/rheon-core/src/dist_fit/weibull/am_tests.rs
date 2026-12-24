//! The evaluators' refusals at the edges of the doubles.

use super::*;

/// A continuous row whose log density and score are finite while its observed
/// information `c²u` is not is refused: at `c = e⁴⁶⁰` and `x = λ`, `u = 1`.
#[test]
fn a_row_whose_information_overflows_is_refused() {
    let ln_c = 460.0;
    let c = libm::exp(ln_c);
    assert!(c.is_finite() && (c * c).is_infinite());
    assert_eq!(eval_cont(1.0, &[0.0, ln_c]), None);
}

/// A shape that underflows to 0 has no cell.
#[test]
fn a_cell_at_a_shape_of_zero_is_refused() {
    assert_eq!(libm::exp(-800.0), 0.0);
    assert_eq!(eval_interval(1.0, 2.0, &[0.0, -800.0]), None);
}

/// A cell too narrow for `u_b − u_a` to move in a double still has its mass,
/// the density over its width.
#[test]
fn a_cell_below_the_resolution_of_u_has_its_mass() {
    let (ln_s, ln_c): (f64, f64) = (0.0, libm::log(1e-3));
    let (a, b) = (1.0, 1.0 + f64::EPSILON);
    let (ll, _) = eval_interval(a, b, &[ln_s, ln_c]).expect("a cell of one ulp");
    let want = log_density(a, ln_s, ln_c) + libm::log(b - a);
    assert!((ll - want).abs() < 1e-9, "{ll} {want}");
}

/// `ln P(a ≤ X ≤ b)` of a Weibull cell, with `u_b − u_a` taken as
/// `u_a (e^{c ln(b/a)} − 1)`, which keeps its digits where the difference
/// would cancel.
fn cell(a: f64, b: f64, theta: &Theta2) -> f64 {
    let c = libm::exp(theta[1]);
    let ua = libm::exp(c * (libm::log(a) - theta[0]));
    let du = ua * libm::expm1(c * libm::log1p((b - a) / a));
    -ua + libm::log(-libm::expm1(-du))
}

/// A cell's log probability and score are its definition's, on each side of
/// the switch to quadrature (`u_b − u_a` against `10⁻⁶ max(u_b, 1)`): narrow
/// cells, wide ones, and cells far out where `u` is large and the quadrature
/// spans a curved density.
#[test]
fn a_cells_likelihood_and_score_are_its_definition() {
    let mut checked = 0;
    for (ln_s, c) in [(0.0_f64, 2.0_f64), (0.4, 0.6), (-0.3, 5.0)] {
        let theta = [ln_s, libm::log(c)];
        for u in [1e-3, 0.7, 30.0, 1e4] {
            // `a` with `u_a = u`, and widths from a quadrature cell to a wide one.
            let a = libm::exp(ln_s + libm::log(u) / c);
            for du in [2e-7 * u.max(1.0), 8e-7 * u.max(1.0), 0.009, 0.5, 3.0] {
                let ratio = libm::log1p(du / u) / c;
                let b = a * libm::exp(ratio);
                if !(b > a && b.is_finite()) {
                    continue;
                }
                let (ll, g) = eval_interval(a, b, &theta).expect("a cell with mass");
                let want = cell(a, b, &theta);
                assert!(
                    (ll - want).abs() <= 2e-8 + 1e-12 * want.abs(),
                    "{c} {u} {du}: {ll} {want}"
                );
                for k in 0..2 {
                    let step = 1e-6;
                    let (mut up, mut down) = (theta, theta);
                    up[k] += step;
                    down[k] -= step;
                    let d = (cell(a, b, &up) - cell(a, b, &down)) / (2.0 * step);
                    let slack = 2e-5 * d.abs().max(1.0) + 1e-9 * want.abs();
                    assert!(
                        (g[k] - d).abs() <= slack,
                        "{c} {u} {du} {k}: {} {d}",
                        g[k]
                    );
                }
                checked += 1;
            }
        }
    }
    assert!(checked > 50, "{checked}");
}

/// A cell whose far edge's `u ln u` passes the doubles while its mass is all
/// there still has its closed form's likelihood and score: at `c = λ = 1`,
/// `[1, 10³⁰⁶]` holds `e⁻¹` and its score is `[u_a, 0]`.
#[test]
fn a_cell_past_the_far_edges_products_is_its_closed_form() {
    let (ll, g) = eval_interval(1.0, 1e306, &[0.0, 0.0]).unwrap();
    assert!((ll + 1.0).abs() < 1e-15, "{ll}");
    assert!((g[0] - 1.0).abs() < 1e-15 && g[1].abs() < 1e-15, "{g:?}");
}

/// Where the near edge's `u ln u` overflows, the closed form's score is not
/// used: what comes back is finite, or nothing.
#[test]
fn a_cell_far_past_the_near_edges_products_has_no_infinite_score() {
    let got = eval_interval(1e306, 1e308, &[0.0, 0.0]);
    if let Some((ll, g)) = got {
        assert!(ll.is_finite() && g.iter().all(|v| v.is_finite()), "{got:?}");
    }
}

/// The observed information is the negated second derivative of the log
/// density of `y − floc`.
#[test]
fn the_observed_information_is_taken_above_the_floor() {
    let fam = WeibullCont { floc: 2.0 };
    let theta = [0.3, 0.5];
    let y = 3.7;
    let obs = fam.observed_info(y, &theta).unwrap();
    let h = 1e-5;
    let score = |t: Theta2| fam.eval(y, &t).unwrap().1;
    for (slot, (i, j)) in [(0, (0, 0)), (1, (0, 1)), (2, (1, 1))] {
        let (mut up, mut down) = (theta, theta);
        up[j] += h;
        down[j] -= h;
        let d = (score(up)[i] - score(down)[i]) / (2.0 * h);
        assert!((obs[slot] + d).abs() < 1e-6 * d.abs().max(1.0), "{slot}");
    }
}

/// The continuous start's first guess is the Gumbel moment fit of `ln(y −
/// floc)`: `c = π / √(6 v)` and `ln λ = m + γ/c` from the weighted mean `m`
/// and variance `v`.
#[test]
fn the_continuous_guess_is_the_moment_fit_of_the_logs() {
    let floc = 1.0;
    let rows = [(1.5, 2.0), (2.0, 1.0), (4.0, 0.5), (3.0, 1.5)];
    let mut start = Start::default();
    for (y, w) in rows {
        start.push(y, w, 100);
    }
    let total: f64 = rows.iter().map(|r| r.1).sum();
    let m: f64 = rows
        .iter()
        .map(|&(y, w)| w * libm::log(y - floc))
        .sum::<f64>()
        / total;
    let v: f64 = rows
        .iter()
        .map(|&(y, w)| w * libm::pow(libm::log(y - floc) - m, 2.0))
        .sum::<f64>()
        / total;
    let c = std::f64::consts::PI / libm::sqrt(6.0 * v);
    let want = [m + 0.577_215_664_901_532_9 / c, libm::log(c)];
    let got = WeibullCont { floc }
        .initial_guess(&start, total, 1.0, None)
        .unwrap();
    for k in 0..2 {
        assert!((got[k] - want[k]).abs() < 1e-12, "{got:?} {want:?}");
    }
}
