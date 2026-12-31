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
    assert_eq!(eval_interval(1.0, 1.0, &[0.0, -800.0]), None);
}

/// A cell too narrow for `u_b − u_a` to move in a double still has its mass,
/// the density over its width.
#[test]
fn a_cell_below_the_resolution_of_u_has_its_mass() {
    let (ln_s, ln_c): (f64, f64) = (0.0, libm::log(1e-3));
    let (a, b) = (1.0, 1.0 + f64::EPSILON);
    let (ll, _) = eval_interval(a, b - a, &[ln_s, ln_c]).expect("a cell of one ulp");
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
                let (ll, g) = eval_interval(a, b - a, &theta).expect("a cell with mass");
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
                    assert!((g[k] - d).abs() <= slack, "{c} {u} {du} {k}: {} {d}", g[k]);
                }
                checked += 1;
            }
        }
    }
    assert!(checked > 50, "{checked}");
}

/// A lattice row's log likelihood and score are its cell's at 60 digits (each
/// `y`, `floc`, `h`, `ln λ` and `ln c` the double given; mpmath), far from the
/// floor beside the step as near it, and on each side of a cell of length `c
/// ln(b/a) = ln 2`. Read as the difference of its two edges, a cell of 0.01
/// at `10¹²` was 0.06 off, and one of 100 at a shape of `10⁴` `2·10⁻⁵`.
#[test]
fn a_cell_far_from_the_floor_keeps_its_width() {
    // `(y, floc, h, [ln λ, ln c], [ln P, ∂/∂ln λ, ∂/∂ln c])`.
    let cases = [
        (
            1000000000000.0,
            0.0,
            0.01,
            [27.5, 0.75],
            [-32.52847639970118, 0.6767134559528062, 0.9113362478371989],
        ),
        (
            1000000000000.0,
            0.0,
            0.01,
            [28.5, -0.5],
            [
                -33.853590273436865,
                -0.24847339061624155,
                0.7840818703008484,
            ],
        ),
        (
            1000000000000.0,
            0.0,
            1e-05,
            [27.5, 0.75],
            [-39.43623167868331, 0.6767134559528062, 0.9113362478371989],
        ),
        (
            1000000000000.0,
            0.0,
            100.0,
            [27.6310211, 9.2],
            [-14.82585094236742, 1.56037451662935, 0.9999999751454203],
        ),
        // Long enough for the closed form, `u_b − u_a` past `10⁻⁶ u_b`.
        (
            1000000000000.0,
            0.0,
            256.0,
            [27.631021115928547, 9.210340371976184],
            [-13.875503299473075, 9.7510468541269e-8, 0.9999999999994539],
        ),
        (
            1000000.0,
            0.0,
            0.01,
            [13.5, 0.75],
            [-18.952952542114826, 2.0115896206039694, 0.36532223640809913],
        ),
        (
            50000000.0,
            3.0,
            0.25,
            [17.7, 2.5],
            [-17.676938193640083, 4.855175423087532, 0.8663200110176293],
        ),
        (
            3.0,
            1.0,
            0.25,
            [0.5, 0.4],
            [-2.724745030082102, 0.493359800566333, 0.9021326352682474],
        ),
        (
            3.0,
            1.0,
            1.5,
            [0.5, 0.4],
            [-0.9189140599838939, 0.33774800237361363, 0.8337970517817046],
        ),
        (
            12.0,
            0.0,
            1.0,
            [2.5, 1.1],
            [-2.38794521934719, -0.13250347490411743, 0.9929130587364458],
        ),
        (
            40.0,
            0.0,
            1.0,
            [3.5, 0.4],
            [-4.332565586156759, 0.48536940367217807, 0.9082202538784827],
        ),
    ];
    let mut sides = [0; 2];
    for (y, floc, h, theta, want) in cases {
        let (ll, g) = WeibullLattice { floc, h }.eval(y, &theta).unwrap();
        assert_eq!(ll, lattice_scores(y, floc, theta[0], theta[1], h).1);
        // `c (ln x − ln λ)` holds the logarithms' last places, `c` times, and
        // the score in `ln λ` is `c` times what they move.
        let c = libm::exp(theta[1]);
        let slack = 1e-15 * (8.0 + 8.0 * c * theta[0].abs());
        for ((got, want), by) in [ll, g[0], g[1]].into_iter().zip(want).zip([1.0, c, 1.0]) {
            let slack = slack * by.max(1.0);
            assert!(
                (got - want).abs() <= slack * (1.0 + want.abs()),
                "{y} {h} {c}: {got} {want}"
            );
        }
        let length = c * libm::log1p(h / (y - 0.5 * h - floc));
        sides[usize::from(length > std::f64::consts::LN_2)] += 1;
    }
    assert!(sides.iter().all(|&n| n > 0), "{sides:?}");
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
/// used, and the quadrature has no mass to give: no cell.
#[test]
fn a_cell_far_past_the_near_edges_products_is_refused() {
    assert_eq!(eval_interval(1e306, 9.9e307, &[0.0, 0.0]), None);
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
    let want = [m + std::f64::consts::EULER_GAMMA / c, libm::log(c)];
    let got = WeibullCont { floc }
        .initial_guess(&start, total, 1.0, None)
        .unwrap();
    for k in 0..2 {
        assert!((got[k] - want[k]).abs() < 1e-12, "{got:?} {want:?}");
    }
}

/// The families' boxes: a finite `ln λ` and `c` within `[0.02, 10⁴]`, the
/// bounds included, and both coordinates pinned by the start.
#[test]
fn a_fit_in_its_box_is_finite_and_has_its_shape_in_range() {
    let cont = WeibullCont { floc: 0.0 };
    let lattice = WeibullLattice { floc: 0.0, h: 1.0 };
    let (lo, hi) = (libm::log(C_MIN), libm::log(C_MAX));
    for fam in [&cont as &dyn Family2, &lattice] {
        for theta in [[0.0, 0.0], [5.0, lo], [-5.0, hi]] {
            assert!(fam.theta_in_bounds(&theta, None), "{theta:?}");
        }
        for theta in [
            [f64::INFINITY, 0.0],
            [f64::NAN, 0.0],
            [0.0, lo - 1e-9],
            [0.0, hi + 1e-9],
            [0.0, f64::NAN],
        ] {
            assert!(!fam.theta_in_bounds(&theta, None), "{theta:?}");
        }
        assert_eq!(fam.pinned(&[0.0, 0.0]), [[1.0, 0.0], [0.0, 1.0]]);
    }
}

/// A lattice cell above a floor is the mass on `[y − h/2 − floc, y + h/2 −
/// floc]`, cut at the floor.
#[test]
fn a_lattice_row_is_its_cell_above_the_floor() {
    let fam = WeibullLattice { floc: 1.5, h: 0.5 };
    let theta = [0.2, 0.4];
    for (y, a, b) in [(2.75, 1.0, 1.5), (4.0, 2.25, 2.75), (1.6, 0.0, 0.35)] {
        let (ll, _) = fam.eval(y, &theta).unwrap();
        let (c, s) = (libm::exp(theta[1]), libm::exp(theta[0]));
        let survival = |x: f64| libm::exp(-libm::pow(x / s, c));
        let want = libm::log(survival(a) - survival(b));
        assert!((ll - want).abs() < 1e-12, "{y}: {ll} {want}");
    }
}

/// The lattice's information is the expected outer product of the cells'
/// scores, `Σ_k p_k g_k g_kᵀ` over the grid `floc + k h` (the first cell from
/// the floor to `h/2`), and the continuous information where the lattice is
/// fine against the spread.
#[test]
fn the_lattice_information_is_the_cells_expected_score_square() {
    for (floc, h, scale, c) in [
        (0.0, 1.0, 2.0, 1.5),
        (3.0, 2.0, 2.0, 2.5),
        (0.0, 5.0, 3.0, 4.0),
        (0.0, 0.6, 2.0, 8.0),
        (0.0, 0.3, 30.0, 6.0),
        (1.0, 0.2, 4.0, 3.0),
        (0.0, 1.0, 10.0, 4.0),
    ] {
        let fam = WeibullLattice { floc, h };
        let theta = [libm::log(scale), libm::log(c)];
        let got = fam.info(&theta).unwrap();
        let mut want = [0.0; 3];
        for k in 0..200_000 {
            let y = floc + k as f64 * h;
            let (a, b) = ((y - 0.5 * h - floc).max(0.0), y + 0.5 * h - floc);
            let u = |x: f64| libm::pow(x / scale, c);
            let p = libm::exp(-u(a)) - libm::exp(-u(b));
            if p > 0.0 {
                let (_, g) = fam.eval(y, &theta).unwrap();
                want[0] += p * g[0] * g[0];
                want[1] += p * g[0] * g[1];
                want[2] += p * g[1] * g[1];
            }
            if u(a) > 40.0 {
                break;
            }
        }
        for i in 0..3 {
            assert!(
                (got[i] - want[i]).abs() < 2e-3 * want[0].abs().max(want[2].abs()),
                "{floc} {h} {scale} {c} {i}: {got:?} {want:?}"
            );
        }
    }
}

/// A shape of 0, or a scale past the doubles, gives no information.
#[test]
fn a_shape_or_scale_outside_the_doubles_has_no_lattice_information() {
    let fam = WeibullLattice { floc: 0.0, h: 1.0 };
    for theta in [[0.0, -800.0], [0.0, 800.0], [800.0, 0.0], [-800.0, 0.0]] {
        assert_eq!(fam.info(&theta), None, "{theta:?}");
    }
}

/// The lattice start's first guess: `c = π / √(6 v)` within `[0.1, 100]` and
/// `ln λ = m + γ/c`, `m` and `v` the weighted mean and variance of `ln x`
/// above the floor, `x` floored at `h/4` in the logs; no guess from one
/// value.
#[test]
fn the_lattice_guess_is_the_moment_fit_of_the_floored_logs() {
    let (floc, h) = (1.0, 2.0);
    let fam = WeibullLattice { floc, h };
    let rows = [(1.0, 1.0), (3.0, 2.0), (5.0, 0.5), (9.0, 1.5)];
    let total: f64 = rows.iter().map(|r| r.1).sum();
    let logs = |y: f64| libm::log((y - floc).max(0.0).max(0.25 * h));
    let m = rows.iter().map(|&(y, w)| w * logs(y)).sum::<f64>() / total;
    let v = rows
        .iter()
        .map(|&(y, w)| w * libm::pow(logs(y) - m, 2.0))
        .sum::<f64>()
        / total;
    let c = (std::f64::consts::PI / libm::sqrt(6.0 * v)).clamp(0.1, 100.0);
    let mut start = Start::default();
    for (y, w) in rows {
        start.push(y, w, 100);
    }
    let got = fam.initial_guess(&start, total, 1.0, None).unwrap();
    let want = [m + std::f64::consts::EULER_GAMMA / c, libm::log(c)];
    for k in 0..2 {
        assert!((got[k] - want[k]).abs() < 1e-12, "{got:?} {want:?}");
    }
    let mut one = Start::default();
    for w in [1.0, 2.0] {
        one.push(5.0, w, 100);
    }
    assert_eq!(fam.initial_guess(&one, 3.0, 1.0, None), None);
}

/// A lattice fine against the spread has the continuous information itself:
/// less than 1e-4 of the mass in the first cell and `h` under `0.15 λ/c`.
#[test]
fn a_fine_lattice_has_the_continuous_information() {
    for (h, scale, c) in [(0.35, 10.0, 4.0), (0.3, 10.0, 3.0)] {
        let theta = [libm::log(scale), libm::log(c)];
        let f0 = 1.0 - libm::exp(-libm::pow(0.5 * h / scale, c));
        assert!(f0 < 1e-4 && h < 0.15 * scale / c);
        let got = WeibullLattice { floc: 0.0, h }.info(&theta).unwrap();
        assert_eq!(got, expected_info(theta[1]), "{h} {scale} {c}");
    }
}

/// Values that the floor makes one in the logs, while they differ, give the
/// guess the shape 1.
#[test]
fn a_lattice_guess_with_no_spread_in_the_logs_takes_the_shape_one() {
    let fam = WeibullLattice { floc: 0.0, h: 2.0 };
    let mut start = Start::default();
    for y in [0.0, 0.3] {
        start.push(y, 1.0, 10);
    }
    let [ln_s, ln_c] = fam.initial_guess(&start, 2.0, 1.0, None).unwrap();
    assert_eq!(ln_c, 0.0);
    let want = libm::log(0.5) + std::f64::consts::EULER_GAMMA;
    assert!((ln_s - want).abs() < 1e-12, "{ln_s} {want}");
}

/// The information is relative to the floor: moved with it, it is unchanged,
/// on a lattice whose tail past the summed cells holds mass.
#[test]
fn the_lattice_information_moves_with_the_floor() {
    let theta = [libm::log(100.0), libm::log(0.5)];
    let at = |floc: f64| WeibullLattice { floc, h: 1.0 }.info(&theta).unwrap();
    assert_eq!(at(0.0), at(64.0));
}

/// A value at the mean does not end the guess.
#[test]
fn a_lattice_guess_takes_a_value_at_the_mean() {
    let fam = WeibullLattice { floc: 0.0, h: 1.0 };
    let mut start = Start::default();
    for y in [1.0, 3.0, 5.0] {
        start.push(y, 1.0, 10);
    }
    assert!(fam.initial_guess(&start, 3.0, 1.0, None).is_some());
}
