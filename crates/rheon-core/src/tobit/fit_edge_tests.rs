//! `tobit`'s row arithmetic where it changes form, and past what a double
//! holds.

use super::*;

/// `ln Φ(a)` alone is the number the reading with derivatives gives, to the
/// bit, at each switch of its form and beside it.
#[test]
fn ln_cdf_alone_is_the_readings_to_the_bit() {
    for a in [-5.0, 0.0, -0.0] {
        for a in [f64::next_down(a), a, f64::next_up(a)] {
            assert_eq!(ln_cdf(a).to_bits(), ln_cdf_at(a).ln.to_bits(), "{a:e}");
        }
    }
}

/// A row whose log-likelihood passes the largest double is no reading, though
/// its score and information are numbers.
#[test]
fn a_row_whose_likelihood_is_not_a_number_is_not_read() {
    assert!(read_row(0.0, 1.0, 1e200, EXACT).is_none());
    let far = read_row(0.0, 1.0, 1e150, EXACT).unwrap();
    assert_eq!((far.g, far.c), (1e150, 1.0));
}

/// The likelihood is read only where `θ` is a number above 0, though rows all
/// censored read as well at a negative one.
#[test]
fn the_likelihood_is_read_only_at_a_theta_above_zero() {
    let d = Design {
        nf: 0,
        icpt: true,
        two: false,
    };
    let rows = [1.0, LEFT, 1.0, -0.5, RIGHT, 2.0];
    let mut wk = Work::default();
    for theta in [-1.0, 0.0, f64::INFINITY, f64::NAN] {
        let got = evaluate(&d, &rows, 1.0, None, &[0.3, theta], true, &mut wk);
        assert!(got.is_none(), "{theta}: {got:?}");
    }
    assert!(evaluate(&d, &rows, 1.0, None, &[0.3, 0.5], true, &mut wk).is_some());
}

/// The yardstick is the diagonal of the information the rows would carry were
/// each seen exactly, at its target or its bracket's midpoint, `Σ v z_i²` and
/// for `θ`, `Σ v (t² + 1/θ²)`; the frozen rows add their own information's,
/// `n/θ²` of it for `θ`.
#[test]
fn the_yardstick_is_the_information_of_the_rows_seen_exactly() {
    let d = Design {
        nf: 1,
        icpt: true,
        two: true,
    };
    // Rows `[x, t, t₂, kind, weight]`.
    let rows = [
        [0.5, 1.0, 1.0, EXACT, 2.0],
        [-1.0, 0.25, 0.25, LEFT, 1.5],
        [2.0, 0.7, 0.7, RIGHT, 0.5],
        [1.0, -0.5, 1.9, INTERVAL, 1.25],
    ];
    let (psi, decay) = ([0.3, -0.4, 1.7], 0.5);
    let theta: f64 = 1.7;
    // The frozen rows' `G̃`, packed lower, and their exact rows' weight.
    let gram = [3.0, 0.2, 2.0, -0.1, 0.3, 4.0];
    let score = [0.1, -0.2, 0.3];
    let frozen = Frozen {
        gram: &gram,
        score: &score,
        exact: 2.5,
    };
    let mut want = [3.0, 2.0, 4.0 + 2.5 / (theta * theta)];
    for [x, t, t2, _, w] in rows {
        let (v, mid) = (decay * w, 0.5 * (t + t2));
        want[0] += v;
        want[1] += v * x * x;
        want[2] += v * (mid * mid + 1.0 / (theta * theta));
    }
    let mut wk = Work::default();
    evaluate(
        &d,
        rows.as_flattened(),
        decay,
        Some(frozen),
        &psi,
        true,
        &mut wk,
    )
    .unwrap();
    for (got, want) in wk.yard.iter().zip(want) {
        assert!((got - want).abs() <= 1e-13 * want, "{got} {want}");
    }
}

/// The frozen rows stand for `h'ψ − ½ ψ'G̃ψ + n ln θ` beside the rows held:
/// its value, its gradient `h − G̃ψ + (n/θ) e_θ` and its information `G̃ +
/// (n/θ²) e_θe_θ'`, `G̃` packed lower.
#[test]
fn the_frozen_rows_add_their_quadratic_its_gradient_and_its_information() {
    let d = Design {
        nf: 1,
        icpt: true,
        two: false,
    };
    let rows = [0.5, 1.0, EXACT, 2.0, -1.0, 0.25, LEFT, 1.5];
    let psi = [0.3, -0.4, 1.7];
    let full = [[3.0, 0.2, -0.1], [0.2, 2.0, 0.3], [-0.1, 0.3, 4.0]];
    let gram = [3.0, 0.2, 2.0, -0.1, 0.3, 4.0];
    let score = [0.7, -0.2, 0.9];
    let n = 2.5;
    let frozen = Frozen {
        gram: &gram,
        score: &score,
        exact: n,
    };
    let (mut alone, mut wk) = (Work::default(), Work::default());
    let without = evaluate(&d, &rows, 0.5, None, &psi, true, &mut alone).unwrap();
    let with = evaluate(&d, &rows, 0.5, Some(frozen), &psi, true, &mut wk).unwrap();
    let theta = psi[2];
    let g_psi: Vec<f64> = full
        .iter()
        .map(|row| row.iter().zip(psi).map(|(g, p)| g * p).sum())
        .collect();
    let quad: f64 = (0..3)
        .map(|i| score[i] * psi[i] - 0.5 * psi[i] * g_psi[i])
        .sum();
    let want = without + quad + n * theta.ln();
    assert!((with - want).abs() <= 1e-13, "{with} {want}");
    for i in 0..3 {
        let barrier = if i == 2 { n / theta } else { 0.0 };
        let want = alone.grad[i] + score[i] - g_psi[i] + barrier;
        assert!((wk.grad[i] - want).abs() <= 1e-13, "grad {i}");
        for m in 0..=i {
            let barrier = if i == 2 && m == 2 {
                n / (theta * theta)
            } else {
                0.0
            };
            let want = alone.info[at(i, m)] + full[i][m] + barrier;
            assert!((wk.info[at(i, m)] - want).abs() <= 1e-13, "info {i} {m}");
        }
    }
}

/// A likelihood is no reading where its value is no number, nor, with its
/// derivatives asked for, where one of them is none; asked for alone, it does
/// not read the derivatives a call before left.
#[test]
fn a_likelihood_or_derivative_past_a_double_is_no_reading() {
    let d = Design {
        nf: 1,
        icpt: true,
        two: false,
    };
    let mut wk = Work::default();
    // The value and the score are numbers, `x²` in the information is not.
    let rows = [1e200, 1.0, EXACT, 1.0];
    let psi = [0.0, 0.0, 1.0];
    assert!(evaluate(&d, &rows, 1.0, None, &psi, true, &mut wk).is_none());
    assert!(evaluate(&d, &rows, 1.0, None, &psi, false, &mut wk).is_some());
    // The derivatives are numbers, the value, `v e²/2`, is not.
    let rows = [0.0, 0.0, EXACT, 1e300];
    let psi = [1e5, 0.0, 1.0];
    let mut wk = Work::default();
    assert!(evaluate(&d, &rows, 1.0, None, &psi, true, &mut wk).is_none());
    assert!(wk.grad.iter().chain(&wk.info).all(|v| v.is_finite()));
}
