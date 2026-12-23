//! What a row or a fit costs, held where an output cannot show it: a slower
//! root finder, an unpreconditioned solve and a damped Newton step all reach
//! the same numbers.

use super::fit::{CG_PRODUCTS, Problem, Scratch, exact_scale};
use super::tests::{buffer, moments, rows};
use super::*;

fn count(c: &'static std::thread::LocalKey<std::cell::Cell<usize>>) -> usize {
    c.with(std::cell::Cell::get)
}

/// The step length of a row whose `ψ'` is flat and high on the left of its
/// root and flat and low on the right: two classes, `z = (−a, 0)`,
/// `dz = (2a, 0)`, the row of the first. Its root is closed form, `σ(−a +
/// 2at) = σ(−a) + gd/2a`. Plain regula falsi holds the left end and moves the
/// right one by a thousandth a pass, past 100; the Illinois form halves the
/// held end's value until the secant crosses, and is superlinear from there,
/// so it takes fewer passes than the 40 that bisection takes from `[0, 1]` to
/// the width 1e-12 the search stops at.
#[test]
fn the_exact_step_of_a_flat_tailed_row_takes_fewer_passes_than_bisection() {
    let sigma = |v: f64| 1.0 / (1.0 + (-v).exp());
    let mut s = Scratch::default();
    for a in [8.0, 20.0, 40.0] {
        for share in [0.999, 0.9, 0.5] {
            let gd = share * 2.0 * a;
            let n = count(&super::fit::EXACT_PASSES_TAKEN);
            let t = exact_scale(
                &[-a, 0.0],
                &[2.0 * a, 0.0],
                0,
                1.0,
                &[0.0, 0.0],
                &[0.0, 0.0],
                &[0.0, 0.0],
                gd,
                0.0,
                &mut s,
            );
            let p = sigma(-a) + gd / (2.0 * a);
            let want = (a + (p / (1.0 - p)).ln()) / (2.0 * a);
            assert!((t - want).abs() < 1e-9, "{a} {share}: {t} {want}");
            let taken = count(&super::fit::EXACT_PASSES_TAKEN) - n;
            assert!(taken < 40, "{a} {share}: {taken} passes");
        }
    }
}

/// The full step where `ψ'` is still positive there, and where `gd` is no
/// positive finite number: no search.
#[test]
fn the_exact_step_is_whole_without_a_root_inside() {
    let mut s = Scratch::default();
    for gd in [0.0, -1.0, f64::NAN, f64::INFINITY, 30.0] {
        let n = count(&super::fit::EXACT_PASSES_TAKEN);
        let t = exact_scale(
            &[-1.0, 0.0],
            &[2.0, 0.0],
            0,
            1.0,
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            gd,
            0.0,
            &mut s,
        );
        assert_eq!(t, 1.0, "{gd}");
        assert_eq!(count(&super::fit::EXACT_PASSES_TAKEN), n, "{gd}");
    }
}

/// With two classes each block preconditioner is the information's own
/// inverse on the sum-to-zero plane: `p₁(1 − p₁) = p₂(1 − p₂)`, so a block
/// `Σ v p(1 − p) x̄x̄' / s` at `s = 1/2` plus the ridge is what a Hessian
/// product on `(u, −u)` applies to `u`. Conjugate gradients then solve each
/// Newton direction in one product (two where the first leaves its rounding
/// above the stop), where without the preconditioner they take one a
/// distinct eigenvalue, 5 here. Newton itself converges quadratically from
/// 0: under 15 passes, where a damped step gains a fixed share a pass and
/// takes over 30 to bring the decrement under 1e-20 of the fit's weight.
#[test]
fn a_two_class_fit_solves_each_direction_in_one_product() {
    let beta = vec![vec![0.0; 5], vec![0.3, 0.8, -0.5, 0.4, -0.2]];
    let mut data = rows(11, 600, &beta);
    for (x, _) in &mut data {
        for (xi, unit) in x.iter_mut().zip([10.0, 1.0, 0.1, 3.0]) {
            *xi *= unit;
        }
    }
    let (mean, spread) = moments(&data, 4);
    let ridge: Vec<f64> = spread.iter().map(|s| 1.0 * s).collect();
    let rows_b = buffer(&data);
    let v = vec![1.0; data.len()];
    let kappa = [0.5, 0.5];
    let prob = Problem {
        icpt: true,
        k: 4,
        nc: 2,
        n_off: 0,
        rows: &rows_b,
        width: 7,
        v: &v,
        prior: Prior {
            weight: 1.0,
            kappa: &kappa,
            age: 1.0,
            mean: &mean,
            off: &[],
            ridge: &ridge,
        },
        s_cut: 0.5,
        frozen: None,
    };
    let n = count(&CG_PRODUCTS);
    let fitted = prob.fit(&vec![0.0; prob.m()]);
    assert!(fitted.converged);
    let passes = fitted.passes as usize;
    assert!(passes < 15, "{passes} passes");
    let products = count(&CG_PRODUCTS) - n;
    assert!(products >= passes - 1, "{products} products");
    assert!(
        products <= 2 * passes,
        "{products} products, {passes} passes"
    );
}
