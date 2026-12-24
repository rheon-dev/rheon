//! Tests that pin behaviour a mutation run found no other test holding.

use super::fit::Fitted;
use super::*;
use crate::oracle;

fn sigma(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

/// The slide's expansion centre for two classes is three damped Newton
/// steps of Firth's logistic fit in `theta = beta_1 - beta_0`, solved with
/// the whole prior curvature `R m` at the mean row, not the top-up's
/// pseudo-rows (0 here, both classes holding more than `R/2` rows):
///
/// ```text
/// g = sum v (y - p) x + sum h (1/2 - p) x - (0, ridge theta_1 / 2),   h = v p (1-p) x'H^-1 x
/// H = sum v p (1-p) x x' + R q (1-q) xbar xbar' + diag(0, ridge / 2)
/// theta <- theta + 0.7 min(1, 2 / |H^-1 g|) H^-1 g
/// ```
///
/// (`ridge = R s`, `s` the feature's spread, `m = 1` at unit weights).
#[test]
fn the_slides_expansion_centre_is_firths_under_the_whole_prior_curvature() {
    let xs = [0.3, -1.2, 0.8, 2.0, -0.4, 1.1, -2.2, 0.6, -0.9, 1.7];
    let ys = [0, 0, 1, 1, 0, 1, 0, 1, 1, 1];
    let r = 4.0;
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: 1,
        n_classes: 2,
        ridge: r,
        ..MultinomialCfg::default()
    })
    .unwrap();
    for (&x, &y) in xs.iter().zip(&ys) {
        m.step(&[x], &[Some(f64::from(y))], 1.0, 1.0);
    }
    assert_eq!(m.buffered(), 10, "no try yet: every row is held");

    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let spread = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
    let ridge = r * spread;
    let start = [0.2, 1.5];
    let fitted = Fitted {
        params: vec![-start[0] / 2.0, -start[1] / 2.0, start[0] / 2.0, start[1] / 2.0],
        grams: Vec::new(),
        info: Vec::new(),
        passes: 1,
        converged: true,
    };
    let got = m.firth_freeze(&fitted, &[1.0; 10], &[ridge], &[0.0, 0.0], 1.0);

    let mut theta = start;
    for _ in 0..3 {
        let p = |x: f64| sigma(theta[0] + theta[1] * x);
        let q = p(mean);
        let mut h = [0.0; 4];
        for &x in &xs {
            let (xt, v) = ([1.0, x], p(x) * (1.0 - p(x)));
            for i in 0..2 {
                for j in 0..2 {
                    h[2 * i + j] += v * xt[i] * xt[j];
                }
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                h[2 * i + j] += r * q * (1.0 - q) * [1.0, mean][i] * [1.0, mean][j];
            }
        }
        h[3] += ridge / 2.0;
        let mut g = [0.0, -ridge * theta[1] / 2.0];
        for (&x, &y) in xs.iter().zip(&ys) {
            let (xt, pi) = ([1.0, x], p(x));
            let lev = pi * (1.0 - pi) * oracle::quad_form(&h, &xt);
            for i in 0..2 {
                g[i] += (f64::from(y) - pi + lev * (0.5 - pi)) * xt[i];
            }
        }
        let step = oracle::solve(&h, &g);
        let damp = 0.7 * (2.0 / step[0].hypot(step[1])).min(1.0);
        theta = [theta[0] + damp * step[0], theta[1] + damp * step[1]];
    }
    for e in 0..2 {
        let have = got[2 + e] - got[e];
        assert!((have - theta[e]).abs() < 1e-12, "{e}: {have} against {}", theta[e]);
        assert!((got[e] + got[2 + e]).abs() < 1e-12, "centred: {got:?}");
    }
}

/// The factor of `G + P` is kept from row to row: a step of the recursion
/// writes into the matrix the row before factored, allocating none. A new
/// matrix is made while the old one is alive, so it could not sit where the
/// old one did.
#[test]
fn a_row_of_the_recursion_factors_into_the_matrix_it_holds() {
    let mut m = Multinomial::new(MultinomialCfg {
        n_features: 1,
        n_classes: 3,
        ..MultinomialCfg::default()
    })
    .unwrap();
    let row = |i: usize| (((i * 7 % 11) as f64) / 3.0 - 1.5, (i * 5 % 3) as f64);
    // Past the try at 32 learned rows and short of the one at 64, which
    // installs a batch fit in place of a step.
    for i in 0..34 {
        let (x, y) = row(i);
        m.step(&[x], &[Some(y)], 1.0, 1.0);
    }
    assert!(m.start.installed && m.work.read_ok);
    let held = m.work.ld.as_ref().as_ptr();
    for i in 34..60 {
        let (x, y) = row(i);
        m.step(&[x], &[Some(y)], 1.0, 1.0);
        assert!(m.work.read_ok);
        assert_eq!(m.work.ld.as_ref().as_ptr(), held, "row {i}");
    }
}

/// Every pivot of the dense factor is held to `1e-12` of its own diagonal,
/// at any scale: a column as far from the one before as `1 - c^2 = 1e-13`
/// is refused on a diagonal of `1e8`, and one at `1 - c^2 = 1/2` is taken on
/// a diagonal of `1e-8`.
#[test]
fn the_dense_factors_pivot_floor_is_a_share_of_the_pivots_own_diagonal() {
    let mut work = crate::solve::CholWork::default();
    let mut factors = |d: f64, gap: f64| {
        let c = (1.0 - gap).sqrt();
        let mut ld = faer::Mat::from_fn(2, 2, |i, j| if i == j { d } else { d * c });
        fit::factor_dense_in_place(&mut ld, &mut Vec::new(), &mut work)
    };
    assert!(!factors(1e8, 1e-13), "a pivot under the floor at a large scale");
    assert!(factors(1e-8, 0.5), "a sound pivot at a small scale");
}

/// The columns a triangular solve of order `f` takes at once: as many as
/// keep the recursion's products `(f/2) strip (f/2)` within 4096, one at
/// least and never more than there are; past order 128, all of them, `faer`'s
/// blocked product taking over.
#[test]
fn a_solves_strip_is_the_widest_inside_the_small_product() {
    for f in 1..=200usize {
        for ncols in 1..=40usize {
            let half = f.div_ceil(2);
            let want = if f > 128 {
                ncols
            } else {
                (1..=ncols)
                    .rev()
                    .find(|s| half * half * s <= 4096)
                    .unwrap_or(1)
            };
            assert_eq!(fit::tri_strip(f, ncols), want, "f {f}, {ncols} columns");
        }
    }
}
