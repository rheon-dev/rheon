//! `rls` against its definition: the fit is ridge least squares with a prior
//! of `δ` rows of the learned rows' mean weight `m̄`,
//! `A = Σ w z zᵀ + δ m̄ I`, `b = Σ w z y + δ m̄ β₀`, undecayed; the leverage,
//! the coefficients' variance and the bread's penalty read that `A`.

use super::*;
use crate::{LinearConstraints, OnlineModel, oracle};

const DELTA: f64 = 100.0;
const PRIOR: [f64; 3] = [0.5, -1.0, 2.0];

fn cfg(delta: f64) -> RlsCfg {
    RlsCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        delta,
        coef_prior: Some(vec![PRIOR.to_vec()]),
        min_weight: 0.0,
        constraints: None,
    }
}

/// Row `i` of a stream whose weights move its mean up and down.
fn row(i: usize) -> ([f64; 2], f64, f64) {
    let a = ((i * 37) % 17) as f64 / 8.0 - 1.0;
    let b = ((i * 11) % 13) as f64 / 6.0 - 1.0;
    let y = 0.3 + 1.5 * a - b + ((i * 7) % 5) as f64 / 10.0;
    let w = [4.0, 4.0, 1.0, 0.25, 9.0, 1.0, 1.0, 0.5][i % 8];
    ([a, b], y, w)
}

/// `(A, b)` of the first `n` rows at a prior of `delta m̄`.
fn equations(n: usize, delta: f64) -> (Vec<f64>, Vec<f64>, f64) {
    let mean = (0..n).map(|i| row(i).2).sum::<f64>() / n as f64;
    let (mut a, mut b) = (vec![0.0; 9], vec![0.0; 3]);
    for i in 0..n {
        let (x, y, w) = row(i);
        let z = [1.0, x[0], x[1]];
        for (r, zr) in z.iter().enumerate() {
            b[r] += w * zr * y;
            for (c, zc) in z.iter().enumerate() {
                a[r * 3 + c] += w * zr * zc;
            }
        }
    }
    for r in 0..3 {
        a[r * 3 + r] += delta * mean;
        b[r] += delta * mean * PRIOR[r];
    }
    (a, b, mean)
}

fn learned(n: usize, delta: f64) -> Rls {
    let mut m = Rls::new(cfg(delta)).unwrap();
    for i in 0..n {
        let (x, y, w) = row(i);
        m.step(&x, &[Some(y)], 1.0, w);
    }
    m
}

fn close(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: {got:?}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= tol * w.abs().max(1.0),
            "{what}: {got:?} vs {want:?}"
        );
    }
}

/// The prior is sized at the mean weight of the rows learned as that mean
/// rises and falls. The rule re-sizes it only where it is off by more than a
/// share of the noise; on this stream, at `δ = 100`, every row is past that,
/// the closest by 25 times, so the fit is the definition's after every row.
#[test]
fn the_prior_follows_the_rows_mean_weight_up_and_down() {
    let mut m = Rls::new(cfg(DELTA)).unwrap();
    for i in 0..40 {
        let (x, y, w) = row(i);
        m.step(&x, &[Some(y)], 1.0, w);
        let (a, b, mean) = equations(i + 1, DELTA);
        let got = m.prior_unit();
        close(&[got.0, got.1], &[mean, mean], 1e-12, "mean weight");
        close(
            &m.coefficients()[0],
            &oracle::solve(&a, &b),
            1e-9,
            &format!("row {i}"),
        );
    }
}

/// A prior that no finite factor can be re-sized to is left as it is: `δ m`
/// past the largest double, at the first row or after it.
#[test]
fn a_prior_past_the_doubles_is_not_re_sized() {
    for first in [1.0, 1e50] {
        let mut m = Rls::new(cfg(1e300)).unwrap();
        m.step(&[0.5, 1.0], &[Some(1.0)], 1.0, first);
        m.step(&[1.0, -0.5], &[Some(2.0)], 1.0, 1e50);
        // The prior is still the size it was.
        assert_eq!(m.prior_unit().1, 1.0, "{first:e}");
        close(&m.coefficients()[0], &PRIOR, 1e-6, "the prior's fit");
        assert!(Rls::restore(&m.state()).is_ok(), "{first:e}");
    }
}

/// A shard merge's mean weight sets both the mean and the size the prior is
/// held at; a mean of 1 is kept as none.
#[test]
fn a_merged_mean_weight_is_both_the_mean_and_the_size() {
    let mut m = Rls::new(cfg(DELTA)).unwrap();
    m.set_prior_unit(2.5);
    assert_eq!(m.prior_unit(), (2.5, 2.5));
    m.set_prior_unit(1.0);
    assert!(m.prior_unit.is_none());
}

/// A downdate that would leave a pivot of exactly zero leaves nothing but
/// rounding there, and the factor is untouched.
#[test]
fn a_downdate_to_a_zero_pivot_is_unresolved() {
    let (mut r, mut z) = (vec![2.0], vec![2.0]);
    let (mut u, mut y) = (vec![vec![1.0]], vec![0.5]);
    let out = downdate(&mut r, &mut z, &mut u, &mut y, 0, 1.0);
    assert_eq!(out, crate::own_size::TakenOut::Unresolved);
    assert_eq!((r, u), (vec![2.0], vec![vec![1.0]]));
}

/// A pivot of 0 is no factor to take anything out of: it is refused, not read
/// as one the rounding hides, and the factor is untouched.
#[test]
fn a_downdate_of_a_pivot_of_zero_is_refused() {
    let (mut r, mut z) = (vec![0.0], vec![1.0]);
    let (mut u, mut y) = (vec![vec![1.0]], vec![0.5]);
    let out = downdate(&mut r, &mut z, &mut u, &mut y, 0, 1.0);
    assert_eq!(out, crate::own_size::TakenOut::Refused);
    assert_eq!((r, u), (vec![0.0], vec![vec![1.0]]));
}

/// The two triangular solves give `zᵀA⁻¹z` and `A⁻¹z`; a direction with no
/// pivot adds nothing where the row has no weight in it, and there is no
/// answer where it has.
#[test]
fn the_solves_read_the_factor() {
    let mut m = Rls::new(cfg(DELTA)).unwrap();
    // `R` upper, packed by rows.
    let r = [[2.0, 0.5, -1.0], [0.0, 1.5, 0.75], [0.0, 0.0, 1.25]];
    m.r = vec![r[0][0], r[0][1], r[0][2], r[1][1], r[1][2], r[2][2]];
    let a: Vec<f64> = (0..9)
        .map(|ij| (0..3).map(|k| r[k][ij / 3] * r[k][ij % 3]).sum())
        .collect();
    let z = [1.0, -2.0, 0.5];
    let (mut v, mut u) = (Vec::new(), Vec::new());
    let h = m.solve_gram_in(&z, &mut v, &mut u).expect("full rank");
    close(&[h], &[oracle::quad_form(&a, &z)], 1e-12, "h");
    close(&u, &oracle::solve(&a, &z), 1e-12, "u");
    // The last direction has no pivot.
    let mut m = Rls::new(RlsCfg {
        n_features: 1,
        coef_prior: None,
        ..cfg(DELTA)
    })
    .unwrap();
    m.r = vec![1.0, 0.0, 0.0];
    assert_eq!(m.solve_gram_in(&[1.0, 0.0], &mut v, &mut u), Some(1.0));
    assert_eq!(u, vec![1.0, 0.0]);
    assert_eq!(m.solve_gram_in(&[1.0, 1.0], &mut v, &mut u), None);
}

/// The Kish size is read only where the floor is one of Kish's sizes:
/// `(Σw)² / Σw²`, the same for every target.
#[test]
fn a_targets_kish_size_is_read_under_the_kish_floor() {
    let mut m = Rls::new(RlsCfg {
        n_targets: 2,
        coef_prior: None,
        ..cfg(DELTA)
    })
    .unwrap();
    for w in [1.0, 3.0] {
        m.step(&[0.5, 1.0], &[Some(1.0), Some(2.0)], 1.0, w);
    }
    let mut out = vec![9.0];
    assert!(!m.min_weight_kish());
    assert!(!m.target_kish_into(&mut out));
    assert!(out.is_empty());
    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
    assert!(m.target_kish_into(&mut out));
    close(&out, &[1.6, 1.6], 1e-12, "kish");
}

/// `(leverage, A⁻¹z, diag A⁻¹)` of a row not yet seen, each read off `A`
/// without decay; no number before any row, or where a step leaves nothing.
#[test]
fn the_leverage_of_a_row_is_read_off_the_equations() {
    let read = |m: &Rls, x: &[f64], d_clock: f64| {
        let (mut h, mut g, mut d) = (Vec::new(), Vec::new(), Vec::new());
        assert!(m.row_gram_leverage_into(x, d_clock, true, &mut h, &mut g, &mut d));
        (h, g, d)
    };
    let fresh = Rls::new(cfg(DELTA)).unwrap();
    let (h, g, d) = read(&fresh, &[0.5, 1.0], 1.0);
    assert!(h.iter().chain(&g).chain(&d).all(|v| v.is_nan()), "{h:?}");
    let m = learned(12, DELTA);
    let (a, _, _) = equations(12, DELTA);
    let x = [0.75, -2.0];
    let z = [1.0, x[0], x[1]];
    let (h, g, d) = read(&m, &x, 1.0);
    close(&h, &[oracle::quad_form(&a, &z)], 1e-9, "h");
    close(&g, &oracle::solve(&a, &z), 1e-9, "g");
    let inv = oracle::inverse(&a);
    close(&d, &[inv[0], inv[4], inv[8]], 1e-9, "diag");
}

/// The coefficients' variance under a linear equality, per unit of noise:
/// `(Σw² / Σw) diag(A⁻¹ − A⁻¹c (cᵀA⁻¹c)⁻¹ cᵀA⁻¹)`.
#[test]
fn a_constrained_fits_variance_is_the_projected_inverses() {
    let mut c = cfg(DELTA);
    c.coef_prior = None;
    c.constraints = Some(LinearConstraints {
        matrix: vec![vec![1.0, 1.0]],
        rhs: vec![1.0],
    });
    let mut m = Rls::new(c).unwrap();
    for i in 0..12 {
        let (x, y, _) = row(i);
        m.step(&x, &[Some(y)], 1.0, 3.0);
    }
    // Weights of 3: `A = 3 (Σ z zᵀ + δ I)`, and `Σw² / Σw = 3`.
    let mut a = vec![0.0; 9];
    for i in 0..12 {
        let (x, _, _) = row(i);
        let z = [1.0, x[0], x[1]];
        for r in 0..9 {
            a[r] += 3.0 * z[r / 3] * z[r % 3];
        }
    }
    for r in 0..3 {
        a[r * 3 + r] += 3.0 * DELTA;
    }
    let inv = oracle::inverse(&a);
    let along = [inv[1] + inv[2], inv[4] + inv[5], inv[7] + inv[8]];
    let norm = along[1] + along[2];
    let want: Vec<f64> = (0..3)
        .map(|i| 3.0 * (inv[i * 4] - along[i] * along[i] / norm))
        .collect();
    let Some(crate::CoefVariance::PerNoise(got)) = m.coef_variance() else {
        panic!("a variance");
    };
    close(&got[0], &want, 1e-9, "variance");
}

/// The bread's penalty is the prior's diagonal, `δ T m`: `T` the decay the
/// prior has taken, `m` the rows' mean weight; one list a target.
#[test]
fn the_breads_penalty_is_the_priors_diagonal() {
    let mut c = cfg(3.0);
    c.n_targets = 2;
    c.coef_prior = None;
    c.decay = Decay::Halflife(200.0);
    let mut m = Rls::new(c).unwrap();
    let mut out = vec![9.0];
    // Before any row the prior is whole, at rows of weight 1.
    assert!(m.bread_penalty_into(0, 1.0, &mut out));
    assert_eq!(out, vec![3.0; 3]);
    for i in 0..20 {
        let (x, y, _) = row(i);
        m.step(&x, &[Some(y), Some(-y)], 1.0, 5.0);
    }
    // Twenty steps of one clock unit at a half-life of 200.
    let want = [3.0 * (-20.0f64 / 200.0).exp2() * 5.0; 3];
    for slot in [0, 1] {
        assert!(m.bread_penalty_into(slot, 1.0, &mut out), "{slot}");
        close(&out, &want, 1e-12, "penalty");
    }
    assert!(!m.bread_penalty_into(2, 1.0, &mut out));
    // A state saved before the decays' product was kept has no penalty.
    m.faded = None;
    assert!(!m.bread_penalty_into(0, 1.0, &mut out));
}

/// A saved mean weight, and the size the prior is held at, are each a finite
/// positive number.
#[test]
fn a_state_with_no_usable_mean_weight_is_refused() {
    let mut m = learned(3, DELTA);
    let with = |m: &mut Rls, mean: f64, sized: f64| {
        m.prior_unit = Some(PriorUnit { mean, sized });
        Rls::restore(&m.state()).is_ok()
    };
    assert!(with(&mut m, 2.0, 3.0));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(!with(&mut m, bad, 3.0), "mean {bad}");
        assert!(!with(&mut m, 2.0, bad), "sized {bad}");
    }
}

/// A constrained state restores with its coefficients, all numbers; a row of
/// them part number, part not, is one no stream writes.
#[test]
fn a_constrained_state_restores() {
    let mut c = cfg(DELTA);
    c.constraints = Some(LinearConstraints {
        matrix: vec![vec![1.0, 1.0]],
        rhs: vec![1.0],
    });
    let mut m = Rls::new(c).unwrap();
    for i in 0..6 {
        let (x, y, w) = row(i);
        m.step(&x, &[Some(y)], 1.0, w);
    }
    assert!(Rls::restore(&m.state()).is_ok());
    m.beta[0][1] = f64::NAN;
    assert!(Rls::restore(&m.state()).is_err());
}

/// The mean weight and the size the prior is held at are kept apart: a prior
/// too light to be worth re-sizing keeps its size as the mean moves, or comes
/// back to 1; both at 1 is kept as nothing.
#[test]
fn a_mean_and_a_size_of_one_alone_is_kept() {
    let after = |delta: f64, weights: &[f64]| {
        let mut m = Rls::new(cfg(delta)).unwrap();
        for &w in weights {
            m.step(&[0.5, 1.0], &[Some(1.0)], 1.0, w);
        }
        m.prior_unit.map(|p| (p.mean, p.sized))
    };
    assert_eq!(after(1e-12, &[1.0, 3.0]), Some((2.0, 1.0)));
    assert_eq!(after(1e-12, &[0.5, 1.5]), Some((1.0, 0.5)));
    assert_eq!(after(DELTA, &[0.5, 1.5]), None);
}

/// A step that leaves nothing of one row's weight has no leverage to read.
#[test]
fn a_step_that_forgets_the_only_row_reads_no_leverage() {
    let mut c = cfg(DELTA);
    c.decay = Decay::Halflife(1.0);
    let mut m = Rls::new(c).unwrap();
    m.step(&[0.5, 1.0], &[Some(1.0)], 1.0, 1.0);
    let (mut h, mut g, mut d) = (Vec::new(), Vec::new(), Vec::new());
    assert!(m.row_gram_leverage_into(&[1.0, 1.0], 1e30, true, &mut h, &mut g, &mut d));
    assert!(h.iter().chain(&g).chain(&d).all(|v| v.is_nan()), "{g:?}");
}

/// A re-size whose strength is 0 in the doubles is not made, and the prior
/// keeps the size it had. Two rows learned late, each counting for almost
/// nothing: the first sizes the prior at its own weight, `1e100`; the second,
/// one half-life on, takes the mean down to about `1e85`. The re-size is due,
/// but `δ T`, the smallest double halved, is 0.
#[test]
fn a_re_size_of_no_strength_leaves_the_prior_s_size() {
    let mut c = cfg(f64::from_bits(1));
    c.coef_prior = None;
    c.decay = Decay::Halflife(1.0);
    let mut m = Rls::new(c).unwrap();
    let late = |m: &mut Rls, own: f64, age: f64, d_clock: f64| {
        m.hold_row_age(age, 1000.0);
        m.step(&[0.5, 1.0], &[Some(1.0)], d_clock, own * age);
    };
    late(&mut m, 1e100, 1e-310, 0.0);
    assert_eq!(m.prior_unit().1, 1e100);
    late(&mut m, 1e85, 1e-295, 1.0);
    let (mean, sized) = m.prior_unit();
    assert!((1e84..1e86).contains(&mean), "{mean:e}");
    assert_eq!(sized, 1e100);
}
