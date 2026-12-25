//! The pieces a row's predictive is built from, on their own: the prior's
//! pull and the scatter's two forms, the hazard's branches, the data's
//! prior, and the Student-t predictive at sizes where the plain forms
//! overflow.

use super::tests::cfg;
use super::*;
use crate::OnlineModel;

fn near(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol * want.abs().max(1.0),
        "{what}: {got} vs {want}"
    );
}

/// `(κ₀n/κₙ) a b`, and where `κ₀ n` overflows, `(κ₀/κₙ) n a b`.
#[test]
fn the_priors_pull_is_the_product_and_stays_finite() {
    assert_eq!(pull(2.0, 3.0, 5.0, 7.0, 11.0), 2.0 * 3.0 / 5.0 * 7.0 * 11.0);
    near(
        pull(1e307, 100.0, 5e306, 2.0, 3.0),
        1200.0,
        1e-14,
        "overflow",
    );
}

/// The shared form gives the variance `(ψₙ/νₙ)((κₙ+1)/κₙ)` where it is a
/// number above 0, and nothing where it is 0, negative or infinite, or
/// `νₙ` is not above 0.
#[test]
fn the_shared_scatter_refuses_a_variance_that_is_not_a_number_above_0() {
    let (psin, var) = scatter_shared(2.0, 1.0, 3.0, 4.0, 5.0, 2.0).unwrap();
    near(psin, 2.0 + 1.0 * 3.0 / 4.0 * 4.0, 1e-15, "psi");
    near(var, psin / 5.0 * (5.0 / 4.0), 1e-15, "var");
    for (base, nun) in [(0.0, 5.0), (-1.0, 5.0), (f64::INFINITY, 5.0), (2.0, -5.0)] {
        assert!(
            scatter_shared(base, 1.0, 3.0, 4.0, nun, 0.0).is_none(),
            "{base} {nun}"
        );
    }
}

/// A constant hazard of one row in `h` must leave both branches a chance:
/// an endless one breaks never.
#[test]
fn an_endless_hazard_is_no_hazard() {
    assert!(Branches::per_row(f64::INFINITY).is_none());
    assert!(Branches::per_row(1.0).is_none());
    assert!(Branches::per_row(2.0).is_some());
}

/// A joint with no finite total reads uniform.
#[test]
fn a_joint_of_no_mass_reads_uniform() {
    let p = posterior_of(&[f64::NEG_INFINITY; 4]);
    assert_eq!(p, vec![0.25; 4]);
}

/// The data's prior of one row has no scatter: no 0/0, the diagonal takes
/// the smallest scale the mean allows.
#[test]
fn one_rows_scale_is_the_smallest_the_mean_allows() {
    let rows = [WarmRow {
        x: vec![3.0, -0.5, 0.0],
        hazard: None,
        d_clock: 1.0,
        weight: 0.7,
    }];
    let tiny = 2f64.powi(-52);
    for full in [true, false] {
        let p = DataPrior::of(&rows, 3, full);
        let mut want = vec![0.0; 9];
        want[0] = tiny * 9.0;
        want[4] = tiny;
        want[8] = tiny;
        assert_eq!(p.scale, want, "{full}");
    }
}

/// A row of weight 0 leaves a known-variance run's mean where it was, even
/// where the row's distance from it overflows.
#[test]
fn a_weightless_row_moves_no_mean() {
    let mut run = Run::new_for(1, BocpdEmission::KnownVariance, false);
    run.add_known_var(&[-1e308], 1.0);
    run.add_known_var(&[1e308], 0.0);
    assert_eq!(run.mean, vec![-1e308]);
}

/// A full covariance takes a scalar as `sI`, and a bad scalar is named.
#[test]
fn a_scalar_covariance_prior_is_checked_as_one_number() {
    let with = |v: f64| {
        let c = BocpdCfg {
            prior_scale: Some(vec![v]),
            emission: BocpdEmission::Gaussian,
            prior_nu: None,
            ..cfg(2)
        };
        c.validate().map_err(|e| e.to_string())
    };
    assert!(with(1.0).is_ok());
    let said = with(-2.0).unwrap_err();
    assert!(said.contains("but it is -2"), "{said}");
}

/// Only the known-variance emission takes one variance per feature: the
/// others take one number or a matrix.
#[test]
fn a_vector_of_variances_is_the_known_variance_emissions_alone() {
    for emission in [BocpdEmission::Gaussian, BocpdEmission::Diag] {
        let c = BocpdCfg {
            prior_scale: Some(vec![1.0, 2.0]),
            emission,
            prior_nu: None,
            ..cfg(2)
        };
        let said = c.validate().unwrap_err().to_string();
        assert!(said.contains("has 2 values"), "{said}");
    }
}

/// The density of `t_ν` with location `m` and squared scale `v` at `x`.
fn ln_t(x: f64, m: f64, v: f64, nu: f64) -> f64 {
    let z = (x - m) / v.sqrt();
    libm::lgamma((nu + 1.0) / 2.0)
        - libm::lgamma(nu / 2.0)
        - 0.5 * ((nu * std::f64::consts::PI).ln() + v.ln())
        - 0.5 * (nu + 1.0) * (z * z / nu).ln_1p()
}

fn run_of(d: usize, full: bool, n: f64, mean: f64, m2: f64) -> Run {
    let mut run = Run::new(d, full);
    run.len = n;
    run.n = n;
    run.mean = vec![mean; d];
    run.m2 = if full {
        (0..d * d)
            .map(|ij| if ij / d == ij % d { m2 } else { 0.0 })
            .collect()
    } else {
        vec![m2; d]
    };
    run
}

fn model(d: usize, emission: BocpdEmission, kappa: f64) -> Bocpd {
    Bocpd::new(BocpdCfg {
        emission,
        prior_kappa: kappa,
        prior_scale: Some(vec![1.0]),
        prior_mean: Some(vec![0.0; d]),
        prior_nu: None,
        ..cfg(d)
    })
    .unwrap()
}

/// Per feature the predictive is a Student-t, and several features' log
/// densities add: at prior scales from tiny to huge, through both block
/// sizes of the logarithm.
#[test]
fn a_diagonal_predictive_is_the_sum_of_its_features_densities() {
    let mut work = RunWork::default();
    for d in [1usize, 2, 8, 9, 20] {
        let m = model(d, BocpdEmission::Diag, 1.0);
        for (psi, x) in [(1.0, 1.7), (1e-200, 1e-100), (1e200, 1e100), (1e308, 1e150)] {
            let mut psi0 = vec![0.0; d * d];
            (0..d).for_each(|i| psi0[i * d + i] = psi);
            let psi0 = if d == 1 { vec![psi] } else { psi0 };
            let run = run_of(d, false, 4.0, 0.0, 0.0);
            let xs = vec![x; d];
            let got = m
                .log_predictive(&run, &xs, &vec![0.0; d], &psi0, None, &mut work)
                .unwrap()
                .0;
            let (nu, kn) = (3.0 + 4.0, 1.0 + 4.0);
            let var = psi * ((kn + 1.0) / (nu * kn));
            let want = d as f64 * ln_t(x, 0.0, var, nu);
            near(got, want, 1e-12, &format!("d {d} psi {psi}"));
        }
    }
}

/// A prior precision near the top of the range leaves the same predictive as
/// one that only dwarfs the rows: `κₙ dof` and `κ₀ n` overflow and are
/// taken in ratios.
#[test]
fn a_huge_prior_precision_predicts_as_a_large_one() {
    let mut work = RunWork::default();
    for d in [1usize, 2, 5] {
        for emission in [BocpdEmission::Gaussian, BocpdEmission::Diag] {
            let psi0 = {
                let mut p = vec![0.0; d * d];
                (0..d).for_each(|i| p[i * d + i] = 2.0);
                p
            };
            let full = emission == BocpdEmission::Gaussian;
            let run = run_of(d, full, 100.0, 1.5, 30.0);
            let lp = |kappa: f64, work: &mut RunWork| {
                model(d, emission, kappa)
                    .log_predictive(&run, &vec![0.4; d], &vec![0.0; d], &psi0, None, work)
                    .unwrap()
                    .0
            };
            let (large, huge) = (lp(1e200, &mut work), lp(1e307, &mut work));
            near(huge, large, 1e-12, &format!("{emission:?} d {d}"));
        }
    }
}

/// Past eight features the scales' logs are taken block by block, and a
/// block whose partial product passes through the subnormals is taken one
/// log at a time: a product over all of them at once would keep a few bits
/// there and come back into range with them.
#[test]
fn tiny_scales_that_pass_through_the_subnormals_keep_their_logs() {
    let through = [1e-160, 7.4e-164, 1e160, 1e164, 1.0, 1.0, 1.0, 1.0, 1.0];
    let mut deep = [1e-38; 11];
    deep[8..].copy_from_slice(&[3.3e-16, 1e160, 1e160]);
    for psi in [&through[..], &deep[..]] {
        let d = psi.len();
        let m = model(d, BocpdEmission::Diag, 1.0);
        let mut psi0 = vec![0.0; d * d];
        (0..d).for_each(|i| psi0[i * d + i] = psi[i]);
        let run = run_of(d, false, 4.0, 0.0, 0.0);
        let zeros = vec![0.0; d];
        let got = m
            .log_predictive(&run, &zeros, &zeros, &psi0, None, &mut RunWork::default())
            .unwrap()
            .0;
        let (nu, kn) = (3.0 + 4.0, 1.0 + 4.0);
        let want: f64 = psi
            .iter()
            .map(|p| ln_t(0.0, 0.0, p * (kn + 1.0) / (nu * kn), nu))
            .sum();
        near(got, want, 1e-12, &format!("d {d}"));
    }
}

/// A table's room is four entries a run and four to spare, the next power
/// of two up.
#[test]
fn the_length_terms_room_is_four_entries_a_run() {
    for (runs, room) in [(1, 64), (15, 64), (16, 128), (31, 128), (32, 256)] {
        let mut t = LengthTerms::default();
        t.begin(runs, 1.0, false);
        assert_eq!(t.slots.len(), room, "{runs}");
    }
}

/// The table keyed on `ν` holds half its room and no more: that many are
/// all held, and one past empties it.
#[test]
fn the_terms_keyed_on_nu_fill_to_half_the_room() {
    let mut t = LengthTerms::default();
    t.begin(0, 1.0, false);
    let half = t.slots.len() / 2;
    for round in 0..2 {
        for k in 0..half {
            t.gamma(1.5 + k as f64, 1.0);
        }
        assert_eq!(t.misses, half as u64, "round {round}");
        assert_eq!(t.filled, half);
    }
    assert_eq!(t.hits, half as u64);
    t.gamma(1.5 + half as f64, 1.0);
    assert_eq!(t.filled, 1);
}

/// The predicted mean is summed about the most probable run's mean, so what
/// the posterior's rounding costs it scales with the runs' spread about that
/// run, not with the data's distance from the prior's mean.
#[test]
fn a_mean_far_from_the_prior_keeps_its_digits() {
    let far = 1e9;
    let mut m = Bocpd::new(cfg(1)).unwrap();
    let mut g = super::tests::Normals::new(5);
    let mut worst: f64 = 0.0;
    for row in 0..1500 {
        let p = m.run_posterior();
        let (mut mass, mut about) = (0.0, 0.0);
        for (run, pi) in m.runs.iter().zip(&p) {
            let mean = run.n / (m.cfg.prior_kappa + run.n) * run.mean[0];
            mass += pi;
            about += pi * (mean - far);
        }
        let got = m.step(&[far + g.normal()], &[], 1.0, 1.0).pred[3];
        if row > 0 {
            worst = worst.max((got - far - about / mass).abs());
        }
    }
    assert!(worst < 2e-4, "{worst}");
}

/// The predicted mean follows the data's units: a stream in units a
/// thousand-millionth the size, with its prior, predicts the same means in
/// those units.
#[test]
fn the_predicted_mean_follows_the_datas_units() {
    let unit = 2f64.powi(-30);
    let of = |s: f64| {
        Bocpd::new(BocpdCfg {
            prior_scale: Some(vec![s * s]),
            ..cfg(1)
        })
        .unwrap()
    };
    let (mut one, mut small) = (of(1.0), of(unit));
    let mut g = super::tests::Normals::new(9);
    for row in 0..300 {
        let x = 0.5 + g.normal();
        let want = one.step(&[x], &[], 1.0, 1.0).pred[3];
        let got = small.step(&[x * unit], &[], 1.0, 1.0).pred[3] / unit;
        if row > 0 {
            near(got, want, 1e-9, &format!("row {row}"));
        }
    }
}

/// A prior precision below the normal range leaves a new run's mean without
/// a finite variance, and the row without a predictive, under either form.
#[test]
fn a_vanishing_prior_precision_leaves_a_new_run_no_predictive() {
    for d in [1usize, 2] {
        for emission in [BocpdEmission::Gaussian, BocpdEmission::Diag] {
            let m = model(d, emission, 1e-320);
            let mut psi0 = vec![0.0; d * d];
            (0..d).for_each(|i| psi0[i * d + i] = 2.0);
            let run = run_of(d, emission == BocpdEmission::Gaussian, 0.0, 0.0, 0.0);
            let zeros = vec![0.0; d];
            let got = m.log_predictive(&run, &zeros, &zeros, &psi0, None, &mut RunWork::default());
            assert!(
                got.is_none_or(|(lp, _)| !lp.is_finite()),
                "{emission:?} d {d}: {got:?}"
            );
        }
    }
}

/// The full covariance's `(κₙ + 1)/(κₙ dof)` where `κₙ dof` leaves the
/// normal range and the two ratios are taken in turn: a `dof` near the top
/// overflows the product at an ordinary `κₙ`, and at a subnormal `κ₀` the
/// product is an ordinary number that the ratios would lose. With `Ψ₀ = pI`
/// the matrix read is `p (κₙ + 1)/(κₙ dof) I` (values from mpmath at these
/// doubles), and the density at its mode is the normal's, `−ln 2π − ½ ln|Σ|`,
/// at a `dof` this large.
#[test]
fn the_full_scale_is_taken_as_one_quotient_where_it_can_be_and_in_ratios_where_not() {
    let mut work = RunWork::default();
    for (kappa, nu, rows, p, want) in [
        (1.0, 4e305, 1e4, 4e305, 1.000_099_990_001),
        (1e-320, 1e13, 0.0, 1e-307, 1.000_011_132_941_358),
    ] {
        let m = Bocpd::new(BocpdCfg {
            emission: BocpdEmission::Gaussian,
            prior_kappa: kappa,
            prior_nu: Some(nu),
            ..cfg(2)
        })
        .unwrap();
        let run = run_of(2, true, rows, 0.0, 0.0);
        let psi0 = [p, 0.0, 0.0, p];
        let what = format!("kappa {kappa:e} nu {nu:e}");
        let read = m.log_predictive(&run, &[0.0; 2], &[0.0; 2], &psi0, None, &mut work);
        let normal = -std::f64::consts::TAU.ln() - f64::ln(want);
        near(read.unwrap().0, normal, 1e-12, &what);
        near(work.sigma[0], want, 1e-14, &what);
        near(work.sigma[3], want, 1e-14, &what);
    }
}

/// Where `κₙ dof` overflows because the degrees of freedom are huge, the
/// scale is still `(κₙ+1)/κₙ/dof`: two prior precisions move the predictive
/// at `x = μ₀` by `−½ ln` of the ratio of their `1 + 1/κ₀`. The difference of
/// two is read, not the value: the gamma functions' difference, the same in
/// both, cancels to 0 at these degrees of freedom.
#[test]
fn a_huge_degrees_of_freedom_keeps_the_plus_one_of_the_scale() {
    let lp = |kappa: f64| {
        let m = Bocpd::new(BocpdCfg {
            emission: BocpdEmission::Gaussian,
            prior_kappa: kappa,
            prior_nu: Some(1e305),
            prior_scale: Some(vec![1e305]),
            prior_mean: Some(vec![0.0]),
            ..cfg(1)
        })
        .unwrap();
        let run = run_of(1, true, 0.0, 0.0, 0.0);
        m.log_predictive(
            &run,
            &[0.0],
            &[0.0],
            &[1e305],
            None,
            &mut RunWork::default(),
        )
        .unwrap()
        .0
    };
    let got = lp(1e4) - lp(1e300);
    let want = -0.5 * 1e-4f64.ln_1p();
    assert!((got - want).abs() < 1e-9, "{got} vs {want}");
}

/// A prior precision at the bottom of the range, where `(κₙ+1)/κₙ` alone
/// overflows, still scores a new run: its variance `ψ (κₙ+1)/(κₙ dof)` is
/// finite.
#[test]
fn a_tiny_prior_precision_with_a_finite_variance_scores_the_row() {
    let (kappa, nu, psi) = (1e-309, 20.0, 1e-300);
    let m = Bocpd::new(BocpdCfg {
        emission: BocpdEmission::Gaussian,
        prior_kappa: kappa,
        prior_nu: Some(nu),
        prior_scale: Some(vec![psi]),
        prior_mean: Some(vec![0.0]),
        ..cfg(1)
    })
    .unwrap();
    let run = run_of(1, true, 0.0, 0.0, 0.0);
    let x = 300.0;
    let got = m
        .log_predictive(&run, &[x], &[0.0], &[psi], None, &mut RunWork::default())
        .unwrap()
        .0;
    let want = ln_t(x, 0.0, psi / (kappa * nu), nu);
    assert!((got - want).abs() < 1e-9, "{got} vs {want}");
}

/// `psi0` is public and takes a configuration as it is: a scale of a length
/// that is neither 1, `d` nor `d²` reads as the identity, not as its first
/// number on the diagonal.
#[test]
fn a_prior_scale_of_no_readable_length_reads_as_the_identity() {
    let c = BocpdCfg {
        prior_scale: Some(vec![3.0, 4.0, 5.0]),
        ..cfg(2)
    };
    assert_eq!(c.psi0(), [1.0, 0.0, 0.0, 1.0]);
}
