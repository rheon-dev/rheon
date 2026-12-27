//! The ratio of gammas behind the t's constant, and the classes' sizes.

use super::*;

/// `Γ(z + ½) / Γ(z)` for a whole `z`: `(√π/2)` times `(k − ½)/(k − 1)` for
/// `k` from 2 to `z`, by `Γ(x + 1) = x Γ(x)` from `z = 1`.
fn gamma_ratio(z: u32) -> f64 {
    (2..=z).fold(std::f64::consts::PI.sqrt() / 2.0, |r, k| {
        r * (f64::from(k) - 0.5) / (f64::from(k) - 1.0)
    })
}

/// `half_step` is `ln Γ(z + ½) − ln Γ(z) − ½ ln z`, stepped up below 16 and
/// from its series above, to the exact value's rounding.
#[test]
fn half_a_step_of_the_gamma_is_its_exact_value() {
    for z in [1, 2, 5, 15, 16, 17, 20, 33] {
        let want = gamma_ratio(z).ln() - 0.5 * f64::from(z).ln();
        let got = half_step(f64::from(z));
        assert!((got - want).abs() < 6e-15, "{z}: {got} against {want}");
    }
}

/// A class's size is Kish's count of its rows, `(Σw)² / Σw²`, 0 for a class
/// of no weight; the whole is `1 / Σ π² / n` over the classes with a share.
#[test]
fn a_classes_size_is_kishs_count_and_none_is_none() {
    let weights = [[3.0, 1.0].as_slice(), &[2.0, 2.0, 2.0], &[]];
    let classes: Vec<EwCov> = weights
        .iter()
        .map(|w| {
            let mut c = EwCov::new(1);
            for &w in *w {
                c.update(&[1.0], 1.0, w);
            }
            c
        })
        .collect();
    let want: Vec<f64> = weights
        .iter()
        .map(|w| {
            let (s, q): (f64, f64) = w.iter().fold((0.0, 0.0), |(s, q), w| (s + w, q + w * w));
            if q > 0.0 { s * s / q } else { 0.0 }
        })
        .collect();
    let shares = [4.0, 6.0, 0.0];
    let mut of = Vec::new();
    let total = EwClass::sizes((&classes, &[]), &shares, 10.0, &mut of);
    assert_eq!(of, want);
    let inverse: f64 = (0..2).map(|c| (shares[c] / 10.0).powi(2) / want[c]).sum();
    assert!((total - 1.0 / inverse).abs() < 1e-12 * total, "{total}");
    let diags: Vec<EwCovDiag> = weights
        .iter()
        .map(|w| {
            let mut c = EwCovDiag::with_precision_prior(1, 0.1).unwrap();
            for &w in *w {
                c.update(&[1.0], 1.0, w);
            }
            c
        })
        .collect();
    let total_diag = EwClass::sizes((&[], &diags), &shares, 10.0, &mut of);
    assert_eq!(of, want);
    assert_eq!(total_diag, total);
}

/// The constant is one logarithm of a product of `k / 2` factors, taken into
/// the sum early only where the product would pass `1e200`, and either way the
/// gammas' difference.
#[test]
fn the_constants_logarithms_are_taken_only_past_1e200() {
    let g = libm::lgamma;
    for (nu, k, splits) in [(3.0, 10, 0), (7.5, 11, 0), (3.0, 400, 1), (3.5, 401, 1)] {
        costs::take();
        let got = t_constant(nu, k);
        let n = costs::take();
        assert_eq!(n, splits, "nu {nu} k {k}: {got}");
        let half = 0.5 * k as f64;
        let want = g(0.5 * nu + half) - g(0.5 * nu) - half * (0.5 * nu).ln();
        assert!(
            (got - want).abs() <= 1e-11 * want.abs().max(1.0),
            "{nu} {k}: {got} {want}"
        );
    }
}

/// The scale matrix `(n M + h P)(1 + 1/n) / ν` is unbiased for a class like the
/// pool, at any rows and features: its rows hold `(n − 1) Σ` of scatter on
/// average, so `n − 1 + h` is `ν`. A class of one row has `h` degrees, and `h`
/// is the least whole number that gives it a finite variance at one feature
/// and one more a feature. A size rounded under its one row has that row's.
#[test]
fn a_class_like_the_pool_has_an_unbiased_scale_at_any_size() {
    for d in [1, 2, 3, 12, 50] {
        for n in [1.0, 1.5, 2.0, 7.0, 400.0] {
            assert_eq!(dof(n, 1.0, d), n - 1.0 + prior_rows(d), "d={d} n={n}");
        }
        let one_row = prior_rows(d);
        assert_eq!(dof(1.0 - 1e-9, 1.0, d), one_row, "d={d}");
        assert!(dof(1.0 + 1e-9, 1.0, d) > one_row, "d={d}");
        assert_eq!(one_row, prior_rows(1) + (d - 1) as f64, "d={d}");
    }
    let finite = |nu: f64| nu > 2.0;
    assert!(finite(prior_rows(1)) && !finite(prior_rows(1) - 1.0));
}

/// A class's blend formed packed and factorized with its ridge is the factor
/// of the same blend laid out as a square, `own * v + prior * p` below and on
/// the diagonal and the ridge added to the diagonal after, to the bit: `L`,
/// its attempts, its jitter and `ln det`. On ordinary matrices, near-singular
/// ones (a repeated feature, rows fewer than features), rank one and all
/// zeros, negative zeros included, from one feature to 20.
#[test]
fn a_blend_factorized_packed_is_the_factor_of_its_square() {
    let row_at = crate::ewcov::row_at;
    let mut s = 0x51u64;
    let mut draw = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut work = FactorWork::default();
    let (mut jittered, mut plain) = (0, 0);
    for k in [1, 2, 4, 7, 20] {
        // The lower triangle, packed, of the Gram of `n` rows of which the
        // last feature repeats the first one, moved by `apart`.
        let mut gram = |n: usize, apart: Option<f64>| {
            let mut x: Vec<Vec<f64>> = (0..n).map(|_| (0..k).map(|_| draw()).collect()).collect();
            if let Some(apart) = apart
                && k > 1
            {
                for r in &mut x {
                    r[k - 1] = r[0] + apart * draw();
                }
            }
            let mut c = Vec::with_capacity(row_at(k));
            for i in 0..k {
                for j in 0..=i {
                    c.push(x.iter().map(|r| r[i] * r[j]).sum::<f64>());
                }
            }
            c
        };
        let kinds = [
            gram(3 * k + 2, None),
            gram(3 * k + 2, Some(1e-7)),
            gram(3 * k + 2, Some(0.0)),
            gram(k / 2, None),
            gram(1, None),
            vec![0.0; row_at(k)],
            vec![-0.0; row_at(k)],
        ];
        for (which, class) in kinds.iter().enumerate() {
            for prior_from in [&kinds[0], &kinds[3]] {
                for (own, prior) in [(0.75, 0.25), (1.0, 0.0), (0.3, 0.7)] {
                    for ridge in [0.0, 1e-3] {
                        let mut square = vec![0.0; k * k];
                        for i in 0..k {
                            for j in 0..=i {
                                let at = row_at(i) + j;
                                square[i * k + j] = own * class[at] + prior * prior_from[at];
                            }
                            square[i * k + i] += ridge;
                        }
                        let mut packed = vec![f64::NAN; 3];
                        blend_into(own, class, prior, prior_from, &mut packed);
                        let want = SpdFactor::of(&square, k);
                        let got = work.factor_ridged(&packed, ridge, k);
                        let bits = |f: &Option<SpdFactor>| {
                            f.as_ref().map(|f| {
                                (
                                    rmp_serde::to_vec_named(f).unwrap(),
                                    f.attempts(),
                                    f.jitter().to_bits(),
                                    f.log_det().to_bits(),
                                )
                            })
                        };
                        assert_eq!(
                            bits(&got),
                            bits(&want),
                            "k {k}, kind {which}, {own} {ridge}"
                        );
                        match &got {
                            Some(f) if f.attempts() > 0 => jittered += 1,
                            Some(_) => plain += 1,
                            None => {}
                        }
                        if let Some(f) = got {
                            work.give(f);
                        }
                    }
                }
            }
        }
    }
    // Both ways through the ladder were taken.
    assert!(jittered > 20 && plain > 100, "{jittered} {plain}");
}
