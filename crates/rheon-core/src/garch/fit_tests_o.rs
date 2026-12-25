//! `likelihood_eval`'s refusals and the score's outer product it keeps (the
//! survivors of a mutation sweep, 2026-12-24).

use super::*;

fn eval(dist: GarchDist, x: &[f64], grad: bool, kish_scale: f64) -> (f64, usize) {
    let rows: Vec<[f64; 2]> = (0..40)
        .map(|i| [f64::from(i % 7) * 0.2 - 0.6, 1.0])
        .collect();
    let (e, _, meat) = likelihood_eval(
        GarchVol::Garch,
        dist,
        3,
        0,
        &rows,
        &[],
        1.0,
        x,
        grad,
        kish_scale,
    );
    (e.f, meat.len())
}

/// The likelihood of a t is refused outside `ν`'s range or at `|λ| = 1`, and
/// a normal's has no shape to refuse.
#[test]
fn a_likelihood_outside_the_shapes_range_is_refused() {
    let theta = [0.1, 0.1, 0.8];
    let with = |shape: &[f64]| [&theta[..], shape].concat();
    let ok = |dist, x: &[f64]| eval(dist, x, false, 0.0).0.is_finite();
    assert!(ok(GarchDist::Normal, &theta));
    assert!(ok(GarchDist::T, &with(&[8.0])));
    assert!(ok(GarchDist::Skewt, &with(&[8.0, 0.5])));
    for nu in [1.5, super::super::dist::NU_HI + 1.0] {
        assert!(!ok(GarchDist::T, &with(&[nu])), "nu {nu}");
    }
    for lam in [1.0, -1.0, 1.5] {
        assert!(!ok(GarchDist::Skewt, &with(&[8.0, lam])), "lambda {lam}");
    }
}

/// The score's outer product is kept for a normal's gradient at a finite
/// Kish scale above 0, and no other.
#[test]
fn the_scores_outer_product_is_kept_only_where_it_is_asked() {
    let theta = [0.1, 0.1, 0.8];
    let len = |grad, scale| eval(GarchDist::Normal, &theta, grad, scale).1;
    assert_eq!(len(true, 2.0), 9);
    assert_eq!(len(true, 0.0), 0);
    assert_eq!(len(true, f64::INFINITY), 0);
    assert_eq!(len(false, 2.0), 0);
    let t = [&theta[..], &[8.0]].concat();
    assert_eq!(eval(GarchDist::T, &t, true, 2.0).1, 0);
}

/// A variance so small that its slopes overflow is refused, though the
/// likelihood itself is finite on rows of 0.
#[test]
fn a_variance_whose_slopes_overflow_is_refused() {
    let rows = [[0.0, 1.0]; 5];
    let (e, _, _) = likelihood_eval(
        GarchVol::Garch,
        GarchDist::Normal,
        3,
        0,
        &rows,
        &[],
        1.0,
        &[1e-320, 0.0, 0.0],
        true,
        0.0,
    );
    assert!(!e.f.is_finite(), "{}", e.f);
}

/// EGARCH's upper bound reads the buffer's mean square over the fit's start;
/// the other processes' filters read no level.
#[test]
fn only_egarch_reads_a_level_from_the_start() {
    let rows = [[2.0, 1.0], [1.0, 3.0]];
    assert_eq!(bound_level(GarchVol::Egarch, &rows), 1.75);
    assert_eq!(bound_level(GarchVol::Garch, &rows), 0.0);
}

/// An input's coefficient is at 0 or above, in each process but EGARCH.
#[test]
fn an_inputs_coefficient_is_not_below_zero() {
    let set = set_of(GarchVol::Garch, 2, 1e-6);
    assert!(set.holds(&[0.1, 0.1, 0.8, 0.5, 0.5], 1e-12));
    for i in [3, 4] {
        let mut th = [0.1, 0.1, 0.8, 0.5, 0.5];
        th[i] = -0.5;
        assert!(!set.holds(&th, 1e-12), "{i}");
    }
}

/// A mean square that underflows to 0 gives the floor, not a fourth moment
/// divided by it.
#[test]
fn a_mean_square_that_underflows_gives_the_kurtosis_floor() {
    assert_eq!(qml_kurtosis_scale(1e300, 1e-300, 1.0), 1.0);
}

/// Arguments that are no information matrix give the floor of 1, though a
/// prefix of them would give more.
#[test]
fn a_malformed_information_gives_the_scale_floor() {
    let h = [1.0, 0.0, 0.0, 1.0];
    let j = [1.0, 0.0, 0.0, 9.0];
    assert_eq!(kent_satterthwaite_scale(&h, &j, 2, 1, 1.0), 9.0);
    let long = [1.0, 0.0, 0.0, 1.0, 0.0];
    assert_eq!(kent_satterthwaite_scale(&long, &j, 2, 1, 1.0), 1.0);
    let long = [1.0, 0.0, 0.0, 9.0, 0.0];
    assert_eq!(kent_satterthwaite_scale(&h, &long, 2, 1, 1.0), 1.0);
    for start in [2, 3] {
        assert_eq!(kent_satterthwaite_scale(&h, &j, 2, start, 1.0), 1.0);
    }
}

/// A trace whose square overflows gives the floor, not an infinite scale.
#[test]
fn an_overflowing_scale_gives_the_floor() {
    let h = [1.0, 0.0, 0.0, 1.0];
    let j = [1.0, 0.0, 0.0, 1e200];
    assert_eq!(kent_satterthwaite_scale(&h, &j, 2, 1, 1.0), 1.0);
}

/// Weights scaled by a power of two, `H` by it and `scale` by its inverse,
/// leave the scale the same to the bit.
#[test]
fn a_power_of_two_weight_leaves_the_scale_to_the_bit() {
    let mut s = 7u64;
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let gram = |next: &mut dyn FnMut() -> f64, p: usize| {
        let x: Vec<f64> = (0..p * p).map(|_| next()).collect();
        let mut a = vec![0.0; p * p];
        for i in 0..p {
            for k in 0..p {
                a[i * p + k] = (0..p).map(|r| x[r * p + i] * x[r * p + k]).sum::<f64>();
            }
            a[i * p + i] += 0.1;
        }
        a
    };
    for _ in 0..50 {
        let (h, j) = (gram(&mut next, 4), gram(&mut next, 4));
        let heavy: Vec<f64> = h.iter().map(|v| v * 8.0).collect();
        let j: Vec<f64> = j.iter().map(|v| v * 40.0).collect();
        let plain = kent_satterthwaite_scale(&h, &j, 4, 1, 1.0);
        let scaled = kent_satterthwaite_scale(&heavy, &j, 4, 1, 0.125);
        assert!(plain > 1.0);
        assert_eq!(plain.to_bits(), scaled.to_bits());
    }
}

/// The scale is Satterthwaite's `tr(M²)/tr(M)`, at least 1, with
/// `M = (H⁻¹)_ψψ⁻¹ (H⁻¹ J H⁻¹)_ψψ`, whatever the coordinates' units.
#[test]
fn the_scale_is_the_trace_ratio_of_its_definition() {
    let mut s = 11u64;
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let units = [1.0, 10.0, 100.0, 0.1];
    let gram = |next: &mut dyn FnMut() -> f64| {
        let x: Vec<f64> = (0..16).map(|_| next()).collect();
        let mut a = vec![0.0; 16];
        for i in 0..4 {
            for k in 0..4 {
                let dot = (0..4).map(|r| x[r * 4 + i] * x[r * 4 + k]).sum::<f64>();
                let ridge = if i == k { 0.1 } else { 0.0 };
                a[i * 4 + k] = (dot + ridge) * units[i] * units[k];
            }
        }
        a
    };
    let mut over = 0;
    for _ in 0..30 {
        let h = gram(&mut next);
        let j: Vec<f64> = gram(&mut next).iter().map(|v| v * 20.0).collect();
        let inv = crate::oracle::inverse(&h);
        let mut sandwich = vec![0.0; 16];
        for i in 0..4 {
            for k in 0..4 {
                sandwich[i * 4 + k] = (0..4)
                    .flat_map(|a| (0..4).map(move |b| (a, b)))
                    .map(|(a, b)| inv[i * 4 + a] * j[a * 4 + b] * inv[b * 4 + k])
                    .sum();
            }
        }
        // the tested block, past the first coordinate
        let block =
            |m: &[f64]| -> Vec<f64> { (0..9).map(|q| m[(q / 3 + 1) * 4 + q % 3 + 1]).collect() };
        let (g, bw) = (block(&inv), block(&sandwich));
        let m = crate::oracle::solve_columns(&g, &bw, 3);
        let tr1: f64 = (0..3).map(|a| m[a * 3 + a]).sum();
        let tr2: f64 = (0..9).map(|q| m[q] * m[(q % 3) * 3 + q / 3]).sum();
        let want = (tr2 / tr1).max(1.0);
        over += usize::from(want > 1.0);
        let got = kent_satterthwaite_scale(&h, &j, 4, 1, 1.0);
        assert!((got - want).abs() < 1e-8 * want, "{got} {want}");
    }
    assert!(over > 20, "{over}");
}

/// The most parameters a likelihood takes, GJR's four, every input and a
/// skewed t's two, are all scored.
#[test]
fn a_likelihood_takes_every_input_under_a_skewed_t() {
    let (k, q) = (MAX_K, crate::garch::MAX_INPUTS);
    let rows: Vec<[f64; 2]> = (0..30)
        .map(|i| [f64::from(i % 5) * 0.3 - 0.6, 1.0])
        .collect();
    let xs: Vec<f64> = (0..30 * q).map(|i| (i % 3) as f64 * 0.1).collect();
    let mut x = vec![0.1, 0.05, 0.02, 0.8];
    x.resize(k, 0.01);
    x.extend([8.0, 0.1]);
    let (e, _, _) = likelihood_eval(
        GarchVol::Gjr,
        GarchDist::Skewt,
        k,
        q,
        &rows,
        &xs,
        1.0,
        &x,
        true,
        0.0,
    );
    assert!(e.f.is_finite() && e.g.len() == k + 2);
    assert!(e.g.iter().all(|g| g.is_finite() && *g != 0.0));
}

/// At `α = β = 0` every row's variance is `ω`, its `∂ln s/∂θ` is `(1, y², s)`
/// of the row before (the backcast's first), and the gradient, the
/// information, the score's outer product and the kurtosis factor are the
/// sums of their definitions.
#[test]
fn a_normal_likelihoods_sums_are_their_definitions() {
    let rows: Vec<[f64; 2]> = (0..60)
        .map(|i| {
            let y = if i % 11 == 3 {
                3.0
            } else {
                0.3 * f64::from(i % 5) - 0.6
            };
            [y, 1.0 + f64::from(i % 3)]
        })
        .collect();
    let (omega, bc, scale) = (2.0, 1.5, 0.25);
    let (e, factor, meat) = likelihood_eval(
        GarchVol::Garch,
        GarchDist::Normal,
        3,
        0,
        &rows,
        &[],
        bc,
        &[omega, 0.0, 0.0],
        true,
        scale,
    );
    let (mut g, mut h, mut j) = ([0.0; 3], [0.0; 9], [0.0; 9]);
    let (mut w_sum, mut z2, mut z4) = (0.0, 0.0, 0.0);
    let mut before = [bc, bc];
    for r in &rows {
        let (y, w) = (r[0], r[1]);
        let dl = [1.0 / omega, before[0] / omega, before[1] / omega];
        let u = y * y / omega;
        w_sum += w;
        z2 += w * u;
        z4 += w * u * u;
        for a in 0..3 {
            g[a] += w * 0.5 * (u - 1.0) * dl[a];
            for b in 0..3 {
                h[a * 3 + b] += 0.5 * w * dl[a] * dl[b];
                j[a * 3 + b] += (scale * w * 0.5 * (u - 1.0)).powi(2) * dl[a] * dl[b];
            }
        }
        before = [y * y, omega];
    }
    let close = |got: &[f64], want: &[f64], what: &str| {
        assert_eq!(got.len(), want.len(), "{what}");
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-12 * w.abs().max(1.0), "{what}: {g} {w}");
        }
    };
    close(&e.g, &g, "gradient");
    close(&e.h, &h, "information");
    close(&meat, &j, "outer product");
    let want = 0.5 * (z4 / w_sum / (z2 / w_sum).powi(2) - 1.0);
    assert!(want > 2.0, "{want}");
    close(&[factor], &[want], "kurtosis factor");
    // without the outer product the gradient and the information are the same
    let (e, _, meat) = likelihood_eval(
        GarchVol::Garch,
        GarchDist::Normal,
        3,
        0,
        &rows,
        &[],
        bc,
        &[omega, 0.0, 0.0],
        true,
        0.0,
    );
    assert!(meat.is_empty());
    close(&e.g, &g, "gradient");
    close(&e.h, &h, "information");
}

/// FIGARCH's `h_t = ω/(1 − β) + Σ λ_j e²_{t−j}`, the lags before the buffer's
/// start at the backcast.
fn figarch_variances(rows: &[[f64; 2]], bc: f64, m: usize, theta: &[f64]) -> Vec<f64> {
    let mut lam = vec![0.0; m + 1];
    figarch_weights(theta, m, false, |j, l, _, _, _| lam[j] = l);
    (0..rows.len())
        .map(|t| {
            let lags = (1..=m).map(|j| {
                let e2 = if j <= t { rows[t - j][0].powi(2) } else { bc };
                lam[j] * e2
            });
            theta[0] / (1.0 - theta[3]) + lags.sum::<f64>()
        })
        .collect()
}

/// The FIGARCH likelihood, its gradient, information, outer product and
/// kurtosis factor are the sums of their definitions, the outer product only
/// where it is asked at a positive scale.
#[test]
fn a_figarch_likelihoods_sums_are_their_definitions() {
    let rows: Vec<[f64; 2]> = (0..60)
        .map(|i| {
            let y = if i % 11 == 3 {
                3.0
            } else {
                0.3 * f64::from(i % 5) - 0.6
            };
            [y, 1.0 + f64::from(i % 3)]
        })
        .collect();
    let (bc, m, scale) = (1.5, 20, 0.25);
    let theta = [0.5, 0.2, 0.4, 0.3];
    let (e, factor, meat) = figarch_likelihood_eval(&rows, bc, m, &theta, true, scale);
    let h = figarch_variances(&rows, bc, m, &theta);
    let slopes: Vec<[f64; 4]> = {
        let by: Vec<Vec<f64>> = (0..4)
            .map(|i| {
                let (mut up, mut down) = (theta, theta);
                up[i] += 1e-6;
                down[i] -= 1e-6;
                let (u, d) = (
                    figarch_variances(&rows, bc, m, &up),
                    figarch_variances(&rows, bc, m, &down),
                );
                u.iter()
                    .zip(d)
                    .map(|(u, d)| (u.ln() - d.ln()) / 2e-6)
                    .collect()
            })
            .collect();
        (0..rows.len())
            .map(|t| [by[0][t], by[1][t], by[2][t], by[3][t]])
            .collect()
    };
    let (mut f, mut g, mut info, mut j) = (0.0, [0.0; 4], [0.0; 16], [0.0; 16]);
    let (mut w_sum, mut z2, mut z4) = (0.0, 0.0, 0.0);
    for ((r, h), dl) in rows.iter().zip(&h).zip(&slopes) {
        let (y, w) = (r[0], r[1]);
        let u = y * y / h;
        f -= 0.5 * w * ((2.0 * std::f64::consts::PI).ln() + h.ln() + u);
        w_sum += w;
        z2 += w * u;
        z4 += w * u * u;
        for a in 0..4 {
            g[a] += w * 0.5 * (u - 1.0) * dl[a];
            for b in 0..4 {
                info[a * 4 + b] += 0.5 * w * dl[a] * dl[b];
                j[a * 4 + b] += (scale * w * 0.5 * (u - 1.0)).powi(2) * dl[a] * dl[b];
            }
        }
    }
    let close = |got: &[f64], want: &[f64], what: &str| {
        assert_eq!(got.len(), want.len(), "{what}");
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-6 * w.abs().max(1.0), "{what}: {g} {w}");
        }
    };
    close(&[e.f], &[f], "likelihood");
    close(&e.g, &g, "gradient");
    close(&e.h, &info, "information");
    close(&meat, &j, "outer product");
    let want = 0.5 * (z4 / w_sum / (z2 / w_sum).powi(2) - 1.0);
    assert!(want > 2.0, "{want}");
    close(&[factor], &[want], "kurtosis factor");
    for (grad, scale) in [
        (false, scale),
        (true, 0.0),
        (true, -1.0),
        (true, f64::INFINITY),
    ] {
        let (e, _, meat) = figarch_likelihood_eval(&rows, bc, m, &theta, grad, scale);
        assert!(meat.is_empty(), "{grad} {scale}");
        close(&[e.f], &[f], "likelihood");
        if grad {
            close(&e.g, &g, "gradient");
            close(&e.h, &info, "information");
        }
    }
}

/// A FIGARCH constant of 0 is outside its set, refused though the lags alone
/// would give a variance.
#[test]
fn a_figarch_constant_of_zero_is_refused() {
    let rows: Vec<[f64; 2]> = (0..30).map(|i| [0.5 - f64::from(i % 2), 1.0]).collect();
    let (e, _, _) = figarch_likelihood_eval(&rows, 1.0, 10, &[0.0, 0.2, 0.4, 0.3], false, 0.0);
    assert!(!e.f.is_finite(), "{}", e.f);
}

/// Variance targeting's gradient, information and outer product are the free
/// likelihood's through `∂θ/∂φ`: its first row `−v c`, then the identity.
#[test]
fn a_targeted_likelihood_takes_the_chain_rule_through_omega() {
    let rows: Vec<[f64; 2]> = (0..60)
        .map(|i| {
            let y = if i % 11 == 3 {
                3.0
            } else {
                0.3 * f64::from(i % 5) - 0.6
            };
            [y, 1.0 + f64::from(i % 3)]
        })
        .collect();
    let (bc, v, scale) = (1.5, 2.0, 0.25);
    let c = [1.0, 0.5, 1.0];
    let phi = [0.05, 0.1, 0.7];
    let (e, factor, meat) = targeted_eval(GarchVol::Gjr, &rows, bc, v, &c, &phi, true, scale);
    let omega = v * (1.0 - 0.05 - 0.05 - 0.7);
    let theta = [omega, 0.05, 0.1, 0.7];
    let (full, full_factor, full_meat) = likelihood_eval(
        GarchVol::Gjr,
        GarchDist::Normal,
        4,
        0,
        &rows,
        &[],
        bc,
        &theta,
        true,
        scale,
    );
    let mut jac = [[0.0; 3]; 4];
    for a in 0..3 {
        jac[0][a] = -v * c[a];
        jac[a + 1][a] = 1.0;
    }
    let close = |got: f64, want: f64, what: &str| {
        assert!(
            (got - want).abs() <= 1e-12 * want.abs().max(1.0),
            "{what}: {got} {want}"
        );
    };
    close(e.f, full.f, "likelihood");
    close(factor, full_factor, "kurtosis factor");
    for a in 0..3 {
        close(
            e.g[a],
            (0..4).map(|i| jac[i][a] * full.g[i]).sum(),
            "gradient",
        );
        for b in 0..3 {
            let through =
                |m: &[f64]| -> f64 { (0..16).map(|q| jac[q / 4][a] * m[q] * jac[q % 4][b]).sum() };
            close(e.h[a * 3 + b], through(&full.h), "information");
            close(meat[a * 3 + b], through(&full_meat), "outer product");
        }
    }
    // no outer product unless it is asked
    let (_, _, meat) = targeted_eval(GarchVol::Gjr, &rows, bc, v, &c, &phi, true, 0.0);
    assert!(meat.is_empty());
}

/// A linear combination's standard error is `√(cᵀ (scale·H)⁻¹ c)`, and `∞`
/// where `c` has not one entry a coordinate.
#[test]
fn a_standard_error_is_the_quadratic_form_of_the_inverse() {
    let h = [4.0, 1.0, 0.5, 1.0, 3.0, 0.25, 0.5, 0.25, 2.0];
    let c = [1.0, -2.0, 0.5];
    let scaled: Vec<f64> = h.iter().map(|v| v * 0.25).collect();
    let want = crate::oracle::quad_form(&scaled, &c).sqrt();
    let got = fisher_lin_se(&h, 3, 0.25, &c);
    assert!((got - want).abs() < 1e-12 * want, "{got} {want}");
    assert_eq!(
        fisher_lin_se(&h, 3, 0.25, &[1.0, 1.0, 1.0, 1.0]),
        f64::INFINITY
    );
}

/// The adaptive start's cuts are those of their confidence levels: half the
/// dynamics' and the rates' errors, a third of it for a shape.
#[test]
fn the_adaptive_cuts_are_those_of_their_levels() {
    // Φ⁻¹(0.9), Φ⁻¹(0.975), Φ⁻¹(0.99) and χ²₁(0.999)
    let (z90, z975, z99) = (
        1.281_551_565_544_600_4,
        1.959_963_984_540_054,
        2.326_347_874_040_840_8,
    );
    let chi999: f64 = 10.827_566_170_662_733;
    let close = |got: f64, want: f64| assert!((got - want).abs() < 1e-12, "{got} {want}");
    close(ADAPTIVE_PARAM_SE_CUT, 1.0 / (4.0 * chi999.sqrt()));
    close(ADAPTIVE_SHAPE_SE_CUT, 1.0 / (6.0 * chi999.sqrt()));
    close(ADAPTIVE_OMEGA_REL_SE_CUT, 1.0 / (2.0 * z90));
    close(ADAPTIVE_FEEDBACK_REL_SE_CUT, 1.0 / (2.0 * z99));
    close(ADAPTIVE_MEAN_REV_REL_SE_CUT, 1.0 / z975);
}

/// FIGARCH's `d` is identified at an error no larger than its cut.
#[test]
fn figarchs_d_is_identified_up_to_its_cut() {
    assert!(figarch_d_identified(FIGARCH_D_SE_CUT));
    assert!(figarch_d_identified(0.0));
    assert!(!figarch_d_identified(FIGARCH_D_SE_CUT * (1.0 + 1e-9)));
    assert!(!figarch_d_identified(f64::INFINITY));
}

/// A t's expected information sums the per-row block over `(∂ln s/∂θ, ν)`:
/// `i_ss Σ w d dᵀ`, `i_sn Σ w d` and `i_nn Σ w`. At `α = β = 0` a GARCH-X
/// row's variance is `ω + π x_t`.
#[test]
fn a_ts_expected_information_is_the_sum_of_its_blocks() {
    let rows: Vec<[f64; 2]> = (0..40)
        .map(|i| [0.3 * f64::from(i % 5) - 0.6, 1.0 + f64::from(i % 3)])
        .collect();
    let xs: Vec<f64> = (0..40).map(|i| f64::from(i % 4) * 0.5).collect();
    let (omega, pi, nu, bc) = (2.0, 0.7, 6.0, 1.5);
    let theta = [omega, 0.0, 0.0, pi, nu];
    let h = student_t_expected_info(GarchVol::Garch, 4, 1, &rows, &xs, bc, &theta)
        .expect("an information");
    let (i_ss, i_sn, i_nn) = dist::student_t_fisher_block(nu);
    let mut want = [0.0; 25];
    let mut before = [bc, bc];
    for (r, x) in rows.iter().zip(&xs) {
        let (y, w) = (r[0], r[1]);
        let s = omega + pi * x;
        let d = [1.0 / s, before[0] / s, before[1] / s, x / s];
        for i in 0..4 {
            for j in 0..4 {
                want[i * 5 + j] += i_ss * w * d[i] * d[j];
            }
            want[i * 5 + 4] += i_sn * w * d[i];
            want[4 * 5 + i] += i_sn * w * d[i];
        }
        want[4 * 5 + 4] += i_nn * w;
        before = [y * y, s];
    }
    assert_eq!(h.len(), 25);
    for (i, (g, w)) in h.iter().zip(&want).enumerate() {
        assert!((g - w).abs() <= 1e-12 * w.abs().max(1.0), "{i}: {g} {w}");
    }
}

/// The t's block is positive and finite over `ν`'s whole range, and a
/// variance that overflows gives no information.
#[test]
fn a_ts_information_is_none_where_the_variance_overflows() {
    for i in 0..=1000 {
        let nu = NU_LO * (NU_HI / NU_LO).powf(f64::from(i) / 1000.0);
        let (i_ss, i_sn, i_nn) = dist::student_t_fisher_block(nu.clamp(NU_LO, NU_HI));
        assert!(i_ss > 0.0 && i_nn > 0.0, "{nu}: {i_ss} {i_nn}");
        assert!(i_ss.is_finite() && i_sn.is_finite() && i_nn.is_finite());
    }
    let rows = [[1.0, 1.0]];
    let theta = [1.0, 0.0, 1e308, 6.0];
    let h = student_t_expected_info(GarchVol::Garch, 3, 0, &rows, &[], 10.0, &theta);
    assert!(h.is_none(), "{h:?}");
}
