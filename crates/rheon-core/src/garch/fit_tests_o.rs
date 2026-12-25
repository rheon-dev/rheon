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

/// One case of the identification gate: a process, a distribution and its fit.
struct Gate {
    vol: GarchVol,
    dist: GarchDist,
    targeted: bool,
    adaptive: bool,
    q: usize,
    theta: Vec<f64>,
    eval_h: Vec<f64>,
    rows: Vec<[f64; 2]>,
    xs: Vec<f64>,
}

const GATE_BC: f64 = 1.3;
const GATE_QML: f64 = 1.7;
const GATE_FLOOR: f64 = 1e-9;

impl Gate {
    fn k(&self) -> usize {
        self.vol.k() + self.q
    }

    fn open(&self, scale: f64) -> bool {
        params_se_identified(
            self.vol,
            self.dist,
            self.targeted,
            self.adaptive,
            self.k(),
            self.q,
            &self.rows,
            &self.xs,
            GATE_BC,
            &self.theta,
            &self.eval_h,
            scale,
            GATE_QML,
            GATE_FLOOR,
        )
    }

    /// The least Kish scale at which every standard error is within its cut:
    /// an error at scale `s` is that at 1 over `√s`, so each condition
    /// `se ≤ c` asks `s ≥ (se(1)/c)²`.
    fn threshold(&self) -> f64 {
        let k = self.k();
        let th = &self.theta;
        let p = (self.eval_h.len() as f64).sqrt() as usize;
        let se = |h: &[f64], p: usize, c: &[(usize, f64)]| -> f64 {
            let mut u = vec![0.0; p];
            for &(i, v) in c {
                u[i] = v;
            }
            crate::oracle::quad_form(h, &u).sqrt()
        };
        let pick = |plain: f64, adaptive: f64| if self.adaptive { adaptive } else { plain };
        let param = pick(PARAM_SE_CUT, ADAPTIVE_PARAM_SE_CUT);
        let shape = pick(PARAM_SE_CUT, ADAPTIVE_SHAPE_SE_CUT);
        let omega = pick(OMEGA_REL_SE_CUT, ADAPTIVE_OMEGA_REL_SE_CUT);
        let feedback = pick(FEEDBACK_REL_SE_CUT, ADAPTIVE_FEEDBACK_REL_SE_CUT);
        let reversion = pick(MEAN_REV_REL_SE_CUT, ADAPTIVE_MEAN_REV_REL_SE_CUT);
        let need = |se: f64, cut: f64| (se / cut).powi(2);
        if self.targeted {
            let (om, a, b) = (th[0], th[1], th[2]);
            let mr = 1.0 - a - b;
            let h = &self.eval_h;
            let se_a = se(h, 2, &[(0, 1.0)]);
            let gates = [
                need(se_a, param),
                need(se(h, 2, &[(1, 1.0)]), param),
                need(se_a, feedback * a),
                need(se(h, 2, &[(0, 1.0), (1, 1.0)]), omega * mr),
            ];
            let v = om / mr;
            let (mut s, mut e2) = (GATE_BC, GATE_BC);
            let (mut w_sum, mut u2) = (0.0, 0.0);
            for r in &self.rows {
                let now = om + a * e2 + b * s;
                let diff = (r[0] * r[0] - now) / v;
                w_sum += r[1];
                u2 += r[1] * diff * diff;
                (s, e2) = (now, r[0] * r[0]);
            }
            let rel = (u2 / w_sum).max(2.0);
            let se_v = ((1.0 - b) / mr) * (rel / w_sum).sqrt();
            let gates = gates.into_iter().fold(0.0, f64::max) * GATE_QML;
            return gates.max(need(se_v, 2.0 * PARAM_SE_CUT));
        }
        let (h, p, per_scale) = match self.dist {
            GarchDist::Normal => (self.eval_h.clone(), p, GATE_QML),
            _ => {
                let h =
                    student_t_expected_info(self.vol, k, self.q, &self.rows, &self.xs, GATE_BC, th)
                        .expect("an information");
                (h, k + 1, 1.0)
            }
        };
        let one = |i: usize| se(&h, p, &[(i, 1.0)]);
        let mut gates = match self.vol {
            GarchVol::Garch => vec![need(one(1), param), need(one(2), param)],
            GarchVol::Gjr => (1..4).map(|i| need(one(i), param)).collect(),
            GarchVol::Egarch => vec![
                need(one(1), param),
                need(0.5 * one(2), param),
                need(one(3), param),
            ],
            GarchVol::Figarch => vec![need(one(2), param)],
        };
        if self.q == 0 && matches!(self.vol, GarchVol::Garch | GarchVol::Gjr) {
            let gjr = self.vol == GarchVol::Gjr;
            let half = if gjr { th[2] } else { 0.0 };
            let fb = th[1] + 0.5 * half;
            let beta = th[if gjr { 3 } else { 2 }];
            let mr = 1.0 - fb - beta;
            let cf: &[(usize, f64)] = if gjr {
                &[(1, 1.0), (2, 0.5)]
            } else {
                &[(1, 1.0)]
            };
            let cp: &[(usize, f64)] = if gjr {
                &[(1, 1.0), (2, 0.5), (3, 1.0)]
            } else {
                &[(1, 1.0), (2, 1.0)]
            };
            gates.push(need(one(0), omega * th[0]));
            gates.push(need(se(&h, p, cf), feedback * fb));
            gates.push(need(se(&h, p, cp), reversion * mr));
        }
        if self.adaptive && self.q == 0 && self.vol == GarchVol::Egarch {
            gates.push(need(one(1), feedback * th[1]));
            gates.push(need(one(3), reversion * (1.0 - th[3])));
        }
        let mut least = gates.into_iter().fold(0.0, f64::max);
        if self.dist != GarchDist::Normal {
            let nu = th[k];
            least = least.max(need(2.0 / (nu * nu) * one(k), shape));
        }
        let mut least = least * per_scale;
        if self.dist == GarchDist::Skewt {
            let p = k + 2;
            let lam = se(&self.eval_h, p, &[(k + 1, 1.0)]);
            least = least.max(need(0.5 * lam, shape));
        }
        least
    }
}

/// Over processes, distributions and fits, the gate opens at the least Kish
/// scale its cuts allow and not below it.
#[test]
fn the_gate_opens_at_the_scale_its_cuts_allow() {
    let mut s = 5u64;
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let kinds = [
        (GarchVol::Garch, false, 0),
        (GarchVol::Gjr, false, 0),
        (GarchVol::Egarch, false, 0),
        (GarchVol::Figarch, false, 0),
        (GarchVol::Garch, false, 1),
        (GarchVol::Garch, true, 0),
    ];
    for (vol, targeted, q) in kinds {
        for dist in [GarchDist::Normal, GarchDist::T, GarchDist::Skewt] {
            let t_info = matches!(vol, GarchVol::Garch | GarchVol::Gjr);
            if dist != GarchDist::Normal && (targeted || !t_info) {
                continue;
            }
            for trial in 0..120 {
                let mut r = |lo: f64, hi: f64| lo + (hi - lo) * next();
                let mut theta = match vol {
                    GarchVol::Garch => {
                        let a = r(0.02, 0.3);
                        vec![r(0.01, 1.0), a, r(0.1, 0.97 - a)]
                    }
                    GarchVol::Gjr => {
                        let a = r(0.05, 0.2);
                        vec![r(0.01, 1.0), a, r(-0.04, 0.2), r(0.1, 0.65)]
                    }
                    GarchVol::Egarch => {
                        vec![r(-0.2, 0.2), r(0.05, 0.3), r(-0.1, 0.1), r(0.3, 0.95)]
                    }
                    GarchVol::Figarch => vec![r(0.1, 1.0), 0.2, 0.4, 0.3],
                };
                theta.extend((0..q).map(|_| r(0.1, 1.0)));
                let k = theta.len();
                if dist != GarchDist::Normal {
                    theta.push(r(3.0, 30.0));
                }
                if dist == GarchDist::Skewt {
                    theta.push(r(-0.3, 0.3));
                }
                let p = if targeted {
                    2
                } else if dist == GarchDist::Skewt {
                    k + 2
                } else {
                    k
                };
                let x: Vec<f64> = (0..p * p).map(|_| r(-0.5, 0.5)).collect();
                let units: Vec<f64> = (0..p).map(|_| 10f64.powf(r(-0.7, 0.7))).collect();
                let mut eval_h = vec![0.0; p * p];
                for i in 0..p {
                    for j in 0..p {
                        let dot: f64 = (0..p).map(|m| x[m * p + i] * x[m * p + j]).sum();
                        let ridge = if i == j { 0.3 } else { 0.0 };
                        eval_h[i * p + j] = (dot + ridge) * units[i] * units[j];
                    }
                }
                // a targeted fit whose information is large is held by the
                // long-run level's own error
                if targeted && trial % 3 == 0 {
                    eval_h.iter_mut().for_each(|h| *h *= 1e6);
                }
                let tail = if trial % 2 == 0 { 6.0 } else { 1.0 };
                let rows: Vec<[f64; 2]> = (0..50)
                    .map(|i| {
                        let y = if i % 13 == 7 { tail } else { r(-1.0, 1.0) };
                        [y, r(0.5, 1.5)]
                    })
                    .collect();
                let xs = (0..50 * q).map(|_| r(0.0, 1.0)).collect();
                let gate = Gate {
                    vol,
                    dist,
                    targeted,
                    adaptive: trial % 4 >= 2,
                    q,
                    theta,
                    eval_h,
                    rows,
                    xs,
                };
                let least = gate.threshold();
                let what = format!("{vol:?} {dist:?} {targeted} {q} {trial} at {least}");
                assert!(least > 0.0 && least.is_finite(), "{what}");
                assert!(gate.open(least * (1.0 + 1e-6)), "shut: {what}");
                assert!(!gate.open(least * (1.0 - 1e-6)), "open: {what}");
            }
        }
    }
}

/// A case at errors of `se` on every coordinate, with no correlation, at 1
/// row of Kish's scale.
fn flat(vol: GarchVol, theta: &[f64], se: f64, targeted: bool, adaptive: bool, q: usize) -> Gate {
    let p = if targeted { 2 } else { theta.len() };
    let mut eval_h = vec![0.0; p * p];
    for i in 0..p {
        eval_h[i * p + i] = GATE_QML / (se * se);
    }
    Gate {
        vol,
        dist: GarchDist::Normal,
        targeted,
        adaptive,
        q,
        theta: theta.to_vec(),
        eval_h,
        rows: (0..50)
            .map(|i| [0.7 - f64::from(i % 2) * 1.4, 1.0])
            .collect(),
        xs: vec![0.5; 50 * q],
    }
}

/// A fit on the persistence's margin is read without the error of its mean
/// reversion, one just off it with it.
#[test]
fn the_gate_reads_no_reversion_error_on_the_margin() {
    for adaptive in [false, true] {
        for (vol, on, off) in [
            (
                GarchVol::Garch,
                &[0.2, 0.1, 0.9 - MARGIN][..],
                &[0.2, 0.1, 0.8998][..],
            ),
            (
                GarchVol::Gjr,
                &[0.2, 0.1, 0.1, 0.85 - MARGIN],
                &[0.2, 0.1, 0.1, 0.8498],
            ),
        ] {
            assert!(flat(vol, on, 0.01, false, adaptive, 0).open(1.0), "{vol:?}");
            assert!(
                !flat(vol, off, 0.01, false, adaptive, 0).open(1.0),
                "{vol:?}"
            );
        }
    }
    let on = [-0.1, 0.1, 0.05, 1.0 - MARGIN];
    let off = [-0.1, 0.1, 0.05, 0.9998];
    assert!(flat(GarchVol::Egarch, &on, 0.01, false, true, 0).open(1.0));
    assert!(!flat(GarchVol::Egarch, &off, 0.01, false, true, 0).open(1.0));
    // targeted, at a scale where only the margin lets the sum's error pass
    let on = [0.2, 0.5, 0.5 - MARGIN];
    let off = [0.2, 0.5, 0.49985];
    assert!(flat(GarchVol::Garch, &on, 10.0, true, false, 0).open(1e9));
    assert!(!flat(GarchVol::Garch, &off, 10.0, true, false, 0).open(1e9));
}

/// The long-run constant at its floor is read without its error.
#[test]
fn the_gate_reads_no_error_of_a_constant_on_its_floor() {
    for (vol, theta) in [
        (GarchVol::Garch, &[GATE_FLOOR, 0.1, 0.8][..]),
        (GarchVol::Gjr, &[GATE_FLOOR, 0.1, 0.1, 0.6]),
    ] {
        let mut gate = flat(vol, theta, 0.01, false, false, 0);
        gate.eval_h[0] = GATE_QML * 1e-6;
        assert!(gate.open(1.0), "{vol:?}");
        gate.theta[0] = 2.0 * GATE_FLOOR;
        assert!(!gate.open(1.0), "{vol:?}");
    }
}

/// No shock feedback, no mean reversion or no constant shuts the gate at any
/// scale; with inputs the variance moves without feedback.
#[test]
fn the_gate_is_shut_at_a_bound_that_leaves_a_parameter_unidentified() {
    let shut = |vol, theta: &[f64], targeted, adaptive| {
        let gate = flat(vol, theta, 0.01, targeted, adaptive, 0);
        assert!(!gate.open(1e12), "{vol:?} {theta:?} {targeted} {adaptive}");
    };
    for adaptive in [false, true] {
        shut(GarchVol::Garch, &[0.2, 0.0, 0.8], false, adaptive);
        shut(GarchVol::Egarch, &[-0.1, 0.0, 0.05, 0.9], false, adaptive);
        shut(GarchVol::Gjr, &[0.2, 0.05, -0.1, 0.8], false, adaptive);
        shut(GarchVol::Garch, &[0.0, 0.1, 0.8], false, adaptive);
        shut(GarchVol::Garch, &[f64::INFINITY, 0.1, 0.8], false, adaptive);
        shut(GarchVol::Garch, &[0.2, 0.5, 0.5], false, adaptive);
        shut(GarchVol::Garch, &[0.2, 0.0, 0.8], true, adaptive);
        shut(GarchVol::Garch, &[0.2, 0.5, 0.5], true, adaptive);
        shut(GarchVol::Garch, &[0.0, 0.1, 0.8], true, adaptive);
    }
    shut(GarchVol::Egarch, &[-0.1, 0.1, 0.05, 1.0], false, true);
    let gate = flat(
        GarchVol::Garch,
        &[0.2, 0.0, 0.8, 0.3],
        0.01,
        false,
        false,
        1,
    );
    assert!(gate.open(1e12));
}

/// A targeted fit's long-run constant below 0 shuts the gate, though the
/// recursion's variances stay positive; so does a Kish count that overflows.
#[test]
fn the_gate_is_shut_at_a_negative_level_or_an_overflowing_count() {
    let gate = flat(GarchVol::Garch, &[-1e-3, 0.1, 0.8], 0.01, true, false, 0);
    assert!(!gate.open(1e12));
    let mut gate = flat(GarchVol::Garch, &[0.2, 0.1, 0.8], 0.01, true, false, 0);
    gate.eval_h = vec![1e-300, 0.0, 0.0, 1e-300];
    assert!(!gate.open(1e308));
}

/// A t's shape box holds `ν` to `[NU_LO, NU_HI]` and `λ` to `±LAM_LIM` beside
/// the process's set.
#[test]
fn the_shapes_box_holds_each_shape_to_its_range() {
    let base = HalfSpaces {
        a: vec![1.0],
        b: vec![0.0],
        n: 1,
    };
    let set = with_shape(&base, 2);
    for inside in [
        [1.0, 8.0, 0.0],
        [1.0, NU_LO, -LAM_LIM],
        [1.0, NU_HI, LAM_LIM],
    ] {
        assert!(set.holds(&inside, 1e-12), "{inside:?}");
    }
    for outside in [
        [-1.0, 8.0, 0.0],
        [1.0, NU_LO - 0.01, 0.0],
        [1.0, NU_HI + 1.0, 0.0],
        [1.0, 8.0, LAM_LIM + 0.01],
        [1.0, 8.0, -LAM_LIM - 0.01],
    ] {
        assert!(!set.holds(&outside, 1e-12), "{outside:?}");
    }
    let one = with_shape(&base, 1);
    assert!(one.holds(&[1.0, 8.0], 1e-12) && !one.holds(&[1.0, NU_HI + 1.0], 1e-12));
}

/// The decrement's step is the projection in the metric given, inside the set.
#[test]
fn a_step_is_projected_in_its_metric() {
    let set = HalfSpaces {
        a: vec![1.0, 1.0],
        b: vec![1.0],
        n: 2,
    };
    // the nearest point of x + y ≥ 1 to 0 with y four times as dear
    let got = in_metric(&set, &[0.0, 0.0], &[1.0, 0.0, 0.0, 4.0]);
    assert_eq!(got.len(), 2);
    assert!(
        (got[0] - 0.8).abs() < 1e-9 && (got[1] - 0.2).abs() < 1e-9,
        "{got:?}"
    );
}

/// The start's grid with inputs: each point at `π = 0` and one with a share of
/// the level on the inputs, half of `ω`, or 0.05 of EGARCH's log-variance, so
/// that `π_i x̄_i` is the share over `q`; each `π`'s unit is the level over
/// `x̄_i`, and an input of mean 0 moves no point.
#[test]
fn the_start_grid_moves_a_share_of_the_level_onto_the_inputs() {
    // the weighted means of |x|: 2 and 0.5
    let rows = [[0.0, 1.0], [0.0, 3.0]];
    let xs = [5.0, -0.5, 1.0, 0.5];
    let grid = vec![vec![2.0, 0.1, 0.8]];
    let (out, units) = with_inputs(
        GarchVol::Garch,
        grid.clone(),
        &[4.0, 1.0, 1.0],
        &rows,
        &xs,
        2,
    );
    assert_eq!(units, [4.0, 1.0, 1.0, 2.0, 8.0]);
    assert_eq!(
        out,
        [
            vec![2.0, 0.1, 0.8, 0.0, 0.0],
            vec![1.0, 0.1, 0.8, 0.25, 1.0],
        ]
    );
    let egarch = vec![vec![0.5, 0.1, 0.0, 0.9]];
    let (out, units) = with_inputs(GarchVol::Egarch, egarch, &[1.0; 4], &rows, &xs, 2);
    assert_eq!(units, [1.0, 1.0, 1.0, 1.0, 0.5, 2.0]);
    assert_eq!(out[1], [0.45, 0.1, 0.0, 0.9, 0.0125, 0.05]);
    let none = [0.0, 0.0, 0.0, 0.0];
    let (out, units) = with_inputs(
        GarchVol::Garch,
        grid.clone(),
        &[4.0, 1.0, 1.0],
        &rows,
        &none,
        2,
    );
    assert_eq!(units, [4.0, 1.0, 1.0, 4.0, 4.0]);
    assert_eq!(out, [vec![2.0, 0.1, 0.8, 0.0, 0.0]]);
    let (out, units) = with_inputs(
        GarchVol::Garch,
        grid.clone(),
        &[4.0, 1.0, 1.0],
        &rows,
        &[],
        0,
    );
    assert_eq!((out, units), (grid, vec![4.0, 1.0, 1.0]));
}

/// Two parameters in units a million times apart, uncorrelated, are told
/// apart. Much further apart the product of the two diagonals leaves a
/// double's range and they read as collinear, a fault filed as PLAN 1064.
#[test]
fn collinearity_reads_each_parameter_in_its_own_unit() {
    assert!(!collinear(&[1.0, 0.0, 0.0, 1e-12], 2, 2));
    assert!(collinear(&[1.0, 1e-6, 1e-6, 1e-12], 2, 2));
}

/// A FIGARCH(1, d, 1) sample of `n` rows with normal innovations.
fn sim_figarch(n: usize, seed: u64, om: f64, phi: f64, d: f64, beta: f64) -> Vec<[f64; 2]> {
    let mut s = seed;
    let mut u = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut lam = vec![0.0; 101];
    figarch_weights(&[om, phi, d, beta], 100, false, |j, l, _, _, _| lam[j] = l);
    let mut e2: Vec<f64> = Vec::new();
    (0..n)
        .map(|t| {
            let h = om / (1.0 - beta)
                + (1..=100)
                    .map(|j| lam[j] * if j <= t { e2[t - j] } else { 1.0 })
                    .sum::<f64>();
            let z = (-2.0 * u().ln()).sqrt() * (2.0 * std::f64::consts::PI * u()).cos();
            e2.push(h * z * z);
            [h.sqrt() * z, 1.0]
        })
        .collect()
}

/// A start's statistic is `2 (f − f₀)` at Kish's scale over its
/// likelihood-ratio factor, and FIGARCH's gate reads each error at Kish's
/// count over the kurtosis factor, against its own cut, `ω` on its floor
/// against none. Holds that of each sample, with and without the adaptive
/// start, and returns how many starts the gate opened and shut.
fn figarch_starts_are_their_definitions(samples: Vec<(String, Vec<[f64; 2]>)>) -> (usize, usize) {
    let (mut opened, mut shut) = (0, 0);
    for (sample, rows) in samples {
        {
            let v = mean_square(&rows);
            let floor = OMEGA_FLOOR_FRAC * v;
            let scale = kish_scale(&rows);
            let f0 = constant_variance(GarchDist::Normal, &rows, v, v, floor, scale);
            for adaptive in [false, true] {
                let what = format!("{sample} {adaptive}");
                let got = fit(
                    GarchVol::Figarch,
                    GarchDist::Normal,
                    false,
                    adaptive,
                    30,
                    &rows,
                    &[],
                    v,
                    v,
                )
                .expect("a fit");
                let (info, qml, j) = figarch_likelihood_eval(&rows, v, 30, &got.theta, true, scale);
                let factor = qml.max(kent_satterthwaite_scale(&info.h, &j, 4, 1, scale));
                assert_eq!((got.qml_scale, got.lr_scale), (qml, factor), "{what}");
                let lr = 2.0 * (info.f - f0.f) * scale / factor;
                assert!(
                    (got.lr - lr).abs() <= 1e-9 * lr.abs().max(1.0),
                    "{what}: {} {lr}",
                    got.lr
                );
                let sc = scale / qml;
                let se = |i| fisher_se(&info.h, 4, sc, i);
                let (se_om, se_phi, se_d, se_beta) = (se(0), se(1), se(2), se(3));
                assert_eq!(got.d_se, Some(se_d), "{what}");
                let w = got.theta[0];
                let at_floor = w <= floor * (1.0 + 1e-9);
                let constant = |cut: f64| w > 0.0 && (at_floor || se_om <= cut * w);
                let want = if adaptive {
                    se_d <= ADAPTIVE_PARAM_SE_CUT
                        && se_phi <= PARAM_SE_CUT
                        && se_beta <= PARAM_SE_CUT
                        && constant(ADAPTIVE_MEAN_REV_REL_SE_CUT)
                } else {
                    se_d <= FIGARCH_D_SE_CUT && constant(OMEGA_REL_SE_CUT)
                };
                assert_eq!(got.se_ok, want, "{what}: {se_om} {se_phi} {se_d} {se_beta}");
                if want {
                    opened += 1;
                } else {
                    shut += 1;
                }
            }
        }
    }
    (opened, shut)
}

/// Simulated FIGARCH samples of `(ω, φ, d, β, n, seed)`, each in the units 1,
/// 1,000 and a thousandth.
fn figarch_samples(cases: &[(f64, f64, f64, f64, usize, u64)]) -> Vec<(String, Vec<[f64; 2]>)> {
    let mut samples = Vec::new();
    for &(om, phi, d, beta, n, seed) in cases {
        for unit in [1.0, 1e3, 1e-3] {
            let rows: Vec<[f64; 2]> = sim_figarch(n, seed, om, phi, d, beta)
                .iter()
                .map(|r| [r[0] * unit, r[1]])
                .collect();
            samples.push((format!("{om} {d} {n} {seed} {unit}"), rows));
        }
    }
    samples
}

/// Samples turning calm at `split`, where the constant sits on or near its
/// floor.
fn calming_samples(cases: &[(f64, usize, usize)]) -> Vec<(String, Vec<[f64; 2]>)> {
    cases
        .iter()
        .map(|&(calm, split, n)| {
            let rows: Vec<[f64; 2]> = sim_figarch(3000, 4, 0.1, 0.2, 0.45, 0.4)
                .iter()
                .take(n)
                .enumerate()
                .map(|(t, r)| [r[0] * if t < split { 1.0 } else { calm }, 1.0])
                .collect();
            (format!("{calm} {split} {n}"), rows)
        })
        .collect()
}

/// The short samples, among which the gate both opens and shuts.
#[test]
fn a_short_figarch_starts_statistic_and_gate_are_their_definitions() {
    let (opened, shut) = figarch_starts_are_their_definitions(figarch_samples(&[
        (0.1, 0.2, 0.45, 0.4, 400, 1),
        (0.1, 0.2, 0.45, 0.4, 1000, 1),
        (0.1, 0.2, 0.45, 0.4, 1000, 2),
        (0.002, 0.1, 0.8, 0.6, 1000, 2),
        (0.5, 0.1, 0.4, 0.3, 1000, 1),
    ]));
    assert!(opened > 5 && shut > 5, "{opened} {shut}");
}

#[test]
fn a_figarch_starts_statistic_and_gate_are_their_definitions_at_2500_and_6000_rows() {
    figarch_starts_are_their_definitions(figarch_samples(&[
        (0.1, 0.2, 0.45, 0.4, 2500, 1),
        (0.1, 0.2, 0.45, 0.4, 6000, 2),
    ]));
}

#[test]
fn a_figarch_starts_statistic_and_gate_are_their_definitions_at_6000_rows() {
    figarch_starts_are_their_definitions(figarch_samples(&[(0.1, 0.2, 0.45, 0.4, 6000, 1)]));
}

#[test]
fn a_persistent_figarch_starts_statistic_and_gate_are_their_definitions() {
    figarch_starts_are_their_definitions(figarch_samples(&[(0.002, 0.1, 0.8, 0.6, 6000, 1)]));
}

#[test]
fn a_figarch_starts_statistic_and_gate_are_their_definitions_under_a_high_constant() {
    figarch_starts_are_their_definitions(figarch_samples(&[(0.5, 0.1, 0.4, 0.3, 6000, 2)]));
}

#[test]
fn a_calming_figarch_starts_statistic_and_gate_are_their_definitions() {
    figarch_starts_are_their_definitions(calming_samples(&[
        (1e-2, 1000, 1200),
        (1e-2, 2000, 2200),
    ]));
}

#[test]
fn a_deeply_calming_figarch_starts_statistic_and_gate_are_their_definitions() {
    figarch_starts_are_their_definitions(calming_samples(&[(1e-5, 2000, 3000)]));
}

/// A GARCH-type start's statistic is its likelihood's over the null's at
/// Kish's scale, over the larger of the kurtosis and Satterthwaite factors
/// under normal innovations and 1 under a t; its gate and its inputs'
/// collinearity are read from its own information. The gate's and the
/// collinearity rule's own answers have their own tests: this one holds only
/// that the fit passes them that information.
#[test]
fn a_starts_statistic_and_gate_are_its_own_informations() {
    let mut s = 17u64;
    let mut u = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    // a GARCH sample with a heavy tail, an input, and its weights
    let mut h = 1.0;
    let mut rows = Vec::new();
    let mut xs = Vec::new();
    for t in 0..1500 {
        let z = (-2.0 * u().ln()).sqrt() * (2.0 * std::f64::consts::PI * u()).cos();
        let z = if t % 31 == 5 { 2.5 * z } else { z };
        let x = u();
        let y = f64::sqrt(h) * z;
        rows.push([y, 1.0]);
        xs.push(x);
        h = 0.05 + 0.1 * y * y + 0.8 * h + 0.05 * x;
    }
    let noise: Vec<[f64; 2]> = (0..120).map(|_| [u() - 0.5, 1.0]).collect();
    let constant_x: Vec<f64> = vec![0.5; rows.len()];
    let mut scaled = 0;
    for (rows, xs) in [
        (&rows, &[][..]),
        (&rows, &xs[..]),
        (&rows, &constant_x[..]),
        (&noise, &[][..]),
    ] {
        let v = mean_square(rows);
        let floor = OMEGA_FLOOR_FRAC * v;
        let scale = kish_scale(rows);
        let q = xs.len() / rows.len();
        for (vol, dist, targeted) in [
            (GarchVol::Garch, GarchDist::Normal, false),
            (GarchVol::Gjr, GarchDist::Normal, false),
            (GarchVol::Egarch, GarchDist::Normal, false),
            (GarchVol::Garch, GarchDist::T, false),
            (GarchVol::Garch, GarchDist::Normal, true),
        ] {
            if targeted && q > 0 {
                continue;
            }
            for adaptive in [false, true] {
                let what = format!(
                    "{vol:?} {dist:?} {targeted} {adaptive} q={q} n={}",
                    rows.len()
                );
                let got = fit(vol, dist, targeted, adaptive, 0, rows, xs, v, v).expect("a fit");
                let k = vol.k() + q;
                let f0 = constant_variance(dist, rows, v, v, floor, scale);
                let (f, factor, info, j, kp, start) = if targeted {
                    let phi = [got.theta[1], got.theta[2]];
                    let (info, qml, j) =
                        targeted_eval(vol, rows, v, v, &[1.0, 1.0], &phi, true, scale);
                    (info.f, qml, info.h, j, 2, 0)
                } else {
                    let (info, qml, j) =
                        likelihood_eval(vol, dist, k, q, rows, xs, v, &got.theta, true, scale);
                    (info.f, qml, info.h, j, k, 1)
                };
                let (qml, factor) = if dist == GarchDist::Normal {
                    let both = factor.max(kent_satterthwaite_scale(&info, &j, kp, start, scale));
                    (factor, both)
                } else {
                    (1.0, 1.0)
                };
                assert_eq!((got.qml_scale, got.lr_scale), (qml, factor), "{what}");
                scaled += usize::from(factor > 1.0);
                let lr = 2.0 * (f - f0.f) * scale / factor;
                assert!(
                    (got.lr - lr).abs() <= 1e-9 * lr.abs().max(1.0),
                    "{what}: {} {lr}",
                    got.lr
                );
                let want = params_se_identified(
                    vol,
                    dist,
                    targeted,
                    adaptive,
                    if targeted { 3 } else { k },
                    q,
                    rows,
                    xs,
                    v,
                    &got.theta,
                    &info,
                    scale,
                    qml,
                    floor,
                );
                assert_eq!(got.se_ok, want, "{what}");
                let want = q > 0 && !targeted && collinear(&info, got.theta.len(), k);
                assert_eq!(got.collinear, want, "{what}");
            }
        }
    }
    assert!(scaled > 4, "{scaled}");
}

/// The null's fit is at its optimum inside its set, where a t's `ν` stops at
/// its bound, and not at one short of it, from a start far off.
#[test]
fn the_null_fit_is_sound_only_at_its_optimum() {
    let rows: Vec<[f64; 2]> = (0..200)
        .map(|i| {
            let u = (f64::from(i) + 0.5) / 200.0;
            [u - 0.5, 1.0]
        })
        .collect();
    let v = mean_square(&rows);
    let floor = OMEGA_FLOOR_FRAC * v;
    for weight in [1.0, 1e20, 1e-20] {
        let weighted: Vec<[f64; 2]> = rows.iter().map(|r| [r[0], weight]).collect();
        let scale = kish_scale(&weighted);
        for dist in [GarchDist::Normal, GarchDist::T] {
            let null = constant_variance(dist, &weighted, v, v, floor, scale);
            assert!(null.sound, "{dist:?} {weight}: {}", null.f);
        }
    }
    for weight in [1.0, 1e-20] {
        let weighted: Vec<[f64; 2]> = rows.iter().map(|r| [r[0], weight]).collect();
        let scale = kish_scale(&weighted);
        let null = constant_variance(GarchDist::T, &weighted, v, 1e-100, 0.0, scale);
        assert!(null.f.is_finite() && !null.sound, "{weight}: {}", null.f);
    }
}

/// A FIGARCH constant on its floor is read without its error, however wide:
/// on a sample that turns calm, the fit's constant sits on the floor. `φ`
/// and `β` sit at 0 there, where the information is singular, so rounding
/// decides whether `d`'s error is read (PLAN 1077): the sample is the first
/// whose error is.
#[test]
fn a_figarch_constant_on_its_floor_is_read_without_its_error() {
    let read = (3..24).find_map(|seed| {
        let rows: Vec<[f64; 2]> = sim_figarch(2000, seed, 0.1, 0.2, 0.45, 0.4)
            .iter()
            .enumerate()
            .map(|(t, r)| [r[0] * if t < 1000 { 1.0 } else { 1e-5 }, 1.0])
            .collect();
        let v = mean_square(&rows);
        let got = fit(
            GarchVol::Figarch,
            GarchDist::Normal,
            false,
            false,
            30,
            &rows,
            &[],
            v,
            v,
        )
        .expect("a fit");
        let read = got.d_se.is_some_and(f64::is_finite);
        read.then_some((rows, v, got))
    });
    let (rows, v, got) = read.expect("a sample whose error is read");
    let floor = OMEGA_FLOOR_FRAC * v;
    let w = got.theta[0];
    assert!((w - floor).abs() <= 1e-12 * floor, "{w} {floor}");
    let (info, qml, _) = figarch_likelihood_eval(&rows, v, 30, &got.theta, true, kish_scale(&rows));
    let se_om = fisher_se(&info.h, 4, kish_scale(&rows) / qml, 0);
    assert!(se_om > 1e3 * w, "{se_om} {w}");
    assert!(got.se_ok);
}

/// An EGARCH without inputs reports no collinearity, though its information
/// is singular: at returns of one size, `α`'s sensitivity moves with `ω`'s.
#[test]
fn a_start_without_inputs_is_never_collinear() {
    let rows: Vec<[f64; 2]> = (0..300)
        .map(|i| [if (i * 7) % 3 == 0 { 1.0 } else { -1.0 }, 1.0])
        .collect();
    let got = fit(
        GarchVol::Egarch,
        GarchDist::Normal,
        false,
        false,
        0,
        &rows,
        &[],
        1.0,
        1.0,
    )
    .expect("a fit");
    let (info, _, _) = likelihood_eval(
        GarchVol::Egarch,
        GarchDist::Normal,
        4,
        0,
        &rows,
        &[],
        1.0,
        &got.theta,
        true,
        1.0,
    );
    assert!(collinear(&info.h, 4, 4), "the information is singular");
    assert!(!got.collinear);
}

/// A variance of 0 gives no information, though the slopes stay finite there.
#[test]
fn a_ts_information_is_none_at_a_variance_of_zero() {
    let h = student_t_expected_info(
        GarchVol::Garch,
        3,
        0,
        &[[1.0, 1.0]],
        &[],
        1.0,
        &[0.0, 0.0, 0.0, 6.0],
    );
    assert!(h.is_none(), "{h:?}");
}

/// The Satterthwaite scale does not move with a coordinate's unit, at units far
/// from 1 and at weights far from 1.
#[test]
fn the_scale_reads_each_coordinate_in_its_own_unit() {
    let h = [
        2.0, 0.5, 0.2, 0.1, 0.5, 1.5, 0.3, 0.2, 0.2, 0.3, 1.2, 0.4, 0.1, 0.2, 0.4, 1.1,
    ];
    let j = [
        9.0, 2.0, 1.0, 0.5, 2.0, 30.0, 3.0, 1.0, 1.0, 3.0, 7.0, 2.0, 0.5, 1.0, 2.0, 6.0,
    ];
    let pow2 = |e: i64| f64::from_bits(((1023 + e) as u64) << 52);
    // coordinate 0 in a unit of `u`: its row and its column times `u`
    let in_unit = |a: &[f64; 16], u: f64| -> Vec<f64> {
        (0..16)
            .map(|q| {
                let times = |i: usize| if i == 0 { u } else { 1.0 };
                a[q] * times(q / 4) * times(q % 4)
            })
            .collect()
    };
    let plain = kent_satterthwaite_scale(&h, &j, 4, 1, 1.0);
    assert!(plain > 1.0, "{plain}");
    let small = pow2(-332);
    let got = kent_satterthwaite_scale(&in_unit(&h, small), &in_unit(&j, small), 4, 1, 1.0);
    assert!((got - plain).abs() <= 1e-12 * plain, "{got} {plain}");
    // a weight of `2^332` on every row: `H` takes it and `scale` gives it back
    let (hs, js) = (in_unit(&h, small), in_unit(&j, small));
    let weighed: Vec<f64> = hs.iter().map(|v| v * small).collect();
    let one = kent_satterthwaite_scale(&hs, &js, 4, 1, 1.0);
    let other = kent_satterthwaite_scale(&weighed, &js, 4, 1, pow2(332));
    assert_eq!(one.to_bits(), other.to_bits(), "{one} {other}");
}

/// A sample of an EGARCH at `γ = −0.3`.
fn sim_egarch(n: usize, seed: u64) -> Vec<[f64; 2]> {
    let mut s = seed;
    let mut u = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut lh = 0.0f64;
    (0..n)
        .map(|_| {
            let z = (-2.0 * u().ln()).sqrt() * (2.0 * std::f64::consts::PI * u()).cos();
            let y = (0.5 * lh).exp() * z;
            lh = 0.15 * (z.abs() - (2.0 / std::f64::consts::PI).sqrt()) - 0.3 * z + 0.9 * lh;
            [y, 1.0]
        })
        .collect()
}

/// On a short sample the EGARCH likelihood has several optima, and the start's
/// grid, with a negative `γ` in it, reaches the highest that a fine grid of
/// starts finds.
#[test]
fn a_short_egarch_start_reaches_the_higher_optimum() {
    let rows = sim_egarch(96, 204);
    let v = mean_square(&rows);
    let scale = kish_scale(&rows);
    let got = fit(
        GarchVol::Egarch,
        GarchDist::Normal,
        false,
        false,
        0,
        &rows,
        &[],
        v,
        v,
    )
    .expect("a fit");
    let f0 = constant_variance(GarchDist::Normal, &rows, v, v, OMEGA_FLOOR_FRAC * v, scale).f;
    let set = set_of(GarchVol::Egarch, 0, 0.0);
    let obj = |x: &[f64], grad: bool| {
        if !egarch_start_admits(x, &rows, &[], 0, v) {
            return Eval::bad(4);
        }
        likelihood(
            GarchVol::Egarch,
            GarchDist::Normal,
            4,
            0,
            &rows,
            &[],
            v,
            x,
            grad,
        )
    };
    let proj = |x: &[f64]| set.project(x);
    let mut best = f64::NEG_INFINITY;
    for a in [0.02, 0.1, 0.25] {
        for g in [-0.4, -0.2, -0.1, 0.0, 0.1] {
            for b in [0.5, 0.8, 0.95] {
                let start = [vec![v.ln() * (1.0 - b), a, g, b]];
                if let Some(found) = maximize(&obj, &proj, &start, &[1.0; 4], Some(&set)) {
                    best = best.max(found.f);
                }
            }
        }
    }
    let higher = 2.0 * (best - f0) * scale;
    assert!(higher > 9.0, "{higher}");
    let statistic = got.lr * got.lr_scale;
    assert!(statistic >= higher - 1e-6, "{statistic} {higher}");
}
