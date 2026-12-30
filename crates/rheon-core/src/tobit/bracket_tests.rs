//! `tobit`'s brackets: a row known only to lie in `[lower, upper]` (PLAN
//! 853). Its score and information against finite differences of its
//! log-likelihood, what a bracket says once held to the limits, a bracket
//! whose ends meet read as the plain target to the bit, and the rows that
//! teach nothing.

use super::fit::{self, Design};
use super::tests::{cfg, normal, stream};
use super::*;
use crate::model::Extra;

/// A bracket's score `g w̃ + g₂ w̃₂` and information `c w̃w̃' + c₂ w̃₂w̃₂' +
/// c₁₂ (w̃w̃₂' + w̃₂w̃')` are its log-likelihood's derivatives, in both tails,
/// across 0 and on a narrow bracket.
#[test]
fn a_brackets_score_and_information_are_its_likelihoods_derivatives() {
    let d = Design {
        nf: 2,
        icpt: true,
        two: true,
        about: None,
    };
    let x = [0.7, -1.3];
    let ll =
        |psi: &[f64], t: f64, t2: f64| fit::read_bracket(d.zg(&x, psi), psi[3], t, t2).unwrap().ll;
    for (t, t2) in [(-1.0, 0.5), (0.2, 0.25), (-3.0, 2.0), (1.0, 4.0)] {
        for shift in [-30.0, -8.0, -1.0, 0.0, 1.0, 8.0, 30.0] {
            // A fit whose lower end `θt − z'γ` is near `shift`.
            let mut psi = vec![0.0, 0.3, -0.2, 1.1];
            psi[0] = psi[3] * t - d.zg(&x, &psi) + psi[0] - shift;
            let r = fit::read_bracket(d.zg(&x, &psi), psi[3], t, t2).unwrap();
            let (mut w, mut w2) = (vec![0.0; 4], vec![0.0; 4]);
            d.tilde(&x, t, &mut w);
            d.tilde(&x, t2, &mut w2);
            let score: Vec<f64> = (0..4).map(|i| r.g * w[i] + r.g2 * w2[i]).collect();
            let info = |i: usize, m: usize| {
                r.c * w[i] * w[m] + r.c2 * w2[i] * w2[m] + r.c12 * (w[i] - w2[i]) * (w[m] - w2[m])
            };
            let h = 1e-6;
            for i in 0..4 {
                let (mut a, mut b) = (psi.clone(), psi.clone());
                a[i] += h;
                b[i] -= h;
                let fd = (ll(&a, t, t2) - ll(&b, t, t2)) / (2.0 * h);
                assert!(
                    (fd - score[i]).abs() < 1e-5 * (1.0 + fd.abs()),
                    "[{t}, {t2}] {shift} {i}: {fd} {}",
                    score[i]
                );
                for m in 0..4 {
                    let (mut a2, mut b2) = (psi.clone(), psi.clone());
                    a2[m] += h;
                    b2[m] -= h;
                    let sc = |q: &[f64]| {
                        let rr = fit::read_bracket(d.zg(&x, q), q[3], t, t2).unwrap();
                        rr.g * w[i] + rr.g2 * w2[i]
                    };
                    let fd = (sc(&a2) - sc(&b2)) / (2.0 * h);
                    // The score's derivative is minus the information.
                    assert!(
                        (fd + info(i, m)).abs() < 1e-5 * (1.0 + fd.abs()),
                        "[{t}, {t2}] {shift} {i} {m}: {fd} {}",
                        info(i, m)
                    );
                }
            }
            assert!(r.c >= 0.0 && r.c2 >= 0.0 && r.c12 >= 0.0, "{r:?}");
        }
    }
}

/// The score and information a reading gives along `ψ` at features `x`
/// and ends `[t, t₂]`, built as each caller builds them: at the midpoint
/// for a narrow bracket (with its `O(d²)` terms and `alpha` barrier), or
/// at both ends for a wide one.
fn score_and_info(d: &Design, x: &[f64], psi: &[f64], t: f64, t2: f64) -> (Vec<f64>, Vec<f64>) {
    let np = d.np();
    let p = d.p();
    let theta = psi[p];
    let r = fit::read_bracket(d.zg(x, psi), theta, t, t2).unwrap();
    let (mut w, mut w2) = (vec![0.0; np], vec![0.0; np]);
    d.tilde(x, r.at(t, t2), &mut w);
    d.tilde(x, t2, &mut w2);
    let (mut g, mut info) = (vec![0.0; np], vec![0.0; np * np]);
    for i in 0..np {
        g[i] = r.g * w[i];
        for m in 0..np {
            info[i * np + m] = r.c * w[i] * w[m];
        }
        if r.two {
            g[i] += r.g2 * w2[i];
            for m in 0..np {
                info[i * np + m] += r.c2 * w2[i] * w2[m] + r.c12 * (w[i] - w2[i]) * (w[m] - w2[m]);
            }
        }
    }
    if r.mid {
        g[p] += r.g2;
        for i in 0..np {
            info[p * np + i] += r.c12 * w[i];
            info[i * np + p] += r.c12 * w[i];
        }
        info[p * np + p] += r.c2;
    }
    if r.alpha > 0.0 {
        g[p] += r.alpha / theta;
        info[p * np + p] += r.alpha / (theta * theta);
    }
    (g, info)
}

/// A bracket narrow beside the noise is expanded to second order in `d` at
/// its midpoint (`ln(1 + (m² − 1) d²/24)`): at `d max(1, |m|)` under the
/// cut (`d` its width, `m` its midpoint, in standard deviations) it is read
/// so, its `ℓ` matching the exact row plus `ln(t₂ − t) − ½ ln 2π + ln(1 +
/// u)`, its score and information the differences of its `ℓ`; just above
/// the cut, read by its two ends, it agrees to `O(d⁴)` plus the two-end
/// form's rounding. Below `d` of about `1e-8` the two-end form cancels to
/// nothing, and a stream of such rows never started.
#[test]
fn a_narrow_bracket_is_the_exact_row_at_its_midpoint() {
    let d = Design {
        nf: 2,
        icpt: true,
        two: true,
        about: None,
    };
    let x = [0.7, -1.3];
    let theta = 1.1;
    for m in [-30.0, -3.0, -0.4, 0.0, 0.9, 5.0, 60.0] {
        let scale = f64::max(1.0, f64::abs(m));
        for (half, mid_side) in [(0.9e-4, true), (1e-9, true), (1e-12, true), (1.1e-4, false)] {
            // `d = 2 θ h`, so `d max(1, |m|) = 2 half`.
            let h = half / (theta * scale);
            let (t, t2) = (2.0 - h, 2.0 + h);
            let mut psi = vec![0.0, 0.3, -0.2, theta];
            psi[0] = theta * 2.0 - d.zg(&x, &psi) + psi[0] - m;
            let r = fit::read_bracket(d.zg(&x, &psi), theta, t, t2).unwrap();
            assert_eq!(r.mid, mid_side, "{m} {half}");
            assert!(!r.exact);
            assert_eq!(r.alpha > 0.0, mid_side);
            if mid_side {
                assert!((0.74..=1.0).contains(&r.alpha), "{m} {half}: {}", r.alpha);
            }
            let (g, info) = score_and_info(&d, &x, &psi, t, t2);
            // The exact row at the midpoint: differs from the narrow bracket
            // by the `O(d²)` term `u = (m² − 1) d²/24`, at most `1e-7` at
            // `|m| = 60` near the cut and `< 1e-12` deep inside.
            let tm = 0.5 * (t + t2);
            let e = fit::read_row(d.zg(&x, &psi), theta, tm, fit::EXACT).unwrap();
            let mut w = vec![0.0; 4];
            d.tilde(&x, tm, &mut w);
            let width = theta * (t2 - t);
            let u = (m * m - 1.0) * width * width / 24.0;
            for i in 0..4 {
                let gi = e.g * w[i] + if i == 3 { 1.0 / theta } else { 0.0 };
                let tol = if mid_side && half <= 1e-9 {
                    1e-12
                } else {
                    2e-6
                };
                assert!(
                    (g[i] - gi).abs() <= tol * (1.0 + gi.abs()),
                    "{m} {half} {i}: {} {gi}",
                    g[i]
                );
                for k in 0..4 {
                    let ik = e.c * w[i] * w[k]
                        + if i == 3 && k == 3 {
                            1.0 / (theta * theta)
                        } else {
                            0.0
                        };
                    let got = info[i * 4 + k];
                    assert!(
                        (got - ik).abs() <= tol * (1.0 + ik.abs()),
                        "{m} {half} {i} {k}: {got} {ik}"
                    );
                }
            }
            if mid_side {
                let want = e.ll + (t2 - t).ln() - 0.918_938_533_204_672_8 + u.ln_1p();
                assert!(
                    (r.ll - want).abs() <= 1e-12 * (1.0 + want.abs()),
                    "{m} {half}: {} {want}",
                    r.ll
                );
                // The score and negative Hessian are the derivatives of `ℓ`
                // (a step that keeps the row narrow).
                let ll = |q: &[f64]| fit::read_bracket(d.zg(&x, q), q[3], t, t2).unwrap().ll;
                for i in 0..4 {
                    let step = 1e-6;
                    let (mut a, mut b) = (psi.clone(), psi.clone());
                    a[i] += step;
                    b[i] -= step;
                    let fd = (ll(&a) - ll(&b)) / (2.0 * step);
                    assert!(
                        (fd - g[i]).abs() < 1e-5 * (1.0 + fd.abs()),
                        "{m} {half} {i}: {fd} {}",
                        g[i]
                    );
                }
            }
        }
    }
}

/// PLAN 858: across `NARROW = 2e-4`, `mid2` agrees with the two-end form to
/// `O(d⁴)` plus the two-end form's rounding (orders of magnitude below
/// `mid0`'s `1.7e-9 M` jump), every narrow row's sums-form curvature `G_r`
/// stays PSD even for `|m| > 1`, `h_r` matches the exact linearized score
/// without `O(m)` cancellation at large `|m|`, and `fit::leverage` matches
/// `tr(I_r I⁻¹)` from `crate::oracle`.
#[test]
fn narrow_bracket_mid2_is_continuous_psd_and_cancellation_free() {
    let d = Design {
        nf: 2,
        icpt: true,
        two: true,
        about: None,
    };
    let np = d.np();
    let p = d.p();
    let x = [0.7, -1.3];
    let theta = 1.1;
    let t_mid = 2.0;

    // 1. Continuity across the cut (`0.999999 * NARROW` vs `1.000001 * NARROW`)
    //    at the exact `ll`, score and Hessian (adjusting `ll` for the `2e-6`
    //    width step `ln(1.000001 / 0.999999)`).
    let d_ln = (1.000001_f64 / 0.999999_f64).ln();
    for m in [-60.0_f64, -5.0, -0.5, 0.0, 0.5, 1.0, 2.0, 10.0, 60.0] {
        let scale = m.abs().max(1.0);
        let d_lo = 0.999_999 * 2e-4 / scale;
        let d_hi = 1.000_001 * 2e-4 / scale;
        let (t_lo, t2_lo) = (t_mid - 0.5 * d_lo / theta, t_mid + 0.5 * d_lo / theta);
        let (t_hi, t2_hi) = (t_mid - 0.5 * d_hi / theta, t_mid + 0.5 * d_hi / theta);
        let mut psi = vec![0.0, 0.3, -0.2, theta];
        psi[0] = theta * t_mid - d.zg(&x, &psi) + psi[0] - m;
        let r_lo = fit::read_bracket(d.zg(&x, &psi), theta, t_lo, t2_lo).unwrap();
        let r_hi = fit::read_bracket(d.zg(&x, &psi), theta, t_hi, t2_hi).unwrap();
        assert!(r_lo.mid && r_hi.two, "{m}");
        // `mid0` jumped by `1.7e-9` at `m=0` and `1.0e-7` at `m=60`; `mid2`
        // agrees with `two_end` to `two_end`'s own rounding (`~1e-12` at
        // `|m|<=10`, `< 5e-10` at `|m|=60`).
        let ll_jump = ((r_hi.ll - r_lo.ll) - d_ln).abs();
        let ll_tol = if m.abs() <= 10.0 { 2e-11 } else { 1e-9 };
        assert!(ll_jump < ll_tol, "m={m}: ll_jump={ll_jump:.3e}");
        let (g_lo, _) = score_and_info(&d, &x, &psi, t_lo, t2_lo);
        let (g_hi, _) = score_and_info(&d, &x, &psi, t_hi, t2_hi);
        let g_tol = if m.abs() <= 10.0 { 1e-10 } else { 1e-9 };
        for i in 0..np {
            assert!(
                (g_lo[i] - g_hi[i]).abs() < g_tol * (1.0 + g_lo[i].abs()),
                "m={m} i={i}: lo={} hi={}",
                g_lo[i],
                g_hi[i]
            );
        }
    }

    // 2. Option A PSD curvature `G_r`, exact sums-form gradient/Hessian
    //    identity (`h_r - G_r psi + (alpha/theta) e_t == grad`), and
    //    cancellation-free `hm`/`ht` up to `|m| = 1e4`.
    let mut gram = vec![0.0; np * (np + 1) / 2];
    let mut score = vec![0.0; np];
    let mut w = vec![0.0; np];
    for (m, d_val) in [
        (0.0, 2e-4),
        (0.5, 2e-4),
        (1.0, 2e-4),
        (2.0, 9.9e-5),
        (60.0, 3.3e-6),
        (-30.0, 6.6e-6),
        (200.0, 9.9e-7),
        (1e4, 1.9e-8),
    ] {
        let h = 0.5 * d_val / theta;
        let (t, t2) = (t_mid - h, t_mid + h);
        let mut psi = vec![0.0, 0.3, -0.2, theta];
        psi[0] = theta * t_mid - d.zg(&x, &psi) + psi[0] - m;
        let r = fit::read_bracket(d.zg(&x, &psi), theta, t, t2).unwrap();
        assert!(r.mid && (0.74..=1.0).contains(&r.alpha), "{m}: {r:?}");
        assert!(
            r.c > 0.0 && r.c2 >= 0.0 && r.c * r.c2 >= r.c12 * r.c12 * (1.0 - 1e-14),
            "m={m}: Schur failed c={} c2={} c12={}",
            r.c,
            r.c2,
            r.c12
        );
        gram.fill(0.0);
        score.fill(0.0);
        d.tilde(&x, r.at(t, t2), &mut w);
        fit::add_row(np, &r, 1.0, &psi, &w, &[], &mut gram, &mut score);
        // Full `G_r` matrix for eigenvalue check via `crate::oracle`.
        let mut gmat = vec![0.0; np * np];
        for i in 0..np {
            for k in 0..np {
                let (hi, lo) = if i >= k { (i, k) } else { (k, i) };
                gmat[i * np + k] = gram[fit::at(hi, lo)];
            }
        }
        let (eigs, _) = crate::oracle::sym_eigen(&gmat);
        let top = eigs.iter().copied().fold(0.0_f64, f64::max);
        let bot = eigs.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(bot >= -1e-14 * top.max(1.0), "m={m}: non-PSD G_r {eigs:?}");
        // Verify `h_r - G_r psi + (alpha/theta) e_t == grad` and
        // `G_r + (alpha/theta^2) e_t e_t' == info`.
        let (grad_want, info_want) = score_and_info(&d, &x, &psi, t, t2);
        for i in 0..np {
            let gpsi: f64 = (0..np).map(|k| gmat[i * np + k] * psi[k]).sum();
            let grad_got = score[i] - gpsi + if i == p { r.alpha / theta } else { 0.0 };
            assert!(
                (grad_got - grad_want[i]).abs() <= 1e-11 * (1.0 + grad_want[i].abs()),
                "m={m} i={i}: {grad_got} {}",
                grad_want[i]
            );
            for k in 0..np {
                let inf_got = gmat[i * np + k]
                    + if i == p && k == p {
                        r.alpha / (theta * theta)
                    } else {
                        0.0
                    };
                assert!(
                    (inf_got - info_want[i * np + k]).abs()
                        <= 1e-13 * (1.0 + info_want[i * np + k].abs()),
                    "m={m} ({i},{k}): {inf_got} {}",
                    info_want[i * np + k]
                );
            }
        }
        // At `m = 1e4`, `hm` keeps full accuracy where naive `g + c*(-m) + c12*theta` cancels.
        if m == 1e4 {
            let d_f64 = theta * (t2 - t);
            let d2 = d_f64 * d_f64;
            let s = 1.0 + (m * m - 1.0) * d2 / 24.0;
            let hm_exact = (m * d2 / (6.0 * s * s)) * (1.0 - m * m * d2 / 24.0);
            assert!(
                (r.hm - hm_exact).abs() <= 1e-13 * hm_exact.abs(),
                "hm={} exact={hm_exact}",
                r.hm
            );
        }
    }

    // 2b. Verify `mid2` at `0.999999 * NARROW` against 60-digit exact values
    //     of `ln(Φ(m + d/2) − Φ(m − d/2))` and its `(m, θ)` derivatives at
    //     `t_mid = 0, θ = 1.1` (error `O(d⁴)`, < 1e-13 across `m = 0..60`).
    #[allow(clippy::excessive_precision)]
    let ref60 = [
        (
            0.0_f64,
            1.999_999e-4_f64,
            -9.436_132_226_287_700_32e0,
            0.0,
            9.090_909_060_606_090_50e-1,
            9.999_999_966_666_700_55e-1,
            0.0,
            8.264_462_837_465_536_00e-1,
        ),
        (
            0.5,
            1.999_999e-4,
            -9.561_132_225_871_034_51e0,
            4.999_999_983_333_350_27e-1,
            9.090_909_068_181_840_52e-1,
            9.999_999_966_666_700_55e-1,
            3.030_299_990_909_866_34e-9,
            8.264_462_830_578_490_63e-1,
        ),
        (
            2.0,
            9.999_995e-5,
            -1.212_927_940_393_098_17e1,
            1.999_999_998_333_335_00e0,
            9.090_909_113_636_340_14e-1,
            9.999_999_991_666_675_02e-1,
            3.030_299_993_940_163_48e-9,
            8.264_462_789_256_217_78e-1,
        ),
        (
            60.0,
            3.333_331_666_666_666_82e-6,
            -1.813_530_476_785_176_93e3,
            5.999_999_999_994_444_45e1,
            9.090_909_121_203_672_65e-1,
            9.999_999_999_990_740_75e-1,
            1.010_099_998_652_705_80e-10,
            8.264_462_782_376_824_55e-1,
        ),
    ];
    for (m, d_val, ll_ref, g_ref, gt_ref, cm_ref, cmt_ref, ct_ref) in ref60 {
        let h = 0.5 * d_val / theta;
        let r = fit::read_bracket(-m, theta, -h, h).unwrap();
        assert!(r.mid, "m={m}");
        assert!(
            (r.ll - ll_ref).abs() < 1e-12 * (1.0 + ll_ref.abs()),
            "m={m} ll"
        );
        assert!((r.g - g_ref).abs() < 1e-13 * (1.0 + g_ref.abs()), "m={m} g");
        let gt_got = r.g2 + r.alpha / theta;
        assert!((gt_got - gt_ref).abs() < 1e-13, "m={m} gt");
        assert!((r.c - cm_ref).abs() < 1e-14, "m={m} cm");
        assert!((r.c12 - cmt_ref).abs() < 1e-14, "m={m} cmt");
        let ct_got = r.c2 + r.alpha / (theta * theta);
        assert!((ct_got - ct_ref).abs() < 1e-13, "m={m} ct");
    }

    // 3. `fit::leverage` on a buffer of narrow brackets matches
    //    `tr(I_r I⁻¹)` computed via `crate::oracle::solve`.
    let mut rows = Vec::new();
    let mut seed = 858_u64;
    for _ in 0..24 {
        let x1 = normal(&mut seed);
        let x2 = normal(&mut seed);
        let y = 0.5 + 0.3 * x1 - 0.2 * x2 + normal(&mut seed);
        let half = 5e-5; // narrow: d ≈ 1e-4 <= 2e-4
        rows.extend_from_slice(&[x1, x2, y - half, y + half, fit::INTERVAL, 1.0]);
    }
    let mut wk = fit::Work::default();
    let fit::Fit::Converged { psi, info, .. } = fit::fit(&d, &rows, 1.0, None, 24.0, &mut wk)
    else {
        panic!("expected narrow-bracket buffer to converge");
    };
    let lev = fit::leverage(&d, &rows, 1.0, &psi, &info, &mut wk).unwrap();
    // Sum of leverages equals `np` (4) for an unpenalized converged fit.
    assert!(
        (lev.edf - np as f64).abs() < 1e-11,
        "edf={} want {np}",
        lev.edf
    );
    // Check individual trace against `oracle::solve`.
    let mut imat = vec![0.0; np * np];
    for i in 0..np {
        for k in 0..np {
            let (hi, lo) = if i >= k { (i, k) } else { (k, i) };
            imat[i * np + k] = info[fit::at(hi, lo)];
        }
    }
    let mut edf_oracle = 0.0;
    for row in rows.chunks_exact(d.width()) {
        let (xr, t, t2, _, v) = d.parts(row);
        let (_, ir) = score_and_info(&d, xr, &psi, t, t2);
        let mut tr = 0.0;
        for col in 0..np {
            let rhs: Vec<f64> = (0..np).map(|r| ir[r * np + col]).collect();
            let sol = crate::oracle::solve(&imat, &rhs);
            tr += sol[col];
        }
        edf_oracle += v * tr;
    }
    assert!(
        (lev.edf - edf_oracle).abs() < 1e-11,
        "lev.edf={} oracle={edf_oracle}",
        lev.edf
    );
}

/// PLAN 858: a batch fit whose constant-width narrow brackets cross `NARROW`
/// at its optimum converges at every ratio around the cut (0 stalls on both
/// normal-residual and all-`|m| <= 1` datasets where `mid0` stalled on 18/41).
#[test]
fn a_batch_fit_crossing_the_narrow_bracket_cut_converges() {
    let d = Design {
        nf: 1,
        icpt: true,
        two: true,
        about: None,
    };
    let mut wk = fit::Work::default();

    // Case A: all 40 rows have |m| <= 1.0 at the optimum, so all rows flip
    // side of `NARROW` simultaneously as `theta` crosses `NARROW / delta`.
    let mut seed = 7_u64;
    let xs: Vec<f64> = (0..40).map(|_| normal(&mut seed)).collect();
    let ys: Vec<f64> = xs
        .iter()
        .enumerate()
        .map(|(i, &x)| 0.5 + 0.8 * x + if i % 2 == 0 { -0.9 } else { 0.9 })
        .collect();
    let x_mean: f64 = xs.iter().sum::<f64>() / 40.0;
    let y_mean: f64 = ys.iter().sum::<f64>() / 40.0;
    let sxx: f64 = xs.iter().map(|&x| (x - x_mean).powi(2)).sum();
    let sxy: f64 = xs
        .iter()
        .zip(&ys)
        .map(|(&x, &y)| (x - x_mean) * (y - y_mean))
        .sum();
    let b1 = sxy / sxx;
    let b0 = y_mean - b1 * x_mean;
    let rss: f64 = xs
        .iter()
        .zip(&ys)
        .map(|(&x, &y)| (y - (b0 + b1 * x)).powi(2))
        .sum();
    let theta_ols = 1.0 / (rss / 40.0).sqrt();

    for k in 0..=40 {
        let ratio = 0.999_999 + 2e-6 * (k as f64 / 40.0);
        let delta = (2e-4 / theta_ols) * ratio;
        let rows: Vec<f64> = xs
            .iter()
            .zip(&ys)
            .flat_map(|(&x, &y)| [x, y - 0.5 * delta, y + 0.5 * delta, fit::INTERVAL, 1.0])
            .collect();
        let got = fit::fit(&d, &rows, 1.0, None, 40.0, &mut wk);
        assert!(
            matches!(got, fit::Fit::Converged { .. }),
            "all-|m|<=1 ratio={ratio:.9}: {got:?}"
        );
    }

    // Case B: 5 normal-residual seeds (and a shifted-level y + 100 stream)
    // across 41 ratios in `[0.9999, 1.0001]`.
    for y_off in [0.5, 100.0] {
        for s_idx in 0..5u64 {
            let mut s = 100 + s_idx;
            let xs: Vec<f64> = (0..40).map(|_| normal(&mut s)).collect();
            let ys: Vec<f64> = xs
                .iter()
                .map(|&x| y_off + 0.8 * x + normal(&mut s))
                .collect();
            let xm: f64 = xs.iter().sum::<f64>() / 40.0;
            let ym: f64 = ys.iter().sum::<f64>() / 40.0;
            let b1 = xs
                .iter()
                .zip(&ys)
                .map(|(&x, &y)| (x - xm) * (y - ym))
                .sum::<f64>()
                / xs.iter().map(|&x| (x - xm).powi(2)).sum::<f64>();
            let b0 = ym - b1 * xm;
            let th = 1.0
                / (xs
                    .iter()
                    .zip(&ys)
                    .map(|(&x, &y)| (y - (b0 + b1 * x)).powi(2))
                    .sum::<f64>()
                    / 40.0)
                    .sqrt();
            for k in 0..=40 {
                let ratio = 0.9999 + 2e-4 * (k as f64 / 40.0);
                let delta = (2e-4 / th) * ratio;
                let rows: Vec<f64> = xs
                    .iter()
                    .zip(&ys)
                    .flat_map(|(&x, &y)| [x, y - 0.5 * delta, y + 0.5 * delta, fit::INTERVAL, 1.0])
                    .collect();
                let got = fit::fit(&d, &rows, 1.0, None, 40.0, &mut wk);
                assert!(
                    matches!(got, fit::Fit::Converged { .. }),
                    "y_off={y_off} seed={s_idx} ratio={ratio:.7}: {got:?}"
                );
            }
        }
    }

    // Case C: end-to-end recursion on narrow brackets with `|m| > 1` rows
    // never fails a Cholesky factor (Option A keeps `G~` PSD).
    let c = TobitCfg {
        left: None,
        brackets: vec![true],
        ..cfg(1, None, None)
    };
    let mut m = Tobit::new(c).unwrap();
    let mut s = 8580_u64;
    for _ in 0..300 {
        let x = normal(&mut s);
        let y = 0.5 + 0.8 * x + 2.5 * normal(&mut s);
        let half = 5e-5;
        m.step(&[x], &[None, Some(y - half), Some(y + half)], 1.0, 1.0);
    }
    assert!(m.started(0));
    assert_eq!(m.solve_failures(), 0);
}

/// The end of a bracket far in a tail nearer 0 is read with the one-sided
/// row's stable curvature: a bracket `[z, z + 1]` far above the fit has the
/// curvature of the row known only to be above `z`, 1 less about `1/z²`,
/// where `r² − e r` would cancel (that gave 1.0156 at `e = 1e7` and 0 at
/// `1e8`).
#[test]
fn a_far_brackets_near_end_has_the_one_sided_rows_curvature() {
    for e in [40.0, 1e3, 1e5, 1e7, 1e9] {
        for sign in [1.0, -1.0] {
            let (a, b) = if sign > 0.0 {
                (e, e + 1.0)
            } else {
                (-e - 1.0, -e)
            };
            let r = fit::read_bracket(0.0, 1.0, a, b).unwrap();
            let (near, one) = if sign > 0.0 {
                (r.c, fit::read_row(0.0, 1.0, a, fit::RIGHT).unwrap().c)
            } else {
                (r.c2, fit::read_row(0.0, 1.0, b, fit::LEFT).unwrap().c)
            };
            assert!((near - one).abs() <= 1e-15, "{sign} {e}: {near} {one}");
            assert!((one - 1.0).abs() < 1.1 / (e * e) + 1e-15, "{e}: {one}");
        }
    }
}

/// What a bracket says, held to the row's limits: an open end is `None`,
/// an end at or past a limit is open there, and ends that meet are a
/// value.
#[test]
fn a_bracket_held_to_the_limits_reads_each_kind() {
    use Bracket::*;
    let (l, u) = (Some(0.0), Some(10.0));
    let cases = [
        ((None, None), (None, None), Null),
        ((Some(2.0), Some(1.0)), (None, None), Crossed),
        ((Some(1.0), Some(1.0)), (None, None), Point(1.0)),
        ((Some(1.0), Some(3.0)), (None, None), Between(1.0, 3.0)),
        ((None, Some(3.0)), (None, None), Below(3.0)),
        ((Some(1.0), None), (None, None), Above(1.0)),
        // Held to `[0, 10]`.
        ((Some(-5.0), Some(-1.0)), (l, u), Point(0.0)),
        ((Some(-5.0), Some(3.0)), (l, u), Below(3.0)),
        ((None, Some(3.0)), (l, u), Below(3.0)),
        ((Some(4.0), Some(12.0)), (l, u), Above(4.0)),
        ((Some(11.0), None), (l, u), Point(10.0)),
        ((Some(-1.0), Some(11.0)), (l, u), Null),
        ((Some(0.0), Some(3.0)), (l, u), Below(3.0)),
        ((Some(2.0), Some(3.0)), (l, u), Between(2.0, 3.0)),
        ((Some(4.0), Some(4.0)), (l, u), Point(4.0)),
        // Equal ends are the value, as a plain target's, past a limit too.
        ((Some(-4.0), Some(-4.0)), (l, u), Point(-4.0)),
    ];
    for ((lo, hi), (left, right), want) in cases {
        assert_eq!(
            bracket(lo, hi, left, right),
            want,
            "{lo:?} {hi:?} {left:?} {right:?}"
        );
    }
    assert_eq!(bracket_point(Some(-5.0), Some(-1.0), l, u), Some(0.0));
    assert_eq!(bracket_point(Some(1.0), Some(3.0), l, u), None);
}

/// A bracket whose ends are the target, `[y, y]`, is the plain target to
/// the bit: every prediction, extra and coefficient over a stream with rows
/// at both limits, beside a plain target in the same model.
#[test]
fn a_bracket_whose_ends_meet_is_the_plain_target_to_the_bit() {
    let rows = stream(2, 1_500, 7, Some(0.0), Some(4.0));
    let base = TobitCfg {
        n_targets: 2,
        left: Some(0.0),
        right: Some(4.0),
        ..cfg(2, Some(0.0), Some(4.0))
    };
    let mut plain = Tobit::new(base.clone()).unwrap();
    let mut br = Tobit::new(TobitCfg {
        brackets: vec![false, true],
        ..base
    })
    .unwrap();
    for (i, (x, y)) in rows.iter().enumerate() {
        let y2 = y - 0.5;
        let a = plain.step(x, &[Some(*y), Some(y2)], 1.0, 1.0);
        // The bracket's slot carries no value: its ends are after the targets.
        let b = br.step(x, &[Some(*y), None, Some(y2), Some(y2)], 1.0, 1.0);
        let bits = |v: &[f64]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a.pred), bits(&b.pred), "row {i}");
        let ex = |s: &Step| match &s.extra {
            Some(Extra::Tobit { values }) => bits(values),
            _ => Vec::new(),
        };
        assert_eq!(ex(&a), ex(&b), "row {i}");
    }
    let bits = |c: Vec<Vec<f64>>| c.concat().iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(plain.coefficients()), bits(br.coefficients()));
    assert!(plain.started(1));
}

/// A bracket whose two ends the row's offset rounds to one double is the
/// exact row there, the state after it the one `[y, y]` leaves, and that
/// state loads. Kept as a bracket of no width it had no reading, so no fit
/// could be taken while the start held it, and the saved state was refused.
/// Ends one place further apart stay a bracket.
#[test]
fn a_bracket_an_offset_rounds_to_a_point_is_the_exact_row() {
    let c = TobitCfg {
        brackets: vec![true],
        offset: true,
        ..cfg(1, None, None)
    };
    // Doubles near `1e6` are `1.2e-10` apart.
    let o = 1e6;
    let (a, near, far) = (0.25, 0.25 + 1e-11, 0.25 + 1e-9);
    assert!(a < near && a - o == near - o && a - o < far - o);
    let mut s = 17u64;
    let mut m = Tobit::new(c).unwrap();
    for i in 0..300 {
        let x = normal(&mut s);
        let y = o + 1.0 + 0.5 * x + normal(&mut s);
        for (hi, kind) in [(near, 0), (far, 3)] {
            let mut b = m.clone();
            b.step(&[x, o], &[None, Some(a), Some(hi)], 1.0, 1.0);
            assert_eq!(b.row_kinds()[0][kind], m.row_kinds()[0][kind] + 1);
            assert_eq!(Tobit::restore(&b.state()).unwrap(), b, "row {i}, {hi}");
            if hi == near {
                let mut point = m.clone();
                point.step(&[x, o], &[None, Some(a), Some(a)], 1.0, 1.0);
                assert_eq!(b, point, "row {i}");
            }
        }
        m.step(&[x, o], &[None, Some(y - 0.5), Some(y + 0.5)], 1.0, 1.0);
    }
    assert!(m.started(0));
}

/// A bracket so far from the fit that its two ends, in standard deviations,
/// round to one double is read by its width and midpoint, which do not: as
/// the one-sided row at its end nearer the fit, its far end adding nothing.
/// Read by the two rounded ends its curvatures were infinite and 0, and
/// holding the cross term to their product panicked. Past `1e154` its
/// log-likelihood is no double, there is no reading, and the row teaches
/// nothing. In a stream such rows hold the slope at 0, and the state loads
/// after every one.
#[test]
fn a_bracket_past_the_rounding_of_its_ends_is_read_by_its_width() {
    for zg in [1e6, 1e15, 3e17, 3e49, 1e100] {
        let low = fit::read_bracket(zg, 1.0, 0.0, 2.0).unwrap();
        let one = fit::read_row(zg, 1.0, 2.0, fit::LEFT).unwrap();
        assert_eq!((low.g, low.c, low.c12), (0.0, 0.0, 0.0), "{zg}");
        assert_eq!((low.g2, low.c2), (one.g, one.c), "{zg}");
        let high = fit::read_bracket(-zg, 1.0, 0.0, 2.0).unwrap();
        let one = fit::read_row(-zg, 1.0, 0.0, fit::RIGHT).unwrap();
        assert_eq!((high.g2, high.c2, high.c12), (0.0, 0.0, 0.0), "{zg}");
        assert_eq!((high.g, high.c), (one.g, one.c), "{zg}");
    }
    for zg in [1e155, -1e155, 1e300, -1e300] {
        assert_eq!(fit::read_bracket(zg, 1.0, 0.0, 2.0), None, "{zg}");
    }
    let c = TobitCfg {
        brackets: vec![true],
        ..cfg(1, None, None)
    };
    let mut s = 19u64;
    let mut m = Tobit::new(c).unwrap();
    for i in 0..300 {
        let x = normal(&mut s);
        let lo = (1.0 + 0.5 * x + 1.5 * normal(&mut s)).floor();
        if m.start[0].done {
            m.step(&[3e49], &[None, Some(lo), Some(lo + 1.0)], 1.0, 1.0);
            assert_eq!(Tobit::restore(&m.state()).unwrap(), m, "row {i}");
            let c = &m.coefficients()[0];
            assert!(
                c[1].abs() < 1e-47 && c[2] > 0.5 && c[2] < 5.0,
                "row {i}: {c:?}"
            );
        }
        m.step(&[x], &[None, Some(lo), Some(lo + 1.0)], 1.0, 1.0);
    }
    assert!(m.start[0].done);
}

/// Rows that teach a bracketed target nothing: a crossed bracket, both ends
/// open, and a bracket covering both limits leave the state as a null
/// target does, but for the crossed bracket's count.
#[test]
fn a_crossed_or_empty_bracket_teaches_nothing() {
    let c = TobitCfg {
        brackets: vec![true],
        ..cfg(1, Some(0.0), Some(5.0))
    };
    let mut s = 3u64;
    let mut warm = Tobit::new(c).unwrap();
    for _ in 0..300 {
        let x = normal(&mut s);
        let y = (1.0 + 0.5 * x + normal(&mut s)).clamp(0.0, 5.0);
        let (lo, hi) = (y - 0.5, y + 0.5);
        warm.step(&[x], &[None, Some(lo), Some(hi)], 1.0, 1.0);
    }
    assert!(warm.started(0));
    let x = [0.3];
    let mut null = warm.clone();
    null.step(&x, &[None, None, None], 1.0, 1.0);
    for ends in [
        [Some(2.0), Some(1.0)],
        [Some(-1.0), Some(7.0)],
        [None, Some(9.0)],
    ] {
        let mut m = warm.clone();
        m.step(&x, &[None, ends[0], ends[1]], 1.0, 1.0);
        // A crossed bracket is counted, and nothing else moves.
        let crossed = ends[0] > ends[1] && ends[1].is_some();
        assert_eq!(m.row_kinds()[0][4], u64::from(crossed), "{ends:?}");
        m.kinds = null.kinds.clone();
        assert!(m == null, "{ends:?}");
    }
    // Every warm row was between its bracket's ends or at a limit.
    let k = warm.row_kinds()[0];
    assert_eq!(k[0] + k[4], 0, "{k:?}");
    assert_eq!(k[1] + k[2] + k[3], 300, "{k:?}");
}

/// On rows each known only to its bracket of width 1 (no value seen), the
/// one-pass fit comes near the simulation's truth.
#[test]
fn interval_rows_alone_find_the_truth() {
    let c = TobitCfg {
        brackets: vec![true],
        ..cfg(2, None, None)
    };
    let c = TobitCfg { left: None, ..c };
    let mut m = Tobit::new(c).unwrap();
    for (x, y) in stream(2, 20_000, 11, None, None) {
        let lo = y.floor();
        m.step(&x, &[None, Some(lo), Some(lo + 1.0)], 1.0, 1.0);
    }
    let coef = &m.coefficients()[0];
    let want = [1.0, 0.5, -0.3, 1.5];
    for (c, w) in coef.iter().zip(want) {
        assert!((c - w).abs() < 0.05, "{coef:?}");
    }
}

/// Brackets a line threads have a likelihood that rises as `σ → 0` and
/// no maximum: every row ends deep inside its bracket, where its score and
/// its information both fade, so the decrement falls under its cut long
/// before `θ` stops. The fit is named not converged, not taken at an
/// information of `1e-15` of what its rows carry: from there the one-pass
/// recursion solved sums whose pivots were at the rounding, and a last-bit
/// difference in the platform's `exp` moved `ψ` by `1e-4` (CI run
/// 50703428111's Windows legs, PLAN 877). Brackets that no line threads,
/// every other one a unit higher, have a maximum, and it is taken.
#[test]
fn brackets_a_line_threads_have_no_maximum() {
    let d = Design {
        nf: 1,
        icpt: true,
        two: true,
        about: None,
    };
    let mut wk = fit::Work::default();
    for n in [3usize, 4, 6, 10, 40] {
        let rows = |zigzag: bool| -> Vec<f64> {
            (0..n)
                .flat_map(|i| {
                    let x = i as f64 * 0.7 - 1.0;
                    let up = if zigzag && i % 2 == 1 { 1.0 } else { 0.0 };
                    let lo = x - 0.4 + 0.05 * (i % 3) as f64 + up;
                    [x, lo, x + 0.6 + up, fit::INTERVAL, 1.0]
                })
                .collect()
        };
        assert_eq!(
            fit::fit(&d, &rows(false), 1.0, None, n as f64, &mut wk),
            fit::Fit::NotConverged,
            "{n} rows"
        );
        if n >= 4 {
            let got = fit::fit(&d, &rows(true), 1.0, None, n as f64, &mut wk);
            assert!(
                matches!(got, fit::Fit::Converged { .. }),
                "{n} rows: {got:?}"
            );
        }
    }
}
