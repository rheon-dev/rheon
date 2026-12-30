//! `tobit`'s row arithmetic and batch solver against closed forms and the
//! definitions.

use super::*;

/// At 0, `Φ = 1/2`, so `ln Φ = −ln 2`, `λ = φ(0)/Φ(0) = √(2/π)` and the
/// curvature `λ(0 + λ) = 2/π`.
#[test]
fn ln_cdf_at_zero_has_its_closed_form() {
    let r = ln_cdf_at(0.0);
    let pi = std::f64::consts::PI;
    for (got, want) in [
        (r.ln, -std::f64::consts::LN_2),
        (r.lam, (2.0 / pi).sqrt()),
        (r.curv, 2.0 / pi),
        (ln_cdf(0.0), -std::f64::consts::LN_2),
    ] {
        assert!((got - want).abs() <= 1e-15, "{got} {want}");
    }
}

/// A bracket's row against its definition: with `ℓ = ln ∫ θ φ(θx − μ) dx`
/// over `[a, b]` and `e = θX − μ` under the row's truncated density, the
/// gradient in `(μ, θ)` is `(E e, 1/θ − E[eX])` and the information
/// `[[1 − Var e, Cov(e, eX) − E X], [.., 1/θ² + E X² − Var(eX)]]`. The
/// integrals by a 5-point rule on 64 panels, exact to rounding here.
#[test]
fn a_brackets_gradient_and_information_are_the_likelihoods() {
    let nodes = [
        (-0.906_179_845_938_664, 0.236_926_885_056_189),
        (-0.538_469_310_105_683, 0.478_628_670_499_366),
        (0.0, 0.568_888_888_888_889),
        (0.538_469_310_105_683, 0.478_628_670_499_366),
        (0.906_179_845_938_664, 0.236_926_885_056_189),
    ];
    let d = Design {
        nf: 0,
        icpt: true,
        two: true,
        about: None,
    };
    // `(θ, μ, mid, width)` in standard deviations: narrow, and wide across
    // 0, below it and above.
    let cases = [
        (1.0, -3.0, 0.0, 6e-5),
        (1e4, -3.0, 0.0, 6e-5),
        (2.0, 0.5, 0.0, 1.9e-4),
        (1.0, 0.0, 0.3, 2.0),
        (3.0, 1.0, -2.0, 1.5),
        (0.5, -1.0, 2.5, 1.0),
    ];
    for (theta, mu, at_mid, width) in cases {
        let centre = (at_mid + mu) / theta;
        let (a, b) = (centre - 0.5 * width / theta, centre + 0.5 * width / theta);
        let mut wk = Work::default();
        let rows = [a, b, INTERVAL, 1.0];
        let got = evaluate(&d, &rows, 1.0, None, &[mu, theta], true, &mut wk).unwrap();

        let h = (b - a) / 64.0;
        let pts: Vec<(f64, f64)> = (0..64)
            .flat_map(|k| {
                let lo = a + h * f64::from(k);
                nodes.map(|(t, w)| (lo + 0.5 * h * (1.0 + t), 0.5 * h * w))
            })
            .map(|(x, w)| {
                let e = theta * x - mu;
                (x, w * theta * density(e))
            })
            .collect();
        let p: f64 = pts.iter().map(|q| q.1).sum();
        let mean = |f: &dyn Fn(f64) -> f64| pts.iter().map(|&(x, w)| w * f(x)).sum::<f64>() / p;
        let e = |x: f64| theta * x - mu;
        let ex = |x: f64| e(x) * x;
        let (me, mex, mx) = (mean(&e), mean(&ex), mean(&|x| x));
        let want = [
            (wk.grad[0], me),
            (wk.grad[1], 1.0 / theta - mex),
            (wk.info[0], 1.0 - mean(&|x| (e(x) - me).powi(2))),
            (wk.info[1], mean(&|x| (e(x) - me) * (ex(x) - mex)) - mx),
            (
                wk.info[2],
                1.0 / (theta * theta) + mean(&|x| x * x) - mean(&|x| (ex(x) - mex).powi(2)),
            ),
        ];
        assert!(
            (got - p.ln()).abs() <= 1e-12 * p.ln().abs(),
            "{got} {}",
            p.ln()
        );
        // Each on its own scale: `1`, `1/θ` and `1/θ²`.
        let scale = [1.0, 1.0 / theta, 1.0, 1.0 / theta, 1.0 / (theta * theta)];
        for (i, ((got, want), s)) in want.into_iter().zip(scale).enumerate() {
            assert!(
                (got - want).abs() <= 1e-12 * s,
                "{theta} {mu} {width} [{i}]: {got:.15e} {want:.15e}"
            );
        }
    }
}

/// The sums at a fit `b` are the rows' second-order expansion there: the
/// quadratic `h'ψ − ½ ψ'G̃ψ + nₑ ln θ` has the rows' gradient and
/// information at `b`, `h − G̃b + (nₑ/θ) e_θ` and `G̃ + (nₑ/θ²) e_θe_θ'`,
/// on every kind of row, a narrow bracket's included.
#[test]
fn the_sums_match_the_rows_to_second_order_at_their_fit() {
    let d = Design {
        nf: 1,
        icpt: true,
        two: true,
        about: None,
    };
    // Rows `[x, t, t₂, kind, weight]`.
    let rows = [
        [0.5, 1.0, 1.0, EXACT, 2.0],
        [-1.0, 0.0, 0.0, LEFT, 1.5],
        [2.0, 0.7, 0.7, RIGHT, 0.5],
        [1.0, -0.5, 0.9, INTERVAL, 1.25],
        [3.0, 0.1, 0.100_05, INTERVAL, 4.0],
    ];
    let b = [0.3, -0.4, 1.7];
    for row in &rows {
        let mut wk = Work::default();
        evaluate(&d, row, 1.0, None, &b, true, &mut wk).unwrap();
        let (mut gram, mut score) = (vec![0.0; 6], vec![0.0; 3]);
        let mut w = vec![0.0; 6];
        let (exact, all) = sums(&d, row, 1.0, &b, &mut gram, &mut score, &mut w);
        assert_eq!(all, row[4]);
        let theta = b[2];
        for i in 0..3 {
            let mut gb = 0.0;
            for (m, bm) in b.iter().enumerate() {
                gb += gram[if m <= i { at(i, m) } else { at(m, i) }] * bm;
            }
            let barrier = if i == 2 { exact / theta } else { 0.0 };
            let grad = score[i] - gb + barrier;
            assert!(
                (grad - wk.grad[i]).abs() <= 1e-12 * row[4],
                "{row:?} [{i}]: {grad} {}",
                wk.grad[i]
            );
            for m in 0..=i {
                let barrier = if (i, m) == (2, 2) {
                    exact / (theta * theta)
                } else {
                    0.0
                };
                let info = gram[at(i, m)] + barrier;
                assert!(
                    (info - wk.info[at(i, m)]).abs() <= 1e-12 * row[4],
                    "{row:?} [{i} {m}]: {info} {}",
                    wk.info[at(i, m)]
                );
            }
        }
    }
}

/// Rows `[x, t, t₂, kind, weight]` of every kind, enough that no one row
/// pins the fit.
fn mixed_rows() -> Vec<f64> {
    let mut rows = Vec::new();
    for i in 0..48_u32 {
        let x = f64::from(i % 7) - 3.0 + 0.1 * f64::from(i % 5);
        let t = 0.4 * x + f64::from((i * 5) % 11) * 0.3 - 1.5;
        let (t2, kind) = match i % 6 {
            0 | 1 => (t, EXACT),
            2 => (t, LEFT),
            3 => (t, RIGHT),
            4 => (t + 0.8, INTERVAL),
            _ => (t + 5e-5, INTERVAL),
        };
        rows.extend([x, t, t2, kind, 0.5 + f64::from(i % 3)]);
    }
    rows
}

const MIXED: Design = Design {
    nf: 1,
    icpt: true,
    two: true,
    about: None,
};

/// The leverages by their definition, `h_i = tr(I_i I⁻¹)` with `I_i` the
/// row's own information and `I` their sum, both as [`evaluate`] forms
/// them; their sum is the fit's number of coefficients, as `Σ I_i = I`.
#[test]
fn a_leverage_is_the_trace_of_the_rows_share_of_the_information() {
    let (rows, psi, decay) = (mixed_rows(), [0.3, -0.4, 1.7], 0.5);
    let mut wk = Work::default();
    evaluate(&MIXED, &rows, decay, None, &psi, true, &mut wk).unwrap();
    let info = wk.info.clone();
    let full = |p: &[f64]| -> Vec<f64> {
        (0..9)
            .map(|k| {
                let (i, m) = (k / 3, k % 3);
                p[if m <= i { at(i, m) } else { at(m, i) }]
            })
            .collect()
    };
    let inverse = crate::oracle::inverse(&full(&info));
    let got = leverage(&MIXED, &rows, decay, &psi, &info, &mut wk).unwrap();

    let h: Vec<f64> = rows
        .as_chunks::<5>()
        .0
        .iter()
        .map(|row| {
            evaluate(&MIXED, row, decay, None, &psi, true, &mut wk).unwrap();
            let own = full(&wk.info);
            (0..3)
                .flat_map(|i| (0..3).map(move |m| (i, m)))
                .map(|(i, m)| own[3 * i + m] * inverse[3 * m + i])
                .sum()
        })
        .collect();
    let v: Vec<f64> = rows
        .as_chunks::<5>()
        .0
        .iter()
        .map(|r| decay * r[4])
        .collect();
    let s: f64 = v.iter().sum();
    let s2: f64 = v.iter().map(|v| v * v).sum();
    let h_max = h.iter().fold(0.0_f64, |a, &h| a.max(h));
    assert!(h_max < 1.0, "no leverage is clipped");
    assert!((got.edf - 3.0).abs() <= 1e-12, "{}", got.edf);
    assert!((h.iter().sum::<f64>() - 3.0).abs() <= 1e-12);
    assert!((got.h_max - h_max).abs() <= 1e-12, "{} {h_max}", got.h_max);
    let above = h.iter().filter(|&&h| h > 0.5 * H_CUT).count();
    assert!(above > 0 && above < h.len());
    assert_eq!(got.hi_count, above);
    assert!((got.n_kish - s * s / s2).abs() <= 1e-12 * got.n_kish);
}

/// A batch fit starts at the rows' weighted mean and spread of `t`, a
/// bracket at its midpoint: `θ = 1/s`, the intercept `m/s`.
#[test]
fn a_fit_starts_at_the_rows_mean_and_spread() {
    let rows = mixed_rows();
    let decay = 0.5;
    let pairs: Vec<(f64, f64)> = rows
        .as_chunks::<5>()
        .0
        .iter()
        .map(|r| (decay * r[4], 0.5 * (r[1] + r[2])))
        .collect();
    let w: f64 = pairs.iter().map(|p| p.0).sum();
    let m = pairs.iter().map(|p| p.0 * p.1).sum::<f64>() / w;
    let s = (pairs.iter().map(|p| p.0 * (p.1 - m).powi(2)).sum::<f64>() / w).sqrt();
    let got = start(&MIXED, &rows, decay);
    for (got, want) in got.iter().zip([m / s, 0.0, 1.0 / s]) {
        assert!((got - want).abs() <= 1e-13, "{got} {want}");
    }
    // Stored weights far above 1 beside a factor far below it, as a buffer
    // long under decay holds them: each row counts at their product, 1.
    let rows: Vec<f64> = [1e10, -1e10, 2e10]
        .into_iter()
        .flat_map(|t| [0.0, t, t, 0.0, 1e150])
        .collect();
    let m = 2e10 / 3.0;
    let s = (6e20_f64 / 3.0 - m * m).sqrt();
    let got = start(&MIXED, &rows, 1e-150);
    for (got, want) in got.iter().zip([m / s, 0.0, 1.0 / s]) {
        assert!((got - want).abs() <= 1e-12 * want.abs(), "{got} {want}");
    }
}

/// Far above 0, `ln Φ(a) = ln(1 − Φ(−a))`, about `−Φ(−a)`, keeps its
/// relative accuracy: `Φ(−10) = 7.619853024160526e-24`, where `Φ(10)`
/// rounds to 1.
#[test]
fn ln_cdf_far_above_zero_is_not_rounded_away() {
    let want = -7.619_853_024_160_526e-24;
    for got in [ln_cdf_at(10.0).ln, ln_cdf(10.0)] {
        assert!((got - want).abs() <= 1e-13 * -want, "{got:e}");
    }
}
