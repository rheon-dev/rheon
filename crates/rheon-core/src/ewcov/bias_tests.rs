//! `EwCovCfg::bias` (docs/PLAN.md task 244): the unbiased moments against
//! their definition, written from the rows, and a single row of weight read
//! as undefined.

use super::*;
use crate::OnlineModel;

/// A row: its features, its clock and its weight.
type Row = (Vec<f64>, f64, f64);

/// The rows the definition keeps at `now`: positive weight, and inside
/// `window` (age below it, `closed = "right"`), each with its weight
/// `w · 0.5^(age / half_life)`.
/// The rows of weight, decayed to `now`, inside the window cut at `cut`, the
/// clock of the row read (PLAN 688).
fn kept(
    rows: &[Row],
    (now, cut): (f64, f64),
    half_life: f64,
    window: Option<f64>,
) -> Vec<(&[f64], f64)> {
    rows.iter()
        .filter(|(_, t, w)| *w > 0.0 && window.is_none_or(|win| cut - *t < win))
        .map(|(x, t, w)| (x.as_slice(), w * 0.5_f64.powf((now - t) / half_life)))
        .collect()
}

/// The definition at `now`, two-pass: `(V₁, V₂, mean, S)`, `S` the weighted
/// mean of the deviations' outer products, row-major.
fn definition(
    rows: &[Row],
    now: (f64, f64),
    half_life: f64,
    window: Option<f64>,
) -> (f64, f64, Vec<f64>, Vec<f64>) {
    let k = rows[0].0.len();
    let kept = kept(rows, now, half_life, window);
    let v1: f64 = kept.iter().map(|(_, u)| u).sum();
    let v2: f64 = kept.iter().map(|(_, u)| u * u).sum();
    let mean: Vec<f64> = (0..k)
        .map(|a| kept.iter().map(|(x, u)| u * x[a]).sum::<f64>() / v1)
        .collect();
    let mut s = vec![0.0; k * k];
    for (x, u) in &kept {
        for a in 0..k {
            for b in 0..k {
                s[a * k + b] += u * (x[a] - mean[a]) * (x[b] - mean[b]) / v1;
            }
        }
    }
    (v1, v2, mean, s)
}

/// The largest eigenvalue of a symmetric positive semi-definite `3 x 3`
/// matrix by power iteration from `(1, 1, 1)`, which shares nothing with the
/// eigensolver `Pca::of` runs (`crate::oracle`'s is the same one).
fn top_eigenvalue(s: &[f64]) -> f64 {
    let mut v = [1.0, 1.0, 1.0];
    let mut lambda = 0.0;
    for _ in 0..2000 {
        let next: Vec<f64> = (0..3)
            .map(|a| (0..3).map(|b| s[a * 3 + b] * v[b]).sum())
            .collect();
        let norm = next.iter().map(|y| y * y).sum::<f64>().sqrt();
        lambda = norm / v.iter().map(|y| y * y).sum::<f64>().sqrt();
        for a in 0..3 {
            v[a] = next[a] / norm;
        }
    }
    lambda
}

fn cfg(half_life: f64, window: Option<f64>, bias: bool) -> EwCovCfg {
    EwCovCfg {
        n_features: 3,
        decay: crate::Decay::Halflife(half_life),
        stats: vec![
            EwCovStat::Var,
            EwCovStat::Std,
            EwCovStat::Cov,
            EwCovStat::Corr,
            EwCovStat::PartialCorr,
            EwCovStat::Mahal,
        ],
        min_weight: 0.0,
        bias,
        precision_prior: Some(0.05),
        mahal_quantiles: Vec::new(),
        pca: 2,
        pca_every: 0.0,
        max_rows_between_pca: u32::MAX,
        lags: Vec::new(),
        window,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    }
}

/// The slots of `cfg`'s statistics: three variances, three standard
/// deviations, three covariances, three correlations, three partial
/// correlations, the distance, then per component its variance, share,
/// three loadings and score.
const VAR: usize = 0;
const STD: usize = 3;
const COV: usize = 6;
const CORR: usize = 9;
const MAHAL: usize = 15;
const PC: usize = 16;

/// A uniform draw in `[0, 1)` from a seed.
fn uniform(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

/// An irregular stream: steps of 0.5 to 3 clock units, weights over two
/// decades, a fifth of them 0, the first two rows among those, a feature at
/// a level of 100.
fn stream(n: usize, seed: u64) -> Vec<Row> {
    let mut s = seed;
    let mut t = 0.0;
    (0..n)
        .map(|i| {
            if i > 0 {
                t += 0.5 + 2.5 * uniform(&mut s);
            }
            let w = if i < 2 || uniform(&mut s) < 0.2 {
                0.0
            } else {
                10f64.powf(2.0 * uniform(&mut s) - 1.0)
            };
            let a = 3.0 * uniform(&mut s) - 1.0;
            let x = vec![
                a + 100.0,
                0.5 * a + uniform(&mut s),
                uniform(&mut s) - 0.3 * a,
            ];
            (x, t, w)
        })
        .collect()
}

/// The relative errors of a read against the definition scaled by `c`: the
/// variances, the standard deviations, the covariances (of the root of the
/// two variances), the distance in the metric `c·(S + ridge·I)` (its square
/// by the test oracle's LU) and the first component's variance, `c` times
/// the top eigenvalue of `S` by power iteration.
fn errors(pred: &[f64], c: f64, x: &[f64], mean: &[f64], s: &[f64], ridge: f64) -> [f64; 5] {
    let mut e = [0.0f64; 5];
    for a in 0..3 {
        let var = c * s[a * 3 + a];
        e[0] = e[0].max((pred[VAR + a] - var).abs() / var);
        e[1] = e[1].max((pred[STD + a] - var.sqrt()).abs() / var.sqrt());
    }
    for (slot, (a, b)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
        let scale = c * (s[a * 3 + a] * s[b * 3 + b]).sqrt();
        e[2] = e[2].max((pred[COV + slot] - c * s[a * 3 + b]).abs() / scale);
    }
    let metric: Vec<f64> = (0..9)
        .map(|ab| c * (s[ab] + if ab / 3 == ab % 3 { ridge } else { 0.0 }))
        .collect();
    let delta: Vec<f64> = (0..3).map(|a| x[a] - mean[a]).collect();
    let want = crate::oracle::quad_form(&metric, &delta).sqrt();
    e[3] = (pred[MAHAL] - want).abs() / want;
    let top = c * top_eigenvalue(s);
    e[4] = (pred[PC] - top).abs() / top;
    e
}

/// The most the model's `mahal` may be off the definition's, relative
/// (docs/PLAN.md task 274), without a window, to first order: `d² =
/// δᵀ(S + rI)⁻¹δ / c` on both sides, the ridge `r` the model's. The model's
/// `S`, mean, `W` and `Q` from its run ([`super::rounding::Rounding`], each
/// factor the platform's `exp2`), `c = W²/(W² − Q)` within `2ε_W + (2W²ε_W +
/// Qε_Q)/(W² − Q)` and three roundings of itself, its Cholesky form
/// ([`crate::oracle::quad_error`]); the definition's: each weight
/// `w·2^(−age/h)` by the platform's `powf` (its exponent's rounding `|ln
/// u|·u`) within `θ` of itself, every sum `u` of its partial sum, the
/// quotient by `V₁` and `V₁`'s and `V₂`'s own, its LU form
/// ([`crate::oracle::quad_form_error`]); each side's `S` through
/// `|y|ᵀΔS|y|` and its `δ` through `2|y|ᵀΔδ` (`y = (S + rI)⁻¹δ`); the root
/// halving the form's relative error.
fn mahal_error(
    rows: &[Row],
    now: f64,
    h: f64,
    x: &[f64],
    ridge: f64,
    tr: &super::rounding::Rounding,
) -> f64 {
    use crate::oracle::{self, LIBM, U, abs_form};
    let kept = kept(rows, (now, now), h, None);
    let k = 3;
    let theta: Vec<f64> = kept
        .iter()
        .map(|(_, u)| (LIBM + u.ln().abs() + 2.0) * U)
        .collect();
    let (mut v1, mut ev1, mut v2, mut ev2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for ((_, u), th) in kept.iter().zip(&theta) {
        v1 += u;
        ev1 += th * u + U * v1;
        v2 += u * u;
        ev2 += (2.0 * th + U) * u * u + U * v2;
    }
    let mut mean = vec![0.0; k];
    let mut em = vec![0.0; k];
    for a in 0..k {
        let (mut sm, mut e) = (0.0f64, 0.0f64);
        for ((xr, u), th) in kept.iter().zip(&theta) {
            let t = u * xr[a];
            sm += t;
            e += (th + U) * t.abs() + U * sm.abs();
        }
        mean[a] = sm / v1;
        em[a] = e / v1 + mean[a].abs() * (ev1 / v1 + U);
    }
    let mut sd = vec![0.0; k * k];
    let mut es = vec![0.0; k * k];
    for ((xr, u), th) in kept.iter().zip(&theta) {
        for a in 0..k {
            for b in 0..k {
                let t = u * (xr[a] - mean[a]) * (xr[b] - mean[b]) / v1;
                sd[a * k + b] += t;
                es[a * k + b] += (th + 4.0 * U + ev1 / v1) * t.abs() + U * sd[a * k + b].abs();
            }
        }
    }
    for ab in 0..k * k {
        es[ab] += em[ab / k] * em[ab % k];
    }
    let dc_def = 2.0 * ev1 / v1 + (2.0 * v1 * ev1 + ev2) / (v1 * v1 - v2) + 3.0 * U;
    let (w, q) = (tr.w, tr.q);
    let dc_lib = 2.0 * tr.ew + (2.0 * w * w * tr.ew + q * tr.eq) / (w * w - q) + 3.0 * U;
    let m: Vec<f64> = (0..k * k)
        .map(|ab| sd[ab] + if ab / k == ab % k { ridge } else { 0.0 })
        .collect();
    let delta: Vec<f64> = (0..k).map(|a| x[a] - mean[a]).collect();
    let y = oracle::solve(&m, &delta);
    let qf: f64 = delta.iter().zip(&y).map(|(a, b)| a * b).sum();
    let ds: Vec<f64> = (0..k * k)
        .map(|ab| {
            es[ab]
                + tr.ec[ab]
                + if ab / k == ab % k {
                    2.0 * U * m[ab]
                } else {
                    0.0
                }
        })
        .collect();
    let dd: Vec<f64> = (0..k)
        .map(|a| em[a] + tr.em[a] + 3.0 * U * delta[a].abs())
        .collect();
    let dq = abs_form(&y, &ds, &y)
        + 2.0 * y.iter().zip(&dd).map(|(a, b)| a.abs() * b).sum::<f64>()
        + oracle::quad_error(&m, &delta, &oracle::cholesky_backward(&m))
        + oracle::quad_form_error(&m, &delta);
    0.5 * (dq / qf + dc_lib + dc_def) + 4.0 * U
}

/// Every unbiased moment is the definition's, `c = V₁² / (V₁² − V₂)` times
/// the weighted mean of the deviations' products, with and without a
/// window, over irregular steps and rows of weight 0 (hard rule 9, the first
/// two rows among them); `mahal` is in the metric of `c·(S + s·prior·I)`
/// ([`errors`]). Without a window, to 1e-12. Under one the moments are a
/// subtraction whose rounding is the history's, not the few rows a short
/// window holds (`crate::window`'s module docs), so the biased twin is held
/// to its own definition beside it and the factor may add no more than a
/// few times the twin's error. Every correlation, the components' shares
/// within a rounding, their loadings and scores and the weight are the
/// twin's, to the bit.
#[test]
fn the_unbiased_moments_are_the_definition() {
    let h = 4.0;
    let rows = stream(220, 2026);
    for window in [None, Some(9.0)] {
        let mut unbiased = EwCovModel::new(cfg(h, window, false)).unwrap();
        let mut biased = EwCovModel::new(cfg(h, window, true)).unwrap();
        let (mut worst, mut twin_worst, mut checked) = ([0.0f64; 5], [0.0f64; 5], 0);
        // The model's run's rounding, for `mahal`'s bound (task 274).
        let mut tr =
            super::rounding::Rounding::new(3, (crate::oracle::LIBM + 1.0) * crate::oracle::U);
        let mut mahal_share = 0.0f64;
        for i in 0..rows.len() {
            let (x, t, w) = &rows[i];
            let d = if i == 0 { 0.0 } else { t - rows[i - 1].1 };
            let ridge = 0.05 * unbiased.view().precision_scale();
            let tr_before = tr.clone();
            tr.update(x, crate::Decay::Halflife(h).factor(d), *w);
            let got = unbiased.step(x, &[], d, *w);
            let twin = biased.step(x, &[], d, *w);
            assert_eq!(got.n_eff.to_bits(), twin.n_eff.to_bits(), "row {i}");
            for slot in CORR..MAHAL {
                assert_eq!(
                    got.pred[slot].to_bits(),
                    twin.pred[slot].to_bits(),
                    "row {i}"
                );
            }
            for j in 0..2 {
                let base = PC + j * 6;
                for slot in (base + 2)..(base + 6) {
                    assert_eq!(
                        got.pred[slot].to_bits(),
                        twin.pred[slot].to_bits(),
                        "row {i}"
                    );
                }
                let (a, b) = (got.pred[base + 1], twin.pred[base + 1]);
                assert!(
                    (a - b).abs() <= 4.0 * f64::EPSILON * b.abs() || (a.is_nan() && b.is_nan()),
                    "row {i} pc{j} share {a} against {b}"
                );
            }
            if i == 0 {
                continue;
            }
            let now = rows[i - 1].1;
            let cut = (now, rows[i].1);
            let held = kept(&rows[..i], cut, h, window).len();
            if held < 2 {
                for slot in [VAR, STD, COV, MAHAL, PC] {
                    assert!(got.pred[slot].is_nan(), "row {i} slot {slot}");
                }
                continue;
            }
            // Fewer than four rows leave three columns' matrix singular, and
            // `mahal` then reads a window's rounding against the ridge alone.
            if window.is_some() && held < 4 {
                continue;
            }
            let (v1, v2, mean, s) = definition(&rows[..i], cut, h, window);
            let c = v1 * v1 / (v1 * v1 - v2);
            let (e, te) = (
                errors(&got.pred, c, x, &mean, &s, ridge),
                errors(&twin.pred, 1.0, x, &mean, &s, ridge),
            );
            for q in 0..5 {
                worst[q] = worst[q].max(e[q]);
                twin_worst[q] = twin_worst[q].max(te[q]);
            }
            // Without a window, `mahal` is held row by row to its derived
            // bound (task 274) rather than to the shared `1e-12`; it reads
            // the moments before the row, which the run had reached.
            // Measured on aarch64 (macOS): at most 0.071 of the bound.
            if window.is_none() {
                let bound = mahal_error(&rows[..i], now, h, x, ridge, &tr_before);
                assert!(
                    e[3] <= bound,
                    "row {i}: mahal off by {:e}, past its bound {bound:e}",
                    e[3]
                );
                mahal_share = mahal_share.max(e[3] / bound);
            }
            checked += 1;
        }
        assert!(checked > 120, "{checked}");
        println!("window {window:?}: {worst:?}, the twin {twin_worst:?}, over {checked} reads");
        if window.is_none() {
            println!("mahal: largest share of its bound {mahal_share:e}");
        }
        for q in 0..5 {
            let bound = match window {
                None if q == 3 => f64::INFINITY,
                None => 1e-12,
                Some(_) => (4.0 * twin_worst[q]).max(1e-12),
            };
            assert!(
                worst[q] < bound,
                "{window:?} error {q}: {worst:?} {twin_worst:?}"
            );
        }
    }
}

/// `W² / (W² − Q)` is `n / (n − 1)` for `n` unit rows and no decay, to the
/// bit, and undefined before a row, on the first, and without `Q`.
#[test]
fn the_factor_is_bessels_for_unit_rows_and_undefined_for_one() {
    let mut c = EwCov::new(1);
    assert!(c.unbiased_factor().is_nan());
    for n in 1..60u32 {
        c.update(&[f64::from(n).sin()], 1.0, 1.0);
        let n = f64::from(n);
        if n == 1.0 {
            assert!(c.unbiased_factor().is_nan());
        } else {
            assert_eq!(
                c.unbiased_factor().to_bits(),
                (n / (n - 1.0)).to_bits(),
                "{n}"
            );
        }
    }
    c.set_moments(&[0.0], &[1.0], 3.0, None);
    assert!(c.unbiased_factor().is_nan());
    // A sum of squares of 0 beside a weight is one no digit was kept of
    // (`crate::truncated`'s floor), not a sum of none: no factor, where
    // `W² / (W² − 0)` would read the weighted mean as unbiased.
    c.set_moments(&[0.0], &[1.0], 3.0, Some(0.0));
    assert!(c.unbiased_factor().is_nan());
}

/// A window of light rows after heavy ones: where the subtraction keeps
/// digits of the window's squared weights, the eleven equal rows inside it
/// read `c = 11 / 10`, the biased twin's variance times Bessel's factor,
/// to the digits kept; where it keeps none (rows of `1e-7` after rows of
/// 1), Kish's size is the window's count of rows ([`EwCov::n_kish`];
/// PLAN 778), and the factor `11 / 10` to the rounding. It was undefined
/// there, and the variance null. Under a decay, where the Kish sums keep
/// no low part: without one they keep every digit (PLAN 778).
#[test]
fn a_window_whose_squared_weights_kept_no_digit_reads_the_count() {
    for (light, digits) in [(1e-3, true), (1e-7, false)] {
        let model = |bias: bool| {
            // Eleven rows one unit apart at ages 1 to 11 from the row read
            // (the window is cut there, PLAN 688).
            let mut c = cfg(1e12, Some(11.0), bias);
            c.stats = vec![EwCovStat::Var];
            c.precision_prior = None;
            c.pca = 0;
            let mut m = EwCovModel::new(c).unwrap();
            m.set_window_closed(crate::WindowClosed::Both);
            m
        };
        let (mut unbiased, mut biased) = (model(false), model(true));
        let mut s = 5u64;
        let (mut got, mut twin) = (Vec::new(), Vec::new());
        for i in 0..1013 {
            let x = [uniform(&mut s), uniform(&mut s), uniform(&mut s)];
            let w = if i < 1000 { 1.0 } else { light };
            let d = if i == 0 { 0.0 } else { 1.0 };
            got = unbiased.step(&x, &[], d, w).pred;
            twin = biased.step(&x, &[], d, w).pred;
        }
        assert!(twin[0].is_finite() && twin[0] > 0.0, "{light}: {twin:?}");
        if digits {
            let want = 11.0 / 10.0 * twin[0];
            assert!(
                (got[0] - want).abs() <= 1e-3 * want,
                "{light}: {got:?} {want}"
            );
        } else {
            let want = 11.0 / 10.0 * twin[0];
            assert!(
                (got[0] - want).abs() <= 1e-14 * want,
                "{light}: {got:?} {want}"
            );
        }
    }
}

/// One row of weight has no spread to correct (hard rule 9): read before
/// any, on the first, and aged by rows of weight 0 after it, every second
/// moment is NaN however the rounding of `W²` against `Q` falls, where the
/// biased twin reads 0; the correlations are NaN in both. Rows of weight 0
/// before and after it, and a second row of weight, leave the moments the
/// definition's: nothing undefined reached the state. The factor alone
/// would have read some of these rows as a variance of 0, `W² − Q` landing
/// a hair above zero: the count of such reads is printed evidence that the
/// rows-of-weight rule is the one deciding.
#[test]
fn one_row_of_weight_reads_undefined_however_the_rounding_falls() {
    let mut above_zero = 0;
    for (h, heavy) in [
        (3.0, 5.0),
        (0.7, 2.5),
        (11.0, 7.25),
        (1.3, 3.0),
        (29.0, 2.0),
    ] {
        for window in [None, Some(40.0)] {
            let mut unbiased = EwCovModel::new(cfg(h, window, false)).unwrap();
            let mut biased = EwCovModel::new(cfg(h, window, true)).unwrap();
            let mut s = 99u64;
            let mut rows: Vec<Row> = Vec::new();
            let mut t = 0.0;
            for i in 0..30 {
                let d = if i == 0 {
                    0.0
                } else {
                    0.25 + 1.5 * uniform(&mut s)
                };
                t += d;
                let w = match i {
                    3 => heavy,
                    i if i >= 20 => 1.0,
                    _ => 0.0,
                };
                let x = vec![
                    uniform(&mut s),
                    uniform(&mut s) + 4.0,
                    uniform(&mut s) - 1.0,
                ];
                let one = unbiased.cov.rows_learned() == 1;
                // `W² − Q` a hair above 0 (Kish's size a hair above 1):
                // the factor's own margin now reads it as undefined too, so
                // the case is told from the sums.
                if one && unbiased.cov.n_kish().is_some_and(|n| n > 1.0) {
                    above_zero += 1;
                }
                let got = unbiased.step(&x, &[], d, w);
                let twin = biased.step(&x, &[], d, w);
                if (4..=20).contains(&i) {
                    assert!(one, "row {i}");
                    for slot in [VAR, STD, COV, MAHAL] {
                        assert!(got.pred[slot].is_nan(), "h {h} row {i} slot {slot}");
                    }
                    assert_eq!(twin.pred[VAR], 0.0, "h {h} row {i}");
                    assert!(got.pred[CORR].is_nan() && twin.pred[CORR].is_nan());
                }
                if i >= 22 {
                    let now = rows[i - 1].1;
                    let (v1, v2, _, sm) = definition(&rows, (now, now), h, window);
                    let var = v1 * v1 / (v1 * v1 - v2) * sm[0];
                    assert!(
                        (got.pred[VAR] - var).abs() <= 1e-12 * var,
                        "h {h} row {i}: {} against {var}",
                        got.pred[VAR]
                    );
                }
                rows.push((x, t, w));
            }
        }
    }
    println!("reads of one row of weight whose W² − Q rounded above zero: {above_zero}");
    assert!(above_zero > 0, "no read exercised the rule");
}

/// A component refreshed while one row of weight is read has a variance of
/// NaN, and the next refresh, with two, a number; the loadings are the
/// biased twin's throughout.
#[test]
fn a_component_refreshed_on_one_row_of_weight_recovers_at_the_next() {
    let mut unbiased = EwCovModel::new(cfg(5.0, None, false)).unwrap();
    let mut biased = EwCovModel::new(cfg(5.0, None, true)).unwrap();
    let mut s = 7u64;
    for (i, w) in [0.0, 2.0, 0.0, 1.0, 1.0].into_iter().enumerate() {
        let x = [uniform(&mut s), uniform(&mut s), uniform(&mut s)];
        let d = if i == 0 { 0.0 } else { 1.0 };
        unbiased.step(&x, &[], d, w);
        biased.step(&x, &[], d, w);
        let (u, b) = (unbiased.pca().unwrap(), biased.pca().unwrap());
        assert_eq!(u.loadings, b.loadings, "row {i}");
        // Refreshed after the row: one row of weight after rows 1 and 2.
        if (1..=2).contains(&i) {
            assert!(u.eig[0].is_nan() && b.eig[0] == 0.0, "row {i}: {u:?}");
        } else if i >= 3 {
            let c = unbiased.cov.unbiased_factor();
            assert_eq!(u.eig[0].to_bits(), (c * b.eig[0]).to_bits(), "row {i}");
        }
    }
}

/// Under a window, the rows of weight counted are the window's: rows two
/// clock units apart under a window of 2.5 leave one row inside at every
/// read (the row before it; the window is cut at the row read, PLAN 688),
/// undefined, though the model has learned them all.
#[test]
fn a_window_holding_one_row_of_weight_reads_undefined() {
    let mut unbiased = EwCovModel::new(cfg(4.0, Some(2.5), false)).unwrap();
    let mut biased = EwCovModel::new(cfg(4.0, Some(2.5), true)).unwrap();
    let mut s = 21u64;
    for i in 0..40 {
        let x = [uniform(&mut s), uniform(&mut s), uniform(&mut s)];
        let d = if i == 0 { 0.0 } else { 2.0 };
        let got = unbiased.step(&x, &[], d, 1.0);
        let twin = biased.step(&x, &[], d, 1.0);
        if i >= 2 {
            assert!((got.n_eff - 1.0).abs() < 1e-12, "row {i}: {}", got.n_eff);
            assert!(
                got.pred[VAR].is_nan() && got.pred[MAHAL].is_nan(),
                "row {i}"
            );
            assert_eq!(twin.pred[VAR], 0.0, "row {i}");
        }
    }
    assert_eq!(unbiased.rows_read(), 2, "the last read's, and the last");
}

/// Components refreshed while the unbiased scale is not yet defined (one
/// row read, under `bias = false`) are refreshed again on the next row,
/// where it is. Left to the cadence, their NaN variances stood for all of
/// it (review 2026-11-23, COV-1), on a first row whose weight alone reaches
/// `min_weight`, and under a window right after a gap that emptied it.
#[test]
fn components_wait_for_a_defined_scale() {
    let rows = |seed: u64| -> Vec<Vec<f64>> {
        let mut s = seed;
        (0..40)
            .map(|_| {
                let f = super::tests::lcg(&mut s);
                vec![
                    f + super::tests::lcg(&mut s),
                    2.0 * f,
                    super::tests::lcg(&mut s),
                ]
            })
            .collect()
    };
    let finite = |m: &EwCovModel| {
        m.pca
            .as_ref()
            .is_some_and(|p| p.eig.iter().all(|v| v.is_finite()))
    };
    // A first row of weight 5 against a `min_weight` of 1, components every
    // 1000 clock units: the second row's refresh is the first defined one.
    let mut c = cfg(50.0, None, false);
    c.min_weight = 1.0;
    c.pca_every = 1000.0;
    let mut m = EwCovModel::new(c).unwrap();
    let data = rows(3);
    m.step(&data[0], &[], 1.0, 5.0);
    for x in &data[1..4] {
        m.step(x, &[], 1.0, 1.0);
    }
    assert!(finite(&m), "{:?}", m.pca);
    // A window of 10 clock units, components every 50: good components,
    // then a gap of 100 that empties the window and brings the cadence
    // round. The row after it is read alone, and the next row's refresh is
    // defined.
    let mut c = cfg(50.0, Some(10.0), false);
    c.pca_every = 50.0;
    let mut m = EwCovModel::new(c).unwrap();
    for x in &data[..20] {
        m.step(x, &[], 1.0, 1.0);
    }
    assert!(finite(&m), "{:?}", m.pca);
    m.step(&data[20], &[], 100.0, 1.0);
    for x in &data[21..24] {
        m.step(x, &[], 1.0, 1.0);
    }
    assert!(finite(&m), "{:?}", m.pca);
}

/// PLAN 656 (THY-15 (1)): `W² − Q` is a difference of two roundings, read
/// only above `64 ε W²`. One row of weight after a decay left `W²` and `Q`
/// an ulp apart, and the factor was `6.8e15` (the review's case, `w =
/// 1.21`, `λ = 2^-1.48`), where it is undefined. Two unit rows `g`
/// half-lives apart are worth `(1 + 2^-g)² / 2^(1-g)` exactly (the weights
/// and `W` are exact): the factor reads it to a thirty-second at `g = 44`
/// and 46, inside the margin, and is NaN at 48 and 50, beyond it, where the
/// roundings are a sixteenth of `W² − Q` and more. Ordinary streams are
/// far inside it and move no bit (`the_factor_is_bessels_...` above).
#[test]
fn the_unbiased_factor_reads_w2_less_q_only_above_its_rounding() {
    let mut one = EwCov::new(1);
    one.update(&[1.0], 1.0, 1.21);
    one.decay(2f64.powf(-1.48));
    assert!(one.n_kish().is_some_and(|n| n > 1.0), "the case");
    assert!(one.unbiased_factor().is_nan(), "{}", one.unbiased_factor());
    for (g, inside) in [(44, true), (46, true), (48, false), (50, false)] {
        let mut c = EwCov::new(1);
        c.update(&[0.0], 1.0, 1.0);
        c.update(&[1.0], 0.5f64.powi(g), 1.0);
        let a = 0.5f64.powi(g);
        let exact = (1.0 + a) * (1.0 + a) / (2.0 * a);
        let got = c.unbiased_factor();
        if inside {
            assert!(
                (got - exact).abs() <= exact / 32.0,
                "{g}: {got:e} against {exact:e}"
            );
        } else {
            assert!(got.is_nan(), "{g}: {got:e} against {exact:e}");
        }
    }
}

/// The factor's margin is `64 ε` of `W²` (or of Kish's `n`), however large
/// the weights are, and it reads `n / (n − 1)` where the squares are kept at a
/// power of two of their own.
#[test]
fn the_unbiased_factor_margin_is_relative_to_the_weights_and_to_the_count() {
    // The squares of 1e-100 are under the doubles: they are kept scaled.
    let two_rows = |w: f64, g: i32| {
        let mut c = EwCov::new(1);
        c.update(&[0.0], 1.0, w);
        c.update(&[1.0], 1.0, w * 0.5f64.powi(g));
        c
    };
    // Plain: weights of 1000, so `W²` is 1e6 and the margin 1.4e-8, over
    // `W² − Q = 2e6 a`: at `a = 2^-48`, 7e-9, under it.
    assert!(two_rows(1000.0, 48).unbiased_factor().is_nan());
    assert!(two_rows(1000.0, 44).unbiased_factor().is_finite());
    assert!(two_rows(0.001, 44).unbiased_factor().is_finite());
    assert!(two_rows(0.001, 48).unbiased_factor().is_nan());
    // Scaled: `n − 1 = 2a/(1 + a²)` against `64 ε n`, `n = 2`: 2.8e-14.
    let c = two_rows(1e-100, 47);
    assert_ne!(c.q_sum.s, 0, "the squares are kept at a scale");
    assert!(c.unbiased_factor().is_nan(), "n − 1 = 1.4e-14 is under it");
    assert!(two_rows(1e-100, 44).unbiased_factor().is_finite());
    let c = two_rows(1e-100, 44);
    let (a, n) = (0.5f64.powi(44), c.n_kish().unwrap());
    assert!((n - (1.0 + a) * (1.0 + a) / (1.0 + a * a)).abs() < 1e-15);
    assert!((c.unbiased_factor() - n / (n - 1.0)).abs() <= 1e-9 * n / (n - 1.0));
    // Unit rows at the scale: Bessel's.
    let mut u = EwCov::new(1);
    for i in 0..9 {
        u.update(&[f64::from(i)], 1.0, 1e-100);
    }
    assert_ne!(u.q_sum.s, 0);
    assert!((u.unbiased_factor() - 9.0 / 8.0).abs() < 1e-14);
}

/// A target's Kish count from its weight: `W² / Q`, at the sum's own scale,
/// for a weight outside the doubles' squares too; none before a row.
#[test]
fn a_targets_kish_count_is_its_weight_squared_over_its_sum_of_squares() {
    for scale in [1.0, 1e-100] {
        let mut t = TargetMoments::new(2);
        let mut w = [0.0; 2];
        for (target, y, weight) in [
            (0, 1.0, 1.0),
            (0, 2.0, 2.0),
            (0, 4.0, 3.0),
            (1, 5.0, 1.0),
            (1, 6.0, 1.0),
        ] {
            let weight = weight * scale;
            let was = w[target];
            w[target] += weight;
            t.learn(target, y, was / w[target], weight / w[target], 1.0, weight);
        }
        let n0 = t.n_kish_of(0, w[0]).unwrap();
        assert!((n0 / (36.0 / 14.0) - 1.0).abs() < 1e-14, "{scale}: {n0}");
        let n1 = t.n_kish_of(1, w[1]).unwrap();
        assert!((n1 / 2.0 - 1.0).abs() < 1e-14, "{scale}: {n1}");
    }
    assert_eq!(TargetMoments::new(1).n_kish_of(0, 0.0), None);
}
