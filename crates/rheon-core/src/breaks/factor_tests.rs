//! The long-run factor ([`super::factor`]) against its definition by brute
//! force over the list of rows: each centred term formed at the read, every
//! pair summed (PLAN 596, the long-run factor; Fable's ANSWERS-6).

use super::factor::{CH_SQ, CH_T, CH_Z, through_t};
use super::*;

fn normal(g: &mut crate::SplitMix64) -> f64 {
    let u = 1.0 - g.uniform();
    let v = g.uniform();
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// A folded row as the brute force keeps it.
pub(super) struct Row {
    pub w: f64,
    /// Each channel's term where its group folds the row: `t`, `z² − 1`, `z`.
    pub terms: [Option<f64>; 3],
    /// The decay since its fold: its present weight is `w · since`.
    pub since: f64,
    /// Its pairs with the rows before it: `(s, K, ω_s at this row's fold)`.
    pub pairs: Vec<(usize, f64, f64)>,
    pub stamp: f64,
}

/// `E0[e' A e]` for independent unit terms, `e = M t` with `M = I − X C
/// X' diag(m)` and `C = (X' diag(m) X)⁻¹`, `X` the columns `cols`: `tr A −
/// 2 tr(C X' diag(m) A X) + tr(C X' A X C X' diag(m²) X)`, each matrix
/// formed by loops over the rows and the pairs, `A` given by its diagonal
/// `diag` and its pairs `(τ, s, a)` (at both `(τ, s)` and `(s, τ)`).
fn null_mean(diag: &[f64], pairs: &[(usize, usize, f64)], cols: &[Vec<f64>], m: &[f64]) -> f64 {
    let quad = |x: &[f64], y: &[f64]| -> f64 {
        let mut s: f64 = diag.iter().zip(x).zip(y).map(|((g, a), b)| g * a * b).sum();
        for &(t, u, a) in pairs {
            s += a * (x[t] * y[u] + x[u] * y[t]);
        }
        s
    };
    let k = cols.len();
    let mx: Vec<Vec<f64>> = cols
        .iter()
        .map(|c| c.iter().zip(m).map(|(x, w)| x * w).collect())
        .collect();
    let mut xmx = [[0.0; 2]; 2];
    let mut j = [[0.0; 2]; 2];
    let mut p = [[0.0; 2]; 2];
    let mut v = [[0.0; 2]; 2];
    for a in 0..k {
        for b in 0..k {
            xmx[a][b] = cols[a].iter().zip(&mx[b]).map(|(x, y)| x * y).sum();
            j[a][b] = quad(&mx[a], &cols[b]);
            p[a][b] = quad(&cols[a], &cols[b]);
            v[a][b] = mx[a].iter().zip(&mx[b]).map(|(x, y)| x * y).sum();
        }
    }
    let c = if k == 1 {
        [[1.0 / xmx[0][0], 0.0], [0.0, 0.0]]
    } else {
        let det = xmx[0][0] * xmx[1][1] - xmx[0][1] * xmx[1][0];
        [
            [xmx[1][1] / det, -xmx[0][1] / det],
            [-xmx[1][0] / det, xmx[0][0] / det],
        ]
    };
    let mul = |a: &[[f64; 2]; 2], b: &[[f64; 2]; 2]| {
        let mut o = [[0.0; 2]; 2];
        for r in 0..k {
            for q in 0..k {
                o[r][q] = (0..k).map(|i| a[r][i] * b[i][q]).sum();
            }
        }
        o
    };
    let tr = |a: &[[f64; 2]; 2]| (0..k).map(|i| a[i][i]).sum::<f64>();
    let tr_a: f64 = diag.iter().sum();
    tr_a - 2.0 * tr(&mul(&c, &j)) + tr(&mul(&mul(&mul(&c, &p), &c), &v))
}

/// `(f, ν)` of channel `ch` by the definition (the module docs of
/// [`super::factor`]), from the list of rows: the terms less their least
/// squares on `(1, ω)` at the weights `ω` (or on `ω` alone where the
/// present weights are all equal), the lag 0's and the kernel's quadratic
/// forms in them, and the null mean of each by its trace.
pub(super) fn brute(rows: &[Row], indicator: bool, ch: usize) -> Option<(f64, f64)> {
    let _ = indicator;
    let idx: Vec<usize> = (0..rows.len())
        .filter(|&i| rows[i].terms[ch].is_some())
        .collect();
    let at: std::collections::HashMap<usize, usize> =
        idx.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let om: Vec<f64> = idx.iter().map(|&i| rows[i].w * rows[i].since).collect();
    let t: Vec<f64> = idx.iter().map(|&i| rows[i].terms[ch].unwrap()).collect();
    let g: Vec<f64> = idx
        .iter()
        .map(|&i| rows[i].since.sqrt() * rows[i].w * rows[i].w)
        .collect();
    let mut pairs = Vec::new();
    for &i in &idx {
        let r = &rows[i];
        for &(s, k, oms) in &r.pairs {
            if let Some(&ks) = at.get(&s) {
                pairs.push((at[&i], ks, r.since.sqrt() * k * r.w * oms));
            }
        }
    }
    let (s1, s2, s3): (f64, f64, f64) = (
        om.iter().sum(),
        om.iter().map(|o| o * o).sum(),
        om.iter().map(|o| o * o * o).sum(),
    );
    if s2.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let ones = vec![1.0; om.len()];
    let level = s1 * s3 - s2 * s2 > factor::COLLINEAR * s1 * s3;
    let e: Vec<f64> = if level {
        let z: f64 = om.iter().zip(&t).map(|(o, x)| o * x).sum();
        let u: f64 = om.iter().zip(&t).map(|(o, x)| o * o * x).sum();
        let det = s1 * s3 - s2 * s2;
        let (b0, b1) = ((s3 * z - s2 * u) / det, (s1 * u - s2 * z) / det);
        om.iter().zip(&t).map(|(o, x)| x - b0 - b1 * o).collect()
    } else {
        let z: f64 = om.iter().zip(&t).map(|(o, x)| o * x).sum();
        om.iter().zip(&t).map(|(o, x)| x - z / s2 * o).collect()
    };
    let ge: f64 = g.iter().zip(&e).map(|(g, e)| g * e * e).sum();
    let be: f64 = pairs.iter().map(|&(a, b, w)| w * e[a] * e[b]).sum();
    let (cols, metric) = if level {
        (vec![ones.clone(), om.clone()], om.clone())
    } else {
        (vec![om.clone()], ones.clone())
    };
    let eg = null_mean(&g, &[], &cols, &metric);
    let en = null_mean(&g, &pairs, &cols, &metric);
    let phi = en / eg;
    let n: f64 = g.iter().sum();
    let q: f64 = pairs.iter().map(|p| p.2 * p.2).sum();
    let nu = phi * n * n / (2.0 * q);
    let gg: f64 = g.iter().zip(&t).map(|(g, t)| g * t * t).sum();
    if !(eg > 0.0 && phi > 0.0 && ge > factor::RESIDUAL * gg && nu > 0.0) {
        return None;
    }
    Some(((1.0 + 2.0 * be / ge) / phi, nu))
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * a.abs().max(b.abs()).max(1e-300) || a == b
}

/// Drive one accumulator over a stream and hold its factor to the brute
/// force on every row: rows form (`bandwidth` `None`, `lags` lags) or the
/// clock's (stamps at random gaps), with or without indicators.
fn run(lags: usize, bandwidth: Option<f64>, indicator: bool, seed: u64) -> usize {
    let mut g = crate::SplitMix64::new(seed);
    let mut b = match bandwidth {
        Some(bw) => Breaks::with_clock(bw, None, u64::MAX),
        None => Breaks::with_lags(lags),
    }
    .with_indicator(indicator);
    let mut rows: Vec<Row> = Vec::new();
    let (lam_row, mut t, mut read) = (0.5f64.powf(1.0 / 15.0), 0.0f64, 0usize);
    let mut shock_prev = 0.0;
    for i in 0..400 {
        // An MA(1) with a break at row 250, uneven weights, a few rows of
        // weight 0 (which only age) and one row with no indicator.
        let shock = normal(&mut g);
        let v = shock + 0.6 * shock_prev + if i >= 250 { 3.0 } else { 0.0 };
        shock_prev = shock;
        let w = if i % 13 == 7 { 0.0 } else { 0.5 + g.uniform() };
        let gap = if bandwidth.is_some() {
            0.2 + 1.6 * g.uniform()
        } else {
            1.0
        };
        let lam = lam_row.powf(gap);
        if w > 0.0 {
            t += gap;
            b.hand_clock(gap, Some(crate::Stamp::from(t)));
        }
        let c = (indicator && i != 3).then_some(if v < 0.4 { 0.8 } else { -1.2 });
        let z = b.studentized(v);
        b.update_studentized(v, z, lam, (w, w), c);
        for r in &mut rows {
            r.since *= lam;
        }
        if w == 0.0 {
            continue;
        }
        let term = if indicator { c } else { z };
        let terms = if indicator {
            [term, z.map(|z| z * z - 1.0), z]
        } else {
            [term, z.map(|z| z * z - 1.0), None]
        };
        if terms.iter().all(Option::is_none) {
            continue;
        }
        // The ring before the row: the last `lags` folded rows, or the
        // rows inside the bandwidth.
        let mut pairs = Vec::new();
        for (j, r) in rows.iter().enumerate().rev() {
            let k = match bandwidth {
                Some(bw) => 1.0 - (t - r.stamp) / bw,
                None => {
                    let l = rows.len() - j;
                    if l > lags {
                        break;
                    }
                    1.0 - l as f64 / (lags as f64 + 1.0)
                }
            };
            if k > 0.0 {
                pairs.push((j, k, r.w * r.since));
            }
        }
        rows.push(Row {
            w,
            terms,
            since: 1.0,
            pairs,
            stamp: t,
        });
        let chans: &[usize] = if indicator {
            &[CH_T, CH_SQ, CH_Z]
        } else {
            &[CH_T, CH_SQ]
        };
        for &ch in chans {
            let want = brute(&rows, indicator, ch);
            let lay = factor::layout(indicator);
            let got = factor::read(&lay, &b.fw, &b.fs, ch);
            match (got, want) {
                (Some((fg, ng)), Some((fw, nw))) => {
                    assert!(
                        close(fg, fw, 1e-9),
                        "row {i} channel {ch}: f {fg} against {fw}"
                    );
                    assert!(
                        close(ng, nw, 1e-11) || (ng.is_infinite() && nw.is_infinite()),
                        "row {i} channel {ch}: nu {ng} against {nw}"
                    );
                    read += 1;
                }
                (None, None) => {}
                (got, want) => panic!("row {i} channel {ch}: {got:?} against {want:?}"),
            }
        }
        // The readings are the factor's.
        if let Some((f, nu)) = b.long_run() {
            let want = through_t(b.z1 / (b.cusum_s2() * f).sqrt(), nu);
            assert_eq!(
                b.cusum(1.0).map(f64::to_bits),
                Some(want.to_bits()),
                "row {i}"
            );
        } else {
            assert!(b.cusum(1.0).is_none(), "row {i}");
        }
        if indicator {
            assert_eq!(
                b.long_run_residuals(),
                factor::read(&factor::layout(true), &b.fw, &b.fs, CH_Z)
            );
        } else {
            assert_eq!(b.long_run_residuals(), b.long_run());
        }
    }
    read
}

#[test]
fn the_rows_forms_factor_is_its_definition_by_brute_force() {
    for (lags, seed) in [(1, 1), (4, 2), (10, 3)] {
        assert!(run(lags, None, false, seed) > 600, "lags {lags}");
        assert!(
            run(lags, None, true, seed + 10) > 900,
            "lags {lags}, indicators"
        );
    }
}

#[test]
fn the_clock_forms_factor_is_its_definition_by_brute_force() {
    for (bw, seed) in [(1.5, 4), (6.0, 5)] {
        assert!(run(0, Some(bw), false, seed) > 600, "bandwidth {bw}");
        assert!(
            run(0, Some(bw), true, seed + 10) > 900,
            "bandwidth {bw}, indicators"
        );
    }
}

/// `0 ≤ 1 + 2 Be / Ge ≤ L + 1` for any terms: the ratio is a positive
/// semi-definite form over a positive one, so the factor never crosses 0
/// (the pole of the form it replaced) and a break moves it by a bounded
/// amount, under shocks alternating in sign included.
#[test]
fn the_factor_cannot_cross_0_and_is_bounded_by_the_lags() {
    let mut g = crate::SplitMix64::new(9);
    for lags in [1usize, 4, 20] {
        let mut b = Breaks::with_lags(lags);
        for i in 0..2000 {
            let v = match i {
                0..300 => normal(&mut g),
                300..600 => {
                    if i % 2 == 0 {
                        50.0
                    } else {
                        -50.0
                    }
                }
                600..700 => 1000.0,
                _ => normal(&mut g) * if i % 3 == 0 { 30.0 } else { 0.1 },
            };
            b.update(v, 0.5f64.powf(1.0 / 20.0), 1.0, None);
            if let Some((_, nu)) = b.long_run() {
                let (ratio, _, _) =
                    factor::centred(&factor::layout(false), &b.fw, &b.fs, CH_T).unwrap();
                assert!(
                    ratio >= 0.0 && ratio <= lags as f64 + 1.0 + 1e-9,
                    "{lags} {i}: {ratio}"
                );
                assert!(nu > 0.0, "{lags} {i}");
            }
        }
    }
}

/// Without a horizon nothing is kept and nothing is read through `t`: the
/// statistics are the plain forms' to the bit.
#[test]
fn without_a_horizon_the_plain_forms_read_to_the_bit() {
    let mut g = crate::SplitMix64::new(3);
    let mut b = Breaks::with_lags(0).with_indicator(false);
    for _ in 0..200 {
        b.update(normal(&mut g), 0.95, 1.0, None);
        if b.s2 == 0.0 {
            continue;
        }
        let want = b.z1 / (0.7 * b.s2).sqrt();
        assert_eq!(b.cusum(0.7).map(f64::to_bits), Some(want.to_bits()));
        assert!(b.fw.is_empty() && b.fs.is_empty() && b.fring.is_empty() && b.zz.is_none());
        assert_eq!(b.long_run(), None);
    }
}

/// `F(1, ν)` is `t(ν)²`, so a one-coefficient Wald read on `chi2(1)`'s scale
/// is the square of its root read through Student's `t` as a normal; and
/// at `ν = ∞` the statistic is itself.
#[test]
fn a_wald_read_through_f_is_on_chi2s_scale() {
    for &(w, nu) in &[
        (0.3, 4.0),
        (3.84, 12.5),
        (9.0, 40.0),
        (25.0, 185.0),
        (60.0, 7.0),
    ] {
        let got = wald_on_chi2(w, 1, nu).unwrap();
        let want = t_as_normal(f64::sqrt(w), nu).powi(2);
        assert!(close(got, want, 1e-9), "{w} {nu}: {got} against {want}");
        assert!(got < w, "{w} {nu}: a factor known from few rows reads less");
    }
    assert_eq!(wald_on_chi2(7.5, 3, f64::INFINITY), Some(7.5));
    assert_eq!(wald_on_chi2(0.0, 3, 20.0), Some(0.0));
    assert_eq!(wald_on_chi2(f64::NAN, 3, 20.0), None);
    assert_eq!(wald_on_chi2(1.0, 0, 20.0), None);
    // A far tail is read as far as the doubles hold it; past them, as the
    // smallest normal tail's value, not infinity.
    let far = wald_on_chi2(1e6, 3, 50.0).unwrap();
    assert!(far.is_finite() && far > 400.0, "{far}");
    let past = wald_on_chi2(1e6, 3, 5000.0).unwrap();
    let floor = crate::special::chi2_isf(f64::MIN_POSITIVE, 3.0);
    assert_eq!(past, floor);
    assert!(floor.is_finite() && floor > 1400.0, "{floor}");
}

/// A restarted factor is a fresh one's, every other sum as it was; with no
/// horizon a restart is nothing.
#[test]
fn a_restart_empties_the_factor_alone() {
    let mut g = crate::SplitMix64::new(5);
    for indicator in [false, true] {
        let mut b = Breaks::with_lags(4).with_indicator(indicator);
        for _ in 0..50 {
            b.update(normal(&mut g), 0.9, 1.0, indicator.then_some(0.5));
        }
        let mut r = b.clone();
        r.restart_factor();
        let fresh = Breaks::with_lags(4).with_indicator(indicator);
        assert_eq!(
            (&r.fw, &r.fs, &r.w_ref, &r.fring),
            (&fresh.fw, &fresh.fs, &fresh.w_ref, &fresh.fring)
        );
        assert_eq!(r.zz, fresh.zz);
        assert_eq!(
            (r.s1, r.s2, r.z1, r.z2, r.z4, r.w4),
            (b.s1, b.s2, b.z1, b.z2, b.z4, b.w4)
        );
        assert_eq!(
            (r.v1, r.v2, r.vq, r.c2, r.z2s),
            (b.v1, b.v2, b.vq, b.c2, b.z2s)
        );
        assert!(r.has_shape(4) && b.has_shape(4));
        let mut gone = b.clone();
        gone.fw.clear();
        assert!(!gone.has_factor() && !gone.has_shape(4));
    }
    let mut plain = Breaks::with_lags(0);
    plain.update(1.0, 0.9, 1.0, None);
    plain.update(0.5, 0.9, 1.0, None);
    let before = plain.clone();
    plain.restart_factor();
    assert_eq!(plain, before);
}

/// Where every present weight is equal the fit's two columns are one
/// (`Δ = S1 S3 − S2² = 0`) and the factor reads the projection on `ω`
/// alone, to the bit; on either side of the cut `Δ = 10⁻¹⁰ S1 S3` it
/// reads the projection below and the level form above.
#[test]
fn equal_weights_read_the_projection_and_the_cut_holds_on_both_sides() {
    let lay = factor::layout(false);
    let projection = |fw: &[f64], fs: &[f64]| {
        let [n, q, d, y, _, s2, ..] = fw[..14] else {
            unreachable!()
        };
        let [gg, b, h, x, z, ..] = fs[..8] else {
            unreachable!()
        };
        let beta = z / s2;
        let ge = gg - 2.0 * beta * h + beta * beta * d;
        let be = b - beta * x + beta * beta * y;
        let phi = 1.0 - 2.0 * y / (s2 * n - d);
        ((1.0 + 2.0 * be / ge) / phi, phi * n * n / (2.0 * q))
    };
    // Unit weights and no decay: Δ is 0 on every row.
    let mut g = crate::SplitMix64::new(21);
    let mut b = Breaks::with_lags(4);
    let mut read = 0;
    for _ in 0..300 {
        b.update(normal(&mut g), 1.0, 1.0, None);
        if let Some((f, nu)) = b.long_run() {
            let (pf, pn) = projection(&b.fw, &b.fs);
            assert_eq!((f.to_bits(), nu.to_bits()), (pf.to_bits(), pn.to_bits()));
            read += 1;
        }
    }
    assert!(read > 250, "{read}");
    // Uneven weights, then S3 moved so that Δ sits at 0.5 and 2 times the cut.
    let mut b = Breaks::with_lags(4);
    for i in 0..200 {
        b.update(normal(&mut g), 0.97, 0.5 + (i % 7) as f64 / 6.0, None);
    }
    let (s1, s2) = (b.fw[4], b.fw[5]);
    for (scale, level) in [(0.5, false), (2.0, true)] {
        let mut fw = b.fw.clone();
        // Δ / (S1 S3) = scale · cut, with S3 solving S1 S3 (1 − scale · cut) = S2².
        fw[6] = s2 * s2 / (s1 * (1.0 - scale * factor::COLLINEAR));
        let delta = fw[4] * fw[6] - s2 * s2;
        assert_eq!(delta > factor::COLLINEAR * fw[4] * fw[6], level, "{scale}");
        let got = factor::read(&lay, &fw, &b.fs, CH_T).unwrap();
        let proj = projection(&fw, &b.fs);
        if level {
            assert_ne!(got, proj, "above the cut the level form is read");
        } else {
            assert_eq!(got, proj, "below the cut the projection is read");
        }
    }
}

/// `t`'s read is Hill's transform inside `ν ≥ 20` and `w² ≤ ν / 2`, within
/// `10⁻⁹` of the exact read relative, and the exact read to the bit on
/// the other side of either edge. The exact read keeps a far tail inside
/// `x² < ν` (mpmath's `z` at 60 digits).
#[test]
fn t_reads_hills_transform_inside_its_domain_and_the_exact_read_outside() {
    use super::read::{HILL_NU, HILL_W2, t_exact};
    let mut inside = 0;
    let mut outside = 0;
    for nu in [HILL_NU * (1.0 - 1e-12), HILL_NU, 37.5, 400.0] {
        for i in 0..400 {
            let x = (i as f64 - 200.0) * 0.06 * (1.0 + (i as f64 - 200.0).abs() / 40.0);
            let got = through_t(x, nu);
            let exact = t_exact(x, nu);
            let a = nu - 0.5;
            let w2 = a * libm::log1p(x * x / nu);
            if nu >= HILL_NU && w2 <= HILL_W2 * nu {
                assert!(close(got, exact, 1e-9), "{x} {nu}: {got} against {exact}");
                inside += 1;
            } else {
                assert_eq!(got.to_bits(), exact.to_bits(), "{x} {nu}");
                outside += 1;
            }
        }
        if nu >= HILL_NU {
            let a = nu - 0.5;
            let edge = (nu * libm::expm1(HILL_W2 * nu / a)).sqrt();
            let (below, above) = (edge * (1.0 - 1e-9), edge * (1.0 + 1e-9));
            assert!(close(through_t(below, nu), t_exact(below, nu), 1e-9));
            assert_eq!(through_t(above, nu).to_bits(), t_exact(above, nu).to_bits());
        }
    }
    assert!(inside > 300 && outside > 400, "{inside} {outside}");
    // Far past ν = 5·10⁵ Hill's transform against mpmath's z.
    for (x, want) in [
        (37.3215, 37.30850424348711),
        (30.0, 29.993245790882714),
        (10.0, 9.999747513624396),
    ] {
        let got = through_t(x, 1e6);
        assert!(close(got, want, 1e-13), "{x}: {got} against {want}");
    }
    // A far tail inside x² < ν (mpmath's z), and the central mass near 0,
    // read as ½ less it: within the rounding of a tail near ½, about 10⁻¹⁶
    // of z.
    for (x, nu, want) in [
        (8.526, 400.0, 8.167624006589456),
        (5.0, 400.0, 4.921352305759516),
    ] {
        let got = t_exact(x, nu);
        assert!(close(got, want, 1e-13), "{x} {nu}: {got} against {want}");
    }
    let got = t_exact(1e-6, 1.0);
    assert!((got - 7.978_845_608_026_84e-7).abs() < 1e-15, "{got}");
}

/// Review 2026-12-11, FAC-05: scaling every row's weight by any constant `c`
/// across `1e-80 .. 1e70` (both sides of the `w^5..w^6` underflow and
/// overflow thresholds) must leave `long_run`, `long_run_residuals`, `cusum`,
/// `cusum_sq`, and `TwinFit::wald` + `wald_on_chi2` equal to `c = 1` within
/// `1e-10`.
#[test]
fn factor_and_breaks_are_weight_scale_equivariant_across_extreme_scales() {
    #[derive(Clone)]
    struct Obs {
        f: Option<(f64, f64)>,
        fr: Option<(f64, f64)>,
        cusum: Option<f64>,
        cusum_sq: Option<f64>,
        wald: Option<f64>,
    }

    let drive = |lags: usize, bandwidth: Option<f64>, indicator: bool, scale: f64| -> Vec<Obs> {
        let mut g = crate::SplitMix64::new(1211);
        let mut b = match bandwidth {
            Some(bw) => Breaks::with_clock(bw, None, u64::MAX),
            None => Breaks::with_lags(lags),
        }
        .with_indicator(indicator);
        let mut twin = TwinFit::new(2);
        let lam_row = 0.5f64.powf(1.0 / 20.0);
        let mut t = 0.0f64;
        let mut prev = 0.0;
        let mut out = Vec::new();
        for i in 0..250 {
            let x0 = normal(&mut g);
            let x1 = normal(&mut g);
            let shock = normal(&mut g);
            let v = shock + 0.5 * prev + if i >= 160 { 2.0 } else { 0.0 };
            prev = shock;
            let y = 0.3 + 1.2 * x0 - 0.6 * x1 + v;
            let base_w = if i % 17 == 5 { 0.0 } else { 0.5 + g.uniform() };
            let w = base_w * scale;
            let gap = if bandwidth.is_some() {
                0.3 + 1.4 * g.uniform()
            } else {
                1.0
            };
            let lam = lam_row.powf(gap);
            if w > 0.0 {
                t += gap;
                b.hand_clock(gap, Some(crate::Stamp::from(t)));
            }
            let c = indicator.then_some(if v < 0.3 { 0.9 } else { -1.1 });
            b.update(v, lam, w, c);
            twin.update(&[x0, x1], y, lam, w);
            let fr = b.long_run_residuals();
            let wald = fr.and_then(|(f, nu)| {
                let raw = twin.wald(&[0, 1], true, f)?;
                wald_on_chi2(raw, 3, nu)
            });
            out.push(Obs {
                f: b.long_run(),
                fr,
                cusum: b.cusum(1.0),
                cusum_sq: b.cusum_sq(1.0),
                wald,
            });
        }
        out
    };

    let check_opt = |a: Option<f64>, b: Option<f64>, label: &str| match (a, b) {
        (None, None) => {}
        (Some(x), Some(y)) => {
            assert!(
                close(x, y, 1e-10),
                "{label}: {x} vs {y} (rel {:.3e})",
                (x - y).abs() / x.abs().max(y.abs()).max(1e-300)
            );
        }
        (x, y) => panic!("{label}: presence mismatch {x:?} vs {y:?}"),
    };

    for (name, lags, bw, ind) in [
        ("rows", 4usize, None, false),
        ("rows_indicator", 4, None, true),
        ("clock", 0, Some(4.0), false),
        ("clock_indicator", 0, Some(4.0), true),
    ] {
        let base = drive(lags, bw, ind, 1.0);
        assert!(
            base.iter().filter(|o| o.cusum.is_some()).count() > 200,
            "{name}: cusum read"
        );
        assert!(
            base.iter().filter(|o| o.cusum_sq.is_some()).count() > 200,
            "{name}: cusum_sq read"
        );
        assert!(
            base.iter().filter(|o| o.wald.is_some()).count() > 200,
            "{name}: wald read"
        );
        for scale in [1e-80, 1e-50, 1e-30, 1e30, 1e50, 1e70] {
            let got = drive(lags, bw, ind, scale);
            for (i, (a, b)) in base.iter().zip(&got).enumerate() {
                check_opt(
                    a.f.map(|p| p.0),
                    b.f.map(|p| p.0),
                    &format!("{name} scale={scale:e} row {i} f"),
                );
                check_opt(
                    a.f.map(|p| p.1),
                    b.f.map(|p| p.1),
                    &format!("{name} scale={scale:e} row {i} nu"),
                );
                check_opt(
                    a.fr.map(|p| p.0),
                    b.fr.map(|p| p.0),
                    &format!("{name} scale={scale:e} row {i} fr.f"),
                );
                check_opt(
                    a.fr.map(|p| p.1),
                    b.fr.map(|p| p.1),
                    &format!("{name} scale={scale:e} row {i} fr.nu"),
                );
                check_opt(
                    a.cusum,
                    b.cusum,
                    &format!("{name} scale={scale:e} row {i} cusum"),
                );
                check_opt(
                    a.cusum_sq,
                    b.cusum_sq,
                    &format!("{name} scale={scale:e} row {i} cusum_sq"),
                );
                check_opt(
                    a.wald,
                    b.wald,
                    &format!("{name} scale={scale:e} row {i} wald"),
                );
            }
        }
    }
}

/// The reference weight is the power of two that leaves `w / 2^k` in
/// `[1, 2)`, for a normal `w` and a subnormal one.
#[test]
fn the_reference_weight_is_the_power_of_two_below_a_weight() {
    let tiny = f64::from_bits(1);
    for w in [
        1.0,
        1.5,
        3.75,
        1e-80,
        1e70,
        f64::MAX,
        f64::MIN_POSITIVE,
        tiny,
        3.0 * tiny,
        1e-310,
        4e-320,
    ] {
        let r = factor::pow2_ref(w);
        let bits = r.to_bits();
        let power = (bits & ((1 << 52) - 1) == 0) || bits.count_ones() == 1;
        assert!(r > 0.0 && power, "{w:e}: {r:e} is no power of two");
        let ratio = w / r;
        assert!(
            (1.0..2.0).contains(&ratio),
            "{w:e}: {w:e} / {r:e} = {ratio}"
        );
    }
}

/// The sums of one channel, as [`factor::read`] takes them: `group` is the
/// group's `[n, q, d, y, s1, s2, s3, s4, n1, d3, y00, y01, y02, y12]` and
/// `channel` `[G, B, H, X, Z, U, H0, X0]`.
fn sums(group: [f64; 14], channel: [f64; 8]) -> (Vec<f64>, Vec<f64>) {
    let mut fw = vec![0.0; factor::GROUP_SUMS];
    let mut fs = vec![0.0; 3 * factor::CHANNEL_SUMS];
    fw.copy_from_slice(&group);
    fs[..factor::CHANNEL_SUMS].copy_from_slice(&channel);
    (fw, fs)
}

/// Where every weight is equal, `(f, ν) = (1 + 2 Be / Ge) / φ` and `φ N² /
/// (2 Q)`: nothing is read where `f` is not a positive finite number, where
/// the centred lag 0 is at or under `RESIDUAL` of `G` (terms in the fit's
/// span), or where `ν` is not above 0.
#[test]
fn a_factor_with_nothing_to_be_read_from_is_none() {
    let lay = factor::layout(false);
    let equal = |n: f64, q: f64, d: f64| {
        [
            n, q, d, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]
    };
    // β = Z / S2 = 0 here, so Ge = G and Be = B.
    let plain = |g: f64, b: f64| [g, b, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let read = |group, channel| {
        let (fw, fs) = sums(group, channel);
        factor::read(&lay, &fw, &fs, CH_T)
    };
    let centred = |group, channel| {
        let (fw, fs) = sums(group, channel);
        factor::centred(&lay, &fw, &fs, CH_T)
    };
    assert_eq!(
        read(equal(1.0, 1.0, 0.0), plain(2.0, 0.5)),
        Some((1.5, 0.5))
    );
    // 1 + 2 Be / Ge = 0 has no factor to divide by, and neither has ∞.
    assert_eq!(read(equal(1.0, 1.0, 0.0), plain(2.0, -1.0)), None);
    assert_eq!(read(equal(1.0, 1.0, 0.0), plain(1e-300, 1e300)), None);
    // No centred lag 0 at all, and one under the cut's share of a large G.
    assert_eq!(centred(equal(1.0, 1.0, 0.0), plain(0.0, 0.0)), None);
    let h = 1e10 - 0.25;
    let near = [1e10, 0.0, h, 0.0, 1.0, 0.0, 0.0, 0.0];
    assert_eq!(centred(equal(1.0, 1.0, 1e10), near), None);
    // Q infinite leaves ν = 0, which is not above 0.
    assert_eq!(
        centred(equal(1.0, f64::INFINITY, 0.0), plain(2.0, 0.5)),
        None
    );
}

/// Weights "equal to within [`factor::COLLINEAR`]" take the projection on ω
/// alone, `Δ` exactly at the cut included: here `S1 S3 − S2² = 10⁻¹⁰ S1 S3`
/// to the bit.
#[test]
fn a_spread_of_weights_exactly_at_the_cut_reads_the_projection() {
    let (s1, s2, s3) = (1.000000082740371, 1.0000000413201846, 1.0);
    assert_eq!(s1 * s3 - s2 * s2, factor::COLLINEAR * (s1 * s3));
    let lay = factor::layout(false);
    let group = [
        4.0, 2.0, 1.0, 0.25, s1, s2, s3, 1.0, 0.5, 0.1, 0.2, 0.3, 0.1, 0.1,
    ];
    let channel = [3.0, 0.5, 0.4, 0.2, 0.7, 0.9, 0.3, 0.1];
    let (fw, fs) = sums(group, channel);
    let (ratio, phi, _) = factor::centred(&lay, &fw, &fs, CH_T).unwrap();
    let [g, b, h, x, z, ..] = channel;
    let [n, _, d, y, ..] = group;
    let beta = z / s2;
    let ge = g - 2.0 * beta * h + beta * beta * d;
    let be = b - beta * x + beta * beta * y;
    assert_eq!(phi.to_bits(), (1.0 - 2.0 * y / (s2 * n - d)).to_bits());
    assert_eq!(ratio.to_bits(), (1.0 + 2.0 * be / ge).to_bits());
}
