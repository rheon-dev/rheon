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

/// The rows a channel's group folds.
fn group_of(indicator: bool, ch: usize) -> usize {
    usize::from(indicator && ch != CH_T)
}

/// `(f, ν)` of channel `ch` by the definition (the module docs of
/// [`super::factor`]): `z` and `s2` are the channel's sum and its group's
/// `Σ ω²` as the accumulator holds them.
pub(super) fn brute(rows: &[Row], indicator: bool, ch: usize) -> Option<(f64, f64)> {
    let g = group_of(indicator, ch);
    let inn = |r: &Row| r.terms[ch].is_some();
    let om = |r: &Row| r.w * r.since;
    let (mut z, mut s2) = (0.0, 0.0);
    for r in rows.iter().filter(|r| inn(r)) {
        z += om(r) * r.terms[ch].unwrap();
        s2 += om(r) * om(r);
    }
    let beta = z / s2;
    let e = |r: &Row| r.terms[ch].unwrap() - beta * om(r);
    let (mut ge, mut be, mut n, mut q, mut d, mut y) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for r in rows.iter().filter(|r| inn(r)) {
        let sl = r.since.sqrt();
        ge += sl * r.w * r.w * e(r) * e(r);
        n += sl * r.w * r.w;
        d += r.since * r.since * sl * r.w.powi(4);
        for &(s, k, oms) in &r.pairs {
            if !inn(&rows[s]) {
                continue;
            }
            be += sl * k * r.w * oms * e(r) * e(&rows[s]);
            q += r.since * r.w * r.w * k * k * oms * oms;
            y += r.since * r.since * sl * r.w * r.w * k * oms * oms;
        }
    }
    let _ = g;
    let phi = 1.0 - 2.0 * y / (s2 * n - d);
    let nu = phi * n * n / (2.0 * q);
    if !(phi > 0.0 && ge > 0.0 && nu > 0.0) {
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
        let c = (indicator && i != 3).then(|| if v < 0.4 { 0.8 } else { -1.2 });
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
            let (zsum, s2) = match ch {
                CH_T => (b.z1, b.cusum_s2()),
                CH_SQ => (b.z2 - b.s1, b.s2),
                _ => (b.zz.unwrap(), b.s2),
            };
            let got = factor::read(&lay, &b.fw, &b.fs, ch, zsum, s2);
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
                factor::read(
                    &factor::layout(true),
                    &b.fw,
                    &b.fs,
                    CH_Z,
                    b.zz.unwrap(),
                    b.s2
                )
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
            if let Some((f, nu)) = b.long_run() {
                let lay = factor::layout(false);
                let phi = 1.0 - 2.0 * b.fw[3] / (b.s2 * b.fw[0] - b.fw[2]);
                let ratio = f * phi;
                let _ = lay;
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
            (&r.fw, &r.fs, &r.fring),
            (&fresh.fw, &fresh.fs, &fresh.fring)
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
