//! Lomb-Scargle at a level, and a window after a large value leaves (PLAN
//! 639; review 2026-12-05, THY-27 (1)). Each read is held to the
//! definition written out over the rows (`ls_longhand`, faer's LU in
//! `crate::oracle`), fed the rows less their level, which the power under
//! `detrend` does not see: the reference shares none of the sums'
//! cancellation.

use super::tests::{clocks, lcg, longhand, ls_longhand, normal, platform, windowed};
use super::*;

/// A level, a cycle of period 8 on the clock of amplitude 2, and noise of
/// spread 1 (`spread` times it).
fn at_level(level: f64, tau: &[f64], spread: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    tau.iter()
        .map(|t| level + 2.0 * (std::f64::consts::TAU * t / 8.0).sin() + spread * normal(&mut s))
        .collect()
}

fn uneven(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut s = seed;
    let steps: Vec<f64> = (0..n)
        .map(|i| if i == 0 { 0.0 } else { 0.2 + 1.6 * lcg(&mut s) })
        .collect();
    let w: Vec<f64> = (0..n).map(|_| 0.5 + lcg(&mut s)).collect();
    let tau = clocks(&steps);
    (steps, w, tau)
}

pub(super) fn ls(freqs: &[f64], h: f64, window: Option<f64>) -> Spectral {
    Spectral::new(SpectralCfg {
        method: SpectralMethod::LombScargle,
        detrend: true,
        window,
        ..super::tests::cfg(freqs.to_vec(), Decay::Halflife(h))
    })
    .unwrap()
}

/// `|got − want| <= tol max(want, 1e-3)` at each frequency.
pub(super) fn close_to(got: &[f64], want: &[f64], tol: f64, what: &str) {
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * w.abs().max(1e-3),
            "{what}, frequency {k}: {g} vs {w}"
        );
    }
}

pub(super) fn close(got: &[f64], want: &[f64], what: &str) {
    close_to(got, want, 1e-9, what);
}

/// A series at a level of `1e5` to `1e12` reads the power of its spread:
/// the definition over the same rows less the level. It was off by `2e-6`
/// at `1e5` and withheld on every row past it, where `S − B²/A` on raw
/// sums kept too few digits for the guard against a target with no
/// spread. At `1e12` an input holds its value to an ulp of the level,
/// `1.2e-4`, and the row before the anchor is set is held to its mean,
/// rounded to that ulp: the read is within `ε·L` of the definition there,
/// within `1e-9` at `1e5` and `1e8`.
#[test]
fn lomb_scargle_at_a_level_is_the_definition() {
    let n = 1500;
    let (steps, w, tau) = uneven(n, 31);
    let freqs = [0.05, 0.125, 1.0 / 3.2, 0.9];
    for level in [1e5, 1e8, 1e12] {
        let x = at_level(level, &tau, 1.0, 23);
        // The rows less the level: exact, each `x` within a few of it.
        let centred: Vec<f64> = x.iter().map(|v| v - level).collect();
        for h in [f64::INFINITY, 200.0] {
            let mut m = ls(&freqs, h, None);
            for i in 0..n {
                m.step(&[], &[Some(x[i])], steps[i], w[i]);
                if !matches!(i, 40 | 700 | 1499) {
                    continue;
                }
                let want: Vec<f64> = freqs
                    .iter()
                    .map(|f| ls_longhand(*f, &centred[..=i], &tau[..=i], &w[..=i], h, true))
                    .collect();
                close_to(
                    &m.powers()[0],
                    &want,
                    (f64::EPSILON * level).max(1e-9),
                    &format!("level {level:e}, h {h}, row {i}"),
                );
            }
        }
    }
}

/// The same under a window: the definition over the window's rows alone,
/// less the level, at several ends of the stream, many windows in.
#[test]
fn a_window_at_a_level_is_the_definition() {
    let n = 3000;
    let (steps, w, tau) = uneven(n, 47);
    let freqs = [0.05, 0.125, 1.0 / 3.2, 0.4];
    let width = 150.0;
    for level in [1e5, 1e8] {
        let x = at_level(level, &tau, 1.0, 43);
        let centred: Vec<f64> = x.iter().map(|v| v - level).collect();
        for h in [f64::INFINITY, 90.0] {
            let mut m = ls(&freqs, h, Some(width));
            for i in 0..n {
                m.step(&[], &[Some(x[i])], steps[i], w[i]);
                if !matches!(i, 120 | 1777 | 2999) {
                    continue;
                }
                let from = (0..=i).find(|&s| tau[i] - tau[s] < width).unwrap();
                let r = from..i + 1;
                let want: Vec<f64> = freqs
                    .iter()
                    .map(|f| {
                        ls_longhand(
                            *f,
                            &centred[r.clone()],
                            &tau[r.clone()],
                            &w[r.clone()],
                            h,
                            true,
                        )
                    })
                    .collect();
                close(
                    &m.powers()[0],
                    &want,
                    &format!("level {level:e}, h {h}, row {i}"),
                );
            }
        }
    }
}

/// A series that moves to a level after it has a spread of its own: under
/// a half-life of 20 rows the noise about 0 is forgotten, and the rows at
/// `1e5` with a spread of 1 are what the power reads: the definition over
/// the rows, less the level, with their decayed weights.
#[test]
fn lomb_scargle_moving_to_a_level_is_the_definition() {
    let n = 2400;
    let (steps, w, tau) = uneven(n, 71);
    let freqs = [0.05, 0.125, 0.3];
    let level = 1e5;
    let mut x = at_level(0.0, &tau, 1.0, 73);
    for v in &mut x[200..] {
        *v += level;
    }
    let mut m = ls(&freqs, 20.0, None);
    for i in 0..n {
        m.step(&[], &[Some(x[i])], steps[i], w[i]);
    }
    // The rows before 200 hold weight `2^-(age / 20)` of about `1e-30`.
    let centred: Vec<f64> = x[200..].iter().map(|v| v - level).collect();
    let want: Vec<f64> = freqs
        .iter()
        .map(|f| ls_longhand(*f, &centred, &tau[200..], &w[200..], 20.0, true))
        .collect();
    close(&m.powers()[0], &want, "moved to 1e5");
}

/// A value far above the rest leaves a window: what the subtraction of its
/// block leaves in the running total goes at once, not when the total is
/// next written afresh. A row a clock unit, a window of 100: the value at
/// row 250 leaves at row 350, and the reference does not move again before
/// row 402. Each read from 351 to 400 is the definition over the window's
/// rows: under Lomb-Scargle for a value of `1e9` (its square left `1e2`
/// in `Σ a x²`, against a spread of about `1e2`), and for the periodogram
/// for a row of weight `1e12` (left in `Σ a` and `Σ a²`).
#[test]
fn a_large_value_leaving_a_window_takes_its_residue_with_it() {
    let n = 420;
    let x = super::tests::signal(n, 83);
    let tau: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let step = |i: usize| if i == 0 { 0.0 } else { 1.0 };
    let freqs = [0.05, 0.125, 0.3];
    let width = 100.0;
    // Lomb-Scargle: a value of 1e9.
    for h in [f64::INFINITY, 300.0] {
        let mut m = ls(&freqs, h, Some(width));
        let mut xs = x.clone();
        xs[250] = 1e9;
        let ones = vec![1.0; n];
        for i in 0..n {
            m.step(&[], &[Some(xs[i])], step(i), 1.0);
            if !(351..=400).contains(&i) {
                continue;
            }
            let r = i - 99..i + 1;
            let want: Vec<f64> = freqs
                .iter()
                .map(|f| {
                    ls_longhand(
                        *f,
                        &xs[r.clone()],
                        &tau[r.clone()],
                        &ones[r.clone()],
                        h,
                        true,
                    )
                })
                .collect();
            close(&m.powers()[0], &want, &format!("value 1e9, h {h}, row {i}"));
        }
    }
    // Both methods: a row of weight 1e12.
    for method in [SpectralMethod::Dft, SpectralMethod::LombScargle] {
        let mut m = windowed(
            freqs.to_vec(),
            f64::INFINITY,
            width,
            method,
            SpectralScaling::Spectrum,
        );
        let mut w = vec![1.0; n];
        w[250] = 1e12;
        for i in 0..n {
            m.step(&[], &[Some(x[i])], step(i), w[i]);
            if !(351..=400).contains(&i) {
                continue;
            }
            let r = i - 99..i + 1;
            let want: Vec<f64> = freqs
                .iter()
                .map(|f| match method {
                    SpectralMethod::LombScargle => ls_longhand(
                        *f,
                        &x[r.clone()],
                        &tau[r.clone()],
                        &w[r.clone()],
                        f64::INFINITY,
                        true,
                    ),
                    SpectralMethod::Dft => longhand(
                        *f,
                        &x[r.clone()],
                        &tau[r.clone()],
                        &w[r.clone()],
                        f64::INFINITY,
                        1.0,
                        SpectralScaling::Spectrum,
                        platform,
                    ),
                })
                .collect();
            close(
                &m.powers()[0],
                &want,
                &format!("weight 1e12, {method:?}, row {i}"),
            );
        }
    }
}

/// The anchor's two paths, each on both sides of [`LEVEL`]. A row at `L`
/// and one at `L + 1`, unit weights: `S/YY` after the second is `2 (L² +
/// (L+1)²)`, about `4 L²`, which passes `2^26` between `L = 4000` and
/// `4200`. A series with a spread that moves to a level under a half-life
/// of 20: to `1e3` (`S/YY` about `1e6`) it keeps its sums about 0, to `1e5`
/// (about `1e10`) they are moved.
#[test]
fn the_anchor_moves_only_past_its_level() {
    for (level, moved) in [(4000.0, false), (4200.0, true)] {
        let mut m = ls(&[0.1], f64::INFINITY, None);
        m.step(&[], &[Some(level)], 0.0, 1.0);
        m.step(&[], &[Some(level + 1.0)], 1.0, 1.0);
        assert_eq!(!m.anchors.is_empty(), moved, "level {level}");
        if moved {
            assert_eq!(m.anchors, vec![level], "the first row's value");
        }
    }
    let (steps, w, tau) = uneven(1200, 79);
    for (level, moved) in [(1e3, false), (1e5, true)] {
        let mut x = at_level(0.0, &tau, 1.0, 89);
        for v in &mut x[200..] {
            *v += level;
        }
        let mut m = ls(&[0.125], 20.0, None);
        for i in 0..x.len() {
            m.step(&[], &[Some(x[i])], steps[i], w[i]);
            if i < 200 {
                assert!(m.anchors.is_empty(), "row {i}");
            }
        }
        assert_eq!(!m.anchors.is_empty(), moved, "to {level:e}");
    }
}

/// Ordinary series never move the anchor, so their sums and state are
/// what they were before it was kept: a level of 3 with a spread of about
/// 1.3, a run of one value before the series varies, a series from 0, and
/// a constant that is not a dyadic number (withheld throughout), with and
/// without decay and a window. The saved state names no anchor.
#[test]
fn ordinary_series_keep_no_anchor() {
    let n = 1500;
    let mut series = vec![super::tests::signal(n, 97)];
    let mut run = super::tests::signal(n, 101);
    run[..300].fill(4.0);
    series.push(run);
    let mut zero = super::tests::signal(n, 103);
    zero[0] = 0.0;
    series.push(zero);
    series.push(vec![0.1; n]);
    let (steps, w, _) = uneven(n, 107);
    for x in &series {
        for h in [f64::INFINITY, 90.0] {
            for window in [None, Some(150.0)] {
                let mut m = ls(&[0.05, 0.125], h, window);
                for i in 0..n {
                    m.step(&[], &[Some(x[i])], steps[i], w[i]);
                }
                assert!(m.anchors.is_empty(), "h {h}, window {window:?}");
                let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
                assert!(!bytes.windows(7).any(|b| b == b"anchors"));
            }
        }
    }
}

/// The residue's test on both sides of [`RESIDUE`], and the total written
/// afresh only past it: a window of 100 rows of a level of 3 and a spread
/// of about 1.3 (`YY` about 160) leaves its residue below the multiple for
/// a value of `1e4` (its square `1e8` against `2^25 · 160`, about `5e9`)
/// and past it for `1e6`; neither is read off the definition.
#[test]
fn a_leaving_block_is_retotalled_only_past_its_residue() {
    assert!(!leaves_residue(RESIDUE * 160.0, 160.0));
    assert!(leaves_residue(RESIDUE * 160.0 * (1.0 + 1e-12), 160.0));
    assert!(leaves_residue(1.0, 0.0) && leaves_residue(1.0, -1e-30));
    assert!(!leaves_residue(0.0, 0.0));
    assert!(leaves_residue(1.0, f64::NAN));
    let n = 420;
    let x = super::tests::signal(n, 83);
    let tau: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let ones = vec![1.0; n];
    for (value, retotals) in [(None, 0), (Some(1e4), 0), (Some(1e6), 1)] {
        RESIDUE_RETOTALS.with(|c| c.set(0));
        let mut xs = x.clone();
        if let Some(v) = value {
            xs[250] = v;
        }
        let mut m = ls(&[0.125, 0.3], f64::INFINITY, Some(100.0));
        for i in 0..n {
            m.step(&[], &[Some(xs[i])], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            if i == 380 {
                let r = i - 99..i + 1;
                let want: Vec<f64> = [0.125, 0.3]
                    .iter()
                    .map(|f| {
                        ls_longhand(
                            *f,
                            &xs[r.clone()],
                            &tau[r.clone()],
                            &ones[r.clone()],
                            f64::INFINITY,
                            true,
                        )
                    })
                    .collect();
                close(&m.powers()[0], &want, &format!("value {value:?}"));
            }
        }
        assert_eq!(
            RESIDUE_RETOTALS.with(std::cell::Cell::get),
            retotals,
            "value {value:?}"
        );
    }
}

/// A cycle of period 5 rows (amplitude 2) and noise of spread 1 about 0
/// for rows before `at`, about `level` from it: a row a clock unit.
pub(super) fn jump(n: usize, at: usize, level: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|i| {
            let base = if i < at { 0.0 } else { level };
            base + 2.0 * (std::f64::consts::TAU * 0.2 * i as f64).sin() + normal(&mut s)
        })
        .collect()
}

/// The definition over rows `r` of `x`, `tau`, `w`: the rows less their
/// first value, exact where they share its level (Sterbenz), which the
/// power under `detrend` does not see.
pub(super) fn definition(freqs: &[f64], x: &[f64], tau: &[f64], w: &[f64], h: f64) -> Vec<f64> {
    let c: Vec<f64> = x.iter().map(|v| v - x[0]).collect();
    freqs
        .iter()
        .map(|f| ls_longhand(*f, &c, tau, w, h, true))
        .collect()
}

/// A window that jumps to a level `1e6` spreads away (PLAN 796): while it
/// holds both levels its spread is large; when the last row before the
/// jump leaves, it holds only rows at the level about an anchor of 0, and
/// the guard sees no spread in sums that hold one to about `1e-2` of
/// itself. Every read from the first full window on is the definition
/// over the window's rows, the row's own read (the window cut at its
/// stamp, where the last row before the jump leaves) and the read after
/// it: before the fix the read at the cut was withheld, the sums were set
/// to rows that each held their mean at the next row, and the next 14
/// reads were 13% to 700% off.
#[test]
fn a_window_that_jumps_to_a_level_is_the_definition() {
    let (n, at, width, h) = (110, 40, 15.0, 10.0);
    let freqs = [0.2, 0.45];
    let x = jump(n, at, 1e6, 7);
    let tau: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let ones = vec![1.0; n];
    let mut m = ls(&freqs, h, Some(width));
    for i in 0..n {
        let read = m.step(&[], &[Some(x[i])], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        if i < 16 {
            continue;
        }
        // The row's read: the rows before it less than 15 old at its stamp.
        let r = i - 14..i;
        let want = definition(&freqs, &x[r.clone()], &tau[r.clone()], &ones[r], h);
        close(&read.pred, &want, &format!("the read at row {i}"));
        let r = i + 1 - 15..i + 1;
        let want = definition(&freqs, &x[r.clone()], &tau[r.clone()], &ones[r], h);
        close(&m.powers()[0], &want, &format!("after row {i}"));
    }
    assert!(!m.anchors.is_empty(), "the anchor moved to the level");
    // Without `detrend` the power sees the level and no anchor is kept:
    // the same stream is the definition without the constant, raw.
    let mut m = Spectral::new(SpectralCfg {
        method: SpectralMethod::LombScargle,
        detrend: false,
        window: Some(width),
        ..super::tests::cfg(freqs.to_vec(), Decay::Halflife(h))
    })
    .unwrap();
    for i in 0..n {
        m.step(&[], &[Some(x[i])], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        if i < 15 {
            continue;
        }
        let r = i + 1 - 15..i + 1;
        let want: Vec<f64> = freqs
            .iter()
            .map(|f| {
                ls_longhand(
                    *f,
                    &x[r.clone()],
                    &tau[r.clone()],
                    &ones[r.clone()],
                    h,
                    false,
                )
            })
            .collect();
        close(&m.powers()[0], &want, &format!("no detrend, row {i}"));
    }
    assert!(m.anchors.is_empty());
}

/// Without a window: a series that jumps to a level `1e6` across a gap of
/// 40 half-lives. The rows before the gap keep `2^-40` of their weight,
/// and their distance from the level a spread of about 13 against a raw
/// `Σ a x²` of `1e12`: under the guard after the first row at the level,
/// resolved by the sums to `1e-4` of itself. Every read is the definition
/// over every row, the old ones with their decayed weights; before the
/// fix the history was set to rows of one value on the second row at the
/// level, the spread the old rows hold was lost, and the reads were up
/// to 3.7 times the definition's, 6% off 24 rows on.
#[test]
fn a_jump_to_a_level_across_a_gap_is_the_definition() {
    let (n, at, h) = (120, 60, 10.0);
    let freqs = [0.2, 0.45];
    let x = jump(n, at, 1e6, 11);
    let steps: Vec<f64> = (0..n)
        .map(|i| match i {
            0 => 0.0,
            i if i == at => 40.0 * h,
            _ => 1.0,
        })
        .collect();
    let tau = clocks(&steps);
    let ones = vec![1.0; n];
    let mut m = ls(&freqs, h, None);
    let mut numbers = 0;
    for i in 0..n {
        m.step(&[], &[Some(x[i])], steps[i], 1.0);
        if i < at {
            continue;
        }
        let got = m.powers()[0].clone();
        if got.iter().any(|p| p.is_nan()) {
            assert!(i < at + 3, "row {i} withheld: {got:?}");
            continue;
        }
        // The rows less the level: exact for the rows at it, and within
        // `ε` of `1e6` for those before the gap.
        let c: Vec<f64> = x[..=i].iter().map(|v| v - x[at]).collect();
        let want: Vec<f64> = freqs
            .iter()
            .map(|f| ls_longhand(*f, &c, &tau[..=i], &ones[..=i], h, true))
            .collect();
        close_to(&got, &want, 1e-3, &format!("row {i}"));
        numbers += 1;
    }
    assert!(numbers > 50, "{numbers}");
}

/// Past the shift's edge the sums see a spread they cannot give, and the
/// target restarts, as a break does: its sums zeroed and anchored at the
/// level. It is withheld until the rows from the restart identify the fit
/// (three, for a cosine, a sine and the mean), and from then on it is the
/// definition over those rows: across a gap that leaves the rows before
/// it `2^-51.4` of their weight, a jump `5e6` spreads away. (Under a
/// window of a block a row the same jump no longer restarts: the blocks
/// rebuild the window about its mean, PLAN 798. A window of several rows
/// a block is `zone_tests`' restart.)
#[test]
fn past_the_shifts_edge_the_target_restarts() {
    let (n, at, h) = (110, 40, 10.0);
    let freqs = [0.2, 0.45];
    let ones = vec![1.0; n];
    for window in [None::<f64>] {
        let x = jump(n, at, 5e6, 7);
        let steps: Vec<f64> = (0..n)
            .map(|i| match i {
                0 => 0.0,
                i if i == at && window.is_none() => 51.4 * h,
                _ => 1.0,
            })
            .collect();
        let tau = clocks(&steps);
        let mut m = ls(&freqs, h, window);
        let mut from = None;
        for i in 0..n {
            m.step(&[], &[Some(x[i])], steps[i], 1.0);
            if from.is_none() && !m.anchors.is_empty() {
                from = Some(i);
            }
            let Some(r0) = from else { continue };
            let got = m.powers()[0].clone();
            if i == r0 {
                // The restart's row alone: its weight, exactly.
                let mut a = Vec::new();
                assert!(m.target_n_eff_into(&mut a));
                assert_eq!(a, vec![1.0], "{window:?}");
            }
            if i < r0 + 2 {
                assert!(
                    got.iter().all(|p| p.is_nan()),
                    "{window:?} row {i}: {got:?}"
                );
                continue;
            }
            let start = match window {
                Some(_) => r0.max(i + 1 - 15),
                None => r0,
            };
            let r = start..i + 1;
            let want = definition(&freqs, &x[r.clone()], &tau[r.clone()], &ones[r], h);
            close(&got, &want, &format!("{window:?} row {i}"));
        }
        let r0 = from.expect("the anchor moved");
        assert!(r0 > at && r0 < at + 20, "{window:?}: {r0}");
        // The anchor is the level the restarted rows are about.
        assert!((m.anchors[0] - 5e6).abs() < 10.0, "{:?}", m.anchors);
    }
}
