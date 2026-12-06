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

fn ls(freqs: &[f64], h: f64, window: Option<f64>) -> Spectral {
    Spectral::new(SpectralCfg {
        method: SpectralMethod::LombScargle,
        detrend: true,
        window,
        ..super::tests::cfg(freqs.to_vec(), Decay::Halflife(h))
    })
    .unwrap()
}

/// `|got − want| <= tol max(want, 1e-3)` at each frequency.
fn close_to(got: &[f64], want: &[f64], tol: f64, what: &str) {
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * w.abs().max(1e-3),
            "{what}, frequency {k}: {g} vs {w}"
        );
    }
}

fn close(got: &[f64], want: &[f64], what: &str) {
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
