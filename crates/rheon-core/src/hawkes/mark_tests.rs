//! A large mark leaving a window (PLAN 640; review 2026-12-05, THY-27
//! (2)): what the subtractions that take it back leave in `R`, `b` and
//! `Q` goes with it, so the rows after it are read from the window's
//! events alone. The reference is the definition's system over the events
//! the window holds (`crate::oracle::hawkes_system`), which shares no
//! recursion with the model.

use super::*;
use crate::oracle;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn cfg(n: usize, betas: &[f64]) -> HawkesCfg {
    HawkesCfg {
        n_targets: n,
        kernel_decays: betas.to_vec(),
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        window_events: None,
        window_clock: None,
        closed: WindowClosed::Right,
        max_state_bytes: None,
    }
}

/// `max |a − b| / max |b|`.
fn rel(a: &[f64], b: &[f64]) -> f64 {
    let scale = b
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(f64::MIN_POSITIVE);
    a.iter()
        .zip(b)
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
        / scale
}

/// Two nodes on an irregular clock: the first an event of mark 1 on every
/// row, the second one of mark between 0.5 and 1.5 on about half; the
/// first's mark at row 5 is `big`. (clock step, marks) each.
fn stream(rows: usize, big: f64, seed: u64) -> Vec<(f64, Vec<f64>)> {
    let mut s = seed;
    (0..rows)
        .map(|i| {
            let d = if i == 0 { 0.0 } else { -lcg(&mut s).ln() };
            let a = if i == 5 { big } else { 1.0 };
            let b = if lcg(&mut s) < 0.5 {
                0.5 + lcg(&mut s)
            } else {
                0.0
            };
            (d, vec![a, b])
        })
        .collect()
}

/// The system after each row, against the definition's over the rows the
/// window holds, from the row after the big mark has left it on: within
/// `1e-9`. `window` is `Ok(rows)` for `window_events`, `Err(span)` for a
/// window of clock units. The largest error seen.
fn after_it_leaves(big: f64, window: Result<usize, f64>) -> f64 {
    let betas = [0.8, 3.0];
    let mut m = Hawkes::new(HawkesCfg {
        window_events: window.ok(),
        window_clock: window.err(),
        ..cfg(2, &betas)
    })
    .unwrap();
    let rows = stream(160, big, 7);
    let mut clock = 0.0;
    let mut line: Vec<(f64, Vec<f64>)> = Vec::new();
    let mut worst = 0.0f64;
    for (i, (d, marks)) in rows.iter().enumerate() {
        clock += d;
        let y: Vec<Option<f64>> = marks.iter().map(|v| (*v > 0.0).then_some(*v)).collect();
        m.step(&[], &y, *d, 1.0);
        line.push((clock, marks.clone()));
        let (held, start): (Vec<(f64, Vec<f64>)>, f64) = match window {
            Ok(cap) => {
                if i < cap + 6 {
                    continue;
                }
                // Every row has an event: the last `cap` rows, from the
                // clock of the row dropped last.
                (line[i + 1 - cap..].to_vec(), line[i - cap].0)
            }
            Err(span) => {
                if i <= 5 || clock - line[5].0 < span + 1.0 {
                    continue;
                }
                let from = line.iter().position(|(t, _)| clock - t < span).unwrap();
                (line[from..].to_vec(), clock - span)
            }
        };
        let (g_want, b_want) = oracle::hawkes_system(&held, &betas, 0.0, start, clock);
        let (g, b) = m.system();
        let err = rel(&g, &g_want).max(rel(&b, &b_want));
        assert!(
            err < 1e-9,
            "mark {big:e}, window {window:?}, row {i}: G/b {err:e}"
        );
        worst = worst.max(err);
    }
    worst
}

/// A mark of `1e6` to `1e10` among marks near 1 leaving a window of 50
/// rows, or of 40 clock units: the system the rows after it read is the
/// definition's over the events the window holds. A mark of `1e8` left
/// `Q` off by `ε·1e16`, about 1 against a diagonal of about 50, and the
/// intensities off by up to 6.9 times for a window of rows.
#[test]
fn a_large_mark_leaving_a_window_takes_its_residue_with_it() {
    for big in [1e6, 1e8, 1e10] {
        for window in [Ok(50), Err(40.0)] {
            after_it_leaves(big, window);
        }
    }
}

/// The sums are formed afresh only past [`RESIDUE`]: a node keeping about
/// 50 events of mark 1 (`Q_jj` about 50, the multiple's `2^25 · 50` about
/// `1.7e9`) lets a mark of `1e4` (its square `1e8`) leave by subtraction,
/// and one of `1e5` (`1e10`) has them formed afresh, once, in a window of
/// rows and in one of clock units. Marks of trade sizes, log-normal with a
/// spread of 1.5 (from about 1/150 to 150 times the median), never do.
#[test]
fn the_sums_are_formed_afresh_only_past_the_residue() {
    for window in [Ok(50), Err(40.0)] {
        for (big, rebuilt) in [(1e4, 0), (1e5, 1)] {
            RESIDUE_REBUILDS.with(|c| c.set(0));
            let worst = after_it_leaves(big, window);
            assert_eq!(
                RESIDUE_REBUILDS.with(std::cell::Cell::get),
                rebuilt,
                "mark {big:e}, window {window:?}"
            );
            assert!(worst < 1e-9, "{worst:e}");
        }
        RESIDUE_REBUILDS.with(|c| c.set(0));
        let mut m = Hawkes::new(HawkesCfg {
            window_events: window.ok(),
            window_clock: window.err(),
            ..cfg(2, &[0.8, 3.0])
        })
        .unwrap();
        let mut s = 19u64;
        let mut normal = || {
            let (u, v) = (lcg(&mut s), lcg(&mut s));
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        };
        for i in 0..1500 {
            let d = if i == 0 { 0.0 } else { 0.5 + normal().abs() };
            let y = [Some((1.5 * normal()).exp()), Some((1.5 * normal()).exp())];
            m.step(&[], &y, d, 1.0);
        }
        assert_eq!(RESIDUE_REBUILDS.with(std::cell::Cell::get), 0, "{window:?}");
    }
}
