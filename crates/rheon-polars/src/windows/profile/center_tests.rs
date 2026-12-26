//! `ewm_profile(stat="quantile")`'s `center`: each bin's sketch about its own
//! first value, against the exact weighted quantile of the bin's rows and
//! against the same rows moved to another level.

use super::super::{RowIn, Windows};
use super::*;
use rheon_core::ClockCfg;

const BINS: u32 = 4;
const PERIOD: f64 = 8.0;

fn def(center: QuantileCenter, window: Option<f64>, half_life: f64) -> ProfileDef {
    ProfileDef {
        stat: ProfileStat::Quantile,
        bins: BINS,
        period: PhaseSpan::Units(PERIOD),
        offset: PhaseSpan::Units(0.0),
        zone: None,
        half_life,
        closed: Closed::Left,
        input: 0,
        weight: Some(1),
        min_samples: 1,
        bias: false,
        cap: 1 << 24,
        window: window.map(PhaseSpan::Units),
        quantile: Some(0.5),
        harmonics: 0,
        ties: Ties::Instant,
        center,
    }
}

/// Row `i`: its clock, value and weight. The bins differ by a daily shape of
/// 0.2 and each has a spread of about 0.05; every 11th row has no value and
/// every 13th a weight of 0, whose values are far off.
fn row(i: usize) -> (f64, f64, f64) {
    let t = i as f64 * 0.5;
    let shape = 0.2 * (t / PERIOD * std::f64::consts::TAU).sin();
    let noise = 0.05 * ((i as f64 * 12.9898).sin() * 43758.5453).fract();
    match i {
        _ if i.is_multiple_of(13) => (t, 1e6, 0.0),
        _ if i.is_multiple_of(11) => (t, f64::NAN, 1.0),
        _ => (t, shape + noise, [1.0, 2.0, 0.5][i % 3]),
    }
}

fn run(d: &ProfileDef, n: usize, level: f64) -> Vec<f64> {
    let cfg = ClockCfg {
        gap_cap: 1e9,
        ..ClockCfg::default()
    };
    let mut core = Windows::with_profiles(Vec::new(), Vec::new(), vec![d.clone()], cfg).unwrap();
    let mut out = Vec::new();
    for (t, x, w) in (0..n).map(row) {
        let group = core.group(None);
        core.push(&RowIn {
            group,
            clock: Some(ClockValue::F64(t)),
            session: None,
            values: &[level + x, w],
            accept: true,
            lists: &[],
        })
        .unwrap();
        out.extend(&core.drain().values[0]);
    }
    out.extend(&core.finish().values[0]);
    out
}

/// The exact median of row `i`'s bin over the rows before it, each at its
/// decayed weight: the first value at which half the weight is reached.
fn exact(d: &ProfileDef, i: usize) -> f64 {
    let bin = |t: f64| (t.rem_euclid(PERIOD) / PERIOD * f64::from(BINS)) as u32;
    let now = row(i).0;
    let mut held: Vec<(f64, f64)> = (0..i)
        .map(row)
        .filter(|(t, x, w)| {
            let inside = d.window.is_none_or(|s| now - t < span_value(s));
            bin(*t) == bin(now) && x.is_finite() && *w > 0.0 && inside
        })
        .map(|(t, x, w)| (x, w * 0.5_f64.powf((now - t) / d.half_life)))
        .collect();
    held.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = 0.5 * held.iter().map(|r| r.1).sum::<f64>();
    let mut sum = 0.0;
    held.iter()
        .find(|(_, w)| {
            sum += w;
            sum >= half * (1.0 - 1e-12)
        })
        .map_or(f64::NAN, |r| r.0)
}

/// About its own first value a bin's median is the exact one within the
/// sketch's share of the bin's spread, at a level of 100 as at 0; about 0 it
/// is off by a share of the level.
#[test]
fn a_bin_about_its_first_value_reads_its_own_spread() {
    const N: usize = 1200;
    for (window, half_life) in [(None, 200.0), (Some(60.0), 200.0), (Some(60.0), 5.0)] {
        let first = def(QuantileCenter::First, window, half_life);
        let near = def(QuantileCenter::Fixed(100.0), window, half_life);
        let zero = def(QuantileCenter::default(), window, half_life);
        let (at0, at100) = (run(&first, N, 0.0), run(&first, N, 100.0));
        let (about_level, about_zero) = (run(&near, N, 100.0), run(&zero, N, 100.0));
        let (mut worst_first, mut worst_zero, mut read) = (0.0_f64, 0.0_f64, 0);
        for i in 0..N {
            let want = exact(&first, i);
            assert_eq!(at100[i].is_nan(), want.is_nan(), "row {i}");
            if want.is_nan() {
                continue;
            }
            read += 1;
            // A bin spans under 0.4, and 0.78% of that is 0.0031.
            assert!((at0[i] - want).abs() < 0.0032, "row {i}: {} {want}", at0[i]);
            assert!((about_level[i] - 100.0 - want).abs() < 0.0032, "row {i}");
            worst_first = worst_first.max((at100[i] - 100.0 - want).abs());
            worst_zero = worst_zero.max((about_zero[i] - 100.0 - want).abs());
        }
        assert!(read > N / 2, "{read} rows read");
        assert!(worst_first < 0.0032, "{worst_first}");
        assert!(worst_zero > 0.1, "{worst_zero}");
    }
}

fn sketch(d: &ProfileDef) -> WinBucket {
    WinBucket::new(d)
}

fn give(b: &mut WinBucket, d: &ProfileDef, t: f64, x: f64) {
    let k = d.kernel();
    b.evict(d, &k, ClockValue::F64(t));
    let r = WRow {
        at: ClockValue::F64(t),
        tau: t,
        x,
        w: 1.0,
    };
    b.push(d, &k, r);
    assert!(b.fits(d), "at {t}");
}

/// A bin keeps its anchor while any row is left and takes a new one once a
/// window has emptied it; about a fixed center it holds none.
#[test]
fn an_emptied_bin_is_anchored_afresh() {
    let d = def(QuantileCenter::First, Some(10.0), 100.0);
    let mut b = sketch(&d);
    let origin = |b: &WinBucket| b.q.as_ref().unwrap().origin();
    assert_eq!(origin(&b), None);
    for (t, x) in [(0.0, 50.0), (4.0, 51.0), (9.0, 52.0), (12.0, 53.0)] {
        give(&mut b, &d, t, x);
        assert_eq!(origin(&b), Some(50.0), "at {t}");
    }
    b.evict(&d, &d.kernel(), ClockValue::F64(100.0));
    assert_eq!((origin(&b), b.rows.len()), (None, 0));
    give(&mut b, &d, 100.0, -7.0);
    assert_eq!(origin(&b), Some(-7.0));
    assert_eq!(read_win(&d, &d.kernel(), &b), -7.0);

    let fixed = def(QuantileCenter::Fixed(50.0), Some(10.0), 100.0);
    let mut b = sketch(&fixed);
    give(&mut b, &fixed, 0.0, 50.0);
    assert_eq!(origin(&b), None);
}

/// A read that leaves out the rows a window has passed is about the anchor
/// the bin holds, though the row that set it is among those left out: what
/// the bin reads once they are gone, to the bit.
#[test]
fn a_read_past_the_window_keeps_the_anchor() {
    let d = def(QuantileCenter::First, Some(10.0), 100.0);
    let mut b = sketch(&d);
    for (t, x) in [(0.0, 90.0), (3.0, 100.3), (6.0, 100.1), (8.0, 100.2)] {
        give(&mut b, &d, t, x);
    }
    let k = d.kernel();
    let now = ClockValue::F64(11.0);
    let ahead = query_win(&d, &k, &b, now);
    b.evict(&d, &k, now);
    assert_eq!(b.rows.len(), 3);
    assert_eq!(ahead.to_bits(), read_win(&d, &k, &b).to_bits());
    assert!((ahead - 100.2).abs() < 0.0079 * 10.3, "{ahead}");
}

/// The bytes a row is said to add before it is taken are those it adds,
/// about any center: what the cap is held to.
#[test]
fn the_growth_foretold_is_the_growth() {
    for center in [
        QuantileCenter::First,
        QuantileCenter::Fixed(100.0),
        QuantileCenter::default(),
    ] {
        let d = def(center, None, 100.0);
        let mut b = sketch(&d);
        let mut grew = 0;
        for i in 0..200 {
            let x = 100.0 + row(i * 143 + 1).1;
            if !x.is_finite() || x > 1e3 {
                continue;
            }
            let before = b.bytes(&d);
            let said = 8 * b.q.as_ref().unwrap().growth(center, x) as u64;
            give(&mut b, &d, i as f64 * 0.01, x);
            assert_eq!(b.bytes(&d), before + said, "{center:?}, row {i}");
            grew += usize::from(said > 0);
        }
        assert!(grew > 0, "{center:?}");
    }
}

/// A definition whose center no quantile reads, or that is no number, is
/// refused.
#[test]
fn a_center_only_a_quantile_takes() {
    let ok = def(QuantileCenter::First, None, 10.0);
    assert_eq!(ok.check(), Ok(()));
    let mean = ProfileDef {
        stat: ProfileStat::Mean,
        quantile: None,
        ..ok.clone()
    };
    assert!(mean.check().is_err());
    let plain = ProfileDef {
        center: QuantileCenter::default(),
        ..mean
    };
    assert_eq!(plain.check(), Ok(()));
    for c in [f64::NAN, f64::INFINITY] {
        assert!(def(QuantileCenter::Fixed(c), None, 10.0).check().is_err());
    }
    // The default writes nothing, so a state saved without it is unmoved.
    let written = |d: &ProfileDef| serde_json::to_string(d).unwrap().contains("center");
    assert!(written(&ok) && !written(&plain));
}
