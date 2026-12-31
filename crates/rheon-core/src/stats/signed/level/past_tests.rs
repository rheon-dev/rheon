//! What a sketch says of the values its bands did not reach
//! ([`LevelSketch::places`]), against the values themselves.

use super::super::IQR_BAND_OCTAVES;
use super::{LevelSketch, Past};

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// The quantile at `tau` as `off` reads it from 0, and whether it is placed.
fn read(s: &LevelSketch, c: f64, tau: f64, per_row: f64) -> (f64, bool) {
    let v = c + s.off(c, tau, per_row, |_| 1.0);
    (v, s.places(v, tau, per_row))
}

/// Six in ten values are within 1e-7 of each other and the rest are of order 1,
/// nine in ten of those over them, as the residuals of a target with a value it
/// repeats and a fit that has found it. The median of the values over 0 is among
/// the many, so the band ends at 64 times it, and the tail is held at its end.
/// A quantile among the many is placed, and one in the tail is not, whatever
/// the band has done since: drifted, been moved with the fit, and been aged.
/// Values the band spans are placed at every rank, tails and all.
#[test]
fn a_quantile_past_the_band_is_not_placed() {
    let mut u = 5;
    let mut s = LevelSketch::new(1.0, 1.0);
    let (mut own, mut moved) = (Vec::new(), 0.0);
    let (mut lost, mut among) = (0, 0);
    for i in 0..6_000 {
        let width = 1e-7 * (1.0 + 9.0 * (f64::from(i) / 700.0).sin().abs());
        let v = if lcg(&mut u) < 0.6 {
            width * (lcg(&mut u) - 0.5)
        } else {
            -lcg(&mut u).ln() * if lcg(&mut u) < 0.1 { -1.0 } else { 1.0 }
        };
        s.age(0.9995);
        s.add(v - moved, 1.0);
        own.push(v);
        if i % 500 == 499 {
            let by = 1e-7 * (lcg(&mut u) - 0.5);
            s.shift(by);
            moved -= by;
        }
        assert!(s.has_shape());
        if i < 1_000 || i % 50 > 0 {
            continue;
        }
        let mut e: Vec<(f64, f64)> = (own.iter().rev().enumerate())
            .map(|(k, &v)| (v, 0.9995_f64.powi(k as i32)))
            .collect();
        e.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total: f64 = e.iter().map(|r| r.1).sum();
        for (tau, many) in [
            (0.01, false),
            (0.3, true),
            (0.45, true),
            (0.75, false),
            (0.9, false),
        ] {
            let mut under = 0.0;
            let want = e.iter().find(|r| {
                under += r.1;
                under > tau * total
            });
            let want = want.expect("a rank within the weight").0;
            let (got, placed) = read(&s, 0.0, tau, 5e-4);
            let right = ((got + moved) / want - 1.0).abs() < 0.2;
            if many {
                assert!(placed, "{i} {tau}: {got} {want}");
                among += 1;
            } else {
                assert!(right || !placed, "{i} {tau}: {got} {want} {:?}", s.over);
                lost += usize::from(!placed);
            }
        }
    }
    assert!(lost > 250 && among == 200, "{lost} {among}");
    // A band that spans them all has nothing past it.
    let mut s = LevelSketch::new(1.0, 1.0);
    for _ in 0..3_000 {
        s.add(
            lcg(&mut u) * 8.0 - 4.0 + if lcg(&mut u) < 0.5 { 4.1 } else { -4.1 },
            1.0,
        );
    }
    assert_eq!((s.under, s.over), (Past::default(), Past::default()));
    for tau in [0.001, 0.1, 0.5, 0.9, 0.999] {
        assert!(read(&s, 0.0, tau, 1.0 / 3_000.0).1, "{tau}");
    }
}

/// The weight past a band is that of the values put at its end, once each
/// however often the band moves, on the side they are on; the mirrored values
/// give the mirrored answer.
#[test]
fn what_is_past_the_band_is_counted_once() {
    for sign in [1.0, -1.0] {
        let mut s = LevelSketch::new(1.0, 1.0);
        // Two far values, whose median the band leaves as the others come.
        for v in [900.0, 1000.0] {
            s.add(sign * v, 1.0);
        }
        // From 1 down over 14 octaves: the median follows them down.
        for i in 0..1_400 {
            s.add(sign * 0.5_f64.powf(f64::from(i) / 100.0), 1.0);
        }
        let (past, none) = if sign > 0.0 {
            (s.over, s.under)
        } else {
            (s.under, s.over)
        };
        assert_eq!(none, Past::default());
        // Everything from 64 times the median up, but for the bucket there.
        let median = 0.5_f64.powi(7);
        let reach = f64::from(1 << IQR_BAND_OCTAVES) * median;
        let at = sign * past.at;
        assert!((at / reach - 1.0).abs() < 0.05, "{at} {reach}");
        let far = 2.0
            + (0..1_400)
                .filter(|i| 0.5_f64.powf(f64::from(*i) / 100.0) > at)
                .count() as f64;
        assert!((past.w - far).abs() <= 6.0, "{} {far}", past.w);
        let tau = |t: f64| if sign > 0.0 { t } else { 1.0 - t };
        assert!(!s.places(past.at, tau(0.99), 1.0 / 1_402.0));
        assert!(s.places(past.at - sign * 1e-9, tau(0.99), 1.0 / 1_402.0));
        // Moved, it is moved; aged, it goes with the rest.
        let (weight, moved) = (past.w, past.at + 0.25);
        s.shift(0.25);
        s.age(0.5);
        let past = if sign > 0.0 { s.over } else { s.under };
        assert!((past.at - moved).abs() < 1e-12 || sign * past.at < sign * moved);
        assert!(past.w >= weight - 1e-9);
        assert!(s.has_shape());
    }
}

/// Of a sketch saved with no word of it, the last bucket of a full band may be
/// such weight, and one that is not full has none.
#[test]
fn a_full_band_may_have_values_past_it() {
    let mut s = LevelSketch::new(1.0, 1.0);
    for i in 0..1_000 {
        s.add(0.5_f64.powf(f64::from(i) / 100.0), 1.0);
    }
    s.past_unknown();
    assert_eq!((s.under, s.over), (Past::default(), Past::default()));
    for i in 1_000..1_600 {
        s.add(-(0.5_f64.powf(f64::from(i) / 40.0)), 1.0);
        s.add(0.5_f64.powf(f64::from(i) / 100.0), 1.0);
    }
    let known = s.over;
    assert!(known.w > 0.0);
    s.over = Past::default();
    s.under = Past::default();
    s.past_unknown();
    assert_eq!(s.over.at, known.at);
    assert!(s.over.w >= known.w);
    assert!(s.under.at < 0.0 && s.under.w > 0.0);
    // More of it than the rank is uncertain by, or it says nothing.
    let se = |per_row: f64| (0.99_f64 * 0.01 * per_row).sqrt() * s.total();
    let past = s.over;
    for (per_row, placed) in [(1.0, true), (1e-9, false)] {
        assert_eq!(past.w <= se(per_row), placed);
        assert_eq!(s.places(past.at, 0.99, per_row), placed);
    }
}

/// Damaged sums of it are no sketch.
#[test]
fn a_damaged_past_is_no_sketch() {
    let mut s = LevelSketch::new(1.0, 1.0);
    s.add(1.0, 1.0);
    assert!(s.has_shape());
    for past in [
        Past {
            at: f64::NAN,
            w: 1.0,
        },
        Past { at: 1.0, w: -1.0 },
        Past {
            at: 1.0,
            w: f64::NAN,
        },
        Past {
            at: 1.0,
            w: f64::INFINITY,
        },
    ] {
        assert!(
            !LevelSketch {
                under: past,
                ..s.clone()
            }
            .has_shape()
        );
        assert!(
            !LevelSketch {
                over: past,
                ..s.clone()
            }
            .has_shape()
        );
    }
}
