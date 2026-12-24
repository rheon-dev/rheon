//! The level's sketch against the same values held exactly.

use super::*;

/// A bucket's relative width, and how far its value stands from any it holds.
const WIDE: f64 = 0.032;

/// The sketch shifted by `by`, the one asked left as it is.
trait Moved {
    fn moved(&self, by: f64) -> Self;
}

impl Moved for LevelSketch {
    fn moved(&self, by: f64) -> Self {
        let mut to = self.clone();
        to.shift(by);
        to
    }
}

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// The buckets as the definition reads them: each the interval its weight
/// lies evenly over, ascending, what is held as 0 a point.
fn spans(q: &LevelSketch) -> Vec<(f64, f64, f64)> {
    let one = |s: &Side32, sign: f64| -> Vec<(f64, f64, f64)> {
        let at = |i: usize| {
            let k = s.lo + i as i32;
            sign * s.anchor.unwrap()
                * (1.0 + f64::from(k.rem_euclid(32)) / 32.0)
                * f64::from(k.div_euclid(32)).exp2()
        };
        (s.buckets.iter().enumerate())
            .map(|(i, w)| (at(i).min(at(i + 1)), at(i).max(at(i + 1)), *w))
            .collect()
    };
    let mut all = one(&q.neg, -1.0);
    all.push((0.0, 0.0, q.zero));
    all.extend(one(&q.pos, 1.0));
    all.sort_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)));
    all.retain(|s| s.2 > 0.0);
    all
}

/// The mean of the weighted quantile over the ranks within `h` of `p`.
fn window(q: &LevelSketch, p: f64, h: f64) -> f64 {
    let all = spans(q);
    let total: f64 = all.iter().map(|s| s.2).sum();
    let (from, to) = ((p - h) * total, (p + h) * total);
    let (mut cum, mut seen, mut sum) = (0.0, 0.0, 0.0);
    for (lo, hi, w) in all {
        let (a, b) = (from.max(cum), to.min(cum + w));
        if b > a {
            seen += b - a;
            sum += (b - a) * (lo + (hi - lo) * (0.5 * (a + b) - cum) / w);
        }
        cum += w;
    }
    sum / seen
}

fn half(per_row: f64, p: f64) -> f64 {
    (0.5 * per_row).min(p).min(1.0 - p)
}

/// The quantile over a window too narrow to matter.
fn quantile(q: &LevelSketch, tau: f64) -> f64 {
    window(q, tau, 1e-6)
}

fn share(q: &LevelSketch, c: f64) -> f64 {
    let all = spans(q);
    let total: f64 = all.iter().map(|s| s.2).sum();
    let under = |s: &(f64, f64, f64)| match s {
        (lo, hi, w) if lo == hi => w * if c == *lo { 0.5 } else { f64::from(c > *lo) },
        (lo, hi, w) => w * ((c - lo) / (hi - lo)).clamp(0.0, 1.0),
    };
    all.iter().map(under).sum::<f64>() / total
}

/// Values of both signs over `spread` octaves, some 0, at uneven weights and
/// a decay.
fn sketch(seed: u64, n: usize, spread: f64) -> LevelSketch {
    let mut s = seed * 7919 + 1;
    let mut q = LevelSketch::new(0.7, 1.3);
    for _ in 0..n {
        q.age(1.0 - 0.02 * lcg(&mut s));
        let v = (spread * (lcg(&mut s) - 0.5)).exp2();
        let v = match (lcg(&mut s) * 20.0) as u32 {
            0 => 0.0,
            1..=8 => -v,
            _ => v,
        };
        q.add(v, 0.1 + lcg(&mut s));
    }
    q
}

/// The share under a point and the quantile are the definition's over the
/// buckets, wherever the point is: under and past them all, at 0, on a
/// bucket's value and between two, in either half, and with a half empty.
#[test]
fn the_read_is_the_definitions_at_every_point() {
    for seed in 0..40 {
        let mut q = sketch(seed, 3 + 20 * seed as usize, 6.0);
        match seed % 8 {
            1 => q = q.moved(300.0),
            2 => q = q.moved(-300.0),
            3 => q = q.moved(0.4),
            _ => {}
        }
        let m = spans(&q);
        let mut points: Vec<f64> = m.iter().map(|p| p.0).collect();
        points.extend(m.iter().map(|p| 0.3 * p.0 + 0.7 * p.1));
        points.extend(m.windows(2).map(|p| 0.5 * (p[0].1 + p[1].0)));
        points.extend([0.0, 1e-300, -1e-300, 1e4, -1e4, 0.01, -0.01]);
        for (tau, per_row) in [0.01, 0.3, 0.5, 0.9, 0.99]
            .into_iter()
            .flat_map(|t| [(t, 0.001), (t, 0.05), (t, 1.0)])
        {
            let h = half(per_row, tau);
            let want_q = window(&q, tau, h);
            for &c in &points {
                let what = format!("seed {seed} tau {tau} row {per_row} at {c}");
                let seen = std::cell::Cell::new(f64::NAN);
                let past = |by: f64| {
                    let seen = &seen;
                    move |d: f64| {
                        seen.set(d);
                        if d.abs() > h { by } else { 0.0 }
                    }
                };
                let off = q.off(c, tau, per_row, past(1.0));
                let d = share(&q, c) - tau;
                assert!((seen.get() - d).abs() < 1e-11, "{what}: {} {d}", seen.get());
                let unit = 1.0 + c.abs() + want_q.abs();
                if seen.get().abs() <= h {
                    assert_eq!(off, 0.0, "{what}");
                    continue;
                }
                assert!((off - (want_q - c)).abs() < 1e-8 * unit, "{what}: {off}");
                assert!(d * off <= 0.0, "{what}: {d} and {off} agree in sign");
                let half = q.off(c, tau, per_row, past(0.5));
                assert!((half - 0.5 * off).abs() <= 1e-15 * unit, "{what}");
            }
        }
    }
}

/// The mirrored values at `1 − τ` give the negated bits, `c` mirrored too.
#[test]
fn the_read_mirrors_to_the_bit() {
    for seed in 0..30 {
        let q = sketch(seed, 400, 5.0);
        let mut turned = q.clone();
        std::mem::swap(&mut turned.neg, &mut turned.pos);
        for c in [0.0, 0.3, -0.3, 2.0, -2.0, 1e-300, 40.0, -40.0] {
            for tau in [0.5, 0.25, 0.75] {
                let read = |q: &LevelSketch, c, tau| q.off(c, tau, 0.02, |d| d.abs());
                let (a, b) = (read(&q, c, tau), read(&turned, -c, 1.0 - tau));
                assert_eq!(a, -b, "{seed} {c} {tau}");
            }
        }
    }
}

/// A row that weighs next to nothing moves the level by next to nothing,
/// however far out it is, at a tail the rows do not reach. Read on a line
/// between the last two rows' midpoints it was half way to it.
#[test]
fn a_row_of_no_weight_far_out_sets_no_level() {
    for side in [1.0, -1.0] {
        let mut q = LevelSketch::new(1.0, 1.0);
        for v in [1.0, 2.0, 3.0] {
            q.add(side * v, 1.0);
        }
        let read = |q: &LevelSketch| q.off(0.0, 0.5 + 0.4 * side, 1.0 / 3.0, |_| 1.0);
        let before = read(&q);
        assert!((before - side * 3.0).abs() < 0.1, "{before}");
        q.add(side * 1_000.0, 1e-12);
        assert!((read(&q) - before).abs() < 1e-8, "{} {before}", read(&q));
        q.add(side * 1_000.0, 1.0);
        assert!((read(&q) - before).abs() > 100.0);
    }
}

/// Nothing held is no level, and neither is a point that is no number.
#[test]
fn an_empty_sketch_reads_nothing() {
    let mut q = LevelSketch::new(1.0, 1.0);
    assert_eq!(q.off(0.0, 0.5, 1.0, |_| 1.0), 0.0);
    for (v, w) in [
        (f64::NAN, 1.0),
        (1.0, 0.0),
        (1.0, f64::NAN),
        (1.0, f64::INFINITY),
        (f64::INFINITY, 1.0),
        (1.0, -1.0),
    ] {
        q.add(v, w);
    }
    assert_eq!(q.weight(), 0.0);
    q.add(2.0, 3.0);
    assert_eq!(q.weight(), 3.0);
    assert_eq!(q.off(f64::NAN, 0.5, 1.0, |_| 1.0), 0.0);
    // One value: under its bucket no weight, past it all of it, in the middle
    // of it half.
    let (lo, hi, _) = spans(&q)[0];
    let v = 0.5 * (lo + hi);
    for (c, d) in [(0.0, -0.7), (3.0, 0.3), (v, -0.2)] {
        let got = q.off(c, 0.7, 0.1, |at| {
            assert!((at - d).abs() < 1e-14, "{c}: {at}");
            1.0
        });
        assert!(
            (got - (lo + 0.7 * (hi - lo) - c)).abs() < 1e-12,
            "{c}: {got}"
        );
    }
    // A decay to nothing lets it go, and the next value is held.
    q.age(0.0);
    assert_eq!(q.weight(), 0.0);
    assert!(q.has_shape());
    q.add(-1.0, 2.0);
    assert_eq!(q.weight(), 2.0);
}

/// Moved, every value is where it was plus the move, to a bucket's width of
/// its distance from the old zero and the new; the weight is the same, and
/// the mirrored values moved the other way are the mirror image to the bit.
#[test]
fn a_move_keeps_the_weight_and_mirrors() {
    for seed in 0..12u64 {
        let q = sketch(seed, 500, 5.0);
        let mut turned = LevelSketch::new(1.3, 0.7);
        std::mem::swap(&mut turned.neg.buckets, &mut turned.pos.buckets);
        turned.neg = q.pos.clone();
        turned.pos = q.neg.clone();
        (turned.zero, turned.scale) = (q.zero, q.scale);
        for by in [0.3, -0.3, 5.0, -5.0, 0.0] {
            let m = q.moved(by);
            assert!(m.has_shape());
            assert!((m.weight() - q.weight()).abs() < 1e-12 * q.weight());
            for tau in [0.05, 0.4, 0.8, 0.95] {
                let (a, b) = (quantile(&q, tau), quantile(&m, tau));
                let slack = WIDE * (a.abs() + b.abs()) + 0.02;
                assert!((a + by - b).abs() < slack, "{seed} {by} {tau}: {a} {b}");
            }
            let t = turned.moved(-by);
            assert_eq!((&t.neg, &t.pos), (&m.pos, &m.neg), "{seed} {by}");
            assert_eq!(t.zero, m.zero);
        }
    }
}

/// The share of each new bucket is the length of the moved buckets within it,
/// computed here one pair at a time: over a move that leaves the values on
/// their side, one that puts some across 0 and one far past them all.
#[test]
fn a_move_spreads_each_bucket_over_its_edges() {
    let q = sketch(3, 200, 4.0);
    let old = spans(&q);
    for by in [0.05, -0.4, 40.0, -40.0] {
        let m = q.moved(by);
        assert!(m.has_shape());
        let total = q.weight();
        let mut covered = 0.0;
        for (lo, hi, got) in spans(&m) {
            if lo == hi {
                continue;
            }
            let mut want = 0.0;
            for (a, b, w) in old.iter().filter(|s| s.0 < s.1) {
                let (a, b) = (a + by, b + by);
                want += w * ((hi.min(b) - lo.max(a)).max(0.0) / (b - a));
            }
            if lo <= by && by < hi {
                want += q.zero;
            }
            // What lies nearer 0 than the first bucket is in it.
            if lo.abs().min(hi.abs()) > 0.05 {
                assert!(
                    (got - want).abs() < 1e-9 * total,
                    "{by} [{lo}, {hi}): {got} {want}"
                );
                covered += got;
            }
        }
        assert!(covered > 0.9 * total, "{by}: {covered} of {total}");
    }
}

/// The residuals a jump of the fit leaves are read as they are once the
/// origin is at the fit again: rows that came 20 of their own widths from the
/// origin, in buckets half a width apart, moved there and joined by as many
/// that come near it. As points they would leave the share read under a value
/// a tenth off.
#[test]
fn a_jump_leaves_no_points_behind() {
    let (mut s, jump) = (17, 20.0);
    let mut q = LevelSketch::new(1.0, 1.0);
    let mut exact = Vec::new();
    for i in 0..2_000 {
        if i == 1_000 {
            q = q.moved(-jump);
        }
        let v = lcg(&mut s) - 0.5 + lcg(&mut s) - 0.5;
        exact.push(v);
        q.add(if i < 1_000 { v + jump } else { v }, 1.0);
    }
    exact.sort_by(f64::total_cmp);
    for tau in [0.1, 0.3, 0.5, 0.7, 0.9] {
        let want = exact[(tau * 2_000.0) as usize];
        let got = quantile(&q, tau);
        assert!((got - want).abs() < 0.06, "{tau}: {got} {want}");
        let c = want + 0.01;
        let under = exact.partition_point(|v| *v < c) as f64 / 2_000.0;
        assert!((share(&q, c) - under).abs() < 0.02, "{tau}: {under}");
    }
}

/// A value no double can tell from 0 once moved is a 0, and one moved past
/// the largest double is held at it.
#[test]
fn a_move_holds_the_ends_of_the_doubles() {
    let mut q = LevelSketch::new(1.0, 1.0);
    q.add(0.0, 2.0);
    let m = q.moved(0.0);
    assert_eq!((m.zero, m.weight()), (2.0, 2.0));
    let m = q.moved(1e-320);
    assert_eq!((m.zero, m.weight()), (2.0, 2.0));
    let mut q = LevelSketch::new(1.0, 1.0);
    q.add(1.7e308, 1.0);
    q.add(-1e-300, 1.0);
    for by in [1.7e308, -1.7e308, 1e-300] {
        let m = q.moved(by);
        assert!(m.has_shape(), "{by}");
        assert!((m.weight() - 2.0).abs() < 1e-9, "{by}");
    }
}

/// A weight past the largest double in the sketch's own units, and a decay
/// that ran under its floor, leave the weights right.
#[test]
fn the_units_of_the_weights_do_not_show() {
    let mut q = LevelSketch::new(1.0, 1.0);
    q.add(1.0, 1e300);
    q.age(1e-19);
    q.add(-1.0, 1e300);
    assert!((q.weight() / 1e300 - 1.0).abs() < 1e-15);
    let mut slow = LevelSketch::new(1.0, 1.0);
    let mut s = 5;
    let mut want = 0.0;
    for i in 0..3000 {
        slow.age(0.9);
        want = 0.9 * want + 1.0;
        slow.add(lcg(&mut s) - 0.5, 1.0);
        assert!((slow.weight() - want).abs() < 1e-9 * want, "row {i}");
        assert!(slow.has_shape());
    }
}

/// Bounded whatever comes: both halves at their most hold under 6.4 KiB.
#[test]
fn a_sketch_is_bounded() {
    let mut s = 3;
    let mut q = LevelSketch::new(1.0, 1.0);
    for i in 0..20_000 {
        q.age(0.9999);
        let v = (24.0 * (lcg(&mut s) - 0.5)).exp2();
        q.add(if i % 2 == 0 { v } else { -v }, 1.0);
        assert!(q.has_shape());
    }
    let n = (q.neg.buckets.len(), q.pos.buckets.len());
    assert_eq!(n, (385, 385));
    assert!(q.held_bytes() >= 770 * 8 && q.held_bytes() < 6_400);
    let mut wide = q.clone();
    wide.neg.buckets.push(1.0);
    assert!(!wide.has_shape(), "a bucket past the band");
}
