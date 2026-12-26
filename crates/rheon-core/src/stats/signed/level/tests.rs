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

/// Ulp-level perturbations to a shift `by` and `exp2` decays amplify by
/// `W / Δx` on individual shifted buckets (exceeding `1e-12 * (1 + |w_i|)` in
/// unscaled stored weights), yet cancel across shared edges so every bucket
/// and cumulative CDF stays well within `1e-12 * total` and every
/// [`LevelSketch::off`] read moves only by `O(δby) ~ 1e-15` (parallel to
/// `signed::tests::a_last_bit_of_the_decay_moves_no_read`).
#[test]
fn a_last_bit_of_the_shift_or_decay_moves_buckets_not_reads() {
    // Part 1: exact single-shift geometry of `∂w / ∂by = ±W / Δx` vs `O(δby)` reads.
    let anchor = 0.06;
    let mut a = LevelSketch::new(anchor, anchor);
    for _ in 0..6 {
        a.age(0.5); // scale = 1/64 so stored weights are 64x real weights
    }
    // Place a concentrated bucket `[anchor, anchor * 33/32]` (width Δx = anchor / 32)
    // of stored weight `W = 64.0`, plus background mass on both halves (`pos.total ~ 448`).
    let dx = anchor / 32.0;
    let w_concentrated = 64.0;
    a.add(anchor * (1.0 + 0.5 / 32.0), 1.0);
    for k in 1..=6 {
        let v = anchor * (1.0 + f64::from(k) * 0.25);
        a.add(v, 1.0);
        a.add(-v, 0.5);
    }
    let b = a.clone();
    let by = 0.02;
    let d_by = 1e-15;
    let ma = a.moved(by);
    let mb = b.moved(by + d_by);
    assert_eq!(ma.pos.lo, mb.pos.lo);
    assert_eq!(ma.pos.buckets.len(), mb.pos.buckets.len());
    assert_eq!(ma.neg.lo, mb.neg.lo);
    assert_eq!(ma.neg.buckets.len(), mb.neg.buckets.len());

    let expected_slope_delta = (w_concentrated / dx) * d_by;
    let mut max_raw = 0.0_f64;
    let mut exceeded_elem = false;
    let mut max_rel_total = 0.0_f64;
    let mut max_cdf_rel_total = 0.0_f64;
    for (sa, sb) in [(&ma.neg, &mb.neg), (&ma.pos, &mb.pos)] {
        let (mut cum_a, mut cum_b) = (0.0, 0.0);
        for (&wa, &wb) in sa.buckets.iter().zip(&sb.buckets) {
            let diff = (wa - wb).abs();
            max_raw = max_raw.max(diff);
            if diff > 1e-12 * (1.0 + wa.abs()) {
                exceeded_elem = true;
            }
            max_rel_total = max_rel_total.max(diff / sa.total);
            cum_a += wa;
            cum_b += wb;
            max_cdf_rel_total = max_cdf_rel_total.max((cum_a - cum_b).abs() / sa.total);
        }
        assert!(
            (cum_a - cum_b).abs() < 1e-14 * sa.total,
            "edge sloshing must cancel in total mass: {:e}",
            (cum_a - cum_b).abs() / sa.total
        );
    }
    assert!(
        exceeded_elem,
        "expected raw bucket swing past 1e-12*(1+|w|), got max_raw={max_raw:e}"
    );
    assert!(
        max_raw > 0.5 * expected_slope_delta && max_raw < 2.0 * expected_slope_delta,
        "max_raw={max_raw:e} vs analytical (W/Δx)*δby={expected_slope_delta:e}"
    );
    assert!(
        max_rel_total < 2e-13,
        "per-bucket diff / total = {max_rel_total:e}"
    );
    assert!(
        max_cdf_rel_total < 2e-13,
        "cumulative CDF diff / total = {max_cdf_rel_total:e}"
    );

    let per_row = 0.02;
    let mut active_reads = 0usize;
    let mut max_read_diff = 0.0_f64;
    for &c in &[-0.12, -0.05, 0.0, 0.05, 0.12] {
        for &tau in &[0.1, 0.25, 0.5, 0.75, 0.9] {
            let h = half(per_row, tau);
            let da = share(&ma, c) - tau;
            if da.abs() <= h + 1e-3 {
                continue;
            }
            let kept = |d: f64| if d.abs() > h { 1.0 } else { 0.0 };
            let ra = ma.off(c, tau, per_row, kept);
            let rb = mb.off(c, tau, per_row, kept);
            assert!(ra != 0.0 && rb != 0.0);
            active_reads += 1;
            max_read_diff = max_read_diff.max((ra - rb).abs());
        }
    }
    assert!(active_reads >= 10, "active_reads={active_reads}");
    assert!(
        max_read_diff <= 5.0 * d_by,
        "read diff {max_read_diff:e} should stay O(δby) = O({d_by:e}), not raw bucket swing {max_raw:e}"
    );

    // Part 2: streaming decays (±1 ulp on `exp2`) plus repeated `O(1e-15)`
    // shifts, matching how `online_bagging_quantile` drives `LevelSketch`.
    let mut s = 0x517c_c1b7_2722_0a95_u64;
    let mut sa = LevelSketch::new(anchor, anchor);
    let mut sb = sa.clone();
    let mut stream_exceeded = 0usize;
    let mut stream_worst_bucket = 0.0_f64;
    let mut stream_worst_cdf = 0.0_f64;
    let mut stream_worst_read = 0.0_f64;
    let mut stream_reads = 0usize;
    for i in 1..=180usize {
        let d = 1.0 + f64::from((i % 4) as u32);
        let lam = (-d / 10.0).exp2();
        let lam_b = match i % 3 {
            0 => lam.next_up(),
            1 => lam.next_down(),
            _ => lam,
        };
        sa.age(lam);
        sb.age(lam_b.min(1.0));
        let v = anchor * (3.0 * (lcg(&mut s) - 0.5));
        let w = 0.5 + 2.0 * lcg(&mut s);
        sa.add(v, w);
        sb.add(v, w);
        if i >= 60 && i % 20 == 0 {
            let shift = 0.03 * (lcg(&mut s) - 0.5);
            let eps = if i % 40 == 0 { 1.5e-16 } else { -1.5e-16 };
            sa.shift(shift);
            sb.shift(shift + eps);
            for (ha, hb) in [(&sa.neg, &sb.neg), (&sa.pos, &sb.pos)] {
                if ha.total > 0.0 && ha.lo == hb.lo && ha.buckets.len() == hb.buckets.len() {
                    let (mut cum_a, mut cum_b) = (0.0, 0.0);
                    for (&wa, &wb) in ha.buckets.iter().zip(&hb.buckets) {
                        let diff = (wa - wb).abs();
                        if diff > 1e-12 * (1.0 + wa.abs()) {
                            stream_exceeded += 1;
                        }
                        stream_worst_bucket = stream_worst_bucket.max(diff / ha.total);
                        cum_a += wa;
                        cum_b += wb;
                        stream_worst_cdf = stream_worst_cdf.max((cum_a - cum_b).abs() / ha.total);
                    }
                }
            }
            for &c in &[-0.08, 0.0, 0.08] {
                for &tau in &[0.2, 0.5, 0.8] {
                    let h = half(per_row, tau);
                    if (share(&sa, c) - tau).abs() <= h + 1e-3 {
                        continue;
                    }
                    let kept = |d: f64| if d.abs() > h { 1.0 } else { 0.0 };
                    let ra = sa.off(c, tau, per_row, kept);
                    let rb = sb.off(c, tau, per_row, kept);
                    stream_reads += 1;
                    stream_worst_read = stream_worst_read.max((ra - rb).abs());
                }
            }
        }
    }
    assert!(
        stream_exceeded > 0,
        "streaming shifts should trigger raw bucket swings past 1e-12*(1+|w|)"
    );
    assert!(
        stream_worst_bucket < 1e-12,
        "stream_worst_bucket={stream_worst_bucket:e}"
    );
    assert!(
        stream_worst_cdf < 1e-12,
        "stream_worst_cdf={stream_worst_cdf:e}"
    );
    assert!(stream_reads >= 20, "stream_reads={stream_reads}");
    assert!(
        stream_worst_read < 1e-14,
        "stream_worst_read={stream_worst_read:e}"
    );
}
