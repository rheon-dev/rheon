use super::super::{Hold, Repeats, TargetSpread, YoungSpreads};
use super::*;

const NONE: Option<f64> = None;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

/// Near-normal draws: twelve uniforms, less six.
fn normal(state: &mut u64) -> f64 {
    (0..12).map(|_| lcg(state)).sum::<f64>() - 6.0
}

/// One target's spread as a tube learns it, and the plain recursion's
/// beside it.
struct Both {
    tube: TargetSpread,
    young: YoungSpreads,
    repeats: Repeats,
    plain: TargetSpread,
}

impl Both {
    fn new() -> Self {
        Self {
            tube: TargetSpread::new(1),
            young: YoungSpreads::default(),
            repeats: Repeats::default(),
            plain: TargetSpread::new(1),
        }
    }

    fn row(&mut self, y: Option<f64>, lam: f64, w: f64) {
        self.tube.learn(
            0,
            y,
            lam,
            w,
            Hold::usual(&mut self.young, &mut self.repeats),
        );
        self.plain.update(0, y, lam, w);
    }

    fn sd(&self) -> f64 {
        self.tube.band(0, 1.0)
    }
}

/// `n*`, the count a normal variance is known to 0.3 at: `1 + 2 / 0.3²`.
const KNOWN: f64 = 209.0 / 9.0;

/// The most a row that is a share `b` of the new weight multiplies the
/// variance by, however far out it is.
fn growth(b: f64) -> f64 {
    growth_at(KNOWN, b)
}

/// [`growth`] at a threshold of square `n`.
fn growth_at(n: f64, b: f64) -> f64 {
    (1.0 - b) * (1.0 + (n * b).max(1.0))
}

/// The accumulator the module docs define, from the raw rows alone: the
/// clamp written out in plain sums, `S = Σ ω (y − m)²` and `W`, with no
/// compensated mean and no share `a` or `b`, from a memory of `free` on: a
/// row at most as far out, squared, as the larger of `W'/w` and [`KNOWN`]
/// variances.
fn capped(rows: impl IntoIterator<Item = (f64, f64)>, free: f64) -> (f64, f64) {
    capped_at(KNOWN, rows, free)
}

/// [`capped`] at a threshold of square `n`.
fn capped_at(n: f64, rows: impl IntoIterator<Item = (f64, f64)>, free: f64) -> (f64, f64) {
    let (mut w, mut m, mut s) = (0.0, 0.0, 0.0);
    for (y, wi) in rows {
        let w1 = w + wi;
        let mut d: f64 = y - m;
        let most = s / w * (w1 / wi).max(n);
        if w >= free && s > 0.0 && d * d > most {
            d = most.sqrt().copysign(d);
        }
        s += wi * w / w1 * d * d;
        m += wi / w1 * d;
        w = w1;
    }
    (m, s / w)
}

/// A clean stream's spread is the plain recursion's to the bit, on every
/// row: at equal and at uneven weights, with and without decay, with null
/// targets and rows of weight 0.
#[test]
fn a_clean_stream_keeps_the_plain_spread_to_the_bit() {
    for (lam, uneven) in [(1.0, false), (0.999, false), (0.97, false), (0.999, true)] {
        for seed in 1..=20u64 {
            let (mut b, mut s) = (Both::new(), seed);
            for i in 0..2_000 {
                let y = (i % 9 != 4).then(|| 50.0 + 3.0 * normal(&mut s));
                let w = match (uneven, i % 13) {
                    (_, 6) => 0.0,
                    (true, _) => 0.5 + lcg(&mut s),
                    _ => 1.0,
                };
                b.row(y, lam, w);
                assert_eq!(b.tube, b.plain, "λ {lam}, seed {seed}, row {i}");
            }
            assert!(b.young.is_empty());
        }
    }
}

/// A wild row once the spread is known at most doubles the sum of squares,
/// however far out it is, where the plain recursion takes it whole.
#[test]
fn a_wild_row_at_most_doubles_a_known_spread() {
    for (at, far, lam) in [
        (25, 1e6, 1.0),
        (100, -1e6, 1.0),
        (1_500, 1e6, 1.0),
        (1_500, 1e200, 1.0),
        (1_500, 1e6, 0.999),
    ] {
        let (mut b, mut s) = (Both::new(), 5);
        for _ in 0..at {
            b.row(Some(normal(&mut s)), lam, 1.0);
        }
        let before = b.tube.var(0);
        b.row(Some(far), lam, 1.0);
        let after = b.tube.var(0);
        let w = b.tube.0[0].n_eff();
        let want = 2.0 * (1.0 - 1.0 / w) * before;
        assert!(
            (after - want).abs() <= 1e-12 * want,
            "{at}: {after}, {want}"
        );
        assert!(b.plain.var(0) > 1e8, "{at}");
        // The mean moves by `√(v/W)`, not by the row's share of the distance.
        assert!(b.tube.0[0].mean(0).abs() < 1.0, "{at}");
    }
}

/// The spread after wild rows is the definition's, written out in sums.
#[test]
fn the_capped_spread_is_its_definition() {
    let (mut b, mut s) = (Both::new(), 11);
    let (mut rows, mut free) = (Vec::new(), f64::INFINITY);
    for i in 0..400 {
        let far = i > 30 && i % 57 == 0;
        let y = normal(&mut s) + if far { 4e3 } else { 0.0 };
        let w = 0.5 + lcg(&mut s);
        rows.push((y, w));
        b.row(Some(y), 1.0, w);
        if b.young.is_empty() {
            free = free.min(b.tube.0[0].n_eff());
            let (m, v) = capped(rows.iter().copied(), free);
            assert!((b.tube.var(0) - v).abs() <= 1e-10 * v, "row {i}");
            assert!((b.tube.0[0].mean(0) - m).abs() <= 1e-10, "row {i}");
        }
    }
    assert!((20.0..30.0).contains(&free), "{free}");
    assert!(b.plain.var(0) > 100.0 * b.tube.var(0));
}

/// Wild rows among the young ones widen the spread until its count settles,
/// and no longer: the rows are then read again from their median outward,
/// the farther twelve each held to those nearer it. The answer is the
/// definition's over the rows sorted by their distance.
#[test]
fn wild_rows_among_the_young_are_read_again_last() {
    for wild in [
        &[0usize][..],
        &[1],
        &[4],
        &[15],
        &[23],
        &[24],
        &[2, 9],
        &[3, 4, 5, 20],
    ] {
        let (mut b, mut s) = (Both::new(), 3);
        let mut ys = Vec::new();
        for i in 0..25 {
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            let y = if wild.contains(&i) {
                side * 1e6
            } else {
                normal(&mut s)
            };
            // The second row, as heavy as the first, starts the rows over.
            if i > 0 {
                ys.push(y);
            }
            b.row(Some(y), 1.0, 1.0);
            assert_eq!(b.young.is_empty(), i == 24, "{wild:?}, row {i}");
        }
        let mut sorted = ys.clone();
        sorted.sort_by(f64::total_cmp);
        let m = 0.5 * (sorted[11] + sorted[12]);
        ys.sort_by(|a, b| (a - m).abs().total_cmp(&(b - m).abs()));
        let (_, v) = capped(ys.into_iter().map(|y| (y, 1.0)), 12.0);
        assert!((b.tube.var(0) - v).abs() <= 1e-10 * v, "{wild:?}");
        assert!(
            b.sd() < 1.3 * 2f64.powf(0.5 * wild.len() as f64),
            "{wild:?}"
        );
        assert!(b.plain.band(0, 1.0) > 1e5);
        // The memory's weight is its own: only the moments were replaced.
        assert_eq!(b.tube.0[0].n_eff(), 25.0);
    }
}

/// Where the rows read again are not less than half the spread, it stays as
/// it was learned: a skewed stream whose clamp binds in the second reading
/// keeps its own variance.
#[test]
fn a_reading_within_a_factor_of_two_moves_nothing() {
    let (mut bound, mut s) = (0, 8);
    for _ in 0..200 {
        let mut b = Both::new();
        let mut rows = Vec::new();
        for i in 0..25 {
            let y = normal(&mut s).exp();
            if i > 0 {
                rows.push(y);
            }
            b.row(Some(y), 1.0, 1.0);
        }
        rows.sort_by(f64::total_cmp);
        let m = 0.5 * (rows[11] + rows[12]);
        rows.sort_by(|a, b| (a - m).abs().total_cmp(&(b - m).abs()));
        let (_, v) = capped(rows.into_iter().map(|y| (y, 1.0)), 12.0);
        if b.plain.var(0) <= 2.0 * v {
            assert_eq!(b.tube, b.plain);
            bound += usize::from(b.plain.var(0) > 1.01 * v);
        } else {
            assert!((b.tube.var(0) - v).abs() <= 1e-10 * v);
        }
    }
    assert!(bound > 20, "{bound} readings bound and were not taken");
}

/// A real change of scale or of level is believed: the spread reaches half
/// of the new one within some tens of rows of memory 1,000, and it is never
/// held where the plain recursion has caught up.
#[test]
fn a_real_change_is_believed() {
    for (scale, level, within) in [(1e6, 0.0, 60), (1.0, 1e6, 60), (30.0, 0.0, 20)] {
        let lam = 0.5f64.powf(1.0 / 200.0);
        let (mut b, mut s) = (Both::new(), 21);
        for _ in 0..1_000 {
            b.row(Some(normal(&mut s)), lam, 1.0);
        }
        for _ in 0..within {
            b.row(Some(level + scale * normal(&mut s)), lam, 1.0);
        }
        let share = b.sd() / b.plain.band(0, 1.0);
        assert!(share > 0.5, "scale {scale}, level {level}: {share}");
    }
}

/// A spread of 0 holds no row to anything: the first value to differ from a
/// target that held one is believed whole, as ever.
#[test]
fn a_target_that_held_one_value_believes_the_next() {
    let mut b = Both::new();
    for _ in 0..500 {
        b.row(Some(7.0), 1.0, 1.0);
    }
    assert_eq!(b.tube.var(0), 0.0);
    b.row(Some(9.0), 1.0, 1.0);
    assert!(b.tube.var(0) > 0.0);
    assert_eq!(b.tube, b.plain);
}

/// After a gap that leaves the memory lighter than one row the spread is
/// young again, and a target that moved in the gap is believed at once; the
/// 24 rows after it are held and dropped as the first ones are, a wild one
/// among them too.
#[test]
fn a_gap_that_empties_the_memory_makes_it_young_again() {
    for wild in [false, true] {
        let (mut b, mut s) = (Both::new(), 31);
        for _ in 0..1_000 {
            b.row(Some(normal(&mut s)), 1.0, 1.0);
        }
        for i in 0..40 {
            let lam = if i == 0 { 1e-9 } else { 1.0 };
            let y = if wild && i == 5 {
                1e9
            } else {
                1e3 + 50.0 * normal(&mut s)
            };
            b.row(Some(y), lam, 1.0);
            assert_eq!(b.young.is_empty(), i >= 23, "row {i}");
            if !wild {
                assert_eq!(b.tube, b.plain, "row {i}");
            }
        }
        assert!((25.0..100.0).contains(&b.sd()), "{wild}: {}", b.sd());
    }
}

/// The rule's edge: a row lighter than the memory is held to it, and one as
/// heavy, to a part in a billion, starts the spread's young rows.
#[test]
fn a_row_that_outweighs_the_memory_starts_the_young_rows() {
    for (w, starts) in [
        (25.0 * (1.0 - 2e-9), false),
        (25.0 * (1.0 - 5e-10), true),
        (25.0, true),
    ] {
        let (mut b, mut s) = (Both::new(), 41);
        for _ in 0..25 {
            b.row(Some(normal(&mut s)), 1.0, 1.0);
        }
        assert!(b.young.is_empty());
        b.row(Some(1e6), 1.0, w);
        assert_eq!(!b.young.is_empty(), starts, "{w}");
        assert_eq!(b.sd() > 1e5, starts, "{w}");
    }
}

/// Null targets and rows of weight 0 age the young rows and are not among
/// them: the spread settles on the 25th row that teaches, whatever is
/// between, and a row of weight 0 at no decay changes nothing at all.
#[test]
fn rows_that_teach_nothing_are_not_young_rows() {
    let (mut b, mut s, mut taught) = (Both::new(), 51, 0);
    while taught < 25 {
        let before = (b.tube.clone(), b.young.clone());
        b.row(Some(1e6), 1.0, 0.0);
        b.row(NONE, 1.0, 1.0);
        b.row(Some(f64::NAN), 1.0, 1.0);
        assert_eq!((b.tube.clone(), b.young.clone()), before);
        b.row(Some(normal(&mut s)), 1.0, 1.0);
        taught += 1;
        assert_eq!(b.young.is_empty(), taught == 25);
    }
    // Decay reaches the rows held through a null as through a row.
    let (mut a, mut c) = (Both::new(), Both::new());
    for y in [1.0, 5.0, 2.0] {
        a.row(Some(y), 1.0, 1.0);
        c.row(Some(y), 1.0, 1.0);
    }
    a.row(NONE, 0.5, 1.0);
    a.row(Some(3.0), 0.5, 1.0);
    c.row(Some(3.0), 0.25, 1.0);
    assert_eq!((a.tube, a.young), (c.tube, c.young));
}

/// A gap that forgets every young row to nothing drops them all.
#[test]
fn young_rows_aged_to_nothing_are_dropped() {
    let mut b = Both::new();
    for y in [1.0, 5.0, 2.0] {
        b.row(Some(y), 1.0, 1.0);
    }
    b.row(NONE, 0.0, 1.0);
    assert!(b.young.is_empty());
    b.row(Some(4.0), 1.0, 1.0);
    b.row(Some(6.0), 1.0, 1.0);
    b.row(Some(5.0), 1.0, 1.0);
    // 6 weighs as much as 4, all the memory, and starts the rows over.
    assert_eq!(b.young.0[0].rows, [(5.0, 1.0), (6.0, 1.0)]);
}

/// A pair whose weight decays to 0 is dropped alone: the rows that still
/// weigh something stay, each at its own weight times the decay.
#[test]
fn a_young_row_aged_to_nothing_leaves_the_others() {
    let rows = vec![(1.0, 2.0), (2.0, 1e-300), (3.0, 4.0), (9.0, 1e-310)];
    let mut y = Young {
        rows,
        q: 20.0,
        left: 1.0,
        ..Young::default()
    };
    let lam = 0.5f64.powi(100);
    assert_eq!((1e-300 * lam, 1e-310 * lam), (0.0, 0.0));
    y.age(lam);
    assert_eq!(y.rows, [(1.0, 2.0 * lam), (3.0, 4.0 * lam)]);
    assert!(y.is_valid());
    assert_eq!(y.left, lam);
}

/// The pairs take their memory once: a start over keeps the room the first
/// row made, and a merge takes back in it the row past the cap.
#[test]
fn the_young_rows_take_their_memory_once() {
    let mut b = Both::new();
    // Weights that keep growing, by a half each: the count stays near 5.
    b.row(Some(0.0), 1.0, 1.0);
    let room = b.young.0[0].rows.capacity();
    assert!(room > HELD_ROWS);
    for i in 1..60 {
        b.row(Some(f64::from(i)), 1.0, 1.5f64.powi(i));
        assert_eq!(b.young.0[0].rows.capacity(), room, "row {i}");
    }
    assert_eq!(b.young.0[0].rows.len(), HELD_ROWS);
}

/// The rows nearest the median give the variance that holds the others from
/// the row at which they have half the weight, that row not among them: of 12
/// clean rows and 6 wild on either side, the 13th is held. Near is near the
/// median, whatever the target's level.
#[test]
fn the_rows_past_half_the_weight_are_held() {
    for level in [0.0, 1_000.0, -1_000.0] {
        let clean = (0..12).map(|i| 0.3 * f64::from(i) - 1.6);
        let wild = (0..6).flat_map(|i| [-1e6 - f64::from(i), 1e6 + 0.5 + f64::from(i)]);
        let mut rows: Vec<(f64, f64)> = clean.chain(wild).map(|y| (level + y, 1.0)).collect();
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        let y = Young {
            rows: rows.clone(),
            ..Young::default()
        };
        let m = median(&rows);
        rows.sort_by(|a, b| (a.0 - m).abs().total_cmp(&(b.0 - m).abs()));
        let (mean, v) = capped(rows, 12.0);
        let read = y.read_outward(24.0, KNOWN.sqrt());
        assert!((read.var(0) - v).abs() <= 1e-10 * v, "{} {v}", read.var(0));
        assert!((read.mean(0) - mean).abs() <= 1e-9, "{mean}");
        assert!(v < 1e5, "{level}: {v}");
    }
}

/// The rows read again take the spread's place where it is over twice their
/// variance: not at twice, and not where they have none, as they have once
/// merges have left one value of them, which says nothing of the target's.
#[test]
fn a_reading_of_half_the_spread_or_of_none_moves_nothing() {
    // `rows` and then (1, 1) read, and a spread learned of `spread`.
    let learned = |rows: &[(f64, f64)], spread: &[(f64, f64)]| {
        let mut kept = EwDiag::new(1);
        spread.iter().for_each(|&(y, w)| kept.update_one(y, 1.0, w));
        let before = kept.var(0);
        // No sum of squares from before, so the row settles the count.
        let mut y = Young {
            rows: rows.to_vec(),
            left: 1.0,
            ..Young::default()
        };
        y.learn(1.0, 1.0, 1.0, false, &mut kept, Some(KNOWN.sqrt()));
        assert!(y.is_empty());
        (before, kept.var(0))
    };
    // Half the weight at −1 and half at 1: a variance of 1.
    let halves = [(-1.0, 512.0), (1.0, 511.0)];
    let twice = [(-2.0, 1.0), (2.0, 1.0), (0.0, 2.0)];
    assert_eq!(learned(&halves, &twice), (2.0, 2.0));
    let more = [(-2.0, 1.0), (2.0, 1.0), (0.0, 1.9)];
    let (before, after) = learned(&halves, &more);
    assert!(before > 2.0 && after == 1.0, "{before} {after}");
    assert_eq!(learned(&[(1.0, 1023.0)], &twice), (2.0, 2.0));
}

/// The middle row of an odd number at equal weights is the median itself,
/// whatever the distance of the row before it: a line from a far row to it
/// would keep none of its digits.
#[test]
fn a_row_at_half_the_weight_is_the_median_itself() {
    assert_eq!(median(&[(-1e18, 1.0), (1.0, 1.0), (2.0, 1.0)]), 1.0);
    assert_eq!(median(&[(-1e18, 1.0), (0.25, 2.0), (1e18, 1.0)]), 0.25);
    assert_eq!(median(&[(1.0, 1.0), (2.0, 1.0)]), 1.5);
}

/// Under a half-life whose count ends short of the condition the spread
/// settles on the row that fills the pairs, the 25th, as it does without
/// decay; on the 46th at 8.5 rows, where the count ends just past it; and a
/// few rows later near a half-life of one, where the memory takes that many
/// rows to outweigh the next: from `n` with `λⁿ < (2λ − 1)/λ`. The band a
/// wild row among them stood wide of is the clean rows' from there.
#[test]
fn a_count_that_ends_short_settles_when_the_pairs_are_full() {
    for (half_life, last) in [
        (1.01, 30),
        (1.1, 27),
        (1.2, 26),
        (1.44, 26),
        (1.45, 25),
        (3.0, 25),
        (5.0, 25),
        (8.0, 25),
        (8.5, 46),
    ] {
        let lam = 0.5f64.powf(1.0 / half_life);
        for wild in [None, Some(2), Some(15), Some(20)] {
            let (mut b, mut s) = (Both::new(), 61);
            // The rows before the one the pairs last started over from.
            let before = if half_life < 8.5 { last - 24 } else { 1 };
            for i in 1..=100usize {
                let y = if wild == Some(i) { 1e6 } else { normal(&mut s) };
                b.row(Some(y), lam, 1.0);
                assert_eq!(b.young.is_empty(), i >= last, "{half_life}, {i}");
                if let Some(held) = b.young.0.first() {
                    let n = i.saturating_sub(before).max(1);
                    assert!(held.is_valid(), "{half_life}, {i}");
                    assert_eq!(held.rows.len(), HELD_ROWS.min(n), "{half_life}, {i}");
                    assert_eq!(b.tube, b.plain, "{half_life}, {i}");
                }
            }
            assert!(b.sd() < 4.0, "{half_life}, {wild:?}: {}", b.sd());
        }
    }
}

/// Past its 24th row a spread follows one rule at a short half-life, whether
/// its memory began with the young rows' second reading or as the plain
/// recursion's: a wild row counts for what `n*` rows of its weight would in
/// both, and both forget it alike.
#[test]
fn a_short_half_life_holds_a_wild_row_however_its_memory_began() {
    for half_life in [1.1, 1.4, 1.5, 3.0, 5.0, 8.0] {
        let lam = 0.5f64.powf(1.0 / half_life);
        let (mut read, mut plain, mut s) = (Both::new(), Both::new(), 62);
        for i in 0..1_000 {
            if i == 200 {
                plain.tube = plain.plain.clone();
                plain.young = YoungSpreads::default();
            }
            let y = if i == 250 { 1e6 } else { normal(&mut s) };
            let before = [read.tube.var(0), plain.tube.var(0)];
            read.row(Some(y), lam, 1.0);
            plain.row(Some(y), lam, 1.0);
            let after = [read.tube.var(0), plain.tube.var(0)];
            if i == 250 {
                for (a, b) in after.iter().zip(before) {
                    let want = growth(1.0 - lam) * b;
                    assert!((a - want).abs() <= 1e-9 * want, "{half_life}: {a} {b}");
                }
                assert!(read.plain.var(0) > 1e10);
            }
            // The clamp holds a clean row now and then over so few, so the
            // plain memory differs from the held one until it is forgotten.
            if i >= 250 + 50 * half_life as usize {
                let gap = (after[0] - after[1]).abs();
                assert!(gap <= 1e-6 * after[0], "{half_life}, row {i}: {after:?}");
            }
        }
    }
}

/// The clamp's two sides, on rows that come just inside and just outside it:
/// `√n*` standard deviations where the memory holds fewer than `n*` rows of
/// the row's weight, at every half-life above one, and `√(W'/w)` past that.
#[test]
fn the_clamp_stands_no_nearer_than_a_known_spread_needs() {
    for (half_life, by_memory) in [
        (1.001, false),
        (1.5, false),
        (3.0, false),
        (10.0, false),
        (15.5, false),
        (16.0, true),
        (30.0, true),
        (f64::INFINITY, true),
    ] {
        let lam = 0.5f64.powf(1.0 / half_life);
        let (mut b, mut s) = (Both::new(), 62);
        for _ in 0..400 {
            b.row(Some(normal(&mut s)), lam, 1.0);
        }
        assert!(b.young.is_empty(), "{half_life}");
        let (w, v, m) = (b.tube.0[0].n_eff(), b.tube.var(0), b.tube.0[0].mean(0));
        let w1 = lam * w + 1.0;
        assert_eq!(w1 > KNOWN, by_memory, "{half_life}: {w1}");
        let at = (v * w1.max(KNOWN)).sqrt();
        for (d, held) in [(at * (1.0 - 1e-9), false), (at * (1.0 + 1e-6), true)] {
            let (mut tube, mut whole) = (b.tube.clone(), b.tube.clone());
            tube.learn(
                0,
                Some(m + d),
                lam,
                1.0,
                Hold::usual(&mut YoungSpreads::default(), &mut Repeats::default()),
            );
            whole.update(0, Some(m + d), lam, 1.0);
            assert_eq!(tube != whole, held, "{half_life}: {d}");
            let (got, most) = (tube.var(0), growth(1.0 / w1) * v);
            assert!(
                (got - most).abs() <= 1e-5 * most,
                "{half_life}: {got} {most}"
            );
        }
    }
}

/// The least distance is the threshold's: `t` standard deviations while that is
/// past `√(W'/w)`, on rows just inside and just outside it, and none at `inf`.
#[test]
fn the_clamp_stands_where_the_threshold_puts_it() {
    for half_life in [1.5, 10.0, 100.0, f64::INFINITY] {
        let lam = 0.5f64.powf(1.0 / half_life);
        let (mut b, mut s) = (Both::new(), 62);
        for _ in 0..400 {
            b.row(Some(normal(&mut s)), lam, 1.0);
        }
        let (w, v, m) = (b.tube.0[0].n_eff(), b.tube.var(0), b.tube.0[0].mean(0));
        let w1 = lam * w + 1.0;
        let learn = |y: f64, threshold: f64| {
            let (mut tube, mut whole) = (b.tube.clone(), b.tube.clone());
            let (young, repeats) = (&mut b.young.clone(), &mut b.repeats.clone());
            let hold = Hold {
                threshold,
                young,
                repeats,
            };
            tube.learn(0, Some(y), lam, 1.0, hold);
            whole.update(0, Some(y), lam, 1.0);
            (tube != whole, tube.var(0))
        };
        for t in [0.5, 1.0, 4.0, 6.3, 10.0, 30.0] {
            let at = (v * w1.max(t * t)).sqrt();
            let most = growth_at(t * t, 1.0 / w1) * v;
            for (d, held) in [(at * (1.0 - 1e-9), false), (at * (1.0 + 1e-6), true)] {
                for side in [1.0, -1.0] {
                    let (got, var) = learn(m + side * d, t);
                    assert_eq!(got, held, "{half_life}, {t}: {d}");
                    assert!((var - most).abs() <= 1e-5 * most, "{half_life}, {t}");
                }
            }
        }
        for far in [1e3, 1e100] {
            assert!(!learn(far, f64::INFINITY).0 && learn(far, 30.0).0);
        }
    }
}

/// The young rows are read again at the threshold: the wild one among them
/// comes last, and is held to `t` of the standard deviations before it. At
/// `inf` nothing is read, nothing is kept, and the spread is the plain one to
/// the bit, over nulls, rows of weight 0 and heavy ones.
#[test]
fn the_young_rows_are_read_again_at_the_threshold() {
    let fed = |threshold: f64, rows: &[(Option<f64>, f64)]| {
        let (mut tube, mut plain) = (TargetSpread::new(1), TargetSpread::new(1));
        let (mut young, mut repeats) = (YoungSpreads::default(), Repeats::default());
        for &(y, w) in rows {
            let hold = Hold {
                threshold,
                young: &mut young,
                repeats: &mut repeats,
            };
            tube.learn(0, y, 1.0, w, hold);
            plain.update(0, y, 1.0, w);
        }
        (tube, plain, young.is_empty(), repeats.is_empty())
    };
    let mut s = 3;
    let mut rows: Vec<_> = (0..25).map(|_| (Some(normal(&mut s)), 1.0)).collect();
    rows[7].0 = Some(1e6);
    // The second row, as heavy as the first, starts the rows over.
    let mut ys: Vec<f64> = rows[1..].iter().map(|r| r.0.unwrap()).collect();
    ys.sort_by(f64::total_cmp);
    let m = 0.5 * (ys[11] + ys[12]);
    ys.sort_by(|a, b| (a - m).abs().total_cmp(&(b - m).abs()));
    let mut last = 0.0;
    for t in [1.0, 5.0, 10.0, 100.0] {
        let (tube, _, young, _) = fed(t, &rows);
        let (_, v) = capped_at(t * t, ys.iter().map(|&y| (y, 1.0)), 12.0);
        assert!(young && (tube.var(0) - v).abs() <= 1e-10 * v, "{t}");
        assert!(v > last, "{t}");
        last = v;
    }
    for i in 0..200 {
        let y = (i % 9 != 4).then(|| if i % 5 < 3 { 2.0 } else { normal(&mut s) });
        let w = [1.0, 0.0, 0.5, 300.0][usize::from(i % 13 == 6) + 2 * usize::from(i % 31 == 9)];
        rows.push((y, w));
    }
    let (tube, plain, young, repeats) = fed(f64::INFINITY, &rows);
    assert!(tube == plain && young && repeats);
}

/// On a clean stream the spread is the plain one in the median at every
/// half-life above a row, and on these normal draws fewer than one row in `n*`
/// is held. No law says so of a spread over a few rows, which is rough itself:
/// over heavier tails it is a little more just above a half-life of a row.
#[test]
fn a_short_half_life_leaves_a_clean_spread_alone() {
    for half_life in [1.0f64.next_up(), 1.02, 1.5, 3.0, 8.0] {
        let lam = 0.5f64.powf(1.0 / half_life);
        let (mut ratios, mut held, mut s) = (Vec::new(), 0, 62);
        let mut b = Both::new();
        for i in 0..20_000 {
            let y = normal(&mut s);
            let mut whole = b.tube.clone();
            whole.update(0, Some(y), lam, 1.0);
            b.row(Some(y), lam, 1.0);
            if i >= 100 {
                held += usize::from(b.tube != whole);
                ratios.push(b.sd() / b.plain.band(0, 1.0));
            }
        }
        ratios.sort_by(f64::total_cmp);
        assert!(held < 20_000 / 23, "{half_life}: {held}");
        let (low, middle) = (ratios[ratios.len() / 20], ratios[ratios.len() / 2]);
        assert!(middle > 0.999 && low > 0.8, "{half_life}: {low} {middle}");
    }
}

/// Stamps a step apart that were added up from 0, and so drift from it by
/// their rounding, give a half-life of one step the answer whole numbers do:
/// every row outweighs the memory. Without the tie's width some of them would
/// not. Stamps of the size of epoch seconds can drift by more than that width.
#[test]
fn a_half_life_of_one_step_is_one_for_stamps_added_up_from_0() {
    for step in [0.1f64, 1.0 / 3.0, 0.7, 1.0] {
        let decay = crate::Decay::Halflife(step);
        let (mut b, mut s, mut t, mut past) = (Both::new(), 65, 0.0f64, 0);
        for i in 0..2_000 {
            let lam = decay.factor((t + step) - t);
            t += step;
            past += usize::from(lam * b.tube.0[0].n_eff() > 1.0);
            b.row(Some(normal(&mut s)), lam, 1.0);
            assert_eq!(b.young.0[0].rows.len(), 1, "{step}, row {i}");
            assert_eq!(b.tube, b.plain, "{step}, row {i}");
        }
        assert_eq!(past > 0, step < 1.0, "{step}: {past} past the tie");
    }
}

/// What the clamp does not cover: a target that is nearly at one value on most
/// of its rows and never exactly at it, so that no row repeats. Each of
/// those takes the variance down by the decay, and a row off the value brings
/// back too little, so the spread falls towards 0 and the band with it. Half of
/// the rows off it, it follows.
#[test]
fn a_target_mostly_near_one_value_and_never_at_it_loses_its_spread() {
    let ratio = |half_life: f64, off: f64| {
        let (mut b, mut s, mut ratios) = (Both::new(), 68, Vec::new());
        for i in 0..6_000 {
            let y = normal(&mut s);
            let y = if lcg(&mut s) < off { y } else { 1e-9 * y };
            b.row(Some(y), 0.5f64.powf(1.0 / half_life), 1.0);
            if i >= 1_000 {
                ratios.push(b.sd() / b.plain.band(0, 1.0));
            }
        }
        ratios.sort_by(f64::total_cmp);
        ratios[ratios.len() / 2]
    };
    assert!(ratio(5.0, 0.05) < 1e-6);
    assert!(ratio(10.0, 0.02) < 1e-6);
    assert!(ratio(30.0, 0.5) > 0.9);
}

/// Weights that grow without end and no decay leave the count at a few rows
/// for good: the spread stays young, and the pairs stay at 24.
#[test]
fn weights_that_keep_growing_stay_young_and_bounded() {
    let (mut b, mut s, mut w) = (Both::new(), 63, 1.0);
    for i in 0..300 {
        b.row(Some(normal(&mut s)), 1.0, w);
        w *= 1.5;
        let held = &b.young.0[0];
        // The second row outweighs the first, and no later one the memory.
        assert!(held.is_valid() && held.rows.len() == HELD_ROWS.min(i.max(1)));
        assert_eq!(b.tube, b.plain, "row {i}");
    }
}

/// A row that outweighs the memory starts the pairs over: after a gap the 24
/// rows are counted from it, at a short half-life as without decay, and the
/// rows before the gap hold no place among them.
#[test]
fn a_gap_among_the_young_starts_them_over() {
    for half_life in [f64::INFINITY, 1_000.0, 5.0] {
        for gap in [1e-6, 1e-300, 0.0] {
            let (mut b, mut s) = (Both::new(), 64);
            // The row after the gap's outweighs it too, but for what the gap
            // left of the memory.
            let from = if half_life.is_infinite() && gap == 1e-6 {
                15
            } else {
                16
            };
            for i in 0..60usize {
                let lam = if i == 15 {
                    gap
                } else {
                    0.5f64.powf(1.0 / half_life)
                };
                b.row(Some(normal(&mut s)), lam, 1.0);
                if let Some(held) = b.young.0.first() {
                    let n = if i < 15 {
                        i
                    } else {
                        (i + 1).saturating_sub(from)
                    };
                    assert_eq!(held.rows.len(), n.max(1), "{half_life} {gap} {i}");
                }
                assert_eq!(b.young.is_empty(), i >= from + 23, "{half_life} {gap} {i}");
            }
        }
    }
}

/// At a half-life of a row or less every row outweighs all before it, so the
/// pairs start over on each and the spread is the plain one for good. At one
/// row exactly the memory comes to the next row's weight, rounded, from the
/// 53rd row on, and no row is held then either, at any weight; at one a
/// little longer the rows fill and settle.
#[test]
fn a_half_life_of_a_row_never_fills_the_pairs() {
    for (half_life, held) in [(0.5, true), (1.0, true), (1.001, false), (1.1, false)] {
        for w in [1.0, 0.1, 3.0, 1e-90, 7e50] {
            let (mut b, mut s) = (Both::new(), 65);
            for i in 0..400 {
                b.row(Some(normal(&mut s)), 0.5f64.powf(1.0 / half_life), w);
                if held {
                    assert_eq!(b.young.0[0].rows.len(), 1, "{half_life} {w} {i}");
                    assert_eq!(b.tube, b.plain, "{half_life} {w} {i}");
                }
            }
            assert_eq!(!b.young.is_empty(), held, "{half_life} {w}");
        }
    }
}

/// Heavy rows that recur do not keep the spread young: each outweighs the
/// rows since the last, and not the memory. The spread settles whichever
/// comes first, and a wild light row then at most doubles the sum of squares.
#[test]
fn recurring_heavy_rows_settle_the_spread() {
    for (half_life, every, heavy) in [
        (30.0, 2, 100.0),
        (30.0, 5, 60.0),
        (30.0, 10, 60.0),
        (30.0, 20, 60.0),
        (5.0, 2, 10.0),
    ] {
        let lam = 0.5f64.powf(1.0 / half_life);
        for first in 0..every {
            let (mut b, mut s, mut settled) = (Both::new(), 66, None);
            for i in 0..400 {
                let w = if i % every == first { heavy } else { 1.0 };
                let wild = i >= 300 && i % every == (first + 1) % every && b.plain.var(0) < 1e3;
                let before = b.tube.var(0);
                b.row(Some(if wild { 1e6 } else { normal(&mut s) }), lam, w);
                if b.young.is_empty() {
                    settled.get_or_insert(i);
                }
                if wild {
                    assert!(b.tube.var(0) <= 2.0 * before, "{half_life} {every} {first}");
                    assert!(b.plain.var(0) > 1e6);
                }
            }
            assert!(
                settled.is_some_and(|i| i < 80),
                "{half_life} {every} {first}: {settled:?}"
            );
            assert!(
                b.young.is_empty() && b.sd() < 3.0,
                "{half_life} {every} {first}"
            );
        }
    }
}

/// A wild row heavy enough to be believed whole stands wide until the rows
/// after it outweigh it, and no longer: full as the pairs are, they are not
/// read from a median it is itself.
#[test]
fn a_wild_row_that_outweighs_the_memory_is_read_again_once_it_is_outweighed() {
    for (half_life, at, heavy, within) in [
        (30.0, 10, 40.0, 80),
        (30.0, 300, 100.0, 120),
        (100.0, 300, 150.0, 250),
        (5.0, 300, 40.0, 40),
    ] {
        let lam = 0.5f64.powf(1.0 / half_life);
        let (mut b, mut s) = (Both::new(), 67);
        for i in 0..at + within {
            let (y, w) = if i == at {
                (1e6, heavy)
            } else {
                (normal(&mut s), 1.0)
            };
            b.row(Some(y), lam, w);
            if i == at {
                assert!(b.sd() > 1e4, "{half_life} {at}");
            }
            if let Some(held) = b.young.0.first() {
                assert!(held.is_valid());
            }
        }
        assert!(b.young.is_empty(), "{half_life} {at}");
        assert!(b.sd() < 4.0, "{half_life} {at}: {}", b.sd());
    }
}

/// The edge of that: pairs full at a count that has ended are read where
/// every one is under half their weight, and not where one is half of it.
#[test]
fn full_pairs_are_read_once_none_has_half_the_weight() {
    for (w, reads) in [(23.0f64.next_down(), true), (23.0, false), (24.0, false)] {
        let mut y = Young {
            rows: (0..23).map(|i| (f64::from(i), 1.0)).collect(),
            left: 1e-3,
            ..Young::default()
        };
        y.rows.push((1e6, w));
        let held = y.weight();
        y.q = 23.0 + w * w;
        assert_eq!(
            y.is_all_there_is(held * held / y.q, held, 1.0),
            reads,
            "{w}"
        );
        // Nor with a place free, nor with no decay yet to end the count.
        y.left = 1.0;
        assert!(!y.is_all_there_is(4.0, held, 1.0));
        y.left = 1e-3;
        y.rows.remove(0);
        assert!(!y.is_all_there_is(4.0, held, 1.0));
    }
}

/// Past 24 rows the lightest goes to its nearer neighbour: under a half-life
/// of 10 rows, where 29 is the most Kish's count reaches, the pairs merge
/// before it settles and a wild row's weight stays its own.
#[test]
fn the_lightest_pair_goes_to_its_nearer_neighbour() {
    let mut y = Young {
        rows: vec![(0.0, 2.0), (1.0, 1.0), (3.0, 2.0), (1e6, 1.0)],
        ..Young::default()
    };
    y.merge_lightest();
    assert_eq!(y.rows, [(0.0, 3.0), (3.0, 2.0), (1e6, 1.0)]);
    y.merge_lightest();
    assert_eq!(y.rows, [(0.0, 3.0), (3.0, 3.0)]);
    y.rows = vec![(0.0, 1.0), (1.0, 2.0)];
    y.merge_lightest();
    assert_eq!(y.rows, [(1.0, 3.0)]);
    y.rows = vec![(0.0, 2.0), (1.0, 1.0), (1.5, 2.0)];
    y.merge_lightest();
    assert_eq!(y.rows, [(0.0, 2.0), (1.5, 3.0)]);
    // Near is by distance, whatever the target's level.
    for level in [100.0, -100.0] {
        y.rows = vec![(level, 2.0), (level + 1.0, 1.0), (level + 3.0, 2.0)];
        y.merge_lightest();
        assert_eq!(y.rows, [(level, 3.0), (level + 3.0, 2.0)]);
        y.rows = vec![(level, 2.0), (level + 2.0, 1.0), (level + 3.0, 2.0)];
        y.merge_lightest();
        assert_eq!(y.rows, [(level, 2.0), (level + 3.0, 3.0)]);
    }
    // As near to either: the one below.
    y.rows = vec![(0.0, 2.0), (1.0, 1.0), (2.0, 2.0)];
    y.merge_lightest();
    assert_eq!(y.rows, [(0.0, 3.0), (2.0, 2.0)]);

    let lam = 0.5f64.powf(0.1);
    let (mut b, mut s, mut rows) = (Both::new(), 71, 0);
    loop {
        b.row(Some(if rows == 6 { 1e6 } else { normal(&mut s) }), lam, 1.0);
        rows += 1;
        if b.young.is_empty() {
            break;
        }
    }
    // `(1 − λⁿ)(1 + λ) / ((1 + λⁿ)(1 − λ))` first passes 23.2 at `n = 33`,
    // and the second row started the rows over.
    assert_eq!(rows, 34);
    assert!(b.sd() < 3.0, "{}", b.sd());
}

/// The spread is free of the target's level and sign, and scales with its
/// unit and not with the weights' own: with wild rows young and old.
#[test]
fn the_capped_spread_is_equivariant() {
    let run = |shift: f64, scale: f64, unit: f64| {
        let (mut b, mut s, mut out) = (Both::new(), 81, Vec::new());
        for i in 0..300 {
            let far = if i == 7 || i == 150 { 1e4 } else { 0.0 };
            b.row(Some(shift + scale * (normal(&mut s) + far)), 0.999, unit);
            out.push(b.sd() / scale.abs());
        }
        out
    };
    let want = run(0.0, 1.0, 1.0);
    for (shift, scale, unit) in [
        (1e4, 1.0, 1.0),
        (0.0, -1.0, 1.0),
        (0.0, 1e-9, 1.0),
        (0.0, 1e9, 1.0),
        (0.0, 1.0, 1e-90),
        (0.0, 1.0, 1e90),
    ] {
        for (i, (a, b)) in run(shift, scale, unit).iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-9 * b,
                "{shift} {scale} {unit}, row {i}: {a} {b}"
            );
        }
    }
}

/// Weights far apart, a log-normal draw of standard deviation 3 under a
/// half-life of 30, whose count ends at some 3 rows: the heaviest rows are
/// near the whole memory, and the spread is the plain one in the median, and
/// never wider by more than the mean's own move. Measured over 400 paired
/// streams, normal and lognormal noise at weights of spread 1, 2 and 3: the
/// error of `pa` and `sgd` at rows 100, 500 and 1,000 was 0.996 to 1.002 times
/// that of the plain spread.
#[test]
fn uneven_weights_keep_a_usable_spread() {
    let lam = 0.5f64.powf(1.0 / 30.0);
    let (mut ratios, mut s) = (Vec::new(), 91);
    for _ in 0..20 {
        let mut b = Both::new();
        for i in 0..2_000 {
            let w = (3.0 * normal(&mut s)).exp();
            b.row(Some(normal(&mut s)), lam, w);
            if i > 100 {
                ratios.push(b.sd() / b.plain.band(0, 1.0));
            }
        }
    }
    ratios.sort_by(f64::total_cmp);
    let at = |q: f64| ratios[(q * (ratios.len() - 1) as f64) as usize];
    assert!(at(0.5) > 0.99, "{}", at(0.5));
    assert!(at(0.01) > 0.1, "{}", at(0.01));
    assert!(at(0.99) < 1.5, "{}", at(0.99));
}

/// Values at the ends of the doubles neither panic nor draw a band that is
/// not a number, and spoil no spread the plain recursion keeps.
#[test]
fn values_at_the_ends_of_the_doubles_draw_a_finite_band() {
    for first in [1e160, f64::MAX] {
        let mut b = Both::new();
        for i in 0..60 {
            let y = match i % 3 {
                0 => first,
                1 => -first,
                _ => i as f64,
            };
            b.row(Some(y), 1.0, 1.0);
            assert!(
                !b.tube.var(0).is_nan() || b.plain.var(0).is_nan(),
                "{first}, row {i}"
            );
            assert!(b.sd().is_finite());
        }
    }
    let (mut b, mut s) = (Both::new(), 101);
    for _ in 0..100 {
        b.row(Some(normal(&mut s)), 1.0, 1.0);
    }
    for y in [f64::MAX, -f64::MAX, f64::MIN_POSITIVE] {
        b.row(Some(y), 1.0, 1.0);
    }
    assert!((1.0..4.0).contains(&b.sd()), "{}", b.sd());
}

/// A count is needed of the rows held alone: `Σω²` keeps its digits where
/// the squares leave the doubles, with a power of two of its own.
#[test]
fn weights_whose_squares_underflow_settle_as_others_do() {
    let (mut b, mut s) = (Both::new(), 111);
    for i in 0..25 {
        b.row(
            Some(if i == 3 { 1e6 } else { normal(&mut s) }),
            1.0,
            1e-100 * 1e-90,
        );
        assert_eq!(b.young.is_empty(), i == 24);
        if i < 24 {
            assert!(b.young.0[0].q_scale != 0 && b.young.fits(1));
        }
    }
    assert!(b.sd() < 3.0);
}

/// Two targets are young on their own: one that comes late holds its rows
/// while the other's spread is known, and none are held once both are.
#[test]
fn each_target_is_young_on_its_own() {
    let mut tube = TargetSpread::new(2);
    let mut young = YoungSpreads::default();
    let mut repeats = Repeats::default();
    let mut s = 121;
    for i in 0..100 {
        let late = (i >= 40).then(|| normal(&mut s));
        let early = if i == 50 { 1e6 } else { normal(&mut s) };
        tube.learn(
            0,
            Some(early),
            1.0,
            1.0,
            Hold::usual(&mut young, &mut repeats),
        );
        tube.learn(1, late, 1.0, 1.0, Hold::usual(&mut young, &mut repeats));
        let held = i < 24 || (40..64).contains(&i);
        assert_eq!(!young.is_empty(), held, "row {i}");
        assert!(young.fits(2) && (young.is_empty() || !young.fits(1)));
    }
    assert!(tube.band(0, 1.0) < 2.0 && tube.band(1, 1.0) < 2.0);
}

/// What a state may hold: each fault below is one no stream writes.
#[test]
fn a_damaged_set_of_young_rows_is_refused() {
    let good = Young {
        rows: vec![(1.0, 1.0), (2.0, 0.5)],
        q: 1.25,
        q_scale: 0,
        left: 0.5,
    };
    let fits = |y: Young| YoungSpreads(vec![y]).fits(1);
    assert!(fits(good.clone()));
    assert!(YoungSpreads::default().fits(1) && YoungSpreads::default().fits(0));
    assert!(!fits(Young::default()), "written with none held");
    assert!(!YoungSpreads(vec![good.clone()]).fits(2));
    let bad = |f: &dyn Fn(&mut Young)| {
        let mut y = good.clone();
        f(&mut y);
        !fits(y)
    };
    assert!(bad(&|y| y.rows.reverse()));
    assert!(bad(&|y| y.rows[0].0 = f64::NAN));
    assert!(bad(&|y| y.rows[1].0 = f64::INFINITY));
    assert!(bad(&|y| y.rows[0].1 = 0.0));
    assert!(bad(&|y| y.rows[0].1 = f64::INFINITY));
    assert!(bad(&|y| y.rows = vec![(1.0, 1.0); HELD_ROWS + 1]));
    assert!(!bad(&|y| y.rows = vec![(1.0, 1.0); HELD_ROWS]));
    assert!(bad(&|y| y.q = 0.0));
    assert!(bad(&|y| y.q = f64::NAN));
    assert!(bad(&|y| y.q = f64::INFINITY));
    assert!(bad(&|y| y.q_scale = 5_000));
    assert!(bad(&|y| y.left = -0.1));
    assert!(bad(&|y| y.left = 1.1));
    assert!(bad(&|y| y.left = f64::NAN));
    // One target's rows with a sum and none held, beside a good one.
    let empty = Young {
        q: 1.0,
        ..Young::default()
    };
    assert!(!YoungSpreads(vec![good.clone(), empty]).fits(2));
    assert!(YoungSpreads(vec![good, Young::default()]).fits(2));
}

/// The bytes yet to come and the bytes held are never less, together, than
/// what a row later holds, from before the first row to the last young one,
/// and none are due after it.
#[test]
fn the_young_rows_bytes_are_counted_ahead() {
    let (mut b, mut s) = (Both::new(), 131);
    let name = crate::encoded_len::encoded_len_bound("young_spread");
    let ahead = b.tube.unheld_young_bytes(&b.young, "young_spread");
    let most = ahead - name;
    assert!(most >= (HELD_ROWS * 2 * 9) as u64, "{ahead}");
    assert_eq!(b.young.held_bytes(), 0);
    for i in 0..25 {
        b.row(Some(normal(&mut s)), 1.0, 1.0);
        let due = b.tube.unheld_young_bytes(&b.young, "young_spread");
        let held = b.young.held_bytes();
        if i < 24 {
            assert_eq!(due + held, most, "row {i}");
            assert!(held > 0);
        } else {
            assert_eq!((due, held), (0, 0));
        }
    }
}
