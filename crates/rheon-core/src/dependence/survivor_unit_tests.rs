//! The pieces of `mi.rs` and `ranks.rs` against their definitions: the bin
//! tables, the window rings and the warm-up hold, their byte counts and the
//! shapes a saved state is refused for, and the rank measures' arithmetic.

use super::mi::{BinRing, MiHold, MiScratch, MiTables, NO_BIN, check_edges, mi_from_slice};
use super::ranks::{
    KendallCounters, RankScratch, SPLIT_ROWS, ValueRing, kendall_slice, spearman_and_xi_from_sample,
};
use super::*;
use crate::WindowClosed;

const STAMP: u64 = std::mem::size_of::<Stamp>() as u64;

/// Named ways to break a value of `T`.
type Changes<T, const N: usize> = [(&'static str, fn(&mut T)); N];

fn at(v: f64) -> Stamp {
    Stamp::from(v)
}

/// Edges for two features and three targets, every side with its own count.
fn edges() -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let x = vec![vec![0.0], vec![-1.0, 0.0, 1.0]];
    let y = vec![vec![0.5, 1.5], vec![0.0], vec![-0.5, 0.0, 0.5, 1.0]];
    (x, y)
}

/// Rows of bins that reach every bin of every column, with one missing each
/// of a feature and a target, and weights of their own.
fn binned() -> Vec<([u16; 2], [u16; 3], f64)> {
    (0..40usize)
        .map(|i| {
            let x = [(i % 2) as u16, ((i / 2) % 4) as u16];
            let mut y = [((i / 3) % 3) as u16, ((i / 5) % 2) as u16, (i % 5) as u16];
            let mut x = x;
            if i % 11 == 7 {
                x[0] = NO_BIN;
            }
            if i % 13 == 9 {
                y[2] = NO_BIN;
            }
            (x, y, [1.0, 2.0, 0.5][i % 3])
        })
        .collect()
}

/// The cells of pair `(j, t)` over `rows`, by definition.
fn cells(rows: &[([u16; 2], [u16; 3], f64)], j: usize, t: usize) -> Vec<f64> {
    let (xe, ye) = edges();
    let (bx, by) = (xe[j].len() + 1, ye[t].len() + 1);
    let mut c = vec![0.0; bx * by];
    for &(x, y, w) in rows {
        if x[j] != NO_BIN && y[t] != NO_BIN {
            c[x[j] as usize * by + y[t] as usize] += w;
        }
    }
    c
}

fn filled(windowed: bool, rows: &[([u16; 2], [u16; 3], f64)]) -> MiTables {
    let (xe, ye) = edges();
    let mut mt = MiTables::new(xe, ye, windowed);
    for (x, y, w) in rows {
        mt.add_binned(x, y, *w);
    }
    mt
}

fn pair_cells(mt: &MiTables, j: usize, t: usize) -> &[f64] {
    let p = j * 3 + t;
    &mt.weights[mt.pair_off[p]..mt.pair_off[p + 1]]
}

fn read(mt: &MiTables, j: usize, t: usize) -> (f64, f64) {
    mt.read_pair(j, t, Some(30.0), &mut Vec::new(), &mut Vec::new())
}

fn same(a: (f64, f64), b: (f64, f64)) -> bool {
    a.0.to_bits() == b.0.to_bits() && a.1.to_bits() == b.1.to_bits()
}

// ------------------------------------------------------------------ edges

/// Every valid bin index lies below the sentinel, and a list holds at most
/// one edge fewer than that many bins.
#[test]
fn a_column_holds_at_most_the_bins_a_u16_can_name() {
    assert_eq!(DEPENDENCE_MAX_BINS, 65_534);
    assert!(DEPENDENCE_MAX_BINS < DEPENDENCE_NO_BIN as usize);
    let list = |n: usize| vec![(0..n).map(|i| i as f64).collect::<Vec<_>>()];
    let check = |e: &[Vec<f64>]| check_edges("feature", "bin_edges", 1, e);
    check(&list(DEPENDENCE_MAX_BINS - 1)).unwrap();
    assert!(check(&list(DEPENDENCE_MAX_BINS)).is_err());
    assert!(check(&[vec![0.0, f64::NAN]]).is_err());
    assert!(check(&[vec![f64::INFINITY]]).is_err());
    assert!(check(&[vec![1.0, 1.0]]).is_err());
}

// ------------------------------------------------------------- MI's reading

fn mi(table: &[f64], bx: usize, by: usize, n_e: Option<f64>) -> (f64, f64) {
    mi_from_slice(table, bx, by, n_e, &mut Vec::new(), &mut Vec::new())
}

/// A ratio of shares that underflows to 0 is read by the logs of its parts:
/// a cell of the smallest weight adds its (tiny) share and leaves the rest.
#[test]
fn a_cell_too_small_for_its_ratio_leaves_the_others_read() {
    let tiny = f64::from_bits(1);
    let table = [1e10, tiny, 0.0, 1.0];
    let got = mi(&table, 2, 2, None).0;
    let without = mi(&[1e10, 0.0, 0.0, 1.0], 2, 2, None).0;
    assert!(without > 0.0);
    assert!((got - without).abs() <= 1e-12 * without, "{got} {without}");
}

/// A ratio that overflows is read by the logs of its parts too: a lone cell
/// of weight `w` beside a table that reads 0 is `w ln(n / w) / n`.
#[test]
fn a_cell_whose_ratio_overflows_adds_its_own_term() {
    let w = 1e-310;
    #[rustfmt::skip]
    let table = [
        1.0, 1.0, 0.0,
        1.0, 1.0, 0.0,
        0.0, 0.0, w,
    ];
    let got = mi(&table, 3, 3, None).0;
    let want = w * (4f64.ln() - w.ln()) / 4.0;
    assert!((got - want).abs() <= 1e-9 * want, "{got} {want}");
}

/// Sums past the range of a double identify nothing.
#[test]
fn a_table_whose_total_overflows_reads_nothing() {
    let (a, b) = mi(&[1e308, 0.0, 0.0, 1e308], 2, 2, None);
    assert!(a.is_nan() && b.is_nan(), "{a} {b}");
}

/// Miller and Madow's term divides by the sample's size: no size, an infinite
/// one and one of 0 give no corrected reading.
#[test]
fn a_correction_needs_a_finite_positive_size() {
    let table = [1.0, 0.0, 0.0, 1.0];
    let at = |n_e| mi(&table, 2, 2, n_e);
    let (plug, corrected) = at(Some(4.0));
    // Two cells and two bins a side: the term is `-(2 - 2 - 2 + 1) / 8`.
    assert_eq!(corrected, plug + 0.125);
    for n_e in [None, Some(0.0), Some(f64::INFINITY), Some(-4.0)] {
        assert!(at(n_e).1.is_nan(), "{n_e:?}");
        assert_eq!(at(n_e).0, plug);
    }
}

// ------------------------------------------------------------- the tables

/// The byte count of a table is that of its cells, counts, edges, offsets,
/// lists and learned shares.
#[test]
fn a_table_s_bytes_are_its_parts() {
    let mut mt = filled(true, &binned());
    mt.remember_shares();
    // Cells (2 + 4) * (3 + 2 + 5) = 60 of weight and of count; edges
    // 1 + 3 + 2 + 1 + 4 = 11; 5 lists; 7 offsets; shares 4 * 3 + 7 * 2 = 26.
    let list = std::mem::size_of::<Vec<f64>>() as u64;
    let want = 60 * 8 + 60 * 4 + 11 * 8 + 5 * list + 7 * 8 + 26 * 8;
    assert_eq!(mt.bytes(), want);
    let most = MiTables::max_bytes_for(2, 3, &[2, 4], &[3, 2, 5], true, true);
    assert_eq!(most, want);
}

/// Each pair's shares below its feature's edges and then its target's, by
/// definition; a pair that holds nothing is NaN at each of them.
#[test]
fn the_learned_shares_are_each_pair_s_cumulative_weights() {
    let rows = binned();
    let mut mt = filled(true, &rows);
    // Empty the pair (1, 0): its place in the list holds NaN.
    mt.clear_pair(1, 0);
    mt.remember_shares();
    let (xe, ye) = edges();
    let mut want = Vec::new();
    for (j, xj) in xe.iter().enumerate() {
        for (t, yt) in ye.iter().enumerate() {
            let (bx, by) = (xj.len() + 1, yt.len() + 1);
            if (j, t) == (1, 0) {
                want.extend(vec![f64::NAN; bx - 1 + by - 1]);
                continue;
            }
            let c = cells(&rows, j, t);
            let total: f64 = c.iter().sum();
            for a in 1..bx {
                want.push(c[..a * by].iter().sum::<f64>() / total);
            }
            for b in 1..by {
                let below: f64 = (0..bx)
                    .map(|a| c[a * by..a * by + b].iter().sum::<f64>())
                    .sum();
                want.push(below / total);
            }
        }
    }
    assert_eq!(mt.at_learn.len(), want.len());
    for (i, (&got, &want)) in mt.at_learn.iter().zip(&want).enumerate() {
        if want.is_nan() {
            assert!(got.is_nan(), "{i}: {got}");
        } else {
            assert!((got - want).abs() < 1e-12, "{i}: {got} {want}");
        }
    }
    // Nothing moved since: not drifted, the empty pair too.
    let learned = mt.at_learn.clone();
    let mut held = mt.clone();
    held.at_learn = learned
        .iter()
        .map(|v| if v.is_nan() { 0.0 } else { *v })
        .collect();
    assert!(!held.drifted());
}

/// Two pairs of `2 x 2` bins whose shares differ.
fn two_pairs() -> MiTables {
    let mut mt = MiTables::new(vec![vec![0.0]], vec![vec![0.0], vec![0.0]], true);
    mt.weights = vec![1.0, 1.0, 1.0, 1.0, 3.0, 2.0, 2.0, 1.0];
    mt.counts = vec![1; 8];
    mt
}

/// A margin has drifted only where a share has moved by more than half a
/// bin's share, `1 / (2 b)`: each pair against its own learned shares.
#[test]
fn a_margin_drifts_past_half_a_bin() {
    let mut mt = two_pairs();
    assert!(mt.drifted(), "nothing learned yet");
    mt.remember_shares();
    assert!(!mt.drifted());
    // Pair 0's feature share from 1/2 to 3/4: half a bin of two, not past.
    let mut at = mt.clone();
    at.weights[..4].copy_from_slice(&[3.0, 3.0, 1.0, 1.0]);
    assert!(!at.drifted());
    let mut past = mt.clone();
    past.weights[..4].copy_from_slice(&[4.0, 3.0, 1.0, 1.0]);
    assert!(past.drifted());
    // The second pair alone moves, its target's share past half a bin.
    let mut second = mt.clone();
    second.weights[4..].copy_from_slice(&[9.0, 0.0, 6.0, 0.0]);
    assert!(second.drifted());
    // A pair that held nothing as the edges were learned, and holds now.
    let mut empty = two_pairs();
    empty.clear_pair(0, 1);
    empty.remember_shares();
    assert!(!empty.drifted());
    empty.weights[4..].fill(1.0);
    assert!(empty.drifted());
}

/// A pair that held no weight as the edges were learned, and holds none now,
/// is not read as moved.
#[test]
fn a_pair_that_stays_empty_has_not_moved() {
    let rows: Vec<_> = binned()
        .into_iter()
        .map(|(x, mut y, w)| {
            y[1] = NO_BIN;
            (x, y, w)
        })
        .collect();
    let mut mt = filled(true, &rows);
    mt.remember_shares();
    assert!(mt.at_learn.iter().any(|v| v.is_nan()));
    assert!(!mt.drifted());
}

/// A valid table is accepted, and each thing wrong on its own refused.
#[test]
fn a_table_of_the_wrong_shape_is_refused() {
    let good = |windowed| {
        let mut mt = filled(windowed, &binned());
        if windowed {
            mt.remember_shares();
        }
        mt
    };
    assert!(good(true).has_shape(2, 3, true, false));
    assert!(good(false).has_shape(2, 3, false, false));
    assert!(good(false).has_shape(2, 3, false, true));
    let refuses = |windowed: bool, decays: bool, change: fn(&mut MiTables), what: &str| {
        let mut mt = good(windowed);
        change(&mut mt);
        assert!(!mt.has_shape(2, 3, windowed, decays), "{what}");
    };
    refuses(true, false, |m| m.x_edges[0][0] = f64::NAN, "x edges");
    refuses(true, false, |m| m.y_edges[0].reverse(), "y edges");
    refuses(
        true,
        false,
        |m| m.pair_off.push(60),
        "offsets past the pairs",
    );
    refuses(true, false, |m| m.pair_off[0] = 1, "first offset");
    refuses(true, false, |m| m.pair_off[2] += 1, "an offset");
    refuses(false, false, |m| m.weights[5] = -1.0, "negative cell");
    refuses(
        false,
        false,
        |m| m.weights[5] = f64::INFINITY,
        "infinite cell",
    );
    refuses(true, false, |m| m.counts.pop().map_or((), drop), "counts");
    refuses(true, false, |m| m.counts[0] = 0, "weight without a row");
    refuses(
        false,
        false,
        |m| m.counts = vec![0; 60],
        "counts, no window",
    );
    for bad in [0.0, -1.0, 2.0, f64::INFINITY, f64::NAN] {
        let mut mt = good(false);
        mt.scale = bad;
        assert!(!mt.has_shape(2, 3, false, true), "scale {bad}");
    }
    let mut mt = good(false);
    mt.scale = 0.5;
    assert!(mt.has_shape(2, 3, false, true));
    assert!(!mt.has_shape(2, 3, false, false), "a scale without decay");
    refuses(
        false,
        false,
        |m| m.at_learn = vec![0.5; 26],
        "shares, no window",
    );
    refuses(true, false, |m| m.at_learn.push(0.5), "shares' length");
    refuses(true, false, |m| m.at_learn[0] = 2.0, "a share past 1");
}

/// A share is one sum over another of the same cells added in another order,
/// so with nothing past an edge it can come out a rounding above 1: the state
/// that holds it loads, and a share past what rounding gives is refused.
#[test]
fn a_share_a_rounding_above_one_is_a_shape() {
    let mut over = 0;
    for seed in 0..200_u32 {
        // Two pairs, of 16 cells and of 12: the bound is of the larger one's
        // own cells, not of where they lie in the table.
        let x_edges = vec![vec![0.0, 1.0, 2.0], vec![0.0, 1.0]];
        let mut mt = MiTables::new(x_edges, vec![vec![0.0, 1.0, 2.0]], true);
        // Nothing past the last edge of either margin.
        for i in 0..9_u16 {
            let w = 0.1 + f64::from((seed * 31 + u32::from(i) * 17) % 97) / 61.0;
            mt.add_binned(&[i / 3, i % 2], &[i % 3], w);
        }
        mt.remember_shares();
        over += usize::from(mt.at_learn.iter().any(|&v| v > 1.0));
        assert!(mt.has_shape(2, 1, true, false), "{:?}", mt.at_learn);
        // 16 cells: their rounding is at most 32 epsilons.
        mt.at_learn[2] = 1.0 + 32.0 * f64::EPSILON;
        assert!(mt.has_shape(2, 1, true, false));
        mt.at_learn[2] = 1.0 + 33.0 * f64::EPSILON;
        assert!(!mt.has_shape(2, 1, true, false));
    }
    assert!(over > 0, "no table's share came out above 1");
}

/// Decay is held as one factor until it leaves the normal range, then folded
/// into the cells; a factor that is no decay leaves the table.
#[test]
fn decay_is_held_in_the_scale_and_folded_past_it() {
    let before = filled(false, &binned());
    let mut mt = before.clone();
    mt.decay(0.5);
    assert_eq!((mt.scale, &mt.weights), (0.5, &before.weights));
    for bad in [f64::NAN, f64::INFINITY, -0.5, 1.0] {
        let mut mt = before.clone();
        mt.decay(bad);
        assert_eq!(mt, before, "{bad}");
    }
    // A decay to 0 empties the table.
    let mut mt = before.clone();
    mt.decay(0.0);
    assert!(mt.empty && mt.weights.iter().all(|&w| w == 0.0));
    // Folded: every cell scaled, the scale back to 1, and not empty.
    let mut mt = before.clone();
    mt.decay(1e-60);
    assert_eq!(mt.scale, 1.0);
    assert!(!mt.empty);
    for (a, b) in mt.weights.iter().zip(&before.weights) {
        assert!((a - b * 1e-60).abs() <= 1e-12 * b * 1e-60);
    }
    // Every cell held: folding leaves the table not empty.
    let mut full = before.clone();
    full.weights.fill(1.0);
    full.decay(1e-60);
    assert!(!full.empty);
}

/// A row adds its weight to the cell of each pair it has both bins of, and a
/// count; a row of no weight adds nothing.
#[test]
fn a_binned_row_fills_each_pair_s_cell() {
    let rows = binned();
    let mt = filled(true, &rows);
    for j in 0..2 {
        for t in 0..3 {
            assert_eq!(pair_cells(&mt, j, t), cells(&rows, j, t), "{j} {t}");
        }
    }
    let n: u32 = mt.counts.iter().sum();
    let pairs: usize = rows
        .iter()
        .map(|(x, y, _)| {
            x.iter().filter(|&&a| a != NO_BIN).count() * y.iter().filter(|&&b| b != NO_BIN).count()
        })
        .sum();
    assert_eq!(n as usize, pairs);
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut after = mt.clone();
        after.add_binned(&[0, 0], &[0, 0, 0], bad);
        assert_eq!(after, mt, "{bad}");
        let mut removed = mt.clone();
        let mut resum = vec![false; 6];
        removed.remove_binned(&[0, 0], &[0, 0, 0], bad, &mut resum);
        assert_eq!(removed, mt, "{bad}");
        assert!(!resum.iter().any(|&r| r));
    }
}

/// Taking rows out again leaves the cells of the rows left, the counts
/// theirs, an emptied cell exactly 0; no pair is marked.
#[test]
fn a_row_taken_out_leaves_the_rest() {
    let rows = binned();
    let mut mt = filled(true, &rows);
    let mut resum = vec![false; 6];
    for (x, y, w) in &rows[..25] {
        mt.remove_binned(x, y, *w, &mut resum);
    }
    assert!(!resum.iter().any(|&r| r), "{resum:?}");
    let left = &rows[25..];
    for j in 0..2 {
        for t in 0..3 {
            assert_eq!(pair_cells(&mt, j, t), cells(left, j, t), "{j} {t}");
        }
    }
    assert_eq!(mt.counts, filled(true, left).counts);
}

/// A removal that cancels past 1e8 to 1, or leaves nothing or no number, marks
/// its own pair to be summed again; one that cancels less subtracts.
#[test]
fn a_removal_that_cancels_marks_its_pair() {
    let one_pair = || MiTables::new(vec![vec![0.0]; 2], vec![vec![0.0]; 3], false);
    let cell = |held: f64, out: f64| {
        let mut mt = one_pair();
        // Pair (1, 2), its cell of feature bin 1 and target bin 1.
        let idx = mt.pair_off[5] + 3;
        mt.weights[idx] = held;
        let mut resum = vec![false; 6];
        mt.remove_binned(&[NO_BIN, 1], &[NO_BIN, NO_BIN, 1], out, &mut resum);
        (mt.weights[idx], resum)
    };
    let marked = |p: usize| (0..6).map(|i| i == p).collect::<Vec<_>>();
    // Cancels a little.
    assert_eq!(cell(1e10, 1.0), (1e10 - 1.0, marked(9)));
    // Past the ratio, to nothing, below nothing, and to no number.
    for (held, out) in [(1e10 + 1.0, 1e10), (1.0, 1.0), (1.0, 2.0)] {
        assert_eq!(cell(held, out).1, marked(5), "{held} {out}");
    }
    assert_eq!(cell(f64::INFINITY, 1.0).1, marked(5));
    // At the ratio itself: subtracted.
    assert_eq!(cell(1e8 + 1.0, 1e8), (1.0, marked(9)));
    // Past it by the factor of the remainder, not by its sum.
    assert_eq!(cell(2e8 + 10.0, 2e8), (10.0, marked(9)));
}

#[test]
fn a_pair_is_cleared_and_summed_again() {
    let rows = binned();
    let mut mt = filled(true, &rows);
    let whole = mt.clone();
    mt.clear_pair(1, 1);
    assert!(pair_cells(&mt, 1, 1).iter().all(|&w| w == 0.0));
    let p = 4;
    assert!(
        mt.counts[mt.pair_off[p]..mt.pair_off[p + 1]]
            .iter()
            .all(|&c| c == 0)
    );
    for (x, y, w) in &rows {
        mt.resum_add_pair(1, 1, x[1], y[1], *w);
    }
    assert_eq!(mt, whole);
    for (a, b, w) in [
        (NO_BIN, 0, 1.0),
        (0, NO_BIN, 1.0),
        (0, 0, 0.0),
        (0, 0, -1.0),
        (0, 0, f64::NAN),
        (0, 0, f64::INFINITY),
    ] {
        mt.resum_add_pair(1, 1, a, b, w);
        assert_eq!(mt, whole, "{a} {b} {w}");
    }
}

/// Each pair reads its own cells, and the reading over a ring past `skip`
/// rows is that of a table of the rows left.
#[test]
fn a_ring_past_its_skipped_rows_reads_as_the_rows_left() {
    let rows = binned();
    let mt = filled(true, &rows);
    for j in 0..2 {
        for t in 0..3 {
            let (xe, ye) = edges();
            let (bx, by) = (xe[j].len() + 1, ye[t].len() + 1);
            let want = mi(&cells(&rows, j, t), bx, by, Some(30.0));
            assert!(same(read(&mt, j, t), want), "{j} {t}");
        }
    }
    // A ring of bins, and one of values that fall in those bins.
    let mut bins = BinRing::new(2, 3, rows.len(), false);
    let mut values = ValueRing::new(2, 3, rows.len(), false);
    let (xe, ye) = edges();
    let value = |e: &[f64], b: u16| match b {
        NO_BIN => f64::NAN,
        0 => e[0] - 1.0,
        b => e[b as usize - 1] + 0.1,
    };
    for (x, y, w) in &rows {
        bins.push(x, y, *w, None);
        let xs = [value(&xe[0], x[0]), value(&xe[1], x[1])];
        let ys = [
            value(&ye[0], y[0]),
            value(&ye[1], y[1]),
            value(&ye[2], y[2]),
        ];
        values.push(&xs, &ys, *w, None);
    }
    let skip = 7;
    let left = filled(true, &rows[skip..]);
    for j in 0..2 {
        for t in 0..3 {
            let want = read(&left, j, t);
            let mut ms = MiScratch::default();
            let got = mt.read_pair_from_bin_ring(&bins, skip, j, t, Some(30.0), &mut ms);
            assert!(same(got, want), "bins {j} {t}: {got:?} {want:?}");
            let got = mt.read_pair_from_value_ring(&values, skip, j, t, Some(30.0), &mut ms);
            assert!(same(got, want), "values {j} {t}: {got:?} {want:?}");
        }
    }
}

// --------------------------------------------------------------- the rings

/// Three rows of two features and two targets, stamped out of order: they sit
/// in the ring by their stamps, and leave from the front.
#[test]
fn a_ring_of_bins_keeps_its_rows_in_stamp_order() {
    let mut br = BinRing::new(2, 2, 4, true);
    br.push(&[10, 11], &[12, 13], 1.0, Some(at(2.0)));
    br.push(&[20, 21], &[22, 23], 2.0, Some(at(0.0)));
    br.push(&[30, 31], &[32, 33], 3.0, Some(at(1.0)));
    assert!(br.xb.iter().eq(&[20, 21, 30, 31, 10, 11]));
    assert!(br.yb.iter().eq(&[22, 23, 32, 33, 12, 13]));
    assert!(br.ws.iter().eq(&[2.0, 3.0, 1.0]));
    assert_eq!(br.expired_count(at(2.0), 1.5, WindowClosed::Right), 1);
    assert_eq!(br.expired_count(at(9.0), 1.5, WindowClosed::Right), 3);
    let (mut x, mut y) = (vec![0; 9], vec![0; 9]);
    assert_eq!(br.pop_front(2, 2, &mut x, &mut y), Some(2.0));
    assert_eq!((x, y), (vec![20, 21], vec![22, 23]));
    assert_eq!((br.len, br.stamps.len()), (2, 2));
}

/// The bytes of a ring of bins and of a hold of values are their rows' parts.
#[test]
fn a_ring_s_bytes_are_its_rows() {
    let row = 2 * (3 + 2) + 8;
    assert_eq!(BinRing::bytes_for(7, 3, 2, false), 7 * row);
    assert_eq!(BinRing::bytes_for(7, 3, 2, true), 7 * (row + STAMP));
    let mut br = BinRing::new(3, 2, 4, true);
    br.push(&[0; 3], &[0; 2], 1.0, Some(at(0.0)));
    br.push(&[0; 3], &[0; 2], 1.0, Some(at(1.0)));
    assert_eq!(br.bytes(3, 2, true), 2 * (row + STAMP));

    let row = 8 * (3 + 2 + 1);
    assert_eq!(ValueRing::bytes_for(7, 3, 2, false), 7 * row);
    assert_eq!(ValueRing::bytes_for(7, 3, 2, true), 7 * (row + STAMP));
    let mut vr = ValueRing::new(3, 2, 4, false);
    vr.push(&[0.0; 3], &[0.0; 2], 1.0, None);
    vr.push(&[0.0; 3], &[0.0; 2], 1.0, None);
    assert_eq!(vr.bytes(3, 2, false), 2 * row);

    assert_eq!(MiHold::bytes_for(7, 3, 2, false, false), 7 * row);
    assert_eq!(MiHold::bytes_for(7, 3, 2, true, false), 7 * (row + 8));
    let all = 7 * (row + 8 + STAMP);
    assert_eq!(MiHold::bytes_for(7, 3, 2, true, true), all);
    let mut h = MiHold::new(3, 2, 4, true, true);
    h.push(&[0.0; 3], &[0.0; 2], 1.0, Some(1.0), Some(at(0.0)));
    h.push(&[0.0; 3], &[0.0; 2], 1.0, Some(1.0), Some(at(1.0)));
    assert_eq!(h.bytes(3, 2, true, true), 2 * (row + 8 + STAMP));
    assert_eq!(KendallCounters::bytes(3, 2), 32 * 6);
}

fn bin_ring() -> (BinRing, MiTables) {
    // Two features of 2 and 4 bins, two targets of 3 and 2.
    let mt = MiTables::new(
        vec![vec![0.0], vec![-1.0, 0.0, 1.0]],
        vec![vec![0.0, 1.0], vec![0.0]],
        true,
    );
    let mut br = BinRing::new(2, 2, 3, true);
    br.push(&[1, 3], &[2, 1], 1.0, Some(at(0.0)));
    br.push(&[0, NO_BIN], &[NO_BIN, 0], 2.0, Some(at(1.0)));
    br.push(&[1, 0], &[0, 1], 3.0, Some(at(2.0)));
    (br, mt)
}

/// A ring of bins of the right shape is accepted, up to the window's rows,
/// and each thing wrong on its own refused, at every place a bin sits.
#[test]
fn a_ring_of_bins_of_the_wrong_shape_is_refused() {
    let (br, mt) = bin_ring();
    let shape = |b: &BinRing, window| b.has_shape(2, 2, true, window, Some(&mt));
    assert!(shape(&br, Some(3)));
    assert!(shape(&br, None));
    assert!(!shape(&br, Some(2)));
    let refuses = |change: fn(&mut BinRing), what: &str| {
        let (mut br, _) = bin_ring();
        change(&mut br);
        assert!(!shape(&br, Some(3)), "{what}");
    };
    refuses(|b| b.ws.push_back(1.0), "weights");
    refuses(|b| b.xb.push_back(0), "feature bins");
    refuses(|b| b.yb.push_back(0), "target bins");
    refuses(|b| b.stamps.push_back(at(3.0)), "stamps");
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let (mut br, _) = bin_ring();
        br.ws[1] = bad;
        assert!(!shape(&br, Some(3)), "weight {bad}");
    }
    // A bin past its column's last, in every row and column.
    let (bx, by) = ([2u16, 4], [3u16, 2]);
    for r in 0..3 {
        for c in 0..2 {
            let (mut br, _) = bin_ring();
            br.xb[r * 2 + c] = bx[c];
            assert!(!shape(&br, Some(3)), "feature {r} {c}");
            let (mut br, _) = bin_ring();
            br.yb[r * 2 + c] = by[c];
            assert!(!shape(&br, Some(3)), "target {r} {c}");
        }
    }
    // Without tables no bin is checked; without a clock no stamp is held.
    let mut free = br.clone();
    free.xb[0] = 9;
    assert!(free.has_shape(2, 2, true, Some(3), None));
    let mut plain = br.clone();
    plain.stamps.clear();
    assert!(plain.has_shape(2, 2, false, Some(3), Some(&mt)));
}

#[test]
fn a_ring_of_values_of_the_wrong_shape_is_refused() {
    let ring = || {
        let mut vr = ValueRing::new(2, 3, 3, true);
        vr.push(&[1.0, 2.0], &[1.0, f64::NAN, 2.0], 1.0, Some(at(0.0)));
        vr.push(&[1.0, 2.0], &[1.0, 1.0, 2.0], 1.0, Some(at(1.0)));
        vr
    };
    let shape = |v: &ValueRing| v.has_shape(2, 3, true, Some(2));
    assert!(shape(&ring()));
    assert!(!ring().has_shape(2, 3, true, Some(1)));
    let changes: Changes<ValueRing, 7> = [
        ("weights", |v| v.ws.push_back(1.0)),
        ("features", |v| v.xs.push_back(1.0)),
        ("targets", |v| v.ys.push_back(1.0)),
        ("stamps", |v| v.stamps.push_back(at(3.0))),
        ("weight 0", |v| v.ws[0] = 0.0),
        ("feature", |v| v.xs[0] = f64::NAN),
        ("target", |v| v.ys[0] = f64::INFINITY),
    ];
    for (what, change) in changes {
        let mut vr = ring();
        change(&mut vr);
        assert!(!shape(&vr), "{what}");
    }
}

/// A hold of the right shape is accepted, with a factor at either end of its
/// range and a missing target, and each thing wrong on its own refused.
#[test]
fn a_hold_of_the_wrong_shape_is_refused() {
    let hold = || {
        let mut h = MiHold::new(2, 3, 3, true, true);
        h.push(
            &[1.0, 2.0],
            &[1.0, f64::NAN, 2.0],
            1.0,
            Some(1.0),
            Some(at(0.0)),
        );
        h.push(&[1.0, 2.0], &[1.0, 1.0, 2.0], 2.0, Some(0.0), Some(at(1.0)));
        h
    };
    let shape = |h: &MiHold| h.has_shape(2, 3, true, true);
    assert!(shape(&hold()));
    for pending in [0.0, 1.0] {
        let mut h = hold();
        h.pending_lam = pending;
        assert!(shape(&h), "pending {pending}");
    }
    let changes: Changes<MiHold, 15> = [
        ("rows", |h| h.rows += 1),
        ("features", |h| h.xs.push(1.0)),
        ("targets", |h| h.ys.push(1.0)),
        ("factors", |h| h.lams.push(1.0)),
        ("stamps", |h| h.stamps.push(at(3.0))),
        ("weight 0", |h| h.ws[0] = 0.0),
        ("weight below 0", |h| h.ws[0] = -1.0),
        ("weight not finite", |h| h.ws[0] = f64::INFINITY),
        ("feature", |h| h.xs[0] = f64::NAN),
        ("target", |h| h.ys[0] = f64::INFINITY),
        ("factor above 1", |h| h.lams[0] = 2.0),
        ("factor below 0", |h| h.lams[0] = -0.5),
        ("pending not finite", |h| h.pending_lam = f64::NAN),
        ("pending below 0", |h| h.pending_lam = -0.5),
        ("pending above 1", |h| h.pending_lam = 2.0),
    ];
    for (what, change) in changes {
        let mut h = hold();
        change(&mut h);
        assert!(!shape(&h), "{what}");
    }
}

/// A row held after factors of rows of weight 0 carries their product, and
/// each column is read back with its weights.
#[test]
fn a_held_row_carries_the_factors_before_it() {
    let mut h = MiHold::new(2, 2, 3, true, false);
    h.push(&[1.0, 2.0], &[3.0, 4.0], 0.5, Some(1.0), None);
    h.pending_lam = 0.5;
    h.push(&[5.0, 6.0], &[7.0, 8.0], 2.0, Some(0.5), None);
    assert_eq!(h.lams, [1.0, 0.25]);
    assert_eq!(h.pending_lam, 1.0);
    assert_eq!(h.column_x(0, 2), [(1.0, 0.5), (5.0, 2.0)]);
    assert_eq!(h.column_x(1, 2), [(2.0, 0.5), (6.0, 2.0)]);
    assert_eq!(h.column_y(1, 2), [(4.0, 0.5), (8.0, 2.0)]);
}

// ------------------------------------------------------------------- ranks

#[test]
fn counters_no_window_could_hold_are_refused() {
    let good = || {
        let mut kd = KendallCounters::new(2, 3);
        kd.s.fill(-1);
        kd.n0.fill(3);
        kd.n1.fill(1);
        kd.n2.fill(3);
        kd
    };
    assert!(good().has_shape(2, 3));
    let changes: Changes<KendallCounters, 11> = [
        ("s length", |k| k.s.push(0)),
        ("n0 length", |k| k.n0.push(0)),
        ("n1 length", |k| k.n1.push(0)),
        ("n2 length", |k| k.n2.push(0)),
        ("n0 below 0", |k| {
            (k.n0[4], k.n1[4], k.n2[4], k.s[4]) = (-1, -1, -1, 0)
        }),
        ("n1 below 0", |k| k.n1[4] = -1),
        ("n2 below 0", |k| k.n2[4] = -1),
        ("n1 past n0", |k| k.n1[4] = 4),
        ("n2 past n0", |k| k.n2[4] = 4),
        ("s past n0", |k| k.s[4] = 4),
        ("s past n0 below", |k| k.s[4] = -4),
    ];
    for (what, change) in changes {
        let mut kd = good();
        change(&mut kd);
        assert!(!kd.has_shape(2, 3), "{what}");
    }
}

/// Kendall's counters over `rows`, by every pair, feature `j` of `k`.
fn brute(rows: &[(Vec<f64>, Vec<f64>)], k: usize, nt: usize) -> [Vec<i64>; 4] {
    let sign = |a: f64, b: f64| i64::from(a > b) - i64::from(a < b);
    let mut out: [Vec<i64>; 4] = std::array::from_fn(|_| vec![0; k * nt]);
    for t in 0..nt {
        for j in 0..k {
            let p = t * k + j;
            for (i, a) in rows.iter().enumerate() {
                for b in &rows[i + 1..] {
                    if !(a.1[t].is_finite() && b.1[t].is_finite()) {
                        continue;
                    }
                    let (sx, sy) = (sign(a.0[j], b.0[j]), sign(a.1[t], b.1[t]));
                    out[0][p] += sx * sy;
                    out[1][p] += 1;
                    out[2][p] += i64::from(sx == 0);
                    out[3][p] += i64::from(sy == 0);
                }
            }
        }
    }
    out
}

/// Rows of `k` features and `nt` targets with ties and missing targets.
fn rank_rows(n: usize, k: usize, nt: usize) -> Vec<(Vec<f64>, Vec<f64>)> {
    (0..n)
        .map(|i| {
            let x = (0..k).map(|j| ((i * (3 + j)) % 5) as f64).collect();
            let y = (0..nt)
                .map(|t| {
                    if (i + t) % 7 == 3 {
                        f64::NAN
                    } else {
                        ((i * (2 + t)) % 3) as f64
                    }
                })
                .collect();
            (x, y)
        })
        .collect()
}

/// A ring of `rows` whose two storage slices break where `head` rows have
/// left: aligned where the values and targets break at the same row, not
/// where `skew` values more have moved.
fn wrapped(rows: &[(Vec<f64>, Vec<f64>)], head: usize, skew: usize) -> ValueRing {
    let (k, nt) = (rows[0].0.len(), rows[0].1.len());
    let mut vr = ValueRing::new(k, nt, rows.len(), false);
    let turn = |d: &mut std::collections::VecDeque<f64>, values: Vec<f64>, by: usize| {
        let cap = values.len();
        let mut q = std::collections::VecDeque::with_capacity(cap);
        let cap = q.capacity();
        for _ in 0..by % cap.max(1) {
            q.push_back(0.0);
            q.pop_front();
        }
        q.extend(values);
        *d = q;
    };
    let xs: Vec<f64> = rows.iter().flat_map(|r| r.0.clone()).collect();
    let ys: Vec<f64> = rows.iter().flat_map(|r| r.1.clone()).collect();
    turn(&mut vr.xs, xs, head * k + skew);
    turn(&mut vr.ys, ys, head * nt);
    vr.ws = vec![1.0; rows.len()].into();
    vr.len = rows.len();
    vr
}

fn counters_match(vr: &ValueRing, rows: &[(Vec<f64>, Vec<f64>)], k: usize, nt: usize, what: &str) {
    // The new row against every row of the ring: the counters of all rows
    // less those of the ring's alone.
    let (x, y) = (vec![1.0; k], vec![1.0; nt]);
    let mut with = rows.to_vec();
    with.push((x.clone(), y.clone()));
    let (all, ring) = (brute(&with, k, nt), brute(rows, k, nt));
    for sign in [1, -1] {
        let mut kd = KendallCounters::new(k, nt);
        kd.update_against_ring(vr, &x, &y, sign);
        for (got, (a, b)) in [&kd.s, &kd.n0, &kd.n1, &kd.n2]
            .into_iter()
            .zip(all.iter().zip(&ring))
        {
            let want: Vec<i64> = a.iter().zip(b).map(|(a, b)| sign * (a - b)).collect();
            assert_eq!(got, &want, "{what}, sign {sign}");
        }
    }
}

/// The counters take a new row against every row of the ring, however its
/// storage wraps, for one target and for several.
#[test]
fn a_row_is_counted_against_every_row_however_the_ring_wraps() {
    for (k, nt) in [(2, 1), (3, 1), (3, 2)] {
        let rows = rank_rows(8, k, nt);
        for head in 0..8 {
            // Skewed by one value, the slices break inside a row; by a whole
            // row's values, at a row the targets do not break at.
            for skew in [0, 1, k] {
                let vr = wrapped(&rows, head, skew);
                counters_match(&vr, &rows, k, nt, &format!("k {k}, head {head}, {skew}"));
            }
        }
    }
}

/// A ring whose slices break at a row is counted slice by slice; only one
/// that breaks inside a row is taken row by row.
#[test]
fn an_aligned_ring_is_counted_by_its_slices() {
    let split = || SPLIT_ROWS.with(std::cell::Cell::get);
    let rows = rank_rows(8, 3, 1);
    for head in 0..8 {
        let before = split();
        counters_match(&wrapped(&rows, head, 0), &rows, 3, 1, "aligned");
        assert_eq!(split(), before, "head {head}");
    }
    let before = split();
    counters_match(&wrapped(&rows, 3, 1), &rows, 3, 1, "skewed");
    assert!(split() > before);
}

/// The counts over a ring's rows past `skip`, as `tau-b` reads them.
#[test]
fn kendall_over_the_rows_left_is_their_tau() {
    let (k, nt) = (2, 2);
    let rows = rank_rows(9, k, nt);
    let vr = wrapped(&rows, 0, 0);
    let tau = |rows: &[(Vec<f64>, Vec<f64>)], p: usize| {
        let [s, n0, n1, n2] = brute(rows, k, nt);
        let den = (((n0[p] - n1[p]) * (n0[p] - n2[p])) as f64).sqrt();
        if den > 0.0 {
            s[p] as f64 / den
        } else {
            f64::NAN
        }
    };
    let mut rs = RankScratch::default();
    for skip in 0..9 {
        for t in 0..nt {
            for j in 0..k {
                let got = kendall_slice(&vr, skip, j, t, k, nt, &mut rs);
                let want = tau(&rows[skip..], t * k + j);
                if want.is_nan() {
                    assert!(got.is_nan(), "skip {skip}: {got}");
                } else {
                    assert_eq!(got, want, "skip {skip}, {j} {t}");
                }
            }
        }
    }
}

/// A sample of no rows, and a read that asks no measure, give nothing.
#[test]
fn an_empty_sample_gives_no_ranks() {
    let mut rs = RankScratch::default();
    let (a, b) = spearman_and_xi_from_sample(true, true, &mut rs);
    assert!(a.is_nan() && b.is_nan());
    rs.xs = vec![1.0, 2.0, 3.0];
    rs.ys = vec![1.0, 2.0, 3.0];
    let (a, b) = spearman_and_xi_from_sample(false, false, &mut rs);
    assert!(a.is_nan() && b.is_nan());
    assert_eq!(
        spearman_and_xi_from_sample(true, true, &mut rs),
        (1.0, 0.25)
    );
}
