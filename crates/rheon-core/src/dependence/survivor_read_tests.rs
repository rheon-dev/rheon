//! What a read gives and when the model reads its ranks and learns its edges
//! again: each slot against a model of its one pair, the held values and the
//! stamps, columns that wait for their edges, and the states a restore
//! refuses.

use super::*;
use crate::OnlineModel;
use crate::model::SameBits;

const EVERY: [DependenceMeasure; 5] = [
    DependenceMeasure::Kendall,
    DependenceMeasure::Mi,
    DependenceMeasure::MiMm,
    DependenceMeasure::Spearman,
    DependenceMeasure::Xi,
];

fn value(i: usize, m: usize, n: usize) -> f64 {
    ((i * m) % n) as f64 / 4.0 - 1.0
}

fn features(i: usize) -> [f64; 2] {
    [value(i, 7, 11), value(i, 5, 9)]
}

fn targets(i: usize) -> [Option<f64>; 2] {
    [
        (i % 7 != 3).then_some(value(i, 7, 11) + value(i, 1, 3)),
        (i % 5 != 1).then_some(value(i, 3, 7)),
    ]
}

/// Every measure over a window, the edges given: pair `(j, t)`'s settings.
fn every_measure(k: usize, nt: usize, j: usize, t: usize) -> DependenceCfg {
    let x = [vec![0.0], vec![-0.5, 0.5]];
    let y = [vec![-0.25, 0.25], vec![0.0]];
    DependenceCfg {
        n_features: k,
        n_targets: nt,
        measures: EVERY.to_vec(),
        bin_edges: Some(x[j..j + k].to_vec()),
        target_bin_edges: Some(y[t..t + nt].to_vec()),
        window_rows: Some(20),
        ..DependenceCfg::default()
    }
}

/// A model of two features and two targets, and one of each pair, fed alike.
fn all_and_each(rows: usize) -> (Dependence, Vec<Dependence>) {
    let mut all = Dependence::new(every_measure(2, 2, 0, 0)).unwrap();
    let mut each: Vec<Dependence> = (0..4)
        .map(|p| Dependence::new(every_measure(1, 1, p % 2, p / 2)).unwrap())
        .collect();
    for i in 0..rows {
        let (x, y) = (features(i), targets(i));
        all.step(&x, &y, 1.0, 1.0);
        for (p, m) in each.iter_mut().enumerate() {
            m.step(&[x[p % 2]], &[y[p / 2]], 1.0, 1.0);
        }
    }
    (all, each)
}

/// The slots are target by target, each a run of the features for each
/// measure in the order asked: every one the value of a model of its own pair.
#[test]
fn each_slot_is_its_pair_s_measure() {
    let (all, each) = all_and_each(33);
    let got = all.predict(&[0.0, 0.0], 1.0).pred;
    for (p, one) in each.iter().enumerate() {
        let (j, t) = (p % 2, p / 2);
        let want = one.predict(&[0.0], 1.0).pred;
        for (m, &w) in want.iter().enumerate() {
            let g = got[(t * 5 + m) * 2 + j];
            assert!(w.is_finite(), "pair {j} {t}, measure {m}");
            assert_eq!(g, w, "pair {j} {t}, measure {m}");
        }
    }
}

/// The accessor's rows are target by target, each field its measure's value
/// and `n_eff` the target's weight.
#[test]
fn the_accessor_reads_each_pair_by_its_names() {
    let (all, each) = all_and_each(33);
    let pairs = all.read_pairs_now();
    assert_eq!(pairs.len(), 4);
    for (p, one) in each.iter().enumerate() {
        let (j, t) = (p % 2, p / 2);
        let want = one.predict(&[0.0], 1.0);
        let got = pairs[t * 2 + j];
        // The order asked: kendall, mi, mi_mm, spearman, xi.
        let fields = [got.kendall, got.mi, got.mi_mm, got.spearman, got.xi];
        assert_eq!(fields.to_vec(), want.pred, "pair {j} {t}");
        assert_eq!(got.n_eff, one.target_w[0], "pair {j} {t}");
    }
}

/// A target is read once its weight reaches `min_weight`, at it too.
#[test]
fn a_target_is_read_from_its_floor() {
    let c = DependenceCfg {
        min_weight: 6.0,
        ..every_measure(1, 1, 0, 0)
    };
    let mut m = Dependence::new(c).unwrap();
    for i in 0..10 {
        let out = m.step(&features(i)[..1], &[targets(i)[1]], 1.0, 1.0);
        let had = (0..i).filter(|&r| targets(r)[1].is_some()).count();
        assert_eq!(out.pred[1].is_finite(), had >= 6, "row {i}, {had} rows");
    }
}

/// A read of rows none of which has left takes the running table and counters
/// and the held ranks as they stand: it does not read the window again.
#[test]
fn a_read_takes_the_running_sums_not_the_window() {
    let (mut all, _) = all_and_each(33);
    let mt = all.mi_tables.as_mut().unwrap();
    mt.clear_pair(0, 0);
    mt.resum_add_pair(0, 0, 0, 0, 3.0);
    mt.resum_add_pair(0, 0, 1, 1, 3.0);
    let kd = all.kendall.as_mut().unwrap();
    kd.s[0] = 0;
    all.held_spearman.0[0] = 0.125;
    all.held_xi.0[0] = 0.375;
    let got = all.predict(&[0.0, 0.0], 1.0).pred;
    let slot = |m: usize| got[m * 2];
    assert_eq!(slot(0), 0.0, "kendall");
    // Two cells on the diagonal, each half the weight: ln 2.
    assert_eq!(slot(1), 2f64.ln(), "mi");
    assert_eq!((slot(3), slot(4)), (0.125, 0.375));
}

/// Xi asked alone is read, as Spearman beside it is.
#[test]
fn xi_alone_is_held_and_read() {
    let c = DependenceCfg {
        measures: vec![DependenceMeasure::Xi],
        window_rows: Some(8),
        ..DependenceCfg::default()
    };
    let mut m = Dependence::new(c).unwrap();
    for i in 0..5 {
        m.step(&[i as f64], &[Some(i as f64)], 1.0, 1.0);
    }
    // Five rows in order: 1 - 3 / (n + 1).
    assert_eq!(m.predict(&[0.0], 1.0).pred, [0.5]);
}

// ------------------------------------------------------------- the stamps

/// Mutual information and a rank measure over a clock window of 5.
fn clocked() -> Dependence {
    let c = DependenceCfg {
        measures: vec![DependenceMeasure::Mi, DependenceMeasure::Kendall],
        bin_edges: Some(vec![vec![0.0]]),
        target_bin_edges: Some(vec![vec![0.0]]),
        window_clock: Some(5.0),
        ..DependenceCfg::default()
    };
    Dependence::new(c).unwrap()
}

/// A stamp handed for the next row moves the window the accessors read to it,
/// and the rows' stamps are the model's last.
#[test]
fn a_handed_stamp_moves_the_window_the_accessors_read() {
    type Hand = fn(&mut Dependence, Stamp);
    let hands: [Hand; 2] = [|m, s| m.stamp_next(s), |m, s| m.stamp_next_on_rows(s)];
    for hand in hands {
        let mut m = clocked();
        for (i, t) in [1.0, 2.0, 3.0].into_iter().enumerate() {
            hand(&mut m, Stamp::from(t));
            let v = if i % 2 == 0 { -1.0 } else { 1.0 };
            m.step(&[v], &[Some(v)], 1.0, 1.0);
        }
        assert_eq!(m.n_eff(), 3.0);
        assert_eq!(m.last_stamp(), Some(Stamp::from(3.0)));
        // At 6.5 the row at 1 has left.
        hand(&mut m, Stamp::from(6.5));
        assert_eq!(m.n_eff(), 2.0);
        let mut tw = Vec::new();
        assert!(m.target_n_eff_into(&mut tw));
        assert_eq!(tw, [2.0]);
        hand(&mut m, Stamp::from(100.0));
        assert_eq!(m.n_eff(), 0.0);
    }
}

/// The weights of a model of no clock are its targets'.
#[test]
fn each_target_s_weight_is_given() {
    let (all, _) = all_and_each(12);
    let mut tw = vec![7.0];
    assert!(all.target_n_eff_into(&mut tw));
    let had = |t: usize| (0..12).filter(|&i| targets(i)[t].is_some()).count() as f64;
    assert_eq!(tw, [had(0), had(1)]);
}

/// A read ahead with rows left to drop is of the rows left, each target's
/// weight with it; one that drops none leaves the targets' to the state.
#[test]
fn a_read_ahead_is_of_the_rows_left() {
    let mut m = clocked();
    for (i, t) in [1.0, 2.0, 3.0, 4.0].into_iter().enumerate() {
        m.stamp_next(Stamp::from(t));
        let v = if i % 2 == 0 { -1.0 } else { 1.0 };
        m.step(&[v], &[Some(v)], 1.0, 1.0);
    }
    let near = m.predict_at(&[0.0], 0.5, Stamp::from(4.5));
    assert_eq!(near.n_eff, 4.0);
    assert!(near.target_n_eff.is_empty());
    assert_eq!(near.pred.len(), 2);
    assert_eq!(near.pred[1], 1.0);
    let later = m.predict_at(&[0.0], 3.5, Stamp::from(7.5));
    assert_eq!(later.n_eff, 2.0);
    assert_eq!(later.target_n_eff, [2.0]);
}

// ---------------------------------------------------------- the cadence

/// Pearson's correlation of the average ranks, from the definition.
fn spearman(x: &[f64], y: &[f64]) -> f64 {
    let rank = |v: &[f64]| -> Vec<f64> {
        v.iter()
            .map(|a| {
                let below = v.iter().filter(|&b| b < a).count() as f64;
                let tied = v.iter().filter(|&b| b == a).count() as f64;
                below + (tied + 1.0) / 2.0
            })
            .collect()
    };
    let (rx, ry) = (rank(x), rank(y));
    let n = x.len() as f64;
    let mean = (n + 1.0) / 2.0;
    let dot = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - mean) * (b - mean))
            .sum::<f64>()
    };
    dot(&rx, &ry) / (dot(&rx, &rx) * dot(&ry, &ry)).sqrt()
}

/// A column with no order to it, so that every count of rows reads its own
/// correlation.
fn wild(i: usize) -> f64 {
    ((i * i * 31 + i * 17) % 101) as f64
}

fn throttled(window_clock: Option<f64>, min_weight: f64) -> Dependence {
    let c = DependenceCfg {
        measures: vec![DependenceMeasure::Spearman],
        window_rows: window_clock.is_none().then_some(100),
        window_clock,
        rank_every_rows: Some(1000),
        min_weight,
        ..DependenceCfg::default()
    };
    Dependence::new(c).unwrap()
}

/// The reading after `rows` rows is the correlation of the first `held` of
/// them.
fn expect_held(got: f64, held: usize, row: usize) {
    let x: Vec<f64> = (0..held).map(|i| i as f64).collect();
    let y: Vec<f64> = (0..held).map(wild).collect();
    let want = spearman(&x, &y);
    assert!(
        (got - want).abs() < 1e-12,
        "row {row}: {got}, {held} rows {want}"
    );
}

/// Under a long cadence a held rank is read again once the rows have doubled,
/// and not between, by rows or by a clock window that drops none.
#[test]
fn a_held_rank_is_read_again_as_its_rows_double() {
    for window_clock in [None, Some(1000.0)] {
        let mut m = throttled(window_clock, 0.0);
        for row in 0..20 {
            let out = m.step(&[row as f64], &[Some(wild(row))], 1.0, 1.0);
            if row >= 2 {
                let held = (1..=4).map(|p| 1 << p).filter(|&m| m <= row).max();
                expect_held(out.pred[0], held.unwrap(), row);
            } else {
                assert!(out.pred[0].is_nan());
            }
            if row == 0 {
                assert_eq!(m.ranked_rows, 0, "one row holds no rank");
            }
        }
    }
}

/// A target whose weight reaches `min_weight` between two doublings has its
/// ranks read then, on the row that reaches it and not again.
#[test]
fn a_rank_is_read_as_its_target_passes_the_floor() {
    let mut m = throttled(None, 10.0);
    for row in 0..24 {
        let out = m.step(&[row as f64], &[Some(wild(row))], 1.0, 1.0);
        if row >= 10 {
            let held = if row < 20 { 10 } else { 20 };
            expect_held(out.pred[0], held, row);
        } else {
            assert!(out.pred[0].is_nan());
        }
    }
}

/// Where a clock window drops rows the held ranks are read again over those
/// left, before the next read of them.
#[test]
fn a_dropped_row_has_the_held_ranks_read_again() {
    let mut m = throttled(Some(6.0), 0.0);
    for row in 0..20 {
        let out = m.step(&[row as f64], &[Some(wild(row))], 1.0, 1.0);
        // The rows of the window at this row's stamp: the five before it.
        if row > 6 {
            let x: Vec<f64> = (row - 5..row).map(|i| i as f64).collect();
            let y: Vec<f64> = (row - 5..row).map(wild).collect();
            assert!((out.pred[0] - spearman(&x, &y)).abs() < 1e-12, "row {row}");
        }
    }
}

/// A window emptied by a gap holds no rank and reads none; when it fills
/// again its ranks are read once it holds twice the rows the last were.
#[test]
fn an_emptied_window_reads_its_ranks_again_as_it_fills() {
    let mut m = throttled(Some(6.0), 0.0);
    for row in 0..4 {
        m.step(&[row as f64], &[Some(wild(row))], 1.0, 1.0);
    }
    assert_eq!(m.ranked_rows, 4);
    let out = m.step(&[0.0], &[Some(0.0)], 100.0, 1.0);
    assert!(out.pred[0].is_nan());
    for row in 0..10 {
        let out = m.step(&[row as f64], &[Some(wild(row))], 0.1, 1.0);
        assert_eq!(
            out.pred[0].is_finite(),
            m.ranked_rows == 8 && row >= 7,
            "{row}"
        );
    }
    assert_eq!(m.ranked_rows, 8);
}

// ------------------------------------------------------- learned edges

/// Ranks and mutual information over a window of `window` rows, the edges
/// learned from `warm` of them.
fn learning(warm: usize, window: usize) -> Dependence {
    let c = DependenceCfg {
        n_features: 2,
        n_targets: 2,
        measures: vec![DependenceMeasure::Mi, DependenceMeasure::Spearman],
        bins: 3,
        target_bins: 3,
        bin_warm_rows: Some(warm),
        window_rows: Some(window),
        ..DependenceCfg::default()
    };
    Dependence::new(c).unwrap()
}

/// The window's quantile edges, and the cells of its rows under them.
fn window_edges(m: &Dependence) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>) {
    let vr = m.val_ring.as_ref().unwrap();
    let edges = |v: Vec<(f64, f64)>| {
        let mut v = v;
        crate::edges_from(BinRule::Quantile, 3, &mut v)
    };
    let xe: Vec<Vec<f64>> = (0..2)
        .map(|j| edges((0..vr.len).map(|r| (vr.xs[r * 2 + j], vr.ws[r])).collect()))
        .collect();
    let ye: Vec<Vec<f64>> = (0..2)
        .map(|t| edges((0..vr.len).map(|r| (vr.ys[r * 2 + t], vr.ws[r])).collect()))
        .collect();
    let mut cells = Vec::new();
    for (j, xj) in xe.iter().enumerate() {
        for (t, yt) in ye.iter().enumerate() {
            let by = yt.len() + 1;
            let mut c = vec![0.0; (xj.len() + 1) * by];
            for r in 0..vr.len {
                let (a, b) = (vr.xs[r * 2 + j], vr.ys[r * 2 + t]);
                if a.is_finite() && b.is_finite() {
                    let at = |e: &[f64], v: f64| e.iter().filter(|&&e| e <= v).count();
                    c[at(xj, a) * by + at(yt, b)] += vr.ws[r];
                }
            }
            cells.extend(c);
        }
    }
    (xe, ye, cells)
}

/// Edges learned again are the window's, and the tables those of its rows
/// under them, whichever side's edges had moved.
#[test]
fn edges_learned_again_are_the_window_s() {
    let mut m = learning(6, 10);
    for i in 0..25 {
        let (x, y) = (features(i), targets(i));
        let lift = i as f64;
        m.step(
            &[x[0] + lift, x[1]],
            &[y[0].map(|v| v - lift), y[1]],
            1.0,
            [1.0, 0.5, 2.0][i % 3],
        );
    }
    let (xe, ye, cells) = window_edges(&m);
    for (side_x, side_y) in [(true, false), (false, true), (true, true)] {
        let mut again = m.clone();
        let mt = again.mi_tables.as_mut().unwrap();
        // Edges that are not the window's, and nothing remembered of them.
        mt.x_edges = xe.clone();
        mt.y_edges = ye.clone();
        mt.at_learn.clear();
        if side_x {
            mt.x_edges[0] = vec![-99.0, 99.0];
        }
        if side_y {
            mt.y_edges[0] = vec![-99.0, 99.0];
        }
        again.relearn_edges();
        let mt = again.mi_tables.as_ref().unwrap();
        assert_eq!((&mt.x_edges, &mt.y_edges), (&xe, &ye), "{side_x} {side_y}");
        assert_eq!(mt.weights, cells, "{side_x} {side_y}");
        assert!(!mt.at_learn.is_empty() && !mt.drifted());
    }
}

/// Two rows are enough to learn edges from again.
#[test]
fn edges_are_learned_again_from_two_rows() {
    let mut m = learning(2, 2);
    for i in 0..5 {
        m.step(&features(i), &targets(i).map(|v| v.or(Some(0.0))), 1.0, 1.0);
    }
    let (xe, ye, _) = window_edges(&m);
    let mt = m.mi_tables.as_mut().unwrap();
    mt.x_edges[0] = vec![99.0];
    mt.at_learn.clear();
    m.relearn_edges();
    let mt = m.mi_tables.as_ref().unwrap();
    assert_eq!((&mt.x_edges, &mt.y_edges), (&xe, &ye));
}

/// Given edges are not learned again, and nothing is remembered of them.
#[test]
fn given_edges_are_never_learned_again() {
    let (all, _) = all_and_each(33);
    let mt = all.mi_tables.as_ref().unwrap();
    assert!(mt.at_learn.is_empty());
}

// ------------------------------------------------------- waiting columns

/// A column is ready once Kish's size of its own finite values' weights
/// reaches the warm-up's rows, or at two rows under a span.
#[test]
fn a_column_is_ready_by_its_weights_size() {
    let c = DependenceCfg {
        bin_warm_rows: Some(4),
        ..DependenceCfg::default()
    };
    let m = Dependence::new(c.clone()).unwrap();
    let vals = |n: usize| -> Vec<(f64, f64)> { (0..n).map(|i| (i as f64, 2.0)).collect() };
    assert!(!m.margin_ready(&vals(3)));
    assert!(m.margin_ready(&vals(4)));
    let mut holed = vals(3);
    holed.push((f64::NAN, 2.0));
    assert!(!m.margin_ready(&holed));
    let span = Dependence::new(DependenceCfg {
        bin_warm_rows: None,
        bin_warm_span: Some(5.0),
        ..c
    })
    .unwrap();
    assert!(!span.margin_ready(&vals(1)));
    assert!(span.margin_ready(&vals(2)));
}

/// Two features and two targets, the edges from four rows of each column.
fn waiting() -> DependenceCfg {
    DependenceCfg {
        n_features: 2,
        n_targets: 2,
        measures: vec![DependenceMeasure::Mi],
        bins: 3,
        target_bins: 3,
        bin_warm_rows: Some(4),
        ..DependenceCfg::default()
    }
}

/// A late target takes its edges on the row its own values reach the count,
/// the tables then those of every row under all the edges; a state waiting so
/// restores.
#[test]
fn a_late_column_takes_its_edges_on_its_own_row() {
    let mut m = Dependence::new(waiting()).unwrap();
    let mut seen = Vec::new();
    let mut late = 0;
    for i in 0..14 {
        let x = features(i);
        let y = [Some(value(i, 7, 11)), (i >= 6).then_some(value(i, 3, 7))];
        late += usize::from(i >= 6);
        m.step(&x, &y, 1.0, 1.0);
        seen.push((x, y));
        if i < 3 {
            continue;
        }
        let mt = m.mi_tables.as_ref().unwrap();
        assert_eq!(mt.y_edges[1].is_empty(), late < 4, "row {i}");
        assert_eq!(m.mi_hold.is_some(), late < 4, "row {i}");
        assert!(m.has_valid_state(), "row {i}");
        let mut f = Dependence::new(DependenceCfg {
            bin_edges: Some(mt.x_edges.clone()),
            target_bin_edges: Some(mt.y_edges.clone()),
            bin_warm_rows: None,
            ..waiting()
        })
        .unwrap();
        for (x, y) in &seen {
            f.step(x, y, 1.0, 1.0);
        }
        assert_eq!(mt.weights, f.mi_tables.as_ref().unwrap().weights, "row {i}");
    }
}

/// Where one heavy row holds every column's size below the warm-up's, the
/// columns wait, and each takes its edges on the row it passes: features and
/// targets alike, from all the values it has.
#[test]
fn columns_wait_for_their_size_and_take_every_value() {
    let mut m = Dependence::new(waiting()).unwrap();
    let mut seen: Vec<([f64; 2], [Option<f64>; 2], f64)> = Vec::new();
    for i in 0..12 {
        let (x, w) = (features(i), if i == 0 { 6.0 } else { 1.0 });
        let y = [Some(value(i, 7, 11)), Some(value(i, 3, 7))];
        m.step(&x, &y, 1.0, w);
        seen.push((x, y, w));
        if i < 3 {
            continue;
        }
        // Kish's size of 6 beside `i` ones passes 4 at the ninth row.
        let mt = m.mi_tables.as_ref().unwrap();
        assert_eq!(mt.x_edges[1].is_empty(), i < 8, "row {i}");
        assert_eq!(mt.y_edges[1].is_empty(), i < 8, "row {i}");
        assert_eq!(m.mi_hold.is_some(), i < 8, "row {i}");
        if i == 8 {
            let mut col: Vec<(f64, f64)> = seen.iter().map(|r| (r.0[1], r.2)).collect();
            let want = crate::edges_from(BinRule::Quantile, 3, &mut col);
            assert_eq!(mt.x_edges[1], want);
            let mut col: Vec<(f64, f64)> = seen.iter().map(|r| (r.1[1].unwrap(), r.2)).collect();
            let want = crate::edges_from(BinRule::Quantile, 3, &mut col);
            assert_eq!(mt.y_edges[1], want);
        }
    }
}

/// A column that has its edges keeps them, though its weights' size falls
/// below the warm-up's on a heavy row and rises again while another waits.
#[test]
fn placed_edges_stay_while_another_column_waits() {
    let mut m = Dependence::new(waiting()).unwrap();
    for i in 0..4 {
        m.step(&features(i), &[Some(value(i, 7, 11)), None], 1.0, 1.0);
    }
    let first = m.mi_tables.clone().unwrap();
    assert!(!first.x_edges[0].is_empty() && !first.y_edges[0].is_empty());
    for i in 4..24 {
        let w = if i == 4 { 6.0 } else { 1.0 };
        let y = [Some(value(i, 7, 11) + 3.0), None];
        let x = features(i).map(|v| v + 3.0);
        m.step(&x, &y, 1.0, w);
        let mt = m.mi_tables.as_ref().unwrap();
        assert_eq!(mt.x_edges, first.x_edges, "row {i}");
        assert_eq!(mt.y_edges, first.y_edges, "row {i}");
    }
}

/// Once the last waiting column has its edges the held rows are dropped,
/// though a column that has had its own for long is by then below the
/// warm-up's size on a heavy row.
#[test]
fn the_hold_goes_once_no_column_waits() {
    let mut m = Dependence::new(waiting()).unwrap();
    for i in 0..10 {
        let w = if i == 5 { 20.0 } else { 1.0 };
        let y = [Some(value(i, 7, 11)), (i >= 6).then_some(value(i, 3, 7))];
        m.step(&features(i), &y, 1.0, w);
        if i >= 4 {
            assert_eq!(m.mi_hold.is_some(), i < 9, "row {i}");
        }
    }
    let feature: Vec<(f64, f64)> = (0..10)
        .map(|i| (features(i)[0], if i == 5 { 20.0 } else { 1.0 }))
        .collect();
    assert!(!m.margin_ready(&feature));
}

/// A waiting column may hold up to half the cap; past that it is given up.
#[test]
fn a_column_that_never_comes_is_given_up_past_half_the_cap() {
    let row = |m: &mut Dependence, i: usize| {
        m.step(&features(i), &[Some(value(i, 7, 11)), None], 1.0, 1.0);
    };
    let mut free = Dependence::new(waiting()).unwrap();
    for i in 0..12 {
        row(&mut free, i);
    }
    let cap = 2 * free.state_bytes();
    let mut m = Dependence::new(DependenceCfg {
        max_state_bytes: Some(cap),
        ..waiting()
    })
    .unwrap();
    for i in 0..12 {
        row(&mut m, i);
    }
    assert!(m.mi_hold.is_some(), "half the cap is held");
    row(&mut m, 12);
    assert!(m.mi_hold.is_none(), "past it the column is given up");
}

// ---------------------------------------------------------- the restore

#[test]
fn a_state_its_model_could_not_hold_is_refused() {
    let mut m = Dependence::new(waiting()).unwrap();
    for i in 0..6 {
        m.step(&features(i), &[Some(value(i, 7, 11)), None], 1.0, 1.0);
    }
    assert!(m.mi_hold.is_some() && m.has_valid_state());
    let refuses = |change: fn(&mut Dependence), what: &str| {
        let mut bad = m.clone();
        change(&mut bad);
        assert!(!bad.has_valid_state(), "{what}");
    };
    refuses(|m| m.target_w.push(0.0), "target weights");
    refuses(|m| m.target_rows.push(0), "target rows");
    refuses(|m| m.target_non_unit.push(0), "rows off weight 1");
    refuses(|m| m.target_w2.push(0.0), "target squares");
    refuses(|m| m.target_w2[0] = -1.0, "squares below 0");
    refuses(|m| m.mi_hold.as_mut().unwrap().xs.push(0.0), "hold's shape");
    // No column waits where every one has its edges.
    refuses(
        |m| {
            let mt = m.mi_tables.as_ref().unwrap();
            let (xe, mut ye) = (mt.x_edges.clone(), mt.y_edges.clone());
            ye[1] = ye[0].clone();
            m.mi_tables = Some(MiTables::new(xe, ye, false));
        },
        "a hold with nothing waiting",
    );
    // Only a feature waiting is a hold to keep too.
    let mut only_x = m.clone();
    let mt = only_x.mi_tables.as_ref().unwrap();
    let (mut xe, mut ye) = (mt.x_edges.clone(), mt.y_edges.clone());
    ye[1] = ye[0].clone();
    xe[0] = Vec::new();
    only_x.mi_tables = Some(MiTables::new(xe, ye, false));
    let hold = only_x.mi_hold.as_mut().unwrap();
    hold.ws[0] = 100.0;
    assert!(only_x.has_valid_state());

    // A window holds no hold beside its tables.
    let mut w = learning(4, 8);
    for i in 0..6 {
        w.step(&features(i), &targets(i), 1.0, 1.0);
    }
    assert!(w.mi_tables.is_some() && w.has_valid_state());
    w.mi_hold = Some(MiHold::new(2, 2, 4, false, false));
    let x = w.mi_tables.as_mut().unwrap();
    x.x_edges[0] = Vec::new();
    let fresh = MiTables::new(x.x_edges.clone(), x.y_edges.clone(), true);
    w.mi_tables = Some(fresh);
    w.val_ring = Some(ValueRing::new(2, 2, 8, false));
    assert!(!w.has_valid_state());
}

// ------------------------------------------------------- the working space

/// The working space is taken from the thread, leaving it empty, and put back.
#[test]
fn the_working_space_is_lent_and_returned() {
    let mut scratch = (MiScratch::default(), RankScratch::default());
    scratch.1.xs = vec![1.0; 4];
    put_scratch(scratch);
    let taken = take_scratch();
    assert_eq!(taken.1.xs, [1.0; 4]);
    let empty = take_scratch();
    assert!(empty.1.xs.is_empty());
    put_scratch(taken);
    assert!(take_scratch().1.xs.same_bits(&vec![1.0; 4]));
}
