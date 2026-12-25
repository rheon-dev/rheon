//! The running sums, tables, counters and rings against their definitions
//! over the live rows; the bytes a row is projected to take; and the warm-up
//! held apart from a window.

use super::*;
use crate::OnlineModel;

const K: usize = 3;
const T: usize = 2;
/// A weight that swamps every other in a running sum: what is left after it
/// leaves can only be had by summing the window again.
const HEAVY: f64 = (1u64 << 60) as f64;

#[derive(Clone, Copy)]
struct Row {
    at: f64,
    x: [f64; K],
    y: [Option<f64>; T],
    w: f64,
}

/// Row `i`: quantised values with ties, targets missing now and then, and
/// weights 1, 2 and 3 with a heavy one every thirteenth row.
fn row(i: usize) -> ([f64; K], [Option<f64>; T], f64, f64) {
    let q = |m: usize, n: usize| ((i * m) % n) as f64 / 4.0 - 1.0;
    let x = [q(7, 11), q(5, 9), q(3, 13)];
    let y = [
        (i % 7 != 3).then_some(q(5, 11)),
        (i % 4 != 1).then_some(q(3, 7)),
    ];
    let w = if i % 13 == 5 {
        HEAVY
    } else {
        [1.0, 2.0, 3.0][i % 3]
    };
    let d = [1.0, 1.0, 2.0, 0.5][i % 4];
    (x, y, w, d)
}

fn x_edges() -> Vec<Vec<f64>> {
    vec![vec![0.0], vec![-0.5, 0.0, 0.5], vec![-0.25, 0.25]]
}

fn y_edges() -> Vec<Vec<f64>> {
    vec![vec![0.0], vec![-0.5, 0.25]]
}

fn base() -> DependenceCfg {
    DependenceCfg {
        n_features: K,
        n_targets: T,
        ..DependenceCfg::default()
    }
}

/// The tables of `rows` under edges `xe`, `ye`: weights and counts, pair
/// after pair, each pair's cells feature bin by target bin.
fn tables(rows: &[Row], xe: &[Vec<f64>], ye: &[Vec<f64>]) -> (Vec<f64>, Vec<u32>) {
    let bin = |e: &[f64], v: f64| e.iter().filter(|&&edge| edge <= v).count();
    let (mut w, mut c) = (Vec::new(), Vec::new());
    for (j, xj) in xe.iter().enumerate() {
        for (t, yt) in ye.iter().enumerate() {
            let by = yt.len() + 1;
            let mut cells = vec![0.0; (xj.len() + 1) * by];
            let mut counts = vec![0u32; cells.len()];
            for r in rows {
                let Some(v) = r.y[t] else { continue };
                let at = bin(xj, r.x[j]) * by + bin(yt, v);
                cells[at] += r.w;
                counts[at] += 1;
            }
            w.extend(cells);
            c.extend(counts);
        }
    }
    (w, c)
}

/// Kendall's counters for each pair, target-outer, by every pair of rows.
fn kendall(rows: &[Row], nt: usize) -> [Vec<i64>; 4] {
    let sign = |a: f64, b: f64| i64::from(a > b) - i64::from(a < b);
    let mut out: [Vec<i64>; 4] = std::array::from_fn(|_| vec![0; K * nt]);
    for t in 0..nt {
        for j in 0..K {
            let p = t * K + j;
            for (i, a) in rows.iter().enumerate() {
                for b in &rows[i + 1..] {
                    let (Some(ya), Some(yb)) = (a.y[t], b.y[t]) else {
                        continue;
                    };
                    let (sx, sy) = (sign(a.x[j], b.x[j]), sign(ya, yb));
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

/// Every running sum, table, counter and ring against `live`, the rows the
/// model should hold.
fn check(m: &Dependence, live: &[Row], windowed: bool, what: &str) {
    let nt = m.cfg.n_targets;
    let w: f64 = live.iter().map(|r| r.w).sum();
    assert_eq!(m.w_sum, w, "{what} w_sum");
    for t in 0..nt {
        let had = || live.iter().filter(|r| r.y[t].is_some());
        let tw: f64 = had().map(|r| r.w).sum();
        let tw2: f64 = had().map(|r| r.w * r.w).sum();
        assert_eq!(m.target_w[t], tw, "{what} target_w[{t}]");
        assert_eq!(m.target_w2[t], tw2, "{what} target_w2[{t}]");
        if windowed {
            let rows = had().count() as u64;
            assert_eq!(m.target_rows[t], rows, "{what} target_rows[{t}]");
        }
        let off = had().filter(|r| r.w != 1.0).count() as u64;
        assert_eq!(m.target_non_unit[t], off, "{what} non_unit[{t}]");
    }
    if let Some(mt) = &m.mi_tables {
        let (cells, counts) = tables(live, &mt.x_edges, &mt.y_edges[..nt]);
        assert_eq!(mt.weights, cells, "{what} cells");
        if windowed {
            assert_eq!(mt.counts, counts, "{what} counts");
        }
    }
    let xs: Vec<f64> = live.iter().flat_map(|r| r.x).collect();
    if let Some(vr) = &m.val_ring {
        assert_eq!(vr.len, live.len(), "{what} ring length");
        assert!(vr.xs.iter().eq(&xs), "{what} ring values");
    }
    if let Some(br) = &m.bin_ring {
        assert_eq!(br.len, live.len(), "{what} ring length");
        assert!(br.ws.iter().copied().eq(live.iter().map(|r| r.w)), "{what}");
    }
    if let Some(kd) = &m.kendall {
        let got = [&kd.s, &kd.n0, &kd.n1, &kd.n2];
        for (g, want) in got.into_iter().zip(kendall(live, nt)) {
            assert_eq!(g, &want, "{what} kendall");
        }
    }
}

/// A stream under a window of `rows` rows or `span` clock units, with fixed
/// edges, holds after every row exactly the rows the window keeps.
fn window_stream(cfg: DependenceCfg) {
    let nt = cfg.n_targets;
    let (rows, span) = (cfg.window_rows, cfg.window_clock);
    let cfg = DependenceCfg {
        bin_edges: cfg.has_mi().then(x_edges),
        target_bin_edges: cfg.has_mi().then(|| y_edges()[..nt].to_vec()),
        ..cfg
    };
    let mut m = Dependence::new(cfg).unwrap();
    let mut live: Vec<Row> = Vec::new();
    let mut now = 0.0;
    for i in 0..60 {
        let (x, y, w, d) = row(i);
        // A row of weight 0 every so often: the clock moves, nothing is learned.
        let w = if i % 11 == 9 { 0.0 } else { w };
        now += d;
        if let Some(span) = span {
            live.retain(|r| now - r.at < span);
        }
        m.step(&x, &y[..nt], d, w);
        if w > 0.0 {
            live.push(Row { at: now, x, y, w });
            if let Some(cap) = rows {
                let extra = live.len().saturating_sub(cap);
                live.drain(..extra);
            }
        }
        check(&m, &live, true, &format!("row {i}"));
    }
}

#[test]
fn a_row_window_holds_its_rows_with_and_without_ranks() {
    let ranked = vec![DependenceMeasure::Mi, DependenceMeasure::Kendall];
    for measures in [ranked, vec![DependenceMeasure::Mi]] {
        window_stream(DependenceCfg {
            measures,
            window_rows: Some(7),
            ..base()
        });
    }
}

#[test]
fn a_clock_window_holds_its_rows_with_and_without_ranks() {
    let ranked = vec![DependenceMeasure::Mi, DependenceMeasure::Kendall];
    for measures in [ranked, vec![DependenceMeasure::Mi]] {
        window_stream(DependenceCfg {
            measures,
            window_clock: Some(6.0),
            ..base()
        });
    }
}

/// One target takes the counters' own path over the ring's slices.
#[test]
fn a_window_of_one_target_counts_every_pair() {
    window_stream(DependenceCfg {
        n_targets: 1,
        measures: vec![DependenceMeasure::Kendall],
        window_rows: Some(7),
        ..base()
    });
}

/// The bytes a row is projected to take the state to are the bytes it takes
/// it to, before the warm-up ends, on the row that ends it, and after, with
/// rows leaving the window.
#[test]
fn a_row_takes_the_state_to_the_bytes_projected_for_it() {
    let ranked = vec![
        DependenceMeasure::Mi,
        DependenceMeasure::Kendall,
        DependenceMeasure::Spearman,
    ];
    let mi = DependenceCfg {
        measures: vec![DependenceMeasure::Mi],
        bins: 3,
        target_bins: 3,
        ..base()
    };
    let ranks = DependenceCfg {
        measures: ranked,
        ..mi.clone()
    };
    let ranked_again = ranks.clone();
    let cases = [
        DependenceCfg {
            window_rows: Some(7),
            bin_warm_span: Some(4.0),
            ..ranks.clone()
        },
        DependenceCfg {
            window_rows: Some(7),
            bin_warm_span: Some(4.0),
            ..mi.clone()
        },
        DependenceCfg {
            window_rows: Some(3),
            bin_warm_span: Some(9.0),
            ..mi.clone()
        },
        DependenceCfg {
            window_clock: Some(5.0),
            bin_warm_rows: Some(6),
            ..mi.clone()
        },
        DependenceCfg {
            window_clock: Some(3.0),
            bin_warm_span: Some(6.0),
            ..mi.clone()
        },
        DependenceCfg {
            window_clock: Some(5.0),
            bin_warm_rows: Some(6),
            ..ranks.clone()
        },
        DependenceCfg {
            window_clock: Some(5.0),
            bin_warm_span: Some(4.0),
            ..ranks
        },
        DependenceCfg {
            bin_warm_span: Some(5.0),
            ..mi.clone()
        },
        // The warm-up read from the rank window, not held apart.
        DependenceCfg {
            window_rows: Some(9),
            bin_warm_rows: Some(6),
            ..ranked_again
        },
    ];
    for (case, c) in cases.into_iter().enumerate() {
        let mut m = Dependence::new(c).unwrap();
        for i in 0..24 {
            let (x, y, _, d) = row(i);
            let at = m.place.as_ref().map(|p| p.peek(d));
            let projected = m.projected_bytes(at);
            m.step(&x, &y, d, 1.0);
            assert_eq!(projected, m.state_bytes(), "case {case}, row {i}");
        }
    }
}

/// While a column waits for its edges beside the built tables, a row adds its
/// held bytes to them, as projected.
#[test]
fn a_waiting_column_s_row_is_projected_with_the_hold() {
    let c = DependenceCfg {
        measures: vec![DependenceMeasure::Mi],
        bins: 3,
        target_bins: 3,
        bin_warm_span: Some(5.0),
        ..base()
    };
    let mut m = Dependence::new(c).unwrap();
    let mut waiting = 0;
    for i in 0..20 {
        let (x, y, _, d) = row(i);
        let at = m.place.as_ref().map(|p| p.peek(d));
        let projected = m.projected_bytes(at);
        let built = m.mi_tables.is_some();
        m.step(&x, &[y[0], None], d, 1.0);
        // The row that builds the tables is bounded by their most, not by
        // what they and the hold take; every row after it is exact.
        if built {
            assert_eq!(projected, m.state_bytes(), "row {i}");
        }
        waiting += usize::from(built && m.mi_hold.is_some());
    }
    assert!(waiting > 5);
}

// ------------------------------------------- reads of rows not yet trimmed

/// The live weights past `skip` front rows are those rows' sums, for a ring
/// of values and one of bins: total, per target, squares, and the count off
/// weight 1.
#[test]
fn live_weights_past_skipped_rows_are_their_sums() {
    let ranked = vec![DependenceMeasure::Mi, DependenceMeasure::Kendall];
    for measures in [ranked, vec![DependenceMeasure::Mi]] {
        let c = DependenceCfg {
            measures,
            window_rows: Some(9),
            bin_edges: Some(x_edges()),
            target_bin_edges: Some(y_edges()),
            ..base()
        };
        let mut m = Dependence::new(c).unwrap();
        let mut live = Vec::new();
        for i in 0..9 {
            let (x, y, _, d) = row(i);
            let w = [1.0, 0.5, 2.0][i % 3];
            m.step(&x, &y, d, w);
            live.push(Row { at: 0.0, x, y, w });
        }
        let (mut tw, mut tw2, mut nu) = (vec![9.0], vec![9.0], vec![9]);
        for skip in [1, 4] {
            let (w, tw, tw2, nu) = m.live_weights(None, skip, &mut tw, &mut tw2, &mut nu);
            let kept = &live[skip..];
            assert_eq!(w, kept.iter().map(|r| r.w).sum::<f64>());
            for t in 0..T {
                let had = || kept.iter().filter(|r| r.y[t].is_some());
                assert_eq!(tw[t], had().map(|r| r.w).sum::<f64>());
                assert_eq!(tw2[t], had().map(|r| r.w * r.w).sum::<f64>());
                assert_eq!(nu[t], had().filter(|r| r.w != 1.0).count() as u64);
            }
        }
    }
}

/// While mutual information alone warms up under a window, the live weights
/// are those of the held rows the window keeps at the stamp asked.
#[test]
fn live_weights_of_a_held_warm_up_are_the_window_s() {
    for (window_rows, window_clock) in [(Some(5), None), (None, Some(5.0))] {
        let c = DependenceCfg {
            measures: vec![DependenceMeasure::Mi],
            bin_warm_rows: Some(50),
            window_rows,
            window_clock,
            ..base()
        };
        let mut m = Dependence::new(c).unwrap();
        let mut held = Vec::new();
        let mut now = 0.0;
        for i in 0..11 {
            let (x, y, _, d) = row(i);
            let w = [1.0, 0.5, 2.0][i % 3];
            now += d;
            m.step(&x, &y, d, w);
            held.push(Row { at: now, x, y, w });
        }
        assert!(m.warming());
        let at = now + 2.0;
        let start = window_rows.map_or(0, |n| held.len() - n);
        let kept: Vec<Row> = held[start..]
            .iter()
            .filter(|r| window_clock.is_none_or(|s| at - r.at < s))
            .copied()
            .collect();
        let (mut tw, mut tw2, mut nu) = (vec![9.0], vec![9.0], vec![9]);
        let stamp = window_clock.map(|_| Stamp::from(at));
        let (w, tw, tw2, nu) = m.live_weights(stamp, 0, &mut tw, &mut tw2, &mut nu);
        assert_eq!(w, kept.iter().map(|r| r.w).sum::<f64>());
        for t in 0..T {
            let had = || kept.iter().filter(|r| r.y[t].is_some());
            assert_eq!(tw[t], had().map(|r| r.w).sum::<f64>());
            assert_eq!(tw2[t], had().map(|r| r.w * r.w).sum::<f64>());
            assert_eq!(nu[t], had().filter(|r| r.w != 1.0).count() as u64);
        }
    }
}

/// The state's own sums over a held warm-up: those of the rows its window
/// keeps after each row, by rows and by clock, with and without ranks.
#[test]
fn a_held_warm_up_s_sums_are_the_window_s() {
    let ranked = vec![DependenceMeasure::Mi, DependenceMeasure::Kendall];
    let mi = vec![DependenceMeasure::Mi];
    for (measures, window_rows, window_clock) in [
        (mi.clone(), Some(5), None),
        (mi, None, Some(5.0)),
        (ranked, Some(5), None),
    ] {
        let c = DependenceCfg {
            measures,
            // Past the window: held apart, never frozen here.
            bin_warm_rows: Some(50),
            window_rows,
            window_clock,
            ..base()
        };
        let mut m = Dependence::new(c).unwrap();
        let mut live: Vec<Row> = Vec::new();
        let mut now = 0.0;
        for i in 0..14 {
            let (x, y, _, d) = row(i);
            let w = if i % 6 == 4 {
                0.0
            } else {
                [1.0, 0.5, 2.0][i % 3]
            };
            now += d;
            if let Some(span) = window_clock {
                live.retain(|r| now - r.at < span);
            }
            m.step(&x, &y, d, w);
            if w > 0.0 {
                live.push(Row { at: now, x, y, w });
                if let Some(cap) = window_rows {
                    let extra = live.len().saturating_sub(cap);
                    live.drain(..extra);
                }
            }
            assert!(m.warming());
            check(&m, &live, true, &format!("row {i}"));
        }
    }
}

// ------------------------------------------------------- freezing the edges

/// Mutual information's warm-up frozen under a window: the edges are the
/// quantiles of the rows held, the tables those of the rows still in the
/// window, with and without ranks.
#[test]
fn a_window_s_frozen_warm_up_is_its_rows_under_their_own_edges() {
    let ranked = vec![DependenceMeasure::Mi, DependenceMeasure::Kendall];
    let mi = vec![DependenceMeasure::Mi];
    for (measures, window_rows, window_clock, warm) in [
        (mi.clone(), Some(6), None, 6),
        (mi.clone(), Some(4), None, 9),
        (mi, None, Some(5.0), 9),
        (ranked, Some(9), None, 9),
    ] {
        let windowed_ranks = measures.len() == 2;
        let c = DependenceCfg {
            measures,
            bins: 3,
            target_bins: 3,
            bin_warm_rows: Some(warm),
            window_rows,
            window_clock,
            ..base()
        };
        let mut m = Dependence::new(c).unwrap();
        let mut seen: Vec<Row> = Vec::new();
        let mut now = 0.0;
        for i in 0..warm {
            let (x, y, _, d) = row(i);
            let w = [1.0, 0.5, 2.0][i % 3];
            now += d;
            m.step(&x, &y, d, w);
            seen.push(Row { at: now, x, y, w });
        }
        let start = window_rows.map_or(0, |n| seen.len() - n);
        let live: Vec<Row> = seen[start..]
            .iter()
            .filter(|r| window_clock.is_none_or(|s| now - r.at < s))
            .copied()
            .collect();
        // A rank window's edges come from the window's rows, a held one's
        // from every row held.
        let from = if windowed_ranks { &live } else { &seen };
        let quantiles = |values: Vec<(f64, f64)>| {
            let mut values = values;
            crate::edges_from(BinRule::Quantile, 3, &mut values)
        };
        let xe: Vec<Vec<f64>> = (0..K)
            .map(|j| quantiles(from.iter().map(|r| (r.x[j], r.w)).collect()))
            .collect();
        let ye: Vec<Vec<f64>> = (0..T)
            .map(|t| {
                let v = |r: &Row| (r.y[t].unwrap_or(f64::NAN), r.w);
                quantiles(from.iter().map(v).collect())
            })
            .collect();
        let mt = m.mi_tables.as_ref().expect("frozen at the warm-up's end");
        assert_eq!((&mt.x_edges, &mt.y_edges), (&xe, &ye), "{window_rows:?}");
        check(&m, &live, true, "frozen");
        assert!(m.mi_hold.is_none());
    }
}

/// Without a window, a frozen warm-up is every row held, replayed in order
/// with its decay: the tables, edges and sums of a model given those edges
/// from the start.
#[test]
fn a_decayed_warm_up_replays_as_if_its_edges_were_given() {
    let learns = DependenceCfg {
        measures: vec![DependenceMeasure::Mi],
        bins: 3,
        target_bins: 3,
        bin_warm_rows: Some(8),
        decay: Decay::Halflife(3.0),
        ..base()
    };
    let mut m = Dependence::new(learns.clone()).unwrap();
    let mut fed = Vec::new();
    let mut fixed: Option<Dependence> = None;
    for i in 0..20 {
        let (x, y, _, d) = row(i);
        let w = if i % 5 == 3 {
            0.0
        } else {
            [1.0, 0.5, 2.0][i % 3]
        };
        m.step(&x, &y, d, w);
        fed.push((x, y, d, w));
        if let Some(f) = fixed.as_mut() {
            f.step(&x, &y, d, w);
        } else if let (Some(mt), None) = (&m.mi_tables, &m.mi_hold) {
            let mut f = Dependence::new(DependenceCfg {
                bin_edges: Some(mt.x_edges.clone()),
                target_bin_edges: Some(mt.y_edges.clone()),
                bin_warm_rows: None,
                ..learns.clone()
            })
            .unwrap();
            for (x, y, d, w) in &fed {
                f.step(x, y, *d, *w);
            }
            fixed = Some(f);
        }
        if let Some(f) = &fixed {
            let near = |a: &[f64], b: &[f64]| {
                a.iter()
                    .zip(b)
                    .all(|(a, b)| (a - b).abs() <= 1e-12 * a.abs().max(1.0))
            };
            let (a, b) = (m.mi_tables.as_ref().unwrap(), f.mi_tables.as_ref().unwrap());
            let scaled = |t: &MiTables| t.weights.iter().map(|w| w * t.scale).collect::<Vec<_>>();
            assert!(near(&scaled(a), &scaled(b)), "row {i}");
            assert!(near(&m.target_w, &f.target_w), "row {i}");
            assert!(near(&m.target_w2, &f.target_w2), "row {i}");
            assert!((m.w_sum - f.w_sum).abs() < 1e-12, "row {i}");
        }
    }
    assert!(fixed.is_some());
}

/// Before the edges are learned the weights decay as after, a row of weight 0
/// moving the clock alone.
#[test]
fn a_warm_up_decays_its_weights() {
    let c = DependenceCfg {
        measures: vec![DependenceMeasure::Mi],
        bin_warm_rows: Some(50),
        decay: Decay::Halflife(2.0),
        ..base()
    };
    let mut m = Dependence::new(c).unwrap();
    let (mut w_sum, mut tw, mut tw2) = (0.0, [0.0; T], [0.0; T]);
    for i in 0..12 {
        let (x, y, _, d) = row(i);
        let w = if i % 5 == 2 {
            0.0
        } else {
            [1.0, 0.5, 2.0][i % 3]
        };
        m.step(&x, &y, d, w);
        let lam = 0.5f64.powf(d / 2.0);
        w_sum = w_sum * lam + w;
        for t in 0..T {
            tw[t] *= lam;
            tw2[t] *= lam * lam;
            if y[t].is_some() {
                tw[t] += w;
                tw2[t] += w * w;
            }
        }
        assert!((m.w_sum - w_sum).abs() < 1e-12, "row {i}");
        for t in 0..T {
            assert!((m.target_w[t] - tw[t]).abs() < 1e-12, "row {i}");
            assert!((m.target_w2[t] - tw2[t]).abs() < 1e-12, "row {i}");
        }
    }
    assert!(m.warming());
}

/// A sum at the smallest normal number is kept, and only one below it is 0:
/// on a row of weight 0 and on one that teaches.
#[test]
fn a_decayed_sum_is_dropped_only_below_the_normal_range() {
    let min = f64::MIN_POSITIVE;
    let halving = DependenceCfg {
        decay: Decay::Halflife(1.0),
        ..DependenceCfg::default()
    };
    // The total and a target's sum at twice the smallest normal, halved.
    let mut m = Dependence::new(halving.clone()).unwrap();
    m.step(&[1.0], &[Some(1.0)], 1.0, 2.0 * min);
    let mut taught = m.clone();
    m.step(&[1.0], &[Some(1.0)], 1.0, 0.0);
    assert_eq!((m.w_sum, m.target_w[0]), (min, min));
    taught.step(&[1.0], &[Some(1.0)], 1.0, min);
    assert_eq!((taught.w_sum, taught.target_w[0]), (2.0 * min, 2.0 * min));
    // A sum of squares at four times it, quartered: weight 2^-510.
    let w = 2.0 * min.sqrt();
    let mut m = Dependence::new(halving.clone()).unwrap();
    m.step(&[1.0], &[Some(1.0)], 1.0, w);
    assert_eq!(m.target_w2[0], 4.0 * min);
    let mut taught = m.clone();
    m.step(&[1.0], &[Some(1.0)], 1.0, 0.0);
    assert_eq!(m.target_w2[0], min);
    taught.step(&[1.0], &[Some(1.0)], 1.0, min.sqrt());
    assert_eq!(taught.target_w2[0], 2.0 * min);
}

/// The factor rows of weight 0 leave for the next held row is dropped only
/// below the normal range.
#[test]
fn a_held_factor_is_dropped_only_below_the_normal_range() {
    let c = DependenceCfg {
        bin_warm_rows: Some(50),
        decay: Decay::Halflife(1.0),
        ..DependenceCfg::default()
    };
    let mut m = Dependence::new(c).unwrap();
    m.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
    let pending = |m: &Dependence| m.mi_hold.as_ref().unwrap().pending_lam;
    m.step(&[1.0], &[Some(1.0)], 1022.0, 0.0);
    assert_eq!(pending(&m), f64::MIN_POSITIVE);
    m.step(&[1.0], &[Some(1.0)], 1.0, 0.0);
    assert_eq!(pending(&m), 0.0);
}

// ------------------------------------------------------------ cancellation

/// A window of two rows over one pair: the oldest leaves on the third step.
fn two_rows(measures: Vec<DependenceMeasure>, weights: &[f64]) -> Dependence {
    let c = DependenceCfg {
        measures,
        bin_edges: Some(vec![vec![0.0]]),
        target_bin_edges: Some(vec![vec![0.0]]),
        window_rows: Some(2),
        ..DependenceCfg::default()
    };
    let mut m = Dependence::new(c).unwrap();
    for &w in weights {
        m.step(&[1.0], &[Some(1.0)], 1.0, w);
    }
    m
}

const RINGS: [&[DependenceMeasure]; 2] = [
    &[DependenceMeasure::Mi],
    &[DependenceMeasure::Mi, DependenceMeasure::Kendall],
];

/// A row that leaves is subtracted, and the window is summed again only where
/// the subtraction cancels more than 1e8 to 1.
#[test]
fn an_eviction_subtracts_and_sums_again_only_past_the_ratio() {
    for ring in RINGS {
        // Little cancels: the running difference stays, the bits a fresh sum
        // would not give.
        let m = two_rows(ring.to_vec(), &[0.7, 0.1, 0.2]);
        let run = (0.7 + 0.1) - 0.7 + 0.2;
        assert_ne!(run, 0.1 + 0.2);
        assert_eq!(m.w_sum, run);
        assert_eq!(m.target_w[0], run);
        let squares = (0.7 * 0.7 + 0.1 * 0.1) - 0.7 * 0.7 + 0.2 * 0.2;
        assert_ne!(squares, 0.1 * 0.1 + 0.2 * 0.2);
        assert_eq!(m.target_w2[0], squares);
        // Much cancels: what is left is summed again, exactly.
        let small = 1e-9;
        let m = two_rows(ring.to_vec(), &[1.0, small, small]);
        assert_ne!((1.0 + small) - 1.0, small);
        assert_eq!(m.w_sum, small + small);
        assert_eq!(m.target_w[0], small + small);
        assert_eq!(m.target_w2[0], small * small + small * small);
        // And a sum of squares that cancels to a positive remainder.
        let small = 1e-5;
        let m = two_rows(ring.to_vec(), &[1.0, small, small]);
        assert_ne!((1.0 + small * small) - 1.0, small * small);
        assert_eq!(m.target_w2[0], small * small + small * small);
    }
}

/// The squares' ratio is taken against their remainder: a large square that
/// leaves a smaller one by less than 1e8 to 1 is subtracted.
#[test]
fn a_large_square_under_the_ratio_is_subtracted() {
    let (big, left, next) = (1e5, 100.1, 200.0);
    let kept = (big * big + left * left) - big * big;
    assert_ne!(kept, left * left);
    for ring in RINGS {
        let m = two_rows(ring.to_vec(), &[big, left, next]);
        assert_eq!(m.target_w2[0], kept + next * next);
    }
}

/// The ratio is strict: a subtraction cancelling exactly 1e8 to 1 is kept.
#[test]
fn an_eviction_at_the_ratio_itself_keeps_the_difference() {
    let (big, left) = (1e8, 1.0 + 1e-10);
    assert_eq!((big + left) - big, 1.0);
    let (big2, left2) = (10_000.0f64, 1.0 + 1e-12);
    for ring in RINGS {
        // The total and the target's sum: the third row adds to the kept 1.
        let m = two_rows(ring.to_vec(), &[big, left, 1.0]);
        assert_eq!((m.w_sum, m.target_w[0]), (2.0, 2.0));
        // The sum of squares: `w² = 1e8` leaving `1` behind.
        let m = two_rows(ring.to_vec(), &[big2, left2, 1.0]);
        let kept = (big2 * big2 + left2 * left2) - big2 * big2;
        assert_eq!(kept, 1.0);
        assert_ne!(left2 * left2, 1.0);
        assert_eq!(m.target_w2[0], 2.0);
    }
}

/// A target with no row left in the window has weight exactly 0.
#[test]
fn a_target_that_leaves_the_window_weighs_nothing() {
    for ring in RINGS {
        let mut m = two_rows(ring.to_vec(), &[0.1, 0.2]);
        m.step(&[1.0], &[None], 1.0, 0.3);
        m.step(&[1.0], &[None], 1.0, 0.7);
        assert_eq!((m.target_rows[0], m.target_w[0]), (0, 0.0));
        assert_eq!(m.target_w2[0], 0.0);
        assert!(m.w_sum > 0.0);
    }
}
