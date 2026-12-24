//! The settings' predicates and byte counts, the weights of a warm-up held
//! under a window, the edge learning that window ends in, and what a saved
//! state is refused for.

use super::*;
use crate::OnlineModel;

fn cfg() -> DependenceCfg {
    DependenceCfg::default()
}

/// Mutual information alone over a window of rows, two features and two
/// targets.
fn mi_window(warm: usize, window: usize) -> DependenceCfg {
    DependenceCfg {
        n_features: 2,
        n_targets: 2,
        measures: vec![DependenceMeasure::Mi],
        bins: 3,
        target_bins: 3,
        bin_warm_rows: Some(warm),
        window_rows: Some(window),
        ..cfg()
    }
}

#[test]
fn a_forgetting_factor_of_one_does_not_decay() {
    let c = DependenceCfg {
        decay: Decay::Lam(1.0),
        window_rows: Some(8),
        ..cfg()
    };
    assert!(!c.decays());
    c.validate().unwrap();
}

#[test]
fn the_most_target_bins_are_accepted_and_one_more_is_not() {
    let at = |target_bins| {
        DependenceCfg {
            n_features: 1,
            target_bins,
            bins: 2,
            max_state_bytes: Some(1 << 30),
            ..cfg()
        }
        .validate()
    };
    at(DEPENDENCE_MAX_BINS).unwrap();
    assert!(at(DEPENDENCE_MAX_BINS + 1).is_err());
}

#[test]
fn edges_given_for_one_side_still_leave_the_other_to_learn() {
    let c = DependenceCfg {
        bin_edges: Some(vec![vec![0.0]]),
        ..cfg()
    };
    assert!(!c.edges_all_fixed() && c.needs_warmup());
}

#[test]
fn a_warm_up_by_span_has_no_row_count_and_its_state_grows() {
    let c = DependenceCfg {
        bin_warm_span: Some(5.0),
        ..cfg()
    };
    assert_eq!(c.resolved_bin_warm_rows(), None);
    assert!(c.has_dynamic_state());
    let by_rows = DependenceCfg {
        bin_warm_rows: Some(5),
        ..cfg()
    };
    assert!(!by_rows.has_dynamic_state());
    let clock = DependenceCfg {
        window_clock: Some(5.0),
        ..cfg()
    };
    assert!(clock.has_dynamic_state());
}

#[test]
fn only_a_rank_window_holds_the_warm_up_for_mi() {
    let mi = mi_window(4, 8);
    assert!(!mi.warmup_reuses_value_ring());
    let both = DependenceCfg {
        measures: vec![DependenceMeasure::Mi, DependenceMeasure::Kendall],
        ..mi
    };
    assert!(both.warmup_reuses_value_ring());
}

#[test]
fn the_byte_counts_are_of_the_bins_and_counters_the_settings_ask() {
    let c = DependenceCfg {
        n_features: 2,
        measures: vec![DependenceMeasure::Mi],
        bin_edges: Some(vec![vec![0.0, 1.0], vec![0.0, 1.0, 2.0, 3.0]]),
        target_bin_edges: Some(vec![vec![0.0]]),
        ..cfg()
    };
    let tables = MiTables::max_bytes_for(2, 1, &[3, 5], &[2], false, false);
    assert_eq!(c.max_mi_table_bytes(), tables);
    let windowed = DependenceCfg {
        window_rows: Some(50),
        ..c.clone()
    };
    let ring = BinRing::bytes_for(50, 2, 1, false);
    assert_eq!(
        windowed.fixed_bytes(),
        windowed.base_bytes() + windowed.max_mi_table_bytes() + ring
    );
    let ranks = DependenceCfg {
        n_features: 2,
        n_targets: 3,
        measures: vec![
            DependenceMeasure::Kendall,
            DependenceMeasure::Spearman,
            DependenceMeasure::Xi,
        ],
        window_rows: Some(8),
        ..cfg()
    };
    assert_eq!(
        ranks.fixed_rank_bytes(),
        KendallCounters::bytes(2, 3) + 2 * 6 * 8
    );
}

/// The weights of `rows` `(weight, targets)`: their sum, and for each target
/// the sum, the sum of squares, the count and the count off weight 1 over the
/// rows that have it.
#[derive(Debug, Default, PartialEq)]
struct Sums {
    w: f64,
    tw: Vec<f64>,
    tw2: Vec<f64>,
    rows: Vec<u64>,
    non_unit: Vec<u64>,
}

fn sums(rows: &[(f64, [Option<f64>; 2])]) -> Sums {
    let mut s = Sums {
        w: 0.0,
        tw: vec![0.0; 2],
        tw2: vec![0.0; 2],
        rows: vec![0; 2],
        non_unit: vec![0; 2],
    };
    for &(w, y) in rows {
        s.w += w;
        for (t, v) in y.iter().enumerate() {
            if v.is_some() {
                s.tw[t] += w;
                s.tw2[t] += w * w;
                s.rows[t] += 1;
                s.non_unit[t] += u64::from(w != 1.0);
            }
        }
    }
    s
}

fn held(m: &Dependence) -> Sums {
    Sums {
        w: m.w_sum,
        tw: m.target_w.clone(),
        tw2: m.target_w2.clone(),
        rows: m.target_rows.clone(),
        non_unit: m.target_non_unit.clone(),
    }
}

fn row(i: usize) -> ([f64; 2], [Option<f64>; 2], f64) {
    let v = ((i * 7) % 11) as f64;
    let u = ((i * 5) % 13) as f64;
    let w = [1.0, 0.5, 2.0][i % 3];
    let y = [(i % 4 != 1).then_some(v + u), (i % 5 != 2).then_some(u - v)];
    ([v, u], y, w)
}

/// Through a warm-up of six rows under a window of four, and on: every row
/// reports the weights of the rows in the window before it, the state holds
/// those of the window after it, and once the edges are learned a row reads
/// what it would with the same edges given.
#[test]
fn a_windowed_warm_up_counts_the_rows_in_the_window() {
    let mut m = Dependence::new(mi_window(6, 4)).unwrap();
    let mut fixed: Option<Dependence> = None;
    let mut seen: Vec<(f64, [Option<f64>; 2])> = Vec::new();
    let mut fed = Vec::new();
    for i in 0..9 {
        let (x, y, w) = row(i);
        let before = sums(&seen[seen.len().saturating_sub(4)..]);
        let mut tw = Vec::new();
        assert!(m.target_n_eff_into(&mut tw));
        assert_eq!(tw, before.tw, "row {i}");
        let out = m.step(&x, &y, 1.0, w);
        assert_eq!(out.n_eff, before.w, "row {i}");
        seen.push((w, y));
        fed.push((x, y, w));
        assert_eq!(held(&m), sums(&seen[seen.len().saturating_sub(4)..]), "{i}");
        if let Some(f) = fixed.as_mut() {
            let want = f.step(&x, &y, 1.0, w);
            if i == 6 {
                assert!(want.pred.iter().any(|v| v.is_finite()));
                assert!(out.pred.same_bits(&want.pred), "{:?}", out.pred);
                assert_eq!(out.n_eff, want.n_eff);
            }
        }
        if i == 5 {
            let mt = m.mi_tables.as_ref().expect("learned at row 6");
            let mut f = Dependence::new(DependenceCfg {
                bin_edges: Some(mt.x_edges.clone()),
                target_bin_edges: Some(mt.y_edges.clone()),
                bin_warm_rows: None,
                ..mi_window(6, 4)
            })
            .unwrap();
            for (x, y, w) in &fed {
                f.step(x, y, 1.0, *w);
            }
            fixed = Some(f);
        }
    }
}

/// Under a window of clock units the rows that have left by the row's stamp
/// are out of the weight it reports, in the warm-up too.
#[test]
fn a_warm_up_under_a_clock_window_drops_the_rows_that_have_left() {
    let c = DependenceCfg {
        window_rows: None,
        window_clock: Some(5.0),
        ..mi_window(50, 4)
    };
    let mut m = Dependence::new(c).unwrap();
    let steps = [1.0, 1.0, 1.0, 4.0];
    let mut seen: Vec<(f64, f64, [Option<f64>; 2])> = Vec::new();
    let mut now = 0.0;
    for (i, d) in steps.into_iter().enumerate() {
        now += d;
        let (x, y, w) = row(i);
        let left: f64 = seen
            .iter()
            .filter(|(t, ..)| now - t < 5.0)
            .map(|&(_, w, _)| w)
            .sum();
        let out = m.step(&x, &y, d, w);
        assert_eq!(out.n_eff, left, "row {i}");
        seen.push((now, w, y));
    }
}

#[test]
fn the_smallest_normal_weight_is_a_row() {
    let mut m = Dependence::new(cfg()).unwrap();
    m.step(&[1.0], &[Some(1.0)], 1.0, f64::MIN_POSITIVE);
    assert_eq!(m.rows_learned, 1);
}

/// A weight a decay takes below the smallest normal number is 0, in the
/// total and in a target's, on a row of weight 0 and on one that teaches.
#[test]
fn a_weight_decayed_past_the_normal_range_is_zero() {
    let c = DependenceCfg {
        n_targets: 2,
        decay: Decay::Halflife(1.0),
        ..cfg()
    };
    let mut m = Dependence::new(c).unwrap();
    m.step(&[1.0], &[Some(1.0), Some(1.0)], 1.0, 1e-100);
    let mut still = m.clone();
    still.step(&[1.0], &[Some(1.0), Some(1.0)], 700.0, 0.0);
    assert_eq!((still.w_sum, still.target_w), (0.0, vec![0.0; 2]));
    // Target 1 is missing while the row that comes keeps the total up.
    m.step(&[1.0], &[Some(1.0), None], 700.0, 1.0);
    assert_eq!(m.target_w, [1.0, 0.0]);
}

/// Spearman's correlation asked alone is read.
#[test]
fn spearman_alone_is_read() {
    let c = DependenceCfg {
        measures: vec![DependenceMeasure::Spearman],
        window_rows: Some(8),
        ..cfg()
    };
    let mut m = Dependence::new(c).unwrap();
    for i in 0..5 {
        m.step(&[i as f64], &[Some((i * i) as f64)], 1.0, 1.0);
    }
    assert_eq!(m.predict(&[0.0], 1.0).pred, [1.0]);
}

#[test]
fn a_state_its_settings_could_not_write_is_refused() {
    let ranks = DependenceCfg {
        n_features: 2,
        n_targets: 3,
        measures: vec![DependenceMeasure::Spearman],
        window_rows: Some(8),
        ..cfg()
    };
    let mut m = Dependence::new(ranks).unwrap();
    for i in 0..5 {
        let v = i as f64;
        m.step(&[v, v + 1.0], &[Some(v), Some(-v), Some(v)], 1.0, 1.0);
    }
    assert!(m.has_valid_state());
    let mut bad = m.clone();
    bad.target_w[0] = -1.0;
    assert!(!bad.has_valid_state());
    let mut bad = m.clone();
    bad.mi_hold = Dependence::new(cfg()).unwrap().mi_hold;
    assert!(bad.mi_hold.is_some() && !bad.has_valid_state());
    let mut all = Dependence::new(cfg()).unwrap();
    all.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
    assert!(all.has_valid_state());
    all.bin_ring = Some(BinRing::new(1, 1, 8, false));
    assert!(!all.has_valid_state());
}

/// `fixed_bytes` is public and takes a configuration as it is: with no
/// measure to read it, a window of rows holds no ring.
#[test]
fn a_window_no_measure_reads_is_counted_as_no_ring() {
    let none = DependenceCfg {
        measures: Vec::new(),
        ..cfg()
    };
    let windowed = DependenceCfg {
        window_rows: Some(10),
        ..none.clone()
    };
    assert_eq!(windowed.fixed_bytes(), none.fixed_bytes());
}
