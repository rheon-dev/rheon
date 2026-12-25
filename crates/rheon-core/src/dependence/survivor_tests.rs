//! Equality field by field, the settings' predicates and bounds, the warm-up
//! count given explicit edges or a tight cap, and what the model answers
//! through [`OnlineModel`].

use super::*;
use crate::OnlineModel;

const ALL: [DependenceMeasure; 5] = [
    DependenceMeasure::Mi,
    DependenceMeasure::MiMm,
    DependenceMeasure::Spearman,
    DependenceMeasure::Kendall,
    DependenceMeasure::Xi,
];

fn cfg() -> DependenceCfg {
    DependenceCfg::default()
}

/// Mutual information alone, with the edges given.
fn fixed_mi(n_features: usize, n_targets: usize) -> DependenceCfg {
    DependenceCfg {
        n_features,
        n_targets,
        measures: vec![DependenceMeasure::Mi],
        bin_edges: Some(vec![vec![0.0]; n_features]),
        target_bin_edges: Some(vec![vec![0.0]; n_targets]),
        ..cfg()
    }
}

// ---------------------------------------------------------------- equality

/// A model is equal to another only where every field of its state is.
#[test]
fn a_model_differing_in_any_one_field_is_not_equal() {
    let mut base = Dependence::new(fixed_mi(1, 1)).unwrap();
    base.step(&[1.0], &[Some(-1.0)], 1.0, 1.0);
    assert_eq!(base.clone(), base);
    type Change = fn(&mut Dependence);
    let changes: [(&str, Change); 22] = [
        ("cfg", |m| m.cfg.min_weight = 1.0),
        ("w_sum", |m| m.w_sum += 1.0),
        ("target_w", |m| m.target_w[0] += 1.0),
        ("target_rows", |m| m.target_rows[0] += 1),
        ("target_non_unit", |m| m.target_non_unit[0] += 1),
        ("target_w2", |m| m.target_w2[0] += 1.0),
        ("rows_learned", |m| m.rows_learned += 1),
        ("mi_tables", |m| m.mi_tables = None),
        ("mi_hold", |m| {
            m.mi_hold = Some(MiHold::new(1, 1, 2, false, false))
        }),
        ("bin_ring", |m| {
            m.bin_ring = Some(BinRing::new(1, 1, 2, false))
        }),
        ("val_ring", |m| {
            m.val_ring = Some(ValueRing::new(1, 1, 2, false))
        }),
        ("kendall", |m| m.kendall = Some(KendallCounters::new(1, 1))),
        ("held_spearman", |m| m.held_spearman.0.push(1.0)),
        ("held_xi", |m| m.held_xi.0.push(1.0)),
        ("rows_since_rank", |m| m.rows_since_rank += 1),
        ("rank_since", |m| m.rank_since = Some(Since::default())),
        ("ranked_rows", |m| m.ranked_rows += 1),
        ("ranked_tw", |m| m.ranked_tw.push(1.0)),
        ("place", |m| m.place = Some(Place::default())),
        ("cap_over", |m| m.cap_over = Some(1)),
        ("cap_warned", |m| m.cap_warned = true),
        ("cap_warning", |m| m.cap_warning = Some(1)),
    ];
    for (field, change) in changes {
        let mut other = base.clone();
        change(&mut other);
        assert!(other != base, "{field}");
        assert!(base != other, "{field}");
    }
}

/// Held warm-up rows are equal only where every column, weight, factor, stamp
/// and count is, a missing target (NaN) equal to a missing one.
#[test]
fn held_rows_differing_in_any_one_field_are_not_equal() {
    let mut base = MiHold::new(1, 1, 4, true, true);
    base.push(&[1.0], &[f64::NAN], 2.0, Some(0.5), Some(Stamp::from(1.0)));
    assert_eq!(base.clone(), base);
    type Change = fn(&mut MiHold);
    let changes: [(&str, Change); 8] = [
        ("rows", |h| h.rows += 1),
        ("xs", |h| h.xs[0] = 3.0),
        ("ys", |h| h.ys[0] = 3.0),
        ("ws", |h| h.ws[0] = 3.0),
        ("lams", |h| h.lams[0] = 0.25),
        ("stamps", |h| h.stamps[0] = Stamp::from(2.0)),
        ("pending_lam", |h| h.pending_lam = 0.5),
        ("first_stamp", |h| h.first_stamp = Some(Stamp::from(0.0))),
    ];
    for (field, change) in changes {
        let mut other = base.clone();
        change(&mut other);
        assert!(other != base, "{field}");
    }
}

/// A ring of rows is equal only where the count, every column's length and
/// bits, and the stamps are.
#[test]
fn rings_differing_in_any_one_field_are_not_equal() {
    let mut base = ValueRing::new(1, 1, 4, true);
    base.push(&[1.0], &[f64::NAN], 2.0, Some(Stamp::from(1.0)));
    assert_eq!(base.clone(), base);
    type Change = fn(&mut ValueRing);
    let changes: [(&str, Change); 8] = [
        ("len", |r| r.len += 1),
        ("xs length", |r| r.xs.push_back(1.0)),
        ("xs bits", |r| r.xs[0] = 3.0),
        ("ys length", |r| r.ys.push_back(1.0)),
        ("ys bits", |r| r.ys[0] = 3.0),
        ("ws length", |r| r.ws.push_back(1.0)),
        ("ws bits", |r| r.ws[0] = 3.0),
        ("stamps", |r| r.stamps[0] = Stamp::from(2.0)),
    ];
    for (field, change) in changes {
        let mut other = base.clone();
        change(&mut other);
        assert!(other != base, "{field}");
        assert!(base != other, "{field}");
    }
}

#[test]
fn held_ranks_are_equal_by_their_bits() {
    let nan = HeldFloats(vec![f64::NAN, 1.0]);
    assert_eq!(nan.clone(), nan);
    assert!(HeldFloats(vec![0.5, 1.0]) != HeldFloats(vec![0.25, 1.0]));
}

// ---------------------------------------------------------------- settings

#[test]
fn each_measure_has_its_spec_word() {
    let words = ALL.map(DependenceMeasure::as_str);
    assert_eq!(words, ["mi", "mi_mm", "spearman", "kendall", "xi"]);
}

/// Each predicate is true for its own measure and false for the others.
#[test]
fn each_predicate_reads_only_its_own_measure() {
    use DependenceMeasure::{Kendall, MiMm, Spearman, Xi};
    for m in ALL {
        let c = DependenceCfg {
            measures: vec![m],
            ..cfg()
        };
        assert_eq!(c.has_mi_mm(), m == MiMm, "{m:?}");
        assert_eq!(c.has_kendall(), m == Kendall, "{m:?}");
        assert_eq!(c.has_spearman(), m == Spearman, "{m:?}");
        assert_eq!(c.has_xi(), m == Xi, "{m:?}");
    }
}

/// Given edges decide a side's bin count, one more than its edges: nine edges
/// beside two bins ask `ceil(125 * 10^2 / 32)` = 391 warm-up rows.
#[test]
fn given_edges_count_one_bin_more_than_they_are() {
    let nine = vec![(0..9).map(f64::from).collect::<Vec<_>>()];
    let features = DependenceCfg {
        bin_edges: Some(nine.clone()),
        target_bins: 2,
        ..cfg()
    };
    assert_eq!(features.resolved_bin_warm_rows(), Some(391));
    let targets = DependenceCfg {
        target_bin_edges: Some(nine),
        bins: 2,
        ..cfg()
    };
    assert_eq!(targets.resolved_bin_warm_rows(), Some(391));
}

/// Bytes a held row takes, one feature and one target without a clock.
const ROW: u64 = 24;

/// The derived warm-up is the rows that fit under the cap beside the model's
/// own bytes, and where nothing fits past them the cap is left to refuse the
/// settings: it does not shrink the warm-up.
#[test]
fn a_tight_cap_shortens_the_derived_warm_up() {
    let base = STRUCT_BYTES + 24;
    let at = |cap| {
        DependenceCfg {
            max_state_bytes: Some(cap),
            ..cfg()
        }
        .resolved_bin_warm_rows()
    };
    assert_eq!(at(base + 5 * ROW), Some(5));
    // Exactly the model's own bytes, and fewer: no room to count rows in.
    assert_eq!(at(base), Some(1280));
    assert_eq!(at(base - 1), Some(1280));
}

/// A warm-up held beside a rank window is read from the window where it fits
/// in it, and counts nothing against the cap; without a row window it is held
/// apart and shortened to fit.
#[test]
fn a_rank_row_window_holds_the_warm_up_and_a_clock_window_does_not() {
    let kendall_bytes = 32;
    let base = STRUCT_BYTES + 24 + kendall_bytes;
    let ranks = DependenceCfg {
        measures: vec![DependenceMeasure::Mi, DependenceMeasure::Kendall],
        ..cfg()
    };
    let by_clock = DependenceCfg {
        window_clock: Some(10.0),
        max_state_bytes: Some(base + 5 * (ROW + std::mem::size_of::<Stamp>() as u64)),
        ..ranks.clone()
    };
    assert_eq!(by_clock.resolved_bin_warm_rows(), Some(5));
    // 100 rows of ring are 2400 bytes; the warm-up is the window's rows.
    let by_rows = DependenceCfg {
        window_rows: Some(100),
        max_state_bytes: Some(base + 100 * ROW + 5 * ROW),
        ..ranks
    };
    assert_eq!(by_rows.resolved_bin_warm_rows(), Some(100));
}

/// Mutual information alone keeps bins in its window, not values: the cap
/// leaves it its hold beside the model's own bytes.
#[test]
fn a_window_without_ranks_holds_no_values_against_the_warm_up() {
    let c = DependenceCfg {
        window_rows: Some(100),
        max_state_bytes: Some(STRUCT_BYTES + 24 + 5 * ROW),
        ..cfg()
    };
    assert_eq!(c.resolved_bin_warm_rows(), Some(5));
}

#[test]
fn a_model_counts_each_target_on_its_struct() {
    let c = DependenceCfg {
        n_targets: 3,
        ..cfg()
    };
    assert_eq!(c.base_bytes(), STRUCT_BYTES + 3 * 24);
}

/// The learned shares are counted where edges are learned again from a
/// window's values: a window, ranks to hold them, and edges to learn.
#[test]
fn the_shares_are_counted_only_where_edges_are_learned_again() {
    let bytes = |c: &DependenceCfg| c.max_mi_table_bytes();
    let tables = |windowed, relearns| MiTables::max_bytes_for(1, 1, &[3], &[3], windowed, relearns);
    assert!(tables(true, true) > tables(true, false));
    let three = DependenceCfg {
        measures: vec![DependenceMeasure::Mi],
        bins: 3,
        target_bins: 3,
        ..cfg()
    };
    let ranked = vec![DependenceMeasure::Mi, DependenceMeasure::Kendall];
    let mi_window = DependenceCfg {
        window_rows: Some(9),
        ..three.clone()
    };
    assert_eq!(bytes(&mi_window), tables(true, false));
    let both = DependenceCfg {
        measures: ranked,
        window_rows: Some(9),
        ..three.clone()
    };
    assert_eq!(bytes(&both), tables(true, true));
    let fixed = DependenceCfg {
        bin_edges: Some(vec![vec![0.0, 1.0]]),
        target_bin_edges: Some(vec![vec![0.0, 1.0]]),
        ..both
    };
    assert_eq!(bytes(&fixed), tables(true, false));
    assert_eq!(bytes(&three), tables(false, false));
}

/// Every bound of `validate` is inclusive: its smallest and largest value are
/// accepted, and the next past it refused.
#[test]
fn each_bound_accepts_its_own_value() {
    let mi = DependenceCfg {
        measures: vec![DependenceMeasure::Mi],
        ..cfg()
    };
    let big = |bins, target_bins| {
        DependenceCfg {
            bins,
            target_bins,
            bin_warm_rows: Some(10),
            max_state_bytes: Some(1 << 30),
            ..mi.clone()
        }
        .validate()
    };
    big(2, 2).unwrap();
    big(DEPENDENCE_MAX_BINS, 2).unwrap();
    assert!(big(DEPENDENCE_MAX_BINS + 1, 2).is_err());
    big(2, DEPENDENCE_MAX_BINS).unwrap();
    assert!(big(2, DEPENDENCE_MAX_BINS + 1).is_err());
    assert!(big(1, 2).is_err());
    assert!(big(2, 1).is_err());

    let window = |rows| {
        DependenceCfg {
            window_rows: Some(rows),
            ..mi.clone()
        }
        .validate()
    };
    window(2).unwrap();
    assert!(window(1).is_err());
    let warm = |rows| {
        DependenceCfg {
            bin_warm_rows: Some(rows),
            ..mi.clone()
        }
        .validate()
    };
    warm(2).unwrap();
    assert!(warm(1).is_err());

    let fixed = fixed_mi(1, 1);
    let at = |cap| {
        DependenceCfg {
            max_state_bytes: Some(cap),
            ..fixed.clone()
        }
        .validate()
    };
    let needs = fixed.fixed_bytes();
    at(needs).unwrap();
    assert!(at(needs - 1).is_err());
}

/// Every binning setting is refused on its own where no measure bins.
#[test]
fn any_binning_setting_without_mi_is_refused() {
    let ranks = DependenceCfg {
        measures: vec![DependenceMeasure::Kendall],
        window_rows: Some(8),
        ..cfg()
    };
    ranks.validate().unwrap();
    let edges = vec![vec![0.0]];
    let each = [
        DependenceCfg {
            bin_edges: Some(edges.clone()),
            ..ranks.clone()
        },
        DependenceCfg {
            target_bin_edges: Some(edges),
            ..ranks.clone()
        },
        DependenceCfg {
            bin_warm_rows: Some(5),
            ..ranks.clone()
        },
        DependenceCfg {
            bin_warm_span: Some(5.0),
            ..ranks
        },
    ];
    for c in each {
        let why = c.validate().unwrap_err();
        assert!(why.contains("binning settings"), "{why}");
    }
}

// ------------------------------------------------------------- the model

#[test]
fn a_model_says_its_shape() {
    let c = DependenceCfg {
        n_features: 5,
        n_targets: 2,
        measures: vec![
            DependenceMeasure::Mi,
            DependenceMeasure::MiMm,
            DependenceMeasure::Kendall,
        ],
        window_rows: Some(8),
        ..cfg()
    };
    let mut m = Dependence::new(c).unwrap();
    assert_eq!((m.n_features(), m.n_targets(), m.n_outputs()), (5, 2, 30));
    m.set_state_cap(Some(123_456));
    assert_eq!(m.cfg().max_state_bytes, Some(123_456));
    assert_eq!(m.cfg().cap(), 123_456);
}

/// A state that grows with a clock window reports what it holds, its cap, and
/// what one row more would add; one the settings bound reports neither.
#[test]
fn only_a_growing_state_reports_what_it_holds() {
    let fixed = Dependence::new(fixed_mi(1, 1)).unwrap();
    assert_eq!(fixed.held_state(), None);
    assert_eq!(fixed.state_row_bytes(), None);
    let c = DependenceCfg {
        measures: vec![DependenceMeasure::Kendall],
        window_clock: Some(50.0),
        max_state_bytes: Some(100_000),
        ..cfg()
    };
    let mut m = Dependence::new(c).unwrap();
    for i in 0..3 {
        m.step(&[f64::from(i)], &[Some(1.0)], 1.0, 1.0);
    }
    assert_eq!(m.held_state(), Some((m.state_bytes(), 100_000)));
    let row = 3 * 8 + std::mem::size_of::<Stamp>() as u64;
    assert_eq!(m.state_row_bytes(), Some(row));
}

/// Warming is mutual information waiting for its edges, and nothing else.
#[test]
fn warming_ends_when_the_edges_are_learned() {
    let learns = DependenceCfg {
        measures: vec![DependenceMeasure::Mi],
        bin_warm_rows: Some(3),
        ..cfg()
    };
    let mut m = Dependence::new(learns).unwrap();
    let mut said = Vec::new();
    for i in 0..4 {
        let out = m.step(&[f64::from(i)], &[Some(f64::from(i))], 1.0, 1.0);
        said.push(out.withheld);
        assert_eq!(m.warming(), i < 2, "after row {i}");
    }
    let warm = crate::Reason::WarmRows;
    assert_eq!(said[..3], [warm, warm, warm]);
    let ranks = DependenceCfg {
        measures: vec![DependenceMeasure::Kendall],
        window_rows: Some(8),
        ..cfg()
    };
    assert!(!Dependence::new(ranks).unwrap().warming());
    assert!(!Dependence::new(fixed_mi(1, 1)).unwrap().warming());
}

/// A read its rows do not identify is named so.
#[test]
fn a_null_read_is_named_not_identified() {
    let mut m = Dependence::new(fixed_mi(1, 1)).unwrap();
    let out = m.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
    assert!(out.pred[0].is_nan());
    assert_eq!(out.withheld, crate::Reason::NotIdentified);
}
