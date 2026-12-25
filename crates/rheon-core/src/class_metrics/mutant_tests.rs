//! The reliability bins and the accumulators' counts on rows whose sums are
//! exact in binary, what a row is skipped for, and ROC-AUC and average
//! precision where one class's scores all sit above or below the other's.

use super::*;

/// `(score, label, weight)`; every product and sum of them is exact.
const ROWS: [(f64, f64, f64); 5] = [
    (0.125, 1.0, 3.0),
    (0.0625, 0.0, 1.0),
    (0.5625, 0.0, 2.0),
    (0.6875, 1.0, 6.0),
    (1.0, 1.0, 0.5),
];

fn bins(rows: &[(f64, f64, f64)]) -> ReliabilityBins {
    let mut b = ReliabilityBins::new(4, None).unwrap();
    for &(p, y, w) in rows {
        b.update(p, y, w).unwrap();
    }
    b
}

fn row(i: usize, n: u64, w: f64, means: Option<(f64, f64)>) -> ReliabilityBinRow {
    ReliabilityBinRow {
        bin: i,
        bin_lo: i as f64 / 4.0,
        bin_hi: (i as f64 + 1.0) / 4.0,
        n,
        weight_sum: w,
        mean_pred: means.map(|m| m.0),
        mean_actual: means.map(|m| m.1),
        abs_gap: means.map(|m| (m.1 - m.0).abs()),
    }
}

#[test]
fn each_bin_holds_its_rows_weighted_sums() {
    let b = bins(&ROWS);
    assert_eq!(b.n_bins(), 4);
    assert_eq!(b.n(), 5);
    assert_eq!(b.weight_sum(), 12.5);
    let want = [
        row(0, 2, 4.0, Some((0.4375 / 4.0, 3.0 / 4.0))),
        row(1, 0, 0.0, None),
        row(2, 2, 8.0, Some((5.25 / 8.0, 6.0 / 8.0))),
        row(3, 1, 0.5, Some((1.0, 1.0))),
    ];
    assert_eq!(b.rows(), want);
    // The first bin's gap is the widest: 3/4 - 7/64.
    assert_eq!(b.mce(), Some(0.640625));
    assert!((b.ece().unwrap() - (0.32 * 0.640625 + 0.64 * 0.09375)).abs() < 1e-15);
    let empty = bins(&[]);
    assert_eq!((empty.ece(), empty.mce()), (None, None));
}

#[test]
fn merged_bins_are_the_bins_of_all_the_rows() {
    let mut left = bins(&ROWS[..3]);
    left.merge(&bins(&[ROWS[3], ROWS[4], ROWS[0]])).unwrap();
    let whole = bins(&[ROWS[0], ROWS[1], ROWS[2], ROWS[3], ROWS[4], ROWS[0]]);
    assert_eq!(left, whole);
}

#[test]
fn a_row_without_weight_or_out_of_bound_is_not_counted() {
    let mut b = bins(&ROWS);
    let before = b.clone();
    for (p, y, w) in [
        // No weight, so the label is not looked at.
        (0.5, 1.0, 0.0),
        (0.5, 2.0, 0.0),
        (0.5, 1.0, -1.0),
        (0.5, 1.0, f64::NAN),
        (0.5, 1.0, 1e200),
        (f64::NAN, 1.0, 1.0),
        (1e200, 1.0, 1.0),
        (0.5, f64::NAN, 1.0),
    ] {
        b.update(p, y, w).unwrap();
        assert_eq!(b, before, "{p} {y} {w}");
    }
    assert!(b.update(0.5, 0.5, 1.0).is_err());
    assert_eq!(b, before);
}

#[test]
fn the_byte_cap_is_the_header_and_the_bins() {
    let want = std::mem::size_of::<ReliabilityBins>() + 100 * std::mem::size_of::<ReliabilityBin>();
    assert_eq!(ReliabilityBins::max_bytes(100), want as u64);
    let cap = ReliabilityBins::max_bytes(100);
    let b = ReliabilityBins::new(100, Some(cap)).unwrap();
    assert_eq!(b.max_state_bytes(), cap);
    assert!(ReliabilityBins::new(100, Some(cap - 1)).is_err());
}

#[test]
fn the_accumulator_reports_what_it_was_built_with_and_fed() {
    let mut m = ClassMetrics::new(7, 64.0, Some(100_000)).unwrap();
    assert_eq!(
        (m.n_bins(), m.compression(), m.max_state_bytes()),
        (7, 64.0, 100_000)
    );
    assert_eq!((m.pos_rate(), m.brier(), m.mce()), (None, None, None));
    for (p, y, w) in ROWS {
        m.update(p, y, w).unwrap();
    }
    assert_eq!((m.n_pos(), m.n_neg()), (3, 2));
    assert_eq!((m.weight_pos(), m.weight_neg()), (9.5, 3.0));
    assert_eq!(m.pos_rate(), Some(9.5 / 12.5));
    let brier: f64 = ROWS.iter().map(|&(p, y, w)| w * (p - y) * (p - y)).sum();
    assert_eq!(m.brier(), Some(brier / 12.5));
    let mce = m
        .reliability_bins()
        .iter()
        .filter_map(|r| r.abs_gap)
        .fold(0.0, f64::max);
    assert!(mce > 0.0 && mce < 1.0);
    assert_eq!(m.mce(), Some(mce));
}

fn scored(pos: &[(f64, f64)], neg: &[(f64, f64)]) -> ClassMetrics {
    let mut m = ClassMetrics::new(10, 100.0, None).unwrap();
    for &(p, w) in pos {
        m.update(p, 1.0, w).unwrap();
    }
    for &(p, w) in neg {
        m.update(p, 0.0, w).unwrap();
    }
    m
}

/// Every negative above every positive, then positives on both sides of the
/// negatives, then every negative below.
#[test]
fn ranking_scores_where_one_class_runs_out_first() {
    let m = scored(&[(0.1, 1.0), (0.2, 2.0)], &[(0.5, 4.0)]);
    let ap = (2.0 * (2.0 / 6.0) + 1.0 * (3.0 / 7.0)) / 3.0;
    assert!((m.pr_auc().unwrap() - ap).abs() < 1e-15);
    assert_eq!(m.roc_auc(), Some(0.0));

    let m = scored(
        &[(0.1, 1.0), (0.2, 2.0), (0.9, 3.0)],
        &[(0.5, 4.0), (0.6, 5.0)],
    );
    let ap = (3.0 + 2.0 * (5.0 / 14.0) + 1.0 * (6.0 / 15.0)) / 6.0;
    assert!((m.pr_auc().unwrap() - ap).abs() < 1e-15);
    assert_eq!(m.roc_auc(), Some(0.5));

    let m = scored(&[(0.7, 1.0), (0.8, 2.0)], &[(0.1, 3.0), (0.2, 4.0)]);
    assert_eq!(m.pr_auc(), Some(1.0));
    assert_eq!(m.roc_auc(), Some(1.0));
}

/// Average precision with the top positive below every negative: the one step
/// in recall comes after both negatives, at a precision of 1/3.
#[test]
fn a_positive_below_every_negative_reads_its_precision_at_the_end() {
    let mut m = ClassMetrics::new(4, 100.0, None).unwrap();
    for (p, y) in [(0.1, 1.0), (0.5, 0.0), (0.8, 0.0)] {
        m.update(p, y, 1.0).unwrap();
    }
    let got = m.pr_auc().unwrap();
    assert!((got - 1.0 / 3.0).abs() < 1e-15, "{got}");
}

/// A bin table learns a row of positive weight and passes over one of
/// weight 0.
#[test]
fn bins_learn_a_row_of_positive_weight_alone() {
    let mut b = ReliabilityBins::new(4, None).unwrap();
    b.update(0.5, 1.0, 0.0).unwrap();
    assert_eq!((b.ece(), b.mce()), (None, None));
    b.update(0.25, 1.0, 2.0).unwrap();
    assert_eq!((b.ece(), b.mce()), (Some(0.75), Some(0.75)));
}

/// Scores outside `[0, 1]` are counted, and with one among them nothing that
/// reads a score as a probability is given. An accumulator with no row gives
/// nothing either.
#[test]
fn a_score_outside_the_unit_range_withholds_the_probability_measures() {
    let mut m = ClassMetrics::new(4, 100.0, None).unwrap();
    assert_eq!(
        (m.n_outside(), m.ece(), m.mce(), m.brier()),
        (0, None, None, None)
    );
    m.update(0.25, 1.0, 1.0).unwrap();
    assert_eq!((m.mce(), m.brier()), (Some(0.75), Some(0.5625)));
    m.update(1.5, 1.0, 1.0).unwrap();
    m.update(-0.5, 0.0, 1.0).unwrap();
    assert_eq!(
        (m.n_outside(), m.ece(), m.mce(), m.brier()),
        (2, None, None, None)
    );
}

/// PLAN 1068: rows too light to move their class's weight, scored above the
/// heavy ones, are no centroid each. 2.2.0 held several times the bytes the
/// settings allow, and the scores are those of the heavy rows either way.
#[test]
fn light_rows_above_heavy_ones_stay_within_the_byte_cap() {
    let mut m = ClassMetrics::new(4, 100.0, None).unwrap();
    let mut heavy = ClassMetrics::new(4, 100.0, None).unwrap();
    let mut fullest = 0;
    for (p, w) in crate::tdigest::bound_tests::light_above(4_000) {
        for y in [0.0, 1.0] {
            // The positive class scored a little higher.
            let score = (p + 0.05 * y).min(1.0);
            m.update(score, y, w).unwrap();
            if w > 1e-20 {
                heavy.update(score, y, w).unwrap();
            }
        }
        for d in [&m.pos, &m.neg] {
            assert!(d.has_shape());
            assert!(d.bytes() as u64 <= TDigest::max_bytes(100.0));
            fullest = fullest.max(d.centroids().len());
        }
    }
    assert_eq!(fullest, 101, "no pass came to the bound");
    let (a, b) = (m.roc_auc().unwrap(), heavy.roc_auc().unwrap());
    // `heavy` holds its rows exactly; the digest's rank error is at most
    // 3.8e-3 at compression 100, in each class.
    assert!((a - b).abs() <= 7.6e-3, "{a} {b}");
}
