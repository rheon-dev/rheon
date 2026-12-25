//! The settings the two k-nearest-neighbor models share: the words for their
//! weights and metric, what a window row costs, and the edges of the checks.

use super::*;

#[test]
fn each_weighting_and_metric_is_read_back_from_its_name() {
    for w in [KnnWeights::Uniform, KnnWeights::Distance] {
        assert_eq!(KnnWeights::parse("knn", Some(w.name())), Ok(w));
    }
    assert_eq!(KnnWeights::Uniform.name(), "uniform");
    assert_eq!(KnnWeights::Distance.name(), "distance");
    assert_eq!(KnnWeights::parse("knn", None), Ok(KnnWeights::Uniform));
    assert!(KnnWeights::parse("knn", Some("cosine")).is_err());
    for m in [KnnMetric::Euclidean, KnnMetric::Manhattan] {
        assert_eq!(KnnMetric::parse("knn", Some(m.name())), Ok(m));
    }
    assert_eq!(KnnMetric::Euclidean.name(), "euclidean");
    assert_eq!(KnnMetric::Manhattan.name(), "manhattan");
    assert_eq!(KnnMetric::parse("knn", None), Ok(KnnMetric::Euclidean));
    assert!(KnnMetric::parse("knn", Some("cosine")).is_err());
}

fn cfg() -> KnnCfg {
    KnnCfg {
        n_features: 3,
        n_neighbors: 4,
        window_rows: Some(4),
        ..KnnCfg::default()
    }
}

#[test]
fn only_a_finite_half_life_forgets() {
    assert!(!cfg().decays());
    let forgets = KnnCfg {
        decay: Decay::Halflife(5.0),
        ..cfg()
    };
    assert!(forgets.decays());
}

/// A row is its features, its targets and its weight, 8 bytes each, and a
/// stamp where the window is on the clock.
#[test]
fn a_row_takes_its_numbers_and_its_stamp() {
    assert_eq!(cfg().row_bytes(2), 8 * (3 + 2 + 1));
    let timed = KnnCfg {
        window_rows: None,
        window_clock: Some(10.0),
        ..cfg()
    };
    let stamp = std::mem::size_of::<crate::Stamp>() as u64;
    assert_eq!(timed.row_bytes(2), 8 * (3 + 2 + 1) + stamp);
    assert_eq!(timed.row_bytes(1), 8 * (3 + 1 + 1) + stamp);
}

/// The window may hold exactly the neighbors an estimate reads.
#[test]
fn a_window_of_as_many_rows_as_neighbors_is_enough() {
    assert!(cfg().validate("knn", 1).is_ok());
    let short = KnnCfg {
        window_rows: Some(3),
        ..cfg()
    };
    assert!(short.validate("knn", 1).is_err());
}

#[test]
fn a_clock_window_must_be_above_zero_and_finite() {
    let timed = |span| KnnCfg {
        window_rows: None,
        window_clock: Some(span),
        ..cfg()
    };
    assert!(timed(2.0).validate("knn", 1).is_ok());
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(timed(bad).validate("knn", 1).is_err(), "{bad}");
    }
}

/// The settings fix the header, a weight a target (16 bytes), a scale a
/// feature (8) and the row window at its fullest, and a cap of exactly that
/// holds them.
#[test]
fn the_fixed_bytes_are_the_header_the_targets_the_features_and_the_rows() {
    let header = std::mem::size_of::<window::KnnWindow>() as u64;
    for (p, t) in [(3usize, 1usize), (5, 2), (1, 4)] {
        let c = KnnCfg {
            n_features: p,
            ..cfg()
        };
        let rows = 4 * c.row_bytes(t);
        assert_eq!(
            c.fixed_bytes(t),
            header + 16 * t as u64 + 8 * p as u64 + rows,
            "{p} {t}"
        );
    }
    let most = cfg().fixed_bytes(1);
    let at = |cap| KnnCfg {
        max_state_bytes: Some(cap),
        ..cfg()
    };
    assert!(at(most).validate("knn", 1).is_ok());
    assert!(at(most - 1).validate("knn", 1).is_err());
}
