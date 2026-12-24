//! The mean weight a row counts as, the floor's Kish size, what a damaged
//! state is refused for, and which linkage runs under the ceiling.

use super::*;
use crate::{ModelState, OnlineModel};

fn cfg(max_clusters: usize) -> MicroCfg {
    MicroCfg {
        n_features: 1,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        eps: 0.3,
        beta_mu: 3.0,
        max_clusters,
        prune_every: f64::INFINITY,
        max_rows_between_prunes: u32::MAX,
        macro_link: Some(1.0),
        standardize: false,
        scale_floor: 0.0,
    }
}

/// A row counts as the mean weight of the stream's rows, and as 1 before any
/// row or where the mean has cancelled to nothing.
#[test]
fn the_unit_is_the_mean_weight_or_one() {
    let mut m = Micro::new(cfg(4)).unwrap();
    assert_eq!(m.unit(), 1.0);
    m.w_rows = 2.0;
    m.w_mean = 4.0;
    assert_eq!(m.unit(), 4.0);
    for mean in [0.0, -1.0] {
        m.w_mean = mean;
        assert_eq!(m.unit(), 1.0, "{mean}");
    }
    // A gap has decayed the rows' count to 0, the mean still standing.
    (m.w_rows, m.w_mean) = (0.0, 4.0);
    assert_eq!(m.unit(), 1.0);
}

/// Under `min_weight` the row is scored with nothing.
#[test]
fn a_prediction_is_withheld_under_min_weight() {
    let mut c = cfg(4);
    c.min_weight = 3.0;
    let mut m = Micro::new(c).unwrap();
    m.step(&[1.0], &[], 1.0, 1.0);
    assert!(m.predict(&[1.0], 1.0).pred.iter().all(|v| v.is_nan()));
    for _ in 0..3 {
        m.step(&[1.0], &[], 1.0, 1.0);
    }
    assert!(m.predict(&[1.0], 1.0).pred.iter().any(|v| v.is_finite()));
}

/// With the default floor reading Kish's size the model keeps `Σw²`, and
/// reports the size; with it off, neither.
#[test]
fn the_kish_size_is_kept_and_reported_while_it_is_read() {
    let mut m = Micro::new(cfg(4)).unwrap();
    let mut out = vec![9.0];
    assert!(!m.min_weight_kish() && !m.target_kish_into(&mut out));
    assert!(out.is_empty());
    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
    m.step(&[1.0], &[], 1.0, 2.0);
    m.step(&[2.0], &[], 1.0, 2.0);
    assert!(m.target_kish_into(&mut out));
    assert!((out[0] - 2.0).abs() < 1e-12, "{out:?}");
}

/// A state is refused for moments or a sum of squares of the wrong shape, and
/// for more summaries than the cap; at the cap it is read.
#[test]
fn a_state_is_held_to_its_shape_and_its_cap() {
    let mut m = Micro::new(cfg(3)).unwrap();
    for x in [0.0, 10.0, 20.0] {
        m.step(&[x], &[], 1.0, 1.0);
    }
    assert_eq!(m.mc.len(), 3);
    assert!(Micro::restore(&m.state()).is_ok(), "at the cap");
    let mut bad = m.clone();
    bad.cfg.max_clusters = 2;
    assert!(Micro::restore(&bad.state()).is_err(), "past the cap");
    let mut bad = m.clone();
    bad.moments.mean.push(0.0);
    assert!(Micro::restore(&bad.state()).is_err(), "moments");
    let mut bad = m.clone();
    bad.kish.set_on(true, &[1.0, 1.0]);
    assert!(Micro::restore(&bad.state()).is_err(), "squares");
}

/// Up to the ceiling the linkage takes the pair matrix, and past it none.
#[test]
fn the_pair_matrix_is_used_up_to_its_ceiling() {
    for (n, matrix) in [(3, 1), (LINK_MATRIX_MAX + 1, 0)] {
        let mut m = Micro::new(cfg(n)).unwrap();
        m.mc = (0..n)
            .map(|i| MicroCluster {
                id: i as u64,
                s: ClusterSummary::at(vec![i as f64 * 3.0], 5.0, 0.0),
                age: 0.0,
                potential: true,
                label: i as u64,
            })
            .collect();
        m.next_id = n as u64;
        let before = MATRIX_LINKS.with(|t| t.get());
        m.link_potential();
        assert_eq!(MATRIX_LINKS.with(|t| t.get()) - before, matrix, "{n}");
    }
}
