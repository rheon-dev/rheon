//! The nearest summary, the lightest one evicted, the one a promoted summary
//! joins, the metric, and what a checkpoint keeps.

use super::*;

fn cfg(max_clusters: usize, macro_link: Option<f64>) -> MicroCfg {
    MicroCfg {
        n_features: 1,
        decay: Decay::Halflife(500.0),
        min_weight: 0.0,
        eps: 0.3,
        beta_mu: 3.0,
        max_clusters,
        prune_every: f64::INFINITY,
        max_rows_between_prunes: u32::MAX,
        macro_link,
        standardize: false,
        scale_floor: 0.0,
    }
}

fn summary(id: u64, c: f64, n: f64, potential: bool, label: u64) -> MicroCluster {
    MicroCluster {
        id,
        s: ClusterSummary::at(vec![c], n, 0.0),
        age: 0.0,
        potential,
        label,
    }
}

/// The nearest summary is the one of the smallest distance, also where
/// another's square overflows the doubles: the finite square is closer, in
/// either order of the two.
#[test]
fn a_finite_distance_is_nearer_than_an_overflowed_square() {
    let mut m = Micro::new(cfg(8, None)).unwrap();
    // A metric of `1e120` per unit squared: a centre `1e100` away squares
    // past the doubles, one `1e-60` away does not.
    m.mw = vec![1e120];
    for (near, far) in [(0, 1), (1, 0)] {
        let mut mc = vec![summary(0, 0.0, 1.0, true, 0); 2];
        mc[far] = summary(1, 1e100, 1.0, true, 1);
        m.mc = mc;
        let (j, d2, d) = m.nearest(&[1e-60], true).unwrap();
        assert_eq!(j, near);
        assert!(d2.is_finite() && d.is_finite(), "{d2} {d}");
    }
}

/// At the cap the lightest outlier goes, the first of two equally light.
#[test]
fn the_lightest_outlier_is_evicted_the_first_of_equals() {
    for (weights, gone) in [
        ([2.0, 1.0, 1.0], 1),
        ([1.0, 2.0, 1.5], 0),
        ([3.0, 2.0, 1.0], 2),
    ] {
        let mut m = Micro::new(cfg(3, None)).unwrap();
        m.mc = (0..3)
            .map(|i| summary(i, i as f64, weights[i as usize], false, i))
            .collect();
        m.next_id = 3;
        m.create(&[10.0], 1.0);
        let ids: Vec<u64> = m.mc.iter().map(|c| c.id).collect();
        let want: Vec<u64> = (0..4).filter(|&i| i != gone).collect();
        assert_eq!(ids, want, "{weights:?}");
    }
}

/// A promoted summary takes the label of the nearest potential summary
/// within the linkage distance, the first of two equally near; with none in
/// reach, or nothing linked at all, it keeps its own.
#[test]
fn a_promoted_summary_joins_its_nearest_neighbour() {
    let join = |link2: f64, others: &[f64]| {
        let mut m = Micro::new(cfg(8, None)).unwrap();
        m.link2 = link2;
        m.mc = others
            .iter()
            .enumerate()
            .map(|(i, &c)| summary(i as u64, c, 5.0, true, 10 + i as u64))
            .collect();
        m.mc.push(summary(9, 0.0, 5.0, true, 9));
        m.n_clusters = others.len();
        m.attach(others.len());
        (m.mc[others.len()].label, m.n_clusters)
    };
    // Equally near: the first. Nearer later: the nearer.
    assert_eq!(join(4.0, &[1.0, -1.0]), (10, 2));
    assert_eq!(join(4.0, &[1.5, -1.0]), (11, 2));
    // Just at the distance, past it, and a threshold of 0, which links
    // nothing, not even a coincident summary.
    assert_eq!(join(1.0, &[1.0]), (10, 1));
    assert_eq!(join(0.99, &[1.0]), (9, 2));
    assert_eq!(join(0.0, &[0.0]), (9, 2));
}

/// The metric is one over each feature's variance.
#[test]
fn the_metric_is_one_over_the_variance() {
    let mut c = cfg(8, None);
    c.n_features = 2;
    c.standardize = true;
    c.decay = Decay::Halflife(f64::INFINITY);
    let mut m = Micro::new(c).unwrap();
    let rows = [[1.0, 10.0], [3.0, 10.0], [5.0, 40.0]];
    for x in &rows {
        m.step(x, &[], 1.0, 1.0);
    }
    // Population variances `8/3` and `200`.
    let want = [3.0 / 8.0, 1.0 / 200.0];
    assert_eq!(m.metric().len(), 2);
    for (got, want) in m.metric().iter().zip(want) {
        assert!((got / want - 1.0).abs() < 1e-12, "{got} {want}");
    }
}

/// A checkpoint keeps a potential summary at `beta_mu` rows and drops it
/// below, and an outlier at the weight its age asks for, `ξ(0) = 1` row for
/// one just opened.
#[test]
fn a_checkpoint_keeps_a_summary_at_its_threshold() {
    let mut m = Micro::new(cfg(8, None)).unwrap();
    m.mc = vec![
        summary(0, 0.0, 3.0, true, 0),
        summary(1, 5.0, 2.999, true, 1),
        summary(2, 10.0, 1.0, false, 2),
        summary(3, 15.0, 0.999, false, 3),
    ];
    m.n_clusters = 2;
    m.checkpoint();
    let ids: Vec<u64> = m.mc.iter().map(|c| c.id).collect();
    assert_eq!(ids, [0, 2]);
}
