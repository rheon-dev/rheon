//! The runner-up past an overflowed square, the far rows and the window
//! weight, the split and merge checks' choices and thresholds, the buffer's
//! far cut, and the shape a state must have.

use super::*;
use crate::{ModelState, OnlineModel};

fn cfg(k: usize) -> KMeansCfg {
    KMeansCfg {
        n_features: 1,
        k,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        warm_rows: 6,
        seed_rule: SeedRule::First,
        seed: 0,
        update_every_rows: 1,
        split_merge: 0.0,
        split_merge_every_rows: 1,
        dead_frac: 0.0,
        standardize: false,
        scale_floor: 0.0,
        warm_clock: None,
        update_every: None,
        split_merge_every: None,
        centers: None,
        learn: true,
        emit_distances: false,
        emit_inertia: false,
        emit_radius: false,
        max_state_bytes: None,
    }
}

/// A model of `k` empty clusters at `0, 1, …`, far pools empty.
fn placed(k: usize, c: KMeansCfg) -> KMeans {
    let mut m = KMeans::new(c).unwrap();
    m.clusters = (0..k).map(|i| summary(i as f64, 0.0, 0.0)).collect();
    m.rows = vec![0; k];
    m.batch = vec![ClusterSummary::empty(1); k];
    m.far = vec![ClusterSummary::empty(1); k];
    m.far_rows = vec![0; k];
    m
}

fn summary(c: f64, n: f64, r2: f64) -> ClusterSummary {
    ClusterSummary::at(vec![c], n, r2)
}

/// Where the second centre's square is past the doubles, it is still the
/// runner-up, by the overflow-free norm, not the nearest centre again.
#[test]
fn the_runner_up_past_the_doubles_is_the_other_centre() {
    let mut m = placed(2, cfg(2));
    m.mw = vec![1e120];
    m.clusters = vec![summary(0.0, 1.0, 0.0), summary(1e100, 1.0, 0.0)];
    let (j, d2, second, second_j) = m.nearest2(&[1e-60]);
    assert_eq!((j, second_j), (0, Some(1)));
    assert!(d2.is_finite() && second.is_infinite());
}

/// The metric is one over each feature's variance.
#[test]
fn the_metric_is_one_over_the_variance() {
    let mut c = cfg(2);
    c.n_features = 2;
    c.standardize = true;
    let mut m = KMeans::new(c).unwrap();
    for x in [[1.0, 10.0], [3.0, 10.0], [5.0, 40.0]] {
        m.step(&x, &[], 1.0, 1.0);
    }
    assert_eq!(m.metric().len(), 2);
    for (got, want) in m.metric().iter().zip([3.0 / 8.0, 1.0 / 200.0]) {
        assert!((got / want - 1.0).abs() < 1e-12, "{got} {want}");
    }
}

/// The window weight counts the rows learned since the last split–merge
/// check, and only while the rule is on.
#[test]
fn the_window_weight_counts_the_rows_only_under_the_rule() {
    for (split_merge, want) in [(0.0, 0.0), (0.5, 3.5)] {
        let mut c = cfg(2);
        c.split_merge = split_merge;
        let mut m = placed(2, c);
        m.absorb(0, &[0.0], 1.0, 0.0, false);
        m.absorb(1, &[1.0], 2.5, 0.0, true);
        assert_eq!(m.window_w, want, "{split_merge}");
    }
}

/// Far rows count in a cluster's radius at the cut, with their weight; a
/// cluster with no weight and no far rows keeps its radius.
#[test]
fn a_cluster_with_nothing_keeps_its_radius_when_far_rows_are_folded() {
    let mut m = placed(2, cfg(2));
    m.clusters = vec![summary(0.0, 0.0, 2.0), summary(1.0, 1.0, 2.0)];
    m.far = vec![summary(0.0, 0.0, 0.0), summary(5.0, 3.0, 0.0)];
    m.far_cut = 10.0;
    m.winsorize_radii();
    assert_eq!(m.clusters[0].r2, 2.0);
    assert_eq!(m.clusters[1].r2, (2.0 + 3.0 * 10.0) / 4.0);
}

/// The source of a re-placed centre is the cluster with the most far weight,
/// the first of several; none has any, none.
#[test]
fn the_far_source_holds_the_most_far_weight() {
    let mut m = placed(3, cfg(3));
    for (weights, want) in [
        ([0.0, 0.0, 0.0], None),
        ([1.0, 2.0, 2.0], Some(1)),
        ([3.0, 2.0, 1.0], Some(0)),
        ([0.0, 0.0, 1.0], Some(2)),
    ] {
        m.far = weights.iter().map(|&n| summary(0.0, n, 0.0)).collect();
        assert_eq!(m.far_source(), want, "{weights:?}");
    }
}

/// A merge takes its freed centre to the far rows of the merged pair, or of
/// a third cluster holding more weight, if they are rows enough and a share
/// of the window.
#[test]
fn a_merges_source_is_the_heaviest_pool_with_enough_rows() {
    let mut m = placed(3, cfg(3));
    let merge = |m: &mut KMeans, weights: [f64; 3], rows: [u64; 3], window: f64| {
        m.far = weights.iter().map(|&n| summary(0.0, n, 0.0)).collect();
        m.far_rows = rows.to_vec();
        m.window_w = window;
        m.merge_source(0, 1)
    };
    // The pair's pool, 2 + 2 = 4, against a third's.
    assert_eq!(merge(&mut m, [2.0, 2.0, 5.0], [2, 2, 3], 10.0), Some(2));
    assert_eq!(merge(&mut m, [2.0, 2.0, 4.0], [2, 2, 3], 10.0), Some(0));
    // Rows enough, and at least `FAR_SHARE` of the window.
    assert_eq!(merge(&mut m, [2.0, 2.0, 0.0], [1, 1, 0], 10.0), None);
    assert_eq!(merge(&mut m, [0.5, 0.0, 0.0], [3, 0, 0], 10.0), Some(0));
    assert_eq!(merge(&mut m, [0.49, 0.0, 0.0], [3, 0, 0], 10.0), None);
}

/// A check merges the closest pair by distance in summed radii, the first of
/// equals, when it is below `split_merge`, and moves the freed centre onto
/// the far rows.
#[test]
fn a_check_merges_the_closest_pair_below_the_threshold() {
    // Centres 0, 1, 2 of radius 1: pairs (0, 1) and (1, 2) are both 0.5
    // apart in summed radii.
    let run = |split_merge: f64| {
        let mut c = cfg(3);
        c.split_merge = split_merge;
        let mut m = placed(3, c);
        m.clusters = vec![
            summary(0.0, 4.0, 1.0),
            summary(1.0, 4.0, 1.0),
            summary(2.0, 4.0, 1.0),
        ];
        m.far = vec![
            summary(0.0, 3.0, 0.0),
            summary(0.0, 0.0, 0.0),
            summary(9.0, 0.0, 0.0),
        ];
        m.far_rows = vec![3, 0, 0];
        m.window_w = 1.0;
        m.r2_typical = 1.0;
        m.split_merge_check();
        (
            m.n_merges,
            m.clusters.iter().map(|c| c.centre()[0]).collect::<Vec<_>>(),
        )
    };
    // The first pair merges: cluster 0 is the merged one, halved by the
    // split, and cluster 1 sits on the far rows at 0.
    assert_eq!(run(0.6), (1, vec![0.5, 0.0, 2.0]));
    // At the threshold, nothing.
    assert_eq!(run(0.5), (0, vec![0.0, 1.0, 2.0]));
}

/// A cluster below `dead_frac` of the mean weight is re-placed on the far
/// rows, the first of the lightest; at the floor it is not.
#[test]
fn a_check_re_places_the_lightest_cluster_below_the_floor() {
    let run = |weights: [f64; 3], w: f64| {
        let mut c = cfg(3);
        c.dead_frac = 0.3;
        c.split_merge = 0.01;
        let mut m = placed(3, c);
        m.clusters = vec![
            summary(0.0, weights[0], 1.0),
            summary(1.0, weights[1], 1.0),
            summary(2.0, weights[2], 1.0),
        ];
        m.far = vec![
            summary(7.0, 3.0, 0.0),
            summary(0.0, 0.0, 0.0),
            summary(0.0, 0.0, 0.0),
        ];
        m.moments.w = w;
        m.split_merge_check();
        (
            m.n_dead,
            m.clusters.iter().map(|c| c.centre()[0]).collect::<Vec<_>>(),
        )
    };
    // The floor is `0.3 · 30 / 3 = 3`.
    assert_eq!(run([20.0, 2.0, 2.0], 30.0), (1, vec![0.0, 7.0, 2.0]));
    assert_eq!(run([20.0, 3.0, 7.0], 30.0), (0, vec![0.0, 1.0, 2.0]));
}

/// The buffer's far cut is `far_factor` times the weighted mean squared
/// distance of the buffered rows to the mean.
#[test]
fn the_buffers_cut_is_the_factor_times_the_mean_square() {
    let mut m = KMeans::new(cfg(2)).unwrap();
    for x in [1.0, 2.0, 6.0] {
        m.step(&[x], &[], 1.0, 1.0);
    }
    let w = [1.0, 1.0, 1.0];
    let want = (4.0 + 1.0 + 9.0) / 3.0 * m.far_factor;
    assert_eq!(m.buf.len(), 3);
    assert_eq!(m.buf_w, w);
    assert!(
        (m.buffer_cut() / want - 1.0).abs() < 1e-12,
        "{}",
        m.buffer_cut()
    );
}

/// A state is refused when any one of its per-cluster vectors or clocks does
/// not match its configuration.
#[test]
fn a_state_with_one_part_of_the_wrong_shape_is_refused() {
    let mut c = cfg(2);
    c.warm_clock = Some(3.0);
    c.update_every = Some(2.0);
    c.split_merge_every = Some(2.0);
    c.split_merge = 0.5;
    let m = KMeans::new(c).unwrap();
    let mut seeded = m.clone();
    for t in 0..10 {
        seeded.step(&[f64::from(t % 3) * 5.0], &[], 1.0, 1.0);
    }
    assert!(seeded.seeded(), "seeded");
    let mut given = cfg(2);
    given.centers = Some(vec![vec![0.0], vec![1.0]]);
    given.learn = false;
    let given = KMeans::new(given).unwrap();

    #[allow(clippy::type_complexity)]
    let breaks: [(&KMeans, fn(&mut KMeans)); 8] = [
        (&seeded, |m| m.rows.push(0)),
        (&seeded, |m| m.far_rows.push(0)),
        (&m, |m| m.buf_w.push(1.0)),
        (&m, |m| {
            m.buf.push(vec![1.0, 2.0]);
            m.buf_w.push(1.0);
        }),
        (&m, |m| m.place = None),
        (&m, |m| m.since_update = None),
        (&m, |m| m.since_split = None),
        (&given, |m| {
            m.clusters.clear();
            m.batch.clear();
            m.far.clear();
            m.rows.clear();
            m.far_rows.clear();
        }),
    ];
    for (i, (model, change)) in breaks.iter().enumerate() {
        let mut s = model.state();
        assert!(KMeans::restore(&s).is_ok(), "{i}");
        let ModelState::KMeans(inner) = &mut s.model else {
            unreachable!()
        };
        change(inner);
        assert!(KMeans::restore(&s).is_err(), "{i}");
    }
}

/// Rows near 0 and near 5, ten of each, and one far out at 100.
fn two_groups_and_an_outlier() -> Vec<f64> {
    let mut xs: Vec<f64> = (0..10)
        .flat_map(|i| [0.01 * f64::from(i), 5.0 + 0.01 * f64::from(i)])
        .collect();
    xs.push(100.0);
    xs
}

/// The seeding takes its centres from the rows within the buffer's cut, so a
/// row far out seeds none; replayed, that row is far (in its cluster's far
/// pool, not its batch) only under the split–merge rule, and the far cut is
/// read at once.
#[test]
fn the_seeding_leaves_a_far_row_out_of_the_centres() {
    for split_merge in [0.0, 0.5] {
        let mut c = cfg(2);
        c.seed_rule = SeedRule::Farthest;
        c.warm_rows = 21;
        c.split_merge = split_merge;
        c.split_merge_every_rows = 1000;
        let mut m = KMeans::new(c).unwrap();
        for x in two_groups_and_an_outlier() {
            m.step(&[x], &[], 1.0, 1.0);
        }
        assert!(m.seeded());
        let centres: Vec<f64> = m.clusters.iter().map(|c| c.centre()[0]).collect();
        let far: u64 = m.far_rows.iter().sum();
        if split_merge > 0.0 {
            assert!((centres[0] - 0.045).abs() < 1e-9, "{centres:?}");
            assert!((centres[1] - 5.045).abs() < 1e-9, "{centres:?}");
            assert_eq!(far, 1);
            assert!(m.far_cut.is_finite());
        } else {
            assert!((centres[0] - 0.045).abs() < 1e-9, "{centres:?}");
            assert!(
                (centres[1] - (50.45 + 100.0) / 11.0).abs() < 1e-9,
                "{centres:?}"
            );
            assert_eq!(far, 0);
        }
    }
}

/// A row exactly at the buffer's cut is not far. Eight rows at the origin and
/// one at each of `(±1, 0)`: the mean is 0, the mean square 1/5 and, at two
/// features, the factor 5, so the two sit at a cut of 1 exactly.
#[test]
fn a_row_at_the_cut_is_not_far() {
    let mut c = cfg(2);
    c.n_features = 2;
    c.seed_rule = SeedRule::Farthest;
    c.warm_rows = 10;
    c.split_merge = 0.5;
    c.split_merge_every_rows = 1000;
    let mut m = KMeans::new(c).unwrap();
    assert_eq!(m.far_factor, 5.0);
    for x in [0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0] {
        m.step(&[x, 0.0], &[], 1.0, 1.0);
    }
    assert!(m.seeded());
    assert_eq!(m.far_rows, [0, 0]);
}

/// The window weight fades with the clock like any weight.
#[test]
fn the_window_weight_fades_with_the_clock() {
    let mut c = cfg(2);
    c.decay = Decay::Halflife(1.0);
    c.split_merge = 0.5;
    c.split_merge_every_rows = 1000;
    let mut m = KMeans::new(c).unwrap();
    for t in 0..6 {
        m.step(&[f64::from(t % 2) * 4.0], &[], 1.0, 1.0);
    }
    assert!(m.seeded());
    m.window_w = 4.0;
    m.step(&[0.0], &[], 1.0, 1.0);
    assert_eq!(m.window_w, 3.0);
}

/// Without a clock column a row's place is the stream's row number, which a
/// skipped row moves: a warm-up of five clock units is over at the row the
/// numbers say, not the model's count of the rows it took.
#[test]
fn a_warm_up_on_the_row_clock_reads_the_row_numbers() {
    let mut c = cfg(2);
    c.warm_clock = Some(5.0);
    let mut m = KMeans::new(c).unwrap();
    for (row, x) in [(1.0, 0.0), (2.0, 4.0), (8.0, 0.5)] {
        assert!(!m.seeded());
        m.stamp_next_on_rows(crate::Stamp::from(row));
        m.step(&[x], &[], 1.0, 1.0);
    }
    assert!(m.seeded());
}

/// The restarts are ranked by `Σ w · min_c ‖z − c‖²`.
#[test]
fn the_objective_is_the_weighted_sum_of_the_nearest_squares() {
    let buf = vec![vec![1.0], vec![9.0], vec![4.0]];
    let centres = vec![vec![0.0], vec![10.0]];
    let got = inertia(&buf, &[1.0, 2.0, 3.0], &centres, &[1.0]);
    assert_eq!(got, 1.0 + 2.0 + 3.0 * 16.0);
}

/// Farthest-point seeding takes the first of rows equally far.
#[test]
fn the_farthest_row_is_the_first_of_equals() {
    let buf = vec![vec![0.0], vec![1.0], vec![-1.0]];
    assert_eq!(farthest(&buf, 2, &[1.0]), [vec![0.0], vec![1.0]]);
}

/// Lloyd sends a row equally near two centres to the first, and a centre
/// with no rows stays where it is.
#[test]
fn lloyd_breaks_ties_to_the_first_and_keeps_an_empty_centre() {
    let buf = vec![vec![1.0]];
    let (c, converged) = lloyd(&buf, &[1.0], vec![vec![0.0], vec![2.0]], &[1.0], 10);
    assert!(converged);
    assert_eq!(c, [vec![1.0], vec![2.0]]);
    let buf = vec![vec![1.0], vec![2.0]];
    let (c, _) = lloyd(&buf, &[1.0, 1.0], vec![vec![0.0], vec![100.0]], &[1.0], 10);
    assert_eq!(c, [vec![1.5], vec![100.0]]);
}

/// Of the greedy candidates that leave the same potential, the first drawn
/// is taken: rows at `±1` about a heavy row at 0 leave the same either way.
#[test]
fn k_means_plus_plus_keeps_the_first_of_tied_candidates() {
    let buf = vec![vec![-1.0], vec![0.0], vec![1.0]];
    let w = [1.0, 1e12, 1.0];
    let mut told = 0;
    for seed in 0..40 {
        let mut replay = SplitMix64::new(seed);
        let first = replay.choice(&w);
        let pr = [1.0, 0.0, 1.0];
        let (a, b) = (replay.choice(&pr), replay.choice(&pr));
        if first != 1 || a == b {
            continue;
        }
        told += 1;
        let got = kmeanspp(&buf, &w, 2, &[1.0], &mut SplitMix64::new(seed));
        assert_eq!(got, [buf[1].clone(), buf[a].clone()], "seed {seed}");
    }
    assert!(told > 5, "{told}");
}

/// Centres are distinct when no two coincide.
#[test]
fn centres_are_distinct_when_no_two_coincide() {
    let v = |xs: &[f64]| -> Vec<Vec<f64>> { xs.iter().map(|&x| vec![x]).collect() };
    assert!(distinct(&v(&[1.0, 2.0, 3.0])));
    assert!(!distinct(&v(&[1.0, 1.0])));
    assert!(!distinct(&v(&[1.0, 2.0, 1.0])));
}
