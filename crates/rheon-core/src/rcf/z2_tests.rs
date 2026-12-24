//! The cut drawn from a bounding box, against its law, and the settings'
//! bounds.

use super::*;

fn cfg() -> RandomCutForestCfg {
    RandomCutForestCfg {
        n_features: 2,
        n_trees: 8,
        tree_size: 32,
        shingle_size: 1,
        min_weight: 0.0,
        seed: 3,
        group_hash: 0,
        slot: 0,
        max_state_bytes: None,
    }
}

fn reader(n: u64) -> LaneReader {
    DrawStream::new(7, 0, 0).reader(LANE_RCF_CUT, n, 0)
}

/// The largest double below `x`: below it, and nothing between.
#[test]
fn the_double_before_is_the_next_one_down() {
    for x in [-4.0, -1e-300, 0.5, 3.0, 1e300] {
        let p = prev_f64(x);
        assert!(p < x, "{p} {x}");
        assert_eq!(p.next_up(), x, "{x}");
    }
}

/// The paper's cut: a dimension with probability proportional to its span in
/// the box stretched to the point, and the cut uniform within it. Spans of
/// 1, 2 and 3, offset from 0, over 60,000 draws: the frequencies are 1/6,
/// 2/6 and 3/6 within five standard errors, and each dimension's cuts are
/// inside it with their mean at its middle.
#[test]
fn a_cut_is_drawn_by_span_and_uniformly_within_it() {
    let (lo, hi) = ([5.0, -3.0, 10.0], [5.5, -1.0, 13.0]);
    // The point stretches the first dimension to [5, 6], a span of 1.
    let x = [6.0, -2.0, 11.0];
    let ends = [(5.0, 6.0), (-3.0, -1.0), (10.0, 13.0)];
    let n = 60_000;
    let mut count = [0usize; 3];
    let mut sum = [0.0; 3];
    for i in 0..n {
        let (q, c) = draw_cut(&lo, &hi, &x, &mut reader(i));
        let (a, b) = ends[q];
        assert!(a <= c && c < b, "cut {c} outside [{a}, {b})");
        count[q] += 1;
        sum[q] += c;
    }
    for q in 0..3 {
        let p = (q + 1) as f64 / 6.0;
        let se = (p * (1.0 - p) / n as f64).sqrt();
        let got = count[q] as f64 / n as f64;
        assert!(
            (got - p).abs() < 5.0 * se,
            "dimension {q}: {got} against {p}"
        );
        let (a, b) = ends[q];
        let mean = sum[q] / count[q] as f64;
        let se = (b - a) / (12.0 * count[q] as f64).sqrt();
        assert!(
            (mean - 0.5 * (a + b)).abs() < 5.0 * se,
            "dimension {q}: mean {mean}"
        );
    }
}

/// A box two doubles wide: a cut that rounds up to the top end is held below
/// it, at the lower end, whatever the box's place.
#[test]
fn a_cut_in_a_box_two_doubles_wide_stays_below_its_top() {
    for lo in [-4.0_f64, -0.25, 3.0] {
        let hi = lo.next_up();
        let mut rounded_up = 0;
        for i in 0..200 {
            let (_, c) = draw_cut(&[lo], &[lo], &[hi], &mut reader(i));
            assert!(c >= lo && c < hi, "{c} for [{lo}, {hi}]");
            let u = reader(i).next_u01_open();
            rounded_up += usize::from(lo + (hi - lo) * u >= hi);
        }
        assert!(
            rounded_up > 20,
            "the case no longer rounds up: {rounded_up}"
        );
    }
}

/// A tree holds at least 2 points.
#[test]
fn a_tree_holds_at_least_two_points() {
    for tree_size in [0, 1] {
        let mut c = cfg();
        c.tree_size = tree_size;
        let e = RandomCutForest::new(c).unwrap_err();
        assert!(e.contains("tree_size must be at least 2"), "{e}");
    }
    let mut c = cfg();
    c.tree_size = 2;
    RandomCutForest::new(c).unwrap();
}

/// A written cap below the state is refused for the state; a cap of 0 is
/// refused for itself alone; a cap at the state's size is taken.
#[test]
fn a_written_cap_holds_the_state_to_the_byte() {
    let mut c = cfg();
    let bytes = c.state_bytes();
    c.max_state_bytes = Some(bytes);
    RandomCutForest::new(c.clone()).unwrap();
    c.max_state_bytes = Some(bytes - 1);
    let e = RandomCutForest::new(c.clone()).unwrap_err();
    assert!(e.contains("state holds"), "{e}");
    c.max_state_bytes = Some(0);
    let e = RandomCutForest::new(c).unwrap_err();
    assert!(e.contains("must be above 0"), "{e}");
    assert!(!e.contains("state holds"), "{e}");
}

/// Every branch of every tree keeps its left points at or below its cut and
/// its right points above it, and descent finds every point.
fn cuts_separate(f: &RandomCutForest) {
    let d = f.cfg.d_eff().unwrap();
    for tree in &f.trees {
        let mut stack = vec![tree.root];
        while let Some(v) = stack.pop() {
            let n = tree.nodes[v as usize];
            if n.is_leaf {
                let p = ring_point(&f.ring, n.dim_or_slot, d);
                assert_eq!(tree.query_leaf(p), v, "leaf unreachable");
                continue;
            }
            let q = n.dim_or_slot as usize;
            let mut under = vec![(n.left, true), (n.right, false)];
            while let Some((u, left)) = under.pop() {
                let m = tree.nodes[u as usize];
                if m.is_leaf {
                    let p = ring_point(&f.ring, m.dim_or_slot, d)[q];
                    assert_eq!(p <= n.cut, left, "{p} against the cut {}", n.cut);
                } else {
                    under.extend([(m.left, left), (m.right, left)]);
                }
            }
            stack.extend([n.left, n.right]);
        }
    }
}

/// A point one double below a box two doubles wide: the cut is often drawn
/// at the box's lower end, which does not separate the point from the box
/// (the box's points at the cut would go left with it). Every tree stays
/// separated, and reading a row gives what stepping it does.
#[test]
fn a_cut_at_the_boxs_end_does_not_separate() {
    let a = 1.0_f64.next_up();
    let b = a.next_up();
    for seed in 0..4 {
        let mut c = cfg();
        c.n_features = 1;
        c.n_trees = 64;
        c.seed = seed;
        let mut f = RandomCutForest::new(c).unwrap();
        for x in [a, b] {
            f.step(&[x], &[], 1.0, 1.0);
        }
        let read = f.predict(&[1.0], 1.0);
        let step = f.step(&[1.0], &[], 1.0, 1.0);
        assert_eq!(
            read.pred[0].to_bits(),
            step.pred[0].to_bits(),
            "seed {seed}"
        );
        cuts_separate(&f);
    }
}
