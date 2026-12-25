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

/// A dimension without span is never cut, even where the uniform draw times
/// the total rounds up to the total: a point `[0, 1]` and a row a subnormal
/// away from it in the first dimension alone.
#[test]
fn a_dimension_without_span_is_not_cut_at_a_subnormal_total() {
    for i in 0..64 {
        let got = draw_cut(&[0.0, 1.0], &[0.0, 1.0], &[5e-324, 1.0], &mut reader(i));
        assert_eq!(got, (0, 0.0), "{i}");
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

/// A forest of three features with a point seen twice, and its first tree's
/// root, two-level branch and leaves.
fn grown() -> (RandomCutForest, Vec<bool>) {
    let mut c = cfg();
    c.n_features = 3;
    let mut f = RandomCutForest::new(c).unwrap();
    for x in [
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [3.0, 5.0, 1.0],
        [7.0, 2.0, 2.0],
        [0.0, 9.0, 3.0],
        [5.0, 5.0, 5.0],
        [2.0, 8.0, 4.0],
        [8.0, 1.0, 6.0],
    ] {
        f.step(&x, &[], 1.0, 1.0);
    }
    let mut live = vec![false; f.cfg.tree_size + 1];
    for &s in &f.fifo {
        live[s as usize] = true;
    }
    (f, live)
}

/// A saved tree broken in one way is refused for that way, whichever side of
/// each condition it breaks; unbroken, it passes.
#[test]
fn a_tree_broken_in_one_way_is_refused_for_that_way() {
    let (f, live) = grown();
    let (size, d) = (f.cfg.tree_size, f.cfg.d_eff().unwrap());
    let good = f.trees[0].clone();
    assert_eq!(good.validate(size, d, &live), None);
    let n_nodes = good.nodes.len();
    let n_boxes = good.boxes.len() / (2 * d);
    assert!(n_boxes >= 6, "the case no longer has enough branches");
    let root = good.root as usize;
    assert!(!good.nodes[root].is_leaf);
    let (l, r) = (
        good.nodes[root].left as usize,
        good.nodes[root].right as usize,
    );
    let branch = good
        .nodes
        .iter()
        .enumerate()
        .find(|(i, n)| !n.is_leaf && *i != root)
        .map(|(i, _)| i)
        .unwrap();
    let leaf = good.nodes.iter().position(|n| n.is_leaf).unwrap();
    let why = |edit: &dyn Fn(&mut CutTree)| {
        let mut t = good.clone();
        edit(&mut t);
        t.validate(size, d, &live).unwrap_or("accepted")
    };
    let refused = |edit: &dyn Fn(&mut CutTree), part: &str| {
        let got = why(edit);
        assert!(got.contains(part), "wanted {part:?}, got {got:?}");
    };
    refused(&|t| t.boxes.push(0.0), "boxes have the wrong shape");
    // A free node listed twice, or one that is not there.
    refused(&|t| t.free_nodes.extend([leaf as u32; 2]), "free node list");
    refused(&|t| t.free_nodes.push(n_nodes as u32), "free node list");
    refused(&|t| t.free_boxes.extend([0, 0]), "free box list");
    refused(&|t| t.free_boxes.push(n_boxes as u32), "free box list");
    // A root that is free, or past the nodes.
    refused(&|t| t.free_nodes.push(root as u32), "root index");
    refused(&|t| t.root = n_nodes as u32, "root index");
    refused(&|t| t.nodes[root].parent = l as u32, "root has a parent");
    refused(&|t| t.nodes[root].count = 0, "count 0");
    refused(
        &|t| t.nodes[leaf].dim_or_slot = size as u32 + 1,
        "inactive ring slot",
    );
    refused(&|t| t.nodes[leaf].dim_or_slot = 30, "inactive ring slot");
    refused(&|t| t.nodes[root].dim_or_slot = d as u32, "out of range");
    refused(
        &|t| t.nodes[root].cut = f64::NAN,
        "out of range or non-finite",
    );
    refused(&|t| t.nodes[root].box_idx = n_boxes as u32, "branch box");
    let used = good.nodes[branch].box_idx;
    refused(&|t| t.nodes[root].box_idx = used, "branch box");
    let spare = good.nodes[root].box_idx;
    refused(&|t| t.free_boxes.push(spare), "branch box");
    // A child out of range on either side, the same node twice, or free.
    refused(&|t| t.nodes[root].left = n_nodes as u32, "child index");
    refused(&|t| t.nodes[root].right = n_nodes as u32, "child index");
    refused(&|t| t.nodes[root].right = l as u32, "child index");
    refused(&|t| t.free_nodes.push(l as u32), "child index");
    refused(&|t| t.free_nodes.push(r as u32), "child index");
    refused(&|t| t.nodes[l].parent = NONE, "parent pointer");
    refused(&|t| t.nodes[r].parent = NONE, "parent pointer");
    // A live slot mapped to a branch, or to a leaf no descent reaches.
    let slot = good
        .slot_leaf
        .iter()
        .enumerate()
        .position(|(s, _)| live[s])
        .unwrap();
    refused(&|t| t.slot_leaf[slot] = root as u32, "reachable leaf");
    refused(
        &|t| {
            let at = t.nodes.len() as u32;
            let lost = t.nodes[leaf];
            t.nodes.push(lost);
            t.slot_leaf[slot] = at;
        },
        "reachable leaf",
    );
}

/// A forest that has learned nothing is saved and loaded as it is.
#[test]
fn an_empty_forest_loads() {
    let f = RandomCutForest::new(cfg()).unwrap();
    assert_eq!(RandomCutForest::restore(&f.state()).unwrap(), f);
}

/// The weight and the count of points learned are read back, a zero-weight
/// row adding to neither, and the seed drives the cuts.
#[test]
fn the_weight_the_count_and_the_seed_are_read_back() {
    let mut f = RandomCutForest::new(cfg()).unwrap();
    assert_eq!((f.n_eff(), f.n_learned()), (0.0, 0));
    for (i, w) in [0.5, 1.5, 0.0, 2.0, 1.0].into_iter().enumerate() {
        f.step(&[i as f64, (i * i) as f64], &[], 1.0, w);
    }
    assert_eq!((f.n_eff(), f.n_learned()), (5.0, 4));
    let scores = |seed: u64| {
        let mut c = cfg();
        c.seed = seed;
        let mut f = RandomCutForest::new(c).unwrap();
        (0..30)
            .map(|i| {
                let x = [(i as f64 * 0.7).sin(), (i as f64 * 1.3).cos()];
                f.step(&x, &[], 1.0, 1.0).pred[0]
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(scores(3), scores(3));
    assert_ne!(scores(3), scores(4));
}

/// The scratch buffer prints as itself, not as its numbers.
#[test]
fn the_scratch_buffer_prints_without_its_numbers() {
    let w = RcfWork(vec![1.5, 2.5]);
    assert_eq!(format!("{w:?}"), "RcfWork");
}

/// A point one double above a box two doubles wide: a cut drawn at the box's
/// upper end separates the point, to the right, as reading the row does.
#[test]
fn a_cut_at_the_boxs_top_separates() {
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
        let read = f.predict(&[b.next_up()], 1.0);
        let step = f.step(&[b.next_up()], &[], 1.0, 1.0);
        assert_eq!(
            read.pred[0].to_bits(),
            step.pred[0].to_bits(),
            "seed {seed}"
        );
        cuts_separate(&f);
    }
}

/// A shingle of `K` rows is the `K − 1` rows before and the row, oldest
/// first, as the point inserted holds them.
#[test]
fn a_shingled_point_is_the_rows_stacked_oldest_first() {
    let mut c = cfg();
    c.shingle_size = 3;
    let mut f = RandomCutForest::new(c).unwrap();
    for i in 0..5 {
        f.step(&[f64::from(i), f64::from(10 + i)], &[], 1.0, 1.0);
    }
    let slot = *f.fifo.back().unwrap();
    assert_eq!(
        ring_point(&f.ring, slot, 6),
        [2.0, 12.0, 3.0, 13.0, 4.0, 14.0]
    );
}

/// While the shingle fills, a row adds its weight and its features, a row of
/// weight 0 neither; the model says it waits for rows, then nothing.
#[test]
fn a_warming_forest_counts_its_rows_but_not_those_of_weight_zero() {
    let mut c = cfg();
    c.shingle_size = 3;
    let mut f = RandomCutForest::new(c.clone()).unwrap();
    assert_eq!(f.own_reason(), crate::Reason::WarmRows);
    f.step(&[1.0, 1.0], &[], 1.0, 2.0);
    let held = f.clone();
    f.step(&[9.0, 9.0], &[], 1.0, 0.0);
    assert_eq!(f, held);
    f.step(&[2.0, 2.0], &[], 1.0, 0.5);
    assert_eq!(f.n_eff(), 2.5);
    assert_eq!(f.own_reason(), crate::Reason::None);
}

/// A forest holds `tree_size` points and then sheds the oldest for each new.
#[test]
fn a_full_forest_holds_tree_size_points() {
    let mut c = cfg();
    c.tree_size = 4;
    let mut f = RandomCutForest::new(c).unwrap();
    for i in 0..20 {
        f.step(&[f64::from(i), f64::from(i * i % 7)], &[], 1.0, 1.0);
        assert_eq!(f.fifo.len(), (i as usize + 1).min(4), "row {i}");
    }
    assert_eq!(f.grown_bytes(), Some(f.cfg.state_bytes()));
}

/// Reading a row of a shingled forest scores what stepping it does.
#[test]
fn a_shingled_forest_reads_a_row_as_it_steps_it() {
    let mut c = cfg();
    c.shingle_size = 3;
    let mut f = RandomCutForest::new(c).unwrap();
    for i in 0..30 {
        let x = [f64::from(i).sin(), f64::from(i).cos()];
        let read = f.predict(&x, 1.0);
        let step = f.step(&x, &[], 1.0, 1.0);
        assert_eq!(read.pred[0].to_bits(), step.pred[0].to_bits(), "row {i}");
    }
}

/// One output, the forest's score, of the features alone.
#[test]
fn a_forest_reads_its_features_and_reports_one_score() {
    let mut c = cfg();
    c.n_features = 3;
    let f = RandomCutForest::new(c).unwrap();
    assert_eq!((f.n_features(), f.n_targets(), f.n_outputs()), (3, 0, 1));
}

/// A forest read back from its bytes, its scratch buffer with them empty,
/// goes on to the bit.
#[test]
fn a_deserialized_forest_steps_on() {
    let mut a = RandomCutForest::new(cfg()).unwrap();
    for i in 0..10 {
        a.step(&[f64::from(i), 1.0], &[], 1.0, 1.0);
    }
    let bytes = rmp_serde::to_vec(&a).unwrap();
    let mut b: RandomCutForest = rmp_serde::from_slice(&bytes).unwrap();
    let x = [4.5, 2.0];
    let (p, q) = (
        a.step(&x, &[], 1.0, 1.0).pred[0],
        b.step(&x, &[], 1.0, 1.0).pred[0],
    );
    assert_eq!(p.to_bits(), q.to_bits());
}

/// A saved forest whose weight, shingle or slots are wrong is refused, each
/// for its own reason.
#[test]
fn a_saved_forest_broken_in_one_way_is_refused_for_that_way() {
    let mut c = cfg();
    c.shingle_size = 2;
    let mut good = RandomCutForest::new(c).unwrap();
    for i in 0..10 {
        good.step(&[f64::from(i), -f64::from(i)], &[], 1.0, 1.0);
    }
    RandomCutForest::restore(&good.state()).unwrap();
    let refused = |edit: &dyn Fn(&mut RandomCutForest), part: &str| {
        let mut m = good.clone();
        edit(&mut m);
        let got = RandomCutForest::restore(&m.state())
            .expect_err(part)
            .to_string();
        assert!(got.contains(part), "wanted {part:?}, got {got:?}");
    };
    for w in [-1.0, f64::INFINITY, f64::NAN] {
        refused(&|m| m.w_sum = w, "accumulated weight");
    }
    refused(
        &|m| m.shingle[0] = vec![0.0],
        "shingle buffer has the wrong",
    );
    refused(
        &|m| m.shingle[0] = vec![0.0, f64::NAN],
        "shingle buffer has the wrong",
    );
    let free = good.free_slots[0];
    let live = good.fifo[0];
    refused(&|m| m.free_slots[0] = live, "free slot list");
    refused(&|m| m.free_slots.push(free), "free slot list");
    refused(&|m| m.free_slots[0] = 999, "free slot list");
}
