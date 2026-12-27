//! The classifier under `alternates` (PLAN 735): it adapts after a change
//! of concept, holds the alternates within their share and the tree within
//! its cap on every row, continues to the bit through a save and load at
//! every row, learns nothing from a zero-weight row, and is the plain tree
//! to the bit until its first alternate grows.

use super::*;
use crate::cluster::SplitMix64;
use crate::tree_drift::{DEFAULT_DRIFT_DELTA, Verdict};

/// A stream of `n` rows over `k` features uniform on `[0, 1]`, its class
/// a box (`x0 > 0.4` and `x1 > 0.3`, or `x0 > 0.8`) before row `flip` and
/// the other class from it, with `noise` of the labels flipped.
fn flip_stream(seed: u64, n: usize, k: usize, flip: usize, noise: f64) -> Vec<(Vec<f64>, f64)> {
    let mut rng = SplitMix64::new(seed);
    (0..n)
        .map(|i| {
            let x: Vec<f64> = (0..k).map(|_| rng.uniform()).collect();
            let boxed = (x[0] > 0.4 && x[1] > 0.3) || x[0] > 0.8;
            let mut y = if i < flip { boxed } else { !boxed };
            if rng.uniform() < noise {
                y = !y;
            }
            (x, f64::from(u8::from(y)))
        })
        .collect()
}

fn cfg(k: usize, alternates: Option<AlternateCfg>) -> HoeffdingTreeClassifierCfg {
    HoeffdingTreeClassifierCfg {
        n_features: k,
        n_classes: 2,
        alternates,
        ..Default::default()
    }
}

/// Accuracy over rows `from..` of the out-of-sample reads.
fn run(m: &mut HoeffdingTreeClassifier, rows: &[(Vec<f64>, f64)], from: usize) -> f64 {
    let (mut right, mut n) = (0usize, 0usize);
    for (i, (x, y)) in rows.iter().enumerate() {
        let out = m.step(x, &[Some(*y)], 1.0, 1.0);
        if i >= from {
            n += 1;
            right += usize::from(out.pred[0] == *y);
        }
    }
    right as f64 / n as f64
}

#[test]
fn alternates_recover_after_a_change_of_concept() {
    let mut gains = Vec::new();
    for seed in 0..6u64 {
        let rows = flip_stream(seed, 9_000, 3, 5_000, 0.05);
        let mut plain = HoeffdingTreeClassifier::new(cfg(3, None)).unwrap();
        let mut adapt =
            HoeffdingTreeClassifier::new(cfg(3, Some(AlternateCfg::with_share(0.25)))).unwrap();
        let a_plain = run(&mut plain, &rows, 6_000);
        let a_adapt = run(&mut adapt, &rows, 6_000);
        let (grown, swapped, _) = adapt.alternate_counts();
        assert!(
            grown >= 1 && swapped >= 1,
            "seed {seed}: {:?}",
            adapt.alternate_counts()
        );
        gains.push(a_adapt - a_plain);
        // Measured: 0.91-0.93 adapted, 0.11-0.33 for the plain tree, whose
        // leaves hold the old concept's weight.
        assert!(
            a_adapt > 0.85,
            "seed {seed}: accuracy {a_adapt} after the change"
        );
    }
    let mean = gains.iter().sum::<f64>() / gains.len() as f64;
    assert!(mean > 0.5, "mean gain {mean}: {gains:?}");
}

/// On a stationary stream the race keeps the main tree: few alternates
/// grow, and none of them takes its place.
#[test]
fn a_stationary_stream_keeps_its_tree() {
    let mut swaps = 0;
    for seed in 0..6u64 {
        let rows = flip_stream(100 + seed, 6_000, 3, usize::MAX, 0.1);
        let mut adapt =
            HoeffdingTreeClassifier::new(cfg(3, Some(AlternateCfg::with_share(0.25)))).unwrap();
        let mut plain = HoeffdingTreeClassifier::new(cfg(3, None)).unwrap();
        let a = run(&mut adapt, &rows, 2_000);
        let p = run(&mut plain, &rows, 2_000);
        assert!(
            a >= p - 0.01,
            "seed {seed}: {a} against the plain tree's {p}"
        );
        swaps += adapt.alternate_counts().1;
    }
    assert!(swaps <= 1, "{swaps} swaps over six stationary streams");
}

/// Until the first alternate grows, the tree is the plain one: the same
/// reads to the bit, and the same nodes.
#[test]
fn before_any_alternate_the_tree_is_the_plain_one() {
    let rows = flip_stream(9, 2_500, 4, usize::MAX, 0.1);
    let mut plain = HoeffdingTreeClassifier::new(cfg(4, None)).unwrap();
    let mut adapt =
        HoeffdingTreeClassifier::new(cfg(4, Some(AlternateCfg::with_share(0.25)))).unwrap();
    for (x, y) in &rows {
        let a = adapt.step(x, &[Some(*y)], 1.0, 1.0);
        let p = plain.step(x, &[Some(*y)], 1.0, 1.0);
        if adapt.alternate_counts().0 > 0 {
            break;
        }
        assert_eq!(a.pred.len(), p.pred.len());
        for (u, v) in a.pred.iter().zip(&p.pred) {
            assert_eq!(u.to_bits(), v.to_bits());
        }
        assert_eq!(adapt.leaves, plain.leaves);
        assert_eq!(adapt.branches, plain.branches);
    }
}

/// Under tight caps, every row keeps the alternates within their share and
/// the tree within its cap, and the state's shape holds.
#[test]
fn the_share_and_the_cap_hold_on_every_row() {
    for (cap, share, k) in [(6_000u64, 0.3, 3usize), (12_000, 0.2, 5), (40_000, 0.5, 4)] {
        let mut c = cfg(k, Some(AlternateCfg::with_share(share)));
        c.max_state_bytes = Some(cap);
        c.grace_period = 50.0;
        let mut m = HoeffdingTreeClassifier::new(c).unwrap();
        let mut rng = SplitMix64::new(cap);
        for i in 0..12_000usize {
            let x: Vec<f64> = (0..k).map(|_| rng.uniform()).collect();
            // A new concept every 2,000 rows.
            let y = match (i / 2_000) % 3 {
                0 => x[0] > 0.5,
                1 => x[1] < 0.3 || x[0] < 0.2,
                _ => x[0] + x[2 % k] < 0.8,
            };
            let w = 0.5 + rng.uniform();
            m.step(&x, &[Some(f64::from(u8::from(y)))], 1.0, w);
            assert!(
                m.reserved_bytes() <= cap,
                "row {i}: {} > {cap}",
                m.reserved_bytes()
            );
            assert!(
                m.alternate_bytes() <= (share * cap as f64) as u64,
                "row {i}: alternates {} past their share",
                m.alternate_bytes()
            );
            assert!(m.has_shape(), "row {i}");
        }
        assert!(m.alternate_counts().0 >= 1, "cap {cap}: no alternate grew");
    }
}

/// A save and load at every row continues to the bit, alternates included.
#[test]
fn a_save_and_load_at_every_row_continues_to_the_bit() {
    let rows = flip_stream(4, 5_000, 3, 1_500, 0.05);
    let mut whole =
        HoeffdingTreeClassifier::new(cfg(3, Some(AlternateCfg::with_share(0.25)))).unwrap();
    let mut reloaded = whole.clone();
    for (i, (x, y)) in rows.iter().enumerate() {
        let a = whole.step(x, &[Some(*y)], 1.0, 1.0);
        let state = reloaded.state();
        let bytes = rmp_serde::to_vec_named(&state).unwrap();
        let back: State = rmp_serde::from_slice(&bytes).unwrap();
        reloaded = HoeffdingTreeClassifier::restore(&back).unwrap();
        let b = reloaded.step(x, &[Some(*y)], 1.0, 1.0);
        for (u, v) in a.pred.iter().zip(&b.pred) {
            assert_eq!(u.to_bits(), v.to_bits(), "row {i}");
        }
    }
    assert_eq!(whole, reloaded);
    assert!(
        whole.alternate_counts().1 >= 1,
        "{:?}",
        whole.alternate_counts()
    );
}

/// A zero-weight row is read and teaches nothing: no watch, race or
/// alternate moves.
#[test]
fn a_zero_weight_row_teaches_the_alternates_nothing() {
    let rows = flip_stream(5, 5_000, 3, 1_500, 0.05);
    let mut m = HoeffdingTreeClassifier::new(cfg(3, Some(AlternateCfg::with_share(0.25)))).unwrap();
    let mut seen_alt = false;
    for (x, y) in &rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
        seen_alt |= m.n_live_alternates() > 0;
        let before = m.clone();
        m.step(x, &[Some(1.0 - *y)], 1.0, 0.0);
        assert_eq!(m, before);
    }
    assert!(seen_alt);
}

/// A cap too small for an alternate's first leaf within the share is
/// refused, as are settings out of range.
#[test]
fn a_share_that_holds_no_leaf_is_refused() {
    let mut c = cfg(10, Some(AlternateCfg::with_share(0.01)));
    c.max_state_bytes = Some(20_000);
    let err = HoeffdingTreeClassifier::new(c).unwrap_err();
    assert!(err.contains("alternate_share"), "{err}");
    let mut c = cfg(3, Some(AlternateCfg::with_share(0.25)));
    c.alternates.as_mut().unwrap().switch_significance = 1.0;
    assert!(HoeffdingTreeClassifier::new(c).is_err());
}

/// Shrinking the cap past what the alternates' share holds drops them.
#[test]
fn shrinking_the_cap_drops_the_alternates() {
    let rows = flip_stream(6, 4_000, 3, 1_500, 0.05);
    let mut m = HoeffdingTreeClassifier::new(cfg(3, Some(AlternateCfg::with_share(0.25)))).unwrap();
    let mut shrunk = false;
    for (x, y) in &rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
        if m.n_live_alternates() > 0 {
            // A cap whose quarter is half what the alternates hold.
            let cap = 2 * m.alternate_bytes();
            m.shrink_to_cap(Some(cap));
            assert_eq!(m.n_live_alternates(), 0);
            assert_eq!(m.alternate_bytes(), 0);
            assert!(m.has_shape() || m.reserved_bytes() > cap);
            shrunk = true;
            break;
        }
    }
    assert!(shrunk, "no alternate grew");
}

fn leaf_ix(n: NodeRef) -> usize {
    match n {
        NodeRef::Leaf(l) => l as usize,
        NodeRef::Branch(_) => panic!("a leaf"),
    }
}

/// Whether row `i` of a hand-built stream is of class 0: two rows in five.
fn class0(i: usize) -> bool {
    i % 5 < 2
}

/// A watch whose flag stands: `lo` rows right, then `hi` rows wrong on two
/// in five (an error rate risen from 0 to 0.4).
fn risen(lo: usize, hi: usize) -> ClfWatch {
    let ln = -libm::log(DEFAULT_DRIFT_DELTA);
    let mut w = ClfWatch::default();
    for i in 0..lo + hi {
        let e = i >= lo && class0(i - lo);
        assert!(!w.rise.add(f64::from(u8::from(e)), 1.0, 1.0, ln, 1_000) || i >= lo);
    }
    assert!(
        w.rise.add(1.0, 1.0, 1.0, ln, 1_000),
        "the flag stands at the end of the history"
    );
    w
}

/// A tree built by hand: a root branch on `x0 <= 0.5` over leaves `L`
/// (class weights `left`) and `R` (`[0, 1000]`); the root's alternate a
/// leaf of class weights `root_alt`, and `L`'s alternate a leaf of
/// `left_alt`, both watches standing risen as `root_watch` and `l_watch`.
fn hand_tree(
    left: [f64; 2],
    root_alt: [f64; 2],
    left_alt: [f64; 2],
    root_watch: ClfWatch,
    l_watch: ClfWatch,
) -> HoeffdingTreeClassifier {
    let mut m = HoeffdingTreeClassifier::new(cfg(1, Some(AlternateCfg::with_share(0.5)))).unwrap();
    let leaf = |d: u16, c: [f64; 2]| ClfLeaf::new(d, c.to_vec(), true);
    m.leaves = vec![
        leaf(1, left),
        leaf(1, [0.0, 1000.0]),
        leaf(0, root_alt),
        leaf(1, left_alt),
    ];
    m.branches = vec![ClfBranch {
        feature: 0,
        threshold: 0.5,
        left: NodeRef::Leaf(0),
        right: NodeRef::Leaf(1),
    }];
    m.root = NodeRef::Branch(0);
    m.w_sum = 2_000.0;
    m.labeled_weight = 2_000.0;
    let alt = |l: u32| ClfAlt {
        root: NodeRef::Leaf(l),
        race: AltRace::default(),
    };
    m.watches = vec![ClfWatch {
        alt: Some(alt(2)),
        ..root_watch
    }];
    m.leaf_watches = vec![
        ClfWatch {
            alt: Some(alt(3)),
            ..l_watch
        },
        ClfWatch::default(),
        ClfWatch::default(),
        ClfWatch::default(),
    ];
    assert!(m.has_shape());
    m
}

/// A leaf's alternate swapped in restarts the race of the alternate above
/// it on the path, which raced the subtree that held the old leaf; the
/// alternate above keeps what it learned.
#[test]
fn a_swap_below_restarts_the_races_above_it() {
    let mut m = hand_tree(
        [1000.0, 0.0],
        [1000.0, 0.0],
        [0.0, 1000.0],
        risen(2_000, 2_000),
        risen(2_000, 2_000),
    );
    // Right of the cut, class 0: `R` is wrong and the root's alternate right.
    for _ in 0..5 {
        m.step(&[0.9], &[Some(0.0)], 1.0, 1.0);
    }
    let root_alt = m.watches[0].alt.expect("the root's alternate lives");
    assert_ne!(root_alt.race, AltRace::default(), "the root's race ran");
    // Left of the cut, class 1: `L` is wrong, its alternate right, and the
    // root's alternate wrong too (no discordant row for it).
    let mut rows = 0;
    while m.alternate_counts().1 == 0 {
        m.step(&[0.1], &[Some(1.0)], 1.0, 1.0);
        rows += 1;
        assert!(rows < 500, "the leaf's alternate was never swapped in");
    }
    assert!(m.has_shape());
    assert_eq!(m.branches.len(), 1, "the swap was at the leaf");
    let root_alt = m.watches[0].alt.expect("the root's alternate still lives");
    assert_eq!(root_alt.race, AltRace::default(), "its race restarted");
    let kept = &m.leaves[leaf_ix(root_alt.root)].counts;
    assert!(
        kept[0] > 1000.0 && kept[1] > 0.0,
        "it kept what it learned: {kept:?}"
    );
}

/// A sign-test prune restarts the node's watch: the risen level becomes its
/// reference, so the same rise grows nothing again.
#[test]
fn a_prune_restarts_the_watch() {
    // `L` reads class 1, right on three rows in five; its alternate reads
    // class 0, right on the other two; the root's alternate reads class 1
    // as `L` does (it never races). The error stays at its risen level.
    let mut m = hand_tree(
        [0.0, 1000.0],
        [0.0, 1000.0],
        [1000.0, 0.0],
        risen(2_000, 2_000),
        risen(2_000, 2_000),
    );
    let mut rows = 0;
    while m.alternate_counts().2 == 0 {
        let y = if class0(rows) { 0.0 } else { 1.0 };
        m.step(&[0.1], &[Some(y)], 1.0, 1.0);
        rows += 1;
        assert!(rows < 5_000, "the leaf's alternate was never pruned");
    }
    assert!(m.has_shape());
    let l = leaf_ix(m.branches[0].left);
    assert!(m.leaf_watches[l].alt.is_none());
    assert_eq!(m.leaf_watches[l].rise, ErrorRise::default(), "restarted");
    assert_eq!(m.alternate_counts().0, 0, "nothing grew again");
}

/// An alternate is dropped once its node's flag falls: the change it was
/// grown for is over.
#[test]
fn an_alternate_goes_when_its_flag_falls() {
    // `L` and its alternate both read class 1, so they never race; the
    // rows `L` is right on bring its error, and its flag, down.
    let mut m = hand_tree(
        [0.0, 1000.0],
        [0.0, 1000.0],
        [0.0, 1000.0],
        risen(2_000, 2_000),
        risen(2_000, 2_000),
    );
    let mut rows = 0;
    while m.alternate_counts().2 == 0 {
        m.step(&[0.1], &[Some(1.0)], 1.0, 1.0);
        rows += 1;
        assert!(rows < 5_000, "the flag never fell");
    }
    assert!(m.has_shape());
    let l = leaf_ix(m.branches[0].left);
    assert!(m.leaf_watches[l].alt.is_none());
    assert_ne!(m.leaf_watches[l].rise, ErrorRise::default(), "kept");
}

/// Every node is watched, the leaves too: a change inside one leaf's
/// region grows an alternate on that leaf.
#[test]
fn a_leaf_grows_an_alternate() {
    let mut hit = false;
    for seed in 0..4u64 {
        let mut rng = SplitMix64::new(seed);
        let mut m =
            HoeffdingTreeClassifier::new(cfg(2, Some(AlternateCfg::with_share(0.25)))).unwrap();
        for i in 0..12_000 {
            let x = [rng.uniform(), rng.uniform()];
            // The class is x0's side of 0.5, but right of it, after row
            // 6,000, x1's side of 0.5 decides instead.
            let y = if x[0] <= 0.5 {
                x[1] > 0.7
            } else if i < 6_000 {
                true
            } else {
                x[1] > 0.5
            };
            m.step(&x, &[Some(f64::from(u8::from(y)))], 1.0, 1.0);
            assert!(m.has_shape());
            hit |= m.leaf_watches.iter().any(|w| w.alt.is_some());
        }
    }
    assert!(hit, "no leaf ever held an alternate");
}

/// The read follows a race's leader: where `L`'s alternate leads its race,
/// a row under `L` reads the alternate; where it trails, `L`. The prediction
/// and the step's own read agree, and nothing is swapped in to make it so.
#[test]
fn the_read_follows_the_race_leader() {
    let mut m = hand_tree(
        [1000.0, 0.0],
        [0.0, 1000.0],
        [0.0, 1000.0],
        risen(2_000, 2_000),
        risen(2_000, 2_000),
    );
    let read = |m: &HoeffdingTreeClassifier| m.predict(&[0.1], 0.0).pred[0];
    assert_eq!(read(&m), 0.0, "no race run: the main leaf reads");
    let race = &mut m.leaf_watches[0].alt.as_mut().expect("live").race;
    for _ in 0..2 {
        assert_eq!(race.add(true, 1.0, 1.0, 0.05), Verdict::Wait);
    }
    assert_eq!(read(&m), 1.0, "the leading alternate reads");
    let stepped = m.clone().step(&[0.1], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(stepped.pred[0], 1.0);
    let race = &mut m.leaf_watches[0].alt.as_mut().expect("live").race;
    for _ in 0..3 {
        assert_eq!(race.add(false, 1.0, 1.0, 0.05), Verdict::Wait);
    }
    assert_eq!(read(&m), 0.0, "trailing, it reads the main leaf again");
    assert_eq!(m.alternate_counts(), (0, 0, 0));
}

/// `emit_n_replaced` is refused without `alternates`, and with `alternates`
/// emits the cumulative swap count pre-row in `Extra::Counts`.
#[test]
fn emit_n_replaced_requires_alternates_and_tracks_swaps() {
    let bad = HoeffdingTreeClassifierCfg {
        emit_n_replaced: true,
        ..cfg(3, None)
    };
    assert!(HoeffdingTreeClassifier::new(bad).is_err());

    let rows = flip_stream(0, 9_000, 3, 5_000, 0.05);
    let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        emit_n_replaced: true,
        ..cfg(3, Some(AlternateCfg::with_share(0.25)))
    })
    .unwrap();
    let mut prev = 0.0;
    for (x, y) in &rows {
        let pre_swaps = m.alternate_counts().1 as f64;
        let out = m.step(x, &[Some(*y)], 1.0, 1.0);
        let Some(crate::Extra::Counts { counts }) = &out.extra else {
            panic!("missing Extra::Counts");
        };
        assert_eq!(counts.as_slice(), &[pre_swaps]);
        assert!(counts[0] >= prev);
        prev = counts[0];
    }
    assert!(prev >= 1.0, "expected at least one swap, saw {prev}");
    let p = m.predict(&rows[0].0, 1.0);
    assert_eq!(
        p.extra,
        Some(crate::Extra::Counts {
            counts: vec![m.alternate_counts().1 as f64],
        })
    );
}

/// Two classes of equal weight in a leaf are a tie at every factor on the
/// weights, the first of them read: three rows of 0.1 against one of 0.3 sum
/// to 0.30000000000000004 and 0.3. The watch and the race score the class
/// emitted, and a step emits the class its read did.
#[test]
fn a_tie_of_classes_reads_the_first_at_every_factor() {
    let tied = [0.3, 0.1 + 0.1 + 0.1];
    assert!(tied[1] > tied[0]);
    for lead in [false, true] {
        // The main leaf and its alternate both tie, and neither is the
        // better on a row of either class.
        let mut m = hand_tree(
            tied,
            [0.0, 1000.0],
            tied,
            risen(2_000, 2_000),
            risen(2_000, 2_000),
        );
        if lead {
            let race = &mut m.leaf_watches[0].alt.as_mut().expect("live").race;
            assert_eq!(race.add(true, 1.0, 1.0, 0.05), Verdict::Wait);
        }
        let race = m.leaf_watches[0].alt.expect("live").race;
        assert_eq!(m.predict(&[0.1], 0.0).pred[0], 0.0, "lead {lead}");
        let mut out = m.clone();
        assert_eq!(out.step(&[0.1], &[Some(0.0)], 1.0, 0.1).pred[0], 0.0);
        assert_eq!(out.leaf_watches[0].alt.expect("live").race, race);
        let mut out = m.clone();
        assert_eq!(out.step(&[0.1], &[Some(1.0)], 1.0, 0.1).pred[0], 0.0);
        assert_eq!(out.leaf_watches[0].alt.expect("live").race, race);
        // One row more of the second class is no tie.
        m.leaves[0].counts[1] += 0.1;
        m.leaves[3].counts[1] += 0.1;
        assert_eq!(m.predict(&[0.1], 0.0).pred[0], 1.0, "lead {lead}");
    }
}

/// Rows of weights 1, 2 and 4, all times a factor that is no power of two:
/// the same classes and shares, and the same alternates.
#[test]
fn a_factor_on_every_weight_grows_and_swaps_the_same_alternates() {
    for seed in 0..6u64 {
        let rows = flip_stream(seed, 3_000, 3, 1_500, 0.2);
        let run = |c: f64| {
            let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
                leaf_prediction: LeafPrediction::MajorityClass,
                ..cfg(3, Some(AlternateCfg::with_share(0.25)))
            })
            .unwrap();
            let mut rng = SplitMix64::new(77 + seed);
            let pred: Vec<Vec<f64>> = rows
                .iter()
                .map(|(x, y)| {
                    let w = [1.0, 2.0, 4.0][(rng.uniform() * 3.0) as usize];
                    m.step(x, &[Some(*y)], 1.0, w * c).pred
                })
                .collect();
            (pred, m.alternate_counts())
        };
        let (base, counts) = run(1.0);
        assert!(counts.0 > 0, "no alternate grown: seed {seed}");
        for c in [0.1, 3.0, 1e-3, 123.456] {
            let (got, n) = run(c);
            assert_eq!(n, counts, "seed {seed} times {c}");
            for (i, (g, b)) in got.iter().zip(&base).enumerate() {
                assert!(
                    g.iter()
                        .zip(b)
                        .all(|(g, b)| (g - b).abs() < 1e-9 || (g.is_nan() && b.is_nan())),
                    "seed {seed} times {c}, row {i}: {g:?} against {b:?}"
                );
            }
        }
    }
}
