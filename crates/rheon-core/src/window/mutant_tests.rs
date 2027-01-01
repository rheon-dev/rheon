//! The shadow ring's counts, the running product across its scalings, the
//! budget's count of what a ring holds, a late row beside a snapshot of its
//! own stamp, the scratch a model keeps, and where a truncated variance is
//! rounding.

use super::*;

/// A ring of `bytes`-byte snapshots, `n` rows one clock unit apart.
fn ring(window: f64, bytes: usize, n: usize) -> (Snapshots<Bytes>, f64) {
    let mut ring = Snapshots::new(window, 1).unwrap();
    let mut clock = 0.0;
    for _ in 0..n {
        ring.learn(&mut clock, 1.0, || Bytes(bytes));
    }
    (ring, clock)
}

#[test]
fn a_shadow_counts_the_bytes_and_snapshots_of_its_ring() {
    assert_eq!(Bytes(7).footprint(), 7);
    let (r, clock) = ring(10.0, 7, 3);
    let mut shadow = WindowShadow::new(clock, &r, 9);
    assert_eq!((shadow.bytes(), shadow.snapshots()), (21, 3));
    shadow.learn(1.0, None);
    assert_eq!((shadow.bytes(), shadow.snapshots()), (30, 4));
}

#[test]
fn a_ring_says_its_window_edge_and_whether_it_holds_a_snapshot() {
    let empty = Snapshots::<Bytes>::new(10.0, 1).unwrap();
    assert_eq!(empty.window(), 10.0);
    assert!(empty.is_empty());
    assert_eq!(empty.edge(), WindowClosed::default());
    let both = empty.closed(WindowClosed::Both);
    assert_eq!(both.edge(), WindowClosed::Both);
    assert_ne!(WindowClosed::Both, WindowClosed::default());
    assert!(!ring(10.0, 7, 1).0.is_empty());
}

/// A factor below the smallest normal number forgets what came before it.
#[test]
fn a_product_past_a_subnormal_factor_reads_nothing_of_the_past() {
    let mut p = Product::ONE;
    p.take(1e-310);
    assert_eq!(p.since(Product::ONE), 0.0);
}

#[test]
fn a_budget_counts_the_snapshot_an_emptied_ring_holds() {
    let (mut r, clock) = ring(2.0, 7, 3);
    assert_eq!(r.limit.held, 7 * r.len());
    r.settle(Stamp::from(100.0), clock, || Bytes(5));
    assert_eq!((r.len(), r.limit.held), (1, 5));
}

/// A late row at a snapshot's own stamp is added to it and takes none of its
/// own; between two it takes one, which the budget counts.
#[test]
fn a_late_row_takes_a_snapshot_only_between_two() {
    let (mut r, _) = ring(10.0, 7, 3);
    let mut touched = 0;
    r.stamp_next(Stamp::from(2.0));
    assert!(!r.absorb_late(&[], |_, _| touched += 1));
    assert_eq!((r.len(), r.limit.held, touched), (3, 21, 1));
    r.stamp_next(Stamp::from(1.5));
    assert!(r.absorb_late(&[], |_, _| {}));
    assert_eq!((r.len(), r.limit.held), (4, 28));
}

#[test]
fn a_kept_scratch_is_lent_and_handed_back() {
    let mut kept = Kept::<Vec<u8>>::default();
    kept.get().push(1);
    let mut lent = kept.take();
    assert!(kept.0.is_none());
    lent.get().push(2);
    kept.put(lent);
    assert_eq!(*kept.get(), [1, 2]);
    assert_eq!(format!("{kept:?}"), "Kept");
}

#[test]
fn a_scalar_truncated_is_the_mean_of_what_is_left() {
    // 4 rows of mean 3, of which 4 at half weight had mean 1: 2 left, at 5.
    assert_eq!(truncated_scalar(4.0, 3.0, 4.0, 1.0, 0.5), Some((2.0, 5.0)));
}

/// A variance left by the subtraction is 0 where it is within 64 epsilons of
/// the terms it is the difference of, the means' level among them: here
/// three quarters of that bound and one and a half times it.
#[test]
fn a_truncated_variance_within_rounding_of_its_terms_is_zero() {
    let big = f64::from(1u32 << 20);
    // Weight 2 now, 1 of it old: ratio 1, gain 2, `d = 4`.
    let (level, terms) = (8.0 * (big + big + 4.0), 32.0);
    let floor = 64.0 * f64::EPSILON * (level + terms);
    let deltas = [0.75 * floor, 1.5 * floor];
    let v: Vec<f64> = deltas.iter().map(|d| 16.0 + d / 2.0).collect();
    let cov = EwCovDiag::at_moments(2, 2.0, &[big, big], &v);
    assert_eq!((cov.n_eff(), cov.comoments()), (2.0, &v[..]));
    let old = DiagMoments {
        w: 1.0,
        m: vec![big + 4.0; 2],
        m_lo: Vec::new(),
        v: vec![0.0; 2],
        rows: None,
        q: None,
        ql: None,
        prior: None,
    };
    let mut work = TruncWork::default();
    truncated_diag_parts(&cov, &old, 1.0, &mut work).unwrap();
    for (v, &floor) in work.cen.iter_mut().zip(&work.floor) {
        if *v <= floor {
            *v = 0.0;
        }
    }
    let got_delta = 2.0 * v[1] - 32.0;
    assert_eq!(work.cen, [0.0, got_delta]);
    assert!(got_delta > floor);
}

thread_local!(static CLONES: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) });

/// A snapshot that counts how it is copied: `(clone, clone_from)`.
struct Counted(f64);

impl Clone for Counted {
    fn clone(&self) -> Self {
        CLONES.set((CLONES.get().0 + 1, CLONES.get().1));
        Counted(self.0)
    }

    fn clone_from(&mut self, source: &Self) {
        CLONES.set((CLONES.get().0, CLONES.get().1 + 1));
        self.0 = source.0;
    }
}

impl Footprint for Counted {
    fn footprint(&self) -> usize {
        8
    }
}

impl Pack for Counted {
    fn pack(&self, out: &mut Packer) {
        self.0.pack(out);
    }

    fn unpack(from: &mut Unpacker<'_>) -> Self {
        Counted(f64::unpack(from))
    }

    fn refill(&mut self, from: &mut Unpacker<'_>) {
        self.0.refill(from);
    }
}

/// A copy cut where the boundary is still inside the window clones the
/// boundary over the one the earlier copy holds, so a run of copies keeps
/// its allocations.
#[test]
fn a_second_copy_clones_the_boundary_over_the_first() {
    let mut ring = Snapshots::<Counted>::new(10.0, 1).unwrap();
    let mut clock = 0.0;
    for i in 0..3 {
        ring.learn(&mut clock, 1.0, || Counted(f64::from(i)));
    }
    let now = Stamp::from(clock);
    let mut copy = Snapshots::<Counted>::new(10.0, 1).unwrap();
    ring.cut_copy_into(now, clock, || Counted(9.0), &mut copy);
    assert_eq!(copy.len(), 1);
    CLONES.set((0, 0));
    ring.cut_copy_into(now, clock, || Counted(9.0), &mut copy);
    assert_eq!(CLONES.get(), (0, 1));
}
