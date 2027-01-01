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
    truncated_diag_parts(&cov, &old, 1.0, Some(0), &mut work).unwrap();
    for (v, &floor) in work.cen.iter_mut().zip(&work.floor) {
        if *v <= floor {
            *v = 0.0;
        }
    }
    let got_delta = 2.0 * v[1] - 32.0;
    assert_eq!(work.cen, [0.0, got_delta]);
    assert!(got_delta > floor);
}

/// One feature's rows, each of weight `w`, under a decay of `lam` a row.
fn learned(mut cov: EwCovDiag, rows: &[f64], lam: f64, w: f64) -> EwCovDiag {
    for &x in rows {
        cov.update(&[x], lam, w);
    }
    cov
}

fn one_feature(rows: &[f64]) -> EwCovDiag {
    let none = EwCovDiag::with_precision_prior(1, 1.0).unwrap();
    learned(none, rows, 1.0, 1.0)
}

/// A window of one feature, as its mean and variance: a held one's are the
/// value and 0 exactly.
fn window_of(cov: &EwCovDiag, old: &DiagMoments, f: f64) -> (f64, f64) {
    window_after(cov, old, f, Some(0))
}

/// [`window_of`] of a class, `decays` rows of any class since.
fn window_after(cov: &EwCovDiag, old: &DiagMoments, f: f64, decays: Option<u64>) -> (f64, f64) {
    let mut work = TruncWork::default();
    truncated_diag_parts(cov, old, f, decays, &mut work).unwrap();
    (work.mean[0], work.cen[0])
}

/// A label that comes late is learned after younger rows, so the run a diagonal
/// accumulator ends on can be that row's and not the window's. The window's
/// mean may still be the run's value: rows of 2 and 0 under a run of 1. Only
/// where the subtraction leaves no variance either is the window held.
#[test]
fn a_run_of_another_rows_value_is_not_the_windows_though_its_mean_is() {
    let before = [0.0, 1.0, 2.0, 1.0, 1.0];
    for (window, variance) in [([2.0, 0.0], 1.0), ([1.0, 1.0], 0.0)] {
        // Learned last, the late row is the boundary's and not the window's.
        let cov = one_feature(&[&before[..], &window, &[1.0]].concat());
        let mut old = DiagMoments::of(&one_feature(&[&before[..], &[1.0]].concat()), 1.0);
        old.rows = Some(7);
        assert_eq!(cov.held_from(0, 8), Some(1.0), "the late row's run");
        let (mean, cen) = window_of(&cov, &old, 1.0);
        assert!((mean - 1.0).abs() < 1e-14);
        assert!((cen - variance).abs() < 1e-14, "{window:?}: {cen}");
    }
    // A value whose square is past the largest double leaves no variance to
    // subtract: the run alone says what the window holds.
    let cov = one_feature(&[1e200, 0.0, 3.0, 3.0]);
    let old = DiagMoments::of(&one_feature(&[1e200, 0.0]), 1.0);
    assert_eq!(window_of(&cov, &old, 1.0), (3.0, 0.0));
}

/// A held window is read as held however long it is, and however far the value
/// is from the mean of the rows before it: what the subtraction leaves grows
/// with the rows, and with the value.
#[test]
fn a_held_window_is_held_however_long_and_wherever_its_value_is() {
    let before: Vec<f64> = (0..40_000)
        .map(|i| 3.0 * f64::from(i % 7 - 3) + 0.01 * f64::from(i % 5 - 2))
        .collect();
    for (lam, w, rows) in [
        (0.999, 1.0, 30_000),
        (0.99999, 1.0, 50),
        (1.0, 0.7, 50),
        (1.0, 1.3, 20_000),
    ] {
        let none = EwCovDiag::with_precision_prior(1, 1.0).unwrap();
        let then = learned(none, &before, lam, w);
        let old = DiagMoments::of(&then, 1.0);
        let cov = learned(then, &vec![1.7; rows], lam, w);
        let f = (0..rows).fold(1.0, |f, _| f * lam);
        assert_eq!(window_of(&cov, &old, f), (1.7, 0.0), "{lam} {w} {rows}");
    }
}

/// A value many spreads from the rows before it, held in a window that is a
/// small share of the weight: a flag that went from 0 to 1. The window's weight
/// is a difference of two far larger ones, and its rounding reaches the variance
/// times the square of how far the value is.
#[test]
fn a_held_window_is_held_however_far_its_value_is_from_the_rows_before() {
    let near: Vec<f64> = (0..40_000).map(|i| f64::from(i % 7 - 3)).collect();
    for (before, value) in [(vec![0.0; 40_000], 0.5), (near, 1000.0)] {
        for (lam, w, rows) in [(1.0, 0.7, 2), (1.0, 1.3, 50), (0.99999, 1.0, 10)] {
            let none = EwCovDiag::with_precision_prior(1, 1.0).unwrap();
            let then = learned(none, &before, lam, w);
            let old = DiagMoments::of(&then, 1.0);
            let cov = learned(then, &vec![value; rows], lam, w);
            let f = (0..rows).fold(1.0, |f, _| f * lam);
            assert_eq!(
                window_of(&cov, &old, f),
                (value, 0.0),
                "{lam} {w} {rows} {value}"
            );
        }
    }
}

/// An accumulator of counts keeps means alone, so its subtraction has no
/// variance to speak against a run with.
#[test]
fn a_held_count_is_held_though_no_variance_is_kept() {
    let mut cov = EwCovDiag::with_precision_prior(1, 1.0).unwrap();
    for i in 0..1000 {
        cov.update_mean_only(&[f64::from(i % 3)], 0.999, 0.7);
    }
    let old = DiagMoments::of(&cov, 1.0);
    for _ in 0..20 {
        cov.update_mean_only(&[0.0], 0.999, 0.7);
    }
    let f = (0..20).fold(1.0, |f, _| f * 0.999);
    assert_eq!(window_of(&cov, &old, f), (0.0, 0.0));
}

/// A class whose rows are few: every row of another class decays its weight, a
/// rounding its own rows do not count.
#[test]
fn a_rare_classes_held_window_is_held() {
    let lam = 0.999_999;
    let none = EwCovDiag::with_precision_prior(1, 1.0).unwrap();
    let before: Vec<f64> = (0..2000).map(|i| f64::from(i % 7 - 3)).collect();
    let mut cov = learned(none, &before, lam, 1.0);
    let old = DiagMoments::of(&cov, 1.0);
    let (mut f, others) = (1.0, 10_000);
    for _ in 0..16 {
        for _ in 0..others {
            cov.decay(lam);
            f *= lam;
        }
        cov.update(&[30.0], lam, 1.0);
        f *= lam;
    }
    assert_eq!(
        window_after(&cov, &old, f, Some(16 * (others + 1))),
        (30.0, 0.0),
        "counted"
    );
    let (mean, cen) = window_after(&cov, &old, f, Some(0));
    assert!(mean != 30.0 || cen != 0.0, "its own rows are no count");
    assert_eq!(window_after(&cov, &old, f, None), (30.0, 0.0), "not known");
}

/// Where the rows since a snapshot are not known, a run is doubted past what
/// any stream rounds, `√ε` of what each is the difference of, in the variance
/// and in the mean: in what a late row leaves, and in no rounding.
#[test]
fn a_run_of_uncounted_rows_is_doubted_past_any_streams_rounding() {
    let lam = 0.5;
    let none = EwCovDiag::with_precision_prior(1, 1.0).unwrap();
    let then = learned(none, &[0.0, 1.0, 0.0, 1.0], lam, 1.0);
    let old = DiagMoments::of(&then, 1.0);
    let cov = learned(then, &[1.0; 2], lam, 1.0);
    let f = lam * lam;
    let (now, was, d) = (cov.mean(0), old.m[0], old.m[0] - cov.mean(0));
    let w = cov.n_eff() - f * old.w;
    let (ratio, g) = (f * old.w / w, cov.n_eff() / w);
    let any = f64::EPSILON.sqrt();
    let terms = g * cov.comoment(0) + ratio * old.v[0];
    let terms = terms + ratio * g * d.abs() * (now + was) + (g + ratio) * ratio * g * d * d;
    for (k, held) in [(0.9, true), (1.1, false)] {
        let mut off = old.clone();
        off.v[0] -= k * any * terms / ratio;
        let (mean, cen) = window_after(&cov, &off, f, None);
        assert_eq!((mean == 1.0, cen == 0.0), (true, held), "variance, {k}");

        let mut off = old.clone();
        off.m[0] -= k * any * (1.0 + ratio) * (now + was + 1.0) / ratio;
        // The variance the moved mean still leaves at 0.
        let d = off.m[0] - now;
        off.v[0] = (g * cov.comoment(0) - ratio * g * d * d) / ratio;
        let (mean, _) = window_after(&cov, &off, f, None);
        assert_eq!(mean == 1.0, held, "mean, {k}: {mean}");
        // A row cap tells them from rounding well before.
        assert!(window_after(&cov, &off, f, Some(1000)).0 != 1.0);
    }
}

/// Both sides of what counts as rounding against a run, in the variance and in
/// the mean: 64 epsilons of what each is the difference of, and 4 more a row
/// learned since the snapshot. Here 16 rows, so 128.
#[test]
fn a_run_is_doubted_past_the_rounding_of_its_rows() {
    let before: Vec<f64> = (0..16).map(|i| f64::from(i % 2)).collect();
    let cov = one_feature(&[&before[..], &[1.0; 16]].concat());
    let old = DiagMoments::of(&one_feature(&before), 1.0);
    // Weights 32 and 16: ratio 1, gain 2. The means 0.75 and 0.5.
    let (now, then) = (cov.mean(0), old.m[0]);
    assert_eq!((now, then), (0.75, 0.5));
    // And the weights' own, `(g + ratio)·ratio·g·d²`.
    let terms = 2.0 * cov.comoment(0) + old.v[0] + 2.0 * 0.25 * (now + then) + 3.0 * 2.0 * 0.0625;
    for (k, held) in [(0.75, true), (1.5, false), (-0.75, true), (-1.5, false)] {
        let mut off = old.clone();
        // More before is less of a variance inside, and under 0 is no spread.
        off.v[0] -= k * 128.0 * f64::EPSILON * terms;
        // Without a decay another class's rows round nothing of this one's.
        let (mean, cen) = window_after(&cov, &off, 1.0, Some(1000));
        assert_eq!((mean, cen == 0.0), (1.0, held || k < 0.0), "variance, {k}");

        let mut off = old.clone();
        off.m[0] += k * 128.0 * f64::EPSILON * 2.0 * (now + then + 1.0);
        // The variance the moved mean still leaves at 0.
        let d = off.m[0] - now;
        off.v[0] = 2.0 * cov.comoment(0) - 2.0 * d * d;
        let (mean, _) = window_of(&cov, &off, 1.0);
        assert_eq!(mean == 1.0, held, "mean, {k}: {mean}");
    }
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
