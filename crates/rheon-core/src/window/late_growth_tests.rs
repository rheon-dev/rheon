//! The bytes a budget counts, row by row, where a late row grows a snapshot
//! it joins ([`Snapshots::absorb_late`]).

use super::*;

/// A snapshot of floats: `absorb` below makes it longer.
type Snap = Vec<f64>;

const F: usize = std::mem::size_of::<f64>();

impl Footprint for Snap {
    fn footprint(&self) -> usize {
        floats(self)
    }
}

/// A ring with a snapshot of two floats before each of the rows at 0, 2, 4,
/// 6 and 8, under a budget of `n` floats, and a cadence of `every` rows.
fn ring(budget: impl Fn(f64) -> WindowBudget, n: usize, every: usize) -> Snapshots<Snap> {
    let mut r = Snapshots::<Snap>::new(100.0, 1).unwrap();
    let mut clock = 0.0;
    for i in 0..5 {
        let at = 2.0 * f64::from(i);
        r.stamp_next(Stamp::from(at));
        r.learn(&mut clock, if i == 0 { 0.0 } else { 2.0 }, || vec![at; 2]);
    }
    r.every = every;
    r.set_budget(Some(budget((n * F) as f64 / (1024.0 * 1024.0))));
    r
}

/// A row at 5 joins the snapshots at 6 and 8, each a float longer for it.
fn late(r: &mut Snapshots<Snap>) -> bool {
    r.stamp_next(Stamp::from(5.0));
    assert!(r.next_is_late());
    r.absorb_late(&[], |s, _| s.push(1.0))
}

fn held(r: &Snapshots<Snap>) -> Vec<Snap> {
    r.iter().map(|s| s.clone()).collect()
}

#[test]
fn growth_is_counted_on_the_row_that_brings_it() {
    for every in [1, 3] {
        let mut r = ring(WindowBudget::Refuse, 1000, every);
        assert_eq!(r.limit.held, 10 * F);
        // A ring of every row takes one of the row's own as well.
        assert_eq!(late(&mut r), every == 1);
        assert_eq!(r.limit.held, if every == 1 { 14 } else { 12 } * F);
        assert_eq!(r.limit.held, r.bytes());
    }
}

/// Three floats a row brings: at a budget that holds them the row is taken,
/// one float under it the row is refused and every snapshot is as it was.
#[test]
fn a_refusing_ring_takes_no_part_of_a_row_it_cannot_hold() {
    let mut r = ring(WindowBudget::Refuse, 12, 3);
    late(&mut r);
    assert_eq!(r.over_budget(), None);
    let mut r = ring(WindowBudget::Refuse, 11, 3);
    let before = held(&r);
    assert!(!late(&mut r));
    assert_eq!(r.over_budget().map(|(b, _)| b), Some(12 * F));
    assert_eq!(held(&r), before);
    assert_eq!((r.limit.held, r.bytes()), (10 * F, 10 * F));
    // And no row after it.
    assert!(!late(&mut r));
    assert_eq!(held(&r), before);
}

#[test]
fn a_thinning_ring_thins_on_the_row_that_grows_it() {
    let mut r = ring(WindowBudget::Thin, 12, 3);
    late(&mut r);
    assert_eq!((r.len(), r.every), (5, 3));
    let mut r = ring(WindowBudget::Thin, 11, 3);
    late(&mut r);
    assert_eq!((r.len(), r.every), (3, 6));
    assert_eq!(r.limit.held, r.bytes());
    assert_eq!(r.over_budget(), None);
}

/// `could_outgrow` on each side of each of its conditions.
#[test]
fn a_ring_outgrows_only_where_a_larger_snapshot_would_refuse() {
    let r = ring(WindowBudget::Refuse, 30, 1);
    // Five held and one to come, five floats each: 30 fit, 35 do not.
    assert_eq!(r.could_outgrow(1, 2 * F, 5 * F), None);
    assert_eq!(r.could_outgrow(2, 2 * F, 5 * F), Some(5 * F));
    // Every snapshot, held and to come, at its largest: none can grow.
    assert_eq!(r.could_outgrow(1000, 2 * F, 2 * F), None);
    // Those held smaller than the next: they can.
    assert_eq!(r.could_outgrow(1000, 3 * F, 3 * F), Some(3 * F));
    // A thinning ring refuses nothing.
    let r = ring(WindowBudget::Thin, 30, 1);
    assert_eq!(r.could_outgrow(1000, 2 * F, 5 * F), None);
}
