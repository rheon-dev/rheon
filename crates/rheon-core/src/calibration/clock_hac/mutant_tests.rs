//! Behaviour of the clock-duration HAC accumulators: what they report, what
//! a restore refuses, how their sums age, and the kernel sums by their
//! double-sum definition.

use super::*;
use crate::{Calibration, Coverage, HacKernel};

/// One damage to a saved state: its name, and the edit that makes it.
type Damage<T> = (&'static str, fn(&mut T));

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

const BIG: u64 = 1 << 20;

fn at(t: f64) -> Stamp {
    Stamp::Raw(t, 0.0)
}

/// Three rows one clock unit apart under a truncated window.
fn hac_with_rows() -> ClockHac {
    let mut h = ClockHac::new(7.0, Some(7_000_000_000), BIG).with_window(HacKernel::Truncated);
    for (i, (p, y)) in [(1.0, 2.0), (2.0, 1.5), (-1.0, 0.5)]
        .into_iter()
        .enumerate()
    {
        assert!(h.try_update(p, y, 0.9, 1.5, 1.0, Some(at(i as f64))));
    }
    h
}

fn cov_with_rows() -> ClockCoverageHac {
    let mut h =
        ClockCoverageHac::new(7.0, Some(7_000_000_000), BIG).with_window(HacKernel::Truncated);
    for (i, u) in [0.3, -0.7, 0.3].into_iter().enumerate() {
        assert!(h.try_update(u, 0.9, 1.0, Some(at(i as f64))));
    }
    h
}

/// The nanosecond and the float stamps are read as exact ratios of the
/// bandwidth; a nanosecond bandwidth of 0 is none, and the float one is
/// read.
#[test]
fn a_ratio_reads_the_exact_nanosecond_bandwidth_where_one_is_set() {
    let (now, older) = (Stamp::Ns(2_000_000_000), Stamp::Ns(1_000_000_000));
    assert_eq!(dt_ratio(now, older, 6.0, Some(4_000_000_000)), 0.25);
    assert_eq!(dt_ratio(now, older, 6.0, None), 1.0 / 6.0);
    assert_eq!(dt_ratio(now, older, 6.0, Some(0)), 1.0 / 6.0);
    // An older row ahead of this one reads 0.
    assert_eq!(dt_ratio(older, now, 6.0, Some(4_000_000_000)), 0.0);
}

/// A stamp is finite where every floating part is, an integer stamp's
/// fraction also within one unit either way.
#[test]
fn a_stamp_is_finite_where_its_floating_parts_are() {
    assert!(stamp_is_finite(Stamp::Ns(i128::MAX)));
    assert!(stamp_is_finite(Stamp::Raw(1.0, 2.0)));
    assert!(!stamp_is_finite(Stamp::Raw(f64::NAN, 2.0)));
    assert!(!stamp_is_finite(Stamp::Raw(1.0, f64::INFINITY)));
    for f in [0.0, 0.5, 1.0, -1.0] {
        assert!(stamp_is_finite(Stamp::Int(3, f)), "{f}");
    }
    for f in [1.5, -1.5, f64::NAN, f64::INFINITY] {
        assert!(!stamp_is_finite(Stamp::Int(3, f)), "{f}");
    }
}

/// A place on the decayed clock moves by the offset the two clocks hold
/// between them, exactly, and only between stamps of one form that share
/// the offset's part.
#[test]
fn a_place_is_rebased_by_the_offset_between_the_clocks() {
    assert_eq!(
        rebase(Stamp::Ns(10), Stamp::Ns(15), Stamp::Ns(100)),
        Some(Stamp::Ns(95))
    );
    assert_eq!(
        rebase(
            Stamp::Raw(3.0, 2.0),
            Stamp::Raw(9.0, 2.0),
            Stamp::Raw(9.0, 7.0)
        ),
        Some(Stamp::Raw(3.0, 7.0))
    );
    assert_eq!(
        rebase(
            Stamp::Raw(3.0, 2.0),
            Stamp::Raw(9.0, 1.0),
            Stamp::Raw(9.0, 7.0)
        ),
        None
    );
    assert_eq!(
        rebase(
            Stamp::Int(5, 0.25),
            Stamp::Int(7, 0.25),
            Stamp::Int(10, 0.5)
        ),
        Some(Stamp::Int(8, 0.5))
    );
    assert_eq!(
        rebase(
            Stamp::Int(5, 0.25),
            Stamp::Int(7, 0.75),
            Stamp::Int(10, 0.5)
        ),
        None
    );
    assert_eq!(
        rebase(Stamp::Ns(1), Stamp::Raw(1.0, 0.0), Stamp::Ns(2)),
        None
    );
}

/// A rebase carries every ring stamp and the place, or says it cannot.
#[test]
fn a_ring_moves_to_the_elapsed_clock_or_says_it_cannot() {
    let mut place = Place::default();
    place.hand(at(2.0));
    place.step(1.0);
    let mut stamps = [at(1.0), at(2.0)];
    assert!(ring_to_elapsed(
        stamps.iter_mut(),
        &mut place,
        (Some(at(2.0)), Some(Stamp::Raw(2.0, 5.0))),
    ));
    assert_eq!(stamps, [Stamp::Raw(1.0, 5.0), Stamp::Raw(2.0, 5.0)]);
    assert_eq!(place.peek(1.0), Stamp::Raw(2.0, 4.0), "the place moved too");
    let unchanged = stamps;
    assert!(!ring_to_elapsed(
        stamps.iter_mut(),
        &mut place,
        (None, None)
    ));
    assert!(!ring_to_elapsed(
        stamps.iter_mut(),
        &mut place,
        (Some(at(2.0)), Some(at(3.0))),
    ));
    assert_eq!(stamps, unchanged, "a refused move changes nothing");
    // The ring moves and the place cannot: still refused.
    let mut far = Place::default();
    far.hand(Stamp::Ns(1));
    far.step(0.0);
    let mut one = [at(1.0)];
    assert!(!ring_to_elapsed(
        one.iter_mut(),
        &mut far,
        (Some(at(0.0)), Some(Stamp::Raw(0.0, 1.0))),
    ));
    assert_eq!(one, [at(1.0)]);
}

/// What a fresh accumulator was built with is what it reports, and its
/// ring's bytes are the fixed part plus one entry each.
#[test]
fn a_clock_ring_reports_what_it_was_set_with() {
    let mut h = ClockHac::new(7.0, Some(7_000_000_000), 4000);
    assert_eq!(h.bandwidth(), 7.0);
    assert_eq!(h.bandwidth_ns(), Some(7_000_000_000));
    assert_eq!(h.span(), (7.0, Some(7_000_000_000)));
    assert_eq!(ClockHac::new(5.0, None, 4000).bandwidth_ns(), None);
    assert_eq!((h.cap_bytes(), h.ring_len()), (4000, 0));
    assert_eq!(h.state_bytes(), 160);
    assert!(!h.warned());
    assert!(h.window().is_none());
    for i in 0..2 {
        assert!(h.try_update(1.0, 2.0, 1.0, 1.0, 1.0, Some(at(f64::from(i)))));
    }
    assert_eq!((h.ring_len(), h.state_bytes()), (2, 160 + 2 * 48));
    h.mark_warned();
    assert!(h.warned());
    h.set_cap(5000);
    assert_eq!(h.cap_bytes(), 5000);
    h.set_cap(1);
    assert_eq!(
        h.cap_bytes(),
        160,
        "a cap below the fixed part is raised to it"
    );
    let w = ClockHac::new(7.0, None, BIG).with_window(HacKernel::Trapezoid);
    assert_eq!(w.window(), Some(HacKernel::Trapezoid));
    assert_eq!(w.meat_w, Some([0.0; 4]));
    let b = ClockHac::new(7.0, None, BIG).with_window(HacKernel::Bartlett);
    assert_eq!(
        (b.window(), b.meat_w),
        (None, None),
        "Bartlett's is kept once"
    );
}

#[test]
fn a_coverage_clock_ring_reports_what_it_was_set_with() {
    let mut h = ClockCoverageHac::new(7.0, Some(7_000_000_000), 4000);
    assert_eq!(h.span(), (7.0, Some(7_000_000_000)));
    assert_eq!(ClockCoverageHac::new(5.0, None, 4000).span(), (5.0, None));
    assert_eq!((h.cap_bytes(), h.ring_len()), (4000, 0));
    assert_eq!(ClockCoverageHac::bytes_for(3), 128 + 3 * 40);
    assert_eq!(h.state_bytes(), 128);
    assert!(!h.warned());
    assert!(h.window().is_none() && h.lagged_window().is_none());
    assert_eq!(h.state_over_cap(), None);
    for i in 0..2 {
        assert!(h.try_update(0.5, 1.0, 1.0, Some(at(f64::from(i)))));
    }
    assert_eq!((h.ring_len(), h.state_bytes()), (2, 128 + 2 * 40));
    h.mark_warned();
    assert!(h.warned());
    h.set_cap(5000);
    assert_eq!(h.cap_bytes(), 5000);
    h.set_cap(1);
    assert_eq!(h.cap_bytes(), 128);
    let w = ClockCoverageHac::new(7.0, None, BIG).with_window(HacKernel::Truncated);
    assert_eq!(w.window(), Some(HacKernel::Truncated));
    assert_eq!(w.lagged_window(), Some(0.0));
    let b = ClockCoverageHac::new(7.0, None, BIG).with_window(HacKernel::Bartlett);
    assert_eq!((b.window(), b.lagged_window()), (None, None));
}

/// Past half the cap the warning is raised once and drained once; a row past
/// the cap is refused and recorded, leaving the ring as it was.
#[test]
fn a_coverage_clock_ring_warns_and_refuses_at_its_cap() {
    let cap = ClockCoverageHac::bytes_for(2);
    let mut h = ClockCoverageHac::new(100.0, None, cap);
    assert!(h.try_update(0.5, 1.0, 1.0, Some(at(0.0))));
    assert_eq!(
        h.take_state_warning(),
        Some((ClockCoverageHac::bytes_for(1), cap))
    );
    assert_eq!(h.take_state_warning(), None);
    assert!(h.try_update(0.5, 1.0, 1.0, Some(at(1.0))));
    assert_eq!(h.take_state_warning(), None);
    let before = (h.lagged, h.g, h.ring.clone());
    assert!(!h.try_update(0.5, 1.0, 1.0, Some(at(2.0))));
    assert_eq!(
        h.state_over_cap(),
        Some((ClockCoverageHac::bytes_for(3), cap))
    );
    assert_eq!((h.lagged, h.g, h.ring.clone()), before);
    assert!(
        !h.try_update(0.5, 1.0, 1.0, Some(at(3.0))),
        "refused from then on"
    );
    h.age_and_step(0.5, 1.0, Some(at(4.0)));
    assert_eq!((h.lagged, h.g, h.ring.clone()), before);
}

/// The cap counts the ring after its expired rows leave, so a ring that
/// keeps only its bandwidth's rows runs for ever under a cap that fits them.
#[test]
fn the_cap_counts_the_ring_after_expiry() {
    let mut h = ClockHac::new(1.5, None, ClockHac::bytes_for(2));
    let mut c = ClockCoverageHac::new(1.5, None, ClockCoverageHac::bytes_for(2));
    for i in 0..20 {
        let t = f64::from(i);
        assert!(
            h.try_update(1.0, 2.0, 1.0, 1.0, 1.0, Some(at(t))),
            "row {i}"
        );
        assert!(c.try_update(0.5, 1.0, 1.0, Some(at(t))), "row {i}");
        assert!(h.ring_len() <= 2 && c.ring_len() <= 2);
    }
    assert_eq!((h.state_over_cap(), c.state_over_cap()), (None, None));
}

/// A restored ring is refused where any one field is damaged.
#[test]
fn a_damaged_clock_ring_is_refused() {
    let good = hac_with_rows();
    let shape = |h: &ClockHac| h.has_shape(7.0, Some(7_000_000_000));
    assert!(shape(&good));
    assert!(
        !good.has_shape(8.0, Some(7_000_000_000)),
        "another bandwidth"
    );
    assert!(!good.has_shape(7.0, None), "another nanosecond bandwidth");
    for b in [0.0, -1.0, f64::INFINITY] {
        let mut h = good.clone();
        h.bandwidth = b;
        assert!(!h.has_shape(b, Some(7_000_000_000)), "bandwidth {b}");
    }
    let damage: Vec<Damage<ClockHac>> = vec![
        ("cap below the fixed part", |h| {
            h.ring.clear();
            h.cap_bytes = 100;
        }),
        ("origin", |h| h.origin = Some(f64::NAN)),
        ("bread", |h| h.bread[1] = f64::NAN),
        ("meat", |h| h.meat[2] = f64::INFINITY),
        ("window without its meat", |h| h.meat_w = None),
        ("meat without its window", |h| h.window = None),
        ("window meat", |h| {
            h.meat_w = Some([0.0, f64::NAN, 0.0, 0.0])
        }),
        ("negative bread", |h| h.bread[0] = -1.0),
        ("negative bread", |h| h.bread[3] = -1.0),
        ("negative meat", |h| h.meat[0] = -1.0),
        ("negative meat", |h| h.meat[3] = -1.0),
        ("more ring than the cap", |h| h.cap_bytes = 160 + 2 * 48),
        ("over at the cap", |h| h.over = Some(h.cap_bytes)),
        ("over under the cap", |h| h.over = Some(h.cap_bytes - 1)),
        ("stamp", |h| h.ring[1].stamp = Stamp::Raw(f64::NAN, 0.0)),
        ("first score", |h| h.ring[1].u[0] = f64::NAN),
        ("second score", |h| h.ring[2].u[1] = f64::INFINITY),
        ("ring out of order", |h| {
            h.ring[0].stamp = Stamp::Raw(5.0, 0.0)
        }),
    ];
    for (what, f) in damage {
        let mut h = good.clone();
        f(&mut h);
        assert!(!shape(&h), "{what}");
    }
    let mut h = good.clone();
    h.over = Some(h.cap_bytes + 1);
    assert!(shape(&h), "a row recorded past the cap is a shape");
    let mut h = good.clone();
    h.ring[1].stamp = h.ring[0].stamp;
    assert!(shape(&h), "two rows at one instant are in order");
    let mut h = good.clone();
    h.cap_bytes = ClockHac::bytes_for(3);
    assert!(shape(&h), "a ring at its cap is a shape");
}

#[test]
fn a_damaged_coverage_clock_ring_is_refused() {
    let good = cov_with_rows();
    let shape = |h: &ClockCoverageHac| h.has_shape(7.0, Some(7_000_000_000));
    assert!(shape(&good));
    assert!(!good.has_shape(8.0, Some(7_000_000_000)));
    assert!(!good.has_shape(7.0, None));
    for b in [0.0, -1.0, f64::INFINITY] {
        let mut h = good.clone();
        h.bandwidth = b;
        assert!(!h.has_shape(b, Some(7_000_000_000)), "bandwidth {b}");
    }
    let damage: Vec<Damage<ClockCoverageHac>> = vec![
        ("cap below the fixed part", |h| {
            h.ring.clear();
            h.cap_bytes = 100;
        }),
        ("lagged", |h| h.lagged = f64::NAN),
        ("window without its sum", |h| h.lagged_w = None),
        ("sum without its window", |h| h.window = None),
        ("window sum", |h| h.lagged_w = Some(f64::NAN)),
        ("lag 0", |h| h.g = f64::NAN),
        ("negative lag 0", |h| h.g = -1.0),
        ("more ring than the cap", |h| h.cap_bytes = 128 + 2 * 40),
        ("over at the cap", |h| h.over = Some(h.cap_bytes)),
        ("over under the cap", |h| h.over = Some(h.cap_bytes - 1)),
        ("stamp", |h| h.ring[1].stamp = Stamp::Raw(f64::NAN, 0.0)),
        ("score", |h| h.ring[1].u = f64::NAN),
        ("ring out of order", |h| {
            h.ring[0].stamp = Stamp::Raw(5.0, 0.0)
        }),
    ];
    for (what, f) in damage {
        let mut h = good.clone();
        f(&mut h);
        assert!(!shape(&h), "{what}");
    }
    let mut h = good.clone();
    h.over = Some(h.cap_bytes + 1);
    assert!(shape(&h));
    let mut h = good.clone();
    h.ring[1].stamp = h.ring[0].stamp;
    assert!(shape(&h));
    let mut h = good.clone();
    h.cap_bytes = ClockCoverageHac::bytes_for(3);
    assert!(shape(&h));
}

/// A ring saved on the decayed clock is emptied by a cut once, and left
/// alone after.
#[test]
fn a_saved_ring_on_the_decayed_clock_is_cut_once() {
    let mut h = hac_with_rows();
    h.cut();
    assert_eq!(h.ring_len(), 3, "a ring on the elapsed clock stays");
    h.elapsed = false;
    h.cut();
    assert_eq!((h.ring_len(), h.elapsed), (0, true));
    assert!(h.try_update(1.0, 2.0, 1.0, 1.0, 1.0, Some(at(3.0))));
    h.cut();
    assert_eq!(h.ring_len(), 1);
    let mut c = cov_with_rows();
    c.cut();
    assert_eq!(c.ring_len(), 3);
    c.elapsed = false;
    c.cut();
    assert_eq!((c.ring_len(), c.elapsed), (0, true));
    assert!(c.try_update(0.5, 1.0, 1.0, Some(at(3.0))));
    c.cut();
    assert_eq!(c.ring_len(), 1);
}

/// A ring saved on the decayed clock moves once to the elapsed one, its
/// place with it; where it cannot move it is emptied.
#[test]
fn a_saved_ring_moves_to_the_elapsed_clock_once() {
    let to = (Some(at(2.0)), Some(Stamp::Raw(2.0, -4.0)));
    let stamps = |h: &ClockHac| h.ring.iter().map(|e| e.stamp).collect::<Vec<_>>();
    let cstamps = |h: &ClockCoverageHac| h.ring.iter().map(|e| e.stamp).collect::<Vec<_>>();
    let moved = vec![
        Stamp::Raw(0.0, -4.0),
        Stamp::Raw(1.0, -4.0),
        Stamp::Raw(2.0, -4.0),
    ];
    let kept = vec![at(0.0), at(1.0), at(2.0)];
    let mut h = hac_with_rows();
    h.to_elapsed(to);
    assert_eq!(stamps(&h), kept, "already on the elapsed clock");
    h.elapsed = false;
    h.to_elapsed(to);
    assert_eq!(stamps(&h), moved);
    assert!(h.elapsed);
    assert_eq!(
        h.place.peek(1.0),
        Stamp::Raw(2.0, -5.0),
        "the place moved too"
    );
    let mut h = hac_with_rows();
    h.elapsed = false;
    h.to_elapsed((None, None));
    assert_eq!((h.ring_len(), h.elapsed), (0, true));
    let mut c = cov_with_rows();
    c.to_elapsed(to);
    assert_eq!(cstamps(&c), kept);
    c.elapsed = false;
    c.to_elapsed(to);
    assert_eq!(cstamps(&c), moved);
    assert!(c.elapsed);
    let mut c = cov_with_rows();
    c.elapsed = false;
    c.to_elapsed((None, None));
    assert_eq!((c.ring_len(), c.elapsed), (0, true));
}

/// Aging by `lam` takes the bread by `lam`, the meats by `lam²` and each
/// kept score by `lam`, and leaves the clock.
#[test]
fn aging_takes_each_sum_at_its_power_of_the_decay() {
    let h = hac_with_rows();
    let mut a = h.clone();
    a.age(0.5);
    for i in 0..4 {
        assert_eq!(a.bread[i], h.bread[i] * 0.5, "bread {i}");
        assert_eq!(a.meat[i], h.meat[i] * 0.25, "meat {i}");
        assert_eq!(
            a.meat_w.unwrap()[i],
            h.meat_w.unwrap()[i] * 0.25,
            "window {i}"
        );
    }
    for (e, f) in a.ring.iter().zip(&h.ring) {
        assert_eq!(e.u, [f.u[0] * 0.5, f.u[1] * 0.5]);
        assert_eq!(e.stamp, f.stamp);
    }
    assert_eq!(a.place, h.place);

    let c = cov_with_rows();
    let mut a = c.clone();
    a.age(0.5);
    assert_eq!(a.lagged, c.lagged * 0.25);
    assert_eq!(a.g, c.g * 0.25);
    assert_eq!(a.lagged_window(), c.lagged_window().map(|v| v * 0.25));
    for (e, f) in a.ring.iter().zip(&c.ring) {
        assert_eq!((e.u, e.stamp), (f.u * 0.5, f.stamp));
    }
    assert_eq!(a.place, c.place);
}

/// A positive-weight row with no prediction ages the sums, moves the clock
/// and lets the rows past the bandwidth go; cleared lags leave the ring
/// empty.
#[test]
fn a_missing_row_steps_the_clock_and_expires_old_rows() {
    let mut h = hac_with_rows();
    let bread0 = h.bread[0];
    h.age_and_step(0.5, 1.0, Some(at(3.0)));
    assert_eq!(h.bread[0], bread0 * 0.5);
    assert_eq!(h.ring_len(), 3);
    h.age_and_step(1.0, 1.0, Some(at(7.5)));
    assert_eq!(h.ring_len(), 2, "the row at 0 is past the bandwidth of 7");
    h.age_and_step(1.0, 1.0, Some(at(100.0)));
    assert_eq!(h.ring_len(), 0);
    let mut h = hac_with_rows();
    h.clear_lags();
    assert_eq!(h.ring_len(), 0);

    let mut c = cov_with_rows();
    let g = c.g;
    c.age_and_step(0.5, 1.0, Some(at(3.0)));
    assert_eq!(c.g, g * 0.25);
    assert_eq!(c.ring_len(), 3);
    c.age_and_step(1.0, 1.0, Some(at(100.0)));
    assert_eq!(c.ring_len(), 0);
    let mut c = cov_with_rows();
    c.clear_lags();
    assert_eq!(c.ring_len(), 0);
}

/// The kernel of the row at distance `r` of the bandwidth, by its
/// definition.
fn k(kernel: HacKernel, r: f64) -> f64 {
    match kernel {
        HacKernel::Bartlett => (1.0 - r).max(0.0),
        HacKernel::Truncated => f64::from(u8::from(r < 0.5)),
        HacKernel::Trapezoid => (2.0 * (1.0 - r)).clamp(0.0, 1.0),
    }
}

/// The calibration ring's bread, meat and windowed meat are the double sums
/// over every row's score at its present weight, `z = (1, pred − origin)`,
/// under irregular gaps, decay and weights that are not one.
#[test]
fn the_clock_sums_are_their_double_sums_under_each_window() {
    for window in [HacKernel::Truncated, HacKernel::Trapezoid] {
        let bw = 4.0;
        let mut h = ClockHac::new(bw, None, BIG).with_window(window);
        let mut s = 11u64;
        let (mut t, mut origin) = (0.0, None);
        // (time, z, weight now, score now)
        let mut rows: Vec<(f64, [f64; 2], f64, [f64; 2])> = Vec::new();
        for i in 0..60 {
            t += 0.25 + (lcg(&mut s) + 0.5) * 1.5;
            let p = 3.0 * lcg(&mut s) + 4.0;
            let y = p + lcg(&mut s);
            let w = 0.5 + (lcg(&mut s) + 0.5) * 2.0;
            let lam = 0.9;
            assert!(h.try_update(p, y, lam, w, 1.0, Some(at(t))));
            let o = *origin.get_or_insert(p);
            for r in &mut rows {
                r.2 *= lam;
                r.3 = [r.3[0] * lam, r.3[1] * lam];
            }
            let z = [1.0, p - o];
            let we = w * (y - p);
            rows.push((t, z, w, [we * z[0], we * z[1]]));
            let (mut b, mut m, mut mw) = ([0.0; 4], [0.0; 4], [0.0; 4]);
            for a in &rows {
                for (r, c) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    b[r * 2 + c] += a.2 * a.1[r] * a.1[c];
                    for o in &rows {
                        let q = (a.0 - o.0).abs() / bw;
                        let pair = a.3[r] * o.3[c];
                        // The two windows' weights are over Bartlett's reach.
                        if q < 1.0 {
                            m[r * 2 + c] += k(HacKernel::Bartlett, q) * pair;
                            mw[r * 2 + c] += k(window, q) * pair;
                        }
                    }
                }
            }
            for i2 in 0..4 {
                let near = |x: f64, y: f64| (x - y).abs() <= 1e-10 * y.abs().max(1.0);
                assert!(near(h.bread[i2], b[i2]), "{window:?} row {i} bread {i2}");
                assert!(near(h.meat[i2], m[i2]), "{window:?} row {i} meat {i2}");
                let got = h.meat_w.unwrap()[i2];
                assert!(
                    near(got, mw[i2]),
                    "{window:?} row {i} window {i2}: {got} {}",
                    mw[i2]
                );
            }
        }
    }
}

/// The coverage ring's lagged sums and its lag 0 are the double sums over
/// every row's indicator score at its present weight.
#[test]
fn the_coverage_clock_sums_are_their_double_sums() {
    for window in [HacKernel::Truncated, HacKernel::Trapezoid] {
        let bw = 4.0;
        let mut h = ClockCoverageHac::new(bw, None, BIG).with_window(window);
        let mut s = 19u64;
        let mut t = 0.0;
        let mut rows: Vec<(f64, f64)> = Vec::new();
        for i in 0..80 {
            t += 0.25 + (lcg(&mut s) + 0.5) * 1.5;
            let u = 2.0 * lcg(&mut s);
            let lam = 0.93;
            assert!(h.try_update(u, lam, 1.0, Some(at(t))));
            rows.iter_mut().for_each(|r| r.1 *= lam);
            rows.push((t, u));
            let (mut lagged, mut lagged_w, mut g) = (0.0, 0.0, 0.0);
            for (a, x) in rows.iter().enumerate() {
                g += x.1 * x.1;
                for y in &rows[..a] {
                    let q = (x.0 - y.0) / bw;
                    if q < 1.0 {
                        lagged += k(HacKernel::Bartlett, q) * x.1 * y.1;
                        lagged_w += k(window, q) * x.1 * y.1;
                    }
                }
            }
            let near = |x: f64, y: f64| (x - y).abs() <= 1e-10 * y.abs().max(1.0);
            assert!(near(h.lagged(), lagged), "{window:?} row {i}");
            assert!(
                near(h.lagged_window().unwrap(), lagged_w),
                "{window:?} row {i}"
            );
            assert!(near(h.empirical_lag0(), g), "{window:?} row {i}");
        }
    }
}

/// A Wald statistic that would be infinite, or has no finite coefficients,
/// reads none.
#[test]
fn a_clock_wald_past_the_floats_reads_nothing() {
    let h = hac_with_rows();
    assert!(h.wald(0.5, 0.25).is_some());
    assert_eq!(h.wald(1e200, 0.0), None);
    assert_eq!(h.wald(f64::NAN, 0.0), None);
}

/// Whether the ring's next row would leave every diagonal sum finite, from
/// the definition computed at `2⁻⁶⁰⁰` per score (so `2⁻¹²⁰⁰` per sum),
/// where nothing overflows: the bread's `Σ ω z z'` and each meat's
/// `M λ² + u u' + 2 u v'`, with `v = Σ K(r) λ u_s` over the rows still in
/// reach, evaluated term by term as floats are.
fn would_stay_finite(h: &ClockHac, p: f64, y: f64, lam: f64, w: f64, now: f64) -> bool {
    let s = 2f64.powi(-600);
    let max = f64::MAX * s * s;
    let fits = |terms: &[f64]| {
        let mut sum = 0.0;
        terms.iter().all(|t| {
            sum += t;
            t.abs() <= max && sum.abs() <= max
        })
    };
    let origin = h.origin.unwrap_or(p);
    let z = [1.0, p - origin];
    let residual = y - p;
    (0..2).all(|i| {
        let zs = z[i] * s;
        let u = w * residual * s * z[i];
        let mut v = 0.0;
        let mut vw = 0.0;
        for e in &h.ring {
            let r = at(now).since(e.stamp) / h.bandwidth;
            if r < 1.0 {
                v += k(HacKernel::Bartlett, r) * (e.u[i] * s * lam);
                if let Some(window) = h.window {
                    vw += k(window, r) * (e.u[i] * s * lam);
                }
            }
        }
        fits(&[h.bread[i * 3] * s * s * lam, w * zs * zs])
            && fits(&[h.meat[i * 3] * s * s * lam * lam, u * u, 2.0 * u * v])
            && h.meat_w
                .is_none_or(|m| fits(&[m[i * 3] * s * s * lam * lam, u * u, 2.0 * u * vw]))
    })
}

/// A row enters the kernel sums exactly where it leaves every diagonal sum
/// finite, and no row ever leaves a sum that is not: residuals and feature
/// offsets at the square root of the largest float, under each window.
#[test]
fn a_row_enters_the_clock_sums_only_where_they_stay_finite() {
    let mut s = 1u64;
    let mut pick = |n: usize| (((lcg(&mut s) + 0.5) * n as f64) as usize).min(n - 1);
    let (mut refused, mut taken) = (0usize, 0usize);
    for stream in 0..40_000u32 {
        let window = [None, Some(HacKernel::Truncated), Some(HacKernel::Trapezoid)][pick(3)];
        // Huge residuals about a small feature, or a huge feature about an
        // exact fit: the meats' overflow, or the bread's.
        let bread_side = stream % 4 == 0;
        let mut h = ClockHac::new(4.0, None, BIG);
        if let Some(window) = window {
            h = h.with_window(window);
        }
        let mut t = 0.0;
        for row in 0..6 {
            t += [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 3.9, 4.0][pick(8)];
            let huge = |a: usize, b: usize| {
                let e = 150.0 + (a as f64) * 0.001 * 4.2;
                (if b == 0 { 1.0 } else { -1.0 }) * 10f64.powf(e.min(154.2))
            };
            let (a, b, c) = (pick(1001), pick(2), pick(5));
            let (p, resid) = if bread_side {
                (if row == 0 { 0.0 } else { huge(a, b) }, 0.0)
            } else {
                ([-2.0, -1.0, 0.0, 1.0, 2.0][c], huge(a, b))
            };
            let y = p + resid;
            let w = [0.5, 1.0, 2.0][pick(3)];
            let lam = [1.0, 0.5, 0.25][pick(3)];
            let want = would_stay_finite(&h, p, y, lam, w, t);
            let kept = h
                .ring
                .iter()
                .filter(|e| at(t).since(e.stamp) < h.bandwidth)
                .count();
            assert!(h.try_update(p, y, lam, w, 1.0, Some(at(t))));
            let entered = h.ring.len() == kept + 1;
            assert_eq!(
                entered, want,
                "stream {stream} row {row}: {p} {y} {lam} {w} {t}"
            );
            if want {
                taken += 1;
            } else {
                refused += 1;
            }
            assert!(
                h.bread.iter().chain(&h.meat).all(|v| v.is_finite()),
                "stream {stream}"
            );
            assert!(
                h.meat_w.is_none_or(|m| m.iter().all(|v| v.is_finite())),
                "stream {stream}"
            );
        }
    }
    assert!(
        refused > 10_000 && taken > 10_000,
        "{refused} refused, {taken} taken"
    );
}

/// A calibration and a coverage cut and move their saved ring as the ring
/// itself would.
#[test]
fn saved_rings_are_cut_and_moved_through_a_calibration_and_a_coverage() {
    let mut cal = Calibration::with_clock_bandwidth(100.0, None, BIG);
    let mut cov = Coverage::with_clock_bandwidth(0.8, 100.0, None, BIG);
    for i in 0..3 {
        cal.update_at(1.0, 2.0, 1.0, 1.0, 1.0, Some(at(f64::from(i))));
        cov.update_at(1.0, 2.0, 1.0, 1.0, 1.0, Some(at(f64::from(i))));
    }
    cal.clock_hac.as_mut().unwrap().elapsed = false;
    cov.clock_hac.as_mut().unwrap().elapsed = false;
    let to = (Some(at(2.0)), Some(Stamp::Raw(2.0, -4.0)));
    let (mut a, mut b) = (cal.clone(), cov.clone());
    a.to_elapsed(to);
    b.to_elapsed(to);
    let moved = |s: Stamp| s == Stamp::Raw(0.0, -4.0);
    assert!(moved(a.clock_hac.as_ref().unwrap().ring[0].stamp));
    assert!(moved(b.clock_hac.as_ref().unwrap().ring[0].stamp));
    cal.cut();
    cov.cut();
    assert_eq!(cal.clock_hac.as_ref().unwrap().ring_len(), 0);
    assert_eq!(cov.clock_hac.as_ref().unwrap().ring_len(), 0);
}
