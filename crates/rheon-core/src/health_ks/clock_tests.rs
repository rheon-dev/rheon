//! The clock form of the feature KS check (PLAN 538's remainder): exact p at
//! every pair of sizes, the edges of both spans, gaps, weight 0, the cap and
//! a saved state.

use super::*;

/// `n choose k`, exact in `u64` at the sizes here.
fn choose(n: u64, k: u64) -> u64 {
    (0..k).fold(1u64, |c, i| c * (n - i) / (i + 1))
}

/// The integer statistic `h` of the interleaving `mask` of `n1 + n2`
/// distinct values: bit `t` set puts the `t`-th smallest value in the first
/// sample.
fn h_of(mask: u32, n1: usize, n2: usize) -> (u64, u64) {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for t in 0..(n1 + n2) {
        if mask >> t & 1 == 1 {
            a.push(t as f64);
        } else {
            b.push(t as f64);
        }
    }
    let (_, h, lcm) = ks_2samp_stat_sorted(&a, &b);
    (h, lcm)
}

/// Exactness at every size, with no statistics: for all `n1, n2 <= 6`, every
/// one of the `C(n1 + n2, n1)` interleavings is enumerated, and the p-value
/// at each statistic is the share of interleavings whose statistic is at
/// least as large. `D = 1` gives `2 / C(n1 + n2, n1)`.
#[test]
fn the_p_value_is_the_share_of_interleavings_at_every_size_to_six() {
    let (mut row, mut nxt) = (Vec::new(), Vec::new());
    for n1 in 1..=6usize {
        for n2 in 1..=6usize {
            let n = n1 + n2;
            let total = choose(n as u64, n1 as u64);
            let hs: Vec<(u64, u64)> = (0u32..(1 << n))
                .filter(|m| m.count_ones() as usize == n1)
                .map(|m| h_of(m, n1, n2))
                .collect();
            assert_eq!(hs.len() as u64, total);
            let lcm = hs[0].1;
            for &(h, _) in &hs {
                let at_least = hs.iter().filter(|&&(g, _)| g >= h).count() as f64;
                let want = at_least / total as f64;
                let got = ks_2samp_pvalue_in(n1, n2, h, lcm, &mut row, &mut nxt);
                assert!(
                    (got - want).abs() <= 1e-14 * want.max(1e-300),
                    "({n1}, {n2}) h {h}: {got} against {want}"
                );
            }
            let floor = ks_2samp_pvalue_in(n1, n2, lcm, lcm, &mut row, &mut nxt);
            let want = 2.0 / total as f64;
            assert!(
                (floor - want).abs() <= 1e-14 * want,
                "({n1}, {n2}) D = 1: {floor} against {want}"
            );
        }
    }
}

fn units(v: f64) -> KsSpan {
    KsSpan { units: v, ns: None }
}

fn row(n: i128) -> Stamp {
    Stamp::Int(n, 0.0)
}

/// The same through the ring: two separated samples of every size to six,
/// set apart on the clock, read as `D = 1` at `2 / C(n1 + n2, n1)` with
/// their counts.
#[test]
fn a_clock_read_is_exact_at_the_sizes_in_hand() {
    for n1 in 1..=6usize {
        for n2 in 1..=6usize {
            let mut ks = FeatureHealthKs::new_clock(1, units(100.0), units(10.0), u64::MAX);
            // The reference at stamps 0.., the recent sample within 10 of
            // the read at 50.
            for t in 0..n1 {
                ks.update_at(&[t as f64], 1.0, 1.0, Some(row(t as i128)));
            }
            for t in 0..n2 {
                ks.update_at(&[100.0 + t as f64], 1.0, 1.0, Some(row(45 + t as i128)));
            }
            let b = ks.bounds_at(1.0, Some(row(50))).unwrap();
            assert_eq!(b.counts(), (n1, n2));
            let (d, p) = ks.read_at(0, b).unwrap();
            assert_eq!(d, 1.0);
            let want = 2.0 / choose((n1 + n2) as u64, n1 as u64) as f64;
            assert!((p - want).abs() <= 1e-14 * want, "({n1}, {n2}): {p} {want}");
        }
    }
}

/// On the row clock a span of `R` holds the `R - 1` rows before this one (a
/// row exactly one span old has left), so the clock form at `(W, r)` is the
/// rows form at `(W - 1, r - 1)` once that is full, to the bit, row by row.
#[test]
fn the_row_clock_is_the_rows_form_one_short_once_full() {
    let (w, r) = (9usize, 4usize);
    let mut clock = FeatureHealthKs::new_clock(2, units(w as f64), units(r as f64), u64::MAX);
    let mut rows = FeatureHealthKs::new(2, w - 1, r - 1);
    let mut x = 0.3_f64;
    for n in 1..=60i128 {
        let b = clock.bounds_at(1.0, Some(row(n))).unwrap();
        let full = n > (w - 1) as i128;
        if full {
            assert_eq!(b.counts(), (w - r, r - 1), "row {n}");
            for i in 0..2 {
                assert_eq!(clock.read_at(i, b), rows.read(i), "row {n} feature {i}");
            }
        } else {
            assert_eq!(rows.read(0), None);
        }
        x = (x * 3.7 + 0.11).fract();
        let v = [x, (x * 7.0).fract() - 0.5];
        clock.update_at(&v, 1.0, 1.0, Some(row(n)));
        rows.update(&v, 1.0);
    }
}

/// Both edges to the nanosecond on a temporal clock: a row exactly a span
/// old has left it, a row a nanosecond younger has not.
#[test]
fn each_edge_is_exact_to_the_nanosecond() {
    let s = 1_000_000_000_i128;
    let span = |secs: i128| KsSpan {
        units: secs as f64,
        ns: Some(secs * s),
    };
    let mut ks = FeatureHealthKs::new_clock(1, span(10), span(3), u64::MAX);
    ks.update_at(&[1.0], 1.0, 0.0, Some(Stamp::Ns(0)));
    ks.update_at(&[2.0], 1.0, 0.0, Some(Stamp::Ns(7 * s)));
    // At 10 s the first row is exactly a window old: gone. The second is
    // exactly `recent` old: in the reference.
    let b = ks.bounds_at(0.0, Some(Stamp::Ns(10 * s))).unwrap();
    assert_eq!(b.counts(), (1, 0));
    let b = ks.bounds_at(0.0, Some(Stamp::Ns(10 * s - 1))).unwrap();
    assert_eq!(b.counts(), (1, 1));
    assert_eq!(b.lo, 0);
    // A nanosecond earlier the first is in the window, the second recent.
    let b = ks.bounds_at(0.0, Some(Stamp::Ns(10 * s - 1))).unwrap();
    assert_eq!((b.lo, b.mid, b.end), (0, 1, 2));
}

/// A gap longer than the recent span gives null with an empty recent sample,
/// then values again; a gap longer than the window empties both.
#[test]
fn gaps_empty_the_recent_sample_then_both() {
    let mut ks = FeatureHealthKs::new_clock(1, units(10.0), units(2.0), u64::MAX);
    for t in 0..6 {
        ks.update_at(&[t as f64], 1.0, 1.0, Some(Stamp::from(t as f64)));
    }
    // Just past the recent span from the last row.
    let b = ks.bounds_at(3.0, Some(Stamp::from(8.0))).unwrap();
    assert_eq!(b.counts(), (6, 0));
    assert_eq!(ks.read_at(0, b), None);
    ks.update_at(&[8.0], 1.0, 3.0, Some(Stamp::from(8.0)));
    let b = ks.bounds_at(1.0, Some(Stamp::from(9.0))).unwrap();
    assert_eq!(b.counts(), (6, 1));
    assert!(ks.read_at(0, b).is_some());
    ks.update_at(&[9.0], 1.0, 1.0, Some(Stamp::from(9.0)));
    // A gap past the window.
    let b = ks.bounds_at(30.0, Some(Stamp::from(39.0))).unwrap();
    assert_eq!(b.counts(), (0, 0));
    assert_eq!(ks.read_at(0, b), None);
    ks.update_at(&[1.0], 1.0, 30.0, Some(Stamp::from(39.0)));
    assert_eq!(ks.state_bytes(), feature_ks_clock_row_bytes(1));
}

/// A row of weight 0 changes nothing, the place included; a row with a
/// non-finite feature moves the clock and is held by no ring.
#[test]
fn weight_zero_moves_nothing_and_a_nonfinite_row_only_the_clock() {
    let mut ks = FeatureHealthKs::new_clock(2, units(5.0), units(2.0), u64::MAX);
    ks.update_at(&[1.0, 2.0], 1.0, 1.0, None);
    let before = ks.clone();
    ks.update_at(&[1e9, -1e9], 0.0, 4.0, None);
    assert_eq!(ks, before);
    ks.update_at(&[f64::NAN, 1.0], 1.0, 1.0, None);
    assert_eq!(ks.state_bytes(), feature_ks_clock_row_bytes(2));
    // The place moved by the non-finite row: 1 + 1, so a read 3 later is
    // at 5, where the held row (at 1) is 4 old.
    let b = ks.bounds_at(3.0, None).unwrap();
    assert_eq!(b.counts(), (1, 0));
    let b = ks.bounds_at(4.0, None).unwrap();
    assert_eq!(b.counts(), (0, 0));
}

/// The cap: a warning once, past half, and at the row past the cap nothing
/// is taken, nor anything after it.
#[test]
fn the_cap_warns_past_half_and_refuses_past_it() {
    let row_bytes = feature_ks_clock_row_bytes(2);
    let cap = 4 * row_bytes;
    let mut ks = FeatureHealthKs::new_clock(2, units(100.0), units(2.0), cap);
    for t in 0..2 {
        ks.update_at(&[t as f64, 0.0], 1.0, 1.0, None);
        assert_eq!(ks.take_state_warning(), None);
    }
    ks.update_at(&[2.0, 0.0], 1.0, 1.0, None);
    assert_eq!(ks.take_state_warning(), Some((3 * row_bytes, cap)));
    assert_eq!(ks.warned(), Some(true));
    ks.update_at(&[3.0, 0.0], 1.0, 1.0, None);
    assert_eq!(ks.take_state_warning(), None);
    assert_eq!(ks.state_over_cap(), None);
    let full = ks.clone();
    ks.update_at(&[4.0, 0.0], 1.0, 1.0, None);
    assert_eq!(ks.state_over_cap(), Some((5 * row_bytes, cap)));
    assert_eq!(ks.state_bytes(), full.state_bytes());
    ks.update_at(&[5.0, 0.0], 1.0, 50.0, None);
    assert_eq!(ks.state_bytes(), full.state_bytes());
    // A refused state is whole: within its cap, `over` past it.
    assert!(ks.has_shape_clock(2, units(100.0), units(2.0)));
}

/// A state saved inside the spans loads and goes on to the bit; the rows
/// form writes no key of the clock form; a clock state is not a rows one.
#[test]
fn a_saved_clock_state_goes_on_to_the_bit() {
    let step = |ks: &mut FeatureHealthKs, t: i128| {
        let x = ((t as f64) * 0.618_033_988_75).fract();
        let b = ks.bounds_at(1.0, Some(row(t))).unwrap();
        let out = (b.counts(), ks.read_at(0, b), ks.read_at(1, b));
        ks.update_at(&[x, -x * x], 1.0, 1.0, Some(row(t)));
        out
    };
    let mut a = FeatureHealthKs::new_clock(2, units(6.0), units(2.0), 1 << 20);
    for t in 1..=10 {
        step(&mut a, t);
    }
    let bytes = rmp_serde::to_vec_named(&a).unwrap();
    let mut b: FeatureHealthKs = rmp_serde::from_slice(&bytes).unwrap();
    assert!(b.has_shape_clock(2, units(6.0), units(2.0)));
    assert!(!b.has_shape(2, 0, 0, u64::MAX));
    assert!(!b.has_shape_clock(2, units(6.0), units(3.0)));
    assert_eq!(rmp_serde::to_vec_named(&b).unwrap(), bytes);
    for t in 11..=30 {
        assert_eq!(step(&mut a, t), step(&mut b, t), "row {t}");
    }
    let rows = rmp_serde::to_vec_named(&FeatureHealthKs::new(2, 10, 4)).unwrap();
    assert!(!rows.windows(5).any(|w| w == b"clock"));
}

/// The p-value cache is keyed on the sizes as well as the statistic: the
/// same `h` at other sizes is computed afresh. Separated samples of `(2, 2)`
/// and of `(1, 2)` both have `h = 2` over `lcm = 2`, at `1/3` and `2/3`.
#[test]
fn the_cache_is_keyed_on_the_sizes() {
    let mut ks = FeatureHealthKs::new_clock(1, units(20.0), units(5.0), u64::MAX);
    for (t, v) in [(0, 0.0), (10, 1.0), (16, 5.0), (17, 6.0)] {
        ks.update_at(&[v], 1.0, 1.0, Some(row(t)));
    }
    let b = ks.bounds_at(1.0, Some(row(18))).unwrap();
    assert_eq!(b.counts(), (2, 2));
    let (_, p) = ks.read_at(0, b).unwrap();
    assert!((p - 1.0 / 3.0).abs() < 1e-15, "{p}");
    let b = ks.bounds_at(1.0, Some(row(20))).unwrap();
    assert_eq!(b.counts(), (1, 2));
    let (d, p) = ks.read_at(0, b).unwrap();
    assert_eq!(d, 1.0);
    assert!((p - 2.0 / 3.0).abs() < 1e-15, "{p}");
}
