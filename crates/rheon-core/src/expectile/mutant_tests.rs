//! Tests that hold `expectile.rs`'s lines to numbers a mutation of them
//! would change (the survivors of W11's changed-lines pass): the refit
//! buffer's shape, the bytes the refit holds and reserves, what a span's row
//! is charged and when, the warning's flag, and the centred fallback's guard.

use super::tests::{cfg_of, stream_of};
use super::*;

const S: i128 = 1_000_000_000;

fn stamp_bytes() -> u64 {
    std::mem::size_of::<Option<Stamp>>() as u64
}

fn spanned(k: usize, targets: usize) -> Expectile {
    let mut c = cfg_of(k, 0.7);
    c.n_targets = targets;
    c.refit_clock = Some(1e12);
    Expectile::new(c).unwrap()
}

/// A waiting buffer holds fewer rows than its count, none once it is done; a
/// buffer with a first stamp is a span's.
#[test]
fn a_refit_buffers_shape_is_its_counts() {
    let rows = |learned: u32| Refit {
        rows: vec![0.0; learned as usize * 4],
        learned,
        ..Refit::new()
    };
    let count_cfg = |refit_rows: u32| {
        let mut c = cfg_of(2, 0.7);
        c.refit_rows = refit_rows;
        c
    };
    let span_cfg = |refit_rows: u32| {
        let mut c = cfg_of(2, 0.7);
        c.refit_rows = refit_rows;
        c.refit_clock = Some(10.0);
        c
    };
    let adapt_cfg = || {
        let mut c = cfg_of(2, 0.7);
        c.adaptive_refit = true;
        c
    };
    assert!(rows(5).fits(4, &count_cfg(6)));
    assert!(
        !rows(6).fits(4, &count_cfg(6)),
        "as many as its count: it ran"
    );
    assert!(!rows(7).fits(4, &count_cfg(6)));
    let spanned = |learned: u32| Refit {
        first: Some(Stamp::from(0.0)),
        ..rows(learned)
    };
    assert!(
        spanned(7).fits(4, &span_cfg(6)),
        "a span holds what its span has"
    );
    assert!(
        !rows(7).fits(4, &span_cfg(6)),
        "a span's rows run from its first stamp"
    );
    assert!(rows(0).fits(4, &count_cfg(0)));
    assert!(!rows(1).fits(4, &count_cfg(0)), "a count of 0 reads as 1");
    assert!(rows(7).fits(4, &adapt_cfg()));
    assert!(!spanned(7).fits(4, &adapt_cfg()));
    let done = Refit {
        done: true,
        ..Refit::new()
    };
    assert!(done.fits(4, &count_cfg(6)));
    let mut wrong_width = rows(3);
    wrong_width.rows.pop();
    assert!(!wrong_width.fits(4, &count_cfg(6)));
    assert!(!wrong_width.fits(4, &span_cfg(6)));
    // A first stamp belongs to a span alone.
    let stamped = Refit {
        first: Some(Stamp::Ns(0)),
        ..rows(2)
    };
    assert!(stamped.fits(4, &span_cfg(6)));
    assert!(!stamped.fits(4, &count_cfg(6)));
    assert!(
        !Refit {
            first: Some(Stamp::Ns(0)),
            ..done
        }
        .fits(4, &count_cfg(6))
    );
}

/// The bytes a refit may hold: `8 · targets · refit_rows · (k + 2)` on a count,
/// what the cap leaves beside the sums on a span, and none with the refit off.
#[test]
fn the_refit_reservation_is_counted_by_target_row_and_width() {
    let off = Expectile::new(cfg_of(3, 0.7)).unwrap();
    assert_eq!(off.refit_reservation(), 0);
    let mut c = cfg_of(3, 0.7);
    c.n_targets = 2;
    c.refit_rows = 50;
    let m = Expectile::new(c).unwrap();
    assert_eq!(m.refit_reservation(), 8 * 2 * 50 * (3 + 2));
    let mut c = cfg_of(3, 0.7);
    c.n_targets = 2;
    c.refit_clock = Some(10.0);
    c.max_state_bytes = Some(5000);
    let m = Expectile::new(c).unwrap();
    assert_eq!(
        m.refit_reservation() as u64,
        5000 - Expectile::sums_bytes(3, 2, true, false)
    );
}

/// A span's bytes: the sums, `k + 2` numbers a row held and a row to come, and
/// a stamp a target.
#[test]
fn a_spans_bytes_are_counted_by_target_row_and_width() {
    let mut m = spanned(3, 2);
    let sums = Expectile::sums_bytes(3, 2, true, false);
    assert_eq!(m.refit_clock_bytes(0), sums + 2 * stamp_bytes());
    assert_eq!(
        m.refit_clock_bytes(3),
        sums + 8 * 3 * (3 + 2) + 2 * stamp_bytes()
    );
    let data = stream_of(3, 4, 7);
    for (i, (x, y)) in data.iter().enumerate() {
        m.stamp_next(Stamp::Ns(i as i128 * S));
        m.step(x, &[Some(*y), Some(*y)], 1.0, 1.0);
    }
    assert_eq!(
        m.refit_clock_bytes(1),
        sums + 8 * (2 * 4 * (3 + 2) + (3 + 2)) + 2 * stamp_bytes()
    );
}

/// The warning's flag is state: saved after the warning, it restores raised.
#[test]
fn a_warned_flag_survives_a_save() {
    let mut c = cfg_of(2, 0.7);
    c.refit_clock = Some(1e12);
    c.max_state_bytes = Some(Expectile::sums_bytes(2, 1, true, false) + 2000);
    let mut m = Expectile::new(c).unwrap();
    for (i, (x, y)) in stream_of(2, 40, 5).iter().enumerate() {
        m.stamp_next(Stamp::Ns(i as i128 * S));
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert!(m.warned && m.over.is_none());
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let key = b"\xa6warned";
    assert!(bytes.windows(key.len()).any(|w| w == key));
    let back = Expectile::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
    assert!(back.warned);
}

/// A span's cap is asked of the rows that join a waiting buffer, and of none
/// other: a target the row lacks, a buffer that has run.
#[test]
fn the_cap_is_asked_of_rows_that_join_a_waiting_buffer_only() {
    let data = stream_of(2, 12, 9);
    let (x, y) = &data[0];
    let tight = |m: &mut Expectile| {
        m.cfg.max_state_bytes = Some(Expectile::sums_bytes(2, 1, true, false) + stamp_bytes() + 16);
    };
    let mut m = spanned(2, 1);
    tight(&mut m);
    m.stamp_next(Stamp::Ns(0));
    m.step(x, &[None], 1.0, 1.0);
    assert_eq!(m.state_over_cap(), None, "no target, no room");
    let mut m = spanned(2, 1);
    m.cfg.refit_clock = Some(3.0);
    for (i, (x, y)) in data[..8].iter().enumerate() {
        m.stamp_next(Stamp::Ns(i as i128 * S));
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert!(m.refit_status()[0].done);
    tight(&mut m);
    m.stamp_next(Stamp::Ns(9 * S));
    m.step(x, &[Some(*y)], 1.0, 1.0);
    assert_eq!(m.state_over_cap(), None, "a buffer that has run holds none");
}

/// A feature at a level of 1e6 with a spread of 0.29, whose raw mean-form
/// system would keep none of its digits: the one pass keeps the features'
/// means and centred moments (PLAN 584, M8-9), so its slope is the
/// covariance over the variance plus the penalty `r (W/S)` times that
/// variance (`2 r` times it at `tau = 1/2`), with no ridge and under one.
#[test]
fn the_one_pass_solves_about_the_means_with_the_penalty_in_the_features_units() {
    let level = -1.0e6;
    let mut s = 17u64;
    let mut u = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let rows: Vec<(f64, f64)> = (0..50)
        .map(|_| {
            let d = u();
            (level + d, 3.0 + 2.0 * d)
        })
        .collect();
    let (x_new, d_new) = (level + 0.5, 0.5);
    let n = rows.len() as f64;
    let (mx, my) = (
        rows.iter().map(|r| r.0).sum::<f64>() / n,
        rows.iter().map(|r| r.1).sum::<f64>() / n,
    );
    let var = rows.iter().map(|r| (r.0 - mx) * (r.0 - mx)).sum::<f64>() / n;
    let cov = rows.iter().map(|r| (r.0 - mx) * (r.1 - my)).sum::<f64>() / n;
    let fit = |ridge: f64| {
        let mut c = cfg_of(1, 0.5);
        c.ridge = ridge;
        let mut m = Expectile::new(c).unwrap();
        for (x, y) in &rows {
            m.step(&[*x], &[Some(*y)], 1.0, 1.0);
        }
        m.step(&[x_new], &[Some(3.0 + 2.0 * d_new)], 1.0, 1.0).pred[0]
    };
    for ridge in [0.0, 0.1, 1.0] {
        // At `tau = 1/2` every row's side weight is 1/2, so `S = W / 2`, and
        // the slope's penalty is `r (W/S)` times the feature's spread.
        let want = my + cov / (var * (1.0 + 2.0 * ridge)) * (x_new - mx);
        let got = fit(ridge);
        assert!(
            (got - want).abs() < 1e-9 * want.abs(),
            "ridge {ridge}: {got} against {want}"
        );
    }
}

/// Clock-window cap check subtracts expired rows (`window_rows - expired + 1`),
/// and post-cap row-clock `read_ahead` uses `weight > 0.0` to distinguish positive
/// from zero weight.
#[test]
fn clock_window_cap_eviction_and_over_cap_row_clock_weight() {
    let mut c = cfg_of(1, 0.5);
    c.window_clock = Some(4.0);
    c.closed = WindowClosed::Right;
    let cap = Expectile::clock_state_bytes(1, 1, true, 4);
    c.max_state_bytes = Some(cap);

    let mut m = Expectile::new(c).unwrap();
    for i in 1..=4 {
        // Row 1 sits far off the `y = 2x` line of rows 2..=4 so expiring row 1 moves `pred[0]`.
        let y = if i == 1 { 100.0 } else { 2.0 * i as f64 };
        m.stamp_next_on_rows(Stamp::from(i as f64));
        m.step(&[i as f64], &[Some(y)], 1.0, 1.0);
        assert_eq!(m.state_over_cap(), None);
    }
    assert_eq!(m.window_rows(), 4);

    // Row 5 at key 5.0 expires row 1 (`5 - 1 >= 4`): `4 - 1 + 1 = 4 <= 4` -> ADMITTED
    // (whereas `4 + 1 + 1 = 6 > 4` would falsely breach cap!).
    let mut evict = m.clone();
    evict.stamp_next_on_rows(Stamp::from(5.0));
    evict.step(&[5.0], &[Some(10.0)], 1.0, 1.0);
    assert_eq!(evict.state_over_cap(), None);

    // Once over-cap (`over.is_some()`), a row on the row clock reads the window
    // at its handed stamp whatever its weight (one span clock, review 584
    // M22-5): at 5.0 row 1 has left (`pred ≈ 10.0`); at 4.0 it has not.
    m.over = Some(cap + 1);
    m.stamp_next_on_rows(Stamp::from(5.0));
    let pos = m.step(&[5.0], &[Some(10.0)], 0.0, 1.0);
    assert!(
        (pos.pred[0] - 10.0).abs() < 1e-6,
        "positive weight must advance row-clock key and trim row 1: {}",
        pos.pred[0]
    );

    m.stamp_next_on_rows(Stamp::from(5.0));
    let zero = m.step(&[5.0], &[Some(10.0)], 0.0, 0.0);
    assert_eq!(zero.pred[0].to_bits(), pos.pred[0].to_bits());
    m.stamp_next_on_rows(Stamp::from(4.0));
    let at_4 = m.step(&[5.0], &[Some(10.0)], 0.0, 0.0);
    assert!(
        (at_4.pred[0] - 10.0).abs() > 1.0,
        "at 4.0 row 1 is still in the window: {}",
        at_4.pred[0]
    );
}
