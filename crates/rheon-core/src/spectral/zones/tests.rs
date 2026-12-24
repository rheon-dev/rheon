//! `zones`' decisions on hand-made blocks: the guard, the blocks' mean, the
//! spread that certifies, and the window rebuilt about a mean.

use super::*;
use crate::spectral::{Block, SpectralWindow, Sums};

/// A Lomb-Scargle window with `detrend` at one frequency, its blocks the
/// given `(origin, last, rows, sums)`, the clock at `clock`, the reference at
/// `reference`.
fn window(
    freq: f64,
    h: f64,
    clock: f64,
    reference: f64,
    blocks: &[(f64, f64, usize, Sums)],
) -> (SpectralWindow, SpectralCfg) {
    let cfg = SpectralCfg {
        method: SpectralMethod::LombScargle,
        detrend: true,
        window: Some(1000.0),
        ..crate::spectral::tests::cfg(vec![freq], Decay::Halflife(h))
    };
    let mut m = Spectral::new(cfg.clone()).unwrap();
    m.step(&[], &[Some(1.0)], 0.0, 1.0);
    let mut win = m.win.take().unwrap();
    win.clock = clock;
    win.reference = reference;
    win.total = vec![Sums::new(1, true)];
    win.blocks = blocks
        .iter()
        .map(|(origin, last, rows, sums)| Block {
            origin: *origin,
            last: *last,
            stamp: None,
            rows: *rows,
            w: sums.a,
            sums: vec![sums.clone()],
        })
        .collect();
    (win, cfg)
}

/// Sums of weight `a` whose mean is `m`, `X = x` and `U = u`.
fn sums(a: f64, m: f64, x: [f64; 2], u: [f64; 2]) -> Sums {
    let mut s = Sums::new(1, true);
    (s.a, s.b, s.q, s.s) = (a, a * m, a * a, a * m * m);
    (s.x[0], s.u[0]) = (x, u);
    s
}

/// The guard reads a weight, a spread at or under `SPREAD · S` and a mean off
/// the anchor; exactly at the bound is under it, and no weight is none.
#[test]
fn under_the_guard_reads_a_weight_a_spread_and_a_mean() {
    assert!(!under_the_guard([0.0, 0.0, 0.0, 0.0]));
    assert!(!under_the_guard([f64::NAN, 1.0, 1.0, 1.0]));
    let (s, b) = (0.156_421_542_385_487_56, 0.395_501_633_839_666_2);
    assert_eq!(s - b * b, Spectral::SPREAD * s);
    assert!(under_the_guard([1.0, b, s, 1.0]), "exactly the bound");
    assert!(!under_the_guard([1.0, b, 2.0 * s, 1.0]), "a spread seen");
    assert!(!under_the_guard([1.0, 0.0, 0.0, 1.0]), "a mean of 0");
}

/// The window's weight and weighted sum from its blocks, each decayed from
/// its last row: a halflife of 1 and rows 2 and 1 units old.
#[test]
fn the_blocks_weigh_by_their_age() {
    let (win, cfg) = window(
        0.25,
        1.0,
        10.0,
        0.0,
        &[
            (8.0, 8.0, 1, sums(4.0, 3.0, [0.0; 2], [0.0; 2])),
            (9.0, 9.0, 1, sums(8.0, 5.0, [0.0; 2], [0.0; 2])),
        ],
    );
    assert_eq!(
        Spectral::from_blocks(&win, &cfg, 0),
        (4.0 / 4.0 + 8.0 / 2.0, 12.0 / 4.0 + 40.0 / 2.0)
    );
}

/// Blocks of one row apart certify a spread about their mean; blocks all
/// decayed to nothing have no mean to rebuild about.
#[test]
fn blocks_apart_are_rebuilt_about_their_decayed_mean() {
    let two = |h: f64, clock: f64| {
        window(
            0.25,
            h,
            clock,
            0.0,
            &[
                (8.0, 8.0, 1, sums(1.0, 3.0, [0.0; 2], [0.0; 2])),
                (9.0, 9.0, 1, sums(1.0, 5.0, [0.0; 2], [0.0; 2])),
            ],
        )
    };
    let (win, cfg) = two(f64::INFINITY, 10.0);
    assert_eq!(Spectral::blocks_apart(&win, &cfg, 0), Some(4.0));
    // Every weight underflows: a mean of nothing is none.
    let (win, cfg) = two(1.0, 5000.0);
    assert_eq!(Spectral::blocks_apart(&win, &cfg, 0), None);
}

/// Blocks of several rows certify a spread where a block's mean is off the
/// window's by more than the rounding of the rows with weight, `8 ε N |m|`:
/// two blocks of two rows each at `m ± d` about `m = 2^20`, `N = 4`, the
/// bound `2^-27`. A block without weight adds no rows to it.
#[test]
fn a_block_off_the_windows_mean_certifies_a_spread_past_its_rounding() {
    let m = 2f64.powi(20);
    let apart = |d: f64, idle: usize| {
        let mut blocks = vec![
            (0.0, 0.0, 2, sums(2.0, m + d, [0.0; 2], [0.0; 2])),
            (0.0, 0.0, 2, sums(2.0, m - d, [0.0; 2], [0.0; 2])),
        ];
        if idle > 0 {
            blocks.push((0.0, 0.0, idle, Sums::new(1, true)));
        }
        let (win, cfg) = window(0.25, f64::INFINITY, 0.0, 0.0, &blocks);
        Spectral::several_apart(&win, &cfg, 0)
    };
    let bound = 2f64.powi(-27);
    assert!(!apart(bound, 0), "exactly the rounding");
    assert!(!apart(bound / 2.0, 0), "within it");
    assert!(apart(2.0 * bound, 0), "past it");
    assert!(apart(2.0 * bound, 1000), "idle rows add no rounding");
    // No weight at all is no spread.
    let (win, cfg) = window(
        0.25,
        f64::INFINITY,
        0.0,
        0.0,
        &[(0.0, 0.0, 1, Sums::new(1, true))],
    );
    assert!(!Spectral::several_apart(&win, &cfg, 0));
}

/// Where no block is off the mean, the transform of the blocks, turned to the
/// reference and decayed to the clock, certifies: two blocks whose `X − m U`
/// cancel there certify none, and do not where either turn or decay is not
/// the block's own. At a frequency of a quarter, a unit of origin turns by a
/// quarter, and at a halflife of 1 a unit of age halves.
#[test]
fn a_transform_that_cancels_once_turned_and_decayed_certifies_nothing() {
    let m = 1000.0;
    // `X − m U` of `(2, 0)` in the first block, aged one unit (weight a half),
    // and `(0, −1)` in the second, a unit of origin later: turned by
    // `e^{−iπ/2}` it is `(−1, 0)`, and half of the first is `(1, 0)`.
    let block = |x: [f64; 2]| sums(2.0, m, [2.0 * m + x[0], x[1]], [2.0, 0.0]);
    // The origins are read from the reference, here `at`.
    let made_at = |at: f64, second: [f64; 2], first_last: f64| {
        window(
            0.25,
            1.0,
            10.0,
            at,
            &[
                (at, first_last, 2, block([2.0, 0.0])),
                (at + 1.0, 10.0, 2, block(second)),
            ],
        )
    };
    let made = |second: [f64; 2], first_last: f64| made_at(101.0, second, first_last);
    let (win, cfg) = made([0.0, -1.0], 9.0);
    assert!(!Spectral::several_apart(&win, &cfg, 0), "they cancel");
    let (win, cfg) = made([0.0, 1.0], 9.0);
    assert!(Spectral::several_apart(&win, &cfg, 0), "they add");
    let (win, cfg) = made([0.0, -1.0], 8.0);
    assert!(Spectral::several_apart(&win, &cfg, 0), "aged otherwise");
    // A clock at `1e12`: turned by the difference from the reference, the
    // blocks cancel as before; turned by their own clocks, a turn's rounding
    // would be far past the bound.
    let (win, cfg) = made_at(1e12 + 1.0, [0.0, -1.0], 9.0);
    assert!(
        !Spectral::several_apart(&win, &cfg, 0),
        "they cancel at 1e12"
    );
}

/// Rebuilt about `d` further, each block of one row moves exactly, the anchor
/// with it, and the closed blocks' total is written afresh: each block turned
/// to the reference and decayed to the clock, the open one left out.
#[test]
fn a_rebuilt_window_writes_its_total_afresh() {
    let row = |x: f64| sums(1.0, x, [x, 0.0], [1.0, 0.0]);
    let (mut win, cfg) = window(
        0.25,
        1.0,
        10.0,
        100.0,
        &[(100.0, 9.0, 1, row(1003.0)), (101.0, 10.0, 1, row(1007.0))],
    );
    let mut anchors = Vec::new();
    Spectral::rebuild(&mut win, &cfg, &mut anchors, 0, 1000.0);
    assert_eq!(anchors, vec![1000.0]);
    let shifted: Vec<(f64, f64)> = win
        .blocks
        .iter()
        .map(|b| (b.sums[0].a, b.sums[0].b))
        .collect();
    assert_eq!(shifted, vec![(1.0, 3.0), (1.0, 7.0)]);
    // The closed block alone, aged one unit: half of it, its origin the
    // reference's.
    let total = &win.total[0];
    assert_eq!((total.a, total.b, total.q, total.s), (0.5, 1.5, 0.25, 4.5));
    assert_eq!(total.x[0], [1.5, 0.0]);
    assert_eq!(total.u[0], [0.5, 0.0]);
}

/// A block turned by a unit of clock at a quarter of a cycle a unit (`V` at
/// twice the frequency, half a turn), decayed by a half: `X`, `U` and `V`
/// turned and halved, `A`, `B` and `S` halved, and `Q` halved twice.
#[test]
fn a_turned_block_is_turned_and_decayed_as_it_is_added() {
    let cfg = SpectralCfg {
        method: SpectralMethod::LombScargle,
        detrend: true,
        window: Some(10.0),
        ..crate::spectral::tests::cfg(vec![0.25], Decay::Halflife(1.0))
    };
    let mut src = Sums::new(1, true);
    (src.x[0], src.u[0], src.v[0]) = ([2.0, 4.0], [6.0, 8.0], [10.0, 12.0]);
    (src.a, src.b, src.q, src.s) = (16.0, 18.0, 20.0, 22.0);
    let mut dst = Sums::new(1, true);
    (dst.x[0], dst.a, dst.q) = ([1.0, 1.0], 1.0, 1.0);
    add_turned_one(&mut dst, &src, &cfg, 1.0, 0.5, 1.0);
    let close = |got: [f64; 2], want: [f64; 2]| {
        assert!(
            (got[0] - want[0]).abs() < 1e-12 && (got[1] - want[1]).abs() < 1e-12,
            "{got:?} {want:?}"
        );
    };
    // `e^{−iπ/2} (2 + 4i) = 4 − 2i`.
    close(dst.x[0], [1.0 + 2.0, 1.0 - 1.0]);
    close(dst.u[0], [4.0, -3.0]);
    close(dst.v[0], [-5.0, -6.0]);
    assert_eq!((dst.a, dst.b, dst.q, dst.s), (9.0, 9.0, 1.0 + 5.0, 11.0));
}

/// A state saved without counts starts from `a (n + 1)/2`, `n` Kish's rows
/// (`a²/q`, 1 where that is under 1 or not finite), and 0 without weight.
#[test]
fn a_count_loaded_from_weight_and_squared_weight() {
    assert_eq!(loaded_count(4.0, 4.0), 10.0);
    assert_eq!(loaded_count(1.0, 4.0), 1.0, "fewer than a row is a row");
    assert_eq!(
        loaded_count(2.0, 0.0),
        2.0,
        "a weight whose square vanished"
    );
    assert_eq!(loaded_count(0.0, 0.0), 0.0);
    assert_eq!(loaded_count(f64::NAN, 1.0), 0.0);
}

/// A block whose weight has decayed to nothing while its weighted sum has not
/// (a sum of values times weights underflows later than the weights): its
/// mean `b / a` is infinite. It is no block of the window's values, so it
/// moves no decision: blocks apart are still rebuilt about their mean, and
/// blocks of one mean still certify nothing.
#[test]
fn a_block_of_no_weight_and_a_sum_moves_no_decision() {
    let empty = || {
        let mut s = Sums::new(1, true);
        s.b = 1e-300;
        (0.0, 0.0, 1, s)
    };
    let (win, cfg) = window(
        0.25,
        f64::INFINITY,
        10.0,
        0.0,
        &[
            (8.0, 8.0, 1, sums(1.0, 3.0, [0.0; 2], [0.0; 2])),
            (9.0, 9.0, 1, sums(1.0, 5.0, [0.0; 2], [0.0; 2])),
            empty(),
        ],
    );
    assert_eq!(Spectral::blocks_apart(&win, &cfg, 0), Some(4.0));
    let m = 2f64.powi(20);
    let (win, cfg) = window(
        0.25,
        f64::INFINITY,
        0.0,
        0.0,
        &[
            (0.0, 0.0, 2, sums(2.0, m, [0.0; 2], [0.0; 2])),
            (0.0, 0.0, 2, sums(2.0, m, [0.0; 2], [0.0; 2])),
            empty(),
        ],
    );
    assert!(!Spectral::several_apart(&win, &cfg, 0));
}
