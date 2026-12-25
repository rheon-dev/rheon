//! ADWIN's histogram, shape checks and scan held to the module's equations.

use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

fn fixed() -> AdwinCfg {
    AdwinCfg {
        range: AdwinRange::Fixed(1.0),
        ..AdwinCfg::default()
    }
}

fn fed(cfg: AdwinCfg, rows: usize, seed: u64) -> Adwin {
    let mut a = Adwin::new(cfg);
    let mut s = seed;
    for _ in 0..rows {
        a.update(lcg(&mut s));
    }
    a
}

/// The levels a window of `w` rows can hold: the least `l` with
/// `M·2^l − (M − 1) > w`.
fn bound_longhand(w: u64, m: u128) -> u64 {
    let mut l = 0u32;
    while m * (1u128 << l) - (m - 1) <= u128::from(w) {
        l += 1;
    }
    u64::from(l.max(1))
}

#[test]
fn the_level_bound_counts_the_levels_that_can_be_filled() {
    for m in [1usize, 2, 5] {
        for w in [1u64, 5, 6, 10, 11, 100, 1000, 1_000_000] {
            assert_eq!(
                Adwin::levels_bound(w, m),
                bound_longhand(w, m as u128),
                "{w} {m}"
            );
        }
    }
    assert_eq!(Adwin::levels_bound(0, 5), 1);
}

/// Each level holds at most `M + 1` buckets of two numbers (a sum and a
/// spread), two more with extents, and a count, beside 13 numbers.
#[test]
fn the_state_bytes_are_the_levels_times_their_buckets() {
    for extents in [false, true] {
        let numbers: u64 = if extents { 2 } else { 1 };
        for (w, m) in [(100u64, 5usize), (1_000_000, 2)] {
            let per_level = numbers * (16 * (m as u64 + 1) + 8);
            let want = bound_longhand(w, m as u128) * per_level + 104;
            assert_eq!(Adwin::state_bytes_with(w, m, extents), want);
        }
    }
}

#[test]
fn the_levels_are_the_histogram_levels_held() {
    let a = fed(
        AdwinCfg {
            delta: 1e-12,
            ..fixed()
        },
        200,
        1,
    );
    assert_eq!(a.levels(), a.levels.len());
    assert!(a.levels() > 3);
}

fn one_top_bucket(levels: usize) -> Adwin {
    let mut a = Adwin::new(AdwinCfg {
        max_width: u64::MAX,
        ..fixed()
    });
    a.levels = vec![VecDeque::new(); levels];
    a.levels[levels - 1].push_back([0.0, 0.0]);
    a.width = 2f64.powi(levels as i32 - 1);
    a
}

/// A state of 63 levels is held and one of 64 is refused.
#[test]
fn the_most_levels_held_are_sixty_three() {
    assert!(one_top_bucket(63).sound());
    assert!(!one_top_bucket(64).sound());
}

#[test]
fn a_setting_or_a_sum_out_of_range_is_not_sound() {
    let a = fed(
        AdwinCfg {
            delta: 1e-12,
            ..fixed()
        },
        90,
        3,
    );
    assert!(a.sound());
    let bad = |f: &dyn Fn(&mut Adwin)| {
        let mut b = a.clone();
        f(&mut b);
        !b.sound()
    };
    assert!(bad(&|b| b.delta = 0.0));
    assert!(bad(&|b| b.delta = 1.0));
    assert!(bad(&|b| b.levels[0][0][0] = f64::NAN));
    assert!(bad(&|b| b.levels[0][0][0] = f64::INFINITY));
    assert!(bad(&|b| b.levels[0][0][1] = f64::INFINITY));
    assert!(bad(&|b| b.levels[0][0][1] = f64::NAN));
    assert!(bad(&|b| b.levels[0][0][1] = -1.0));
    assert!(bad(&|b| b.range = 0.0));
    assert!(bad(&|b| b.range = -1.0));
    assert!(bad(&|b| b.range = f64::INFINITY));
    assert!(bad(&|b| b.range = f64::NAN));
}

#[test]
fn a_windows_extent_that_is_not_a_finite_interval_is_not_sound() {
    let a = fed(
        AdwinCfg {
            delta: 1e-12,
            ..AdwinCfg::default()
        },
        90,
        3,
    );
    assert!(a.sound());
    let bad = |f: &dyn Fn(&mut Adwin)| {
        let mut b = a.clone();
        f(&mut b);
        !b.sound()
    };
    assert!(bad(&|b| b.extents[0][0][0] = f64::NAN));
    assert!(bad(&|b| b.extents[0][0][0] = f64::NEG_INFINITY));
    assert!(bad(&|b| b.extents[0][0][1] = f64::INFINITY));
    assert!(bad(&|b| b.extents[0][0][1] = f64::NAN));
    assert!(bad(&|b| b.extents[0][0] = [1.0, 0.0]));
}

#[test]
fn a_detector_fits_only_the_settings_it_was_built_with() {
    for range in [AdwinRange::Fixed(2.0), AdwinRange::Window] {
        let cfg = AdwinCfg {
            range,
            ..AdwinCfg::default()
        };
        let a = Adwin::new(cfg);
        assert!(a.fits(&cfg), "{range:?}");
        let changed = [
            AdwinCfg {
                delta: cfg.delta * 2.0,
                ..cfg
            },
            AdwinCfg {
                clock: cfg.clock + 1,
                ..cfg
            },
            AdwinCfg {
                max_buckets: cfg.max_buckets + 1,
                ..cfg
            },
            AdwinCfg {
                min_window_length: cfg.min_window_length + 1,
                ..cfg
            },
            AdwinCfg {
                grace_period: cfg.grace_period + 1,
                ..cfg
            },
            AdwinCfg {
                max_width: cfg.max_width + 1,
                ..cfg
            },
            AdwinCfg {
                restart: !cfg.restart,
                ..cfg
            },
        ];
        for (i, other) in changed.iter().enumerate() {
            assert!(!a.fits(other), "{range:?} setting {i}");
        }
    }
    let base = AdwinCfg::default();
    let windowed = Adwin::new(base);
    let ranged = Adwin::new(AdwinCfg {
        range: AdwinRange::Fixed(1.0),
        ..base
    });
    let at = |r| AdwinCfg {
        range: AdwinRange::Fixed(r),
        ..base
    };
    assert!(!windowed.fits(&at(1.0)));
    assert!(!ranged.fits(&base));
    assert!(!ranged.fits(&at(3.0)));
    assert!(ranged.fits(&at(1.0)));
}

/// A third row of a level past `M` merges the two oldest into the next level,
/// so the levels follow the rows exactly.
#[test]
fn a_merge_moves_the_two_oldest_buckets_up_a_level() {
    let mut a = Adwin::new(AdwinCfg {
        delta: 1e-12,
        max_buckets: 2,
        ..fixed()
    });
    let mut want: Vec<usize> = vec![0];
    let mut s = 4u64;
    for row in 0..300 {
        a.update(lcg(&mut s));
        want[0] += 1;
        let mut lv = 0;
        while want[lv] == 3 {
            want[lv] -= 2;
            if lv + 1 == want.len() {
                want.push(0);
            }
            want[lv + 1] += 1;
            lv += 1;
        }
        let got: Vec<usize> = a.levels.iter().map(VecDeque::len).collect();
        assert_eq!(got, want, "row {row}");
        assert!(a.sound(), "row {row}");
    }
}

/// Past `max_width` the oldest bucket leaves, and an emptied top level with
/// it, at `M = 1` as at any `M`: every state stays sound.
#[test]
fn dropping_the_oldest_bucket_leaves_a_sound_shape() {
    for m in [1usize, 3] {
        let mut a = Adwin::new(AdwinCfg {
            delta: 1e-12,
            max_buckets: m,
            max_width: 9,
            ..fixed()
        });
        let mut s = 8u64;
        for row in 0..100 {
            a.update(lcg(&mut s));
            assert!(a.width() <= 9.0, "M {m} row {row}: {}", a.width());
            assert!(a.sound(), "M {m} row {row}");
        }
    }
}

/// The cut is `|u0/n0 − u1/n1| > ε`: strict, so a gap of exactly `ε` is not
/// one. With no spread and `L = 0`... `ε = (2/3) d (1/m) r`, which at
/// `n0 = n1 = L` and `d = 1.5`, `r = 1` is exactly 2.
#[test]
fn a_gap_of_exactly_the_bound_is_not_a_cut() {
    let mut a = Adwin::new(AdwinCfg {
        min_window_length: 5,
        ..fixed()
    });
    a.width = 10.0;
    a.var = 0.0;
    let eps = 2.0;
    assert!(!a.cut(5.0, 5.0, eps, 1.5, 1.0));
    assert!(!a.cut(5.0, 5.0, -eps, 1.5, 1.0));
    assert!(a.cut(5.0, 5.0, eps.next_up(), 1.5, 1.0));
}

/// `1/m = 1/(n0 − L + 1) + 1/(n1 − L + 1)`: the bound of unequal parts to
/// the paper's formula.
#[test]
fn the_bound_shifts_each_part_by_the_shortest_allowed() {
    let mut a = Adwin::new(AdwinCfg {
        min_window_length: 4,
        ..fixed()
    });
    a.width = 30.0;
    a.var = 12.0;
    for (n0, n1) in [(4.0, 26.0), (9.0, 21.0), (25.0, 5.0)] {
        let l = 4.0;
        let m = 1.0 / (n0 - l + 1.0) + 1.0 / (n1 - l + 1.0);
        let d = 3.0_f64;
        let eps = (2.0 * m * (12.0 / 30.0) * d).sqrt() + 2.0 / 3.0 * d * m;
        assert!(a.cut(n0, n1, eps * (1.0 + 1e-9), d, 1.0));
        assert!(!a.cut(n0, n1, eps * (1.0 - 1e-9), d, 1.0));
    }
}

/// Without `restart` a cut keeps the shorter window: a jump is flagged and
/// the old rows leave it, pass after pass within the row, until no split of
/// what is left passes the bound.
#[test]
fn a_cut_window_is_cut_until_no_split_passes() {
    let cfg = AdwinCfg {
        restart: false,
        clock: 32,
        ..fixed()
    };
    let mut a = Adwin::new(cfg);
    let mut s = 21u64;
    let mut flags = 0;
    for row in 0..900 {
        let x = lcg(&mut s) * 0.2 + if row < 500 { 0.0 } else { 5.0 };
        let before = a.width();
        let flagged = a.update(x);
        if flagged {
            flags += 1;
            assert!(a.width() < before + 1.0, "row {row}: a cut drops rows");
            let mut again = a.clone();
            again.tick = cfg.clock - 1;
            assert!(!again.detect(), "row {row}: a split still passes");
        }
    }
    assert!(flags > 0);
}
