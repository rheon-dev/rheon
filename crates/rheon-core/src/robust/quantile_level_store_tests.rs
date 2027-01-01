//! The level's reads and its store against their definitions: the reach that
//! bounds a read of the rows held, the weight on either side of 0 at any
//! scale of the residuals, the store made of a fit's rows, and what a
//! restored store may be.

use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// The least distance from 0 within which the weight comes to `w`, over the
/// values of weight above 0; infinite where all of them come to less.
fn reach_by_definition(r: &[f64], v: &[f64], w: f64) -> f64 {
    let within = |x: f64| -> f64 {
        r.iter()
            .zip(v)
            .filter(|(r, _)| r.abs() <= x)
            .map(|(_, v)| v)
            .sum()
    };
    r.iter()
        .zip(v)
        .filter(|&(r, &v)| v > 0.0 && within(r.abs()) >= w)
        .map(|(r, _)| r.abs())
        .fold(f64::INFINITY, f64::min)
}

/// The radius is that distance: at weights that are whole numbers, so that
/// every sum is exact and the weight asked for is met exactly at some values,
/// with rows of no weight among them and several at one distance.
#[test]
fn the_radius_is_the_distance_the_weight_reaches() {
    let mut s = 9;
    let (mut exact, mut short) = (0, 0);
    for i in 0..3_000 {
        let n = i % 23;
        let r: Vec<f64> = (0..n).map(|_| (13.0 * lcg(&mut s)).floor() - 6.0).collect();
        let v: Vec<f64> = (0..n).map(|_| (4.0 * lcg(&mut s)).floor()).collect();
        let total: f64 = v.iter().sum();
        let half = (total / 2.0).floor().max(1.0);
        for w in [0.5, 1.0, 2.0, 3.5, half, total.max(1.0), total + 1.0] {
            let want = reach_by_definition(&r, &v, w);
            assert_eq!(
                radius(&r, &v, w, &mut Vec::new()),
                want,
                "{i} {w}: {r:?} {v:?}"
            );
            let met: f64 = (r.iter().zip(&v))
                .filter(|(r, _)| r.abs() <= want)
                .map(|(_, v)| v)
                .sum();
            exact += usize::from(want.is_finite() && met == w);
            short += usize::from(want == f64::INFINITY);
        }
    }
    assert!(exact > 1_000 && short > 1_000, "{exact} {short}");
}

/// A row no nearer than the reach so far, or of no weight, is passed over:
/// rows in order of distance are kept only up to the weight asked for.
#[test]
fn rows_past_the_reach_are_not_kept() {
    let r: Vec<f64> = (1..=500).map(f64::from).collect();
    let v = vec![1.0; 500];
    let kept = |r: &[f64], v: &[f64]| {
        let before = RADIUS_KEPT.with(Cell::get);
        let got = radius(r, v, 3.0, &mut Vec::new());
        (got, RADIUS_KEPT.with(Cell::get) - before)
    };
    assert_eq!(kept(&r, &v), (3.0, 3));
    let mut v = v.clone();
    v[0] = 0.0;
    assert_eq!(kept(&r, &v), (4.0, 3));
}

/// The weight under 0 by the definition: each value's weight spread evenly to
/// either side of it as far as half of the mean distance of the nearest `row`
/// of the weight at other values, or of all there is, where that reaches 0.
fn under_by_definition(r: &[f64], v: &[f64], row: f64) -> f64 {
    (0..r.len())
        .map(|j| {
            let mut far: Vec<(f64, f64)> = (0..r.len())
                .filter(|&l| r[l] != r[j])
                .map(|l| ((r[l] - r[j]).abs(), v[l]))
                .collect();
            far.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (mut seen, mut sum) = (0.0, 0.0);
            for (d, w) in far {
                let took = w.min(row - seen);
                seen += took;
                sum += took * d;
            }
            let part = match r[j] {
                _ if seen > 0.0 => (0.5 - r[j] * seen / sum).clamp(0.0, 1.0),
                0.0 => 0.5,
                at => f64::from(at < 0.0),
            };
            v[j] * part
        })
        .sum()
}

/// The weight either side of 0 is the definition's whatever unit the
/// residuals are in, a row's width from `1e-3` to `1e3`.
#[test]
fn the_weight_either_side_is_the_definitions_in_any_unit() {
    let mut s = 31;
    for i in 0..3_000 {
        let n = 2 + i % 30;
        let unit = [1e-3, 1.0, 40.0, 1e3][i % 4];
        let round = if i % 5 == 0 { 2.0 } else { 1e9 };
        let r: Vec<f64> = (0..n)
            .map(|_| ((lcg(&mut s) - 0.4) * round).round() / round * unit)
            .collect();
        let v: Vec<f64> = (0..n)
            .map(|_| if i % 2 == 0 { 1.0 } else { lcg(&mut s) })
            .collect();
        let total: f64 = v.iter().sum();
        let row = total / kish_of_weights(&v);
        let heaviest = v.iter().copied().fold(0.0, f64::max);
        let (under, over) = either_side_of_0(
            &r,
            &v,
            row,
            heaviest,
            &mut Vec::new(),
            &mut [Side::default(), Side::default()],
        );
        let want = under_by_definition(&r, &v, row);
        assert!((under - want).abs() < 1e-9 * total, "{i}: {under} {want}");
        assert!((under + over - total).abs() < 1e-12 * total, "{i}");
    }
}

/// One feature: rows laid out as a buffer holds them, `(x, y, w, lam)`.
fn rows(xy: &[(f64, f64, f64, f64)]) -> Vec<f64> {
    xy.iter()
        .flat_map(|&(x, y, w, lam)| [x, y, w, lam, 1.0])
        .collect()
}

/// A residual is the row's target less the fit's value there, with the
/// intercept first among the coefficients where there is one.
#[test]
fn a_residual_is_the_target_less_the_fit() {
    let held = rows(&[(2.0, 11.0, 1.0, 1.0), (-4.0, 1.0, 1.0, 1.0)]);
    let held = Rows::new(&held, &[], 1);
    assert_eq!(residuals(&held, &[1.0, 3.0], true), vec![4.0, 12.0]);
    assert_eq!(residuals(&held, &[3.0], false), vec![5.0, 13.0]);
}

/// The store of a fit's rows holds each row's residual, divided by `1 − p/m`,
/// at its weight decayed to the last row: Kish's size `m`, the heaviest weight
/// and the total are those of the weights, and it has moved by nothing, lacks
/// nothing and bets from the start. Its level is the quantile of the
/// residuals so divided, to a bucket's width.
#[test]
fn a_store_made_of_the_rows_is_of_their_residuals() {
    let mut s = 17;
    let data: Vec<(f64, f64, f64, f64)> = (0..400)
        .map(|_| {
            let x = lcg(&mut s);
            (
                x,
                1.0 + 2.0 * x + 3.0 * lcg(&mut s),
                1.0 + lcg(&mut s),
                0.999,
            )
        })
        .collect();
    let held = rows(&data);
    let held = Rows::new(&held, &[], 1);
    let b = [1.0, 2.0];
    let v: Vec<f64> = (0..400)
        .map(|i| data[i].2 * 0.999f64.powi(399 - i as i32))
        .collect();
    let total: f64 = v.iter().sum();
    let m = total * total / v.iter().map(|v| v * v).sum::<f64>();
    let scale = 1.0 / (1.0 - 2.0 / m);
    let mut e: Vec<(f64, f64)> = (data.iter().zip(&v))
        .map(|(d, &v)| (scale * (d.1 - 1.0 - 2.0 * d.0), v))
        .collect();
    e.sort_by(|a, b| a.0.total_cmp(&b.0));
    let store = LevelStore::of(&held, &b, true, 0.0);
    assert!((store.held() / total - 1.0).abs() < 1e-12);
    assert!((store.per_row * m - 1.0).abs() < 1e-12, "{}", store.per_row);
    let top = v.iter().copied().fold(0.0, f64::max);
    assert!((store.top / top - 1.0).abs() < 1e-12, "{}", store.top);
    assert_eq!(
        (store.moved, store.unread, store.stood, store.bets),
        (0.0, 0.0, 0.0, Bets::NEW)
    );
    assert_eq!(store.centre, Centre::new(0));
    for tau in [0.1, 0.5, 0.9] {
        let (p, h) = (tau, (0.5 / m).min(tau).min(1.0 - tau));
        let (mut cum, mut seen, mut sum) = (0.0, 0.0, 0.0);
        for (value, w) in &e {
            let part = (cum + w).min((p + h) * total) - cum.max((p - h) * total);
            seen += part.max(0.0);
            sum += part.max(0.0) * value;
            cum += w;
        }
        let (want, got) = (sum / seen, store.level(tau));
        assert!(
            (got - want).abs() < 0.02 * want.abs() + 0.02,
            "{tau}: {got} {want}"
        );
    }
    // A rebuilt store is that one, and keeps where the rows were.
    let mut rebuilt = LevelStore::new(1);
    rebuilt.add(5.0, 1.0);
    rebuilt.lacks(7.0);
    rebuilt.centre_mut().start(3.0, |_| 0.25);
    let centre = rebuilt.centre().clone();
    rebuilt.rebuild(&held, &b, true, 0.0);
    let want = LevelStore {
        centre,
        ..LevelStore::of(&held, &b, true, 0.0)
    };
    assert_eq!(rebuilt, want);
    assert_eq!(rebuilt.centre().mean(0), 0.25);
}

/// A store is one this build writes where its sketch and centre are, every
/// number is finite, no weight is negative, a row is no more than all of them,
/// and the bet has at least the stake it began with and no more rows under the
/// prediction than rows.
#[test]
fn a_restored_store_is_one_this_build_writes() {
    let mut good = LevelStore::new(2);
    (0..50).for_each(|i| good.add(f64::from(i) - 20.0, 1.0));
    assert!(good.has_shape(2));
    assert!(!good.has_shape(1) && !good.has_shape(3));
    type Damage = fn(&mut LevelStore);
    let damaged: [(&str, Damage); 22] = [
        ("sketch", |s| s.sketch.age(2.0)),
        ("moved", |s| s.moved = f64::NAN),
        ("moved", |s| s.moved = f64::INFINITY),
        ("unread", |s| s.unread = -1.0),
        ("unread", |s| s.unread = f64::INFINITY),
        ("stood", |s| s.stood = f64::NAN),
        ("top", |s| s.top = -1.0),
        ("top", |s| s.top = f64::INFINITY),
        ("per_row", |s| s.per_row = 0.0),
        ("per_row", |s| s.per_row = -0.5),
        ("per_row", |s| s.per_row = 1.0 + 3e-9),
        ("wealth", |s| s.bets.two.wealth = 0.999),
        ("under", |s| s.bets.two.under = -1.0),
        ("rows", |s| (s.bets.two.under, s.bets.two.rows) = (2.0, 1.0)),
        ("held", |s| s.bets.two.held = -1.0),
        ("wealth inf", |s| s.bets.two.wealth = f64::INFINITY),
        ("rows inf", |s| s.bets.two.rows = f64::INFINITY),
        ("held inf", |s| s.bets.two.held = f64::INFINITY),
        // Each pair sums past the doubles' range.
        ("wealth and rows", |s| {
            (s.bets.two.wealth, s.bets.two.rows) = (f64::MAX, f64::MAX);
        }),
        ("rows and held", |s| {
            (s.bets.two.rows, s.bets.two.held) = (f64::MAX, f64::MAX);
        }),
        ("wealth and held", |s| {
            (s.bets.two.wealth, s.bets.two.held) = (f64::MAX, f64::MAX);
        }),
        ("top", |s| s.top = f64::NAN),
    ];
    for (i, (name, damage)) in damaged.iter().enumerate() {
        let mut bad = good.clone();
        damage(&mut bad);
        assert!(!bad.has_shape(2), "{i} {name}");
    }
    type Allowed = fn(&mut LevelStore);
    let allowed: [(&str, Allowed); 9] = [
        ("unread", |s| s.unread = 0.0),
        ("top", |s| s.top = 0.0),
        ("per_row", |s| s.per_row = 1.0),
        ("per_row", |s| s.per_row = 1.0 + 1e-9),
        ("wealth", |s| s.bets.two.wealth = 1.0),
        ("under", |s| s.bets.two.under = 0.0),
        ("rows", |s| (s.bets.two.under, s.bets.two.rows) = (2.0, 2.0)),
        ("held", |s| s.bets.two.held = 0.0),
        // Finite each and together, however large the product of two.
        ("large", |s| {
            (s.bets.two.wealth, s.bets.two.rows, s.bets.two.held) = (1e200, 1e200, 1e200);
        }),
    ];
    for (name, set) in allowed {
        let mut s = good.clone();
        set(&mut s);
        assert!(s.has_shape(2), "{name}");
    }
}

/// What a store holds: itself, the sketch's buckets and the mean of each
/// feature.
#[test]
fn a_store_counts_the_bytes_it_holds() {
    for k in [0, 3] {
        let mut s = LevelStore::new(k);
        (0..200).for_each(|i| s.add(f64::from(i) - 80.5, 1.0));
        let buckets = s.sketch.held_bytes() - std::mem::size_of::<LevelSketch>() as u64;
        assert!(buckets > 0);
        let want = std::mem::size_of::<LevelStore>() as u64 + buckets + 8 * k as u64;
        assert_eq!(s.held_bytes(), want);
    }
}

/// A row of no weight is no row of the store's, the first one too, and no row
/// of the bet's: nothing is let go on it, however small the fit's size has
/// become.
#[test]
fn a_row_of_no_weight_learns_nothing() {
    let mut empty = LevelStore::new(0);
    empty.add(3.0, 0.0);
    assert_eq!(empty, LevelStore::new(0));

    let mut s = LevelStore::new(0);
    (0..100).for_each(|i| s.add(f64::from(i) - 50.0, 1.0));
    (0..6).for_each(|_| s.score((1.0, 1.0), None, 0.0, 0.5, 1e6));
    assert!(s.bets.two.wealth > 2.0, "{}", s.bets.two.wealth);
    let before = s.clone();
    s.score((1.0, 0.0), None, 0.0, 0.5, 1e-3);
    assert_eq!(s, before);
}

/// The rows are let go past `n/α` and not at it. Rows all over a median of a
/// hundred leave the bet at `C(2k, k)/2ᵏ` after `k`, 4.375 after the fourth,
/// which is `n/α` exactly at `n = 4.375 α`.
#[test]
fn the_rows_are_let_go_past_the_bound_and_not_at_it() {
    let n = 4.375 * FALSE_ALARM;
    let mut s = LevelStore::new(0);
    (0..100).for_each(|i| s.add(f64::from(i) - 50.0, 1.0));
    for k in 1..=4 {
        s.score((1.0, 1.0), None, 0.0, 0.5, if k < 4 { 1e6 } else { n });
    }
    assert_eq!((s.bets.wealth(), s.bets.two.rows), (4.375, 4.0));
    assert!((s.held() - 100.0).abs() < 1e-9);
    s.score((1.0, 1.0), None, 0.0, 0.5, n);
    assert_eq!(s.bets, Bets::NEW);
    assert!((s.held() - 5.0).abs() < 1e-9, "{}", s.held());
}

/// The window at a high `τ` is as narrow as `1 − τ`: of two rows, three
/// quarters of the weight under the fit leave it 0.15 short of the 0.9 rank,
/// past the 0.1 the window reaches, though within half a row. The level is the
/// other row, and the mirrored rows' at 0.1 its negation.
#[test]
fn the_window_at_a_tail_is_no_wider_than_the_tail() {
    for side in [1.0, -1.0] {
        let mut s = LevelStore::new(0);
        s.add(-side, 3.0);
        s.add(2.0 * side, 1.0);
        let got = s.level(if side > 0.0 { 0.9 } else { 0.1 });
        assert!((got - 2.0 * side).abs() < 0.05, "{side}: {got}");
    }
}

/// There is no level where the fit's rank is in the window, its edge
/// included: one row alone is every rank of the median's window on either side
/// of the fit, and at 0.9 the window's edge where it is under the fit. Over
/// it, the fit is outside and the level is the row.
#[test]
fn a_rank_at_the_windows_edge_has_no_level() {
    let one = |r: f64, tau: f64| {
        let mut s = LevelStore::new(0);
        s.add(r, 1.0);
        s.level(tau)
    };
    assert_eq!((one(3.0, 0.5), one(-3.0, 0.5)), (0.0, 0.0));
    assert_eq!((one(-3.0, 0.9), one(3.0, 0.1)), (0.0, 0.0));
    let (high, low) = (one(3.0, 0.9), one(-3.0, 0.1));
    assert!(
        (high - 3.0).abs() < 0.07 && (low + 3.0).abs() < 0.07,
        "{high} {low}"
    );
}

/// A store that lacks none of its fit's rows has all of them, one of no row
/// too.
#[test]
fn a_store_that_lacks_no_row_has_all_of_them() {
    let mut s = LevelStore::new(0);
    assert_eq!(s.read(), 1.0);
    s.add(1.0, 2.0);
    assert_eq!(s.read(), 1.0);
}

/// A value whose only neighbour weighs less than its own rounding is whole on
/// its side: the neighbour is 0.625 off, so it reaches half of that, and 0 is
/// 1.875 off.
#[test]
fn a_neighbour_lost_to_rounding_moves_nothing_across_0() {
    let v = [1.0, 0.5 * f64::EPSILON];
    assert_eq!(
        either_side_of_0(
            &[1.875, 2.5],
            &v,
            1.0,
            1.0,
            &mut Vec::new(),
            &mut [Side::default(), Side::default()],
        ),
        (0.0, 1.0)
    );
    assert_eq!(
        either_side_of_0(
            &[-1.875, -2.5],
            &v,
            1.0,
            1.0,
            &mut Vec::new(),
            &mut [Side::default(), Side::default()],
        ),
        (1.0, 0.0)
    );
}

/// A store that lacks no row does not look at where the fit of the rows it
/// lacked stood, however far off that is.
#[test]
fn a_store_that_lacks_no_row_reads_only_its_own() {
    let mut s = LevelStore::new(0);
    (s.stood, s.moved) = (f64::MAX, -f64::MAX);
    assert!(s.has_shape(0));
    assert_eq!(s.level(0.5), 0.0);
}

/// A value no farther off than 0 is cannot be the first to bring a row's
/// weight, which 0's distance has not: its distance is not asked about.
#[test]
fn a_neighbour_nearer_than_0_is_not_asked_about() {
    let mut own = Side {
        rows: vec![(1.0, 1.0), (1.25, 1.0), (1.5, 1.0), (1.75, 1.0)],
        ..Side::default()
    };
    own.sum();
    let mut other = Side::default();
    other.sum();
    let before = REACHES_ASKED.with(Cell::get);
    assert_eq!(apart(&own, &other, 0.0, 0, 10.0), Some(0.5));
    assert_eq!(REACHES_ASKED.with(Cell::get) - before, 1);
}

/// A residual within the fit's own error is at the sketch's origin, which the
/// atom of a target that repeats one value is then held at, wherever the fit
/// has moved to since; one past it is where it is.
#[test]
fn a_residual_of_the_fits_own_error_is_at_the_origin() {
    let least = 1e-12;
    for moved in [0.0, 0.25] {
        let [mut got, mut want, mut left] = [(); 3].map(|_| {
            let mut s = LevelStore::new(0);
            s.moved = moved;
            s
        });
        for i in 0..400 {
            let far = 1.0 + (i % 7) as f64;
            let error = [1.0, -1.0, 0.5][i % 3] * least * (1.0 - 1e-3);
            let r = if i % 8 == 0 { far } else { error - moved };
            got.add_resolved(r, 1.0, least);
            want.add(if i % 8 == 0 { far } else { -moved }, 1.0);
            left.add_resolved(r, 1.0, least * 0.4);
        }
        assert!(got == want, "moved {moved}");
        assert!(left != want, "moved {moved}");
        // One row of eight is past the atom, and its median is 4.
        let level = got.level(1.0 - 1.0 / 16.0);
        assert!((3.5..4.5).contains(&level), "{level}");
    }
}
