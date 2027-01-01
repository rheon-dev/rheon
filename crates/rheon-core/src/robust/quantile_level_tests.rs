//! The level's two reads against the residuals held exactly, and each of
//! their edges.

use super::*;
use crate::robust::quantile_bet::Bet;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (u, v) = (lcg(s), lcg(s));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// The mean of the quantile of `e`, sorted, over the ranks of its window.
fn by_definition(e: &[(f64, f64)], p: f64, per_row: f64) -> f64 {
    let total: f64 = e.iter().map(|r| r.1).sum();
    let h = (0.5 * per_row).min(p).min(1.0 - p);
    let (mut cum, mut seen, mut sum) = (0.0, 0.0, 0.0);
    for (value, w) in e {
        let part = (cum + w).min((p + h) * total) - cum.max((p - h) * total);
        seen += part.max(0.0);
        sum += part.max(0.0) * value;
        cum += w;
    }
    sum / seen
}

/// `(value, weight)` rows held exactly: the level by its definition, with `d`
/// and its standard error. None is read where the window of ranks holds the
/// fit's own.
struct Exact {
    rows: Vec<(f64, f64)>,
    moved: f64,
}

impl Exact {
    fn read(&self, tau: f64) -> (f64, f64, f64) {
        let mut e: Vec<(f64, f64)> = self.rows.iter().copied().filter(|r| r.1 > 0.0).collect();
        e.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut cum, mut squares) = (0.0, 0.0);
        for r in &e {
            cum += r.1;
            squares += r.1 * r.1;
        }
        let per_row = squares / (cum * cum);
        let q = by_definition(&e, tau, per_row);
        let under: f64 = (e.iter()).filter(|r| r.0 < self.moved).map(|r| r.1).sum();
        let d = under / cum - tau;
        let se2 = tau * (1.0 - tau) * squares / (cum * cum);
        let past = d.abs() > (0.5 * per_row).min(tau).min(1.0 - tau);
        (f64::from(past) * (q - self.moved), d, se2.sqrt())
    }
}

/// The level of a store that holds every row its fit has learned.
fn whole(s: &LevelStore, tau: f64) -> f64 {
    assert_eq!(s.unread, 0.0);
    s.level(tau)
}

/// The store's level is the exact rows' within a share of the noise's scale,
/// and on their side of 0 wherever that is past a standard error of it: over a jump
/// of the fit by 20 scales in steps, a steady drift that never stops, a fit
/// of a short memory whose own noise is most of a scale, and one that stands
/// still with no decay. (The exact rows' share under a point counts each row
/// whole and the store's spreads it over its bucket, so the two shares part by
/// up to a row's.)
#[test]
fn the_store_reads_what_the_exact_rows_do() {
    // Where the fit stands after a row.
    type Move = fn(usize, &mut u64) -> f64;
    let jump: Move = |i, _| i.saturating_sub(600).min(20) as f64;
    let drift: Move = |i, _| 0.05 * i as f64;
    let noisy: Move = |_, s| 0.7 * normal(s);
    let still: Move = |_, _| 0.0;
    for (name, half_life, stands, bound) in [
        ("jump", 100.0, jump, 0.04),
        ("jump, no decay", f64::INFINITY, jump, 0.04),
        ("drift", 60.0, drift, 0.07),
        ("noisy", 25.0, noisy, 0.12),
        ("still", f64::INFINITY, still, 0.03),
    ] {
        for tau in [0.05, 0.5, 0.9] {
            let lam = 0.5f64.powf(1.0 / half_life);
            let mut s = 77;
            let mut store = LevelStore::new(0);
            let mut exact = Exact {
                rows: Vec::new(),
                moved: 0.0,
            };
            let mut fit = 0.0;
            let (mut worst, mut edge) = (0f64, 0);
            for i in 0..1500 {
                // The truth is the fit's from the row it has moved on.
                let moves = stands(i, &mut s);
                let truth = if name == "noisy" { 0.0 } else { moves };
                let r = truth + normal(&mut s) - 0.3 - fit;
                let w = if i % 7 == 0 { 3.0 } else { 1.0 };
                store.age(lam);
                exact.rows.iter_mut().for_each(|r| r.1 *= lam);
                store.add(r, w);
                exact.rows.push((r + exact.moved, w));
                let by = moves - fit;
                fit = moves;
                store.follow(by, Some(1.0));
                exact.moved += by;
                if i < 50 {
                    continue;
                }
                let (want, d, se) = exact.read(tau);
                let got = whole(&store, tau);
                // Where the two shares are on either side of the window's
                // edge, one read has no level: only the share can be held,
                // to half a row and to the row they part by, which may be of
                // twice the mean weight.
                if (got == 0.0) != (want == 0.0) {
                    assert!(d.abs() < 2.5 * store.per_row, "{name} {tau} row {i}: {d}");
                    edge += 1;
                    continue;
                }
                // In the noise's scale, or of a level past it.
                worst = worst.max((got - want).abs() / want.abs().max(1.0));
                if d.abs() > se {
                    assert!(got * want > 0.0, "{name} {tau} row {i}: {got} {want}");
                }
            }
            assert!(worst < bound, "{name} {tau}: {worst}");
            assert!(edge * 50 < 1_450, "{name} {tau}: {edge} at the edge");
        }
    }
}

/// `origin` moves to `ω` past a scale apart and not at one, and at once where
/// there is no scale; `ω` itself, and so the level, moves either way. A move
/// that is no number is none.
#[test]
fn the_origin_follows_past_a_scale() {
    let mut a = LevelStore::new(0);
    (0..40).for_each(|i| a.add(0.1 * f64::from(i) - 1.0, 1.0));
    let before = a.sketch.clone();
    let mut at = a.clone();
    at.follow(0.75, Some(0.75));
    assert_eq!((at.moved, &at.sketch), (0.75, &before));
    let mut past = a.clone();
    past.follow(-0.75f64.next_up(), Some(0.75));
    assert_eq!(past.moved, 0.0);
    assert_ne!(past.sketch, before);
    let mut none = a.clone();
    none.follow(1e-3, None);
    assert_eq!(none.moved, 0.0);
    assert_ne!(none.sketch, before);
    none = a.clone();
    none.follow(0.0, None);
    assert_eq!(none, a);
    for by in [f64::NAN, f64::INFINITY] {
        none.follow(by, Some(1.0));
        assert_eq!(none, a);
    }
    let q = |s: &LevelStore| whole(s, 0.9);
    assert!(
        (q(&at) - (q(&a) - 0.75)).abs() < 0.1,
        "{} {}",
        q(&at),
        q(&a)
    );
    assert!((q(&past) - (q(&a) + 0.75)).abs() < 0.1);
}

/// `m` is Kish's size of the rows' decayed weights, whatever the unit of the
/// weights and through a decay that leaves nothing.
#[test]
fn the_rows_are_counted_by_kishs_size() {
    for unit in [1.0, 1e-100, 1e100] {
        let mut s = 9;
        let mut store = LevelStore::new(0);
        assert_eq!(store.per_row, 1.0);
        let mut w = Vec::new();
        for i in 0..200 {
            let lam = if i == 120 { 0.0 } else { 0.97 };
            store.age(lam);
            w.iter_mut().for_each(|w| *w *= lam);
            let new = unit * (0.1 + lcg(&mut s));
            store.add(normal(&mut s), new);
            w.push(new);
            store.add(f64::NAN, new);
            store.add(1.0, 0.0);
            let m = kish_of_weights(&w);
            assert!((store.per_row * m - 1.0).abs() < 1e-9, "{unit} row {i}");
            assert!(store.has_shape(0));
        }
    }
}

/// The store's level is served whole, one within its standard error too: at a
/// share of 0.52 under the fit for the median, 100 rows, the quantile is as
/// far off as it says. Only where the window of ranks holds the fit's own is
/// there none.
#[test]
fn a_level_within_its_noise_is_served_whole() {
    let mut s = LevelStore::new(0);
    (0..100).for_each(|i| s.add(f64::from(i) - 51.5, 1.0));
    let got = whole(&s, 0.5);
    assert!((got + 2.0).abs() < 0.6, "{got}");
    s.follow(-2.0, Some(1e3));
    assert_eq!(whole(&s, 0.5), 0.0);
}

/// The share of the held rows' level served is 0 up to a standard error and
/// continuous past it.
#[test]
fn a_held_level_within_its_noise_is_not_served() {
    let (tau, per_row) = (0.2, 0.01);
    let se = 0.04;
    assert!((f64::sqrt(tau * (1.0 - tau) * per_row) - se).abs() < 1e-15);
    for side in [1.0, -1.0] {
        assert_eq!(kept(side * (se - 1e-9), tau, per_row), 0.0);
        let past = kept(side * (se + 1e-9), tau, per_row);
        assert!(past > 0.0 && past < 1e-6, "{past}");
        assert!((kept(side * 2.0 * se, tau, per_row) - 0.75).abs() < 1e-12);
    }
    assert_eq!(kept(0.0, tau, per_row), 0.0);
    assert_eq!(kept(f64::NAN, tau, per_row), 0.0);
}

/// One feature and an intercept: rows laid out as a buffer holds them, no
/// decay.
fn rows(xy: &[(f64, f64)]) -> Vec<f64> {
    xy.iter()
        .flat_map(|&(x, y)| [x, y, 1.0, 1.0, 1.0])
        .collect()
}

/// The residuals of the rows a fit was made of are divided by `1 − p/m`,
/// where `m` rows are past `p + 1` and not at it, in both reads; the held
/// read serves nothing at it, and the store holds them as they are and
/// serves all they say.
#[test]
fn the_residuals_of_a_fits_own_rows_are_unshrunk() {
    // Three rows, two coefficients: `m` is `p + 1`. All above the fit.
    let b = [0.0, 0.0];
    let three = rows(&[(0.0, 1.0), (1.0, 1.0), (2.0, 1.0)]);
    let four = rows(&[(0.0, 1.0), (1.0, 1.0), (2.0, 1.0), (3.0, 1.0)]);
    let read = |r: &[f64]| {
        let r = Rows::new(r, &[], 1);
        let store = LevelStore::of(&r, &b, true, 0.0);
        assert_eq!(store.moved, 0.0);
        (
            held_level(&r, &b, None, true, 0.5),
            whole(&store, 0.5),
            store.per_row,
        )
    };
    let kept = |m: f64| 1.0 - 1.0 / m;
    let (held, store, per_row) = read(&three);
    assert_eq!(held, 0.0);
    assert!((store - 1.0).abs() < 0.02, "{store}");
    assert!((per_row - 1.0 / 3.0).abs() < 1e-15);
    let (held, store, per_row) = read(&four);
    assert!((held - 2.0 * kept(4.0)).abs() < 1e-12, "{held}");
    assert!((store - 2.0).abs() < 0.04, "{store}");
    assert!((per_row - 0.25).abs() < 1e-15);
    // No fit, no level.
    let r = Rows::new(&four, &[], 1);
    let none = [f64::NAN, 0.0];
    assert_eq!(held_level(&r, &none, None, true, 0.5), 0.0);
    assert_eq!(LevelStore::of(&r, &none, true, 0.0), LevelStore::new(0));
    let empty = Rows::new(&[], &[], 1);
    assert_eq!(held_level(&empty, &b, None, true, 0.5), 0.0);
    assert_eq!(LevelStore::of(&empty, &b, true, 0.0), LevelStore::new(0));
}

/// The held rows' quantile is the mean over its window, rows of no weight
/// standing nowhere; at equal weights it is the one that takes each value at
/// the midpoint of its weight, joined by lines.
#[test]
fn the_held_quantile_is_the_definitions() {
    let mut s = 21;
    for n in 1..60 {
        let r: Vec<f64> = (0..n).map(|_| (6.0 * lcg(&mut s)).floor() - 3.0).collect();
        let mut weight = || Some(lcg(&mut s)).filter(|w| *w > 0.2).unwrap_or(0.0);
        let v: Vec<f64> = (0..n).map(|_| weight()).collect();
        let total: f64 = v.iter().sum();
        if total == 0.0 {
            assert_eq!(window_mean(&mut Vec::new(), &r, &v, total, 0.5, 1.0), 0.0);
            continue;
        }
        let mut e: Vec<(f64, f64)> = r.iter().copied().zip(v.iter().copied()).collect();
        e.sort_by(|a, b| a.0.total_cmp(&b.0));
        for p in [0.02, 0.3, 0.5, 0.77, 0.98] {
            for per_row in [1.0 / kish_of_weights(&v), 1.0, 0.01] {
                let want = by_definition(&e, p, per_row);
                let got = window_mean(&mut Vec::new(), &r, &v, total, p, per_row);
                assert!((got - want).abs() < 1e-9, "{n} {p}: {got} {want}");
            }
        }
    }
    let read = |p| {
        window_mean(
            &mut Vec::new(),
            &[4.0, 1.0, 3.0, 2.0],
            &[1.0; 4],
            4.0,
            p,
            0.25,
        )
    };
    let lines = [
        (0.3, 1.7),
        (0.01, 1.0),
        (0.125, 1.0),
        (0.5, 2.5),
        (0.99, 4.0),
    ];
    for (p, want) in lines {
        assert!((read(p) - want).abs() < 1e-12, "{p}: {}", read(p));
    }
    // Joined by lines, a row of 1e-12 set the level at 5.8.
    let (r, v) = ([1.0, 2.0, 3.0, 10.0], [1.0, 1.0, 1.0, 1e-12]);
    let got = window_mean(&mut Vec::new(), &r, &v, 3.0, 0.9, 1.0 / 3.0);
    assert!((got - 3.0).abs() < 1e-9, "{got}");
}

/// [`either_side_of_0`] of the rows as they are, `per_row` of their weight a
/// row's.
fn either_side(r: &[f64], v: &[f64], per_row: f64) -> (f64, f64) {
    let most = v.iter().copied().fold(0.0, f64::max);
    either_side_of_0(
        r,
        v,
        v.iter().sum::<f64>() * per_row,
        most,
        &mut Vec::new(),
        &mut [Side::default(), Side::default()],
    )
}

/// The weight on either side of 0, read a row's weight wide where that is no
/// more than the lightest value's: one at 0 is half on each, one nearer 0 than
/// half way to its nearer neighbour in proportion, without a jump at 0 or at
/// that edge, and any other whole.
#[test]
fn a_row_passes_0_without_a_jump() {
    // Neighbours at -1 and 3, and a row of no weight at 0.
    let v = [1.0, 2.0, 4.0, 2.0, 0.0];
    let at = |r: f64| either_side(&[-1.0, r, 3.0, r, 0.0], &v, 1.0 / 9.0);
    assert_eq!(at(0.0), (3.0, 6.0));
    for (r, under) in [(0.25, 2.2), (-0.2, 4.0), (1.0, 1.0), (-0.34, 5.0)] {
        let got = at(r);
        assert!((got.0 - under).abs() < 1e-12, "{r}: {got:?}");
        assert!((got.0 + got.1 - 9.0).abs() < 1e-12);
    }
    for r in [0.0, 1.0, -1.0 / 3.0] {
        let (a, b) = (at(r - 1e-12).0, at(r + 1e-12).0);
        assert!((a - b).abs() < 1e-10, "{r}: {a} {b}");
    }
    // Alone, or as one with every other.
    for (r, want) in [(0.0, (1.5, 1.5)), (1e-9, (0.0, 3.0)), (-1e-9, (3.0, 0.0))] {
        assert_eq!(either_side(&[r, r], &[1.0, 2.0], 0.5), want);
    }
    assert_eq!(either_side(&[1.0], &[0.0], 1.0), (0.0, 0.0));
}

/// The same by its definition at every value, whatever the weights and the
/// ties, and the negated values' the other way round to the bit.
#[test]
fn the_weight_either_side_is_the_definitions() {
    let mut s = 5;
    let mut spread = [0; 2];
    for i in 0..3_000 {
        let n = 2 + i % 40;
        let round = if i % 3 == 0 { 2.0 } else { 1e9 };
        let r: Vec<f64> = (0..n)
            .map(|_| ((lcg(&mut s) - 0.4) * round).round() / round)
            .collect();
        let v: Vec<f64> = (0..n)
            .map(|_| match i % 4 {
                0 => 1.0,
                1 => 0.5f64.powf(30.0 * lcg(&mut s)),
                _ => lcg(&mut s),
            })
            .collect();
        let total: f64 = v.iter().sum();
        let per_row = 1.0 / kish_of_weights(&v);
        let mut parts = 0;
        let want: f64 = (0..n)
            .map(|j| {
                let mut far: Vec<(f64, f64)> = (0..n)
                    .filter(|&l| r[l] != r[j])
                    .map(|l| ((r[l] - r[j]).abs(), v[l]))
                    .collect();
                far.sort_by(|a, b| a.0.total_cmp(&b.0));
                let (mut seen, mut sum) = (0.0, 0.0);
                for (d, w) in far {
                    let took = w.min(total * per_row - seen);
                    seen += took;
                    sum += took * d;
                }
                let part = match r[j] {
                    _ if seen > 0.0 => (0.5 - r[j] * seen / sum).clamp(0.0, 1.0),
                    0.0 => 0.5,
                    at => f64::from(at < 0.0),
                };
                parts += usize::from(part > 0.0 && part < 1.0);
                v[j] * part
            })
            .sum();
        spread[usize::from(parts > 1)] += 1;
        let (under, over) = either_side(&r, &v, per_row);
        // Where one value holds nearly all of the weight the others' is what is
        // left of a difference; no level is served on two rows' worth.
        let slack = if per_row < 0.5 { 1e-12 } else { 1e-9 };
        assert!((under - want).abs() < slack * total, "{i}: {under} {want}");
        assert!((under + over - total).abs() < 1e-12 * total, "{i}");
        let negated: Vec<f64> = r.iter().map(|r| -r).collect();
        assert_eq!(either_side(&negated, &v, per_row), (over, under), "{i}");
    }
    assert!(spread[0] > 300 && spread[1] > 300, "{spread:?}");
}

/// A row counts in how far another is spread by its weight. At a half-life of
/// five rows the last row holds 0.13 of the weight: one of `1e-12` beside it
/// moved half of that across 0, 2.5 standard errors of the share at `τ` 0.99.
#[test]
fn a_row_of_no_weight_beside_a_heavy_one_moves_nothing() {
    let n = 60;
    let v: Vec<f64> = (0..n)
        .map(|i| 0.5f64.powf(f64::from(n - 1 - i) / 5.0))
        .collect();
    let mut r: Vec<f64> = (0..n).map(|i| -0.3 - f64::from(i * 7 % n)).collect();
    r[59] = 0.01;
    let per_row = 1.0 / kish_of_weights(&v);
    let total: f64 = v.iter().sum();
    let share = |r: &[f64], v: &[f64]| either_side(r, v, per_row).0 / total;
    let alone = share(&r, &v);
    for by in [1e-3, -1e-3] {
        for (w, most) in [(1e-12, 1e-11), (1e-3, 1e-2)] {
            let (mut r, mut v) = (r.clone(), v.clone());
            r.push(0.01 + by);
            v.push(w);
            let with = share(&r, &v);
            assert!((with - alone).abs() < most, "{by} {w}: {with} {alone}");
        }
    }
    let se = (0.99 * 0.01 * per_row).sqrt();
    assert!(0.5 * v[59] / total > 2.4 * se, "{se}");
}

/// A row held twice is one value at twice the weight, so that at 0 to rounding
/// it stays half on each side; the same two an ulp apart are each other's
/// neighbours, and points.
#[test]
fn a_row_held_twice_is_one_value() {
    let share = |a: f64, b: f64| either_side(&[-1.0, a, b, 1.0], &[1.0; 4], 0.25).0;
    for r in [1e-16, -1e-16, 0.0] {
        assert!((share(r, r) - 2.0).abs() < 1e-12, "{r}");
    }
    let r = 1e-16f64;
    assert_eq!(share(r, r.next_up()), 1.0);
    assert_eq!(share(-r, (-r).next_down()), 3.0);
    // The rest hold less than a row's weight: `g` is over what they hold.
    let (under, over) = either_side(&[0.1, 0.5], &[10.0, 0.1], 0.5);
    assert!((under - 10.0 * (0.5 - 0.1 / 0.4)).abs() < 1e-12, "{under}");
    assert!((under + over - 10.1).abs() < 1e-12);
}

/// No level steps the way `d` says the fit already is. A heavy last row just
/// past 0 has half its weight counted under it, which puts `d` past its error
/// with the window all in that row, on `d`'s own side.
#[test]
fn a_held_level_never_steps_against_its_evidence() {
    // Of the weight the last row has 0.115, more than `1 - tau` and less than
    // `(1 - tau)/(1/2 + se √m)`.
    let read = |last: f64, side: f64| {
        let mut data = Vec::new();
        (0..885).for_each(|i| data.extend([0.0, side * (f64::from(i) - 900.0), 1.0, 1.0, 1.0]));
        data.extend([0.0, side * last, 115.0, 1.0, 1.0]);
        let r = Rows::new(&data, &[], 1);
        let (v, at) = (r.decayed_weights(), residuals(&r, &[0.0], true));
        assert!((v.iter().sum::<f64>() - 1_000.0).abs() < 1e-9);
        let per_row = 1.0 / kish_of_weights(&v);
        let (under, over) = either_side(&at, &v, per_row);
        let tau = 0.5 + 0.4 * side;
        let d = under / (under + over) - tau;
        let served = kept(d, tau, per_row);
        (
            side * d,
            served,
            side * held_level(&r, &[0.0], None, true, tau),
        )
    };
    for side in [1.0, -1.0] {
        let (d, served, level) = read(1e-9, side);
        assert!(d > 0.0 && served > 0.1, "{d} {served}");
        assert_eq!(level, 0.0);
        // Under 0 it is a level again, and past half way to its neighbour.
        let (d, _, level) = read(-1e-3, side);
        assert!(d > 0.0 && level < 0.0, "{d} {level}");
        let (d, served, level) = read(20.0, side);
        assert!(d < 0.0 && level * served >= 0.0, "{d} {level}");
    }
}

/// A store of the negated residuals, moved the other way, is the mirror to the
/// bit: Kish's size, the point it is read at and the level at `1 - tau`.
#[test]
fn the_mirrored_store_is_the_mirror_to_the_bit() {
    let (mut a, mut b) = (LevelStore::new(0), LevelStore::new(0));
    let mut read = 0;
    for i in 0..4_000 {
        let x = f64::from(i);
        // Two halves of unlike weight, some rows at 0, a drift and a jump.
        let r = if i % 11 == 0 {
            0.0
        } else {
            (x * 0.7).sin().powi(3) + 0.3
        };
        let w = 1.0 + (x * 0.31).cos().abs();
        // The fit still at first, so that the rows at 0 are held as 0.
        let by = match i {
            0..1_000 => 0.0,
            2_000 => 3.0,
            _ => 0.01 * (x * 0.05).sin(),
        };
        for (s, sign) in [(&mut a, 1.0), (&mut b, -1.0)] {
            s.age(0.99);
            s.add(sign * r, w);
            s.follow(sign * by, Some(0.2));
        }
        assert_eq!(a.per_row.to_bits(), b.per_row.to_bits(), "row {i}");
        for tau in [0.1, 0.5, 0.75] {
            let (p, q) = (whole(&a, tau), whole(&b, 1.0 - tau));
            // `1 - (1 - 0.1)` is not 0.1.
            let to = if tau == 0.1 { 1e-12 * p.abs() } else { 0.0 };
            assert!((p + q).abs() <= to, "row {i} at {tau}: {p} {q}");
            read += usize::from(p != 0.0);
        }
    }
    assert!(read > 2_000, "{read}");
}

/// A store that lacks rows of its fit's is served by its share of them, until
/// the bet says the fit's own level is not the target's.
#[test]
fn a_level_is_served_by_the_rows_its_store_has() {
    let mut s = LevelStore::new(0);
    (0..100).for_each(|i| s.add(f64::from(i) - 39.5, 1.0));
    let all = whole(&s, 0.5);
    assert!((all - 10.0).abs() < 0.6, "{all}");
    s.lacks(300.0);
    assert!((s.level(0.5) / all - 0.25).abs() < 1e-12);
    // Both age alike, and a new row is the store's.
    s.age(0.5);
    assert!((s.level(0.5) / all - 0.25).abs() < 1e-12);
    s.add(10.0, 50.0);
    assert!((s.read() - 0.4).abs() < 1e-12, "{}", s.read());
    // The rows not held stay at the level the fit had when they were lost,
    // wherever it goes: whether the sketch is read elsewhere or moves too.
    let before = s.level(0.5);
    for (by, mad) in [(3.0, 1e3), (3.0, 1.0), (-7.0, 1.0)] {
        let mut t = s.clone();
        t.follow(by, Some(mad));
        let moved = before - t.level(0.5);
        assert!((moved - by).abs() < 0.1, "{by} {mad}: {moved}");
        let (share, back) = (t.read(), t.stood - t.moved);
        let had = t.level(0.5);
        t.unread = 0.0;
        let want = share * whole(&t, 0.5) + (1.0 - share) * back;
        assert!((had - want).abs() < 1e-12, "{by} {mad}: {had} {want}");
    }
    // And lose their weight with the others.
    s.age(0.5);
    assert!((s.read() - 0.4).abs() < 1e-12 && s.unread < 80.0);
    assert!(s.has_shape(0));
    for damage in [f64::NAN, -1.0, f64::INFINITY] {
        let mut bad = s.clone();
        bad.unread = damage;
        assert!(!bad.has_shape(0));
        if !damage.is_finite() {
            let mut bad = s.clone();
            bad.stood = damage;
            assert!(!bad.has_shape(0));
        }
    }
    // Rows all over it: let go within 40, as `rows_all_on_one_side` counts.
    let due = (0..40).find(|_| {
        s.score((9.0, 50.0), None, 0.0, 0.5, 100.0);
        s.unread == 0.0
    });
    assert!(due.is_some_and(|k| k > 5), "{due:?}");
}

/// A store of 500 rows of weight 1 about 0.
fn five_hundred(features: usize) -> LevelStore {
    let mut s = LevelStore::new(features);
    (0..500).for_each(|i| s.add(f64::from(i) / 250.0 - 0.999, 1.0));
    s
}

/// A row of a bet on two cells.
fn two(cell: Ordering, u: f64, p0: f64) -> Row {
    Row {
        side: cell,
        far: None,
        u,
        p0,
        w: u,
    }
}

/// The bet gains nothing in expectation while the level is right, whatever it
/// has come to and at any stake: with no row at the prediction exactly, and
/// with any share of them there and the rest on the sides the quantile allows,
/// at most.
#[test]
fn the_bet_gains_nothing_on_a_level_that_is_right() {
    let mut s = 3;
    let mut at = Bet::NEW;
    let mut least = f64::INFINITY;
    for i in 0..2_000 {
        let (p0, u) = (0.02 + 0.96 * lcg(&mut s), lcg(&mut s));
        // `row` starts over under 1, so each outcome from a wealth that no
        // row takes there.
        at.wealth = 1e3;
        let after = |side| {
            let mut b = at;
            b.row(two(side, u, p0), 1.0);
            b.wealth
        };
        let [under, over, tie] = [Ordering::Less, Ordering::Greater, Ordering::Equal].map(after);
        let fair = p0 * under + (1.0 - p0) * over;
        assert!((fair / 1e3 - 1.0).abs() < 1e-12, "row {i}: {fair}");
        let (a, b) = (p0 * lcg(&mut s), (1.0 - p0) * lcg(&mut s));
        let tied = a * under + b * over + (1.0 - a - b) * tie;
        assert!(tied <= 1e3 * (1.0 + 1e-12), "row {i}: {tied}");
        least = least.min(tied);
        let side = match i % 5 {
            0 | 1 => Ordering::Less,
            2 => Ordering::Equal,
            _ => Ordering::Greater,
        };
        at.row(two(side, u, p0), 1.0);
    }
    assert!(least < 990.0, "{least}");
}

/// Rows all over a median: after `k` of them the bet is at `C(2k, k)/2ᵏ`, the
/// stake on the share `½/(i + 1)` at the row `i`, which passes `500/0.05` at
/// the 17th. The store is aged to the weight of the bet's rows there and not
/// before, and the bet begins again.
#[test]
fn rows_all_on_one_side_let_the_rows_before_go() {
    for side in [1.0, -1.0] {
        let mut s = five_hundred(0);
        let mut want = 1.0;
        for k in 1..=17 {
            let i = f64::from(k);
            want *= (2.0 * i - 1.0) / i;
            s.score((side, 1.0), None, 0.0, 0.5, 500.0);
            if k < 17 {
                assert!((s.bets.wealth() / want - 1.0).abs() < 1e-9, "{k}: {want}");
                assert_eq!((s.bets.two.rows, s.bets.two.held), (i, i));
                assert!((s.sketch.weight() - 500.0).abs() < 1e-9);
            }
        }
        assert!(want > 1e4 && want < 2e4, "{want}");
        assert_eq!(s.bets, Bets::NEW);
        let held = s.sketch.weight();
        assert!((held - 17.0).abs() < 1e-9, "{held}");
        assert_eq!(s.per_row, five_hundred(0).per_row);
        assert!(s.has_shape(0));
    }
}

/// A bet won leaves the store the weight of the rows it was won with: rows a
/// deviation over the level of 3,000 at the median win it at the 19th, the
/// store holds them and nothing else that counts, and the next two do not set
/// the level alone. At 0.9 rows a deviation under lie between the prediction
/// and the 0.1 quantile, a cell of chance 0.8: the mean of the products of
/// `(i − 0.2)/(0.8 i)` and of `(i − 0.1)/(0.9 i)` over the rows `i` is past
/// `3000/0.05` at the 57th.
#[test]
fn a_bet_won_keeps_the_rows_it_was_won_with() {
    for (tau, side, wins, near) in [(0.5, 1.0, 19, 0.5), (0.9, -1.0, 57, 0.3)] {
        let (mut s, mut u) = (LevelStore::new(0), 7);
        (0..3_000).for_each(|_| s.add(normal(&mut u), 1.0));
        let q = whole(&s, tau);
        let mut won = 0_i32;
        for i in 1..=200 {
            let (level, r) = (whole(&s, tau), q + side);
            s.score((r - level, 1.0), None, level, tau, 3_000.0);
            let last = won > 0 || s.bets == Bets::NEW;
            s.add(r, 1.0);
            if last {
                won = i;
                break;
            }
            assert!((s.held() - f64::from(3_000 + i)).abs() < 1e-6);
        }
        assert!((won - wins).abs() <= wins / 10, "{tau}: {won}");
        assert!(
            (s.held() - f64::from(won + 1)).abs() < 1e-6,
            "{tau}: {}",
            s.held()
        );
        s.add(q + 0.9 * side, 1.0);
        s.add(q + 1.4 * side, 1.0);
        let off = whole(&s, tau) - q;
        assert!(off.abs() < near, "{tau}: {off}");
    }
}

/// Rows without residuals go with a level that was refuted, and the store's
/// only where they are the greater share of it.
#[test]
fn a_bet_won_against_rows_not_held_keeps_the_store() {
    for (unread, kept) in [(501.0, true), (500.0, false), (499.0, false)] {
        let mut s = five_hundred(0);
        s.lacks(unread);
        for _ in 0..17 {
            assert_eq!(s.unread, unread);
            s.score((1.0, 1.0), None, 0.0, 0.5, 500.0);
        }
        assert_eq!((s.unread, s.bets), (0.0, Bets::NEW));
        let (held, want) = (s.sketch.weight(), if kept { 500.0 } else { 17.0 });
        assert!((held - want).abs() < 1e-9, "{unread}: {held}");
    }
}

/// A store that is the bet's own rows, or less, has none before them to let
/// go of; a bet aged since it began counts its rows as the store does.
#[test]
fn a_bet_won_never_takes_its_own_rows() {
    for (w, want) in [(40.0, 500.0), (500.0 / 17.0 * 0.99, 495.0)] {
        let mut s = five_hundred(0);
        (0..17).for_each(|_| s.score((1.0, w), None, 0.0, 0.5, 500.0));
        assert_eq!(s.bets, Bets::NEW);
        assert!((s.held() - want).abs() < 1e-6, "{w}: {}", s.held());
    }
    let mut s = five_hundred(0);
    for i in 1..=16 {
        s.age(0.5);
        s.score((1.0, 1.0), None, 0.0, 0.5, 500.0);
        let want = 2.0 - 0.5_f64.powi(i - 1);
        assert!(
            (s.bets.two.held - want).abs() < 1e-12,
            "{i}: {}",
            s.bets.two.held
        );
    }
}

/// A target with half its rows at one value: the median is there while up to
/// half of the rest lie to either side, and the bet does not come due though
/// four of five of those that miss it are over it. "There" is within two
/// buckets.
#[test]
fn rows_at_the_prediction_are_on_neither_side() {
    let mut s = five_hundred(0);
    let mut u = 5;
    for i in 0..20_000 {
        let x = lcg(&mut u);
        let r = if x < 0.1 {
            -1.0
        } else if x < 0.6 {
            0.0
        } else {
            1.0
        };
        s.age(0.998);
        s.score((r, 1.0), None, 0.0, 0.5, 500.0);
        s.add(r, 1.0);
        assert!(s.sketch.weight() > 490.0, "row {i}");
    }
    // Served at 2, a row under it is by its distance from there, and one over
    // it by its own from 0.
    let near = 2.0 * LevelSketch::TWO_BUCKETS;
    let over = near / (1.0 - LevelSketch::TWO_BUCKETS);
    for (r, under) in [
        (-0.999 * near, 0.5),
        (-1.001 * near, 1.0),
        (0.999 * over, 0.5),
        (1.001 * over, 0.0),
    ] {
        let mut s = five_hundred(0);
        s.score((r, 1.0), None, 2.0, 0.5, 500.0);
        // The same where the fit has moved there.
        let mut moved = five_hundred(0);
        moved.follow(2.0, Some(9.0));
        moved.score((r, 1.0), None, 0.0, 0.5, 500.0);
        // A row under starts the bet over where it loses it nothing.
        for s in [s, moved] {
            assert!(
                (s.bets.two.under - under).abs() < 1e-12,
                "{r}: {:?}",
                s.bets.two
            );
            assert_ne!(s.bets, Bets::NEW, "{r}");
        }
    }
}

/// A row's stake is its share of the heaviest weight held, its own counted; one
/// of no weight, of no number, or met by an empty store is no part of the bet.
#[test]
fn the_stake_is_the_weight_taken() {
    let of = |s: &LevelStore, w: f64| {
        let mut s = s.clone();
        s.score((1.0, w), None, 0.0, 0.5, 500.0);
        assert_eq!(s.bets.two.held, w);
        s.bets.two.rows
    };
    let mut s = five_hundred(0);
    assert_eq!(s.top, 1.0);
    for (w, stake) in [(0.25, 0.25), (1.0, 1.0), (1.0 + 1e-9, 1.0), (40.0, 1.0)] {
        assert_eq!(of(&s, w), stake, "{w}");
    }
    // Scored, a row is not held yet; held, it is what the next are measured
    // by, and ages with the rows.
    s.score((1.0, 40.0), None, 0.0, 0.5, 500.0);
    assert_eq!(s.top, 1.0);
    s.add(0.0, 40.0);
    s.add(0.0, 2.0);
    assert_eq!(s.top, 40.0);
    s.bets = Bets::NEW;
    assert_eq!(of(&s, 1.0), 0.025);
    s.age(0.5);
    assert_eq!((s.top, of(&s, 1.0), of(&s, 20.0)), (20.0, 0.05, 1.0));
    // Of rows alike under a decay each is the heaviest.
    let mut s = LevelStore::new(0);
    for _ in 0..50 {
        s.age(0.9);
        s.add(0.0, 1.0);
        assert_eq!(s.top, 1.0);
    }
    let whole = five_hundred(0);
    let mut s = whole.clone();
    s.score((1.0, 0.0), None, 0.0, 0.5, 500.0);
    s.score((f64::NAN, 1.0), None, 0.0, 0.5, 500.0);
    s.score((f64::INFINITY, 1.0), None, 0.0, 0.5, 500.0);
    s.score((1.0, f64::INFINITY), None, 0.0, 0.5, 500.0);
    s.add(1.0, 0.0);
    s.add(f64::NAN, 9.0);
    s.add(1.0, f64::INFINITY);
    assert_eq!(s, whole);
    let mut none = LevelStore::new(0);
    none.score((1.0, 1.0), None, 0.0, 0.5, 500.0);
    assert_eq!(none, LevelStore::new(0));
}

/// The heaviest weight held goes with the rows a won bet ages, and stays where
/// it ages none; a store of a refit's rows has theirs.
#[test]
fn the_heaviest_weight_is_the_rows_held() {
    let mut s = five_hundred(0);
    for k in 1..=17 {
        assert_eq!(s.top, 1.0, "{k}");
        s.score((1.0, 1.0), None, 0.0, 0.5, 500.0);
    }
    assert_eq!(s.top, 17.0 / 500.0);
    let mut s = five_hundred(0);
    s.lacks(501.0);
    (0..17).for_each(|_| s.score((1.0, 1.0), None, 0.0, 0.5, 500.0));
    assert_eq!((s.bets, s.top), (Bets::NEW, 1.0));
    let mut data = rows(&[(0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (3.0, 3.0)]);
    data[5 + 2] = 3.0;
    let r = Rows::new(&data, &[], 1);
    let of = LevelStore::of(&r, &[0.0, 0.0], true, 0.0);
    let most = r.decayed_weights().into_iter().fold(0.0, f64::max);
    assert_eq!((of.top, most), (3.0, 3.0));
}

/// The bet is fair whatever tells a row's side, where what it stakes is in
/// proportion to the weight the store takes it at. Of the rows 30% are of a
/// kind whose residuals are N(1.5, 2) and are taken at 0.2, the others' are
/// N(0, 1): of 40 streams of 20,000 rows at most 5 let any go (at one in 20, 6
/// or more has a chance of 1.4%). At unequal pairs the same rows go 10 and 56
/// times a stream at the median and 0.9, taken whole and staked at 0.2, and 4
/// and 9 times the other way round.
#[test]
#[ignore = "extended: a statistical test, 80 simulated streams of 20,000 rows"]
fn the_bet_is_fair_whatever_tells_a_rows_side() {
    for tau in [0.5, 0.9] {
        let mut went = 0;
        for seed in 1..=40 {
            let (mut s, mut u) = (LevelStore::new(0), 1_000 + seed);
            let (mut level, mut held, mut gone) = (0.0, 0.0, false);
            for i in 0..20_000 {
                let far = lcg(&mut u) < 0.3;
                let z = normal(&mut u);
                let (r, v) = if far { (1.5 + 2.0 * z, 0.2) } else { (z, 1.0) };
                if i >= 500 {
                    if i % 25 == 0 {
                        level = whole(&s, tau);
                    }
                    let n = 1.0 / s.per_row;
                    s.score((r - level, v), None, level, tau, n);
                    gone |= s.held() < 0.99 * held;
                }
                s.add(r, v);
                held = s.held();
            }
            went += i32::from(gone);
        }
        assert!(went <= 5, "{tau}: {went}");
    }
}

/// The chance a row is under a level read of `m` rows is `(τm + ½)/(m + 1)`,
/// and at a tail the rows do not reach that of the last of them: by a
/// simulation of levels read of few rows. As many are past the quantile at the
/// mirrored rank on its side. The bet begins at those chances.
#[test]
fn a_level_of_few_rows_is_under_by_its_own_chance() {
    let mut u = 11;
    for (m, tau) in [(5, 0.5), (5, 0.7), (5, 0.98), (12, 0.9), (12, 0.02)] {
        let (mut under, mut past, n) = (0, 0, 40_000);
        let mut began = 0.0;
        for i in 0..n {
            let mut e: Vec<(f64, f64)> = (0..m).map(|_| (lcg(&mut u), 1.0)).collect();
            e.sort_by(|a, b| a.0.total_cmp(&b.0));
            let q = by_definition(&e, tau, 1.0 / f64::from(m));
            let mirrored = by_definition(&e, 1.0 - tau, 1.0 / f64::from(m));
            let new = lcg(&mut u);
            under += i32::from(new < q);
            past += i32::from(if tau > 0.5 {
                new < mirrored
            } else {
                new > mirrored
            });
            if i == 0 {
                let mut s = LevelStore::new(0);
                e.iter().for_each(|r| s.add(r.0, 1.0));
                s.score((0.0, 1.0), None, whole(&s, tau), tau, f64::INFINITY);
                // A tie leaves `u p₀` behind it by its side. By its cell it
                // leaves the share of the outer cell beside the prediction of
                // that cell and the middle, `q/(1 − q)`.
                began = s.bets.two.under;
                let three = s.bets.three;
                if three.rows > 0.0 {
                    let over = three.over.unwrap_or(0.0);
                    let beside = if tau > 0.5 { over } else { three.under };
                    let q = beside / (1.0 + beside);
                    assert!((q - began.min(1.0 - began)).abs() < 1e-12);
                }
            }
        }
        let share = f64::from(under) / f64::from(n);
        assert!((share - began).abs() < 0.01, "{m} {tau}: {share} {began}");
        let (past, q) = (f64::from(past) / f64::from(n), began.min(1.0 - began));
        assert!(
            tau == 0.5 || (past - q).abs() < 0.01,
            "{m} {tau}: {past} {q}"
        );
    }
}

/// A store a state holds is one a bet can have come to.
#[test]
fn a_damaged_bet_is_no_store() {
    let good = five_hundred(1);
    assert!(good.has_shape(1) && !good.has_shape(0) && !good.has_shape(2));
    let damaged: [fn(&mut Bet); 10] = [
        |b| b.wealth = 0.99,
        |b| b.wealth = f64::NAN,
        |b| b.wealth = f64::INFINITY,
        |b| b.under = -1.0,
        |b| b.under = 1.0,
        |b| b.rows = f64::INFINITY,
        |b| b.held = -1.0,
        |b| b.held = f64::NAN,
        |b| b.held = f64::INFINITY,
        // Each is on its own cells.
        |b| b.over = b.over.map_or(Some(0.0), |_| None),
    ];
    for (i, damage) in damaged.into_iter().enumerate() {
        let (mut two, mut three) = (good.clone(), good.clone());
        damage(&mut two.bets.two);
        damage(&mut three.bets.three);
        assert!(!two.has_shape(1) && !three.has_shape(1), "{i}");
    }
    for (top, shape) in [
        (0.0, true),
        (-1e-9, false),
        (f64::NAN, false),
        (f64::INFINITY, false),
    ] {
        let mut s = good.clone();
        s.top = top;
        assert_eq!(s.has_shape(1), shape, "{top}");
    }
}

/// On fresh streams (`unread == 0`), `stood` stays `0.0` even under huge target
/// drift so it can never overflow to `-inf` and break `has_shape`; and once a
/// legacy store's `unread` clears via refutation or decay, `stood` resets to `0.0`.
#[test]
fn stood_stays_zero_without_unread_and_resets_when_unread_clears() {
    let mut fresh = LevelStore::new(0);
    for _ in 0..4 {
        fresh.follow(1e308, Some(1.0));
        assert_eq!(fresh.stood, 0.0);
        assert!(fresh.has_shape(0));
    }

    // Legacy store (`unread > 0`): tracks `stood` while unread > 0, then resets on refutation.
    let mut legacy = LevelStore::new(0);
    (0..100).for_each(|i| legacy.add(f64::from(i) - 39.5, 1.0));
    legacy.lacks(300.0);
    legacy.follow(3.0, Some(1.0));
    assert_eq!(legacy.stood, -3.0);
    let cleared = (0..40).any(|_| {
        legacy.score((9.0, 50.0), None, 0.0, 0.5, 100.0);
        legacy.unread == 0.0
    });
    assert!(cleared);
    assert_eq!(legacy.stood, 0.0);

    // Decay clearing `unread` to 0 also clears `stood`, while positive decay preserves it.
    let mut aged = LevelStore::new(0);
    aged.lacks(1.0);
    aged.follow(3.0, Some(1.0));
    assert_eq!(aged.stood, -3.0);
    aged.age(0.5);
    assert_eq!((aged.unread, aged.stood), (0.5, -3.0));
    aged.age(0.0);
    assert_eq!((aged.unread, aged.stood), (0.0, 0.0));
}
