//! The level's two reads against the residuals held exactly, and each of
//! their edges.

use super::*;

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
            let mut store = LevelStore::new();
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
                let got = store.level(tau);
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
    let mut a = LevelStore::new();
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
    let q = |s: &LevelStore| s.level(0.9);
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
        let mut store = LevelStore::new();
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
            assert!(store.has_shape(0, false));
        }
    }
}

/// The store's level is served whole, one within its standard error too: at a
/// share of 0.52 under the fit for the median, 100 rows, the quantile is as
/// far off as it says. Only where the window of ranks holds the fit's own is
/// there none.
#[test]
fn a_level_within_its_noise_is_served_whole() {
    let mut s = LevelStore::new();
    (0..100).for_each(|i| s.add(f64::from(i) - 51.5, 1.0));
    let got = s.level(0.5);
    assert!((got + 2.0).abs() < 0.6, "{got}");
    s.follow(-2.0, Some(1e3));
    assert_eq!(s.level(0.5), 0.0);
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
        let store = LevelStore::of(&r, &b, true);
        assert_eq!(store.moved, 0.0);
        (
            held_level(&r, &b, true, 0.5),
            store.level(0.5),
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
    assert_eq!(held_level(&r, &none, true, 0.5), 0.0);
    assert_eq!(LevelStore::of(&r, &none, true), LevelStore::new());
    let empty = Rows::new(&[], &[], 1);
    assert_eq!(held_level(&empty, &b, true, 0.5), 0.0);
    assert_eq!(LevelStore::of(&empty, &b, true), LevelStore::new());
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
            assert_eq!(window_mean(&r, &v, total, 0.5, 1.0), 0.0);
            continue;
        }
        let mut e: Vec<(f64, f64)> = r.iter().copied().zip(v.iter().copied()).collect();
        e.sort_by(|a, b| a.0.total_cmp(&b.0));
        for p in [0.02, 0.3, 0.5, 0.77, 0.98] {
            for per_row in [1.0 / kish_of_weights(&v), 1.0, 0.01] {
                let want = by_definition(&e, p, per_row);
                let got = window_mean(&r, &v, total, p, per_row);
                assert!((got - want).abs() < 1e-9, "{n} {p}: {got} {want}");
            }
        }
    }
    let read = |p| window_mean(&[4.0, 1.0, 3.0, 2.0], &[1.0; 4], 4.0, p, 0.25);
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
    let got = window_mean(&r, &v, 3.0, 0.9, 1.0 / 3.0);
    assert!((got - 3.0).abs() < 1e-9, "{got}");
}

/// [`either_side_of_0`] of the rows as they are, `per_row` of their weight a
/// row's.
fn either_side(r: &[f64], v: &[f64], per_row: f64) -> (f64, f64) {
    let most = v.iter().copied().fold(0.0, f64::max);
    either_side_of_0(r, v, v.iter().sum::<f64>() * per_row, most)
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
        (side * d, served, side * held_level(&r, &[0.0], true, tau))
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

/// An older state's sizes go to the two sides by the share asked for, with
/// their weight and count: at the fit's own level none is served, and at half
/// the level is the quantile of the sizes taken either way.
#[test]
fn the_sizes_of_an_older_state_take_a_sign_each() {
    let mut sizes = EwQuantile::anchored(&[0.5], IQR_BAND).unwrap();
    let mut s = 4;
    for _ in 0..2_000 {
        sizes.age(0.999);
        sizes.add(normal(&mut s).abs(), 1.0);
    }
    sizes.add(0.0, 5.0);
    let mut weight = 0.0;
    sizes.each(|_, w| weight += w);
    let own = LevelStore::of_sizes(&sizes, 0.9, 1_500.0);
    assert!((own.sketch.weight() / weight - 1.0).abs() < 1e-9);
    assert!((own.per_row * 1_500.0 - 1.0).abs() < 1e-12);
    assert_eq!(own.level(0.9), 0.0);
    let mean = LevelStore::of_sizes(&sizes, 0.5, 1_500.0);
    let z = 1.281_551_565_544_600_4;
    assert!((mean.level(0.9) - z).abs() < 0.12, "{}", mean.level(0.9));
    assert!((mean.level(0.1) + z).abs() < 0.12, "{}", mean.level(0.1));
    // A count no rows have is not taken.
    for m in [0.0, 0.5, f64::NAN, f64::INFINITY] {
        assert_eq!(LevelStore::of_sizes(&sizes, 0.5, m).per_row, 1.0);
    }
}

const IQR_BAND: u32 = crate::IQR_BAND_OCTAVES;

/// A store of the negated residuals, moved the other way, is the mirror to the
/// bit: Kish's size, the point it is read at and the level at `1 - tau`.
#[test]
fn the_mirrored_store_is_the_mirror_to_the_bit() {
    let (mut a, mut b) = (LevelStore::new(), LevelStore::new());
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
            let (p, q) = (a.level(tau), b.level(1.0 - tau));
            // `1 - (1 - 0.1)` is not 0.1.
            let to = if tau == 0.1 { 1e-12 * p.abs() } else { 0.0 };
            assert!((p + q).abs() <= to, "row {i} at {tau}: {p} {q}");
            read += usize::from(p != 0.0);
        }
    }
    assert!(read > 2_000, "{read}");
}

/// A store of 500 rows of weight 1 about 0.
fn five_hundred(features: usize) -> LevelStore {
    let mut s = LevelStore::new();
    s.keep_centre(Some(features));
    (0..500).for_each(|i| s.add(f64::from(i) / 250.0 - 0.999, 1.0));
    s.added = 0.0;
    s
}

/// The rows fade from the fifth step of a fit in one direction on, by one
/// over one more than the standard errors of the level the mean step is past
/// what independent steps leave: the hand's numbers at a scale of 1 and the
/// median. Steps that alternate never fade them, and neither does one with no
/// scale to be told by.
#[test]
fn the_fifth_step_one_way_fades_the_rows() {
    // The normal density at 0 over a half.
    let kappa = Some(0.797_884_560_802_865_4);
    let learn = |s: &mut LevelStore, by: f64, per_error| {
        s.add(0.0, 1.0);
        s.fade(by, (&[], &[]), None, per_error);
        s.sketch.weight()
    };
    let mut s = five_hundred(0);
    for (row, by) in [(501.0, 1e-9), (502.0, 1e-9), (503.0, 1e-9)]
        .into_iter()
        .chain([(504.0, 1e-6), (504.599_39, 1e-5), (504.978_82, 1e-5)])
    {
        let got = learn(&mut s, 0.01, kappa);
        assert!((got - row).abs() < by, "{got} for {row}");
    }
    let (mut s, mut none) = (five_hundred(0), five_hundred(0));
    for i in 0..200 {
        let by = if i % 2 == 0 { 0.5 } else { -0.5 };
        let got = learn(&mut s, by, kappa);
        assert!((got - f64::from(501 + i)).abs() < 1e-9, "row {i}: {got}");
        let got = learn(&mut none, 0.5, None);
        assert!((got - f64::from(501 + i)).abs() < 1e-9, "row {i}: {got}");
    }
}

/// A solve no row was learned before leaves the store as it is to the bit,
/// and so does the row of weight 0 before it; a step that is no number tells
/// nothing; and a store that has faded is one a state holds.
#[test]
fn a_solve_with_no_row_fades_nothing() {
    let mut s = five_hundred(1);
    s.start_centre(|_| 0.0, 1.0);
    let x = [1.0, -1.0];
    for i in 0..40 {
        s.add(0.0, 2.0);
        s.centre_mut().unwrap().update(&x[i % 2..=i % 2], 1.0, 2.0);
        s.fade(0.0, (&[0.0], &[0.3]), None, Some(1.0));
        assert!(s.has_shape(1, true), "row {i}");
        assert!(!s.has_shape(2, true) && !s.has_shape(1, false));
    }
    assert!(s.step[0] == 0.0 && s.step[1] > 0.01 && s.step_sq > 0.0);
    assert!(s.sketch.weight() < 400.0, "{}", s.sketch.weight());
    let was = s.clone();
    s.add(3.0, 0.0);
    s.fade(1.0, (&[0.0], &[1.0]), None, Some(1.0));
    assert_eq!(s, was);
    for by in [f64::NAN, f64::INFINITY] {
        s.add(0.0, 1e-9);
        s.fade(by, (&[0.0], &[0.0]), None, Some(1.0));
        s.fade(0.0, (&[0.0], &[by]), None, Some(1.0));
        assert_eq!((&s.step, s.step_sq), (&was.step, was.step_sq));
    }
    for damage in [f64::NAN, -1.0] {
        let mut bad = s.clone();
        bad.step_sq = damage;
        assert!(!bad.has_shape(1, true));
        bad = s.clone();
        bad.added = damage;
        assert!(!bad.has_shape(1, true));
    }
    s.step[1] = f64::INFINITY;
    assert!(!s.has_shape(1, true));
}
