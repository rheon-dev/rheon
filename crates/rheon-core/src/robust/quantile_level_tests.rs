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

/// `(value, weight)` rows held exactly: the level by its definition, each
/// value at the midpoint of its own weight, with `d` and its standard error.
struct Exact {
    rows: Vec<(f64, f64)>,
    moved: f64,
}

impl Exact {
    fn read(&self, tau: f64) -> (f64, f64, f64) {
        let mut e: Vec<(f64, f64)> = self.rows.iter().copied().filter(|r| r.1 > 0.0).collect();
        e.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut cum, mut squares) = (0.0, 0.0);
        let mids: Vec<f64> = (e.iter())
            .map(|r| {
                cum += r.1;
                squares += r.1 * r.1;
                cum - 0.5 * r.1
            })
            .collect();
        let last = e.len() - 1;
        let target = tau * cum;
        let i = mids.partition_point(|m| *m < target);
        let q = if i == 0 || i > last {
            e[i.min(last)].0
        } else {
            e[i - 1].0 + (e[i].0 - e[i - 1].0) * (target - mids[i - 1]) / (mids[i] - mids[i - 1])
        };
        let i = e.partition_point(|r| r.0 <= self.moved);
        let under = if i == 0 {
            0.0
        } else if i > last {
            cum
        } else {
            let part = (self.moved - e[i - 1].0) / (e[i].0 - e[i - 1].0);
            mids[i - 1] + (mids[i] - mids[i - 1]) * part
        };
        let d = under / cum - tau;
        let se2 = tau * (1.0 - tau) * squares / (cum * cum);
        let share = (1.0 - se2 / (d * d)).max(0.0);
        (share * (q - self.moved), d, se2.sqrt())
    }
}

/// The store's level is the exact rows' within a share of the noise's scale,
/// and on their side of 0 wherever that is past a standard error: over a jump
/// of the fit by 20 scales in steps, a steady drift that never stops, a fit
/// of a short memory whose own noise is most of a scale, and one that stands
/// still with no decay.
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
        ("drift", 60.0, drift, 0.06),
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
            let (mut worst, mut far, mut rows) = (0f64, 0, 0);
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
                // In the noise's scale, or of a level past it.
                let off = (got - want).abs() / want.abs().max(1.0);
                worst = worst.max(off);
                rows += 1;
                far += usize::from(off > 0.5 * bound);
                assert!(got * want >= 0.0, "{name} {tau} row {i}: {got} {want}");
                if d.abs() > (1.3 + 5.0 * (bound - 0.04)) * se {
                    assert!(got * want > 0.0, "{name} {tau} row {i}: {got} {want}");
                }
            }
            assert!(worst < 4.0 * bound, "{name} {tau}: {worst}");
            assert!(far * 5 < rows, "{name} {tau}: {far} of {rows}");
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
            assert!(store.has_shape(None));
        }
    }
}

/// The share served is 0 up to a standard error and continuous past it.
#[test]
fn a_level_within_its_noise_is_not_served() {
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
/// read serves nothing at it, and the store holds them as they are.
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
    assert!((store - kept(3.0)).abs() < 0.02, "{store}");
    assert!((per_row - 1.0 / 3.0).abs() < 1e-15);
    let (held, store, per_row) = read(&four);
    assert!((held - 2.0 * kept(4.0)).abs() < 1e-12, "{held}");
    assert!((store - 2.0 * kept(4.0)).abs() < 0.04, "{store}");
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

/// The held rows' quantile takes equal values as one, at the midpoint of
/// their joint weight, on every side of the target, with rows of no weight
/// standing nowhere.
#[test]
fn the_held_quantile_is_the_definitions() {
    let mut s = 21;
    for n in 1..60 {
        let r: Vec<f64> = (0..n).map(|_| (6.0 * lcg(&mut s)).floor() - 3.0).collect();
        let v: Vec<f64> = (0..n)
            .map(|_| if lcg(&mut s) < 0.2 { 0.0 } else { lcg(&mut s) })
            .collect();
        let total: f64 = v.iter().sum();
        let mut joint: Vec<(f64, f64)> = Vec::new();
        for value in [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0] {
            let w: f64 = (r.iter().zip(&v))
                .filter(|r| *r.0 == value)
                .map(|r| r.1)
                .sum();
            if w > 0.0 {
                joint.push((value, w));
            }
        }
        for tau in [0.02, 0.3, 0.5, 0.77, 0.98] {
            let target = tau * total;
            let mut cum = 0.0;
            let mut want = 0.0;
            let mut before: Option<(f64, f64)> = None;
            for &(value, w) in &joint {
                let mid = cum + 0.5 * w;
                want = value;
                if mid >= target {
                    if let Some((a, at)) = before {
                        want = a + (value - a) * (target - at) / (mid - at);
                    }
                    break;
                }
                before = Some((value, mid));
                cum += w;
            }
            let got = midpoint_quantile(&r, &v, target);
            assert!((got - want).abs() < 1e-9, "{n} {tau}: {got} {want}");
        }
    }
    assert_eq!(midpoint_quantile(&[], &[], 0.0), 0.0);
}

/// The share under 0 is the inverse of the held quantile, 0 under every
/// residual and 1 past them all, and passes a residual at 0 without a jump
/// where counting it by its sign jumps by its weight.
#[test]
fn the_held_share_is_the_inverse_of_the_quantile() {
    let mut s = 33;
    for n in 2..50 {
        let r: Vec<f64> = (0..n).map(|_| normal(&mut s)).collect();
        let v: Vec<f64> = (0..n)
            .map(|_| {
                if lcg(&mut s) < 0.2 {
                    0.0
                } else {
                    0.1 + lcg(&mut s)
                }
            })
            .collect();
        let total: f64 = v.iter().sum();
        for tau in [0.1, 0.4, 0.9] {
            let q = midpoint_quantile(&r, &v, tau * total);
            let at_q: Vec<f64> = r.iter().map(|r| r - q).collect();
            let below = weight_below_0(&at_q, &v, total);
            let held = || r.iter().zip(&v).filter(|r| *r.1 > 0.0).map(|r| *r.0);
            let (least, most) = (
                held().fold(f64::MAX, f64::min),
                held().fold(f64::MIN, f64::max),
            );
            if least < q && q < most {
                assert!((below - tau * total).abs() < 1e-9, "{n} {tau}: {below}");
            }
            let shifted = |by: f64| -> Vec<f64> { r.iter().map(|r| r + by).collect() };
            assert_eq!(weight_below_0(&shifted(1.0 - least), &v, total), 0.0);
            assert_eq!(weight_below_0(&shifted(-1.0 - most), &v, total), total);
        }
    }
    let at = |r: f64| weight_below_0(&[-1.0, r, 1.0, r], &[1.0, 2.0, 3.0, 0.0], 6.0);
    assert_eq!(at(0.0), 2.0);
    assert!((at(1e-15) - 2.0).abs() < 1e-14 && (at(-1e-15) - 2.0).abs() < 1e-14);
    // Equal ones are one, at the middle of their weight.
    assert_eq!(
        weight_below_0(&[0.0, 0.0, -1.0], &[1.0, 3.0, 1.0], 5.0),
        3.0
    );
    assert_eq!(weight_below_0(&[], &[], 0.0), 0.0);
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
