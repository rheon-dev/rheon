//! [`super::Scaler`] against the weighted moments of the rows themselves:
//! every row is kept with its own weight, decayed as the history is, and the
//! mean, spread, count of rows and scale switches are taken from that list.

// The loops index several per-feature lists at once, by the feature's number.
#![allow(clippy::needless_range_loop)]

use super::*;
use crate::fm::tests::{close, lcg};

/// One learned row, as its weight stands now.
struct Kept {
    x: Vec<f64>,
    w: f64,
    /// What it counts for in the rows: 1, or its age where it came late.
    count: f64,
    /// Its weight in units of one row's, when it came in.
    omega: f64,
}

struct Rows {
    centred: bool,
    rows: Vec<Kept>,
    /// The centre and the variance at which each scale was last known.
    center: Vec<f64>,
    known: Vec<f64>,
}

impl Rows {
    fn new(p: usize, centred: bool) -> Self {
        Self {
            centred,
            rows: Vec::new(),
            center: vec![0.0; p],
            known: vec![0.0; p],
        }
    }

    fn total(&self) -> f64 {
        self.rows.iter().map(|r| r.w).sum()
    }

    fn count(&self) -> f64 {
        self.rows.iter().map(|r| r.count).sum()
    }

    fn kish(&self) -> f64 {
        let sum: f64 = self.rows.iter().map(|r| r.omega).sum();
        sum * sum / self.rows.iter().map(|r| r.omega * r.omega).sum::<f64>()
    }

    /// The history's weight into the next row, and one row's weight.
    fn held(&self, lam: f64) -> (f64, f64) {
        let (w, n) = (self.total(), self.count());
        let one = if n > 0.0 { w / n } else { 1.0 };
        ((lam * w).max(one.min(w)), one)
    }

    fn age(&mut self, lam: f64) {
        let (held, _) = self.held(lam);
        let w = self.total();
        let keep = if w > 0.0 { held / w } else { 0.0 };
        for r in &mut self.rows {
            r.w *= keep;
            r.count *= keep;
            r.omega *= keep;
        }
    }

    /// Feature `i`'s mean, the first value taken out so that a constant
    /// column has no rounding in it.
    fn mean(&self, i: usize) -> f64 {
        if !self.centred {
            return 0.0;
        }
        let first = self.rows[0].x[i];
        let sum: f64 = self.rows.iter().map(|r| r.w * (r.x[i] - first)).sum();
        first + sum / self.total()
    }

    fn var(&self, i: usize) -> f64 {
        let m = self.mean(i);
        self.rows
            .iter()
            .map(|r| r.w * (r.x[i] - m).powi(2))
            .sum::<f64>()
            / self.total()
    }

    /// Each row's distance from the mean with it in (the mean of the rows up
    /// to it), averaged by weight.
    fn mad(&self, i: usize) -> f64 {
        let first = self.rows[0].x[i];
        let (mut all, mut sum, mut out) = (0.0, 0.0, 0.0);
        for r in &self.rows {
            all += r.w;
            sum += r.w * (r.x[i] - first);
            let m = if self.centred { first + sum / all } else { 0.0 };
            out += r.w * (r.x[i] - m).abs();
        }
        out / all
    }

    /// Learn `x`, and what the coordinates then do: each centre's move where
    /// the scale was known, and each scale's factor where it switched.
    fn learn(
        &mut self,
        x: &[f64],
        lam: f64,
        w: f64,
        late: Option<f64>,
    ) -> (Vec<f64>, Vec<(usize, f64)>) {
        if self.rows.is_empty() && self.centred {
            self.center = x.to_vec();
        }
        self.age(lam);
        self.rows.push(Kept {
            x: x.to_vec(),
            w,
            count: late.unwrap_or(1.0),
            omega: 0.0,
        });
        let one = self.total() / self.count();
        self.rows.last_mut().unwrap().omega = w / one;
        let kish = self.kish();
        let (mut shift, mut rescaled) = (vec![0.0; x.len()], Vec::new());
        for i in 0..x.len() {
            let (var, mad) = (self.var(i), self.mad(i));
            let bears = kish * mad * mad;
            // Known: rows · mad² / var at least 1/0.3², and lost under a
            // quarter of it with the spread fallen.
            let knows = bears >= var / 0.09 && var >= 1e-200;
            let lost = bears < var / 0.36 && var < self.known[i] || var < 1e-200;
            let was = self.known[i] > 0.0;
            let off = self.centred && (self.mean(i) - self.center[i]).powi(2) > 0.01 * var;
            let mut to_mean = off;
            if was && lost {
                self.known[i] = 0.0;
                rescaled.push((i, if var > 0.0 { var.sqrt() } else { 1.0 }));
                to_mean = true;
            } else if was && knows {
                self.known[i] = var;
            } else if !was && knows {
                self.known[i] = var;
                rescaled.push((i, 1.0 / var.sqrt()));
                to_mean = true;
            }
            if to_mean && self.centred {
                let mean = self.mean(i);
                if was {
                    shift[i] = mean - self.center[i];
                }
                self.center[i] = mean;
            }
        }
        (shift, rescaled)
    }

    /// What a row is read as, by the rows so far and itself at one row's
    /// weight: `(d, a, ac, u2, r, far)`.
    #[allow(clippy::type_complexity)]
    fn read(&self, x: &[f64], lam: f64) -> ([Vec<f64>; 5], bool) {
        let p = x.len();
        let mut out: [Vec<f64>; 5] = std::array::from_fn(|_| vec![0.0; p]);
        let (held, one) = self.held(lam);
        let total = self.total();
        let mut far = false;
        for i in 0..p {
            let (mean, var_h) = match (self.rows.is_empty(), self.centred) {
                (true, true) => (x[i], 0.0),
                (true, false) => (0.0, 0.0),
                _ => (self.mean(i), self.var(i)),
            };
            let d = x[i] - mean;
            let new = one / (held + one);
            far |= new * d * d > var_h;
            // The history's weights scaled to `held`, and the row at `one`.
            let after = if self.centred {
                mean + one * (x[i] - mean) / (held + one)
            } else {
                0.0
            };
            let mut sq = one * (x[i] - after).powi(2);
            if total > 0.0 {
                sq += self
                    .rows
                    .iter()
                    .map(|r| r.w * held / total * (r.x[i] - after).powi(2))
                    .sum::<f64>();
            }
            let var = sq / (held + one);
            let ac = x[i] - after;
            let (a, ac, u2, r) = if self.known[i] > 0.0 {
                let c = if self.centred { self.center[i] } else { 0.0 };
                (x[i] - c, ac, var, if var > 0.0 { ac / var } else { 0.0 })
            } else {
                let z = if var > 0.0 { ac / var.sqrt() } else { 0.0 };
                (z, z, 1.0, z)
            };
            for (v, got) in out.iter_mut().zip([d, a, ac, u2, r]) {
                v[i] = got;
            }
        }
        (out, far)
    }
}

/// Features of every kind the rules tell apart: at 0, at a level far from 0,
/// a rare column of two values, one constant until row 200, one whose spread
/// falls a hundredfold at row 250, and one below the least variance.
///
/// The constant is 3 with an intercept and 0 without: without one, a constant
/// 3 has a mean square of 9 on every row, and whether that "has fallen" since
/// the scale was known would be decided by the last bit of two sums.
fn feature_row(s: &mut u64, t: usize, centred: bool) -> Vec<f64> {
    let spread = if t < 250 { 10.0 } else { 0.01 };
    let level = if centred { 3.0 } else { 0.0 };
    vec![
        lcg(s),
        1e6 + lcg(s),
        if lcg(s) > 0.6 { 1.0 } else { 0.0 },
        level + if t < 200 { 0.0 } else { lcg(s) },
        spread * lcg(s),
        1e-101 * lcg(s),
    ]
}

/// Every row's reading, moments, scale switches and centre moves, against
/// the rows kept in full: weights of 0.25 to 4, gaps that leave under one
/// row's weight, rows of weight 0 and rows learned late, with and without an
/// intercept.
#[test]
fn the_scale_is_the_weighted_moments_of_the_rows() {
    for centred in [true, false] {
        for seed in 1..4u64 {
            let p = 6;
            let mut s = seed;
            let mut scaler = Scaler::new(p, centred);
            let mut rows = Rows::new(p, centred);
            let (mut row, mut moves) = (Row::default(), Moves::default());
            let (mut gains, mut losses, mut shifts) = (0, 0, 0);
            for t in 0..420 {
                let x = feature_row(&mut s, t, centred);
                let w = [1.0, 0.25, 4.0, 1.0, 1.0][t % 5];
                let lam = if t % 57 == 56 {
                    1e-3
                } else {
                    0.5f64.powf(1.0 / 30.0)
                };
                let late = (t % 23 == 7).then_some(0.7);
                let what = format!("centred {centred}, seed {seed}, row {t}");
                if t % 13 == 12 {
                    scaler.age(lam);
                    rows.age(lam);
                    continue;
                }
                scaler.read(&x, lam, &mut row);
                let (want, far) = rows.read(&x, lam);
                let got = [&row.d, &row.a, &row.ac, &row.u2, &row.r];
                for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                    for i in 0..p {
                        // Rounding of the value's own size: a level of 1e6,
                        // or a feature of 1e-101.
                        let slack = [1e-12, 1e-8, 1e-12, 1e-12, 1e-12, 1e-112][i];
                        assert!(
                            (g[i] - w[i]).abs() <= slack + 1e-9 * w[i].abs(),
                            "{what}: part {k}, feature {i}: {} vs {}",
                            g[i],
                            w[i]
                        );
                    }
                }
                assert_eq!(row.far, far, "{what}: far");
                scaler.learn(&x, &row, lam, w, late, None, &mut moves);
                let (shift, rescaled) = rows.learn(&x, lam, w, late);
                close(scaler.weight, rows.total(), 1e-12, &what);
                close(scaler.rows, rows.count(), 1e-12, &what);
                let kish = scaler.sum * scaler.sum / scaler.sum_sq;
                close(kish, rows.kish(), 1e-11, &what);
                for i in 0..p {
                    let (var, mad) = (rows.var(i), rows.mad(i));
                    let tol = if i == 1 { 1e-8 } else { 1e-9 };
                    assert!(
                        (scaler.var[i] - var).abs() <= tol * var,
                        "{what}: var {i}: {} vs {var}",
                        scaler.var[i]
                    );
                    assert!(
                        (scaler.mad[i] - mad).abs() <= tol * mad,
                        "{what}: mad {i}: {} vs {mad}",
                        scaler.mad[i]
                    );
                    assert_eq!(scaler.is_known(i), rows.known[i] > 0.0, "{what}: known {i}");
                    assert!((scaler.known[i] - rows.known[i]).abs() <= tol * rows.known[i]);
                    assert_eq!(scaler.sd(i), scaler.var[i].sqrt());
                    if centred {
                        let mean = scaler.center[i] + scaler.offset[i];
                        let slack = tol * var.sqrt() + 1e-15 * rows.mean(i).abs() + 1e-115;
                        assert!(
                            (mean - rows.mean(i)).abs() <= slack,
                            "{what}: mean {i}: {mean} vs {}",
                            rows.mean(i)
                        );
                        assert!(
                            (scaler.center[i] - rows.center[i]).abs() <= slack,
                            "{what}: centre {i}: {} vs {}",
                            scaler.center[i],
                            rows.center[i]
                        );
                    }
                }
                let moved = shift.iter().any(|&v| v != 0.0);
                assert_eq!(moves.shifted, moved, "{what}: shifted");
                if moved {
                    shifts += 1;
                    for i in 0..p {
                        close(moves.shift[i], shift[i], 1e-7, &what);
                    }
                }
                assert_eq!(
                    moves.rescaled.len(),
                    rescaled.len(),
                    "{what}: {:?}",
                    moves.rescaled
                );
                for (&(i, by), &(j, want)) in moves.rescaled.iter().zip(&rescaled) {
                    assert_eq!(i, j, "{what}");
                    close(by / want, 1.0, 1e-8, &what);
                    if rows.known[j] > 0.0 {
                        gains += 1;
                    } else {
                        losses += 1;
                    }
                }
                assert!(scaler.fits(p, centred) && scaler.is_valid(), "{what}");
                assert!(!scaler.runs(), "{what}");
            }
            // Each rule has been met, or the comparison proves less.
            assert!(
                gains > 0 && losses > 0,
                "{centred} {seed}: {gains} {losses}"
            );
            assert_eq!(shifts > 0, centred, "{centred} {seed}: {shifts}");
        }
    }
}

/// A first row without an intercept is one value over its own spread, and
/// past any bound on a spread of 0; with one it is no distance from its own
/// mean.
#[test]
fn a_first_row_is_read_against_nothing_but_itself() {
    let mut row = Row::default();
    Scaler::new(3, false).read(&[2.0, -5.0, 0.0], 0.9, &mut row);
    assert_eq!(row.a, [1.0, -1.0, 0.0]);
    assert_eq!(row.u2, [1.0; 3]);
    assert!(row.far);
    Scaler::new(3, true).read(&[2.0, -5.0, 0.0], 0.9, &mut row);
    assert_eq!(row.a, [0.0; 3]);
    assert_eq!(row.d, [0.0; 3]);
    assert!(!row.far);
}

/// A scaler of `p` features has one of each moment a feature, and one of
/// each centre with an intercept alone; [`Scaler::fits`] holds every one of
/// those lengths and the run's.
#[test]
fn a_scaler_fits_its_own_shape_and_no_other() {
    for centred in [true, false] {
        let fresh = Scaler::new(3, centred);
        assert!(fresh.fits(3, centred) && !fresh.fits(2, centred) && !fresh.fits(4, centred));
        assert_eq!(fresh.centred(), centred);
        assert!(!fresh.fits(3, !centred), "{centred}");
        let c = if centred { 3 } else { 0 };
        assert_eq!(
            [&fresh.center, &fresh.offset].map(Vec::len),
            [c, c],
            "{centred}"
        );
        type Of = fn(&mut Scaler) -> &mut Vec<f64>;
        let lists: [(&str, Of); 5] = [
            ("var", |s| &mut s.var),
            ("mad", |s| &mut s.mad),
            ("known", |s| &mut s.known),
            ("center", |s| &mut s.center),
            ("offset", |s| &mut s.offset),
        ];
        for (name, list) in lists {
            let mut s = fresh.clone();
            list(&mut s).push(0.0);
            assert!(!s.fits(3, centred), "{centred}: {name} too long");
        }
        let mut s = fresh.clone();
        s.run = vec![0.0; 3];
        assert!(s.fits(3, centred) && s.runs(), "{centred}: a run");
        s.run = vec![0.0; 2];
        assert!(!s.fits(3, centred), "{centred}: a short run");
        assert!(!fresh.runs());
    }
}

/// [`Scaler::is_valid`] refuses a value no stream writes, one field at a
/// time: centres and offsets must be finite, the rest finite and at least 0,
/// and a weight goes with a count of rows.
#[test]
fn a_scaler_no_stream_writes_is_refused() {
    let learned = || {
        let mut s = Scaler::new(2, true);
        let (mut row, mut moves) = (Row::default(), Moves::default());
        for x in [[1.0, 2.0], [3.0, -1.0], [0.5, 4.0]] {
            s.read(&x, 0.9, &mut row);
            s.learn(&x, &row, 0.9, 1.0, None, None, &mut moves);
        }
        s.run = vec![1.0, 0.0];
        s
    };
    assert!(Scaler::new(2, true).is_valid(), "a fresh one");
    assert!(learned().is_valid());
    type Set = fn(&mut Scaler, f64);
    let finite: [(&str, Set); 2] = [
        ("center", |s, v| s.center[1] = v),
        ("offset", |s, v| s.offset[1] = v),
    ];
    for (name, set) in finite {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut s = learned();
            set(&mut s, bad);
            assert!(!s.is_valid(), "{name} = {bad}");
        }
        let mut s = learned();
        set(&mut s, -7.0);
        assert!(s.is_valid(), "{name} below 0 is a place");
    }
    let at_least_0: [(&str, Set); 8] = [
        ("var", |s, v| s.var[1] = v),
        ("mad", |s, v| s.mad[1] = v),
        ("known", |s, v| s.known[1] = v),
        ("run", |s, v| s.run[1] = v),
        ("weight", |s, v| s.weight = v),
        ("rows", |s, v| s.rows = v),
        ("sum", |s, v| s.sum = v),
        ("sum_sq", |s, v| s.sum_sq = v),
    ];
    for (name, set) in at_least_0 {
        for bad in [f64::NAN, f64::INFINITY, -1.0] {
            let mut s = learned();
            set(&mut s, bad);
            assert!(!s.is_valid(), "{name} = {bad}");
        }
    }
    for (weight, rows, ok) in [
        (0.0, 0.0, true),
        (2.0, 1.0, true),
        (0.0, 1.0, false),
        (1.0, 0.0, false),
    ] {
        let mut s = learned();
        (s.weight, s.rows) = (weight, rows);
        assert_eq!(s.is_valid(), ok, "weight {weight}, rows {rows}");
    }
}

/// The two ties of a run, in numbers a double holds: a row's share of 1/2,
/// so `ν (x − m)²` is half a square. At the bar the row is the feature's new
/// level and ends the run; one double past it, it is held back. A square
/// equal to the variance is not past a bound at all.
#[test]
fn a_run_ends_at_its_bar_and_is_held_past_it() {
    let past = |v: f64| f64::from_bits(v.to_bits() + 1);
    let bound = |var: f64, run: Vec<f64>, x: f64| {
        let mut s = Scaler::new(1, false);
        (s.var, s.mad, s.known) = (vec![var], vec![var.sqrt()], vec![var]);
        (s.weight, s.rows, s.sum, s.sum_sq) = (1.0, 1.0, 100.0, 100.0);
        s.run = run;
        let (mut row, mut held) = (Row::default(), Held::default());
        s.read(&[x], 1.0, &mut row);
        let any = s.bound(&[x], 1.0, 1.0, f64::INFINITY, &mut row, &mut held);
        (any, s.run, held)
    };
    let (any, run, held) = bound(1.0, vec![2.0], 2.0);
    assert!(!any && run.is_empty(), "at the bar: {run:?} {held:?}");
    let (any, run, held) = bound(1.0, vec![2.0], past(2.0));
    assert!(
        any && held.rest.len() == 1 && held.first.is_empty(),
        "{held:?}"
    );
    assert_eq!(run, [4.0], "the next is held to twice the bar");
    let (any, run, held) = bound(2.0, Vec::new(), 2.0);
    assert!(!any && run.is_empty(), "at the variance: {held:?}");
    let (any, run, held) = bound(2.0, Vec::new(), past(2.0));
    assert!(
        any && held.first.len() == 1 && held.rest.is_empty(),
        "{held:?}"
    );
    assert_eq!(run, [4.0]);
}

/// A row past a feature's bound leaves `rows · mad² / var` as it was, the
/// value being the bound's and no evidence of the spread, and the scale known
/// at the variance that value is in, in any unit.
#[test]
fn a_row_past_a_bound_says_nothing_of_how_well_the_spread_is_known() {
    for unit in [1e-3, 1.0, 1e3] {
        let mut s = 3;
        let mut scaler = Scaler::new(2, true);
        let (mut row, mut moves) = (Row::default(), Moves::default());
        for _ in 0..80 {
            let x = [unit * lcg(&mut s), lcg(&mut s)];
            scaler.read(&x, 0.97, &mut row);
            scaler.learn(&x, &row, 0.97, 1.0, None, None, &mut moves);
        }
        let bears = |s: &Scaler| s.sum * s.sum / s.sum_sq * s.mad[0] * s.mad[0] / s.var[0];
        let (before, var) = (bears(&scaler), scaler.var[0]);
        assert!(
            scaler.is_known(0) && before >= 1.0 / 0.09,
            "{unit}: {before}"
        );
        let x = [1e3 * unit, 0.2];
        let mut held = Held::default();
        scaler.read(&x, 0.97, &mut row);
        assert!(
            scaler.bound(&x, 0.97, 1.0, f64::INFINITY, &mut row, &mut held),
            "{unit}"
        );
        scaler.learn(&x, &row, 0.97, 1.0, None, Some(&held), &mut moves);
        assert!(
            scaler.var[0] > 1.5 * var && scaler.var[0] < 2.0 * var,
            "{unit}"
        );
        // The mean absolute deviation is at most the standard deviation,
        // which binds for no uniform column.
        assert!(scaler.mad[0] < scaler.var[0].sqrt());
        close(bears(&scaler), before, 1e-12, "bears");
        assert_eq!(scaler.known[0], scaler.var[0], "{unit}");
    }
}

/// A known scale whose spread has gone to 0 is lost, and its coefficient is
/// not multiplied by 0: a row of weight 1e100 on the mean, after rows of
/// weight 1e-100, leaves no spread in a double.
#[test]
fn a_spread_gone_to_nothing_leaves_its_coefficient_as_it_is() {
    let mut s = Scaler::new(1, false);
    let (mut row, mut moves) = (Row::default(), Moves::default());
    for t in 0..60 {
        let x = [if t % 2 == 0 { 1e-80 } else { -1e-80 }];
        s.read(&x, 1.0, &mut row);
        s.learn(&x, &row, 1.0, 1e-100, None, None, &mut moves);
    }
    assert!(s.is_known(0) && s.var[0] > 1e-200);
    s.read(&[0.0], 1.0, &mut row);
    s.learn(&[0.0], &row, 1.0, 1e100, None, None, &mut moves);
    assert_eq!(s.var[0], 0.0);
    assert!(!s.is_known(0));
    assert_eq!(moves.rescaled, [(0, 1.0)]);
}

/// A variance of `(1e-100)²` is the least a scale is known at, and is still
/// known at it: only one under it is lost for its size.
#[test]
fn a_scale_at_the_least_variance_is_not_lost() {
    let under = f64::from_bits(1e-200f64.to_bits() - 1);
    assert!(!lost(1e-190, 1e-200, 1e-200));
    assert!(lost(1e-190, under, 1e-200));
}

/// A heavy row past a bound, 60 rows' weight after 100 of them: the count of
/// rows falls to 12.4 and the value's own place in the mean absolute
/// deviation would leave the scale short of known, but the spread is as well
/// known as before the row, at the most a standard deviation: the scale is
/// known at the variance with the row in it.
#[test]
fn a_heavy_row_past_a_bound_leaves_the_scale_known_at_the_new_variance() {
    let mut s = 3;
    let mut scaler = Scaler::new(1, true);
    let (mut row, mut moves) = (Row::default(), Moves::default());
    for _ in 0..100 {
        let x = [1e3 * lcg(&mut s)];
        scaler.read(&x, 1.0, &mut row);
        scaler.learn(&x, &row, 1.0, 1.0, None, None, &mut moves);
    }
    let var = scaler.var[0];
    assert!(scaler.is_known(0));
    let mut held = Held::default();
    scaler.read(&[1e7], 1.0, &mut row);
    assert!(scaler.bound(&[1e7], 1.0, 60.0, f64::INFINITY, &mut row, &mut held));
    scaler.learn(&[1e7], &row, 1.0, 60.0, None, Some(&held), &mut moves);
    let rows = scaler.sum * scaler.sum / scaler.sum_sq;
    assert!(rows > 1.0 / 0.09 && rows < 13.0, "{rows}");
    assert_eq!(scaler.mad[0], scaler.var[0].sqrt(), "at most the spread");
    assert!(scaler.var[0] > 1.2 * var && scaler.known[0] != var);
    assert_eq!(scaler.known[0], scaler.var[0]);
}

/// A late first row (`age < 1.5e-154`, e.g. `w = 1e-100`, `age = 1e-180`,
/// `own = 1e80`) underflows `size * size` to `0.0`: Kish's count must stay
/// finite (`1.0`) rather than `0.0 / 0.0 = NaN`, and `Fm` must continue
/// cleanly across subsequent normal rows and save/load.
#[test]
fn a_late_first_row_with_underflowing_sum_sq_keeps_finite_state() {
    let mut s = Scaler::new(2, true);
    let (mut row, mut moves) = (Row::default(), Moves::default());
    s.read(&[1.0, 2.0], 1.0, &mut row);
    s.learn(
        &[1.0, 2.0],
        &row,
        1.0,
        1e-100,
        Some(1e-180),
        None,
        &mut moves,
    );
    assert_eq!(s.sum, 1e-180);
    assert_eq!(s.sum_sq, 0.0);
    assert_eq!(s.kish(), 1.0);
    assert!(s.is_valid());
    // Guard against `bound()` / `keep()` reading `0/0 = NaN` if `sum_sq == 0.0`.
    let mut probe = s.clone();
    probe.var = vec![1.0, 1.0];
    probe.mad = vec![1.0, 1.0];
    probe.known = vec![1.0, 1.0];
    let mut held = Held::default();
    probe.read(&[1e6, 2.0], 1.0, &mut row);
    let any = probe.bound(&[1e6, 2.0], 1.0, 1e-100, f64::INFINITY, &mut row, &mut held);
    assert!(!any, "at 1 effective row, borne(1 * mad^2, var) is false");
    // Now feed a normal row (`own = 1e80`) and verify full recovery.
    s.read(&[3.0, 4.0], 1.0, &mut row);
    s.learn(&[3.0, 4.0], &row, 1.0, 1e80, None, None, &mut moves);
    assert!(s.sum_sq > 0.0 && (s.kish() - 1.0).abs() < 1e-12);
    assert!(s.var.iter().all(|v| v.is_finite()));
    assert!(s.mad.iter().all(|v| v.is_finite()));

    // End-to-end `Fm` with a late first row via `hold_row_age`.
    let mut m = crate::Fm::new(crate::FmCfg {
        n_features: 2,
        n_factors: 2,
        decay: crate::Decay::Halflife(1.0),
        ..crate::FmCfg::default()
    })
    .unwrap();
    use crate::OnlineModel;
    m.hold_row_age(1e-180, 600.0);
    let st1 = m.step(&[1.0, 2.0], &[Some(3.0)], 0.0, 1e-100);
    assert!(st1.pred.iter().all(|v| v.is_finite()));
    let st2 = m.step(&[3.0, 4.0], &[Some(5.0)], 1.0, 1e80);
    assert!(st2.n_eff.is_finite() && st2.pred.iter().all(|v| v.is_finite()));
    let back = crate::Fm::restore(&m.state()).unwrap();
    assert_eq!(back, m);
}

/// The span reads a value past its feature's bound at one row's share, and a
/// value at the bound, which is not past it, at the share of the row itself.
/// The history weighs 31.5 rows and the row half of one, so its share is 1/64
/// and the bound of a variance of 1 stands at 8 spreads. With the row in it at
/// that share the variance is `(31.5 (1 + (1/8)²) + 0.5 (8 − 1/8)²) / 32`; at
/// one row's, `(31.5 (1 + (8/32.5)²) + (8 − 8/32.5)²) / 32.5`.
#[test]
fn the_span_reads_a_value_at_the_bound_at_its_own_share() {
    let scaler = |var: f64| Scaler {
        center: vec![0.0],
        offset: vec![0.0],
        var: vec![var],
        mad: vec![0.8],
        known: vec![1.0],
        weight: 31.5,
        rows: 31.5,
        sum: 31.5,
        sum_sq: 31.5,
        passed: 0,
        run: Vec::new(),
    };
    let own = |var: f64| (31.5 * (var + 0.125 * 0.125) + 0.5 * 7.875 * 7.875) / 32.0;
    let whole = |var: f64| {
        let m = 8.0 / 32.5;
        (31.5 * (var + m * m) + (8.0 - m) * (8.0 - m)) / 32.5
    };
    let under = 1.0 - f64::EPSILON;
    for (var, past, want) in [(1.0, false, own(1.0)), (under, true, whole(under))] {
        let mut s = scaler(var);
        let mut row = Row::default();
        s.read(&[8.0], 1.0, &mut row);
        assert_eq!(row.d, [8.0]);
        // Two pairs' parts of the feature, which sum to 1.
        let got = s.span(1.0, 0.5, f64::INFINITY, &row, &[0.25, 0.75]);
        close(
            got,
            want,
            1e-14,
            &format!("the span at a variance of {var}"),
        );
        let mut held = Held::default();
        let any = s.bound(&[8.0], 1.0, 0.5, f64::INFINITY, &mut row, &mut held);
        assert_eq!(any, past, "the bound at a variance of {var}");
    }
}
