//! The block-repair machinery by its own contract, below the model:
//! its pieces one at a time, and a repaired fit against the fit formed in
//! full and against the min-max formula (Barlow et al. 1972, Theorem
//! 1.4.4), which shares no arithmetic with pool-adjacent-violators.
//!
//! Every loop a changed line could turn into a hang runs on a thread with a
//! deadline, so a fault fails a test where it would otherwise hang one.

use super::*;
use std::sync::mpsc;
use std::time::Duration;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

/// Run `f` on its own thread and fail if it has not finished in ten
/// seconds, or if it panics.
fn within_a_deadline(f: impl FnOnce() + Send + 'static) {
    let (tx, rx) = mpsc::channel();
    let h = std::thread::spawn(move || {
        f();
        let _ = tx.send(());
    });
    match rx.recv_timeout(Duration::from_secs(10)) {
        Ok(()) => h.join().unwrap(),
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("a repair did not finish: it loops"),
        Err(mpsc::RecvTimeoutError::Disconnected) => match h.join() {
            Ok(()) => unreachable!("the thread sent nothing and did not panic"),
            Err(e) => std::panic::resume_unwind(e),
        },
    }
}

// ---- Sum ---------------------------------------------------------------

#[test]
fn a_joined_sum_carries_both_sums_compensation() {
    // 1 + 2^-60 and 1 + 2^-61 each round to 1 and keep what they lost; the
    // join adds the sums and both losses.
    let (a, b) = (2f64.powi(-60), 2f64.powi(-61));
    let mut x = Sum::of(1.0);
    x.add(a);
    let mut y = Sum::of(1.0);
    y.add(b);
    assert_eq!((x.sum, x.lost), (1.0, a));
    assert_eq!((y.sum, y.lost), (1.0, b));
    x.join(y);
    assert_eq!(x.sum, 2.0);
    assert_eq!(x.lost, a + b);
    // The total is the sum with the loss: a term of its own bits when alone.
    assert_eq!(Sum::of(0.1).total(), 0.1);
    // And the compensation is what keeps a long sum exact: a thousand
    // halves of the last place beside 1, then 1 taken away.
    let mut z = Sum::of(1.0);
    for _ in 0..1000 {
        z.add(2f64.powi(-53));
    }
    z.add(-1.0);
    assert_eq!(z.total(), 1000.0 * 2f64.powi(-53));
}

// ---- Rows --------------------------------------------------------------

#[test]
fn a_point_is_a_row_or_a_run_of_rows_of_equal_x() {
    within_a_deadline(|| {
        // Rows at x = 0 (two), 1 (one), 2 (three).
        let x = [0.0, 0.0, 1.0, 2.0, 2.0, 2.0];
        let w = [0.5, 2.0, 3.0, 1.5, 4.0, 0.25];
        let y = [1.0, 3.0, -2.0, 5.0, 7.0, 11.0];
        let rows = Rows {
            x: &x,
            w: &w,
            v: &y,
            windowed: true,
        };
        // Pooled from 0 in the rows' order: `W = 0 + w1 + w2 ..`, `S = 0 + y1
        // w1 + y2 w2 ..`.
        assert_eq!(
            rows.point(0),
            (2, 0.0 + 0.5 + 2.0, 0.0 + 1.0 * 0.5 + 3.0 * 2.0)
        );
        assert_eq!(rows.point(1), (2, 2.0, 3.0 * 2.0));
        assert_eq!(rows.point(2), (3, 3.0, -2.0 * 3.0));
        assert_eq!(
            rows.point(3),
            (6, 1.5 + 4.0 + 0.25, 5.0 * 1.5 + 7.0 * 4.0 + 11.0 * 0.25)
        );
        assert_eq!(rows.point(5), (6, 0.25, 11.0 * 0.25));
        // Unwindowed, a row is a point: its weight and its sum as kept.
        let s = [1.0, 6.0, -6.0, 7.5, 28.0, 2.75];
        let flat = Rows {
            x: &x,
            w: &w,
            v: &s,
            windowed: false,
        };
        for i in 0..6 {
            assert_eq!(flat.point(i), (i + 1, w[i], s[i]));
        }
    });
}

#[test]
fn the_rows_of_a_point_are_found_from_any_one_of_them() {
    within_a_deadline(|| {
        let x = [0.0, 0.0, 1.0, 2.0, 2.0, 2.0];
        let ones = [1.0; 6];
        let rows = Rows {
            x: &x,
            w: &ones,
            v: &ones,
            windowed: true,
        };
        let want = [(0, 2), (0, 2), (2, 3), (3, 6), (3, 6), (3, 6)];
        for (i, &p) in want.iter().enumerate() {
            assert_eq!(rows.point_of(i), p, "row {i}");
        }
        let flat = Rows {
            windowed: false,
            ..rows
        };
        for i in 0..6 {
            assert_eq!(flat.point_of(i), (i, i + 1));
        }
    });
}

#[test]
fn the_points_of_a_range_are_each_one_weight_and_sum_in_order() {
    within_a_deadline(|| {
        let x = [0.0, 0.0, 1.0, 2.0, 2.0, 2.0];
        let w = [0.5, 2.0, 3.0, 1.5, 4.0, 0.25];
        let y = [1.0, 3.0, -2.0, 5.0, 7.0, 11.0];
        let rows = Rows {
            x: &x,
            w: &w,
            v: &y,
            windowed: true,
        };
        let all: Vec<(f64, f64)> = rows.points(0, 6).collect();
        assert_eq!(
            all,
            vec![
                (2.5, 6.5),
                (3.0, -6.0),
                (5.75, 5.0 * 1.5 + 7.0 * 4.0 + 11.0 * 0.25)
            ]
        );
        // A sub-range: the points whose first row is in it.
        let mid: Vec<(f64, f64)> = rows.points(2, 3).collect();
        assert_eq!(mid, vec![(3.0, -6.0)]);
        assert_eq!(rows.points(3, 3).count(), 0, "an empty range");
        assert_eq!(rows.points(0, 2).count(), 1);
        // The sums of a range are those points' sums, here exactly.
        assert_eq!(rows.sums(0, 6), (11.25, 38.75));
        assert_eq!(rows.sums(2, 6), (8.75, 32.25));
    });
}

fn flat<'a>(w: &'a [f64], s: &'a [f64], x: &'a [f64]) -> Rows<'a> {
    Rows {
        x,
        w,
        v: s,
        windowed: false,
    }
}

#[test]
fn two_blocks_are_out_of_order_by_their_exact_means_where_their_values_are_within_a_rounding() {
    within_a_deadline(|| {
        // Two points, one block each: weights 1, sums `l` and `r`. The
        // running values handed are `lv` and `rv`.
        let x = [0.0, 1.0];
        let w = [1.0, 1.0];
        let at = |l: f64, r: f64, lv: f64, rv: f64, inc: bool| {
            let s = [l, r];
            flat(&w, &s, &x).out_of_order(lv, rv, (0, 1), (1, 2), inc)
        };
        let up = 1e6 + 1e6 * f64::EPSILON; // the next double above 1e6
        assert!(up > 1e6 && up < 1e6 + 3e-10);
        // Equal means merge, either direction (`>=` and `<=`).
        for inc in [true, false] {
            assert!(at(3.0, 3.0, 3.0, 3.0, inc), "equal, increasing {inc}");
            assert!(at(1e6, 1e6, up, 1e6, inc), "equal means, values apart");
        }
        // The values say left above right, the exact means say left below.
        assert!(!at(1e6, up, up, 1e6, true), "increasing: in order");
        assert!(at(1e6, up, up, 1e6, false), "decreasing: out of order");
        // The reverse.
        assert!(at(up, 1e6, 1e6, up, true), "increasing: out of order");
        assert!(!at(up, 1e6, 1e6, up, false), "decreasing: in order");
        // Values further apart than a rounding are taken as they are, whatever
        // the points hold: the running sums are within a rounding of the exact
        // ones, so the exact sums are not formed (a handed value that no
        // points support is the way to see which was read).
        assert!(at(1.0, 2.0, 5.0, 1.0, true));
        assert!(!at(2.0, 1.0, 1.0, 5.0, true));
        assert!(!at(1.0, 2.0, 5.0, 1.0, false));
        assert!(at(2.0, 1.0, 1.0, 5.0, false));
        // Values that agree with their points: either side of the tie.
        assert!(at(5.0, 1.0, 5.0, 1.0, true) && !at(1.0, 5.0, 1.0, 5.0, true));
        assert!(!at(5.0, 1.0, 5.0, 1.0, false) && at(1.0, 5.0, 1.0, 5.0, false));
    });
}

#[test]
fn the_ranges_a_decision_reads_are_the_points_of_each_side() {
    within_a_deadline(|| {
        // Three points; the decision is between the first two points as one
        // side (rows 0..2) and the third (rows 2..3): the exact means are
        // (1 + 3) / (1 + 1) = 2 and 2 / 1 = 2, equal, so out of order.
        let x = [0.0, 1.0, 2.0];
        let (w, s) = ([1.0, 1.0, 1.0], [1.0, 3.0, 2.0]);
        let rows = flat(&w, &s, &x);
        assert!(rows.out_of_order(2.0 + 1e-15, 2.0, (0, 2), (2, 3), true));
        // A third point of 2 + 2^-51: left below right by the exact sums.
        let s = [1.0, 3.0, 2.0 + 2f64.powi(-51)];
        let rows = flat(&w, &s, &x);
        assert!(!rows.out_of_order(2.0, 2.0 + 2f64.powi(-51), (0, 2), (2, 3), true));
        assert!(rows.out_of_order(2.0, 2.0 + 2f64.powi(-51), (0, 2), (2, 3), false));
    });
}

// ---- Blocks against the fit formed in full and the min-max formula -----

/// Rows held as `Isotonic` holds them, and the blocks repaired beside them.
struct Held {
    x: Vec<f64>,
    w: Vec<f64>,
    v: Vec<f64>,
    windowed: bool,
    increasing: bool,
    blocks: Blocks,
    stack: Vec<Piece>,
}

impl Held {
    fn new(windowed: bool, increasing: bool) -> Self {
        Self {
            x: vec![],
            w: vec![],
            v: vec![],
            windowed,
            increasing,
            blocks: Blocks::default(),
            stack: vec![],
        }
    }

    /// A row at `x`: in the point's place without a window (no row there
    /// yet), after the rows of equal `(x, v)` under one.
    fn insert(&mut self, x: f64, w: f64, v: f64) {
        let i = if self.windowed {
            (0..self.x.len())
                .take_while(|&i| (self.x[i], self.v[i]) <= (x, v))
                .count()
        } else {
            self.x.partition_point(|p| *p < x)
        };
        self.x.insert(i, x);
        self.w.insert(i, w);
        self.v.insert(i, v);
        let rows = Rows {
            x: &self.x,
            w: &self.w,
            v: &self.v,
            windowed: self.windowed,
        };
        self.blocks
            .inserted(&rows, self.increasing, i, &mut self.stack);
    }

    fn remove(&mut self, i: usize) {
        self.x.remove(i);
        self.w.remove(i);
        self.v.remove(i);
        let rows = Rows {
            x: &self.x,
            w: &self.w,
            v: &self.v,
            windowed: self.windowed,
        };
        self.blocks
            .removed(&rows, self.increasing, i, &mut self.stack);
    }

    /// Row `i`'s weight and sum changed (a point's, without a window).
    fn change(&mut self, i: usize, dw: f64, ds: f64) {
        self.w[i] += dw;
        self.v[i] += ds;
        let rows = Rows {
            x: &self.x,
            w: &self.w,
            v: &self.v,
            windowed: self.windowed,
        };
        self.blocks
            .changed(&rows, self.increasing, i, &mut self.stack);
    }

    /// The points: each distinct `x`'s weight and sum, pooled from 0 in the
    /// rows' order.
    fn points(&self) -> Vec<(f64, f64, f64)> {
        let mut out: Vec<(f64, f64, f64)> = vec![];
        for i in 0..self.x.len() {
            let (w, s) = if self.windowed {
                (self.w[i], self.v[i] * self.w[i])
            } else {
                (self.w[i], self.v[i])
            };
            match out.last_mut() {
                Some(p) if p.0 == self.x[i] => {
                    p.1 += w;
                    p.2 += s;
                }
                _ => out.push((self.x[i], 0.0 + w, 0.0 + s)),
            }
        }
        out
    }

    /// The min-max formula at each point.
    fn minmax(&self) -> Vec<f64> {
        let p = self.points();
        let sign = if self.increasing { 1.0 } else { -1.0 };
        let mean = |i: usize, k: usize| {
            let (w, s) = p[i..=k]
                .iter()
                .fold((0.0, 0.0), |a, q| (a.0 + q.1, a.1 + sign * q.2));
            s / w
        };
        (0..p.len())
            .map(|j| {
                sign * (0..=j)
                    .map(|i| {
                        (j..p.len())
                            .map(|k| mean(i, k))
                            .fold(f64::INFINITY, f64::min)
                    })
                    .fold(f64::NEG_INFINITY, f64::max)
            })
            .collect()
    }

    fn check(&self, at: &str) {
        let rows = Rows {
            x: &self.x,
            w: &self.w,
            v: &self.v,
            windowed: self.windowed,
        };
        let mut fresh = Blocks::default();
        fresh.rebuild(&rows, self.increasing, &mut vec![]);
        assert_eq!(self.blocks, fresh, "{at}: not the fit formed in full");
        assert!(self.stack.is_empty(), "{at}: scratch left behind");
        let (fx, fy) = self
            .blocks
            .points(&self.x, f64::NEG_INFINITY, f64::INFINITY);
        let p = self.points();
        assert_eq!(fx, p.iter().map(|q| q.0).collect::<Vec<_>>(), "{at}");
        let want = self.minmax();
        for (j, (a, b)) in fy.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-12 * (1.0 + b.abs()),
                "{at}: point {j}: {a} against {b}"
            );
        }
        // The values are monotone, and the blocks' values strictly so.
        let dir = if self.increasing { 1.0 } else { -1.0 };
        assert!(fy.windows(2).all(|q| dir * (q[1] - q[0]) >= 0.0), "{at}");
        let vals: Vec<f64> = (0..self.blocks.start.len())
            .map(|k| self.blocks.value(k, f64::NEG_INFINITY, f64::INFINITY))
            .collect();
        assert!(vals.windows(2).all(|q| dir * (q[1] - q[0]) > 0.0), "{at}");
        // The read agrees with the numpy-style read over the points.
        if !fx.is_empty() {
            let (a, b) = (fx[0], fx[fx.len() - 1]);
            for oob in [OutOfBounds::Nan, OutOfBounds::Clip] {
                for t in 0..9 {
                    let x = a - 0.3 + (b - a + 0.6) * f64::from(t) / 8.0;
                    let got = self
                        .blocks
                        .read(&self.x, x, oob, f64::NEG_INFINITY, f64::INFINITY);
                    let want = super::super::fit::interp(&fx, &fy, x, oob);
                    assert!(
                        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                        "{at}: read at {x}: {got} against {want}"
                    );
                }
            }
        }
    }
}

/// A random walk of edits to a [`Held`], each checked.
fn walk(windowed: bool, increasing: bool, lattice: bool, seed: u64, steps: usize) {
    let mut s = seed;
    let mut h = Held::new(windowed, increasing);
    for step in 0..steps {
        let u = lcg(&mut s);
        let n = h.x.len();
        let xv = f64::from((lcg(&mut s) * 9.0) as u8) * 0.5;
        let (w, y) = if lattice {
            (
                1.0 + f64::from((lcg(&mut s) * 2.0) as u8),
                f64::from((lcg(&mut s) * 4.0) as u8),
            )
        } else {
            (0.25 + lcg(&mut s), 0.4 * xv + lcg(&mut s) - 0.5)
        };
        let at = format!("windowed {windowed}, increasing {increasing}, step {step}");
        if n >= 10 || (n > 2 && u < 0.3) {
            h.remove((lcg(&mut s) * n as f64) as usize);
        } else if windowed {
            h.insert(xv, w, y);
        } else if let Some(i) = h.x.iter().position(|&p| p == xv) {
            h.change(i, w, y * w);
        } else {
            h.insert(xv, w, y * w);
        }
        h.check(&at);
    }
}

#[test]
fn a_repaired_fit_is_the_exact_fit_after_every_edit() {
    within_a_deadline(|| {
        for windowed in [false, true] {
            for increasing in [true, false] {
                for lattice in [false, true] {
                    let seed = 7 + u64::from(windowed) * 3 + u64::from(increasing) * 5;
                    walk(windowed, increasing, lattice, seed, 400);
                }
            }
        }
    });
}

#[test]
fn a_changed_point_merges_with_the_blocks_to_its_right_and_to_its_left() {
    within_a_deadline(|| {
        // Four points, values 1, 2, 3, 4: a block each.
        let build = || {
            let mut h = Held::new(false, true);
            for (i, s) in [1.0, 2.0, 3.0, 4.0].into_iter().enumerate() {
                h.insert(i as f64, 1.0, s);
            }
            h.check("built");
            assert_eq!(h.blocks.start, vec![0, 1, 2, 3]);
            h
        };
        // Point 1 rises to 10: it takes the two to its right (10, 3, 4 pool
        // to 17 / 3 = 5.67).
        let mut h = build();
        h.change(1, 0.0, 8.0);
        h.check("rose");
        assert_eq!(h.blocks.start, vec![0, 1]);
        assert_eq!(h.blocks.w, vec![1.0, 3.0]);
        assert_eq!(h.blocks.s, vec![1.0, 17.0]);
        // Point 2 falls to -5: it takes the two to its left (1, 2, -5 pool
        // to -2 / 3).
        let mut h = build();
        h.change(2, 0.0, -8.0);
        h.check("fell");
        assert_eq!(h.blocks.start, vec![0, 3]);
        assert_eq!(h.blocks.w, vec![3.0, 1.0]);
        assert_eq!(h.blocks.s, vec![-2.0, 4.0]);
        // Both: a point that falls past the left blocks and a right
        // neighbour that rose past it.
        let mut h = build();
        h.change(3, 0.0, 20.0);
        h.change(1, 0.0, -9.0);
        h.check("both");
    });
}
