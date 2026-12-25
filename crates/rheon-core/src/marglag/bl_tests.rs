//! The moments about a fixed origin, which a windowed spec keeps, against
//! their definition: every sum formed as a weighted sum over the rows.

use super::*;
use crate::{Footprint, SplitMix64};

const P: usize = 3;
const T: usize = 2;
const LAGS: [usize; 3] = [1, 2, 4];

/// One learned row of one target: its weight now, its values, and at each
/// lag the row that far back, where the ring held one.
struct Entry {
    weight: f64,
    x: Vec<f64>,
    y: f64,
    back: Vec<Option<(Vec<f64>, Option<f64>)>>,
}

/// The rows as they were learned, from which every sum is formed.
#[derive(Default)]
struct Rows {
    ring: Vec<(Vec<f64>, Vec<Option<f64>>)>,
    of: [Vec<Entry>; T],
    x0: [Option<f64>; P],
    y0: [Option<f64>; T],
}

impl Rows {
    fn learn(&mut self, x: &[f64], y: &[Option<f64>], mix: [(f64, f64); T]) {
        for (o, &v) in self.x0.iter_mut().zip(x) {
            o.get_or_insert(v);
        }
        for (o, v) in self.y0.iter_mut().zip(y) {
            if o.is_none() {
                *o = *v;
            }
        }
        for t in 0..T {
            let Some(yt) = y[t] else { continue };
            let (a, b) = mix[t];
            for e in &mut self.of[t] {
                e.weight *= a;
            }
            let back = LAGS
                .iter()
                .map(|&lag| {
                    (lag <= self.ring.len()).then(|| {
                        let (xl, yl) = &self.ring[self.ring.len() - lag];
                        (xl.clone(), yl[t])
                    })
                })
                .collect();
            self.of[t].push(Entry {
                weight: b,
                x: x.to_vec(),
                y: yt,
                back,
            });
        }
        self.ring.push((x.to_vec(), y.to_vec()));
    }

    /// `Σ w f` over target `t`'s rows where `f` reads one, given the lagged
    /// row at the `li`-th lag.
    fn sum(
        &self,
        li: usize,
        t: usize,
        f: impl Fn(&Entry, &[f64], Option<f64>) -> Option<f64>,
    ) -> f64 {
        self.of[t]
            .iter()
            .filter_map(|e| {
                let (xl, yl) = e.back[li].as_ref()?;
                Some(e.weight * f(e, xl, *yl)?)
            })
            .sum()
    }

    fn dx(&self, x: &[f64], j: usize) -> f64 {
        x[j] - self.x0[j].expect("a feature")
    }

    fn dy(&self, v: f64, t: usize) -> f64 {
        v - self.y0[t].expect("a target")
    }
}

fn near(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-12 * want.abs().max(1.0),
        "{what}: {got} against {want}"
    );
}

/// A row's features, its targets, and the mix each target learns it with.
type Learned = (Vec<f64>, Vec<Option<f64>>, [(f64, f64); T]);

/// Row `i` of a stream in which each target is absent at times, and the
/// mixes its targets learn it with.
fn row(g: &mut SplitMix64, i: usize) -> Learned {
    let x = (0..P).map(|_| 3.0 + g.uniform()).collect();
    let y = vec![
        (!i.is_multiple_of(5)).then(|| -2.0 + g.uniform()),
        (i % 3 != 1).then(|| 7.0 + g.uniform()),
    ];
    let mix = [0, 1].map(|_| (0.7 + 0.3 * g.uniform(), 0.1 + 0.4 * g.uniform()));
    (x, y, mix)
}

/// Learn one row as the model does: the origin, each present target, then
/// the ring. The running means handed over are wrong on purpose, since a
/// state with an origin takes its own.
fn learn(l: &mut MarginalLags, x: &[f64], y: &[Option<f64>], mix: [(f64, f64); T]) {
    l.fix_origin(x, y);
    let junk = vec![1e3; P];
    for t in 0..T {
        if let Some(yt) = y[t] {
            let (a, b) = mix[t];
            let pm = PairMix {
                mx: &junk,
                mx_lo: &junk,
                my: 1e3,
                my_lo: 1e3,
                a,
                b,
            };
            l.update_target(t, x, yt, pm);
        }
    }
    l.push(x, y);
}

fn windowed(cross: Option<Vec<usize>>) -> MarginalLags {
    MarginalLags::with_origin(P, T, LAGS.to_vec(), cross, false, true).unwrap()
}

/// `ax` `l p t`, four scalars a lag and target, `axy` `p t` a cross lag.
fn matched_len(cross: usize) -> usize {
    LAGS.len() * P * T + 4 * LAGS.len() * T + cross * P * T
}

fn check(l: &MarginalLags, rows: &Rows) {
    let snap = l.moments();
    let o = l.origin().expect("an origin");
    assert_eq!(o.matched.len(), matched_len(l.cross_lags().len()));
    assert!(l.has_shape(P, T, &LAGS, l.cross_lags.as_deref()));
    assert!(snap.matches(l));
    for (j, x0) in rows.x0.iter().enumerate() {
        near(o.x(j), x0.unwrap(), "the origin's x");
    }
    for t in 0..T {
        near(o.y(t), rows.y0[t].unwrap(), "the origin's y");
        let (x0, zeros, y0) = l.origin_means(t).expect("an origin");
        assert_eq!((x0.len(), zeros), (P, &[0.0; P][..]));
        near(x0[1], rows.x0[1].unwrap(), "the origin's means");
        near(y0, rows.y0[t].unwrap(), "the origin's mean");
    }
    for (li, _) in LAGS.iter().enumerate() {
        for t in 0..T {
            let at = |what: &str| format!("{what}, lag {li}, target {t}");
            let cyy = rows.sum(li, t, |e, _, yl| Some(rows.dy(e.y, t) * rows.dy(yl?, t)));
            near(l.cyy(li, t), cyy, &at("cyy"));
            near(snap.cyy(li, t), cyy, &at("snap cyy"));
            let by = rows.sum(li, t, |_, _, yl| Some(rows.dy(yl?, t)));
            near(l.side_y(li, t), by, &at("by"));
            near(snap.by(li, t), by, &at("snap by"));
            let ayx = rows.sum(li, t, |e, _, _| Some(rows.dy(e.y, t)));
            let wx = rows.sum(li, t, |_, _, _| Some(1.0));
            let ay = rows.sum(li, t, |e, _, yl| yl.map(|_| rows.dy(e.y, t)));
            let wy = rows.sum(li, t, |_, _, yl| yl.map(|_| 1.0));
            for (m, what) in [(o.matched(), "live"), (snap.matched(), "snap")] {
                near(m.ayx(li, t), ayx, &at(what));
                near(m.wx(li, t), wx, &at(what));
                near(m.ay(li, t), ay, &at(what));
                near(m.wy(li, t), wy, &at(what));
            }
            for j in 0..P {
                let cxx = rows.sum(li, t, |e, xl, _| Some(rows.dx(&e.x, j) * rows.dx(xl, j)));
                near(l.cxx(li, t, j), cxx, &at("cxx"));
                near(snap.cxx(li, t, j), cxx, &at("snap cxx"));
                let bx = rows.sum(li, t, |_, xl, _| Some(rows.dx(xl, j)));
                near(l.side_x(li, t, j), bx, &at("bx"));
                near(snap.bx(li, t, j), bx, &at("snap bx"));
                let ax = rows.sum(li, t, |e, _, _| Some(rows.dx(&e.x, j)));
                near(o.matched().ax(li, t, j), ax, &at("ax"));
                near(snap.matched().ax(li, t, j), ax, &at("snap ax"));
            }
        }
    }
    for (ci, lag) in l.cross_lags().iter().enumerate() {
        let li = LAGS.iter().position(|v| v == lag).unwrap();
        for t in 0..T {
            for j in 0..P {
                let at = |what: &str| format!("{what}, cross lag {ci}, target {t}, x {j}");
                let cxy = rows.sum(li, t, |e, _, yl| Some(rows.dx(&e.x, j) * rows.dy(yl?, t)));
                near(l.cxy(ci, t, j), cxy, &at("cxy"));
                near(snap.cxy(ci, t, j), cxy, &at("snap cxy"));
                let cyx = rows.sum(li, t, |e, xl, _| Some(rows.dy(e.y, t) * rows.dx(xl, j)));
                near(l.cyx(ci, t, j), cyx, &at("cyx"));
                near(snap.cyx(ci, t, j), cyx, &at("snap cyx"));
                let axy = rows.sum(li, t, |e, _, yl| yl.map(|_| rows.dx(&e.x, j)));
                near(o.matched().axy(ci, t, j), axy, &at("axy"));
                near(snap.matched().axy(ci, t, j), axy, &at("snap axy"));
            }
        }
    }
}

/// Every moment about the origin, each side's sum and each side over the
/// matched rows is its weighted sum over the rows, through absent targets
/// and a break, with cross terms at every lag and at two of them.
#[test]
fn the_moments_about_an_origin_are_their_sums_over_the_rows() {
    for cross in [None, Some(vec![2, 4])] {
        let mut l = windowed(cross);
        let mut rows = Rows::default();
        let mut g = SplitMix64::new(11);
        for i in 0..40 {
            let (x, y, mix) = row(&mut g, i);
            learn(&mut l, &x, &y, mix);
            rows.learn(&x, &y, mix);
            if i == 17 {
                l.clear();
                rows.ring.clear();
            }
            if i >= 4 {
                check(&l, &rows);
            }
        }
    }
}

/// A state from before the sides over the matched rows were kept holds
/// none; it starts them at 0 where it loads and keeps them from then on,
/// and never reads them as covering every row.
#[test]
fn the_matched_sides_start_at_0_where_a_state_held_none() {
    let mut l = windowed(None);
    let mut g = SplitMix64::new(3);
    let whole = |l: &MarginalLags| (l.origin().unwrap().matching(), l.origin().unwrap().whole());
    assert_eq!(whole(&l), (true, true));
    assert!(l.moments().matching());
    for i in 0..6 {
        let (x, y, mix) = row(&mut g, i);
        learn(&mut l, &x, &y, mix);
    }
    l.forget_matching();
    assert_eq!(whole(&l), (false, false));
    assert!(!l.moments().matching());
    let before = l.moments();
    l.start_matching();
    assert_eq!(whole(&l), (true, false));
    assert_eq!(l.origin().unwrap().matched, vec![0.0; matched_len(3)]);
    // A snapshot taken before them matches the state that keeps them now.
    assert!(before.matches(&l));
    let (x, y, mix) = row(&mut g, 7);
    learn(&mut l, &x, &y, mix);
    let held = l.origin().unwrap().matched.clone();
    assert!(held.iter().any(|&v| v != 0.0));
    l.start_matching();
    assert_eq!(l.origin().unwrap().matched, held);
}

/// A snapshot's sides over the matched rows are those of the lags it is
/// read against: the same number of them, or none.
#[test]
fn a_snapshot_with_sides_matches_only_lags_that_keep_as_many() {
    let l = windowed(None);
    let snap = l.moments();
    assert!(snap.matches(&l));
    let mut short = snap.clone();
    short.matched.pop();
    assert!(!short.matches(&l));
    let mut none = l.clone();
    none.forget_matching();
    assert!(!snap.matches(&none));
    assert!(none.moments().matches(&none));
}

/// Without a window there is no origin: no side, no matched row.
#[test]
fn moments_about_the_running_means_keep_no_sides() {
    let mut l = MarginalLags::new(P, T, LAGS.to_vec(), None, false).unwrap();
    let (x, y, mix) = row(&mut SplitMix64::new(1), 2);
    for _ in 0..6 {
        learn(&mut l, &x, &y, mix);
    }
    assert!(l.origin().is_none() && l.origin_means(0).is_none());
    assert_eq!((l.side_x(0, 0, 0), l.side_y(0, 0)), (0.0, 0.0));
    let snap = l.moments();
    assert!(!snap.matching() && snap.matches(&l));
    assert!(!windowed(None).moments().matches(&l));
}

/// A target's side stepped alone, as the model's own loop steps it: the
/// lagged target where it was present, the target now over the rows the
/// ring reaches and over those whose lagged target was present.
#[test]
fn a_targets_side_is_stepped_by_where_the_ring_reaches() {
    let mut start = windowed(None);
    let mut g = SplitMix64::new(9);
    for i in 0..9 {
        let (x, y, mix) = row(&mut g, i);
        learn(&mut start, &x, &y, mix);
    }
    let (a, b, yt) = (0.8, 0.3, 8.5);
    for (reached, back) in [(true, Some(6.5)), (true, None), (false, None)] {
        let mut l = start.clone();
        let o = start.origin().unwrap();
        let (m, y0) = (o.matched(), o.y(1));
        l.step_by(2, 1, a, b, reached, back, yt);
        let n = l.origin().unwrap();
        let present = reached && back.is_some();
        let step = |held: f64, on: bool, v: f64| a * held + if on { b * v } else { 0.0 };
        let by = back.map_or(0.0, |v| v - y0);
        near(l.side_y(2, 1), step(start.side_y(2, 1), present, by), "by");
        near(
            n.matched().ayx(2, 1),
            step(m.ayx(2, 1), reached, yt - y0),
            "ayx",
        );
        near(n.matched().wx(2, 1), step(m.wx(2, 1), reached, 1.0), "wx");
        near(
            n.matched().ay(2, 1),
            step(m.ay(2, 1), present, yt - y0),
            "ay",
        );
        near(n.matched().wy(2, 1), step(m.wy(2, 1), present, 1.0), "wy");
    }
}

/// The parts a parallel writer takes: the features' sides now over the
/// matched rows, the first `l p t` of them and the last `c p t`.
#[test]
fn the_parts_split_the_matched_sides_where_the_scalars_lie() {
    let mut l = windowed(Some(vec![2, 4]));
    let n = matched_len(2);
    let o = l.origin.as_mut().unwrap();
    o.matched = (0..n).map(|i| i as f64).collect();
    let parts = l.parts();
    let (_, bx, ax, axy) = parts.origin.expect("an origin");
    assert_eq!(bx.len(), LAGS.len());
    let want: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let front = LAGS.len() * P * T;
    assert_eq!(ax, &want[..front]);
    assert_eq!(axy, &want[front + 4 * LAGS.len() * T..]);
}

/// The bytes set aside before the first row: two rings of the deepest lag,
/// each row its numbers and two headers of 24, and the lagged sums.
#[test]
fn the_lag_bytes_are_the_rings_and_the_sums() {
    let ring = 4 * ((3 + 2) * 8 + 48);
    assert_eq!(
        marginal_lag_bytes(3, 2, &[1, 4], Some(&[1])),
        ring + (2 * (2 + 6) + 2 * 6) * 8
    );
    assert_eq!(
        marginal_lag_bytes(3, 2, &[1, 4], None),
        ring + (2 * (2 + 6) + 2 * 2 * 6) * 8
    );
}

/// A snapshot counts 8 bytes a number it holds, and its width.
#[test]
fn a_snapshot_counts_every_number_it_holds() {
    let l = windowed(Some(vec![2]));
    let snap = l.moments();
    let (cyy, cross, sides) = (LAGS.len() * T, P * T, LAGS.len() * (P * T + T));
    let numbers = cyy + LAGS.len() * P * T + 2 * cross + sides + matched_len(1);
    assert_eq!(snap.footprint(), 8 * numbers + std::mem::size_of::<usize>());
}
