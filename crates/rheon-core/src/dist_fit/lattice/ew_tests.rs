//! The half line's lattice sum piece by piece: what a bin that adds nothing
//! is, where the first 81 bins are summed and where the walk from the mode's
//! bin is, the walk's bins, and the integral of the score's outer product past
//! them.

use super::*;
use std::cell::Cell;

/// `v` onto the list a `Fn` closure keeps.
fn note(list: &Cell<Vec<f64>>, v: f64) {
    let mut kept = list.take();
    kept.push(v);
    list.set(kept);
}

fn close(got: [f64; 3], want: [f64; 3], tol: f64) -> bool {
    (0..3).all(|i| (got[i] - want[i]).abs() <= tol * (want[0].abs() + want[2].abs()))
}

fn outer(acc: &mut [f64; 3], p: f64, g: [f64; 2]) {
    acc[0] += p * g[0] * g[0];
    acc[1] += p * g[0] * g[1];
    acc[2] += p * g[1] * g[1];
}

/// A bin adds nothing where both its diagonal terms are at most `1e-12` of
/// the sums so far, each against its own.
#[test]
fn a_bin_adds_nothing_where_both_its_diagonal_terms_are_under_their_share() {
    let acc = [100.0, 1000.0];
    let (a, b) = (NO_SHARE * acc[0], NO_SHARE * acc[1]);
    for (add, want) in [
        ([0.0, 0.0], true),
        ([a, b], true),
        ([0.5 * a, 0.5 * b], true),
        ([2.0 * a, 0.0], false),
        ([0.0, 2.0 * b], false),
        ([2.0 * a, 2.0 * b], false),
    ] {
        assert_eq!(adds_nothing(add, acc), want, "{add:?}");
    }
}

/// The density `d^4 e^{-d/tau} / (4! tau^5)` and its mass above `d`,
/// `e^{-x} sum_{i <= 4} x^i / i!` at `x = d / tau`.
fn erlang_density(d: f64, tau: f64) -> f64 {
    let x = d / tau;
    x.powi(4) * (-x).exp() / (24.0 * tau)
}

fn erlang_above(d: f64, tau: f64) -> f64 {
    let x = d / tau;
    let mut term = 1.0;
    let mut sum = 1.0;
    for i in 1..=4 {
        term *= x / f64::from(i);
        sum += term;
    }
    sum * (-x).exp()
}

/// The points `past_edge` scores, in `v = ln d`, panel by panel of eight: each
/// panel's start and length, read from its nodes, which are symmetric about
/// its middle with the outermost at `0.960289856497536` of its half.
fn panels(vs: &[f64], down: bool) -> Vec<(f64, f64)> {
    vs.chunks(8)
        .map(|c| {
            let mid = c.iter().sum::<f64>() / 8.0;
            let far = c.iter().map(|v| (v - mid).abs()).fold(0.0, f64::max);
            let half = far / GL8[3].0;
            (if down { mid + half } else { mid - half }, 2.0 * half)
        })
        .collect()
}

/// The panels run end to start from `ln edge`, each `half the way to the
/// bulk`, at least `width` and at most `left`, the last cut at `ln end`.
fn assert_schedule(vs: &[f64], edge: f64, end: f64, shape: &Shape) {
    let down = end < edge;
    let dir = if down { -1.0 } else { 1.0 };
    let mut at = edge.ln();
    for (i, (start, length)) in panels(vs, down).into_iter().enumerate() {
        assert!(
            (start - at).abs() < 1e-9,
            "panel {i} starts at {start}, not {at}"
        );
        let want = (0.5 * (shape.bulk - at))
            .min(shape.left)
            .max(shape.width)
            .min((end.ln() - at).abs());
        assert!(
            (length - want).abs() < 1e-9,
            "panel {i}: {length} for {want}"
        );
        at += dir * length;
    }
}

struct Run {
    added: [f64; 3],
    vs: Vec<f64>,
}

/// `past_edge` from sums `before`, the score `(1, d / scale)` of the density
/// `density`; what it added and the points it scored.
fn run(
    edge: f64,
    end: f64,
    shape: &Shape,
    before: [f64; 3],
    scale: f64,
    density: impl Fn(f64) -> f64,
) -> Run {
    let vs = Cell::new(Vec::new());
    let mut acc = before;
    past_edge(
        edge,
        end,
        shape,
        |d| {
            note(&vs, d.ln());
            Some((density(d).ln(), [1.0, d / scale]))
        },
        &mut acc,
    );
    Run {
        added: [acc[0] - before[0], acc[1] - before[1], acc[2] - before[2]],
        vs: vs.into_inner(),
    }
}

/// `int (1, x; x, x^2) e^{-d} dd` over `[a, b]` with `x = d`.
fn exponential_moments(a: f64, b: f64) -> [f64; 3] {
    let tail = |a: f64| {
        let e = (-a).exp();
        [e, (a + 1.0) * e, (a * a + 2.0 * a + 2.0) * e]
    };
    let (lo, hi) = (tail(a), tail(b));
    [lo[0] - hi[0], lo[1] - hi[1], lo[2] - hi[2]]
}

/// The integral to a finite end, above the edge and below it, is the closed
/// form's, in panels of the stated lengths.
#[test]
fn the_integral_between_two_offsets_is_the_score_products() {
    let shape = Shape {
        mode: 0.0,
        bulk: 1.0,
        width: 0.25,
        left: 0.7,
    };
    for (edge, end) in [(0.05, 3.0), (3.0, 0.05), (6.0, 0.002), (0.002, 6.0)] {
        let got = run(edge, end, &shape, [0.0; 3], 1.0, |d| (-d).exp());
        let want = exponential_moments(edge.min(end), edge.max(end));
        assert!(
            close(got.added, want, 1e-12),
            "{edge} {end}: {:?} {want:?}",
            got.added
        );
        assert_schedule(&got.vs, edge, end, &shape);
    }
    // The first case by hand, from `ln 0.05 = -2.995732`: four panels of the
    // most, half the way to 1 twice, one of the least, and the rest to `ln 3`.
    let got = run(0.05, 3.0, &shape, [0.0; 3], 1.0, |d| (-d).exp());
    let lengths: Vec<f64> = panels(&got.vs, false).iter().map(|p| p.1).collect();
    let want = [0.7, 0.7, 0.7, 0.7, 0.597_866, 0.298_933, 0.25, 0.147_545];
    assert_eq!(lengths.len(), want.len(), "{lengths:?}");
    for (length, want) in lengths.iter().zip(want) {
        assert!((length - want).abs() < 1e-6, "{lengths:?}");
    }
}

/// The integral upwards runs on through a bulk far above its edge, however
/// little the first panels add to what is held, and ends at the first panel
/// past the bulk that adds nothing.
#[test]
fn the_integral_upwards_runs_through_the_bulk_and_ends_past_it() {
    let tau = 200.0;
    let shape = Shape {
        mode: 800.0,
        bulk: 800.0_f64.ln(),
        width: 0.3,
        left: 1.0,
    };
    // Sums so large that the first panel, some `4e-12` of the law's mass,
    // adds nothing to them.
    let held = [1000.0, 0.0, 1000.0];
    let got = run(1.0, f64::INFINITY, &shape, held, tau, |d| {
        erlang_density(d, tau)
    });
    // The mass, then `E[x]` and `E[x^2]` of `x = d / tau`: 5 and 30.
    let above = erlang_above(1.0, tau);
    let want = [above, 5.0 * above, 30.0 * above];
    assert!(close(got.added, want, 1e-11), "{:?} {want:?}", got.added);
    assert_schedule(&got.vs, 1.0, f64::INFINITY, &shape);
    // The law ends by `d` of some 60 `tau`, `v` near 9.4.
    let last = got.vs.iter().copied().fold(0.0, f64::max);
    assert!(last > 8.5 && last < 11.0, "{last}");
}

/// Where the sums held are so large that any panel adds nothing, one panel is
/// taken from the bulk, and none more: the bulk itself is past it.
#[test]
fn one_panel_from_the_bulk_that_adds_nothing_ends_the_integral() {
    let shape = Shape {
        mode: 1.0,
        bulk: 0.0,
        width: 0.5,
        left: 1.0,
    };
    let held = [1e30, 0.0, 1e30];
    let got = run(1.0, f64::INFINITY, &shape, held, 1.0, |d| (-d).exp());
    assert_eq!(got.vs.len(), 8);
    // Downwards, below the bulk, the same: nothing rises that way.
    let got = run(0.5, 1e-9, &shape, held, 1.0, |d| (-d).exp());
    assert_eq!(got.vs.len(), 8);
}

/// The sum of `walk_from_mode` as it is handed bins of log
/// probability `bin(k)` and score `(1, k / 100)` on the lattice `floc + k h`:
/// the sum, and the offsets `k` it asked for.
fn walked(
    floc: f64,
    h: f64,
    shape: &Shape,
    bin: impl Fn(f64) -> f64,
    density: impl Fn(f64) -> f64,
    scale: f64,
) -> ([f64; 3], Vec<f64>, usize) {
    let asked = Cell::new(Vec::new());
    let scored = Cell::new(0);
    let acc = walk_from_mode(
        floc,
        h,
        shape,
        |y| {
            let k = (y - floc) / h;
            note(&asked, k);
            (k >= -1e-9).then(|| (bin(k).ln(), [1.0, k / 100.0]))
        },
        |d| {
            scored.set(scored.get() + 1);
            Some((density(d).ln(), [1.0, d / scale]))
        },
    );
    (acc, asked.into_inner(), scored.get())
}

fn bins(ks: impl IntoIterator<Item = i32>, bin: impl Fn(f64) -> f64) -> [f64; 3] {
    let mut acc = [0.0; 3];
    for k in ks {
        let k = f64::from(k);
        outer(&mut acc, bin(k), [1.0, k / 100.0]);
    }
    acc
}

/// A law that ends within 80 bins of its mode each way is the sum of its
/// bins: the walk goes down to the bin at `floc`, and no integral is taken.
#[test]
fn a_law_within_the_walk_is_the_sum_of_its_bins() {
    for mode in [1.0, 30.0] {
        let shape = Shape {
            mode: mode * 0.5,
            bulk: 0.0,
            width: 0.5,
            left: 1.0,
        };
        let bin = move |k: f64| (-(k - mode) * (k - mode) / 8.0).exp();
        let (got, _, scored) = walked(3.0, 0.5, &shape, bin, |_| 1.0, 1.0);
        let want = bins(0..200, bin);
        assert!(close(got, want, 1e-11), "mode {mode}: {got:?} {want:?}");
        assert_eq!(scored, 0, "mode {mode}");
    }
}

/// Each way ends at the first bin that adds nothing to either diagonal entry:
/// a bin's terms are its probability times each score's square.
#[test]
fn the_walk_ends_at_the_first_bin_that_adds_nothing() {
    let (floc, h, mode) = (3.0, 0.5, 40.0);
    let shape = Shape {
        mode: mode * h,
        bulk: 0.0,
        width: 0.5,
        left: 1.0,
    };
    // Scores of 1000, so a term is a million times its probability; one
    // entry's at a time, so that its own terms alone decide.
    let bin = |k: f64| (-(k - mode).abs()).exp();
    for score in [[1000.0, 1000.0], [1000.0, 0.0], [0.0, 1000.0]] {
        let asked = Cell::new(Vec::new());
        walk_from_mode(
            floc,
            h,
            &shape,
            |y| {
                let k = (y - floc) / h;
                note(&asked, k);
                Some((bin(k).ln(), score))
            },
            |_| None,
        );
        // The lower side goes first: its sums are `1e6 sum_{j < n} e^{-j}`,
        // some `1e6 / (1 - 1/e)`, so a bin adds nothing from `j = 28`. The
        // upper side is held against both, `1e6 (e + 1)/(e - 1)`: from
        // `j = 27`.
        let asked = asked.into_inner();
        let (low, high) = asked
            .iter()
            .fold((mode, mode), |(l, h), &k| (l.min(k), h.max(k)));
        assert_eq!((low, high), (mode - 28.0, mode + 27.0), "{score:?}");
    }
}

/// A law that runs on past 80 bins each way is its mode's bin and 80 on each
/// side, the 8 lowest, and the integrals of the score's outer product from the
/// walk's ends: up without end, and down to the edge of the eighth bin.
#[test]
fn a_law_past_the_walk_is_its_bins_and_the_integrals_beyond_them() {
    let (floc, h, mode) = (3.0, 0.5, 200);
    let shape = Shape {
        mode: f64::from(mode) * h,
        bulk: 100.0_f64.ln(),
        width: 0.25,
        left: 0.5,
    };
    let tau = 60.0;
    let bin = |k: f64| 1e-3 * (-k / 300.0).exp();
    let density = |d: f64| (-d / tau).exp() / 1000.0;
    let (got, asked, _) = walked(floc, h, &shape, bin, density, tau);
    let ks = (mode - 80..=mode + 80).chain(0..8);
    let mut want = bins(ks, bin);
    // `int (1, x; x, x^2) e^{-x} tau dx / 1000` over the two ranges in
    // `x = d / tau`.
    let up = (f64::from(mode) + 80.5) * h / tau;
    for (a, b) in [
        (up, 800.0),
        (7.5 * h / tau, (f64::from(mode) - 80.5) * h / tau),
    ] {
        let part = exponential_moments(a, b);
        for i in 0..3 {
            want[i] += part[i] * tau / 1000.0;
        }
    }
    assert!(close(got, want, 1e-12), "{got:?} {want:?}");
    assert_eq!(asked.len(), 1 + 80 + 80 + 8);
}

/// A walk that ends near `floc` takes the bins left below it one by one, and
/// no integral: there is nothing between them.
#[test]
fn a_walk_that_ends_near_floc_takes_the_bins_left_one_by_one() {
    let (floc, h) = (3.0, 0.5);
    let bin = |k: f64| 1e-3 * (-k / 300.0).exp();
    for mode in [83, 87, 88] {
        let shape = Shape {
            mode: f64::from(mode) * h,
            bulk: 40.0_f64.ln(),
            width: 0.25,
            left: 0.5,
        };
        // Nothing to add upwards, so what is scored is the integral below.
        let asked = Cell::new(Vec::new());
        let below = Cell::new(0);
        walk_from_mode(
            floc,
            h,
            &shape,
            |y| {
                let k = (y - floc) / h;
                note(&asked, k);
                Some((bin(k).ln(), [1.0, k / 100.0]))
            },
            |d| {
                if d < f64::from(mode) * h {
                    below.set(below.get() + 1);
                }
                None
            },
        );
        let asked = asked.into_inner();
        for k in 0..=mode + 80 {
            assert!(
                asked.iter().any(|&a| (a - f64::from(k)).abs() < 1e-9),
                "mode {mode}: bin {k} not taken"
            );
        }
        assert_eq!(asked.len() as i32, mode + 81, "mode {mode}");
        assert_eq!(below.get(), 0, "mode {mode}");
    }
}

/// The first 81 bins are summed where the law past the edge of the last,
/// `floc + 80.5 h`, is at most `1e-7`; past that the walk from the mode is.
#[test]
fn the_edge_of_the_81st_bin_decides_between_the_sum_and_the_walk() {
    let (floc, h) = (3.0, 0.7);
    for (tail, walks) in [(0.5e-7, false), (1e-7, false), (2e-7, true)] {
        let asked_edge = Cell::new(f64::NAN);
        let (summed, walked) = (Cell::new(false), Cell::new(false));
        positive_lattice_info(
            floc,
            1.0,
            h,
            [1.0, 0.0, 1.0],
            &Shape {
                mode: 7.0,
                bulk: 0.0,
                width: 1.0,
                left: 1.0,
            },
            |y| {
                summed.set(true);
                // The bins run from `floc`, a step apart.
                let k = (y - floc) / h;
                assert!((k - k.round()).abs() < 1e-9 && (0.0..=80.0).contains(&k.round()));
                Some((-3.0, [1.0, 1.0]))
            },
            |_| {
                walked.set(true);
                None
            },
            |x| {
                if asked_edge.get().is_nan() {
                    asked_edge.set(x);
                }
                (1.0 - tail, tail)
            },
            |_| None,
        );
        assert!(
            (asked_edge.get() - (floc + 80.5 * h)).abs() < 1e-9,
            "{}",
            asked_edge.get()
        );
        assert_eq!((summed.get(), walked.get()), (!walks, walks), "{tail}");
    }
}

/// The sum from `floc` up ends at a bin under `1e-8`, past the mode, with
/// under `1e-7` of the law past the bin's edge, and not before all three hold.
#[test]
fn the_sum_from_floc_ends_past_the_mode_in_a_small_bin_with_little_beyond() {
    let (floc, h) = (3.0, 0.8);
    // The bins: `peak` at bin 2, then `after` from bin 3 on.
    let taken = |peak: f64, after: f64, beyond: f64| {
        let asked = Cell::new(0);
        let (last, calls) = (Cell::new(0.0), Cell::new(0));
        positive_lattice_info(
            floc,
            1.0,
            h,
            [1.0, 0.0, 1.0],
            &Shape {
                mode: 2.0,
                bulk: 0.0,
                width: 1.0,
                left: 1.0,
            },
            |y| {
                asked.set(asked.get() + 1);
                last.set(y);
                let small = libm::log(after);
                let k = ((y - floc) / h).round();
                let ll = if k < 2.0 {
                    libm::log(peak / 2.0)
                } else if k == 2.0 {
                    libm::log(peak)
                } else {
                    small
                };
                Some((ll, [1.0, 1.0]))
            },
            |_| None,
            |x| {
                // The far edge first, past which there is little; then the
                // edge of the bin in hand, past which there is `beyond`.
                calls.set(calls.get() + 1);
                if calls.get() > 1 {
                    assert!((x - (last.get() + 0.5 * h)).abs() < 1e-9, "{x}");
                }
                let s = if calls.get() == 1 { 0.0 } else { beyond };
                (1.0 - s, s)
            },
            |_| None,
        );
        asked.get()
    };
    // Every condition holds at bin 3: it ends there.
    assert_eq!(taken(0.5, 1e-9, 1e-8), 4);
    // The mode never seen: no fall from a bin over `1e-4`.
    assert_eq!(taken(1e-5, 1e-9, 1e-8), 81);
    // A bin of `1e-8` or more is not small.
    assert_eq!(taken(0.5, 2e-8, 1e-8), 81);
    // Too much of the law still past the bin.
    assert_eq!(taken(0.5, 1e-9, 2e-7), 81);
    assert_eq!(taken(0.5, 1e-9, 1e-7), 81);
}

/// The sum from `floc` up is `sum P_k g_k g_k'` of the bins with a
/// probability, and passes over a bin that has none in doubles.
#[test]
fn the_sum_from_floc_is_the_bins_sum() {
    let (floc, h) = (3.0, 1.0);
    let bin = |k: f64| (k < 30.0).then_some((-k / 3.0 - 1.0, [1.0, k / 10.0]));
    let got = positive_lattice_info(
        floc,
        1.0,
        h,
        [1.0, 0.0, 1.0],
        &Shape {
            mode: 0.0,
            bulk: 0.0,
            width: 1.0,
            left: 1.0,
        },
        // Past the thirtieth, a probability that underflows to 0.
        |y| bin(y - floc).or(Some((-1e4, [f64::INFINITY, 1.0]))),
        |_| None,
        |_| (1.0, 0.0),
        |_| None,
    )
    .expect("information");
    let mut want = [0.0; 3];
    for k in 0..30 {
        let (ll, g) = bin(f64::from(k)).unwrap();
        outer(&mut want, ll.exp(), g);
    }
    assert!(close(got, want, 1e-12), "{got:?} {want:?}");
}
