//! The window's blocks as rows leave it: the definition over the rows it
//! holds after a gap, under a thinning budget and under blocks of several
//! rows; where the reference moves; what a budget merges; and a row that is
//! the value the blocks hold.

use super::tests::{lcg, longhand, normal, platform};
use super::*;

fn dft(freqs: Vec<f64>, h: f64, window: f64, every: Option<usize>) -> Spectral {
    Spectral::new(SpectralCfg {
        window: Some(window),
        max_rows_between_snapshots: every,
        ..super::tests::cfg(freqs, Decay::Halflife(h))
    })
    .unwrap()
}

/// Every row's weight: not 1, so that a row's weight is not its count.
const W: f64 = 2.0;

/// The stream's learned rows so far, and what the window reads of them: the
/// newest `k`, the `k` whose decayed weight is `n_eff`, and the power of
/// those rows.
#[derive(Default)]
struct Rows {
    x: Vec<f64>,
    tau: Vec<f64>,
}

impl Rows {
    /// Every row has weight [`W`], so `n_eff` of the newest `k` rows rises
    /// with `k` and names the rows held.
    fn check(&self, m: &Spectral, width: f64, h: f64, freqs: &[f64], what: &str) {
        let now = *self.tau.last().unwrap();
        let n_eff = m.n_eff();
        let (mut sum, mut held) = (0.0, 0);
        for t in self.tau.iter().rev() {
            if sum >= n_eff - 1e-9 * n_eff {
                break;
            }
            sum += W * (-(now - t) / h).exp2();
            held += 1;
        }
        assert!((sum - n_eff).abs() <= 1e-9 * n_eff, "{what}: {sum} {n_eff}");
        let from = self.x.len() - held;
        // The oldest row held is inside the window.
        assert!(
            now - self.tau[from] < width,
            "{what}: {} {width}",
            now - self.tau[from]
        );
        let weights = vec![W; held];
        let got = &m.powers()[0];
        for (k, f) in freqs.iter().enumerate() {
            let want = longhand(
                *f,
                &self.x[from..],
                &self.tau[from..],
                &weights,
                h,
                1.0,
                SpectralScaling::Density,
                platform,
            );
            if held < 3 {
                continue;
            }
            assert!(
                (got[k] - want).abs() <= 1e-7 * want + 1e-12,
                "{what} {f}: {} vs {want}",
                got[k]
            );
        }
    }
}

/// A stream of `n` rows of irregular steps for a window `width` clock units
/// long: a step in ten is a gap of up to `gap` windows. A `budget` of `(row,
/// MiB)` is set on the model before that row.
struct Stream {
    width: f64,
    gap: f64,
    h: f64,
    seed: u64,
    n: usize,
    budget: Option<(usize, f64)>,
}

/// Drives `m` over `stream`, checking the read after each row.
fn irregular(m: &mut Spectral, stream: &Stream, what: &str) {
    let &Stream {
        width,
        gap,
        h,
        seed,
        n,
        budget,
    } = stream;
    let freqs = [0.125, 0.3];
    let mut rows = Rows::default();
    let mut s = seed;
    let mut tau = 0.0;
    for i in 0..n {
        let d = if i == 0 {
            0.0
        } else if lcg(&mut s) < 0.1 {
            gap * width * lcg(&mut s)
        } else {
            0.25 + lcg(&mut s)
        };
        tau += d;
        if let Some((_, mib)) = budget.filter(|(row, _)| *row == i) {
            m.set_window_budget(Some(crate::WindowBudget::Thin(mib)));
        }
        let x = normal(&mut s);
        m.step(&[], &[Some(x)], d, W);
        rows.x.push(x);
        rows.tau.push(tau);
        rows.check(m, width, h, &freqs, &format!("{what} row {i}"));
    }
}

/// Under blocks of several rows, with a decay, the read is the definition
/// over the rows held: each block's rows decayed to its last and the total
/// decayed to the clock.
#[test]
fn blocks_of_several_rows_read_the_definition() {
    for (seed, h) in [(5, 30.0), (9, f64::INFINITY), (21, 4.0)] {
        let mut m = dft(vec![0.125, 0.3], h, 40.0, Some(3));
        let stream = Stream {
            width: 40.0,
            gap: 0.5,
            h,
            seed,
            n: 250,
            budget: None,
        };
        irregular(&mut m, &stream, "several");
    }
}

/// A window thinned to a budget, with gaps: the rows held are the newest
/// ones, and the power is the definition over them. A merged block's rows
/// leave with it, so rows leave where the learned row is taken in as well as
/// where it is read.
#[test]
fn a_thinned_window_with_gaps_reads_the_definition() {
    for seed in 0..60 {
        let mut s = seed * 7919 + 3;
        let width = 2.0 + (lcg(&mut s) * 60.0).floor();
        let every = (lcg(&mut s) < 0.5).then(|| 1 + (lcg(&mut s) * 6.0) as usize);
        let mut m = dft(vec![0.125, 0.3], 20.0, width, every);
        m.set_window_budget(Some(crate::WindowBudget::Thin(0.0002 + lcg(&mut s) * 0.01)));
        let stream = Stream {
            width,
            gap: 3.0,
            h: 20.0,
            seed: s,
            n: 150,
            budget: None,
        };
        irregular(&mut m, &stream, &format!("thinned {seed}"));
    }
}

/// A budget set while the window is under way can leave the blocks and the
/// snapshot ring's edges apart, so that a learned row takes out a block
/// older than the window while others stay: the read is still the
/// definition over the rows held. The stream and the budget, set before row
/// 40, were searched for as one that does; only the mutations of that removal
/// show that it still does.
#[test]
fn a_budget_set_midway_keeps_the_definition_as_blocks_leave() {
    let mut s = 252 * 7919 + 3;
    let width = 2.0 + (lcg(&mut s) * 60.0).floor();
    let every = (lcg(&mut s) < 0.5).then(|| 1 + (lcg(&mut s) * 6.0) as usize);
    let mut m = dft(vec![0.125, 0.3], 20.0, width, every);
    let budget = (40, 0.0002 + lcg(&mut s) * 0.01);
    let stream = Stream {
        width,
        gap: 3.0,
        h: 20.0,
        seed: s,
        n: 150,
        budget: Some(budget),
    };
    irregular(&mut m, &stream, "midway");
}

/// A state saved before blocks kept their stamps goes by the summed clock:
/// a window of five rows a clock unit apart holds five, and six where a row
/// exactly a window old is kept (`closed = "both"`).
#[test]
fn blocks_without_stamps_leave_by_the_summed_clock() {
    for (closed, width) in [
        (crate::WindowClosed::Right, 5.0),
        (crate::WindowClosed::Both, 6.0),
    ] {
        let mut m = dft(vec![0.25], f64::INFINITY, 5.0, None);
        m.set_window_closed(closed);
        for i in 0..40 {
            m.step(
                &[],
                &[Some(f64::from(i % 3))],
                if i == 0 { 0.0 } else { 1.0 },
                1.0,
            );
            for b in &mut m.win.as_mut().unwrap().blocks {
                b.stamp = None;
            }
            assert_eq!(m.n_eff(), f64::from(i + 1).min(width), "{closed:?} row {i}");
        }
    }
}

/// After a gap longer than the window the read is of the row that ended it
/// alone, without waiting for the next one.
#[test]
fn a_gap_longer_than_the_window_leaves_the_row_that_ends_it() {
    let mut m = dft(vec![0.25], f64::INFINITY, 5.0, None);
    for i in 0..30 {
        let d = if i == 0 {
            0.0
        } else if i == 20 {
            100.0
        } else {
            1.0
        };
        m.step(&[], &[Some(f64::from(i))], d, 1.0);
        if i >= 20 {
            assert_eq!(m.n_eff(), f64::from(i - 19).min(5.0), "row {i}");
        }
    }
}

/// Past a refusing budget the open block takes every row after it, and is
/// kept though its first row has left the window.
#[test]
fn past_a_refusing_budget_the_open_block_is_kept() {
    let mut m = dft(vec![0.25], f64::INFINITY, 5.0, None);
    m.set_window_budget(Some(crate::WindowBudget::Refuse(1e-6)));
    for i in 0..30 {
        m.step(
            &[],
            &[Some(f64::from(i % 3))],
            if i == 0 { 0.0 } else { 1.0 },
            1.0,
        );
    }
    assert!(m.window_over_budget().is_some());
    assert_eq!(m.win.as_ref().unwrap().blocks.len(), 1);
    assert!(m.n_eff() > 5.0, "{}", m.n_eff());
}

/// The reference the closed blocks are turned to moves to the newest block
/// once it is two windows old, not sooner: here the block of the row at
/// clock 21, then 42, at a window of 10 and rows a clock unit apart.
#[test]
fn the_reference_moves_once_it_is_two_windows_old() {
    let mut m = dft(vec![0.25], f64::INFINITY, 10.0, None);
    for i in 0..60 {
        m.step(
            &[],
            &[Some(f64::from(i % 3))],
            if i == 0 { 0.0 } else { 1.0 },
            1.0,
        );
        let want = 21.0 * f64::from(i / 21);
        assert_eq!(m.win.as_ref().unwrap().reference, want, "row {i}");
    }
}

/// The weight before the next row is every row's, decayed to the clock
/// (hard rule 8), with a window and without one.
#[test]
fn the_weight_is_every_rows_decayed_to_the_clock() {
    for window in [None, Some(1000.0)] {
        let mut m = Spectral::new(SpectralCfg {
            window,
            ..super::tests::cfg(vec![0.25], Decay::Halflife(10.0))
        })
        .unwrap();
        let mut want = 0.0;
        for i in 0..50 {
            let (d, w) = (
                if i == 0 { 0.0 } else { 0.5 + f64::from(i % 3) },
                1.0 + f64::from(i % 2),
            );
            m.step(&[], &[Some(f64::from(i % 5))], d, w);
            want = (-d / 10.0_f64).exp2() * want + w;
            assert!((m.w_sum - want).abs() <= 1e-12 * want, "{window:?} row {i}");
            if window.is_none() {
                assert!((m.n_eff() - want).abs() <= 1e-12 * want, "row {i}");
            }
        }
    }
}

/// A thinning budget merges the closed blocks in pairs, newest first, while
/// the blocks hold more than it, down to two blocks: nine blocks of one row
/// at a budget of five blocks' bytes are five, at exactly their bytes five,
/// and at a byte two.
#[test]
fn a_thinning_budget_merges_blocks_until_they_fit() {
    let nine = || {
        let mut m = dft(vec![0.25], f64::INFINITY, 1000.0, None);
        for i in 0..9 {
            m.step(
                &[],
                &[Some(f64::from(i))],
                if i == 0 { 0.0 } else { 1.0 },
                1.0,
            );
        }
        m
    };
    let one = block_bytes(&nine().cfg) as f64;
    let mib = |bytes: f64| bytes / (1024.0 * 1024.0);
    for (budget, want) in [
        (mib(9.0 * one), vec![1, 1, 1, 1, 1, 1, 1, 1, 1]),
        (mib(8.0 * one), vec![2, 2, 2, 2, 1]),
        (mib(5.0 * one), vec![2, 2, 2, 2, 1]),
        (mib(1.0), vec![8, 1]),
    ] {
        let mut m = nine();
        m.set_window_budget(Some(crate::WindowBudget::Thin(budget)));
        let rows: Vec<usize> = m
            .win
            .as_ref()
            .unwrap()
            .blocks
            .iter()
            .map(|b| b.rows)
            .collect();
        assert_eq!(rows, want, "{budget}");
        assert_eq!(m.n_eff(), 9.0);
    }
}

/// Rows of one value, at a level, after one row far heavier than them has
/// left the window: the running total's mean is off the value by the
/// rounding it left, and each block of one row still holds the value to an
/// ulp, so a row that is that value again moves no anchor, whatever row
/// came before it (one of no target leaves the newest block without a row).
#[test]
fn a_row_of_the_value_the_blocks_hold_moves_no_anchor() {
    let c = 1e6 + 0.1;
    // The anchor stays at 0, or at the value of a first row apart from the
    // rest.
    for (first, anchors) in [(c, vec![]), (1e6 + 3.0, vec![1e6 + 3.0])] {
        let mut m = Spectral::new(SpectralCfg {
            window: Some(8.0),
            method: SpectralMethod::LombScargle,
            detrend: true,
            ..super::tests::cfg(vec![0.25], Decay::Halflife(37.0))
        })
        .unwrap();
        for i in 0..30 {
            let (y, w) = match i {
                0 => (Some(first), 1.0),
                3 => (Some(c), 1234.867),
                14 | 20 => (None, 1.0),
                _ => (Some(c), 0.7),
            };
            m.step(&[], &[y], if i == 0 { 0.0 } else { 1.0 }, w);
            if i >= 1 {
                assert_eq!(m.anchors, anchors, "first {first} row {i}");
            }
        }
    }
}

/// Rows that left a level behind move a window's mean under the guard: the
/// blocks kept are moved to it, the sum of the total and of the open block
/// deciding. Sums at `2^20` with a spread of `YY = 2` at four Kish rows.
#[test]
fn a_level_left_by_rows_is_moved_to_by_the_blocks_kept() {
    let mean = 2f64.powi(20);
    let mut m = Spectral::new(SpectralCfg {
        window: Some(100.0),
        max_rows_between_snapshots: Some(2),
        method: SpectralMethod::LombScargle,
        detrend: true,
        ..super::tests::cfg(vec![0.25], Decay::Halflife(f64::INFINITY))
    })
    .unwrap();
    for i in 0..5 {
        m.step(&[], &[Some(1.0)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let win = m.win.as_mut().unwrap();
    let half = |s: &mut Sums| {
        (s.a, s.b, s.s, s.q) = (2.0, 2.0 * mean, 2.0 * mean * mean + 1.0, 2.0);
    };
    half(&mut win.total[0]);
    half(&mut win.blocks.back_mut().unwrap().sums[0]);
    Spectral::level_at_cut(win, &m.cfg, &mut m.anchors);
    assert_eq!(m.anchors, vec![mean]);
}

/// Turns owed for two gaps of different lengths are each turned by their
/// own length: a target null on rows of a different clock between two
/// runs, without a decay, is the definition over the rows it saw.
#[test]
fn each_owed_turn_is_turned_by_its_own_length() {
    let freqs = [0.125, 0.3];
    let mut m = Spectral::new(super::tests::cfg(
        freqs.to_vec(),
        Decay::Halflife(f64::INFINITY),
    ))
    .unwrap();
    let mut rows = Rows::default();
    let mut s = 31u64;
    let mut tau = 0.0;
    for i in 0..60 {
        let d = match i {
            0 => 0.0,
            10..=11 => 2.5,
            30..=33 => 0.75,
            _ => 1.0,
        };
        tau += d;
        let null = matches!(i, 10..=11 | 30..=33);
        let x = normal(&mut s);
        m.step(&[], &[(!null).then_some(x)], d, 1.0);
        if !null {
            rows.x.push(x);
            rows.tau.push(tau);
        }
        let n = rows.x.len();
        if n >= 3 {
            let ones = vec![1.0; n];
            for (k, f) in freqs.iter().enumerate() {
                let got = m.powers()[0][k];
                let want = longhand(
                    *f,
                    &rows.x,
                    &rows.tau,
                    &ones,
                    f64::INFINITY,
                    1.0,
                    SpectralScaling::Density,
                    platform,
                );
                assert!(
                    (got - want).abs() <= 1e-8 * want + 1e-12,
                    "row {i}: {got} {want}"
                );
            }
        }
    }
}

/// A restart moves the anchor to the level the rows are now at, from where
/// it was: rows at `1e6`, then, across a gap that all but forgets them,
/// rows at `6e6`, which the sums see but cannot give.
#[test]
fn a_restart_moves_the_anchor_on_from_where_it_was() {
    let h = 10.0;
    let mut m = super::level_tests::ls(&[0.2, 0.45], h, None);
    let mut s = 7u64;
    let mut moved = None;
    for i in 0..60 {
        let level = if i < 40 { 1e6 } else { 6e6 };
        let x = level + normal(&mut s);
        let d = match i {
            0 => 0.0,
            40 => 51.4 * h,
            _ => 1.0,
        };
        m.step(&[], &[Some(x)], d, 1.0);
        if i == 39 {
            assert!((m.anchors[0] - 1e6).abs() < 10.0, "{:?}", m.anchors);
        }
        // The first row whose anchor is not the old one: the move.
        if i >= 40 && moved.is_none() && (m.anchors[0] - 1e6).abs() > 10.0 {
            moved = Some((i, m.anchors[0]));
        }
    }
    let (row, anchor) = moved.expect("the anchor moved");
    assert!((anchor - 6e6).abs() < 10.0, "row {row}: {anchor}");
}
