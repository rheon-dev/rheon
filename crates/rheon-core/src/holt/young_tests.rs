//! A known start release 2.2.0 saved and this build loads: the clock the
//! trend's slope is weighed by, read from the state's own count of rows. The
//! states come from that release's recursion, written out here from its
//! equations, not from this build's.

use super::uneven_tests::{Draw, fixed};
use super::*;

fn left(s: f64, h: f64) -> f64 {
    0.5f64.powf(s / h)
}

/// Release 2.2.0's known start on a level and a trend: each a weighted mean
/// counted by rows, begun at one row of weight 1 at the first learned step,
/// `1/(1 − λ)`, whatever the rows weigh and however far apart they are.
#[derive(Clone)]
pub(super) struct Old {
    cfg: HoltCfg,
    pub(super) level: f64,
    pub(super) trend: f64,
    /// `[level, trend]`: the weight each mean holds, and the rows' own.
    held: [f64; 2],
    rows: [f64; 2],
    since: f64,
    clock: f64,
    /// Every row's weight, whatever the target had, at the level's half-life.
    all: f64,
}

impl Old {
    pub(super) fn new(cfg: &HoltCfg) -> Self {
        Self {
            cfg: cfg.clone(),
            level: cfg.initial_level[0],
            trend: cfg.initial_trend[0],
            held: [f64::NAN; 2],
            rows: [0.0; 2],
            since: 1.0,
            clock: 0.0,
            all: 0.0,
        }
    }

    pub(super) fn step(&mut self, y: Option<f64>, d: f64, w: f64) -> f64 {
        self.clock += d;
        self.all = self.all * left(d, self.cfg.level_half_life) + w;
        let s = self.since + d;
        let pred = self.level + s * self.trend;
        let Some(y) = y else {
            self.since = s;
            return pred;
        };
        let mut gain = |k: usize, h: f64| {
            let lam = left(s, h);
            if self.held[k].is_nan() {
                self.held[k] = 1.0 / (1.0 - lam);
            }
            self.held[k] = lam * self.held[k] + w;
            self.rows[k] = lam * self.rows[k] + w;
            w / self.held[k]
        };
        let level = pred + gain(0, self.cfg.level_half_life) * (y - pred);
        // A row at the last one's clock had no slope, and was not counted.
        if s > 0.0 {
            let g = gain(1, self.cfg.trend_half_life);
            self.trend += g * ((level - self.level) / s - self.trend);
        }
        self.level = level;
        self.since = 0.0;
        pred
    }

    fn state(&self) -> State {
        self.state_under(&self.cfg)
    }

    /// The state it saved, at schema 75, of a model of `cfg`: this start's
    /// own, or the heuristic one that read these initial states.
    pub(super) fn state_under(&self, cfg: &HoltCfg) -> State {
        let mut m = Holt::new(cfg.clone()).unwrap();
        m.seen[0] = true;
        m.level[0] = self.level;
        m.trend[0] = self.trend;
        m.gain_w[0] = self.held;
        m.w_level[0] = self.rows[0];
        m.w_trend[0] = self.rows[1];
        m.since[0] = self.since;
        m.clock = self.clock;
        m.w_sum = self.all;
        let mut state = m.state();
        state.schema_version = 75;
        state
    }
}

/// The streams 2.2.0's start was held too heavy or too light on, and the one
/// it was right on: the clock's unit, the rows a unit and their weight.
pub(super) const STREAMS: [(&str, f64, f64, f64); 6] = [
    ("unit steps", 1.0, 1.0, 1.0),
    ("sixty rows a unit", 1.0, 60.0, 1.0),
    ("weight 1,000", 1.0, 1.0, 1000.0),
    ("weight 30", 1.0, 1.0, 30.0),
    ("hourly rows in seconds", 3600.0, 1.0, 1.0),
    ("weight 0.001", 1.0, 1.0, 0.001),
];

fn cfg(half_life: f64) -> HoltCfg {
    fixed(half_life)[2].clone()
}

/// `rows` rows of a level that stands still, a step apart: the release's fit
/// after them, and the state it saved.
fn saved(cfg: &HoltCfg, step: f64, w: f64, rows: usize, seed: u64) -> (Old, State) {
    let mut r = Draw(seed);
    let mut old = Old::new(cfg);
    for i in 0..rows {
        old.step(Some(r.normal()), if i == 0 { 0.0 } else { step }, w);
    }
    let state = old.state();
    (old, state)
}

/// The clock the slope is weighed by at the next learned row is the clock its
/// rows covered, `(1 − λ^T)` of a settled one, over the share of the slope
/// that is theirs, `q`, and at most a settled one: `q` is their count over the
/// count held, as the level's `u` is `A/W`. The first row's slope was read over
/// the clock unit the start stands before it and counted as any other row's,
/// so it stands for one of the rows' steps. Saved again before that row, or
/// with rows without a value in between, it reads the same.
#[test]
fn the_slopes_clock_is_the_rows_over_the_share_of_it_that_is_theirs() {
    let (mut capped, mut below) = (0, 0);
    for (what, unit, per, w) in STREAMS {
        let step = unit / per;
        let cfg = cfg(20.0 * unit);
        let h = cfg.trend_half_life;
        for rows in [1, 2, 3, 15, 60, 1000] {
            let (old, state) = saved(&cfg, step, w, rows, 5);
            let q = old.rows[1] / old.held[1];
            // From the first row, and it for one of the steps.
            let seen = (rows - 1) as f64 * step + step.min(1.0);
            let settled = step / (1.0 - left(step, h));
            let share = (1.0 - left(seen, h)) / q;
            if share < 1.0 - 1e-9 {
                below += 1;
            } else {
                capped += 1;
            }
            let want = settled * share.min(1.0) * left(step, h) + step;
            for nulls in [0, 2] {
                let mut m = Holt::restore(&state).unwrap();
                for _ in 0..nulls {
                    m.step(&[], &[None], step / 4.0, w);
                    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
                    m = Holt::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
                    assert_eq!(rmp_serde::to_vec_named(&m.state()).unwrap(), bytes);
                }
                let d = step - f64::from(nulls) * step / 4.0;
                let p = m.step(&[], &[Some(0.5)], d, w).pred[0];
                if nulls == 0 {
                    let first = old.level + step * old.trend;
                    assert_eq!(p.to_bits(), first.to_bits(), "{what}, {rows}: first");
                }
                let got = m.gain_w[0][1];
                assert!(
                    (got / want - 1.0).abs() < 1e-9,
                    "{what}, {rows} rows, {nulls} nulls: {got} against {want}"
                );
            }
        }
    }
    assert!(capped > 10 && below > 10, "{capped} {below}");
}

/// A target whose first values are null learns its first row over all of their
/// clock, and its rows covered none of it: the slope's clock runs from that
/// row, whichever target of a stream it is. What is left of the count the
/// release began at, `λ^T/(1 − λ^s)`, says how long the first step `s` was.
/// Counted from the stream's start, sixty nulls at sixty rows a unit made a
/// slope of 15 rows weigh five times what it does.
#[test]
fn nulls_before_a_targets_first_row_are_not_its_rows_clock() {
    let half_life = 20.0;
    let cfg = cfg(half_life);
    let h = cfg.trend_half_life;
    for (step, w) in [(1.0 / 60.0, 1.0), (1.0, 30.0), (1.0, 1.0)] {
        for nulls in [0, 1, 60, 600] {
            for rows in [1, 2, 15, 60] {
                let mut r = Draw(12);
                let mut old = Old::new(&cfg);
                for i in 0..nulls + rows {
                    let y = (i >= nulls).then(|| r.normal());
                    old.step(y, if i == 0 { 0.0 } else { step }, w);
                }
                let mut m = Holt::restore(&old.state()).unwrap();
                m.step(&[], &[Some(0.5)], step, w);
                let q = old.rows[1] / old.held[1];
                let seen = (rows - 1) as f64 * step + step.min(1.0);
                let lam = left(step, h);
                let share = ((1.0 - left(seen, h)) / q).min(1.0);
                let want = share * step / (1.0 - lam) * lam + step;
                let got = m.gain_w[0][1];
                assert!(
                    (got / want - 1.0).abs() < 1e-7,
                    "step {step}, weight {w}, {nulls} nulls, {rows} rows: {got} against {want}"
                );
            }
        }
    }
}

/// Past tens of half-lives nothing of the start is left in the count, and a
/// target that began after that many nulls is told from one that has run as
/// long by what it weighs: against the stream's rows, which it missed, and
/// against its own slopes, forgotten at another rate. Both must say it is
/// young. A target that missed nothing, one with a tenth of its values null
/// here and there, and one of three rows a stamp are long histories.
#[test]
fn a_long_lead_of_nulls_is_told_from_a_long_history() {
    let cfg = cfg(20.0);
    let h = cfg.trend_half_life;
    let settled = 1.0 / (1.0 - left(1.0, h));
    let run = |rows: usize, learned: &dyn Fn(usize) -> bool, step: &dyn Fn(usize) -> f64| {
        let mut r = Draw(21);
        let mut old = Old::new(&cfg);
        for i in 0..rows {
            let y = learned(i).then(|| r.normal());
            old.step(y, if i == 0 { 0.0 } else { step(i) }, 1.0);
        }
        let start = (old.held[1] - old.rows[1]) / old.held[1];
        assert!(start.abs() < 1e-13, "nothing of the start is left: {start}");
        let mut m = Holt::restore(&old.state()).unwrap();
        m.step(&[], &[Some(0.0)], 1.0, 1.0);
        (m.gain_w[0][1] - 1.0) / (settled * left(1.0, h))
    };
    for rows in [2, 5, 15, 60, 200] {
        let lead = 6000;
        let got = run(lead + rows, &|i| i >= lead, &|_| 1.0);
        // To a row: the weights say how many there are, not where they stand.
        let [low, high] = [rows, rows + 1].map(|n| 1.0 - left(n as f64, h));
        assert!(
            got > 0.98 * low && got < 1.02 * high,
            "{rows} rows after the nulls: {got} against {low} to {high}"
        );
    }
    let whole = run(6000, &|_| true, &|_| 1.0);
    assert!((whole - 1.0).abs() < 1e-12, "a whole history: {whole}");
    let tenth = run(6000, &|i| i % 10 != 3, &|_| 1.0);
    assert!((tenth - 1.0).abs() < 0.05, "a tenth of it null: {tenth}");
    let tied = run(18_000, &|_| true, &|i| f64::from(u8::from(i % 3 == 0)));
    assert!((tied - 1.0).abs() < 1e-12, "three rows a stamp: {tied}");
}

/// The level's share of a settled span, whose place the rows' clock takes in a
/// loaded state until the target learns, is what it was: the level goes on as
/// one loaded without a trend to weigh does.
#[test]
fn the_levels_share_is_kept_while_the_slopes_clock_waits() {
    for (what, unit, per, w) in STREAMS {
        let step = unit / per;
        let (old, state) = saved(&cfg(20.0 * unit), step, w, 15, 4);
        let mut m = Holt::restore(&state).unwrap();
        let (a, held) = (m.w_level[0], m.gain_w[0][0]);
        let u = a / held;
        m.step(&[], &[Some(1.0)], step, w);
        let lam = left(step, 20.0 * unit);
        let want = 1.0 - lam * (1.0 - u);
        assert!((m.w_trend[0] / want - 1.0).abs() < 1e-12, "{what}");
        assert!(old.rows[0] == a && u > 0.0 && u <= 1.0, "{what}: {u}");
    }
}

/// Where the start was right, on rows of weight 1 a clock unit apart, the
/// state goes on as 2.2.0 did, to rounding, whatever its age.
#[test]
fn unit_steps_go_on_as_the_release_did() {
    let cfg = cfg(20.0);
    for rows in [1, 2, 3, 15, 60, 1000] {
        let (mut old, state) = saved(&cfg, 1.0, 1.0, rows, 9);
        let mut m = Holt::restore(&state).unwrap();
        let mut r = Draw(1);
        for i in 0..400 {
            let y = Some(r.normal());
            let (got, want) = (m.step(&[], &[y], 1.0, 1.0).pred[0], old.step(y, 1.0, 1.0));
            assert!((got - want).abs() < 1e-11, "{rows}, row {i}: {got} {want}");
        }
    }
}

/// A young state forecasts about as well as the release going on, or better,
/// on every stream, where the level and the trend wander as the half-lives say
/// (each innovation moves them by the settled gains). Where heavy or many rows
/// had taken its start's place, its slope is a few rows old, and held as a long
/// history's it cost up to twenty times the error for hundreds of rows.
#[test]
fn a_young_state_forecasts_no_worse_than_the_release_going_on() {
    for (what, unit, per, w) in STREAMS {
        let step = unit / per;
        let cfg = cfg(20.0 * unit);
        let a = 1.0 - left(step, cfg.level_half_life);
        let h = 1.0 - left(step, cfg.trend_half_life);
        for rows in [3, 15, 60] {
            let mut squares = [0.0; 2];
            for seed in 0..200 {
                let mut r = Draw(3 + 977 * seed);
                let (mut l, mut b) = (0.0, 0.0);
                // The trend here is a step's, not a unit's.
                let mut row = move || {
                    let (truth, e) = (l + b, r.normal());
                    l = truth + a * e;
                    b += a * h * e;
                    (truth, Some(truth + e))
                };
                let mut old = Old::new(&cfg);
                for i in 0..rows {
                    old.step(row().1, if i == 0 { 0.0 } else { step }, w);
                }
                let mut m = Holt::restore(&old.state()).unwrap();
                for _ in 0..200 {
                    let (truth, y) = row();
                    let p = [m.step(&[], &[y], step, w).pred[0], old.step(y, step, w)];
                    for (sum, p) in squares.iter_mut().zip(p) {
                        *sum += (p - truth) * (p - truth);
                    }
                }
            }
            // In the noise's sd: the start is the truth, so the release's
            // error is only rounding where it holds the start as it should.
            let [ours, theirs] = squares.map(|q| (q / 40_000.0).sqrt());
            assert!(
                ours < 1.1 * theirs + 0.01,
                "{what}, saved after {rows}: {ours} against {theirs}"
            );
        }
    }
}

/// A row at the stamp of the last one says nothing of how far apart the rows
/// are, so the first row's clock unit counts whole: after one row too, whose
/// clock would else be none.
#[test]
fn a_tie_after_the_load_leaves_the_first_step_whole() {
    let cfg = cfg(20.0);
    let h = cfg.trend_half_life;
    for rows in [1, 3] {
        let (old, state) = saved(&cfg, 1.0, 50.0, rows, 2);
        let mut m = Holt::restore(&state).unwrap();
        m.step(&[], &[Some(1.0)], 0.0, 50.0);
        let settled = h / std::f64::consts::LN_2;
        let q = old.rows[1] / old.held[1];
        let want = settled * ((1.0 - left(rows as f64, h)) / q).min(1.0);
        let got = m.gain_w[0][1];
        assert!((got / want - 1.0).abs() < 1e-12, "{rows}: {got} {want}");
    }
}

/// A state with no count of its rows, or none that is a share of what it
/// holds, is read as a long history; and a trend that never forgets has no
/// clock to read, and stands.
#[test]
fn a_state_without_a_count_is_a_long_history() {
    let (_, state) = saved(&cfg(20.0), 1.0, 50.0, 5, 2);
    let settled = 1.0 / (1.0 - left(1.0, 80.0));
    for count in [0.0, f64::NAN, f64::INFINITY] {
        let mut state = state.clone();
        let ModelState::Holt(m) = &mut state.model else {
            unreachable!()
        };
        m.w_trend[0] = count;
        let Ok(mut m) = Holt::restore(&state) else {
            assert!(count != 0.0, "a number is no damage");
            continue;
        };
        m.step(&[], &[Some(1.0)], 1.0, 50.0);
        let want = settled * left(1.0, 80.0) + 1.0;
        assert!((m.gain_w[0][1] / want - 1.0).abs() < 1e-12, "{count}");
    }
    let frozen = HoltCfg {
        trend_half_life: f64::INFINITY,
        initial_trend: vec![0.5],
        ..cfg(20.0)
    };
    let mut old = Old::new(&frozen);
    for i in 0..5 {
        old.step(Some(3.0), f64::from(i.min(1)), 50.0);
    }
    let mut m = Holt::restore(&old.state()).unwrap();
    for _ in 0..5 {
        m.step(&[], &[Some(9.0)], 1.0, 50.0);
        m = Holt::restore(&m.state()).unwrap();
    }
    assert_eq!(m.trend[0], 0.5);
}
