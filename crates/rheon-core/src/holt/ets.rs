//! `holt`'s fixed forms of seasonal exponential smoothing (task 488): an
//! additive or multiplicative season, a damped additive trend, and the
//! known and heuristic starts. The module docs of `holt` state the update.
//!
//! Each form's arithmetic follows statsmodels' `ExponentialSmoothing`
//! (`holtwinters/model.py`, `_predict`), operation for operation, at a
//! step of one clock unit and a weight of 1, where every gain below is the
//! fixed one to the bit: `w·a/(λ + w·a)` with `a = 1 − λ` is `a` exactly,
//! since `λ + fl(1 − λ)` rounds to 1.

use serde::{Deserialize, Serialize};

use super::{
    HOLT_MAX_STATE_BYTES, Holt, HoltCfg, HoltSeason, HoltStart, slope_clock, slopes_gathered_over,
};
use crate::ClockValue;

/// The buckets the heuristic start holds for a target, until it has the
/// seasons its definition reads: each bucket's value (the weighted mean of
/// its rows), weight (theirs summed), step (the clock from the last row of
/// the bucket before to its own last row), decayed clock (its last row's)
/// and phase. Without a season each row is its own.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Held {
    pub(crate) y: Vec<f64>,
    pub(crate) w: Vec<f64>,
    pub(crate) step: Vec<f64>,
    pub(crate) at: Vec<f64>,
    pub(crate) phase: Vec<u32>,
}

/// The bytes one held row takes as msgpack writes it: four doubles at 9
/// bytes and a phase at up to 5.
const HELD_ROW_BYTES: u64 = 4 * 9 + 5;

/// The bytes the field names of a state take beside its numbers, which the
/// file writes as a map: the config's and the model's, measured at under
/// 1.5 KB.
const NAMES: u64 = 2048;

impl Held {
    /// A hold sized for `rows`, so it never grows past them by doubling.
    fn with_capacity(rows: usize) -> Self {
        Self {
            y: Vec::with_capacity(rows),
            w: Vec::with_capacity(rows),
            step: Vec::with_capacity(rows),
            at: Vec::with_capacity(rows),
            phase: Vec::with_capacity(rows),
        }
    }

    /// Hold a row: `y` at weight `w`, `s` clock units after the last held
    /// row, at decayed clock `at` and phase `p`. With a season, `half` is
    /// half its span, and a row of the last held row's phase less than
    /// `half` after it is in its bucket and joins it: two rows of one phase
    /// in different buckets are at least `(m − 1)·P/m ≥ P/2` apart, and
    /// two in one bucket less than `P/m ≤ P/2`, at every `m ≥ 2`. The clock
    /// is the one the model is stepped on, so a gap past `gap_cap` reads
    /// as the cap here too. The bucket's value moves to the weighted mean
    /// of its rows, its weight is theirs summed, and its step and clock run
    /// to the row's; a row in a new bucket is held as it comes, so at one
    /// row a bucket every bucket is its row to the bit.
    fn join(&mut self, y: f64, w: f64, s: f64, at: f64, p: u32, half: Option<f64>) {
        let last = self.phase.len().checked_sub(1);
        if let (Some(half), Some(k)) = (half, last)
            && self.phase[k] == p
            && s < half
        {
            // Every held row has a weight above 0 (one of 0 is not held),
            // so the sum is above 0 and the share at most 1.
            let total = self.w[k] + w;
            self.y[k] += (y - self.y[k]) * (w / total);
            self.w[k] = total;
            self.step[k] += s;
            self.at[k] = at;
            return;
        }
        self.y.push(y);
        self.w.push(w);
        self.step.push(s);
        self.at.push(at);
        self.phase.push(p);
    }

    /// The hold with any rows of one bucket joined ([`Self::join`]), sized
    /// at `rows`: itself where none are, as in every hold this model has
    /// joined as it went, so only a state saved before the rows were joined
    /// by bucket is rebuilt.
    fn joined(self, half: Option<f64>, rows: usize) -> Self {
        let Some(h) = half else {
            return self;
        };
        let joins =
            (1..self.y.len()).any(|i| self.phase[i] == self.phase[i - 1] && self.step[i] < h);
        if !joins {
            return self;
        }
        let mut out = Self::with_capacity(rows);
        for i in 0..self.y.len() {
            out.join(
                self.y[i],
                self.w[i],
                self.step[i],
                self.at[i],
                self.phase[i],
                half,
            );
        }
        out
    }
}

/// `0.5^(s/h)`, the decay over `s` clock units at half-life `h`; an
/// infinite half-life forgets nothing. The helper `holt` has always used.
fn decay(s: f64, h: f64) -> f64 {
    if h.is_infinite() {
        1.0
    } else {
        (-(s / h)).exp2()
    }
}

/// The gain of a weighted mean whose held weight is the one a stream of
/// unit rows at this step saturates at, `1/(1 − λ)`: `w·a/(λ + w·a)`,
/// `a = 1 − λ`. At `w = 1` it is `a` to the bit. `1 − λ` keeps a relative
/// error of about `ε / (1 − λ)`: `2.5e-6` of a gain of `7e-12` at a step
/// of `1e-11` half-lives, where the gain moves nothing a reader sees.
fn fixed_gain(lam: f64, w: f64) -> f64 {
    let a = 1.0 - lam;
    let wa = w * a;
    wa / (lam + wa)
}

/// The gain of a weighted mean of the observations, `w / (λ·W + w)`, and
/// the weight it then holds, `λ·W + w`, from the weight `held` it held
/// before the step (`W`, decayed by `λ` over the step): a seasonal value's.
/// A known start is a state whose weight is saturated, not a different
/// estimator (a fitted one's is its held visits', [`Holt::weigh_start`]): a phase's weight not yet set (NaN) starts at its
/// first learned visit, a season after the start, at the saturation of
/// `bucket` a visit, `bucket/(1 − λ)`, the weight one bucket's rows carry
/// ([`Holt::bucket_weight`]); infinite where `λ` is 1, which then never
/// moves. So one unit row a visit reads the fixed gain `1 − λ` (to the bit:
/// at that saturation and `w = 1` the fixed gain is taken and the weight
/// stays), and rows that share a bucket each count, as in the warm form,
/// where a gain read from the elapsed clock alone gave all but the first of
/// them nothing: `√r` times the error at `r` rows a bucket.
fn mean_gain(lam: f64, w: f64, held: f64, bucket: f64) -> (f64, f64) {
    let sat = 1.0 / (1.0 - lam);
    let held = if held.is_nan() { bucket * sat } else { held };
    if w == 1.0 && held.to_bits() == sat.to_bits() {
        return (fixed_gain(lam, w), held);
    }
    let next = lam * held + w;
    if next.is_nan() || next <= 0.0 || next.is_infinite() {
        return (if next.is_infinite() { 0.0 } else { 1.0 }, next);
    }
    (w / next, next)
}

/// The level's weighted mean under a fixed form, and what it holds.
///
/// A known start is the state of a fit that has long run on rows
/// like the ones to come, so its weight is the rows' own, settled: with `A`
/// the weight of the rows learned since the start, decayed, and `T` the clock
/// since the start stood, those rows fill `u = 1 − λ^T` of the span a settled
/// weight covers, and the whole of it weighs `W = A/u`. Neither the clock's
/// unit nor the weights' is read into it, and as `u` goes to 1 the start is
/// forgotten and `W` is the warm start's. A fitted start has `u = 1` from
/// the row it is fitted at, its rows being all it has ([`Holt::weigh_start`]).
struct LevelMean {
    /// The gain on the row, `w/W = w·u/A`: at most `u`, since `A ≥ w`.
    gain: f64,
    /// `A`, `u` and `W` after the row.
    rows: f64,
    share: f64,
    weight: f64,
}

/// The level's mean at a row of weight `w > 0` a step of decay `lam` after
/// the last: `A' = λ·A + w`, `u' = u + (1 − λ)·(1 − u)`, `W' = A'/u'`. A row of
/// weight 1 where the weight held is what such rows at this step settle at,
/// `1/(1 − λ)` to the bit, or is not yet set (NaN), keeps it and reads the
/// fixed gain `1 − λ` to the bit, statsmodels' recursion. A share still 0, a
/// step the decay rounds to 1 over, says nothing of the rows' rate: the level
/// is held and the weight stays unset.
fn level_mean(lam: f64, w: f64, rows: f64, share: f64, held: f64) -> LevelMean {
    let a = 1.0 - lam;
    let rows = lam * rows + w;
    let share = share + a * (1.0 - share);
    let sat = 1.0 / a;
    let (gain, weight) = if share <= 0.0 {
        (0.0, held)
    } else if w == 1.0 && (held.is_nan() || held.to_bits() == sat.to_bits()) {
        (fixed_gain(lam, w), sat)
    } else {
        let weight = rows / share;
        (w / weight, weight)
    };
    LevelMean {
        gain,
        rows,
        share,
        weight,
    }
}

/// The trend's gain under a fixed form, and it a clock unit, for a slope
/// measured over a step of `s` and counted at `c` ([`slope_clock`]):
/// `h = c/(λ·V + c)`, `V` the clock the trend's slopes counted, decayed, and
/// the clock then held. No weight is
/// in it: a row's is in how far it moved the level. The clock starts
/// saturated at the first learned step, `c/(1 − λ)`, which is about
/// `half-life/ln 2` whatever that step is, up to the cap, so steps of one size read `1 − λ`
/// to the bit; a first step of no clock sets none, and moves no trend. The
/// gain a clock unit, `h/s`, is what the level's move is multiplied
/// by: it stays in range where the slope, a move over a step as small as
/// `1e-300`, does not.
fn slope_gain(lam: f64, s: f64, c: f64, held: f64) -> (f64, f64, f64) {
    if held.is_nan() && lam >= 1.0 {
        return (0.0, 0.0, held);
    }
    let sat = c / (1.0 - lam);
    let held = if held.is_nan() { sat } else { held };
    if held.to_bits() == sat.to_bits() {
        let h = 1.0 - lam;
        return (h, h / s, held);
    }
    let next = lam * held + c;
    if !next.is_finite() {
        // A step past the doubles teaches nothing, and the clock held stays.
        return (0.0, 0.0, held);
    }
    let unit = if c < s { c / s / next } else { 1.0 / next };
    (c / next, unit, next)
}

/// The values the heuristic start reads for a season of `m`: statsmodels'
/// `k` seasons, the fewer of 5 and the values', raised to leave 10
/// seasonally adjusted values (`10 + 2⌊m/2⌋`). Increasing in `m`: 10, 12,
/// 15, then `5m`.
fn start_rows_of(m: usize) -> usize {
    let m = m.max(1);
    // Saturating (review 584, X3-4): a season of 2^62 wrapped `5 m` and
    // the bytes to a few, and the build then asked for 2^62 values.
    let min_obs = (m / 2).saturating_mul(2).saturating_add(10);
    5.max(min_obs.div_ceil(m)).saturating_mul(m)
}

impl HoltCfg {
    /// Whether this config is one of the fixed forms: a start other than
    /// the warm one.
    pub(crate) fn fixed(&self) -> bool {
        self.start != HoltStart::Warm
    }

    /// `P`, the season's span in clock units.
    pub(crate) fn span(&self) -> f64 {
        if self.period > 0.0 {
            self.period
        } else {
            self.season_periods as f64
        }
    }

    /// The step the initial states stand before the first row: a season's
    /// bucket, `P/m`, or one clock unit without a season.
    pub(crate) fn first_step(&self) -> f64 {
        if self.season == HoltSeason::None {
            1.0
        } else {
            self.span() / self.season_periods as f64
        }
    }

    /// The rows the heuristic start reads: statsmodels' `k` seasons, the
    /// fewer of 5 and the rows', raised to leave 10 seasonally adjusted
    /// values (`10 + 2⌊m/2⌋` rows), which is 6 at `m = 2`; 10 rows without
    /// a season.
    pub fn start_rows(&self) -> usize {
        if self.season == HoltSeason::None {
            return 10;
        }
        start_rows_of(self.season_periods)
    }

    /// The bytes the state holds at most as msgpack writes it, the
    /// heuristic start's rows included: per target, the level's, the
    /// trend's and the line fit's ten doubles and a flag, the `m` seasonal
    /// values with their clocks and weights, and the held rows; and the
    /// field names. The held rows' vectors are sized at the start's rows,
    /// so memory does not pass it by a vector's doubling either.
    pub fn state_bytes(&self) -> u64 {
        let m = if self.season == HoltSeason::None {
            0
        } else {
            self.season_periods as u64
        };
        let held = if self.start == HoltStart::Heuristic {
            (self.start_rows() as u64).saturating_mul(HELD_ROW_BYTES)
        } else {
            0
        };
        let per_target = m.saturating_mul(27).saturating_add(91).saturating_add(held);
        NAMES.saturating_add((self.n_targets as u64).saturating_mul(per_target))
    }

    fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(HOLT_MAX_STATE_BYTES)
    }

    /// The fixed forms' refusals: a form refused beside a start that has no
    /// definition for it, a parameter beside a form that does not read it,
    /// initial states of the wrong shape, and a state past its cap.
    pub(crate) fn validate_forms(&self, no: &mut crate::Refusals) {
        let seasonal = self.season != HoltSeason::None;
        let damped = self.damping_half_life.is_finite();
        if self.start == HoltStart::Warm && (seasonal || damped) {
            no.refuse(format!(
                "holt: a {} has no warm start: the weighted means' first rows confound the \
                 level with {}. Set start to \"known\" with the initial states, or to \
                 \"heuristic\".",
                if seasonal { "season" } else { "damped trend" },
                if seasonal {
                    "the seasonal values"
                } else {
                    "a trend the damping has not yet shrunk"
                },
            ));
        }
        if seasonal {
            if self.season_periods < 2 {
                no.refuse(format!(
                    "holt: seasonal_periods must be at least 2, but it is {}. Give the number \
                     of values a season is held in.",
                    self.season_periods
                ));
            }
            if !(self.period >= 0.0 && self.period.is_finite()) {
                no.refuse(format!(
                    "holt: period must be a positive number of clock units, but it is \
                     {}. Give the season's span, or leave it out for seasonal_periods clock \
                     units.",
                    self.period
                ));
            }
            if self.seasonal_half_life <= 0.0 || self.seasonal_half_life.is_nan() {
                no.refuse(format!(
                    "holt: seasonal_half_life must be above 0, but it is {}. Set it to a \
                     positive number of clock units, or to inf to hold the seasonal values \
                     where they start.",
                    self.seasonal_half_life
                ));
            }
        } else {
            if self.season_periods != 0 || self.period != 0.0 {
                no.refuse(
                    "holt: seasonal_periods and period size a season, but seasonal is \
                     not set. Set seasonal to \"add\" or \"mul\", or leave them out.",
                );
            }
            if !self.seasonal_half_life.is_infinite() || self.seasonal_half_life < 0.0 {
                no.refuse(
                    "holt: seasonal_half_life sets how fast the seasonal values forget, but \
                     seasonal is not set. Set seasonal to \"add\" or \"mul\", or leave \
                     seasonal_half_life out.",
                );
            }
        }
        if self.damping_half_life <= 0.0 || self.damping_half_life.is_nan() {
            no.refuse(format!(
                "holt: damping_half_life must be above 0, but it is {}. Set it to a positive \
                 number of clock units, or to inf for an undamped trend.",
                self.damping_half_life
            ));
        } else if damped && !self.trend {
            no.refuse(
                "holt: damping_half_life damps the trend, but trend=False holds the trend at 0. \
                 Leave damping_half_life out, or set trend to True.",
            );
        }
        self.validate_initial(no);
        if self.max_state_bytes == Some(0) {
            no.refuse(
                "holt: max_state_bytes must be above 0, but it is 0. Give the bytes the \
                 state may hold, or leave it out for 256 KB.",
            );
            return;
        }
        let bytes = self.state_bytes();
        if bytes > self.cap() {
            let raise = format!(", or {}", crate::cap_words::raise_at_least_clause(bytes));
            no.refuse(format!(
                "holt: its state would hold {bytes} bytes, past {}, with {} \
                 targets, seasonal_periods {}{}. Lower seasonal_periods{raise}.",
                crate::cap_words::cap_of(self.cap()),
                self.n_targets,
                self.season_periods,
                if self.start == HoltStart::Heuristic {
                    format!(" and the heuristic start's {} held rows", self.start_rows())
                } else {
                    String::new()
                },
            ));
        }
    }

    fn validate_initial(&self, no: &mut crate::Refusals) {
        let given = !self.initial_level.is_empty()
            || !self.initial_trend.is_empty()
            || !self.initial_seasonal.is_empty();
        if self.start != HoltStart::Known {
            if given {
                no.refuse(
                    "holt: initial_level, initial_trend and initial_seasonal are the known \
                     start's states, but start is not \"known\". Set start to \"known\", or \
                     leave them out.",
                );
            }
            return;
        }
        let n = self.n_targets;
        if self.initial_level.len() != n {
            no.refuse(format!(
                "holt: the known start needs initial_level for each of the {n} targets, but it \
                 has {}. Give one level a target.",
                self.initial_level.len()
            ));
        }
        let want_trend = if self.trend { n } else { 0 };
        if self.initial_trend.len() != want_trend {
            no.refuse(if self.trend {
                format!(
                    "holt: the known start needs initial_trend for each of the {n} targets, but \
                     it has {}. Give one trend a target.",
                    self.initial_trend.len()
                )
            } else {
                "holt: initial_trend is the trend's start, but trend=False holds the trend at \
                 0. Leave initial_trend out."
                    .to_string()
            });
        }
        let m = if self.season == HoltSeason::None {
            0
        } else {
            self.season_periods
        };
        let want = if m == 0 { 0 } else { n };
        if self.initial_seasonal.len() != want || self.initial_seasonal.iter().any(|s| s.len() != m)
        {
            no.refuse(if m == 0 {
                "holt: initial_seasonal is the season's start, but seasonal is not set. Leave \
                 initial_seasonal out."
                    .to_string()
            } else {
                format!(
                    "holt: the known start needs initial_seasonal for each of the {n} targets, \
                     {m} values each (seasonal_periods), phase 0 first. Give one list of {m} a \
                     target."
                )
            });
        }
        let all = self
            .initial_level
            .iter()
            .chain(&self.initial_trend)
            .chain(self.initial_seasonal.iter().flatten());
        if all.clone().any(|v| !v.is_finite()) {
            no.refuse(
                "holt: the known start's states must be numbers, but one is not finite. Give \
                 finite initial values.",
            );
        }
        if self.season == HoltSeason::Mul
            && (self.initial_level.iter().any(|&v| v <= 0.0)
                || self.initial_seasonal.iter().flatten().any(|&v| v <= 0.0))
        {
            no.refuse(
                "holt: a multiplicative season needs its level and every seasonal factor above \
                 0, but an initial one is 0 or below. Give positive initial values, or set \
                 seasonal to \"add\".",
            );
        }
    }
}

impl Holt {
    /// The state a fixed form starts in: the known start's states, set and
    /// seen, or the heuristic start's empty holds. The warm start is the
    /// state as built.
    pub(super) fn started(mut self) -> Self {
        if !self.cfg.fixed() {
            return self;
        }
        let n = self.cfg.n_targets;
        let m = if self.cfg.season == HoltSeason::None {
            0
        } else {
            self.cfg.season_periods
        };
        let (one, seasonal) = match self.cfg.season {
            HoltSeason::Mul => (1.0, true),
            HoltSeason::Add => (0.0, true),
            HoltSeason::None => (0.0, false),
        };
        self.season = if seasonal {
            vec![vec![one; m]; n]
        } else {
            Vec::new()
        };
        self.season_at = if seasonal {
            vec![vec![f64::NAN; m]; n]
        } else {
            Vec::new()
        };
        // Each phase's weight is set at its first visit, saturated at a
        // visit a season (`mean_gain`).
        self.season_w = self.season_at.clone();
        // The level's and the trend's are set at the first learned step
        // (`level_mean`, `slope_gain`).
        self.gain_w = vec![[f64::NAN; 2]; n];
        // The initial states stand one step before the first row.
        self.since = vec![self.cfg.first_step(); n];
        // The line fit is the warm start's; a fixed form keeps none.
        self.fit_weight.clear();
        self.fit_age.clear();
        self.fit_spread.clear();
        match self.cfg.start {
            HoltStart::Known => {
                self.level.clone_from(&self.cfg.initial_level);
                if self.cfg.trend {
                    self.trend.clone_from(&self.cfg.initial_trend);
                }
                if seasonal {
                    self.season.clone_from(&self.cfg.initial_seasonal);
                }
                self.seen = vec![true; n];
            }
            HoltStart::Heuristic => {
                let rows = self.cfg.start_rows();
                self.held = (0..n).map(|_| Held::with_capacity(rows)).collect();
            }
            HoltStart::Warm => {}
        }
        self
    }

    /// Whether the fixed forms' vectors have the config's shape: none at
    /// all under the warm start, else a season's `n × m` values and clocks
    /// and the heuristic start's `n` holds (empty once every start is fit).
    pub(super) fn fixed_shape_ok(&self) -> bool {
        let n = self.cfg.n_targets;
        if !self.cfg.fixed() {
            return self.season.is_empty()
                && self.season_at.is_empty()
                && self.season_w.is_empty()
                && self.gain_w.is_empty()
                && self.held.is_empty();
        }
        let m = self.cfg.season_periods;
        let grid = |v: &Vec<Vec<f64>>| {
            if self.cfg.season == HoltSeason::None {
                v.is_empty()
            } else {
                v.len() == n && v.iter().all(|r| r.len() == m)
            }
        };
        let held_ok = self.held.iter().all(|h| {
            let k = h.y.len();
            [h.w.len(), h.step.len(), h.at.len(), h.phase.len()]
                .iter()
                .all(|&l| l == k)
                && k < self.cfg.start_rows()
                && h.phase.iter().all(|&p| (p as usize) < m.max(1))
        });
        // A target not yet seen under the heuristic start is read from its
        // hold: one a target wherever any is unseen.
        let holds = self.cfg.start != HoltStart::Heuristic
            || self.seen.iter().all(|s| *s)
            || self.held.len() == n;
        grid(&self.season)
            && grid(&self.season_at)
            && grid(&self.season_w)
            && (self.held.is_empty() || self.held.len() == n)
            && holds
            && held_ok
            && self.w_level.len() == n
            && self.w_trend.len() == n
            && self.gain_w.len() == n
            && self
                .gain_w
                .iter()
                .all(|[l, b]| (l.is_nan() || *l > 0.0) && *b != 0.0)
    }

    /// The level's weight of a state a release before schema 76 saved, which
    /// began at one row of weight 1 a first step and was kept with the rows'
    /// own: `W = λ^T/(1 − λ) + A`. It is read as the settled weight of the
    /// state's rows, so the share of a settled span they fill is `u = A/W`
    /// and the fit goes on from the very weight it holds. Under a known start
    /// the clock since the start is in the state, and a `W` above what the
    /// rows can hold over it, `A/(1 − λ^T)`, is cut to that: hourly rows on a
    /// clock in seconds had begun 3,600 times too heavy. Past rounding only,
    /// so a settled weight keeps its bits and the gain at it its own. Under a
    /// heuristic start that clock is what the weight itself says
    /// ([`Self::read_young_start`]).
    pub(super) fn read_level_weights(&mut self) {
        for j in 0..self.cfg.n_targets {
            let (rows, held) = (self.w_level[j], self.gain_w[j][0]);
            if self.cfg.start == HoltStart::Heuristic && self.read_young_start(j) {
                continue;
            }
            let share = rows / held;
            let share = if share.is_finite() && share > 0.0 {
                share.min(1.0)
            } else {
                0.0
            };
            let filled = if self.cfg.start == HoltStart::Known && share > 0.0 {
                // `since` begins at the first step, so this is the clock from
                // where the start stands to the last row learned.
                let since_start = self.cfg.first_step() + self.clock - self.since[j];
                1.0 - decay(since_start, self.cfg.level_half_life)
            } else {
                0.0
            };
            // A known start's slope, still to be put on the clock, has the
            // share's place, and the share is `A/W` again when it is.
            let waits = self.cfg.start == HoltStart::Known && self.gain_w[j][1] < 0.0;
            let u = if filled > share * (1.0 + 1e-9) {
                self.gain_w[j][0] = rows / filled;
                filled
            } else {
                share
            };
            if !waits {
                self.w_trend[j] = u;
            }
            if self.cfg.start == HoltStart::Known && self.cfg.season != HoltSeason::None {
                self.cut_season_weights(j, self.gain_w[j][0]);
            }
        }
    }

    /// The clock behind a known start's slope in such a state, which counted
    /// its slopes by rows: the count held, `V`, begun at `1/(1 − λ^s₁)` over the
    /// target's first learned step `s₁`, and the rows' own, `n`, in `w_trend`.
    /// The slope is the rows' by the share `q = n/V`, as the level is by `A/W`,
    /// and `−q` stays in the count's place until a step says what a settled
    /// clock is ([`Self::fixed_slope_clock`]). They covered the clock `t` from
    /// the first of them, of which `1 − λ^t` goes to `w_trend`. That is not the
    /// stream's clock where the target's first values were null: `s₁` runs over
    /// theirs. What is left of the start is `V − n = λ^T/(1 − λ^s₁)`, `T = s₁ + t`
    /// the clock since it stood, so `λ^t = λ^T·(V − n)/(V − n − λ^T)`. Where that
    /// is lost in the counts' rounding, [`Self::covered_by_weights`] says.
    pub(super) fn read_known_slope(&mut self, j: usize) {
        let (rows, held) = (self.w_trend[j], self.gain_w[j][1]);
        let h = self.cfg.trend_half_life;
        // No count is no share: the smallest, which reads as the whole of a
        // settled clock.
        self.gain_w[j][1] = -(rows / held).clamp(f64::MIN_POSITIVE, 1.0);
        let covered = (self.clock - self.since[j]).max(0.0);
        let latest = decay(covered, h);
        let since_start = decay(covered + self.cfg.first_step(), h);
        let left = held - rows;
        let began = left - since_start;
        // The two counts round apart by some 1e-16 of themselves for each row
        // the half-life remembers.
        let from_first = if began > held * 1e-11 {
            // Not before the stream's first row, nor after the target's last.
            since_start * left / began
        } else {
            decay(self.covered_by_weights(j, rows, covered), h)
        };
        self.w_trend[j] = 1.0 - from_first.clamp(latest, 1.0);
    }

    /// The clock a target's rows cover, from the first of them to the last, in
    /// a state with nothing of its start left: the stream's, `most`, but where
    /// both its weights say it began late. Of the stream's rows, all at the
    /// level's half-life `h_l`, those in the last `t` units weigh the share
    /// `1 − λ_l^t`: one it missed nothing of is as old as the stream. And the
    /// weight of its own at `h_l` over their count at the trend's `h_b`
    /// falls from 1 as they age, `h_l(1 − λ_l^t)/(h_b(1 − λ_b^t))` on rows
    /// evenly spread, where nulls here and there lower the first alone. The
    /// longer of the two is read, since a long history taken for a young one
    /// loses what it has learned.
    fn covered_by_weights(&self, j: usize, count: f64, most: f64) -> f64 {
        let (hl, hb) = (self.cfg.level_half_life, self.cfg.trend_half_life);
        let own = self.w_level[j] * decay(self.since[j], hl);
        let missed = 1.0 - own / self.w_sum;
        if !(hl.is_finite() && hb.is_finite() && hl != hb && missed > 1e-9) {
            return most;
        }
        let of_the_stream = -hl * missed.log2();
        let ratio = self.w_level[j] / count;
        // `1 − λ^t` in units of what it is at a short `t`, so 1 at 0.
        let filled = |t: f64, h: f64| -(-(t / h) * std::f64::consts::LN_2).exp_m1() * h;
        let younger = |t: f64| {
            let at = filled(t, hl) / filled(t, hb);
            if hl < hb { at > ratio } else { at < ratio }
        };
        let (mut low, mut high) = (0.0, most);
        if younger(most) {
            return most;
        }
        for _ in 0..60 {
            let mid = 0.5 * (low + high);
            if younger(mid) {
                low = mid;
            } else {
                high = mid;
            }
        }
        of_the_stream.max(high).min(most)
    }

    /// Such a state of a heuristic start, read as a start is weighed now
    /// ([`Self::weigh_start`]) while the weight it began with is still in it:
    /// the part that is not its rows', `W − A = λ^T/(1 − λ)`, gives `λ^T`, and
    /// so the clock `T` since the start, which such a state does not keep
    /// otherwise. The level then weighs its rows, the trend the share of a
    /// settled clock that the rows covered, `1 − λ_b^t` with `t` the clock from
    /// the first of them, and light rows' seasonal values are cut
    /// to those rows' settled weight. Returns false, changing nothing, where
    /// `λ^T` has decayed to rounding, and the state is a long history, or
    /// where the level never forgets, and holds no clock.
    fn read_young_start(&mut self, j: usize) -> bool {
        let (rows, h) = (self.w_level[j], self.cfg.level_half_life);
        let left = (self.gain_w[j][0] - rows) * (1.0 - decay(self.cfg.first_step(), h));
        if !(self.seen[j] && h.is_finite() && rows > 0.0 && left > 1e-9 && left < 1.0) {
            return false;
        }
        self.w_trend[j] = 1.0;
        self.gain_w[j][0] = rows;
        if self.cfg.trend_half_life.is_finite() && self.gain_w[j][1] < 0.0 {
            // From the first held row: over the step before it, where the
            // states stand, there was no row to read a slope from.
            let seen = -h * left.log2() - self.cfg.first_step();
            let share = 1.0 - decay(seen.max(0.0), self.cfg.trend_half_life);
            self.gain_w[j][1] = -share.max(f64::MIN_POSITIVE);
        }
        if self.cfg.season != HoltSeason::None {
            self.cut_season_weights(j, rows / (1.0 - left));
        }
        true
    }

    /// The seasonal weights of a state before schema 76 began at one row of
    /// weight 1 a visit too, and nothing reads a phase's rate again once it is
    /// learned: under rows that weigh less than that a bucket, by their settled
    /// weight on the level, `level`, each learned phase's is cut to what a
    /// phase begins at now. Unlearned ones (NaN) stay unset.
    fn cut_season_weights(&mut self, j: usize, level: f64) {
        let bucket = self.bucket_weight(level, 1.0);
        if bucket >= 1.0 - 1e-9 {
            return;
        }
        let steady = bucket / (1.0 - decay(self.cfg.span(), self.cfg.seasonal_half_life));
        for held in &mut self.season_w[j] {
            if *held > steady {
                *held = steady;
            }
        }
    }

    /// Whether the trend's weights are ones a state can hold: a number, below
    /// 0 where a release before counted it by rows; and under a fixed form of
    /// this schema, the share of a settled span the level's rows have filled
    /// or a loaded slope's rows cover,
    /// in `[0, 1]`, where one before (`by_rows`) held a count nothing read.
    pub(super) fn trend_weights_ok(&self, by_rows: bool) -> bool {
        if self.cfg.fixed() && !by_rows {
            self.w_trend.iter().all(|u| (0.0..=1.0).contains(u))
        } else {
            self.w_trend.iter().all(|w| w.is_finite())
        }
    }

    /// Each hold's vectors sized at the start's rows, as a new one is, so a
    /// loaded state's do not grow by doubling past them.
    pub(super) fn reserve_held(&mut self) {
        let rows = self.cfg.start_rows();
        for h in &mut self.held {
            let more = rows.saturating_sub(h.y.len());
            h.y.reserve_exact(more);
            h.w.reserve_exact(more);
            h.step.reserve_exact(more);
            h.at.reserve_exact(more);
            h.phase.reserve_exact(more);
        }
    }

    /// Whether a target's heuristic start still holds rows, and so reports
    /// nothing: the model's own warm-up.
    pub fn starting(&self) -> bool {
        self.cfg.start == HoltStart::Heuristic && self.seen.iter().any(|s| !s)
    }

    /// Whether the start is the heuristic one, which holds each target's
    /// first rows ([`Self::starting`]).
    pub fn heuristic_start(&self) -> bool {
        self.cfg.start == HoltStart::Heuristic
    }

    /// Whether the last step left a row unlearned because a multiplicative
    /// form's target, or the level or seasonal factor its update would
    /// make, was 0 or below.
    pub fn not_positive(&self) -> bool {
        self.not_positive
    }

    /// Target `j`'s seasonal values, phase 0 first; empty without a season.
    pub fn seasonal(&self, j: usize) -> &[f64] {
        self.season.get(j).map_or(&[], Vec::as_slice)
    }

    /// The row's raw clock: the one handed, else the model's own clock
    /// `d` units on.
    fn row_clock(&self, d: f64) -> ClockValue {
        self.next_clock.unwrap_or(ClockValue::F64(self.clock + d))
    }

    /// The season's phase of a row at raw clock `c`: `⌊m·(c − c₀)/P⌋ mod m`,
    /// in integers on a temporal or an integer clock whose `P` is a whole
    /// number of its units, else in doubles. 0 before the origin is set
    /// (the first row, which sets it) and without a season.
    pub(crate) fn phase(&self, c: ClockValue) -> usize {
        let m = self.cfg.season_periods;
        if self.cfg.season == HoltSeason::None || m == 0 {
            return 0;
        }
        let Some(o) = self.origin else {
            return 0;
        };
        let p = self.cfg.span();
        let int = |c: i64, o: i64, per: f64| -> Option<usize> {
            // A whole period, in integers: exact at any clock's size.
            (per.fract() == 0.0 && per >= 1.0 && per < 2f64.powi(62)).then(|| {
                let num = (m as i128) * (i128::from(c) - i128::from(o));
                num.div_euclid(per as i128).rem_euclid(m as i128) as usize
            })
        };
        let float = |x: f64| -> usize {
            let k = (x * m as f64 / p).floor();
            let r = k.rem_euclid(m as f64);
            if r.is_finite() { r as usize % m } else { 0 }
        };
        match (c, o) {
            (ClockValue::Ns(c), ClockValue::Ns(o)) => int(c, o, p * 1e9)
                .unwrap_or_else(|| float((i128::from(c) - i128::from(o)) as f64 * 1e-9)),
            (ClockValue::I64(c), ClockValue::I64(o)) => {
                int(c, o, p).unwrap_or_else(|| float((i128::from(c) - i128::from(o)) as f64))
            }
            (c, o) => float(c.seconds() - o.seconds()),
        }
    }

    /// The phase anchor of a clock column of `c`'s kind: the epoch, or on a
    /// temporal clock whose period is a whole number of weeks, Monday
    /// 1970-01-05.
    fn anchor(&self, c: ClockValue) -> ClockValue {
        const WEEK: f64 = 7.0 * 86_400.0;
        let weeks = self.cfg.span() / WEEK;
        match c {
            ClockValue::Ns(_) if weeks.fract() == 0.0 && weeks >= 1.0 => {
                ClockValue::Ns(4 * 86_400 * 1_000_000_000)
            }
            ClockValue::Ns(_) => ClockValue::Ns(0),
            ClockValue::I64(_) => ClockValue::I64(0),
            _ => ClockValue::F64(0.0),
        }
    }

    /// `φ_s = Σ_{i=1..s} φ^i = φ·(1 − φ^s)/(1 − φ)`, the steps of trend a
    /// damped trend adds over `s` clock units; `s` undamped. `1 − φ^s` is
    /// formed as `−expm1(−s·ln2/h)`, not by a subtraction, which lost the
    /// quotient's digits as `h` grew (20% at a half-life of 2.6e15, 30 days
    /// on a nanosecond clock, and `0/0` where `φ` rounds to 1). At `s = 1`
    /// it is `φ` to the bit: both factors are the same call.
    pub(super) fn damped_steps(&self, s: f64) -> f64 {
        let h = self.cfg.damping_half_life;
        if h.is_infinite() {
            return s;
        }
        let phi = decay(1.0, h);
        let r = std::f64::consts::LN_2 / h;
        phi * (libm::expm1(-s * r) / libm::expm1(-r))
    }

    /// Target `j`'s level carried `s` clock units: `L = l + φ_s·b`.
    fn carried(&self, j: usize, s: f64) -> f64 {
        if self.cfg.trend {
            self.level[j] + self.trend[j] * self.damped_steps(s)
        } else {
            self.level[j]
        }
    }

    /// The forecast of target `j`, `s` clock units after its last
    /// observation, at phase `p`: `L ⊙ S[p]`.
    fn forecast(&self, j: usize, s: f64, p: usize) -> f64 {
        let l = self.carried(j, s);
        match self.cfg.season {
            HoltSeason::None => l,
            HoltSeason::Add => l + self.season[j][p],
            HoltSeason::Mul => l * self.season[j][p],
        }
    }

    /// The fixed forms' prediction at step `d`, each seen target's forecast.
    pub(super) fn fixed_predict(&self, d: f64, clock: Option<ClockValue>, pred: &mut [f64]) {
        let m = self.cfg.n_targets;
        let per = 2 * self.cfg.horizons.len();
        let p = self.phase(clock.unwrap_or_else(|| self.row_clock(d)));
        for j in 0..m {
            if self.seen[j] {
                let s = self.since[j] + d;
                pred[j] = self.forecast(j, s, p);
                if per > 0 {
                    let at = m + j * per;
                    self.forecasts_into(j, s, &mut pred[at..at + per]);
                }
            }
        }
    }

    /// The fixed forms' step, after the weight has been read as `holt`
    /// reads it (0 below the smallest normal double).
    pub(super) fn fixed_step(&mut self, y: &[Option<f64>], d: f64, weight: f64, pred: &mut [f64]) {
        let handed = self.next_clock.is_some();
        let c = self.row_clock(d);
        self.next_clock = None;
        self.not_positive = false;
        let m = self.cfg.n_targets;
        let per = 2 * self.cfg.horizons.len();
        let ready = self.ready();
        // The phase origin. On a clock column a season is a function of the
        // clock: phase 0 at `rp.ops.fourier`'s anchor, the epoch (0 on a
        // number clock), or Monday 1970-01-05 where the period is a whole
        // number of weeks, as Polars' `dt.truncate` starts one; so one known
        // pattern means the same hours for groups that start at different
        // ones, and a reset does not rotate it. Without a clock column the
        // first row of positive weight is phase 0.
        if self.origin.is_none() && weight > 0.0 {
            self.origin = Some(if handed { self.anchor(c) } else { c });
        }
        let p = self.phase(c);
        self.clock += d;
        let at = self.clock;
        let mul = self.cfg.season == HoltSeason::Mul;
        for (j, yj) in y.iter().enumerate().take(m) {
            let s = self.since[j] + d;
            if self.seen[j] && ready {
                pred[j] = self.forecast(j, s, p);
                if per > 0 {
                    let slot = m + j * per;
                    self.forecasts_into(j, s, &mut pred[slot..slot + per]);
                }
            }
            let yj = yj.filter(|v| v.is_finite() && weight > 0.0);
            let Some(yj) = yj else {
                self.since[j] = s;
                continue;
            };
            // A multiplicative season divides by the target and by the
            // level: a target of 0 or below is predicted and not learned.
            if mul && yj <= 0.0 {
                self.not_positive = true;
                self.since[j] = s;
                continue;
            }
            if !self.seen[j] {
                self.hold(j, yj, weight, s, at, p);
                continue;
            }
            if self.learn(j, yj, weight, s, at, p) {
                self.since[j] = 0.0;
            } else {
                self.not_positive = true;
                self.since[j] = s;
            }
        }
        self.w_sum = self.w_sum * decay(d, self.cfg.level_half_life) + weight;
    }

    /// One observation of target `j` learned: `y` at weight `w`, `s` clock
    /// units after its last, at decayed clock `at` and phase `p`. Returns
    /// false, changing nothing, where a multiplicative season's level or
    /// factor would not stay above 0.
    fn learn(&mut self, j: usize, y: f64, w: f64, s: f64, at: f64, p: usize) -> bool {
        let lam_l = decay(s, self.cfg.level_half_life);
        let share = if self.gain_w[j][1] < 0.0 && self.cfg.start == HoltStart::Known {
            // A loaded slope waits in the share's place.
            let u = self.w_level[j] / self.gain_w[j][0];
            if u.is_finite() {
                u.clamp(0.0, 1.0)
            } else {
                0.0
            }
        } else {
            self.w_trend[j]
        };
        let mean = level_mean(lam_l, w, self.w_level[j], share, self.gain_w[j][0]);
        let g = mean.gain;
        let gc = 1.0 - g;
        let l_old = self.level[j];
        let big_l = self.carried(j, s);
        // statsmodels' order: `α·y` first, then the season's term, then
        // `(1 − α)·L`.
        let level = match self.cfg.season {
            HoltSeason::None => g * y + gc * big_l,
            HoltSeason::Add => g * y - g * self.season[j][p] + gc * big_l,
            HoltSeason::Mul => g * y / self.season[j][p] + gc * big_l,
        };
        let mut w_phase = f64::NAN;
        let factor = match self.cfg.season {
            HoltSeason::None => f64::NAN,
            season => {
                let since = self.season_at[j][p];
                let gap = if since.is_nan() {
                    self.cfg.span()
                } else {
                    at - since
                };
                let (gs, held) = mean_gain(
                    decay(gap, self.cfg.seasonal_half_life),
                    w,
                    self.season_w[j][p],
                    self.bucket_weight(mean.weight, w),
                );
                w_phase = held;
                let gsc = 1.0 - gs;
                let sp = self.season[j][p];
                if season == HoltSeason::Add {
                    gs * y - gs * big_l + gsc * sp
                } else {
                    gs * y / big_l + gsc * sp
                }
            }
        };
        // Under a multiplicative season the level and the factor divide the
        // next rows: each must stay a positive number. A carried level of 0
        // or below makes the factor infinite or negative, so it is caught
        // here too.
        if self.cfg.season == HoltSeason::Mul
            && !(level > 0.0 && factor > 0.0 && level.is_finite() && factor.is_finite())
        {
            return false;
        }
        if self.cfg.trend {
            // The trend: a weighted mean of the trend carried over the step,
            // `φ^s·b`, and the slope the level moved at, weighed by the
            // clock it was measured over and read in the trend's own units:
            // `(l' − l)·φ^s/φ_s`, which is `(l' − l)/s` undamped.
            // A row the model forecast exactly has `l' − l = φ_s·b`, so its
            // slope is the carried trend `φ^s·b` and the trend does not move,
            // at every step: read as `(l' − l)/s`, a damped trend moved at
            // any step but 1, so a null row or a clock in seconds was not the
            // row clock rescaled. `units` is the slope's `φ^s·s/φ_s`, 1
            // undamped, and at `s = 1` `φ/φ = 1` exactly.
            // Over a step too short for `φ_s` to be a normal double, none
            // included, `units` is its limit, `(1 − φ)/(φ·ln(1/φ))`: a row at
            // the last row's clock moves the trend by what it adds to the
            // level's total move over the clock already gathered.
            let (carry, units) = if self.cfg.damping_half_life.is_finite() {
                let carry = decay(s, self.cfg.damping_half_life);
                let r = std::f64::consts::LN_2 / self.cfg.damping_half_life;
                let units = if s * r < f64::MIN_POSITIVE {
                    r.exp_m1() / r
                } else {
                    carry * s / self.damped_steps(s)
                };
                (carry, units)
            } else {
                (1.0, 1.0)
            };
            let carried_b = self.trend[j] * carry;
            self.trend[j] = if units.is_finite() {
                let lam_b = decay(s, self.cfg.trend_half_life);
                let held = self.gain_w[j][1];
                // Below 0 it is a share that a state counted by rows is read
                // by, now that there is a step to read it at.
                let held = if held < 0.0 {
                    self.fixed_slope_clock(-held, s, self.w_trend[j])
                } else {
                    held
                };
                let c = slope_clock(s, self.cfg.trend_half_life);
                let (h, a_unit, gw_b) = slope_gain(lam_b, s, c, held);
                self.gain_w[j][1] = gw_b;
                a_unit * ((level - l_old) * units) + (1.0 - h) * carried_b
            } else {
                carried_b
            };
        }
        self.level[j] = level;
        self.gain_w[j][0] = mean.weight;
        self.w_level[j] = mean.rows;
        self.w_trend[j] = mean.share;
        if self.cfg.season != HoltSeason::None {
            self.season[j][p] = factor;
            self.season_at[j][p] = at;
            self.season_w[j][p] = w_phase;
        }
        true
    }

    /// The clock behind the trend of a state a release before counted by rows,
    /// at its target's first learned row since the load, `s` after its last and
    /// at the clock `at`, from the `share` the load left
    /// ([`Self::mark_slopes_by_rows`]). A heuristic start's is that share of a
    /// settled clock. Under a known start it is the share `q` of the slope that
    /// is the rows' own ([`Self::read_known_slope`]): they covered the clock
    /// `T`, which weighs `1 − λ^T` of a settled one, so the whole slope weighs
    /// `(1 − λ^T)/q` of it, and at most all. A start that heavy rows, or many a clock unit, had pushed out so
    /// weighs the few rows it was replaced by; on rows of weight 1 a first step
    /// apart `q` is `1 − λ^T`, and the clock settled. The first row's slope was
    /// read over the first step, where no row was, and counted as any other's,
    /// so it stands for one of the rows' steps, of which `s` is one; at a row on
    /// the last one's stamp nothing says what they are, and it counts whole.
    /// `covered` is the share the rows cover from the first one on.
    #[cold]
    #[inline(never)]
    fn fixed_slope_clock(&self, share: f64, s: f64, covered: f64) -> f64 {
        let h = self.cfg.trend_half_life;
        let settled = slopes_gathered_over(f64::INFINITY, s, h);
        if self.cfg.start != HoltStart::Known {
            return share * settled;
        }
        let first = self.cfg.first_step();
        let step = if s > 0.0 { first.min(s) } else { first };
        // `1 − (1 − covered)·λ^step`, whose parts do not cancel.
        let seen = covered - (1.0 - covered) * (-(step / h) * std::f64::consts::LN_2).exp_m1();
        settled * (seen / share).min(1.0)
    }

    /// The weight one bucket's rows carry at the rate the level has seen, from
    /// its weight `level` after a row of weight `w`: the level's covers every
    /// phase's rows, `level·(1 − λ_l^(P/m))` of it the last bucket's. Exactly
    /// 1 where the level holds the constant weight of one row of weight 1 a
    /// bucket, whose product rounds. Where the level holds no weight (no
    /// half-life), or none of it goes in a bucket, it says nothing of the
    /// rate, and the row sets its phase's own unit.
    fn bucket_weight(&self, level: f64, w: f64) -> f64 {
        let a = 1.0 - decay(self.cfg.first_step(), self.cfg.level_half_life);
        if level.to_bits() == (1.0 / a).to_bits() {
            return 1.0;
        }
        let bucket = level * a;
        if bucket.is_finite() && bucket > 0.0 {
            bucket
        } else {
            w
        }
    }

    /// Hold target `j`'s row for the heuristic start, and fit the start
    /// once it holds the buckets the definition reads. A row in the bucket
    /// of the last held one joins it ([`Held::join`]).
    fn hold(&mut self, j: usize, y: f64, w: f64, s: f64, at: f64, p: usize) {
        let half = self.season_half();
        self.held[j].join(y, w, s, at, p as u32, half);
        self.since[j] = 0.0;
        if self.holds_enough(&self.held[j]) {
            self.fit_start(j);
        }
    }

    /// Whether a hold has the buckets the start reads: the start's values
    /// for a season of the `m'` phases its buckets visit
    /// ([`heuristic`]), which is the config's `start_rows` where they visit
    /// every phase, and fewer where some are never visited (25 on rows from
    /// Monday to Friday under 7 values a week, 5 seasons of the 5 visited
    /// days, as the definition reads the series with the empty days taken
    /// out). A season of `v` phases is read at `start_rows_of(v)` buckets,
    /// so a hold of `n` reads at most `v` phases where that is `n`; the
    /// phases are counted only there, the visited ones only growing as
    /// buckets are added, and the count stops past `v`.
    fn holds_enough(&self, held: &Held) -> bool {
        let n = held.y.len();
        let full = self.cfg.start_rows();
        if n >= full {
            return true;
        }
        let m = self.cfg.season_periods;
        if self.cfg.season == HoltSeason::None || m < 2 {
            return false;
        }
        // The most phases a start on `n` values reads: `start_rows_of` is
        // at least `5v` and increasing, so it is at most `n/5`.
        let v = (1..=(n / 5).min(m - 1))
            .rev()
            .find(|&v| start_rows_of(v) <= n)
            .unwrap_or(0);
        if v == 0 || start_rows_of(v) != n {
            return false;
        }
        let mut seen = vec![false; m];
        let mut visited = 0;
        for &p in held.phase.iter().rev() {
            let p = p as usize;
            if !seen[p] {
                seen[p] = true;
                visited += 1;
                if visited > v {
                    return false;
                }
            }
        }
        true
    }

    /// Half a season's span, the clock within which two rows of one phase
    /// are in one bucket ([`Held::join`]); `None` without a season, which
    /// has no buckets.
    fn season_half(&self) -> Option<f64> {
        (self.cfg.season != HoltSeason::None).then(|| self.cfg.span() / 2.0)
    }

    /// statsmodels' `_initialization_heuristic` on target `j`'s held
    /// buckets, then those buckets replayed through the recursion from the
    /// states it gives.
    fn fit_start(&mut self, j: usize) {
        let held = std::mem::take(&mut self.held[j]);
        // The definition reads one value a bucket. A state saved before the
        // held rows were joined by bucket may hold several rows of one
        // bucket: they are joined first, and the start holds on while
        // fewer buckets than the definition reads remain.
        let held = held.joined(self.season_half(), self.cfg.start_rows());
        if !self.holds_enough(&held) {
            self.held[j] = held;
            return;
        }
        let m = self.cfg.season_periods;
        let (level, trend, season, span) = heuristic(
            &held.y,
            &held.phase,
            &held.at,
            self.cfg.season,
            m,
            self.cfg.first_step(),
        );
        // A multiplicative start the rows could not size (a moving average
        // of 0 or below cannot be, since every held value is above 0, but
        // a factor's mean of 0 can only come of an overflow), or a start
        // whose arithmetic overflowed, holds on.
        if !level.is_finite()
            || !trend.is_finite()
            || season.iter().any(|v| !v.is_finite())
            || (self.cfg.season == HoltSeason::Mul
                && (level <= 0.0 || season.iter().any(|&v| v <= 0.0)))
        {
            // Bounded: the oldest bucket goes, and the next bucket held fits
            // again on the buckets after it.
            let mut held = held;
            held.y.remove(0);
            held.w.remove(0);
            held.step.remove(0);
            held.at.remove(0);
            held.phase.remove(0);
            self.held[j] = held;
            return;
        }
        self.level[j] = level;
        if self.cfg.trend {
            self.trend[j] = trend;
        }
        if self.cfg.season != HoltSeason::None {
            self.season[j] = season;
        }
        self.seen[j] = true;
        // The weight of each phase's replayed visits.
        let mut visits = vec![0.0; m];
        for i in 0..held.y.len() {
            // The fitted states stand one step before the first held bucket,
            // as the definition reads them (`heuristic`): the first is
            // learned over that step, not over the clock since the stream
            // began, which leading rows without a value of this target (a
            // later target, a null, a weight of 0) had lengthened, carrying
            // the level that many steps of trend away from the line the
            // definition fitted. Each later bucket is learned over the clock
            // since the one before.
            let step = if i == 0 {
                self.cfg.first_step()
            } else {
                held.step[i]
            };
            // A replayed bucket the guard refuses is not learned, as it would
            // not have been had the start been known.
            if self.learn(
                j,
                held.y[i],
                held.w[i],
                step + self.since[j],
                held.at[i],
                held.phase[i] as usize,
            ) {
                self.since[j] = 0.0;
                if let Some(v) = visits.get_mut(held.phase[i] as usize) {
                    *v += held.w[i];
                }
            } else {
                self.since[j] += step;
            }
        }
        self.weigh_start(j, span, &visits);
    }

    /// What target `j`'s fitted start weighs from here on: the rows it was
    /// read from, and no more. The replay ran at the gains of a fit that has
    /// long run, statsmodels' recursion; but a line through ten values is worth
    /// ten values, and as a long history its error lasted for half-lives. So
    /// the level weighs its held rows (`W = A`, a share of 1). The trend and a
    /// seasonal value weigh what the replay left them, at most what they were
    /// read from: the clock `span` of the line, and the weight of the phase's
    /// visits, undecayed, `visits`, its value being their plain mean. A piece
    /// that never forgets keeps its infinite weight, and one that no row
    /// taught stays unset.
    fn weigh_start(&mut self, j: usize, span: f64, visits: &[f64]) {
        if self.cfg.level_half_life.is_finite() && self.w_level[j] > 0.0 {
            self.w_trend[j] = 1.0;
            self.gain_w[j][0] = self.w_level[j];
        }
        if self.gain_w[j][1].is_finite() {
            self.gain_w[j][1] = self.gain_w[j][1].min(span);
        }
        if self.cfg.season != HoltSeason::None {
            for (held, &v) in self.season_w[j].iter_mut().zip(visits) {
                if held.is_finite() {
                    *held = held.min(v);
                }
            }
        }
    }
}

/// statsmodels' heuristic start (Hyndman and Athanasopoulos, *Forecasting:
/// principles and practice*, §2.6) on `y`, one value a bucket: with a
/// season, the centred moving average over a season (`2×m` when `m` is
/// even), the values detrended by it, their mean per phase normalized to a
/// mean of 0 (add) or 1 (mul), and the average's values in place of the
/// values; then the least-squares line through the first 10 against their
/// clocks `at`, in steps of `step` (`first_step`) from one step before the
/// first of them, `x = (at − at₀)/step + 1`: its intercept the level and its
/// slope over `step` the trend, a trend per clock unit as the model's is
/// everywhere else. On rows one step apart `x` is statsmodels' `1..10` and
/// the start its own; regressed on the row index, as statsmodels does, the
/// slope was a change a row, stored as a change a clock unit, 34 off on the
/// first prediction of an hourly series on a clock in seconds. As
/// statsmodels', the line is fitted to the moving average, whose first
/// value sits at row `⌊m/2⌋`, so the level reads `⌊m/2⌋` steps of trend
/// high: the definition's own bias, kept for parity.
///
/// A season whose buckets are not all visited -- 7 values a week on rows
/// from Monday to Friday -- is read as the definition reads the series
/// with the empty phases taken out: its season is the `m'` phases the
/// values visit, so the moving average runs over `m'` values, one of each
/// visited phase, and removes the season as the definition's does
/// (averaged over `m`, it would hold two Mondays and no Saturday). A phase
/// with no detrended value starts at the season's neutral value, 0 (add)
/// or 1 (mul), and the others are normalized among themselves, so the
/// season's mean is still 0 or 1; the mean of no values, `0/0`, held the
/// start off for good. With every phase visited, `m' = m` and the
/// arithmetic is as it was. `(level, trend, seasonal, span)`, `span` the clock
/// from the first to the last of the values the line runs through.
pub(crate) fn heuristic(
    y: &[f64],
    phase: &[u32],
    at: &[f64],
    season: HoltSeason,
    m: usize,
    step: f64,
) -> (f64, f64, Vec<f64>, f64) {
    let mut clocks: Vec<f64> = at.to_vec();
    let mut seasonal = Vec::new();
    let mut base: Vec<f64> = y.to_vec();
    if season != HoltSeason::None {
        let n = y.len();
        // `m'`, the phases the values visit: the season the moving average
        // runs over.
        let mut visited = vec![false; m];
        for &p in phase {
            visited[p as usize] = true;
        }
        let mv = visited.iter().filter(|v| **v).count().max(1);
        // `rolling(m', center=True).mean()`: the window at `i` reaches
        // `⌊m'/2⌋` values back; for an even `m'`, `shift(-1).rolling(2)`
        // averages it with the next.
        let back = mv / 2;
        let ma = |i: usize| -> f64 {
            if i < back || i + (mv - 1 - back) >= n {
                return f64::NAN;
            }
            let lo = i - back;
            y[lo..lo + mv].iter().sum::<f64>() / mv as f64
        };
        let trend: Vec<f64> = (0..n)
            .map(|i| {
                if mv.is_multiple_of(2) {
                    if i == 0 {
                        f64::NAN
                    } else {
                        (ma(i) + ma(i + 1)) / 2.0
                    }
                } else {
                    ma(i)
                }
            })
            .collect();
        let mut sums = vec![0.0; m];
        let mut counts = vec![0usize; m];
        for i in 0..n {
            if trend[i].is_nan() {
                continue;
            }
            let v = if season == HoltSeason::Add {
                y[i] - trend[i]
            } else {
                y[i] / trend[i]
            };
            let p = phase[i] as usize;
            sums[p] += v;
            counts[p] += 1;
        }
        let neutral = if season == HoltSeason::Add { 0.0 } else { 1.0 };
        seasonal = sums
            .iter()
            .zip(&counts)
            .map(|(s, &c)| if c == 0 { neutral } else { s / c as f64 })
            .collect();
        // The mean over the phases with a value, in phase order: over all
        // `m` where each has one.
        let with = counts.iter().filter(|c| **c > 0).count();
        let mean = seasonal
            .iter()
            .zip(&counts)
            .filter(|(_, c)| **c > 0)
            .map(|(v, _)| v)
            .sum::<f64>()
            / with as f64;
        for (v, &c) in seasonal.iter_mut().zip(&counts) {
            if c == 0 {
                continue;
            }
            if season == HoltSeason::Add {
                *v -= mean;
            } else {
                *v /= mean;
            }
        }
        clocks = at
            .iter()
            .zip(&trend)
            .filter(|(_, v)| !v.is_nan())
            .map(|(c, _)| *c)
            .collect();
        base = trend.into_iter().filter(|v| !v.is_nan()).collect();
    }
    let ten = &base[..10.min(base.len())];
    let k = ten.len() as f64;
    let c0 = clocks.first().copied().unwrap_or(0.0);
    let xs: Vec<f64> = clocks[..ten.len()]
        .iter()
        .map(|c| (c - c0) / step + 1.0)
        .collect();
    let xbar = xs.iter().sum::<f64>() / k;
    let ybar = ten.iter().sum::<f64>() / k;
    let sxx: f64 = xs.iter().map(|x| (x - xbar).powi(2)).sum();
    let sxy: f64 = ten.iter().zip(&xs).map(|(v, x)| (x - xbar) * v).sum();
    let slope = sxy / sxx;
    let span = clocks[..ten.len()].last().map_or(0.0, |c| c - c0);
    (ybar - slope * xbar, slope / step, seasonal, span)
}

#[cfg(test)]
mod cj_tests;
#[cfg(test)]
mod cover_tests;
#[cfg(test)]
mod held_tests;
