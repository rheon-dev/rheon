//! Each target's own spread: the unit an insensitivity band is drawn in
//! (docs/PLAN.md task 202).
//!
//! `pa`'s `eps`, and `sgd`'s `eps` under `epsilon_insensitive`, are in units
//! of the target's own EW standard deviation: the spread of `y` around its
//! EW mean, kept per target on the model's clock. For target `j`, over the
//! rows that carried it with a weight above 0, the one-slot form of
//! [`EwDiag`]'s weighted Welford recursion:
//!
//! ```text
//! W' = lam·W + w      a = lam·W / W'      b = w / W'
//! d  = y − m          v' = a·v + a·b·d²   m' = m + b·d
//! ```
//!
//! so that `m = Σ ωᵢ yᵢ / Σ ωᵢ` and `v = Σ ωᵢ (yᵢ − m)² / Σ ωᵢ`, with `ωᵢ`
//! row `i`'s weight aged by the clock since it. A row without the target,
//! or of weight 0, only ages `W` (hard rule 9). The mean is a compensated
//! pair ([`crate::comp`]), the rule the library keeps where a mean sits at
//! a level: a target held at one value is reached exactly, and its
//! variance stays exactly 0.
//!
//! The band is `eps·√v` as the row arrives, before the row's own `y` joins.
//! Until a spread exists -- fewer than two weighted rows, or every `y` the
//! same -- `v` is 0 and so is the band: every row teaches.
//!
//! **Why the target's spread, not the residual's.** Task 195 drew the band
//! in the EW standard deviation of the residuals, as `huber`'s cut is
//! drawn. A gradient or passive-aggressive fit starts from zero
//! coefficients, so its first residuals are the target's whole level. On a
//! target at 1,000 in a spread of 2 the band they set at `eps = 0.1` was
//! about 100 wide, every later row fell inside it, and without decay
//! nothing narrowed it again: `pa` stopped learning for good, R² −52 at a half-life of 1e9
//! against +0.954 at 500. The target's own spread does not read the fit.
//! `huber_delta` stays on the residual's spread (`sgd`, `huber`): outside
//! its cut a Huber gradient is clipped, not zero, so the fit keeps
//! learning, where inside a band the gradient is zero. Task 207 measured
//! the residual's spread capped by the target's beside it: on a target far
//! from zero without decay the cap was all it ever read, the start-up
//! residuals staying in the residual's spread for ever, and the target's
//! spread at 0.01 had the smaller worst regret. In units of the noise a band is `eps / √(1 − R²)`
//! noise standard deviations wide, `R²` the fit's; `pa`'s and `sgd`'s
//! module docs give it per `R²`, with what it costs.
//!
//! # The tube's spread
//!
//! Inside a band the gradient is zero, so a band too wide stops the fit
//! where it stands. The recursion above gives one row's `d²` the row's whole
//! share `b`: a target `1e6` spreads out on row 1,500 made `√v` 26,000
//! spreads, the band 2,600 at `eps = 0.1`, and without decay it was still
//! 650 at row 24,000, every row inside it. The two losses that draw a band
//! ([`TargetSpread::learn`]) therefore hold a row to what the rows before
//! it add up to, or to `t` of their standard deviations where that is more,
//! once there are enough of them to say. `t` is the setting
//! `eps_outlier_threshold`:
//!
//! ```text
//! r  = max(1, t²·b)               d* = clamp(d, ±√(r·v / b))
//! v' = a·v + a·b·d*²              m' = m + b·d*
//! ```
//!
//! `b·d²` is the row's part of the new sum of squares and `v` is theirs,
//! each over `W'`, so a row at most doubles the sum where the memory holds
//! `t²` rows of its weight, `v' ≤ a·(1 + r)·v` in general, however far out
//! it is. The clamp binds only where `|d|` is past `max(√(W'/w), t)` standard
//! deviations: at the default `t` of 4.8, 5 on the 25th row at equal weights,
//! 38 at a half-life of 1,000 rows once the memory is full, and `t` itself at
//! one of 16 or less. So `t` is the least distance a row is held at, and a
//! `t` of 1 or less is no bound of its own, `W'/w` being at least 1. At
//! `t = inf` nothing is held: the spread is the recursion above, no row is
//! read again, and the state keeps neither the young rows nor the repeats
//! below.
//! A real change of scale or level is believed as fast as it doubles the
//! sum, a factor of `1e6` in the spread in some 40 rows. While `v` is 0
//! nothing is held: the first row to differ from a target that held one
//! value is believed whole.
//!
//! **Why `t` is 4.8 by default** ([`EPS_OUTLIER_THRESHOLD`]). Its square is
//! the count at which a normal variance has a relative standard error of 0.3,
//! `n* = 1 + 2 / 0.3² = 23.2` ([`crate::warmup::SPREAD_KNOWN`]): the one this
//! clamp comes on at, and the precision every warm-up here asks of a scale,
//! not one chosen for the clamp. Over equal weights without decay the clamp
//! comes on at `√n*` standard deviations and only moves out from there. Under
//! a half-life of 16
//! rows the memory weighs less than `n*` rows, and `√(W'/w)` alone stood
//! nearer than a known spread's first bound, 1.65 standard deviations at 1.5
//! rows, where one normal row in ten lies. Ordinary rows were held, and the
//! spread they made held the next ones harder: it read 0.56 of the plain one
//! in the median at 1.5 rows and 0.02 at 1.01, and the fits erred up to 1.38
//! times as much. Nor can a bound that far call many ordinary rows wild
//! whatever their law: of any, at most `1/n*`, 4.3%, lies past `√n*` of its
//! own true standard deviations (Chebyshev), and 1.5e-6 of a normal one. That
//! is no law for `√v`, which over a memory of a few rows is rough itself: 4.5%
//! of rows were held just above a half-life of one row, over normal, `t` at 3
//! degrees of freedom and lognormal noise, and 1.4% at 3 rows.
//!
//! Over 1,000 paired streams a case without wild rows, of those three noises
//! with 1 and 3 features, half-lives from 1 to 100 rows and `eps` of 0.01,
//! 0.1 and 1, the fits' error was 0.985 to 1.005 times what it was.
//!
//! The price is a few rows. A wild row at a short half-life takes `v` to more
//! than twice itself, 6.3 times just above one row, 4.6 at 3 and 2.4 at 10.
//! After one `1e6` off, the spread stood over twice the clean one for 3 rows
//! at half-lives up to 3 and for none from 5 up, in the median, where the
//! plain one stood so for 40 rows at 1, 111 at 3 and 282 at 8.
//!
//! **What another `t` does.** From 4.0 to 6.3 the numbers above hardly move. A
//! larger one lets a target that rests near one value keep its spread (below),
//! and takes longer over a wild row: after one `1e6` off, the spread stood over
//! twice the clean one for 0, 8, 44 and 76 rows at `t` of 4.8, 10, 30 and 100
//! at a half-life of 10, and for 341 unheld; at a half-life of 30 for 0, 0, 92
//! and 188, and for 981; at one of 100 for 0, 0, 121 and 444.
//!
//! **What it covers: a number of wild rows, not a rate.** Each multiplies
//! the sum once and nothing takes that back but decay. Without decay `k` of
//! them, at any spacing, widen the band by up to `2^(k/2)`. With a half-life
//! of `h` rows, and `λ` its decay, they compound where they come closer than
//! `h·log₂(1 + max(1, t²(1 − λ)))` rows apart: at the default, `h` rows from
//! 16 up, and 13.5, 10, 7.6 and 3.7 rows at half-lives of 10, 5, 3 and 1.02.
//! Just past that the
//! spread still stands wide most of the time. At `eps = 0.1` the fits were close
//! to a clean stream's from 16, 12, 10 and 6 rows apart, and at 12, 10, 8 and 4
//! nearly as far off as with no clamp. A stream whose wild rows keep coming
//! needs them judged as they arrive, which is the bank's `outlier_threshold`.
//!
//! **The young rows** ([`young`]). The clamp needs a `v` that is the
//! stream's. Until Kish's count of the rows says it is known
//! ([`crate::warmup::level_unsettled`], about 23 of equal weight), rows are
//! learned as they come and held, and on the row that settles it they are
//! read again from their median outward, the farther half each held to those
//! before it; that reading replaces the spread where it is less than half of
//! it. A wild row among them widens the band until then. Under a half-life of
//! 8 rows or less, or at weights as uneven, no count gets there: the rows are
//! read once as many are held as are ever kept, 24, which is the memory's
//! bound and not a condition of the statistics. So the clamp holds at every
//! half-life, and a band it did not hold stood wide for some 60 half-lives
//! after one target `1e6` off.
//!
//! A spread is young from a row as heavy as all the memory before it,
//! `w ≥ lam·W`: the first row, and the first after a gap that left the
//! memory no heavier than one row. Held to such a memory, a target that
//! moved in the gap would have to double its way back. Half the weight is
//! also where a median breaks down: such a row is the median of the memory
//! and itself, so nothing held can call it wild. A spread already young
//! starts its rows over there, by the same comparison.
//!
//! A tie counts as outweighing, which is what a half-life of one row comes
//! to: the memory of equal rows is then `1 − 2⁻ⁿ` of the next, short of it on
//! every row and equal to it, rounded, from the 53rd on. So every spread is
//! young for good at a half-life of a row or less and is known, sooner or
//! later, at any longer one. A memory within a part in a billion of the row
//! ties with it ([`TIE`]): stamps one step apart that were added up drift from
//! it by their rounding, and at a half-life of one step that drift, run on
//! over the rows, put the memory now under the row and now over it, so two
//! spellings of one clock gave two fits. Float stamps of the size of epoch
//! seconds can be rounded by more than that part of a step, where the step is
//! shorter than some four minutes: at a half-life of one step the spread is
//! then young for good or known, as the rounding has it.
//!
//! **Not covered: a target that held one value.** While `v` is 0 the first
//! row to differ is believed whole, and a wild one is held for good without
//! decay; nor does `outlier_threshold` judge it, whose scale is 0 there too.
//!
//! **A target that mostly repeats one value** ([`repeats`]), zeros with a few
//! sales among them, is not clamped at all. Each row at the value takes `v` to
//! `λ·v`, and a row off it, by then many standard deviations out, would be held
//! to bring it back to at most `λ(1 + r)·v`, so `v` would fall toward 0 and the
//! band with it. Where the bulk of a stream is one value every scale that sets
//! far rows aside reads 0, and nothing says what the spread is but the rows off
//! the value. So while the rows that repeat the value before them exactly
//! weigh more than those that do not, every row is taken whole and the young
//! rows are not read again. For rows at random that is some 71% of them at the
//! value, a share whose square is over a half. The price is that a wild row
//! among them is believed whole too, as it is by the plain recursion.
//!
//! So it is on any target whose last rows repeat, such as a feed that stands
//! still. The run that outweighs the rows before it is one half-life long: 2
//! rows at a half-life of 1.5, 11 at 10, 30 at 30, 99 at 100, and as many as
//! came before it without decay. The clamp is back once the rows after the run
//! outweigh it, at most a half-life of them: 9, 29 and 82 rows after a run of
//! 300 at half-lives of 10, 30 and 100.
//!
//! **Not covered: uneven weights that hide the repeats, and a target near one
//! value.** One heavy row off the value outweighs the rows that repeat, and the
//! clamp is back until they outweigh it again: at log-normal weights the fit's
//! error was about 1.1 times that of the plain recursion at `eps = 1`, up to
//! 1.03 at 0.1 and 1.001 at 0.01. And a target that is nearly at one value on
//! most of its rows, and never exactly at it, is clamped: its spread does fall
//! toward 0, where less than one row in `h·log₂(1 + r)` is off the value. The
//! error was up to 1.8 times as large at `eps = 1` (98% of the rows near it,
//! log-normal weights, a half-life of 30), and 1.5 at 0.1 and 1.08 at 0.01
//! (99.5% near it, no decay). Rounded to a step of some three times its
//! jitter such a target does repeat; rounded to a step of the jitter's own size it does not.
//! A larger `t` keeps its spread: at a half-life of 10 and 95% near, 0.05 of
//! the plain one at 4.8, 0.67 at 10 and all of it at 30; at 30 and 98%, 0.06,
//! 0.20 and all; at 100 and 99.5%, 0.11, 0.12 and 0.48, and all at 100.
//!
//! **Nor a wild row that outweighs the memory**, believed whole as above. The
//! rows after it are young, and read again without it once they outweigh it
//! and there are enough.
//!
//! **A state saved before schema 78** was learned with no row held, and holds
//! neither the young rows nor the repeats this rule reads. It goes on so, at
//! a `t` of `inf` ([`HELD_FROM_SCHEMA`]), which it then says when it is saved.
//!
//! The unit of the squared and Huber losses' clip is the plain recursion
//! ([`TargetSpread::update`]): a gradient outside a clip still teaches.

use serde::{Deserialize, Serialize};

use crate::EwDiag;

mod repeats;
mod young;

pub(crate) use repeats::{Repeats, mostly_repeat};
use young::Young;

/// The default of `eps_outlier_threshold`, its one definition: the builders'
/// is read from it. `√n*`, `n*` being [`crate::warmup::SPREAD_KNOWN`], the
/// square root of `1 + 2 / 0.3²` (the module docs, *Why `t` is 4.8*).
///
/// A state of schema 78 leaves the setting out where it is this. So once a
/// release has written states of 78, a default that moves needs a second
/// constant: a state without the field goes on at the value it was written
/// under.
pub const EPS_OUTLIER_THRESHOLD: f64 = 4.818_944_098_266_987;

// Its square is the count, to the bit: `sqrt` is not a constant function.
const _: () = assert!(EPS_OUTLIER_THRESHOLD * EPS_OUTLIER_THRESHOLD == crate::warmup::SPREAD_KNOWN);

/// The schema from which a tube's spread holds a far target. A state saved
/// before it says nothing of `eps_outlier_threshold`, and its model's restore
/// reads that as `inf`: no row was held, and none will be.
pub(crate) const HELD_FROM_SCHEMA: u32 = 78;

const _: () = assert!(crate::SCHEMA_VERSION >= HELD_FROM_SCHEMA);

/// [`EPS_OUTLIER_THRESHOLD`], for a configuration saved without the setting
/// at [`HELD_FROM_SCHEMA`] or later.
pub(crate) fn threshold_default() -> f64 {
    EPS_OUTLIER_THRESHOLD
}

/// Whether `t` is the default, which a saved configuration leaves out.
pub(crate) fn is_threshold_default(t: &f64) -> bool {
    *t == EPS_OUTLIER_THRESHOLD
}

/// What is wrong with `t` as `model`'s `eps_outlier_threshold`.
pub(crate) fn check_threshold(model: &str, t: f64) -> Result<(), String> {
    if t > 0.0 {
        return Ok(());
    }
    Err(format!(
        "{model}: eps_outlier_threshold must be above 0, but it is {t}. Set \
         eps_outlier_threshold to a positive number of standard deviations, or to inf to hold \
         no target."
    ))
}

/// How a tube's spread holds a far row, and what it keeps of the rows for it
/// (the module docs, *The tube's spread*).
pub(crate) struct Hold<'a> {
    /// `t`, `eps_outlier_threshold`: above 0. At `inf` no row is held and
    /// nothing is kept.
    pub(crate) threshold: f64,
    pub(crate) young: &'a mut YoungSpreads,
    pub(crate) repeats: &'a mut Repeats,
}

#[cfg(test)]
impl<'a> Hold<'a> {
    /// At the default threshold.
    pub(crate) fn usual(young: &'a mut YoungSpreads, repeats: &'a mut Repeats) -> Self {
        Self {
            threshold: EPS_OUTLIER_THRESHOLD,
            young,
            repeats,
        }
    }
}

/// Whether a row of weight `w` is as heavy as all the memory before it, which
/// makes a spread young and starts its young rows over (the module docs).
#[inline]
fn outweighs(w: f64, lam: f64, memory: &EwDiag) -> bool {
    lam * memory.n_eff() <= w * (1.0 + TIE)
}

/// The part of a row's weight the memory may pass it by and still tie with
/// it (the module docs): thousands of times what adding up stamps of ordinary
/// size drifts by, and a half-life set within that much of a row is one.
const TIE: f64 = 1e-9;

/// Per target, the young rows of a tube's spread (the module docs): empty
/// while no target holds one, as before a first row and once every spread is
/// known, and a state then writes none.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub(crate) struct YoungSpreads(Vec<Young>);

impl YoungSpreads {
    /// Whether no target holds a young row.
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether these are ones a stream of `n_targets` writes: none, or one
    /// valid set a target with a row in one of them.
    pub(crate) fn fits(&self, n_targets: usize) -> bool {
        self.is_empty()
            || (self.0.len() == n_targets
                && self.0.iter().all(Young::is_valid)
                && self.0.iter().any(|y| !y.is_empty()))
    }

    /// The bytes held in a saved state, none where there are none.
    pub(crate) fn held_bytes(&self) -> u64 {
        if self.is_empty() {
            0
        } else {
            crate::encoded_len::encoded_len_bound(self)
        }
    }
}

/// Per target, the EW mean and variance of the target itself: the unit of
/// an insensitivity band (the module docs). Empty for a model whose loss
/// draws no band.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub(crate) struct TargetSpread(Vec<EwDiag>);

impl TargetSpread {
    /// One empty spread per target.
    pub(crate) fn new(n_targets: usize) -> Self {
        Self((0..n_targets).map(|_| EwDiag::new(1)).collect())
    }

    /// No spread at all: a model that draws no band keeps none.
    pub(crate) fn none() -> Self {
        Self(Vec::new())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// One one-slot spread per target, as a state must hold for `n` of them.
    pub(crate) fn has_shape(&self, n_targets: usize) -> bool {
        self.0.len() == n_targets && self.0.iter().all(|s| s.k() == 1)
    }

    /// Target `j`'s EW variance as it stands: `v` (the module docs).
    pub(crate) fn var(&self, j: usize) -> f64 {
        self.0[j].var(0)
    }

    /// Every target's EW variance as it stands.
    pub(crate) fn vars(&self) -> Vec<f64> {
        (0..self.0.len()).map(|j| self.var(j)).collect()
    }

    /// Target `j`'s band, `eps` of its EW standard deviation: `eps·√v`
    /// where `v` is above 0 and finite, and 0 before -- no spread yet, so
    /// every row teaches.
    pub(crate) fn band(&self, j: usize, eps: f64) -> f64 {
        let v = self.var(j);
        if v > 0.0 && v.is_finite() {
            eps * v.sqrt()
        } else {
            0.0
        }
    }

    /// One row for target `j`: its weight aged by `lam`, and `y` learned at
    /// the row's weight where the row carries the target with a weight
    /// above 0. Otherwise only the weight ages.
    #[inline]
    pub(crate) fn update(&mut self, j: usize, y: Option<f64>, lam: f64, weight: f64) {
        match y {
            Some(v) if v.is_finite() && weight > 0.0 => self.0[j].update_one(v, lam, weight),
            _ => self.0[j].update_one(0.0, lam, 0.0),
        }
    }

    /// [`Self::update`] for the unit of a tube: the row held to what the
    /// rows before it add up to, as `hold` says (the module docs, *The tube's
    /// spread*).
    #[inline]
    pub(crate) fn learn(
        &mut self,
        j: usize,
        y: Option<f64>,
        lam: f64,
        weight: f64,
        hold: Hold<'_>,
    ) {
        // The settled row's path alone, each thing asked once: null targets
        // and the rest go by [`Self::learn_other`].
        if let Some(v) = y
            && v.is_finite()
            && weight > 0.0
            && hold.young.is_empty()
            && let (Some(spread), Some(r)) = (self.0.get_mut(j), hold.repeats.of(j))
            && !outweighs(weight, lam, spread)
        {
            let repeating = r.learn(v, lam, weight);
            return spread.update_one_capped(v, lam, weight, repeating, hold.threshold);
        }
        self.learn_other(j, y, lam, weight, hold);
    }

    /// [`Self::learn`] of a row that teaches nothing, or while a target holds
    /// young rows or takes its first, and of every row where none is held,
    /// whose repeats are never counted. The first row that teaches any target
    /// starts that count, for all of them.
    #[inline(never)]
    fn learn_other(&mut self, j: usize, y: Option<f64>, lam: f64, weight: f64, hold: Hold<'_>) {
        let Hold {
            threshold: t,
            young,
            repeats,
        } = hold;
        if t == f64::INFINITY {
            return self.update(j, y, lam, weight);
        }
        let y = y.filter(|v| v.is_finite() && weight > 0.0);
        if repeats.is_empty() && y.is_some() {
            *repeats = Repeats::start(self.0.len());
        }
        let repeating = match (repeats.of(j), y) {
            (Some(r), Some(v)) => r.learn(v, lam, weight),
            (Some(r), None) => r.age(lam),
            (None, _) => 0.0,
        };
        match y {
            None if young.is_empty() => self.0[j].update_one(0.0, lam, 0.0),
            Some(v) if young.is_empty() && !outweighs(weight, lam, &self.0[j]) => {
                self.0[j].update_one_capped(v, lam, weight, repeating, t);
            }
            _ => self.learn_young(j, y, (lam, weight), t, young, repeating),
        }
    }

    /// [`Self::learn`] while a target holds young rows, or takes its first.
    #[cold]
    #[inline(never)]
    fn learn_young(
        &mut self,
        j: usize,
        y: Option<f64>,
        (lam, weight): (f64, f64),
        t: f64,
        young: &mut YoungSpreads,
        repeating: f64,
    ) {
        young.0.resize_with(self.0.len(), Young::default);
        let spread = &mut self.0[j];
        let rows = &mut young.0[j];
        match y {
            None => {
                spread.update_one(0.0, lam, 0.0);
                rows.age(lam);
            }
            Some(v) => {
                let over = outweighs(weight, lam, spread);
                let again = (!mostly_repeat(repeating, spread.n_eff())).then_some(t);
                if rows.is_empty() && !over {
                    spread.update_one_capped(v, lam, weight, repeating, t);
                } else {
                    spread.update_one(v, lam, weight);
                    rows.learn(v, lam, weight, over, spread, again);
                }
            }
        }
        if young.0.iter().all(Young::is_empty) {
            *young = YoungSpreads::default();
        }
    }

    /// The most bytes the young rows have yet to add to a saved state, their
    /// field `name` with them: for each target before its first row or part
    /// way through them.
    pub(crate) fn unheld_young_bytes(&self, young: &YoungSpreads, name: &str) -> u64 {
        let holds = |j: usize| young.0.get(j).is_some_and(|y| !y.is_empty());
        let most = YoungSpreads(
            (0..self.0.len())
                .map(|j| {
                    if holds(j) || self.0[j].n_eff() == 0.0 {
                        Young::full()
                    } else {
                        Young::default()
                    }
                })
                .collect(),
        );
        if most.0.iter().all(Young::is_empty) {
            return 0;
        }
        let name = if young.is_empty() {
            crate::encoded_len::encoded_len_bound(name)
        } else {
            0
        };
        most.held_bytes()
            .saturating_add(name)
            .saturating_sub(young.held_bytes())
    }
}

#[cfg(test)]
mod fit_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// A target that is not a finite number teaches the spread nothing,
    /// whatever the row's weight: the spread ages as it does for a null.
    #[test]
    fn a_target_that_is_not_finite_ages_the_spread_as_a_null() {
        let mut s = 3u64;
        let mut learned = TargetSpread::new(1);
        for _ in 0..20 {
            learned.update(0, Some(1.0 + lcg(&mut s)), 0.9, 1.0);
        }
        for y in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let (mut got, mut null) = (learned.clone(), learned.clone());
            got.update(0, Some(y), 0.9, 1.0);
            null.update(0, None, 0.9, 1.0);
            assert_eq!(got, null, "{y}");
        }
    }

    /// The spread is its definition: the EW variance of the target around
    /// its EW mean, `Σ ωᵢ (yᵢ − m)² / Σ ωᵢ` with `m = Σ ωᵢ yᵢ / Σ ωᵢ`,
    /// rebuilt from the whole history at every row, two passes over it, `ωᵢ`
    /// row `i`'s weight aged by every decay since -- not the recursion. Over
    /// irregular clock steps, irregular weights, null targets and rows of
    /// weight 0, the first row's among them, at a level of 1,000.
    #[test]
    fn the_spread_is_the_ew_variance_of_the_target_around_its_ew_mean() {
        let mut sp = TargetSpread::new(1);
        let mut seen: Vec<(f64, f64)> = Vec::new();
        let mut s = 7u64;
        for i in 0..300 {
            let y = (i % 7 != 3).then(|| 1000.0 + 2.0 * lcg(&mut s));
            let w = if i % 11 == 0 {
                0.0
            } else {
                0.5 + lcg(&mut s).abs()
            };
            let lam = crate::Decay::Halflife(20.0).factor(if i == 0 {
                0.0
            } else {
                0.5 + 2.0 * lcg(&mut s).abs()
            });
            sp.update(0, y, lam, w);
            for (_, wi) in seen.iter_mut() {
                *wi *= lam;
            }
            if let Some(v) = y
                && w > 0.0
            {
                seen.push((v, w));
            }
            let total: f64 = seen.iter().map(|(_, wi)| wi).sum();
            let want = if seen.len() < 2 {
                0.0
            } else {
                let mean = seen.iter().map(|(v, wi)| v * wi).sum::<f64>() / total;
                seen.iter()
                    .map(|(v, wi)| wi * (v - mean) * (v - mean))
                    .sum::<f64>()
                    / total
            };
            let got = sp.var(0);
            assert!(
                (got - want).abs() <= 1e-9 * want + 1e-300,
                "row {i}: v {got} against {want}"
            );
            assert_eq!(sp.band(0, 0.1), 0.1 * got.sqrt(), "row {i}");
        }
        assert!(seen.len() > 200, "{} rows taught it", seen.len());
    }

    /// No spread before two weighted rows: one row has no spread to give,
    /// and neither has a target held at one value, at a level of 1e8, for
    /// any number of rows -- its mean reaches the value, and its variance
    /// stays exactly 0 -- so the band is 0. Rows of weight 0 and rows
    /// without the target add nothing; a second value opens it.
    #[test]
    fn a_band_needs_two_weighted_rows_of_different_values() {
        let mut sp = TargetSpread::new(2);
        sp.update(0, Some(1e8 + 0.37), 1.0, 0.0);
        sp.update(1, None, 1.0, 1.0);
        assert_eq!((sp.var(0), sp.band(0, 0.1)), (0.0, 0.0), "a zero weight");
        for _ in 0..5000 {
            sp.update(0, Some(1e8 + 0.37), 0.97, 1.0);
            sp.update(1, None, 0.97, 1.0);
            sp.update(0, Some(5.0), 0.97, 0.0);
            assert_eq!((sp.var(0), sp.band(0, 0.1)), (0.0, 0.0));
        }
        assert_eq!(sp.vars(), vec![0.0, 0.0]);
        sp.update(0, Some(1e8 + 2.37), 0.97, 1.0);
        assert!(sp.band(0, 0.1) > 0.0, "a second value");
        assert_eq!(sp.band(0, 0.0), 0.0, "eps 0 draws no band");
        assert_eq!(sp.var(1), 0.0, "a target never carried");
    }

    /// A band is free of the target's level: a stream and the same stream
    /// shifted by 1,000 or by 1e6 draw the same band at every row, to the
    /// rounding of the shifted values themselves.
    #[test]
    fn a_band_is_free_of_a_shift() {
        for shift in [1000.0, 1e6] {
            let (mut a, mut b) = (TargetSpread::new(1), TargetSpread::new(1));
            let mut s = 9u64;
            for i in 0..500 {
                let y = 2.0 * lcg(&mut s);
                let lam = if i == 0 { 1.0 } else { 0.99 };
                a.update(0, Some(y), lam, 1.0);
                b.update(0, Some(y + shift), lam, 1.0);
                let (ba, bb) = (a.band(0, 0.1), b.band(0, 0.1));
                assert!(
                    (ba - bb).abs() <= 1e-9 * ba + 1e-300,
                    "shift {shift}, row {i}: {ba} against {bb}"
                );
            }
        }
    }

    /// A restored spread is one one-slot accumulator a target; a model that
    /// draws no band holds none.
    #[test]
    fn a_spread_holds_one_slot_a_target() {
        let two = TargetSpread::new(2);
        assert!(!two.is_empty());
        assert!(two.has_shape(2));
        for n in [0, 1, 3] {
            assert!(!two.has_shape(n), "{n}");
        }
        assert!(!TargetSpread(vec![EwDiag::new(1), EwDiag::new(2)]).has_shape(2));
        let none = TargetSpread::none();
        assert!(none.is_empty() && none.has_shape(0) && !none.has_shape(1));
    }

    /// Each target's variance and band are its own: `eps` of its standard
    /// deviation.
    #[test]
    fn each_target_reads_its_own_spread() {
        let mut sp = TargetSpread::new(2);
        for y in [1.0, 5.0] {
            sp.update(0, Some(y), 1.0, 1.0);
            sp.update(1, Some(10.0 * y), 1.0, 1.0);
        }
        assert_eq!((sp.var(0), sp.var(1)), (4.0, 400.0));
        assert_eq!(sp.vars(), vec![4.0, 400.0]);
        assert_eq!((sp.band(0, 0.5), sp.band(1, 0.5)), (1.0, 10.0));
    }

    /// A variance past what a double holds draws no band: not an infinite
    /// one, under which no row would teach again.
    #[test]
    fn a_variance_past_the_doubles_draws_no_band() {
        let mut sp = TargetSpread::new(1);
        for y in [1e200, -1e200] {
            sp.update(0, Some(y), 1.0, 1.0);
        }
        assert_eq!(sp.var(0), f64::INFINITY);
        assert_eq!(sp.band(0, 0.1), 0.0);
    }
}

#[cfg(test)]
mod missing_tests {
    use super::*;

    /// A row whose target is missing, is not finite or carries no weight
    /// ages the spread's weight and teaches it nothing.
    #[test]
    fn an_unusable_target_teaches_the_spread_nothing() {
        let fed = |y: Option<f64>, weight: f64| {
            let mut s = TargetSpread::new(1);
            for v in [1.0, 3.0] {
                s.update(0, Some(v), 0.5, 1.0);
            }
            s.update(0, y, 0.5, weight);
            s.update(0, Some(2.0), 0.5, 1.0);
            s.var(0).to_bits()
        };
        let missing = fed(None, 1.0);
        for (y, weight) in [
            (Some(f64::NAN), 1.0),
            (Some(f64::INFINITY), 1.0),
            (Some(f64::INFINITY), 0.0),
            (Some(100.0), 0.0),
        ] {
            assert_eq!(fed(y, weight), missing, "{y:?} at {weight}");
        }
        assert_ne!(fed(Some(100.0), 1.0), missing);
    }
}
