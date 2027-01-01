//! The warm-up of a standardizing fit: `sgd` and `pa` under `standardize`
//! (docs/PLAN.md task 206; review round 5, G1). `kalman` took it too until
//! task 211, which replaced it: the filter's `P` carries its own
//! uncertainty through the first rows, so it sizes each coefficient's prior
//! once the feature's scale is usable and follows the moments from the
//! first row (`kalman.rs`'s module doc). The numbers below are task 206's.
//!
//! Each of the three takes its step in the coordinates of the features' EW
//! moments, the scaler: `z_i = (x_i − m_i) / s_i`. Holding the fit in those
//! coordinates and reading it out through the moments as they stand makes a
//! prediction move whenever the scaler does, though no step was taken: under
//! a finite half-life the scaler wanders for ever (the EW mean of a
//! unit-variance feature has standard deviation `sqrt((1 − λ) / (1 + λ))`,
//! 0.083 at a half-life of 50), and that wander alone cost `sgd` 248 noise
//! variances of out-of-sample error at R² 0.99998 and a half-life of 50,
//! where the unstandardized fit paid 0.010. Holding the fit so that the
//! scaler's moving moves no prediction -- in the caller's units (`sgd`,
//! `pa`), or re-mapped through every move (`kalman`) -- fixes that, but not
//! from the first row: over the first rows the moments rest on almost
//! nothing, and a fit in the caller's units keeps what a step taken against
//! them did. Read through the moments as they stand, a fit made against a
//! scale a few rows old is read again at the next scale, and a bad early
//! step is forgotten as the scale settles; held in the caller's units it is
//! kept, R² −206 at rows 25–50 of 200-row groups where today's read 0.43
//! (task 74's regime). So the model runs today's design while the scaler
//! warms up, and switches once.
//!
//! **The switch** happens once, on the row after whose scaler update every
//! feature's scale is known to [`WARMUP_PRECISION`]: the relative standard
//! error of each feature's variance, estimated from the rows' own terms of
//! it, is at most 0.3. The terms are the row's contributions to the
//! variance's sum, `t = w·a·d²` (`d` the row's deviation from the mean
//! before it, `a` the history's share of the moments with the row in; `w·x²`,
//! the raw second moment's, without an intercept). Over `n` rows the
//! variance's relative variance is `(κ − 1) / n`, `κ` the terms' tail (their
//! mean square over their squared mean, the features' kurtosis): 2 at a
//! normal feature, more at a heavy-tailed one. So it is read as
//!
//! ```text
//! max(n_w / n_t − 1, 2) / (n − 1)
//! ```
//!
//! with `n` Kish's count of the rows the scaler has learned, `(Σw)² / Σw²`,
//! undecayed, and the tail `n_w / n_t − 1` read over the scaler's own
//! memory: `n_t = (Σt)² / Σt²` the terms' Kish count and `n_w` the rows'
//! weights', each sum decayed by the scaler's factor. Without decay the tail
//! is the terms' sample variance over their squared mean, exact at unit
//! weights and Kish's reading under uneven ones. The count is undecayed
//! because the question is how many rows the moments have seen, not how
//! many they hold now: an EW count tops out at `(1 + λ) / (1 − λ)`, 14.5 at
//! a half-life of 5, and never switched a short half-life, which is where
//! the wander costs most, and it takes a row learned late, behind newer
//! ones, at its own weight. The tail is decayed because it is the scaler's:
//! an outlier the moments have forgotten no longer widens the scale's error,
//! where an undecayed sum held the switch off for good after one row at the
//! input bound. It is never read below the normal law's 2, since over the
//! first rows the terms are too few to read a tail from (two that fall close
//! by chance read as a variance known to the bit), so the switch comes on
//! row 24 at the earliest; a heavy-tailed feature waits until its scale is
//! known as well as a normal one's (review 584, M6-9: the switch was a fixed
//! count of 22 rows, which at `κ = 30` left the scale's relative error at
//! 1.15). A feature with no spread yet (every term 0) has its scale of 1
//! and holds nothing up: it is either constant, which no wait would change,
//! or about to have one, whose first rows the shared-rate step's cap keeps
//! from throwing the fit (`sgd.rs`'s module docs); the switch needs some
//! feature with a spread, and none before the second row (a variance needs
//! two). The statistic is continuous in the data, so no stream's switch
//! hangs on how a count of rows rounds (review 584, M6-3: Kish's count
//! compared with 22 switched a constant weight of 0.1 a row later than one
//! of 1).
//!
//! Until the switch the model runs the design it had before task 206. A
//! restart or a drift reset builds the model again, scaler and warm-up with
//! it, so a new warm-up begins. The sums stop at the switch, and the terms'
//! are dropped there: they have nothing more to decide.
//!
//! **Why 0.3.** The scaler's scale is a sample standard deviation, and a step
//! is a learning rate times `|z|²`, so a variance read four times too small
//! makes a step four times too large. Over `n` normal rows the variance's
//! relative standard error is `sqrt(2 / (n − 1))`, so `n − 1` of 21 and more
//! gives 0.3 or less, and with the mean read from the same rows `(n − 1) ŝ²
//! / σ²` is `χ²` with `n − 1` degrees of freedom:
//!
//! ```text
//! P(ŝ² < σ² / 4) = P(χ²₂₁ < 21 / 4 = 5.25) = 1.97e-4
//! ```
//!
//! per feature (scipy's `chi2.cdf(5.25, 21)`). Measured (the research behind
//! task 206): a switch at 22 normal rows kept the short-history regime at R²
//! 0.449 / 0.708 / 0.689 (`sgd` / `pa` / `kalman`, rows 25–50) against
//! today's 0.433 / 0.712 / 0.675, where a switch at 5 took `pa` to 0.676 and
//! one at 0 (no warm-up) took `sgd` to −206.
//!
//! **One row's weight** ([`Warmup::row_weight`]) is the stream's own unit:
//! the scaler's weight `W` over its weighted rows `N`, each decayed by the
//! scaler's own factor, so `W / N` is the mean weight of a row its moments
//! hold (review 584, M6-2). Exactly 1 at unit weights, where `N` and `W`
//! take the same operations; unchanged by a gap or a row of weight 0, both
//! sums taking the same factor; and it follows the weights' level, where
//! the warm-up's `Σw² / Σw`, frozen at the switch and weighted by size, did
//! not: one row of weight 100 in the warm-up had every later row read at
//! about 50 times its weight.

use serde::{Deserialize, Serialize};

use crate::EwDiag;

/// The relative standard error each feature's variance is known to at the
/// switch (the module docs): its square bounds the variance's estimated
/// relative variance. The target's level warms up until its own spread is
/// known to the same precision ([`level_unsettled`]).
pub const WARMUP_PRECISION: f64 = 0.3;

/// [`WARMUP_PRECISION`] squared, the bound on a relative variance.
const PRECISION2: f64 = WARMUP_PRECISION * WARMUP_PRECISION;

/// Whether the target's own spread, over rows of Kish's count `count`, is
/// not yet known to [`WARMUP_PRECISION`] under the normal law, whose
/// variance over `n` rows has the relative variance `2 / (n − 1)`: while
/// `(count − 1) · ρ² < 2`, about 23.2 rows ([`SPREAD_KNOWN`]). `sgd`'s
/// level warms up over it: the clip and the tube are drawn in that spread, so until it is known the
/// level is the running mean's. A threshold between two counts, so no
/// stream's answer hangs on how a count rounds (review 584, M6-3: Kish's
/// count compared with 22, a value it takes exactly, switched a constant
/// weight of 0.1 a row later than one of 1). Measured: the mean's own
/// precision, `count · ρ² < 1` (11.1 rows), doubled `sgd`'s worst excess
/// loss at row 1,000 on the 0.9 quantile under `inv_scaling`.
#[inline]
pub(crate) fn level_unsettled(count: f64) -> bool {
    count <= SPREAD_KNOWN
}

/// The count a normal variance is known to [`WARMUP_PRECISION`] at,
/// `1 + 2 / ρ²`: the last double [`level_unsettled`] holds at, and the
/// fewest rows of its own weight a tube's clamp holds a row to
/// ([`crate::spread`]).
pub(crate) const SPREAD_KNOWN: f64 = 1.0 + 2.0 / PRECISION2;

/// One feature's terms of its variance until the switch (the module docs):
/// `Σt` and `Σt²`, the latter at a power of two of its own
/// ([`crate::sqsum`]), so a term too small or too large to square in a
/// double still counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Terms {
    s1: f64,
    s2: f64,
    #[serde(default, skip_serializing_if = "crate::sqsum::is_zero")]
    s2_scale: i32,
}

impl Terms {
    /// The sums decayed by the scaler's `factor`, and the row's term `t`
    /// added (0 for a row of no weight, which only decays them).
    fn take(&mut self, factor: f64, t: f64) {
        self.s1 = factor * self.s1 + t;
        crate::sqsum::add(&mut self.s2, &mut self.s2_scale, factor, t);
    }

    fn is_valid(&self) -> bool {
        self.s1.is_finite()
            && self.s1 >= 0.0
            && self.s2.is_finite()
            && self.s2 >= 0.0
            && crate::sqsum::scale_fits(self.s2_scale)
    }
}

/// The warm-up of a standardizing model and whether it has switched (the
/// module docs). Part of the model's state since schema 47.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(try_from = "WarmupWire")]
pub struct Warmup {
    /// `Σ w` over the rows the scaler has learned, undecayed, until the
    /// switch.
    w: f64,
    /// `Σ w²` over the same rows.
    w2: f64,
    /// Whether every feature's scale is known (the module docs).
    switched: bool,
    /// `w2`'s power of two, `Σ w² = w2 · 4^w2_scale` ([`crate::sqsum`]):
    /// 0, and not written, while the weights square to doubles. Schema 72.
    w2_scale: i32,
    /// The scaler's weighted rows, `N`, decayed by the scaler's own factor,
    /// so that `W / N` is one row's weight ([`Self::row_weight`]); a row
    /// learned late is `λ^a` of one, `a` its age. Schema 72.
    rows: f64,
    /// The rows' weights, then each feature's variance's terms, each with
    /// its squares and decayed by the scaler's factor, until the switch;
    /// empty after it. Schema 72.
    terms: Vec<Terms>,
    /// A warm-up saved before the rules above, which goes on under the
    /// rules it was saved under, to the bit (CLAUDE.md rule 5): one row's
    /// weight is `Σw²/Σw` of its rows, frozen at the switch, and the switch
    /// comes once Kish's count reaches 22 (review 584, M6-2, M6-3). Read
    /// as a state that has learned rows and keeps no count of them; written
    /// as it was read.
    legacy: bool,
}

impl Warmup {
    /// The most bytes the saved form comes to hold over what it holds now,
    /// for a scaler of `n` features, as [`crate::encoded_len`] counts them:
    /// the rows' count and scale and `n + 1` terms, each written from the
    /// first row learned. 0 past the switch, which lets the terms go.
    pub(crate) fn unwritten_bytes(&self, n: usize) -> u64 {
        if self.switched {
            return 0;
        }
        let full = Self {
            w2_scale: 1,
            rows: 1.0,
            terms: vec![Terms {
                s2_scale: 1,
                ..Terms::default()
            }],
            ..Self::default()
        };
        let one = crate::encoded_len::encoded_len_bound(&full);
        let term = crate::encoded_len::encoded_len_bound(&full.terms[0]);
        one.saturating_add(term.saturating_mul(n as u64))
            .saturating_sub(crate::encoded_len::encoded_len_bound(self))
    }
}

/// The fields after `switched`, each written only where it or one after it
/// holds something, so a state that keeps none keeps its bytes in both
/// encodings.
impl Serialize for Warmup {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let has_terms = !self.terms.is_empty();
        // Written wherever the warm-up has learned a row, so that its
        // absence there marks a state saved before it ([`Warmup::legacy`]).
        let has_rows = !self.legacy && (has_terms || self.rows != 0.0 || self.w > 0.0);
        let has_scale = has_rows || self.w2_scale != 0;
        let len = 3 + usize::from(has_scale) + usize::from(has_rows) + usize::from(has_terms);
        let mut st = serializer.serialize_struct("Warmup", len)?;
        st.serialize_field("w", &self.w)?;
        st.serialize_field("w2", &self.w2)?;
        st.serialize_field("switched", &self.switched)?;
        if has_scale {
            st.serialize_field("w2_scale", &self.w2_scale)?;
        }
        if has_rows {
            st.serialize_field("rows", &self.rows)?;
        }
        if has_terms {
            st.serialize_field("terms", &self.terms)?;
        }
        st.end()
    }
}

/// The wire layout, checked on the way in: sums no row can make negative
/// or other than a number.
#[derive(Deserialize)]
struct WarmupWire {
    w: f64,
    w2: f64,
    switched: bool,
    #[serde(default)]
    w2_scale: i32,
    #[serde(default)]
    rows: Option<f64>,
    #[serde(default)]
    terms: Vec<Terms>,
}

impl TryFrom<WarmupWire> for Warmup {
    type Error = String;

    fn try_from(v: WarmupWire) -> Result<Self, String> {
        if !(v.w.is_finite()
            && v.w >= 0.0
            && v.w2.is_finite()
            && v.w2 >= 0.0
            && crate::sqsum::scale_fits(v.w2_scale)
            && v.rows.is_none_or(|n| n.is_finite() && n >= 0.0)
            && v.terms.iter().all(Terms::is_valid)
            && (!v.switched || v.terms.is_empty()))
        {
            return Err(format!(
                "warm-up: its saved weight sums must be finite and at least 0, but they are {} \
                 and {}. Load an undamaged copy of the state file, or rebuild it from its input.",
                v.w, v.w2
            ));
        }
        // A state that keeps no count of the scaler's rows and has learned
        // some was saved before the rules that read it, and goes on under
        // its own ([`Warmup::legacy`]); one that has learned none has none.
        let legacy = v.rows.is_none() && (v.w > 0.0 || v.switched);
        Ok(Self {
            w: v.w,
            w2: v.w2,
            switched: v.switched,
            w2_scale: v.w2_scale,
            rows: v.rows.unwrap_or(0.0),
            terms: v.terms,
            legacy,
        })
    }
}

impl Warmup {
    /// Kish's count of the rows the scaler has learned, `(Σ w)² / Σ w²`:
    /// 0 before any row of positive weight. The squares are kept at a power
    /// of two of their own ([`crate::sqsum`]), so weights too small to
    /// square in a double count as rows (review 2026-11-23, REG-12): at
    /// `1e-200` the count was 0 for good and the fit never switched.
    #[inline]
    pub fn count(&self) -> f64 {
        crate::sqsum::count(self.w, self.w2, self.w2_scale).unwrap_or(0.0)
    }

    /// Whether every feature's scale is known (the module docs): from the
    /// row after that, the fit is held so that the scaler's moving moves no
    /// prediction.
    pub fn switched(&self) -> bool {
        self.switched
    }

    /// The warm-up as a state saved before these rules reads, for a test
    /// of such a state ([`Warmup::legacy`]).
    #[cfg(test)]
    pub(crate) fn keep_rules_before_584(&mut self) {
        self.legacy = true;
    }

    /// **One row's weight, in the stream's own units**: the scaler's weight
    /// `scaler_w` over its weighted rows, each decayed by the scaler's
    /// factor (the module docs). Exactly 1 on a stream of unit weights; 1
    /// before any row, where the scaler holds nothing to weigh it against.
    /// Every weight a row is read at and every floor the scaler's history
    /// keeps is in this unit, so that a stream whose weights are all scaled
    /// by `c` is read as the unscaled one (`sgd.rs`, `scaler_decay`).
    #[inline]
    pub(crate) fn row_weight(&self, scaler_w: f64) -> f64 {
        if self.legacy {
            return crate::sqsum::per_weight(self.w, self.w2, self.w2_scale).unwrap_or(1.0);
        }
        if self.rows > 0.0 && scaler_w > 0.0 {
            scaler_w / self.rows
        } else {
            1.0
        }
    }

    /// The weight a row is read at against the moments that include it,
    /// and the least weight the scaler's history keeps into it (the floor
    /// `sgd.rs`'s `scaler_decay` takes), `scaler_w` the scaler's weight.
    ///
    /// **The read.** While the scaler warms up: one row's
    /// ([`Self::row_weight`]), whatever the row's own, so `predict`, which
    /// has no weight (it passes `f64::INFINITY`), reads what the step reads.
    /// Once the fit is held in the caller's units a prediction reads no
    /// moment, and the row is read at its own weight, at most one row's: its
    /// share of the moments is then the share the scaler's update gives it,
    /// and never more than a typical row's.
    ///
    /// **The floor.** Once switched: one row's. Before: `n / (n + 1)` of one
    /// row's, `n` Kish's count, half a row after the first. Before the
    /// switch the floor must not bind on a regular stream, and after the
    /// first row the history *is* one row. At unit weights the history
    /// before row `n + 1` weighs `lam·(1 − lam^n)/(1 − lam)`, which at a
    /// half-life of one row is `1 − 2^-n`, 1/2 at row 2; `n/(n + 1)` lies
    /// under it at every `n` and meets it at `n = 1`, so the floor binds on
    /// no regular unit-weight stream whose half-life is a row or more, and
    /// still holds a share of the moments after a long gap early in the
    /// stream (`pa`'s error after a gap at row 20 or 21 within 3.7 times the
    /// same rows' with no gap, where it was up to 1e19 times).
    #[inline]
    pub(crate) fn read(&self, scaler_w: f64, weight: f64) -> (f64, f64) {
        let one = self.row_weight(scaler_w);
        if self.switched {
            (one.min(weight), one)
        } else {
            let n = self.count();
            (one, one * (n / (n + 1.0)))
        }
    }

    /// [`Self::read`] before the switch, on every row: the read of a fit that
    /// is never held in the caller's units, `ftrl`'s under `standardize`,
    /// whose weights are a closed form of its sums with no iterate to map.
    /// The row is read at one row's weight, so `predict` (no weight) reads
    /// what the step reads, and the history keeps `n / (n + 1)` of one
    /// row's into it, `n` Kish's count, which stops at the switch.
    pub(crate) fn read_in_moments(&self, scaler_w: f64) -> (f64, f64) {
        let one = self.row_weight(scaler_w);
        let n = self.count();
        (one, one * (n / (n + 1.0)))
    }

    /// The scaler learns the row `raw` (`[1, x]` under an intercept, `off`
    /// 1; `x` without) at `weight`, after a decay of `lam` with the history
    /// kept at `floor` at least (`sgd.rs`'s `scaler_decay`), and the
    /// warm-up with it: the scaler's weighted rows take the scaler's factor,
    /// and until the switch the row joins Kish's count and each feature's
    /// terms. `late` is the decay a row learned late has already taken, in
    /// `weight`. `true` on the row that makes the switch.
    pub(crate) fn learn_row(
        &mut self,
        sc: &mut EwDiag,
        raw: &[f64],
        off: usize,
        lam: f64,
        (weight, late): (f64, Option<f64>),
        floor: f64,
    ) -> bool {
        let factor = crate::sgd::scaler_decay(sc, lam, weight, floor);
        if !self.switched && !self.legacy {
            self.take_terms(sc, raw, off, factor, weight);
        }
        sc.update(raw, factor, weight);
        self.count_rows(factor, weight, late);
        if self.switched {
            return false;
        }
        // Undecayed, so a row learned late counts at its own weight.
        let own = crate::own_size::own(weight, self.aged_by(late));
        self.w += own;
        crate::sqsum::add(&mut self.w2, &mut self.w2_scale, 1.0, own);
        self.switched = if self.legacy {
            self.count() >= 22.0
        } else {
            self.settled()
        };
        if self.switched {
            self.terms = Vec::new();
        }
        self.switched
    }

    /// Whether the scaler warm-up has switched to steady state.
    #[inline]
    pub(crate) fn is_switched(&self) -> bool {
        self.switched
    }

    /// The scaler has learned the row at `weight` after the decay `factor`
    /// itself, in the read that held the row (`sgd.rs`'s
    /// `standardize_row_learning`): its weighted rows take the same factor.
    /// Only once switched, where the row joins no count and no term.
    #[inline]
    pub(crate) fn count_row(&mut self, factor: f64, weight: f64, late: Option<f64>) {
        debug_assert!(self.switched);
        self.count_rows(factor, weight, late);
    }

    /// The scaler's weighted rows after one of `weight`, `N ← λ N + 1`: the
    /// same operation as the scaler's weight, `λ·W + w`, so at unit weights
    /// the two are the same double and one row's weight is 1. A row learned
    /// `late` is `λ^a` of one, as its weight in `W` is `λ^a` of its own.
    #[inline]
    fn count_rows(&mut self, factor: f64, weight: f64, late: Option<f64>) {
        let row = crate::own_size::aged(1.0, self.aged_by(late));
        self.rows = factor * self.rows + if weight > 0.0 { row } else { 0.0 };
    }

    /// The decay a row learned `late` has taken, as the sums here read it:
    /// none in a warm-up that goes on under the rules it was saved under.
    #[inline]
    fn aged_by(&self, late: Option<f64>) -> Option<f64> {
        late.filter(|_| !self.legacy)
    }

    /// Each feature's term of the row, read off the scaler before it learns
    /// the row: `w·a·d²` about the mean with an intercept, `a` the history's
    /// share of the moments with the row in (0 on the first row, whose
    /// deviation is from nothing), and `w·x²` without one.
    #[cold]
    #[inline(never)]
    fn take_terms(&mut self, sc: &EwDiag, raw: &[f64], off: usize, factor: f64, weight: f64) {
        let k = raw.len();
        if self.terms.len() != k - off + 1 {
            self.terms = vec![Terms::default(); k - off + 1];
        }
        let carried = factor * sc.n_eff();
        let a = if carried > 0.0 {
            carried / (carried + weight)
        } else {
            0.0
        };
        let (weights, features) = self.terms.split_first_mut().expect("sized above");
        weights.take(factor, weight.max(0.0));
        for (t, i) in features.iter_mut().zip(off..k) {
            let term = if weight <= 0.0 {
                0.0
            } else if off == 1 {
                // The scaler's own deviation, as its variance takes it
                // (`crate::comp::resolved`).
                let d = crate::comp::resolved(sc.deviation(i, raw[i]), raw[i], sc.mean(i));
                weight * a * d * d
            } else {
                weight * raw[i] * raw[i]
            };
            t.take(factor, if term.is_finite() { term } else { 0.0 });
        }
    }

    /// Whether every feature with a spread has its variance's relative
    /// variance at most [`PRECISION2`], and some feature has one (the module
    /// docs): `max(n_w / n_t − 1, 2) / (n − 1)`, `n` Kish's count of the
    /// rows, undecayed, and `n_w` and `n_t` the Kish counts of the rows'
    /// weights and of the feature's terms over the scaler's memory. Not
    /// before a second row, where `n − 1` is 0; and never on less than the
    /// normal law's `2`: over the first rows the terms are too few numbers to
    /// read a tail from, and two that fall close by chance read as a
    /// variance known to the bit.
    fn settled(&self) -> bool {
        let n = self.count();
        // `n > 1`, NaN refused with it.
        if n.partial_cmp(&1.0) != Some(std::cmp::Ordering::Greater) {
            return false;
        }
        let Some((weights, features)) = self.terms.split_first() else {
            return false;
        };
        let Some(nw) = crate::sqsum::count(weights.s1, weights.s2, weights.s2_scale) else {
            return false;
        };
        let mut any = false;
        for t in features {
            if t.s1 > 0.0 {
                any = true;
                let Some(nt) = crate::sqsum::count(t.s1, t.s2, t.s2_scale) else {
                    return false;
                };
                let rel = (nw / nt - 1.0).max(2.0) / (n - 1.0);
                // `rel <= ρ²`, NaN refused with it.
                if rel.partial_cmp(&PRECISION2).is_none_or(|o| o.is_gt()) {
                    return false;
                }
            }
        }
        any
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// Irwin-Hall: twelve uniforms on `[-1, 1]`, halved, variance 1.
    fn normal(s: &mut u64) -> f64 {
        (0..12).map(|_| lcg(s)).sum::<f64>() * 0.5
    }

    /// Feeds `rows` at `weight` through a scaler of `[1, x]` and returns the
    /// row (1-based) the warm-up switched on.
    fn switch_row(rows: &[Vec<f64>], weight: impl Fn(usize) -> f64, lam: f64) -> Option<usize> {
        let k = rows[0].len() + 1;
        let mut sc = EwDiag::new(k);
        let mut w = Warmup::default();
        let mut raw = vec![1.0; k];
        for (i, x) in rows.iter().enumerate() {
            raw[1..].copy_from_slice(x);
            let (_, floor) = w.read(sc.n_eff(), weight(i));
            if w.learn_row(&mut sc, &raw, 1, lam, (weight(i), None), floor) {
                assert!(w.switched() && w.terms.is_empty());
                return Some(i + 1);
            }
        }
        None
    }

    fn stream(n: usize, f: impl Fn(&mut u64) -> Vec<f64>) -> Vec<Vec<f64>> {
        let mut s = 21u64;
        (0..n).map(|_| f(&mut s)).collect()
    }

    /// The switch is the row on which every feature's variance's relative
    /// variance, `(n / n_t − 1) / (n − 1)` from the rows' own terms, first
    /// falls to 0.3² (review 584, M6-3 and M6-9): computed here by hand from
    /// the rows, centred on the running mean before each row, it agrees
    /// with the model's to the row, the normal law's `2 / (n − 1)` its floor:
    /// row 24 at the earliest.
    #[test]
    fn the_switch_comes_when_every_scale_is_known() {
        let rows = stream(200, |s| vec![normal(s), 3.0 + 0.1 * normal(s)]);
        let got = switch_row(&rows, |_| 1.0, 1.0).unwrap();
        let mut sums = [(0.0f64, 0.0f64); 2];
        let mut mean = [0.0f64; 2];
        let mut want = None;
        for (i, x) in rows.iter().enumerate() {
            let n = (i + 1) as f64;
            for (f, &v) in x.iter().enumerate() {
                let d = v - mean[f];
                let t = ((n - 1.0) / n) * d * d;
                sums[f].0 += t;
                sums[f].1 += t * t;
                mean[f] += d / n;
            }
            let ok = n > 1.0
                && 2.0 / (n - 1.0) <= 0.09
                && sums
                    .iter()
                    .all(|&(s1, s2)| s1 > 0.0 && (n / (s1 * s1 / s2) - 1.0) / (n - 1.0) <= 0.09);
            if ok {
                want = Some(i + 1);
                break;
            }
        }
        assert_eq!(Some(got), want);
        assert!((24..=40).contains(&got), "{got}");
    }

    /// A heavy-tailed feature waits until its scale is known as well as a
    /// normal one's (M6-9): its terms spread wider, so it switches later;
    /// at a fixed count of 22 rows its scale's relative error was 1.15 at a
    /// kurtosis of 30.
    #[test]
    fn a_heavy_tailed_feature_waits_longer() {
        let normal_rows = stream(2000, |s| vec![normal(s)]);
        let heavy_rows = stream(2000, |s| {
            let u = lcg(s);
            // A normal scaled by a large factor one row in twenty.
            let scale = if u > 0.9 { 6.0 } else { 1.0 };
            vec![scale * normal(s)]
        });
        let a = switch_row(&normal_rows, |_| 1.0, 1.0).unwrap();
        let b = switch_row(&heavy_rows, |_| 1.0, 1.0).unwrap();
        assert!(b > 2 * a, "normal {a}, heavy {b}");
    }

    /// A constant weight that is not a power of two switches on the row a
    /// weight of 1 does (M6-3): the statistic is continuous in the data, so
    /// no stream's switch hangs on how a count rounds. Kish's count against
    /// 22 switched 209 of the weights 0.01 to 4.99 a row late, 0.1, 0.3 and
    /// 0.7 among them.
    #[test]
    fn a_constant_weight_switches_on_the_unit_weights_row() {
        let rows = stream(300, |s| vec![normal(s), 2.0 * normal(s), 5.0 + normal(s)]);
        for lam in [1.0, 0.5f64.powf(1.0 / 20.0)] {
            let at_one = switch_row(&rows, |_| 1.0, lam).unwrap();
            for c in [0.1, 0.3, 0.7, 2.5, 1e-200, 1e200] {
                assert_eq!(
                    switch_row(&rows, |_| c, lam),
                    Some(at_one),
                    "weight {c}, lam {lam}"
                );
            }
        }
    }

    /// A feature with no spread holds nothing up, but some feature must
    /// have one: constant features alone never switch, and beside a varying
    /// one they switch with it. A row of weight 0 adds nothing.
    #[test]
    fn a_constant_feature_holds_nothing_up() {
        let both = stream(300, |s| vec![normal(s), 4.0]);
        let alone = stream(300, |s| vec![normal(s)]);
        assert_eq!(
            switch_row(&both, |_| 1.0, 1.0),
            switch_row(&alone, |_| 1.0, 1.0)
        );
        let constant = stream(300, |_| vec![4.0, -1.0]);
        assert_eq!(switch_row(&constant, |_| 1.0, 1.0), None);
        let zeros = switch_row(&alone, |i| if i % 3 == 1 { 0.0 } else { 1.0 }, 1.0).unwrap();
        let skipped: Vec<Vec<f64>> = alone
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 3 != 1)
            .map(|(_, x)| x.clone())
            .collect();
        let at = switch_row(&skipped, |_| 1.0, 1.0).unwrap();
        let idx = (0..).filter(|i| i % 3 != 1).nth(at - 1).unwrap();
        assert_eq!(zeros, idx + 1, "rows of weight 0 count for nothing");
    }

    /// One row's weight is the scaler's weight over its weighted rows,
    /// decayed alike (M6-2): exactly 1 at unit weights, `c` at every weight
    /// `c`, and it follows the weights' level, where `Σw²/Σw` of the
    /// warm-up's rows, frozen at the switch, did not.
    #[test]
    fn a_rows_weight_follows_the_weights() {
        let lam = 0.5f64.powf(1.0 / 20.0);
        for (c, exact) in [(1.0, true), (0.25, true), (0.3, false)] {
            let mut sc = EwDiag::new(2);
            let mut w = Warmup::default();
            assert_eq!(w.row_weight(sc.n_eff()), 1.0, "before any row");
            for i in 0..200 {
                let (_, floor) = w.read(sc.n_eff(), c);
                w.learn_row(&mut sc, &[1.0, f64::from(i % 7)], 1, lam, (c, None), floor);
                let one = w.row_weight(sc.n_eff());
                if exact {
                    assert_eq!(one, c, "row {i}");
                } else {
                    assert!((one - c).abs() < 1e-14, "row {i}: {one}");
                }
            }
        }
        // Weights 1 for 200 rows, then 0.01: the unit follows them down.
        let mut sc = EwDiag::new(2);
        let mut w = Warmup::default();
        for i in 0..400 {
            let wt = if i < 200 { 1.0 } else { 0.01 };
            let (_, floor) = w.read(sc.n_eff(), wt);
            w.learn_row(
                &mut sc,
                &[1.0, lcg(&mut 7u64.wrapping_add(i))],
                1,
                lam,
                (wt, None),
                floor,
            );
        }
        let one = w.row_weight(sc.n_eff());
        assert!((one - 0.01).abs() < 1e-3, "{one}");
        // A row of weight 0 moves neither sum.
        let before = (w.rows, sc.n_eff());
        let (_, floor) = w.read(sc.n_eff(), 0.0);
        w.learn_row(&mut sc, &[1.0, 3.0], 1, 1.0, (0.0, None), floor);
        assert_eq!((w.rows, sc.n_eff()), before);
    }

    /// Weights too small to square in a double count as rows (review
    /// 2026-11-23, REG-12), and so do their terms: the switch at every
    /// weight `2^-664` is the switch at 1.
    #[test]
    fn weights_too_small_to_square_count_as_rows() {
        let tiny = crate::sqsum::ldexp(1.0, -664);
        let rows = stream(200, |s| vec![normal(s)]);
        assert_eq!(
            switch_row(&rows, |_| tiny, 1.0),
            switch_row(&rows, |_| 1.0, 1.0)
        );
    }

    /// A state saved before these rules -- rows learned, no count of them
    /// -- goes on under its own (CLAUDE.md rule 5): one row's weight is
    /// `Σw²/Σw` of its rows whatever the scaler holds, the switch comes at
    /// 22 rows of Kish's count, and it is written as it was read.
    #[test]
    fn a_state_saved_before_the_rules_keeps_its_own() {
        #[derive(Serialize)]
        struct Old {
            w: f64,
            w2: f64,
            switched: bool,
        }
        let old = Old {
            w: 6.0,
            w2: 10.0,
            switched: false,
        };
        let bytes = rmp_serde::to_vec_named(&old).unwrap();
        let mut w: Warmup = rmp_serde::from_slice(&bytes).unwrap();
        assert!(w.legacy);
        assert_eq!(w.row_weight(17.25), 10.0 / 6.0);
        assert_eq!(
            rmp_serde::to_vec_named(&w).unwrap(),
            bytes,
            "written as read"
        );
        let mut sc = EwDiag::new(2);
        let mut rows = 0;
        while !w.learn_row(
            &mut sc,
            &[1.0, f64::from(rows % 5)],
            1,
            1.0,
            (1.0, None),
            0.0,
        ) {
            rows += 1;
            assert!(rows < 100, "the switch never came");
        }
        let n = w.count();
        assert!((22.0..23.0).contains(&n), "{n}");
        assert!(w.terms.is_empty());
        // Its rules are the ones it was saved under for a late row too: the
        // weight as handed, and a whole row.
        let mut old: Warmup = rmp_serde::from_slice(&bytes).unwrap();
        old.learn_row(
            &mut EwDiag::new(2),
            &[1.0, 2.0],
            1,
            1.0,
            (0.5, Some(0.5)),
            0.0,
        );
        assert_eq!((old.w, old.w2, old.rows), (6.5, 10.25, 1.0));
        let none = rmp_serde::to_vec_named(&Old {
            w: 0.0,
            w2: 0.0,
            switched: false,
        })
        .unwrap();
        assert_eq!(
            rmp_serde::from_slice::<Warmup>(&none).unwrap(),
            Warmup::default()
        );
    }

    #[test]
    fn a_damaged_warmup_is_refused() {
        #[derive(Serialize)]
        struct Raw {
            w: f64,
            w2: f64,
            switched: bool,
        }
        for (w, w2) in [(f64::NAN, 1.0), (1.0, -1.0), (f64::INFINITY, 1.0)] {
            let bytes = rmp_serde::to_vec_named(&Raw {
                w,
                w2,
                switched: false,
            })
            .unwrap();
            let got = rmp_serde::from_slice::<Warmup>(&bytes);
            assert!(
                got.as_ref()
                    .is_err_and(|e| e.to_string().contains("weight sums")),
                "{w} {w2}: {got:?}"
            );
        }
        let good = Warmup {
            w: 3.0,
            w2: 5.0,
            switched: false,
            w2_scale: 0,
            rows: 3.0,
            terms: vec![Terms {
                s1: 2.0,
                s2: 3.0,
                s2_scale: 0,
            }],
            legacy: false,
        };
        let back: Warmup = rmp_serde::from_slice(&rmp_serde::to_vec_named(&good).unwrap()).unwrap();
        assert_eq!(back, good);
        let back: Warmup = rmp_serde::from_slice(&rmp_serde::to_vec(&good).unwrap()).unwrap();
        assert_eq!(back, good);
        for bad in [
            Warmup {
                w2_scale: 5000,
                ..good.clone()
            },
            Warmup {
                rows: -1.0,
                ..good.clone()
            },
            Warmup {
                terms: vec![Terms {
                    s1: f64::NAN,
                    s2: 1.0,
                    s2_scale: 0,
                }],
                ..good.clone()
            },
            // Terms kept past the switch, which drops them.
            Warmup {
                switched: true,
                ..good.clone()
            },
        ] {
            let bytes = rmp_serde::to_vec_named(&bad).unwrap();
            assert!(rmp_serde::from_slice::<Warmup>(&bytes).is_err(), "{bad:?}");
        }
    }
}

#[cfg(test)]
mod mutant_tests;

#[cfg(test)]
mod late_tests;

#[cfg(test)]
mod size_tests;
