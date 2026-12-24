//! What a classifier's gate reads of a row before it serves the row's
//! probabilities: their expected excess log loss, in nats, from each pair of
//! classes' log-odds and its variance ([`crate::Multinomial`]'s and
//! [`crate::Ordinal`]'s docs, *Serving*).
//!
//! At a row with probabilities `p`, the log-odds `z_a − z_b` of each pair of
//! the `C` classes with its variance `s²_ab`, and each class's share `π_c` of
//! the weight the fit holds ([`shares_into`]):
//!
//! ```text
//! m = p_a + p_b,   ℓ = |z_a − z_b|,   t = max(ℓ − s_ab, 0)
//! r = m² e^−t / (1 + e^−t)²                  the pair's weight one standard error nearer to even odds
//! c = max(p_a p_b, min(π_a, π_b) m)          its weight at the row, or at its share
//! E_row   = ½ Σ_{a<b} min(r, c) s²_ab
//! E_share = ½ Σ_{a<b} π_a π_b s̃²_ab
//! ```
//!
//! `s̃²` is `s²` itself where the log-odds are linear in the fit
//! ([`crate::Multinomial`], and [`crate::Ordinal`] under the logit), and
//! under `ordinal`'s other links the variance on the link's own scale (its
//! docs, *Serving*).
//!
//! **Why not the fitted weight.** Serving `p̂` where the truth is `p` costs
//! `KL(p || p̂)`, to second order `½ Σ_{a<b} p_a p_b (δ_a − δ_b)²` for errors
//! `δ` of the scores. Read at the fitted probabilities its expectation is
//! `½ Σ p_a p_b s²_ab`, and a thin fit's probabilities are overconfident
//! exactly where its error is largest, so that number is smallest where the
//! loss is worst. For two classes the expectation over `δ ~ N(0, s²)` is
//! `∫ σ'(ℓ + t) |t| Q(|t|/s) dt` (`σ` the logistic function, `Q` the normal's
//! upper tail), a kernel of mass `s²/2` whose mean distance from `ℓ` is `1.06
//! s`: reading `σ'` at `ℓ − s` reads it at the kernel's centre on the side
//! where it is larger. By quadrature, for two classes of even share, that is
//! at or above the expectation for `ℓ <= 5` or `s <= 1.5`.
//!
//! **Where it reads low.** Past both, on log-odds that are extreme and very
//! uncertain at once, it is under the expectation, and more so the further
//! out:
//!
//! ```text
//! ℓ    s    read     exact    times under
//! 7    3    0.080    0.106     1.3
//! 8    4    0.141    0.214     1.5
//! 9    4    0.053    0.143     2.7
//! 10   4    0.020    0.090     4.6
//! 10   5    0.083    0.257     3.1
//! 15   4    0.0001   0.0042    32
//! 15   6    0.0022   0.113     51
//! ```
//!
//! Most of these losses are within the limit all the same, but not all: at
//! a `max_se` of 1 a row at `ℓ = 10`, `s = 5` is served at twice the limit's
//! 0.125. [`ClassSeGate::Probability`] serves such a row. The default does
//! not between classes of even share, whose standard error `E_share` holds
//! to `max_se`; it can where one of the two is rare (at a share of 1%, up to
//! `s = 5`).
//!
//! **Why the share caps it.** One standard error nearer to even odds a class
//! known from its count to be rare reads as a likely one. Over the stream's
//! rows the lesser of two probabilities averages at most the lesser share,
//! so a pair's weight `p_a p_b <= min(p_a, p_b) (p_a + p_b)` is held to
//! `min(π_a, π_b) m`, and never under the row's own `p_a p_b`.
//!
//! **The limit** is `max_se² / 8`, what two classes at even odds read at a
//! standard error of `max_se`.

use serde::{Deserialize, Serialize};

/// What a classifier's gate holds to `max_se² / 8` before it serves a row's
/// probabilities.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassSeGate {
    /// The row's expected excess log loss, and the same with each pair of
    /// classes at its share of the stream, so a row whose log-odds are
    /// unsure is withheld however extreme its probabilities.
    #[default]
    LogOdds,
    /// The row's expected excess log loss alone.
    Probability,
}

impl ClassSeGate {
    pub(crate) fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// Each class's share of the weight the fit holds, `max(w_c, floor) / Σ_c
/// max(w_c, floor)`, into `out`: `floor` is the weight the prior's own
/// pseudo-row gives each class, so a class no row has taken has a share
/// above 0.
pub(crate) fn shares_into(class_w: &[f64], floor: f64, out: &mut Vec<f64>) {
    out.clear();
    out.extend(class_w.iter().map(|&w| w.max(floor)));
    let total: f64 = out.iter().sum();
    for v in out {
        *v /= total;
    }
}

/// One of a pair's two classes: its probability at the row and its share.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Class {
    pub p: f64,
    pub share: f64,
}

/// The variance of a pair's log-odds at the row.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Variance {
    /// All of it, `s²`.
    pub row: f64,
    /// The part the classes' levels have were the slopes known, `s²_lev`.
    pub level: f64,
    /// `s̃²`, which the shares' sum reads.
    pub share: f64,
}

/// The row's two sums over the pairs of classes (the module docs), and the
/// limit they are held to.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ClassRisk {
    limit: f64,
    by_share: bool,
    row: f64,
    share: f64,
}

impl ClassRisk {
    pub(crate) fn new(max_se: f64, gate: ClassSeGate) -> Self {
        Self {
            limit: max_se * max_se / 8.0,
            by_share: gate == ClassSeGate::LogOdds,
            row: 0.0,
            share: 0.0,
        }
    }

    /// Add the pair `(a, b)`, `gap = |z_a − z_b|` its log-odds (from the
    /// scores: a probability can underflow) and `var` their variance:
    /// `false` once the row is past the limit, which no later pair undoes,
    /// as every term is at least 0. A term that is not a number, or
    /// infinite, is past it.
    #[inline]
    pub(crate) fn add(&mut self, a: Class, b: Class, gap: f64, var: Variance) -> bool {
        let (near_even, capped) = pair_weights(a, b, gap, var.row.sqrt());
        // Rounding, and the bias a decay adds, can put the level's past the
        // whole; one that is not a number is given no cap.
        let level = if var.level > var.row {
            var.row
        } else if var.level > 0.0 {
            var.level
        } else {
            0.0
        };
        self.row += 0.5 * (capped * level + near_even * (var.row - level));
        self.share += 0.5 * (a.share * b.share) * var.share;
        self.serves()
    }

    /// Whether the pairs added so far are within the limit.
    #[inline]
    pub(crate) fn serves(&self) -> bool {
        self.row <= self.limit && (!self.by_share || self.share <= self.limit)
    }
}

/// `(r, min(r, c))` (the module docs); not numbers where the log-odds are
/// not finite.
#[inline]
fn pair_weights(a: Class, b: Class, gap: f64, s: f64) -> (f64, f64) {
    if !gap.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let m = a.p + b.p;
    let e = (-(gap - s).max(0.0)).exp();
    let near_even = m * m * e / ((1.0 + e) * (1.0 + e));
    let at_share = (a.p * b.p).max(a.share.min(b.share) * m);
    (near_even, near_even.min(at_share))
}

#[cfg(test)]
pub(crate) mod probe;
#[cfg(test)]
pub(crate) mod tests;
