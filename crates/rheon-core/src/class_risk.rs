//! What a classifier's gate reads of a row before it serves the row's
//! probabilities: their expected excess log loss, in nats, from each pair of
//! classes' log-odds and its variance ([`crate::Multinomial`]'s and
//! [`crate::Ordinal`]'s docs, *Serving*).
//!
//! At a row with probabilities `p`, the log-odds `z_a − z_b` of each pair of
//! the `C` classes with its variance `s²_ab`, of which `v_ab` is the
//! classes' levels' (below), and each class's share `π_c` of the weight the
//! fit holds ([`shares_into`]):
//!
//! ```text
//! m = p_a + p_b,   ℓ = |z_a − z_b|,   t = max(ℓ − s_ab, 0)
//! r = m² e^−t / (1 + e^−t)²                  the pair's weight one standard error nearer to even odds
//! c = max(p_a p_b, min(π_a, π_b) m)          its weight at the row, or at its share
//! E_row   = ½ Σ_{a<b} (min(r, c) v_ab + r (s²_ab − v_ab))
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
//! The table's cells are not a bound: there is none. Along a ray from the
//! mean row `ℓ` and `s` grow together, so wherever a fitted log-odds is more
//! than one standard error from 0 `E_row` falls to 0 as the row moves out,
//! while the loss of a wrong sign grows with the distance.
//! [`ClassSeGate::Probability`] serves such rows. At 2 even classes with
//! slopes `(1, −0.8)`, at rows whose true odds are even, 6, 10, 20 and 40
//! standard deviations out across the slope, it serves 1.0%, 1.8%, 5.1% and
//! 10.5% of reads at 1.9, 3.3, 6.2 and 11.4 nats under a half-life of 20 rows. The
//! default serves none of them: `E_share` holds the standard error between
//! classes of even share to `max_se`. It does not where one of the two is
//! rare (at a share of 1%, up to `s = 5`), which is the next part's case.
//!
//! **Why the share caps the level's variance, and no more.** One standard
//! error nearer to even odds a class known from its count to be rare reads
//! as a likely one, and one class of 0.1% then shuts the gate on every row.
//! But a count places a class's level alone. With the fit's information in
//! blocks of the levels `α` (the intercepts, or `ordinal`'s thresholds) and
//! the slopes `β`, `H = [A B; B' D]`, a contrast with gradient `(g, x)` over
//! them has the variance
//!
//! ```text
//! (g, x)' H⁻¹ (g, x) = g'A⁻¹g + (x − B'A⁻¹g)' (D − B'A⁻¹B)⁻¹ (x − B'A⁻¹g)
//! ```
//!
//! The first term is the variance were the slopes known: `v_ab`, read
//! through the models' own error (`r A⁻¹ + (1 − r) A⁻¹P_αα A⁻¹`, times
//! `u`). It is the same at every row where the scores are linear, whatever
//! the features' origin, and for two classes `A = Σ w p(1 − p)`, so at a
//! rare one `v_ab` is near `1/n_a + 1/n_b` in Kish's counts of the two: the
//! part the counts place. The second is the slopes' at the row, 0 at the
//! rows' own weighted mean and without bound away from it. A share is the
//! class's average over the stream and says nothing of a row far out along
//! its slopes, where it can be the likely one, so that part keeps the weight
//! `r`. The cap itself: over the stream's rows the lesser of two
//! probabilities averages at most the lesser share, so `p_a p_b <=
//! min(p_a, p_b) (p_a + p_b)` is held to `min(π_a, π_b) m`, and never under
//! the row's own `p_a p_b`. A fit without intercepts has no level, and no
//! cap.
//!
//! Read at fixed rows, 2 features, a class of 1% with a slope of 1.5, by its
//! true probability `p` there, with the cap on the whole of `s²`, with `v_ab
//! = 1/n_a + 1/n_b` from the counts, and as here (share of reads served, at
//! mean nats; the limit is 0.125):
//!
//! ```text
//! half-life  p     whole              counts             the levels' block
//! 100        0.25  72.3% at 0.206     33.3% at 0.199     30.4% at 0.197
//! 100        0.41  35.5% at 0.695      5.0% at 0.648      4.5% at 0.647
//! 100        0.60  19.1% at 1.543      1.1% at 1.778      1.0% at 1.619
//! 30         0.25  45.1% at 0.404      1.4% at 0.437      1.0% at 0.529
//! 30         0.60  21.6% at 1.866      0.3% at 2.950      0.3% at 2.950
//! none       0.60  49.4% at 0.381     33.4% at 0.105     33.5% at 0.105
//! ```
//!
//! The two splits part little. The block needs no count of a class no row
//! has taken, reads the prior as the rest of the variance does, and is never
//! past `s²` under `H` alone, so it is the one used.
//!
//! What is left is at a true probability near a quarter, where the reads
//! served are those whose fit has not yet seen the slope. In
//! [`crate::Multinomial`] most of it is the information kept in one pass, each
//! row's at the fit before it: read again at the served fit it falls from
//! 0.198 to 0.142 nats at 2 features. In [`crate::Ordinal`] it is not that,
//! and its cause is not known.
//! At a half-life of 100 rows they cost 0.20 to 0.27 nats, about twice the
//! limit, on 19% to 30% of reads at 2 to 10 features, and
//! [`crate::Ordinal`]'s at two classes 0.27 to 0.31 on 44% to 48% (a true
//! probability of 0.18). Further out it is whole nats, on at most 5% of
//! reads and mostly under 1% (`multinomial/probe_tests.rs` and
//! `ordinal/probe_tests.rs` hold the bounds).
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
    /// scores: a probability can underflow), `var` their variance and
    /// `level` the part of `var.row` the classes' levels have were the slopes
    /// known, `v`, read only where the share caps it: `false` once the row is past the limit, which no later pair undoes,
    /// as every term is at least 0. A term that is not a number, or
    /// infinite, is past it.
    #[inline]
    pub(crate) fn add(
        &mut self,
        a: Class,
        b: Class,
        gap: f64,
        var: Variance,
        level: impl FnOnce() -> f64,
    ) -> bool {
        let (near_even, capped) = pair_weights(a, b, gap, var.row.sqrt());
        self.row += 0.5
            * if capped < near_even {
                // Rounding, and the bias a decay adds, can put the level's
                // past the whole; one that is not a number is given no cap.
                let level = level();
                let level = if level > 0.0 { level.min(var.row) } else { 0.0 };
                capped * level + near_even * (var.row - level)
            } else {
                near_even * var.row
            };
        self.share += 0.5 * (a.share * b.share) * var.share;
        self.serves()
    }

    /// Whether the pairs added so far are within the limit.
    #[inline]
    pub(crate) fn serves(&self) -> bool {
        self.row <= self.limit && (!self.by_share || self.share <= self.limit)
    }
}

/// Whether the share can cap any pair's weight at a row of probabilities `p`,
/// so whether its levels need reading: `r <= m²/4`, and the cap is at least
/// `min(π_a, π_b) m`.
pub(crate) fn may_cap(p: &[f64], shares: &[f64]) -> bool {
    (1..p.len()).any(|b| (0..b).any(|a| p[a] + p[b] > 4.0 * shares[a].min(shares[b])))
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

#[cfg(test)]
mod gate_tests;
