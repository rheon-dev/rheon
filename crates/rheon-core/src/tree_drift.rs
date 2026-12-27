//! Drift adaptation for the Hoeffding trees (`alternate_share`): at a node
//! whose error rises, an alternate subtree grows beside the node, within a
//! fixed share of the tree's byte cap; the read follows it while it leads,
//! and it takes the node's place once it is better on the same rows.
//!
//! A Hoeffding tree never forgets: a split made under one concept stays, and
//! its leaves average every row they have seen. Under a change of concept the
//! Hoeffding Adaptive Tree (Bifet and Gavaldà 2009) grows a second subtree at
//! a node whose error rises and swaps it in when it is better. Its cost is the
//! second subtree, which is why it is held here to a share of the cap: the
//! alternates together hold at most `alternate_share` of `max_state_bytes`,
//! so the tree's total stays within the cap it had without them.
//!
//! **The read.** Along a row's path in the main tree, bottom-up, the read
//! from below a node is the main leaf's, or the read of the lowest
//! alternate under the node that leads its race (right on more than half
//! of its discordant weight so far, below). A node whose own alternate
//! leads reads the alternate in place of the read from below it, and the
//! row's prediction is the read from the root. The read is taken again on
//! every row and moves nothing, so it needs no significance; the class it
//! emits can come from a subtree not yet swapped in.
//!
//! **The flag ([`ErrorRise`]).** Each node of the main tree, branches and
//! leaves, watches the errors of the read from below it, `e` in `[0, 1]` at
//! weight `w`. The rows it keeps are cut in two where the upper Hoeffding
//! bound of the earlier part's mean is lowest, as HDDM_A does (Frías-Blanco,
//! Campo-Ávila, Ramos-Jiménez, Morales-Bueno, Ortiz-Díaz and Caballero-Mota
//! 2015), and the later part's mean is tested against the earlier part's:
//!
//! ```text
//! cut moves to now   where  mean(all) + eps(all) <= mean(pre) + eps(pre)
//!                           eps(S) = sqrt(ln(1 / delta) / (2 n_S))
//! flag               where  mean(post) - mean(pre) >= sqrt(ln(1 / delta) / 2 * (1 / n_pre + 1 / n_post))
//! ```
//!
//! with `n_S = W_S^2 / W2_S` the Kish effective size of the rows in `S`, the
//! size at which Hoeffding's inequality holds for a weighted mean of terms in
//! `[0, 1]`: the second line is that inequality for the difference of the
//! two parts' means, two independent sets of rows, so under a constant error
//! rate one look at a given cut flags with probability at most `delta`. The
//! cut is chosen and looked at again on every row, so `delta` is the level
//! of one look, not of a whole stream: over a long stationary stream a
//! watch flags now and then by chance, and what such a flag costs is an
//! alternate's life, held by the race's level below.
//!
//! The fall side mirrors the cut: a second prefix, the one whose mean's
//! lower bound is highest, and once the rows after it are below it by the
//! same bound, the rows up to it are forgotten (and the rise's prefix with
//! them, as far as it went). A node's learning phase, its error falling as
//! it fills, so does not mask a later rise: the rise is tested against the
//! level the error fell to, not against the phase's high early rows.
//!
//! The flag stands while the error stays risen; an alternate is grown when
//! it rises and dropped when it falls (the change it was grown for is over,
//! or was never there).
//!
//! **The swap ([`AltRace`]).** From its first row, an alternate reads every
//! row that passes its node beside the read from below the node, each before
//! either learns the row. The rows where exactly one of the two is right
//! (the error events differ) are McNemar's discordant rows: where the two err
//! at the same rate, the alternate is the right one on each with probability
//! 1/2, whatever that rate is. With `q` the weighted share of the discordant
//! rows the alternate was right on, `n` their Kish size and `t` their count,
//!
//! ```text
//! eps_t = sqrt(ln(2 t (t + 1) / alpha) / (2 n))
//! swap   where  q - 1/2 >= eps_t
//! prune  where  1/2 - q >= eps_t
//! ```
//!
//! Each look spends `alpha / (t (t + 1))` of the level, two-sided, and these
//! sum to `alpha` over every look, so where the two err alike a swap or a
//! prune is made with probability at most `alpha` over the alternate's whole
//! life, at whatever size it is first tested. No count of rows is waited for:
//! the bound itself is too wide to pass until the evidence is there. A prune
//! starts the node's watch again, so the risen level is its reference and
//! nothing grows there again without a new rise. A swap restarts the race
//! of every alternate above it on the path, which raced the subtree swapped
//! out: they keep what they learned, and race the tree as it now is.
//!
//! **Ties.** Every factor on all the weights gives the same decisions. The
//! statistics above have no unit, but at a factor that is no power of two
//! their sums round, so two sides that are equal are computed a few last bits
//! apart, and a bare comparison decides them by the factor. Each comparison
//! that can tie is read within the rounding of its two sides, with
//! `u = 2^-53` and `T` the rows summed. A sum of `T` weights at least 0 is
//! within `T u` of its value, and a weight times a factor within `u`:
//!
//! ```text
//! the lead      wins - W/2 > (T + 1) u W                       T the race's rows
//! a cut moves   within (4 T + 10) u (mean + eps)               T the tree's rows
//! ```
//!
//! The cut's bound is both sides' `(2 T + 2) u` of a mean and
//! `(3 T / 2 + 5) u` of an `eps`. It holds for the sums of rows added; after
//! the fall side forgets, the rest keeps the rounding of the rows taken out.
//! A mean's and an `eps`' tie is that of two prefixes of equal mean and equal
//! Kish size, as rows of weights 1 and 1 and the same two with one of weight
//! 4, none an error. [`read_slack`] and [`first_of_top`] are the same for
//! what the trees compare: a row's residuals and a leaf's classes. The flag's,
//! the swap's and the prune's own bounds need none: each compares a ratio of
//! the sums with a logarithm of a rational number, which none equals.
//!
//! **Portability.** The tests' logarithms call the pure-Rust `libm` crate
//! (case 1: a comparison at the rounding decides a discrete outcome, a flag,
//! a swap or a prune).

use serde::{Deserialize, Serialize};

use crate::hoeffding_tree_regressor::qo::kish_n;

/// Default confidence of the drift flag (`alternate_delta`).
pub const DEFAULT_DRIFT_DELTA: f64 = 0.002;
/// Default level of the swap and prune test over an alternate's life
/// (`switch_significance`).
pub const DEFAULT_SWITCH_SIGNIFICANCE: f64 = 0.05;

/// Packed bytes of a node's watch: [`ErrorRise`]'s nine sums and the tag of
/// its alternate.
pub(crate) const WATCH_BYTES: u64 = 9 * 8 + 1;
/// Packed bytes of a live alternate beside its subtree's nodes: its root
/// (`i32`) and [`AltRace`]'s four sums.
pub(crate) const ALT_BYTES: u64 = 4 + 4 * 8;
/// Packed bytes of the tree's three drift counters (alternates grown, swapped
/// in, pruned).
pub(crate) const COUNTER_BYTES: u64 = 3 * 8;

/// Drift adaptation's settings (see the module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AlternateCfg {
    /// The share of the tree's byte cap the alternates may hold together, in
    /// `(0, 1)`.
    pub share: f64,
    /// The drift flag's confidence, in `(0, 1)` (default
    /// [`DEFAULT_DRIFT_DELTA`]).
    pub delta: f64,
    /// The swap and prune test's level over an alternate's life, in `(0, 1)`
    /// (default [`DEFAULT_SWITCH_SIGNIFICANCE`]).
    pub switch_significance: f64,
}

impl AlternateCfg {
    /// The settings at `share`, the rest at their defaults.
    pub fn with_share(share: f64) -> Self {
        Self {
            share,
            delta: DEFAULT_DRIFT_DELTA,
            switch_significance: DEFAULT_SWITCH_SIGNIFICANCE,
        }
    }

    /// The alternates' byte budget under a tree cap of `cap` bytes.
    #[inline]
    pub(crate) fn budget(&self, cap: u64) -> u64 {
        let b = self.share * cap as f64;
        if b >= 0.0 { b as u64 } else { 0 }
    }

    /// `ln(1 / alternate_delta)`.
    #[inline]
    pub(crate) fn ln_inv_delta(&self) -> f64 {
        -libm::log(self.delta)
    }

    /// Refusals of out-of-range settings, `k_name` the model's name.
    pub(crate) fn check(&self, k_name: &str, no: &mut crate::Refusals) {
        let open = |v: f64| v.is_finite() && v > 0.0 && v < 1.0;
        if !open(self.share) {
            no.refuse(format!(
                "{k_name}: alternate_share must be finite, above 0 and below 1, but it is {}. \
                 Set alternate_share to the share of max_state_bytes the alternate subtrees \
                 may hold, such as 0.25.",
                self.share
            ));
        }
        if !open(self.delta) {
            no.refuse(format!(
                "{k_name}: alternate_delta must be finite, above 0 and below 1, but it is {}. Set \
                 alternate_delta to the drift flag's confidence, such as 0.002.",
                self.delta
            ));
        }
        if !open(self.switch_significance) {
            no.refuse(format!(
                "{k_name}: switch_significance must be finite, above 0 and below 1, but it is \
                 {}. Set switch_significance to the swap test's level, such as 0.05.",
                self.switch_significance
            ));
        }
    }
}

/// The weighted sums of a run of rows' errors: `(W, W2, sum w e)`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub(crate) struct ErrSums {
    w: f64,
    w2: f64,
    s: f64,
}

impl ErrSums {
    #[inline]
    fn mean(self) -> f64 {
        self.s / self.w
    }

    #[inline]
    fn n(self) -> f64 {
        kish_n(self.w, self.w2)
    }

    #[inline]
    fn minus(self, o: Self) -> Self {
        Self {
            w: self.w - o.w,
            w2: self.w2 - o.w2,
            s: self.s - o.s,
        }
    }

    #[inline]
    fn is_empty(self) -> bool {
        self.w <= 0.0
    }

    fn is_valid(self) -> bool {
        [self.w, self.w2, self.s]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
            && (self.w > 0.0) == (self.w2 > 0.0)
    }
}

/// A node's watch on its rows' errors: the rows it keeps (`a`), and two
/// prefixes of them, the one whose mean's upper bound is lowest (`p`, the
/// rise's earlier part) and the one whose mean's lower bound is highest
/// (`q`, the fall's earlier part).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub(crate) struct ErrorRise {
    a: ErrSums,
    p: ErrSums,
    q: ErrSums,
}

/// Whether the later part `later` is past the earlier part `earlier` by
/// Hoeffding's bound for a difference of two independent weighted means at
/// `half = ln(1 / delta) / 2`, `up` for a rise and `!up` for a fall.
#[inline]
fn parted(earlier: ErrSums, later: ErrSums, half: f64, up: bool) -> bool {
    let (ne, nl) = (earlier.n(), later.n());
    if ne <= 0.0 || nl <= 0.0 {
        return false;
    }
    let d = if up {
        later.mean() - earlier.mean()
    } else {
        earlier.mean() - later.mean()
    };
    d > 0.0 && d * d >= half * (1.0 / ne + 1.0 / nl)
}

/// How far apart the rounding of a tree of `rows` rows can carry a residual
/// `|y - pred|` and the spread it is held to, `pred` a leaf's prediction and
/// `sd` its targets' standard deviation: `(rows + 4) 2u (|pred| + 3 sd)`.
///
/// The running mean of `T` rows is within `(T + 4) u (|mean| + 2 sd)` of its
/// value: a step's own rounding, `u |m_i|` for the sum and `(i + 2) u` of its
/// move, is carried to the end at `W_i / W_T`, and `W_i |m_i - m_T|` is at
/// most `W_T sd` by the Cauchy-Schwarz inequality. The spread adds as much
/// for its deviations, taken from that mean, and `T u sd` for its sums. Half
/// of it is a bound on a prediction alone. A linear leaf's prediction is held
/// to the same bound, which its solve keeps while its rows are not close to
/// collinear. 0 where the leaf is empty (a spread of NaN) or the bound is past
/// a double's range.
#[inline]
pub(crate) fn read_slack(rows: u64, pred: f64, sd: f64) -> f64 {
    let s = (rows as f64 + 4.0) * f64::EPSILON * (pred.abs() + 3.0 * sd);
    if s.is_finite() { s } else { 0.0 }
}

/// The class a leaf of at most `rows` rows reads from its probabilities `p`:
/// the first within the rounding of the largest, `(rows + 2) 2u` of it, two
/// classes' shares of equal weight each being within half of that. `None`
/// where `p` is empty or withheld (NaN).
#[inline]
pub(crate) fn first_of_top(p: &[f64], rows: u64) -> Option<usize> {
    let top = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let least = top - (rows as f64 + 2.0) * f64::EPSILON * top;
    p.iter().position(|&v| v >= least)
}

impl ErrorRise {
    /// Add a row's error `e` in `[0, 1]` at weight `w > 0` (squared-weight
    /// sum `w2`), one of at most `rows` this watch has summed; `true` while
    /// the error stands risen.
    pub(crate) fn add(&mut self, e: f64, w: f64, w2: f64, ln_inv_delta: f64, rows: u64) -> bool {
        self.a.w += w;
        self.a.w2 += w2;
        self.a.s += w * e;
        if !(self.a.w.is_finite() && self.a.w2.is_finite() && self.a.s.is_finite()) {
            // Sums past f64's range teach nothing more: start again.
            *self = Self::default();
            return false;
        }
        let half = 0.5 * ln_inv_delta;
        let eps = |x: ErrSums| (half / x.n()).sqrt();
        // A tie moves the cut to now, read within its rounding.
        let slack = (2.0 * rows as f64 + 5.0) * f64::EPSILON;
        // The fall side: a new highest lower bound, or the rows after the
        // old one fallen below it by the bound, which forgets the rows up
        // to it (and the rise's earlier part with them, as far as it went).
        let (mean, e) = (self.a.mean(), eps(self.a));
        if self.q.is_empty() || mean - e >= self.q.mean() - eps(self.q) - slack * (mean + e) {
            self.q = self.a;
        } else if parted(self.q, self.a.minus(self.q), half, false) {
            self.p = if self.p.w >= self.q.w {
                self.p.minus(self.q)
            } else {
                ErrSums::default()
            };
            self.a = self.a.minus(self.q);
            self.q = ErrSums::default();
        }
        // The rise side.
        let (mean, e) = (self.a.mean(), eps(self.a));
        if self.p.is_empty() || mean + e <= self.p.mean() + eps(self.p) + slack * (mean + e) {
            self.p = self.a;
            return false;
        }
        parted(self.p, self.a.minus(self.p), half, true)
    }

    /// Every sum finite and at least 0, and both prefixes within the rows
    /// kept.
    pub(crate) fn is_valid(&self) -> bool {
        self.a.is_valid()
            && self.p.is_valid()
            && self.q.is_valid()
            && self.p.w <= self.a.w
            && self.q.w <= self.a.w
    }
}

/// A tree's drift counters: the alternates grown, swapped in and pruned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub(crate) struct DriftCounts {
    pub(crate) grown: u64,
    pub(crate) swapped: u64,
    pub(crate) pruned: u64,
}

impl DriftCounts {
    #[allow(clippy::trivially_copy_pass_by_ref)]
    pub(crate) fn is_zero(&self) -> bool {
        *self == Self::default()
    }
}

/// What a look at an alternate's race decides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Neither bound is passed yet.
    Wait,
    /// The alternate is better: it takes the branch's place.
    Swap,
    /// The alternate is worse: it is dropped.
    Prune,
}

/// An alternate's race against the subtree it shadows, over the discordant
/// rows: their weight `W`, squared weight `W2`, the weight the alternate was
/// right on, and their count.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub(crate) struct AltRace {
    w: f64,
    w2: f64,
    wins: f64,
    looks: f64,
}

impl AltRace {
    /// Add a discordant row at weight `w > 0` (squared-weight sum `w2`), the
    /// alternate right on it where `alt_right`, and look.
    pub(crate) fn add(&mut self, alt_right: bool, w: f64, w2: f64, alpha: f64) -> Verdict {
        let (nw, nw2) = (self.w + w, self.w2 + w2);
        if !(nw.is_finite() && nw2.is_finite()) {
            return Verdict::Wait;
        }
        self.w = nw;
        self.w2 = nw2;
        if alt_right {
            self.wins += w;
        }
        self.looks += 1.0;
        let n = kish_n(self.w, self.w2);
        if n <= 0.0 {
            return Verdict::Wait;
        }
        let t = self.looks;
        let eps2 = libm::log(2.0 * t * (t + 1.0) / alpha) / (2.0 * n);
        let lead = self.wins / self.w - 0.5;
        if lead * lead >= eps2 {
            if lead > 0.0 {
                Verdict::Swap
            } else {
                Verdict::Prune
            }
        } else {
            Verdict::Wait
        }
    }

    /// Whether the alternate leads its race: right on more than half the
    /// discordant weight so far. The read follows a leader; it needs no
    /// significance, since it is taken again on every row and moves nothing.
    ///
    /// Half the weight is a tie, which leads nothing: at rows of one weight,
    /// half the rows won. `W` and `wins` are sums of at most `looks` weights,
    /// so at a tie `wins - W / 2` is computed within `(looks + 1) u W` of 0.
    /// At weights of 1 the least lead is half a row and this is
    /// `wins > W / 2`, up to `2^26` discordant rows.
    #[inline]
    pub(crate) fn leads(&self) -> bool {
        self.wins - 0.5 * self.w > (self.looks + 1.0) * (0.5 * f64::EPSILON) * self.w
    }

    /// Every sum finite and at least 0, the wins within the weight.
    pub(crate) fn is_valid(&self) -> bool {
        [self.w, self.w2, self.wins, self.looks]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
            && self.wins <= self.w
            && (self.w > 0.0) == (self.w2 > 0.0)
            && (self.w > 0.0) == (self.looks > 0.0)
    }
}

#[cfg(test)]
#[path = "tree_drift/tests.rs"]
mod tests;
