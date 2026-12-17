//! Drift adaptation for the Hoeffding trees (`alternate_share`): at a branch
//! whose error rises, an alternate subtree grows beside the branch, within a
//! fixed share of the tree's byte cap, and takes the branch's place once it is
//! better on the same rows.
//!
//! A Hoeffding tree never forgets: a split made under one concept stays, and
//! its leaves average every row they have seen. Under a change of concept the
//! Hoeffding Adaptive Tree (Bifet and Gavaldà 2009) grows a second subtree at
//! a node whose error rises and swaps it in when it is better. Its cost is the
//! second subtree, which is why it is held here to a share of the cap: the
//! alternates together hold at most `alternate_share` of `max_state_bytes`,
//! so the tree's total stays within the cap it had without them.
//!
//! **The flag ([`ErrorRise`]).** Each branch of the main tree watches the
//! errors of the rows that pass it, `e` in `[0, 1]` at weight `w` (the
//! classifier's misclassification; the regressor's residual past its
//! leaf's spread). The rows since the watch began are cut in two where the
//! upper Hoeffding bound of the earlier part's mean is lowest, as HDDM_A
//! does (Frías-Blanco, Campo-Ávila, Ramos-Jiménez, Morales-Bueno,
//! Ortiz-Díaz and Caballero-Mota 2015), and the later part's mean is tested
//! against the earlier part's:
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
//! rate one test flags with probability at most `delta` at every size. A
//! flag does not start the watch again: it stands while the later part's
//! error stays above the earlier part's, so an alternate pruned while the
//! branch's error is still risen grows again (a young alternate is pruned
//! for what it was then, and the change it was grown for is still there).
//! Once the error comes back down, the cut's rule folds the later part into
//! the earlier and the flag falls.
//!
//! **The swap ([`AltRace`]).** From its first row, an alternate predicts
//! every row that passes its branch beside the main subtree, each before
//! either learns the row. The rows where exactly one of the two is right
//! (the error events differ) are McNemar's discordant rows: where the two
//! subtrees err at the same rate, the alternate is the right one on each with
//! probability 1/2, whatever that rate is. With `q` the weighted share of the
//! discordant rows the alternate was right on, `n` their Kish size and `t`
//! their count,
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
//! the bound itself is too wide to pass until the evidence is there.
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

/// Packed bytes of a branch's watch: [`ErrorRise`]'s six sums and the tag of
/// its alternate.
pub(crate) const WATCH_BYTES: u64 = 6 * 8 + 1;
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

/// A branch's watch on its rows' errors: the weighted sums of the rows before
/// the cut (`p*`) and after it (`s*`), each `(W, W2, sum w e)`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub(crate) struct ErrorRise {
    pw: f64,
    pw2: f64,
    ps: f64,
    sw: f64,
    sw2: f64,
    ss: f64,
}

impl ErrorRise {
    /// Add a row's error `e` in `[0, 1]` at weight `w > 0` (squared-weight
    /// sum `w2`); `true` while the error stands risen.
    pub(crate) fn add(&mut self, e: f64, w: f64, w2: f64, ln_inv_delta: f64) -> bool {
        self.sw += w;
        self.sw2 += w2;
        self.ss += w * e;
        let half = 0.5 * ln_inv_delta;
        let (aw, aw2, asum) = (self.pw + self.sw, self.pw2 + self.sw2, self.ps + self.ss);
        let n_all = kish_n(aw, aw2);
        let n_pre = kish_n(self.pw, self.pw2);
        if !(n_all > 0.0 && aw.is_finite() && aw2.is_finite() && asum.is_finite()) {
            // Sums past f64's range teach nothing more: start again.
            *self = Self::default();
            return false;
        }
        let ub_all = asum / aw + (half / n_all).sqrt();
        if n_pre <= 0.0 || ub_all <= self.ps / self.pw + (half / n_pre).sqrt() {
            self.pw = aw;
            self.pw2 = aw2;
            self.ps = asum;
            self.sw = 0.0;
            self.sw2 = 0.0;
            self.ss = 0.0;
            return false;
        }
        let n_post = kish_n(self.sw, self.sw2);
        if n_post <= 0.0 {
            return false;
        }
        let rise = self.ss / self.sw - self.ps / self.pw;
        rise > 0.0 && rise * rise >= half * (1.0 / n_pre + 1.0 / n_post)
    }

    /// Every sum finite and at least 0, each part's error sum within its
    /// weight.
    pub(crate) fn is_valid(&self) -> bool {
        let part = |w: f64, w2: f64, s: f64| {
            [w, w2, s].iter().all(|v| v.is_finite() && *v >= 0.0)
                && s <= w
                && (w > 0.0) == (w2 > 0.0)
        };
        part(self.pw, self.pw2, self.ps) && part(self.sw, self.sw2, self.ss)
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
