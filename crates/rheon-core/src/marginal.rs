//! `marginal`: exponentially weighted moments of every feature against every
//! target, one pair at a time (docs/ENHANCEMENTS.md E44).
//!
//! An `ew_cov` over `[x_1..x_p, y_1..y_T]` keeps the whole `(p+T)²` Gram.
//! This model keeps the diagonal and the cross column -- per (target `t`,
//! feature `j`) the two means, the two centred variances and the covariance
//! -- which is `O(p·T)` state and `O(p·T)` work per row where the Gram is
//! `O(p²)`. It emits nothing per row but `n_eff`; its value is its state,
//! read back per pair with [`Marginal::pair`].
//!
//! Per target `t`, on a row where `y_t` is present, with weight `w` and decay
//! factor `lam`:
//!
//! ```text
//! W'_t       = lam·W_t + w            a = lam·W_t / W'_t        b = w / W'_t
//! Q'_t       = lam²·Q_t + w²                                    (Σw², for Kish)
//! dy         = y_t − m_y[t]           dx_j = x_j − m_x[t,j]
//! S'_yy[t]   = a·S_yy[t]   + a·b·dy·dy
//! S'_xx[t,j] = a·S_xx[t,j] + a·b·dx_j·dx_j
//! S'_xy[t,j] = a·S_xy[t,j] + a·b·dx_j·dy
//! m_y[t]    += b·dy                   m_x[t,j] += b·dx_j
//! ```
//!
//! This is the weighted Welford form [`crate::EwCov`] uses, operation for
//! operation, so the pair `(x_j, y_t)` here and the pair in an `ew_cov` over
//! `[x_j, y_t]` fed the same rows give the same correlation to the bit
//! (`tests/test_marginal.py` holds them to it). A missing `y_t` ages the
//! target's accumulators (`W_t·lam`, `Q_t·lam²`) and moves nothing else, as
//! a missing target does in `ewridge`. The feature moments are kept per
//! *pair*, not per feature: they are over the rows where the target was
//! present, so both sides of a correlation are over the same rows whatever
//! the target's missingness.
//!
//! Read back per pair ([`Pair`]): `n_eff = W_t`; `n_kish = W_t² / Q_t`,
//! Kish's effective sample size -- `(1+lam^d)/(1−lam^d)` in the limit for
//! unit weights `d` clock units apart, about twice `n_eff`, and the `n` a standard error wants; the
//! moments; and from them `corr = S_xy / √(S_xx·S_yy)`, `beta = S_xy /
//! S_xx` (the slope of `y` on `x`) and `t = corr·√((n_kish − 2) / (1 −
//! corr²))`, the t-statistic of the correlation at Kish's `n`. `corr`, `beta`
//! and `t` -- and under `lags` the lag correlations -- are NaN while
//! `W_t < min_weight`; the moments are always reported. The t is descriptive: the rows of a stream are rarely
//! independent, and nothing here pretends otherwise.
//!
//! # Shared feature moments
//!
//! Under [`FeatureMomentLayout::Shared`] (docs/PLAN.md task 125, E72) the
//! feature's mean and variance are kept once per feature, over **every**
//! learned row, with the row's own mix over the model's weight `W`, and each
//! pair keeps only its covariance, stepped with the target's mix:
//!
//! ```text
//! a = lam·W / W'   b = w / W'         (W' = lam·W + w, every learned row)
//! dx_j       = x_j − m_x[j]           (the shared mean before the row)
//! S'_xy[t,j] = a_t·S_xy[t,j] + a_t·b_t·dx_j·dy      (on target t's rows)
//! S'_xx[j]   = a·S_xx[j] + a·b·dx_j·dx_j            m_x[j] += b·dx_j
//! ```
//!
//! That is `p` means and variances where the default keeps `p·T`, and each
//! pair's step one multiply-add. Where every target is on every learned row,
//! `W_t = W` and each target's feature means are the shared ones, so the
//! pairs are the default's to the bit. Where a target is absent on some
//! rows it is a different estimator: `mean_x` and `var_x` are the feature's
//! over every learned row, and `cov` is the target's rows centred on that
//! mean, so `corr`, `beta` and `t` move with them. That is sound where the
//! absence says nothing about the feature. Under `lags` the feature's
//! autocovariance at each lag is kept per feature too, stepped with the
//! row's mix, and the cross terms per pair with the target's
//! ([`crate::MarginalLags::update_shared`]). A window is refused: its
//! subtraction reads each covariance as centred on the pair's own mean.

use serde::{Deserialize, Serialize};

use crate::{Decay, OnlineModel, State, StateError, Step};

/// A windowed weight `wn` (current minus the aged boundary), zeroed when it
/// is a rounding crumb below `EMPTY_FRACTION` of the untruncated weight `w` --
/// the same emptiness test `Marginal::cut` applies to each pair, so the
/// model's `n_eff` and its pairs agree after a gap (review 2026-09-18, S4).
fn empty_or(wn: f64, w: f64) -> f64 {
    if wn <= crate::window::EMPTY_FRACTION * w || !wn.is_finite() {
        0.0
    } else {
        wn
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarginalCfg {
    pub n_features: usize,
    pub n_targets: usize,
    pub decay: Decay,
    /// Weight each target must have accumulated before its pairs' `corr`,
    /// `beta` and `t` are reported, with `t_serial`, which reads `corr`, and
    /// the split statistics `split_gain`, `split_at` and `split_gain_t`; one
    /// entry per target. The moments never wait.
    pub min_weight: Vec<f64>,
    /// Lags to accumulate pair moments at (docs/ENHANCEMENTS.md E66),
    /// strictly increasing and `>= 1`, counted in **learned rows within the
    /// group** — not in rows where a particular target was present, since the
    /// ring is shared. Empty for none, which is what every state written
    /// before E66 has.
    #[serde(default)]
    pub lags: Vec<usize>,
    /// How `n_serial` is formed from the lags that were kept: `"truncated"`
    /// sums them as they are (a lower bound on the correction, so an upper
    /// bound on `n_serial`), `"bartlett"` weights lag `l` by `1 − l/(L + 1)`,
    /// `"geometric"` fits one decay per series and extrapolates the tail in
    /// closed form. `None` keeps the lag moments and derives nothing.
    #[serde(default)]
    pub serial_rule: Option<SerialRule>,
    /// Binned target moments per pair (docs/ENHANCEMENTS.md E67): the
    /// feature's response curve and its best single split, which is what a
    /// nonlinear relation shows up in when `corr` cannot see it. `default`
    /// but **not** skipped, for the reason `Marginal::lag` gives.
    #[serde(default)]
    pub bins: Option<Box<crate::BinCfg>>,
    /// The lags to keep the cross moments at, `lag_corr_xy` and `lag_corr_yx`
    /// (E70, docs/PLAN.md task 123): strictly increasing, each one of
    /// `lags`. `None` keeps them at every lag, as before the option existed;
    /// empty keeps none. `n_serial` reads the autocorrelations alone, which
    /// every lag keeps whatever this says. `default` but not skipped, for
    /// the reason `window` gives.
    #[serde(default)]
    pub cross_lags: Option<Vec<usize>>,
    /// Where the feature moments are kept ([`FeatureMomentLayout`]; docs/PLAN.md
    /// task 125). `default`, so a state written before it keeps them per
    /// target, and not skipped, for the reason `window` gives.
    #[serde(default)]
    pub feature_moments: FeatureMomentLayout,
    /// Clock units of history the pairs are computed from, with a **hard**
    /// cutoff: a row older than this contributes nothing (docs/PLAN.md §13).
    /// Inside the window the weights are still exponential.
    ///
    /// Written even when absent (as nil), as `window_every` is; only the
    /// row cap skips when absent, the layout every saved state holds.
    #[serde(default)]
    pub window: Option<f64>,
    /// Clock units between the window's snapshots, `0` every row; with
    /// `max_rows_between_snapshots` too, whichever comes first, and with
    /// neither, every row (`EwRidgeCfg::window_every`; docs/PLAN.md task
    /// 162).
    #[serde(default)]
    pub window_every: Option<f64>,
    /// At most this many rows between the window's snapshots, counted on
    /// every row the model is stepped with, rows of weight zero included;
    /// `1` is every row, and `0` is refused (docs/PLAN.md task 196).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rows_between_snapshots: Option<usize>,
}

/// How the serial-dependence correction behind `n_serial` is formed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SerialRule {
    /// Sum the kept lags as they are. Truncating the sum can only make the
    /// correction smaller, so this is an upper bound on `n_serial` — safe in
    /// the direction that does not overstate significance only when the
    /// omitted lags are negative, which is why it is not the default. A sum
    /// that takes the factor `1 + 2·Σ ρ_x(l)·ρ_y(l)` to zero or below -- two
    /// series whose autocorrelations have opposite signs -- is outside the
    /// parameter space, and `n_serial` and `t_serial` are NaN.
    Truncated,
    /// Fit `rho(l) = phi^l` per series by least squares on `log rho` over the
    /// kept lags where `rho > 0`, then sum the tail in closed form:
    /// `1 + 2·phi_x·phi_y/(1 − phi_x·phi_y)`. The right choice when both
    /// series are exponentially weighted, and the reason the lags need not be
    /// dense. Needs at least two kept lags with `rho > 0` on each side.
    Geometric,
    /// Newey and West's Bartlett weights on the kept lags: `1 + 2·Σ_l (1 −
    /// l/(L + 1))·ρ_x(l)·ρ_y(l)`, `L` the longest kept lag (docs/PLAN.md
    /// task 135). The weights shrink the long lags, where the estimates are
    /// noisiest, and they are what keeps the factor positive for a
    /// positive-definite sequence of products over every lag `1..=L` -- the
    /// factor is then `1ᵀC1/(L + 1)` for the Toeplitz `C` of the products.
    /// With lags missing, or on these EW estimates, that is not guaranteed,
    /// and a factor at or below zero is NaN, as under `Truncated`.
    Bartlett,
}

/// Where a pair's feature moments are kept (docs/PLAN.md task 125,
/// docs/ENHANCEMENTS.md E72).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureMomentLayout {
    /// Each pair keeps the feature's mean and variance over the rows its
    /// target was present: `p·T` of each, beside the `p·T` covariances.
    #[default]
    PerTarget,
    /// One mean and one variance per feature, over every learned row, and
    /// each pair its covariance: `p` of each beside the `p·T` covariances.
    /// Where every target is on every learned row the two are the same
    /// numbers, to the bit. Where a target is absent on some, `mean_x` and
    /// `var_x` are the feature's over every learned row, and `cov` is the
    /// target's rows centred on that mean: a different estimator, sound
    /// where the absence says nothing about the feature (the module docs).
    Shared,
}

impl MarginalCfg {
    /// The cadence the window's snapshots are taken on
    /// ([`crate::Cadence::of`]; docs/PLAN.md task 162).
    pub fn cadence(&self) -> crate::Cadence {
        crate::Cadence::of(self.window_every, self.max_rows_between_snapshots)
    }

    /// Whether the feature moments are one per feature.
    pub fn shared(&self) -> bool {
        self.feature_moments == FeatureMomentLayout::Shared
    }

    /// The length of each feature-moment vector: `p`, or `p·T` per target.
    fn feature_len(&self) -> usize {
        if self.shared() {
            self.n_features
        } else {
            self.n_features * self.n_targets
        }
    }

    /// Where pair `(t, j)`'s feature moments sit.
    fn feature_at(&self, t: usize, j: usize) -> usize {
        if self.shared() {
            j
        } else {
            t * self.n_features + j
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        // The decay first: every model checks it in its own `new`, where only
        // the bank's spec did (review 2026-10-05, CF5).
        no.take(self.decay.check().map_err(|e| format!("marginal: {e}")));
        if self.n_features == 0 {
            no.refuse(
                "marginal: the model needs at least one feature, but it has none. Name at least \
                 one column in features.",
            );
        }
        if self.n_targets == 0 {
            no.refuse(
                "marginal: the model needs at least one target, but it has none. Name at least \
                 one column in targets.",
            );
        }
        // The checks below are read per feature and per target.
        no.stop_here()?;
        if self.min_weight.len() != self.n_targets {
            no.refuse(format!(
                "marginal: min_weight must hold one value for each of the {} targets, but it has \
                 {}. Give one value for each target.",
                self.n_targets,
                self.min_weight.len()
            ));
        }
        // `inf` is a gate that never opens, as for every other model and as
        // the builders document; this model alone refused it (review
        // 2026-09-12, S27).
        if let Some(bad) = self.min_weight.iter().find(|v| v.is_nan() || **v < 0.0) {
            // One target's floor is the spec's one value: said as it.
            no.refuse(if self.min_weight.len() == 1 {
                format!(
                    "marginal: min_weight must be at least 0, but it is {bad}. Set min_weight to \
                     0, or to a positive weight."
                )
            } else {
                format!(
                    "marginal: min_weight must be at least 0, but one of its values is {bad}. Set \
                     that value to 0, or to a positive weight."
                )
            });
        }
        // The lags' own rules, which `MarginalLags::new` needs, checked here
        // too, so a restored state's are (review 2026-10-06, CD14); then the
        // pair of rules that involve `serial_rule`, which it cannot see.
        if !self.lags.is_empty() {
            no.take(crate::marglag::check_lags(
                &self.lags,
                self.cross_lags.as_deref(),
            ));
        }
        if self.lags.is_empty() && self.serial_rule.is_some() {
            no.refuse(
                "marginal: serial_rule needs lags, but lags is not set: the correction is built \
                 from the autocorrelations at those lags. Set lags, or leave out serial_rule.",
            );
        }
        if self.lags.is_empty() && self.cross_lags.is_some() {
            no.refuse(
                "marginal: cross_lags needs lags, since it names which lags keep the cross terms, \
                 but lags is not set. Set lags, or leave out cross_lags.",
            );
        }
        no.take(crate::window::check_cadence(
            "marginal",
            self.window,
            self.window_every,
            self.max_rows_between_snapshots,
        ));
        if self.shared() && self.window.is_some() {
            no.refuse(
                "marginal: feature_moments=\"shared\" and window_size cannot both be set: the \
                 hard window removes a row's moments about each feature's mean over its target's \
                 rows, and the shared mean also moves on rows where that target is null. Set \
                 feature_moments=\"per_target\", or leave out window_size.",
            );
        }
        // A window with lags snapshots the lag moments too (docs/PLAN.md
        // task 137), at a price the spec layer asks the caller to accept by
        // name (`window_lags`); the core takes the pair as it is.
        if let Some(b) = self.bins.as_ref() {
            no.take(b.validate(self.n_features, self.n_targets));
            if self.window.is_some() {
                no.refuse(
                    "marginal: bins and window_size cannot both be set: each snapshot the hard \
                     window keeps would hold the whole histogram. Leave out bins, or \
                     window_size.",
                );
            }
        }
        no.finish()
    }
}

/// One (feature, target) pair as the state stands (see the module doc).
/// Not `Copy`: with `lags` a pair carries one list per lag family.
#[derive(Debug, Clone, PartialEq)]
pub struct Pair {
    /// Accumulated weight behind the pair: `W_t`, the rows where the target
    /// was present.
    pub n_eff: f64,
    /// Kish's effective sample size `W_t² / Q_t`; NaN before the first row,
    /// and under a window whose `Q_t` the subtraction leaves no digit of
    /// (within `64 ε` of the history's).
    pub n_kish: f64,
    pub mean_x: f64,
    /// Centred variance of the feature over the rows the target was present.
    pub var_x: f64,
    pub mean_y: f64,
    pub var_y: f64,
    /// Centred covariance.
    pub cov: f64,
    /// Per configured lag: `rho_x(l)`, the feature's own autocorrelation,
    /// and `rho_y(l)`, the target's. Per cross lag -- every lag unless
    /// `cross_lags` names fewer -- the two cross-correlations: `lag_corr_xy`
    /// is the feature *now* against the target `l` rows ago, `lag_corr_yx`
    /// the target now against the feature `l` rows ago. Empty without
    /// `lags`, and the cross pair empty under `cross_lags = []`.
    ///
    /// Each is the lagged covariance over the two contemporaneous standard
    /// deviations, as `ew_cov`'s `lag_corr` is, and like it **not clamped**:
    /// a lagged correlation is not bounded by one in finite samples, and
    /// clamping would hide that. The serial correction guards itself. Each
    /// is NaN below `min_weight`, as `corr` is; `n_serial` still reads them.
    pub lag_corr_xx: Vec<f64>,
    pub lag_corr_yy: Vec<f64>,
    pub lag_corr_xy: Vec<f64>,
    pub lag_corr_yx: Vec<f64>,
    /// `n_kish` divided by Bartlett's serial-dependence factor
    /// `1 + 2·Σ_l rho_x(l)·rho_y(l)`, per `serial_rule`; NaN without one.
    pub n_serial: f64,
    /// `corr·sqrt((n_serial − 2)/(1 − corr²))`: the same statistic as `t`
    /// against a count that has been told about serial dependence, and
    /// `±inf` where `t` is.
    pub t_serial: f64,
    /// The fitted per-row decays under `SerialRule::Geometric`; NaN
    /// otherwise, and NaN when fewer than two kept lags had `rho > 0`.
    pub phi_x: f64,
    pub phi_y: f64,
    /// `cov / √(var_x·var_y)`, clamped to `[-1, 1]`; NaN when either side is
    /// constant, or below `min_weight`.
    pub corr: f64,
    /// The slope of `y` on `x`, `cov / var_x`; NaN when the feature is
    /// constant, or below `min_weight`.
    pub beta: f64,
    /// `corr·√((n_kish − 2) / (1 − corr²))`; NaN when `n_kish <= 2`, or
    /// below `min_weight`. Enormous or `±inf` for a perfect correlation,
    /// which is the honest value.
    pub t: f64,
    /// The feature's bin edges, and the target's weight, mean and variance
    /// inside each bin: the response curve. One more bin than edges, the
    /// outer two open. Empty without `bins`, and until the edges are fixed.
    pub bin_edges: Vec<f64>,
    pub bin_n: Vec<f64>,
    pub bin_mean_y: Vec<f64>,
    pub bin_var_y: Vec<f64>,
    /// Fraction of the target's variance removed by the best single cut of
    /// this feature -- a regression stump's gain, in `[0, 1]`. This is the
    /// number that sees a threshold, a V or a saturation, all of which can
    /// sit at `corr = 0`. NaN without `bins`, below `min_weight`, or when
    /// the target does not vary.
    pub split_gain: f64,
    /// The edge that achieves it, in the feature's own units.
    pub split_at: f64,
    /// `√((n − 2)·g/(1 − g))`, the `t` its `corr` would need to match that
    /// gain, against `n_serial` when there is one and `n_kish` otherwise;
    /// `+inf` at a gain of one, as `t` is at `corr = ±1`.
    ///
    /// **Optimistic by construction**: the cut was chosen by maximizing over
    /// the `bins − 1` candidates, and this statistic does not know that. Read
    /// it as a ranking of features, not as a p-value; a rough correction is
    /// to require it to clear the threshold for `bins − 1` comparisons.
    pub split_gain_t: f64,
}

/// See the module doc. Vectors indexed `[t * n_features + j]` are per pair;
/// the ones of length `n_targets` are per target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Marginal {
    cfg: MarginalCfg,
    /// Accumulated weight of every learned row, targets present or not: the
    /// model's `n_eff`.
    w_sum: f64,
    /// `W_t`: accumulated weight of the rows where target `t` was present.
    wt: Vec<f64>,
    /// `Q_t`: accumulated squared weight of the same rows.
    qt: Vec<f64>,
    my: Vec<f64>,
    syy: Vec<f64>,
    mx: Vec<f64>,
    sxx: Vec<f64>,
    sxy: Vec<f64>,
    /// Lagged pair moments, when the spec asks for lags (E66). **Boxed**, as
    /// the bins are and for the same reason: inline they add hundreds of
    /// bytes to every `Marginal`, which pushes the vectors the per-row loop
    /// reads further apart and costs a stream that uses neither feature.
    /// `default` so
    /// a state written before E66 loads with none, and not skipped, as
    /// every state saved since holds it (with it skipped and `win` present,
    /// the retired positional encoding read `win`'s value in this slot,
    /// `tests/state_encoding.rs`).
    #[serde(default)]
    lag: Option<Box<crate::MarginalLags>>,
    /// Binned target moments (E67), when the spec asks for bins. Boxed for
    /// the reason `lag` gives; `default` and not skipped, as `lag` is.
    #[serde(default)]
    bins: Option<Box<Binned>>,
    /// What each mean in `mx` and `my` leaves out: each is a pair no step
    /// is rounded off, as `ew_cov`'s are, so the pairs still agree with it to
    /// the bit ([`crate::comp`]; docs/PLAN.md task 101). One per mean.
    /// Ahead of `win`, as every saved state holds them.
    mx_lo: Vec<f64>,
    my_lo: Vec<f64>,
    /// Per (target, feature) pair and per target, the value it has held on
    /// the target's rows since it last changed, and the weight of those rows
    /// ([`crate::Runs`]): what lets a window say that a slot held one value
    /// over it, which its subtraction cannot (docs/PLAN.md task 94). Ahead
    /// of `win`.
    x_runs: crate::Runs,
    y_runs: crate::Runs,
    /// Per target, its learned rows so far: what its runs' start rows count
    /// in, and what the window's snapshot records.
    rows_t: Vec<u64>,
    /// The hard-cutoff window, when the spec asks for one; skipped when
    /// absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    win: Option<Windowed>,
    /// What each `Q_t`'s adds left out ([`crate::sqsum::add_pair_plain`]),
    /// kept only under a window without decay, whose snapshots then hold
    /// them, so a target's Kish size keeps its digits past a row far
    /// heavier than the window's (PLAN 778). Empty, and not written,
    /// otherwise. After `win`, which is
    /// there wherever they are.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    qt_lo: Vec<f64>,
    /// Rows whose pair work waits for a sharded flush
    /// ([`Self::step_sharded`]). Not state: serde skips it, and every reader
    /// of the pairs flushes first. Boxed, as `lag` and `bins` are and for
    /// the same reason: its seven vectors would otherwise sit between the
    /// ones the unsplit row reads.
    #[serde(skip)]
    defer: Box<Deferred>,
    /// The next step reads the model as it stands
    /// ([`OnlineModel::hold_settle`]): not state.
    #[serde(skip)]
    settle_held: bool,
    /// Whether the default `min_weight` floor reads each target's Kish
    /// size `W_t² / Q_t`, inside the window under one
    /// ([`OnlineModel::min_weight_kish`]): set from the spec, and not part
    /// of the state, which keeps `Q_t` whatever the floor.
    #[serde(skip)]
    min_weight_kish: bool,
}
/// The window's clock and the snapshots it subtracts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Windowed {
    clock: f64,
    snaps: crate::Snapshots<MarginalMoments>,
}

/// Every accumulator a pair is read from, before a row and decayed to it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct MarginalMoments {
    w_sum: f64,
    wt: Vec<f64>,
    qt: Vec<f64>,
    my: Vec<f64>,
    syy: Vec<f64>,
    mx: Vec<f64>,
    sxx: Vec<f64>,
    sxy: Vec<f64>,
    /// Each target's count of learned rows when the snapshot was taken
    /// (`crate::window::Moments::rows`); `None` in a snapshot written before
    /// it, which then holds nothing.
    #[serde(default)]
    rows: Option<Vec<u64>>,
    /// The lag moments, under a `window` with `lags` (docs/PLAN.md task 137):
    /// `6L·T + 3(L + C)·p·T` doubles beside the `(3p + 5)·T` above (the
    /// lagged sides' sums about the origin, `crate::LagOrigin`, and the
    /// sides over the matched rows among them), `C` the cross lags.
    /// `default`, so a snapshot saved without it reads as `None`.
    #[serde(default)]
    lag: Option<crate::LagMoments>,
    /// Each `Q_t`'s low part ([`Marginal::qt_lo`]), where the model keeps
    /// them and the snapshot is not decayed; empty, and not written,
    /// otherwise.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    qt_lo: Vec<f64>,
}

impl MarginalMoments {
    /// Take a row learned late (PLAN 670; [`crate::Snapshots::absorb_late`])
    /// at weight `w` in the snapshot's frame, with no step of decay, by the
    /// steps [`Marginal::advance_target`] and [`pair_kernel`] take it: per
    /// present target `a = W_t/(W_t + w)`, `b = w/(W_t + w)`, its variance
    /// and each pair's from the deviations against the means before the row,
    /// then the means. The all-row weight takes it whatever the targets. A
    /// window is kept per target alone, with no lags and no bins (the model's
    /// own refusals), so a snapshot holding either is left as it is.
    fn absorb(&mut self, x: &[f64], y: &[Option<f64>], w: f64) {
        let p = x.len();
        if w <= 0.0 || w.is_nan() || self.lag.is_some() || self.mx.len() != p * y.len() {
            return;
        }
        self.w_sum += w;
        for (t, yt) in y.iter().enumerate() {
            let Some(yt) = *yt else { continue };
            let w_new = self.wt[t] + w;
            let (a, b) = (self.wt[t] / w_new, w / w_new);
            let dy = yt - self.my[t];
            self.syy[t] = a * self.syy[t] + a * b * dy * dy;
            self.my[t] += b * dy;
            self.wt[t] = w_new;
            match self.qt_lo.get_mut(t) {
                Some(lo) => crate::sqsum::add_pair_plain(&mut self.qt[t], lo, 1.0, w),
                None => self.qt[t] += w * w,
            }
            if let Some(n) = self.rows.as_mut().and_then(|r| r.get_mut(t)) {
                *n += 1;
            }
            let r = t * p..(t + 1) * p;
            let moments = self.sxx[r.clone()].iter_mut().zip(&mut self.sxy[r.clone()]);
            for ((m, (s, c)), &xi) in self.mx[r].iter_mut().zip(moments).zip(x) {
                let dx = xi - *m;
                *s = a * *s + a * b * dx * dx;
                *c = a * *c + a * b * dx * dy;
                *m += b * dx;
            }
        }
    }
}

/// The window's snapshot, decayed by `lam`, as a view that writes its words
/// straight from the model's accumulators ([`crate::Offer`]): the fields
/// [`MarginalMoments`] holds, in its order, before they are decayed.
#[derive(Clone)]
struct MarginalOf<'a> {
    w_sum: f64,
    wt: &'a [f64],
    qt: &'a [f64],
    /// `my`, `syy`, `mx`, `sxx` and `sxy`.
    kept: [&'a [f64]; 5],
    rows: &'a [u64],
    lag: Option<crate::LagMoments>,
    /// The low parts, empty where none are kept.
    qt_lo: &'a [f64],
    lam: f64,
}

impl MarginalOf<'_> {
    /// The low parts the snapshot keeps: none under a decay.
    fn lo(&self) -> &[f64] {
        if self.lam == 1.0 { self.qt_lo } else { &[] }
    }
}

impl crate::Offer<MarginalMoments> for MarginalOf<'_> {
    fn bytes(&self) -> usize {
        std::mem::size_of::<f64>()
            + crate::window::floats(self.wt)
            + crate::window::floats(self.qt)
            + self
                .kept
                .iter()
                .map(|v| crate::window::floats(v))
                .sum::<usize>()
            + std::mem::size_of_val(self.rows)
            + self.lag.as_ref().map_or(0, crate::Footprint::footprint)
            + crate::window::floats(self.lo())
    }

    fn write(&self, out: &mut crate::Packer) {
        use crate::Pack;
        let lam = self.lam;
        (self.w_sum * lam).pack(out);
        out.dim(self.wt.len());
        for w in self.wt {
            out.f64(w * lam);
        }
        out.dim(self.qt.len());
        for q in self.qt {
            out.f64(q * lam * lam);
        }
        for v in self.kept {
            out.dim(v.len());
            out.f64s(v);
        }
        out.dim(1);
        out.dim(self.rows.len());
        for &n in self.rows {
            out.word(n);
        }
        self.lag.pack(out);
        out.dim(self.lo().len());
        out.f64s(self.lo());
    }

    fn into_snapshot(self) -> MarginalMoments {
        let lam = self.lam;
        let [my, syy, mx, sxx, sxy] = self.kept.map(<[f64]>::to_vec);
        MarginalMoments {
            w_sum: self.w_sum * lam,
            wt: self.wt.iter().map(|w| w * lam).collect(),
            qt: self.qt.iter().map(|q| q * lam * lam).collect(),
            my,
            syy,
            mx,
            sxx,
            sxy,
            rows: Some(self.rows.to_vec()),
            qt_lo: self.lo().to_vec(),
            lag: self.lag,
        }
    }
}

crate::pack_fields!(MarginalMoments {
    w_sum,
    wt,
    qt,
    my,
    syy,
    mx,
    sxx,
    sxy,
    rows,
    lag,
    qt_lo
});

impl crate::Footprint for MarginalMoments {
    /// Every vector the snapshot holds, the per-target row counts included
    /// (docs/PLAN.md task 130).
    fn footprint(&self) -> usize {
        std::mem::size_of::<f64>()
            + [
                &self.wt, &self.qt, &self.my, &self.syy, &self.mx, &self.sxx, &self.sxy,
            ]
            .iter()
            .map(|v| crate::window::floats(v))
            .sum::<usize>()
            + self
                .rows
                .as_ref()
                .map_or(0, |r| std::mem::size_of_val(r.as_slice()))
            + self.lag.as_ref().map_or(0, crate::Footprint::footprint)
            + crate::window::floats(&self.qt_lo)
    }
}

/// Where a held row's lag reads the row `lag` learned rows back.
#[derive(Debug, Clone, Copy)]
enum Src {
    /// The `i`-th row of the ring as it stood when the batch began: the
    /// ring is not touched while rows are held, since a held row may still
    /// read a row a push would drop.
    Ring(usize),
    /// The `r`-th held row.
    Row(usize),
}

/// Rows whose pair work waits for a flush ([`Marginal::step_sharded`],
/// docs/PLAN.md task 126). Everything a pair needs from a row is fixed when
/// the row arrives -- the row's features and targets, each target's mix,
/// where each lag's row back is, the bins' weight -- and none of it depends
/// on another pair, so the pairs can be stepped later, row by row in
/// order, split by feature.
#[derive(Debug, Clone, Default)]
struct Deferred {
    /// Rows held.
    n: usize,
    /// Their features, `p` a row.
    xs: Vec<f64>,
    /// Their targets, `T` a row: what a later row's lag reads back.
    ys: Vec<Option<f64>>,
    /// Per row and target, the mix its pairs take; `None` where they do not
    /// move.
    mixes: Vec<Option<TargetMix>>,
    /// Per row, the mix the shared feature moments take under
    /// [`FeatureMomentLayout::Shared`] ([`shared_mix`]); empty otherwise.
    shared: Vec<Option<(f64, f64)>>,
    /// The row's feature deviations, a buffer [`pair_kernel_shared`] fills:
    /// kept here so the unsplit row allocates none.
    dx: Vec<f64>,
    /// Per row, the weight its cells take in the bins, `None` where it
    /// writes none.
    u: Vec<Option<f64>>,
    /// Under `bin_stat = "huber"`, per row and target, what its cells are
    /// judged against ([`crate::margbins::Judge`]), read before the row;
    /// empty under the mean.
    judges: Vec<crate::margbins::Judge>,
    /// Per row and lag, where the row that far back is; `None` where the
    /// ring does not reach it yet, and the lag waits.
    backs: Vec<Option<Src>>,
    /// Per row, target and lag, the target's value that far back against
    /// its mean before this row; `None` where it was absent then.
    dy_lag: Vec<Option<f64>>,
    /// The rows a lag can reach, oldest first, as the ring would hold them
    /// had each held row been pushed.
    ring: std::collections::VecDeque<Src>,
}

/// Held rows are never equal to anything: two models compare equal only
/// once both have flushed, which is when their pairs say what they are.
impl PartialEq for Deferred {
    fn eq(&self, other: &Self) -> bool {
        self.n == 0 && other.n == 0
    }
}

impl Deferred {
    /// Hold nothing, keeping the buffers for the next batch when `keep`.
    fn clear(&mut self, keep: bool) {
        if !keep {
            *self = Self::default();
            return;
        }
        self.n = 0;
        self.xs.clear();
        self.ys.clear();
        self.mixes.clear();
        self.shared.clear();
        self.u.clear();
        self.judges.clear();
        self.backs.clear();
        self.dy_lag.clear();
        self.ring.clear();
    }
}

/// Bartlett's serial-dependence factor `1 + 2·Σ_l rho_x(l)·rho_y(l)`, and
/// the two fitted decays when the rule is geometric.
///
/// `"truncated"` sums the kept lags as they are, and `"bartlett"` weights lag
/// `l` by `1 − l/(L + 1)`, `L` the longest kept. `"geometric"` fits
/// `rho(l) = phi^l` per series by least squares on `log rho` over the kept
/// lags with `rho > 0` — a straight line through the origin in `l`, so
/// `log phi = Σ l·log rho / Σ l²` — and sums the tail in closed form,
/// `2·p/(1 − p)` with `p = phi_x·phi_y`. Fewer than two usable lags on
/// either side, or a product that does not converge, gives NaN rather than a
/// number the caller would have to distrust.
fn serial_factor(
    rule: SerialRule,
    lags: &[usize],
    rho_x: &[f64],
    rho_y: &[f64],
) -> (f64, f64, f64) {
    match rule {
        SerialRule::Truncated | SerialRule::Bartlett => {
            let longest = lags.iter().copied().max().unwrap_or(0) as f64;
            let mut sum = 0.0;
            for ((&l, rx), ry) in lags.iter().zip(rho_x).zip(rho_y) {
                if rx.is_finite() && ry.is_finite() {
                    let w = match rule {
                        SerialRule::Bartlett => 1.0 - l as f64 / (longest + 1.0),
                        _ => 1.0,
                    };
                    sum += w * rx * ry;
                }
            }
            // A factor at or below zero is an estimate outside the parameter
            // space -- two series whose autocorrelations have opposite signs
            // -- and says nothing, as `Geometric` does, where a floor at
            // `f64::MIN_POSITIVE` reported an infinite count (review
            // 2026-09-12, S18). Uniform weights on the lags do not keep the
            // sum positive; Bartlett's `1 − l/(L + 1)` do on a dense,
            // positive-definite sequence, and fall back to this rule where
            // the sequence is neither.
            let factor = 1.0 + 2.0 * sum;
            let factor = if factor > 0.0 { factor } else { f64::NAN };
            (factor, f64::NAN, f64::NAN)
        }
        SerialRule::Geometric => {
            let fit = |rho: &[f64]| -> f64 {
                let (mut num, mut den, mut used) = (0.0, 0.0, 0);
                for (&l, &r) in lags.iter().zip(rho) {
                    if r.is_finite() && r > 0.0 {
                        let l = l as f64;
                        num += l * r.ln();
                        den += l * l;
                        used += 1;
                    }
                }
                if used < 2 || den <= 0.0 {
                    return f64::NAN;
                }
                (num / den).exp()
            };
            let (px, py) = (fit(rho_x), fit(rho_y));
            if !px.is_finite() || !py.is_finite() {
                return (f64::NAN, px, py);
            }
            let prod = px * py;
            if !(0.0..1.0).contains(&prod) {
                // A product at or above one is a series the geometric tail
                // does not sum for: say nothing rather than a negative count.
                return (f64::NAN, px, py);
            }
            (1.0 + 2.0 * prod / (1.0 - prod), px, py)
        }
    }
}

/// The histogram and, until its edges exist, the rows waiting for them.
///
/// Learned edges cost nothing in accuracy: the warm-up rows are **held**, not
/// spent, and replayed with their own decays the moment the edges are fixed,
/// so the histogram is exactly what it would have been had the edges been
/// known before the first row. Exactly, to the bit, unless rows of weight
/// zero fall inside the warm-up: each of those is held as its decay alone,
/// folded into the next held row so that a run of them cannot grow the hold,
/// and a product of decays rounds differently from the same decays applied
/// one at a time -- by about 1e-15 of the data's scale
/// (`learned_edges_lose_no_row_across_targets`). The price is memory, which
/// `BinCfg::validate` bounds up front.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Binned {
    /// `None` until the edges are fixed: either at construction, when they
    /// were given, or at the `warm_rows`-th learned row.
    hist: Option<crate::MarginalBins>,
    /// Warm-up rows in arrival order. Empty once the edges exist.
    held: Vec<crate::margbins::HeldRow>,
    /// Decay from zero-weight rows since the last held row, which teach
    /// nothing but still age the histogram. Folded into the next held row so
    /// a run of them cannot grow `held`.
    pending_lam: f64,
    /// How the Huber refit of the first rows stands
    /// ([`crate::BinCfg::refit_rows`], docs/PLAN.md task 278). While it
    /// waits with the edges fixed, `held` goes on holding the learned rows,
    /// and `pending_lam` the decays between them, for it. `default`: a
    /// state written before it was fitted without the refit, and its cfg
    /// asks for none.
    #[serde(default)]
    refit: BinRefit,
    /// Restored from a state of schema 64 or earlier: a histogram built at
    /// the freeze from here anchors each MAD sketch at its first deviation
    /// and feeds it every deviation while the refit waits, as that build
    /// did ([`crate::EwQuantile`]'s "Where the anchor is set"), so the
    /// state goes on to the bit. Written only where it is `true`, last, and
    /// cleared once the histogram is built (schema 67, task 340): it acts
    /// nowhere after, so from the freeze the state saves the current form.
    /// A state of schema 65 or 66 saved past its freeze carries it still,
    /// and loads without it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    before_65: bool,
    /// Under a warm-up or a refit over a span of the clock
    /// ([`crate::BinCfg::warm_clock`], [`crate::BinCfg::refit_clock`]): the
    /// stamp of the first learned row, from which both spans run
    /// ([`crate::clock_span::start_due`]). Written only once set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    first: Option<crate::Stamp>,
    /// Under a span of the clock, the bins' place on it
    /// ([`crate::clock_span::Place`]); `None` without one, which writes
    /// nothing of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    place: Option<crate::clock_span::Place>,
    /// Under a span of the clock, the bytes a row would have taken the held
    /// rows to, past the cap: from then on no row is learned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    over: Option<u64>,
    /// The half-of-the-cap warning has been raised (once a group).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    warned: bool,
    /// The warning raised and not yet taken. Never state.
    #[serde(skip)]
    warning: Option<u64>,
    /// The group's `max_state_bytes` as the caller sets it
    /// ([`OnlineModel::set_state_cap`]): a setting of the run, never state.
    #[serde(skip)]
    state_cap: Option<u64>,
}

/// The bins' Huber refit, as it stands ([`Binned::refit`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct BinRefit {
    /// It has run, or was given up.
    done: bool,
    /// Given up before it began, past the spec's `refit_budget`.
    over_budget: bool,
    /// The passes each target's location took ([`crate::huber_refit::location_refit`]):
    /// empty before it ran.
    passes: Vec<u32>,
}

impl Binned {
    /// Whether the histogram, once the edges exist, and every held row are
    /// those of `p` features and `t` targets (review 2026-09-18, B3).
    fn has_shape(&self, p: usize, t: usize) -> bool {
        self.hist.as_ref().is_none_or(|h| h.has_shape(p, t))
            && self.held.iter().all(|r| r.x.len() == p && r.y.len() == t)
            && (self.refit.passes.is_empty() || self.refit.passes.len() == t)
    }

    /// Whether the refit waits for more rows: asked for, not done.
    fn refit_open(&self, cfg: &crate::BinCfg) -> bool {
        cfg.refits() && !self.refit.done
    }

    /// Whether a row of weight `w` would be held: for the edges while they
    /// are learned, or for a refit still waiting.
    fn holds(&self, cfg: &crate::BinCfg, w: f64) -> bool {
        w > 0.0 && w.is_finite() && (self.hist.is_none() || self.refit_open(cfg))
    }

    /// Under a span of the clock, the first learned row's stamp, from which
    /// the spans run.
    fn mark_first(&mut self, cfg: &crate::BinCfg, now: Option<crate::Stamp>) {
        if cfg.spans()
            && let Some(now) = now
        {
            self.first.get_or_insert(now);
        }
    }

    /// The bytes the held rows take with `rows` of them: the rows
    /// ([`crate::margbins::hold_bytes`]) and, while a Huber histogram holds
    /// their deviations for its refit, those
    /// ([`crate::margbins::held_devs_bytes`]). What a span of the clock is
    /// checked by ([`crate::clock_span::HeldCap`]).
    fn held_bytes(&self, cfg: &crate::BinCfg, rows: usize, p: usize, t: usize) -> u64 {
        let devs = if self.hist.is_some()
            && self.refit_open(cfg)
            && matches!(cfg.stat, crate::BinStat::Huber { .. })
        {
            crate::margbins::held_devs_bytes(rows, t)
        } else {
            0
        };
        (crate::margbins::hold_bytes(rows, p, t) as u64).saturating_add(devs as u64)
    }

    /// The cap the rows held under a span of the clock are checked against:
    /// the group's `max_state_bytes` (256 KiB where none is set), and no
    /// more than `bin_budget`.
    fn cap(&self, cfg: &crate::BinCfg) -> u64 {
        let cap = self
            .state_cap
            .unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES);
        let budget = cfg.budget_mib_or_default() * (1u64 << 20) as f64;
        if budget.is_finite() && budget >= 0.0 {
            cap.min(budget.floor() as u64)
        } else {
            cap
        }
    }

    /// The run-time check of the rows a span of the clock holds, over this
    /// model's fields.
    fn held_cap(&mut self) -> crate::clock_span::HeldCap<'_> {
        crate::clock_span::HeldCap {
            over: &mut self.over,
            warned: &mut self.warned,
            warning: &mut self.warning,
        }
    }

    /// With the edges fixed, a row for the refit to come: held where it
    /// has weight, its decay carried to the next held row where it has none
    /// (as the warm-up holds rows). Nothing once the refit is done or off.
    fn hold_for_refit(
        &mut self,
        cfg: &crate::BinCfg,
        x: &[f64],
        y: &[Option<f64>],
        lam: f64,
        w: f64,
        now: Option<crate::Stamp>,
    ) {
        if !self.refit_open(cfg) || self.hist.is_none() {
            return;
        }
        if w > 0.0 && w.is_finite() {
            self.mark_first(cfg, now);
            // A count is the most rows held; under a span the data numbers
            // them, and the hold grows by doubling, checked against the cap.
            let cap = match cfg.refit_clock {
                Some(_) => usize::MAX,
                None => cfg.refit_rows as usize,
            };
            if self.held.len() == self.held.capacity() {
                let want = (2 * self.held.len()).clamp(4, cap.max(4));
                self.held
                    .reserve_exact(want.saturating_sub(self.held.len()));
            }
            self.held.push(crate::margbins::HeldRow {
                x: x.to_vec(),
                y: y.to_vec(),
                lam: lam * self.pending_lam,
                w,
            });
            self.pending_lam = 1.0;
        } else {
            self.pending_lam *= lam;
        }
    }

    /// The refit is due: the edges fixed and the count of held rows
    /// reached, or under a span of the clock, the row stamped `now` at
    /// least the span after the first learned row, with a row held
    /// ([`crate::clock_span::span_reached`]). A span is a statement about the
    /// clock, so it closes at the first row past it, held or not.
    fn refit_due(&self, cfg: &crate::BinCfg, now: Option<crate::Stamp>) -> bool {
        if !self.refit_open(cfg) || self.hist.is_none() {
            return false;
        }
        match cfg.refit_clock {
            Some(span) => {
                !self.held.is_empty()
                    && matches!((now, self.first), (Some(n), Some(f))
                        if crate::clock_span::span_reached(n, f, span))
            }
            None => self.held.len() >= cfg.refit_rows as usize,
        }
    }

    /// Run the refit over the held rows and let them go.
    fn run_refit(&mut self) {
        let held = std::mem::take(&mut self.held);
        if let Some(hist) = self.hist.as_mut() {
            self.refit.passes = hist.refit(&held);
        }
        self.refit.done = true;
        self.pending_lam = 1.0;
    }

    /// Give the refit up, past the spec's `refit_budget`: done and marked,
    /// and any rows held for it alone let go, each target's sketch built
    /// from the deviations held for it (`huber`'s rule for a refit that
    /// never runs). The warm-up's rows stay: the edges are still read from
    /// them.
    fn refit_give_up(&mut self) {
        if self.refit.done {
            return;
        }
        self.refit.done = true;
        self.refit.over_budget = true;
        if let Some(h) = self.hist.as_mut() {
            h.release_deviations();
            self.held = Vec::new();
            self.pending_lam = 1.0;
        }
    }

    /// A histogram just built, before any row: under a refit that waits,
    /// it holds each row's deviations for it, each target's scale read
    /// from them ([`crate::MarginalBins::hold_deviations`]); restored from
    /// a state of schema 64 or earlier, its sketches await their first
    /// deviations instead, as that build's did.
    ///
    /// The hold is reserved for the refit's count, or for the warm-up's
    /// rows the freeze replays into it where they are more: with learned
    /// edges and a count no larger than the warm-up, the refit runs at the
    /// freeze over every row replayed, each judged by the deviations held
    /// before it, so the hold takes every one of them and is let go in the
    /// same row (task 335, F3: reserved for the count alone, it grew by
    /// doubling through the replay).
    fn start(&self, cfg: &crate::BinCfg, hist: &mut crate::MarginalBins) {
        if self.before_65 {
            hist.await_first_values();
        } else if self.refit_open(cfg) {
            hist.hold_deviations((cfg.refit_rows as usize).max(self.held.len()));
        }
    }
}

impl Binned {
    /// Fix the edges from the held rows and replay everything held, in
    /// order, with its decay. Only ever reached for learned edges: given
    /// ones build the histogram in [`Marginal::new`] and nothing is held.
    fn freeze(
        &mut self,
        cfg: &crate::BinCfg,
        p: usize,
        n_targets: usize,
        now: Option<crate::Stamp>,
    ) {
        debug_assert!(cfg.edges.is_none(), "given edges never hold rows");
        let edges: Vec<Vec<f64>> = (0..p)
            .map(|j| {
                let mut vals: Vec<(f64, f64)> = self
                    .held
                    .iter()
                    .map(|r| (r.x.get(j).copied().unwrap_or(f64::NAN), r.w))
                    .collect();
                crate::edges_from(cfg.rule, cfg.n_bins, &mut vals)
            })
            .collect();
        let mut hist =
            crate::MarginalBins::new_with_anchor(p, n_targets, edges, cfg.stat, cfg.mad_anchor)
                .expect("edges_from gives one finite, strictly increasing list per feature");
        self.start(cfg, &mut hist);
        // The schema-64 rule has acted where it acts, in `start`: cleared,
        // so the state saves the current form from here.
        self.before_65 = false;
        for row in &self.held {
            hist.decay(row.lam);
            hist.update_row(&row.x, &row.y, row.w);
        }
        // `feed_bins` folded the pending decay into the row it just held
        // before calling, so there is none left to apply.
        debug_assert_eq!(self.pending_lam, 1.0);
        self.hist = Some(hist);
        // The refit runs here when its count is reached, over every held
        // row, and the rows wait on for it when it is not; otherwise they
        // are done with.
        if self.refit_due(cfg, now) {
            self.run_refit();
        } else if !self.refit_open(cfg) {
            self.held = Vec::new();
        }
    }
}

/// A shard's additive sums, borrowed for an exact merge
/// ([`Marginal::merge_parts`]). A struct, not a tuple: cargo-mutants replaces
/// a function's return value with every combination of its element types'
/// stand-ins, and twelve elements made millions of mutants, which took a CI
/// runner's memory before the listing finished.
pub(crate) struct MergeParts<'a> {
    pub w_sum: f64,
    pub wt: &'a [f64],
    pub qt: &'a [f64],
    pub my: &'a [f64],
    pub my_lo: &'a [f64],
    pub syy: &'a [f64],
    pub mx: &'a [f64],
    pub mx_lo: &'a [f64],
    pub sxx: &'a [f64],
    pub sxy: &'a [f64],
    pub rows_t: &'a [u64],
    pub hist: Option<&'a crate::MarginalBins>,
}

impl Marginal {
    /// The bytes of the snapshot the window's ring would take of the model
    /// as it stands, undecayed, with the low parts a window without decay
    /// keeps from its first row: what its shadow sizes the next one by.
    fn next_bytes(&self) -> usize {
        let floats = crate::window::floats;
        // One low part a target, as `qt` has one sum.
        let lows = if self.cfg.decay.decays() {
            floats(&self.qt_lo)
        } else {
            floats(&self.qt)
        };
        std::mem::size_of::<f64>()
            + [
                &self.wt, &self.qt, &self.my, &self.syy, &self.mx, &self.sxx, &self.sxy,
            ]
            .iter()
            .map(|v| floats(v))
            .sum::<usize>()
            + std::mem::size_of_val(self.rows_t.as_slice())
            + self.lag.as_ref().map_or(0, |l| l.moments_bytes())
            + lows
    }

    pub fn new(cfg: MarginalCfg) -> Result<Self, String> {
        cfg.validate()?;
        let (p, t) = (cfg.n_features, cfg.n_targets);
        let lag = if cfg.lags.is_empty() {
            None
        } else {
            // Under a window the lag moments are taken about a fixed
            // origin, so the window reads them about its own means
            // (`crate::LagOrigin`).
            Some(Box::new(crate::MarginalLags::with_origin(
                cfg.n_features,
                cfg.n_targets,
                cfg.lags.clone(),
                cfg.cross_lags.clone(),
                cfg.shared(),
                cfg.window.is_some(),
            )?))
        };
        let windowed = cfg.window.is_some();
        let win = match cfg.window {
            Some(w) => Some(Windowed {
                clock: 0.0,
                snaps: crate::Snapshots::with_cadence(w, cfg.cadence())?,
            }),
            None => None,
        };
        let bins = match cfg.bins.as_ref() {
            None => None,
            Some(bc) => {
                let mut b = Binned {
                    hist: None,
                    held: Vec::new(),
                    pending_lam: 1.0,
                    refit: BinRefit::default(),
                    before_65: false,
                    first: None,
                    place: bc.spans().then(crate::clock_span::Place::default),
                    over: None,
                    warned: false,
                    warning: None,
                    state_cap: None,
                };
                if let Some(e) = &bc.edges {
                    let mut hist = crate::MarginalBins::new_with_anchor(
                        p,
                        t,
                        e.clone(),
                        bc.stat,
                        bc.mad_anchor,
                    )?;
                    b.start(bc, &mut hist);
                    b.hist = Some(hist);
                }
                Some(Box::new(b))
            }
        };
        // One mean and variance per feature under `"shared"`, one per pair
        // otherwise; the covariances are always per pair.
        let fx = cfg.feature_len();
        Ok(Self {
            cfg,
            w_sum: 0.0,
            wt: vec![0.0; t],
            qt: vec![0.0; t],
            my: vec![0.0; t],
            syy: vec![0.0; t],
            mx: vec![0.0; fx],
            sxx: vec![0.0; fx],
            sxy: vec![0.0; p * t],
            lag,
            bins,
            mx_lo: vec![0.0; fx],
            my_lo: vec![0.0; t],
            // Runs are a window's (docs/PLAN.md tasks 124 and 128): without
            // one they are not even allocated, where at `p·T` slots they
            // were 16 bytes a pair in memory and in every state file.
            x_runs: if windowed {
                crate::Runs::new(p * t)
            } else {
                crate::Runs::off()
            },
            y_runs: if windowed {
                crate::Runs::new(t)
            } else {
                crate::Runs::off()
            },
            rows_t: vec![0; t],
            qt_lo: Vec::new(),
            win,
            defer: Box::default(),
            settle_held: false,
            min_weight_kish: false,
        })
    }

    /// One row into the histogram, decayed first so that the row's own
    /// weight is undecayed -- the same recursion the pair moments use.
    /// Before the edges exist the row is held instead; the `warm_rows`-th
    /// learned row fixes the edges and replays every held row.
    ///
    /// Counting *learned* rows, and holding raw values, is what makes this
    /// chunk-invariant: the edges are fixed at the same row of the stream
    /// however the stream arrives.
    fn feed_bins(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        lam: f64,
        weight: f64,
        now: Option<crate::Stamp>,
    ) {
        let Some(cfg) = self.cfg.bins.as_ref() else {
            return;
        };
        let Some(b) = self.bins.as_mut() else {
            return;
        };
        if let Some(hist) = b.hist.as_mut() {
            hist.decay(lam);
            hist.update_row(x, y, weight);
            b.hold_for_refit(cfg, x, y, lam, weight, now);
            if b.refit_due(cfg, now) {
                b.run_refit();
            }
            return;
        }
        if weight > 0.0 && weight.is_finite() {
            // Grown by doubling up to `bin_warm_rows`, never reserved whole
            // up front: a short group holds only its rows, and the budget's
            // count (`margbins::hold_bytes`) stays the most the hold can
            // reach (review 2026-09-26, A2). A hold restored from a state has
            // no spare room and grows from here.
            // Under a span the data numbers the rows: the hold grows by
            // doubling, checked against the cap as it comes.
            let most = match cfg.warm_clock {
                Some(_) => usize::MAX,
                None => cfg.warm_rows.max(4),
            };
            if b.held.len() == b.held.capacity() {
                let want = (2 * b.held.len()).clamp(4, most);
                b.held.reserve_exact(want.saturating_sub(b.held.len()));
            }
            b.mark_first(cfg, now);
            b.held.push(crate::margbins::HeldRow {
                x: x.to_vec(),
                y: y.to_vec(),
                lam: lam * b.pending_lam,
                w: weight,
            });
            b.pending_lam = 1.0;
            // A warm-up over a span closes at the first row at least the
            // span after the first, once it holds a row a bin.
            let closes = match cfg.warm_clock {
                Some(span) => now.is_some_and(|now| {
                    crate::clock_span::start_due(&mut b.first, now, span, b.held.len(), cfg.n_bins)
                }),
                None => b.held.len() >= cfg.warm_rows,
            };
            if closes {
                b.freeze(cfg, self.cfg.n_features, self.cfg.n_targets, now);
            }
        } else {
            // Learns nothing, but time still passed.
            b.pending_lam *= lam;
        }
    }

    /// How the bins' Huber refit stands, one entry per target
    /// ([`crate::BinCfg::refit_rows`]): empty when it is off. The targets
    /// share the held rows, so they share the count and the outcome; the
    /// passes are each target's own.
    pub fn refit_status(&self) -> Vec<crate::RefitStatus> {
        let (Some(b), Some(c)) = (self.bins.as_ref(), self.cfg.bins.as_ref()) else {
            return Vec::new();
        };
        if !c.refits() {
            return Vec::new();
        }
        let held = if b.hist.is_some() && !b.refit.done {
            b.held.len() as u32
        } else {
            0
        };
        (0..self.cfg.n_targets)
            .map(|t| crate::RefitStatus {
                learned: held,
                done: b.refit.done,
                passes: b.refit.passes.get(t).copied().unwrap_or(0),
                abandoned: false,
                failed: false,
                over_budget: b.refit.over_budget,
                at_room: false,
            })
            .collect()
    }

    /// Give the bins' refit up before it begins, past the spec's
    /// `refit_budget`; a no-op without it.
    pub fn refit_give_up(&mut self) {
        if let Some(b) = self.bins.as_mut() {
            b.refit_give_up();
        }
    }

    /// The bytes the bins' refit can hold beyond what the model holds
    /// without it: `refit_rows` held rows ([`crate::margbins::hold_bytes`])
    /// and their deviations (`margbins::held_devs_bytes`)
    /// where the edges are given or learned from fewer rows, and nothing
    /// where the warm-up's own hold already covers the count (the refit then
    /// runs when the edges are fixed). 0 when it is off or done.
    ///
    /// What it holds after a row, that is: in the second case the freeze
    /// holds the replayed warm-up's deviations too, and lets them go in the
    /// same row ([`Binned::start`]), a peak of that row beside the warm-up's
    /// hold and the new histogram, as [`crate::margbins::DEFAULT_BUDGET_MIB`] says of
    /// those two, and no row after it holds.
    pub fn refit_reservation(&self) -> usize {
        let (Some(b), Some(c)) = (self.bins.as_ref(), self.cfg.bins.as_ref()) else {
            return 0;
        };
        if !b.refit_open(c) {
            return 0;
        }
        // Under a span of the clock the rows held are checked against the
        // group's cap as they come, so the cap is what the refit can hold.
        if c.refit_clock.is_some() {
            return usize::try_from(b.cap(c)).unwrap_or(usize::MAX);
        }
        if c.edges.is_none() && c.warm_clock.is_none() && c.refit_rows as usize <= c.warm_rows {
            return 0;
        }
        let devs = if matches!(c.stat, crate::BinStat::Huber { .. }) {
            crate::margbins::held_devs_bytes(c.refit_rows as usize, self.cfg.n_targets)
        } else {
            0
        };
        crate::margbins::hold_bytes(
            c.refit_rows as usize,
            self.cfg.n_features,
            self.cfg.n_targets,
        )
        .saturating_add(devs)
    }

    /// A row's place under a span of the clock for the bins: `None` where
    /// the row is not learned -- one before it took the rows held past the
    /// cap, or this one would ([`crate::clock_span::HeldCap::admit`]) --
    /// and the state is left as it was; else the row's stamp, `None` inside
    /// without a span. The place moves only for a row learned.
    ///
    /// The test of a span is inline and the rest out of line, so a model
    /// without one pays the test alone: with the whole read inline, a row
    /// of `marginal` at 20 features cost about 19 instructions more without
    /// bins (2%) and 26 more with them (arm64).
    #[inline]
    fn span_row(&mut self, d_clock: f64, weight: f64) -> Option<Option<crate::Stamp>> {
        if !self.bins_span() {
            return Some(None);
        }
        self.span_row_spanned(d_clock, weight)
    }

    /// Whether the bins run over a span of the clock.
    #[inline]
    fn bins_span(&self) -> bool {
        self.bins.is_some() && self.cfg.bins.as_deref().is_some_and(crate::BinCfg::spans)
    }

    /// [`Self::span_row`] under a span of the clock.
    #[inline(never)]
    fn span_row_spanned(&mut self, d_clock: f64, weight: f64) -> Option<Option<crate::Stamp>> {
        let (p, t) = (self.cfg.n_features, self.cfg.n_targets);
        let (Some(b), Some(cfg)) = (self.bins.as_deref_mut(), self.cfg.bins.as_deref()) else {
            return Some(None);
        };
        if b.over.is_none() && b.holds(cfg, weight) {
            let with = b.held_bytes(cfg, b.held.len() + 1, p, t);
            let cap = b.cap(cfg);
            b.held_cap().admit(with, cap);
        }
        if b.over.is_some() {
            if let Some(place) = b.place.as_mut() {
                place.discard_next();
            }
            return None;
        }
        Some(b.place.as_mut().map(|place| place.step(d_clock)))
    }

    /// The rows held under a span of the clock, past half of the cap for
    /// the first time: the warning is raised. The test of a span inline,
    /// as [`Self::span_row`]'s.
    #[inline]
    fn note_held(&mut self) {
        if self.bins_span() {
            self.note_held_spanned();
        }
    }

    /// [`Self::note_held`] under a span of the clock.
    #[inline(never)]
    fn note_held_spanned(&mut self) {
        let (p, t) = (self.cfg.n_features, self.cfg.n_targets);
        if let (Some(b), Some(cfg)) = (self.bins.as_deref_mut(), self.cfg.bins.as_deref())
            && cfg.spans()
        {
            let bytes = b.held_bytes(cfg, b.held.len(), p, t);
            let cap = b.cap(cfg);
            b.held_cap().note(bytes, cap);
        }
    }

    /// What a row not learned past the cap reports: the model's read as it
    /// stands, as `predict` gives it.
    fn refused_over_cap(&self, d_clock: f64) -> Step {
        OnlineModel::predict(self, &[], d_clock)
    }

    /// Under a span of the clock for the bins, the bytes the rows held take
    /// with `extra` more, and the cap they are checked against.
    fn span_held(&self, extra: usize) -> Option<(u64, u64)> {
        let (b, cfg) = (self.bins.as_deref()?, self.cfg.bins.as_deref()?);
        cfg.spans().then(|| {
            let (p, t) = (self.cfg.n_features, self.cfg.n_targets);
            (b.held_bytes(cfg, b.held.len() + extra, p, t), b.cap(cfg))
        })
    }

    /// The targets whose refit took every pass of its cap
    /// ([`crate::RefitStatus::ran_to_cap`]): what a bank reports as this
    /// model's `solve_failures`.
    pub fn solve_failures(&self) -> u64 {
        self.refit_status()
            .iter()
            .filter(|r| r.ran_to_cap())
            .count() as u64
    }

    pub fn cfg(&self) -> &MarginalCfg {
        &self.cfg
    }

    pub(crate) fn merge_parts(&self) -> Result<MergeParts<'_>, String> {
        if !crate::shard_merge::is_undecayed(self.cfg.decay) {
            return Err(
                "marginal: cannot shard-merge states with decay. Set half_life to inf.".into(),
            );
        }
        if self.cfg.window.is_some() || self.win.is_some() {
            return Err(
                "marginal: cannot shard-merge windowed states. Leave out window_size.".into(),
            );
        }
        if self.lag.is_some()
            || !self.cfg.lags.is_empty()
            || self.cfg.cross_lags.as_ref().is_some_and(|v| !v.is_empty())
        {
            return Err(
                "marginal: cannot shard-merge states with lagged cross-moments. Leave out lags \
                 and cross_lags."
                    .into(),
            );
        }
        if self.defer.n > 0 {
            return Err(
                "marginal: deferred sharded rows have not been flushed. Call flush before merging \
                 shards."
                    .into(),
            );
        }
        let hist = match self.bins.as_deref() {
            None => None,
            Some(b) => {
                if !b.held.is_empty() {
                    return Err(
                        "marginal: cannot shard-merge while bin warm-up or refit rows are still \
                         held. Give fixed bin_edges."
                            .into(),
                    );
                }
                match b.hist.as_ref() {
                    Some(h) => {
                        h.merge_parts()?;
                        Some(h)
                    }
                    None => {
                        return Err(
                            "marginal: cannot shard-merge before bin edges are fixed. Give fixed \
                             bin_edges."
                                .into(),
                        );
                    }
                }
            }
        };
        Ok(MergeParts {
            w_sum: self.w_sum,
            wt: &self.wt,
            qt: &self.qt,
            my: &self.my,
            my_lo: &self.my_lo,
            syy: &self.syy,
            mx: &self.mx,
            mx_lo: &self.mx_lo,
            sxx: &self.sxx,
            sxy: &self.sxy,
            rows_t: &self.rows_t,
            hist,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_merged(
        template: &Self,
        w_sum: f64,
        wt: Vec<f64>,
        qt: Vec<f64>,
        my: Vec<f64>,
        my_lo: Vec<f64>,
        syy: Vec<f64>,
        mx: Vec<f64>,
        mx_lo: Vec<f64>,
        sxx: Vec<f64>,
        sxy: Vec<f64>,
        rows_t: Vec<u64>,
        hist: Option<crate::MarginalBins>,
    ) -> Self {
        let mut out = Self::new(template.cfg.clone()).expect("template cfg is valid");
        out.w_sum = w_sum;
        out.wt = wt;
        out.qt = qt;
        out.my = my;
        out.my_lo = my_lo;
        out.syy = syy;
        out.mx = mx;
        out.mx_lo = mx_lo;
        out.sxx = sxx;
        out.sxy = sxy;
        out.rows_t = rows_t;
        out.x_runs.forget();
        out.y_runs.forget();
        if let Some(h) = hist {
            out.bins = Some(Box::new(Binned {
                hist: Some(h),
                held: Vec::new(),
                pending_lam: 1.0,
                refit: BinRefit::default(),
                before_65: false,
                first: None,
                place: out
                    .cfg
                    .bins
                    .as_deref()
                    .is_some_and(crate::BinCfg::spans)
                    .then(crate::clock_span::Place::default),
                over: None,
                warned: false,
                warning: None,
                state_cap: None,
            }));
        }
        out
    }

    /// The boundary snapshot and the factor that decays it forward, when a
    /// `window` is set and something has aged out of it.
    fn boundary(&self) -> Option<(&MarginalMoments, f64)> {
        let win = self.win.as_ref()?;
        let (f, old) = win.snaps.cut(win.clock, self.cfg.decay, 0)?;
        if old.w_sum == 0.0 {
            return None;
        }
        Some((old, f))
    }

    /// One truncated `(weight, mean, centred second moment)` triple:
    /// `A(t) - f·A(u)` by the centred pooling identity `window::truncated`
    /// uses, one pair at a time so a readout stays O(1). Every term is a
    /// centred moment or a difference of two means, so a pair against a
    /// price-level column keeps its precision; going back through the raw
    /// moment `s + ma·mb` did not (review 2026-09-12, C17).
    ///
    /// Last, whether the second moment is above the subtraction's rounding,
    /// by `crate::truncated`'s bound: `64 ε` of the terms subtracted and of
    /// the means' rounding at their level, `ratio·g·|d|·(|m| + |m_u|)` for a
    /// variance. A variance no larger carries no digit of the window's
    /// spread (docs/PLAN.md task 217: with a row of weight `1e100` leaving
    /// the window, `var_y` read `6.1e82` where the rows inside give `4e-4`).
    fn cut(
        w: f64,
        w_old: f64,
        f: f64,
        (ma, mb): (f64, f64),
        (ma_old, mb_old): (f64, f64),
        s: f64,
        s_old: f64,
    ) -> Option<(f64, f64, f64, f64, bool)> {
        let wo = f * w_old;
        let wn = w - wo;
        // A remainder at rounding size is an empty window, not a tiny one
        // (`window::EMPTY_FRACTION`, review C2).
        if wn <= crate::window::EMPTY_FRACTION * w || !wn.is_finite() {
            return None;
        }
        let (ratio, g) = (wo / wn, w / wn);
        let (da, db) = (ma_old - ma, mb_old - mb);
        let a = ma - ratio * da;
        let b = mb - ratio * db;
        let cut = g * s - ratio * s_old - ratio * g * da * db;
        let terms = g * s.abs() + ratio * s_old.abs();
        let level = 0.5
            * ratio
            * g
            * (da.abs() * (mb.abs() + mb_old.abs()) + db.abs() * (ma.abs() + ma_old.abs()));
        let resolved = cut.abs() > 64.0 * f64::EPSILON * (terms + level);
        Some((wn, a, b, cut, resolved))
    }

    /// Whether pair `i` of target `t`, a side of which has a variance the
    /// window cannot resolve, still has a covariance `sxy` above every
    /// rounding it can hold ([`crate::window::covariance_resolved`];
    /// docs/PLAN.md task 981). `w` is the target's weight in the window and
    /// `left` the two variances there. A snapshot with no count of rows
    /// bounds the rounding by every row. The rows counted are the target's,
    /// the only count kept; a column held over the window never asks, its
    /// run having said so ([`Self::pair`]).
    #[cold]
    fn moved_together(
        &self,
        old: &MarginalMoments,
        (t, i): (usize, usize),
        w: f64,
        left: (f64, f64),
        sxy: f64,
    ) -> bool {
        use crate::window::{Side, covariance_resolved};
        let x = Side {
            mean: self.mx[i],
            then: old.mx[i],
            live: self.sxx[i],
            left: left.0,
        };
        let y = Side {
            mean: self.my[t],
            then: old.my[t],
            live: self.syy[t],
            left: left.1,
        };
        let then = old.rows.as_ref().and_then(|r| r.get(t).copied());
        let rows = self.rows_t[t].saturating_sub(then.unwrap_or(0));
        covariance_resolved(sxy, self.wt[t] / w, x, y, rows)
    }

    /// Whether target `t`, whose variance the window cannot resolve, moved
    /// there with any feature ([`Self::moved_together`]), as [`Self::pair`]
    /// reads each pair: its variance is then lost, not 0. `false` for a
    /// target or a feature whose run says it held one value.
    #[cold]
    fn target_moved(&self, old: &MarginalMoments, f: f64, t: usize) -> bool {
        let (p, n) = (self.cfg.n_features, self.cfg.n_targets);
        let Some(first) = old.rows.as_ref().and_then(|r| r.get(t)).map(|r| r + 1) else {
            return false;
        };
        if self.y_runs.started_by(n, t, first).is_some() {
            return false;
        }
        let (w, w_old) = (self.wt[t], old.wt[t]);
        (t * p..(t + 1) * p).any(|i| {
            if self.x_runs.started_by(n * p, i, first).is_some() {
                return false;
            }
            let (x, x_old) = (self.mx[i], old.mx[i]);
            let (y, y_old) = (self.my[t], old.my[t]);
            let var = Self::cut(w, w_old, f, (x, x), (x_old, x_old), self.sxx[i], old.sxx[i]);
            let cov = Self::cut(w, w_old, f, (x, y), (x_old, y_old), self.sxy[i], old.sxy[i]);
            let (Some((wn, _, _, sxx, spread)), Some((_, _, _, sxy, _))) = (var, cov) else {
                return false;
            };
            let left = if spread { sxx.max(0.0) } else { 0.0 };
            self.moved_together(old, (t, i), wn, (left, 0.0), sxy)
        })
    }

    /// The accumulated weight the pairs are read from: under a `window`, the
    /// weight inside it. The remainder is zeroed below the same
    /// `EMPTY_FRACTION` the pairs use, so after a gap that empties the window
    /// this reports 0 exactly rather than the rounding crumb the subtraction
    /// leaves, matching every `Pair::n_eff` (review 2026-09-18, S4).
    pub fn n_eff(&self) -> f64 {
        match self.boundary() {
            Some((old, f)) => empty_or(self.w_sum - f * old.w_sum, self.w_sum),
            None => self.w_sum,
        }
    }

    /// Kish's size `W_t² / Q_t` of target `t`'s rows, inside the window
    /// under one, as [`Self::pair`] reads it: 0 where the window holds none
    /// of them, and where the squared weights have faded below the doubles.
    /// Where the squares' subtraction keeps no digit and the weight keeps
    /// its digits, the window's count of the target's rows
    /// (`crate::sqsum::window_rows`; PLAN 778), 0 in a snapshot with no
    /// count.
    /// Target `t`'s sum of squared weights inside the window from the
    /// boundary snapshot `old`, `f` the decay since, `then` its count of
    /// the target's rows, and whether it keeps a digit
    /// ([`crate::sqsum::window_q`]).
    fn window_q(&self, old: &MarginalMoments, f: f64, t: usize, then: Option<u64>) -> (f64, bool) {
        crate::sqsum::window_q(
            self.qt[t],
            self.qt_lo.get(t).copied(),
            old.qt[t],
            old.qt_lo.get(t).copied(),
            f,
            then.map(|r| self.rows_t[t].saturating_sub(r)),
        )
    }

    /// Keep each target's low part of `Q_t` from here on: for a window
    /// without decay, as [`crate::EwCov::keep_square_lo`].
    fn keep_square_lo(&mut self) {
        if self.qt_lo.len() != self.qt.len() {
            self.qt_lo = vec![0.0; self.qt.len()];
        }
    }

    pub fn target_kish(&self, t: usize) -> f64 {
        match self.boundary() {
            None if self.qt[t] > 0.0 => self.wt[t] * self.wt[t] / self.qt[t],
            None => 0.0,
            Some((old, f)) => {
                let w = self.target_weight(t);
                let then = old.rows.as_ref().and_then(|r| r.get(t).copied());
                let (q, keeps) = self.window_q(old, f, t, then);
                if w > 0.0 && keeps {
                    w * w / q
                } else if w > 0.0 {
                    crate::sqsum::window_rows(self.rows_t[t], then).unwrap_or(0.0)
                } else {
                    0.0
                }
            }
        }
    }

    /// `W_t`, the weight behind target `t`'s pairs.
    pub fn target_weight(&self, t: usize) -> f64 {
        match self.boundary() {
            Some((old, _)) if !self.holds_rows_of(old, t) => 0.0,
            Some((old, f)) => empty_or(self.wt[t] - f * old.wt[t], self.wt[t]),
            None => self.wt[t],
        }
    }

    /// Whether the window since the snapshot `old` holds a row of positive
    /// weight of target `t`: its learned rows now less the snapshot's, an
    /// exact count where the weights' difference is a remainder that
    /// rounding leaves above 0, as a target absent for some 1,060
    /// half-lives leaves its weight stuck a few subnormal steps above 0
    /// (docs/PLAN.md task 217; `gaps::Acc::holds_rows_of`). A snapshot with
    /// no count, from before it, reads as holding rows.
    fn holds_rows_of(&self, old: &MarginalMoments, t: usize) -> bool {
        old.rows
            .as_ref()
            .and_then(|r| r.get(t))
            .is_none_or(|&r| self.rows_t[t] > r)
    }

    /// The statistics of feature `j` against target `t`. The moments are
    /// reported at any weight; `corr`, `beta` and `t` wait for
    /// `min_weight`.
    pub fn pair(&self, t: usize, j: usize) -> Pair {
        // Loud in every build: a pair read over held rows is wrong for good
        // (review 2026-09-26, A3).
        assert_eq!(
            self.defer.n, 0,
            "marginal: rows held for a sharded flush are flushed before a pair is read"
        );
        let i = t * self.cfg.n_features + j;
        // The feature's moments: the pair's own, or the feature's under
        // `"shared"`, which takes no window.
        let fi = self.cfg.feature_at(t, j);
        // With a `window`, every moment this pair is built from is truncated
        // to it first: the weight, the two means, and the three centred
        // second moments. Each is the same subtraction `EwCov` makes.
        let (n_eff, n_kish, mean_x, mean_y, var_x, var_y, cov) = match self.boundary() {
            None => (
                self.wt[t],
                // Unknown where the squared weights have faded below the
                // doubles and the weight has not (a missing target across
                // 538 half-lives), as the windowed read and
                // `TargetMoments::n_kish` have it: it read `+inf`, and `t`
                // an infinity on noise (review 2026-11-23, MARG-3).
                if self.qt[t] > 0.0 {
                    self.wt[t] * self.wt[t] / self.qt[t]
                } else {
                    f64::NAN
                },
                self.mx[fi],
                self.my[t],
                self.sxx[fi].max(0.0),
                self.syy[t].max(0.0),
                self.sxy[i],
            ),
            Some((old, f)) => {
                // A window that holds none of the target's rows is empty for
                // it, counted (`Self::holds_rows_of`), whatever the weights'
                // difference leaves.
                let held = self.holds_rows_of(old, t);
                let cut = |ms, ms_old, s, s_old| {
                    Self::cut(self.wt[t], old.wt[t], f, ms, ms_old, s, s_old).filter(|_| held)
                };
                match (
                    cut(
                        (self.mx[i], self.mx[i]),
                        (old.mx[i], old.mx[i]),
                        self.sxx[i],
                        old.sxx[i],
                    ),
                    cut(
                        (self.my[t], self.my[t]),
                        (old.my[t], old.my[t]),
                        self.syy[t],
                        old.syy[t],
                    ),
                    cut(
                        (self.mx[i], self.my[t]),
                        (old.mx[i], old.my[t]),
                        self.sxy[i],
                        old.sxy[i],
                    ),
                ) {
                    (
                        Some((w, mx, _, sxx, x_spread)),
                        Some((_, my, _, syy, y_spread)),
                        Some((_, _, _, sxy, _)),
                    ) => {
                        // Kish's size from `Q_R = Q − f²·Q_u`, a remainder
                        // that keeps no digit once the window's squared
                        // weights are within a rounding of the history's:
                        // a window of light rows, or a row far heavier than
                        // the window's gone from it. Not `W²/0 = inf` or a
                        // ratio of rounding (review 2026-10-05, CE6: 2% off
                        // with the window at 1e-8 of the history, `inf` at
                        // 1e-11), but the window's count of the target's
                        // rows, which the state holds exactly, and no size
                        // in a snapshot with no count
                        // (`crate::sqsum::window_rows`; PLAN 778). Without
                        // decay the pairs keep the digits
                        // (`crate::sqsum::window_q`), and the count is the
                        // last resort.
                        let then = old.rows.as_ref().and_then(|r| r.get(t).copied());
                        let (q, keeps) = self.window_q(old, f, t, then);
                        let n_kish = if keeps {
                            w * w / q
                        } else {
                            crate::sqsum::window_rows(self.rows_t[t], then)
                                .filter(|&n| n > 0.0)
                                .unwrap_or(f64::NAN)
                        };
                        let (mut mx, mut my, mut sxx, mut syy, mut sxy) =
                            (mx, my, sxx.max(0.0), syy.max(0.0), sxy);
                        // A slot that held one value over every row inside
                        // the window has no spread there, and the subtraction
                        // cannot say so; its run can, when it started at or
                        // before the first of the target's learned rows
                        // inside the window (`crate::truncated`, docs/PLAN.md
                        // task 94).
                        let (p, n) = (self.cfg.n_features, self.cfg.n_targets);
                        let first = old.rows.as_ref().and_then(|r| r.get(t)).map(|r| r + 1);
                        if let Some(first) = first {
                            if let Some(value) = self.x_runs.started_by(n * p, i, first) {
                                (mx, sxx, sxy) = (value, 0.0, 0.0);
                            }
                            if let Some(value) = self.y_runs.started_by(n, t, first) {
                                (my, syy, sxy) = (value, 0.0, 0.0);
                            }
                        }
                        // A variance no larger than the subtraction's
                        // rounding is no spread ([`Self::cut`]), and a side
                        // with none has no covariance (Cauchy-Schwarz), as
                        // `crate::truncated` zeroes a slot's row (task 217):
                        // unless the covariance is above every rounding it
                        // can hold, where the side moved and its variance
                        // alone lost its digits, to a value far off that has
                        // left the window (docs/PLAN.md task 981). Read after
                        // the runs, which leave no covariance to ask about
                        // where a side is held.
                        if !(x_spread && y_spread) {
                            let left = (
                                if x_spread { sxx } else { 0.0 },
                                if y_spread { syy } else { 0.0 },
                            );
                            if sxy != 0.0 && !self.moved_together(old, (t, i), w, left, sxy) {
                                sxy = 0.0;
                            }
                            if !x_spread {
                                sxx = 0.0;
                            }
                            if !y_spread {
                                // Lost, not 0, where the target moved with
                                // some feature: every pair of the target's
                                // says the same.
                                let moved = sxy != 0.0 || self.target_moved(old, f, t);
                                syy = if moved { f64::NAN } else { 0.0 };
                            }
                        }
                        (w, n_kish, mx, my, sxx, syy, sxy)
                    }
                    // Nothing inside the window: report nothing, not stale
                    // moments (hard rule 9).
                    _ => (
                        0.0,
                        f64::NAN,
                        f64::NAN,
                        f64::NAN,
                        f64::NAN,
                        f64::NAN,
                        f64::NAN,
                    ),
                }
            }
        };
        // `min_weight`'s gate: below it the statistics read off the pair --
        // the correlation, its slope and t, the lag correlations and the
        // split -- are withheld, and the moments reported. The default floor
        // reads Kish's size, a count of rows whatever the weights' unit
        // (hard rule 8); one given reads the weight.
        let floor = self.cfg.min_weight[t];
        let enough = if self.min_weight_kish {
            floor <= 0.0 || crate::sqsum::kish_meets(n_kish, floor)
        } else {
            n_eff >= floor
        };
        let (corr, beta, t_stat) = if enough {
            // The same product of the same two roots `ew_cov` takes, so the
            // correlations agree to the bit.
            let d = var_x.sqrt() * var_y.sqrt();
            let corr = if d > 0.0 {
                (cov / d).clamp(-1.0, 1.0)
            } else {
                f64::NAN
            };
            let beta = if var_x > 0.0 { cov / var_x } else { f64::NAN };
            let t_stat = if n_kish > 2.0 {
                corr * ((n_kish - 2.0) / (1.0 - corr * corr)).sqrt()
            } else {
                f64::NAN
            };
            (corr, beta, t_stat)
        } else {
            (f64::NAN, f64::NAN, f64::NAN)
        };
        // The lag statistics, when the spec asked for lags. Correlations
        // rather than covariances, because the correction is a product of
        // two autocorrelations and the caller reads them as such.
        let (mut lag_corr_xx, mut lag_corr_yy) = (Vec::new(), Vec::new());
        let (mut lag_corr_xy, mut lag_corr_yx) = (Vec::new(), Vec::new());
        let (mut n_serial, mut t_serial) = (f64::NAN, f64::NAN);
        let (mut phi_x, mut phi_y) = (f64::NAN, f64::NAN);
        if let Some(lag) = self.lag.as_ref() {
            // `C_l / (sd_a · sd_b)` in every orientation, the auto terms
            // included -- `ew_cov`'s expression, so the two surfaces agree
            // to the bit (`tests/test_marginal_lags.py` holds them to it).
            let sd_x = var_x.sqrt();
            let sd_y = var_y.sqrt();
            let norm = |v: f64, d: f64| if d > 0.0 { v / d } else { f64::NAN };
            // Under a `window` each lag moment is truncated as the pair's
            // are, in sum form with the target's weight: `(W_t·C −
            // f·W_u·C_u) / W_R`, the increments made inside the window
            // (docs/PLAN.md task 137). A snapshot without them -- none is
            // taken unless the spec asks for lags under the window -- has no
            // lag statistics to give.
            let cut = self
                .boundary()
                .map(|(old, f)| old.lag.as_ref().map(|m| (f * old.wt[t], m)));
            let at = |live: f64, then: &dyn Fn(&crate::LagMoments) -> f64| match cut {
                None => live,
                Some(None) => f64::NAN,
                Some(Some((wo, m))) => {
                    let wn = self.wt[t] - wo;
                    if wn > crate::window::EMPTY_FRACTION * self.wt[t] && wn.is_finite() {
                        (self.wt[t] * live - wo * then(m)) / wn
                    } else {
                        f64::NAN
                    }
                }
            };
            // About an origin (`crate::LagOrigin`) the moments are raw, and
            // are read about the window's own means: less the side now's
            // mean's distance from its origin times the lagged side's
            // (`E_w[(a − m_a)(b − m_b)] = E_w[(a − r_a)(b − r_b)] − (m_a −
            // r_a)·E_w[b − r_b]`).
            let (ex, ey) = match lag.origin() {
                Some(o) => (mean_x - o.x(j), mean_y - o.y(t)),
                None => (0.0, 0.0),
            };
            let about = lag.origin().is_some();
            let side_x = |li: usize| {
                if about {
                    at(lag.side_x(li, t, j), &|m| m.bx(li, t, j))
                } else {
                    0.0
                }
            };
            let side_y = |li: usize| {
                if about {
                    at(lag.side_y(li, t), &|m| m.by(li, t))
                } else {
                    0.0
                }
            };
            // The sides now over the rows a lagged product was taken on, and
            // their weight: `E_w[(a − m_a)(b − m_b)·1_P] = C − e_a·side_b −
            // e_b·side_a + e_a·e_b·w_P` over the matched rows `P`. Without
            // them a row with no partner (a target absent `ℓ` back, the
            // first rows after a break) left `−e_b·Σ_unmatched w(a −
            // m_a)/W` in the moment, growing with the series' drift from
            // its origin: a lag correlation of 20 on noise (review
            // 2026-11-23, MARG-1). Kept by every state this build writes;
            // one saved before them reads without them until its window's
            // boundary is a snapshot taken after the load. With no boundary
            // the live sides are read only where they cover every row, from
            // the model's first: a kept state's started at its load (review
            // 584, M7-3).
            let matched = lag
                .origin()
                .filter(|o| o.matching())
                .filter(|o| match self.boundary() {
                    None => o.whole(),
                    Some((old, _)) => old.lag.as_ref().is_some_and(|m| m.matching()),
                });
            for li in 0..lag.lags().len() {
                let mut cxx = at(lag.cxx(li, t, j), &|m| m.cxx(li, t, j)) - ex * side_x(li);
                let mut cyy = at(lag.cyy(li, t), &|m| m.cyy(li, t)) - ey * side_y(li);
                if let Some(o) = matched {
                    let ax = at(o.matched().ax(li, t, j), &|m| m.matched().ax(li, t, j));
                    let wx = at(o.matched().wx(li, t), &|m| m.matched().wx(li, t));
                    let ay = at(o.matched().ay(li, t), &|m| m.matched().ay(li, t));
                    let wy = at(o.matched().wy(li, t), &|m| m.matched().wy(li, t));
                    cxx += ex * (ex * wx - ax);
                    cyy += ey * (ey * wy - ay);
                }
                lag_corr_xx.push(norm(cxx, sd_x * sd_x));
                lag_corr_yy.push(norm(cyy, sd_y * sd_y));
            }
            // Over the cross lags, which are every lag unless `cross_lags`
            // names fewer (E70).
            for (ci, cl) in lag.cross_lags().iter().enumerate() {
                let li = lag
                    .lags()
                    .iter()
                    .position(|l| l == cl)
                    .expect("a cross lag is a lag");
                let mut cxy = at(lag.cxy(ci, t, j), &|m| m.cxy(ci, t, j)) - ex * side_y(li);
                let mut cyx = at(lag.cyx(ci, t, j), &|m| m.cyx(ci, t, j)) - ey * side_x(li);
                if let Some(o) = matched {
                    let axy = at(o.matched().axy(ci, t, j), &|m| m.matched().axy(ci, t, j));
                    let ayx = at(o.matched().ayx(li, t), &|m| m.matched().ayx(li, t));
                    let wx = at(o.matched().wx(li, t), &|m| m.matched().wx(li, t));
                    let wy = at(o.matched().wy(li, t), &|m| m.matched().wy(li, t));
                    cxy += ey * (ex * wy - axy);
                    cyx += ex * (ey * wx - ayx);
                }
                lag_corr_xy.push(norm(cxy, sd_x * sd_y));
                lag_corr_yx.push(norm(cyx, sd_x * sd_y));
            }
            if let Some(rule) = self.cfg.serial_rule {
                let (factor, px, py) = serial_factor(rule, lag.lags(), &lag_corr_xx, &lag_corr_yy);
                phi_x = px;
                phi_y = py;
                if factor.is_finite() && factor > 0.0 {
                    n_serial = n_kish / factor;
                    // `±inf` at `corr = ±1`, as `t` is: the honest value.
                    if n_serial > 2.0 && corr.is_finite() {
                        t_serial = corr * ((n_serial - 2.0) / (1.0 - corr * corr)).sqrt();
                    }
                }
            }
            // Withheld below `min_weight` as `corr` is, after the serial
            // count has read them: `n_serial` is a count, reported as
            // `n_kish` is (task 278's follow-ups). The fitted decays go
            // with them, since they are estimated from them (wave 3).
            if !enough {
                for v in lag_corr_xx
                    .iter_mut()
                    .chain(&mut lag_corr_yy)
                    .chain(&mut lag_corr_xy)
                    .chain(&mut lag_corr_yx)
                {
                    *v = f64::NAN;
                }
                phi_x = f64::NAN;
                phi_y = f64::NAN;
            }
        }
        // The binned view of the same pair. Gated by `min_weight` like the
        // linear statistics, since it answers the same question.
        let (mut bin_edges, mut bin_n) = (Vec::new(), Vec::new());
        let (mut bin_mean_y, mut bin_var_y) = (Vec::new(), Vec::new());
        let (mut split_gain, mut split_at, mut split_gain_t) = (f64::NAN, f64::NAN, f64::NAN);
        if let Some(hist) = self.bins.as_ref().and_then(|b| b.hist.as_ref()) {
            bin_edges = hist.edges(j).to_vec();
            for b in hist.bins(t, j) {
                bin_n.push(b.n);
                bin_mean_y.push(b.mean_y);
                bin_var_y.push(b.var_y);
            }
            if enough && let Some(split) = hist.best_split(t, j) {
                split_gain = split.gain;
                split_at = split.at;
                // Serial dependence, when it was measured, deflates this
                // count for the same reason it deflates `t`.
                let n = if n_serial.is_finite() {
                    n_serial
                } else {
                    n_kish
                };
                // `+inf` at a gain of one, as `t` is at `corr = ±1`.
                if n > 2.0 {
                    split_gain_t = ((n - 2.0) * split.gain / (1.0 - split.gain)).sqrt();
                }
            }
        }
        Pair {
            n_eff,
            n_kish,
            bin_edges,
            bin_n,
            bin_mean_y,
            bin_var_y,
            split_gain,
            split_at,
            split_gain_t,
            lag_corr_xx,
            lag_corr_yy,
            lag_corr_xy,
            lag_corr_yx,
            n_serial,
            t_serial,
            phi_x,
            phi_y,
            mean_x,
            var_x,
            mean_y,
            var_y,
            cov,
            corr,
            beta,
            t: t_stat,
        }
    }

    /// The lagged moments, against the same old means and the same `a`/`b`
    /// the pair update is about to apply -- which is what makes a lag-0
    /// moment identical to the contemporaneous one, and what `EwLagCov` does
    /// beside `EwCov`. Run *before* [`Marginal::learn`], since it reads the
    /// means that call is about to move.
    ///
    /// This is a separate pass rather than a branch inside `learn`'s loop on
    /// purpose. A call in that loop -- even one that is never taken -- makes
    /// the compiler assume the callee could reallocate `mx`, `sxx` and
    /// `sxy`, so it reloads their base pointers every iteration and stops
    /// vectorizing. Measured: 54M rows/s with the branch inside, 74M with it
    /// out, on a stream with no lags at all. The
    /// arithmetic is unchanged -- `a` and `b` are recomputed from the same
    /// values with the same operations, so the moments stay bit-identical to
    /// `ew_cov(lags=)`, which `lagged_pair_moments_are_ew_covs_to_the_bit`
    /// checks.
    fn learn_lags(&mut self, x: &[f64], y: &[Option<f64>], lam: f64, w: f64) {
        // A row of weight 0 steps every lagged moment by `a = 1`, `b = 0`
        // or not at all, which moves none (task 270, E-3); the ring is
        // pushed elsewhere, by rows that teach.
        if w <= 0.0 {
            return;
        }
        let p = self.cfg.n_features;
        let Some(lag) = self.lag.as_mut() else {
            return;
        };
        lag.fix_origin(x, y);
        if self.cfg.shared() {
            // The feature's autocovariance once, with the row's mix over the
            // model's weight before the row; each present target's terms
            // with its own (docs/PLAN.md task 125).
            let targets: Vec<Option<crate::TargetLag>> = y
                .iter()
                .enumerate()
                .map(|(t, yt)| {
                    let yt = (*yt)?;
                    let w_new = lam * self.wt[t] + w;
                    (w_new > 0.0).then(|| crate::TargetLag {
                        a: lam * self.wt[t] / w_new,
                        b: w / w_new,
                        yt,
                        my: self.my[t],
                        my_lo: self.my_lo[t],
                    })
                })
                .collect();
            let row = shared_mix(lam, self.w_sum, w);
            lag.update_shared(x, row, &targets, &self.mx, &self.mx_lo);
            return;
        }
        for (t, yt) in y.iter().enumerate() {
            // A target that is absent, or a row with no weight behind it or
            // on it, moves nothing: these are normalized moments and their
            // decay rides on `W_t` (the `marglag` module doc says why they
            // must not be aged on their own).
            let Some(yt) = *yt else {
                continue;
            };
            let w_new = lam * self.wt[t] + w;
            if w_new <= 0.0 {
                continue;
            }
            let row = t * p;
            lag.update_target(
                t,
                x,
                yt,
                crate::PairMix {
                    mx: &self.mx[row..row + p],
                    mx_lo: &self.mx_lo[row..row + p],
                    my: self.my[t],
                    my_lo: self.my_lo[t],
                    a: lam * self.wt[t] / w_new,
                    b: w / w_new,
                },
            );
        }
    }

    fn learn(&mut self, x: &[f64], y: &[Option<f64>], lam: f64, w: f64) {
        debug_assert_eq!(x.len(), self.cfg.n_features);
        debug_assert_eq!(y.len(), self.cfg.n_targets);
        debug_assert!(w >= 0.0, "marginal requires a non-negative weight, got {w}");
        if w < 0.0 {
            return;
        }
        let (p, n_targets) = (self.cfg.n_features, self.cfg.n_targets);
        // The model-level weight: every row, present targets or not. A
        // zero-weight first row leaves it at zero, which is legal (rule 9).
        let w_before = self.w_sum;
        self.w_sum = lam * self.w_sum + w;
        if self.cfg.shared() {
            // Every target's own side first -- its mix reads its state before
            // the row, which the pairs below do not touch -- then the pairs,
            // centred on the shared means before the row.
            let mixes: Vec<Option<TargetMix>> = y
                .iter()
                .enumerate()
                .map(|(t, &yt)| self.advance_target(t, yt, lam, w))
                .collect();
            if w == 0.0 {
                // The row's own mix is `a = 1`, `b = 0` where the model has
                // weight, and no target's pairs move (`advance_target`): the
                // feature moments would be stepped by nothing.
                return;
            }
            let mut sxy: Vec<&mut [f64]> = self.sxy.chunks_exact_mut(p).collect();
            pair_kernel_shared(
                shared_mix(lam, w_before, w),
                &mixes,
                x,
                &mut self.mx,
                &mut self.mx_lo,
                &mut self.sxx,
                &mut sxy,
                &mut self.defer.dx,
            );
            return;
        }
        for (t, &yt) in y.iter().enumerate() {
            let Some(mix) = self.advance_target(t, yt, lam, w) else {
                continue;
            };
            let r = t * p..(t + 1) * p;
            if let Some(row) = mix.runs_row
                && let Some((values, start)) = self.x_runs.slots_mut(n_targets * p)
            {
                crate::runs::track_slots(&mut values[r.clone()], &mut start[r.clone()], x, row);
            }
            pair_kernel(
                mix,
                x,
                &mut self.mx[r.clone()],
                &mut self.mx_lo[r.clone()],
                &mut self.sxx[r.clone()],
                &mut self.sxy[r],
            );
        }
    }

    /// The window's snapshot, when the row is one it keeps: every
    /// accumulator as it stands *before* this row, decayed to this row's
    /// clock, so subtracting it later retains this row and everything
    /// after. Keyed by the row's stamp (task 175) beside a clock the model
    /// accumulates itself, so the boundary cannot depend on the chunking.
    fn offer_snapshot(&mut self, d_clock: f64, lam: f64) {
        // A window without decay subtracts its snapshots' Kish sums as pairs
        // (PLAN 778): kept from the first row, or from the first after a
        // state saved before them is loaded.
        if self.win.is_some() && !self.cfg.decay.decays() {
            self.keep_square_lo();
        }
        if self.win.as_ref().is_some_and(|w| w.snaps.next_is_late()) {
            return;
        }
        if let Some(win) = self.win.as_mut() {
            // Built inside the closure so the snapshot is only formed on the
            // rows `offer` keeps, not on every row (review 2026-09-18, P1).
            win.snaps
                .learn_decayed(&mut win.clock, d_clock, &[lam], || MarginalOf {
                    w_sum: self.w_sum,
                    wt: &self.wt,
                    qt: &self.qt,
                    kept: [&self.my, &self.syy, &self.mx, &self.sxx, &self.sxy],
                    rows: &self.rows_t,
                    lag: self.lag.as_ref().map(|l| l.moments()),
                    qt_lo: &self.qt_lo,
                    lam,
                });
        }
    }

    /// A row older than the window's newest snapshot, learned when its label
    /// came (PLAN 670): taken into every snapshot younger than it. Whether it
    /// was.
    fn absorb_late(&mut self, x: &[f64], y: &[Option<f64>], lam: f64, w: f64) -> bool {
        let Some(win) = self.win.as_mut().filter(|w| w.snaps.next_is_late()) else {
            return false;
        };
        win.snaps
            .absorb_late(&[lam], |snap, f| snap.absorb(x, y, w / f[0]));
        true
    }

    /// [`OnlineModel::step`], with the row's pair work held back and done
    /// by `shards` a batch of rows at a time (docs/PLAN.md task 126).
    ///
    /// Every target's own statistics, the model's weight and what the row
    /// reports are advanced now, as `step` advances them; none of them reads
    /// a pair. What each pair takes from the row -- the features, each
    /// target's mix, where each lag's row back is, the bins' weight -- is
    /// fixed now and held. A flush then steps each pair through the held
    /// rows in order, the pairs split into `shards.count` ranges of
    /// features and run by `shards.run`. A pair touches only its own cells,
    /// so every number is the one `step` gives, to the bit, whatever the
    /// count and whichever threads run the ranges.
    ///
    /// Held rows are flushed when the batch is full, before a window
    /// snapshot (which copies the pairs) and before the bins fold their
    /// scale into every cell. Everything that reads a pair needs the
    /// caller's [`Self::flush`] first: `pair`, `state`, a comparison. A
    /// plain [`OnlineModel::step`] flushes on its own, on this thread.
    ///
    /// Why a batch and not a row: a fork-join costs about ten
    /// microseconds, idle threads being woken for it, and at `p = 10,000` a
    /// row of the moments alone is about six. At one and nine targets, one
    /// fork-join per row ran at best 0.6 and 1.7 times as fast as no split;
    /// one per 64 rows, 3.9 and 6.5 times.
    pub fn step_sharded(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        shards: &Shards<'_>,
    ) -> Step {
        // A value that is not usable, by the rule `step` keeps
        // (`OnlineModel`): the refused row is held as `step` learns it, a
        // row of weight 0 of zeros, so the batch closes where it would.
        let sharded = |m: &mut Self, x: &[f64], y: &[Option<f64>], d: f64, w: f64| {
            m.step_sharded(x, y, d, w, shards)
        };
        if let Some(refused) = crate::model::refused_by(self, x, y, d_clock, weight, sharded) {
            return refused;
        }
        // A row learned late (PLAN 670) is taken on this thread: the runs
        // it ends are tracked as the pairs are, and the held rows go first.
        let late = self.win.as_ref().is_some_and(|w| w.snaps.next_is_late());
        if shards.count <= 1 || late {
            self.flush(shards);
            return OnlineModel::step(self, x, y, d_clock, weight);
        }
        let Some(now) = self.span_row(d_clock, weight) else {
            return self.refused_over_cap(d_clock);
        };
        if !std::mem::take(&mut self.settle_held) {
            self.settle_for_step(d_clock);
        }
        let out = self.predict(x, d_clock);
        let lam = self.cfg.decay.factor(d_clock);
        // The snapshot copies the pairs as they stand before this row.
        if self
            .win
            .as_ref()
            .is_some_and(|w| w.snaps.takes_next(w.clock, d_clock))
        {
            self.flush_rows(shards, true);
        }
        self.offer_snapshot(d_clock, lam);
        self.defer_row(x, y, (lam, weight), now, shards);
        self.note_held();
        out
    }

    /// Learn every row [`Self::step_sharded`] holds, split and run as
    /// `shards` says, and let go of the buffers that held them. A no-op
    /// when nothing is held.
    pub fn flush(&mut self, shards: &Shards<'_>) {
        self.flush_rows(shards, false);
    }

    /// Rows held for a flush.
    pub fn held_rows(&self) -> usize {
        self.defer.n
    }

    /// One row into the batch: `learn_lags`, `feed_bins` and `learn` with
    /// every pair's part held back.
    fn defer_row(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        (lam, w): (f64, f64),
        now: Option<crate::Stamp>,
        shards: &Shards<'_>,
    ) {
        debug_assert_eq!(x.len(), self.cfg.n_features);
        debug_assert_eq!(y.len(), self.cfg.n_targets);
        debug_assert!(w >= 0.0, "marginal requires a non-negative weight, got {w}");
        let (p, n_targets) = (self.cfg.n_features, self.cfg.n_targets);
        // The bins before the pairs, as `step` feeds them.
        let u = self.defer_bins(x, y, (lam, w), now, shards);
        if w < 0.0 {
            return;
        }
        let n_lags = self.lag.as_ref().map_or(0, |l| l.lags().len());
        if self.defer.n == 0 {
            // A batch begins with the ring as it stands.
            let depth = self.lag.as_ref().map_or(0, |l| l.depth());
            self.defer.ring.extend((0..depth).map(Src::Ring));
        }
        let r = self.defer.n;
        if self.cfg.shared() {
            // A row of weight 0 steps the feature moments by nothing
            // (`learn`), so it holds no mix for them.
            let mix = if w == 0.0 {
                None
            } else {
                shared_mix(lam, self.w_sum, w)
            };
            self.defer.shared.push(mix);
        }
        self.w_sum = lam * self.w_sum + w;
        if w > 0.0
            && let Some(lag) = self.lag.as_deref_mut()
        {
            lag.fix_origin(x, y);
        }
        if let Some(lag) = self.lag.as_ref() {
            let depth = self.defer.ring.len();
            for &l in lag.lags() {
                let back = (l <= depth).then(|| self.defer.ring[depth - l]);
                self.defer.backs.push(back);
            }
        }
        for (t, &yt) in y.iter().enumerate() {
            let mix = self.advance_target(t, yt, lam, w);
            self.defer.mixes.push(mix);
            let Some(lag) = self.lag.as_deref_mut() else {
                continue;
            };
            let d = &mut self.defer;
            for li in 0..n_lags {
                // The target that far back, against its mean before this
                // row, as `MarginalLags::update_target` takes it; its own
                // lagged moment moves now, with the target's scalars.
                // About the origin under a window (`crate::LagOrigin`), the
                // row's product taking `b` where about the means it takes
                // `a·b`.
                let about = lag.origin_means(t).map(|(_, _, r)| r);
                let dy_lag = match (mix, d.backs[r * n_lags + li]) {
                    (Some(m), Some(src)) => {
                        let back = match src {
                            Src::Ring(i) => lag.ring_row(i).1[t],
                            Src::Row(q) => d.ys[q * n_targets + t],
                        };
                        back.map(|v| match about {
                            Some(r) => crate::comp::dev(v, r, 0.0),
                            None => crate::comp::dev(v, m.my, m.my_lo),
                        })
                    }
                    _ => None,
                };
                if let Some(m) = mix {
                    let (k, dy) = match (about, yt) {
                        (Some(r), Some(v)) => (m.b, crate::comp::dev(v, r, 0.0)),
                        _ => (m.a * m.b, m.dy),
                    };
                    let c = lag.cyy_mut(li, t);
                    *c = crate::marglag::step_cyy(m.a, k, dy, dy_lag, *c);
                    // The target's lagged side about the origin: its value
                    // that far back, where it was present.
                    let reached = d.backs[r * n_lags + li].is_some();
                    let y_back = match d.backs[r * n_lags + li] {
                        Some(Src::Ring(i)) => lag.ring_row(i).1[t],
                        Some(Src::Row(q)) => d.ys[q * n_targets + t],
                        None => None,
                    };
                    lag.step_by(li, t, m.a, m.b, reached, y_back, yt.unwrap_or(f64::NAN));
                }
                d.dy_lag.push(dy_lag);
            }
        }
        self.defer.xs.extend_from_slice(x);
        self.defer.ys.extend_from_slice(y);
        // One judge per target for every held row under `"huber"`, whether
        // its cells are written or not (`defer_bins` pushed them where they
        // are), so row `r`'s are at `r·T`.
        if self.huber_bins() {
            self.defer
                .judges
                .resize((r + 1) * n_targets, crate::margbins::Judge::NONE);
        }
        self.defer.u.push(u);
        self.defer.n += 1;
        // The ring holds rows that taught something, as `step` pushes them.
        if let Some(lag) = self.lag.as_ref()
            && w > 0.0
            && w.is_finite()
            && x.iter().all(|v| v.is_finite())
        {
            self.defer.ring.push_back(Src::Row(r));
            if self.defer.ring.len() > lag.max_lag() {
                self.defer.ring.pop_front();
            }
        }
        if self.defer.n >= batch_rows(p) {
            self.flush_rows(shards, true);
        }
        // The refit reads every cell as the held rows leave it, so they are
        // learned first; the next row's judges read what it rebuilds.
        if let (Some(b), Some(cfg)) = (self.bins.as_ref(), self.cfg.bins.as_ref())
            && b.refit_due(cfg, now)
        {
            self.flush_rows(shards, true);
            self.bins.as_mut().expect("checked above").run_refit();
        }
    }

    /// The bins' side of a held row: [`Self::feed_bins`] with the cell
    /// writes held back. The histogram ages by the row -- the held rows
    /// learned first where the ageing folds the scale into every cell, since
    /// they were weighed against the scale before it -- or, before the edges
    /// exist, the row is held for them as `feed_bins` holds it. The weight
    /// the row's cells take, `None` where it writes none.
    fn defer_bins(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        (lam, w): (f64, f64),
        now: Option<crate::Stamp>,
        shards: &Shards<'_>,
    ) -> Option<f64> {
        let hist = self.bins.as_ref().and_then(|b| b.hist.as_ref());
        let Some(folds) = hist.map(|h| h.folds_at(lam)) else {
            // No bins, or the warm-up: no cell is written until the edges
            // exist, and the replay that writes the held rows then is the
            // model's own.
            if self.bins.is_some() {
                self.feed_bins(x, y, lam, w, now);
            }
            return None;
        };
        if folds {
            self.flush_rows(shards, true);
        }
        if let (Some(b), Some(cfg)) = (self.bins.as_mut(), self.cfg.bins.as_ref()) {
            b.hold_for_refit(cfg, x, y, lam, w, now);
        }
        let hist = self
            .bins
            .as_mut()
            .and_then(|b| b.hist.as_mut())
            .expect("the histogram exists: checked above");
        hist.decay(lam);
        let u = hist.row_weight(y, w)?;
        // A row that writes a cell makes the histogram not empty now, as the
        // write itself would, so the next row's ageing is not skipped.
        if hist.is_empty() && x.iter().any(|v| v.is_finite()) {
            hist.mark_written();
        }
        // Under `"huber"`, each target's judge for the row now, and its own
        // step, which the next row's judge reads; the cells take theirs at
        // the flush.
        hist.judge_row(y, u, w, &mut self.defer.judges);
        Some(u)
    }

    /// Whether the bins' locations are Huber's.
    fn huber_bins(&self) -> bool {
        self.cfg
            .bins
            .as_ref()
            .is_some_and(|b| matches!(b.stat, crate::BinStat::Huber { .. }))
    }

    /// Learn the held rows' pairs: every pair vector cut into
    /// `shards.count` ranges of features, one [`MarginalShard`] each, run by
    /// `shards.run`; then the ring is the one those rows leave. `keep` keeps
    /// the buffers for another batch.
    fn flush_rows(&mut self, shards: &Shards<'_>, keep: bool) {
        if self.defer.n == 0 {
            self.defer.clear(keep);
            return;
        }
        let d = std::mem::take(&mut self.defer);
        let (p, n_targets) = (self.cfg.n_features, self.cfg.n_targets);
        let count = shards.count.clamp(1, p.max(1));
        let cuts = shard_cuts(p, count);
        let cross_of = self.lag.as_ref().map(|l| l.cross_of()).unwrap_or_default();
        let tracks_runs = d
            .mixes
            .iter()
            .any(|m| m.is_some_and(|m| m.runs_row.is_some()));
        let writes_cells = d.u.iter().any(Option::is_some);
        let shared = self.cfg.shared();
        if p > 0 {
            let Marginal {
                mx,
                mx_lo,
                sxx,
                sxy,
                lag,
                bins,
                x_runs,
                ..
            } = self;
            let (moments, ring_x, origin, sides) = match lag.as_deref_mut() {
                Some(l) => {
                    let crate::marglag::LagParts {
                        cxx,
                        cxy,
                        cyx,
                        ring_x,
                        origin,
                    } = l.parts();
                    let (origin, sides) = match origin {
                        Some((o, bx, ax, axy)) => (Some(o), Some((bx, ax, axy))),
                        None => (None, None),
                    };
                    (Some([cxx, cxy, cyx]), Some(ring_x), origin, sides)
                }
                None => (None, None, None, None),
            };
            let cells = bins
                .as_deref_mut()
                .and_then(|b| b.hist.as_mut())
                .filter(|_| writes_cells)
                .map(|h| h.cell_parts());
            let job = Job {
                p,
                n_targets,
                shared,
                d: &d,
                ring_x,
                origin,
                cross_of: &cross_of,
                bins: cells.as_ref().map(|c| (c.edges, c.off)),
                huber: cells.as_ref().is_some_and(|c| !c.om.is_empty()),
            };
            let mut parts: Vec<MarginalShard<'_>> = cuts
                .windows(2)
                .map(|c| MarginalShard::new(c[0]..c[1], &job))
                .collect();
            deal(mx, p, &cuts, |k, v| parts[k].mx.push(v));
            deal(mx_lo, p, &cuts, |k, v| parts[k].mx_lo.push(v));
            deal(sxx, p, &cuts, |k, v| parts[k].sxx.push(v));
            deal(sxy, p, &cuts, |k, v| parts[k].sxy.push(v));
            if tracks_runs && let Some((values, start)) = x_runs.slots_mut(n_targets * p) {
                deal(values, p, &cuts, |k, v| parts[k].runs.push(v));
                deal(start, p, &cuts, |k, v| parts[k].runs_start.push(v));
            }
            if let Some((bx, ax, axy)) = sides {
                for v in bx.iter_mut() {
                    deal(v, p, &cuts, |k, v| parts[k].bx.push(v));
                }
                // The features' sides now over the matched rows; none in a
                // state saved before them ([`crate::LagOrigin`]).
                deal(ax, p, &cuts, |k, v| parts[k].ax.push(v));
                deal(axy, p, &cuts, |k, v| parts[k].axy.push(v));
            }
            if let Some([cxx, cxy, cyx]) = moments {
                for v in cxx.iter_mut() {
                    deal(v, p, &cuts, |k, v| parts[k].cxx.push(v));
                }
                for v in cxy.iter_mut() {
                    deal(v, p, &cuts, |k, v| parts[k].cxy.push(v));
                }
                for v in cyx.iter_mut() {
                    deal(v, p, &cuts, |k, v| parts[k].cyx.push(v));
                }
            }
            if let Some(c) = cells {
                let at: Vec<usize> = cuts.iter().map(|&j| c.off[j]).collect();
                let width = c.off[p];
                deal(c.w, width, &at, |k, v| parts[k].w.push(v));
                deal(c.mean, width, &at, |k, v| parts[k].mean.push(v));
                deal(c.m2, width, &at, |k, v| parts[k].m2.push(v));
                deal(c.mean_lo, width, &at, |k, v| parts[k].mean_lo.push(v));
                deal(c.om, width, &at, |k, v| parts[k].om.push(v));
            }
            (shards.run)(&mut parts);
            debug_assert!(
                parts.iter().all(|s| !s.wrote)
                    || bins
                        .as_ref()
                        .and_then(|b| b.hist.as_ref())
                        .is_none_or(|h| !h.is_empty()),
                "a written cell was marked when its row was held"
            );
        }
        // The ring those rows leave: the rows a lag can reach, oldest first.
        // The batch's ring keeps the newest rows of the ring as it stood, in
        // order, and the held rows after them; the former stay where they
        // are, the latter are pushed as `step` would have pushed them
        // (review 2026-09-26, A8: every ring row was copied at every flush).
        if let Some(lag) = self.lag.as_deref_mut() {
            let kept = d.ring.iter().filter(|s| matches!(s, Src::Ring(_))).count();
            lag.keep_last(kept);
            for src in &d.ring {
                if let Src::Row(r) = *src {
                    lag.push(
                        &d.xs[r * p..(r + 1) * p],
                        &d.ys[r * n_targets..(r + 1) * n_targets],
                    );
                }
            }
        }
        self.defer = d;
        self.defer.clear(keep);
    }

    /// Target `t`'s own side of a row: its weight, squared weight, mean and
    /// centred second moment stepped, and under a window its learned rows
    /// and run; and the mix its pairs take, from the target's state before
    /// the row. `None` where its pairs do not move: the target is absent,
    /// or there is no weight behind the row or on it.
    ///
    /// Nothing here reads a pair, and a pair reads nothing here but the mix,
    /// which is what lets [`Self::step_sharded`] advance every target now
    /// and do the pairs later, split by feature.
    fn advance_target(&mut self, t: usize, yt: Option<f64>, lam: f64, w: f64) -> Option<TargetMix> {
        let Some(yt) = yt else {
            // Time passes for a target that is not there: its weight ages,
            // its moments hold, as `ewridge` treats a missing target.
            self.wt[t] *= lam;
            self.qt[t] *= lam * lam;
            if let Some(lo) = self.qt_lo.get_mut(t) {
                *lo *= lam * lam;
            }
            return None;
        };
        let w_new = lam * self.wt[t] + w;
        if w_new <= 0.0 {
            // No weight in the history and none on this row: nothing to
            // average, and `a`/`b` would be 0/0 (CLAUDE.md rule 9). The
            // weights still take the row's decay -- `lam = 0` with a
            // zero-weight row is a clock gap past `gap_cap` on a row that
            // teaches nothing, and the target's `n_eff` must not outlive the
            // gap while the model's does not.
            self.wt[t] = 0.0;
            self.qt[t] = 0.0;
            if let Some(lo) = self.qt_lo.get_mut(t) {
                *lo = 0.0;
            }
            return None;
        }
        if w == 0.0 {
            // A row of weight 0 with weight behind it: the mix is `a = 1`,
            // `b = 0`, which moves no moment of the target's or of its pairs
            // -- each is `1·s + 0·…` -- so only the weights age, as they
            // would below. The pair pass it skips was most of a learned
            // row's cost at width (task 270, E-3).
            self.wt[t] = w_new;
            self.qt[t] *= lam * lam;
            if let Some(lo) = self.qt_lo.get_mut(t) {
                *lo *= lam * lam;
            }
            return None;
        }
        let a = lam * self.wt[t] / w_new;
        let b = w / w_new;
        let mut runs_row = None;
        // Every row with a weight counts for the runs, however light next to
        // the target's weight: the window alone says what is nothing
        // (`EwCov::update`, `crate::Runs`; review 2026-10-05, CE3).
        if w > 0.0 {
            self.rows_t[t] += 1;
            // The runs are read by a window's truncated pair alone, and a
            // window is fixed when the model is built: without one they were
            // kept for nothing, and at `p·T` slots that was half the model's
            // time at width.
            if self.win.is_some() {
                self.y_runs
                    .track_one(self.cfg.n_targets, t, yt, self.rows_t[t]);
                runs_row = Some(self.rows_t[t]);
            }
        }
        use crate::comp::{add, dev};
        let (my, my_lo) = (self.my[t], self.my_lo[t]);
        let dy = dev(yt, my, my_lo);
        // Co-moments from the deviations against the OLD means, then the
        // means advance -- `EwCov::update`'s order, operation for operation,
        // so the pair agrees with `ew_cov` to the bit.
        self.syy[t] = a * self.syy[t] + a * b * dy * dy;
        // A row of weight 0 takes no step (`crate::comp::add` says why).
        if b > 0.0 {
            add(&mut self.my[t], &mut self.my_lo[t], b * dy);
        }
        self.wt[t] = w_new;
        match self.qt_lo.get_mut(t) {
            Some(lo) => crate::sqsum::add_pair_plain(&mut self.qt[t], lo, lam, w),
            None => self.qt[t] = lam * lam * self.qt[t] + w * w,
        }
        Some(TargetMix {
            a,
            b,
            dy,
            my,
            my_lo,
            runs_row,
        })
    }
}

/// What a target's pairs take from a row ([`Marginal::advance_target`]):
/// the mix `a = lam·W/W'` and `b = w/W'`, the target's deviation from its
/// mean before the row, that mean itself (the lags centre on it), and the
/// learned row the target's runs start from when the row counts for them.
#[derive(Debug, Clone, Copy)]
struct TargetMix {
    a: f64,
    b: f64,
    dy: f64,
    my: f64,
    my_lo: f64,
    runs_row: Option<u64>,
}

/// One target's pair moments over a range of features, the module doc's
/// recursion on slices of one length: `x` the row's features, and the
/// target's means, their low parts and the two co-moments for the same
/// features. The only copy of the pair update: an unsplit row runs it over
/// every feature, a shard over its own ([`MarginalShard`]).
#[inline]
fn pair_kernel(
    mix: TargetMix,
    x: &[f64],
    mx: &mut [f64],
    mx_lo: &mut [f64],
    sxx: &mut [f64],
    sxy: &mut [f64],
) {
    use crate::comp::{add, dev};
    let (a, b, dy) = (mix.a, mix.b, mix.dy);
    // A row of weight 0 takes no step (`crate::comp::add` says why).
    let step = b > 0.0;
    let means = mx.iter_mut().zip(mx_lo.iter_mut());
    let moments = sxx.iter_mut().zip(sxy.iter_mut());
    for ((&xj, (m, lo)), (s, c)) in x.iter().zip(means).zip(moments) {
        let dx = dev(xj, *m, *lo);
        *s = a * *s + a * b * dx * dx;
        *c = a * *c + a * b * dx * dy;
        if step {
            add(m, lo, b * dx);
        }
    }
}

/// The mix of every learned row, which the shared feature moments take
/// ([`FeatureMomentLayout::Shared`]): `a = lam·W/W'` and `b = w/W'` over the
/// model's own weight, in the expressions [`Marginal::advance_target`] uses
/// for a target's. `None` where there is no weight behind the row or on it:
/// nothing to average, and `a` and `b` would be 0/0 (CLAUDE.md rule 9).
fn shared_mix(lam: f64, w_before: f64, w: f64) -> Option<(f64, f64)> {
    let w_new = lam * w_before + w;
    (w_new > 0.0).then_some((lam * w_before / w_new, w / w_new))
}

/// The pair moments under [`FeatureMomentLayout::Shared`] over a range of
/// features: each feature's deviation from its shared mean before the row,
/// every present target's covariance stepped with that target's mix, then the
/// feature's variance and mean stepped with the row's own mix (`shared`,
/// from [`shared_mix`]). `sxy` holds each target's covariances over the
/// range. Element for element these are the expressions [`pair_kernel`]
/// evaluates, so where every target is on every learned row -- each
/// target's mix then being the row's, and each target's means the shared
/// ones -- the numbers are its numbers, to the bit. The deviations go
/// through `dx`, a buffer the caller keeps, so each target's covariances
/// are one contiguous pass: stepping every target inside the feature loop
/// strode across them and ran slower than the per-target layout it replaces
/// (docs/PLAN.md task 125).
#[allow(clippy::too_many_arguments)]
#[inline]
fn pair_kernel_shared(
    shared: Option<(f64, f64)>,
    mixes: &[Option<TargetMix>],
    x: &[f64],
    mx: &mut [f64],
    mx_lo: &mut [f64],
    sxx: &mut [f64],
    sxy: &mut [&mut [f64]],
    dx: &mut Vec<f64>,
) {
    use crate::comp::{add, dev};
    // One target: one pass, the per-target kernel's shape, in a function of
    // its own that takes the mixes by value as `pair_kernel` does; inside
    // this one the pass ran at 1.7 times `pair_kernel`'s time (docs/PLAN.md
    // task 125). A target with a mix has weight behind it, so the row has
    // too.
    if let ([mix], [c]) = (mixes, &mut *sxy) {
        if let Some((a, b)) = shared {
            let target = mix.map(|t| (t.a, t.b, t.dy));
            pair_kernel_one(target, (a, b), x, mx, mx_lo, sxx, c);
        }
        return;
    }
    dx.clear();
    dx.extend(
        x.iter()
            .zip(mx.iter().zip(mx_lo.iter()))
            .map(|(&xj, (&m, &lo))| dev(xj, m, lo)),
    );
    for (mix, c) in mixes.iter().zip(sxy.iter_mut()) {
        let Some(m) = mix else {
            continue;
        };
        let (ta, tb, dy) = (m.a, m.b, m.dy);
        for (c, &d) in c.iter_mut().zip(dx.iter()) {
            *c = ta * *c + ta * tb * d * dy;
        }
    }
    if let Some((a, b)) = shared {
        // A row of weight 0 takes no step (`crate::comp::add` says why).
        let step = b > 0.0;
        let means = mx.iter_mut().zip(mx_lo.iter_mut());
        for ((s, &d), (m, lo)) in sxx.iter_mut().zip(dx.iter()).zip(means) {
            *s = a * *s + a * b * d * d;
            if step {
                add(m, lo, b * d);
            }
        }
    }
}

/// [`pair_kernel_shared`] for one target: the target's mix `(a, b, dy)`
/// where it is present steps the covariance, and the row's `(a, b)` the
/// feature's variance and mean, in one pass with no test inside but the one
/// [`pair_kernel`] has.
#[inline]
fn pair_kernel_one(
    target: Option<(f64, f64, f64)>,
    (a, b): (f64, f64),
    x: &[f64],
    mx: &mut [f64],
    mx_lo: &mut [f64],
    sxx: &mut [f64],
    sxy: &mut [f64],
) {
    use crate::comp::{add, dev};
    // A row of weight 0 takes no step (`crate::comp::add` says why).
    let step = b > 0.0;
    let means = mx.iter_mut().zip(mx_lo.iter_mut());
    match target {
        Some((ta, tb, dy)) => {
            let moments = sxx.iter_mut().zip(sxy.iter_mut());
            for ((&xj, (m, lo)), (s, c)) in x.iter().zip(means).zip(moments) {
                let d = dev(xj, *m, *lo);
                *c = ta * *c + ta * tb * d * dy;
                *s = a * *s + a * b * d * d;
                if step {
                    add(m, lo, b * d);
                }
            }
        }
        None => {
            for ((&xj, (m, lo)), s) in x.iter().zip(means).zip(sxx.iter_mut()) {
                let d = dev(xj, *m, *lo);
                *s = a * *s + a * b * d * d;
                if step {
                    add(m, lo, b * d);
                }
            }
        }
    }
}

/// The most rows a batch holds, and the bytes of features it may hold:
/// enough rows that a fork-join is a small part of a flush (one per 64 rows
/// ran within 6% of one per 256 at nine targets, and 29% short of it at one),
/// few enough that a group's batch stays small
/// beside its model.
const BATCH_ROWS: usize = 256;
const BATCH_BYTES: usize = 8 << 20;

/// Rows a batch of `p` features holds before it is flushed.
fn batch_rows(p: usize) -> usize {
    (BATCH_BYTES / (8 * p.max(1))).clamp(1, BATCH_ROWS)
}

/// Where a flush cuts `p` features into `count` ranges: evenly, with each
/// cut between two ranges moved down to an even feature where every range
/// would keep three or more, so it keeps two or more. A range that starts
/// on an odd feature reads each of its slices a double off the 16-byte
/// boundary a vector load of two doubles is aligned to. Even cuts took 9
/// to 16% off a flush of 28 ranges of 10,000 features, each 357 or 358
/// wide, whatever the targets, lags or bins.
/// Where the cuts fall moves no number: each range steps its own pairs.
fn shard_cuts(p: usize, count: usize) -> Vec<usize> {
    let even = p >= 3 * count;
    (0..=count)
        .map(|k| match k * p / count {
            _ if k == count => p,
            cut if even => cut / 2 * 2,
            cut => cut,
        })
        .collect()
}

/// A pair's moments on one row, in nanoseconds on one thread, and what
/// each part a spec adds costs beside them in units of that: a lagged
/// moment (a lag's autocovariance, or one of a cross lag's two terms) and
/// the bins' cell. Fitted to `marg_shard_bench` on an M4 Pro, within a
/// fifth on the eleven shapes timed; only their order
/// of magnitude matters to what they decide.
const PAIR_NS: f64 = 0.6;
const LAG_UNITS: f64 = 0.4;
const BIN_UNITS: f64 = 9.0;

/// The pair work a shard of a flush must have for the fork-join to be a
/// small part of it, in nanoseconds.
const SHARD_NS: f64 = 100_000.0;

impl MarginalCfg {
    /// `"auto"`'s shard count on a pool of `threads` (docs/PLAN.md task
    /// 126): as many as a flush's pair work keeps busy at a tenth of a
    /// millisecond each, and up to twice the threads, since more ranges
    /// than threads lets the fast cores take the slow ones' share. A row
    /// with too little work for two shards is not split. The flush's work
    /// is its rows -- the batch's, or under a window the snapshot cadence's
    /// where that is shorter -- times the row's pairs times each pair's
    /// cost, from the moments, the lagged moments and the bins.
    pub fn auto_shards(&self, threads: usize) -> usize {
        let (p, t) = (self.n_features, self.n_targets);
        let lags = self.lags.len();
        let cross = self.cross_lags.as_ref().map_or(lags, Vec::len);
        let bins = if self.bins.is_some() { BIN_UNITS } else { 0.0 };
        let per_pair = PAIR_NS * (1.0 + LAG_UNITS * (lags + 2 * cross) as f64 + bins);
        // A windowed row flushes before every snapshot, so a flush holds at
        // most the snapshot cadence's rows: every row at the default, which
        // no width can keep busy (review 2026-09-26, A1). A clock spacing
        // bounds no count of rows, so under one alone it is the batch's.
        let rows = match self.window {
            Some(_) => batch_rows(p).min(self.cadence().rows),
            None => batch_rows(p),
        };
        let flush = rows as f64 * (p * t) as f64 * per_pair;
        let fits = (flush / SHARD_NS).floor() as usize;
        let most = if threads <= 1 { 1 } else { 2 * threads };
        if fits < 2 { 1 } else { fits.min(most) }
    }
}

/// What runs a flush's shards: every one of them, in any order and on any
/// threads ([`Shards::run`]). A closure may borrow what it counts with for
/// `'r`; a bare `dyn` alias would have asked for `'static`.
pub type ShardRunner<'r> = dyn Fn(&mut [MarginalShard<'_>]) + Sync + 'r;

/// How [`Marginal::step_sharded`] splits the pair work, and what runs the
/// parts.
#[derive(Clone, Copy)]
pub struct Shards<'r> {
    /// Ranges of features to split the pairs into, each a [`MarginalShard`];
    /// one or fewer steps the pairs row by row, unsplit.
    pub count: usize,
    /// Runs every shard of a flush, in any order and on any threads: each
    /// writes its own features' cells and nothing else, so the order cannot
    /// change a number.
    pub run: &'r ShardRunner<'r>,
}

impl Shards<'static> {
    /// One shard, run on this thread: what [`OnlineModel::step`] uses to
    /// learn rows a sharded step left held.
    pub fn inline() -> Self {
        Self {
            count: 1,
            run: &run_in_order,
        }
    }
}

/// Run each shard in turn, on this thread.
pub fn run_in_order(shards: &mut [MarginalShard<'_>]) {
    shards.iter_mut().for_each(MarginalShard::run);
}

/// What every shard of a flush reads: the held rows, the ring as it stood
/// when they began, and how the lags and the bins are laid out.
struct Job<'a> {
    p: usize,
    n_targets: usize,
    /// [`FeatureMomentLayout::Shared`]: each shard holds one block of feature
    /// moments, where it holds one per target otherwise.
    shared: bool,
    d: &'a Deferred,
    ring_x: Option<&'a std::collections::VecDeque<Vec<f64>>>,
    /// Under a window, the features' origins the lag moments are taken
    /// about, their low parts (none) and the targets' (`crate::LagOrigin`).
    origin: Option<(&'a [f64], &'a [f64], &'a [f64])>,
    /// Per lag, its place among the cross lags, `None` where it keeps none.
    cross_of: &'a [Option<usize>],
    /// The bins' edges and feature offsets, where a held row writes a cell.
    bins: Option<(&'a [Vec<f64>], &'a [usize])>,
    /// The bins' locations are Huber's: each cell is judged by its row's
    /// judge (`Deferred::judges`).
    huber: bool,
}

impl Job<'_> {
    /// The features of the row `src` names.
    fn row_x(&self, src: Src) -> &[f64] {
        match src {
            Src::Ring(i) => &self
                .ring_x
                .expect("a ring row is read only where there are lags")[i],
            Src::Row(r) => &self.d.xs[r * self.p..(r + 1) * self.p],
        }
    }
}

/// One part of a flush ([`Marginal::step_sharded`]): a range of features,
/// with every target's cells for them in every per-pair vector, stepped
/// through every held row in order by [`Self::run`].
pub struct MarginalShard<'a> {
    j: std::ops::Range<usize>,
    job: &'a Job<'a>,
    /// Per target, this range of its means, their low parts and its two
    /// co-moments.
    mx: Vec<&'a mut [f64]>,
    mx_lo: Vec<&'a mut [f64]>,
    sxx: Vec<&'a mut [f64]>,
    sxy: Vec<&'a mut [f64]>,
    /// Per target, this range of its runs, where a window keeps them.
    runs: Vec<&'a mut [f64]>,
    runs_start: Vec<&'a mut [u64]>,
    /// `[lag · T + t]` and `[cross lag · T + t]`: this range of each lagged
    /// moment.
    cxx: Vec<&'a mut [f64]>,
    cxy: Vec<&'a mut [f64]>,
    cyx: Vec<&'a mut [f64]>,
    /// Under a window, the features' lagged sides about the origin,
    /// `[lag·T + t]` as `cxx` (`crate::LagOrigin`); empty otherwise.
    bx: Vec<&'a mut [f64]>,
    /// Under a window, the features' sides now over the rows whose
    /// features `ℓ` back are in the ring (`[lag·T + t]`), and over those
    /// whose target `ℓ` back was present (`[cross lag·T + t]`).
    ax: Vec<&'a mut [f64]>,
    axy: Vec<&'a mut [f64]>,
    /// Per target, this range's cells in the bins.
    w: Vec<&'a mut [f64]>,
    mean: Vec<&'a mut [f64]>,
    m2: Vec<&'a mut [f64]>,
    mean_lo: Vec<&'a mut [f64]>,
    /// Per target, this range's cells' robust weights under `"huber"`.
    om: Vec<&'a mut [f64]>,
    /// Whether a cell was written.
    wrote: bool,
}

impl<'a> MarginalShard<'a> {
    fn new(j: std::ops::Range<usize>, job: &'a Job<'a>) -> Self {
        Self {
            j,
            job,
            mx: Vec::new(),
            mx_lo: Vec::new(),
            sxx: Vec::new(),
            sxy: Vec::new(),
            runs: Vec::new(),
            runs_start: Vec::new(),
            cxx: Vec::new(),
            cxy: Vec::new(),
            cyx: Vec::new(),
            bx: Vec::new(),
            ax: Vec::new(),
            axy: Vec::new(),
            w: Vec::new(),
            mean: Vec::new(),
            m2: Vec::new(),
            mean_lo: Vec::new(),
            om: Vec::new(),
            wrote: false,
        }
    }

    /// The features this shard steps.
    pub fn features(&self) -> std::ops::Range<usize> {
        self.j.clone()
    }

    /// Step this range's pairs through every held row, in order: per row,
    /// the lags against the means before it, then the bins, then the runs
    /// and the pair moments -- `step`'s order, so the same numbers.
    /// `"per_target"` runs one target at a time ([`Self::run_by_target`]).
    pub fn run(&mut self) {
        use crate::marglag::{Lagged, step_cross, step_xx, wait};
        let job = self.job;
        if !job.shared {
            self.run_by_target();
            return;
        }
        let d = job.d;
        let (p, n_targets, n_lags) = (job.p, job.n_targets, job.cross_of.len());
        let (j0, j1) = (self.j.start, self.j.end);
        let mut at = Vec::new();
        let mut dx = Vec::with_capacity(j1 - j0);
        for r in 0..d.n {
            let x = &d.xs[r * p + j0..r * p + j1];
            let mixes = &d.mixes[r * n_targets..(r + 1) * n_targets];
            if n_lags > 0 {
                // One block of feature moments: the feature's autocovariance
                // at each lag once, with the row's mix, and each present
                // target's cross terms with its own, as
                // `MarginalLags::update_shared` steps them.
                let backs = &d.backs[r * n_lags..(r + 1) * n_lags];
                let row = d.shared[r];
                for (li, (&back, &ci)) in backs.iter().zip(job.cross_of).enumerate() {
                    let Some(src) = back else {
                        // Nothing that far back yet: the moments age and wait.
                        if let Some((a, _)) = row {
                            wait(a, self.cxx[li]);
                        }
                        for (t, mix) in mixes.iter().enumerate() {
                            if let (Some(m), Some(ci)) = (*mix, ci) {
                                wait(m.a, self.cxy[ci * n_targets + t]);
                                wait(m.a, self.cyx[ci * n_targets + t]);
                            }
                        }
                        continue;
                    };
                    let x_lag = &job.row_x(src)[j0..j1];
                    if let Some((a, b)) = row {
                        let lagged = Lagged {
                            a,
                            k: a * b,
                            dy_now: 0.0,
                            dy_lag: None,
                            x,
                            x_lag,
                            mx: self.mx[0],
                            mx_lo: self.mx_lo[0],
                        };
                        step_xx(lagged, self.cxx[li]);
                    }
                    let Some(ci) = ci else {
                        continue;
                    };
                    for (t, mix) in mixes.iter().enumerate() {
                        let Some(m) = *mix else {
                            continue;
                        };
                        let lagged = Lagged {
                            a: m.a,
                            k: m.a * m.b,
                            dy_now: m.dy,
                            dy_lag: d.dy_lag[(r * n_targets + t) * n_lags + li],
                            x,
                            x_lag,
                            mx: self.mx[0],
                            mx_lo: self.mx_lo[0],
                        };
                        step_cross(
                            lagged,
                            self.cxy[ci * n_targets + t],
                            self.cyx[ci * n_targets + t],
                        );
                    }
                }
            }
            self.cells(r, &mut at);
            // One block of feature moments, and no runs: `"shared"` takes no
            // window.
            pair_kernel_shared(
                d.shared[r],
                mixes,
                x,
                self.mx[0],
                self.mx_lo[0],
                self.sxx[0],
                &mut self.sxy,
                &mut dx,
            );
        }
    }

    /// [`Self::run`] under `"per_target"`: the bins' cells row by row, then
    /// one target at a time through every held row, its lags, runs and pair
    /// moments in `step`'s order on each. A target's slice of the range then
    /// stays in cache through the batch, where row by row every target's
    /// slice passed through the cache once a row.
    /// The numbers are the same: a target's pairs read nothing that another
    /// target's pairs or the bins' cells write, so each pair still takes
    /// every row in order, and its lags still read its means before the row.
    fn run_by_target(&mut self) {
        use crate::marglag::{Lagged, step_all, step_side, step_xx, wait};
        let job = self.job;
        let d = job.d;
        let (p, n_targets, n_lags) = (job.p, job.n_targets, job.cross_of.len());
        let (j0, j1) = (self.j.start, self.j.end);
        let mut at = Vec::new();
        for r in 0..d.n {
            self.cells(r, &mut at);
        }
        for t in 0..n_targets {
            for r in 0..d.n {
                let Some(m) = d.mixes[r * n_targets + t] else {
                    continue;
                };
                let x = &d.xs[r * p + j0..r * p + j1];
                let backs = &d.backs[r * n_lags..(r + 1) * n_lags];
                // About the origin under a window (`crate::LagOrigin`): its
                // features, the target's deviation from its own, and `b`
                // on the product, where about the means it is `a·b`.
                let (mx, mx_lo, dy_now, k) = match job.origin {
                    Some((ox, lo, oy)) => {
                        let yt = d.ys[r * n_targets + t].expect("a mix is a present target");
                        (
                            &ox[j0..j1],
                            &lo[j0..j1],
                            crate::comp::dev(yt, oy[t], 0.0),
                            m.b,
                        )
                    }
                    None => (&*self.mx[t], &*self.mx_lo[t], m.dy, m.a * m.b),
                };
                for (li, (&back, &ci)) in backs.iter().zip(job.cross_of).enumerate() {
                    let xx = li * n_targets + t;
                    let Some(src) = back else {
                        // Nothing that far back yet: the moments age and
                        // wait.
                        if let Some(bx) = self.bx.get_mut(xx) {
                            wait(m.a, bx);
                        }
                        if let Some(ax) = self.ax.get_mut(xx) {
                            wait(m.a, ax);
                        }
                        if let Some(axy) = ci.and_then(|ci| self.axy.get_mut(ci * n_targets + t)) {
                            wait(m.a, axy);
                        }
                        wait(m.a, self.cxx[xx]);
                        if let Some(ci) = ci {
                            wait(m.a, self.cxy[ci * n_targets + t]);
                            wait(m.a, self.cyx[ci * n_targets + t]);
                        }
                        continue;
                    };
                    let lagged = Lagged {
                        a: m.a,
                        k,
                        dy_now,
                        dy_lag: d.dy_lag[(r * n_targets + t) * n_lags + li],
                        x,
                        x_lag: &job.row_x(src)[j0..j1],
                        mx,
                        mx_lo,
                    };
                    // The feature's lagged side about the origin, and its
                    // sides now over the matched rows.
                    if let Some(bx) = self.bx.get_mut(xx) {
                        step_side(m.a, m.b, lagged.x_lag, mx, bx);
                    }
                    if let Some(ax) = self.ax.get_mut(xx) {
                        step_side(m.a, m.b, x, mx, ax);
                    }
                    if let Some(axy) = ci.and_then(|ci| self.axy.get_mut(ci * n_targets + t)) {
                        if lagged.dy_lag.is_some() {
                            step_side(m.a, m.b, x, mx, axy);
                        } else {
                            wait(m.a, axy);
                        }
                    }
                    match ci {
                        Some(ci) => step_all(
                            lagged,
                            self.cxx[xx],
                            self.cxy[ci * n_targets + t],
                            self.cyx[ci * n_targets + t],
                        ),
                        None => step_xx(lagged, self.cxx[xx]),
                    }
                }
                if let (Some(row), Some(values)) = (m.runs_row, self.runs.get_mut(t)) {
                    crate::runs::track_slots(values, self.runs_start[t], x, row);
                }
                pair_kernel(m, x, self.mx[t], self.mx_lo[t], self.sxx[t], self.sxy[t]);
            }
        }
    }

    /// Held row `r`'s cells in the bins, where it writes any: each feature's
    /// bin once, then every present target's cell.
    fn cells(&mut self, r: usize, at: &mut Vec<usize>) {
        let job = self.job;
        let d = job.d;
        let (Some(u), Some((edges, off))) = (d.u[r], job.bins) else {
            return;
        };
        let (p, n_targets) = (job.p, job.n_targets);
        let (j0, j1) = (self.j.start, self.j.end);
        let x = &d.xs[r * p + j0..r * p + j1];
        crate::margbins::bin_offsets_in(edges, off, j0, x, at);
        for t in 0..n_targets {
            let Some(v) = d.ys[r * n_targets + t].filter(|v| v.is_finite()) else {
                continue;
            };
            self.wrote |= if job.huber {
                crate::margbins::update_cells_huber(
                    u,
                    v,
                    d.judges[r * n_targets + t],
                    at,
                    crate::margbins::HuberCells {
                        w: self.w[t],
                        om: self.om[t],
                        mean: self.mean[t],
                        m2: self.m2[t],
                        mean_lo: self.mean_lo[t],
                    },
                )
            } else {
                crate::margbins::update_cells(
                    u,
                    v,
                    at,
                    self.w[t],
                    self.mean[t],
                    self.m2[t],
                    self.mean_lo[t],
                )
            };
        }
    }
}

/// Deal `v`, laid out `[t · width + i]`, into shards: shard `k` takes
/// `v[t·width + at[k] .. t·width + at[k+1]]` of every block `t`, in block
/// order. `at` runs from 0 to `width`.
fn deal<'a, E>(
    v: &'a mut [E],
    width: usize,
    at: &[usize],
    mut take: impl FnMut(usize, &'a mut [E]),
) {
    debug_assert!(at.first() == Some(&0) && at.last() == Some(&width));
    if width == 0 {
        return;
    }
    for block in v.chunks_exact_mut(width) {
        let mut rest = block;
        for (k, c) in at.windows(2).enumerate() {
            let (piece, tail) = std::mem::take(&mut rest).split_at_mut(c[1] - c[0]);
            take(k, piece);
            rest = tail;
        }
    }
}

impl OnlineModel for Marginal {
    fn min_weight_kish(&self) -> bool {
        self.min_weight_kish
    }

    /// `Q_t` is kept whatever the floor, so the floor reads it from the
    /// first row, a loaded state's too.
    fn set_min_weight_kish(&mut self, on: bool) {
        self.min_weight_kish = on;
    }

    fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        if !self.min_weight_kish {
            return false;
        }
        out.extend((0..self.cfg.n_targets).map(|t| self.target_kish(t)));
        true
    }

    fn settle(&mut self, stamp: crate::Stamp) {
        self.settle_at(stamp);
    }

    fn settle_step(&mut self, d_clock: f64) {
        self.settle_for_step(d_clock);
    }

    fn hold_settle(&mut self) {
        self.settle_held = true;
    }

    fn read_copy_at(&self, stamp: crate::Stamp) -> Option<Self> {
        self.copy_read_at(stamp)
    }

    fn window_emptied(&self) -> bool {
        self.win.as_ref().is_some_and(|w| w.snaps.is_emptied())
    }

    fn read_key_at(&self, stamp: crate::Stamp) -> Option<crate::CutKey> {
        let win = self.win.as_ref()?;
        win.snaps
            .moves_at(stamp)
            .then(|| win.snaps.cut_key_at(stamp))
    }

    fn read_key_holds(&self, stamp: crate::Stamp, key: &crate::CutKey) -> bool {
        self.win
            .as_ref()
            .is_some_and(|win| win.snaps.moves_at(stamp) && win.snaps.cut_holds(stamp, key))
    }

    fn predict_settled_into(&self, _x: &[f64], _y: &[Option<f64>], _d: f64, out: &mut Step) {
        *out = Step {
            withheld: crate::Reason::None,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred: Vec::new(),
            n_eff: self.n_eff(),
            extra: None,
        };
    }

    fn stamp_next(&mut self, stamp: crate::Stamp) {
        if let Some(win) = self.win.as_mut() {
            win.snaps.stamp_next(stamp);
        }
        if let Some(place) = self.bins.as_mut().and_then(|b| b.place.as_mut()) {
            place.hand(stamp);
        }
        // The row about to be read: the window is cut at its stamp (PLAN
        // 688), so what is read of the model from here is the row's read.
        self.settle_at(stamp);
    }

    fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        let cap = self.span_held(0)?.1;
        let b = self.bins.as_deref_mut()?;
        b.warning.take().map(|bytes| (bytes, cap))
    }

    fn state_over_cap(&self) -> Option<(u64, u64)> {
        let cap = self.span_held(0)?.1;
        self.bins.as_deref()?.over.map(|bytes| (bytes, cap))
    }

    fn state_warned(&self) -> bool {
        self.bins.as_deref().is_some_and(|b| b.warned)
    }

    fn mark_state_warned(&mut self) {
        if self.span_held(0).is_some()
            && let Some(b) = self.bins.as_deref_mut()
        {
            b.warned = true;
        }
    }

    fn set_state_cap(&mut self, cap: Option<u64>) {
        if let Some(b) = self.bins.as_deref_mut() {
            b.state_cap = cap;
        }
    }

    fn held_state(&self) -> Option<(u64, u64)> {
        self.span_held(0)
    }

    fn state_row_bytes(&self) -> Option<u64> {
        let (now, _) = self.span_held(0)?;
        let (more, _) = self.span_held(1)?;
        Some(more.saturating_sub(now))
    }

    fn set_window_budget(&mut self, budget: Option<crate::WindowBudget>) {
        if let Some(win) = self.win.as_mut() {
            win.snaps.set_budget(budget);
        }
    }

    fn set_window_closed(&mut self, closed: crate::WindowClosed) {
        if let Some(win) = self.win.as_mut() {
            win.snaps.set_closed(closed);
        }
    }

    fn window_over_budget(&self) -> Option<(usize, crate::Cadence)> {
        self.win.as_ref().and_then(|win| win.snaps.over_budget())
    }

    /// The ring's shadow, its snapshots formed as the step forms them
    /// (docs/PLAN.md task 115 (d)).
    fn window_shadow(&self) -> Option<crate::WindowShadow> {
        let win = self.win.as_ref()?;
        Some(crate::WindowShadow::new(
            win.clock,
            &win.snaps,
            self.next_bytes(),
        ))
    }

    fn window_bytes(&self) -> u64 {
        self.win.as_ref().map_or(0, |w| w.snaps.bytes() as u64)
    }

    fn window_could_refuse(&self, rows: usize) -> bool {
        self.win
            .as_ref()
            .is_some_and(|win| win.snaps.could_refuse(rows, self.next_bytes()))
    }

    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        // Rows held for a sharded flush were learned first: this row
        // follows them (`Marginal::step_sharded`).
        if self.defer.n > 0 {
            self.flush(&Shards::inline());
        }
        // A value that is not usable, by the rule every model keeps
        // (`OnlineModel`): a feature that is not a number reached every
        // pair through the zero-weight update's `0 · d`, and a target that
        // is not one reached its own moments (docs/PLAN.md task 183). A row
        // of weight 0 takes no ring slot and no bin warm-up row, so neither
        // does a refused row.
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            *out = refused;
            return;
        }
        // Under a span of the clock for the bins, a row that would take the
        // rows held past the cap is not learned, nor any after it, and the
        // state is left as it was.
        let Some(now) = self.span_row(d_clock, weight) else {
            *out = self.refused_over_cap(d_clock);
            return;
        };
        // The window cut at this row's stamp (PLAN 688), unless the stream
        // has brought it there.
        // `step_into` read the sizes before the cut: where it moved, the
        // report, and the floor that reads it, take those of the rows left.
        if !std::mem::take(&mut self.settle_held) && self.settle_for_step(d_clock) {
            self.target_kish_into(&mut out.target_kish);
        }
        // `predict`'s answer, read before the row: no slots, and the weight.
        out.pred.clear();
        out.n_eff = self.n_eff();
        out.extra = None;
        let lam = self.cfg.decay.factor(d_clock);
        self.offer_snapshot(d_clock, lam);
        let late = self.absorb_late(x, y, lam, weight);
        if self.lag.is_some() {
            self.learn_lags(x, y, lam, weight);
        }
        if self.bins.is_some() {
            self.feed_bins(x, y, lam, weight, now);
            self.note_held();
        }
        self.learn(x, y, lam, weight);
        if late {
            // The runs count the rows learned, which a window no longer
            // holds in order ([`crate::EwCov`]'s `forget_runs` says why).
            self.x_runs.forget();
            self.y_runs.forget();
        }
        // The ring holds rows that *taught* something, so a later row can be
        // `l` of them back. A zero-weight row aged the moments above and is
        // deliberately not pushed.
        //
        // The cheap test is on the outside: `x.iter().all(...)` walks every
        // feature, and a stream with no lags must not pay for a ring it does
        // not have.
        if let Some(lag) = self.lag.as_mut()
            && weight > 0.0
            && weight.is_finite()
            && x.iter().all(|v| v.is_finite())
        {
            lag.push(x, y);
        }
    }

    /// No prediction slots: the step reports `n_eff` and nothing else --
    /// under a `window`, the weight inside it, which is what the pairs are
    /// gated on. This reported `w_sum`, the whole history, so a windowed
    /// `marginal` emitted a count that rose for the life of the stream beside
    /// pairs read from the window (review 2026-09-12, S17).
    fn predict(&self, _x: &[f64], d_clock: f64) -> Step {
        // The weight inside the window at the row's stamp (PLAN 688).
        let n_eff = match self.next_stamp(d_clock) {
            Some(now) => self.n_eff_at(now),
            None => self.n_eff(),
        };
        Step {
            withheld: crate::Reason::None,
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred: Vec::new(),
            n_eff,
            extra: None,
        }
    }

    /// A session change or a clock gap beyond `gap_cap` means the next
    /// row is not one learned row after the last one, so the ring cannot say
    /// what `l` rows ago was. The moments stay; only the ring empties.
    ///
    /// The bin warm-up hold stays too, and so does the histogram. Nothing in
    /// either depends on rows being adjacent: a gap does not make the values
    /// a feature took any less representative of the values it takes.
    fn clear_lags(&mut self) {
        // Rows held for a sharded flush may still read the ring as it
        // stands: only the ring those rows will leave empties.
        if self.defer.n > 0 {
            self.defer.ring.clear();
            return;
        }
        if let Some(lag) = self.lag.as_mut() {
            lag.clear();
        }
    }

    fn state(&self) -> State {
        // Loud in every build: `defer` is not in the state, so a state read
        // over held rows could never learn them (review 2026-09-26, A3).
        assert_eq!(
            self.defer.n, 0,
            "marginal: rows held for a sharded flush are flushed before the state is read"
        );
        State::new(crate::ModelState::Marginal(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        crate::check_schema(s)?;
        match &s.model {
            crate::ModelState::Marginal(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("marginal", m.cfg.validate())?;
                let (p, t) = (m.cfg.n_features, m.cfg.n_targets);
                // Every per-pair vector at `p·t`, every per-target one at
                // `t`, and the boxed parts exactly as the cfg asks (review
                // 2026-09-18, B3).
                let lag_ok = match &m.lag {
                    Some(l) => {
                        l.has_shape(p, t, &m.cfg.lags, m.cfg.cross_lags.as_deref())
                            && l.is_shared() == m.cfg.shared()
                    }
                    None => m.cfg.lags.is_empty(),
                };
                // The histogram's statistic is the cfg's, its scales with it.
                let bins_ok = match (&m.bins, &m.cfg.bins) {
                    (Some(b), Some(c)) => {
                        b.has_shape(p, t)
                            && b.hist.as_ref().is_none_or(|h| {
                                h.stat() == c.stat
                                    && h.mad_anchor()
                                        == (c.mad_anchor
                                            && matches!(c.stat, crate::BinStat::Huber { .. }))
                            })
                            // With the edges fixed, rows are held only for a
                            // refit still waiting, and fewer than its count.
                            && (b.hist.is_none()
                                || b.held.is_empty()
                                || (b.refit_open(c)
                                    && (c.refit_clock.is_some()
                                        || b.held.len() < c.refit_rows as usize)))
                            // A place on the clock exactly under a span, and
                            // a first stamp only beside rows learned.
                            && b.place.is_some() == c.spans()
                            && (c.spans() || (b.first.is_none() && b.over.is_none() && !b.warned))
                    }
                    (None, None) => true,
                    _ => false,
                };
                // Every snapshot at the same widths, its lag moments those of
                // the lags the model keeps: a narrower one indexed out of
                // bounds when a pair was read (B3).
                let fx = m.cfg.feature_len();
                let snaps_ok = m.win.as_ref().is_none_or(|w| {
                    w.snaps.iter().all(|s| {
                        [&s.wt, &s.qt, &s.my, &s.syy].iter().all(|v| v.len() == t)
                            && (s.qt_lo.is_empty() || s.qt_lo.len() == t)
                            && s.qt_lo.iter().all(|v| v.is_finite())
                            // A low part only beside a live one (PLAN 778).
                            && (s.qt_lo.is_empty() || !m.qt_lo.is_empty())
                            && s.rows.as_ref().is_none_or(|r| r.len() == t)
                            && [&s.mx, &s.sxx].iter().all(|v| v.len() == fx)
                            && s.sxy.len() == p * t
                            && match (&s.lag, &m.lag) {
                                (Some(sl), Some(l)) => sl.matches(l),
                                (Some(_), None) => false,
                                (None, _) => true,
                            }
                    })
                });
                // The means' low parts and each target's learned rows too,
                // which a state written before them lacked and a repair
                // sized at zero (docs/PLAN.md task 198).
                if [&m.wt, &m.qt, &m.my, &m.syy, &m.my_lo]
                    .iter()
                    .any(|v| v.len() != t)
                    || !(m.qt_lo.is_empty() || m.qt_lo.len() == t)
                    || m.qt_lo.iter().any(|v| !v.is_finite())
                    || [&m.mx, &m.sxx, &m.mx_lo].iter().any(|v| v.len() != fx)
                    || m.rows_t.len() != t
                    || m.sxy.len() != p * t
                    || m.cfg.min_weight.len() != t
                    || !lag_ok
                    || !bins_ok
                    || !snaps_ok
                    || m.win.is_some() != m.cfg.window.is_some()
                    // The runs, a window's alone (review 2026-11-23, MARG-2).
                    || m.x_runs.is_off() != m.cfg.window.is_none()
                    || m.y_runs.is_off() != m.cfg.window.is_none()
                    || !m.x_runs.fits(p * t)
                    || !m.y_runs.fits(t)
                {
                    return Err(crate::model::damaged(
                        "marginal",
                        "its saved values have the wrong shape",
                    ));
                }
                // A build of schema 64 or earlier anchored each bin scale's
                // sketch at its first deviation: they keep that rule, and a
                // histogram the warm-up still waits for is built so.
                // The held deviations' trees are not state.
                // The deviations held are reserved for the refit's count,
                // as the live hold was.
                if let (Some(h), Some(c)) = (
                    m.bins.as_mut().and_then(|b| b.hist.as_mut()),
                    m.cfg.bins.as_ref(),
                ) {
                    h.reserve_held(c.refit_rows as usize);
                }
                // Marked only where it acts: a Huber histogram still to
                // be built whose sketches are anchored or whose refit
                // waits, so every other state converts to the bytes this
                // build writes.
                if s.schema_version <= crate::stats::LAST_FIRST_VALUE_ANCHOR_SCHEMA
                    && let (Some(b), Some(c)) = (m.bins.as_mut(), m.cfg.bins.as_ref())
                {
                    match b.hist.as_mut() {
                        Some(h) => h.keep_first_value_anchor(),
                        None => {
                            b.before_65 = matches!(c.stat, crate::BinStat::Huber { .. })
                                && (c.mad_anchor || b.refit_open(c));
                        }
                    }
                }
                // A state of schema 65 or 66 saved past its freeze carried
                // the mark, cleared here at the load (task 340); no release
                // carried either schema, so such a state is refused by its
                // number and the clearing went with task 791. A released
                // build clears the mark at the freeze and never writes it
                // past one.
                // A windowed state saved before the lag moments kept their
                // sides over the matched rows starts them here, at 0
                // ([`crate::LagOrigin`]; review 2026-11-23, MARG-1), marked
                // as covering only the rows since: its window reads them
                // once its boundary is a snapshot taken after the load, and
                // without them until then, as it did (review 584, M7-3).
                if let Some(l) = m.lag.as_mut() {
                    l.start_matching();
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "marginal",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        self.cfg.n_targets
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }

    /// Zero: the model predicts nothing per row. Its outputs are read from
    /// the state with [`Marginal::pair`].
    fn n_outputs(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests;

mod settle;

#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod refit_tests;
#[cfg(test)]
mod span_tests;

#[cfg(test)]
mod bb_tests;

#[cfg(test)]
mod bb_window_tests;

#[cfg(test)]
mod bb_merge_tests;

#[cfg(test)]
#[path = "marginal/bytes_tests.rs"]
mod bytes_tests;
