//! Class-conditional Gaussian classifier on exponentially weighted class
//! moments (docs/ENHANCEMENTS.md E39; docs/PLAN.md task 27). One
//! [`EwCov`] accumulator per class holds the EW mean and centered co-moments
//! of the rows labelled with it, and a row is scored — before it is learned —
//! by the posterior of every class under the density its rows predict for the
//! next one, a multivariate t that is the Gaussian at those moments once they
//! hold many rows ([`predictive`]), in one of three covariance shapes: `full` (quadratic discriminant analysis),
//! `shared` (linear discriminant analysis, the classes pooled) or `diagonal`
//! (Gaussian naive Bayes).
//!
//! ```text
//! class c     μ_c, C_c = EW mean and centered co-moments of the rows labelled c
//!             n_c = their EW weight,  π_c = n_c / Σ_c' n_c'
//! ridge       r_c = precision_prior · s_c    (s_c: the class's decaying prior scale)
//! rows        n̂_c = n_c² / Σ w²,  N the same over every class's rows (Kish)
//! share       π̃_c = (N π_c + 1/C) / (N + 1)
//! full        M_c = C_c + r_c I
//! shared      M   = Σ_c π_c (C_c + r_c I)    (one factorization scores every class)
//! diagonal    M_c = diag(v_ci + r_c),  v_ci = C_c[i, i]
//! prior       δ = N / max(N − Σ_c π_c N/n̂_c, 1),   M_P = Σ_c π_c (δ C_c + r_c I)
//!             full/diag: h = k + 1 (ν₀ = 2k + 2),  P = (N M_P + h diag M_P) / (N + h)
//!             shared:    h_t = k + 2 (ν₀ = k + 2), P_t = (N M + h_t diag M) / (N + h_t)
//!             τ_c = e^u at  n̂_c t_c e^−u − (n̂_c − 1) − 3u = 0,
//!             t_c = mean_i v_ci / Σ_c' π_c' v_c'i
//! density     full      ν = n̂_c + k + 2,             S_c = (n̂_c M_c + h τ_c P)/ν · (1 + 1/n̂_c)
//!             shared    ν = max(N − Σ_c π_c N/n̂_c, 0) + 3,  S_c = (N + h_t) P_t/ν · (1 + 1/n̂_c)
//!             diagonal  `full` at k = 1 (h = 2, ν = n̂_c + 3), a feature at a time
//! score       ℓ_c = ln π̃_c + ln t_ν(x; μ_c, S_c)         n_c > 0
//!             p_c = π̃_c exactly                          n_c = 0
//! outputs     p_c = softmax(ℓ)_c,   class = argmax_c p_c    (first maximum wins)
//! learn       C_y ← update(x, lam, w);  every other class decays by lam
//!             n_eff ← lam · n_eff + w    on every accepted row, labelled or not
//!             lam = 0.5^(d / half_life)
//! ```
//!
//! Every output is read *before* the row is learned, so `class` and the
//! posteriors are out of sample (CLAUDE.md rule 2), and `n_eff` is the EW
//! weight before the row and before its own decay (rule 8), counting
//! unlabelled rows as `ewridge` counts rows without a target: they advance
//! the clock and the feature history, so `min_weight` means the same number
//! of rows here as everywhere else. The class weights `n_c` count only the
//! labelled rows and are what the priors `π_c` are read from; a class no row
//! has carried yet has its share alone, a part `1/C` of one row's, and until
//! some row has, every output is null.
//!
//! Under `reg_param` or `var_smoothing`, scikit-learn's estimators, the score
//! is its plug-in Gaussian, `ℓ_c = ln π_c − ½ ln det M_c − ½ (x − μ_c)ᵀ M_c⁻¹
//! (x − μ_c)`, and a class not yet seen has posterior zero.
//!
//! Under the `diagonal` shape a class keeps its variances alone
//! ([`EwCovDiag`]), `O(k)` a row and held where a whole matrix is `O(k²)`:
//! the score reads no covariance, and each variance's step reads no other
//! entry, so every number is the one a class keeping its whole matrix gave,
//! to the bit.
//!
//! The precision prior is required: a class's centered co-moments start at
//! zero and stay singular until `k` independent rows have been seen, so
//! there is nothing to invert without it. As in `ew_cov`, its scale `s_c`
//! decays with the class's own co-moments, so the prior fades as the class
//! accumulates data and a class seen once is still scorable. The `shared`
//! shape pools the ridges with the co-moments, `Σ_c π_c r_c`, so it is the
//! same regularization the `full` shape would apply, averaged.

use serde::ser::SerializeStruct;
use serde::{Deserialize, Serialize, Serializer};

use crate::clock::Decay;
use crate::ewcov::{EwCov, EwCovDiag};
use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::solve::{CholWork, FactorWork, QuadWork, SpdFactor};

/// The shape of the class covariance matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Covariance {
    /// One full matrix per class: quadratic discriminant analysis.
    #[default]
    Full,
    /// One matrix pooled over the classes by their priors: linear
    /// discriminant analysis. The decision boundaries are hyperplanes.
    /// `"tied"`, scikit-learn's `GaussianMixture` word (task 244, P-2).
    #[serde(rename = "tied")]
    Shared,
    /// Per-class variances only, the features taken as conditionally
    /// independent: Gaussian naive Bayes. `"diag"`, scikit-learn's word.
    #[serde(rename = "diag")]
    Diagonal,
}

impl Covariance {
    pub fn name(self) -> &'static str {
        match self {
            Covariance::Full => "full",
            Covariance::Shared => "tied",
            Covariance::Diagonal => "diag",
        }
    }

    /// `s` as a shape, or a refusal naming the parameter and its words, as
    /// every word parameter's refusal does (task 244, P-4): it once named
    /// the model, and `hmm`'s named `ew_class` (review 2026-10-06, task
    /// 190's find, folded into task 193).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "full" => Ok(Covariance::Full),
            "tied" => Ok(Covariance::Shared),
            "diag" => Ok(Covariance::Diagonal),
            other => Err(format!(
                "covariance_type must be \"full\", \"tied\" or \"diag\", but it is {other:?}. \
                 Use one of those words."
            )),
        }
    }
}

/// Optional fixed priors and non-fading regularizers for [`EwClass`].
///
/// Kept beside [`EwClassCfg`] on [`EwClass`] (serialized as one trailing field
/// when any option is set) so existing configurations and saved states remain
/// unchanged byte for byte.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EwClassOpts {
    /// Fixed class priors aligned with the class indices (`0..n_classes`),
    /// each finite and `> 0`, summing to `1`. When absent, empirical priors
    /// `n_c / sum n` are used.
    #[serde(default)]
    pub priors: Option<Vec<f64>>,
    /// Non-fading covariance regularizer in `[0, 1]`: `M_c = (1 - r) * S_c + r * I`
    /// (matching scikit-learn's `QuadraticDiscriminantAnalysis(reg_param=...)`).
    #[serde(default)]
    pub reg_param: Option<f64>,
    /// Non-fading variance floor for `Covariance::Diagonal`: adds
    /// `var_smoothing * max_i total_var_i` to each class variance (matching
    /// scikit-learn's `GaussianNB(var_smoothing=...)`).
    #[serde(default)]
    pub var_smoothing: Option<f64>,
    /// A discrete naive Bayes likelihood in place of the Gaussian
    /// ([`NaiveBayes`], PLAN 808). Absent for the Gaussian, and then not
    /// written, so a state without it keeps its bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub naive_bayes: Option<NaiveBayes>,
}

impl EwClassOpts {
    pub fn is_empty(&self) -> bool {
        self.priors.is_none()
            && self.reg_param.is_none()
            && self.var_smoothing.is_none()
            && self.naive_bayes.is_none()
    }
}

/// Configuration for [`EwClass`].
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct EwClassCfg {
    pub n_features: usize,
    /// Number of classes, `>= 2`; a label is an index below it.
    pub n_classes: usize,
    pub decay: Decay,
    /// Outputs are null while `n_eff < min_weight`.
    pub min_weight: f64,
    pub covariance: Covariance,
    /// Ridge on every class covariance, finite and `> 0` (or `>= 0` when
    /// `reg_param` or `var_smoothing` is set); decays as the class accumulates
    /// data (see the [module docs](self)).
    pub precision_prior: f64,
    /// Clock units of history each class's moments are computed from, with a
    /// **hard** cutoff (docs/PLAN.md §13). Inside the window the weights are
    /// still exponential.
    ///
    /// **This one costs.** Pure decay leaves a class's covariance unchanged,
    /// which is what lets the `full` shape cache its factor between rows; a
    /// window's truncated covariance moves every row, because the factor
    /// `lam^(t-u)` does, so the cache is stale every row and the shape pays
    /// one `O(k^3)` factorization per class per row. `"diagonal"` and
    /// `"shared"` do not factorize per class and are unaffected.
    ///
    /// Written even when absent (as nil), as `window_every` is; the row cap
    /// skips when absent ([`EwClassCfg`]'s `Serialize`).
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
    /// Skipped when absent and nothing follows it; written as nil when
    /// `shrinkage` follows it ([`EwClassCfg`]'s `Serialize`).
    #[serde(default)]
    pub max_rows_between_snapshots: Option<usize>,
    /// Shrink each class's covariance toward a target before it is used,
    /// `(1 − s) C_c + s T_c`, with the class's own intensity under
    /// Ledoit and Wolf's or OAS ([`crate::Shrinkage`]); `tied` pools the
    /// shrunk class matrices by the priors. The ridge `precision_prior`
    /// is added after, as without shrinkage. Refused under `diag`. Absent
    /// for none, every output and state byte as without it. Skipped when
    /// absent.
    #[serde(default)]
    pub shrinkage: Option<crate::Shrinkage>,
}

impl Serialize for EwClassCfg {
    /// The derived layout, except at the tail: the row cap and the
    /// shrinkage each skip when absent, and the row cap is written as nil
    /// when the shrinkage follows it (`crate::EwCovCfg`'s `Serialize` says
    /// why it is kept). Without shrinkage the bytes are the ones the derive
    /// wrote before it.
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        #[serde(rename = "EwClassCfg")]
        struct Out<'a> {
            n_features: usize,
            n_classes: usize,
            decay: &'a Decay,
            min_weight: f64,
            covariance: Covariance,
            precision_prior: f64,
            window: Option<f64>,
            window_every: Option<f64>,
            #[serde(skip_serializing_if = "Option::is_none")]
            max_rows_between_snapshots: Option<Option<usize>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            shrinkage: Option<&'a crate::Shrinkage>,
        }
        let EwClassCfg {
            n_features,
            n_classes,
            decay,
            min_weight,
            covariance,
            precision_prior,
            window,
            window_every,
            max_rows_between_snapshots,
            shrinkage,
        } = self;
        Out {
            n_features: *n_features,
            n_classes: *n_classes,
            decay,
            min_weight: *min_weight,
            covariance: *covariance,
            precision_prior: *precision_prior,
            window: *window,
            window_every: *window_every,
            max_rows_between_snapshots: (max_rows_between_snapshots.is_some()
                || shrinkage.is_some())
            .then_some(*max_rows_between_snapshots),
            shrinkage: shrinkage.as_ref(),
        }
        .serialize(ser)
    }
}

impl EwClassCfg {
    pub fn validate(&self) -> Result<(), String> {
        self.validate_with_opts(None)
    }

    pub fn validate_with_opts(&self, opts: Option<&EwClassOpts>) -> Result<(), String> {
        // The decay first: every model checks it in its own `new`, where only
        // the bank's spec did (review 2026-10-05, CF5).
        let mut no = crate::Refusals::new();
        no.take(self.decay.check().map_err(|e| format!("ew_class: {e}")));
        if self.n_features == 0 {
            no.refuse(
                "ew_class: the model needs at least one feature, but it has none. Name at least \
                 one column in features.",
            );
        }
        if self.n_classes < 2 {
            no.refuse(format!(
                "ew_class: the model needs at least 2 classes, but it has {}. List 2 or more \
                 classes in classes.",
                self.n_classes
            ));
        }
        let reg_param = opts.and_then(|o| o.reg_param);
        let var_smoothing = opts.and_then(|o| o.var_smoothing);
        let priors = opts.and_then(|o| o.priors.as_deref());
        // Under a discrete likelihood, its own check names the Gaussian's
        // regularizers it refuses ([`NaiveBayes`]).
        let nb = opts.is_some_and(|o| o.naive_bayes.is_some());
        let has_reg = reg_param.is_some() || var_smoothing.is_some();
        if let Some((nb, o)) = opts.and_then(|o| Some((o.naive_bayes.as_ref()?, o))) {
            // The discrete likelihoods' own checks, the ridge's among them.
            nb.check(self, o, &mut no);
        } else if has_reg {
            if !(self.precision_prior.is_finite() && self.precision_prior >= 0.0) {
                no.refuse(format!(
                    "ew_class: precision_prior must be finite and at least 0 when reg_param or \
                     var_smoothing is set, but it is {}. Set precision_prior to 0 or a positive \
                     ridge.",
                    self.precision_prior
                ));
            }
        } else if !(self.precision_prior.is_finite() && self.precision_prior > 0.0) {
            no.refuse(format!(
                "ew_class: precision_prior must be finite and above 0, but it is {}. Set \
                 precision_prior to the positive ridge each class's covariance starts with.",
                self.precision_prior
            ));
        }
        if let Some(r) = reg_param
            && !nb
            && !(r.is_finite() && (0.0..=1.0).contains(&r))
        {
            no.refuse(format!(
                "ew_class: reg_param must be finite and between 0 and 1, but it is {r}. Set \
                 reg_param to a fraction in [0, 1], such as 0.1."
            ));
        }
        if let Some(v) = var_smoothing.filter(|_| !nb) {
            if !(v.is_finite() && v >= 0.0) {
                no.refuse(format!(
                    "ew_class: var_smoothing must be finite and at least 0, but it is {v}. Set \
                     var_smoothing to a non-negative fraction such as 1e-9."
                ));
            }
            if self.covariance != Covariance::Diagonal {
                no.refuse(format!(
                    "ew_class: var_smoothing applies only under covariance_type=\"diag\", but \
                     covariance_type is {:?}. Set covariance_type=\"diag\", or leave \
                     var_smoothing out.",
                    self.covariance.name()
                ));
            }
            if reg_param.is_some() {
                no.refuse(
                    "ew_class: var_smoothing and reg_param cannot both be set: each sets a \
                     different non-fading diagonal regularizer. Leave one of them out.",
                );
            }
        }
        if let Some(ps) = priors {
            if ps.len() != self.n_classes {
                no.refuse(format!(
                    "ew_class: priors must list one probability per class ({}), but it lists {}. \
                     Give one positive probability per class, summing to 1.",
                    self.n_classes,
                    ps.len()
                ));
            } else if ps.iter().any(|p| !(p.is_finite() && *p > 0.0)) {
                no.refuse(
                    "ew_class: priors must each be finite and above 0. Set every class prior to a \
                     positive probability summing to 1.",
                );
            } else {
                let sum: f64 = ps.iter().sum();
                if (sum - 1.0).abs() > 1e-6 {
                    no.refuse(format!(
                        "ew_class: priors must sum to 1, but they sum to {sum}. Set priors so \
                         their sum is 1."
                    ));
                }
            }
        }
        no.take(crate::model::check_min_weight("ew_class", self.min_weight));
        no.take(crate::window::check_cadence(
            "ew_class",
            self.window,
            self.window_every,
            self.max_rows_between_snapshots,
        ));
        if let Some(sh) = self.shrinkage.as_ref().filter(|_| !nb) {
            no.take(sh.validate("ew_class", self.n_features));
            if reg_param.is_some() {
                no.refuse(
                    "ew_class: shrinkage and reg_param cannot both be set: each regularizes the \
                     same class covariance, so the two would compound. Leave one of them out.",
                );
            }
            if matches!(self.covariance, Covariance::Diagonal) {
                no.refuse(
                    "ew_class: shrinkage needs covariance_type \"full\" or \"tied\", but it is \
                     \"diag\": a diagonal class keeps its variances alone, which is no matrix \
                     to shrink. Use covariance_type \"full\" or \"tied\", or leave out \
                     shrinkage.",
                );
            }
            if self.window.is_some() && sh.needs_fourth() {
                no.refuse(
                    "ew_class: window_size and shrinkage \"ledoit_wolf\" cannot both be set \
                     yet: the window does not cut the rows' fourth moments the intensity reads. \
                     Use shrinkage \"oas\" or a fixed intensity under a window, or leave out \
                     window_size.",
                );
            }
        }
        no.finish()
    }
}

/// The Cholesky factor of one class's `C_c + r_c I` for the `full` shape,
/// kept between rows. A class that did not learn the row has the same
/// matrix bit for bit -- [`EwCov::decay`] moves neither the co-moments nor
/// the precision scale -- so its factor is reused and only the class the row
/// belongs to is refactorized: one O(k³) factorization per learned row
/// instead of one per class. `Failed` is kept
/// too, so a matrix no jitter could factorize is not retried on every row.
#[derive(Debug, Clone)]
enum Cached {
    Stale,
    Failed,
    Ready(SpdFactor),
}

/// Per-class [`Cached`] factors. Derived state: a pure function of the
/// class accumulators, so it is neither serialized (rebuilt on demand after
/// a load) nor compared.
///
/// Beside them, the factors the learned rows dropped, written over by the
/// next factorization with faer's scratch ([`FactorWork`]; task 298: a
/// factor's matrix and its scratch were made for each learned row and
/// dropped by the next that class learned). A factor is
/// [`SpdFactor::of`]'s, to the bit. The working space is shown by no
/// `Debug` (a state's digest reads the model's), and a copy holds its own,
/// empty.
#[derive(Clone, Default)]
struct Factors {
    slots: Vec<Cached>,
    work: FactorWork,
    logs: Vec<DiagLog>,
    add: Vec<f64>,
}

/// A diagonal class's `Σ ln(v_i + r)` as of the state it was read at: a
/// class's variances and its ridge move only when it learns a row (a decay
/// leaves both), so the sum is kept under the learned-row count and the
/// ridge's bits. Derived state, as the factors are.
#[derive(Clone, Default)]
struct DiagLog {
    key: Option<(u64, u64)>,
    sum: f64,
}

/// The factors, as `derive(Debug)` wrote the cache when it held them alone:
/// the working space is not shown.
impl std::fmt::Debug for Factors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Factors").field(&self.slots).finish()
    }
}

impl PartialEq for Factors {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Factors {
    /// The factor for class `c`, computing and keeping it when stale, of
    /// `C + ridge·I` for `C` the packed triangle `packed`
    /// ([`crate::LowerTriangle::packed`]), with no square laid out.
    fn get(
        &mut self,
        c: usize,
        n_classes: usize,
        packed: &[f64],
        ridge: f64,
        k: usize,
    ) -> Option<&SpdFactor> {
        if self.slots.len() != n_classes {
            self.slots = vec![Cached::Stale; n_classes];
        }
        if matches!(self.slots[c], Cached::Stale) {
            self.slots[c] = match self.work.factor_ridged(packed, ridge, k) {
                Some(f) => Cached::Ready(f),
                None => Cached::Failed,
            };
        }
        match &self.slots[c] {
            Cached::Ready(f) => Some(f),
            _ => None,
        }
    }

    /// The factor for class `c` of `(1 - reg) * C + (reg + ridge) * I`.
    fn get_shrunk(
        &mut self,
        c: usize,
        n_classes: usize,
        packed: &[f64],
        reg: f64,
        ridge: f64,
        k: usize,
    ) -> Option<&SpdFactor> {
        if self.slots.len() != n_classes {
            self.slots = vec![Cached::Stale; n_classes];
        }
        if matches!(self.slots[c], Cached::Stale) {
            self.add.clear();
            self.add.resize(k, reg + ridge);
            self.slots[c] = match self.work.factor_shrunk(packed, 1.0 - reg, &self.add, k) {
                Some(f) => Cached::Ready(f),
                None => Cached::Failed,
            };
        }
        match &self.slots[c] {
            Cached::Ready(f) => Some(f),
            _ => None,
        }
    }

    /// The factor for class `c` if it is ready; `None` when stale or failed,
    /// without computing anything.
    fn peek(&self, c: usize) -> Option<&SpdFactor> {
        match self.slots.get(c) {
            Some(Cached::Ready(f)) => Some(f),
            _ => None,
        }
    }

    /// Whether class `c`'s factor is made, or failed, and kept: [`Self::get`]
    /// then reads no matrix.
    fn settled(&self, c: usize, n_classes: usize) -> bool {
        self.slots.len() == n_classes && !matches!(self.slots[c], Cached::Stale)
    }

    /// Class `c`'s factor is stale; a ready one is kept to be written
    /// over, so no more are kept than there are classes.
    fn invalidate(&mut self, c: usize) {
        if let Some(slot) = self.slots.get_mut(c)
            && let Cached::Ready(f) = std::mem::replace(slot, Cached::Stale)
        {
            self.work.give(f);
        }
    }

    /// Every class's factor at once: what a `window` needs, since its
    /// truncated covariance moves on every row.
    fn invalidate_all(&mut self) {
        for c in 0..self.slots.len() {
            self.invalidate(c);
        }
        self.logs.iter_mut().for_each(|l| l.key = None);
    }

    /// `Σ ln(v_i + ridge)` over class `c`'s variances, kept until the class
    /// learns another row.
    fn diag_log_det(
        &mut self,
        c: usize,
        n_classes: usize,
        cov: &EwCovDiag,
        ridge: f64,
        k: usize,
    ) -> f64 {
        if self.logs.len() != n_classes {
            self.logs = vec![DiagLog::default(); n_classes];
        }
        let slot = &mut self.logs[c];
        let key = (cov.rows_learned(), ridge.to_bits());
        if slot.key != Some(key) {
            let mut log_det = 0.0;
            for i in 0..k {
                log_det += (cov.var(i) + ridge).ln();
            }
            slot.sum = log_det;
            slot.key = Some(key);
        }
        slot.sum
    }
}

// How many classes this thread has read through the jitter ladder: its first
// rung gives the bits of the plain read, so the count is what tells them
// apart.
#[cfg(test)]
thread_local! {
    static JITTERED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

// How many classes this thread has pooled through their fourth moments'
// scales: where no class has scales the plain sum gives the same bits, so only
// the count tells which way was taken.
#[cfg(test)]
thread_local! {
    static SCALED_POOLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

// How many class matrices this thread has shrunk: a factor kept from an
// earlier row needs none, which only the count tells.
#[cfg(test)]
thread_local! {
    static SHRUNK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The buffers a row's scores are formed in, kept between rows: the class
/// weights, the class scores, the row's deviations, faer's scratch for a
/// class factorized without a kept cache and the quadratic form's column. Scratch, not state:
/// each is written in full before it is read, so it is neither serialized
/// nor compared. Formed afresh, they were 13 allocations of a row's 15 at
/// three classes and twenty features.
#[derive(Debug, Clone, Default)]
struct ScoreWork {
    weights: Vec<f64>,
    ell: Vec<f64>,
    delta: Vec<f64>,
    chol: CholWork,
    quad: QuadWork,
    view: crate::window::Kept<View>,
    shared: crate::window::Kept<SharedWork>,
    shrunk_add: Vec<f64>,
    shrunk_factor: crate::window::Kept<FactorWork>,
    /// A class's shrunk co-moments, packed, and the fourth moments' step's
    /// deviations and `C u`, under shrinkage.
    shrunk: Vec<f64>,
    dev: Vec<f64>,
    cu: Vec<f64>,
    /// A discrete likelihood's row as its classes learn it, and the
    /// complement's class sums ([`naive_bayes`]); under the predictive
    /// densities, the classes' sizes.
    nb_x: Vec<f64>,
    nb_sums: Vec<f64>,
}

/// The `shared` shape's buffers, kept between rows as [`ScoreWork`]'s
/// others are: the pooled matrix, the classes it is pooled over, their
/// deviations and quadratic forms, and the factorization's working space.
/// Formed afresh, with the factor and its forms, they were all 7 of a
/// `shared` row's allocations at two classes and four features. Each is
/// written in full before it is read.
#[derive(Default)]
struct SharedWork {
    m: Vec<f64>,
    seen: Vec<usize>,
    deltas: Vec<f64>,
    forms: Vec<f64>,
    factor: FactorWork,
}

impl PartialEq for ScoreWork {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Class-conditional Gaussian classifier; see the [module docs](self).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct EwClass {
    cfg: EwClassCfg,
    /// One accumulator per class, in label order, under `full` and `tied`;
    /// empty under `diagonal`, whose classes are [`Self::diag_classes`].
    classes: Vec<EwCov>,
    /// EW weight of every accepted row, labelled or not.
    n_eff: f64,
    /// Rows whose covariance could not be factorized even with jitter; the
    /// row's outputs are null.
    pub solve_failures: u64,
    /// One accumulator per class under `diagonal`, its variances alone;
    /// empty under the other shapes. Empty in a state saved before schema
    /// 66, whose diagonal classes were whole in `classes`: it loads as
    /// their diagonals (`restore`). Written always, ahead of `win`, which
    /// alone may skip.
    #[serde(default)]
    diag_classes: Vec<EwCovDiag>,
    /// The hard-cutoff window, when the spec asks for one.
    #[serde(default)]
    win: Option<Windowed>,
    /// Fixed class priors and non-fading regularizers when any is set.
    #[serde(default)]
    opts: Option<EwClassOpts>,
    /// What each class's shrinkage reads beside its moments, in label order
    /// ([`crate::ShrinkState`]), when the spec asks for shrinkage
    /// (docs/PLAN.md task 511). Absent otherwise and skipped.
    #[serde(default)]
    shrink: Option<Vec<crate::ShrinkState>>,
    /// The `full` shape's per-class factors between rows; see [`Factors`].
    #[serde(skip)]
    factors: Factors,
    /// The step's buffers between rows; see [`ScoreWork`].
    #[serde(skip)]
    work: ScoreWork,
    /// The next step reads the model as it stands
    /// ([`crate::OnlineModel::hold_settle`]): not state.
    #[serde(skip)]
    settle_held: bool,
    /// Transient 4-slot branchless cache for `cfg.decay.factor(d_clock)`:
    /// skipped in state and ignored in `PartialEq`.
    #[serde(skip)]
    decay_cache: crate::shrink::ExpCache,
    /// Whether the default `min_weight` floor reads Kish's size of the
    /// labelled rows ([`OnlineModel::min_weight_kish`]): set from the spec,
    /// and not part of the state, whose classes keep the sums of squares it
    /// reads.
    #[serde(skip)]
    min_weight_kish: bool,
}

impl Serialize for EwClass {
    /// The derived layout, except at the tail: `win`, `opts` and `shrink`
    /// each skip when absent and a later one is absent too, and an earlier
    /// one is written as nil (or its absence) when a later one follows it
    /// ([`EwClassCfg`]'s `Serialize` says why it is kept). Without options or
    /// shrinkage the bytes are the ones the derive wrote before them.
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let tail = if self.shrink.is_some() {
            3
        } else if self.opts.is_some() {
            2
        } else {
            usize::from(self.win.is_some())
        };
        let mut s = serializer.serialize_struct("EwClass", 5 + tail)?;
        s.serialize_field("cfg", &self.cfg)?;
        s.serialize_field("classes", &self.classes)?;
        s.serialize_field("n_eff", &self.n_eff)?;
        s.serialize_field("solve_failures", &self.solve_failures)?;
        s.serialize_field("diag_classes", &self.diag_classes)?;
        if tail >= 1 {
            s.serialize_field("win", &self.win)?;
        }
        if tail >= 2 {
            s.serialize_field("opts", &self.opts)?;
        }
        if tail >= 3 {
            s.serialize_field("shrink", &self.shrink)?;
        }
        s.end()
    }
}

/// The window's clock and the snapshots it subtracts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Windowed {
    clock: f64,
    snaps: crate::Snapshots<ClassMoments>,
    /// Each class's first learned row after each snapshot, whose weight is
    /// the class's precision prior over a window cut there
    /// ([`crate::window::FirstRows`]). `None` in a state saved before it,
    /// which reads a window's prior as one unit row at its start, as it was
    /// saved under (rule 5's forty-third exception).
    #[serde(default)]
    firsts: Option<Vec<crate::window::FirstRows>>,
}

/// Every class's moments, before a row and decayed to it: in `classes`
/// under `full` and `tied`, in `diag_classes` under `diagonal`, as the
/// model keeps them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ClassMoments {
    n_eff: f64,
    classes: Vec<crate::Moments>,
    /// Empty in a snapshot saved before schema 66, whose diagonal classes
    /// were whole in `classes` (`EwClass::restore`).
    #[serde(default)]
    diag_classes: Vec<crate::DiagMoments>,
}

impl ClassMoments {
    /// The snapshot of `classes` and `diag` decayed by `lam`, with the
    /// model's weight `n_eff` decayed already.
    fn of(n_eff: f64, classes: &[EwCov], diag: &[EwCovDiag], lam: f64) -> Self {
        Self {
            n_eff,
            classes: classes.iter().map(|c| crate::Moments::of(c, lam)).collect(),
            diag_classes: diag
                .iter()
                .map(|c| crate::DiagMoments::of(c, lam))
                .collect(),
        }
    }
}

crate::pack_fields!(ClassMoments {
    n_eff,
    classes,
    diag_classes
});

/// [`ClassMoments::of`] as a view: its words, written straight from the
/// classes' accumulators ([`crate::Offer`]).
#[derive(Clone, Copy)]
struct ClassesOf<'a> {
    n_eff: f64,
    classes: &'a [EwCov],
    diag: &'a [EwCovDiag],
    lam: f64,
}

impl crate::Offer<ClassMoments> for ClassesOf<'_> {
    fn bytes(&self) -> usize {
        let lam = self.lam;
        std::mem::size_of::<f64>()
            + self
                .classes
                .iter()
                .map(|cov| crate::window::MomentsOf { cov, lam }.bytes())
                .sum::<usize>()
            + self
                .diag
                .iter()
                .map(|cov| crate::window::DiagMomentsOf { cov, lam }.bytes())
                .sum::<usize>()
    }

    fn write(&self, out: &mut crate::Packer) {
        let lam = self.lam;
        out.f64(self.n_eff);
        out.dim(self.classes.len());
        for cov in self.classes {
            crate::window::MomentsOf { cov, lam }.write(out);
        }
        out.dim(self.diag.len());
        for cov in self.diag {
            crate::window::DiagMomentsOf { cov, lam }.write(out);
        }
    }

    fn into_snapshot(self) -> ClassMoments {
        ClassMoments::of(self.n_eff, self.classes, self.diag, self.lam)
    }
}

impl crate::Footprint for ClassMoments {
    fn footprint(&self) -> usize {
        std::mem::size_of::<f64>()
            + self
                .classes
                .iter()
                .map(crate::Footprint::footprint)
                .sum::<usize>()
            + self
                .diag_classes
                .iter()
                .map(crate::Footprint::footprint)
                .sum::<usize>()
    }
}

/// The accumulators a row is scored on under a `window`: each class's with
/// everything older subtracted. One of the two is empty, as in the model.
/// Kept between rows in the step's buffers ([`ScoreWork`]) and written over
/// ([`crate::window::truncated_into`]), with the buffers the subtraction is
/// formed in: formed afresh, each class's copy and its four vectors were 22
/// of a windowed row's 23 allocations at two classes and four features.
/// Scratch, not state ([`crate::window::Kept`]).
#[derive(Default)]
struct View {
    classes: Vec<EwCov>,
    diag: Vec<EwCovDiag>,
    work: crate::window::TruncWork,
}

impl EwClass {
    /// The bytes of the snapshot the window's ring would take of the model
    /// as it stands, undecayed, with the low parts a window without decay
    /// keeps from its first row: what its shadow sizes the next one by.
    fn next_bytes(&self) -> usize {
        use crate::Offer;
        let now = ClassesOf {
            n_eff: self.n_eff,
            classes: &self.classes,
            diag: &self.diag_classes,
            lam: 1.0,
        }
        .bytes();
        let lack = if self.cfg.decay.decays() {
            0
        } else {
            self.classes.iter().filter(|c| c.q_lo().is_none()).count()
                + self
                    .diag_classes
                    .iter()
                    .filter(|c| c.q_lo().is_none())
                    .count()
        };
        now + lack * std::mem::size_of::<f64>()
    }

    pub fn new(cfg: EwClassCfg) -> Result<Self, String> {
        Self::with_opts(cfg, EwClassOpts::default())
    }

    pub fn with_opts(cfg: EwClassCfg, opts: EwClassOpts) -> Result<Self, String> {
        let opts = (!opts.is_empty()).then_some(opts);
        cfg.validate_with_opts(opts.as_ref())?;
        // Runs are a window's (docs/PLAN.md task 128).
        let windowed = cfg.window.is_some();
        let diagonal = matches!(cfg.covariance, Covariance::Diagonal);
        // `EwCov` / `EwCovDiag` require a positive construction prior, while
        // `EwClass` computes the ridge as `cfg.precision_prior * precision_scale()`
        // itself; when `cfg.precision_prior == 0.0` (under `reg_param` or
        // `var_smoothing`), passing `1.0` keeps the accumulators valid while
        // the effective fading ridge is identically `0.0`.
        let cov_prior = if cfg.precision_prior > 0.0 {
            cfg.precision_prior
        } else {
            1.0
        };
        let classes = (0..if diagonal { 0 } else { cfg.n_classes })
            .map(|_| {
                EwCov::with_precision_prior(cfg.n_features, cov_prior)
                    .map(|c| if windowed { c } else { c.without_runs() })
            })
            .collect::<Result<Vec<_>, _>>()?;
        // A discrete likelihood's classes keep its slots
        // ([`naive_bayes`]).
        let width = opts
            .as_ref()
            .and_then(|o| o.naive_bayes.as_ref())
            .map_or(cfg.n_features, |nb| nb.width(cfg.n_features));
        let diag_classes = (0..if diagonal { cfg.n_classes } else { 0 })
            .map(|_| {
                EwCovDiag::with_precision_prior(width, cov_prior)
                    .map(|c| if windowed { c } else { c.without_runs() })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let cadence = crate::Cadence::of(cfg.window_every, cfg.max_rows_between_snapshots);
        let win = match cfg.window {
            Some(w) => Some(Windowed {
                clock: 0.0,
                snaps: crate::Snapshots::with_cadence(w, cadence)?,
                firsts: Some(vec![crate::window::FirstRows::default(); cfg.n_classes]),
            }),
            None => None,
        };
        let shrink = cfg.shrinkage.as_ref().map(|sh| {
            (0..cfg.n_classes)
                .map(|_| crate::ShrinkState::new(sh, cfg.n_features))
                .collect()
        });
        Ok(Self {
            cfg,
            classes,
            n_eff: 0.0,
            solve_failures: 0,
            diag_classes,
            win,
            opts,
            shrink,
            factors: Factors::default(),
            work: ScoreWork::default(),
            settle_held: false,
            decay_cache: crate::shrink::ExpCache::default(),
            min_weight_kish: false,
        })
    }

    pub fn cfg(&self) -> &EwClassCfg {
        &self.cfg
    }

    pub(crate) fn check_mergeable(&self) -> Result<(), String> {
        if !crate::shard_merge::is_undecayed(self.cfg.decay) {
            return Err(
                "ew_class: cannot shard-merge states with decay. Set half_life to inf.".into(),
            );
        }
        if self.cfg.window.is_some() || self.win.is_some() {
            return Err(
                "ew_class: cannot shard-merge windowed states. Leave out window_size.".into(),
            );
        }
        if self.shrink.is_some() {
            return Err(
                "ew_class: cannot shard-merge states with covariance shrinkage. Leave out \
                 shrinkage."
                    .into(),
            );
        }
        Ok(())
    }

    pub(crate) fn from_merged(
        template: &Self,
        classes: Vec<EwCov>,
        diag_classes: Vec<EwCovDiag>,
        n_eff: f64,
    ) -> Self {
        let mut out = match template.opts.clone() {
            Some(opts) => Self::with_opts(template.cfg.clone(), opts).expect("template is valid"),
            None => Self::new(template.cfg.clone()).expect("template is valid"),
        };
        out.classes = classes;
        out.diag_classes = diag_classes;
        out.n_eff = n_eff;
        out.min_weight_kish = template.min_weight_kish;
        out
    }

    pub fn opts(&self) -> Option<&EwClassOpts> {
        self.opts.as_ref()
    }

    /// EW weight of every accepted row so far: the `n_eff` the next row
    /// reports. Under a `window`, the weight *inside* it, as every windowed
    /// model reports it: the class weights, means and covariances a row is
    /// scored on are windowed, and the `min_weight` gate and the reported
    /// count now are too (review 2026-09-12, S14). The snapshot carries the
    /// weight before its row, so the window's is one subtraction away.
    pub fn n_eff(&self) -> f64 {
        let Some(win) = self.win.as_ref() else {
            return self.n_eff;
        };
        match win.snaps.cut(win.clock, self.cfg.decay, 0) {
            Some((f, old)) if old.n_eff > 0.0 => {
                let wn = self.n_eff - f * old.n_eff;
                // Zeroed below the same `EMPTY_FRACTION` the windowed
                // covariance uses, so after a gap that empties the window the
                // reported weight is 0 exactly rather than a rounding crumb
                // (review 2026-09-18, S4).
                if wn <= crate::window::EMPTY_FRACTION * self.n_eff || !wn.is_finite() {
                    0.0
                } else {
                    wn
                }
            }
            _ => self.n_eff,
        }
    }

    /// Whether the model meets `min_weight`: by Kish's size of the labelled
    /// rows where the default floor reads it ([`Self::label_kish`]), else by
    /// the weight [`Self::n_eff`].
    #[inline]
    fn floor_met(&self) -> bool {
        if self.min_weight_kish {
            crate::sqsum::kish_meets(self.label_kish(), self.cfg.min_weight)
        } else {
            self.n_eff() >= self.cfg.min_weight
        }
    }

    /// Kish's size `(Σ_c W_c)² / Σ_c Q_c` of the labelled rows, every class's
    /// weight `W_c` and sum of squares `Q_c` together, inside the window
    /// under one as the label's weight is read
    /// ([`OnlineModel::target_n_eff_into`]): 0 where they hold no weight.
    /// Where the window's subtraction leaves no digit of the sum of squares
    /// (`crate::truncated`) and the weight keeps its digits, the window's
    /// count of labelled rows, every class's together
    /// (`crate::sqsum::window_rows`; PLAN 778), 0 in a snapshot with no
    /// count. A class with no sum of squares kept reads its weight as a
    /// count of rows.
    fn label_kish(&self) -> f64 {
        let cut = self
            .win
            .as_ref()
            .and_then(|win| win.snaps.cut(win.clock, self.cfg.decay, 0));
        let Some((f, old)) = cut.filter(|(_, old)| old.n_eff > 0.0) else {
            return self.whole_kish();
        };
        let (mut w, mut q, mut q_scale) = (0.0, 0.0, 0.0);
        let mut add = |wc: f64, qc: Option<f64>| {
            w += wc;
            let qc = qc.unwrap_or(wc);
            q += qc;
            q_scale += qc;
        };
        for c in &self.classes {
            add(c.n_eff(), c.q_sum());
        }
        for c in &self.diag_classes {
            add(c.n_eff(), c.q_sum());
        }
        let total = w;
        for m in &old.classes {
            w -= f * m.w;
            q -= f * f * m.q.unwrap_or(m.w);
        }
        for m in &old.diag_classes {
            w -= f * m.w;
            q -= f * f * m.q.unwrap_or(m.w);
        }
        if w <= crate::window::EMPTY_FRACTION * total || !w.is_finite() {
            return 0.0;
        }
        // Without decay, the window's sum from each class's pairs (PLAN
        // 778): every class's, or none.
        let keeps = match self.label_pair(old, f) {
            Some((qp, bound)) => {
                q = qp;
                crate::sqsum::pair_keeps_digit(qp, bound)
            }
            None => crate::sqsum::window_keeps_digit(q, q_scale),
        };
        if keeps {
            w * (w / q)
        } else {
            // The window's count of labelled rows, read only where the
            // squares' subtraction keeps no digit.
            self.window_rows(old).unwrap_or(0.0)
        }
    }

    /// [`Self::label_kish`] of every row learned, with none out of a window:
    /// each class's squares in parts ([`EwCov::q_parts`] /
    /// [`EwCovDiag::q_parts`]), taken to the largest scale among them, so a
    /// decay that takes every square below the doubles moves no size. 0 where
    /// the weight is past the normal doubles, as [`crate::sqsum::count`] has
    /// it.
    fn whole_kish(&self) -> f64 {
        let parts = || {
            let full = (self.classes.iter()).map(|c| (c.n_eff(), c.q_parts()));
            let diag = (self.diag_classes.iter()).map(|c| (c.n_eff(), c.q_parts()));
            // A class with no sum of squares kept: its weight as rows.
            full.chain(diag).map(|(w, q)| (w, q.unwrap_or((w, 0))))
        };
        let held = parts().filter(|(_, (q, _))| *q > 0.0);
        let Some(scale) = held.map(|(_, (_, s))| s).max() else {
            return 0.0;
        };
        let (mut w, mut q) = (0.0, 0.0);
        for (wc, (qc, s)) in parts() {
            w += wc;
            q += crate::sqsum::ldexp(qc, 2 * (i64::from(s) - i64::from(scale)));
        }
        if w < f64::MIN_POSITIVE {
            return 0.0;
        }
        let w = crate::sqsum::ldexp(w, -i64::from(scale));
        w * (w / q)
    }

    /// The labelled rows' sum of squared weights inside the window from
    /// each class's pairs ([`crate::sqsum::window_pair`]) and the bound on
    /// its error, every class's together: `None` unless every class keeps
    /// one, a snapshot class's count included. A class that came after the
    /// snapshot is inside the window whole.
    fn label_pair(&self, old: &ClassMoments, f: f64) -> Option<(f64, f64)> {
        let (mut q, mut bound) = (0.0, 0.0);
        let mut add = |part: Option<(f64, f64)>| -> Option<()> {
            let (qc, bc) = part?;
            q += qc;
            bound += bc;
            Some(())
        };
        for (i, c) in self.classes.iter().enumerate() {
            let (q_now, lo) = (c.q_sum()?, c.q_lo());
            add(match old.classes.get(i) {
                Some(m) => {
                    let rows = m.rows.map(|r| c.rows_learned().saturating_sub(r));
                    crate::sqsum::window_pair(q_now, lo, m.q?, m.ql, f, rows)
                }
                None => {
                    crate::sqsum::window_pair(q_now, lo, 0.0, Some(0.0), f, Some(c.rows_learned()))
                }
            })?;
        }
        for (i, c) in self.diag_classes.iter().enumerate() {
            let (q_now, lo) = (c.q_sum()?, c.q_lo());
            add(match old.diag_classes.get(i) {
                Some(m) => {
                    let rows = m.rows.map(|r| c.rows_learned().saturating_sub(r));
                    crate::sqsum::window_pair(q_now, lo, m.q?, m.ql, f, rows)
                }
                None => {
                    crate::sqsum::window_pair(q_now, lo, 0.0, Some(0.0), f, Some(c.rows_learned()))
                }
            })?;
        }
        Some((q, bound))
    }

    /// The rows of weight above 0 learned since the snapshot `old`, every
    /// class's together ([`Self::label_kish`]'s count): the live classes'
    /// counts less the snapshot's, `None` where a snapshot class holds no
    /// count.
    fn window_rows(&self, old: &ClassMoments) -> Option<f64> {
        let live: u64 = self.classes.iter().map(EwCov::rows_learned).sum::<u64>()
            + self
                .diag_classes
                .iter()
                .map(EwCovDiag::rows_learned)
                .sum::<u64>();
        let then = old
            .classes
            .iter()
            .map(|m| m.rows)
            .chain(old.diag_classes.iter().map(|m| m.rows))
            .sum::<Option<u64>>();
        crate::sqsum::window_rows(live, Some(then?))
    }

    /// EW weight of the rows labelled with each class, in label order.
    /// Each class's accumulator with everything older than the `window`
    /// subtracted off, or `None` when there is no window or nothing has aged
    /// out of it yet (docs/PLAN.md §13). Computed once per scoring call: the
    /// per-class subtraction is `O(k^2)` and the factorization that follows
    /// is `O(k^3)`.
    fn view(&self) -> Option<View> {
        let mut view = View::default();
        self.view_into(&mut view).then_some(view)
    }

    /// [`Self::view`] into `view`, written over in place once it has its
    /// classes; `false` where `view` is `None`, and then `view` is not read.
    fn view_into(&self, view: &mut View) -> bool {
        let Some(win) = self.win.as_ref() else {
            return false;
        };
        let Some((f, old)) = win.snaps.cut(win.clock, self.cfg.decay, 0) else {
            return false;
        };
        if old.n_eff == 0.0 {
            return false;
        }
        let View {
            classes,
            diag,
            work,
        } = view;
        let n = self.classes.len().min(old.classes.len());
        if classes.len() != n {
            *classes = self.classes[..n].to_vec();
        }
        // Each class's prior, the weight of its first row inside the window
        // decayed to now ([`crate::window::FirstRows`]).
        let now = win.snaps.product(0);
        let prior = |c: usize, rows: Option<u64>| {
            let firsts = win.firsts.as_ref()?.get(c)?;
            firsts.prior(rows?, now?)
        };
        for (c, ((cov, old_c), out)) in self
            .classes
            .iter()
            .zip(&old.classes)
            .zip(classes)
            .enumerate()
        {
            // A class with nothing inside the window scores nothing rather
            // than scoring on rows the window excludes.
            if !crate::window::truncated_into(cov, old_c, f, out, work) {
                crate::window::emptied_into(cov, None, out, work);
            } else if let Some(sum) = prior(c, old_c.rows) {
                out.set_window_prior(sum);
            }
        }
        let n = self.diag_classes.len().min(old.diag_classes.len());
        if diag.len() != n {
            *diag = self.diag_classes[..n].to_vec();
        }
        for (c, ((cov, old_c), out)) in self
            .diag_classes
            .iter()
            .zip(&old.diag_classes)
            .zip(diag)
            .enumerate()
        {
            if !crate::window::truncated_diag_into(cov, old_c, f, out, work) {
                crate::window::emptied_diag_into(cov, None, out, work);
            } else if let Some(sum) = prior(c, old_c.rows) {
                out.set_window_prior(sum);
            }
        }
        true
    }

    /// Each class's weight, from the accumulators `view` gives, or the
    /// model's own without one.
    fn weights_of(&self, view: Option<&View>, out: &mut Vec<f64>) {
        let (classes, diag) = match view {
            Some(v) => (v.classes.as_slice(), v.diag.as_slice()),
            None => (self.classes.as_slice(), self.diag_classes.as_slice()),
        };
        out.clear();
        out.extend(classes.iter().map(EwCov::n_eff));
        out.extend(diag.iter().map(EwCovDiag::n_eff));
    }

    pub fn class_weights(&self) -> Vec<f64> {
        let mut out = Vec::new();
        self.weights_of(self.view().as_ref(), &mut out);
        out
    }

    /// The accumulator of class `c` under `full` and `tied`; `None` under
    /// `diagonal`, whose classes keep no covariance ([`Self::class_diag`]).
    pub fn class_cov(&self, c: usize) -> Option<&EwCov> {
        self.classes.get(c)
    }

    /// The accumulator of class `c` under `diagonal`, its variances alone;
    /// `None` under the other shapes ([`Self::class_cov`]).
    pub fn class_diag(&self, c: usize) -> Option<&EwCovDiag> {
        self.diag_classes.get(c)
    }

    /// The class means, one row of `n_features` per class in label order —
    /// what `coef` holds in the stream. A class no row has carried is NaN.
    /// Under a `window` they are the window's means, read from the
    /// accumulators a row is scored on, as [`Self::class_weights`] reads
    /// its weights, so a class with no row inside the window is NaN. They
    /// were the whole history's, beside a windowed weight and windowed
    /// scores (review round 4, CE1).
    pub fn coefficients(&self) -> Vec<Vec<f64>> {
        let width = self.class_width();
        let means = |w: f64, m: &[f64]| {
            if w > 0.0 {
                m.to_vec()
            } else {
                vec![f64::NAN; width]
            }
        };
        let view = self.view();
        let (classes, diag) = match view.as_ref() {
            Some(v) => (v.classes.as_slice(), v.diag.as_slice()),
            None => (self.classes.as_slice(), self.diag_classes.as_slice()),
        };
        classes
            .iter()
            .map(|c| means(c.n_eff(), c.means()))
            .chain(diag.iter().map(|c| means(c.n_eff(), c.means())))
            .collect()
    }

    /// Output names: `class`, then `p_<name>` per class.
    pub fn labels(classes: &[String]) -> Vec<String> {
        let mut out = Vec::with_capacity(1 + classes.len());
        out.push("class".to_string());
        out.extend(classes.iter().map(|c| format!("p_{c}")));
        out
    }

    /// The class a target value names, if it is a valid label: a finite,
    /// non-negative integer below `n_classes`. Anything else is "no label".
    fn label(&self, y: &[Option<f64>]) -> Option<usize> {
        let v = y.first().copied().flatten()?;
        if v.is_finite() && v >= 0.0 && v.fract() == 0.0 && v < self.cfg.n_classes as f64 {
            Some(v as usize)
        } else {
            None
        }
    }

    /// The ridge in force on class `c`'s covariance over the whole
    /// history; a row is scored with its view's ([`Self::class_ridge`]).
    #[cfg(test)]
    fn ridge(&self, c: usize) -> f64 {
        let scale = match self.classes.get(c) {
            Some(cov) => cov.precision_scale(),
            None => self.diag_classes[c].precision_scale(),
        };
        self.cfg.precision_prior * scale
    }

    /// The ridge in force on the `full` shape's class matrix `C_c + r_c I`,
    /// from the accumulator the row is scored on: under a `window`, the
    /// truncated one. This read `self.classes[c]`, the whole history, while
    /// the mean the row was measured from came from the window -- and paid a
    /// factorization per class per row, under a window, to factorize the wrong
    /// matrix (review 2026-09-12, C12). `shared` and `diagonal` read the view.
    /// The factorization reads the packed triangle and the ridge directly
    /// ([`SpdFactor::of_ridged_in`]), laying out no square.
    fn class_ridge(&self, cov: &EwCov) -> f64 {
        self.cfg.precision_prior * cov.precision_scale()
    }

    /// Class `c`'s co-moments, from `cov` (the accumulator the row is
    /// scored on), shrunk at the class's own intensity into `out`, packed;
    /// `false` without shrinkage. Kish's size is the class's kept one,
    /// moved only by a row the class learns, so its factor stays good
    /// across rows it does not ([`Cached`]); under a window, the window's.
    fn shrunk_class(&self, c: usize, cov: &EwCov, out: &mut Vec<f64>) -> bool {
        let (Some(sh), Some(st)) = (
            self.cfg.shrinkage.as_ref(),
            self.shrink.as_ref().and_then(|v| v.get(c)),
        ) else {
            return false;
        };
        let k = self.cfg.n_features;
        #[cfg(test)]
        SHRUNK.with(|t| t.set(t.get() + 1));
        let packed = cov.comoments().packed();
        let n = if self.win.is_some() {
            cov.n_kish()
        } else {
            st.kish()
        };
        let s = crate::shrink::intensity(
            sh,
            packed,
            k,
            n,
            st.fourth().map(crate::Fourth::scaled),
            st.diag_fourth().map(|d| (d.m(), d.scales())),
        );
        out.clear();
        out.resize(packed.len(), 0.0);
        crate::shrink::shrink_into(packed, k, s, sh.target_kind(), out);
        true
    }

    /// The pooled co-moments' part of `m` (row-major, lower triangle,
    /// `Σ_c π_c C_c` beside the ridges on its diagonal) shrunk once at the
    /// pooled intensity, the ridges kept: the intensity from the pooled
    /// matrix, the pooled Kish size `(Σ W_c)² / Σ W_c²/n_c` and, for Ledoit
    /// and Wolf's, the pooled fourth moment `Σ π_c F_c` (or `Σ π_c M_c` under
    /// the diagonal target, each class's about its own mean, as the pooled
    /// residuals are).
    fn shrink_pooled(
        &self,
        m: &mut [f64],
        seen: &[usize],
        weights: &[f64],
        total: f64,
        classes: &[EwCov],
        pooled: &mut Vec<f64>,
    ) {
        let Some(sh) = self.cfg.shrinkage.as_ref() else {
            return;
        };
        let k = self.cfg.n_features;
        let packed_len = k * (k + 1) / 2;
        pooled.clear();
        pooled.resize(packed_len, 0.0);
        // The classes' identity fourth moments at the largest of their powers
        // of two (`crate::shrink::Fourth`), each taken to it exactly.
        let at = seen
            .iter()
            .filter_map(|&c| self.shrink.as_ref()?.get(c)?.fourth())
            .map(|f| f.scaled().1)
            .max()
            .unwrap_or(0);
        let need_diag_m = sh.needs_diag_fourth();
        let any_diag_scaled = need_diag_m
            && seen.iter().any(|&c| {
                self.shrink
                    .as_ref()
                    .and_then(|v| v.get(c))
                    .and_then(crate::shrink::ShrinkState::diag_fourth)
                    .is_some_and(|d| !d.scales().is_empty())
            });
        let mut diag_at: Vec<i32> = Vec::new();
        if any_diag_scaled {
            diag_at.resize(k, i32::MIN);
            for &c in seen {
                if let Some(df) = self
                    .shrink
                    .as_ref()
                    .and_then(|v| v.get(c))
                    .and_then(crate::shrink::ShrinkState::diag_fourth)
                {
                    for (i, slot) in diag_at.iter_mut().enumerate() {
                        if df.m()[crate::ewcov::row_at(i) + i] > 0.0 {
                            *slot = (*slot).max(df.scale_of(i));
                        }
                    }
                }
            }
            for slot in &mut diag_at {
                if *slot == i32::MIN {
                    *slot = 0;
                }
            }
        }
        let mut m_pool_stack = [0.0_f64; 256];
        let mut m_pool_heap = Vec::new();
        let m_pool: &mut [f64] = if need_diag_m {
            if packed_len <= 256 {
                &mut m_pool_stack[..packed_len]
            } else {
                m_pool_heap.resize(packed_len, 0.0);
                &mut m_pool_heap
            }
        } else {
            &mut []
        };
        let mut has_diag_m = need_diag_m;
        let (mut w_sum, mut q_sum, mut fourth) = (0.0, 0.0, Some(0.0));
        for &c in seen {
            let pi = weights[c] / total;
            let cl = classes[c].comoments().packed();
            for (p, v) in pooled.iter_mut().zip(cl) {
                *p += pi * v;
            }
            let st = self.shrink.as_ref().and_then(|v| v.get(c));
            let n = if self.win.is_some() {
                classes[c].n_kish()
            } else {
                st.and_then(crate::shrink::ShrinkState::kish)
            };
            match n {
                Some(n) if n > 0.0 => {
                    w_sum += weights[c];
                    q_sum += weights[c] * weights[c] / n;
                }
                _ => q_sum = f64::NAN,
            }
            fourth = match (fourth, st.and_then(crate::shrink::ShrinkState::fourth)) {
                (Some(acc), Some(f)) => {
                    let (fc, sc) = f.scaled();
                    Some(acc + pi * crate::sqsum::ldexp(fc, 4 * i64::from(sc - at)))
                }
                _ => None,
            };
            if need_diag_m {
                if let Some(df) = st.and_then(crate::shrink::ShrinkState::diag_fourth) {
                    if !any_diag_scaled {
                        for (dst, &src) in m_pool.iter_mut().zip(df.m()) {
                            *dst += pi * src;
                        }
                    } else {
                        #[cfg(test)]
                        SCALED_POOLS.with(|t| t.set(t.get() + 1));
                        for i in 0..k {
                            let row_off = crate::ewcov::row_at(i);
                            let di = i64::from(df.scale_of(i)) - i64::from(diag_at[i]);
                            for j in 0..=i {
                                let dj = i64::from(df.scale_of(j)) - i64::from(diag_at[j]);
                                m_pool[row_off + j] +=
                                    pi * crate::sqsum::ldexp(df.m()[row_off + j], 2 * (di + dj));
                            }
                        }
                    }
                } else {
                    has_diag_m = false;
                }
            }
        }
        let n = (q_sum > 0.0).then_some(w_sum * w_sum / q_sum);
        let diag_arg = has_diag_m.then_some((&*m_pool, diag_at.as_slice()));
        let s = crate::shrink::intensity(sh, pooled, k, n, fourth.map(|f| (f, at)), diag_arg);
        let mut out_stack = [0.0_f64; 256];
        let mut out_heap = Vec::new();
        let out: &mut [f64] = if packed_len <= 256 {
            &mut out_stack[..packed_len]
        } else {
            out_heap.resize(packed_len, 0.0);
            &mut out_heap
        };
        crate::shrink::shrink_into(pooled, k, s, sh.target_kind(), out);
        for i in 0..k {
            let at = crate::ewcov::row_at(i);
            for j in 0..=i {
                m[i * k + j] += out[at + j] - pooled[at + j];
            }
        }
    }

    /// `[class, p_0, .., p_{C-1}]` for `x` from the current state, written
    /// over `out` (the step's kept buffer, or `predict`'s new one); NaN
    /// throughout before `min_weight`, before any labelled row, on a
    /// non-finite `x`, when a covariance cannot be factorized, and when a
    /// class's score is not a number. Only the factorization is counted
    /// (`solve_failures`). A non-finite `x` never reaches a quadratic form,
    /// whose answer for it would be NaN (task 181).
    ///
    /// `factors` is the `full` shape's cache of class factors: `step` hands
    /// its own in and gets the stale ones rebuilt; `predict` has only `&self`
    /// and reads whatever is ready, factorizing the rest without keeping it.
    /// `work` is the buffers the scores are formed in ([`ScoreWork`]).
    #[allow(clippy::too_many_arguments)]
    fn score(
        &self,
        x: &[f64],
        lam: f64,
        valid: bool,
        solve_failed: &mut bool,
        mut factors: Option<&mut Factors>,
        work: &mut ScoreWork,
        out: &mut Vec<f64>,
    ) {
        let ScoreWork {
            weights,
            ell,
            delta,
            chol,
            quad,
            view,
            shared,
            shrunk_add,
            shrunk_factor,
            shrunk,
            dev: _,
            cu: _,
            nb_x: _,
            nb_sums,
        } = work;
        let nc = self.cfg.n_classes;
        let k = self.cfg.n_features;
        let nan = |out: &mut Vec<f64>| {
            out.clear();
            out.resize(1 + nc, f64::NAN);
        };
        if !valid || !self.floor_met() {
            return nan(out);
        }
        // Under a `window`, every class is scored on its truncated moments.
        let view = match self.win {
            Some(_) => {
                let view = view.get();
                self.view_into(view).then_some(&*view)
            }
            None => None,
        };
        let (classes, diag): (&[EwCov], &[EwCovDiag]) = match view {
            Some(v) => (&v.classes, &v.diag),
            None => (&self.classes, &self.diag_classes),
        };
        self.weights_of(view, weights);
        let total: f64 = weights.iter().sum();
        if total <= 0.0 || total.is_nan() {
            return nan(out);
        }
        let fixed_priors = self.opts.as_ref().and_then(|o| o.priors.as_deref());
        let reg_param = self.opts.as_ref().and_then(|o| o.reg_param);
        let var_smoothing = self.opts.as_ref().and_then(|o| o.var_smoothing);
        let log_prior = |c: usize| -> f64 {
            match fixed_priors {
                Some(ps) => ps[c].ln(),
                None => (weights[c] / total).ln(),
            }
        };
        // ln π_c − ½ ln det M_c − ½ q_c per class; −∞ where n_c = 0.
        ell.clear();
        ell.resize(nc, f64::NEG_INFINITY);
        match (self.naive_bayes(), self.cfg.covariance) {
            // A discrete likelihood's counts, decayed to the row.
            (Some(nb), _) => nb.scores(x, lam, diag, weights, log_prior, nb_sums, ell),
            (None, _) if self.is_predictive() => {
                let work = (shared.get(), nb_sums, delta, shrunk, quad);
                if !self.predictive_scores(x, (classes, diag), weights, total, work, ell) {
                    *solve_failed = true;
                    return nan(out);
                }
            }
            (None, Covariance::Full) => {
                delta.clear();
                delta.resize(k, 0.0);
                for c in 0..nc {
                    if weights[c] <= 0.0 {
                        continue;
                    }
                    let cov = &classes[c];
                    let (hi, lo) = (cov.means(), cov.means_lo());
                    for (((d, &xi), &h), &l) in delta.iter_mut().zip(x).zip(hi).zip(lo) {
                        *d = crate::comp::dev(xi, h, l);
                    }
                    let fresh;
                    let ridge = self.class_ridge(cov);
                    // The shrunk matrix, formed only where a factor is to
                    // be made of it.
                    let made = match factors.as_deref() {
                        Some(cache) => cache.settled(c, nc),
                        None => self.factors.peek(c).is_some(),
                    };
                    let packed = if !made && self.shrunk_class(c, cov, shrunk) {
                        shrunk.as_slice()
                    } else {
                        cov.comoments().packed()
                    };
                    let factor = match (reg_param, factors.as_deref_mut()) {
                        (None, Some(cache)) => cache.get(c, nc, packed, ridge, k),
                        (None, None) => match self.factors.peek(c) {
                            Some(f) => Some(f),
                            None => {
                                fresh = SpdFactor::of_ridged_in(packed, ridge, k, None, chol);
                                fresh.as_ref()
                            }
                        },
                        (Some(r), Some(cache)) => cache.get_shrunk(c, nc, packed, r, ridge, k),
                        (Some(r), None) => match self.factors.peek(c) {
                            Some(f) => Some(f),
                            None => {
                                shrunk_add.clear();
                                shrunk_add.resize(k, r + ridge);
                                fresh = shrunk_factor.get().factor_shrunk(
                                    packed,
                                    1.0 - r,
                                    shrunk_add,
                                    k,
                                );
                                fresh.as_ref()
                            }
                        },
                    };
                    match factor {
                        Some(f) => {
                            // `quad_forms(delta, k, 1)[0]` to the bit, in
                            // the kept column.
                            let q = f.quad_form(delta, quad);
                            ell[c] = log_prior(c) - 0.5 * f.log_det() - 0.5 * q;
                        }
                        None => {
                            *solve_failed = true;
                            return nan(out);
                        }
                    }
                }
            }
            (None, Covariance::Shared) => {
                // M = Σ_c π_c (C_c + r_c I) (or `(1 - r) * S + r * I + Σ_c π_c r_c I`
                // under `reg_param`), then every class's quadratic form against it
                // from one factorization: the factor `quad_forms_logdet` makes, its
                // forms and its `ln det`, to the bit, in the kept buffers ([`SharedWork`]).
                let SharedWork {
                    m,
                    seen,
                    deltas,
                    forms: q,
                    factor,
                } = shared.get();
                m.clear();
                m.resize(k * k, 0.0);
                seen.clear();
                seen.extend((0..nc).filter(|&c| weights[c] > 0.0));
                for &c in seen.iter() {
                    let pi = weights[c] / total;
                    // The view's: under a window, the window's ridge
                    // (review 2026-11-23, COV-3).
                    let ridge = self.class_ridge(&classes[c]);
                    // The lower triangle, which the factorization reads,
                    // a row's run `[i·k, i·k + i]` at a time: indexed slot
                    // by slot, the loop checked both bounds on every
                    // product and ran a slot at a time, about a tenth of
                    // a 20-feature row's time on arm64 (task 314).
                    let cl = classes[c].comoments().packed();
                    for i in 0..k {
                        let at = crate::ewcov::row_at(i);
                        let run = i * k..i * k + i + 1;
                        for (mij, cij) in m[run].iter_mut().zip(&cl[at..=at + i]) {
                            *mij += pi * cij;
                        }
                    }
                    if reg_param.is_none() {
                        for i in 0..k {
                            m[i * k + i] += pi * ridge;
                        }
                    }
                }
                // Shrinkage of the matrix the model uses, the pooled one, at
                // the pooled rows' Kish size (review 584, M11-3): each class
                // shrunk at its own size and then pooled, scikit-learn's
                // `_class_cov`, shrank each about `C` times too hard, 14% to
                // 90% further from the true matrix than one shrink of the
                // pooled co-moments.
                if self.cfg.shrinkage.is_some() {
                    self.shrink_pooled(m, seen, weights, total, classes, shrunk);
                }
                if let Some(r) = reg_param {
                    let keep = 1.0 - r;
                    let ridge_pool: f64 = seen
                        .iter()
                        .map(|&c| (weights[c] / total) * self.class_ridge(&classes[c]))
                        .sum();
                    for i in 0..k {
                        let run = i * k..i * k + i + 1;
                        for mij in &mut m[run] {
                            *mij *= keep;
                        }
                        m[i * k + i] += r + ridge_pool;
                    }
                }
                deltas.clear();
                deltas.resize(k * seen.len(), 0.0);
                for (j, &c) in seen.iter().enumerate() {
                    for (i, &xi) in x.iter().enumerate() {
                        deltas[j * k + i] = classes[c].deviation(i, xi);
                    }
                }
                match factor.factor(m, k) {
                    Some(f) => {
                        f.quad_forms_into(deltas, k, seen.len(), quad, q);
                        let log_det = f.log_det();
                        factor.give(f);
                        for (j, &c) in seen.iter().enumerate() {
                            ell[c] = log_prior(c) - 0.5 * log_det - 0.5 * q[j];
                        }
                    }
                    None => {
                        *solve_failed = true;
                        return nan(out);
                    }
                }
            }
            (None, Covariance::Diagonal) => {
                // Non-fading `var_smoothing` floor pooled from the class moments
                // via the law of total variance: no new state.
                let eps = match var_smoothing {
                    Some(vs) if vs > 0.0 => {
                        let mut max_var = 0.0f64;
                        for i in 0..k {
                            let mut mean_i = 0.0;
                            for (c, cov) in diag.iter().enumerate() {
                                if weights[c] > 0.0 {
                                    mean_i += (weights[c] / total) * cov.means()[i];
                                }
                            }
                            let mut var_i = 0.0;
                            for (c, cov) in diag.iter().enumerate() {
                                if weights[c] > 0.0 {
                                    let diff = cov.means()[i] - mean_i;
                                    var_i += (weights[c] / total) * (cov.var(i) + diff * diff);
                                }
                            }
                            if var_i > max_var {
                                max_var = var_i;
                            }
                        }
                        vs * max_var
                    }
                    _ => 0.0,
                };
                for (c, cov) in diag.iter().enumerate() {
                    if weights[c] <= 0.0 {
                        continue;
                    }
                    // The view's: under a window, the window's ridge
                    // (review 2026-11-23, COV-3).
                    let ridge = self.cfg.precision_prior * cov.precision_scale();
                    if let Some(r) = reg_param {
                        let keep = 1.0 - r;
                        let add = r + ridge;
                        let var_of = |i: usize| keep * cov.var(i) + add;
                        let jitter = if (0..k).all(|i| var_of(i) > 0.0) {
                            0.0
                        } else {
                            #[cfg(test)]
                            JITTERED.with(|t| t.set(t.get() + 1));
                            let Some(j) = crate::solve::diagonal_jitter(k, var_of) else {
                                *solve_failed = true;
                                return nan(out);
                            };
                            j
                        };
                        let (mut log_det, mut q) = (0.0, 0.0);
                        for (i, xi) in x.iter().enumerate() {
                            let v = var_of(i) + jitter;
                            let d = cov.deviation(i, *xi);
                            log_det += v.ln();
                            q += d * d / v;
                        }
                        ell[c] = log_prior(c) - 0.5 * log_det - 0.5 * q;
                        continue;
                    }
                    let add = if var_smoothing.is_some() {
                        ridge + eps
                    } else {
                        ridge
                    };
                    // A variance of 0 where the ridge has faded to 0 (past
                    // about 1,075 half-lives) read `0/0` on every row after:
                    // such a class takes the jitter the factorization of
                    // `"full"` and `"tied"` takes, and a row of no variance
                    // with none reads nothing (`crate::solve`).
                    if !(0..k).all(|i| cov.var(i) + add > 0.0) {
                        #[cfg(test)]
                        JITTERED.with(|t| t.set(t.get() + 1));
                        let Some(jitter) = crate::solve::diagonal_jitter(k, |i| cov.var(i) + add)
                        else {
                            *solve_failed = true;
                            return nan(out);
                        };
                        let (mut log_det, mut q) = (0.0, 0.0);
                        for (i, xi) in x.iter().enumerate() {
                            let v = (cov.var(i) + add) + jitter;
                            let d = cov.deviation(i, *xi);
                            log_det += v.ln();
                            q += d * d / v;
                        }
                        ell[c] = log_prior(c) - 0.5 * log_det - 0.5 * q;
                        continue;
                    }
                    let kept = match (factors.as_deref_mut(), view.is_none()) {
                        (Some(f), true) => Some(f.diag_log_det(c, nc, cov, add, k)),
                        _ => None,
                    };
                    let mut log_det = 0.0;
                    let mut q = 0.0;
                    for (i, xi) in x.iter().enumerate() {
                        let v = cov.var(i) + add;
                        let d = cov.deviation(i, *xi);
                        if kept.is_none() {
                            log_det += v.ln();
                        }
                        q += d * d / v;
                    }
                    if let Some(l) = kept {
                        log_det = l;
                    }
                    ell[c] = log_prior(c) - 0.5 * log_det - 0.5 * q;
                }
            }
        }
        // A class score that is not a number -- a quadratic form whose terms
        // overflowed to `+∞` and `−∞`, which the form keeps as NaN (task
        // 181) -- leaves the row unread, as a feature that is not a number
        // does: the comparisons below pass over a NaN, and the class was
        // reported beside posteriors that were not numbers.
        if ell.iter().any(|l| l.is_nan()) {
            return nan(out);
        }
        // Softmax about the maximum; the first maximum is the class.
        let mut best = 0;
        for c in 1..nc {
            if ell[c] > ell[best] {
                best = c;
            }
        }
        if !ell[best].is_finite() {
            return nan(out);
        }
        let top = ell[best];
        out.clear();
        out.push(best as f64);
        let mut z = 0.0;
        for &l in ell.iter() {
            z += (l - top).exp();
        }
        out.extend(ell.iter().map(|&l| (l - top).exp() / z));
    }
}

impl OnlineModel for EwClass {
    fn min_weight_kish(&self) -> bool {
        self.min_weight_kish
    }

    /// The classes keep their sums of squares whatever the floor, so the
    /// floor reads them from the first row, a loaded state's too.
    fn set_min_weight_kish(&mut self, on: bool) {
        self.min_weight_kish = on;
    }

    fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        if !self.min_weight_kish {
            return false;
        }
        out.push(self.label_kish());
        true
    }

    fn stamp_next(&mut self, stamp: crate::Stamp) {
        if let Some(win) = self.win.as_mut() {
            win.snaps.stamp_next(stamp);
        }
        // The row about to be read: the window is cut at its stamp (PLAN
        // 688), so what is read of the model from here is the row's read.
        self.settle_at(stamp);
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

    /// The label's own weight: the rows it was a class on, the classes'
    /// weights summed, inside the window under one, read as [`Self::n_eff`]
    /// reads the shared weight. The shared weight counts every row with
    /// its features, a row whose label is null among them, so `min_weight`
    /// checked against it opened on unlabelled rows and the first labelled
    /// row's class was predicted with certainty (review 2026-11-23,
    /// STRM-4). A label is the model's one target, so one entry.
    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        let total = self.classes.iter().map(EwCov::n_eff).sum::<f64>()
            + self.diag_classes.iter().map(EwCovDiag::n_eff).sum::<f64>();
        let cut = self
            .win
            .as_ref()
            .and_then(|win| win.snaps.cut(win.clock, self.cfg.decay, 0));
        let labelled = match cut {
            Some((f, old)) if old.n_eff > 0.0 => {
                let gone = old.classes.iter().map(|m| m.w).sum::<f64>()
                    + old.diag_classes.iter().map(|m| m.w).sum::<f64>();
                let wn = total - f * gone;
                // Zeroed below the same fraction `n_eff` zeroes at.
                if wn <= crate::window::EMPTY_FRACTION * total || !wn.is_finite() {
                    0.0
                } else {
                    wn
                }
            }
            _ => total,
        };
        out.push(labelled);
        true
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
        // A value that is not usable, by the rule every model keeps
        // (`OnlineModel`): a feature or a weight past the input bound was
        // learned (a label that is not usable was never a class).
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            *out = refused;
            return;
        }
        // A row a discrete likelihood cannot read reports nothing and is
        // learned as a row of weight 0, every feature 0 (a code every
        // feature declares), as `garch` refuses an input below 0.
        if let Some(reason) = self.naive_bayes().and_then(|nb| nb.refuses(x)) {
            let zeros = vec![0.0; x.len()];
            self.step_row_into(&zeros, y, d_clock, 0.0, out);
            out.pred.fill(f64::NAN);
            out.withhold(reason);
            return;
        }
        // The window cut at this row's stamp (PLAN 688), unless the stream
        // has brought it there.
        // `step_into` read the sizes before the cut: where it moved, the
        // report, and the floor that reads it, take those of the rows left.
        if !std::mem::take(&mut self.settle_held) && self.settle_for_step(d_clock) {
            self.target_kish_into(&mut out.target_kish);
        }
        let lam = self
            .decay_cache
            .get_or(d_clock, |d| self.cfg.decay.factor(d));
        let n_before = self.n_eff();
        let valid = x.iter().all(|v| v.is_finite());
        let mut failed = false;
        let mut factors = std::mem::take(&mut self.factors);
        let mut work = std::mem::take(&mut self.work);
        self.score(
            x,
            lam,
            valid,
            &mut failed,
            Some(&mut factors),
            &mut work,
            &mut out.pred,
        );
        self.factors = factors;
        self.work = work;
        if failed {
            self.solve_failures += 1;
        }
        let learn = valid && weight > 0.0 && weight.is_finite();
        let label = if learn { self.label(y) } else { None };
        // The row a discrete likelihood's class learns: its indicators or
        // categories ([`naive_bayes`]); `x` itself otherwise.
        let mut nb_x = std::mem::take(&mut self.work.nb_x);
        let counts = self.naive_bayes().is_some();
        let xt: &[f64] = match self.naive_bayes() {
            Some(nb) if label.is_some() && nb.transforms() => {
                nb.transform_into(x, &mut nb_x);
                &nb_x
            }
            _ => x,
        };
        // A window without decay subtracts its snapshots' Kish sums as pairs
        // (PLAN 778): kept from the first row, or from the first after a
        // state saved before them is loaded, for every class.
        if self.win.is_some() && !self.cfg.decay.decays() {
            self.classes.iter_mut().for_each(EwCov::keep_square_lo);
            self.diag_classes
                .iter_mut()
                .for_each(EwCovDiag::keep_square_lo);
        }
        // The snapshot is every class's moments as they stand *before* this
        // row, decayed to this row's clock, so subtracting it later retains
        // this row and everything after; keyed by the row's stamp (task 175).
        let late = self.win.as_ref().is_some_and(|w| w.snaps.next_is_late());
        if let Some(win) = self.win.as_mut().filter(|_| late) {
            // A row older than the newest snapshot, learned when its label
            // came (PLAN 670): its class takes it in every snapshot younger
            // than it, with no step.
            let mut from = None;
            let own = win.snaps.absorb_late(&[lam], |snap, f| {
                let Some(c) = label else { return };
                let w = weight / f[0];
                if let Some(m) = snap.classes.get_mut(c) {
                    from.get_or_insert(m.rows);
                    m.absorb(x, w);
                } else if let Some(m) = snap.diag_classes.get_mut(c) {
                    from.get_or_insert(m.rows);
                    m.absorb(xt, w);
                }
                snap.n_eff += w;
            });
            self.factors.invalidate_all();
            if let (Some(c), Some(firsts)) = (label, win.firsts.as_mut())
                && let Some(first) = firsts.get_mut(c)
            {
                let at = win.snaps.product(0).unwrap_or(crate::window::Product::ONE);
                first.absorb_late(from.flatten(), own.then_some((weight, at)));
            }
        } else if let Some(win) = self.win.as_mut() {
            // Built inside the closure so the per-class snapshot is only
            // formed on the rows `offer` keeps, not on every row (review
            // 2026-09-18, P1).
            win.snaps
                .learn_decayed(&mut win.clock, d_clock, &[lam], || ClassesOf {
                    n_eff: self.n_eff * lam,
                    classes: &self.classes,
                    diag: &self.diag_classes,
                    lam,
                });
            // A window's truncated covariance moves every row, because the
            // decay carried to the boundary does, so no cached factor
            // survives a row. This is the cost the `window` doc states.
            self.factors.invalidate_all();
            if let Some(firsts) = win.firsts.as_mut() {
                let rows = |c: usize| match self.classes.get(c) {
                    Some(cov) => cov.rows_learned(),
                    None => self.diag_classes.get(c).map_or(0, EwCovDiag::rows_learned),
                };
                let took = win.snaps.took_last();
                let front = win.snaps.boundary().map(|(_, old)| old);
                for (c, first) in firsts.iter_mut().enumerate() {
                    if took {
                        first.snapshot(rows(c));
                    }
                    let edge = front.and_then(|old| match old.classes.get(c) {
                        Some(m) => m.rows,
                        None => old.diag_classes.get(c).and_then(|m| m.rows),
                    });
                    if let Some(edge) = edge {
                        first.trim(edge);
                    }
                }
            }
        }
        for (c, cov) in self.classes.iter_mut().enumerate() {
            if label == Some(c) {
                // The class's fourth moments, in step with its update, by
                // its own mixing factors (`crate::shrink::Fourth`).
                let st = self.shrink.as_mut().and_then(|v| v.get_mut(c));
                if let Some(st) = st {
                    if st.tracks_fourth()
                        && let Some((a, b)) = cov.mixing(lam, weight)
                    {
                        let ScoreWork { dev, cu, .. } = &mut self.work;
                        dev.clear();
                        let (hi, lo) = (cov.means(), cov.means_lo());
                        dev.extend(
                            x.iter()
                                .zip(hi)
                                .zip(lo)
                                .map(|((&xi, &h), &l)| crate::comp::dev(xi, h, l)),
                        );
                        st.learn(cov.comoments().packed(), dev, a, b, cu);
                    }
                    cov.update(x, lam, weight);
                    st.kish = cov.n_kish();
                } else {
                    cov.update(x, lam, weight);
                }
                if late {
                    cov.forget_runs();
                }
                // The one matrix this row moved.
                self.factors.invalidate(c);
            } else {
                cov.decay(lam);
            }
        }
        for (c, cov) in self.diag_classes.iter_mut().enumerate() {
            if label == Some(c) {
                // A count reads no variance.
                if counts {
                    cov.update_mean_only(xt, lam, weight);
                } else {
                    cov.update(x, lam, weight);
                }
            } else {
                cov.decay(lam);
            }
        }
        self.work.nb_x = nb_x;
        if let (Some(c), Some(win)) = (label, self.win.as_mut())
            && let (Some(firsts), Some(at)) = (win.firsts.as_mut(), win.snaps.product(0))
            && let Some(first) = firsts.get_mut(c)
        {
            let rows = match self.classes.get(c) {
                Some(cov) => cov.rows_learned(),
                None => self.diag_classes.get(c).map_or(0, EwCovDiag::rows_learned),
            };
            first.learned(rows, weight, at);
        }
        self.n_eff = lam * self.n_eff + if learn { weight } else { 0.0 };
        out.n_eff = n_before;
        out.extra = None;
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(copy) = self
            .next_stamp(d_clock)
            .and_then(|now| self.copy_read_at(now))
        {
            return copy.predict_settled(x, d_clock);
        }
        self.predict_settled(x, d_clock)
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

    fn predict_settled_into(&self, x: &[f64], _y: &[Option<f64>], d_clock: f64, out: &mut Step) {
        *out = self.predict_settled(x, d_clock);
    }
    fn state(&self) -> State {
        State::new(ModelState::EwClass(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::EwClass(m) => {
                let mut m = (**m).clone();
                if m.opts.as_ref().is_some_and(EwClassOpts::is_empty) {
                    m.opts = None;
                }
                crate::model::check_cfg("ew_class", m.cfg.validate_with_opts(m.opts.as_ref()))?;
                let (k, nc) = (m.cfg.n_features, m.cfg.n_classes);
                // A diagonal class's slots: the features, or a discrete
                // likelihood's categories.
                let kd = m.class_width();
                let diagonal = matches!(m.cfg.covariance, Covariance::Diagonal);
                // A `diagonal` state saved before schema 66 kept every
                // class's whole co-moments, and every snapshot its window
                // took, of which the shape read the diagonals alone: it
                // loads as those diagonals, and goes on to the bit
                // (`EwCovDiag`'s module says why).
                if diagonal && s.schema_version < 66 && m.diag_classes.is_empty() {
                    let whole = |c: &EwCov| c.has_shape(k) && !c.has_pending();
                    if m.classes.len() == nc && m.classes.iter().all(whole) {
                        m.diag_classes = m.classes.iter().map(EwCovDiag::of).collect();
                        m.classes.clear();
                    }
                    if let Some(win) = m.win.as_mut() {
                        for snap in win.snaps.edit().iter_mut() {
                            if snap.diag_classes.is_empty() {
                                snap.diag_classes = snap
                                    .classes
                                    .iter()
                                    .map(crate::DiagMoments::of_full)
                                    .collect();
                                snap.classes.clear();
                            }
                        }
                    }
                }
                // One accumulator per class at the cfg's width, in the
                // shape's accumulator and none in the other, and a window
                // exactly when the cfg asks for one (review 2026-09-18, B3).
                let (kept, other) = if diagonal {
                    (m.diag_classes.len(), m.classes.len())
                } else {
                    (m.classes.len(), m.diag_classes.len())
                };
                // What each class's shrinkage reads, where the cfg asks for
                // it.
                let shrink_ok = match (&m.cfg.shrinkage, &m.shrink) {
                    (Some(sh), Some(v)) => v.len() == nc && v.iter().all(|st| st.fits(sh, k)),
                    (None, None) => true,
                    _ => false,
                };
                if kept != nc
                    || other != 0
                    || m.classes.iter().any(|c| !c.has_shape(k))
                    || m.diag_classes.iter().any(|c| !c.has_shape(kd))
                    || m.win.is_some() != m.cfg.window.is_some()
                    || !shrink_ok
                {
                    return Err(crate::model::damaged(
                        "ew_class",
                        "its saved values have the wrong shape",
                    ));
                }
                // Every snapshot of the window too: `view()` zips the classes
                // with the boundary's and `score` reads a weight per class,
                // so each holds the classes at the width, and a weight a
                // subtraction can read (review 2026-10-06, CE3).
                let snap = |s: &ClassMoments| {
                    let (kept, other) = if diagonal {
                        (s.diag_classes.len(), s.classes.len())
                    } else {
                        (s.classes.len(), s.diag_classes.len())
                    };
                    kept == nc
                        && other == 0
                        && s.classes.iter().all(|c| c.has_shape(k))
                        && s.diag_classes.iter().all(|c| c.has_shape(kd))
                        && s.classes.iter().enumerate().all(|(i, c)| {
                            c.low_part_follows(m.classes.get(i).and_then(EwCov::q_lo))
                        })
                        && s.diag_classes.iter().enumerate().all(|(i, c)| {
                            c.low_part_follows(m.diag_classes.get(i).and_then(EwCovDiag::q_lo))
                        })
                        && s.n_eff.is_finite()
                        && s.n_eff >= 0.0
                };
                if let Some(win) = &m.win
                    && !win.snaps.iter().all(|s| snap(&s))
                {
                    return Err(crate::model::damaged(
                        "ew_class",
                        "the snapshots it keeps for its hard window have the wrong shape",
                    ));
                }
                // The runs follow the window, not the file (review 2026-09-26,
                // C4; `EwCovModel::restore` says why).
                match m.cfg.window {
                    None => {
                        m.classes.iter_mut().for_each(EwCov::set_runs_off);
                        m.diag_classes.iter_mut().for_each(EwCovDiag::set_runs_off);
                    }
                    Some(_)
                        if !m.classes.iter().all(EwCov::keeps_runs)
                            || !m.diag_classes.iter().all(EwCovDiag::keeps_runs) =>
                    {
                        return Err(crate::model::damaged(
                            "ew_class",
                            "it has a hard window, but it saved nothing its window reads",
                        ));
                    }
                    Some(_) => {}
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "ew_class",
                found: other.kind(),
            }),
        }
    }

    /// Zero: the label column is learned from, not predicted as a number.
    fn n_targets(&self) -> usize {
        0
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }

    /// `class`, then one posterior per class.
    fn n_outputs(&self) -> usize {
        1 + self.cfg.n_classes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `shrinkage` and `reg_param` regularize the same class covariance and
    /// would compound: each alone builds, the pair is refused by name.
    #[test]
    fn shrinkage_and_reg_param_are_each_accepted_and_refused_together() {
        let with = |shrinkage: Option<crate::Shrinkage>, reg_param: Option<f64>| {
            let mut c = cfg(2, 2, Covariance::Full);
            c.shrinkage = shrinkage;
            EwClass::with_opts(
                c,
                EwClassOpts {
                    reg_param,
                    ..EwClassOpts::default()
                },
            )
        };
        assert!(with(Some(crate::Shrinkage::Oas), None).is_ok());
        assert!(with(None, Some(0.1)).is_ok());
        for sh in [
            crate::Shrinkage::Oas,
            crate::Shrinkage::LedoitWolf,
            crate::Shrinkage::Fixed {
                intensity: 0.2,
                target: None,
            },
        ] {
            let e = with(Some(sh), Some(0.1)).expect_err("both are refused");
            assert!(
                e.to_string()
                    .contains("shrinkage and reg_param cannot both be set"),
                "{e}"
            );
        }
    }

    /// A state with fewer classes than the cfg is refused, where it loaded
    /// and panicked on the first `step` (review 2026-09-18, B3).
    #[test]
    fn a_state_of_the_wrong_shape_is_refused() {
        use crate::{ModelState, OnlineModel, StateError};
        let m = EwClass::new(cfg(2, 2, Covariance::Full)).unwrap();
        let mut s = m.state();
        let ModelState::EwClass(inner) = &mut s.model else {
            unreachable!()
        };
        inner.classes.pop();
        match EwClass::restore(&s) {
            Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{e}"),
            other => panic!("{other:?}"),
        }
    }

    /// A windowed state's snapshots are held to the cfg's shape: one whose
    /// boundary snapshot is a class short loaded, `view()` zipped the
    /// classes with the short snapshot, and `score` read `weights[2]` of a
    /// two-entry vector on the first row; one whose class moments are
    /// another width, or whose weight is not a number, loaded too (review
    /// 2026-10-06, CE3).
    #[test]
    fn a_window_snapshot_of_the_wrong_shape_is_refused() {
        use crate::{ModelState, OnlineModel, StateError};
        let mut c = cfg(2, 3, Covariance::Diagonal);
        c.window = Some(30.0);
        c.max_rows_between_snapshots = Some(1);
        let mut m = EwClass::new(c).unwrap();
        let mut s = 5u64;
        for i in 0..60 {
            let label = ((lcg(&mut s) + 1.0) * 1.5).floor().min(2.0);
            let x = [lcg(&mut s), lcg(&mut s)];
            m.step(&x, &[Some(label)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        assert!(m.view().is_some(), "rows have aged out of the window");
        assert!(EwClass::restore(&m.state()).is_ok(), "the state as saved");
        type Damage<'a> = (&'a str, &'a dyn Fn(&mut ClassMoments));
        let damage: [Damage; 5] = [
            ("a class short", &|snap| {
                snap.diag_classes.pop();
            }),
            ("a class of another width", &|snap| {
                let wide = EwCovDiag::with_precision_prior(5, 1.0).unwrap();
                snap.diag_classes[0] = crate::DiagMoments::of(&wide, 1.0);
            }),
            ("a whole matrix beside the diagonals", &|snap| {
                snap.classes.push(crate::Moments::of(&EwCov::new(2), 1.0));
            }),
            ("whole matrices in place of the diagonals", &|snap| {
                snap.diag_classes.clear();
                snap.classes = vec![crate::Moments::of(&EwCov::new(2), 1.0); 3];
            }),
            ("a weight that is not a number", &|snap| {
                snap.n_eff = f64::NAN
            }),
        ];
        for (what, f) in damage {
            let mut state = m.state();
            let ModelState::EwClass(inner) = &mut state.model else {
                unreachable!()
            };
            inner
                .win
                .as_mut()
                .unwrap()
                .snaps
                .edit()
                .iter_mut()
                .for_each(f);
            match EwClass::restore(&state) {
                Err(StateError::Invalid(e)) => {
                    assert!(
                        e.contains("snapshots") && e.contains("wrong shape"),
                        "{what}: {e}"
                    );
                }
                Ok(mut back) => {
                    back.step(&[0.1, 0.2], &[None], 1.0, 1.0);
                    panic!("{what}: loaded and was read");
                }
                Err(e) => panic!("{what}: {e}"),
            }
        }
    }

    impl EwClass {
        /// Class `c`'s means and its co-moments as kept: the whole matrix
        /// under `full` and `tied`, the diagonal under `diagonal`.
        fn moments_of(&self, c: usize) -> (Vec<f64>, Vec<f64>) {
            match self.classes.get(c) {
                Some(cov) => (cov.means().to_vec(), cov.comoments().to_full()),
                None => {
                    let cov = &self.diag_classes[c];
                    (cov.means().to_vec(), cov.comoments().to_vec())
                }
            }
        }
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// After a gap that empties the window, `n_eff` is 0 exactly, not the
    /// rounding crumb the truncating subtraction leaves (review 2026-09-18,
    /// S4).
    #[test]
    fn a_gap_that_empties_the_window_leaves_n_eff_exactly_zero() {
        let mut c = cfg(2, 2, Covariance::Diagonal);
        c.decay = Decay::Halflife(25.0);
        c.window = Some(70.0);
        c.max_rows_between_snapshots = Some(1);
        let mut m = EwClass::new(c).unwrap();
        let mut s = 11u64;
        for i in 0..40 {
            let label = f64::from(lcg(&mut s) > 0.0);
            let x = [lcg(&mut s), lcg(&mut s)];
            let d = if i == 0 { 0.0 } else { 2.0 };
            crate::OnlineModel::step(&mut m, &x, &[Some(label)], d, 1.0);
        }
        for _ in 0..60 {
            crate::OnlineModel::step(&mut m, &[0.0, 0.0], &[None], 2.0, 0.0);
        }
        assert_eq!(m.n_eff(), 0.0, "n_eff is a crumb, not 0");
    }

    /// Under a `window` the class means `coefficients` reports -- `coef`,
    /// and `ModelBank.coef()` -- are the window's, as the weights, the
    /// scores and `n_eff` are, and a class with no row inside the window
    /// has none. They read every row the model had learned (review round
    /// 4, CE1). Class 0's first feature is 0 for 60 rows and 5 after, and
    /// class 1 stops at row 60; a window of 30 rows at row 119 holds class
    /// 0 at 5 alone, where the whole history's mean is 2.5.
    #[test]
    fn the_class_means_under_a_window_are_the_windows() {
        for covariance in [Covariance::Full, Covariance::Diagonal] {
            let mut c = cfg(2, 2, covariance);
            c.decay = Decay::Halflife(1e6);
            c.window = Some(30.0);
            let mut m = EwClass::new(c).unwrap();
            let mut s = 23u64;
            for i in 0..120 {
                let (label, x0) = match i {
                    0..60 if i % 2 == 1 => (1.0, 2.0 + lcg(&mut s)),
                    0..60 => (0.0, 0.0),
                    _ => (0.0, 5.0),
                };
                OnlineModel::step(
                    &mut m,
                    &[x0, lcg(&mut s)],
                    &[Some(label)],
                    if i == 0 { 0.0 } else { 1.0 },
                    1.0,
                );
            }
            assert!(m.view().is_some(), "rows have aged out of the window");
            let means = m.coefficients();
            assert_eq!(means[0][0], 5.0, "{covariance:?}: {means:?}");
            assert!(means[0][1].is_finite(), "{covariance:?}: {means:?}");
            assert!(
                means[1].iter().all(|v| v.is_nan()),
                "{covariance:?}: a class with no row inside the window: {means:?}"
            );
            assert_eq!(m.class_weights()[1], 0.0, "{covariance:?}");
        }
    }

    /// A feature that held one value over every row inside the window has no
    /// spread there in any class, and the window's class covariances say so
    /// exactly, where the subtraction left a remainder at the level of the
    /// feature (docs/PLAN.md tasks 94 and 110; `ew_cov`'s window has the same
    /// test). The other feature keeps its spread.
    #[test]
    fn the_window_reads_a_held_feature_as_no_spread_in_every_class() {
        for covariance in [Covariance::Full, Covariance::Diagonal] {
            let mut c = cfg(2, 2, covariance);
            c.decay = Decay::Halflife(10.0);
            c.window = Some(30.0);
            let mut m = EwClass::new(c).unwrap();
            let mut s = 9u64;
            for i in 0..120 {
                let x1 = if i < 60 {
                    1e6 + lcg(&mut s)
                } else {
                    1e6 + 0.37
                };
                let label = f64::from(i % 2 == 0);
                OnlineModel::step(
                    &mut m,
                    &[lcg(&mut s), x1],
                    &[Some(label)],
                    if i == 0 { 0.0 } else { 1.0 },
                    1.0,
                );
            }
            let view = m.view().expect("rows have aged out of the window");
            for (class, cov) in view.classes.iter().enumerate() {
                assert_eq!(cov.var(1), 0.0, "{covariance:?}, class {class}");
                assert_eq!(cov.cov(0, 1), 0.0, "{covariance:?}, class {class}");
                assert!(cov.var(0) > 0.0, "{covariance:?}, class {class}");
            }
            for (class, cov) in view.diag.iter().enumerate() {
                assert_eq!(cov.var(1), 0.0, "{covariance:?}, class {class}");
                assert!(cov.var(0) > 0.0, "{covariance:?}, class {class}");
            }
            assert_eq!(view.classes.len() + view.diag.len(), 2, "{covariance:?}");
        }
    }

    /// Under a `window` a class's factor is good for one row: the window's
    /// truncated covariance moves on every row, the classes that learned
    /// nothing included, so a model whose cache is emptied before each row
    /// -- every factor taken afresh from the moments as they stand -- gives
    /// every output to the bit (task 307: a cache that kept the classes'
    /// factors across rows read them a row stale).
    #[test]
    fn under_a_window_no_factor_outlives_its_row() {
        let c = EwClassCfg {
            window: Some(30.0),
            ..cfg(3, 3, Covariance::Full)
        };
        let mut m = EwClass::new(c).unwrap();
        let mut windowed = 0;
        for (i, r) in stream(300, 3, 3, 29).iter().enumerate() {
            let mut cold = m.clone();
            cold.factors = Factors::default();
            let y = [r.label.map(|c| c as f64)];
            let a = m.step(&r.x, &y, r.d, r.w);
            let b = cold.step(&r.x, &y, r.d, r.w);
            let bits = |v: &[f64]| v.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&a.pred), bits(&b.pred), "row {i}");
            let probe = [0.3, -0.2, 0.1];
            assert_eq!(
                bits(&m.predict(&probe, 1.0).pred),
                bits(&cold.predict(&probe, 1.0).pred),
                "row {i}: predict"
            );
            windowed += usize::from(m.view().is_some() && a.pred[0].is_finite());
        }
        assert!(
            windowed > 200,
            "{windowed} rows scored on a truncated window"
        );
    }

    /// The step's kept buffers -- under a `window` each class's view of it,
    /// written over from row to row, and under `shared` the pooled matrix
    /// and its factorization's working space -- score every row as buffers
    /// made afresh do, to the bit, in every covariance shape, through
    /// windows a gap empties of a class (task 374).
    #[test]
    fn the_kept_view_and_buffers_score_as_fresh_ones() {
        for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
            for window in [None, Some(6.0), Some(30.0)] {
                let c = EwClassCfg {
                    window,
                    ..cfg(3, 3, covariance)
                };
                let mut kept = EwClass::new(c).unwrap();
                let mut fresh = kept.clone();
                let mut viewed = 0;
                for (i, r) in stream(400, 3, 3, 23).iter().enumerate() {
                    fresh.work = ScoreWork::default();
                    let view = kept.work.view.get();
                    viewed += usize::from(!view.classes.is_empty() || !view.diag.is_empty());
                    let y = [r.label.map(|c| c as f64)];
                    let a = kept.step(&r.x, &y, r.d, r.w);
                    let b = fresh.step(&r.x, &y, r.d, r.w);
                    let bits = |v: &[f64]| v.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
                    let what = format!("{covariance:?}, window {window:?}, row {i}");
                    assert_eq!(bits(&a.pred), bits(&b.pred), "{what}");
                    assert_eq!(a.n_eff.to_bits(), b.n_eff.to_bits(), "{what}");
                }
                assert_eq!(
                    viewed > 300,
                    window.is_some(),
                    "{covariance:?}, {window:?}: {viewed}"
                );
                assert_eq!(kept, fresh);
                assert_eq!(
                    format!("{:?}", kept.state()),
                    format!("{:?}", fresh.state())
                );
            }
        }
    }

    /// The factors built in the cache's kept working space -- the factors
    /// the learned rows dropped, and faer's scratch -- are the ones a cache
    /// built afresh gives, to the bit: every output of every row, without a
    /// window and under one, which drops every factor on every row, and the
    /// state's `Debug`, which shows none of the working space (task 298).
    /// The kept model writes over a dropped factor on most learned rows.
    #[test]
    fn factors_built_in_the_kept_working_space_are_the_fresh_ones() {
        for window in [None, Some(30.0)] {
            let c = EwClassCfg {
                window,
                ..cfg(3, 3, Covariance::Full)
            };
            let mut kept = plug_in(c);
            let mut fresh = kept.clone();
            let mut written_over = 0;
            for (i, r) in stream(500, 3, 3, 17).iter().enumerate() {
                fresh.factors.work = FactorWork::default();
                written_over += usize::from(kept.factors.work.kept() > 0);
                let y = [r.label.map(|c| c as f64)];
                let a = kept.step(&r.x, &y, r.d, r.w);
                let b = fresh.step(&r.x, &y, r.d, r.w);
                let bits = |v: &[f64]| v.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&a.pred), bits(&b.pred), "window {window:?}, row {i}");
            }
            assert!(written_over > 250, "window {window:?}: {written_over}");
            assert_eq!(
                format!("{:?}", kept.state()),
                format!("{:?}", fresh.state())
            );
            let shown = format!("{kept:?}");
            assert!(shown.contains("factors: Factors(") && !shown.contains("FactorWork"));
        }
    }

    /// A `diagonal` model keeps each class's variances alone, and each
    /// window snapshot's, and no matrix. A `diagonal` state of schema 64,
    /// which kept whole matrices in the model and in its snapshots, loads as
    /// their diagonals (no frozen fixture holds one: the schema-65 set that
    /// did, of the same layout, went with the unreleased schemas in task
    /// 791); the same layout at schema 67, one holding both lists, or a whole
    /// shape holding diagonals, is refused (task 327).
    #[test]
    fn a_diagonal_state_keeps_its_variances_and_an_old_one_loads_as_them() {
        use crate::{ModelState, StateError};
        let mut c = cfg(3, 2, Covariance::Diagonal);
        c.window = Some(20.0);
        c.max_rows_between_snapshots = Some(1);
        let mut m = EwClass::new(c).unwrap();
        let mut s = 7u64;
        for i in 0..50 {
            let x = [lcg(&mut s), lcg(&mut s), 3.0 + lcg(&mut s)];
            m.step(
                &x,
                &[Some(f64::from(i % 2))],
                if i == 0 { 0.0 } else { 1.0 },
                1.0,
            );
        }
        assert!(m.classes.is_empty() && m.diag_classes.len() == 2);
        for c in 0..2 {
            assert!(std::ptr::eq(m.class_diag(c).unwrap(), &m.diag_classes[c]));
            assert!(m.class_cov(c).is_none());
        }
        assert!(m.class_diag(2).is_none());
        let full = EwClass::new(cfg(3, 2, Covariance::Full)).unwrap();
        assert!(full.class_diag(0).is_none() && full.class_cov(0).is_some());
        let snaps = &m.win.as_ref().unwrap().snaps;
        assert!(snaps.iter().count() > 3);
        assert!(
            snaps
                .iter()
                .all(|s| s.classes.is_empty() && s.diag_classes.len() == 2)
        );
        let whole: Vec<EwCov> = (0..2)
            .map(|i| {
                EwCov::from_moments(3, 1.5 + i as f64, &[0.5, 1.0, -1.0], &[2.0; 9], 0.1).unwrap()
            })
            .collect();
        let snap = crate::Moments::of(&whole[0], 0.5);
        let old = |schema: u32, edit: &dyn Fn(&mut EwClass)| {
            let mut s = m.state();
            s.schema_version = schema;
            let ModelState::EwClass(inner) = &mut s.model else {
                unreachable!()
            };
            edit(inner);
            EwClass::restore(&s)
        };
        let as_64 = |e: &mut EwClass| {
            e.diag_classes.clear();
            e.classes = whole.clone();
            for s in e.win.as_mut().unwrap().snaps.edit().iter_mut() {
                s.diag_classes.clear();
                s.classes = vec![snap.clone(); 2];
            }
        };
        let back = old(64, &as_64).unwrap();
        assert!(back.classes.is_empty());
        let want: Vec<EwCovDiag> = whole.iter().map(EwCovDiag::of).collect();
        assert_eq!(back.diag_classes, want);
        let part = crate::DiagMoments::of_full(&snap);
        for s in back.win.as_ref().unwrap().snaps.iter() {
            assert!(s.classes.is_empty());
            assert_eq!(s.diag_classes, vec![part.clone(); 2]);
        }
        // A class still holding a block of rows is no whole matrix: it
        // does not load as a diagonal, and the state is refused.
        let mut pending = whole[1].clone();
        pending.set_block_rows(4);
        pending.update(&[0.5, 0.5, 0.5], 1.0, 1.0);
        assert!(pending.has_pending() && pending.has_shape(3));
        type Edit<'a> = (u32, &'a dyn Fn(&mut EwClass));
        let refused: [Edit; 6] = [
            (67, &as_64),
            (67, &|e| e.classes = whole.clone()),
            (67, &|e| {
                e.diag_classes.pop();
            }),
            (64, &|e| e.cfg.covariance = Covariance::Full),
            (64, &|e| {
                as_64(e);
                e.classes[1] = pending.clone();
            }),
            (67, &|e| {
                let mut snaps = e.win.as_mut().unwrap().snaps.edit();
                snaps.iter_mut().nth(1).unwrap().diag_classes[0].v.pop();
            }),
        ];
        for (i, (schema, edit)) in refused.into_iter().enumerate() {
            match old(schema, edit) {
                Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{i}: {e}"),
                other => panic!("{i}: {other:?}"),
            }
        }
    }

    /// The model under scikit-learn's plug-in Gaussians at their
    /// regularizer's 0, where the class matrices are the ones without it.
    fn plug_in(cfg: EwClassCfg) -> EwClass {
        let opts = match cfg.covariance {
            Covariance::Diagonal => EwClassOpts {
                var_smoothing: Some(0.0),
                ..Default::default()
            },
            _ => EwClassOpts {
                reg_param: Some(0.0),
                ..Default::default()
            },
        };
        EwClass::with_opts(cfg, opts).unwrap()
    }

    fn cfg(k: usize, nc: usize, covariance: Covariance) -> EwClassCfg {
        EwClassCfg {
            n_features: k,
            n_classes: nc,
            decay: Decay::Halflife(30.0),
            min_weight: 0.0,
            covariance,
            precision_prior: 0.1,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            shrinkage: None,
        }
    }

    struct Row {
        x: Vec<f64>,
        label: Option<usize>,
        d: f64,
        w: f64,
    }

    /// A random stream of `n` rows over `nc` classes with distinct means,
    /// with unlabelled rows, zero weights and uneven clock gaps mixed in.
    fn stream(n: usize, k: usize, nc: usize, seed: u64) -> Vec<Row> {
        let mut s = seed;
        (0..n)
            .map(|i| {
                let c = ((lcg(&mut s) + 1.0) * 0.5 * nc as f64).floor() as usize % nc;
                let x: Vec<f64> = (0..k)
                    .map(|j| 2.0 * (c as f64) * (j as f64 + 1.0) + lcg(&mut s))
                    .collect();
                let u = lcg(&mut s);
                let label = if u > 0.6 { None } else { Some(c) };
                let w = if u < -0.8 {
                    0.0
                } else {
                    0.5 + 0.5 * (lcg(&mut s) + 1.0)
                };
                let d = if i == 0 {
                    0.0
                } else {
                    0.5 + (lcg(&mut s) + 1.0)
                };
                Row { x, label, d, w }
            })
            .collect()
    }

    /// The posteriors at `x` from scratch: explicit decayed weights per row,
    /// the per-class prior scale by its own recursion, and the log-density
    /// from the test oracle (`crate::oracle`): `ln det` from faer's
    /// eigenvalues, the quadratic form from its LU. Shares no code with the
    /// model, whose densities go through `solve.rs`'s Cholesky.
    fn oracle(rows: &[Row], upto: usize, cfg: &EwClassCfg, x: &[f64]) -> Option<Vec<f64>> {
        let k = cfg.n_features;
        let nc = cfg.n_classes;
        let lams: Vec<f64> = rows[..upto].iter().map(|r| cfg.decay.factor(r.d)).collect();
        // n_eff over every accepted row (weight 0 rows learn nothing).
        let mut n_eff = 0.0;
        for (r, &lam) in rows[..upto].iter().zip(&lams) {
            n_eff = lam * n_eff + if r.w > 0.0 { r.w } else { 0.0 };
        }
        if n_eff < cfg.min_weight {
            return None;
        }
        // Per-class moments from the explicit weights.
        let mut n = vec![0.0; nc];
        let mut mu = vec![vec![0.0; k]; nc];
        let mut cov = vec![vec![0.0; k * k]; nc];
        let mut scale = vec![1.0; nc];
        let mut n_run = vec![0.0; nc];
        for (i, r) in rows[..upto].iter().enumerate() {
            let lam = lams[i];
            for c in 0..nc {
                let is_row = r.label == Some(c) && r.w > 0.0;
                let w_new = lam * n_run[c] + if is_row { r.w } else { 0.0 };
                if is_row && w_new > 0.0 {
                    let a = lam * n_run[c] / w_new;
                    scale[c] = if a <= 0.0 { 1.0 } else { scale[c] * a };
                }
                n_run[c] = w_new;
            }
            if let Some(c) = r.label
                && r.w > 0.0
            {
                let wt: f64 = r.w * lams[i + 1..].iter().product::<f64>();
                n[c] += wt;
                for (m, xj) in mu[c].iter_mut().zip(&r.x) {
                    *m += wt * xj;
                }
            }
        }
        for c in 0..nc {
            if n[c] > 0.0 {
                for m in mu[c].iter_mut() {
                    *m /= n[c];
                }
            }
        }
        for (i, r) in rows[..upto].iter().enumerate() {
            if let Some(c) = r.label
                && r.w > 0.0
            {
                let wt: f64 = r.w * lams[i + 1..].iter().product::<f64>();
                for a in 0..k {
                    for b in 0..k {
                        cov[c][a * k + b] += wt * (r.x[a] - mu[c][a]) * (r.x[b] - mu[c][b]);
                    }
                }
            }
        }
        for c in 0..nc {
            if n[c] > 0.0 {
                for v in cov[c].iter_mut() {
                    *v /= n[c];
                }
            }
        }
        let total: f64 = n.iter().sum();
        if total <= 0.0 {
            return None;
        }
        let pooled: Vec<f64> = (0..k * k)
            .map(|ij| {
                (0..nc)
                    .filter(|&c| n[c] > 0.0)
                    .map(|c| {
                        n[c] / total
                            * (cov[c][ij]
                                + if ij / k == ij % k {
                                    cfg.precision_prior * scale[c]
                                } else {
                                    0.0
                                })
                    })
                    .sum()
            })
            .collect();
        let mut ell = vec![f64::NEG_INFINITY; nc];
        for c in 0..nc {
            if n[c] <= 0.0 {
                continue;
            }
            let ridge = cfg.precision_prior * scale[c];
            let m: Vec<f64> = match cfg.covariance {
                Covariance::Full => (0..k * k)
                    .map(|ij| cov[c][ij] + if ij / k == ij % k { ridge } else { 0.0 })
                    .collect(),
                Covariance::Shared => pooled.clone(),
                Covariance::Diagonal => (0..k * k)
                    .map(|ij| {
                        if ij / k == ij % k {
                            cov[c][ij] + ridge
                        } else {
                            0.0
                        }
                    })
                    .collect(),
            };
            let d: Vec<f64> = (0..k).map(|j| x[j] - mu[c][j]).collect();
            ell[c] = (n[c] / total).ln()
                - 0.5 * crate::oracle::log_det(&m)
                - 0.5 * crate::oracle::quad_form(&m, &d);
        }
        let top = ell.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = ell.iter().map(|l| (l - top).exp()).sum();
        let best = (0..nc).find(|&c| ell[c] == top).unwrap();
        let mut out = vec![best as f64];
        out.extend(ell.iter().map(|l| (l - top).exp() / z));
        Some(out)
    }

    /// The most each posterior of [`oracle`] and the model's may part
    /// (docs/PLAN.md task 274), to first order, `tracks` each class's
    /// moments' rounding along the model's run
    /// ([`crate::ewcov::rounding::Rounding`], decayed by the same factors
    /// the definition's weights are products of):
    ///
    /// - each class's score `ℓ_c = ln(n_c/Σn) − ½ ln det M_c − ½ q_c` moves
    ///   by its matrix's errors, `Σ|M⁻¹|∘ΔM` in `ln det` and `|y|ᵀΔM|y|` in
    ///   `q` (`y = M⁻¹d`), its deviation's `2|y|ᵀΔd`, its weight's share and
    ///   the platform's `ln`, on each side: the model's moments from the
    ///   tracks and its Cholesky ([`oracle::cholesky_log_det_error`],
    ///   [`oracle::quad_error`]); the definition's sums -- each weight a
    ///   product of `age` decay factors, `(age + 3)u` of each term with its
    ///   products, every addition `u` of its partial sum, the quotient by
    ///   `n_c` and `n_c`'s own -- and the oracle's eigenvalues and LU
    ///   ([`oracle::log_det_error`], [`oracle::quad_form_error`]); the
    ///   shared shape pools the matrices by their shares, and the diagonal
    ///   one reads `Σ ln vᵢ` and `Σ dᵢ²/vᵢ` on both sides;
    /// - a posterior `p_c = e^(ℓ_c − ℓ_max)/Σ` moves by `p_c(|Δℓ_c| +
    ///   Σ_d p_d|Δℓ_d|)`, and each side's exponentials (the platform's),
    ///   sum and quotient round.
    fn oracle_bound(
        rows: &[Row],
        upto: usize,
        cfg: &EwClassCfg,
        x: &[f64],
        tracks: &[crate::ewcov::rounding::Rounding],
    ) -> Option<Vec<f64>> {
        use crate::oracle::{self, LIBM, U, abs_form, gamma};
        let k = cfg.n_features;
        let nc = cfg.n_classes;
        let want = oracle(rows, upto, cfg, x)?;
        let lams: Vec<f64> = rows[..upto].iter().map(|r| cfg.decay.factor(r.d)).collect();
        // The definition's moments and their rounding.
        let mut n = vec![0.0; nc];
        let mut en = vec![0.0; nc];
        let mut mu = vec![vec![0.0; k]; nc];
        let mut emu = vec![vec![0.0; k]; nc];
        let mut scale = vec![1.0; nc];
        let mut n_run = vec![0.0; nc];
        let age = |i: usize| (upto - 1 - i) as f64;
        for (i, r) in rows[..upto].iter().enumerate() {
            let lam = lams[i];
            for c in 0..nc {
                let is_row = r.label == Some(c) && r.w > 0.0;
                let w_new = lam * n_run[c] + if is_row { r.w } else { 0.0 };
                if is_row && w_new > 0.0 {
                    let a = lam * n_run[c] / w_new;
                    scale[c] = if a <= 0.0 { 1.0 } else { scale[c] * a };
                }
                n_run[c] = w_new;
            }
            if let Some(c) = r.label
                && r.w > 0.0
            {
                let wt: f64 = r.w * lams[i + 1..].iter().product::<f64>();
                n[c] += wt;
                en[c] += (age(i) + 1.0) * U * wt + U * n[c];
                for j in 0..k {
                    mu[c][j] += wt * r.x[j];
                    emu[c][j] += (age(i) + 2.0) * U * (wt * r.x[j]).abs() + U * mu[c][j].abs();
                }
            }
        }
        for c in 0..nc {
            if n[c] > 0.0 {
                for j in 0..k {
                    mu[c][j] /= n[c];
                    emu[c][j] = emu[c][j] / n[c] + mu[c][j].abs() * (en[c] / n[c] + U);
                }
            }
        }
        let mut cov = vec![vec![0.0; k * k]; nc];
        let mut ecov = vec![vec![0.0; k * k]; nc];
        for (i, r) in rows[..upto].iter().enumerate() {
            if let Some(c) = r.label
                && r.w > 0.0
            {
                let wt: f64 = r.w * lams[i + 1..].iter().product::<f64>();
                for a in 0..k {
                    for b in 0..k {
                        let t = wt * (r.x[a] - mu[c][a]) * (r.x[b] - mu[c][b]);
                        cov[c][a * k + b] += t;
                        ecov[c][a * k + b] +=
                            (age(i) + 4.0) * U * t.abs() + U * cov[c][a * k + b].abs();
                    }
                }
            }
        }
        for c in 0..nc {
            if n[c] > 0.0 {
                for ab in 0..k * k {
                    cov[c][ab] /= n[c];
                    ecov[c][ab] = ecov[c][ab] / n[c] + cov[c][ab].abs() * (en[c] / n[c] + U);
                    // A deviation from a computed mean is off it only to
                    // second order (`Σ w(x − μ) = 0`).
                    ecov[c][ab] += emu[c][ab / k] * emu[c][ab % k];
                }
            }
        }
        let total: f64 = n.iter().sum();
        let etotal = en.iter().sum::<f64>() + gamma(nc) * total;
        let ltotal: f64 = tracks.iter().map(|t| t.w).sum();
        let eltotal = tracks.iter().map(|t| t.ew * t.w).sum::<f64>() + gamma(nc) * ltotal;
        // Each class's matrix, deviation and their errors on both sides.
        let seen: Vec<usize> = (0..nc).filter(|&c| n[c] > 0.0).collect();
        let share_err = |c: usize| -> f64 {
            en[c] / n[c] + etotal / total + tracks[c].ew + eltotal / ltotal + 4.0 * U
        };
        let mats = |c: usize| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
            // (M, ΔM model, ΔM test)
            let ridge_of = |cc: usize| cfg.precision_prior * scale[cc];
            let own = |cc: usize| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
                let m: Vec<f64> = (0..k * k)
                    .map(|ij| cov[cc][ij] + if ij / k == ij % k { ridge_of(cc) } else { 0.0 })
                    .collect();
                let dl: Vec<f64> = (0..k * k)
                    .map(|ij| {
                        tracks[cc].ec[ij]
                            + if ij / k == ij % k {
                                U * m[ij].abs()
                            } else {
                                0.0
                            }
                    })
                    .collect();
                let dt: Vec<f64> = (0..k * k)
                    .map(|ij| {
                        ecov[cc][ij]
                            + if ij / k == ij % k {
                                U * m[ij].abs()
                            } else {
                                0.0
                            }
                    })
                    .collect();
                (m, dl, dt)
            };
            match cfg.covariance {
                Covariance::Full | Covariance::Diagonal => {
                    let (mut m, mut dl, mut dt) = own(c);
                    if cfg.covariance == Covariance::Diagonal {
                        for ij in 0..k * k {
                            if ij / k != ij % k {
                                m[ij] = 0.0;
                                dl[ij] = 0.0;
                                dt[ij] = 0.0;
                            }
                        }
                    }
                    (m, dl, dt)
                }
                Covariance::Shared => {
                    let (mut m, mut dl, mut dt) =
                        (vec![0.0; k * k], vec![0.0; k * k], vec![0.0; k * k]);
                    for &cc in &seen {
                        let pi = n[cc] / total;
                        let (mc, dlc, dtc) = own(cc);
                        let dpi = pi * share_err(cc);
                        for ij in 0..k * k {
                            m[ij] += pi * mc[ij];
                            let r = 3.0 * U * (pi * mc[ij]).abs();
                            dl[ij] += pi * dlc[ij] + mc[ij].abs() * dpi + r;
                            dt[ij] += pi * dtc[ij] + mc[ij].abs() * dpi + r;
                        }
                    }
                    (m, dl, dt)
                }
            }
        };
        let mut dell = vec![0.0; nc];
        for &c in &seen {
            let (m, dl, dt) = mats(c);
            let d: Vec<f64> = (0..k).map(|j| x[j] - mu[c][j]).collect();
            let dd_l: Vec<f64> = (0..k)
                .map(|j| tracks[c].em[j] + 2.0 * U * d[j].abs())
                .collect();
            let dd_t: Vec<f64> = (0..k).map(|j| emu[c][j] + U * d[j].abs()).collect();
            let inv = oracle::inverse(&m);
            let y = oracle::solve(&m, &d);
            let tr_err = |dm: &[f64]| -> f64 { inv.iter().zip(dm).map(|(a, b)| a.abs() * b).sum() };
            let (ld, q) = match cfg.covariance {
                Covariance::Diagonal => {
                    // `Σ ln vᵢ` and `Σ dᵢ²/vᵢ`, summed in order on each side:
                    // the model's by hand, the oracle's by its eigenvalues
                    // and LU of the diagonal matrix.
                    let lv: f64 = (0..k).map(|j| m[j * (k + 1)].ln().abs()).sum();
                    let qv: f64 = (0..k).map(|j| d[j] * d[j] / m[j * (k + 1)]).sum();
                    let model = (LIBM * U + gamma(k)) * lv + gamma(k + 2) * qv;
                    (
                        oracle::log_det_error(&m) + model,
                        oracle::quad_form_error(&m, &d),
                    )
                }
                _ => (
                    oracle::cholesky_log_det_error(&m) + oracle::log_det_error(&m),
                    oracle::quad_error(&m, &d, &oracle::cholesky_backward(&m))
                        + oracle::quad_form_error(&m, &d),
                ),
            };
            let both: Vec<f64> = dl.iter().zip(&dt).map(|(a, b)| a + b).collect();
            let dlogdet = ld + tr_err(&both);
            let dq = q
                + abs_form(&y, &both, &y)
                + 2.0
                    * y.iter()
                        .zip(dd_l.iter().zip(&dd_t))
                        .map(|(yi, (a, b))| yi.abs() * (a + b))
                        .sum::<f64>();
            let lpi = (n[c] / total).ln().abs();
            dell[c] = share_err(c)
                + 2.0 * (LIBM * U * lpi + 3.0 * U * (lpi + 0.5 * dlogdet.abs()))
                + 0.5 * dlogdet
                + 0.5 * dq;
        }
        let p = &want[1..];
        let spread: f64 = seen.iter().map(|&c| p[c] * dell[c]).sum();
        let bound = std::iter::once(0.0)
            .chain((0..nc).map(|c| {
                if n[c] > 0.0 {
                    p[c] * (dell[c] + spread) + 2.0 * p[c] * (2.0 * LIBM * U + gamma(nc) + U)
                } else {
                    0.0
                }
            }))
            .collect();
        Some(bound)
    }

    /// Bitwise equality, so NaN slots compare equal to NaN slots.
    fn same_bits(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    fn close(a: &[f64], b: &[f64], tol: f64) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(p, q)| (p.is_nan() && q.is_nan()) || (p - q).abs() <= tol * (1.0 + q.abs()))
    }

    #[test]
    fn every_shape_matches_the_from_scratch_oracle() {
        for shape in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
            let cfg = cfg(3, 3, shape);
            let rows = stream(400, 3, 3, 7);
            let mut m = plug_in(cfg.clone());
            // Each class's moments' rounding along the model's run (task
            // 274), each decayed by the factors the definition's weights
            // are products of: the class's row updates it, any other row
            // ages it.
            let mut tracks = vec![crate::ewcov::rounding::Rounding::new(3, 0.0); 3];
            for (i, r) in rows.iter().enumerate() {
                let y = r.label.map(|c| c as f64);
                let step = m.step(&r.x, &[y], r.d, r.w);
                let want = oracle(&rows, i, &cfg, &r.x).unwrap_or(vec![f64::NAN; 4]);
                // Task 274: the class is the definition's, and each
                // posterior within [`oracle_bound`], where it was `1e-9`
                // relative to `1 + |p|`.
                // Measured on aarch64 (macOS): at most 0.029 (full), 0.012 (shared) and 0.058
                // (diagonal) of the bound.
                match oracle_bound(&rows, i, &cfg, &r.x, &tracks) {
                    Some(bound) => {
                        assert_eq!(step.pred[0], want[0], "{shape:?} row {i}: the class");
                        for c in 1..4 {
                            crate::oracle::assert_within(
                                step.pred[c],
                                want[c],
                                bound[c],
                                format_args!("{shape:?} posterior {c} at row {i}"),
                            );
                        }
                    }
                    None => assert!(
                        same_bits(&step.pred, &want),
                        "{shape:?} row {i}: {:?} vs oracle {:?}",
                        step.pred,
                        want
                    ),
                }
                let lam = cfg.decay.factor(r.d);
                for (c, t) in tracks.iter_mut().enumerate() {
                    if r.label == Some(c) {
                        t.update(&r.x, lam, r.w);
                    } else {
                        t.decay(lam);
                    }
                }
                assert_eq!(step.pred.len(), 4);
                if step.pred[0].is_finite() {
                    let s: f64 = step.pred[1..].iter().sum();
                    assert!((s - 1.0).abs() < 1e-12, "{shape:?} row {i}: sum {s}");
                }
            }
            assert_eq!(m.solve_failures, 0);
        }
    }

    #[test]
    fn class_weights_and_means_follow_the_labelled_rows_only() {
        let cfg = cfg(2, 2, Covariance::Full);
        let rows = stream(200, 2, 2, 11);
        let mut m = EwClass::new(cfg.clone()).unwrap();
        let mut n = [0.0f64; 2];
        let mut n_eff = 0.0;
        for r in &rows {
            let lam = cfg.decay.factor(r.d);
            assert!((m.n_eff() - n_eff).abs() < 1e-12);
            let cw = m.class_weights();
            assert!((cw[0] - n[0]).abs() < 1e-12 && (cw[1] - n[1]).abs() < 1e-12);
            m.step(&r.x, &[r.label.map(|c| c as f64)], r.d, r.w);
            for (c, nc) in n.iter_mut().enumerate() {
                *nc = lam * *nc + if r.label == Some(c) { r.w } else { 0.0 };
            }
            n_eff = lam * n_eff + r.w;
        }
        // Unlabelled rows counted in n_eff but in no class.
        assert!(n_eff > n[0] + n[1]);
        let coef = m.coefficients();
        assert_eq!(coef.len(), 2);
        assert_eq!(coef[0], m.moments_of(0).0);
        assert_eq!(coef[1], m.moments_of(1).0);
    }

    #[test]
    fn shared_equals_full_when_the_classes_share_their_moments() {
        // Class 1 sees every class-0 row shifted by a constant, one tick
        // later, so the two centered co-moments and prior scales coincide
        // exactly and QDA is LDA.
        let mut full = plug_in(cfg(2, 2, Covariance::Full));
        let mut shared = plug_in(cfg(2, 2, Covariance::Shared));
        let mut s = 3u64;
        for i in 0..300 {
            let x = [lcg(&mut s), 0.5 * lcg(&mut s) + 0.3 * lcg(&mut s)];
            let d = if i == 0 { 0.0 } else { 1.0 };
            full.step(&x, &[Some(0.0)], d, 1.0);
            shared.step(&x, &[Some(0.0)], d, 1.0);
            let x1 = [x[0] + 1.5, x[1] - 0.7];
            full.step(&x1, &[Some(1.0)], 1.0, 1.0);
            shared.step(&x1, &[Some(1.0)], 1.0, 1.0);
        }
        assert!(close(&full.moments_of(0).1, &full.moments_of(1).1, 1e-12));
        for _ in 0..50 {
            let x = [2.0 * lcg(&mut s), 2.0 * lcg(&mut s)];
            let a = full.predict(&x, 1.0).pred;
            let b = shared.predict(&x, 1.0).pred;
            assert!(close(&a, &b, 1e-9), "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn diagonal_equals_full_when_the_features_are_uncorrelated() {
        // Symmetric rows with no decay: the centered co-moments are exactly
        // diagonal, so naive Bayes is QDA.
        let mut c = cfg(2, 2, Covariance::Full);
        c.decay = Decay::Halflife(f64::INFINITY);
        let mut full = plug_in(c.clone());
        c.covariance = Covariance::Diagonal;
        let mut diag = plug_in(c);
        let pattern = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]];
        for (label, shift) in [(0.0, 0.0), (1.0, 2.0)] {
            for (i, p) in pattern.iter().enumerate() {
                let x = [p[0] + shift, 3.0 * p[1] + shift];
                let d = if i == 0 && label == 0.0 { 0.0 } else { 1.0 };
                full.step(&x, &[Some(label)], d, 1.0);
                diag.step(&x, &[Some(label)], d, 1.0);
            }
        }
        for c in 0..2 {
            assert_eq!(full.class_cov(c).unwrap().cov(0, 1), 0.0);
        }
        let mut s = 5u64;
        for _ in 0..50 {
            let x = [3.0 * lcg(&mut s), 3.0 * lcg(&mut s)];
            let a = full.predict(&x, 1.0).pred;
            let b = diag.predict(&x, 1.0).pred;
            assert!(close(&a, &b, 1e-12), "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn a_class_no_row_has_carried_has_posterior_zero_and_none_is_null() {
        let mut m = plug_in(cfg(2, 3, Covariance::Full));
        // Nothing learned: null.
        let p = m.step(&[0.0, 0.0], &[Some(0.0)], 0.0, 1.0).pred;
        assert!(p.iter().all(|v| v.is_nan()));
        // One class seen: it takes everything.
        let p = m.step(&[0.1, 0.1], &[Some(2.0)], 1.0, 1.0).pred;
        assert_eq!(p, vec![0.0, 1.0, 0.0, 0.0]);
        // Two classes seen; class 1 has never been labelled.
        let p = m.step(&[5.0, 5.0], &[None], 1.0, 1.0).pred;
        assert_eq!(p[2], 0.0);
        assert!(p[1] > 0.0 && p[3] > 0.0 && ((p[1] + p[3]) - 1.0).abs() < 1e-15);
        assert_eq!(p[0], if p[1] >= p[3] { 0.0 } else { 2.0 });
        assert_eq!(m.class_weights()[1], 0.0);
        assert!(m.coefficients()[1].iter().all(|v| v.is_nan()));
    }

    #[test]
    fn unlabelled_rows_score_and_decay_but_do_not_learn() {
        let cfg = cfg(2, 2, Covariance::Full);
        let mut a = EwClass::new(cfg.clone()).unwrap();
        let mut b = EwClass::new(cfg.clone()).unwrap();
        for i in 0..20 {
            let x = [i as f64, -(i as f64)];
            let y = Some((i % 2) as f64);
            a.step(&x, &[y], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            b.step(&x, &[y], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        }
        let lam = cfg.decay.factor(1.0);
        let before = a.class_weights();
        // The unlabelled forms: no target, a null target, a non-integer, a
        // negative one, one past the last class, and non-finite ones.
        let unlabelled: Vec<Vec<Option<f64>>> = vec![
            vec![],
            vec![None],
            vec![Some(0.5)],
            vec![Some(-1.0)],
            vec![Some(2.0)],
            vec![Some(f64::NAN)],
            vec![Some(f64::INFINITY)],
        ];
        let scored = a.predict(&[3.0, -3.0], 1.0).pred;
        let mut ticks = 0;
        for y in &unlabelled {
            let s = a.step(&[3.0, -3.0], y, 1.0, 1.0);
            if ticks == 0 {
                assert_eq!(s.pred, scored);
            }
            ticks += 1;
            let w = a.class_weights();
            assert!((w[0] - before[0] * lam.powi(ticks)).abs() < 1e-12);
            assert!((w[1] - before[1] * lam.powi(ticks)).abs() < 1e-12);
            assert_eq!(a.moments_of(0), b.moments_of(0));
        }
        // n_eff counted every one of them; a zero-weight row only ticks.
        let n = a.n_eff();
        let s = a.step(&[3.0, -3.0], &[Some(1.0)], 1.0, 0.0);
        assert_eq!(s.n_eff, n);
        assert_eq!(a.n_eff(), lam * n);
        assert!((a.class_weights()[1] - before[1] * lam.powi(ticks + 1)).abs() < 1e-12);
        assert_eq!(a.moments_of(1).0, b.moments_of(1).0);
    }

    #[test]
    fn a_zero_weight_first_row_is_legal() {
        let mut m = EwClass::new(cfg(2, 2, Covariance::Full)).unwrap();
        let s = m.step(&[1.0, 2.0], &[Some(0.0)], 0.0, 0.0);
        assert_eq!(s.n_eff, 0.0);
        assert!(s.pred.iter().all(|v| v.is_nan()));
        assert_eq!(m.n_eff(), 0.0);
        assert_eq!(m.class_weights(), vec![0.0, 0.0]);
        // The next rows learn as if it never happened.
        m.step(&[1.0, 2.0], &[Some(0.0)], 1.0, 1.0);
        m.step(&[-1.0, -2.0], &[Some(1.0)], 1.0, 1.0);
        let p = m.predict(&[1.0, 2.0], 1.0).pred;
        assert_eq!(p[0], 0.0);
        assert!(p[1] > p[2] && p.iter().all(|v| v.is_finite()));
        assert_eq!(m.moments_of(0).0, &[1.0, 2.0]);
    }

    /// In every shape: the two that read a quadratic form, `full` and
    /// `shared`, never hand it the row, whose form would be NaN (task 181).
    #[test]
    fn a_non_finite_feature_row_ticks_the_clock_and_learns_nothing() {
        for covariance in [Covariance::Diagonal, Covariance::Full, Covariance::Shared] {
            let cfg = cfg(2, 2, covariance);
            let mut m = EwClass::new(cfg.clone()).unwrap();
            for i in 0..10 {
                let x = [i as f64, 1.0];
                m.step(
                    &x,
                    &[Some((i % 2) as f64)],
                    if i == 0 { 0.0 } else { 1.0 },
                    1.0,
                );
            }
            let before = m.clone();
            let s = m.step(&[f64::NAN, 1.0], &[Some(0.0)], 1.0, 1.0);
            assert!(s.pred.iter().all(|v| v.is_nan()), "{covariance:?}");
            let lam = cfg.decay.factor(1.0);
            assert_eq!(m.n_eff(), lam * before.n_eff(), "{covariance:?}");
            assert_eq!(
                m.class_weights()[0],
                lam * before.class_weights()[0],
                "{covariance:?}"
            );
            for c in 0..2 {
                assert_eq!(m.moments_of(c), before.moments_of(c), "{covariance:?}");
            }
            assert_eq!(m.solve_failures, 0, "{covariance:?}");
            let next = m.step(&[3.0, 1.2], &[Some(1.0)], 1.0, 1.0);
            assert!(next.pred.iter().all(|v| v.is_finite()), "{covariance:?}");
        }
    }

    #[test]
    fn min_periods_holds_every_output_back() {
        let mut c = cfg(2, 2, Covariance::Full);
        c.min_weight = 3.0;
        let mut m = EwClass::new(c).unwrap();
        let mut seen_nan = 0;
        for i in 0..6 {
            let s = m.step(
                &[i as f64, 1.0],
                &[Some((i % 2) as f64)],
                if i == 0 { 0.0 } else { 1.0 },
                1.0,
            );
            if s.n_eff < 3.0 {
                assert!(s.pred.iter().all(|v| v.is_nan()), "row {i}");
                seen_nan += 1;
            } else {
                assert!(s.pred.iter().all(|v| v.is_finite()), "row {i}");
            }
        }
        // n_eff before rows 0..3 is 0, 1, 1 + lam, 1 + lam + lam² < 3.
        assert_eq!(seen_nan, 4);
    }

    #[test]
    fn predict_is_the_step_and_state_round_trips() {
        for shape in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
            let rows = stream(150, 2, 3, 19);
            let mut m = EwClass::new(cfg(2, 3, shape)).unwrap();
            for (i, r) in rows.iter().enumerate() {
                let y = [r.label.map(|c| c as f64)];
                let p = m.predict(&r.x, r.d).pred;
                let s = m.step(&r.x, &y, r.d, r.w);
                assert!(
                    same_bits(&p, &s.pred),
                    "{shape:?} row {i}: {p:?} vs {:?}",
                    s.pred
                );
                if i == 75 {
                    let bytes = rmp_serde::to_vec(&m.state()).unwrap();
                    let back = EwClass::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
                    assert_eq!(back, m);
                }
            }
            let bytes = rmp_serde::to_vec(&m.state()).unwrap();
            let mut back = EwClass::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
            let more = stream(20, 2, 3, 23);
            for r in &more {
                let y = [r.label.map(|c| c as f64)];
                let (a, b) = (m.step(&r.x, &y, 1.0, r.w), back.step(&r.x, &y, 1.0, r.w));
                assert!(same_bits(&a.pred, &b.pred) && a.n_eff == b.n_eff);
            }
        }
    }

    /// A diagonal class's kept `Σ ln(v + r)` is the recomputed one to the
    /// bit: against a twin whose kept sums are dropped before every row (so
    /// every row recomputes them), over classes 2-10, features 1-40, zero
    /// weights, non-finite features, a label unseen for a long stretch, a
    /// save and load mid-stream (the sums are not saved: the loaded model
    /// rebuilds them) and a clone (which carries them).
    #[test]
    fn the_kept_log_variance_sum_is_the_recomputed_one_to_the_bit() {
        let bits = |v: &[f64]| v.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
        let mut reused = 0usize;
        for (case, (nc, k)) in [(2, 1), (2, 4), (3, 7), (5, 20), (7, 3), (10, 40), (10, 5)]
            .into_iter()
            .enumerate()
        {
            for (seed, halflife) in [(1u64, 30.0), (2, 3.0), (3, 400.0)] {
                let c = EwClassCfg {
                    decay: Decay::Halflife(halflife),
                    ..cfg(k, nc, Covariance::Diagonal)
                };
                let mut kept = plug_in(c.clone());
                let mut twin = kept.clone();
                let mut s = seed * 1000 + case as u64;
                let n = 360;
                for i in 0..n {
                    let u = lcg(&mut s);
                    // Class `c >= 2` is unseen for the first 200 rows.
                    let pool = if i < 200 { 2.min(nc) } else { nc };
                    let class = ((lcg(&mut s) + 1.0) * 0.5 * pool as f64).floor() as usize % pool;
                    let mut x: Vec<f64> = (0..k)
                        .map(|j| (class as f64) * (j as f64 + 1.0) + lcg(&mut s))
                        .collect();
                    if u > 0.9 {
                        x[i % k] = f64::NAN;
                    }
                    let label = (u < 0.7 || (0.8..0.9).contains(&u)).then_some(class as f64);
                    let mut w = if u < -0.8 {
                        0.0
                    } else {
                        0.5 + 0.5 * (lcg(&mut s) + 1.0)
                    };
                    if (0.8..0.9).contains(&u) {
                        // So light that the ridge's scale `a` rounds to 1
                        // while the variance still moves: only the learned-row
                        // count tells the sum is stale.
                        w = 1e-17;
                        x[0] += 1e3;
                    }
                    let d = if i == 0 {
                        0.0
                    } else {
                        0.5 + (lcg(&mut s) + 1.0)
                    };
                    if i == n / 2 {
                        // Saved and loaded, the sums rebuilt.
                        let bytes = rmp_serde::to_vec(&kept.state()).unwrap();
                        kept = EwClass::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
                        assert!(kept.factors.logs.is_empty());
                    }
                    let mut copy = (i == 2 * n / 3).then(|| kept.clone());
                    twin.factors.logs.clear();
                    reused += kept.factors.logs.iter().filter(|l| l.key.is_some()).count();
                    let y = [label];
                    let want = twin.step(&x, &y, d, w);
                    let a = kept.step(&x, &y, d, w);
                    assert_eq!(bits(&a.pred), bits(&want.pred), "nc {nc} k {k} row {i}");
                    assert_eq!(a.n_eff.to_bits(), want.n_eff.to_bits());
                    if let Some(copy) = copy.as_mut() {
                        let b = copy.step(&x, &y, d, w);
                        assert_eq!(bits(&b.pred), bits(&want.pred), "a clone, row {i}");
                    }
                    // The kept model's `predict` takes the recomputing path.
                    let p = kept.predict(&x, d).pred;
                    let q = twin.predict(&x, d).pred;
                    assert_eq!(bits(&p), bits(&q), "predict, row {i}");
                }
                assert_eq!(
                    rmp_serde::to_vec(&kept.state()).unwrap(),
                    rmp_serde::to_vec(&twin.state()).unwrap(),
                    "nc {nc} k {k}: the saved bytes"
                );
            }
        }
        assert!(reused > 1000, "the kept sums were read {reused} times");
    }

    /// Under a window the covariance a class is scored on moves every row,
    /// so no sum is kept.
    #[test]
    fn under_a_window_no_log_variance_sum_is_kept() {
        let c = EwClassCfg {
            window: Some(30.0),
            ..cfg(3, 3, Covariance::Diagonal)
        };
        let mut m = EwClass::new(c).unwrap();
        for r in stream(200, 3, 3, 5) {
            m.step(&r.x, &[r.label.map(|c| c as f64)], r.d, r.w);
        }
        assert!(m.factors.logs.iter().all(|l| l.key.is_none()));
    }

    #[test]
    fn restoring_the_wrong_model_names_both() {
        let m = EwClass::new(cfg(2, 2, Covariance::Full)).unwrap();
        let s = m.state();
        match crate::EwCovModel::restore(&s) {
            Err(StateError::WrongModel { expected, found }) => {
                assert_eq!(expected, "ew_cov");
                assert_eq!(found, "ew_class");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn well_separated_classes_are_recovered() {
        for shape in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
            let mut m = EwClass::new(cfg(2, 3, shape)).unwrap();
            let mut s = 29u64;
            let mut right = 0;
            let mut total = 0;
            for i in 0..3000 {
                let c = (i * 7 % 3) as usize;
                let x = [
                    6.0 * c as f64 + lcg(&mut s),
                    -3.0 * c as f64 + 0.5 * lcg(&mut s),
                ];
                let st = m.step(&x, &[Some(c as f64)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
                if i >= 100 {
                    total += 1;
                    if st.pred[0] == c as f64 {
                        right += 1;
                    }
                    assert!(st.pred[1 + c] > 0.9, "{shape:?} row {i}: {:?}", st.pred);
                }
            }
            assert_eq!(right, total, "{shape:?}");
        }
    }

    #[test]
    fn a_shifted_class_is_relearned_within_a_few_halflives() {
        let mut m = EwClass::new(cfg(1, 2, Covariance::Full)).unwrap();
        let mut s = 31u64;
        let mut row = |m: &mut EwClass, c: usize, mean: f64, d: f64| {
            let x = [mean + 0.3 * lcg(&mut s)];
            m.step(&x, &[Some(c as f64)], d, 1.0).pred
        };
        for i in 0..600 {
            let c = i % 2;
            row(
                &mut m,
                c,
                if c == 0 { 0.0 } else { 4.0 },
                if i == 0 { 0.0 } else { 1.0 },
            );
        }
        // Class 0 jumps to 8: the far side of class 1.
        let mut first_right = None;
        for i in 0..600 {
            let c = i % 2;
            let p = row(&mut m, c, if c == 0 { 8.0 } else { 4.0 }, 1.0);
            if c == 0 && p[0] == 0.0 && first_right.is_none() {
                first_right = Some(i);
            }
        }
        // 30-row half-life: the old mean is outweighed well inside 5 half-lives.
        let at = first_right.expect("class 0 never relearned");
        assert!(at < 150, "relearned at row {at}");
        let p = m.predict(&[8.0], 1.0).pred;
        assert!(p[0] == 0.0 && p[1] > 0.99, "{p:?}");
    }

    #[test]
    fn configuration_is_validated() {
        let ok = cfg(2, 2, Covariance::Full);
        for (bad, msg) in [
            (
                EwClassCfg {
                    n_features: 0,
                    ..ok.clone()
                },
                "at least one feature",
            ),
            (
                EwClassCfg {
                    n_classes: 1,
                    ..ok.clone()
                },
                "at least 2 classes",
            ),
            (
                EwClassCfg {
                    precision_prior: 0.0,
                    ..ok.clone()
                },
                "precision_prior",
            ),
            (
                EwClassCfg {
                    precision_prior: f64::NAN,
                    ..ok.clone()
                },
                "precision_prior",
            ),
            (
                EwClassCfg {
                    min_weight: -1.0,
                    ..ok.clone()
                },
                "min_weight",
            ),
        ] {
            let err = EwClass::new(bad).unwrap_err();
            assert!(err.contains(msg), "{err}");
        }
        // Every problem at once, each a line of its own.
        let err = EwClass::new(EwClassCfg {
            precision_prior: 0.0,
            min_weight: -1.0,
            ..ok.clone()
        })
        .unwrap_err();
        let lines: Vec<&str> = err.lines().collect();
        assert_eq!(lines.len(), 2, "{err}");
        assert!(lines[0].starts_with("ew_class: precision_prior must be finite and above 0"));
        assert!(lines[1].starts_with("ew_class: min_weight must be at least 0"));
        assert_eq!(Covariance::parse("tied").unwrap(), Covariance::Shared);
        // The refusal names the parameter, its words and the value.
        assert_eq!(
            Covariance::parse("spherical").unwrap_err(),
            "covariance_type must be \"full\", \"tied\" or \"diag\", but it is \"spherical\". \
             Use one of those words."
        );
        assert_eq!(Covariance::Diagonal.name(), "diag");
        assert_eq!(
            EwClass::labels(&["a".into(), "b".into()]),
            vec!["class", "p_a", "p_b"]
        );
    }

    /// Runs are a window's (docs/PLAN.md task 128): every class keeps them
    /// under a window alone.
    #[test]
    fn only_a_windowed_classifier_keeps_runs() {
        for window in [None, Some(40.0)] {
            let mut c = cfg(2, 2, Covariance::Full);
            c.window = window;
            let m = EwClass::new(c).unwrap();
            assert!(
                m.classes
                    .iter()
                    .all(|cov| cov.keeps_runs() == window.is_some()),
                "window {window:?}"
            );
        }
    }

    /// The window's snapshot counts every vector it holds in its footprint
    /// (docs/PLAN.md task 130).
    #[test]
    fn the_window_footprint_counts_every_vector() {
        let snap = |k: usize| {
            let mut c = cfg(k, 2, Covariance::Full);
            c.window = Some(40.0);
            let mut m = EwClass::new(c).unwrap();
            let mut s = 13u64;
            for i in 0..40 {
                let label = f64::from(lcg(&mut s) > 0.0);
                let x: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
                let d = if i == 0 { 0.0 } else { 2.0 };
                crate::OnlineModel::step(&mut m, &x, &[Some(label)], d, 1.0);
            }
            m.win.as_ref().unwrap().snaps.boundary().unwrap().1.clone()
        };
        crate::window::assert_footprint_counts_every_vector(&snap(2), &snap(5), "ew_class");
    }

    /// As `ewridge`'s: the runs follow the window on restore (review
    /// 2026-09-26, C4).
    #[test]
    fn restore_sets_the_runs_from_the_window() {
        let build = |window: Option<f64>| {
            let mut c = cfg(2, 2, Covariance::Diagonal);
            c.window = window;
            let mut m = EwClass::new(c).unwrap();
            let mut s = 3u64;
            for i in 0..30 {
                let label = f64::from(lcg(&mut s) > 0.0);
                let x = [lcg(&mut s), lcg(&mut s)];
                let d = if i == 0 { 0.0 } else { 1.0 };
                crate::OnlineModel::step(&mut m, &x, &[Some(label)], d, 1.0);
            }
            serde_json::to_value(crate::OnlineModel::state(&m)).unwrap()
        };
        let restore = |v: serde_json::Value| {
            <EwClass as crate::OnlineModel>::restore(&serde_json::from_value(v).unwrap())
        };
        let mut v = build(None);
        crate::window::json_edit(&mut v, "runs", &mut |x| {
            *x = serde_json::json!({"x": [], "start": []});
        });
        // The edit gives each diagonal class runs, which the load turns off.
        let edited: crate::State = serde_json::from_value(v.clone()).unwrap();
        let crate::ModelState::EwClass(e) = &edited.model else {
            unreachable!()
        };
        assert!(e.diag_classes.len() == 2 && e.diag_classes.iter().all(EwCovDiag::keeps_runs));
        let back = restore(v).unwrap();
        assert!(back.classes.is_empty() && back.diag_classes.len() == 2);
        assert!(back.diag_classes.iter().all(|c| !c.keeps_runs()));
        let mut v = build(Some(20.0));
        crate::window::json_edit(&mut v, "runs", &mut |x| {
            x["off"] = serde_json::json!(true);
        });
        assert!(matches!(restore(v), Err(crate::StateError::Invalid(_))));
    }

    // The mutation survivors of the weekly pass (docs/PLAN.md task 158).

    /// A precision prior that is not finite and positive is refused by this
    /// model, by the name the spec gives it, before the accumulator's own
    /// check can answer in its terms.
    #[test]
    fn a_bad_precision_prior_is_refused_by_the_models_name() {
        for prior in [0.0, -1.0, f64::INFINITY] {
            let err = EwClass::new(EwClassCfg {
                precision_prior: prior,
                ..cfg(2, 2, Covariance::Full)
            })
            .unwrap_err();
            assert!(
                err.starts_with("ew_class: precision_prior"),
                "{prior}: {err}"
            );
        }
    }

    /// Under a `window`, every weight the model reads is the weight inside
    /// it: the rows at or after the boundary snapshot's clock `u`, each
    /// decayed to now -- `n_eff` over every row, each class's weight over
    /// its own -- recomputed here from the rows at every step.
    #[test]
    fn under_a_window_every_weight_is_the_rows_inside_it() {
        let mut c = cfg(2, 2, Covariance::Diagonal);
        c.decay = Decay::Halflife(25.0);
        c.window = Some(30.0);
        c.max_rows_between_snapshots = Some(1);
        let decay = c.decay;
        let mut m = EwClass::new(c).unwrap();
        let mut s = 17u64;
        let mut rows: Vec<(f64, f64, usize)> = Vec::new();
        let mut clock = 0.0;
        let mut subtracted = 0;
        for i in 0..80 {
            let d = if i == 0 {
                0.0
            } else if i % 3 == 0 {
                2.0
            } else {
                1.0
            };
            clock += d;
            let label = usize::from(lcg(&mut s) > 0.0);
            let w = 1.0 + 0.5 * lcg(&mut s);
            let x = [lcg(&mut s) + label as f64, lcg(&mut s)];
            OnlineModel::step(&mut m, &x, &[Some(label as f64)], d, w);
            rows.push((clock, w, label));
            let (u, old) = m.win.as_ref().unwrap().snaps.boundary().unwrap();
            if old.n_eff > 0.0 {
                subtracted += 1;
            }
            let inside = |class: Option<usize>| -> f64 {
                rows.iter()
                    .filter(|r| r.0 >= u && class.is_none_or(|c| r.2 == c))
                    .map(|r| r.1 * decay.factor(clock - r.0))
                    .sum()
            };
            let want = inside(None);
            assert!(
                (m.n_eff() - want).abs() <= 1e-12 * want,
                "row {i}: n_eff {} vs {want}",
                m.n_eff()
            );
            for (class, got) in m.class_weights().iter().enumerate() {
                let want = inside(Some(class));
                assert!(
                    (got - want).abs() <= 1e-12 * (1.0 + want),
                    "row {i}, class {class}: {got} vs {want}"
                );
            }
        }
        assert!(
            subtracted > 40,
            "the window subtracted on {subtracted} rows"
        );
    }

    /// After a gap that empties the window, `n_eff` is 0 exactly at any
    /// scale of the weights: the subtraction's remainder is a rounding of
    /// the history's weight, so the floor that zeroes it is a fraction of
    /// that weight too. The decay row by row rounds once a row and the
    /// boundary's factor `λ^20` once, so they round apart, and leave
    /// remainders above zero to floor; `2⁴⁰` rounds as the unit scale does,
    /// its remainders `2⁴⁰` larger.
    ///
    /// A literal `λ` at unit steps (docs/PLAN.md task 273): the product row
    /// by row is then the same bits on every platform, and only the one
    /// `powf` for `λ^20` is the platform's. Under a half-life of two rows at
    /// steps of 2 the per-row factor was `exp2(−1/2)`, whose own rounding
    /// the product took to the 35th power, so its last bit set every
    /// remainder's sign: Apple's left remainders above zero on 9 to 21 of
    /// 26 rows at each scale, and the same 1 ulp lower on none. Here a
    /// remainder above zero needs the product's 20 roundings to outweigh
    /// `powf`'s: measured 21 to 37 of 41 rows at each scale with Apple's,
    /// 7 to 14 with it 1 ulp higher, every row with it lower, and 0 or 1
    /// with it 2 ulps higher. So it holds for a `powf` up to 1 ulp above
    /// Apple's, which is within 0.51 ulps of the exact power.
    #[test]
    fn a_gap_that_empties_the_window_leaves_zero_at_any_weight_scale() {
        for scale in [1e-6, 1.0, 1e6, 2f64.powi(40)] {
            let mut c = cfg(2, 2, Covariance::Diagonal);
            c.decay = Decay::Lam(0.73);
            c.window = Some(20.0);
            c.max_rows_between_snapshots = Some(1);
            let mut m = EwClass::new(c).unwrap();
            let mut s = 11u64;
            for i in 0..40 {
                let label = f64::from(lcg(&mut s) > 0.0);
                let x = [lcg(&mut s), lcg(&mut s)];
                let d = if i == 0 { 0.0 } else { 1.0 };
                OnlineModel::step(&mut m, &x, &[Some(label)], d, scale * (1.5 + lcg(&mut s)));
            }
            let last = m.win.as_ref().unwrap().clock;
            let (mut empty, mut crumbs) = (0, 0);
            for _ in 0..60 {
                OnlineModel::step(&mut m, &[0.0, 0.0], &[None], 1.0, 0.0);
                let win = m.win.as_ref().unwrap();
                let (u, old) = win.snaps.boundary().unwrap();
                if u <= last {
                    continue;
                }
                // The window holds no weighted row: what the subtraction
                // leaves is rounding, and it reads as 0.
                empty += 1;
                let (f, _) = win.snaps.cut(win.clock, m.cfg.decay, 0).unwrap();
                let raw = m.n_eff - f * old.n_eff;
                assert!(raw.abs() < 1e-9 * m.n_eff, "scale {scale}: {raw}");
                crumbs += usize::from(raw > 0.0);
                assert_eq!(m.n_eff(), 0.0, "scale {scale}: n_eff is a crumb, not 0");
            }
            assert!(
                empty > 10,
                "scale {scale}: the window emptied on {empty} rows"
            );
            assert!(
                crumbs > 0,
                "scale {scale}: the subtraction left no crumb above 0"
            );
        }
    }

    /// `min_weight` holds the outputs back while `n_eff < min_weight`, and
    /// not once it is reached: with no decay, two rows of weight 1 make the
    /// third row's `n_eff` exactly 2.
    #[test]
    fn the_row_that_reaches_min_weight_is_scored() {
        let mut c = cfg(2, 2, Covariance::Full);
        c.decay = Decay::Halflife(f64::INFINITY);
        c.min_weight = 2.0;
        let mut m = EwClass::new(c).unwrap();
        m.step(&[0.0, 1.0], &[Some(0.0)], 0.0, 1.0);
        m.step(&[1.0, 0.0], &[Some(1.0)], 1.0, 1.0);
        let out = m.step(&[0.5, 0.5], &[None], 1.0, 1.0);
        assert_eq!(out.n_eff, 2.0);
        assert!(out.pred.iter().all(|v| v.is_finite()), "{out:?}");
    }

    /// The priors are `n_c / Σ n`, so the posteriors do not depend on the
    /// unit the weights come in: the same stream at `1e-200` times the
    /// weights gives the same outputs, in every shape.
    #[test]
    fn a_weights_scale_moves_no_posterior() {
        for shape in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
            let rows = stream(200, 2, 3, 37);
            let (mut one, mut tiny) = (
                EwClass::new(cfg(2, 3, shape)).unwrap(),
                EwClass::new(cfg(2, 3, shape)).unwrap(),
            );
            let mut scored = 0;
            // The least weight a stream hands a model, under the shape that
            // keeps its sum of squares as one double.
            let unit = match shape {
                Covariance::Diagonal => 1e-100,
                _ => 1e-200,
            };
            for (i, r) in rows.iter().enumerate() {
                let y = [r.label.map(|c| c as f64)];
                let a = one.step(&r.x, &y, r.d, r.w).pred;
                let b = tiny.step(&r.x, &y, r.d, unit * r.w).pred;
                assert!(close(&a, &b, 1e-9), "{shape:?} row {i}: {a:?} vs {b:?}");
                scored += usize::from(a[0].is_finite());
            }
            assert!(scored > 150, "{shape:?}: {scored} rows scored");
        }
    }

    /// The class is the first maximum: two classes whose rows mirror each
    /// other through the origin, with no decay, have the same moments to the
    /// bit, so the origin scores them the same and class 0 is reported.
    #[test]
    fn a_tie_between_classes_reports_the_first() {
        for shape in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
            let mut c = cfg(2, 2, shape);
            c.decay = Decay::Halflife(f64::INFINITY);
            let mut m = EwClass::new(c).unwrap();
            for (i, x) in [[1.0, 2.0], [1.5, 1.0], [0.5, 2.5], [2.0, 1.5]]
                .iter()
                .enumerate()
            {
                m.step(x, &[Some(0.0)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
                m.step(&[-x[0], -x[1]], &[Some(1.0)], 1.0, 1.0);
            }
            let p = m.predict(&[0.0, 0.0], 1.0).pred;
            assert_eq!(p[1], p[2], "{shape:?}: no tie to break: {p:?}");
            assert_eq!(p[0], 0.0, "{shape:?}");
        }
    }

    /// A pooled matrix of determinant one has a log-determinant of 0, and is
    /// scored like any other: one class, rows at 0 and 1 with no decay, so
    /// its variance is `1/4` and its prior scale `1/2`, under a precision
    /// prior of `3/2` -- `M = 1/4 + 3/4`, exactly.
    #[test]
    fn a_pooled_matrix_of_determinant_one_is_scored() {
        let mut c = cfg(1, 2, Covariance::Shared);
        c.decay = Decay::Halflife(f64::INFINITY);
        c.precision_prior = 1.5;
        let mut m = plug_in(c);
        m.step(&[0.0], &[Some(0.0)], 0.0, 1.0);
        m.step(&[1.0], &[Some(0.0)], 1.0, 1.0);
        let cov = m.class_cov(0).unwrap();
        assert_eq!(
            cov.comoments().to_full()[0] + 1.5 * cov.precision_scale(),
            1.0
        );
        let p = m.predict(&[0.3], 1.0).pred;
        assert_eq!(p, vec![0.0, 1.0, 0.0]);
    }

    /// No window, no budget; a window's ring reports a refusing budget's
    /// overrun as its bytes and spacing, and clears with the budget; and its
    /// shadow, learning the rows the model steps with, sees the overrun on
    /// the row the model does.
    #[test]
    fn a_window_budget_reports_its_overrun_and_its_shadow_sees_it() {
        let plain = EwClass::new(cfg(2, 2, Covariance::Diagonal)).unwrap();
        assert_eq!(plain.window_over_budget(), None);
        assert!(plain.window_shadow().is_none());
        let mut c = cfg(2, 2, Covariance::Diagonal);
        c.window = Some(40.0);
        c.max_rows_between_snapshots = Some(2);
        let mut m = EwClass::new(c).unwrap();
        let mut s = 21u64;
        let mut row = |m: &mut EwClass, d: f64| {
            let label = f64::from(lcg(&mut s) > 0.0);
            let x = [lcg(&mut s), lcg(&mut s)];
            m.step(&x, &[Some(label)], d, 1.0);
        };
        for i in 0..40 {
            row(&mut m, if i == 0 { 0.0 } else { 2.0 });
        }
        assert_eq!(m.window_over_budget(), None, "no budget, no overrun");
        m.set_window_budget(Some(crate::WindowBudget::Refuse(1e-6)));
        match m.window_over_budget() {
            Some((bytes, every)) => {
                assert!(bytes > 1, "{bytes}");
                assert_eq!(every, crate::Cadence::of(None, Some(2)));
            }
            None => panic!("a ring of snapshots is past a budget of one byte"),
        }
        m.set_window_budget(None);
        assert_eq!(m.window_over_budget(), None);
        // Half a snapshot of room: the next snapshot is refused.
        let snaps = &m.win.as_ref().unwrap().snaps;
        let snapshot = crate::Footprint::footprint(snaps.boundary().unwrap().1);
        let room = snaps.bytes() as f64 + 0.5 * snapshot as f64;
        m.set_window_budget(Some(crate::WindowBudget::Refuse(room / (1024.0 * 1024.0))));
        let mut shadow = m.window_shadow().expect("a window has a shadow");
        assert_eq!(shadow.over_budget(), None);
        // Rows closer than before, so the ring grows: the window is read at
        // each row's stamp before its snapshot (PLAN 688), so a ring at its
        // steady size never passes the half snapshot of room.
        for i in 0..6 {
            shadow.learn(1.0, None);
            row(&mut m, 1.0);
            assert_eq!(shadow.over_budget(), m.window_over_budget(), "row {i}");
        }
        assert!(
            m.window_over_budget().is_some(),
            "the budget was never reached"
        );
    }

    /// **A diagonal class counts its `k` variances against the window's
    /// budget**, not the `k²` co-moments a whole class holds. A snapshot's
    /// footprint is the bytes it holds: the model's weight (8), and per
    /// class the weight, the row count and the Kish sum (3·8) beside `k`
    /// means and `k` variances (2·8·k). At 3 features and 2 classes that is
    /// `8 + 2·(24 + 48) = 152` bytes, where two whole classes are `8 +
    /// 2·(24 + 24 + 72) = 248` (`k²` co-moments). With a snapshot every row
    /// and a window no row leaves, the ring holds one snapshot a learned
    /// row; a refusing budget of 10½ snapshots holds 10 and turns away the
    /// eleventh, on the eleventh row, reporting the `11·152 = 1,672` bytes
    /// it would have reached; and a thinning one of the same size thins on
    /// that row to every second snapshot and the newest, 6 of them.
    #[test]
    fn a_diagonal_snapshot_counts_its_variances_against_the_budget() {
        let per = 8 + 2 * (3 * 8 + 2 * 8 * 3);
        assert_eq!(per, 152);
        for (shape, bytes) in [(Covariance::Diagonal, 152usize), (Covariance::Full, 248)] {
            let mut c = cfg(3, 2, shape);
            c.window = Some(1e6);
            c.max_rows_between_snapshots = Some(1);
            let mib = |b: usize| (21 * b) as f64 / 2.0 / (1024.0 * 1024.0);
            let mut refusing = EwClass::new(c.clone()).unwrap();
            refusing.set_window_budget(Some(crate::WindowBudget::Refuse(mib(bytes))));
            let mut thinning = EwClass::new(c).unwrap();
            thinning.set_window_budget(Some(crate::WindowBudget::Thin(mib(bytes))));
            let mut s = 5u64;
            for i in 0..14usize {
                let label = f64::from(i % 2 == 0);
                let x = [lcg(&mut s), lcg(&mut s), lcg(&mut s)];
                let d = if i == 0 { 0.0 } else { 1.0 };
                refusing.step(&x, &[Some(label)], d, 1.0);
                thinning.step(&x, &[Some(label)], d, 1.0);
                let held = refusing.win.as_ref().unwrap().snaps.len();
                let over = refusing.window_over_budget().map(|(b, _)| b);
                let thin = &thinning.win.as_ref().unwrap().snaps;
                if i < 10 {
                    assert_eq!((held, over), (i + 1, None), "{shape:?}, row {i}");
                    assert_eq!(thin.len(), i + 1, "{shape:?}, row {i}");
                } else {
                    assert_eq!((held, over), (10, Some(11 * bytes)), "{shape:?}, row {i}");
                }
                if i == 10 {
                    assert_eq!(thin.len(), 6, "{shape:?}: thinned on the eleventh row");
                }
                assert_eq!(
                    thin.bytes(),
                    thin.len() * bytes,
                    "{shape:?}, row {i}: each snapshot's footprint"
                );
            }
        }
    }

    /// A class's moments put where a test needs them, its co-moments and
    /// weights kept: a mean past the input bound, which no usable row can
    /// make, or co-moments that overflowed. Rows past the bound put them
    /// there, and every model refuses those now (task 183).
    fn place(m: &mut EwClass, c: usize, mean: &[f64], comoments: Option<&[f64]>) {
        let cov = &mut m.classes[c];
        let held = cov.comoments().to_full();
        let (w, q) = (cov.n_eff(), cov.q_sum());
        cov.set_moments(mean, comoments.unwrap_or(&held), w, q);
        m.factors.invalidate_all();
    }

    /// A class matrix no jitter can factorize -- its co-moments overflowed,
    /// placed ([`place`]) -- withholds the row and is counted.
    #[test]
    fn a_class_matrix_that_will_not_factorize_is_counted() {
        let mut m = EwClass::new(cfg(2, 2, Covariance::Full)).unwrap();
        m.step(&[1.0, 1.0], &[Some(0.0)], 0.0, 1.0);
        m.step(&[-1.0, -1.0], &[Some(0.0)], 1.0, 1.0);
        place(&mut m, 0, &[0.0, 0.0], Some(&[f64::INFINITY; 4]));
        assert!(
            m.moments_of(0).1.iter().all(|v| v.is_infinite()),
            "{:?}",
            m.moments_of(0)
        );
        assert_eq!(m.solve_failures, 0);
        let out = m.step(&[0.0, 0.0], &[None], 1.0, 1.0);
        assert!(out.pred.iter().all(|v| v.is_nan()), "{out:?}");
        assert_eq!(m.solve_failures, 1);
    }

    /// A class score that is not a number withholds the row, as a feature
    /// that is not one does: NaN throughout, uncounted. One class is one
    /// point and the other has its two features correlated at 0.99; the
    /// classes stand `(1e160, 5e159)` apart. A row on the point has a finite
    /// score there and, against the correlated class's matrix, a quadratic
    /// form whose terms overflow to `+∞` and `−∞`: NaN. `f64::max` clamped
    /// it to 0, the row sitting on that class's mean, and it was classed by
    /// that; read as NaN, the point's class was reported with posteriors
    /// that are not numbers. In both shapes that read a form (task 181).
    ///
    /// The distance is placed ([`place`]): the rows that made it, the point
    /// learned at `(1e160, 5e159)`, are past the input bound, refused now
    /// (task 183). So the correlated class is moved instead, and a usable
    /// row sits on the point. And with the point moved there, under `full`
    /// a row near the correlated class is scored, the point's diagonal
    /// matrix taking its form to `+∞`; under `shared` the point reads the
    /// pooled, correlated matrix, and that row is withheld.
    #[test]
    fn a_class_score_that_is_not_a_number_withholds_the_row() {
        let far = [1e160, 0.5e160];
        let learned = |covariance: Covariance| {
            let mut m = plug_in(cfg(2, 2, covariance));
            let mut s = 61u64;
            let mut u = || {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
            };
            for i in 0..40 {
                let (z, n) = (u(), u());
                let (x, label) = if i % 2 == 0 {
                    ([0.0, 0.0], 0.0)
                } else {
                    ([z, 0.99 * z + 0.14 * n], 1.0)
                };
                m.step(&x, &[Some(label)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
            }
            m
        };
        for covariance in [Covariance::Full, Covariance::Shared] {
            // The point moved away: a row near the correlated class.
            let mut m = learned(covariance);
            place(&mut m, 0, &far, None);
            let near = m.predict(&[0.1, 0.1], 1.0).pred;
            if covariance == Covariance::Full {
                assert!(near.iter().all(|v| v.is_finite()), "{near:?}");
                assert_eq!(near[0], 1.0, "{near:?}");
            } else {
                assert!(near.iter().all(|v| v.is_nan()), "{near:?}");
            }
            // The correlated class moved away: a row on the point.
            let mut m = learned(covariance);
            place(&mut m, 1, &[-far[0], -far[1]], None);
            let out = m.predict(&[0.0, 0.0], 1.0).pred;
            assert!(out.iter().all(|v| v.is_nan()), "{covariance:?}: {out:?}");
            let stepped = m.step(&[0.0, 0.0], &[None], 1.0, 1.0).pred;
            assert!(
                stepped.iter().all(|v| v.is_nan()),
                "{covariance:?}: {stepped:?}"
            );
            assert_eq!(m.solve_failures, 0, "{covariance:?}");
        }
    }

    /// A row of weight 0 learns nothing whatever its label: the whole state
    /// after a labelled one is the state after an unlabelled one, a class no
    /// row has carried included.
    #[test]
    fn a_zero_weight_row_is_the_same_labelled_or_not() {
        let (mut labelled, mut unlabelled) = (
            EwClass::new(cfg(2, 2, Covariance::Full)).unwrap(),
            EwClass::new(cfg(2, 2, Covariance::Full)).unwrap(),
        );
        for (i, (x, y)) in [
            ([0.1, 0.2], Some(0.0)),
            ([0.5, -0.4], Some(1.0)),
            ([0.3, 0.3], None),
        ]
        .iter()
        .enumerate()
        {
            labelled.step(&[3.0, -3.0], &[Some(1.0)], 1.0, 0.0);
            unlabelled.step(&[3.0, -3.0], &[None], 1.0, 0.0);
            assert_eq!(labelled, unlabelled, "zero-weight row {i}");
            labelled.step(x, &[*y], 1.0, 1.0);
            unlabelled.step(x, &[*y], 1.0, 1.0);
        }
    }

    /// The window follows the cfg on restore: a windowed state without its
    /// window, or a plain one with one, is refused.
    #[test]
    fn a_state_whose_window_is_not_the_cfgs_is_refused() {
        for window in [Some(30.0), None] {
            let mut c = cfg(2, 2, Covariance::Diagonal);
            c.window = window;
            let m = EwClass::new(c.clone()).unwrap();
            let mut s = m.state();
            let ModelState::EwClass(inner) = &mut s.model else {
                unreachable!()
            };
            inner.win = match window {
                Some(_) => None,
                None => {
                    EwClass::new(EwClassCfg {
                        window: Some(30.0),
                        ..c
                    })
                    .unwrap()
                    .win
                }
            };
            match EwClass::restore(&s) {
                Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{e}"),
                other => panic!("{window:?}: {other:?}"),
            }
        }
    }

    /// The `full` shape keeps the factor of every class a row did not move,
    /// ready for the next row and for `predict`,
    /// which reads it rather than factorizing again; the class the row
    /// taught is stale until it is next scored.
    #[test]
    fn the_full_shape_keeps_the_factor_of_a_class_the_row_did_not_move() {
        let mut m = plug_in(cfg(2, 2, Covariance::Full));
        m.step(&[0.0, 1.0], &[Some(0.0)], 0.0, 1.0);
        m.step(&[1.0, 0.0], &[Some(1.0)], 1.0, 1.0);
        m.step(&[0.5, 0.5], &[Some(1.0)], 1.0, 1.0);
        assert!(m.factors.peek(0).is_some(), "class 0 was not moved");
        assert!(m.factors.peek(1).is_none(), "class 1 learned the row");
        let fresh = EwClass::restore(
            &rmp_serde::from_slice(&rmp_serde::to_vec(&m.state()).unwrap()).unwrap(),
        )
        .unwrap();
        assert!(fresh.factors.peek(0).is_none(), "a load starts with none");
        let x = [0.2, 0.7];
        assert!(same_bits(
            &m.predict(&x, 1.0).pred,
            &fresh.predict(&x, 1.0).pred
        ));
    }

    /// A window's snapshots are spaced on the stamps its caller hands
    /// (task 175): on 1 ms rows under a `window_every` of 300 ms, one every
    /// 300th row, as the stamps' nanoseconds say. Handed none, the window
    /// reads the clock it sums from the steps, and the fifth snapshot comes
    /// a row late (row 1201), as it always did.
    #[test]
    fn the_windows_snapshots_are_spaced_on_the_stamps_it_is_handed() {
        for stamped in [true, false] {
            let mut c = cfg(1, 2, Covariance::Diagonal);
            c.window = Some(100.0);
            c.window_every = Some(crate::seconds_of_ns(300_000_000));
            let mut m = EwClass::new(c).unwrap();
            let taken = crate::since::events_on_millisecond_rows(1_300, stamped, |i, stamp, d| {
                if let Some(s) = stamp {
                    m.stamp_next(s);
                }
                let held = m.win.as_ref().unwrap().snaps.len();
                let label = (i % 2) as f64;
                m.step(
                    &[label + ((i * 7) % 5) as f64 / 10.0],
                    &[Some(label)],
                    d,
                    1.0,
                );
                m.win.as_ref().unwrap().snaps.len() > held
            });
            if stamped {
                assert_eq!(taken, [0, 300, 600, 900, 1200]);
            } else {
                assert_eq!(taken[4], 1201, "the summed clock's spacing drifts");
            }
        }
    }

    /// Task 252: each covariance shape's name is the word `parse` reads.
    #[test]
    fn each_covariance_shape_is_named_by_the_word_it_parses_from() {
        for c in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
            assert_eq!(Covariance::parse(c.name()).unwrap(), c);
        }
        assert_eq!(Covariance::Full.name(), "full");
        assert_eq!(Covariance::Shared.name(), "tied");
    }

    /// Task 252: under the shared shape, a pooled matrix no jitter can
    /// factorize -- one class's co-moments overflowed, placed ([`place`]) --
    /// withholds the row and is counted, as a class matrix does under the
    /// full shape.
    #[test]
    fn a_pooled_matrix_that_will_not_factorize_is_counted() {
        let mut m = EwClass::new(cfg(2, 2, Covariance::Shared)).unwrap();
        m.step(&[1.0, 1.0], &[Some(0.0)], 0.0, 1.0);
        m.step(&[-1.0, -1.0], &[Some(1.0)], 1.0, 1.0);
        let fine = m.predict(&[0.0, 0.0], 1.0);
        assert!(fine.pred.iter().all(|v| v.is_finite()), "{fine:?}");
        place(&mut m, 0, &[0.0, 0.0], Some(&[f64::INFINITY; 4]));
        assert_eq!(m.solve_failures, 0);
        let out = m.step(&[0.0, 0.0], &[None], 1.0, 1.0);
        assert!(out.pred.iter().all(|v| v.is_nan()), "{out:?}");
        assert_eq!(m.solve_failures, 1);
    }

    /// Under a window, the ridge each class's covariance takes is the
    /// window's: the same rows at the same weights learned by a fresh model
    /// give the same class probabilities, to rounding, under every
    /// covariance, with no decay and under a half-life of 50 and of 10 rows,
    /// whatever weight the stream's first row had, and a weight column times
    /// 100 moves none of them. A class's prior is its first row inside the
    /// window, at that row's weight, decayed as the rows are: what a fresh
    /// model's prior is. Every view's ridge was the whole history's share `s`
    /// (COV-3; rule 5's thirty-second exception), then `s·W / W_R`, which
    /// kept the stream's decay and first weight (under a half-life of 50,
    /// `full` read 1.00 after 400 rows for the class a fresh model reads at
    /// 0.46), then one unit row at the window's start, which a weight's scale
    /// moved against the window's moments and which sat a row or two before
    /// each class's first row (review 584, M11-1).
    #[test]
    fn a_window_reads_the_ridge_its_own_rows_give() {
        let (k, nc, width) = (2, 2, 6usize);
        let mut s = 11u64;
        let rows: Vec<(Vec<f64>, usize, f64)> = (0..400)
            .map(|i| {
                let c = i % nc;
                let at = if c == 0 { -0.5 } else { 0.5 };
                let w = 1.0 + 0.75 * ((i % 3) as f64);
                (vec![at + 0.3 * lcg(&mut s), 0.4 * lcg(&mut s)], c, w)
            })
            .collect();
        for half_life in [f64::INFINITY, 50.0, 10.0] {
            for first_weight in [1.0, 2.5] {
                for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
                    let probe = [0.1, 0.05];
                    let mut at_unit = None;
                    for scale in [1.0, 100.0] {
                        let mut c = cfg(k, nc, covariance);
                        c.decay = Decay::Halflife(half_life);
                        c.precision_prior = 1.0;
                        let mut windowed = c.clone();
                        windowed.window = Some(width as f64);
                        let mut m = EwClass::new(windowed).unwrap();
                        for (i, (x, label, w)) in rows.iter().enumerate() {
                            let w = if i == 0 { first_weight } else { *w };
                            m.step(x, &[Some(*label as f64)], 1.0, scale * w);
                        }
                        let mut fresh = EwClass::new(c).unwrap();
                        // The rows inside the window at the row read, one
                        // unit after the last: the last `width - 1` (PLAN
                        // 688).
                        for (x, label, w) in &rows[rows.len() - (width - 1)..] {
                            fresh.step(x, &[Some(*label as f64)], 1.0, scale * w);
                        }
                        let got = m.predict(&probe, 1.0).pred;
                        let want = fresh.predict(&probe, 1.0).pred;
                        let what = format!(
                            "{covariance:?} half-life {half_life} first {first_weight} \
                             scale {scale}"
                        );
                        assert_eq!(got[0], want[0], "{what}: {got:?} against {want:?}");
                        for (g, w) in got[1..].iter().zip(&want[1..]) {
                            assert!((g - w).abs() <= 1e-9, "{what}: {got:?} against {want:?}");
                        }
                        let unit = at_unit.get_or_insert_with(|| got.clone());
                        for (g, u) in got[1..].iter().zip(&unit[1..]) {
                            assert!((g - u).abs() <= 1e-9, "{what}: {got:?} against {unit:?}");
                        }
                    }
                }
            }
        }
    }

    /// The records of each class's first row stay as many as the ring's
    /// snapshots, at most: a long stream under a short window keeps them
    /// bounded (`crate::window::FirstRows`).
    #[test]
    fn the_first_rows_kept_are_bounded_by_the_window() {
        let mut c = cfg(2, 2, Covariance::Full);
        c.decay = Decay::Halflife(20.0);
        c.window = Some(8.0);
        let mut m = EwClass::new(c).unwrap();
        let mut s = 5u64;
        for i in 0..2000 {
            let label = i % 2;
            m.step(&[lcg(&mut s), lcg(&mut s)], &[Some(label as f64)], 1.0, 1.0);
            let win = m.win.as_ref().unwrap();
            let held = win.snaps.len();
            for first in win.firsts.as_ref().unwrap() {
                assert!(
                    first.len() <= held + 1,
                    "row {i}: {} for {held}",
                    first.len()
                );
            }
        }
    }

    /// A feature that holds one value inside a class has no variance there,
    /// and past about 1,075 half-lives the decaying ridge is 0 too: `diag`
    /// read `0/0` for that feature on every row after, and reported nothing
    /// for good (review 2026-11-23, COV-3). It takes the jitter the other
    /// two covariances' factorization takes, `1e-12` of the mean variance.
    #[test]
    fn a_class_constant_feature_scores_after_the_ridge_has_faded() {
        let (k, nc) = (2, 2);
        let mut c = cfg(k, nc, Covariance::Diagonal);
        c.decay = Decay::Halflife(1.0);
        let mut m = EwClass::new(c).unwrap();
        let mut s = 3u64;
        let mut last = Vec::new();
        for i in 0..1200 {
            let label = i % nc;
            // Feature 1 is 0 on every row of class 0.
            let x = [
                label as f64 + 0.3 * lcg(&mut s),
                if label == 0 { 0.0 } else { lcg(&mut s) },
            ];
            last = m.step(&x, &[Some(label as f64)], 1.0, 1.0).pred;
        }
        assert_eq!(m.ridge(0), 0.0, "the ridge has faded");
        assert!(last.iter().all(|v| v.is_finite()), "{last:?}");
        let at_zero = m.predict(&[0.0, 0.0], 1.0).pred;
        assert_eq!(at_zero[0], 0.0, "{at_zero:?}");
    }
}

#[cfg(test)]
mod shrink_tests;

#[cfg(test)]
mod mutant_tests;

#[cfg(test)]
mod kish_tests;

#[cfg(test)]
mod behaviour_tests;

mod naive_bayes;
pub use naive_bayes::{Likelihood, NaiveBayes};
#[cfg(test)]
mod naive_bayes_tests;

mod predictive;

#[cfg(test)]
mod predictive_tests;

mod settle;
