//! `dist_fit`: an online fit of a distribution to each target, exponentially
//! weighted on the clock. The family is the normal (below), Student's t
//! (`t_fit`), each in scipy's `loc`/`scale` parameterization (the normal's
//! scale is the standard deviation, the t's scipy's `scale`, with `df` its
//! degrees of freedom), or Hansen's skewed t (`skewt_fit`), whose `loc` is
//! the mean and `scale` the standard deviation, with `df` and the skew
//! `lambda`.
//!
//! **The estimand.** Per target, the rows `i` learned so far with weights
//! `w_i` and `λ_i` the product of the decay factors since row `i`:
//!
//! ```text
//! ω_i = w_i λ_i,      W = Σ ω_i
//! loc   = Σ ω_i y_i / W                      (or the fixed `floc`)
//! scale = √( Σ ω_i (y_i − loc)² / W )
//! ```
//!
//! the weighted maximum-likelihood fit of the normal (the variance with no
//! degrees-of-freedom correction, as `scipy.stats.norm.fit` and
//! statsmodels' `DescrStatsW(ddof=0)` give it). It is exact, one pass and
//! of bounded state: the weighted Welford recursion of [`crate::EwDiag`],
//! one slot a target,
//!
//! ```text
//! W' = λ W + w,   a = λ W / W',   b = w / W',   d = y − m
//! m' = m + b d,   c' = a c + a b d²
//! ```
//!
//! with `λ` the decay over the row's clock delta. With a fixed location the
//! recursion runs on `y − floc`, and the scale is the root of its raw second
//! moment `c + m²`.
//!
//! **What a row reports**, per target, all read from the fit before the row
//! is learned (out of sample): `loc`, `scale`; the quantile `loc + scale
//! Φ⁻¹(p)` at each configured level `p`; the lower-tail expected shortfall
//! `E[y | y ≤ q_α] = loc − scale φ(Φ⁻¹(α)) / α` at each configured `α`; the
//! probability integral transform `pit = Φ((y − loc)/scale)` and the log
//! score `log f(y) = −ln scale − ½ ln 2π − ½ z²` of the row's own target. A
//! target with no learned weight, under its `min_weight`, or whose variance
//! is exactly 0 (a constant stream) reports not a number in every slot, and
//! [`DistFit::withheld`] says which: a degenerate fit is withheld, never
//! divided by.
//!
//! **Under the t family** a row reports `df` after `scale`, and its
//! quantiles `loc + scale t_ν⁻¹(p)`, shortfalls `loc + scale E[Z | Z ≤
//! t_α]`, `pit` and `log_score` are the t's (`student_t`). Two more reasons
//! withhold (`t_fit` has the tests): `not_converged`, every slot, while the
//! fit has not started or is further from its likelihood's maximum than
//! noise; and `shape_unidentified`, every slot but `loc` and `scale`, while
//! the tail cannot be told from the normal's. On a `shape_unidentified` row
//! of every family, `loc` and `scale` are the normal's fit (the mean, or
//! `floc`, and the standard deviation): a family's own pair cannot be read
//! without the shape the row does not report (Johnson's SU's `λ` is about
//! `σδ` near the normal). Every family fitted by likelihood starts from the
//! maximum of the weighted likelihood of its buffered rows (`start`).
//!
//! **Under the skewed t** a row reports `df` and `lambda` after `scale`, and
//! its quantiles, shortfalls, `pit` and `log_score` are Hansen's (`skew_t`).
//! The same two reasons withhold, `shape_unidentified` while the tail and
//! the skew together cannot be told from the normal's.
//!
//! **Under Johnson's SU** (`johnson_su`, fitted by `fit4`) a row reports the
//! skew `γ` and the tail `δ` after `scale`, `loc` and `scale` being scipy's
//! `ξ` and `λ`, and its quantiles, shortfalls, `pit` and `log_score` are the
//! family's closed forms at the fit. The same two reasons withhold, the
//! shape's read first: `shape_unidentified` while the one-sided score test
//! of the normal on the target's weighted skewness and kurtosis does not
//! reject it, and only then `not_converged` by the trusted-share decrement.
//!
//! **Under the generalized error distribution** (`ged`, fitted by
//! `ged::fit`) a row reports the shape `ν` after `scale`, `scale` being
//! scipy's `s` (the standard deviation is `s √(Γ(3/ν)/Γ(1/ν))`), and its
//! quantiles, shortfalls, `pit` and `log_score` are the family's, by the
//! incomplete gamma function. Its shape is withheld while a Wald test does
//! not tell `ν` from the normal's 2.
//!
//! **Under the normal inverse Gaussian** (`nig`, fitted by `fit4`) a row
//! reports scipy's shape `a` and skew `b` after `scale`, `loc` and `scale`
//! being scipy's; its quantiles, shortfalls and `pit` are integrals of its
//! density (it has no closed distribution function), and its `log_score` is
//! closed. Its withheld reasons are Johnson's SU's.
//!
//! **A value past the float range** is not a number: a report is a number
//! or nothing. The t's lower shortfall where its tail has no mean (`df ≤
//! 1`, where `E[Z | Z ≤ t_α]` is −∞), a quantile of a heavy tail at a level
//! so near 0 or 1 that its computation overflows, and the log density of a
//! value so far from the fit that it is below the most negative double each
//! would be infinite. The target's reason then names `infinite`
//! ([`DistWithheld::Infinite`]) where nothing else withheld the fit, so a
//! value that does not exist for the fitted distribution is told from a
//! fit withheld; every other value of the row reports.
//!
//! **Weights and the clock.** `weight_sum` is the weight learned before the
//! row and before its own decay; each target's `min_weight` is read against
//! its own weight, the rows it was present on. A row of weight 0 handed to
//! the model ages every weight by its decay and learns nothing; the stream
//! that feeds the model hands such a row no clock delta, so there it counts
//! in no clock. A target absent from a row ages its own weight the same
//! way. Scaling every weight changes nothing but the weights: the verdicts
//! read the ratio `Σω²/W²`, never a square of a weight, which under
//! `10⁻¹⁵⁴` would be 0.
//!
//! **The same numbers on every platform.** The decay, `exp2` and `pow`,
//! and every `ln`, `exp` and `pow` of the families' densities, scores and
//! quantiles are the `libm` crate's, not the platform's math library, and
//! each square or fourth power is a product, not `powi`, which on Windows
//! is the C library's `pow`. A fit by likelihood starts where its
//! optimizer's comparisons at the rounding stop, and the online steps
//! after it carry that start on: one unit in the last place of one row's
//! target at row 10 of a heavy-tailed stream moved the GED's shape at row
//! 450 by 3·10⁻⁶ of itself. So the platform's last bits would choose the
//! fit, and here a row's outputs and the state are the same bits
//! everywhere.
//!
//! **State**, per target, in bytes: the moments' 32; the t's and the GED's
//! 136 more, the skewed t's 192, Johnson's SU's and the NIG's 288; and,
//! for a family fitted by likelihood, its start's buffered rows until it
//! starts, 16 a row, at most its share of `max_state_bytes`.

use serde::{Deserialize, Serialize};

use crate::model::{OnlineModel, State, StateError, Step, check_schema};
use crate::{Decay, EwDiag, ModelState};

use fit4::Fit4;
use ged::fit::{GedFit, GedStatus};
use johnson_su::{JsuAtLoc, JsuFree};
use nig::{NigAtLoc, NigFree};
use skewt_fit::SkewTFit;
use t_fit::{TFit, TStatus};

/// The family a [`DistFit`] fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum DistFamily {
    /// The normal, `loc` the mean and `scale` the standard deviation.
    Normal,
    /// Student's t, scipy's `loc`, `scale` and `df`, fitted by weighted
    /// maximum likelihood one row at a time (`t_fit`).
    StudentT,
    /// Hansen's skewed t, `loc` the mean, `scale` the standard deviation,
    /// `df` and the skew `lambda` as `arch`'s `SkewStudent` has them, fitted
    /// as the t is (`skewt_fit`).
    SkewT,
    /// The generalized error distribution (scipy's `gennorm`): `loc` its
    /// location, `scale` scipy's `s` (at `ν = 2`, `√2` times the standard
    /// deviation), and the shape `ν` (`ν = 2` the normal), fitted as the t
    /// is (`ged::fit`).
    Ged,
    /// Johnson's SU (scipy's `johnsonsu`): `loc` and `scale` scipy's `ξ` and
    /// `λ`, and the shape `γ` (the skew) and `δ` (the tail, the normal its
    /// limit at `δ → ∞`), fitted as the GED is (`fit4`).
    JohnsonSu,
    /// The normal inverse Gaussian (scipy's `norminvgauss`): `loc` and
    /// `scale` scipy's, and the shape `a` (the tail) and `b` (the skew,
    /// `|b| < a`), the normal its limit at `a → ∞`, fitted as Johnson's SU
    /// is (`fit4`).
    Nig,
}

impl DistFamily {
    /// Every family, in the order of the enum.
    pub const ALL: [DistFamily; 6] = [
        DistFamily::Normal,
        DistFamily::StudentT,
        DistFamily::SkewT,
        DistFamily::Ged,
        DistFamily::JohnsonSu,
        DistFamily::Nig,
    ];

    /// The family's name as a spec gives it.
    pub fn name(self) -> &'static str {
        match self {
            DistFamily::Normal => "normal",
            DistFamily::StudentT => "t",
            DistFamily::SkewT => "skewt",
            DistFamily::Ged => "ged",
            DistFamily::JohnsonSu => "johnsonsu",
            DistFamily::Nig => "nig",
        }
    }

    /// The family a spec's name gives, `None` for a name no family has.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|f| f.name() == name)
    }

    /// The names of the family's shape slots, after `scale`, in order: the
    /// t's `df`, the skewed t's `df` and `lambda`, the GED's `nu`, Johnson's
    /// SU's `gamma` and `delta`, the normal inverse Gaussian's `a` and `b`,
    /// none for the normal.
    pub fn shape_names(self) -> &'static [&'static str] {
        match self {
            DistFamily::Normal => &[],
            DistFamily::StudentT => &["df"],
            DistFamily::SkewT => &["df", "lambda"],
            DistFamily::Ged => &["nu"],
            DistFamily::JohnsonSu => &["gamma", "delta"],
            DistFamily::Nig => &["a", "b"],
        }
    }

    /// Whether the family is fitted by likelihood, and so can withhold as
    /// `not_converged` or `shape_unidentified`: every family but the normal.
    pub fn fitted_by_likelihood(self) -> bool {
        match self {
            DistFamily::Normal => false,
            DistFamily::StudentT
            | DistFamily::SkewT
            | DistFamily::Ged
            | DistFamily::JohnsonSu
            | DistFamily::Nig => true,
        }
    }
}

/// Why a target reports nothing on a row ([`DistFit::withheld`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistWithheld {
    /// The target has learned no weight, or the decay has aged it to
    /// nothing (below the smallest normal double).
    NoWeight,
    /// The target's weight is under `min_weight`.
    MinWeight,
    /// The fitted variance is 0: every learned value was the same (or, with
    /// a fixed location, equal to it).
    DegenerateVariance,
    /// A fit by likelihood (every family but the normal) has not started,
    /// or is further from the maximum of its weighted likelihood than
    /// sampling noise alone would put it: nothing reports.
    NotConverged,
    /// The family's shape (the t's tail, the skewed t's, Johnson's SU's or
    /// the normal inverse Gaussian's tail and skew together, the GED's shape) cannot yet be told from the
    /// normal's: `loc` and `scale` report, and every value that reads the
    /// shape does not.
    ShapeUnidentified,
    /// The fit reports, but a value of it is infinite, past the float
    /// range: the lower shortfall of a tail with no mean (the t's at `df ≤
    /// 1`), a quantile of a heavy tail at a level so near 0 or 1 that its
    /// computation overflows, or
    /// the log density of a value so far out that it is below the most
    /// negative double. That value is not a number; every other reports.
    /// It is read with the row's report ([`DistFit::step_reasons_into`]),
    /// never by [`DistFit::withheld`], which reads the fit alone. A value
    /// the family's arithmetic failed to compute (not a number where one
    /// was due, a defect a debug build stops on) is named the same way, so
    /// no empty slot is ever without a reason.
    Infinite,
    /// The fit reports, but the solve for a quantile level (and the
    /// shortfall at it) did not meet its tolerance within its steps: that
    /// level's values are not a number, every other value reports. Only the
    /// normal inverse Gaussian, whose quantile has no closed form, solves
    /// for one. It is read with the row's report, as `Infinite` is.
    LevelNotConverged,
}

impl DistWithheld {
    /// The reason's name, as an output column carries it.
    pub fn name(self) -> &'static str {
        match self {
            DistWithheld::NoWeight => "no_weight",
            DistWithheld::MinWeight => "min_weight",
            DistWithheld::DegenerateVariance => "degenerate_variance",
            DistWithheld::NotConverged => "not_converged",
            DistWithheld::ShapeUnidentified => "shape_unidentified",
            DistWithheld::Infinite => "infinite",
            DistWithheld::LevelNotConverged => "level_not_converged",
        }
    }
}

/// The settings of a [`DistFit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistFitCfg {
    pub n_targets: usize,
    pub family: DistFamily,
    /// The decay per clock unit.
    pub decay: Decay,
    /// The weight a target must have learned before it reports a fit.
    pub min_weight: f64,
    /// The levels of the reported quantiles, each in `(0, 1)`.
    pub quantiles: Vec<f64>,
    /// The levels of the lower-tail expected shortfalls, each in `(0, 1)`.
    pub es_levels: Vec<f64>,
    /// A fixed location (scipy's `floc`); `None` fits it.
    pub floc: Option<f64>,
    /// The bytes a group's state may hold, [`crate::DEFAULT_STATE_BYTES`]
    /// where `None`: it bounds the rows a target's start buffers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
}

impl DistFitCfg {
    /// The output slots per target: `loc`, `scale`, the family's shape
    /// slots, the quantiles, the shortfalls, `pit`, `log_score`.
    pub fn slots(&self) -> usize {
        4 + self.shape_slots() + self.quantiles.len() + self.es_levels.len()
    }

    /// The family's shape slots after `scale`: the t's `df`, the skewed t's
    /// `df` and `lambda`, the GED's `ν`, Johnson's SU's `γ` and `δ`, the
    /// normal inverse Gaussian's `a` and `b`, none for the normal.
    pub fn shape_slots(&self) -> usize {
        self.family.shape_names().len()
    }

    /// The bytes a group's state may hold.
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(crate::DEFAULT_STATE_BYTES)
    }

    /// The bytes one target's state holds outside its start's buffer, at
    /// most: its moments (32), and its family's fit, the Kish ratio and the
    /// fit's coordinates, information, anchor and trusted sums, with the
    /// start's last try (the t's and the GED's 160, the skewed t's 224,
    /// Johnson's SU's and the normal inverse Gaussian's 336).
    pub fn target_bytes(&self) -> u64 {
        let fit = match self.family {
            DistFamily::Normal => 0,
            DistFamily::StudentT | DistFamily::Ged => 8 * (1 + 16 + 3),
            DistFamily::SkewT => 8 * (1 + 23 + 4),
            DistFamily::JohnsonSu | DistFamily::Nig => 8 * (3 + 34 + 5),
        };
        32 + fit
    }

    /// The rows a target's start may buffer: its share of
    /// [`DistFitCfg::cap`] after every target's fixed state and the model's
    /// own 16 bytes, at [`start::ROW_BYTES`] a row.
    pub fn start_rows(&self) -> usize {
        let fixed = self.n_targets as u64 * self.target_bytes() + 16;
        let share = self.cap().saturating_sub(fixed) / self.n_targets.max(1) as u64;
        (share / start::ROW_BYTES) as usize
    }

    /// Levels no fit can report at, refused when a model is built but not
    /// when a saved state is loaded. A level so near 0 that the normal's
    /// own quantile there is not a finite double (below about `6e-311`,
    /// where `exp(x²/2)` in its last correction overflows) gives no
    /// quantile or shortfall in any family: the slot was empty on every row.
    pub(crate) fn refuse_unusable(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        for (what, levels) in [
            ("quantiles", &self.quantiles),
            ("es_levels", &self.es_levels),
        ] {
            let bad: Vec<String> = levels
                .iter()
                .filter(|p| !crate::special::ndtri(**p).is_finite())
                .map(|p| format!("{p:e}"))
                .collect();
            if !bad.is_empty() {
                no.refuse(format!(
                    "dist_fit: each of {what} must be a level whose normal quantile is a finite \
                     number, but these are too near 0 for it: {}. Give levels of 1e-300 or more.",
                    bad.join(", ")
                ));
            }
        }
        no.finish()
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        if self.n_targets == 0 {
            no.refuse("dist_fit: it needs at least one target. Name a target column.");
        }
        if let Err(e) = self.decay.check() {
            no.refuse(format!("dist_fit: {e}"));
        }
        if let Err(e) = crate::model::check_min_weight("dist_fit", self.min_weight) {
            no.refuse(e);
        }
        for (what, levels) in [
            ("quantiles", &self.quantiles),
            ("es_levels", &self.es_levels),
        ] {
            let bad: Vec<String> = levels
                .iter()
                .filter(|p| !(**p > 0.0 && **p < 1.0))
                .map(f64::to_string)
                .collect();
            if !bad.is_empty() {
                no.refuse(format!(
                    "dist_fit: each of {what} must be a level strictly between 0 and 1, but \
                     these are not: {}. Give levels such as 0.05 or 0.95.",
                    bad.join(", ")
                ));
            }
        }
        if let Err(e) = crate::check_max_state_bytes("dist_fit", self.max_state_bytes) {
            no.refuse(e);
        } else if self.family.fitted_by_likelihood() && self.n_targets > 0 && self.start_rows() == 0
        {
            no.refuse(format!(
                "dist_fit: {} holds no row of a start's buffer beside the \
                 fits of {} targets, {} bytes each. Raise max_state_bytes, or fit fewer targets \
                 in one spec.",
                crate::cap_words::cap_of(self.cap()),
                self.n_targets,
                self.target_bytes() + start::ROW_BYTES
            ));
        }
        if let Some(f) = self.floc
            && !crate::model::usable(f)
        {
            no.refuse(format!(
                "dist_fit: floc must be a finite number, but it is {f}. Give the fixed \
                 location, or leave floc out to fit it."
            ));
        }
        no.finish()
    }
}

/// An online distribution fit to each target. See the module docs.
///
/// Its fields are written in this order, `t`, `skewt`, `ged`, `jsu` and `nig` only
/// where a family needs them (the `Serialize` below): each family's own,
/// with an empty one for each optional field before it (`t` empty then
/// `skewt` under the skewed t). The empty ones kept the retired positional
/// encoding readable; a state is read by name now (review 584, CC3), and
/// they stay because they set the bytes saved states hold.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct DistFit {
    cfg: DistFitCfg,
    /// The weight learned by every row, before the next row's decay.
    w_sum: f64,
    /// Each target's weighted Welford moments, of `y − floc` with a fixed
    /// location and of `y` without: the normal's fit, and the t's start and
    /// weight.
    fit: Vec<EwDiag>,
    /// Each target's t fit under the t family; empty under the others, and
    /// not written under the normal.
    #[serde(default)]
    t: Vec<TFit>,
    /// Each target's skewed-t fit under the skewed t; empty, and not
    /// written, under the others.
    #[serde(default)]
    skewt: Vec<SkewTFit>,
    /// Each target's GED fit under the GED family; empty, and not written,
    /// under the others.
    #[serde(default)]
    ged: Vec<GedFit>,
    /// Each target's Johnson SU fit under that family; empty, and not
    /// written, under the others.
    #[serde(default)]
    jsu: Vec<Fit4>,
    /// Each target's normal inverse Gaussian fit under that family; empty,
    /// and not written, under the others.
    #[serde(default)]
    nig: Vec<Fit4>,
}

impl Serialize for DistFit {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        // Each optional field is written where it or a later one is not
        // empty, an empty one standing in for each before it: the layout
        // saved states hold (the type's docs say why it is kept).
        let with_nig = !self.nig.is_empty();
        let with_jsu = with_nig || !self.jsu.is_empty();
        let with_ged = with_jsu || !self.ged.is_empty();
        let with_skewt = with_ged || !self.skewt.is_empty();
        let with_t = with_skewt || !self.t.is_empty();
        let n = 3
            + usize::from(with_t)
            + usize::from(with_skewt)
            + usize::from(with_ged)
            + usize::from(with_jsu)
            + usize::from(with_nig);
        let mut st = s.serialize_struct("DistFit", n)?;
        st.serialize_field("cfg", &self.cfg)?;
        st.serialize_field("w_sum", &self.w_sum)?;
        st.serialize_field("fit", &self.fit)?;
        if with_t {
            st.serialize_field("t", &self.t)?;
        } else {
            st.skip_field("t")?;
        }
        if with_skewt {
            st.serialize_field("skewt", &self.skewt)?;
        } else {
            st.skip_field("skewt")?;
        }
        if with_ged {
            st.serialize_field("ged", &self.ged)?;
        } else {
            st.skip_field("ged")?;
        }
        if with_jsu {
            st.serialize_field("jsu", &self.jsu)?;
        } else {
            st.skip_field("jsu")?;
        }
        if with_nig {
            st.serialize_field("nig", &self.nig)?;
        } else {
            st.skip_field("nig")?;
        }
        st.end()
    }
}

const HALF_LN_TAU: f64 = 0.918_938_533_204_672_8; // ½ ln 2π
const INV_SQRT_TAU: f64 = 0.398_942_280_401_432_7; // 1/√(2π)

impl DistFit {
    pub fn new(cfg: DistFitCfg) -> Result<Self, String> {
        cfg.validate()?;
        // Not in `validate`, which a load runs too: a state saved with such
        // a level still loads.
        cfg.refuse_unusable()?;
        let t = match cfg.family {
            DistFamily::StudentT => (0..cfg.n_targets).map(|_| TFit::new()).collect(),
            _ => Vec::new(),
        };
        let skewt = match cfg.family {
            DistFamily::SkewT => (0..cfg.n_targets).map(|_| SkewTFit::new()).collect(),
            _ => Vec::new(),
        };
        let ged = match cfg.family {
            DistFamily::Ged => (0..cfg.n_targets).map(|_| GedFit::new()).collect(),
            _ => Vec::new(),
        };
        let jsu = match cfg.family {
            DistFamily::JohnsonSu => (0..cfg.n_targets).map(|_| Fit4::new()).collect(),
            _ => Vec::new(),
        };
        let nig = match cfg.family {
            DistFamily::Nig => (0..cfg.n_targets).map(|_| Fit4::new()).collect(),
            _ => Vec::new(),
        };
        Ok(Self {
            fit: (0..cfg.n_targets).map(|_| EwDiag::new(1)).collect(),
            w_sum: 0.0,
            t,
            skewt,
            ged,
            jsu,
            nig,
            cfg,
        })
    }

    pub fn cfg(&self) -> &DistFitCfg {
        &self.cfg
    }

    /// The weight learned before the next row, every row's.
    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// Target `j`'s fit as it stands, `(loc, scale)`, whether or not it
    /// would be withheld; the t's or the skewed t's before its start is the
    /// normal's.
    pub fn params(&self, j: usize) -> (f64, f64) {
        if let Some((loc, scale, _)) = self.t.get(j).and_then(TFit::params) {
            return (loc, scale);
        }
        if let Some((loc, scale, _, _)) = self.skewt.get(j).and_then(SkewTFit::params) {
            return (loc, scale);
        }
        if let Some((loc, scale, _)) = self.ged.get(j).and_then(GedFit::params) {
            return (loc, scale);
        }
        if let Some(th) = self.jsu_natural(j) {
            return (th[0], libm::exp(th[1]));
        }
        if let Some(th) = self.nig_natural(j) {
            return (th[0], libm::exp(th[1]));
        }
        let f = &self.fit[j];
        let (hi, lo) = f.mean_pair(0);
        match self.cfg.floc {
            Some(floc) => (floc, crate::solve::clamp_rounding(f.raw(0)).sqrt()),
            None => (hi + lo, f.var(0).sqrt()),
        }
    }

    /// Why target `j` would report nothing on the next row, or `None` when
    /// it reports its fit.
    pub fn withheld(&self, j: usize) -> Option<DistWithheld> {
        // A weight in the subnormal range is a history the decay has aged
        // to nothing: forgotten, as one that underflows to 0 is.
        let w = self.fit[j].n_eff();
        if w.is_nan() || w < f64::MIN_POSITIVE {
            return Some(DistWithheld::NoWeight);
        }
        if w < self.cfg.min_weight {
            return Some(DistWithheld::MinWeight);
        }
        let (_, scale) = self.normal_params(j);
        if scale.is_nan() || scale <= 0.0 {
            return Some(DistWithheld::DegenerateVariance);
        }
        let fixed = self.cfg.floc.is_some();
        let status = if let Some(t) = self.t.get(j) {
            Some(t.status(w, fixed))
        } else if let Some(s) = self.skewt.get(j) {
            Some(s.status(w, fixed))
        } else if let Some(g) = self.ged.get(j) {
            Some(match g.status(w, fixed) {
                GedStatus::NotConverged => TStatus::NotConverged,
                GedStatus::ShapeUnidentified => TStatus::ShapeUnidentified,
                GedStatus::Identified => TStatus::Identified,
            })
        } else if let Some(f) = self.jsu.get(j) {
            Some(if fixed {
                f.status::<JsuAtLoc>(w, &self.fit[j], fixed)
            } else {
                f.status::<JsuFree>(w, &self.fit[j], fixed)
            })
        } else {
            self.nig.get(j).map(|f| {
                if fixed {
                    f.status::<NigAtLoc>(w, &self.fit[j], fixed)
                } else {
                    f.status::<NigFree>(w, &self.fit[j], fixed)
                }
            })
        };
        match status {
            None | Some(TStatus::Identified) => None,
            Some(TStatus::NotConverged) => Some(DistWithheld::NotConverged),
            Some(TStatus::ShapeUnidentified) => Some(DistWithheld::ShapeUnidentified),
        }
    }

    /// Target `j`'s t or skewed-t tail `df = 1/η` as it stands, once its
    /// fit has started; `None` under the normal.
    pub fn df(&self, j: usize) -> Option<f64> {
        if let Some(t) = self.t.get(j) {
            return t.params().map(|(_, _, eta)| 1.0 / eta);
        }
        self.skewt
            .get(j)
            .and_then(SkewTFit::params)
            .map(|(_, _, eta, _)| 1.0 / eta)
    }

    /// Target `j`'s skewed-t skew `λ` as it stands, once its fit has
    /// started; `None` under the other families.
    pub fn lambda(&self, j: usize) -> Option<f64> {
        self.skewt
            .get(j)
            .and_then(SkewTFit::params)
            .map(|(_, _, _, lam)| lam)
    }

    /// Target `j`'s GED shape `ν` as it stands, once its fit has started;
    /// `None` under the other families.
    pub fn nu(&self, j: usize) -> Option<f64> {
        self.ged
            .get(j)
            .and_then(GedFit::params)
            .map(|(_, _, nu)| nu)
    }

    /// Target `j`'s Johnson SU shape `(γ, δ)` as it stands, once its fit has
    /// started; `None` under the other families.
    pub fn johnson_su_shape(&self, j: usize) -> Option<(f64, f64)> {
        self.jsu_natural(j).map(|th| (th[2], libm::exp(th[3])))
    }

    /// Target `j`'s Johnson SU fit in scipy's `(ξ, ln λ, γ, ln δ)`, once
    /// started.
    fn jsu_natural(&self, j: usize) -> Option<[f64; 4]> {
        let f = self.jsu.get(j)?;
        if self.cfg.floc.is_some() {
            f.natural::<JsuAtLoc>()
        } else {
            f.natural::<JsuFree>()
        }
    }

    /// Target `j`'s normal inverse Gaussian shape `(a, b)`, scipy's, as it
    /// stands, once its fit has started; `None` under the other families.
    pub fn nig_shape(&self, j: usize) -> Option<(f64, f64)> {
        self.nig_natural(j)
            .map(|th| (libm::hypot(libm::exp(th[3]), th[2]), th[2]))
    }

    /// Target `j`'s normal inverse Gaussian fit in scipy's `(loc, ln scale,
    /// b, ln ζ)`, once started.
    fn nig_natural(&self, j: usize) -> Option<[f64; 4]> {
        let f = self.nig.get(j)?;
        if self.cfg.floc.is_some() {
            f.natural::<NigAtLoc>()
        } else {
            f.natural::<NigFree>()
        }
    }

    /// The normal's `(loc, scale)` from the moments.
    fn normal_params(&self, j: usize) -> (f64, f64) {
        let f = &self.fit[j];
        let (hi, lo) = f.mean_pair(0);
        match self.cfg.floc {
            Some(floc) => (floc, crate::solve::clamp_rounding(f.raw(0)).sqrt()),
            None => (hi + lo, f.var(0).sqrt()),
        }
    }

    /// The row's report, before it is learned, into `out.pred`, and each
    /// target's reason into `reasons` where it is asked for.
    fn read_into(
        &self,
        y: &[Option<f64>],
        out: &mut Step,
        mut reasons: Option<&mut Vec<Option<DistWithheld>>>,
    ) {
        let per = self.cfg.slots();
        let pred = &mut out.pred;
        pred.clear();
        pred.resize(self.cfg.n_targets * per, f64::NAN);
        if let Some(r) = reasons.as_deref_mut() {
            r.clear();
        }
        for (j, slots) in pred.chunks_exact_mut(per).enumerate() {
            let withheld = self.read_target(j, y, slots);
            // The slots the read computed: every one on a reporting row but
            // `pit` and `log_score` where the row has no usable value, `loc`
            // and `scale` alone where the shape is unidentified.
            let usable = y
                .get(j)
                .copied()
                .flatten()
                .is_some_and(crate::model::usable);
            let computed = match withheld {
                None | Some(DistWithheld::LevelNotConverged) if usable => per,
                None | Some(DistWithheld::LevelNotConverged) => per - 2,
                Some(DistWithheld::ShapeUnidentified) => 2,
                Some(_) => 0,
            };
            // A level whose solve did not converge is not a number by
            // design: its slots, the levels', are left out of the check.
            let levels = if withheld == Some(DistWithheld::LevelNotConverged) {
                let first = 2 + self.cfg.shape_slots();
                first..first + self.cfg.quantiles.len() + self.cfg.es_levels.len()
            } else {
                0..0
            };
            // A report is a number or nothing: a value past the float range
            // (a shortfall of a tail with no mean, `df ≤ 1`; a quantile of a
            // heavy tail at a level near enough 0 or 1; the log density far
            // out on a thin tail) is not an answer the caller can use. It is written as not
            // a number, and the target's reason says why where nothing else
            // withheld it. A computed slot that is not a number is a defect
            // of the family's arithmetic: a debug build stops on it, and a
            // release build names it as it names a value past the range, so
            // no slot is ever empty without a reason.
            let mut infinite = false;
            let mut not_a_number = false;
            for (k, v) in slots.iter_mut().enumerate() {
                if v.is_infinite() {
                    *v = f64::NAN;
                    infinite = true;
                } else if k < computed && v.is_nan() && !levels.contains(&k) {
                    not_a_number = true;
                }
            }
            debug_assert!(
                !not_a_number,
                "dist_fit: a computed slot of target {j} is not a number: {slots:?}"
            );
            infinite |= not_a_number;
            if let Some(r) = reasons.as_deref_mut() {
                r.push(withheld.or(infinite.then_some(DistWithheld::Infinite)));
            }
        }
        out.n_eff = self.w_sum;
        out.extra = None;
    }

    /// Target `j`'s report into its `slots` (all NaN on entry), and why it
    /// withholds any of it, as [`DistFit::withheld`] reads it.
    fn read_target(&self, j: usize, y: &[Option<f64>], slots: &mut [f64]) -> Option<DistWithheld> {
        let per = slots.len();
        let first = 2 + self.cfg.shape_slots();
        let nq = self.cfg.quantiles.len();
        match self.withheld(j) {
            None => {}
            Some(DistWithheld::ShapeUnidentified) => {
                // The shape cannot be told from the normal's, so the row
                // reports the normal's fit, which the moments hold exactly
                // and which needs no convergence of the family's: a
                // family's own `loc` and `scale` are a point on a ridge its
                // unreported shape would place (Johnson's SU's `λ ≈ σδ`).
                let (loc, scale) = self.normal_params(j);
                slots[0] = loc;
                slots[1] = scale;
                return Some(DistWithheld::ShapeUnidentified);
            }
            Some(r) => return Some(r),
        }
        let (loc, scale) = self.params(j);
        slots[0] = loc;
        slots[1] = scale;
        let v = y
            .get(j)
            .copied()
            .flatten()
            .filter(|v| crate::model::usable(*v));
        let (qs, rest) = slots[first..].split_at_mut(nq);
        let es = &mut rest[..self.cfg.es_levels.len()];
        if let Some((_, _, eta, lam)) = self.skewt.get(j).and_then(SkewTFit::params) {
            let sh = skew_t::Shape::new(eta, lam);
            for (s, &p) in qs.iter_mut().zip(&self.cfg.quantiles) {
                *s = loc + scale * sh.ppf(p);
            }
            for (s, &a) in es.iter_mut().zip(&self.cfg.es_levels) {
                *s = loc + scale * sh.lower_es(a);
            }
            slots[2] = 1.0 / eta;
            slots[3] = lam;
            if let Some(v) = v {
                let z = (v - loc) / scale;
                slots[per - 2] = sh.cdf(z);
                slots[per - 1] = sh.log_density(z) - libm::log(scale);
            }
            return None;
        }
        if let Some(th) = self.jsu_natural(j) {
            for (s, &p) in qs.iter_mut().zip(&self.cfg.quantiles) {
                *s = johnson_su::ppf(p, &th);
            }
            for (s, &a) in es.iter_mut().zip(&self.cfg.es_levels) {
                *s = johnson_su::lower_es(a, &th);
            }
            slots[2] = th[2];
            slots[3] = libm::exp(th[3]);
            if let Some(v) = v {
                slots[per - 2] = johnson_su::cdf(v, &th);
                slots[per - 1] = johnson_su::log_density(v, &th);
            }
            return None;
        }
        if let Some(th) = self.nig_natural(j) {
            let mut unsolved = false;
            if !(qs.is_empty() && es.is_empty()) {
                let mut levels = nig::Levels::of(&th);
                for (s, &p) in qs.iter_mut().zip(&self.cfg.quantiles) {
                    *s = levels.ppf(p);
                }
                for (s, &a) in es.iter_mut().zip(&self.cfg.es_levels) {
                    *s = levels.lower_es(a);
                }
                unsolved = levels.withheld();
            }
            slots[2] = libm::hypot(libm::exp(th[3]), th[2]);
            slots[3] = th[2];
            if let Some(v) = v {
                slots[per - 2] = nig::cdf(v, &th);
                slots[per - 1] = nig::log_density(v, &th);
            }
            return unsolved.then_some(DistWithheld::LevelNotConverged);
        }
        if let Some((_, _, nu)) = self.ged.get(j).and_then(GedFit::params) {
            for (s, &p) in qs.iter_mut().zip(&self.cfg.quantiles) {
                *s = loc + scale * ged::ppf(p, nu);
            }
            for (s, &a) in es.iter_mut().zip(&self.cfg.es_levels) {
                *s = loc + scale * ged::lower_es(a, nu);
            }
            slots[2] = nu;
            if let Some(v) = v {
                let z = (v - loc) / scale;
                slots[per - 2] = ged::cdf(z, nu);
                slots[per - 1] = ged::log_density(z, nu) - libm::log(scale);
            }
            return None;
        }
        match self.t.get(j).and_then(TFit::params) {
            None => {
                for (s, &p) in qs.iter_mut().zip(&self.cfg.quantiles) {
                    *s = loc + scale * crate::special::ndtri(p);
                }
                for (s, &a) in es.iter_mut().zip(&self.cfg.es_levels) {
                    let z = crate::special::ndtri(a);
                    *s = loc - scale * INV_SQRT_TAU * libm::exp(-0.5 * z * z) / a;
                }
                if let Some(v) = v {
                    let z = (v - loc) / scale;
                    slots[per - 2] = crate::special::norm_cdf(z);
                    slots[per - 1] = -libm::log(scale) - HALF_LN_TAU - 0.5 * z * z;
                }
            }
            Some((_, _, eta)) => {
                for (s, &p) in qs.iter_mut().zip(&self.cfg.quantiles) {
                    *s = loc + scale * student_t::ppf(p, eta);
                }
                // A shortfall needs a mean: where the tail has none
                // (`df ≤ 1`) it is −∞, which the caller writes as not a
                // number and names.
                for (s, &a) in es.iter_mut().zip(&self.cfg.es_levels) {
                    *s = loc + scale * student_t::lower_es(a, eta);
                }
                slots[2] = 1.0 / eta;
                if let Some(v) = v {
                    let z = (v - loc) / scale;
                    slots[per - 2] = student_t::cdf(z, eta);
                    slots[per - 1] = student_t::log_density(z, eta) - libm::log(scale);
                }
            }
        }
        None
    }

    /// [`OnlineModel::step_into`], with each target's reason for the row
    /// into `reasons` ([`DistWithheld`]): [`DistFit::withheld`]'s, read
    /// before the row is learned, or [`DistWithheld::Infinite`] where the
    /// fit reports and a slot of it is past the float range. A row refused
    /// for its weight or a target out of range reports as
    /// [`OnlineModel::step_into`] does, with its reasons read the same way.
    pub fn step_reasons_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
        reasons: &mut Vec<Option<DistWithheld>>,
    ) {
        self.step_with(x, y, d_clock, weight, out, Some(reasons));
    }

    /// [`OnlineModel::predict_with`], with each target's reason for the row
    /// into `reasons`, as [`DistFit::step_reasons_into`] gives them.
    pub fn predict_reasons(
        &self,
        y: &[Option<f64>],
        reasons: &mut Vec<Option<DistWithheld>>,
    ) -> Step {
        let mut out = Step::default();
        self.read_into(y, &mut out, Some(reasons));
        out
    }

    fn step_with(
        &mut self,
        _x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
        reasons: Option<&mut Vec<Option<DistWithheld>>>,
    ) {
        // Read first: a refused row reports what this read does (a target
        // that is not usable is read as absent, here as there), and its
        // reasons are this read's.
        self.read_into(y, out, reasons);
        if let Some(refused) = crate::model::refused_step(self, &[], y, d_clock, weight) {
            *out = refused;
            return;
        }
        // A weight below the smallest normal double is a weight of 0: what
        // it would teach is below a double's resolution, and its reciprocal
        // is not finite.
        let weight = if weight < f64::MIN_POSITIVE {
            0.0
        } else {
            weight
        };
        let lam = self.cfg.decay.portable_factor(d_clock);
        self.w_sum = lam * self.w_sum + weight;
        let shift = self.cfg.floc.unwrap_or(0.0);
        let fixed_loc = self.cfg.floc.is_some();
        let bound = self.cfg.start_rows();
        for (j, f) in self.fit.iter_mut().enumerate() {
            let mut t = self.t.get_mut(j);
            let mut sk = self.skewt.get_mut(j);
            let mut ge = self.ged.get_mut(j);
            let mut js = self.jsu.get_mut(j);
            let mut ni = self.nig.get_mut(j);
            // A history the decay ages into the subnormal range is
            // forgotten, as one it ages to exactly 0 is: what is left of it
            // is below a double's resolution beside any row it meets.
            if f.n_eff() != 0.0 && lam * f.n_eff() < f64::MIN_POSITIVE {
                *f = EwDiag::new(1);
                if let Some(t) = t.as_deref_mut() {
                    *t = TFit::new();
                }
                if let Some(s) = sk.as_deref_mut() {
                    *s = SkewTFit::new();
                }
                if let Some(g) = ge.as_deref_mut() {
                    *g = GedFit::new();
                }
                if let Some(g) = js.as_deref_mut() {
                    *g = Fit4::new();
                }
                if let Some(g) = ni.as_deref_mut() {
                    *g = Fit4::new();
                }
            }
            if let Some(t) = t.as_deref_mut() {
                t.decay(lam);
            }
            if let Some(s) = sk.as_deref_mut() {
                s.decay(lam);
            }
            if let Some(g) = ge.as_deref_mut() {
                g.decay(lam);
            }
            if let Some(g) = js.as_deref_mut() {
                g.decay(lam);
            }
            if let Some(g) = ni.as_deref_mut() {
                g.decay(lam);
            }
            match y.get(j).copied().flatten() {
                Some(v) if weight > 0.0 => {
                    let w_before = lam * f.n_eff();
                    if let Some(t) = t.as_deref_mut() {
                        t.count(w_before, weight);
                    }
                    if let Some(s) = sk.as_deref_mut() {
                        s.count(w_before, weight);
                    }
                    if let Some(g) = ge.as_deref_mut() {
                        g.count(w_before, weight);
                    }
                    if let Some(g) = js.as_deref_mut() {
                        g.learn_moments(f, v - shift, lam, weight);
                    }
                    if let Some(g) = ni.as_deref_mut() {
                        g.learn_moments(f, v - shift, lam, weight);
                    }
                    f.update_one(v - shift, lam, weight);
                    let floc = self.cfg.floc;
                    if let Some(t) = t {
                        if t.started() {
                            t.learn(v, weight, w_before, fixed_loc);
                        } else {
                            t.try_start(v, weight, bound, floc);
                        }
                    }
                    if let Some(s) = sk {
                        if s.started() {
                            s.learn(v, weight, w_before, fixed_loc);
                        } else {
                            s.try_start(v, weight, bound, floc);
                        }
                    }
                    if let Some(g) = ge {
                        if g.started() {
                            g.learn(v, weight, w_before, fixed_loc);
                        } else {
                            g.try_start(v, weight, bound, floc);
                        }
                    }
                    match js {
                        Some(g) if fixed_loc && g.started() => {
                            g.learn::<JsuAtLoc>(v, weight, w_before, fixed_loc);
                        }
                        Some(g) if fixed_loc => {
                            g.try_start::<JsuAtLoc>(v, weight, bound, f, floc);
                        }
                        Some(g) if g.started() => {
                            g.learn::<JsuFree>(v, weight, w_before, fixed_loc);
                        }
                        Some(g) => {
                            g.try_start::<JsuFree>(v, weight, bound, f, floc);
                        }
                        None => {}
                    }
                    match ni {
                        Some(g) if fixed_loc && g.started() => {
                            g.learn::<NigAtLoc>(v, weight, w_before, fixed_loc);
                        }
                        Some(g) if fixed_loc => {
                            g.try_start::<NigAtLoc>(v, weight, bound, f, floc);
                        }
                        Some(g) if g.started() => {
                            g.learn::<NigFree>(v, weight, w_before, fixed_loc);
                        }
                        Some(g) => {
                            g.try_start::<NigFree>(v, weight, bound, f, floc);
                        }
                        None => {}
                    }
                }
                _ => f.update_one(0.0, lam, 0.0),
            }
        }
    }
}

impl DistFit {
    /// The rows every target's start buffers now.
    fn start_rows_held(&self) -> usize {
        self.t.iter().map(TFit::start_len).sum::<usize>()
            + self.skewt.iter().map(SkewTFit::start_len).sum::<usize>()
            + self.ged.iter().map(GedFit::start_len).sum::<usize>()
            + self.jsu.iter().map(Fit4::start_len).sum::<usize>()
            + self.nig.iter().map(Fit4::start_len).sum::<usize>()
    }
}

impl OnlineModel for DistFit {
    /// The group's cap, a setting of the run: a state saved under another
    /// goes on under this one, each start's buffer held at once to the rows
    /// its share now holds, the oldest leaving first as they would at the
    /// next row (review 2026-12-05, IMP-06: the cap a state was built with
    /// was kept whatever the caller gave).
    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
        let bound = self.cfg.start_rows();
        self.t.iter_mut().for_each(|f| f.start_mut().trim(bound));
        self.skewt
            .iter_mut()
            .for_each(|f| f.start_mut().trim(bound));
        self.ged.iter_mut().for_each(|f| f.start_mut().trim(bound));
        self.jsu.iter_mut().for_each(|f| f.start_mut().trim(bound));
        self.nig.iter_mut().for_each(|f| f.start_mut().trim(bound));
    }

    /// A family fitted by likelihood: the fits and the starts' buffered
    /// rows, against the group's cap. The buffers are held under it by
    /// their own bound, the oldest row leaving as a new one comes, so a row
    /// never takes the state past it. `None` for the normal family, whose
    /// state its settings fix.
    fn held_state(&self) -> Option<(u64, u64)> {
        self.cfg.family.fitted_by_likelihood().then(|| {
            let fixed = self.cfg.n_targets as u64 * self.cfg.target_bytes() + 16;
            let rows = self.start_rows_held() as u64 * start::ROW_BYTES;
            (fixed.saturating_add(rows), self.cfg.cap())
        })
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.extend(self.fit.iter().map(EwDiag::n_eff));
        true
    }

    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        self.step_with(x, y, d_clock, weight, out, None);
    }

    fn predict(&self, _x: &[f64], _d_clock: f64) -> Step {
        self.predict_with(&[], &[], _d_clock)
    }

    /// The row's own target is read for `pit` and `log_score`, both scored
    /// against the fit before the row.
    fn predict_with(&self, _x: &[f64], y: &[Option<f64>], _d_clock: f64) -> Step {
        let mut out = Step::default();
        self.read_into(y, &mut out, None);
        out
    }

    fn state(&self) -> State {
        State::new(ModelState::DistFit(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::DistFit(m) => {
                let m = (**m).clone();
                crate::model::check_cfg("dist_fit", m.cfg.validate())?;
                let n = m.cfg.n_targets;
                let (n_t, n_skewt, n_ged, n_jsu, n_nig) = match m.cfg.family {
                    DistFamily::Normal => (0, 0, 0, 0, 0),
                    DistFamily::StudentT => (n, 0, 0, 0, 0),
                    DistFamily::SkewT => (0, n, 0, 0, 0),
                    DistFamily::Ged => (0, 0, n, 0, 0),
                    DistFamily::JohnsonSu => (0, 0, 0, n, 0),
                    DistFamily::Nig => (0, 0, 0, 0, n),
                };
                if m.fit.len() != m.cfg.n_targets
                    || !(m.w_sum.is_finite() && m.w_sum >= 0.0)
                    || m.fit.iter().any(|f| f.k() != 1)
                    || m.t.len() != n_t
                    || !m.t.iter().all(TFit::sound)
                    || m.skewt.len() != n_skewt
                    || !m.skewt.iter().all(SkewTFit::sound)
                    || m.ged.len() != n_ged
                    || !m.ged.iter().all(GedFit::sound)
                    || m.jsu.len() != n_jsu
                    || !m.jsu.iter().all(Fit4::sound::<JsuFree>)
                    || m.nig.len() != n_nig
                    || !m.nig.iter().all(Fit4::sound::<NigFree>)
                {
                    return Err(crate::model::damaged(
                        "dist_fit",
                        "its moments have the wrong shape",
                    ));
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "dist_fit",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        self.cfg.n_targets
    }

    /// The model reads no features.
    fn n_features(&self) -> usize {
        0
    }

    fn n_outputs(&self) -> usize {
        self.cfg.n_targets * self.cfg.slots()
    }
}

mod fit4;
mod ged;
mod johnson_su;
mod nig;
mod skew_t;
mod skewt_fit;
mod start;
#[cfg(test)]
mod state_tests;
mod student_t;
mod t_fit;
#[cfg(test)]
mod tests;
mod trusted;
