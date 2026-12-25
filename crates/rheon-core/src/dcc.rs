//! `dcc`: dynamic conditional correlation (Engle 2002) and its asymmetric
//! form (Cappiello, Engle and Sheppard 2006), a full `k × k` correlation
//! matrix of `k` return series that moves every row, with its parameters
//! given or estimated online by recursive quasi-likelihood.
//!
//! **Two stages.** Each series' variance `s_{i,t}` comes from its own
//! GARCH margin (the `garch` model's, one per target, its start and
//! estimator unchanged), and its standardized residual `z_{i,t} = e_{i,t}
//! /√s_{i,t}` is read with the variance of the row before the row is
//! learned. A margin whose start does not tell a variance process from a
//! constant variance on every row its cap holds ([`Garch::no_effect`], its
//! buffer at its bound, so more rows add no evidence a try can hold) is a
//! constant-variance margin: the likelihood ratio that does not reject
//! says that model is adequate, and it is identified, so its `z` is the
//! return over the root of the
//! weighted mean of the series' squared returns before the row, and its
//! variance is still reported as withheld. Which way a row is standardized
//! is read from the margins as the row finds them, before they learn it, so
//! the step reads what the prediction did. When such a margin later finds
//! its process, the row it starts on is read and learned by the null, and
//! the stage starts afresh after it, its start included, so no fit or step
//! reads a series standardized two ways; while every margin finds its
//! process before its first usable row, nothing changes. A margin whose
//! later try at its bound does not converge reads neither way, so the stage
//! learns nothing until that margin's next try. With `margins` absent the
//! targets are taken as standardized residuals already, for margins fitted
//! elsewhere.
//!
//! **The recursion**, with `n_t = z_t ⊙ 1[z_t < 0]` (the negative parts):
//!
//! ```text
//! Q_{t+1} = (1 − a − b) Q̄ − g N̄ + a z_t z_tᵀ + g n_t n_tᵀ + b Q_t
//! R_t     = diag(Q_t)^{−1/2} Q_t diag(Q_t)^{−1/2}
//! ```
//!
//! `g = 0` is DCC(1,1) (`asymmetric` false, `g` absent); `R_t` is the
//! correlation reported for row `t`, from the rows before it (hard rule 2).
//! The targets are the weighted means of the rows learned, `Q̄` of `z zᵀ`
//! and `N̄` of `n nᵀ`, on the stage's weight `W` (below): `Q̄ ← Q̄ + (w/W)(z
//! zᵀ − Q̄)` after each learned row, before the next `Q` is formed.
//!
//! **The admissible set** is `a, b, g ≥ 0` and `a + b + δ g ≤ 1 − 10⁻⁴`,
//! `δ` the largest eigenvalue of `Q̄^{−1/2} N̄ Q̄^{−1/2}`: exactly where the
//! intercept `(1 − a − b) Q̄ − g N̄` is positive semi-definite, so every
//! `Q_t` is positive definite. It is also where a covariance-stationary
//! `Q_t` exists, given innovations with a finite fourth moment: the moment
//! recursions' matrices are `b I` and `b² I`, so `δ` enters only through
//! positivity. A Student-t margin's `ν ≤ 4` has no fourth moment, and is
//! said once ([`Dcc::take_heavy_tail`]). The set moves with the targets,
//! so it is held at every row: an estimate, or given parameters, that the
//! targets have left outside are projected back onto it before the next
//! `Q` is formed (given parameters are projected afresh each row, so they
//! return once the targets do). Without `g` the set is `a + b ≤ 1 − 10⁻⁴`.
//!
//! **The estimator** (`params` absent). Row `t`'s quasi-log-likelihood is
//! `l_t = −½ (ln |R_t| + z_tᵀ R_t⁻¹ z_t)`; its score is `½ (uᵀ ∂R_i u −
//! tr(R⁻¹ ∂R_i))`, `u = R⁻¹ z`, and its expected information `I_ij = ½
//! tr(R⁻¹ ∂R_i R⁻¹ ∂R_j)`, with `∂R` from `∂Q`, which its own recursion
//! carries at the parameters of its time (`dcc::rows`). Each learned row of
//! weight `w` steps
//!
//! ```text
//! W ← λ W + w,   r = w / W
//! H ← H + r (I_t − H)
//! θ ← Proj_H(θ + r H⁻¹ g_t)
//! ```
//!
//! the recursive prediction-error method, whose estimate agrees with the
//! batch fit's to first order; `Proj_H` is the nearest point of the set in
//! `H`'s metric. `λ` is the decay's factor for the row's clock step; with
//! no decay `r = 1/(n + N)` after a start of `N` rows, and with a
//! half-life it floors at `1 − λ`, a tracking estimator whose targets and
//! information forget at the same rate.
//!
//! **The start.** The stage's first `warm_rows` learned rows (by default
//! [`default_dcc_warm_rows`], `max(64, next_power_of_two(2k))`, each later
//! try on twice as many), or the rows of its first `warm_span` of the clock (up to and
//! including the first at or past the span), are buffered and report no
//! correlation; the targets are their weighted means, the parameters the
//! batch quasi-likelihood's maximum over them with `Q_1 = Q̄` (projected
//! Fisher scoring from a grid, run to its rounding, `dcc::fit`), and the
//! buffer is replayed at the fit to build `H` and the recursion. With
//! `params` given, the start only forms the targets.
//!
//! **A start reports only a recursion its rows identify**, judged by the
//! condition, not by a count of rows. Its fit is withheld unless the
//! likelihood-ratio statistic against constant correlation (`a = b = 0`,
//! and `g = 0`), at Kish's count of the weights, reaches χ² for those
//! restrictions at the try's share of the level 0.001 spent over all the
//! start's tries, `0.001 / (j (j + 1))` at the `j`-th -- 15.2 for DCC's two
//! and 17.7 for ADCC's three at the first, 23.2 and 25.2 at the tenth -- so
//! a stream with no correlation dynamics starts with chance at most 0.001
//! however long it waits, where a fixed level a try makes that near
//! certain; and the information there is positive definite; a buffer whose `Q̄` is not
//! positive definite past its rounding (fewer rows than series, a series
//! constant over them, or two the same: `dcc::mat::definite`) is withheld
//! too, and so is one whose learned parameters' Kish count is not above
//! `k`. Its parameters must be localized, by one of two gates. A start
//! whose `warm_rows` or `warm_span` was given reads the expected
//! information: each asymptotic standard error at Kish's count at most `1 /
//! (2 Φ⁻¹(0.9995)) ≈ 0.152` (`a`, `b`, and `δ g` for ADCC), the shock
//! feedback `a + δ g` above 0, and the distance `1 − P` of the persistence
//! from 1 within twice its error of 0 (`SE(P)/(1 − P) ≤ 2`). The default
//! start, neither given, reads the same quantities from the conservative
//! Bollerslev-Wooldridge sandwich `max(G⁻¹, G⁻¹ J G⁻¹)`, the errors within
//! half that bound and the feedback's relative error within `1 /
//! Φ⁻¹(0.95)`, so heavy-tailed innovations wait for the rows their larger
//! score variance needs: as `garch`'s default start, whose handoff at the
//! plain cuts left the online estimate two to seven times as far from the
//! batch fit. A fit that
//! passes but is not at its optimum, the gain its projected Newton step
//! predicts over `10⁻⁶` nats (the Newton decrement inside the set), is not
//! stepped from either. A try that does not start keeps its
//! buffer: the next waits for as many new rows as had come in all at it,
//! so twice the rows while the cap holds them, and from then on the latest
//! rows the cap holds, the oldest leaving as each new one comes
//! ([`Dcc::dropped`] counts them), each try at a doubling of the rows seen:
//! a stream that never starts pays a try's passes over its buffer once a
//! doubling, not once a buffer. Nothing is cleared,
//! which could not cure a shortage of rows, and no count of tries ends the
//! wait. While a fit is withheld the bank names the wait `not_identified`
//! ([`Dcc::no_effect`]); a fit short of its optimum alone is the start's
//! own warm-up still. How the iteration stopped decides nothing. Under a
//! decay the evidence a buffer holds stops growing: its rows' weights are
//! decayed to the last, so Kish's count of them is near `(1 + λ)/(1 − λ)`
//! at most, 289 at a half-life of 100 rows, however many are buffered; a
//! half-life must be several times the rows that tell the recursion from a
//! constant correlation, or each try is a draw at the same odds. The GARCH
//! margins buffer their own start first (from 64 rows by default, held to
//! their own test of a variance process), so with margins the correlation
//! reports from the margins' start plus the stage's.
//!
//! **What a row reports**, before it is learned: with margins, each
//! series' variance; the correlation `R_t` of each pair `i < j`; and the
//! row's Gaussian log-density under `R_t`, `−½ (k ln 2π + ln |R_t| + z_tᵀ
//! R_t⁻¹ z_t)`, where every `z` is known. Not a number while the weight is
//! under `min_weight`, the correlation and the density before the start.
//!
//! **Rows, weights and the clock.** The recursion is per observation, as a
//! GARCH's is: `Q_{t+1}` follows row `t` however far back on the clock it
//! was. The decay acts on the clock: on the targets, the weight and the
//! estimator's gain. A row of weight 0, or with any series' residual
//! absent, does not step the recursion, the targets or the estimate; it
//! decays the weights by its clock step. `weight_sum` is every row's weight
//! before the row and before its own decay (hard rule 8), a row with an
//! absent series' included; the margins keep their own.
//!
//! **State**, in bytes: the stage's `8 ((2 + s) k² + e (p k² + p²) + p) +
//! 48`, `s` 1 for the asymmetric model, `p` its parameters (2 or 3), `e`
//! 1 when they are estimated: `32 k² + 96` for DCC and `48 k² + 144` for
//! ADCC, estimated, `16 k² + 64` and `24 k² + 72` given; the start's buffer,
//! `8 (k + 2)` a row until it is fitted, at most what `max_state_bytes`
//! holds beside the rest; 32 of the model's, and with margins `17 k` for
//! each series' constant-variance null; and the
//! margins' (`garch`'s state, 168 a series for `garch` with normal
//! innovations, with its own start's buffer of 16 bytes a row a series
//! until it is fitted). The margins' start comes before the stage's, so the
//! peak is the larger of the two. A row costs `O(p k³)`: the factor and
//! inverse of `R`, and `R⁻¹ ∂R` for each parameter.
//!
//! **Math library.** Log-likelihood evaluation calls `libm::log` alongside
//! `dcc::mat` so the start's Fisher-scoring optimizer and grid argmax stop at
//! the same discrete fit on every platform.

use std::cell::RefCell;

use serde::{Deserialize, Serialize};

use crate::clock_span::{HeldCap, Place, check_max_state_bytes, start_due};
use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::{Decay, Garch, GarchCfg, GarchDist, Stamp};

mod fit;
mod mat;
mod region;
mod rows;

pub use region::PERSISTENCE_CAP as DCC_PERSISTENCE_CAP;
use region::{PERSISTENCE_CAP, delta, identity, inside, project, project_into};
use rows::{WORK, advance, quad, read, score_info};

/// Default initial batch size for the correlation stage's adaptive doubling
/// start when neither `warm_rows` nor `warm_span` is given: `64`, the
/// smallest power of two above the unit-information floor
/// `4 χ²₁(0.999) ≈ 43.3` for `SE ≤ 1 / (2 √χ²₁(0.999))`.
pub const DCC_WARM_ROWS: usize = 64;

/// Default initial batch size for the correlation stage of `n_targets`
/// series when neither `warm_rows` nor `warm_span` is given:
/// `max(64, next_power_of_two(2 * n_targets))`, so the first try has more
/// rows than series, as a positive definite `Q̄` needs; each later try is
/// on twice the rows (`n0, 2 n0, 4 n0, …`) while `max_state_bytes` holds
/// them. It only places the tries: the checks of the module docs decide.
pub fn default_dcc_warm_rows(n_targets: usize, _asymmetric: bool) -> usize {
    DCC_WARM_ROWS.max((2 * n_targets.max(2)).next_power_of_two())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DccCfg {
    /// The series, one per target; at least 2.
    pub n_targets: usize,
    /// The asymmetric model (ADCC), with `gamma` and `N̄`.
    #[serde(default)]
    pub asymmetric: bool,
    /// Each series' GARCH margin: its `vol`, `dist`, `truncation`,
    /// `variance_targeting`, `warm_rows` and `warm_span` are read; its
    /// `n_targets` is this model's, its horizon 1, its `min_weight` 0 and
    /// its cap this model's less the stage's fixed bytes. `None` takes the
    /// targets as standardized residuals already.
    #[serde(default)]
    pub margins: Option<GarchCfg>,
    /// `(alpha, beta)` or `(alpha, beta, gamma)` given, held rather than
    /// estimated.
    #[serde(default)]
    pub params: Option<Vec<f64>>,
    /// The targets', the weight's and the estimator's decay.
    pub decay: Decay,
    /// The stage's start, when `warm_span` is not given.
    pub warm_rows: usize,
    /// The stage's start as a span of the clock, in its units.
    #[serde(default)]
    pub warm_span: Option<f64>,
    /// `weight_sum` before a row reports.
    pub min_weight: f64,
    /// The bytes a group's state may hold, the starts' buffers included;
    /// `None` is 256 KB.
    #[serde(default)]
    pub max_state_bytes: Option<u64>,
    /// The default start, neither `warm_rows` nor `warm_span` given: its
    /// handoff is held to the sandwich's tighter gate
    /// (`fit::Fit::adaptive_se_identified`), as `garch`'s default start is.
    /// Written only when true.
    #[serde(default, skip_serializing_if = "is_false")]
    pub adaptive_start: bool,
}

fn is_false(v: &bool) -> bool {
    !*v
}

impl DccCfg {
    /// The parameters: `(alpha, beta)`, or `(alpha, beta, gamma)` for the asymmetric
    /// model.
    pub fn n_params(&self) -> usize {
        2 + usize::from(self.asymmetric)
    }

    /// The parameters' names, in the order `coefficients` gives them.
    pub fn names(&self) -> &'static [&'static str] {
        &["alpha", "beta", "gamma"][..self.n_params()]
    }

    /// Whether the parameters are estimated rather than given.
    pub fn estimates(&self) -> bool {
        self.params.is_none()
    }

    /// The pairs `i < j`, `k (k − 1)/2`.
    pub fn n_pairs(&self) -> usize {
        self.n_targets * (self.n_targets - 1) / 2
    }

    /// A row's report: the margins' variances (with margins), the pairs'
    /// correlations, and the log-density.
    pub fn n_outputs(&self) -> usize {
        self.margins.as_ref().map_or(0, |_| self.n_targets) + self.n_pairs() + 1
    }

    fn cap(&self) -> u64 {
        self.max_state_bytes
            .unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES)
    }

    /// The stage's bytes with no row buffered: `8 ((2 + s) k² + e (p k² +
    /// p²) + p) + 48`.
    pub fn stage_bytes(&self) -> u64 {
        let k = self.n_targets as u64;
        let p = self.n_params() as u64;
        let s = u64::from(self.asymmetric);
        let e = u64::from(self.estimates());
        8 * ((2 + s) * k * k + e * (p * k * k + p * p) + p) + 48
    }

    /// The model's own bytes beside the stage's and the margins': 32, and
    /// with margins each series' constant-variance null, `17 k`.
    pub fn own_bytes(&self) -> u64 {
        32 + if self.margins.is_some() {
            17 * self.n_targets as u64
        } else {
            0
        }
    }

    /// The bytes one buffered row of the stage's start holds: `8 (k + 2)`.
    pub fn row_bytes(&self) -> u64 {
        8 * (self.n_targets as u64 + 2)
    }

    /// The margins' configuration as the model runs them.
    fn margin_cfg(&self) -> Option<GarchCfg> {
        self.margins.as_ref().map(|m| GarchCfg {
            n_targets: self.n_targets,
            horizons: Vec::new(),
            min_weight: 0.0,
            max_state_bytes: Some(
                self.cap()
                    .saturating_sub(self.stage_bytes() + self.own_bytes())
                    .max(1),
            ),
            ..m.clone()
        })
    }

    /// The most the state holds by the settings: the margins' start beside
    /// the stage's fixed bytes, or the margins after their start beside the
    /// stage's buffer; a span's buffers count no rows, which are checked as
    /// they come.
    pub fn peak_bytes(&self) -> u64 {
        let fixed = self.stage_bytes() + self.own_bytes();
        let stage_rows = if self.warm_span.is_some() {
            0
        } else {
            self.warm_rows as u64
        };
        // Saturating (review 584, X3-4): a row count whose bytes pass
        // `u64` is past every cap, where a wrap read it as a few bytes.
        let buffer = stage_rows.saturating_mul(self.row_bytes());
        match self.margin_cfg() {
            None => fixed.saturating_add(buffer),
            Some(m) => {
                let m_rows = if m.warm_span.is_some() {
                    0
                } else {
                    m.warm_rows
                };
                let first = Garch::state_bytes(&m, m_rows).saturating_add(fixed);
                let second = Garch::state_bytes(&m, 0)
                    .saturating_add(fixed)
                    .saturating_add(buffer);
                first.max(second)
            }
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_targets < 2 {
            return Err(format!(
                "dcc: it needs at least two targets, the series whose correlation it models, but \
                 it has {}. Name two or more return columns in targets.",
                self.n_targets
            ));
        }
        if let Some(p) = &self.params {
            let want = self.n_params();
            if p.len() != want {
                return Err(format!(
                    "dcc: params must hold {want} values, ({}), but it holds {}. Give {}, or \
                     leave params out to estimate them.",
                    self.names().join(", "),
                    p.len(),
                    if self.asymmetric {
                        "alpha, beta and gamma for the asymmetric model"
                    } else {
                        "alpha and beta"
                    },
                ));
            }
            if p.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
                return Err(format!(
                    "dcc: params must be finite and at least 0, but they are {p:?}. A negative \
                     alpha, beta or gamma can take the correlation matrix out of the positive definite \
                     cone. Give values of 0 or more."
                ));
            }
            let ab = p[0] + p[1];
            if ab.is_nan() || ab > PERSISTENCE_CAP {
                return Err(format!(
                    "dcc: alpha + beta must be at most 1 - 1e-4, but it is {}. At 1 or more the \
                     recursion's intercept (1 - alpha - beta) Qbar is not positive definite, and Q \
                     does not revert to its target. Lower alpha or beta.",
                    ab
                ));
            }
        }
        if let Err(e) = self.decay.check() {
            return Err(format!("dcc: {e}"));
        }
        if self.warm_span.is_none() && self.warm_rows == 0 {
            return Err(format!(
                "dcc: warm_rows must be at least 1, but it is 0. The start forms the targets \
                 and fits the parameters on these rows. Set warm_rows to 1 or more, or \
                 leave it out for the default, which doubles from max({DCC_WARM_ROWS}, the \
                 next power of two of twice the series)."
            ));
        }
        if let Some(span) = self.warm_span
            && !(span.is_finite() && span > 0.0)
        {
            return Err(format!(
                "dcc: warm_span must be a finite span above 0, but it is {span}. Give the \
                 clock span the start buffers, or leave it out for warm_rows."
            ));
        }
        crate::model::check_min_weight("dcc", self.min_weight)?;
        check_max_state_bytes("dcc", self.max_state_bytes)?;
        let peak = self.peak_bytes();
        if peak > self.cap() {
            return Err(format!(
                "dcc: its state would hold {peak} bytes, past {}, with {} \
                 targets: {} bytes for the correlation stage, {} a row of its start's buffer{}. \
                 Lower warm_rows{}, or raise max_state_bytes.",
                crate::cap_words::cap_of(self.cap()),
                self.n_targets,
                self.stage_bytes(),
                self.row_bytes(),
                if self.margins.is_some() {
                    ", and the margins' state and their start's buffer beside it"
                } else {
                    ""
                },
                if self.margins.is_some() {
                    " or the margins' warm_rows"
                } else {
                    ""
                },
            ));
        }
        if let Some(m) = self.margin_cfg() {
            m.validate().map_err(|e| format!("dcc: {e}"))?;
        }
        Ok(())
    }
}

/// The correlation stage: the recursion, its targets, the estimate and
/// the start's buffer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Stage {
    started: bool,
    /// The parameters as they stand: not a number before an estimating
    /// start, the given ones (projected) otherwise.
    theta: Vec<f64>,
    qbar: Vec<f64>,
    /// `N̄`, the asymmetric model's; empty otherwise.
    nbar: Vec<f64>,
    /// `Q` for the next row.
    q: Vec<f64>,
    /// `∂Q/∂θ`, `p` matrices; empty with given parameters.
    dq: Vec<f64>,
    /// The estimator's information; empty with given parameters.
    h: Vec<f64>,
    /// The stage's weight, decayed, the start's included.
    w: f64,
    /// The decay since the stage last learned a row, carried to the next.
    pending: f64,
    /// The start's rows: each `z`, its weight and its decay factor from the
    /// row before. At its bound, a ring whose oldest row is at `head`.
    buffer: Vec<f64>,
    /// The ring's oldest row once the buffer is at its bound; 0 before.
    #[serde(default)]
    head: usize,
    first: Option<Stamp>,
    /// The start's fit was at its optimum by the projected step's gain.
    sound: bool,
    /// The tries of the start that did not start: a `Q̄` not positive
    /// definite, a fit its rows did not identify, or one short of its
    /// optimum.
    #[serde(default)]
    refits: u32,
    /// The rows the buffer held at the last try; 0 before one.
    #[serde(default)]
    tried: u64,
    /// The rows buffered since the last try.
    #[serde(default)]
    since: u64,
    /// The rows the buffer let go at its bound, oldest first.
    #[serde(default)]
    dropped: u64,
    /// The last try did not tell its recursion from constant correlation,
    /// or its `Q̄` lacked rank: the fit is withheld, and the start waits.
    #[serde(default)]
    withheld: bool,
    /// The last start's likelihood-ratio statistic against constant
    /// correlation, at Kish's count; not a number before one.
    #[serde(default = "nan", with = "crate::humanfloat::f64_or_tag")]
    lr: f64,
    /// Rows whose `Q` did not give a correlation, after which it restarted
    /// from the target.
    repairs: u64,
}

impl Stage {
    fn new(cfg: &DccCfg) -> Self {
        let (k, p) = (cfg.n_targets, cfg.n_params());
        let kk = k * k;
        let est = cfg.estimates();
        Self {
            started: false,
            theta: cfg.params.clone().unwrap_or_else(|| vec![f64::NAN; p]),
            qbar: vec![0.0; kk],
            nbar: if cfg.asymmetric {
                vec![0.0; kk]
            } else {
                Vec::new()
            },
            q: vec![0.0; kk],
            dq: if est { vec![0.0; p * kk] } else { Vec::new() },
            h: if est { vec![0.0; p * p] } else { Vec::new() },
            w: 0.0,
            pending: 1.0,
            buffer: Vec::new(),
            head: 0,
            first: None,
            sound: false,
            refits: 0,
            tried: 0,
            since: 0,
            dropped: 0,
            withheld: false,
            lr: f64::NAN,
            repairs: 0,
        }
    }

    fn has_shape(&self, cfg: &DccCfg) -> bool {
        let (k, p) = (cfg.n_targets, cfg.n_params());
        let kk = k * k;
        let est = cfg.estimates();
        self.theta.len() == p
            && self.qbar.len() == kk
            && self.q.len() == kk
            && self.nbar.len() == if cfg.asymmetric { kk } else { 0 }
            && self.dq.len() == if est { p * kk } else { 0 }
            && self.h.len() == if est { p * p } else { 0 }
            && self.buffer.len().is_multiple_of(k + 2)
            && (self.head == 0 || self.head < self.buffer.len() / (k + 2))
            && (!self.started || (self.buffer.is_empty() && self.tried == 0))
    }

    /// Whether the stage's values are ones a stream writes (review
    /// 2026-12-05, IMP-24): a weight at or above 0; a carried decay, a
    /// product of factors in `[0, 1]`, there too; each parameter at or above
    /// 0, or not a number before an estimating start and only then; and
    /// targets, `Q`, its sensitivities, the information and the start's
    /// rows finite. Nothing past the shape was checked, and a crafted value
    /// read as a silently wrong correlation.
    fn has_values(&self) -> bool {
        let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
        self.w.is_finite()
            && self.w >= 0.0
            && (0.0..=1.0).contains(&self.pending)
            && self
                .theta
                .iter()
                .all(|t| (t.is_nan() && !self.started) || (t.is_finite() && *t >= 0.0))
            && finite(&self.qbar)
            && finite(&self.nbar)
            && finite(&self.q)
            && finite(&self.dq)
            && finite(&self.h)
            && finite(&self.buffer)
    }

    fn rows(&self, cfg: &DccCfg) -> usize {
        self.buffer.len() / (cfg.n_targets + 2)
    }
}

fn nan() -> f64 {
    f64::NAN
}

/// What a row's report left in the thread's [`rows::Work`] for the stage's
/// `Q` and the row's `z`, for the step that follows it on the same row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Read {
    /// Nothing of this row's: the step reads `Q` itself.
    None,
    /// `Q` gave no correlation.
    Failed,
    /// `R`'s factor and inverse, and `u = R⁻¹ z`.
    Quad,
}

thread_local! {
    /// The margins' report and the row's residuals and variances, read on
    /// the row and dropped.
    static ROW: RefCell<(Step, Vec<f64>, Vec<f64>)> = RefCell::new((Step::default(), Vec::new(), Vec::new()));
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dcc {
    cfg: DccCfg,
    margins: Option<Garch>,
    stage: Stage,
    /// The weight learned, decayed.
    w_sum: f64,
    /// The stage's place on the clock, for a start of a span.
    place: Option<Place>,
    over: Option<u64>,
    warned: bool,
    warning: Option<u64>,
    /// A margin whose fitted `ν` is at most 4, not yet taken.
    heavy: Option<(usize, f64)>,
    /// That has been said.
    told: bool,
    /// With margins, each series' constant-variance null: the weighted mean
    /// of its squared returns and their weight, over every row it was
    /// learned on. A margin whose start found no variance process
    /// standardizes by it. Empty without margins; last, and not written
    /// empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    null_e2: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    null_w: Vec<f64>,
    /// Which series the stage has read by that null: when such a margin
    /// finds its process, the stage starts afresh at the end of that row,
    /// so no fit or step reads a series standardized two ways.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    nulled: Vec<bool>,
}

impl Dcc {
    pub fn new(cfg: DccCfg) -> Result<Self, String> {
        cfg.validate()?;
        let margins = match cfg.margin_cfg() {
            Some(m) => Some(Garch::new(m).map_err(|e| format!("dcc: {e}"))?),
            None => None,
        };
        Ok(Self {
            stage: Stage::new(&cfg),
            margins,
            w_sum: 0.0,
            place: cfg.warm_span.map(|_| Place::default()),
            over: None,
            warned: false,
            warning: None,
            heavy: None,
            told: false,
            null_e2: if cfg.margins.is_some() {
                vec![0.0; cfg.n_targets]
            } else {
                Vec::new()
            },
            null_w: if cfg.margins.is_some() {
                vec![0.0; cfg.n_targets]
            } else {
                Vec::new()
            },
            nulled: if cfg.margins.is_some() {
                vec![false; cfg.n_targets]
            } else {
                Vec::new()
            },
            cfg,
        })
    }

    pub fn cfg(&self) -> &DccCfg {
        &self.cfg
    }

    /// Every row's weight before the next row (hard rule 8), a row with an
    /// absent series' included.
    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// The parameters as they stand, `(a, b)` or `(a, b, g)`: not a number
    /// before an estimating start; given ones as the set holds them.
    pub fn coefficients(&self) -> Vec<f64> {
        self.stage.theta.clone()
    }

    /// Whether the correlation stage's start has been fitted.
    pub fn started(&self) -> bool {
        self.stage.started
    }

    /// Whether the start's fit was at its optimum, by the gain its
    /// projected Newton step predicts (false before it, and with given
    /// parameters).
    pub fn start_sound(&self) -> bool {
        self.stage.sound
    }

    /// The tries of the start that did not start: a target that was not
    /// positive definite, a fit its rows did not identify, or one short of
    /// its optimum.
    pub fn refits(&self) -> u32 {
        self.stage.refits
    }

    /// The rows the start's buffer let go, oldest first, once it held all
    /// the cap holds (0 while it grows).
    pub fn dropped(&self) -> u64 {
        self.stage.dropped
    }

    /// The last start's likelihood-ratio statistic against constant
    /// correlation, at Kish's count (not a number before one, and with
    /// given parameters).
    pub fn start_lr(&self) -> f64 {
        self.stage.lr
    }

    /// Whether the model holds rows for a start, its own or its margins',
    /// and is not waiting on [`Self::no_effect`].
    pub fn starting(&self) -> bool {
        !self.stage.started && !self.no_effect() && !self.not_converged()
    }

    /// Whether the correlation's stage waits because a margin's start's fit
    /// was not at its optimum, so it buffers more rows
    /// ([`Garch::not_converged`]).
    pub fn not_converged(&self) -> bool {
        !self.stage.started
            && !self.no_effect()
            && self.margins.as_ref().is_some_and(Garch::not_converged)
    }

    /// Whether a fit is withheld because its rows did not identify it: the
    /// correlation's start did not tell its recursion from constant
    /// correlation, or a margin's did not tell its variance from a constant
    /// one; it buffers more rows.
    pub fn no_effect(&self) -> bool {
        !self.stage.started
            && (self.stage.withheld || self.margins.as_ref().is_some_and(Garch::no_effect))
    }

    /// Rows whose `Q` gave no correlation, after which it restarted from
    /// the target (none while the set holds).
    pub fn repairs(&self) -> u64 {
        self.stage.repairs
    }

    /// The margins, where the model runs them.
    pub fn margins(&self) -> Option<&Garch> {
        self.margins.as_ref()
    }

    /// The targets `Q̄` and `N̄` (empty for the symmetric model), row-major.
    pub fn targets(&self) -> (&[f64], &[f64]) {
        (&self.stage.qbar, &self.stage.nbar)
    }

    /// `Q` for the next row, row-major.
    pub fn q(&self) -> &[f64] {
        &self.stage.q
    }

    /// `δ`, the largest eigenvalue of `Q̄^{−1/2} N̄ Q̄^{−1/2}` (0 for the
    /// symmetric model; not a number before the start).
    pub fn delta(&self) -> f64 {
        if !self.stage.started {
            return f64::NAN;
        }
        if !self.cfg.asymmetric {
            return 0.0;
        }
        let mut work = Vec::new();
        delta(
            &self.stage.qbar,
            &self.stage.nbar,
            self.cfg.n_targets,
            &mut work,
        )
        .unwrap_or(f64::NAN)
    }

    /// `a + b + δ g` at the parameters and targets as they stand, held at
    /// or below [`DCC_PERSISTENCE_CAP`].
    pub fn persistence(&self) -> f64 {
        let t = &self.stage.theta;
        t[0] + t[1] + t.get(2).map_or(0.0, |g| g * self.delta())
    }

    /// A margin whose Student-t `ν` was found at or below 4, once: its
    /// position among the targets and `ν`. With no fourth moment the
    /// residuals' `z zᵀ` has no variance, so `Q` is not covariance
    /// stationary and the estimator's score has no variance either.
    pub fn take_heavy_tail(&mut self) -> Option<(usize, f64)> {
        self.heavy.take()
    }

    /// The bytes the state holds as it stands.
    pub fn bytes(&self) -> u64 {
        let m = self.margins.as_ref().map_or(0, Garch::bytes);
        m + self.cfg.stage_bytes() + self.cfg.own_bytes() + 8 * self.stage.buffer.len() as u64
    }

    fn held_cap(&mut self) -> HeldCap<'_> {
        HeldCap {
            over: &mut self.over,
            warned: &mut self.warned,
            warning: &mut self.warning,
        }
    }

    /// Whether any start runs on a span of the clock, so the state's
    /// bytes are checked as rows go in.
    fn spans(&self) -> bool {
        self.cfg.warm_span.is_some()
            || self
                .cfg
                .margins
                .as_ref()
                .is_some_and(|m| m.warm_span.is_some())
    }

    /// Each series' residual by its constant-variance null into `zs`, as
    /// the margins stand before they learn the row ([`Self::null_z`]): what
    /// [`Self::residuals`] reads where a margin gives no residual. Read
    /// before the margins step, so that the row's own learning does not
    /// decide how it is standardized, and the step reads what the
    /// prediction did (hard rule 2 on the row a margin reaches its bound).
    #[cold]
    #[inline(never)]
    fn null_residuals(&self, y: Option<&[Option<f64>]>, zs: &mut Vec<f64>) {
        zs.clear();
        if let Some(g) = &self.margins {
            zs.extend((0..self.cfg.n_targets).map(|j| self.null_z(g, j, y)));
        }
    }

    /// The margins' variances and residuals for the row into `vars` and
    /// `zs` from their report `m`, a margin with no residual read by the
    /// null [`Self::null_residuals`] left in `zs` when `has_null` holds; or
    /// the targets themselves as `z`.
    fn residuals(
        &self,
        m: &Step,
        y: Option<&[Option<f64>]>,
        has_null: bool,
        vars: &mut Vec<f64>,
        zs: &mut Vec<f64>,
    ) {
        let k = self.cfg.n_targets;
        vars.clear();
        if self.margins.is_some() {
            if !has_null {
                // No margin is at its bound, so `null_residuals` would have
                // written `f64::NAN` for every target; clear `zs` (which is a
                // reused thread-local scratch buffer) and write each slot
                // directly so stale rows never leak.
                zs.clear();
                if let Some(pairs) = m.pred.get(..2 * k) {
                    for pair in pairs.as_chunks::<2>().0 {
                        vars.push(pair[0]);
                        let own = pair[1];
                        zs.push(if own.is_finite() { own } else { f64::NAN });
                    }
                } else {
                    for j in 0..k {
                        vars.push(m.pred.get(2 * j).copied().unwrap_or(f64::NAN));
                        let own = m.pred.get(2 * j + 1).copied().unwrap_or(f64::NAN);
                        zs.push(if own.is_finite() { own } else { f64::NAN });
                    }
                }
            } else {
                zs.resize(k, f64::NAN);
                for (j, z) in zs.iter_mut().enumerate() {
                    vars.push(m.pred.get(2 * j).copied().unwrap_or(f64::NAN));
                    let own = m.pred.get(2 * j + 1).copied().unwrap_or(f64::NAN);
                    if own.is_finite() {
                        *z = own;
                    }
                }
            }
        } else {
            zs.clear();
            vars.resize(k, f64::NAN);
            for j in 0..k {
                zs.push(
                    y.and_then(|y| y.get(j).copied().flatten())
                        .unwrap_or(f64::NAN),
                );
            }
        }
    }

    /// Series `j`'s residual standardized by its constant-variance null,
    /// where its margin's start found no variance process on every row its
    /// cap holds: the return over the root of the mean of the squared
    /// returns before it. A likelihood ratio that does not reject, at all
    /// the evidence a try can hold, says the constant variance is adequate,
    /// and that model is identified and computed. A margin still growing
    /// its buffer has evidence to come, and is waited for. Not a number
    /// otherwise.
    fn null_z(&self, g: &Garch, j: usize, y: Option<&[Option<f64>]>) -> f64 {
        let v = self.null_e2.get(j).copied().unwrap_or(0.0);
        match y.and_then(|y| y.get(j).copied().flatten()) {
            Some(e) if g.no_effect_at_bound(j) && v > 0.0 && v.is_finite() => e / v.sqrt(),
            _ => f64::NAN,
        }
    }

    /// Each series' constant-variance null after a learned row of weight
    /// `w`: the weighted mean of the squared returns, on the rows the
    /// margins learn (a return present, a weight above 0).
    fn learn_nulls(&mut self, y: &[Option<f64>], w: f64) {
        for (j, v) in y.iter().enumerate().take(self.null_e2.len()) {
            if let Some(e) = v.filter(|e| e.is_finite()) {
                let big = self.null_w[j] + w;
                let next = self.null_e2[j] + (w / big) * (e * e - self.null_e2[j]);
                if next.is_finite() {
                    self.null_w[j] = big;
                    self.null_e2[j] = next;
                }
            }
        }
    }

    /// Before a learned row of residuals `zs`, the margins' report `m`:
    /// each series this row reads by its constant-variance null (its margin
    /// gave no residual) is marked. A stage loaded with a series so marked
    /// whose margin now gives its residual -- the reset below not yet run,
    /// as a state saved before it was can hold -- starts afresh first.
    #[cold]
    fn hold_one_way(&mut self, k: usize, m: &Step) {
        if self.margins.is_none() || self.nulled.is_empty() {
            return;
        }
        let own = |j: usize| m.pred.get(2 * j + 1).is_some_and(|z| z.is_finite());
        if (0..k).any(|j| self.nulled[j] && own(j)) {
            self.start_afresh();
        }
        for (j, held) in self.nulled[..k].iter_mut().enumerate() {
            *held |= !own(j);
        }
    }

    /// At the end of a row: where a series the stage has read by its
    /// constant-variance null now has its margin's process (the margin
    /// started on this row), the stage starts afresh, so that from the next
    /// row on no fit or step reads a series standardized two ways. The row
    /// itself was read, and learned, by the null, as it was predicted. A
    /// margin whose later try at its bound does not converge reads neither
    /// way, so the stage learns nothing until that margin's next try.
    #[inline]
    fn restart_on_a_margins_start(&mut self, k: usize) {
        let Some(g) = &self.margins else { return };
        if self
            .nulled
            .iter()
            .take(k)
            .enumerate()
            .any(|(j, &h)| h && g.started_at(j))
        {
            self.start_afresh();
        }
    }

    /// The stage started afresh, its buffer and any start dropped, its
    /// tries, rows let go and repairs still counted, and no series marked.
    #[cold]
    #[inline(never)]
    fn start_afresh(&mut self) {
        let s = &self.stage;
        let (refits, dropped, repairs) = (s.refits, s.dropped, s.repairs);
        self.stage = Stage::new(&self.cfg);
        self.stage.refits = refits;
        self.stage.dropped = dropped;
        self.stage.repairs = repairs;
        self.nulled.fill(false);
    }

    /// The row's report, from the state before it is learned. Says what
    /// it left in the thread's [`rows::Work`] for the stage's `Q` and the
    /// row's `z`, so the step that follows on the same row reads them
    /// rather than factoring and inverting `R` again ([`Read`]).
    fn report(&self, vars: &[f64], zs: &[f64], out: &mut Step) -> Read {
        let k = self.cfg.n_targets;
        out.pred.clear();
        out.pred.resize(self.cfg.n_outputs(), f64::NAN);
        out.n_eff = self.w_sum;
        out.extra = None;
        let open = self.w_sum >= self.cfg.min_weight;
        if !open {
            return Read::None;
        }
        let mut at = 0;
        if self.margins.is_some() {
            for (o, v) in out.pred[..k].iter_mut().zip(vars) {
                *o = *v;
            }
            at = k;
        }
        if !self.stage.started {
            return Read::None;
        }
        crate::scratch::with_borrow_mut(&WORK, |w| {
            let Some(ld) = read(&self.stage.q, k, w) else {
                return Read::Failed;
            };
            for i in 0..k {
                for j in (i + 1)..k {
                    out.pred[at] = w.r[i * k + j];
                    at += 1;
                }
            }
            if zs.iter().all(|z| z.is_finite()) {
                let qf = quad(zs, k, w);
                out.pred[at] = -0.5 * (k as f64 * libm::log(2.0 * std::f64::consts::PI) + ld + qf);
                Read::Quad
            } else {
                Read::None
            }
        })
    }

    /// The row read with no learning: `y` where the residuals are known.
    fn read_into(&self, y: Option<&[Option<f64>]>, out: &mut Step) {
        crate::scratch::with_borrow_mut(&ROW, |(m, vars, zs)| {
            if let Some(g) = &self.margins {
                let got = match y {
                    Some(y) => g.predict_with(&[], y, 0.0),
                    None => g.predict(&[], 0.0),
                };
                *m = got;
            }
            let has_null = y.is_some()
                && self
                    .margins
                    .as_ref()
                    .is_some_and(Garch::any_no_effect_at_bound);
            if has_null {
                self.null_residuals(y, zs);
            }
            self.residuals(m, y, has_null, vars, zs);
            self.report(vars, zs, out);
        });
    }

    /// The row `z` of weight `w` into the stage: buffered before the start,
    /// stepped after it. `f` is the decay factor of the row's clock step,
    /// `now` its stamp under a start of a span.
    fn learn(&mut self, z: &[f64], w: f64, f: f64, now: Option<Stamp>, read: Read) {
        let fr = self.stage.pending * f;
        self.stage.pending = 1.0;
        if self.stage.started {
            self.step_stage(z, w, fr, read);
            return;
        }
        let stride = self.cfg.n_targets + 2;
        let rows = self.stage.rows(&self.cfg);
        let bound = self.bound();
        let s = &mut self.stage;
        if s.tried > 0 && rows as u64 >= bound {
            // At its bound the buffer keeps the latest rows the cap holds:
            // the oldest leaves, and the wait goes on by name.
            let at = s.head * stride;
            s.buffer[at..at + stride - 2].copy_from_slice(z);
            s.buffer[at + stride - 2] = w;
            s.buffer[at + stride - 1] = fr;
            s.head = (s.head + 1) % rows;
            s.dropped += 1;
        } else {
            s.buffer.extend_from_slice(z);
            s.buffer.push(w);
            s.buffer.push(fr);
        }
        s.since += 1;
        let rows = s.rows(&self.cfg);
        // The first try at the start's rows or span; each later one once
        // as many rows have come as had come in all at the try before:
        // twice its rows while the cap holds them, then the latest rows it
        // holds at each doubling of the rows seen.
        let due = if s.tried > 0 {
            s.since >= s.tried
        } else {
            match (self.cfg.warm_span, now) {
                (Some(span), Some(now)) => start_due(&mut s.first, now, span, rows, 1),
                _ => rows >= self.cfg.warm_rows,
            }
        };
        if due {
            self.start();
        }
    }

    /// The rows the start's buffer may hold: those the cap holds beside the
    /// rest of the state.
    fn bound(&self) -> u64 {
        let rest = self.bytes() - 8 * self.stage.buffer.len() as u64;
        (self.cfg.cap().saturating_sub(rest) / self.cfg.row_bytes()).max(1)
    }

    /// The start: the targets, the fit and the replay (the module docs).
    /// The try reads the buffer where it is, its ring put back in order
    /// first (oldest at the front), so it holds no copy of its rows beside
    /// the weights decayed to the last; a try that does not start keeps the
    /// buffer so ordered.
    fn start(&mut self) {
        let stride = self.cfg.n_targets + 2;
        let mut buf = std::mem::take(&mut self.stage.buffer);
        buf.rotate_left(self.stage.head * stride);
        self.stage.head = 0;
        if let Err(withheld) = self.try_start(&buf) {
            self.stage.buffer = buf;
            self.wait(withheld);
        }
    }

    /// A try on the buffered rows `buf`, in order: `Err(withheld)` where it
    /// does not start ([`Self::wait`]'s argument).
    fn try_start(&mut self, buf: &[f64]) -> Result<(), bool> {
        let (k, p) = (self.cfg.n_targets, self.cfg.n_params());
        let kk = k * k;
        let stride = k + 2;
        let n = buf.len() / stride;
        let z = |t: usize| &buf[t * stride..t * stride + k];
        // Each row's weight decayed to the last row, and the targets by the
        // recursion the stage runs after the start.
        let mut wts = vec![0.0; n];
        let mut carry = 1.0;
        for t in (0..n).rev() {
            wts[t] = buf[t * stride + k] * carry;
            carry *= buf[t * stride + k + 1];
        }
        let (mut qbar, mut nbar) = (
            vec![0.0; kk],
            vec![0.0; if self.cfg.asymmetric { kk } else { 0 }],
        );
        let mut big_w = 0.0;
        for t in 0..n {
            let (w, f) = (buf[t * stride + k], buf[t * stride + k + 1]);
            big_w = f * big_w + w;
            let r = w / big_w;
            update_targets(&mut qbar, &mut nbar, z(t), r, k);
        }
        let (w_sum_d, w2_sum_d) = wts.iter().fold((0.0, 0.0), |(a, b), &w| (a + w, b + w * w));
        let n_kish = if w2_sum_d > 0.0 {
            (w_sum_d * w_sum_d) / w2_sum_d
        } else {
            0.0
        };
        let mut chol = vec![0.0; kk];
        let kish_ok = self.cfg.params.is_some() || n_kish > k as f64;
        if !(big_w > 0.0 && kish_ok && mat::definite(&qbar, k, &mut chol)) {
            // fewer effective rows than series, a series constant over the
            // rows, or two the same: no correlation to identify yet, and a
            // shortage of rows that clearing the buffer cannot cure, so it is
            // kept while the cap holds it doubled
            return Err(true);
        }
        let mut work = Vec::new();
        let dlt = if self.cfg.asymmetric {
            match delta(&qbar, &nbar, k, &mut work) {
                Some(d) => d,
                None => return Err(true),
            }
        } else {
            0.0
        };
        let c = fit::coefs(p, dlt);
        let theta = match &self.cfg.params {
            Some(given) => project(given, &identity(p), &c, PERSISTENCE_CAP),
            None => {
                let rows = fit::Rows {
                    z: buf,
                    stride,
                    w: &wts,
                    k,
                    qbar: &qbar,
                    nbar: &nbar,
                };
                let got = crate::scratch::with_borrow_mut(&WORK, |w| fit::fit(&rows, p, dlt, w));
                let Some(got) = got else {
                    return Err(true);
                };
                self.stage.lr = got.lr;
                if !got.identified(self.stage.refits.saturating_add(1)) {
                    return Err(true);
                }
                if !got.sound() {
                    return Err(false);
                }
                let se_ok = if self.cfg.adaptive_start {
                    got.adaptive_se_identified()
                } else {
                    got.se_identified()
                };
                if !se_ok {
                    return Err(true);
                }
                self.stage.sound = true;
                got.theta
            }
        };
        // The replay at the fit: Q from Q̄, the sensitivities from 0, and
        // the information's weighted mean.
        let est = self.cfg.estimates();
        let mut q = qbar.clone();
        let mut dq = if est { vec![0.0; p * kk] } else { Vec::new() };
        let mut h = if est { vec![0.0; p * p] } else { Vec::new() };
        crate::scratch::with_borrow_mut(&WORK, |w| {
            for (t, &wt) in wts.iter().enumerate() {
                let zt = z(t);
                if est && read(&q, k, w).is_some() {
                    quad(zt, k, w);
                    score_info(&q, &dq, k, p, w);
                    for (hi, wi) in h.iter_mut().zip(&w.info) {
                        *hi += wt * wi;
                    }
                }
                advance(&theta, &qbar, &nbar, zt, k, &mut q, &mut dq);
            }
        });
        for v in h.iter_mut() {
            *v /= big_w;
        }
        let s = &mut self.stage;
        s.buffer = Vec::new();
        s.head = 0;
        s.first = None;
        s.tried = 0;
        s.since = 0;
        s.withheld = false;
        s.theta = theta;
        s.qbar = qbar;
        s.nbar = nbar;
        s.q = q;
        if est {
            s.dq = dq;
            s.h = h;
        }
        s.w = big_w;
        s.started = true;
        Ok(())
    }

    /// A try that did not start: the buffer is kept, and the next try
    /// waits for as many new rows as this one held. `withheld` where its
    /// rows did not identify the recursion (or its `Q̄` lacked rank), set
    /// from this try alone: one short of its optimum only is not withheld.
    fn wait(&mut self, withheld: bool) {
        let rows = self.stage.rows(&self.cfg) as u64;
        let s = &mut self.stage;
        s.withheld = withheld;
        s.refits = s.refits.saturating_add(1);
        // the rows seen in all, kept and let go (review 584, M4-5)
        s.tried = rows + s.dropped;
        s.since = 0;
    }

    /// One learned row after the start (the module docs' step). `done` is
    /// what the row's report left in the thread's scratch for this `Q` and
    /// `z`: the same factor, inverse and `R⁻¹z` to the bit, so they are not
    /// formed again.
    fn step_stage(&mut self, z: &[f64], w: f64, f: f64, done: Read) {
        let (k, p) = (self.cfg.n_targets, self.cfg.n_params());
        let est = self.cfg.estimates();
        let s = &mut self.stage;
        let big_w = f * s.w + w;
        let r = w / big_w;
        crate::scratch::with_borrow_mut(&WORK, |wk| {
            let read_ok = match done {
                Read::Quad => true,
                Read::Failed => false,
                Read::None => read(&s.q, k, wk).is_some(),
            };
            // the candidate, on the stack: a learned row allocates nothing
            // while the set holds it
            let mut from = [0.0; 3];
            match &self.cfg.params {
                Some(given) => from[..p].copy_from_slice(given),
                None => from[..p].copy_from_slice(&s.theta),
            }
            if est && read_ok {
                if done != Read::Quad {
                    quad(z, k, wk);
                }
                score_info(&s.q, &s.dq, k, p, wk);
                for (hi, wi) in s.h.iter_mut().zip(&wk.info) {
                    *hi += r * (wi - *hi);
                }
                let mut d = [0.0; 3];
                if mat::solve_into(&s.h, p, &wk.g, &mut d[..p]) {
                    for i in 0..p {
                        from[i] += r * d[i];
                    }
                }
            }
            update_targets(&mut s.qbar, &mut s.nbar, z, r, k);
            if !inside(&from[..p], &s.qbar, &s.nbar, k, &mut wk.region) {
                match delta_or_zero(&s.qbar, &s.nbar, k, &mut wk.region) {
                    Some(d) => {
                        let c = [1.0, 1.0, d];
                        let eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
                        let mut id = [0.0; 9];
                        for a in 0..p {
                            for b in 0..p {
                                id[a * p + b] = eye[a * 3 + b];
                            }
                        }
                        let metric: &[f64] = if est { &s.h } else { &id[..p * p] };
                        let x = from;
                        project_into(&x[..p], metric, &c[..p], PERSISTENCE_CAP, &mut from[..p]);
                    }
                    None => from[..p].copy_from_slice(&s.theta),
                }
            }
            if !read_ok {
                // a Q with no correlation: restart it from the target
                s.repairs += 1;
                s.q.copy_from_slice(&s.qbar);
                s.dq.iter_mut().for_each(|v| *v = 0.0);
            }
            advance(&from[..p], &s.qbar, &s.nbar, z, k, &mut s.q, &mut s.dq);
            s.theta.copy_from_slice(&from[..p]);
        });
        s.w = big_w;
    }
}

/// `Q̄ ← Q̄ + r (z zᵀ − Q̄)`, and `N̄` likewise on the negative parts where
/// it is kept.
fn update_targets(qbar: &mut [f64], nbar: &mut [f64], z: &[f64], r: f64, k: usize) {
    let neg = |v: f64| if v < 0.0 { v } else { 0.0 };
    for i in 0..k {
        for j in 0..k {
            let ij = i * k + j;
            qbar[ij] += r * (z[i] * z[j] - qbar[ij]);
            if !nbar.is_empty() {
                nbar[ij] += r * (neg(z[i]) * neg(z[j]) - nbar[ij]);
            }
        }
    }
}

/// `δ` for the asymmetric model, 0 for the symmetric one.
fn delta_or_zero(qbar: &[f64], nbar: &[f64], k: usize, work: &mut Vec<f64>) -> Option<f64> {
    if nbar.is_empty() {
        Some(0.0)
    } else {
        delta(qbar, nbar, k, work)
    }
}

impl OnlineModel for Dcc {
    /// The state as it stands: the margins, the stage and its buffer.
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.bytes())
    }

    /// The model's own wait ([`crate::OnlineModel::own_reason`]): its start, its margins' and its own: buffering, for want of an effect, or for a fit at its optimum.
    #[inline]
    fn own_reason(&self) -> crate::Reason {
        if self.starting() {
            crate::Reason::WarmRows
        } else if self.no_effect() {
            crate::Reason::NotIdentified
        } else if self.not_converged() {
            crate::Reason::NotConverged
        } else {
            crate::Reason::None
        }
    }

    fn step_row_into(
        &mut self,
        _x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        if let Some(refused) = crate::model::refused_step(self, &[], y, d_clock, weight) {
            *out = refused;
            return;
        }
        let learns = weight > 0.0;
        let k = self.cfg.n_targets;
        // Once past the cap, or if either the margins' or stage's first
        // `warm_span` would pass the cap on this row, refuse atomically before
        // advancing `place`, `margins`, `w_sum`, or `stage.pending`.
        let reject = |this: &mut Self, out: &mut Step| {
            if let Some(p) = this.place.as_mut() {
                p.discard_next();
            }
            if let Some(g) = this.margins.as_mut() {
                g.discard_next();
            }
            this.read_into(Some(y), out);
        };
        if self.over.is_some() {
            reject(self, out);
            return;
        }
        if learns
            && let Some(g) = &self.margins
            && let Some(g_total) = g.span_cap_check(&[], y, weight, 1.0)
            && g_total > g.cfg().cap()
        {
            let with = g_total
                + self.cfg.stage_bytes()
                + self.cfg.own_bytes()
                + 8 * self.stage.buffer.len() as u64;
            let cap = self.cfg.cap();
            // Record the overrun even if the margin's own cap bound it first.
            if self.held_cap().admit(with, cap) {
                self.over = Some(with);
            }
            reject(self, out);
            return;
        }
        if learns && !self.stage.started && self.cfg.warm_span.is_some() && self.stage.tried == 0 {
            let with = self.bytes() + self.cfg.row_bytes();
            let cap = self.cfg.cap();
            if with > cap {
                let usable = match &self.margins {
                    None => y.len() >= k && y[..k].iter().all(|v| v.is_some_and(f64::is_finite)),
                    Some(g) => {
                        let m = g.predict_with(&[], y, 0.0);
                        (0..k).all(|j| {
                            m.pred.get(2 * j + 1).is_some_and(|v| v.is_finite())
                                || self.null_z(g, j, Some(y)).is_finite()
                        })
                    }
                };
                if usable && !self.held_cap().admit(with, cap) {
                    reject(self, out);
                    return;
                }
            }
        }
        let f = self.cfg.decay.factor(d_clock);
        let now = self.place.as_mut().map(|p| p.step(d_clock));
        crate::scratch::with_borrow_mut(&ROW, |(m, vars, zs)| {
            // the nulls as the row finds the margins, as `predict_with`
            // reads them (only needed when at least one margin waits at its
            // bound, otherwise every null residual is NaN)
            let has_null = self
                .margins
                .as_ref()
                .is_some_and(Garch::any_no_effect_at_bound);
            if has_null {
                self.null_residuals(Some(y), zs);
            }
            if let Some(g) = self.margins.as_mut() {
                g.step_into(&[], y, d_clock, weight, m);
                // the margins' own warning is the model's, said at half of
                // the whole state's cap below
                g.take_state_warning();
            }
            self.residuals(m, Some(y), has_null, vars, zs);
            let done = self.report(vars, zs, out);
            out.n_eff = self.w_sum;
            self.w_sum = f * self.w_sum + if learns { weight } else { 0.0 };
            let usable = zs.len() == k && zs.iter().all(|v| v.is_finite());
            if learns {
                self.learn_nulls(y, weight);
            }
            if learns && usable {
                if !has_null {
                    // Every finite `zs[j]` came from a finite margin residual
                    // when no margin waits at its bound (`own(j)` holds for all `j`).
                    if self.nulled.iter().take(k).any(|&h| h) {
                        self.start_afresh();
                    }
                } else {
                    self.hold_one_way(k, m);
                }
                let done = if self.stage.started { done } else { Read::None };
                self.learn(zs, weight, f, now, done);
            } else {
                self.stage.pending *= f;
            }
            self.restart_on_a_margins_start(k);
        });
        if !self.told
            && let Some(g) = &self.margins
            && g.cfg().dist != GarchDist::Normal
            && let Some((j, nu)) =
                (0..k).find_map(|j| g.nu(j).filter(|nu| *nu <= 4.0).map(|nu| (j, nu)))
        {
            self.told = true;
            self.heavy = Some((j, nu));
        }
        if self.spans() && self.over.is_none() {
            let (bytes, cap) = (self.bytes(), self.cfg.cap());
            self.held_cap().note(bytes, cap);
        }
    }

    fn predict(&self, _x: &[f64], _d_clock: f64) -> Step {
        let mut out = Step::default();
        self.read_into(None, &mut out);
        out
    }

    /// The log-density reads the row's residuals out of `y`.
    fn predict_with(&self, _x: &[f64], y: &[Option<f64>], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict_with(self, &[], y, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        self.read_into(Some(y), &mut out);
        out
    }

    /// A start of a clock span learns its rows' stamps.
    fn stamp_next(&mut self, stamp: Stamp) {
        if let Some(p) = self.place.as_mut() {
            p.hand(stamp);
        }
        if let Some(g) = self.margins.as_mut() {
            g.stamp_next(stamp);
        }
    }

    fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        self.warning.take().map(|bytes| (bytes, self.cfg.cap()))
    }

    fn state_over_cap(&self) -> Option<(u64, u64)> {
        self.over.map(|bytes| (bytes, self.cfg.cap()))
    }

    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
        // The margins hold what the stage leaves, as `margin_cfg` gives it.
        let left = self
            .cfg
            .cap()
            .saturating_sub(self.cfg.stage_bytes() + self.cfg.own_bytes())
            .max(1);
        if let Some(g) = self.margins.as_mut() {
            g.set_state_cap(Some(left));
        }
    }

    fn held_state(&self) -> Option<(u64, u64)> {
        self.cfg
            .warm_span
            .is_some()
            .then(|| (self.bytes(), self.cfg.cap()))
    }

    fn state_row_bytes(&self) -> Option<u64> {
        self.cfg.warm_span.is_some().then(|| {
            let margins = self
                .margins
                .as_ref()
                .and_then(Garch::state_row_bytes)
                .unwrap_or(0);
            self.cfg.row_bytes().saturating_add(margins)
        })
    }

    fn state(&self) -> State {
        State::new(ModelState::Dcc(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Dcc(m) => {
                let m = (**m).clone();
                crate::model::check_cfg("dcc", m.cfg.validate())?;
                let nulls = if m.cfg.margins.is_some() {
                    m.cfg.n_targets
                } else {
                    0
                };
                let nulls_ok = m.null_e2.len() == nulls
                    && m.null_w.len() == nulls
                    && m.nulled.len() == nulls
                    && m.null_e2
                        .iter()
                        .chain(&m.null_w)
                        .all(|v| v.is_finite() && *v >= 0.0);
                if !m.stage.has_shape(&m.cfg)
                    || m.margins.is_some() != m.cfg.margins.is_some()
                    || !nulls_ok
                {
                    return Err(crate::model::damaged(
                        "dcc",
                        "its running sums have the wrong shape",
                    ));
                }
                if !m.stage.has_values() {
                    return Err(crate::model::damaged(
                        "dcc",
                        "its correlation stage holds a value no stream writes",
                    ));
                }
                if let Some(g) = &m.margins {
                    Garch::restore(&State::new(ModelState::Garch(Box::new(g.clone()))))
                        .map_err(|_| crate::model::damaged("dcc", "its margins are damaged"))?;
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "dcc",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        self.cfg.n_targets
    }

    /// The series are the targets; the model reads no features.
    fn n_features(&self) -> usize {
        0
    }

    fn n_outputs(&self) -> usize {
        self.cfg.n_outputs()
    }
}

#[cfg(test)]
mod corner_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod mutant_tests;
