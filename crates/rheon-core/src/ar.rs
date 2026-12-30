//! `Ar`: an autoregression, AR(p), fit by exponentially weighted least
//! squares on lags of each target that the model keeps itself.
//!
//! # The model
//!
//! For each target `y`, with lags `ℓ_1 < … < ℓ_q` (by default `1..=p`) and
//! the row's features `x` as exogenous regressors:
//!
//! ```text
//! y_t = c + Σ_i φ_i y_{t−ℓ_i} + β' x_t + e_t
//! ```
//!
//! `c` is present with `fit_intercept` (statsmodels' `trend="c"`) and absent
//! without it (`trend="n"`).
//!
//! # The recursion
//!
//! Each target keeps a ring of its last `max(lags)` **learned** values and
//! an [`EwRidge`] over the design `z_t = (y_{t−ℓ_1}, …, y_{t−ℓ_q}, x_t)`
//! read from that ring. Per row, decay `lam = decay.factor(d_clock)`,
//! weight `w`, with `W` the weight of every row and `W_j` target `j`'s own:
//!
//! ```text
//! pred_t = [1, z_t] · β_{t−1}                 out of sample: before the update
//! W'     = lam W + w                          (n_eff, before the row: W)
//! W_j'   = lam W_j + w                        (a learned row of target j only)
//! S_j'   = (lam W_j S_j + w z z')  / W_j'     (EW mean of z z', kept centered)
//! r_j'   = (lam W_j r_j + w z y_j) / W_j'     (EW mean of z y_j, kept centered)
//! β_j    = (S_j + ridge D)⁻¹ r_j              solved after every learned row
//! ```
//!
//! `D` is the identity without the intercept's slot; `ridge = 0`, the
//! default, is ordinary least squares, which with no decay is statsmodels'
//! `AutoReg` on the same rows, to rounding. The moments are kept centred
//! (the weighted Welford step), so a series far from zero loses nothing to
//! its level.
//!
//! **A learned row** of target `j` is one with a positive weight and the
//! target present. It is pushed onto the target's ring; it is learned into
//! the fit only once the ring already holds `max(lags)` values, since before
//! that its lags do not exist (statsmodels' `hold_back = max(lags)`). Every
//! other row -- a missing target, or one of the first `max(lags)` learned
//! rows -- only ages the fit by the clock. A row of weight 0 learns nothing
//! and moves no ring: the next row's lags are the ones before it, as if it
//! were not there (statsmodels' `missing="drop"`).
//!
//! **Lags count learned rows, not clock units**, unless `spacing` is set.
//! Without it "the value `ℓ` rows back" has no meaning on a clock, so the
//! lags are positions in the series of learned values, and the half-life
//! alone is on the clock: the right rule on a calendar of business days,
//! where a weekend is no hole. **With `spacing`** a lag is `ℓ` slots of
//! `spacing` clock units, as `sarima`'s are: a row takes the slot
//! `round(pos + d_clock / spacing)` after the last, `pos` the last row's
//! place carried so a jittered clock does not drift; the slots between, a
//! row's own slot where its target is null, and a row of weight 0 stepped
//! here are holes; and a row any of whose lags is a hole is neither learned
//! nor predicted (its ring is short, `below_warm_rows`), so after one null
//! hour `lags=[1, 2, 24]` reads lag 24 from 24 hours back or not at all,
//! never from 25. A season stays aligned. A clock break
//! (a session change, a gap past `gap_cap`) empties every ring
//! ([`OnlineModel::clear_lags`]): the rows on either side are no longer
//! adjacent, and the series starts again, its first `max(lags)` values
//! rebuilding the ring. The fit is kept across the break.
//!
//! # The state
//!
//! Per target, the ring (`8 max(lags)` bytes) and its fit, whose size is set
//! by `k = q + n_features + 1`; never by the stream's length.
//! [`Ar::state_bytes`] bounds it, and `max_state_bytes` caps that bound at
//! construction.
//!
//! **Math library.** Order selection (`ArSelect::Aic`, `ArSelect::Aicc`,
//! `ArSelect::Bic`, `ArSelect::Hqic`) calls `libm::log` so a rounding
//! comparison at a criterion tie chooses the same discrete lag order on
//! every platform.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::ewridge::{FitSystem, SystemKept};
use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::{Decay, EwRidge, EwRidgeCfg, TargetGaps};

/// The lags an [`Ar`] takes: at least one, each at least 1, strictly
/// increasing (their order is the coefficients' order), none past
/// [`crate::lag_most`] under `cap`, the model's `max_state_bytes`.
pub fn check_lags(lags: &[usize], cap: Option<u64>) -> Result<(), String> {
    check_lags_with_bytes(lags, cap, None)
}

fn check_lags_with_bytes(
    lags: &[usize],
    cap: Option<u64>,
    bytes: Option<Option<u64>>,
) -> Result<(), String> {
    let mut no = crate::Refusals::new();
    if lags.is_empty() {
        no.refuse(
            "ar: lags must hold at least one lag, but it is empty. Give the order p, or a \
             list of lags such as [1, 2].",
        );
    }
    if lags.contains(&0) {
        no.refuse(
            "ar: lags must each be at least 1, but one of them is 0, which would regress a \
             value on itself. Remove the 0 from lags.",
        );
    }
    if lags.windows(2).any(|w| w[0] >= w[1]) {
        no.refuse(format!(
            "ar: lags must be strictly increasing, since their order is the coefficients' \
             order, but it is {lags:?}. List the lags in increasing order, each once."
        ));
    }
    if let Some(&max) = lags.iter().max() {
        let res = match bytes {
            Some(b) => crate::check_lag_ceiling_bytes("lags", max, cap, b),
            None => crate::check_lag_ceiling("lags", max, cap),
        };
        no.take(res.map_err(|e| format!("ar: {e}")));
    }
    no.finish()
}

/// The settings of an [`Ar`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArCfg {
    /// The series, one per target, each with its own lags and fit.
    pub n_targets: usize,
    /// Exogenous regressors, the row's features, shared by every target.
    pub n_features: usize,
    /// The lags, in learned rows: strictly increasing, each at least 1.
    /// `[1, …, p]` is AR(p).
    pub lags: Vec<usize>,
    /// The constant `c` (statsmodels' `trend="c"`); without it, `"n"`.
    pub fit_intercept: bool,
    pub decay: Decay,
    /// The ridge on the lag and feature coefficients (never the constant);
    /// 0 is least squares.
    pub ridge: f64,
    /// A target's prediction is withheld until the weight before the row
    /// reaches this.
    pub min_weight: f64,
    /// The bytes a group's state may hold; `None` is
    /// [`crate::DEFAULT_STATE_BYTES`]. The state's size is fixed by the
    /// settings, so it is checked once, when the model is built.
    #[serde(default)]
    pub max_state_bytes: Option<u64>,
    /// Choose the order by an information criterion after every learned
    /// row: lags `1..=q` for the `q` in `0..=max(lags)` that minimizes it,
    /// every order fitted on the same rows, the features in each. An order
    /// whose coefficients are as many as Kish's count of those rows, which
    /// passes through every row on any data, is no candidate. `None` fits
    /// every lag given.
    #[serde(default)]
    pub select: Option<ArSelect>,
    /// Clock units of history each fit is computed from, a hard cutoff
    /// (`ewridge`'s `window`): a row older than this is in no Gram. Under
    /// a window a fit can lose its spread as rows leave, so its
    /// definiteness is checked on every row.
    #[serde(default)]
    pub window: Option<f64>,
    /// Clock units between the window's snapshots (`ewridge`'s
    /// `window_every`).
    #[serde(default)]
    pub window_every: Option<f64>,
    /// At most this many rows between the window's snapshots.
    #[serde(default)]
    pub max_rows_between_snapshots: Option<usize>,
    /// Clock units a slot: with it a lag is `ℓ` slots of the clock, and a
    /// null target or a skipped slot is a hole that no lag reads past
    /// (`sarima`'s rule); without it, `ℓ` learned rows back. Written only
    /// where set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spacing: Option<f64>,
}

/// The criterion an [`Ar`] chooses its order by, with Kish's effective
/// count `n = W² / Σ w²` of the target's learned rows, decayed: for
/// `k` mean parameters and residual sum of squares `RSS` (on the weights),
/// `n ln(RSS) + 2k` (AIC), `n ln(RSS) + 2 K n / (n - K - 1)` with
/// `K = k + 1` counting the variance parameter (AICc, Hurvich & Tsai 1989;
/// candidates with `n - K - 1 <= 0` are excluded), `n ln(RSS) + k ln(n)`
/// (BIC) or `n ln(RSS) + 2k ln(ln(n))` (HQIC), each less the constants every
/// order shares. HQIC reads `n` above 1 only, where `ln(ln(n))` has a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArSelect {
    Aic,
    Aicc,
    Bic,
    Hqic,
}

impl ArCfg {
    /// The deepest lag: the ring's depth.
    pub fn max_lag(&self) -> usize {
        self.lags.iter().copied().max().unwrap_or(0)
    }

    /// Regressors per target, the constant excluded: the lags, then the
    /// features.
    pub fn n_regressors(&self) -> usize {
        self.lags.len() + self.n_features
    }

    /// Coefficients per target: the constant (with `fit_intercept`), the
    /// lags in order, then the features.
    pub fn k_total(&self) -> usize {
        self.n_regressors() + usize::from(self.fit_intercept)
    }

    /// The cap on the state's bytes.
    pub fn cap(&self) -> u64 {
        self.max_state_bytes
            .unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES)
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        no.take(self.decay.check().map_err(|e| format!("ar: {e}")));
        // Features are optional: a pure autoregression has none.
        if self.n_targets == 0 {
            no.refuse(
                "ar: the model needs at least one target, the series it regresses on its own \
                 lags, but it has none. Name at least one column in targets.",
            );
        }
        no.take(check_lags_with_bytes(
            &self.lags,
            self.max_state_bytes,
            Some(Ar::checked_state_bytes(self)),
        ));
        if !(self.ridge.is_finite() && self.ridge >= 0.0) {
            no.refuse(format!(
                "ar: ridge must be finite and at least 0, but it is {}. Set ridge to 0 for \
                 least squares, or to a finite positive value.",
                self.ridge
            ));
        }
        no.take(crate::model::check_min_weight("ar", self.min_weight));
        if let Some(sp) = self.spacing
            && !(sp.is_finite() && sp > 0.0)
        {
            no.refuse(format!(
                "ar: spacing must be finite and above 0, but it is {sp}. Set spacing to the \
                 clock units between two slots, or leave it out to count lags in learned rows."
            ));
        }
        no.take(crate::clock_span::check_max_state_bytes(
            "ar",
            self.max_state_bytes,
        ));
        if self.select.is_some() {
            if self.lags.iter().enumerate().any(|(i, &l)| l != i + 1) {
                no.refuse(format!(
                    "ar: select chooses an order, lags 1 to q, so lags must be 1 to the largest \
                     order to try, but it is {:?}. Give lags as the largest order, or leave out \
                     select.",
                    self.lags
                ));
            }
            if self.ridge != 0.0 {
                no.refuse(format!(
                    "ar: select compares the orders' least-squares residuals, which a ridge of \
                     {} would not be. Set ridge to 0, or leave out select.",
                    self.ridge
                ));
            }
        }
        no.stop_here()?;
        // Check byte budget with checked arithmetic BEFORE building `ridge_cfg()`.
        match Ar::checked_state_bytes(self) {
            None => {
                no.refuse(format!(
                    "ar: the state of {} lags and {} features over {} targets overflows a 64-bit \
                     byte count. Use fewer or shorter lags.",
                    self.lags.len(),
                    self.n_features,
                    self.n_targets
                ));
            }
            Some(bytes) if bytes > self.cap() => {
                no.refuse(format!(
                    "ar: the state of {} lags and {} features over {} targets would hold {bytes} \
                     bytes, past {}. Use fewer or shorter lags, or {}.",
                    self.lags.len(),
                    self.n_features,
                    self.n_targets,
                    crate::cap_words::cap_of(self.cap()),
                    crate::cap_words::raise_at_least_clause(bytes)
                ));
            }
            Some(_) => {}
        }
        no.stop_here()?;
        // The window's own settings, in the words its fits refuse them by.
        no.take(
            self.ridge_cfg()
                .validate()
                .map_err(|e| e.replace("ewridge: ", "ar: ")),
        );
        no.finish()
    }

    /// One target's fit: an [`EwRidge`] with a single target, solved after
    /// every learned row, its Gram over the target's own learned rows.
    fn ridge_cfg(&self) -> EwRidgeCfg {
        EwRidgeCfg {
            n_features: self.n_regressors(),
            n_targets: 1,
            fit_intercept: self.fit_intercept,
            decay: self.decay,
            ridge: vec![self.ridge],
            feature_sets: vec![],
            standardize: false,
            ridge_scale: false,
            coef_prior: None,
            session_shrink: None,
            long_half_life: None,
            // The gate is `Ar`'s own (`Ar::gate`): a fit that withheld its
            // predictions would age its residual variance on them alone, and
            // a floor, which withholds output only, would move the state.
            min_weight: 0.0,
            solve_every: 0.0,
            max_rows_between_solves: 1,
            solve_share: None,
            gram_block_rows: 0,
            target_gaps: TargetGaps::OwnRows,
            window: self.window,
            window_every: self.window_every,
            max_rows_between_snapshots: self.max_rows_between_snapshots,
            constraints: None,
            evidence: None,
            constraint: None,
            prior_weight: None,
            prior_include_intercept: true,
        }
    }
}

/// An AR(p) per target, with exogenous features; see the module docs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ar {
    cfg: ArCfg,
    /// One fit per target.
    fits: Vec<EwRidge>,
    /// Per target, its last `max(lags)` learned values, oldest first.
    rings: Vec<VecDeque<f64>>,
    /// Per target, whether its fit is defined: its Gram positive definite
    /// (`Ar::definite`), read after every learned row and, under a window,
    /// after every row. Its predictions are withheld while it is not. A
    /// definite Gram can come back to singular: under a window as rows
    /// leave, and under decay where new rows are collinear and the old
    /// rows' spread decays past the check's relative floor.
    defined: Vec<bool>,
    /// Under `select`, each target's coefficients at the order chosen
    /// after its last learned row, in [`Ar::coefficients`]' layout (zeros
    /// past the order); empty without `select`, or before a fit.
    chosen: Vec<Vec<f64>>,
    /// Under `select`, the order each target's `chosen` is at; `None`
    /// without `select` or before a choice. The noise gate and the
    /// coefficients' variances are read at it.
    #[serde(default)]
    orders: Vec<Option<usize>>,
    /// Under `spacing`, where the last row sits against the slot it took,
    /// in slots, carried as `sarima` carries it: a row takes slot
    /// `round(pos + d_clock / spacing)` after the last, so a jittered clock
    /// does not drift a slot at a time. 0 without `spacing`, and then not
    /// written.
    #[serde(default, skip_serializing_if = "is_zero")]
    pos: f64,
    /// The row's design, kept so a row allocates nothing: not state.
    #[serde(skip)]
    z: Vec<f64>,
    /// One fit's step, likewise.
    #[serde(skip)]
    one: Step,
    /// The working space of the definiteness check and the order
    /// selection, likewise: not state.
    #[serde(skip)]
    work: Work,
    /// The next step neither settles nor reads a settled fit
    /// ([`OnlineModel::hold_settle`]). Not state.
    #[serde(skip)]
    settle_held: bool,
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

/// The working space [`Ar`] reads its fits' systems into: kept between
/// rows so that neither the definiteness check nor the order selection
/// allocates or copies a Gram on a row. It is not state: a clone starts
/// empty and two are always equal.
#[derive(Debug, Default)]
struct Work {
    /// A window's view of a fit, the moments of the rows inside it.
    kept: SystemKept,
    /// The definiteness check's factor.
    l: Vec<f64>,
    /// The order selection's.
    scratch: SelectWork,
}

impl Clone for Work {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for Work {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// The order selection's working space: its factor, its forward solve
/// and its back solve.
#[derive(Debug, Default)]
pub(crate) struct SelectWork {
    l: Vec<f64>,
    r: Vec<f64>,
    beta: Vec<f64>,
}

impl Ar {
    /// Per target, whether its variance over the window is lost
    /// ([`EwRidge::spreads_lost`]); `None` where every one is resolved.
    #[cold]
    pub fn spreads_lost(&self) -> Option<Vec<bool>> {
        let lost = |fit: &EwRidge| fit.spreads_lost().is_some_and(|l| l[0]);
        let lost: Vec<bool> = self.fits.iter().map(lost).collect();
        lost.contains(&true).then_some(lost)
    }

    pub fn new(cfg: ArCfg) -> Result<Self, String> {
        cfg.validate()?;
        let depth = cfg.max_lag();
        let mut rings = crate::cap_words::try_vec_with_capacity("ar", cfg.n_targets)?;
        for _ in 0..cfg.n_targets {
            rings.push(crate::cap_words::try_deque_with_capacity("ar", depth)?);
        }
        let z = crate::cap_words::try_vec_with_capacity("ar", cfg.n_regressors())?;
        let ridge_cfg = cfg.ridge_cfg();
        let k_total = ridge_cfg.k_total();
        if k_total > 4096 {
            let elems = k_total
                .checked_mul(k_total)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| {
                    "ar: Gram matrix size overflows addressable memory. Use fewer lags or \
                     features."
                        .to_string()
                })?;
            let _probe = crate::cap_words::try_vec_with_capacity::<f64>("ar", elems)?;
        }
        let ridge = EwRidge::new(ridge_cfg)?;
        let mut fits = crate::cap_words::try_vec_with_capacity("ar", cfg.n_targets)?;
        for _ in 0..cfg.n_targets {
            fits.push(ridge.clone());
        }
        let defined = crate::cap_words::try_vec_zeroed("ar", cfg.n_targets, false)?;
        let mut chosen = crate::cap_words::try_vec_with_capacity("ar", cfg.n_targets)?;
        chosen.resize_with(cfg.n_targets, Vec::new);
        let orders = crate::cap_words::try_vec_zeroed("ar", cfg.n_targets, None)?;
        Ok(Self {
            fits,
            rings,
            z,
            one: Step::default(),
            work: Work::default(),
            defined,
            chosen,
            orders,
            pos: 0.0,
            settle_held: false,
            cfg,
        })
    }

    /// The smallest share of a regressor's spread that the regressors
    /// before it may leave unexplained for the Gram to count as definite.
    /// An exactly collinear design leaves rounding, about `1e-16` to
    /// `1e-14` of it; `1e-10` is past that and below any design whose
    /// coefficients carry a digit.
    pub const DEFINITE: f64 = 1e-10;

    /// Whether the system `fit` solves is positive definite: its regressors'
    /// second moments, centred with an intercept and raw without one, plus
    /// the ridge on the diagonal, factor by Cholesky with every pivot above
    /// [`Self::DEFINITE`] of its diagonal. The guard on the fit's early
    /// rows is this condition, not a count of rows: until the lags and the
    /// features have spread in every direction, the coefficients are not
    /// determined, and the fit reports none.
    fn definite(
        sys: &FitSystem<'_>,
        intercept: bool,
        n: usize,
        ridge: f64,
        l: &mut Vec<f64>,
    ) -> bool {
        let c = sys.cov;
        let Some(off) = c.k().checked_sub(n) else {
            return false;
        };
        if l.len() < n * n {
            l.resize(n * n, 0.0);
        }
        if intercept {
            let packed = c.comoments().packed();
            for i in 0..n {
                let row_start = crate::ewcov::row_at(off + i) + off;
                let row = &packed[row_start..row_start + i + 1];
                let li_off = i * n;
                for j in 0..i {
                    let lj_off = j * n;
                    let mut s = 0.0;
                    for k in 0..j {
                        s += l[li_off + k] * l[lj_off + k];
                    }
                    l[li_off + j] = (row[j] - s) / l[lj_off + j];
                }
                let mut s = 0.0;
                for k in 0..i {
                    let v = l[li_off + k];
                    s += v * v;
                }
                let d = row[i] + ridge;
                let a = d - s;
                if !(d > 0.0 && a > Self::DEFINITE * d) {
                    return false;
                }
                l[li_off + i] = a.sqrt();
            }
            return true;
        }
        for i in 0..n {
            let li_off = i * n;
            for j in 0..i {
                let lj_off = j * n;
                let mut s = 0.0;
                for k in 0..j {
                    s += l[li_off + k] * l[lj_off + k];
                }
                let a = c.raw(off + i, off + j) - s;
                l[li_off + j] = a / l[lj_off + j];
            }
            let mut s = 0.0;
            for k in 0..i {
                let v = l[li_off + k];
                s += v * v;
            }
            let d = c.raw(off + i, off + i) + ridge;
            let a = d - s;
            if !(d > 0.0 && a > Self::DEFINITE * d) {
                return false;
            }
            l[li_off + i] = a.sqrt();
        }
        true
    }

    /// Keep each fit's factor, which the coefficients' standard errors are
    /// read from ([`OnlineModel::coef_variance`]), as `ewridge` keeps its
    /// own under `emit_se_coef`.
    pub fn set_keep_factor(&mut self, on: bool) {
        for fit in &mut self.fits {
            fit.set_keep_factor(on);
        }
    }

    /// Target `j`'s prediction at its chosen order for the design `z`
    /// (lags, then features); NaN before a choice.
    fn chosen_pred(&self, j: usize, z: &[f64]) -> f64 {
        let c = &self.chosen[j];
        if c.is_empty() {
            return f64::NAN;
        }
        let i0 = usize::from(self.cfg.fit_intercept);
        let base = if i0 == 1 { c[0] } else { 0.0 };
        base + c[i0..].iter().zip(z).map(|(b, v)| b * v).sum::<f64>()
    }

    /// The order the criterion `ic` chooses from `fit`'s moments, and its
    /// coefficients in [`Self::coefficients`]' layout.
    ///
    /// The fit holds the system at the largest order `P`. With the features
    /// put first and the lags after them in order, the system of order `q`
    /// is its leading block of `e + q` rows (`e` features), and the
    /// Cholesky factor of a leading block is the leading block of the
    /// factor. So one factor `S = L Lᵀ` and one forward solve `r = L⁻¹ c`
    /// give every order's residual mean square, `s_yy − Σ_{i < e+q} r_i²`,
    /// on the same rows (the learned rows past the first `P` values), and
    /// its coefficients by one back solve. `S`, `c` and `s_yy` are centred
    /// with an intercept and raw without one. `None` where the system is
    /// not definite or the target has no weight.
    pub(crate) fn select_order(
        sys: &FitSystem<'_>,
        cfg: &ArCfg,
        ic: ArSelect,
        work: &mut SelectWork,
        out: &mut Vec<f64>,
    ) -> Option<usize> {
        let tm = sys.tm?;
        let (e, p) = (cfg.n_features, cfg.lags.len());
        let n = e + p;
        let c = sys.cov;
        let off = c.k().checked_sub(n)?;
        let intercept = cfg.fit_intercept;
        // The reordered index: the features first, then the lags.
        let orig = |i: usize| if i < e { p + i } else { i - e };
        // The cross-moments the system is solved for: centred with an
        // intercept, raw without, `c + m ȳ` as the fit forms them.
        let roff = sys.cross_c.len().checked_sub(n)?;
        let rhs = |i: usize| {
            let k = roff + i;
            if intercept {
                sys.cross_c[k]
            } else {
                sys.cross_c[k] + sys.mj[k] * sys.my
            }
        };
        let (l, r) = (&mut work.l, &mut work.r);
        l.clear();
        l.resize(n * n, 0.0);
        for i in 0..n {
            for jj in 0..=i {
                let (a, b) = (off + orig(i), off + orig(jj));
                let m = if intercept { c.cov(a, b) } else { c.raw(a, b) };
                let s: f64 = (0..jj).map(|k| l[i * n + k] * l[jj * n + k]).sum();
                let v = m - s;
                if i == jj {
                    // Not above 0, NaN included: no definite system.
                    if v.is_nan() || v <= 0.0 {
                        return None;
                    }
                    l[i * n + i] = v.sqrt();
                } else {
                    l[i * n + jj] = v / l[jj * n + jj];
                }
            }
        }
        r.clear();
        r.resize(n, 0.0);
        for i in 0..n {
            let s: f64 = (0..i).map(|k| l[i * n + k] * r[k]).sum();
            r[i] = (rhs(orig(i)) - s) / l[i * n + i];
        }
        let (mean_y, var_y) = (tm.means()[0], tm.vars()[0]);
        let syy = if intercept {
            var_y
        } else {
            var_y + mean_y * mean_y
        };
        let w = sys.wj;
        let kish = tm.n_kish(&[w])[0]?;
        if !(w > 0.0 && kish > 0.0) {
            return None;
        }
        // `ln(ln(n))` has no value at `n <= 1`: no order is chosen.
        if ic == ArSelect::Hqic && kish <= 1.0 {
            return None;
        }
        let mut best: Option<(f64, usize)> = None;
        let mut explained = r[..e].iter().map(|v| v * v).sum::<f64>();
        for q in 0..=p {
            if q > 0 {
                explained += r[e + q - 1] * r[e + q - 1];
            }
            let rss = w * (syy - explained);
            let k = (e + q + usize::from(intercept)) as f64;
            // An order with no residual degree of freedom passes through
            // every row on any data: its residual is rounding, and read as
            // an exact fit it was chosen at as many rows as it has
            // coefficients on white noise. It is no candidate, as an order
            // of `vector_ar` short of `k` degrees of freedom is not.
            if kish - k < 1.0 {
                continue;
            }
            let penalty = match ic {
                ArSelect::Aic => 2.0 * k,
                // Hurvich & Tsai (1989): K = k + 1 counts the variance
                // parameter alongside the k mean parameters. A candidate
                // with `n - K - 1 <= 0` is not eligible.
                ArSelect::Aicc => {
                    let k_full = k + 1.0;
                    let denom = kish - k_full - 1.0;
                    if denom.is_nan() || denom <= 0.0 {
                        continue;
                    }
                    2.0 * k_full * kish / denom
                }
                // `libm`'s logarithms, as the HQIC term's: the order chosen
                // is state, and the platform's `ln` differs in its last bit
                // between macOS and Windows, which would choose another
                // order where two criteria are a bit apart.
                ArSelect::Bic => libm::log(kish) * k,
                ArSelect::Hqic => 2.0 * libm::log(libm::log(kish)) * k,
            };
            // An order that fits exactly with a degree of freedom to spare,
            // its residual rounding at or below 0, is the best there is:
            // the first such wins.
            let value = if rss > 0.0 {
                kish * libm::log(rss) + penalty
            } else {
                f64::NEG_INFINITY
            };
            if best.is_none_or(|(b, _)| value < b) {
                best = Some((value, q));
            }
        }
        let (_, q) = best?;
        // The back solve of the leading block of order q.
        let m = e + q;
        let beta = &mut work.beta;
        beta.clear();
        beta.resize(m, 0.0);
        for i in (0..m).rev() {
            let s: f64 = (i + 1..m).map(|k| l[k * n + i] * beta[k]).sum();
            beta[i] = (r[i] - s) / l[i * n + i];
        }
        let i0 = usize::from(intercept);
        out.clear();
        out.resize(cfg.k_total(), 0.0);
        for (i, b) in beta.iter().enumerate() {
            out[i0 + orig(i)] = *b;
        }
        if intercept {
            let means = sys.cov.means();
            let moff = means.len() - n;
            let at_means: f64 = (0..m).map(|i| beta[i] * means[moff + orig(i)]).sum();
            out[0] = mean_y - at_means;
        }
        Some(q)
    }

    /// Target `j`'s coefficients' variances over its noise at the order
    /// `q` `select` chose, in [`Self::coefficients`]' layout: a slope's
    /// `(S_m⁻¹)_ii / n` from the leading block of `e + q` rows of the
    /// system (features first, then the lags, as [`Self::select_order`]
    /// orders it), and the intercept's `(1 + m' S_m⁻¹ m) / n`, `m` the
    /// regressors' means, which is the variance of the fit at the
    /// regressors' origin; `n` is Kish's size of the target's rows. NaN past
    /// the order, whose coefficients are 0 by the choice and estimated by no
    /// data, as `ewridge` reads a slot outside its feature set. `None`
    /// where the block is not definite or the target has no weight.
    fn chosen_variance(sys: &FitSystem<'_>, cfg: &ArCfg, q: usize, n: f64) -> Option<Vec<f64>> {
        let (e, p) = (cfg.n_features, cfg.lags.len());
        let width = e + p;
        let m = e + q;
        let c = sys.cov;
        let off = c.k().checked_sub(width)?;
        let intercept = cfg.fit_intercept;
        let orig = |i: usize| if i < e { p + i } else { i - e };
        let mut l = vec![0.0; m * m];
        for i in 0..m {
            for jj in 0..=i {
                let (a, b) = (off + orig(i), off + orig(jj));
                let v0 = if intercept { c.cov(a, b) } else { c.raw(a, b) };
                let s: f64 = (0..jj).map(|k| l[i * m + k] * l[jj * m + k]).sum();
                let v = v0 - s;
                if i == jj {
                    if v.is_nan() || v <= 0.0 {
                        return None;
                    }
                    l[i * m + i] = v.sqrt();
                } else {
                    l[i * m + jj] = v / l[jj * m + jj];
                }
            }
        }
        if n.is_nan() || n <= 0.0 {
            return None;
        }
        // `S_m⁻¹`'s diagonal from `L⁻¹`'s columns: `(S⁻¹)_ii = Σ_k (L⁻¹)_ki²`.
        let i0 = usize::from(intercept);
        let mut out = vec![f64::NAN; cfg.k_total()];
        let mut col = vec![0.0; m];
        for i in 0..m {
            // Column `i` of `L⁻¹` by forward substitution of `e_i`.
            col.fill(0.0);
            for r in i..m {
                let s: f64 = (i..r).map(|k| l[r * m + k] * col[k]).sum();
                let rhs = if r == i { 1.0 } else { 0.0 };
                col[r] = (rhs - s) / l[r * m + r];
            }
            out[i0 + orig(i)] = col[i..].iter().map(|v| v * v).sum::<f64>() / n;
        }
        if intercept {
            let means = c.means();
            let moff = means.len() - width;
            // `‖L⁻¹ m‖²` by one forward solve.
            for r in 0..m {
                let s: f64 = (0..r).map(|k| l[r * m + k] * col[k]).sum();
                col[r] = (means[moff + orig(r)] - s) / l[r * m + r];
            }
            out[0] = (1.0 + col.iter().map(|v| v * v).sum::<f64>()) / n;
        }
        Some(out)
    }

    /// Whether a target's ring is still short of `max(lags)` learned
    /// values, from the start or after a break: its prediction has no lags
    /// to read, the reason a row names `below_warm_rows`.
    pub fn filling(&self) -> bool {
        (0..self.cfg.n_targets).any(|j| !self.full(j))
    }

    /// Whether a target with its lags in hand is withheld because its rows
    /// do not identify its fit (its Gram is not definite), or under
    /// `select` no order was chosen: the reason a row names
    /// `not_identified`.
    pub fn not_identified(&self) -> bool {
        (0..self.cfg.n_targets).any(|j| {
            self.full(j)
                && (!self.defined[j] || (self.cfg.select.is_some() && self.chosen[j].is_empty()))
        })
    }

    pub fn cfg(&self) -> &ArCfg {
        &self.cfg
    }

    /// Checked upper bound on state bytes, returning `None` on 64-bit integer
    /// overflow so huge lag counts can never wrap or saturate past a cap.
    pub fn checked_state_bytes(cfg: &ArCfg) -> Option<u64> {
        let k = (cfg.lags.len() as u64)
            .checked_add(cfg.n_features as u64)?
            .checked_add(u64::from(cfg.fit_intercept))?;
        let ring = 8u64.checked_mul(cfg.max_lag() as u64)?;
        let fit = 4u64
            .checked_mul(k)?
            .checked_mul(k)?
            .checked_add(17u64.checked_mul(k)?)?
            .checked_add(64)?
            .checked_mul(8)?;
        ring.checked_add(fit)?.checked_mul(cfg.n_targets as u64)
    }

    /// The bytes the state holds at most, by its settings: per target the
    /// ring, `8 max(lags)`, and the fit's arrays, at most `8 (4k² + 17k +
    /// 64)` for `k = k_total` (its centred Gram and the factor it solves
    /// with, the means, cross-moments and coefficients, the coefficients at
    /// the order `select` chose, and its scalars).
    /// `tests` holds this above the bytes a state writes, fresh and after a
    /// stream.
    pub fn state_bytes(cfg: &ArCfg) -> u64 {
        Self::checked_state_bytes(cfg).unwrap_or(u64::MAX)
    }

    /// Each target's coefficients, `k_total` each: the constant (with
    /// `fit_intercept`), the lags in the order given, then the features.
    /// `None` before the first fit.
    pub fn coefficients(&self) -> Option<Vec<Vec<f64>>> {
        let k = self.cfg.k_total();
        let mut out = Vec::with_capacity(self.fits.len());
        let mut any = false;
        for (j, (fit, &defined)) in self.fits.iter().zip(&self.defined).enumerate() {
            if self.cfg.select.is_some() {
                if defined && !self.chosen[j].is_empty() {
                    any = true;
                    out.push(self.chosen[j].clone());
                } else {
                    out.push(vec![f64::NAN; k]);
                }
                continue;
            }
            // A fit not yet defined reports none.
            match fit.coefficients().filter(|_| defined) {
                Some(c) => {
                    any = true;
                    out.push(c[0].clone());
                }
                None => out.push(vec![f64::NAN; k]),
            }
        }
        any.then_some(out)
    }

    /// The weight of every row before the next (hard rule 8).
    pub fn n_eff(&self) -> f64 {
        self.fits[0].n_eff()
    }

    /// Target `j`'s ring, oldest first.
    pub fn ring(&self, j: usize) -> &VecDeque<f64> {
        &self.rings[j]
    }

    /// Whether target `j`'s ring holds every lag: as many values as the
    /// deepest lag, and under `spacing` none of the lags a hole.
    fn full(&self, j: usize) -> bool {
        Self::lags_known(&self.cfg.lags, &self.rings[j], self.cfg.max_lag(), 0)
    }

    /// Whether every lag of the next row is a value: the ring is `depth`
    /// long, and the slot `ℓ` back of a row `shift` slots past the ring's
    /// last is neither a hole (NaN) nor one of the `shift` skipped.
    fn lags_known(lags: &[usize], ring: &VecDeque<f64>, depth: usize, shift: usize) -> bool {
        ring.len() == depth
            && lags
                .iter()
                .all(|&l| l > shift && !ring[depth - (l - shift)].is_nan())
    }

    /// Under `spacing`, the slots a clock step of `d_clock` skips before
    /// the row's own, and the place it leaves: `round(pos + d_clock /
    /// spacing) − 1`, `pos` the last row's place carried, none for a step
    /// at or before the last row's slot (which takes the next and starts
    /// the grid at itself). 0 without `spacing`.
    fn skipped(&self, d_clock: f64) -> (usize, f64) {
        let Some(sp) = self.cfg.spacing else {
            return (0, 0.0);
        };
        let at = self.pos + d_clock / sp;
        let n = at.round();
        if n.is_nan() || n < 1.0 {
            return (0, 0.0);
        }
        let skip = if n - 1.0 >= self.cfg.max_lag() as f64 {
            self.cfg.max_lag()
        } else {
            n as usize - 1
        };
        (skip, at - n)
    }

    /// Target `j`'s design for the next row into `z`: its lags from the
    /// ring, then the features. Zeros in the lags' place while the ring is
    /// short: such a row is not learned, and its prediction is not read.
    fn design_into(
        lags: &[usize],
        ring: &VecDeque<f64>,
        depth: usize,
        shift: usize,
        x: &[f64],
        z: &mut Vec<f64>,
    ) {
        let known = Self::lags_known(lags, ring, depth, shift);
        Self::design_into_known(lags, ring, depth, shift, known, x, z);
    }

    #[inline]
    fn design_into_known(
        lags: &[usize],
        ring: &VecDeque<f64>,
        depth: usize,
        shift: usize,
        known: bool,
        x: &[f64],
        z: &mut Vec<f64>,
    ) {
        let total = lags.len() + x.len();
        if z.len() != total {
            z.resize(total, 0.0);
        }
        if known {
            for (dst, &l) in z[..lags.len()].iter_mut().zip(lags) {
                *dst = ring[depth - (l - shift)];
            }
        } else {
            z[..lags.len()].fill(0.0);
        }
        if !x.is_empty() {
            z[lags.len()..].copy_from_slice(x);
        }
    }

    /// [`OnlineModel::error_inflation_gate_into`]'s values into `out`, one a
    /// target: each fit's own below `limit` where it can bound it.
    fn inflation(&self, out: &mut Vec<f64>, limit: f64) {
        out.clear();
        let mut one = Vec::with_capacity(1);
        let i0 = usize::from(self.cfg.fit_intercept);
        for (j, fit) in self.fits.iter().enumerate() {
            let v = if !self.defined[j] {
                f64::NAN
            } else if self.cfg.select.is_some() {
                match (self.orders[j], fit.target_kish()[0]) {
                    (Some(q), Some(n)) if n > 0.0 && !self.chosen[j].is_empty() => {
                        let edf = (self.cfg.n_features + q + i0) as f64;
                        fit.inflation_form().ratio(edf, n).unwrap_or(f64::NAN)
                    }
                    _ => f64::NAN,
                }
            } else {
                fit.error_inflation_gate_into(&[], 0.0, &mut one, limit);
                one.first().copied().unwrap_or(f64::INFINITY)
            };
            out.push(v);
        }
    }

    /// `pred` withheld, every target's, while the weight before the row is
    /// below `floor` (`min_weight`), as `ewridge` gates on its shared weight.
    fn gate(pred: &mut [f64], n_eff: f64, floor: f64) {
        if n_eff < floor {
            pred.fill(f64::NAN);
        }
    }

    /// The row's report, the state untouched: target `j`'s prediction from
    /// its fit, or NaN while its ring is short, gated at `floor`.
    /// Target `j`'s fit checked for definiteness, and under `select` its
    /// order chosen, from its system as it stands: after a learned row, or
    /// under a window at each read.
    fn recheck(&mut self, j: usize) {
        let choose = self.cfg.select.is_some();
        // The fit's system read in place, the window's view in the kept
        // working space: no copy of the Gram a row.
        let work = &mut self.work;
        let sys = self.fits[j].system(0, &mut work.kept);
        self.defined[j] = sys.as_ref().is_some_and(|sys| {
            Self::definite(
                sys,
                self.cfg.fit_intercept,
                self.cfg.n_regressors(),
                self.cfg.ridge,
                &mut work.l,
            )
        });
        if let (Some(ic), true) = (self.cfg.select, choose && self.defined[j]) {
            let chosen = &mut self.chosen[j];
            let order = sys
                .as_ref()
                .and_then(|sys| Self::select_order(sys, &self.cfg, ic, &mut work.scratch, chosen));
            if order.is_none() {
                chosen.clear();
            }
            self.orders[j] = order;
        } else if choose {
            self.chosen[j].clear();
            self.orders[j] = None;
        }
        self.forget_unidentified(j);
    }

    /// Target `j`'s fit's coefficients set to NaN while the fit is not
    /// defined ([`EwRidge::forget_coefficients`]). Nothing reads them there
    /// -- the prediction, the coefficients and their variances are withheld
    /// -- and at `ridge = 0` they are the rounding of a singular system's
    /// solve, which the triangular solves' vector kernels round differently
    /// on arm64 and x86-64, so a state saved there held numbers no two
    /// platforms agreed on. Run after every check and every step of a fit,
    /// so a solve the fit runs on a row that teaches it nothing is covered
    /// too. Where a check finds the fit defined again before it has solved
    /// (under a window, on the learned row, whose solve waits for the next
    /// read), the solve runs before anything reads the coefficients: the
    /// next read settles the fit, and a read without the step reads a copy
    /// that solves.
    fn forget_unidentified(&mut self, j: usize) {
        if !self.defined[j] {
            self.fits[j].forget_coefficients();
        }
    }

    fn read(&self, x: &[f64], d_clock: f64, floor: f64, out: &mut Step) {
        if let Some(copy) = self
            .fits
            .first()
            .and_then(|f| f.next_stamp(d_clock))
            .and_then(|now| self.copy_read_at(now))
        {
            return copy.read_settled(x, d_clock, floor, out);
        }
        self.read_settled(x, d_clock, floor, out);
    }

    /// [`Self::read`] of a model settled at the row's stamp.
    fn read_settled(&self, x: &[f64], d_clock: f64, floor: f64, out: &mut Step) {
        let depth = self.cfg.max_lag();
        let mut z = Vec::with_capacity(self.cfg.n_regressors());
        out.pred.clear();
        out.pred.resize(self.cfg.n_targets, f64::NAN);
        out.extra = None;
        out.n_eff = self.n_eff();
        // Under `spacing`, the slots the step skips first: holes the lags
        // read as the step will.
        let (shift, _) = self.skipped(d_clock);
        for j in 0..self.cfg.n_targets {
            if !Self::lags_known(&self.cfg.lags, &self.rings[j], depth, shift) || !self.defined[j] {
                continue;
            }
            Self::design_into(&self.cfg.lags, &self.rings[j], depth, shift, x, &mut z);
            out.pred[j] = match self.cfg.select {
                Some(_) => self.chosen_pred(j, &z),
                None => self.fits[j].predict(&z, d_clock).pred[0],
            };
        }
        Self::gate(&mut out.pred, out.n_eff, floor);
    }
}

impl OnlineModel for Ar {
    /// The nulls the read names ([`crate::OnlineModel::name_nulls`]): a prediction whose lags are not in hand, as in its warm-up.
    #[inline]
    fn name_nulls(&self, out: &mut crate::Step) {
        out.withhold_nan(crate::Reason::WarmRows);
    }

    /// The model's own wait ([`crate::OnlineModel::own_reason`]): its ring short of its lags, from the start or after a break, then a fit its rows do not identify.
    #[inline]
    fn own_reason(&self) -> crate::Reason {
        if self.filling() {
            crate::Reason::WarmRows
        } else if self.not_identified() {
            crate::Reason::NotIdentified
        } else if false {
            crate::Reason::NotConverged
        } else {
            crate::Reason::None
        }
    }

    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        debug_assert_eq!(x.len(), self.cfg.n_features);
        debug_assert_eq!(y.len(), self.cfg.n_targets);
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            *out = refused;
            return;
        }
        let m = self.cfg.n_targets;
        let depth = self.cfg.max_lag();
        if out.pred.len() != m {
            out.pred.clear();
            out.pred.resize(m, f64::NAN);
        } else {
            out.pred.fill(f64::NAN);
        }
        out.extra = None;
        let learns = weight > 0.0;
        // The window cut at the row's stamp before the row is read (PLAN
        // 688), unless the caller settled it.
        if !std::mem::take(&mut self.settle_held) {
            self.settle_for_step(d_clock);
        }
        // Under `spacing`, the slots the clock skipped are holes in every
        // ring, before the row takes its own.
        let spaced = self.cfg.spacing.is_some();
        if spaced {
            let (skip, pos) = self.skipped(d_clock);
            self.pos = pos;
            for ring in &mut self.rings {
                for _ in 0..skip {
                    if ring.len() == depth {
                        ring.pop_front();
                    }
                    ring.push_back(f64::NAN);
                }
            }
        }
        for (j, target) in y.iter().enumerate() {
            let full = self.full(j);
            Self::design_into_known(
                &self.cfg.lags,
                &self.rings[j],
                depth,
                0,
                full,
                x,
                &mut self.z,
            );
            let yj = target.filter(|_| learns);
            // Every fit takes every row, so its weight and its clock are the
            // stream's; only a row with its lags and its target teaches it.
            let taught = if full { yj } else { None };
            // Settled with the model, above (PLAN 688).
            self.fits[j].hold_settle();
            self.fits[j].step_into(&self.z, &[taught], d_clock, weight, &mut self.one);
            if j == 0 {
                out.n_eff = self.one.n_eff;
            }
            if full && self.defined[j] {
                out.pred[j] = match self.cfg.select {
                    Some(_) => self.chosen_pred(j, &self.z),
                    None => self.one.pred[0],
                };
            }
            // The fit a learned row taught, checked after every learned
            // row: decay can take a definite Gram back past the check's
            // relative floor where the new rows are collinear. Under a
            // window, at each read whose cut moved too (`Self::settle_at`;
            // PLAN 688), as rows leave it whether or not a row teaches.
            if taught.is_some() {
                self.recheck(j);
            } else {
                // A row that teaches the fit nothing can still solve it.
                self.forget_unidentified(j);
            }
            // The row's own value; under `spacing` its slot is kept as a hole
            // where it has none (a null target, a row of weight 0).
            if let Some(v) = yj.or(spaced.then_some(f64::NAN)) {
                let ring = &mut self.rings[j];
                if ring.len() == depth {
                    ring.pop_front();
                }
                ring.push_back(v);
            }
        }
        Self::gate(&mut out.pred, out.n_eff, self.cfg.min_weight);
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        self.read(x, d_clock, self.cfg.min_weight, &mut out);
        out
    }

    fn predict_with_floor(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        let _ = y;
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        self.read(x, d_clock, floor, &mut out);
        out
    }

    fn predict_settled_with_floor(
        &mut self,
        x: &[f64],
        _y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        self.read_settled(x, d_clock, floor, &mut out);
        out
    }

    /// The rows behind a break are no longer the series' last values: every
    /// ring empties, and each target's fit waits for `max(lags)` learned
    /// rows before it learns again. The fits are kept.
    fn clear_lags(&mut self) {
        for ring in &mut self.rings {
            ring.clear();
        }
        self.pos = 0.0;
    }

    /// Each target's coefficients' variances over its noise, its fit's as
    /// `ewridge` reports them, target after target; NaN for a target whose
    /// fit is not defined yet. Under `select`, at the chosen order
    /// ([`Ar::chosen_variance`]), which is the fit the coefficients and the
    /// predictions are: the full order's would give the lags past the
    /// choice a variance beside a coefficient of 0, and the others the
    /// larger model's.
    fn coef_variance(&self) -> Option<crate::CoefVariance> {
        let k = self.cfg.k_total();
        let mut out = Vec::with_capacity(self.fits.len());
        let mut any = false;
        if self.cfg.select.is_some() {
            for (j, fit) in self.fits.iter().enumerate() {
                let v = match (self.defined[j], self.orders[j], fit.target_kish()[0]) {
                    (true, Some(q), Some(n)) if !self.chosen[j].is_empty() => {
                        let mut kept = SystemKept::default();
                        fit.system(0, &mut kept)
                            .and_then(|sys| Self::chosen_variance(&sys, &self.cfg, q, n))
                    }
                    _ => None,
                };
                any |= v.is_some();
                out.push(v.unwrap_or_else(|| vec![f64::NAN; k]));
            }
            return any.then_some(crate::CoefVariance::PerNoise(out));
        }
        for (fit, &defined) in self.fits.iter().zip(&self.defined) {
            match fit.coef_variance() {
                Some(crate::CoefVariance::PerNoise(v)) if defined => {
                    any = true;
                    out.push(v.into_iter().next().unwrap_or_else(|| vec![f64::NAN; k]));
                }
                _ => out.push(vec![f64::NAN; k]),
            }
        }
        any.then_some(crate::CoefVariance::PerNoise(out))
    }

    /// Each target's noise-gate statistic, `sqrt(1 + edf / n_kish)`, its
    /// fit's as `ewridge` reads it (one slot a target), or under `select`
    /// at the chosen order, `edf` its `e + q` coefficients and the
    /// intercept (no ridge beside `select`). NaN for a target whose fit is
    /// not defined or has no chosen order, as `ewridge` reads a fit it
    /// withholds for its condition: the gate does not claim the row, whose
    /// reason is the model's own (`not_identified`).
    /// At as many learned rows as coefficients the fit passes through every
    /// row and its residuals are 0; this is the statistic that withholds
    /// such a prediction, as it does `ewridge`'s.
    fn error_inflation_into(&self, out: &mut Vec<f64>) -> bool {
        self.inflation(out, f64::NEG_INFINITY);
        true
    }

    fn error_inflation_gate_into(
        &self,
        _x: &[f64],
        _d_clock: f64,
        out: &mut Vec<f64>,
        limit: f64,
    ) -> bool {
        self.inflation(out, limit);
        true
    }

    /// Each target's fit's deflator, or under `select` the chosen order's
    /// coefficients over its Kish size, as the gate reads it; infinite for
    /// a fit that is not defined.
    fn spread_inflation_into(&self, out: &mut Vec<f64>) -> bool {
        if !self
            .fits
            .first()
            .is_some_and(|f| f.inflation_form().is_bound())
        {
            return false;
        }
        out.clear();
        let mut one = Vec::with_capacity(1);
        let i0 = usize::from(self.cfg.fit_intercept);
        for (j, fit) in self.fits.iter().enumerate() {
            let v = if !self.defined[j] {
                f64::INFINITY
            } else if self.cfg.select.is_some() {
                match (self.orders[j], fit.target_kish()[0]) {
                    (Some(q), Some(n)) if !self.chosen[j].is_empty() => {
                        crate::bound_ratio((self.cfg.n_features + q + i0) as f64, n)
                    }
                    _ => f64::INFINITY,
                }
            } else if OnlineModel::spread_inflation_into(fit, &mut one) {
                one.first().copied().unwrap_or(f64::INFINITY)
            } else {
                f64::INFINITY
            };
            out.push(v);
        }
        true
    }

    fn set_inflation_form(&mut self, form: crate::InflationForm) {
        for fit in &mut self.fits {
            fit.set_inflation_form(form);
        }
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        for fit in &self.fits {
            // The fit's own, one target's: inside the window under one.
            fit.push_target_n_eff(out);
        }
        true
    }

    fn stamp_next(&mut self, stamp: crate::Stamp) {
        for fit in &mut self.fits {
            fit.stamp_only(stamp);
        }
        // The row about to be read: the window is cut at its stamp (PLAN
        // 688), so what is read of the model from here is the row's read.
        self.settle_at(stamp);
    }

    fn settle(&mut self, stamp: crate::Stamp) {
        self.settle_at(stamp);
    }

    fn settle_step(&mut self, d_clock: f64) {
        self.settle_for_step(d_clock);
    }

    fn hold_settle(&mut self) {
        self.settle_held = self.cfg.window.is_some();
    }

    fn read_copy_at(&self, stamp: crate::Stamp) -> Option<Self> {
        self.copy_read_at(stamp)
    }

    fn solved_copy(&self) -> Option<Self> {
        self.copy_solved()
    }

    fn window_emptied(&self) -> bool {
        self.fits.first().is_some_and(EwRidge::emptied)
    }

    fn read_key_at(&self, stamp: crate::Stamp) -> Option<crate::CutKey> {
        if !self.fits.iter().any(|f| f.read_differs_at(stamp)) {
            return None;
        }
        self.fits
            .first()
            .and_then(|f| f.read_key_at(stamp))
            .or(Some(crate::CutKey::UNMOVED))
    }

    fn read_key_holds(&self, stamp: crate::Stamp, key: &crate::CutKey) -> bool {
        if !self.fits.iter().any(|f| f.read_differs_at(stamp)) {
            return false;
        }
        match self.fits.first() {
            Some(f) if f.read_differs_at(stamp) => f.read_key_holds(stamp, key),
            _ => key.same(&crate::CutKey::UNMOVED),
        }
    }

    fn predict_settled_into(&self, x: &[f64], _y: &[Option<f64>], d_clock: f64, out: &mut Step) {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            *out = refused;
            return;
        }
        self.read_settled(x, d_clock, self.cfg.min_weight, out);
    }

    fn stamp_next_on_rows(&mut self, stamp: crate::Stamp) {
        for fit in &mut self.fits {
            fit.stamp_next_on_rows(stamp);
        }
    }

    /// One budget for the group: each target's fit takes its share, so
    /// their snapshots together stay under it.
    fn set_window_budget(&mut self, budget: Option<crate::WindowBudget>) {
        let n = self.fits.len().max(1) as f64;
        let share = budget.map(|b| match b {
            crate::WindowBudget::Thin(m) => crate::WindowBudget::Thin(m / n),
            crate::WindowBudget::Refuse(m) => crate::WindowBudget::Refuse(m / n),
        });
        for fit in &mut self.fits {
            fit.set_window_budget(share);
        }
    }

    fn set_window_closed(&mut self, closed: crate::WindowClosed) {
        for fit in &mut self.fits {
            fit.set_window_closed(closed);
        }
    }

    /// Any fit's window past its share, its bytes counted for the group:
    /// every fit takes the same rows on the same stamps, so their rings
    /// hold alike.
    fn window_over_budget(&self) -> Option<(usize, crate::Cadence)> {
        let n = self.fits.len();
        self.fits
            .iter()
            .find_map(|f| f.window_over_budget())
            .map(|(bytes, cadence)| (bytes * n, cadence))
    }

    fn window_shadow(&self) -> Option<crate::WindowShadow> {
        self.fits.first().and_then(|f| f.window_shadow())
    }

    fn window_bytes(&self) -> u64 {
        self.fits.iter().map(|f| f.window_bytes()).sum()
    }

    fn window_could_refuse(&self, rows: usize) -> bool {
        self.fits.iter().any(|f| f.window_could_refuse(rows))
    }

    fn window_could_outgrow(&self, rows: usize, growth: crate::WindowGrowth) -> Option<usize> {
        self.fits
            .iter()
            .find_map(|f| f.window_could_outgrow(rows, growth))
    }

    fn state(&self) -> State {
        State::new(ModelState::Ar(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Ar(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("ar", m.cfg.validate())?;
                let depth = m.cfg.max_lag();
                let want = m.cfg.ridge_cfg();
                let shaped = m.fits.len() == m.cfg.n_targets
                    && m.defined.len() == m.cfg.n_targets
                    && m.chosen.len() == m.cfg.n_targets
                    && m.chosen
                        .iter()
                        .all(|c| c.is_empty() || c.len() == m.cfg.k_total())
                    && m.orders.len() == m.cfg.n_targets
                    && m.orders
                        .iter()
                        .all(|q| q.is_none_or(|q| q <= m.cfg.lags.len()))
                    && m.rings.len() == m.cfg.n_targets
                    && m.rings.iter().all(|r| r.len() <= depth)
                    // A hole is a slot of `spacing`, and the place is its.
                    && (m.cfg.spacing.is_some()
                        || (m.pos == 0.0 && m.rings.iter().flatten().all(|v| !v.is_nan())))
                    && m.pos.abs() <= 0.5
                    && m.fits.iter().all(|f| *f.cfg() == want);
                if !shaped {
                    return Err(crate::model::damaged(
                        "ar",
                        "its lags or its fits have the wrong shape",
                    ));
                }
                for ring in &mut m.rings {
                    if ring.try_reserve_exact(depth - ring.len()).is_err() {
                        crate::model::check_cfg(
                            "ar",
                            Err(format!(
                                "ar: cannot allocate {} lag entries ({} bytes). Lower lags.",
                                depth,
                                Self::state_bytes(&m.cfg)
                            )),
                        )?;
                    }
                }
                // Each fit through its own loader, which checks its shape and
                // rebuilds what it keeps out of the file.
                let fits = std::mem::take(&mut m.fits);
                for fit in fits {
                    let state = State::new(ModelState::EwRidge(Box::new(fit)));
                    let fit = EwRidge::restore_owned(state)
                        .map_err(|_| crate::model::damaged("ar", "a target's fit is damaged"))?;
                    m.fits.push(fit);
                }
                m.z = match crate::cap_words::try_vec_with_capacity("ar", m.cfg.n_regressors()) {
                    Ok(v) => v,
                    Err(e) => {
                        crate::model::check_cfg("ar", Err(e))?;
                        unreachable!()
                    }
                };
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "ar",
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
}

#[cfg(test)]
mod definite_tests;
#[cfg(test)]
mod mutant_tests;
mod settle;
#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "ar/outgrow_tests.rs"]
mod outgrow_tests;
