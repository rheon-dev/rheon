//! `DynamicFactor`: a dynamic factor model of `n` series, `r` common factors
//! following a VAR(p), filtered by the Kalman filter with its observation
//! collapsed to the factors' `r` dimensions, its parameters given or
//! estimated by online EM.
//!
//! # The model
//!
//! statsmodels' `DynamicFactor(endog, k_factors=r, factor_order=p)` with
//! diagonal idiosyncratic errors, an intercept per series with
//! `fit_intercept` (its `exog` a constant):
//!
//! ```text
//! y_t = μ + Λ f_t + ε_t,                      ε_t ~ N(0, diag σ²)
//! f_t = A_1 f_{t−1} + … + A_p f_{t−p} + η_t,  η_t ~ N(0, I_r)
//! ```
//!
//! The innovations' identity covariance identifies the factors' scale, and
//! leaves them identified up to a rotation; the common component `Λ f_t` is
//! the same under every rotation.
//!
//! # The filter
//!
//! The state is `α_t = [f_t, …, f_{t−p}]` (`m = r (p + 1)`), started from
//! its stationary distribution (`a = 0`, `P` solving `P = T P Tᵀ + Q`). Per
//! learned row, with `O` the series it observes:
//!
//! ```text
//! a⁻ = T a,   P⁻ = T P Tᵀ + Q                     the factors' VAR, the lags shifted
//! ŷ_i = μ_i + λ_iᵀ a⁻_f                           out of sample: before y_t is read
//! C = Σ_O λ_i λ_iᵀ / σ²_i,  u = Σ_O λ_i (y_i − ŷ_i) / σ²_i     the collapse: r x r, r
//! S = (P⁻_ff)⁻¹ + C,   G = P⁻_{·f} (P⁻_ff)⁻¹
//! a = a⁻ + G S⁻¹ u,    P = P⁻ − G (P⁻_ff − S⁻¹) Gᵀ
//! ```
//!
//! which is the update by the collapsed observation `C⁻¹ u` with noise
//! `C⁻¹` (Jungbacker and Koopman, "Likelihood-based dynamic factor analysis
//! for measurement and forecasting", Econometrics Journal 2015), written
//! without `C⁻¹`, singular where fewer than `r` series are observed. A row's
//! cost is `O(n r²)` for the collapse and `O(m³)` for the state, never `n²`.
//! At given parameters this is statsmodels' filter, exactly: the same
//! predictions, filtered factors and log-likelihood. A series not observed
//! on a row is skipped by its update, as statsmodels skips a NaN.
//!
//! # Estimated parameters
//!
//! Without `params`, the parameters are estimated: a start fitted by batch
//! EM on a buffer of the first rows, accepted once a fit's predictions of
//! the rows after it have shown, against independent series, that the series
//! share factors ([`start`] has the rules, [`trial`] the test), then online
//! EM: per learned row, the statistics of
//! [`em::Stats`] decayed by the row's clock step and the row added at the
//! filtered moments of `α_t` (`E[α αᵀ] = a aᵀ + P`), then the M-step
//! ([`em`] has the equations) at every row whose VAR is stable. Approximate:
//! online EM reads filtered moments where batch EM reads smoothed ones, and
//! each row's at the parameters it was filtered at. Nothing is reported
//! before the start is accepted.
//!
//! The level of the factors is a coordinate: the series' own levels are
//! known to `σ / √T`, but how one splits between `μ` and the factors' mean
//! only to `1 / ((1 − φ) √T)`, not at all at a unit root, and the forecast
//! does not read it. The M-step puts the filter's 0 at the factors' weighted
//! mean over the learned rows and moves the statistics, the filter, the
//! smoother's ring and the intercepts together, so no prediction moves with
//! it. `μ_i` is then the series' weighted mean where every row observed it.
//!
//! # Rows, weights and the clock
//!
//! - The factor process steps once a learned row: a lag is a row, not a
//!   span of the clock (as `vector_ar`'s), and the smoother's lag counts
//!   rows of it. The decay is on the clock: a row learned `a` clock units
//!   ago weighs `w f(a)` in the statistics.
//! - A row of weight 0 stepped here moves the clock and nothing else: its
//!   decay is taken with the next learned row's, as one step.
//! - A long step stops short of its decay where the statistics would keep
//!   fewer rows than a start is first tried on, or than they already do
//!   ([`em`], *A long step*), and the weights with it; never while the start
//!   buffers, nor at given parameters.
//! - A break ([`OnlineModel::clear_lags`]: a session change, a gap past
//!   `gap_cap`) returns the filter to its stationary start and empties the
//!   smoother's ring; the parameters and statistics are kept. The start's
//!   mean, 0, is the factors' mean over the learned rows.
//! - `n_eff` is the decayed weight of every learned row before this one;
//!   each series' own weight, of the rows that observed it, gates its
//!   prediction against `min_weight`.
//!
//! # What a row reports
//!
//! Per series, `ŷ_i` (before the row); the filtered factors `a_f` (after
//! the row's update: post-target), about their weighted mean over the rows
//! learned before it, an origin that moves a little each row; with `smooth_lag = L`, the smoothed
//! factors of the row `L` learned rows back given every row up to this
//! one ([`smooth`]), post-target too.
//!
//! # The state
//!
//! The parameters (`8 (n r + 2n + r² p)` bytes), the filter (`8 (m + m²)`),
//! the weights and the decay not yet taken (`8 (n + 2)`), the EM statistics
//! (`8 ((m + 1)² + n (2r + 6 + r (r + 1) / 2) + 1)`), the smoother's ring (`8 L (m + m²)` and its labels)
//! and, until the start is accepted, its test's sums (`8 (3n + 2)`) and its
//! buffer (`8 (n + 3)` a row), which holds what `max_state_bytes` leaves. At `n = 100, r = 3, p = 2` without a
//! smoother: about 20 KB, 4.8 of them each series' Gram of the factors.
//! A row's working space is the thread's, not the model's.

use std::cell::Cell;

use serde::{Deserialize, Serialize};

use crate::model::{ModelState, OnlineModel, Reason, State, StateError, Step, check_schema};
use crate::{ClockValue, Decay, scratch};

pub mod em;
pub mod filter;
mod lin;
pub mod smooth;
pub mod start;
pub mod trial;

#[cfg(test)]
mod tests;

pub use filter::{Params as DynamicFactorFit, Shape as DynamicFactorShape};

use filter::{Params, Shape, Work};

/// Given parameters, in statsmodels' `DynamicFactor(...).param_names`
/// order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicFactorParams {
    /// `loading.f<j>.<series>`: `n x r`, a series' loadings together.
    pub loadings: Vec<f64>,
    /// `beta.const.<series>` with an intercept; empty without.
    pub intercepts: Vec<f64>,
    /// `sigma2.<series>`: each idiosyncratic variance.
    pub variances: Vec<f64>,
    /// `L<l>.f<k>.f<j>`: `A`, `r x r p`, a factor's equation together.
    pub transition: Vec<f64>,
}

impl DynamicFactorParams {
    /// The flat vector's length for these dimensions.
    pub fn flat_len(n: usize, r: usize, p: usize, intercept: bool) -> usize {
        n * r + if intercept { n } else { 0 } + n + r * r * p
    }

    /// From statsmodels' flat `params`; `None` for a vector of another
    /// length.
    pub fn from_flat(flat: &[f64], n: usize, r: usize, p: usize, intercept: bool) -> Option<Self> {
        if flat.len() != Self::flat_len(n, r, p, intercept) {
            return None;
        }
        let (lo, rest) = flat.split_at(n * r);
        let (ic, rest) = rest.split_at(if intercept { n } else { 0 });
        let (va, tr) = rest.split_at(n);
        Some(Self {
            loadings: lo.to_vec(),
            intercepts: ic.to_vec(),
            variances: va.to_vec(),
            transition: tr.to_vec(),
        })
    }

    fn fit(&self, n: usize) -> Params {
        Params {
            lam: self.loadings.clone(),
            mu: if self.intercepts.is_empty() {
                vec![0.0; n]
            } else {
                self.intercepts.clone()
            },
            s2: self.variances.clone(),
            tr: self.transition.clone(),
        }
    }
}

/// The settings of a [`DynamicFactor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicFactorCfg {
    /// The series, `n`, at least 2.
    pub n_targets: usize,
    /// The factors, `r`, at least 1 and fewer than the series.
    pub factors: usize,
    /// The factors' VAR order, `p`, at least 1.
    pub factor_order: usize,
    /// An intercept per series.
    pub fit_intercept: bool,
    /// Given parameters: the filter at them, nothing estimated.
    #[serde(default)]
    pub params: Option<DynamicFactorParams>,
    /// The fixed-lag smoother's lag in learned rows; `None` for none.
    #[serde(default)]
    pub smooth_lag: Option<usize>,
    /// The EM statistics' decay on the clock; none at given parameters.
    pub decay: Decay,
    /// A series' prediction is withheld until its own weight reaches this.
    pub min_weight: f64,
    /// The bytes a group's state may hold, the start's buffer included;
    /// `None` is [`crate::DEFAULT_STATE_BYTES`].
    #[serde(default)]
    pub max_state_bytes: Option<u64>,
}

impl DynamicFactorCfg {
    pub fn shape(&self) -> Shape {
        Shape::new(
            self.n_targets,
            self.factors,
            self.factor_order,
            self.fit_intercept,
        )
    }

    /// The bytes of every part the settings fix, by checked arithmetic.
    pub fn fixed_bytes(&self) -> Option<u64> {
        let (n, r, p) = (
            self.n_targets as u64,
            self.factors as u64,
            self.factor_order as u64,
        );
        let m = r.checked_mul(p.checked_add(1)?)?;
        let params = n
            .checked_mul(r)?
            .checked_add(2 * n)?
            .checked_add(r * r * p)?;
        let filter = m.checked_add(m.checked_mul(m)?)?;
        // Every row's weight, each series', and the decay not yet taken.
        let weights = n + 2;
        let stats = if self.params.is_some() {
            0
        } else {
            let series = (2 * r + 6).checked_add(r.checked_mul(r + 1)? / 2)?;
            (m + 1)
                .checked_mul(m + 1)?
                .checked_add(n.checked_mul(series)?)?
                .checked_add(1)?
        };
        let ring = match self.smooth_lag {
            Some(l) => (l as u64).checked_mul(filter.checked_add(3)?)?,
            None => 0,
        };
        params
            .checked_add(filter)?
            .checked_add(weights)?
            .checked_add(stats)?
            .checked_add(ring)?
            .checked_mul(8)
    }

    /// The cap on the state's bytes.
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(crate::DEFAULT_STATE_BYTES)
    }

    /// The bytes of the start's test, held until the start is accepted.
    fn trial_bytes(&self) -> u64 {
        8 * trial::numbers(self.n_targets as u64)
    }

    /// The rows the start's buffer may hold.
    pub fn buffer_rows(&self) -> usize {
        let fixed = self
            .fixed_bytes()
            .unwrap_or(u64::MAX)
            .saturating_add(self.trial_bytes());
        let per = (self.n_targets as u64 + start::ROW_HEAD as u64) * 8;
        (self.cap().saturating_sub(fixed) / per.max(1)) as usize
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::default();
        if self.n_targets < 2 {
            no.refuse(format!(
                "dynamic_factor: it needs at least 2 series, but has {}: a common factor is \
                 what several series share. Give more targets.",
                self.n_targets
            ));
        }
        if self.factors == 0 || self.factors >= self.n_targets.max(1) {
            no.refuse(format!(
                "dynamic_factor: factors must be at least 1 and fewer than the series ({}), \
                 but it is {}: with as many factors as series nothing is common. Give fewer \
                 factors.",
                self.n_targets, self.factors
            ));
        }
        if self.factor_order == 0 {
            no.refuse(
                "dynamic_factor: factor_order must be at least 1, but it is 0. Give the \
                 factors' VAR order."
                    .to_string(),
            );
        }
        if self.smooth_lag == Some(0) {
            no.refuse(
                "dynamic_factor: smooth_lag must be at least 1, but it is 0. Give a lag of \
                 learned rows, or leave out smooth_lag."
                    .to_string(),
            );
        }
        no.take(crate::model::check_min_weight(
            "dynamic_factor",
            self.min_weight,
        ));
        if let Err(e) = self.decay.check() {
            no.refuse(format!("dynamic_factor: {e}"));
        }
        no.stop_here()?;
        let s = self.shape();
        if let Some(prm) = &self.params {
            if self.decay.decays() {
                no.refuse(
                    "dynamic_factor: a decay forgets the rows parameters are estimated from, \
                     but params gives them, so nothing is estimated. Leave out half_life and \
                     lam, or leave out params."
                        .to_string(),
                );
            }
            let fit = prm.fit(s.n);
            let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
            let icpt = if s.intercept { s.n } else { 0 };
            if !fit.shaped(&s) || prm.intercepts.len() != icpt {
                no.refuse(format!(
                    "dynamic_factor: params must hold {} values, statsmodels' \
                     DynamicFactor(...).param_names for these settings, but they do not. \
                     Give one value a name, in that order.",
                    DynamicFactorParams::flat_len(s.n, s.r, s.p, s.intercept)
                ));
            } else if !(finite(&fit.lam) && finite(&fit.mu) && finite(&fit.tr))
                || !fit.s2.iter().all(|v| *v > 0.0 && v.is_finite())
            {
                no.refuse(
                    "dynamic_factor: params must be finite numbers, each variance above 0. \
                     Give the fitted model's .params."
                        .to_string(),
                );
            } else if filter::stationary(&s, &fit.tr).is_none() {
                no.refuse(
                    "dynamic_factor: the factors' VAR in params must be stationary: the \
                     filter starts from its stationary distribution, as statsmodels' does. \
                     Give a stationary transition."
                        .to_string(),
                );
            }
        }
        match self.fixed_bytes() {
            None => no.refuse(
                "dynamic_factor: the state's size overflows a 64-bit count of bytes. Give \
                 fewer series, factors or lags."
                    .to_string(),
            ),
            Some(fixed) => {
                // The start must hold its test and the rows its first try
                // needs.
                let buffer = if self.params.is_none() {
                    self.trial_bytes() + (start::min_rows(&s) * (s.n + start::ROW_HEAD) * 8) as u64
                } else {
                    0
                };
                let need = fixed.saturating_add(buffer);
                if need > self.cap() {
                    let what = if buffer > 0 {
                        format!(
                            "{fixed} bytes, and its start at least {buffer} more for its test \
                             and the {} rows its first fit needs,",
                            start::min_rows(&s)
                        )
                    } else {
                        format!("{fixed} bytes")
                    };
                    no.refuse(format!(
                        "dynamic_factor: the state of {} series, {} factors and order {} takes \
                         {what} past {}. Give fewer series, factors or lags or a shorter \
                         smooth_lag, or {}.",
                        s.n,
                        s.r,
                        s.p,
                        crate::cap_words::cap_of(self.cap()),
                        crate::cap_words::raise_at_least_clause(need)
                    ));
                }
            }
        }
        no.finish()
    }
}

/// The model. See the module docs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicFactor {
    cfg: DynamicFactorCfg,
    /// The parameters the filter runs at: zeros, unread, before the start's
    /// first fit, and the fit on trial until the start is accepted.
    prm: Params,
    /// The filtered mean and covariance of `α` after the last learned row.
    a: Vec<f64>,
    p: Vec<f64>,
    /// The weight of every learned row, and of those that observed each
    /// series, at the last learned row.
    w: f64,
    wt: Vec<f64>,
    /// The clock's decay since the last learned row, over the rows of weight
    /// 0 stepped since: taken with the next learned row's own.
    pending: f64,
    /// The EM statistics; empty at given parameters.
    stats: em::Stats,
    /// The start, until it is accepted; `None` at given parameters.
    start: Option<start::Start>,
    /// The fixed-lag smoother.
    ring: Option<smooth::Ring>,
    /// What the last step's smoother emitted: its label.
    #[serde(skip)]
    emitted: Option<Option<ClockValue>>,
}

/// A row's working space.
#[derive(Default)]
struct Row {
    /// The row's series, NaN where not observed.
    y: Vec<f64>,
    filter: Work,
    /// The updated pair, before it is the filter's.
    a: Vec<f64>,
    p: Vec<f64>,
    em: em::Work,
    /// [`filter::stable`]'s companion power and its square.
    power: (Vec<f64>, Vec<f64>),
    /// The smoother's step back reads the last row's transit again.
    link: Work,
    back: smooth::Back,
}

thread_local! {
    static ROW: Cell<Option<Box<Row>>> = const { Cell::new(None) };
}

impl DynamicFactor {
    pub fn new(cfg: DynamicFactorCfg) -> Result<Self, String> {
        cfg.validate()?;
        let s = cfg.shape();
        let (prm, stats, start) = match &cfg.params {
            Some(given) => (given.fit(s.n), em::Stats::default(), None),
            None => (
                Params {
                    lam: vec![0.0; s.n * s.r],
                    mu: vec![0.0; s.n],
                    s2: vec![0.0; s.n],
                    tr: vec![0.0; s.r * s.rp()],
                },
                em::Stats::new(&s),
                Some(start::Start::new(&s)),
            ),
        };
        let p = filter::start_cov(&s, &prm.tr);
        Ok(Self {
            ring: cfg.smooth_lag.map(smooth::Ring::new),
            a: vec![0.0; s.m],
            p,
            w: 0.0,
            wt: vec![0.0; s.n],
            pending: 1.0,
            stats,
            start,
            prm,
            cfg,
            emitted: None,
        })
    }

    pub fn cfg(&self) -> &DynamicFactorCfg {
        &self.cfg
    }

    fn shape(&self) -> Shape {
        self.cfg.shape()
    }

    /// Whether the parameters are given or the start accepted: the model
    /// reports.
    pub fn started(&self) -> bool {
        self.start.is_none()
    }

    /// The parameters the filter runs at; `None` before the start is
    /// accepted.
    pub fn fit(&self) -> Option<&Params> {
        self.started().then_some(&self.prm)
    }

    /// `n_eff`: the decayed weight of every learned row, no less than the
    /// statistics would keep before a row of their mean weight.
    pub fn n_eff(&self) -> f64 {
        self.w * self.aged()
    }

    /// What the rows of weight 0 since the last learned one have decayed the
    /// weights by, as a row of the statistics' mean weight would find them.
    fn aged(&self) -> f64 {
        if self.pending == 1.0 {
            return 1.0;
        }
        let v = self.stats.aa.first().copied().unwrap_or(0.0);
        self.step_decay(self.pending, self.stats.sq / v)
    }

    /// The decay of a step of `lam` before a row of weight `w`: under
    /// estimated parameters, held where the statistics would keep fewer rows
    /// than a start is first tried on ([`em::Stats::step_decay`]).
    fn step_decay(&self, lam: f64, w: f64) -> f64 {
        if self.start.is_some() || self.cfg.params.is_some() {
            return lam;
        }
        self.stats
            .step_decay(lam, w, start::min_kish(&self.shape()))
    }

    /// The filtered mean and covariance of `α` after the last learned row.
    pub fn filtered(&self) -> (&[f64], &[f64]) {
        (&self.a, &self.p)
    }

    /// Per series, `[μ_i (with an intercept), λ_i, σ²_i]`; NaN before the
    /// start is accepted.
    pub fn coefficients(&self) -> Vec<Vec<f64>> {
        let s = self.shape();
        (0..s.n)
            .map(|i| {
                let mut c = Vec::with_capacity(s.q + 1);
                if s.intercept {
                    c.push(self.prm.mu[i]);
                }
                c.extend_from_slice(&self.prm.lam[i * s.r..(i + 1) * s.r]);
                c.push(self.prm.s2[i]);
                if !self.started() {
                    c.iter_mut().for_each(|v| *v = f64::NAN);
                }
                c
            })
            .collect()
    }

    /// The state's bytes as it stands: the fixed part and the start's test
    /// and buffer.
    pub fn state_bytes(&self) -> u64 {
        let buf = self
            .start
            .as_ref()
            .map_or(0, |s| self.cfg.trial_bytes() + s.rows.len() as u64 * 8);
        self.cfg
            .fixed_bytes()
            .unwrap_or(u64::MAX)
            .saturating_add(buf)
    }

    fn n_out(&self) -> usize {
        let s = self.shape();
        s.n + s.r + if self.ring.is_some() { s.r } else { 0 }
    }

    /// The row's read: the predictions before the update, each withheld
    /// while its series' weight is under `floor`, the filtered factors after
    /// it, withheld while the shared weight is, into `out` (the smoothed
    /// slots NaN), and the updated pair in `k`; whether the update was formed.
    fn read(&self, y: &[Option<f64>], out: &mut [f64], k: &mut Row, floor: f64) -> bool {
        let s = self.shape();
        k.y.clear();
        k.y.extend(y.iter().map(|v| v.unwrap_or(f64::NAN)));
        out.iter_mut().for_each(|v| *v = f64::NAN);
        if !self.started() {
            return false;
        }
        filter::predict(&s, &self.prm, &self.a, &self.p, &mut k.filter);
        filter::forecast(&s, &self.prm, &k.filter.a_pred, &mut out[..s.n]);
        let aged = self.aged();
        for (o, wt) in out[..s.n].iter_mut().zip(&self.wt) {
            if wt * aged < floor {
                *o = f64::NAN;
            }
        }
        let ok = filter::update(
            &s,
            &self.prm,
            &k.y,
            &mut k.filter,
            &mut k.a,
            &mut k.p,
            false,
        )
        .is_some();
        // The factors are a read of the fit as the predictions are: held to
        // the floor by the weight every series shares.
        if ok && self.w * aged >= floor {
            out[s.n..s.n + s.r].copy_from_slice(&k.a[..s.r]);
        }
        ok
    }

    /// [`OnlineModel::predict_with`] at the floor `floor`.
    fn read_at(&self, x: &[f64], y: &[Option<f64>], d_clock: f64, floor: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict_with(self, x, y, d_clock) {
            return refused;
        }
        let mut out = Step {
            n_eff: self.n_eff(),
            ..Step::default()
        };
        out.pred.resize(self.n_out(), f64::NAN);
        scratch::lend(&ROW, |k| self.read(y, &mut out.pred, k, floor));
        out
    }

    /// The filter's origin moved by `δ`, `f ← f − δ` in the filtered mean and
    /// the smoother's ring; no covariance moves.
    fn shift_state(&mut self, s: &Shape, delta: &[f64]) {
        for (j, a) in self.a.iter_mut().enumerate() {
            *a -= delta[j % s.r];
        }
        if let Some(ring) = self.ring.as_mut() {
            ring.shift(s, delta);
        }
    }

    /// The M-step on the statistics as they stand: all of it, the level and
    /// the rotation included, or, where its VAR cannot be read or is not
    /// stable, nothing. Under a VAR that is not stable the factors would grow
    /// without bound and the loadings shrink to match, until the filter
    /// overflows.
    fn maximize(&mut self, s: &Shape, w: &mut em::Work, power: &mut (Vec<f64>, Vec<f64>)) -> bool {
        if !self.stats.transition(s, w)
            || !filter::stable(s, &w.next.tr, &mut power.0, &mut power.1)
        {
            return false;
        }
        self.stats.series(s, &self.prm, w);
        self.stats.commit(s, w);
        std::mem::swap(&mut self.prm, &mut w.next);
        if s.intercept {
            self.shift_state(s, &w.delta);
        }
        // The filter and the ring in the rotated factors.
        let (m, blocks) = (s.m, s.p + 1);
        w.rot.left(&mut self.a, m, 1, 0, blocks);
        w.rot.left(&mut self.p, m, m, 0, blocks);
        w.rot.right(&mut self.p, m, m, 0, blocks);
        if let Some(ring) = self.ring.as_mut() {
            for slot in &mut ring.slots {
                // m_s = c + J m_{s+1} in the new coordinates: D c and D J D⁻¹.
                w.rot.left(&mut slot.c, m, 1, 0, blocks);
                w.rot.left(&mut slot.j, m, m, 0, blocks);
                w.rot.right_c(&mut slot.j, m, m, 0, blocks);
            }
        }
        true
    }

    /// [`OnlineModel::step_row_into`], the row checked, in the thread's
    /// working space.
    fn step_in(
        &mut self,
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
        k: &mut Row,
    ) {
        let s = self.shape();
        let lam = self.cfg.decay.factor(d_clock);
        out.n_eff = self.n_eff();
        out.extra = None;
        out.pred.clear();
        out.pred.resize(self.n_out(), f64::NAN);
        self.emitted = None;
        let formed = self.read(y, &mut out.pred, k, self.cfg.min_weight);
        let gated = out.n_eff < self.cfg.min_weight;
        let lam = self.pending * lam;
        if weight == 0.0 {
            // Learn nothing: the clock's decay alone, the filter unmoved.
            self.pending = lam;
            return;
        }
        self.pending = 1.0;
        let lam = self.step_decay(lam, weight);
        self.age(lam);
        self.w += weight;
        for (wt, v) in self.wt.iter_mut().zip(&k.y) {
            if !v.is_nan() {
                *wt += weight;
            }
        }
        self.try_row(&s, lam, weight, k);
        if let Some(st) = self.start.as_mut() {
            st.trial.learn(&s, weight, &k.y);
            let due = st.push(&s, &k.y, weight, lam, self.cfg.buffer_rows());
            let shown = st.trial.shown();
            if (due || shown)
                && let Some(fit) = st.attempt(&s)
            {
                // The statistics' weights are the buffer's; every later row
                // decays and adds to them as to the model's own.
                self.prm = fit.params;
                self.stats = fit.stats;
                self.a = fit.a;
                self.p = fit.p;
            }
            // On the fit of every row, or where that fails on the one on
            // trial.
            if st.trial.shown() {
                self.start = None;
            }
            if let Some(r) = self.ring.as_mut() {
                // The buffer's rows are not smoothed; the ring starts at the
                // row after the start, linked to its last row.
                r.filtered();
            }
            return;
        }
        if formed {
            if let Some(r) = self.ring.as_mut() {
                r.link(&s, &self.prm, &self.a, &self.p, &mut k.link, &mut k.back);
            }
            std::mem::swap(&mut self.a, &mut k.a);
            std::mem::swap(&mut self.p, &mut k.p);
        } else {
            // An update that could not be formed leaves the prediction.
            self.a.clone_from(&k.filter.a_pred);
            self.p.clone_from(&k.filter.p_pred);
            if let Some(r) = self.ring.as_mut() {
                r.clear();
            }
        }
        if let Some(r) = self.ring.as_mut() {
            let at = s.n + s.r;
            self.emitted = r.back(&s, &self.a, &mut out.pred[at..at + s.r], &mut k.back);
            r.filtered();
            if gated {
                out.pred[at..at + s.r]
                    .iter_mut()
                    .for_each(|v| *v = f64::NAN);
                self.emitted = None;
            }
        }
        if self.cfg.params.is_none() {
            self.learn(&s, lam, weight, k);
        }
    }

    /// The statistics decayed by `lam` and the row in `k` added at the
    /// filter's pair after it, and the M-step on them.
    fn learn(&mut self, s: &Shape, lam: f64, weight: f64, k: &mut Row) {
        self.stats.decay(lam);
        self.stats.add(s, weight, &k.y, &self.a, &self.p, &self.prm);
        self.maximize(s, &mut k.em, &mut k.power);
    }

    /// The fit on trial, if one is: the row in `k` scored under it and under
    /// the null, then learned as a started model learns it.
    fn try_row(&mut self, s: &Shape, lam: f64, weight: f64, k: &mut Row) {
        let Some(trial) = self
            .start
            .as_mut()
            .map(|st| &mut st.trial)
            .filter(|t| t.running())
        else {
            return;
        };
        filter::predict(s, &self.prm, &self.a, &self.p, &mut k.filter);
        // An update that cannot be formed leaves the prediction, and says
        // nothing of the row.
        if let Some(ln_q) =
            filter::update(s, &self.prm, &k.y, &mut k.filter, &mut k.a, &mut k.p, true)
        {
            let ln_p = trial.ln_null(s, &self.stats, &self.prm.s2, &k.y);
            trial.score(weight, ln_q, ln_p);
        }
        std::mem::swap(&mut self.a, &mut k.a);
        std::mem::swap(&mut self.p, &mut k.p);
        let lam = self.stats.step_decay(lam, weight, start::min_kish(s));
        self.learn(s, lam, weight, k);
    }

    /// Decay the weights by a step of the clock.
    fn age(&mut self, lam: f64) {
        self.w *= lam;
        self.wt.iter_mut().for_each(|v| *v *= lam);
    }
}

impl OnlineModel for DynamicFactor {
    /// The state as it stands, the start's buffer included.
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.state_bytes())
    }

    /// The model's own wait ([`crate::OnlineModel::own_reason`]): its start,
    /// buffering or a try held by its test or its convergence.
    #[inline]
    fn own_reason(&self) -> Reason {
        self.start
            .as_ref()
            .map_or(Reason::None, |s| s.held.reason())
    }

    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        debug_assert_eq!(y.len(), self.cfg.n_targets);
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            *out = refused;
            return;
        }
        scratch::lend(&ROW, |k| self.step_in(y, d_clock, weight, out, k));
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        let none = vec![None; self.cfg.n_targets];
        self.predict_with(x, &none, d_clock)
    }

    /// The step's read without the step: the predictions and, from the
    /// row's own series, the filtered factors; the smoothed ones are a
    /// learned row's alone.
    fn predict_with(&self, x: &[f64], y: &[Option<f64>], d_clock: f64) -> Step {
        self.read_at(x, y, d_clock, self.cfg.min_weight)
    }

    /// The read at another floor: what a bank folds into its residual
    /// statistics, so that `min_weight`, which withholds output only, moves
    /// none of them.
    fn predict_with_floor(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        self.read_at(x, y, d_clock, floor)
    }

    fn predict_settled_with_floor(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        self.read_at(x, y, d_clock, floor)
    }

    /// A break: the filter returns to its stationary start and the
    /// smoother's ring empties; the parameters and statistics are kept.
    fn clear_lags(&mut self) {
        let s = self.shape();
        self.a = vec![0.0; s.m];
        self.p = filter::start_cov(&s, &self.prm.tr);
        if let Some(r) = self.ring.as_mut() {
            r.clear();
        }
        if let Some(st) = self.start.as_mut() {
            st.brk = true;
        }
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        let aged = self.aged();
        out.clear();
        out.extend(self.wt.iter().map(|w| w * aged));
        true
    }

    fn smoothed_into(&self, out: &mut crate::Smoothed) -> bool {
        if self.ring.is_none() {
            return false;
        }
        out.emitted.clear();
        out.label.clear();
        out.held.clear();
        out.coef.clear();
        out.var.clear();
        out.emitted.push(self.emitted.is_some());
        out.label.push(self.emitted.flatten());
        out.held.push(crate::SMOOTH_STOOD);
        true
    }

    fn label_next(&mut self, label: ClockValue) {
        if let Some(r) = self.ring.as_mut() {
            r.next = Some(label);
        }
    }

    fn state(&self) -> State {
        State::new(ModelState::DynamicFactor(Box::new(self.clone())))
    }

    fn restore(st: &State) -> Result<Self, StateError> {
        check_schema(st)?;
        match &st.model {
            ModelState::DynamicFactor(m) => {
                let m = (**m).clone();
                crate::model::check_cfg("dynamic_factor", m.cfg.validate())?;
                let s = m.cfg.shape();
                let estimated = m.cfg.params.is_none();
                let shaped = m.prm.shaped(&s)
                    && m.a.len() == s.m
                    && m.p.len() == s.m * s.m
                    && m.wt.len() == s.n
                    && (if estimated {
                        m.stats.shaped(&s)
                    } else {
                        m.stats == em::Stats::default() && m.start.is_none()
                    })
                    && m.start.as_ref().is_none_or(|b| {
                        b.rows.len() % (s.n + start::ROW_HEAD) == 0
                            && b.len(&s) <= m.cfg.buffer_rows()
                            && b.trial.shaped(&s)
                    })
                    && m.ring.is_some() == m.cfg.smooth_lag.is_some()
                    && m.ring
                        .as_ref()
                        .is_none_or(|r| r.shaped(&s) && Some(r.lag) == m.cfg.smooth_lag);
                if !shaped {
                    return Err(crate::model::damaged(
                        "dynamic_factor",
                        "its parameters, filter, statistics, buffer or smoother have the wrong \
                         shape",
                    ));
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "dynamic_factor",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        self.cfg.n_targets
    }

    fn n_features(&self) -> usize {
        0
    }

    fn n_outputs(&self) -> usize {
        self.n_out()
    }
}

#[cfg(test)]
mod bytes_tests {
    use super::*;

    /// The bytes are the fixed part and the rows the start still holds.
    #[test]
    fn the_bytes_grow_by_the_rows_the_start_holds() {
        let cfg = DynamicFactorCfg {
            n_targets: 3,
            factors: 1,
            factor_order: 1,
            fit_intercept: true,
            params: None,
            smooth_lag: None,
            decay: crate::Decay::Lam(1.0),
            min_weight: 0.0,
            max_state_bytes: None,
        };
        let fixed = cfg.fixed_bytes().expect("small");
        let mut m = DynamicFactor::new(cfg).unwrap();
        let test = 8 * (3 * 3 + 2);
        assert_eq!(m.state_bytes(), fixed + test);
        let y = [Some(1.0), Some(-1.0), Some(0.5)];
        crate::OnlineModel::step(&mut m, &[], &y, 1.0, 1.0);
        let held = m.start.as_ref().expect("starting").rows.len() as u64;
        assert!(held > 0);
        assert_eq!(m.state_bytes(), fixed + test + 8 * held);
    }
}
