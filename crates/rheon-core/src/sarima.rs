//! `Sarima`: ARIMA and seasonal ARIMA with exogenous regressors, each target
//! either filtered at given parameters by the exact Kalman filter of its
//! state-space form (a spec's `params`, statsmodels' fitted vector), or with
//! its parameters estimated from its own rows (the default; see "Estimated
//! parameters").
//!
//! # The model
//!
//! statsmodels' `SARIMAX` signs and orders, `order = (p, d, q)` and
//! `seasonal_order = (P, D, Q, s)`:
//!
//! ```text
//! w_t = (1 - B)^d (1 - B^s)^D y_t                      the differenced value
//! xw_t = (1 - B)^d (1 - B^s)^D x_t                     each regressor, likewise
//! phi(B) Phi(B^s) (w_t - xw_t' beta) = theta(B) Theta(B^s) e_t,   e_t ~ (0, sigma2)
//! phi(B)   = 1 - phi_1 B - ... - phi_p B^p      Phi(B^s)   = 1 - Phi_1 B^s - ... - Phi_P B^(sP)
//! theta(B) = 1 + theta_1 B + ... + theta_q B^q  Theta(B^s) = 1 + Theta_1 B^s + ... + Theta_Q B^(sQ)
//! ```
//!
//! `B` steps one **slot**: `spacing` clock units. ARMA is `d = D = 0` with
//! no season; ARIMA, no season. Each target is its own series with its own
//! parameters; the regressors, the row's features, are shared.
//!
//! # The recursion
//!
//! The differencing is statsmodels' simple differencing (`SARIMAX(...,
//! simple_differencing=True)`): `D` seasonal differences, then `d`
//! ordinary ones, over a ring of the last `d + sD` slots. The ARMA part is
//! in Harvey's state-space form with `r = max(p + sP, q + sQ + 1)` states
//! (`T`, `R`, `Z` in `poly::Ssm`), filtered by the conventional Kalman
//! filter from the stationary start, `a_1 = 0` and `P_1` solving `P = T P
//! T' + R sigma2 R'`. Per slot `t`, with `d_t = xw_t' beta`:
//!
//! ```text
//! ŵ_t = d_t + a_0                     out of sample: before y_t is read
//! ŷ_t = ŵ_t - L_t                     L_t: w_t's differencing with y_t at 0
//! F   = P_00,  v = w_t - ŵ_t          only where w_t is observed
//! a  <- a + P_.0 v / F,   P <- P - P_.0 P_0. / F
//! a  <- T a,              P <- T P T' + R sigma2 R',  made symmetric
//! ```
//!
//! `ŷ_t` is the row's `pred`. `w_t` is observed when the slot and every
//! slot its differencing reads were observed; otherwise the update is
//! skipped and the filter predicts through the slot, as `SARIMAX` does
//! with a `NaN`.
//!
//! # Rows, weights and the clock
//!
//! - A row with its target null keeps its slot and learns nothing: the
//!   slot is not observed, its features are kept, and its value in the
//!   ring is its own prediction `ŷ_t`, so the rows after it still predict
//!   and seasonal positions stay aligned (as `SARIMAX` predicts through an
//!   `endog` NaN with `exog` known), at given parameters and estimated
//!   ones alike.
//! - A row of weight 0 reaches `step` only from a caller outside the bank:
//!   the bank never steps one (it scores it by `predict` and it counts in
//!   no clock), so on a row clock such a row is no slot at all, and on a
//!   clock column the next row's step covers its slot as a skipped one.
//!   Stepped here, it keeps its slot and nothing of its own, its features
//!   included: with regressors its value in the ring is NaN, as a skipped
//!   slot's, and the rows whose differencing reads it report none.
//! - A row takes the slot `round(pos + d_clock / spacing)` after the last
//!   one, `pos` the last row's place against its slot, carried: a slot is
//!   a place on the clock's grid, so steps jittered by up to half a slot
//!   count one slot each and never drift. The slots between are
//!   unobserved, predicted through the same way; a skipped slot has no
//!   features, so with regressors its value is NaN, and the rows whose
//!   differencing reads it report none. A step that lands at or before the
//!   last row's slot takes the next slot and starts the grid at itself.
//! - A break ([`OnlineModel::clear_lags`]: a session change, a gap past
//!   `gap_cap`), or a step of more than [`MAX_GAP_SLOTS`] slots, says the
//!   rows on either side are not adjacent. What is indexed by slots back
//!   starts again: the differencing's ring empties, and at given parameters
//!   the filter returns to its stationary start. At estimated parameters
//!   the parameters are kept, since they describe the process and not the
//!   adjacency: a started target's recursion rings go back to zero, its
//!   pre-sample, and a target still buffering marks the break in its
//!   buffer, where the start's likelihood starts its rings again. The
//!   weights are kept.
//! - `n_eff` is the weight of every row before this one and before its own
//!   decay (decayed under a decay, below); each target's prediction is
//!   withheld until the weight of the rows that observed it reaches
//!   `min_weight`. With fixed parameters a row's weight enters these sums
//!   only: the filter conditions on an observed value whatever it weighs.
//!
//! # Estimated parameters
//!
//! With `estimate` set and no `params`, each target's parameters are
//! estimated from its own rows: its slots past the differencing's fill
//! are buffered until a start is fitted and accepted, then the buffer is
//! replayed at the fit and dropped, and each learned row steps the
//! parameters by recursive prediction error (the equations are in the
//! `est` module). A target reports nothing until its start is accepted,
//! and [`Sarima::wait`] names why: the differencing filling; Kish's count
//! of the buffer, `(sum w)^2 / sum w^2`, not past the structural minimum
//! (every parameter, `sigma2` among them); or a fit that
//! sits on a stationarity or invertibility bound, has not converged, or
//! has a standard error past `max_se` or a factor pair its rows do not
//! support; or, with its buffer at its share of `max_state_bytes`, a Kish's
//! count still not past the minimum. `min_weight` is checked on top of
//! that, against the target's own weight, as at given parameters. A break
//! keeps the parameters (above). The prediction is the
//! conditional recursion's, `ŵ_t = xw_t' beta - sum_i A_i z_{t-i} + sum_j
//! C_j e_{t-j}` with `z = w - xw' beta`, not the Kalman filter's: its state
//! is linear in the season where the filter's covariance is quadratic.
//!
//! Without a decay the estimate keeps every value it has learned: it has
//! no window and no bounded loss, and each row's Gauss-Newton step is the
//! quadratic model's. One wrong value after the start stays in it (measured
//! on a numpy port of this recursion): on an
//! ARMA(1,1) at `(0.5, 0.3)` started at row 243, one additive value at row
//! 1,000 of 30 innovation deviations moved the fit to `(0.18, 0.16)` within
//! two rows and it was back to `(0.49, 0.28)` by row 20,000; one of 100
//! turned `phi`'s sign for thousands of rows, and one of 1,000 left it near
//! `(-0.88, 0.88)` for good. Clean a series of such values before it
//! reaches the model. Under a decay it leaves at the decay's rate, as every
//! other row does.
//!
//! # A decay
//!
//! A decay (`half_life` or `lam`, on rows or on the clock; none by default)
//! weighs a row learned `a` clock units ago at `w f(a) = w 0.5^(a /
//! half_life)` (or `w lam^a`), the age summed over the rows' clock steps as
//! every model's is, so the estimate is that of the decayed conditional
//! likelihood, `sum_t w_t f(a_t) e_t^2`: it follows parameters that move,
//! where without one it settles on their average over the stream. Only
//! estimated parameters decay; at given ones nothing is estimated, and a
//! decay is refused. With `f_r` the factor of row `r`'s clock step, after
//! the row's prediction and `n_eff` are read:
//!
//! ```text
//! V <- f_r V,   then the step with a = w / (f_r V + w)     a started target
//! g <- g / f_r                    the forward scale, while a buffer holds an entry
//! buffer <- (w_t, w g, xw_t)      a slot buffered before the start
//! W_j <- f_r W_j + w,   n_eff <- f_r n_eff + w
//! ```
//!
//! The step is then Ljung and Söderström's recursive prediction error with
//! a forgetting factor (*Theory and Practice of Recursive Identification*,
//! 1983), in the parameters' own coordinates, `par = (beta, phi, theta,
//! Phi, Theta)`: with `gamma = w / V'`,
//!
//! ```text
//! R'      = R + gamma (psi psi' - R)
//! cand    = par + gamma R'^{-1} psi e,    par' = cand where it is inside the region, else par
//! sigma2' = sigma2 + gamma (e^2 - sigma2)
//! V2'     = f_r^2 V2 + w^2                the decayed sum of squared weights
//! m_j'    = m_j + gamma (xw_j - m_j),   s_j' = s_j + gamma (xw_j^2 - s_j)   each regressor's
//! ```
//!
//! exponentially weighted means, which forget the old rows at the decay's
//! rate. Under a half-life of `h` rows `V` settles near `h / ln 2` and the
//! gain near `ln 2 / h`, so the estimate tracks a change within a few
//! half-lives and carries the noise of about `2.885 h` rows (Kish's count of
//! the decayed weights, `(1 + lam) / (1 - lam)`). The region is where the
//! predictor is stable: every moving-average factor invertible (the filters
//! `1 / C(B)` the gradient and the residuals pass through diverge outside it,
//! whatever the settings) and every autoregressive one stationary where
//! `enforce_stationarity` is on. A step whose candidate leaves it is not
//! taken (`R` and `sigma2` still step): Ljung and Söderström's projection, a
//! condition on the step and not a count of rows. A regressor whose `psi`
//! is 0 with its row of `R` 0 off the diagonal (one that differences to 0
//! since the start, a constant under `d >= 1`) keeps its diagonal of `R` as
//! the start set it: it carries no evidence to forget.
//!
//! Both undecayed and decayed runs step in the parameters' own coordinates
//! (the `est` module): stepping in the unconstrained transform coordinates
//! near a bound suffers from small Jacobians where a modest move in the
//! parameter is the transform's whole range in its own coordinate (measured
//! on an AR(1) at 0.99 under a half-life of 250 rows, that form took `phi`
//! from 0.969 to -0.047 in one row, about twice a 10,000 rows, and without a
//! decay it overshot near-boundary roots by 5 standard errors). In the
//! parameters' own coordinates no coefficient overshoots the region (steps
//! leaving [`est::Shape::inside`] are not taken), and a pure autoregression
//! is recursive weighted least squares: the run matches exact weighted least
//! squares at every row. On accepted undecayed steps, any moving-average
//! (`q > 0`) or seasonal moving-average (`Q > 0`) block of `R` is rescaled by
//! the exact Levinson–Szegő Fisher-metric congruence so early near-boundary
//! MA starts cannot permanently over-damp the undecayed average.
//!
//! **The running gate.** Without a decay the evidence only grows, and the
//! start's gate, read once, stands. Under one it shrinks or moves: after a
//! gap the decay leaves the fit as it was (a pure decay moves neither `R`
//! nor Kish's count, so the first row after it is the fit before it), but
//! the rows after are fitted from a handful (measured under a half-life of
//! 250 rows, the first 20 rows after a gap of 12 half-lives had 66 times
//! the steady state's excess squared error on an AR(1), 55 times on an
//! ARMA(1,1)); a process that moves to where a factor pair cancels walks
//! the ridge where the pair's product is fixed; and a half-life near the
//! start's own margin sits on its cuts. So under a decay, before each
//! report (a step's and a read's alike), the start's gate is read again at
//! the run as it stands, with `n = V^2 / V2`, Kish's count of the decayed
//! weights, in the start's order:
//!
//! 1. `on_bound`: a moving-average factor, whatever its transform, or an
//!    autoregressive one whose transform is on, has a partial
//!    autocorrelation at least `1 - 1e-3` in size;
//! 2. `not_identified`: `R` is not positive definite, or a coefficient the
//!    prediction reads has a standard error past `max_se`: `sqrt(sigma2
//!    (R^-1)_ii / n)` for a polynomial's; for a regressor's, that of a move
//!    by its root mean square, less what a one-step prediction does not read
//!    of it, and for the level the regressors carry at their means, what the
//!    prediction reads of it (`est.rs`, "What a regressor is held for"), from
//!    the regressors' decayed means and mean squares;
//! 3. `not_identified`: a factor pair `b` (`phi_p` with `theta_q`, `Phi_P`
//!    with `Theta_Q`) has `n b' [(R^-1)_bb]^-1 b / sigma2` under 15.2, the
//!    start's first cut: the Wald form of the start's likelihood-ratio test
//!    against the pair removed, equal to it to second order, and the form
//!    one pass affords.
//!
//! Where one fails the target is withheld with that reason while its steps
//! go on. The start's check of a one-coefficient factor within two
//! standard errors of its bound is not read again: the start keeps it,
//! against an undecayed start's curvature understating the uncertainty
//! near the circle, but a run is held inside the region by the step's
//! projection, a fit held against the moving-average bound that way
//! predicts well even where the truth is on the bound, and the
//! autoregressive bound is no filter's. Measured (eight to sixteen seeds a cell): after a gap of 12
//! half-lives the rows it reports measure level with a restart's and there
//! are more of them; white noise reached from an ARMA(1,1) is withheld on
//! 99.6% of rows, every row of eleven identified specs passes the pair cut;
//! in the steady state the cuts are silent from about one step of
//! half-life above where the start itself opens on every seed, and they
//! flicker in the band where it opens on some: an ARMA(1,1) at `(0.5, 0.4)`
//! withholds 19% of rows at a half-life of 60 and none from 100; an AR(1) at
//! 0.99, once started, is withheld `on_bound` on 0.9%, 0.2%, 0.02% and 0%
//! of rows at 100, 250, 500 and 1,000 rows (16 seeds of 20,000 rows; at
//! 100 rows 5 of the 16 never start), where its coefficient reaches the
//! bound's margin.
//!
//! **After a change.** The recursion follows the decayed likelihood, which
//! leaves a regime at the decay's rate, and is not that likelihood's exact
//! maximum for some half-lives after an abrupt change: an ARMA(1,1) moved
//! from `(0.5, 0.4)` to `(-0.3, 0.6)` under a half-life of 300 rows had its
//! worst coefficient 0.5, 1.2, 1.4, 2.9 and 1.3 of the exact fit's standard
//! errors from it at 0.5, 1, 2, 4 and 8 half-lives after (0.6, 1.1, 3.5, 3.5
//! and 0.5 at 1,000 rows), while its predictions over one to two half-lives
//! after measured level with the exact fit refitted every 25 rows (an excess
//! squared error of 83.9 against 88.7 thousandths of the innovations'
//! variance). A path that crosses a ridge where a pair cancels (an AR(1)
//! fitted as an ARMA(1,1) whose `phi` changes sign) is 8 to 38 standard
//! errors from the exact fit at two half-lives and within 1.3 at eight. A
//! row of a high-variance regime carries more of the sums, so the fit leaves
//! such a regime more slowly than a quiet one: a shorter half-life is the
//! tool.
//!
//! The start is the maximum of the same decayed likelihood over the buffer:
//! each buffered slot's weight is its forward weight `w g` (forward decay:
//! Cormode, Shkapenyuk, Srivastava and Xu, ICDE 2009), whose ratios are the
//! decayed weights' ratios, and the fit, its gate and Kish's count read only
//! such ratios, so a row's decay is `O(targets)` rather than a pass over the
//! buffers. Each target holds its own scale `g`, 1 while its buffer is
//! empty, so a target's start is its own whatever the others are doing (one
//! scale for the model would let a target that goes back to its start beside
//! another still buffering start at another scale, which moves the start's
//! fit, a discrete outcome, in its last bits). On acceptance `V` is the
//! buffer's forward weight over `g` and `V2` its forward squared weight over
//! `g^2`, their decayed sums now; `par` is the fit and `R` the replay's
//! `sum w psi psi' / W`. Where `g` reaches `2^64`, every buffered weight and
//! `g` are scaled by the same power of two, which is exact; a weight that
//! would reach 0 stops at the least subnormal, so a slot about 1,075
//! half-lives old carries no evidence and stays a lag of the recursion.
//! Kish's count settles under a decay, so a start not accepted is tried
//! again also once half the buffer's entries are new since the last try, as
//! at the buffer's cap: the tries cost a bounded multiple of the rows.
//!
//! A break keeps `V`, `V2`, `R` and the parameters (they describe the
//! process); the decay runs on across it by the clock's step. A started target goes
//! back to its start where its decayed weight no longer determines the step:
//! where `V' = f_r V + w < n w`, `n` the parameters stepped (the gain past
//! `1 / n`), `R`, a weighted mean of `psi psi'`, holds fewer rows' worth of
//! evidence than it has directions, and its inverse would step the
//! parameters by the newest rows' noise. The row is reported from the run
//! (the running gate read first), then buffered as the new start's first.
//! This meets a long gap (many half-lives) and a row far heavier than the
//! rest; without a decay `V` only grows and it is never met. It is never met
//! for one parameter (an AR(1), an MA(1)): there the running gate is what
//! withholds the rows after a gap. A factor of exactly 0 (a step past about
//! 1,075 half-lives) leaves no weight of any row: every target goes back to
//! its start before the row is reported.
//!
//! **Math library.** The factor is the `libm` crate's `exp2` and `pow`
//! ([`crate::Decay::portable_factor`]), not the platform's: a weight decides
//! a discrete outcome (the start's fit, which its stopping comparisons and
//! its gate choose), and the factor's rounding accumulates with the rows
//! in `V`, `W` and `g`.
//!
//! # The state
//!
//! Per target, the ring (`d + sD` values and flags), `a` (`r`) and `P`'s
//! upper triangle (`r (r + 1) / 2`; it is symmetric after every step); the
//! regressors' rings, `d + sD` each. A row steps `P` in full in a working
//! matrix of `r^2` doubles that every target shares and the state does not
//! hold. Bounded by the orders,
//! never by the stream: [`Sarima::state_bytes`], capped by
//! `max_state_bytes` when the model is built.
//!
//! Where the parameters are estimated there is no filter. Per target, the
//! ring, and the run: `9 (n + 2 + n^2 + L (6 + 2k))` bytes for
//! `n = k + p + q + P + Q` parameters and rings of
//! `L = max(p + sP, q + sQ, 1)` lags (at `(1,1,1)(1,1,1,s)` without
//! regressors, `9 (22 + 6 (s + 1))`: 1,548 bytes at `s = 24`, 9,324 at
//! `s = 168`); and until its start is accepted its buffer, `9 (2 + k)`
//! bytes an entry (a slot, a run of skipped slots, or a break), each
//! target's at most its share of what `max_state_bytes` leaves beside the
//! rest ([`SarimaCfg::buffer_slots`]): past it the oldest entries are
//! dropped, so the state never passes the cap and no run is stopped.
//! Under a decay, the decay in the settings (written only when it decays:
//! 25 bytes for a half-life); per target, its forward scale `g`, written
//! only while it is not 1, which is only while the target buffers (17
//! bytes), and once started the run's `V2` (12 bytes) and each regressor's
//! decayed mean and mean square (`4 + 18 k` bytes, written for `k > 0`).
//! The bound counts 32 for the settings and `36 + 18 k` a target. Measured
//! on a saved ARMA(1,1) bank, 4,207 bytes buffering and 2,619 started
//! without a decay, 4,257 and 2,664 with a half-life of 200 (the bank's
//! spec writes its `half_life` too).

mod est;
mod poly;
mod series;
mod transform;

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::Decay;
use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::tdigest_model::FORWARD_CEILING;

#[cfg(test)]
thread_local! {
    /// A test's ceiling in place of [`FORWARD_CEILING`], to run a stream
    /// with no rescaling beside the same stream rescaled.
    static TEST_CEILING: std::cell::Cell<f64> = const { std::cell::Cell::new(FORWARD_CEILING) };
}

/// The forward scale's ceiling: [`FORWARD_CEILING`], or a test's own.
fn forward_ceiling() -> f64 {
    #[cfg(test)]
    {
        TEST_CEILING.with(|c| c.get())
    }
    #[cfg(not(test))]
    {
        FORWARD_CEILING
    }
}
pub use est::SarimaWait;
use poly::Ssm;
use series::{Diff, Series, Work};

/// A clock step past this many slots starts each series again rather than
/// predicting through every slot between, whose cost is one covariance
/// step (`O(r^2)`) a slot.
pub const MAX_GAP_SLOTS: usize = 4096;

/// The most slots a buffer's run of skipped slots counts: the run is held
/// as `-n` in a double, which counts each slot exactly up to `2^53`, where
/// subtracting 1 no longer moves it. A saved run past it is no count a
/// stream wrote (a crafted `-1e30` walked `0..usize::MAX` slots at the
/// next try; review 2026-12-05, IMP-12).
const RUN_SLOTS: f64 = 9_007_199_254_740_992.0;

/// One target's parameters, in statsmodels' `SARIMAX` order and signs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SarimaParams {
    /// `beta`, one per feature.
    pub exog: Vec<f64>,
    /// `phi_1, ..., phi_p`.
    pub ar: Vec<f64>,
    /// `theta_1, ..., theta_q`.
    pub ma: Vec<f64>,
    /// `Phi_1, ..., Phi_P`.
    pub seasonal_ar: Vec<f64>,
    /// `Theta_1, ..., Theta_Q`.
    pub seasonal_ma: Vec<f64>,
    /// The innovations' variance.
    pub sigma2: f64,
}

impl SarimaParams {
    /// From statsmodels' flat vector, `SARIMAX(...).param_names`' order:
    /// the regressors' coefficients, `ar`, `ma`, `ar.S`, `ma.S`, `sigma2`.
    /// `None` when its length is not the orders'.
    pub fn from_flat(
        flat: &[f64],
        n_features: usize,
        order: [usize; 3],
        seasonal_order: [usize; 4],
    ) -> Option<Self> {
        let [p, _, q] = order;
        let [sp, _, sq, _] = seasonal_order;
        let lens = [n_features, p, q, sp, sq];
        if flat.len() != lens.iter().sum::<usize>() + 1 {
            return None;
        }
        let mut at = 0;
        let mut take = |n: usize| {
            let v = flat[at..at + n].to_vec();
            at += n;
            v
        };
        Some(Self {
            exog: take(lens[0]),
            ar: take(lens[1]),
            ma: take(lens[2]),
            seasonal_ar: take(lens[3]),
            seasonal_ma: take(lens[4]),
            sigma2: flat[flat.len() - 1],
        })
    }

    fn all(&self) -> impl Iterator<Item = &f64> {
        self.exog
            .iter()
            .chain(&self.ar)
            .chain(&self.ma)
            .chain(&self.seasonal_ar)
            .chain(&self.seasonal_ma)
            .chain(std::iter::once(&self.sigma2))
    }
}

/// The settings of a [`Sarima`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SarimaCfg {
    /// The series, one per target.
    pub n_targets: usize,
    /// Exogenous regressors, the row's features, shared by every target.
    pub n_features: usize,
    /// `(p, d, q)`.
    pub order: [usize; 3],
    /// `(P, D, Q, s)`; `s` is read only where `P`, `D` or `Q` is above 0.
    pub seasonal_order: [usize; 4],
    /// Each target's parameters.
    pub params: Vec<SarimaParams>,
    /// Clock units a slot: `B` steps this much of the clock.
    pub spacing: f64,
    /// A target's prediction is withheld until the weight of the rows that
    /// observed it reaches this.
    pub min_weight: f64,
    /// The bytes a group's state may hold; `None` is
    /// [`crate::DEFAULT_STATE_BYTES`].
    #[serde(default)]
    pub max_state_bytes: Option<u64>,
    /// Estimate each target's parameters (`params` then empty), rather
    /// than filter at given ones.
    #[serde(default)]
    pub estimate: Option<SarimaEstimate>,
    /// The decay of the estimate, on the model's clock (see "A decay" in
    /// the module docs): `Halflife(inf)`, none, by default, written only
    /// when another. Only estimated parameters decay.
    #[serde(default = "no_decay", skip_serializing_if = "is_no_decay")]
    pub decay: Decay,
}

/// No decay: a `half_life` of `inf`, the default.
fn no_decay() -> Decay {
    Decay::Halflife(f64::INFINITY)
}

fn is_no_decay(d: &Decay) -> bool {
    matches!(d, Decay::Halflife(h) if *h == f64::INFINITY)
}

/// How the parameters are estimated: whether the autoregressive factors
/// are held stationary and the moving-average ones invertible, through
/// `SARIMAX`'s transforms (`enforce_stationarity`,
/// `enforce_invertibility`, both on by default there and here), and the
/// largest standard error a start is accepted with (`max_se`). With
/// `enforce_invertibility` off a start whose moving-average part is not
/// invertible is still withheld on the bound: the prediction filters by
/// `1 / C(B)`, which outside the region grows without bound.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SarimaEstimate {
    pub enforce_stationarity: bool,
    pub enforce_invertibility: bool,
    /// The start's fit is accepted only with every standard error at most
    /// this, each in units free of the target's: an ARMA coefficient's as
    /// it is (the coefficients are unit-free); a feature's coefficient's in
    /// innovations, as the error of a move of the feature by its root mean
    /// square, less the part a one-step prediction does not read (the
    /// level's own error, and past `1 / sqrt(n)` what the feature's own rows
    /// leave); and the level's at the features' means, as a one-step
    /// prediction reads it, `|A(1) / C(1)|` of it. What is promised is one
    /// slot ahead: across a gap a prediction reads more of the level. With a
    /// constant feature, or one that changes slowly, no start passes under
    /// `1 / max_se^2` rows by Kish's count. `sigma2`'s is not read. The regressors' check is a
    /// rule of its own: identical or near-collinear regressors leave the
    /// polynomials identified, so they pass the ARMA check, while the split
    /// of their effect between them is not, and a start read from such a
    /// split steps from an arbitrary point on a flat ridge. Measured with
    /// two regressors correlated 0.99995, the polynomial's standard error
    /// was 0.044 and `sigma2`'s relative one 0.083 at 365 rows, the
    /// regressors' standardized ones 3.7 there and 2.1 at 1,233, so the
    /// start was withheld; a pair correlated 0.5 was accepted at 366 rows.
    /// Default [`SarimaEstimate::MAX_SE`], 0.1; finite and above 0.
    /// Smaller waits longer for a better start. Always written to a state,
    /// so a waiting start continues at the gate it was saved with whatever
    /// a later build's default is.
    #[serde(default = "SarimaEstimate::default_max_se")]
    pub max_se: f64,
}

impl SarimaEstimate {
    /// `max_se`'s default. It decides how good a start the recursion
    /// steps from, and so where it ends: measured over five specs and
    /// eight seeds each, 10,000 rows, at 0.1 every start's worst
    /// coefficient ends within 0.4 of its standard errors of `SARIMAX`'s
    /// batch fit of the same rows; at 0.15 and 0.2 a spec whose seasonal
    /// factors nearly cancel ends 4.5 and 8.2 off (the table is at
    /// `est::MAX_SE`'s measurement).
    pub const MAX_SE: f64 = est::MAX_SE;

    fn default_max_se() -> f64 {
        Self::MAX_SE
    }
}

impl Default for SarimaEstimate {
    fn default() -> Self {
        Self {
            enforce_stationarity: true,
            enforce_invertibility: true,
            max_se: Self::MAX_SE,
        }
    }
}

impl SarimaCfg {
    /// The estimator's layout of the parameters; `None` at given ones.
    fn shape(&self) -> Option<est::Shape> {
        let e = self.estimate?;
        let [p, _, q] = self.order;
        let [sp, _, sq, _] = self.seasonal_order;
        Some(est::Shape {
            k: self.n_features,
            p,
            q,
            sp,
            sq,
            s: self.s(),
            stationary: e.enforce_stationarity,
            invertible: e.enforce_invertibility,
        })
    }

    /// The structural minimum Kish's count must pass before a start is
    /// fitted: every parameter estimated, `sigma2` with them. The buffer's
    /// slots are past the differencing's fill already, so its `d + sD` are
    /// not counted again.
    pub fn structural_minimum(&self) -> f64 {
        let [p, _, q] = self.order;
        let [sp, _, sq, _] = self.seasonal_order;
        (self.n_features + p + q + sp + sq + 1) as f64
    }

    fn seasonal(&self) -> bool {
        let [sp, sd, sq, _] = self.seasonal_order;
        sp + sd + sq > 0
    }

    /// The season, 0 without one.
    fn s(&self) -> usize {
        if self.seasonal() {
            self.seasonal_order[3]
        } else {
            0
        }
    }

    fn diff(&self) -> Diff {
        Diff {
            d: self.order[1],
            big_d: self.seasonal_order[1],
            s: self.s(),
        }
    }

    /// The slots the differencing reads before the current one, `d + sD`.
    pub fn depth(&self) -> u64 {
        let s = self.s() as u64;
        (self.order[1] as u64).saturating_add((self.seasonal_order[1] as u64).saturating_mul(s))
    }

    /// The filter's states, `max(p + sP, q + sQ + 1)`.
    pub fn states(&self) -> u64 {
        let s = self.s() as u64;
        let [p, _, q] = self.order.map(|v| v as u64);
        let [sp, _, sq, _] = self.seasonal_order.map(|v| v as u64);
        let ar = p.saturating_add(s.saturating_mul(sp));
        let ma = q.saturating_add(s.saturating_mul(sq));
        ar.max(ma.saturating_add(1))
    }

    /// The cap on the state's bytes.
    pub fn cap(&self) -> u64 {
        self.max_state_bytes
            .unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES)
    }

    /// The entries each target's buffer may hold: its share of what the cap
    /// leaves beside the state's fixed part, [`Sarima::buffer_bytes`] an
    /// entry. Past it the oldest are dropped.
    pub fn buffer_slots(&self) -> usize {
        let room = self.cap().saturating_sub(Sarima::state_bytes(self));
        let per = Sarima::buffer_bytes(self).saturating_mul(self.n_targets.max(1) as u64);
        usize::try_from(room / per.max(1)).unwrap_or(usize::MAX)
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        no.take(self.decay.check().map_err(|e| format!("sarima: {e}")));
        if self.decay.decays() && self.estimate.is_none() {
            no.refuse(
                "sarima: a decay forgets the rows the parameters are estimated from, but params \
                 gives them, so nothing is estimated and nothing forgets. Leave out half_life \
                 and lam, or leave out params.",
            );
        }
        if self.n_targets == 0 {
            no.refuse(
                "sarima: the model needs at least one target, the series it filters, but it \
                 has none. Name at least one column in targets.",
            );
        }
        if self.estimate.is_some() && !self.params.is_empty() {
            no.refuse(format!(
                "sarima: params must be empty when the parameters are estimated, but it gives \
                 {} sets. Give no params, or switch estimation off to filter at them.",
                self.params.len()
            ));
        }
        if self.estimate.is_none() && self.params.len() != self.n_targets {
            no.refuse(format!(
                "sarima: params must give one set of parameters a target, {}, but it gives {}. \
                 Give one set for each target.",
                self.n_targets,
                self.params.len()
            ));
        }
        let [p, d, q] = self.order;
        let [sp, sd, sq, s] = self.seasonal_order;
        let est_bytes = {
            let b = Sarima::state_bytes(self);
            (b < u64::MAX).then_some(b)
        };
        for (name, v) in [
            ("p", p),
            ("d", d),
            ("q", q),
            ("P", sp),
            ("D", sd),
            ("Q", sq),
            ("s", s),
        ] {
            no.take(
                crate::check_lag_ceiling_bytes(name, v, self.max_state_bytes, est_bytes)
                    .map_err(|e| format!("sarima: {e}")),
            );
        }
        if self.seasonal() && s < 2 {
            no.refuse(format!(
                "sarima: a seasonal order needs a season s of at least 2 slots, but s is {s}. \
                 Set s to the slots in a season, or the seasonal orders P, D and Q to 0."
            ));
        }
        if !(self.spacing.is_finite() && self.spacing > 0.0) {
            no.refuse(format!(
                "sarima: spacing must be finite and above 0, but it is {}. Set spacing to the \
                 clock units between two slots, 1 on a clock that counts rows.",
                self.spacing
            ));
        }
        if let Some(e) = self.estimate
            && !(e.max_se.is_finite() && e.max_se > 0.0)
        {
            no.refuse(format!(
                "sarima: max_se must be finite and above 0, but it is {}. Set it to the \
                 largest standard error a start is accepted with, 0.1 by default.",
                e.max_se
            ));
        }
        no.take(crate::model::check_min_weight("sarima", self.min_weight));
        no.take(crate::clock_span::check_max_state_bytes(
            "sarima",
            self.max_state_bytes,
        ));
        no.stop_here()?;
        for (j, prm) in self.params.iter().enumerate() {
            let want = [self.n_features, p, q, sp, sq];
            let got = [
                prm.exog.len(),
                prm.ar.len(),
                prm.ma.len(),
                prm.seasonal_ar.len(),
                prm.seasonal_ma.len(),
            ];
            if want != got {
                no.refuse(format!(
                    "sarima: target {j}'s parameters must hold {} feature, {p} ar, {q} ma, \
                     {sp} seasonal ar and {sq} seasonal ma coefficients, but they hold {}, \
                     {}, {}, {} and {}. Give one coefficient a lag of each polynomial and one \
                     a feature.",
                    self.n_features, got[0], got[1], got[2], got[3], got[4]
                ));
                continue;
            }
            if !prm.all().all(|v| v.is_finite()) {
                no.refuse(format!(
                    "sarima: target {j}'s parameters must be finite numbers, but one is not. \
                     Give finite values."
                ));
                continue;
            }
            if prm.sigma2 <= 0.0 {
                no.refuse(format!(
                    "sarima: target {j}'s sigma2 must be above 0, but it is {}. Give the \
                     innovations' variance.",
                    prm.sigma2
                ));
            }
            if !poly::stationary(&prm.ar) {
                no.refuse(format!(
                    "sarima: target {j}'s ar coefficients {:?} are not stationary: their \
                     polynomial 1 - phi_1 B - ... has a root on or inside the unit circle, so \
                     the series has no stationary start to filter from. Give stationary \
                     coefficients, or difference the series with d.",
                    prm.ar
                ));
            }
            if !poly::stationary(&prm.seasonal_ar) {
                no.refuse(format!(
                    "sarima: target {j}'s seasonal ar coefficients {:?} are not stationary: \
                     their seasonal autoregressive polynomial has a root on or inside the unit \
                     circle, so the series has no stationary start to filter from. Give \
                     stationary coefficients, or difference the series with D.",
                    prm.seasonal_ar
                ));
            }
        }
        no.stop_here()?;
        let bytes = Sarima::state_bytes(self);
        if bytes > self.cap() {
            let what = if self.estimate.is_some() {
                format!(
                    "the estimator's rings of {} lags",
                    self.shape().map_or(0, |s| s.lags())
                )
            } else {
                format!("{} states", self.states())
            };
            no.refuse(format!(
                "sarima: the state of {} targets with {what} and {} slots of differencing \
                 would hold {bytes} bytes, past {}. Use a shorter season or \
                 lower orders, or raise max_state_bytes.",
                self.n_targets,
                self.depth(),
                crate::cap_words::cap_of(self.cap())
            ));
        } else if self.estimate.is_some()
            && (self.buffer_slots() as f64) <= self.structural_minimum()
        {
            // Kish's count of a buffer is at most its slots: one this short
            // could never pass the structural minimum, so no start would
            // ever be tried.
            no.refuse(format!(
                "sarima: {} leaves room for {} buffered slots a target, \
                 and a start of these orders needs more than {} observed slots before it is \
                 tried. Raise max_state_bytes, or use fewer targets or lower orders.",
                crate::cap_words::cap_of(self.cap()),
                self.buffer_slots(),
                self.structural_minimum()
            ));
        }
        no.finish()
    }

    /// Each target's state-space matrices.
    fn ssms(&self) -> Vec<Ssm> {
        let s = self.s();
        self.params
            .iter()
            .map(|p| Ssm::new(&p.ar, &p.ma, &p.seasonal_ar, &p.seasonal_ma, s, p.sigma2))
            .collect()
    }
}

/// A row's working values, rebuilt each slot: not state, so a clone
/// starts empty and two are always equal.
#[derive(Debug, Default)]
struct Scratch(Vec<f64>);

impl Clone for Scratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for Scratch {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// ARIMA and SARIMA(X), per target, at given or estimated parameters; see
/// the module docs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sarima {
    cfg: SarimaCfg,
    /// One per target.
    series: Vec<Series>,
    /// Per regressor, its last `d + sD` slots, oldest first (NaN for a
    /// slot the clock skipped).
    xs: Vec<VecDeque<f64>>,
    /// The weight of every row before the next (hard rule 8).
    n_eff: f64,
    /// Each target's estimator, where the parameters are estimated; empty
    /// at given ones.
    #[serde(default)]
    est: Vec<est::Est>,
    /// Where the last row sits against the slot it took, in slots: a row
    /// takes slot `round(pos + d_clock / spacing)` after it, and the
    /// remainder is carried, so a slot is a place on the clock's grid and a
    /// jittered clock does not drift a slot at a time.
    #[serde(default)]
    pos: f64,
    /// Each target's state-space matrices, from `cfg`: not state.
    #[serde(skip)]
    ssm: Vec<Ssm>,
    /// Each target's stationary covariance, a function of the settings
    /// alone, solved once and kept for every restart: not state.
    #[serde(skip)]
    p0: Vec<Vec<f64>>,
    /// The slot's differenced regressors, kept so a row allocates
    /// nothing: not state.
    #[serde(skip)]
    xw: Scratch,
    #[serde(skip)]
    work: Work,
    /// A started estimator's working space for a slot: not state.
    #[serde(skip)]
    est_work: est::Work,
}

impl Sarima {
    pub fn new(cfg: SarimaCfg) -> Result<Self, String> {
        cfg.validate()?;
        let ssm = cfg.ssms();
        let depth = cfg.depth() as usize;
        let mut series = Vec::with_capacity(cfg.n_targets);
        let est = if cfg.estimate.is_some() {
            series.extend((0..cfg.n_targets).map(|_| Series::new(depth, 0, &[])));
            (0..cfg.n_targets).map(|_| est::Est::new()).collect()
        } else {
            Vec::new()
        };
        let mut p0s = Vec::with_capacity(ssm.len());
        for (j, m) in ssm.iter().enumerate() {
            let p0 = m.stationary_cov().ok_or_else(|| {
                format!(
                    "sarima: target {j}'s state has no stationary covariance that the doubling \
                     reached; its ar coefficients are too close to a unit root. Give \
                     coefficients further inside the stationary region."
                )
            })?;
            series.push(Series::new(depth, m.r(), &p0));
            p0s.push(p0);
        }
        Ok(Self {
            xs: (0..cfg.n_features)
                .map(|_| VecDeque::with_capacity(depth))
                .collect(),
            series,
            n_eff: 0.0,
            est,
            pos: 0.0,
            p0: p0s,
            xw: Scratch(Vec::with_capacity(cfg.n_features)),
            work: Work::default(),
            est_work: est::Work::default(),
            ssm,
            cfg,
        })
    }

    pub fn cfg(&self) -> &SarimaCfg {
        &self.cfg
    }

    /// The decay of the estimate, on the model's clock.
    pub fn decay(&self) -> Decay {
        self.cfg.decay
    }

    /// The row's decay factor for a clock step of `d_clock`, 1 without a
    /// decay or a step. The `libm` crate's, not the platform's: a weight
    /// decides a discrete outcome (the start's fit and its gate) and the
    /// factor accumulates with the rows (the module docs).
    fn factor(&self, d_clock: f64) -> f64 {
        if self.cfg.decay.decays() && d_clock > 0.0 {
            self.cfg.decay.portable_factor(d_clock)
        } else {
            1.0
        }
    }

    /// The row's decay by `f`, before anything is learned from it: each
    /// target's ([`est::Est::decay`]), its started run's weights and its
    /// buffer's forward scale. A factor of exactly 0 leaves no weight of any
    /// row: every target goes back to its start.
    fn decay_by(&mut self, f: f64) {
        for e in &mut self.est {
            e.decay(f);
        }
    }

    /// The weight of every row before the next (hard rule 8).
    pub fn n_eff(&self) -> f64 {
        self.n_eff
    }

    /// The bytes the state holds at most, by its settings, as msgpack
    /// writes it (9 bytes a double): per target `9 (r (r + 1) / 2 + r +
    /// depth) + depth` for `P`'s triangle, `a`, the ring and its flags,
    /// and its parameters; `9 depth` a regressor; and the names and
    /// settings around them.
    ///
    /// Where the parameters are estimated there is no filter (`r` is 0 and
    /// no parameters are given); a target holds instead its run,
    /// `9 (n + 2 + n^2 + L (6 + 2k))` for `n` parameters stepped and rings
    /// of `L = max(p + sP, q + sQ, 1)` lags, and its buffer until the start
    /// is accepted, [`Self::buffer_bytes`] a slot, which is checked as it
    /// grows ([`Self::bytes`]).
    pub fn state_bytes(cfg: &SarimaCfg) -> u64 {
        let estimated = cfg.shape();
        let (r, depth) = match estimated {
            Some(_) => (0, cfg.depth()),
            None => (cfg.states(), cfg.depth()),
        };
        let [p, _, q] = cfg.order.map(|v| v as u64);
        let [sp, _, sq, _] = cfg.seasonal_order.map(|v| v as u64);
        let k = cfg.n_features as u64;
        let params = match estimated {
            Some(shape) => (est::Run::len(&shape) as u64).saturating_mul(9) + 160,
            None => 9 * (k + p + q + sp + sq + 1) + 96,
        };
        let per = r
            .saturating_mul(r.saturating_add(1))
            .saturating_div(2)
            .saturating_add(r)
            .saturating_add(depth)
            .saturating_mul(9)
            .saturating_add(depth)
            .saturating_add(params)
            .saturating_add(64);
        // Under a decay, the decay in the settings (25 bytes for a
        // half-life), and per target its forward scale while it buffers (17)
        // or its run's `V2` (12) and its regressors' decayed means and mean
        // squares (`6 + 18 k`); each written only when set, so an undecayed
        // state's bound does not move.
        let (decay, per_decay) = if cfg.decay.decays() {
            (32, 36u64.saturating_add(k.saturating_mul(18)))
        } else {
            (0, 0)
        };
        per.saturating_add(per_decay)
            .saturating_mul(cfg.n_targets as u64)
            .saturating_add(depth.saturating_mul(9).saturating_add(8).saturating_mul(k))
            .saturating_add(320 + decay)
    }

    /// The bytes one buffered slot adds to a target's state: its
    /// differenced value, its weight and its `k` differenced regressors.
    pub fn buffer_bytes(cfg: &SarimaCfg) -> u64 {
        9 * (2 + cfg.n_features as u64)
    }

    /// The bytes the state holds as it stands: [`Self::state_bytes`] and
    /// each target's buffer.
    pub fn bytes(&self) -> u64 {
        let slots: usize = self.est.iter().map(|e| e.buf.w.len()).sum();
        Self::state_bytes(&self.cfg)
            .saturating_add((slots as u64).saturating_mul(Self::buffer_bytes(&self.cfg)))
    }

    /// Why target `j` reports nothing, where its parameters are estimated
    /// and its start has not been accepted; `None` once it has, and at
    /// given parameters.
    pub fn wait(&self, j: usize) -> Option<SarimaWait> {
        let e = self.est.get(j)?;
        if e.run.is_some() {
            return None;
        }
        Some(match e.wait {
            SarimaWait::Buffering if e.buf.len() >= self.cfg.buffer_slots() => SarimaWait::AtCap,
            w => w,
        })
    }

    /// Target `j`'s parameters as they stand: the given ones, or the
    /// estimator's once its start is accepted (`None` before).
    pub fn params(&self, j: usize) -> Option<SarimaParams> {
        let Some(shape) = self.cfg.shape() else {
            return self.cfg.params.get(j).cloned();
        };
        let run = self.est.get(j)?.run.as_ref()?;
        let par = run.params();
        let flat: Vec<f64> = par.iter().copied().chain([run.sigma2]).collect();
        SarimaParams::from_flat(&flat, shape.k, self.cfg.order, self.cfg.seasonal_order)
    }

    /// Each target's parameters in statsmodels' order, `beta`, `phi`,
    /// `theta`, `Phi`, `Theta`, `sigma2`: the given ones, or the
    /// estimator's; NaN where a target's start is not accepted yet.
    pub fn coefficients(&self) -> Vec<Vec<f64>> {
        let [p, _, q] = self.cfg.order;
        let [sp, _, sq, _] = self.cfg.seasonal_order;
        let n = self.cfg.n_features + p + q + sp + sq + 1;
        (0..self.cfg.n_targets)
            .map(|j| match self.params(j) {
                Some(prm) => prm.all().copied().collect(),
                None => vec![f64::NAN; n],
            })
            .collect()
    }

    /// Whether some target's start is still filling its differencing or
    /// buffering below the structural minimum.
    pub fn starting(&self) -> bool {
        (0..self.est.len()).any(|j| {
            matches!(
                self.wait(j),
                Some(SarimaWait::Filling | SarimaWait::Buffering)
            )
        })
    }

    /// The first condition a target's start was fitted and withheld for, or
    /// a buffer at its cap below the structural minimum, in the order the
    /// targets are given; `None` where no target's start waits so.
    pub fn held(&self) -> Option<SarimaWait> {
        (0..self.est.len()).find_map(|j| {
            self.wait(j).filter(|w| {
                matches!(
                    w,
                    SarimaWait::NotConverged
                        | SarimaWait::OnBound
                        | SarimaWait::NotIdentified
                        | SarimaWait::AtCap
                )
            })
        })
    }

    /// Kish's count of target `j`'s buffer, where it is buffering.
    pub fn buffered_kish(&self, j: usize) -> Option<f64> {
        let e = self.est.get(j)?;
        e.run.is_none().then(|| e.kish())
    }

    /// The slots a clock step of `d_clock` leaves unobserved before the
    /// row's own: `round(pos + d_clock / spacing) - 1` with the last row's
    /// place `pos` carried, so every row is within half a slot of its place
    /// on the grid and the count never drifts; none for a step that lands
    /// at or before the last row's slot (the first row's, or a row on the
    /// slot of the one before), which takes the next slot and starts the
    /// grid again at itself. `None` past [`MAX_GAP_SLOTS`], where `pos`
    /// starts again too (the step is a break).
    fn missing_slots(&mut self, d_clock: f64) -> Option<usize> {
        let at = self.pos + d_clock / self.cfg.spacing;
        let n = at.round();
        if n.is_nan() || n < 1.0 {
            self.pos = 0.0;
            return Some(0);
        }
        if n - 1.0 > MAX_GAP_SLOTS as f64 {
            self.pos = 0.0;
            return None;
        }
        self.pos = at - n;
        Some(n as usize - 1)
    }

    /// A break: every series and every regressor's ring back to the start;
    /// with `cov`, each covariance to its stationary start too. At
    /// estimated parameters the parameters are kept (they describe the
    /// process, not the adjacency) and only what is indexed by slots back
    /// starts again: the differencing's ring, and the recursion's rings,
    /// which go back to zero, the pre-sample the conditional recursion
    /// starts from; a target still buffering marks the break in its buffer.
    fn restart(&mut self, cov: bool) {
        for ring in &mut self.xs {
            ring.clear();
        }
        self.pos = 0.0;
        for (series, p0) in self.series.iter_mut().zip(&self.p0) {
            series.restart(cov.then_some(&p0[..]));
        }
        if let Some(shape) = self.cfg.shape() {
            for (series, e) in self.series.iter_mut().zip(&mut self.est) {
                series.restart(None);
                e.brk(&shape);
            }
        }
    }

    /// One slot of target `j` where the parameters are estimated: its
    /// prediction `ŷ_t`, then the slot buffered or stepped, and under a
    /// decay the running gate's reading before it ([`est::Run::gate`]):
    /// where it fails, the condition, and the prediction is withheld while
    /// the step goes on. `y` is the slot's value where observed with a
    /// weight above 0, `xw` the slot's differenced regressors where known,
    /// `keep` whether the state keeps them (not for a row of weight 0, which
    /// keeps nothing of its own), `fill` whether a slot not observed keeps
    /// its prediction in the ring.
    fn est_slot(
        &mut self,
        j: usize,
        y: Option<f64>,
        weight: f64,
        xw: Option<&[f64]>,
        keep: bool,
        fill: bool,
    ) -> (f64, Option<SarimaWait>) {
        let kept_xw = xw.filter(|_| keep);
        let Some(shape) = self.cfg.shape() else {
            return (f64::NAN, None);
        };
        let diff = self.cfg.diff();
        let depth = diff.depth();
        let floor = self.cfg.structural_minimum();
        let bound = self.cfg.estimate.map_or(est::MAX_SE, |e| e.max_se);
        let series = &mut self.series[j];
        if series.ys.len() < depth {
            series.push(y.unwrap_or(f64::NAN), y.is_some(), depth);
            return (f64::NAN, None);
        }
        let lpart = diff.of(&series.ys, 0.0, &mut self.work);
        let w = y.and_then(|v| {
            let w = diff.of_seen(&series.ys, &series.seen, v, &mut self.work);
            (!w.is_nan()).then_some(w)
        });
        let decays = self.cfg.decay.decays();
        // The start's gate, built where a target buffers: its `cap` is
        // arithmetic over the settings (`buffer_slots`), which a stepped run
        // never reads, so a row does not pay for it.
        let at = |cfg: &SarimaCfg| est::Gate {
            floor,
            bound,
            cap: cfg.buffer_slots(),
            decays,
        };
        // A run whose moving-average part is not invertible, with the
        // transform off, holds no fit: its target goes back to its start,
        // and this slot is the new start's first, withheld (PLAN 787). Only
        // a state saved before the step was projected can hold one.
        if self.est[j]
            .run
            .as_ref()
            .is_some_and(|run| run.outside(&shape, &mut self.est_work))
        {
            self.est[j].forget();
        }
        // Under a decay, the start's gate read at the run as it stands,
        // before the slot is reported.
        let gated = match self.est[j].run.as_ref() {
            Some(run) if decays => run.gate(&shape, bound, &mut self.est_work),
            _ => None,
        };
        // Under a decay, a run whose weight no longer determines its step
        // reports the slot and goes back to its start, the slot its first.
        if decays
            && w.is_some()
            && weight > 0.0
            && self.est[j]
                .run
                .as_ref()
                .is_some_and(|run| run.restarts(shape.n(), weight))
        {
            let y_hat = match self.est[j].run.as_mut() {
                Some(run) => run.slot(&shape, None, 0.0, xw, None, &mut self.est_work),
                None => f64::NAN,
            };
            self.est[j].forget();
            self.est[j].buffer(&shape, w, weight, kept_xw, &at(&self.cfg));
            self.series[j].push(y.unwrap_or(f64::NAN), y.is_some(), depth);
            return (y_hat - lpart, gated);
        }
        let y_hat = match self.est[j].run.as_mut() {
            Some(run) => run.slot(&shape, w, weight, xw, kept_xw, &mut self.est_work) - lpart,
            None => {
                self.est[j].buffer(&shape, w, weight, kept_xw, &at(&self.cfg));
                f64::NAN
            }
        };
        let kept = if fill { y_hat } else { f64::NAN };
        self.series[j].push(y.unwrap_or(kept), y.is_some(), depth);
        (y_hat, gated)
    }

    /// The slot's differenced regressors, taken out of `xw` for the slot's
    /// estimators to read (`take_xw`'s list is put back by `put_xw`, so a
    /// row allocates nothing), with whether every one is known.
    fn take_xw(&mut self) -> (Vec<f64>, bool) {
        let xw = std::mem::take(&mut self.xw.0);
        let known = xw.iter().all(|v| v.is_finite());
        (xw, known)
    }

    fn put_xw(&mut self, xw: Vec<f64>) {
        self.xw.0 = xw;
    }

    /// The slot's differenced regressors into `xw`: NaN where their rings
    /// are short or `x` is a skipped slot's (`None`).
    fn exog_into(&mut self, x: Option<&[f64]>) {
        let diff = self.cfg.diff();
        let depth = diff.depth();
        self.xw.0.clear();
        for (c, ring) in self.xs.iter().enumerate() {
            let v = match x {
                Some(x) if ring.len() == depth => diff.of(ring, x[c], &mut self.work),
                _ => f64::NAN,
            };
            self.xw.0.push(v);
        }
    }

    #[inline]
    fn push_x(&mut self, x: Option<&[f64]>) {
        let depth = self.cfg.depth() as usize;
        if depth == 0 {
            return;
        }
        for (c, ring) in self.xs.iter_mut().enumerate() {
            if ring.len() == depth {
                ring.pop_front();
            }
            ring.push_back(x.map_or(f64::NAN, |x| x[c]));
        }
    }

    /// `x_t' beta` for target `j`, from `xw`.
    fn exog_part(&self, j: usize) -> f64 {
        let mut s = 0.0;
        for (x, b) in self.xw.0.iter().zip(&self.cfg.params[j].exog) {
            s += x * b;
        }
        s
    }

    /// A slot the clock skipped: nothing observed, no features.
    fn skip_slot(&mut self, cov: bool) {
        let diff = self.cfg.diff();
        self.exog_into(None);
        if self.cfg.estimate.is_some() {
            let (xw, known) = self.take_xw();
            for j in 0..self.series.len() {
                self.est_slot(j, None, 0.0, known.then_some(&xw[..]), false, true);
            }
            self.put_xw(xw);
            self.push_x(None);
            return;
        }
        for j in 0..self.series.len() {
            let d_t = self.exog_part(j);
            self.series[j].slot(&self.ssm[j], diff, None, d_t, true, cov, &mut self.work);
        }
        self.push_x(None);
    }

    /// One row: the slots its clock step skipped, then its own, its
    /// predictions gated at `floor`. With `cov` false only the means move,
    /// which is all a prediction reads.
    #[allow(clippy::too_many_arguments)]
    fn advance(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        floor: f64,
        cov: bool,
        out: &mut Step,
    ) {
        let m = self.cfg.n_targets;
        out.pred.clear();
        out.pred.resize(m, f64::NAN);
        out.extra = None;
        out.n_eff = self.n_eff;
        // The row's own decay, after `n_eff` is read (hard rule 8) and before
        // anything is learned from it.
        let f = self.factor(d_clock);
        if f != 1.0 {
            self.decay_by(f);
        }
        match self.missing_slots(d_clock) {
            Some(k) => {
                for _ in 0..k {
                    self.skip_slot(cov);
                }
            }
            None => self.restart(cov),
        }
        let diff = self.cfg.diff();
        self.exog_into(Some(x));
        let learns = weight > 0.0;
        // A row of weight 0 keeps nothing of its own: not its regressors,
        // and so not a prediction formed from them in its value's place.
        let kept = learns || self.cfg.n_features == 0;
        if self.cfg.estimate.is_some() {
            let (xw, known) = self.take_xw();
            // A target null on a row of weight above 0 learns nothing from
            // it, but the row's features are known: the slot keeps them,
            // and its prediction takes the value's place, so the rows after
            // it predict through it, as at given parameters and as
            // `SARIMAX` predicts through an `endog` NaN with `exog` known.
            // Only a row of weight 0, which the bank never steps, keeps
            // nothing of its own.
            for (j, target) in y.iter().enumerate() {
                let yj = target.filter(|_| learns);
                let fill = learns || self.cfg.n_features == 0;
                let (y_hat, gated) =
                    self.est_slot(j, yj, weight, known.then_some(&xw[..]), learns, fill);
                if self.series[j].weight >= floor {
                    match gated {
                        None => out.pred[j] = y_hat,
                        Some(why) => out.withhold(reason_of(why)),
                    }
                }
                if f != 1.0 {
                    self.series[j].weight *= f;
                }
                if yj.is_some() {
                    self.series[j].weight += weight;
                }
            }
            self.put_xw(xw);
            self.push_x(learns.then_some(x));
            if f != 1.0 {
                self.n_eff *= f;
            }
            self.n_eff += weight;
            return;
        }
        for (j, target) in y.iter().enumerate() {
            let yj = target.filter(|_| learns);
            let d_t = self.exog_part(j);
            let slot = self.series[j].slot(&self.ssm[j], diff, yj, d_t, kept, cov, &mut self.work);
            if self.series[j].weight >= floor {
                out.pred[j] = slot.y_hat;
            }
            if yj.is_some() {
                self.series[j].weight += weight;
            }
        }
        self.push_x(learns.then_some(x));
        self.n_eff += weight;
    }

    /// The row's report, the state untouched, gated at `floor`.
    fn read(&self, x: &[f64], d_clock: f64, floor: f64) -> Step {
        let mut twin = self.clone();
        let mut out = Step::default();
        let none = vec![None; self.cfg.n_targets];
        twin.advance(x, &none, d_clock, 0.0, floor, false, &mut out);
        out
    }

    /// One row of target `j` for the filter alone, outside a stream:
    /// `(ŵ_t, ŷ_t)` for a slot after `skipped` unobserved ones, `y` `None`
    /// for one not observed. What the comparison with statsmodels' filter
    /// reads.
    /// At estimated parameters there is no filter: every value is NaN.
    pub fn filter_row(&mut self, x: &[f64], y: &[Option<f64>], skipped: usize) -> Vec<(f64, f64)> {
        if self.cfg.estimate.is_some() {
            return vec![(f64::NAN, f64::NAN); y.len()];
        }
        for _ in 0..skipped {
            self.skip_slot(true);
        }
        let diff = self.cfg.diff();
        self.exog_into(Some(x));
        let mut out = Vec::with_capacity(y.len());
        for (j, &yj) in y.iter().enumerate() {
            let d_t = self.exog_part(j);
            let s = self.series[j].slot(&self.ssm[j], diff, yj, d_t, true, true, &mut self.work);
            out.push((s.w_hat, s.y_hat));
        }
        self.push_x(Some(x));
        out
    }
}

/// The reason a row names for a target's wait.
fn reason_of(w: SarimaWait) -> crate::Reason {
    match w {
        SarimaWait::Filling | SarimaWait::Buffering => crate::Reason::WarmRows,
        SarimaWait::NotConverged => crate::Reason::NotConverged,
        SarimaWait::OnBound => crate::Reason::OnBound,
        SarimaWait::NotIdentified => crate::Reason::NotIdentified,
        SarimaWait::AtCap => crate::Reason::AboveMaxStateBytes,
    }
}

impl OnlineModel for Sarima {
    /// The state as it stands, each target's start buffer included.
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.bytes())
    }

    /// The nulls the read names ([`crate::OnlineModel::name_nulls`]): a prediction whose differencing reads a slot not observed or a feature not known: the values it reads are not in hand, as in its warm-up.
    #[inline]
    fn name_nulls(&self, out: &mut crate::Step) {
        out.withhold_nan(crate::Reason::WarmRows);
    }

    /// The model's own wait ([`crate::OnlineModel::own_reason`]): its start: buffering, or a fit withheld at its gate.
    #[inline]
    fn own_reason(&self) -> crate::Reason {
        if self.starting() {
            return crate::Reason::WarmRows;
        }
        // Each condition of a start fitted and withheld by its own name:
        // they have different remedies (difference the series or add its
        // mean; wait; drop a factor or a feature; raise the cap).
        self.held().map_or(crate::Reason::None, reason_of)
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
        let floor = self.cfg.min_weight;
        self.advance(x, y, d_clock, weight, floor, true, out);
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        self.read(x, d_clock, self.cfg.min_weight)
    }

    fn predict_with_floor(
        &mut self,
        x: &[f64],
        _y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        self.read(x, d_clock, floor)
    }

    /// The rows behind a break are no longer the slots before the next:
    /// each series starts again, its ring empty and its state at the
    /// stationary start. The weights are kept.
    fn clear_lags(&mut self) {
        self.restart(true);
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.extend(self.series.iter().map(|s| s.weight));
        true
    }

    fn state(&self) -> State {
        State::new(ModelState::Sarima(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Sarima(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("sarima", m.cfg.validate())?;
                let depth = m.cfg.depth() as usize;
                let shape = m.cfg.shape();
                let r = if shape.is_some() {
                    0
                } else {
                    m.cfg.states() as usize
                };
                let k = m.cfg.n_features;
                let estimators = match shape {
                    Some(shape) => {
                        m.est.len() == m.cfg.n_targets
                            && m.est.iter().all(|e| {
                                e.buf.weight.len() == e.buf.w.len()
                                    && e.buf.xw.len() == k * e.buf.w.len()
                                    && e.buf.weight.iter().all(|w| {
                                        *w >= 0.0
                                            || *w == f64::NEG_INFINITY
                                            || (*w >= -RUN_SLOTS && w.fract() == 0.0)
                                    })
                                    && e.run.as_ref().is_none_or(|r| {
                                        r.shaped(&shape) && r.decayed() == m.cfg.decay.decays()
                                    })
                            })
                    }
                    None => m.est.is_empty(),
                };
                let shaped = estimators
                    && m.series.len() == m.cfg.n_targets
                    && m.xs.len() == m.cfg.n_features
                    && m.series.iter().all(|s| {
                        s.ys.len() == s.seen.len()
                            && s.ys.len() <= depth
                            && s.a.len() == r
                            && s.p.len() == r * (r + 1) / 2
                    })
                    && m.xs
                        .iter()
                        .all(|x| m.series.first().is_some_and(|s| x.len() == s.ys.len()));
                if !shaped {
                    return Err(crate::model::damaged(
                        "sarima",
                        "its rings or its filters have the wrong shape",
                    ));
                }
                // Schema < 76 loader (PLAN 786): undecayed runs saved before
                // schema 76 stored unconstrained transform coordinates `u` and
                // `R_u = J^T R_p J`. Pull them back to parameter coordinates
                // `(par, R_p)` via `par = shape.params(u).0` and
                // `R_p = sym(J^{-T} R_u J^{-1})`, guarding unit-circle
                // rounding on transformed factors and finite non-negative
                // diagonals.
                if s.schema_version < 76
                    && let Some(shape) = shape
                    && shape.transforms()
                {
                    for e in &mut m.est {
                        if let Some(run) = e.run.as_mut()
                            && !run.decayed()
                            && !run.pull_back_unconstrained(&shape)
                        {
                            return Err(crate::model::damaged(
                                "sarima",
                                "an undecayed run's unconstrained parameters or curvature could not be converted",
                            ));
                        }
                    }
                }
                let cap = m.cfg.buffer_slots();
                // A buffer is brought to its cap as a slot enters it. A break
                // enters before its row's slot, so on a row that buffers none
                // (a regressor missing) the buffer ends one past the cap.
                let room = |e: &est::Est| cap.saturating_add(usize::from(e.buf.ends_in_break()));
                // Each target's forward scale: at least the `1/2` a scaling
                // leaves and below the ceiling under a decay, and 1 where its
                // buffer holds no entry; 1 without a decay.
                let forward_ok = |e: &est::Est| {
                    if m.cfg.decay.decays() {
                        e.forward >= 0.5
                            && e.forward < forward_ceiling()
                            && (e.forward == 1.0 || e.buffering())
                    } else {
                        e.forward == 1.0
                    }
                };
                // A decayed run steps inside the region (its moving-average
                // factors invertible, its autoregressive ones stationary
                // where that is enforced) and never leaves it: one outside,
                // or with a weight that is not a number at or above 0, is no
                // state a stream wrote.
                let (mut a, mut b) = (Vec::new(), Vec::new());
                let run_ok = |e: &est::Est, a: &mut Vec<f64>, b: &mut Vec<f64>| {
                    let (Some(run), Some(shape)) = (e.run.as_ref(), shape) else {
                        return true;
                    };
                    match run.v2 {
                        Some(v2) => v2 >= 0.0 && v2.is_finite() && shape.inside(&run.x, a, b),
                        None => true,
                    }
                };
                if !(m.pos.is_finite() && m.pos.abs() <= 0.5)
                    || m.est.iter().any(|e| e.buf.len() > room(e))
                    || !m.est.iter().all(forward_ok)
                    || !m.est.iter().all(|e| run_ok(e, &mut a, &mut b))
                {
                    return Err(crate::model::damaged(
                        "sarima",
                        "its place on the clock's grid, its buffer, its decay's forward scale or a decayed run's parameters are out of range",
                    ));
                }
                m.ssm = m.cfg.ssms();
                m.p0 = m
                    .ssm
                    .iter()
                    .map(|ssm| ssm.stationary_cov().unwrap_or_default())
                    .collect();
                m.xw = Scratch(Vec::with_capacity(m.cfg.n_features));
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "sarima",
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
mod ax_tests;
#[cfg(test)]
mod decay_tests;
#[cfg(test)]
mod est_tests;
#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod tests;
