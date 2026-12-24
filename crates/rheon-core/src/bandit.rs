//! Contextual linear bandits with an undecayed ridge prior.
//!
//! Each arm `a in 0..K` keeps the information its rows gave, decayed, apart
//! from its prior, so that forgetting the data returns an arm to the prior
//! and never past it:
//!
//! - **Scale-free form (`BanditCfg::scale_free = true`, schema 74 default):**
//!   the prior is `ridge` pseudo-rows drawn from the pooled running feature
//!   distribution `(m, v)` (or raw second moments `diag(raw_j)` when
//!   `fit_intercept` is false), centred on the pooled running mean reward
//!   `m_r` (when `fit_intercept` is true):
//!
//!   ```text
//!   A_0 = ridge * [[1, m'], [m, m m' + diag(v)]]          (fit_intercept = true)
//!   A_0 = ridge * diag(raw_1, ..., raw_p)                 (fit_intercept = false)
//!   ```
//!
//!   Written in the standardized active coordinates `u = [1, (x_S - m_S) / s_S]`
//!   (where `S = {j : v_j > 0}` with `s_j = sqrt(v_j)`, or `u = x_S / sqrt(raw_S)`
//!   when `fit_intercept = false`), the prior is `ridge * I`, making every arm's
//!   fit, leverage, and action sequence invariant to each feature's unit and
//!   shift (and to reward level shifts under an intercept). A feature with no
//!   usable spread (`v_j == 0` or `raw_j == 0`) takes no prior and no slope
//!   until its spread is identified.
//!
//!   Under `fit_intercept = true`, each arm stores its decayed weight `W_a`,
//!   arm means `(mu_a, mu_{y,a})`, and centred co-moments `(C_a, c_{xy,a})`,
//!   and transforms them to `(m, s, m_r)` via the parallel-axis identity so
//!   feature and reward offsets introduce no catastrophic cancellation:
//!
//!   ```text
//!   A_std = ridge * I + g_a (S^-1 C_a S^-1) + W * [1, delta']' [1, delta']
//!   b_std = g_a [0, S^-1 c_{xy,a}] + W * delta_y * [1, delta']'
//!   mean_a = m_r + u' A_std^-1 b_std,   width_a = sqrt(u' A_std^-1 u)
//!   ```
//!
//!   where `W = g_a W_a`, `delta_j = (mu_{a,j} - m_j) / s_j`, and
//!   `delta_y = mu_{y,a} - m_r`. An unlogged arm decays smoothly back to
//!   "an average arm" (mean `m_r`, width `||u|| / sqrt(ridge)`).
//!
//!   Exploration widths are in units of the pooled residual noise scale
//!   `sigma_hat`, computed from the exact ridge residual sum of squares across
//!   all arms:
//!
//!   ```text
//!   S_yy,a = g_a * sum_{t in a} w_t (y_t - mu_{y,a})^2 + W_a * (mu_{y,a} - m_r)^2
//!   RSS_a  = max(0, S_yy,a - b_a' A_a^-1 b_a - ridge * ||theta_a||^2)
//!   df_a   = tr(A_a^-1 (A_a - ridge * I)) = ak - ridge * tr(A_a^-1)
//!   sigma_hat^2 = (sum_a RSS_a) / (W - sum_a df_a)
//!   ```
//!
//!   (for `fit_intercept = false`, `S_yy,a = g_a * sum_{t in a} w_t y_t^2`).
//!   Because `ridge * ||theta_a||^2` is removed from the penalized criterion,
//!   a large context signal common to all arms does not inflate `sigma_hat`.
//!   While `sigma_hat` (`W - sum_a df_a <= 0` or `sum_a RSS_a == 0`) or the
//!   active basis under `fit_intercept = false` is not yet identified,
//!   exploratory width-based policies (`Linucb` with `alpha > 0` or
//!   `alpha_auto`, and `Lints` with `alpha > 0`) pull arms in turn (least
//!   decayed learned weight first, ties by lowest arm index).
//!
//!   A row's weight says how much it counts against the others. Each weight
//!   above is read over the learned rows' decayed mean weight
//!   `m = Σ λ^age w / Σ λ^age` ([`crate::own_size`]), pooled over the arms:
//!   `g_a` stands for `λ^(age of the last pull) / m`, and `W` counts rows, as
//!   `ridge` and `df_a` do. A factor on every weight then moves no score and
//!   no arm chosen, and at weights of 0 and 1 `m` is exactly 1. Multiplying
//!   `ridge` by `m` instead would leave `W - sum_a df_a` a weight less a
//!   count. The mean is pooled because a noise variance shared by the arms
//!   makes a row of weight `w` count `w / m` rows whichever arm it taught; a
//!   mean per arm would give an arm of light rows the information of one of
//!   heavy rows.
//!
//!   Under exponential decay, `sigma^2 A_a^-1` is the posterior covariance of
//!   the discount model whose growth while an arm is unpulled sends the policy
//!   back to abandoned arms. In Russac, Vernade and Cappé (2019), the
//!   confidence radius combines the sampling sandwich with drift terms; the
//!   sandwich alone drops the drift growth that makes forgetting useful on
//!   unpulled arms, so `sigma_hat * sqrt(z' A_a^-1 z)` keeps `A_a^-1`.
//!
//! - **Legacy form (`BanditCfg::scale_free = false`, states saved before
//!   schema 74):** `A_a = ridge * I + g_a D_a`, `b_a = g_a d_a`, zero reward
//!   centre, and unscaled width `sqrt(z' A_a^-1 z)`, continuing saved states
//!   to the bit.
//!
//! Each arm is scored by the configured [`BanditPolicy`]:
//!
//! - [`BanditPolicy::Linucb`] (Li et al. 2010):
//!   `s_a = mean_a + alpha * sigma_hat * width_a` (ties keep the lowest arm);
//!   when `alpha_auto` is true, `alpha = t_{nu}(1 - (1 - confidence) / (2 * K))`
//!   with residual degrees of freedom `nu = max(1, W - sum_a df_a)` and default
//!   `confidence = 0.95` (evaluated via pure-Rust `special::student_t_isf` so
//!   the discrete arm choice agrees across platforms).
//! - [`BanditPolicy::Lints`] (Agrawal and Goyal 2013): `s_a = z' beta~_a` with
//!   `beta~_a ~ N(beta_a, alpha^2 sigma_hat^2 A_a^-1)`, drawn as
//!   `mean_a + alpha * sigma_hat * t' eps`, `eps ~ N(0, I)` from
//!   Philox4x64-10 lane 1.
//! - [`BanditPolicy::EpsilonGreedy`]: `s_a = mean_a`; with probability
//!   `epsilon` (Philox lane 0) an arm uniformly, else `argmax_a s_a`, and the
//!   probability that decision gave the chosen arm
//!   (`1 - epsilon + epsilon / K` for the greedy arm, `epsilon / K` otherwise).
//!
//! ## Math library
//!
//! `alpha_auto` computes the simultaneous-arms Student-t upper quantile with
//! pure-Rust [`crate::special::student_t_isf`] because the resulting
//! exploration multiplier feeds the discrete `argmax_a s_a` arm choice,
//! keeping arm-selection ties identical across platforms when no decay is
//! active.
//!
//! ## The draw index
//!
//! A decision's draws sit at counter `n`, the count of rows of positive
//! weight stepped before it (learned or not), plus, for a row only scored,
//! the rows of positive weight scored ahead of it that the model has not
//! stepped yet: a `predict` call's earlier rows, the rows an `embargo`
//! holds. Every decision of positive weight draws afresh; a zero-weight row,
//! which counts in no clock, shares the next row's draws, as if it were not
//! there.
//!
//! ## Targets layout
//!
//! `OnlineModel::step_into` receives `y = [Some(reward), Some(arm_index)]`
//! (`n_targets() == 2`). A row whose `reward` or `arm_index` is missing or
//! not usable is scored and teaches no arm.

use serde::{Deserialize, Serialize};

use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::philox::{DrawStream, LANE_POLICY_NORMAL, LANE_POLICY_UNIFORM, below};
use crate::{Decay, EwDiag};

/// Default per-group state cap for [`Bandit`]: 256 KiB.
pub const BANDIT_MAX_STATE_BYTES: u64 = crate::clock_span::DEFAULT_STATE_BYTES;

/// Default simultaneous confidence level across all arms for [`BanditPolicy::Linucb`]
/// when `alpha_auto` is active (`t_{nu}(1 - (1 - confidence) / (2 * n_arms))`).
pub const DEFAULT_BANDIT_CONFIDENCE: f64 = 0.95;

#[cfg(test)]
thread_local! {
    /// The arm factors a scale-free score read afresh.
    static FACTOR_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn is_false(v: &bool) -> bool {
    !*v
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_one(v: &f64) -> bool {
    *v == 1.0
}

fn one() -> f64 {
    1.0
}

/// Exploration policy for [`Bandit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BanditPolicy {
    /// Disjoint LinUCB (Li et al. 2010): `mean_a + alpha * sigma_hat * sqrt(z' A_a^-1 z)`.
    #[default]
    Linucb,
    /// Disjoint Linear Thompson Sampling (Agrawal and Goyal 2013).
    Lints,
    /// Linear epsilon-greedy over per-arm ridge expectations.
    EpsilonGreedy,
}

impl BanditPolicy {
    fn word(self) -> &'static str {
        match self {
            Self::Linucb => "linucb",
            Self::Lints => "lints",
            Self::EpsilonGreedy => "epsilon_greedy",
        }
    }
}

/// Configuration for [`Bandit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BanditCfg {
    pub n_features: usize,
    pub n_arms: usize,
    pub fit_intercept: bool,
    pub decay: Decay,
    pub policy: BanditPolicy,
    /// Exploration width multiplier for `Linucb` and `Lints` (`>= 0`).
    /// Ignored when `alpha_auto` is true.
    pub alpha: f64,
    /// Uniform exploration probability for `EpsilonGreedy` (`[0, 1]`).
    pub epsilon: f64,
    /// Prior strength in pseudo-rows of information (`> 0`), never decayed.
    pub ridge: f64,
    /// Checked against the weight of the rows that taught an arm.
    pub min_weight: f64,
    /// Philox4x64-10 seed (default `0`).
    pub seed: u64,
    /// Canonical hash of the group key (`0` when ungrouped).
    #[serde(default)]
    pub group_hash: u64,
    /// Hash of the spec name (`0` in standalone core use).
    #[serde(default)]
    pub slot: u64,
    /// Per-group byte cap (`None` uses [`BANDIT_MAX_STATE_BYTES`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
    /// Whether `Linucb` computes `alpha = t_{nu}(1 - (1 - confidence) / (2 * K))`
    /// from the residual degrees of freedom `nu = max(1, W - sum_a df_a)`
    /// (`alpha = "auto"`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub alpha_auto: bool,
    /// Whether the bandit uses the equivariant standardized context prior,
    /// pooled reward-mean centring, and `sigma_hat`-scaled exploration width
    /// (schema 74). `false` keeps 2.1.0's absolute ridge and unscaled width
    /// for states saved before schema 74.
    #[serde(default, skip_serializing_if = "is_false")]
    pub scale_free: bool,
    /// Simultaneous confidence level in `(0, 1)` for `Linucb` when `alpha_auto`
    /// is true (`None` -> `0.95`). Refused when `alpha_auto` is false or outside
    /// `(0, 1)`. Must stay after `scale_free` so positional msgpack skips it
    /// cleanly when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
}

impl BanditCfg {
    #[inline]
    pub fn k_total(&self) -> usize {
        self.n_features + usize::from(self.fit_intercept)
    }

    /// Number of output slots written into [`Step::pred`]:
    /// `[chosen_arm, chosen_score, score_0, ..., score_{K-1}]`, plus `[p_arm]`
    /// for [`BanditPolicy::EpsilonGreedy`].
    #[inline]
    pub fn n_outputs(&self) -> usize {
        2 + self.n_arms + usize::from(self.policy == BanditPolicy::EpsilonGreedy)
    }

    /// The bytes a group holds, fixed by the shape: per arm the state's
    /// `D` (upper triangle), `d` and `g`, and the factor read from them
    /// (`R`'s upper triangle, `u` and the `g` it was read at), all doubles;
    /// the two weights and the draw count; and under `scale_free`, the pooled
    /// context moments (`3 * n_features + 1` doubles), reward mean pair,
    /// recursive-residual variance and weight, and per-arm weights. The rows'
    /// mean weight, one double more once a weight is not 0 or 1, is not
    /// counted: it would refuse a state saved at a cap set to its bytes.
    pub fn state_bytes(&self) -> u64 {
        let k = self.k_total() as u64;
        let tri = k.saturating_mul(k.saturating_add(1)) / 2;
        let per_arm = tri
            .saturating_add(k)
            .saturating_add(1)
            .saturating_mul(2)
            .saturating_mul(8);
        let base = (self.n_arms as u64)
            .saturating_mul(per_arm)
            .saturating_add(24);
        if self.scale_free {
            let equi = (3u64
                .saturating_mul(self.n_features as u64)
                .saturating_add(3)
                .saturating_add(2u64.saturating_mul(self.n_arms as u64)))
            .saturating_mul(8);
            base.saturating_add(equi)
        } else {
            base
        }
    }

    pub fn cap_bytes(&self) -> u64 {
        self.max_state_bytes.unwrap_or(BANDIT_MAX_STATE_BYTES)
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        no.take(self.decay.check().map_err(|e| format!("bandit: {e}")));
        if self.n_features == 0 {
            no.refuse(
                "bandit: the model needs at least one feature, but it has none. Name at least \
                 one column in features.",
            );
        }
        if self.n_arms < 2 {
            no.refuse(format!(
                "bandit: the model needs at least 2 arms, but it has {}. List 2 or more arms \
                 in arms.",
                self.n_arms
            ));
        }
        if !(self.ridge.is_finite() && self.ridge > 0.0) {
            no.refuse(format!(
                "bandit: ridge must be finite and above 0, but it is {}. Set ridge to a positive \
                 prior precision, such as the default 1.",
                self.ridge
            ));
        }
        if self.alpha_auto {
            if self.policy != BanditPolicy::Linucb {
                no.refuse(format!(
                    "bandit: alpha=\"auto\" applies only to policy=\"linucb\", not \
                     policy={:?}. Set alpha to a non-negative finite number, or choose \
                     policy=\"linucb\".",
                    self.policy.word()
                ));
            }
            if !self.scale_free {
                no.refuse(
                    "bandit: alpha=\"auto\" requires the standardized scale-free prior. Enable \
                     scale_free, or set alpha to a finite non-negative number.",
                );
            }
        }
        if let Some(c) = self.confidence {
            if self.policy != BanditPolicy::Linucb {
                no.refuse(format!(
                    "bandit: confidence applies only to policy=\"linucb\", not policy={:?}. \
                     Leave confidence out, or choose policy=\"linucb\".",
                    self.policy.word()
                ));
            } else if !self.alpha_auto {
                no.refuse(
                    "bandit: confidence cannot be combined with a numeric alpha, because \
                     confidence sets the automatic Student-t exploration multiplier. Leave \
                     confidence out, or leave alpha unset (or \"auto\").",
                );
            }
            if !(c.is_finite() && c > 0.0 && c < 1.0) {
                no.refuse(format!(
                    "bandit: confidence must be finite and strictly between 0 and 1, but it is \
                     {c}. Set confidence to a level in (0, 1), such as the default 0.95."
                ));
            }
        }
        match self.policy {
            BanditPolicy::Linucb => {
                if !self.alpha_auto && !(self.alpha.is_finite() && self.alpha >= 0.0) {
                    no.refuse(format!(
                        "bandit: alpha must be finite and at least 0, but it is {}. Set alpha \
                         to \"auto\" or a non-negative exploration scale, such as 2.",
                        self.alpha
                    ));
                }
            }
            BanditPolicy::Lints => {
                if !(self.alpha.is_finite() && self.alpha >= 0.0) {
                    no.refuse(format!(
                        "bandit: alpha must be finite and at least 0, but it is {}. Set alpha \
                         to a non-negative exploration scale, such as the default 1.",
                        self.alpha
                    ));
                }
            }
            BanditPolicy::EpsilonGreedy => {
                if !(self.epsilon.is_finite() && (0.0..=1.0).contains(&self.epsilon)) {
                    no.refuse(format!(
                        "bandit: epsilon must be between 0 and 1, but it is {}. Set epsilon to \
                         the exploration probability in [0, 1], such as 0.1.",
                        self.epsilon
                    ));
                }
            }
        }
        no.take(crate::model::check_min_weight("bandit", self.min_weight));
        no.take(crate::clock_span::check_max_state_bytes(
            "bandit",
            self.max_state_bytes,
        ));
        if self.n_features > 0 && self.n_arms >= 2 {
            let cap = self.cap_bytes();
            let bytes = self.state_bytes();
            if cap > 0 && bytes > cap {
                no.refuse(format!(
                    "bandit: state holds {bytes} bytes for {} arms and {} terms, past \
                     {cap_w0}. Lower the number of arms or features, or raise \
                     max_state_bytes.",
                    self.n_arms,
                    self.k_total(),
                    cap_w0 = crate::cap_words::cap_of(cap)
                ));
            }
        }
        no.finish()
    }
}

#[inline(always)]
const fn base(k: usize, i: usize) -> usize {
    i * (2 * k - i - 1) / 2
}

#[inline]
const fn packed_len(k: usize) -> usize {
    k * (k + 1) / 2
}

/// Outer-product Cholesky over packed upper-triangular `r` of dimension `k`
/// with Schur-complement floor `ridge`: every pivot below `ridge` is rounding
/// and reads `ridge`; a NaN pivot stays NaN.
fn cholesky_in_place(k: usize, ridge: f64, r: &mut [f64]) {
    for i in 0..k {
        let di = base(k, i);
        let piv = r[di + i];
        let rii = if piv < ridge { ridge } else { piv }.sqrt();
        r[di + i] = rii;
        for x in &mut r[di + i + 1..di + k] {
            *x /= rii;
        }
        for j in i + 1..k {
            let (head, tail) = r.split_at_mut(base(k, j) + j);
            let rij = head[di + j];
            for (x, &y) in tail[..k - j].iter_mut().zip(&head[di + j..di + k]) {
                *x -= rij * y;
            }
        }
    }
}

/// Back-substitute `R beta = u` in place for packed upper-triangular `R`.
fn back_substitute(k: usize, r: &[f64], beta: &mut [f64]) {
    for i in (0..k).rev() {
        let di = base(k, i);
        let s: f64 = r[di + i + 1..di + k]
            .iter()
            .zip(&beta[i + 1..])
            .map(|(rij, bj)| rij * bj)
            .sum();
        beta[i] = (beta[i] - s) / r[di + i];
    }
}

/// The factor of an arm's `A = ridge I + g D` (legacy) or `A_std` (scale-free)
/// at one `g`, read from the state and never saved: `A = R'R` with `R` upper
/// triangular (packed as `D` is) and `u = R^-T rhs`, so that for `t = R^-T z`
/// `z' beta = t' u` and `z' A^-1 z = ||t||^2`. In scale-free mode it also
/// caches the arm's ridge residual sum of squares `rss` and effective degrees
/// of freedom `df = tr(A^-1 (A - ridge I))` at `(at, ak)`.
#[derive(Debug, Clone)]
struct Factor {
    r: Vec<f64>,
    u: Vec<f64>,
    /// The `g` the factor was read at; NaN while it holds none.
    at: f64,
    /// Active basis dimension `ak` the factor was read at (scale-free mode).
    ak: usize,
    /// Per-arm residual sum of squares `max(0, S_yy,a - ||u||^2 - ridge ||theta||^2)`.
    rss: f64,
    /// Per-arm effective degrees of freedom `ak - ridge * tr(A_a^-1)`.
    df: f64,
}

impl Default for Factor {
    fn default() -> Self {
        Self {
            r: Vec::new(),
            u: Vec::new(),
            at: f64::NAN,
            ak: 0,
            rss: 0.0,
            df: 0.0,
        }
    }
}

impl Factor {
    /// Legacy read: `A = ridge I + g D` and `u = R^-T (g d)` afresh at `g`.
    fn read(&mut self, k: usize, ridge: f64, g: f64, arm: &ArmState) {
        let r = &mut self.r;
        r.clear();
        r.extend(arm.d_info.iter().map(|v| g * v));
        for i in 0..k {
            r[base(k, i) + i] += ridge;
        }
        cholesky_in_place(k, ridge, r);
        self.u.clear();
        self.u.extend(arm.d_rhs.iter().map(|v| g * v));
        forward(k, r, &mut self.u);
        self.at = g;
        self.ak = k;
        self.rss = 0.0;
        self.df = 0.0;
    }

    /// Scale-free read in standardized active coordinates `u` of dimension `ak`:
    /// `A_std = ridge * I + g_a (S^-1 C_a S^-1) + W * [1, delta']'[1, delta']`
    /// under `fit_intercept`, or `ridge * I + g_a S^-1 D_a S^-1` through the
    /// origin, along with exact per-arm `rss` and `df`. Zero heap allocation
    /// once buffers have capacity.
    #[allow(clippy::too_many_arguments)]
    fn read_equi(
        &mut self,
        k: usize,
        ak: usize,
        fit_intercept: bool,
        ridge: f64,
        g: f64,
        w_arm: f64,
        syy_arm: f64,
        arm: &ArmState,
        eq: &EquiState,
        active: &[usize],
        inv_s: &[f64],
        arm_delta: &mut Vec<f64>,
        scratch: &mut Vec<f64>,
        m_r: f64,
        m_r_lo: f64,
    ) {
        self.r.clear();
        self.u.clear();
        if ak == 0 {
            self.at = g;
            self.ak = 0;
            self.rss = 0.0;
            self.df = 0.0;
            return;
        }
        if w_arm <= 0.0 {
            self.r.resize(packed_len(ak), 0.0);
            let root = ridge.sqrt();
            for i in 0..ak {
                self.r[base(ak, i) + i] = root;
            }
            self.u.resize(ak, 0.0);
            self.at = g;
            self.ak = ak;
            self.rss = 0.0;
            self.df = 0.0;
            return;
        }
        let q = active.len();
        self.r.resize(packed_len(ak), 0.0);
        self.u.resize(ak, 0.0);
        let syy_pooled = if fit_intercept {
            let (cm, cm_lo, _) = eq.ctx.parts();
            let delta_y = crate::comp::dev(arm.d_rhs[0], m_r, m_r_lo);
            arm_delta.clear();
            for (&j, &inv) in active.iter().zip(inv_s) {
                arm_delta.push(crate::comp::dev(arm.d_info[1 + j], cm[j], cm_lo[j]) * inv);
            }
            // Row 0: intercept.
            self.r[0] = ridge + w_arm;
            for (dst, &d) in self.r[1..=q].iter_mut().zip(arm_delta.iter()) {
                *dst = w_arm * d;
            }
            self.u[0] = w_arm * delta_y;
            // Rows 1..=q: active standardized features.
            for pi in 0..q {
                let i = active[pi];
                let di = arm_delta[pi];
                let inv_si = inv_s[pi];
                let dst_row = base(ak, 1 + pi);
                let src_row = base(k, 1 + i);
                for pj in pi..q {
                    let j = active[pj];
                    let c_ij = arm.d_info[src_row + (1 + j)];
                    let mut val = g * c_ij * (inv_si * inv_s[pj]) + w_arm * di * arm_delta[pj];
                    if pi == pj {
                        val += ridge;
                    }
                    self.r[dst_row + (1 + pj)] = val;
                }
                self.u[1 + pi] = g * arm.d_rhs[1 + i] * inv_si + w_arm * di * delta_y;
            }
            g * syy_arm + w_arm * (delta_y * delta_y)
        } else {
            for pi in 0..q {
                let i = active[pi];
                let inv_si = inv_s[pi];
                let dst_row = base(ak, pi);
                let src_row = base(k, i);
                for pj in pi..q {
                    let j = active[pj];
                    let d_ij = arm.d_info[src_row + j];
                    let mut val = g * d_ij * (inv_si * inv_s[pj]);
                    if pi == pj {
                        val += ridge;
                    }
                    self.r[dst_row + pj] = val;
                }
                self.u[pi] = g * arm.d_rhs[i] * inv_si;
            }
            g * syy_arm
        };
        cholesky_in_place(ak, ridge, &mut self.r);
        forward(ak, &self.r, &mut self.u);

        // Per-arm ridge RSS = S_yy - b' A^-1 b - ridge ||theta||^2, where
        // b' A^-1 b = ||u||^2 and R theta = u.
        scratch.clear();
        scratch.extend_from_slice(&self.u);
        back_substitute(ak, &self.r, scratch);
        let u_norm = norm(&self.u);
        let theta_norm = norm(scratch);
        let rss = syy_pooled - u_norm * u_norm - ridge * (theta_norm * theta_norm);
        self.rss = if rss > 0.0 { rss } else { 0.0 };

        // Effective degrees of freedom: df_a = ak - ridge * tr(A_a^-1), where
        // tr(A_a^-1) = ||R^-1||_F^2 = sum_j ||R^-T e_j||^2 (`ak^3 / 6` flops).
        let mut tr_inv = 0.0;
        for j in 0..ak {
            scratch.clear();
            scratch.resize(ak, 0.0);
            scratch[j] = 1.0;
            for i in j..ak {
                let di = base(ak, i);
                let ci = scratch[i] / self.r[di + i];
                scratch[i] = ci;
                tr_inv += ci * ci;
                for (dst, &rik) in scratch[i + 1..ak]
                    .iter_mut()
                    .zip(&self.r[di + i + 1..di + ak])
                {
                    *dst -= rik * ci;
                }
            }
        }
        self.df = (ak as f64 - ridge * tr_inv).clamp(0.0, ak as f64);

        self.at = g;
        self.ak = ak;
    }
}

/// `t <- R^-T t` for `R` upper triangular and packed: `R' x = t` solved
/// forward, each step along one of `R`'s rows.
#[inline]
fn forward(k: usize, r: &[f64], t: &mut [f64]) {
    for i in 0..k {
        let di = base(k, i);
        let ti = t[i] / r[di + i];
        t[i] = ti;
        for (x, &rij) in t[i + 1..k].iter_mut().zip(&r[di + i + 1..di + k]) {
            *x -= rij * ti;
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ArmState {
    /// Legacy mode (or `!fit_intercept`): packed upper triangle of the decayed
    /// data information `D` as of the arm's last pull.
    /// Scale-free mode with `fit_intercept`: `[W_a, mu_a[0..p], C_a (packed)]`,
    /// where `W_a` is the arm's decayed weight, `mu_a` its feature means, and
    /// `C_a` its decayed centred co-moment sum.
    d_info: Vec<f64>,
    /// Legacy mode (or `!fit_intercept`): decayed data right-hand side `d`.
    /// Scale-free mode with `fit_intercept`: `[mu_{y,a}, c_{xy,a}[0..p]]`,
    /// the arm's mean reward and decayed centred cross-moment sum.
    d_rhs: Vec<f64>,
    /// The decay since the arm's last pull, `g` in `[0, 1]`.
    g: f64,
}

impl ArmState {
    fn new(k: usize) -> Self {
        Self {
            d_info: vec![0.0; packed_len(k)],
            d_rhs: vec![0.0; k],
            g: 1.0,
        }
    }

    /// Raw fold: `D <- g D + w z z'`, `d <- g d + w y z`, `g <- 1`.
    fn fold(&mut self, k: usize, z: &[f64], w: f64, y: f64) {
        let g = self.g;
        for i in 0..k {
            let wzi = w * z[i];
            let row = &mut self.d_info[base(k, i) + i..base(k, i) + k];
            for (dij, zj) in row.iter_mut().zip(&z[i..]) {
                *dij = g * *dij + wzi * zj;
            }
            self.d_rhs[i] = g * self.d_rhs[i] + wzi * y;
        }
        self.g = 1.0;
    }

    /// Centred weighted-Welford fold for `scale_free && fit_intercept`:
    /// exact parallel-axis update with zero cancellation at large feature or
    /// reward offsets, updating `syy` (`sum w (y - mu_{y,a})^2`) in lockstep.
    fn fold_centred(&mut self, k: usize, x: &[f64], w: f64, y: f64, dx: &mut [f64], syy: &mut f64) {
        let p = k - 1;
        let g = self.g;
        let w_old = g * self.d_info[0];
        if w_old < f64::MIN_POSITIVE {
            self.d_info.fill(0.0);
            self.d_rhs.fill(0.0);
            self.d_info[0] = w;
            self.d_info[1..k].copy_from_slice(x);
            self.d_rhs[0] = y;
            *syy = 0.0;
            self.g = 1.0;
            return;
        }
        let w_new = w_old + w;
        let a_share = w_old / w_new;
        let b_share = w / w_new;
        let c_fac = w_old * b_share;
        let dy = y - self.d_rhs[0];
        for j in 0..p {
            dx[j] = x[j] - self.d_info[1 + j];
        }
        for i in 0..p {
            let c_dxi = c_fac * dx[i];
            let row = &mut self.d_info[base(k, 1 + i) + (1 + i)..base(k, 1 + i) + k];
            for (cij, &dxj) in row.iter_mut().zip(&dx[i..p]) {
                *cij = g * *cij + c_dxi * dxj;
            }
            self.d_rhs[1 + i] = g * self.d_rhs[1 + i] + c_dxi * dy;
        }
        *syy = g * *syy + c_fac * (dy * dy);
        if a_share < crate::comp::FORGOTTEN {
            for j in 0..p {
                self.d_info[1 + j] = x[j] - a_share * dx[j];
            }
            self.d_rhs[0] = y - a_share * dy;
        } else {
            for (dst, &d) in self.d_info[1..=p].iter_mut().zip(&dx[..p]) {
                *dst += b_share * d;
            }
            self.d_rhs[0] += b_share * dy;
        }
        self.d_info[0] = w_new;
        self.g = 1.0;
    }

    /// Legacy coefficients `beta = R^-1 u` at the arm's own `g`.
    fn beta(&self, k: usize, ridge: f64) -> Vec<f64> {
        let mut f = Factor::default();
        f.read(k, ridge, self.g, self);
        let mut beta = f.u;
        back_substitute(k, &f.r, &mut beta);
        beta
    }
}

/// Pooled context/reward/noise state for `scale_free` bandits (schema 74).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct EquiState {
    /// Pooled running context mean and variance over learned rows,
    /// decayed at the model's half-life (`n_features` slots).
    ctx: EwDiag,
    /// Pooled running reward mean `m_r` (compensated pair `hi + lo`)
    /// over learned rows, decayed at the model's half-life.
    reward_mean: f64,
    reward_mean_lo: f64,
    /// Per-arm decayed learned weight as of each arm's last pull (`W_a`).
    arm_w: Vec<f64>,
    /// Per-arm decayed centred reward sum of squares `sum w (y - mu_{y,a})^2`
    /// (or raw `sum w y^2` when `fit_intercept = false`) as of each arm's last
    /// pull.
    #[serde(default)]
    arm_syy: Vec<f64>,
    /// The mean weight `m = Σ λ^a w / Σ λ^a` of the rows that taught an arm
    /// ([`crate::own_size`]), the pooled moments' rows: every arm's sums are
    /// read over it, so `ridge` counts pseudo-rows and `W` rows. Not
    /// written while it is 1, as it is on weights of 0 and 1. A state saved
    /// without it was fitted at 1 and goes on from there.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    own_size: f64,
}

impl EquiState {
    fn new(n_features: usize, n_arms: usize) -> Self {
        Self {
            ctx: EwDiag::new(n_features),
            reward_mean: 0.0,
            reward_mean_lo: 0.0,
            arm_w: vec![0.0; n_arms],
            arm_syy: vec![0.0; n_arms],
            own_size: 1.0,
        }
    }

    /// Populate `active` feature indices and their reciprocal spreads `1 / s_j`
    /// at decay `lam`. Returns whether any pooled context history remains.
    fn fill_active(
        &self,
        n_features: usize,
        fit_intercept: bool,
        lam: f64,
        active: &mut Vec<usize>,
        inv_s: &mut Vec<f64>,
    ) -> bool {
        active.clear();
        inv_s.clear();
        let has_ctx = self.ctx.n_eff() * lam >= f64::MIN_POSITIVE;
        if !has_ctx {
            return false;
        }
        for j in 0..n_features {
            let spread2 = if fit_intercept {
                self.ctx.var(j)
            } else {
                self.ctx.raw(j)
            };
            if spread2 > 0.0 && spread2.is_finite() {
                let inv = 1.0 / spread2.sqrt();
                if inv.is_finite() {
                    active.push(j);
                    inv_s.push(inv);
                }
            }
        }
        true
    }

    /// An arm's decayed weight at its decay `g`, in rows of the mean weight.
    #[inline]
    fn arm_weight_at(&self, arm_idx: usize, g: f64) -> f64 {
        let w = g * self.arm_w[arm_idx];
        if w < f64::MIN_POSITIVE {
            0.0
        } else {
            w / self.own_size
        }
    }

    /// The factor on an arm's sums at its decay `g` that reads them in rows
    /// of the mean weight.
    #[inline]
    fn per_row(&self, g: f64) -> f64 {
        g / self.own_size
    }
}

/// `||t||`, scaled by its largest entry so that no square overflows or
/// underflows; `sqrt` alone, the same bits on every platform.
#[inline]
fn norm(t: &[f64]) -> f64 {
    let scale = t.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    scale
        * t.iter()
            .map(|&x| {
                let s = x / scale;
                s * s
            })
            .sum::<f64>()
            .sqrt()
}

/// Reusable per-row buffers (never serialized): `z`, `t`, each arm's factor,
/// cached Student-t quantile, and scratch slices for scale-free standardization.
#[derive(Clone, Default)]
struct BanditWork {
    z: Vec<f64>,
    t: Vec<f64>,
    dx: Vec<f64>,
    active: Vec<usize>,
    inv_s: Vec<f64>,
    arm_delta: Vec<f64>,
    cached_df_bits: u64,
    cached_alpha: f64,
    factors: Vec<Factor>,
    /// The decay the next step's row has already taken, where it is learned
    /// late ([`OnlineModel::hold_row_age`]).
    row_age: Option<f64>,
}

impl BanditWork {
    fn sized(&mut self, k: usize, n_features: usize, n_arms: usize) {
        if self.z.capacity() < k {
            self.z.reserve(k - self.z.len());
        }
        if self.t.capacity() < k {
            self.t.reserve(k - self.t.len());
        }
        self.dx.resize(n_features, 0.0);
        if self.active.capacity() < n_features {
            self.active.reserve(n_features - self.active.len());
        }
        if self.inv_s.capacity() < n_features {
            self.inv_s.reserve(n_features - self.inv_s.len());
        }
        if self.arm_delta.capacity() < n_features {
            self.arm_delta.reserve(n_features - self.arm_delta.len());
        }
        self.factors.resize_with(n_arms, Factor::default);
        let tri = packed_len(k);
        for f in &mut self.factors {
            if f.r.capacity() < tri {
                f.r.reserve(tri - f.r.len());
            }
            if f.u.capacity() < k {
                f.u.reserve(k - f.u.len());
            }
        }
    }
}

impl std::fmt::Debug for BanditWork {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BanditWork")
    }
}

impl PartialEq for BanditWork {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Contextual linear bandit (LinUCB, LinTS, or linear epsilon-greedy).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bandit {
    cfg: BanditCfg,
    arms: Vec<ArmState>,
    /// The decayed weight of every row of positive weight: `weight_sum`.
    w_sum: f64,
    /// The decayed weight of the rows that taught an arm, which
    /// `min_weight` is checked against.
    w_learned: f64,
    /// Rows of positive weight stepped: the next decision's draw index.
    n_scored: u64,
    /// Pooled context/reward/noise state when `cfg.scale_free` is true; absent
    /// in states saved before schema 74.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    equi: Option<EquiState>,
    #[serde(skip)]
    work: BanditWork,
}

impl Bandit {
    pub fn new(cfg: BanditCfg) -> Result<Self, String> {
        cfg.validate()?;
        let k = cfg.k_total();
        let arms = (0..cfg.n_arms).map(|_| ArmState::new(k)).collect();
        let equi = cfg
            .scale_free
            .then(|| EquiState::new(cfg.n_features, cfg.n_arms));
        Ok(Self {
            arms,
            w_sum: 0.0,
            w_learned: 0.0,
            n_scored: 0,
            equi,
            work: BanditWork::default(),
            cfg,
        })
    }

    pub fn cfg(&self) -> &BanditCfg {
        &self.cfg
    }

    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// The decayed weight of the rows that taught an arm.
    pub fn learned_weight(&self) -> f64 {
        self.w_learned
    }

    /// Rows of positive weight stepped: the next step's draw index.
    pub fn n_scored(&self) -> u64 {
        self.n_scored
    }

    /// Each arm's raw-coordinate coefficients as the state stands.
    pub fn coefficients(&self) -> Vec<Vec<f64>> {
        let k = self.cfg.k_total();
        if !self.cfg.scale_free {
            return self
                .arms
                .iter()
                .map(|a| a.beta(k, self.cfg.ridge))
                .collect();
        }
        let eq = self.equi.as_ref().expect("scale_free bandit holds equi");
        let fit_icpt = self.cfg.fit_intercept;
        let mut active = Vec::with_capacity(self.cfg.n_features);
        let mut inv_s = Vec::with_capacity(self.cfg.n_features);
        let has_ctx = eq.fill_active(self.cfg.n_features, fit_icpt, 1.0, &mut active, &mut inv_s);
        let ak = active.len() + usize::from(fit_icpt);
        let (m_r, m_r_lo) = if fit_icpt && has_ctx {
            (eq.reward_mean, eq.reward_mean_lo)
        } else {
            (0.0, 0.0)
        };
        let mut arm_delta = Vec::with_capacity(active.len());
        let mut scratch = Vec::with_capacity(ak);
        let mut f = Factor::default();
        self.arms
            .iter()
            .enumerate()
            .map(|(a, st)| {
                let mut beta = vec![0.0; k];
                if !has_ctx || ak == 0 {
                    return beta;
                }
                let w_arm = eq.arm_weight_at(a, st.g);
                if fit_icpt && active.is_empty() {
                    beta[0] = if w_arm > 0.0 {
                        m_r + (w_arm / (self.cfg.ridge + w_arm))
                            * crate::comp::dev(st.d_rhs[0], m_r, m_r_lo)
                    } else {
                        m_r
                    };
                    return beta;
                }
                f.read_equi(
                    k,
                    ak,
                    fit_icpt,
                    self.cfg.ridge,
                    eq.per_row(st.g),
                    w_arm,
                    eq.arm_syy[a],
                    st,
                    eq,
                    &active,
                    &inv_s,
                    &mut arm_delta,
                    &mut scratch,
                    m_r,
                    m_r_lo,
                );
                let mut theta = f.u.clone();
                back_substitute(ak, &f.r, &mut theta);
                if fit_icpt {
                    let mut shift = 0.0;
                    for (pi, (&j, &inv)) in active.iter().zip(&inv_s).enumerate() {
                        let slope = theta[1 + pi] * inv;
                        beta[1 + j] = slope;
                        shift += eq.ctx.mean(j) * slope;
                    }
                    beta[0] = m_r + (theta[0] - shift);
                } else {
                    for (pi, (&j, &inv)) in active.iter().zip(&inv_s).enumerate() {
                        beta[j] = theta[pi] * inv;
                    }
                }
                beta
            })
            .collect()
    }

    #[inline]
    fn draw_stream(&self) -> DrawStream {
        DrawStream::new(self.cfg.seed, self.cfg.group_hash, self.cfg.slot)
    }

    #[inline]
    fn fill_z(&self, x: &[f64], z: &mut Vec<f64>) {
        z.clear();
        if self.cfg.fit_intercept {
            z.push(1.0);
        }
        z.extend_from_slice(x);
    }

    #[inline]
    fn arm_index(&self, y: &[Option<f64>]) -> Option<usize> {
        let v = y.get(1).copied().flatten()?;
        if v.is_finite() && v >= 0.0 && v.fract() == 0.0 && v < self.cfg.n_arms as f64 {
            Some(v as usize)
        } else {
            None
        }
    }

    /// Fill `work.z` with the active standardized query `u` for `scale_free`.
    fn fill_u_equi(
        &self,
        x: &[f64],
        eq: &EquiState,
        active: &[usize],
        inv_s: &[f64],
        z: &mut Vec<f64>,
    ) {
        z.clear();
        if self.cfg.fit_intercept {
            z.push(1.0);
            let (cm, cm_lo, _) = eq.ctx.parts();
            for (&j, &inv) in active.iter().zip(inv_s) {
                z.push(crate::comp::dev(x[j], cm[j], cm_lo[j]) * inv);
            }
        } else {
            for (&j, &inv) in active.iter().zip(inv_s) {
                z.push(x[j] * inv);
            }
        }
    }

    /// Score every arm into `out` at the row's own decay `lam` and draw
    /// index `n`, without moving the state.
    fn score_with(&self, x: &[f64], lam: f64, n: u64, work: &mut BanditWork, out: &mut Step) {
        let n_out = self.cfg.n_outputs();
        out.pred.clear();
        out.pred.resize(n_out, f64::NAN);
        out.n_eff = self.w_sum;
        out.extra = None;

        if self.w_learned < self.cfg.min_weight {
            return;
        }
        if self.cfg.scale_free {
            self.score_with_equi(x, lam, n, work, out);
        } else {
            self.score_with_legacy(x, lam, n, work, out);
        }
    }

    /// Legacy scoring path (`scale_free = false`, states saved before schema 74).
    fn score_with_legacy(
        &self,
        x: &[f64],
        lam: f64,
        n: u64,
        work: &mut BanditWork,
        out: &mut Step,
    ) {
        let k = self.cfg.k_total();
        let ridge = self.cfg.ridge;
        self.fill_z(x, &mut work.z);
        let BanditWork { z, t, factors, .. } = work;
        t.resize(k, 0.0);
        let stream = self.draw_stream();
        let mut normals = stream.reader(LANE_POLICY_NORMAL, n, 0);
        // `A >= ridge I`, so `sqrt(z' A^-1 z)` is at most this; past it is
        // rounding, which a factor of conditioning near `1/eps` can reach.
        let cap = norm(z) / ridge.sqrt();
        let mut best_arm = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for ((a, st), f) in self.arms.iter().enumerate().zip(factors.iter_mut()) {
            let g = st.g * lam;
            if f.at.to_bits() != g.to_bits() {
                f.read(k, ridge, g, st);
            }
            t.copy_from_slice(z);
            forward(k, &f.r, t);
            let mean: f64 = t.iter().zip(&f.u).map(|(ti, ui)| ti * ui).sum();
            let s = match self.cfg.policy {
                BanditPolicy::Linucb => {
                    if self.cfg.alpha > 0.0 {
                        let width = norm(t);
                        mean + self.cfg.alpha * if width > cap { cap } else { width }
                    } else {
                        mean
                    }
                }
                BanditPolicy::Lints => {
                    let mut dot = 0.0;
                    for &ti in t.iter() {
                        dot += ti * normals.next_normal();
                    }
                    let width = norm(t);
                    if width > cap {
                        dot *= cap / width;
                    }
                    mean + self.cfg.alpha * dot
                }
                BanditPolicy::EpsilonGreedy => mean,
            };
            if !s.is_finite() {
                out.pred.fill(f64::NAN);
                return;
            }
            out.pred[2 + a] = s;
            if s > best_score {
                best_score = s;
                best_arm = a;
            }
        }
        self.finish_choice(n, best_arm, best_score, out);
    }

    /// Pooled residual noise scale `sigma_hat = sqrt((sum_a RSS_a) / (W - sum_a df_a))`
    /// as the state stands (`None` until `W - sum_a df_a > 0` and `sum_a RSS_a > 0`,
    /// or on legacy pre-74 states).
    pub fn sigma_hat(&self) -> Option<f64> {
        self.sigma_hat_and_df_at(1.0).map(|(s, _)| s)
    }

    /// `(sigma_hat, nu = W - sum_a df_a)` at decay `lam`, without mutating `self`.
    pub(crate) fn sigma_hat_and_df_at(&self, lam: f64) -> Option<(f64, f64)> {
        if !self.cfg.scale_free {
            return None;
        }
        let eq = self.equi.as_ref()?;
        let k = self.cfg.k_total();
        let fit_icpt = self.cfg.fit_intercept;
        let ridge = self.cfg.ridge;
        let mut active = Vec::with_capacity(self.cfg.n_features);
        let mut inv_s = Vec::with_capacity(self.cfg.n_features);
        let has_ctx = eq.fill_active(self.cfg.n_features, fit_icpt, lam, &mut active, &mut inv_s);
        let ak = active.len() + usize::from(fit_icpt);
        if ak == 0 {
            return None;
        }
        let (m_r, m_r_lo) = if fit_icpt && has_ctx {
            (eq.reward_mean, eq.reward_mean_lo)
        } else {
            (0.0, 0.0)
        };
        let mut arm_delta = Vec::with_capacity(active.len());
        let mut scratch = Vec::with_capacity(ak);
        let mut f = Factor::default();
        let mut w_tot = 0.0_f64;
        let mut rss_tot = 0.0_f64;
        let mut df_tot = 0.0_f64;
        for (a, st) in self.arms.iter().enumerate() {
            let g = st.g * lam;
            let w_arm = eq.arm_weight_at(a, g);
            w_tot += w_arm;
            f.read_equi(
                k,
                ak,
                fit_icpt,
                ridge,
                eq.per_row(g),
                w_arm,
                eq.arm_syy[a],
                st,
                eq,
                &active,
                &inv_s,
                &mut arm_delta,
                &mut scratch,
                m_r,
                m_r_lo,
            );
            rss_tot += f.rss;
            df_tot += f.df;
        }
        let nu = w_tot - df_tot;
        if nu > 0.0 && nu.is_finite() && rss_tot > 0.0 && rss_tot.is_finite() {
            let v = rss_tot / nu;
            (v > 0.0 && v.is_finite()).then(|| (v.sqrt(), nu))
        } else {
            None
        }
    }

    /// Equivariant scale-free scoring path (schema 74).
    fn score_with_equi(&self, x: &[f64], lam: f64, n: u64, work: &mut BanditWork, out: &mut Step) {
        let eq = self.equi.as_ref().expect("scale_free bandit holds equi");
        let k = self.cfg.k_total();
        let fit_icpt = self.cfg.fit_intercept;
        let ridge = self.cfg.ridge;
        let has_ctx = eq.fill_active(
            self.cfg.n_features,
            fit_icpt,
            lam,
            &mut work.active,
            &mut work.inv_s,
        );
        let ak = work.active.len() + usize::from(fit_icpt);
        let (m_r, m_r_lo) = if fit_icpt && has_ctx {
            (eq.reward_mean, eq.reward_mean_lo)
        } else {
            (0.0, 0.0)
        };
        self.fill_u_equi(x, eq, &work.active, &work.inv_s, &mut work.z);

        let explores_by_width =
            matches!(self.cfg.policy, BanditPolicy::Linucb | BanditPolicy::Lints)
                && (self.cfg.alpha_auto || self.cfg.alpha > 0.0);
        let cap = if ak > 0 {
            norm(&work.z) / ridge.sqrt()
        } else {
            0.0
        };

        let BanditWork {
            z,
            t,
            active,
            inv_s,
            arm_delta,
            cached_df_bits,
            cached_alpha,
            factors,
            ..
        } = work;

        // Pass 1: refresh every arm's Cholesky factor (if stale) and accumulate
        // pooled residual sum of squares, effective degrees of freedom, and
        // least-pulled arm.
        let mut least_w_arm = 0usize;
        let mut least_w = f64::INFINITY;
        let mut w_tot = 0.0_f64;
        let mut rss_tot = 0.0_f64;
        let mut df_tot = 0.0_f64;
        for ((a, st), f) in self.arms.iter().enumerate().zip(factors.iter_mut()) {
            let g = st.g * lam;
            let w_arm = eq.arm_weight_at(a, g);
            if w_arm < least_w {
                least_w = w_arm;
                least_w_arm = a;
            }
            w_tot += w_arm;
            if ak > 0 {
                let g = eq.per_row(g);
                if f.at.to_bits() != g.to_bits() || f.ak != ak {
                    #[cfg(test)]
                    FACTOR_READS.with(|n| n.set(n.get() + 1));
                    f.read_equi(
                        k,
                        ak,
                        fit_icpt,
                        ridge,
                        g,
                        w_arm,
                        eq.arm_syy[a],
                        st,
                        eq,
                        active,
                        inv_s,
                        arm_delta,
                        t,
                        m_r,
                        m_r_lo,
                    );
                }
                rss_tot += f.rss;
                df_tot += f.df;
            }
        }

        let nu = w_tot - df_tot;
        let sigma_hat =
            if ak > 0 && nu > 0.0 && nu.is_finite() && rss_tot > 0.0 && rss_tot.is_finite() {
                let v = rss_tot / nu;
                (v > 0.0 && v.is_finite()).then(|| v.sqrt())
            } else {
                None
            };
        let alpha = if self.cfg.alpha_auto {
            if sigma_hat.is_some() {
                let df = nu.max(1.0);
                let df_bits = df.to_bits();
                if *cached_df_bits != df_bits {
                    let conf = self.cfg.confidence.unwrap_or(DEFAULT_BANDIT_CONFIDENCE);
                    let q = (1.0 - conf) / (2.0 * self.cfg.n_arms as f64);
                    *cached_alpha = crate::special::student_t_isf(q, df);
                    *cached_df_bits = df_bits;
                }
                *cached_alpha
            } else {
                0.0
            }
        } else {
            self.cfg.alpha
        };
        let identified = ak > 0 && sigma_hat.is_some();

        let stream = self.draw_stream();
        let mut normals = stream.reader(LANE_POLICY_NORMAL, n, 0);

        // Pass 2: score each arm using the cached factors and exact `sigma_hat`.
        let mut best_arm = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (a, f) in factors.iter().enumerate() {
            let (mean_c, raw_width, width) = if ak == 0 {
                (0.0, 0.0, 0.0)
            } else {
                t.clear();
                t.extend_from_slice(z);
                forward(ak, &f.r, t);
                let mc: f64 = t.iter().zip(&f.u).map(|(ti, ui)| ti * ui).sum();
                let rw = norm(t);
                let wd = if rw > cap { cap } else { rw };
                (mc, rw, wd)
            };
            let mean = m_r + mean_c;
            let s = match self.cfg.policy {
                BanditPolicy::Linucb => {
                    if let Some(sig) = sigma_hat
                        && alpha > 0.0
                        && ak > 0
                    {
                        mean + alpha * sig * width
                    } else {
                        mean
                    }
                }
                BanditPolicy::Lints => {
                    if let Some(sig) = sigma_hat
                        && alpha > 0.0
                        && ak > 0
                    {
                        let mut dot = 0.0;
                        for &ti in t.iter() {
                            dot += ti * normals.next_normal();
                        }
                        if raw_width > cap && raw_width > 0.0 {
                            dot *= cap / raw_width;
                        }
                        mean + alpha * sig * dot
                    } else {
                        mean
                    }
                }
                BanditPolicy::EpsilonGreedy => mean,
            };
            if !s.is_finite() {
                out.pred.fill(f64::NAN);
                return;
            }
            out.pred[2 + a] = s;
            if s > best_score {
                best_score = s;
                best_arm = a;
            }
        }
        if explores_by_width && !identified {
            best_arm = least_w_arm;
            best_score = out.pred[2 + best_arm];
        }
        self.finish_choice(n, best_arm, best_score, out);
    }

    /// Write `[chosen_arm, chosen_score]` (and `p_arm` for `EpsilonGreedy`).
    #[inline]
    fn finish_choice(&self, n: u64, best_arm: usize, best_score: f64, out: &mut Step) {
        if self.cfg.policy == BanditPolicy::EpsilonGreedy {
            let stream = self.draw_stream();
            let mut uniforms = stream.reader(LANE_POLICY_UNIFORM, n, 0);
            let coin = uniforms.next_u01();
            let explore_word = uniforms.next_word();
            let chosen = if coin < self.cfg.epsilon {
                below(explore_word, self.cfg.n_arms)
            } else {
                best_arm
            };
            let eps = self.cfg.epsilon;
            let k_arms = self.cfg.n_arms as f64;
            let prob = if chosen == best_arm {
                (1.0 - eps) + eps / k_arms
            } else {
                eps / k_arms
            };
            out.pred[0] = chosen as f64;
            out.pred[1] = out.pred[2 + chosen];
            out.pred[2 + self.cfg.n_arms] = prob;
        } else {
            out.pred[0] = best_arm as f64;
            out.pred[1] = best_score;
        }
    }

    /// [`OnlineModel::predict`] for a row with `ahead` rows of positive
    /// weight scored before it that the model has not stepped yet (a
    /// `predict` call's earlier rows, the rows an `embargo` holds): its
    /// draws sit at the step count plus `ahead`, so each such decision
    /// draws afresh. At `ahead = 0` it is the next step's read.
    pub fn predict_ahead(&self, x: &[f64], d_clock: f64, ahead: u64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut work = BanditWork::default();
        work.sized(self.cfg.k_total(), self.cfg.n_features, self.cfg.n_arms);
        let mut out = Step::default();
        let lam = self.cfg.decay.factor(d_clock);
        self.score_with(
            x,
            lam,
            self.n_scored.wrapping_add(ahead),
            &mut work,
            &mut out,
        );
        out
    }
}

impl OnlineModel for Bandit {
    fn step_row_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        let age = self.work.row_age.take();
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            *out = refused;
            return;
        }
        let k = self.cfg.k_total();
        let mut work = std::mem::take(&mut self.work);
        work.sized(k, self.cfg.n_features, self.cfg.n_arms);
        let lam = self.cfg.decay.factor(d_clock);
        self.score_with(x, lam, self.n_scored, &mut work, out);

        let learned = if weight > 0.0 {
            y.first()
                .copied()
                .flatten()
                .filter(|&v| crate::usable(v))
                .and_then(|r| self.arm_index(y).map(|a| (r, a)))
        } else {
            None
        };

        if lam != 1.0 {
            for arm in &mut self.arms {
                arm.g *= lam;
            }
        }
        self.w_sum *= lam;
        self.w_learned *= lam;
        if let Some(eq) = &mut self.equi
            && learned.is_none()
            && lam != 1.0
        {
            eq.ctx.update(x, lam, 0.0);
            if eq.ctx.n_eff() < f64::MIN_POSITIVE {
                // A subnormal remaining weight is forgotten (matches lam == 0.0
                // so a subsequent row cannot inherit a 1e-323 ghost variance).
                eq.ctx.set_n_eff(0.0);
                eq.reward_mean = 0.0;
                eq.reward_mean_lo = 0.0;
                eq.own_size = 1.0;
            }
        }

        if weight > 0.0 {
            self.w_sum += weight;
            self.n_scored = self.n_scored.wrapping_add(1);
            if let Some((r, a)) = learned {
                if self.cfg.scale_free {
                    let eq = self.equi.as_mut().expect("scale_free bandit holds equi");
                    let g_prev = self.arms[a].g;
                    let prev_aw = g_prev * eq.arm_w[a];
                    if self.cfg.fit_intercept {
                        self.arms[a].fold_centred(
                            k,
                            x,
                            weight,
                            r,
                            &mut work.dx,
                            &mut eq.arm_syy[a],
                        );
                    } else {
                        if prev_aw < f64::MIN_POSITIVE {
                            self.arms[a].d_info.fill(0.0);
                            self.arms[a].d_rhs.fill(0.0);
                            eq.arm_syy[a] = weight * (r * r);
                        } else {
                            eq.arm_syy[a] = g_prev * eq.arm_syy[a] + weight * (r * r);
                        }
                        self.arms[a].fold(k, x, weight, r);
                    }
                    eq.arm_w[a] = if prev_aw < f64::MIN_POSITIVE {
                        weight
                    } else {
                        prev_aw + weight
                    };
                    let w_ctx_old = lam * eq.ctx.n_eff();
                    if w_ctx_old < f64::MIN_POSITIVE {
                        eq.reward_mean = r;
                        eq.reward_mean_lo = 0.0;
                        eq.ctx.update(x, 0.0, weight);
                        eq.own_size = age.map_or(weight, |a| weight / a);
                    } else {
                        eq.own_size = match age {
                            None => crate::own_size::after(eq.own_size, w_ctx_old, weight),
                            Some(a) => {
                                crate::own_size::after_late(eq.own_size, w_ctx_old, weight, a)
                            }
                        };
                        let w_ctx_new = w_ctx_old + weight;
                        let a_sh = w_ctx_old / w_ctx_new;
                        let b_sh = weight / w_ctx_new;
                        let dr = crate::comp::dev(r, eq.reward_mean, eq.reward_mean_lo);
                        crate::comp::step_toward(
                            &mut eq.reward_mean,
                            &mut eq.reward_mean_lo,
                            r,
                            dr,
                            a_sh,
                            b_sh,
                        );
                        eq.ctx.update(x, lam, weight);
                    }
                    // Pooled moments moved: invalidate every arm's cached factor.
                    for f in &mut work.factors {
                        f.at = f64::NAN;
                    }
                } else {
                    self.fill_z(x, &mut work.z);
                    self.arms[a].fold(k, &work.z, weight, r);
                    work.factors[a].at = f64::NAN;
                }
                self.w_learned += weight;
            }
        }
        self.work = work;
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        self.predict_ahead(x, d_clock, 0)
    }

    fn hold_row_age(&mut self, age: f64, _clock: f64) {
        self.work.row_age = (age > 0.0 && age < 1.0).then_some(age);
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }

    fn n_targets(&self) -> usize {
        2
    }

    fn n_outputs(&self) -> usize {
        self.cfg.n_outputs()
    }

    fn state(&self) -> State {
        State::new(ModelState::Bandit(Box::new(self.clone())))
    }

    fn restore(state: &State) -> Result<Self, StateError> {
        check_schema(state)?;
        let m = match &state.model {
            ModelState::Bandit(b) => (**b).clone(),
            other => {
                return Err(StateError::WrongModel {
                    expected: "bandit",
                    found: other.kind(),
                });
            }
        };
        crate::model::check_cfg("bandit", m.cfg.validate())?;
        let k = m.cfg.k_total();
        let tri = packed_len(k);
        if m.arms.len() != m.cfg.n_arms {
            return Err(crate::model::damaged(
                "bandit",
                "its arm states have the wrong shape",
            ));
        }
        for w in [m.w_sum, m.w_learned] {
            if !(w.is_finite() && w >= 0.0) {
                return Err(crate::model::damaged(
                    "bandit",
                    "its accumulated weight is not a non-negative finite number",
                ));
            }
        }
        for arm in &m.arms {
            if arm.d_info.len() != tri || arm.d_rhs.len() != k {
                return Err(crate::model::damaged(
                    "bandit",
                    "its running sums have the wrong shape",
                ));
            }
            if !arm.d_info.iter().all(|v| v.is_finite()) || !arm.d_rhs.iter().all(|v| v.is_finite())
            {
                return Err(crate::model::damaged(
                    "bandit",
                    "its running sums contain a non-finite number",
                ));
            }
            if !(0.0..=1.0).contains(&arm.g) {
                return Err(crate::model::damaged(
                    "bandit",
                    "an arm's decay since its last pull is not between 0 and 1",
                ));
            }
            if (0..k).any(|i| arm.d_info[base(k, i) + i] < 0.0) {
                return Err(crate::model::damaged(
                    "bandit",
                    "its information matrix has a negative diagonal",
                ));
            }
        }
        match (m.cfg.scale_free, &m.equi) {
            (true, Some(eq)) => {
                if eq.ctx.k() != m.cfg.n_features
                    || eq.arm_w.len() != m.cfg.n_arms
                    || eq.arm_syy.len() != m.cfg.n_arms
                {
                    return Err(crate::model::damaged(
                        "bandit",
                        "its pooled context and arm-weight state has the wrong shape",
                    ));
                }
                if !eq.reward_mean.is_finite()
                    || !eq.reward_mean_lo.is_finite()
                    || !eq.arm_w.iter().all(|w| w.is_finite() && *w >= 0.0)
                    || !eq.arm_syy.iter().all(|s| s.is_finite() && *s >= 0.0)
                    || !(eq.own_size.is_finite() && eq.own_size > 0.0)
                {
                    return Err(crate::model::damaged(
                        "bandit",
                        "its pooled noise or arm-weight state contains an invalid number",
                    ));
                }
            }
            (true, None) | (false, Some(_)) => {
                return Err(crate::model::damaged(
                    "bandit",
                    "its pooled standardization state does not match its configuration",
                ));
            }
            (false, None) => {}
        }
        let mut m = m;
        m.work = BanditWork::default();
        Ok(m)
    }
}

#[cfg(test)]
#[path = "bandit/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "bandit/equi_tests.rs"]
mod equi_tests;

#[cfg(test)]
#[path = "bandit/choice_tests.rs"]
mod choice_tests;
#[cfg(test)]
#[path = "bandit/survivor_tests.rs"]
mod survivor_tests;

#[cfg(test)]
#[path = "bandit/wide_query_tests.rs"]
mod wide_query_tests;
