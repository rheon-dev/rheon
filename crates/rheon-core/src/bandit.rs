//! Contextual linear bandits with an undecayed ridge prior.
//!
//! Each arm `a in 0..K` keeps the information its rows gave, decayed, apart
//! from its prior, so that forgetting the data returns an arm to the prior
//! and never past it (discounted LinUCB, Russac, Vernade and Cappé 2019):
//!
//! ```text
//! A_a = ridge I + g_a D_a,    b_a = g_a d_a
//! D_a = sum over the arm's rows s, to its last pull, of lam^(pull - s) w_s z_s z_s'
//! d_a = the same sum of lam^(pull - s) w_s y_s z_s
//! g_a = lam^(clock since the arm's last pull)
//! beta_a = A_a^-1 b_a
//! ```
//!
//! where `z = [1, x]` when `fit_intercept` is true and `z = x` otherwise.
//! `D_a`'s eigendecomposition `D_a = V diag(e) V'` (Householder and implicit
//! QL, computed afresh from `D_a` at each pull and on load, so a loaded model
//! reads the same bits as one that ran on) gives every read at any `g` in
//! `O(k^2)`:
//!
//! ```text
//! p_i = v_i' z,   c_i = v_i' d_a,   h_i = g e_i + ridge
//! z' beta_a      = sum_i p_i g c_i / h_i
//! z' A_a^-1 z    = sum_i p_i^2 / h_i     (at most ||z||^2 / ridge)
//! ```
//!
//! A row is scored at the information decayed over its own step, `g_a
//! lam(d)`, so a clock gap widens that row's exploration. Then:
//!
//! ```text
//! every row:            g_a <- lam g_a for every arm
//! learned row (logged arm a, reward y, weight w > 0):
//!     D_a <- g_a D_a + w z z',  d_a <- g_a d_a + w y z,  g_a <- 1
//! ```
//!
//! Each arm is scored by the configured [`BanditPolicy`]:
//!
//! - [`BanditPolicy::Linucb`] (Li et al. 2010):
//!   `s_a = z' beta_a + alpha sqrt(z' A_a^-1 z)` (ties keep the lowest arm).
//! - [`BanditPolicy::Lints`] (Agrawal and Goyal 2013): `s_a = z' beta~_a` with
//!   `beta~_a ~ N(beta_a, alpha^2 A_a^-1)`, drawn as
//!   `z' beta_a + alpha sum_i (p_i / sqrt(h_i)) eps_i`, `eps ~ N(0, I)` from
//!   Philox4x64-10 lane 1.
//! - [`BanditPolicy::EpsilonGreedy`]: `s_a = z' beta_a`; with probability
//!   `epsilon` (Philox lane 0) an arm uniformly, else `argmax_a s_a`, and the
//!   probability that decision gave the chosen arm
//!   (`1 - epsilon + epsilon / K` for the greedy arm, `epsilon / K` otherwise).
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

use crate::Decay;
use crate::model::{ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::philox::{DrawStream, LANE_POLICY_NORMAL, LANE_POLICY_UNIFORM, below};

/// Default per-group state cap for [`Bandit`]: 256 KiB.
pub const BANDIT_MAX_STATE_BYTES: u64 = crate::clock_span::DEFAULT_STATE_BYTES;

/// Exploration policy for [`Bandit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BanditPolicy {
    /// Disjoint LinUCB (Li et al. 2010): `z' beta_a + alpha * sqrt(z' A_a^-1 z)`.
    #[default]
    Linucb,
    /// Disjoint Linear Thompson Sampling (Agrawal and Goyal 2013).
    Lints,
    /// Linear epsilon-greedy over per-arm ridge expectations.
    EpsilonGreedy,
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
    pub alpha: f64,
    /// Uniform exploration probability for `EpsilonGreedy` (`[0, 1]`).
    pub epsilon: f64,
    /// Prior strength `A_0 = ridge * I` (`> 0`), never decayed.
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
    /// `D` (upper triangle), `d` and `g`, and the eigendecomposition read
    /// from `D` (`k` eigenvalues, `k^2` eigenvector entries, `k`
    /// projections of `d`), all doubles; and the two weights and the draw
    /// count.
    pub fn state_bytes(&self) -> u64 {
        let k = self.k_total() as u64;
        let tri = k.saturating_mul(k.saturating_add(1)) / 2;
        let per_arm = tri
            .saturating_add(k.saturating_mul(k))
            .saturating_add(k.saturating_mul(3))
            .saturating_add(1)
            .saturating_mul(8);
        (self.n_arms as u64)
            .saturating_mul(per_arm)
            .saturating_add(24)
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
        match self.policy {
            BanditPolicy::Linucb | BanditPolicy::Lints => {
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
            if cap > 0 && cap <= crate::clock_span::STATE_BYTES_CEILING && bytes > cap {
                no.refuse(format!(
                    "bandit: state holds {bytes} bytes for {} arms and {} terms, past \
                     max_state_bytes of {cap}. Lower the number of arms or features, or raise \
                     max_state_bytes.",
                    self.n_arms,
                    self.k_total()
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

/// The most implicit QL iterations one eigenvalue takes. Convergence is
/// cubic, and EISPACK's `tql2` settles each eigenvalue in one or two: a
/// bound on a loop, not on data.
const MAX_QL_ITERATIONS: usize = 64;

/// The eigendecomposition of an arm's `D`, read from it and never saved.
#[derive(Debug, Clone, Default, PartialEq)]
struct Eigen {
    /// Eigenvalues `e_i`, clamped at 0 (`D` is positive semidefinite).
    e: Vec<f64>,
    /// Eigenvectors, column `i` at `v[i * k..(i + 1) * k]`.
    v: Vec<f64>,
    /// `c_i = v_i' d`.
    c: Vec<f64>,
}

/// `sqrt(a^2 + b^2)` without overflow or underflow, by IEEE arithmetic and
/// `sqrt` alone: the same bits on every platform, where `f64::hypot` is the
/// platform's.
#[inline]
fn pythag(a: f64, b: f64) -> f64 {
    let (a, b) = (a.abs(), b.abs());
    let (big, small) = if a >= b { (a, b) } else { (b, a) };
    if big == 0.0 {
        return 0.0;
    }
    let r = small / big;
    big * (1.0 + r * r).sqrt()
}

/// `D = V diag(e) V'` for the symmetric `D` held as a packed upper triangle:
/// Householder's reduction to tridiagonal form and the implicit QL
/// iteration (EISPACK's `tred2` and `tql2`, in JAMA's form), `O(k^3)` with
/// no sweeps to count. IEEE arithmetic and `sqrt` alone, so the same bits on
/// every platform. `a` is scratch: `V` row-major, then the off-diagonal.
fn symmetric_eigen(k: usize, packed: &[f64], a: &mut Vec<f64>, out: &mut Eigen) {
    a.clear();
    a.resize(k * k + k, 0.0);
    let (a, e) = a.split_at_mut(k * k);
    out.v.clear();
    out.v.resize(k * k, 0.0);
    out.e.clear();
    out.e.resize(k, 0.0);
    if k == 0 {
        return;
    }
    // `a` is held transposed, row `j` at `a[j * k..]` the column `j` of
    // JAMA's form: every inner loop of the reduction then runs along a
    // contiguous slice, with the same operations in the same order (review
    // 584 M7b: the bits are the strided form's, held by a test).
    for i in 0..k {
        for j in i..k {
            let x = packed[base(k, i) + j];
            a[j * k + i] = x;
            a[i * k + j] = x;
        }
    }
    let d = &mut out.e;
    // tred2: Householder reduction to tridiagonal form, accumulated in `a`.
    for j in 0..k {
        d[j] = a[j * k + (k - 1)];
    }
    for i in (1..k).rev() {
        let mut scale = 0.0;
        let mut h = 0.0;
        for dk in &d[..i] {
            scale += dk.abs();
        }
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = a[j * k + (i - 1)];
                a[j * k + i] = 0.0;
                a[i * k + j] = 0.0;
            }
        } else {
            for dk in &mut d[..i] {
                *dk /= scale;
                h += *dk * *dk;
            }
            let mut f = d[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            e[..i].fill(0.0);
            for j in 0..i {
                f = d[j];
                a[i * k + j] = f;
                let row = &a[j * k..j * k + i];
                g = e[j] + row[j] * f;
                for ((em, &am), &dm) in e[j + 1..i].iter_mut().zip(&row[j + 1..]).zip(&d[j + 1..i])
                {
                    g += am * dm;
                    *em += am * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            for j in 0..i {
                f = d[j];
                g = e[j];
                let row = &mut a[j * k + j..j * k + i];
                for ((am, &em), &dm) in row.iter_mut().zip(&e[j..i]).zip(&d[j..i]) {
                    *am -= f * em + g * dm;
                }
                d[j] = a[j * k + (i - 1)];
                a[j * k + i] = 0.0;
            }
        }
        d[i] = h;
    }
    for i in 0..k - 1 {
        a[i * k + (k - 1)] = a[i * k + i];
        a[i * k + i] = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            let (lo, hi) = a.split_at_mut((i + 1) * k);
            let next = &hi[..=i];
            for (dm, &x) in d[..=i].iter_mut().zip(next) {
                *dm = x / h;
            }
            for j in 0..=i {
                let row = &mut lo[j * k..j * k + i + 1];
                let g = next.iter().zip(row.iter()).fold(0.0, |g, (x, y)| g + x * y);
                for (x, &dm) in row.iter_mut().zip(&d[..=i]) {
                    *x -= g * dm;
                }
            }
        }
        a[(i + 1) * k..(i + 1) * k + i + 1].fill(0.0);
    }
    for j in 0..k {
        d[j] = a[j * k + (k - 1)];
        a[j * k + (k - 1)] = 0.0;
    }
    a[(k - 1) * k + (k - 1)] = 1.0;
    e[0] = 0.0;
    // The eigenvectors as columns, each contiguous, for the QL rotations:
    // the transposed `a` is already that layout.
    out.v.copy_from_slice(a);
    let v = &mut out.v;
    // tql2: the implicit QL iteration on the tridiagonal (d, e).
    for i in 1..k {
        e[i - 1] = e[i];
    }
    e[k - 1] = 0.0;
    let mut f = 0.0;
    let mut tst1 = 0.0_f64;
    let eps = f64::EPSILON;
    for l in 0..k {
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < k - 1 && e[m].abs() > eps * tst1 {
            m += 1;
        }
        if m > l {
            for _ in 0..MAX_QL_ITERATIONS {
                let mut g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = pythag(p, 1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let mut h = g - d[l];
                for di in &mut d[l + 2..] {
                    *di -= h;
                }
                f += h;
                p = d[m];
                let mut c = 1.0;
                let mut c2 = c;
                let mut c3 = c;
                let el1 = e[l + 1];
                let mut s = 0.0;
                let mut s2 = 0.0;
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = pythag(p, e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    let (lo, hi) = v.split_at_mut((i + 1) * k);
                    let (vi, vi1) = (&mut lo[i * k..], &mut hi[..k]);
                    for (x, y) in vi.iter_mut().zip(vi1.iter_mut()) {
                        let hy = *y;
                        *y = s * *x + c * hy;
                        *x = c * *x - s * hy;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= eps * tst1 {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = 0.0;
    }
    for x in d.iter_mut() {
        // `D` is positive semidefinite: a negative eigenvalue is rounding.
        *x = x.max(0.0);
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ArmState {
    /// Packed upper triangle of the decayed data information `D` as of the
    /// arm's last pull.
    d_info: Vec<f64>,
    /// The decayed data right-hand side `d` as of the arm's last pull.
    d_rhs: Vec<f64>,
    /// The decay since the arm's last pull, `g` in `[0, 1]`.
    g: f64,
    #[serde(skip)]
    eig: Eigen,
}

impl ArmState {
    fn new(k: usize) -> Self {
        let mut arm = Self {
            d_info: vec![0.0; packed_len(k)],
            d_rhs: vec![0.0; k],
            g: 1.0,
            eig: Eigen::default(),
        };
        arm.decompose(k, &mut Vec::new());
        arm
    }

    /// Read `D`'s eigendecomposition and `c = V' d` afresh from the state.
    fn decompose(&mut self, k: usize, scratch: &mut Vec<f64>) {
        symmetric_eigen(k, &self.d_info, scratch, &mut self.eig);
        self.eig.c.clear();
        self.eig.c.resize(k, 0.0);
        for i in 0..k {
            let col = &self.eig.v[i * k..(i + 1) * k];
            self.eig.c[i] = col.iter().zip(&self.d_rhs).map(|(v, d)| v * d).sum();
        }
    }

    /// `D <- g D + w z z'`, `d <- g d + w y z`, `g <- 1`.
    fn fold(&mut self, k: usize, z: &[f64], w: f64, y: f64, scratch: &mut Vec<f64>) {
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
        self.decompose(k, scratch);
    }

    /// `p = V' z` into `p`.
    #[inline]
    fn project(&self, k: usize, z: &[f64], p: &mut [f64]) {
        for (i, pi) in p.iter_mut().enumerate() {
            let col = &self.eig.v[i * k..(i + 1) * k];
            *pi = col.iter().zip(z).map(|(v, x)| v * x).sum();
        }
    }

    /// `z' beta` at decay `g` from `p = V' z`.
    #[inline]
    fn mean(&self, g: f64, ridge: f64, p: &[f64]) -> f64 {
        if g == 0.0 {
            return 0.0;
        }
        p.iter()
            .zip(&self.eig.e)
            .zip(&self.eig.c)
            .map(|((pi, ei), ci)| pi * (g * ci) / (g * ei + ridge))
            .sum()
    }

    /// `t_i = p_i / sqrt(g e_i + ridge)` in place: `z' A^-1 z = ||t||^2`.
    #[inline]
    fn whiten(&self, g: f64, ridge: f64, p: &mut [f64]) {
        for (pi, ei) in p.iter_mut().zip(&self.eig.e) {
            *pi /= (g * ei + ridge).sqrt();
        }
    }

    /// The coefficients `beta = sum_i v_i g c_i / (g e_i + ridge)`.
    fn beta(&self, k: usize, ridge: f64) -> Vec<f64> {
        let g = self.g;
        let mut beta = vec![0.0; k];
        if g == 0.0 {
            return beta;
        }
        for i in 0..k {
            let f = g * self.eig.c[i] / (g * self.eig.e[i] + ridge);
            for (b, v) in beta.iter_mut().zip(&self.eig.v[i * k..(i + 1) * k]) {
                *b += v * f;
            }
        }
        beta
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

/// Reusable per-row scratch buffers (never serialized).
#[derive(Clone, Default)]
struct BanditWork {
    z: Vec<f64>,
    p: Vec<f64>,
    eigen: Vec<f64>,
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
    #[serde(skip)]
    work: BanditWork,
}

impl Bandit {
    pub fn new(cfg: BanditCfg) -> Result<Self, String> {
        cfg.validate()?;
        let k = cfg.k_total();
        let arms = (0..cfg.n_arms).map(|_| ArmState::new(k)).collect();
        Ok(Self {
            arms,
            w_sum: 0.0,
            w_learned: 0.0,
            n_scored: 0,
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

    /// Each arm's coefficients as the state stands.
    pub fn coefficients(&self) -> Vec<Vec<f64>> {
        let k = self.cfg.k_total();
        self.arms
            .iter()
            .map(|a| a.beta(k, self.cfg.ridge))
            .collect()
    }

    #[inline]
    fn draw_stream(&self) -> DrawStream {
        DrawStream::new(self.cfg.seed, self.cfg.group_hash, self.cfg.slot)
    }

    #[inline]
    fn fill_z(&self, x: &[f64], z: &mut [f64]) {
        if self.cfg.fit_intercept {
            z[0] = 1.0;
            z[1..].copy_from_slice(x);
        } else {
            z.copy_from_slice(x);
        }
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

    /// Score every arm into `out` at the row's own decay `lam` and draw
    /// index `n`, without moving the state.
    fn score_with(
        &self,
        x: &[f64],
        lam: f64,
        n: u64,
        z: &mut [f64],
        p: &mut [f64],
        out: &mut Step,
    ) {
        let n_out = self.cfg.n_outputs();
        out.pred.clear();
        out.pred.resize(n_out, f64::NAN);
        out.n_eff = self.w_sum;
        out.extra = None;

        if self.w_learned < self.cfg.min_weight {
            return;
        }

        let k = self.cfg.k_total();
        let ridge = self.cfg.ridge;
        self.fill_z(x, z);
        let stream = self.draw_stream();
        let mut normals = stream.reader(LANE_POLICY_NORMAL, n, 0);
        let mut best_arm = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (a, st) in self.arms.iter().enumerate() {
            let g = st.g * lam;
            st.project(k, z, p);
            let mean = st.mean(g, ridge, p);
            let s = match self.cfg.policy {
                BanditPolicy::Linucb => {
                    if self.cfg.alpha > 0.0 {
                        st.whiten(g, ridge, p);
                        mean + self.cfg.alpha * norm(p)
                    } else {
                        mean
                    }
                }
                BanditPolicy::Lints => {
                    st.whiten(g, ridge, p);
                    let mut dot = 0.0;
                    for &ti in p.iter() {
                        dot += ti * normals.next_normal();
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
        if self.cfg.policy == BanditPolicy::EpsilonGreedy {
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
        let k = self.cfg.k_total();
        let mut z = vec![0.0; k];
        let mut p = vec![0.0; k];
        let mut out = Step::default();
        let lam = self.cfg.decay.factor(d_clock);
        self.score_with(
            x,
            lam,
            self.n_scored.wrapping_add(ahead),
            &mut z,
            &mut p,
            &mut out,
        );
        out
    }
}

impl OnlineModel for Bandit {
    fn step_into(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        weight: f64,
        out: &mut Step,
    ) {
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            *out = refused;
            return;
        }
        let k = self.cfg.k_total();
        let mut work = std::mem::take(&mut self.work);
        work.z.resize(k, 0.0);
        work.p.resize(k, 0.0);
        let lam = self.cfg.decay.factor(d_clock);
        self.score_with(x, lam, self.n_scored, &mut work.z, &mut work.p, out);

        if lam != 1.0 {
            for arm in &mut self.arms {
                arm.g *= lam;
            }
        }
        self.w_sum *= lam;
        self.w_learned *= lam;
        if weight > 0.0 {
            self.w_sum += weight;
            self.n_scored = self.n_scored.wrapping_add(1);
            let reward = y.first().copied().flatten().filter(|&v| crate::usable(v));
            if let (Some(r), Some(a)) = (reward, self.arm_index(y)) {
                self.fill_z(x, &mut work.z);
                self.arms[a].fold(k, &work.z, weight, r, &mut work.eigen);
                self.w_learned += weight;
            }
        }
        self.work = work;
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        self.predict_ahead(x, d_clock, 0)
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
        let mut m = m;
        let mut scratch = Vec::new();
        for arm in &mut m.arms {
            arm.decompose(k, &mut scratch);
        }
        m.work = BanditWork::default();
        Ok(m)
    }
}

#[cfg(test)]
#[path = "bandit/tests.rs"]
mod tests;
