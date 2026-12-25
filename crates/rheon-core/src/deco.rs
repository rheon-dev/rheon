//! `deco`: dynamic equicorrelation (Engle & Kelly), `O(m)` a row.
//!
//! A correlation matrix of `n` series has `n(n−1)/2` free entries, and a
//! stream cannot keep them all moving without `O(n²)` a row. DECO replaces
//! them with **one** number, the average pairwise correlation, and estimates
//! it from a scalar recursion. `blocks` generalises that to one number per
//! block and one per pair of blocks — still `O(n + K²)` a row.
//!
//! Equation and lemma numbers are those of the open working paper, Engle and
//! Kelly, "Dynamic Equicorrelation", NYU FIN-08-038 (2008).
//!
//! # The row estimate
//!
//! The row is standardised against the *pre-row* moments of an [`EwDiag`],
//! `r_i = (x_i − m_i)/√v_i`, and the diag is then updated with it. From
//! `S₁ = Σᵢ rᵢ` and `S₂ = Σᵢ rᵢ²` over the `n` features, the row's
//! equicorrelation estimate `u` is their eq. 20, the LDECO update:
//!
//! ```text
//! u = (S₁² − S₂) / ((n − 1)·S₂) = A / V
//! A = (S₁² − S₂) / (n(n − 1))   = mean_{i≠j} rᵢrⱼ
//! V = S₂ / n                    = mean_i rᵢ²
//! ```
//!
//! in `[−1/(n−1), 1]`, both ends reached: every standardised value equal
//! gives 1, and a row summing to 0 gives `−1/(n−1)` (their Lemma 2.3 proves
//! the bounds). Their Lemma 2.4 reads `u` and `V` as the one-row Gaussian
//! maximum-likelihood estimates of `(ρ, σ²)` under the equicovariance
//! `σ²((1 − ρ)I + ρJ)`. With blocks it is the same ratio, restricted:
//!
//! ```text
//! u_A  = (S₁ₐ² − S₂ₐ) / ((n_A − 1)·S₂ₐ) = A_A / V_A          (within block A)
//! u_AB = S₁ₐ·S₁_B / √(n_A·n_B·S₂ₐ·S₂_B) = C_AB / √(V_A·V_B)  (between A and B)
//! C_AB = S₁ₐ·S₁_B / (n_A·n_B)                                (the mean cross product)
//! ```
//!
//! # The level
//!
//! `u` is a ratio of two averages over one row, so its mean is not `ρ`: it
//! reads toward zero (`E[u]` is 1/3 at a true 0.6 for two series, about
//! 0.41 for a wide row, and `ρ·n/(n + 2)` near zero, by the exact Gaussian
//! expectation), and the bias does not shrink with the number of series or
//! with the half-life, since a wide row still sees one draw of the common
//! factor and a long half-life averages the same biased ratio. The paper
//! says as much ("`u_t` is a ratio of correlated random variables and hence
//! downward biased"). So the level `ρ` averages the numerator and the
//! denominator and takes their ratio, on the model's clock with decay factor
//! `λ` and row weight `w`, each mean the exponentially weighted one:
//!
//! ```text
//! W' = λW + w,  b = w/W',  Ā' = Ā + b·(A − Ā),  V̄' = V̄ + b·(V − V̄)
//! "ew":      ρ_A = Ā_A / V̄_A                ρ_AB = C̄_AB / √(V̄_A·V̄_B)
//! "linear":  N' = (1 − α − β)·Ā' + α·A + β·N,   D' = (1 − α − β)·V̄' + α·V + β·D
//!            ρ_A = N_A / D_A                ρ_AB = N_AB / √(D_A·D_B)
//! ```
//!
//! (A pair keeps its own `V̄_A`, `V̄_B`, `D_A` and `D_B`, over the rows it
//! learned from.) `"ew"` is the weighted Gaussian maximum-likelihood estimate
//! of `ρ` under the equicovariance model over the weighted window: Lemma
//! 2.4 with the sums taken over the window instead of one row. `"linear"` is
//! the DCC recursion of `Q` (their eq. 5, with correlation targeting) averaged
//! over its off-diagonal and its diagonal, so `N` is the mean off-diagonal
//! `q_ij` and `D` the mean `q_ii`; the paper's DECO-DCC level (eq. 7, the mean
//! of `q_ij/√(q_ii·q_jj)` over the full `n × n` `Q`, `O(n²)` a row) differs
//! from `N/D` only through the spread of `Q`'s diagonal: by 0.001 to 0.003
//! on average on equicorrelated Gaussian streams of 3 to 30 series at
//! `α = 0.05, β = 0.9` (`tests/test_second_opinion_deco.py`). Both stay in bounds by construction:
//! every row has `−V/(n−1) ≤ A ≤ V` and `|C_AB| ≤ √(V_A·V_B)`, and a weighted
//! mean, or a recursion with non-negative weights summing to 1, keeps both.
//! Both cancel a common error in the variances' scale, which the mean of `u`
//! does not.
//!
//! `"ew"` runs on the clock; `"linear"` steps once per row, as a DCC model's
//! recursion does, so a gap capped at `gap_cap` moves `ρ` by one row's
//! `α` share, as a millisecond does. `α + β < 1` is required, and the
//! intercept is the targeted `(1 − α − β)·Ā'`, which removes a free parameter
//! a streaming model has no sample to fit; with `N` and `D` the targets are
//! the means a correlation is read from, so the level settles at the
//! equicorrelation and not at the mean of `u`.
//!
//! # The standardiser's warm-up
//!
//! A row standardised against a variance resting on a few rows is heavy
//! tailed: under Gaussian rows, `rᵢ` is Student-t with `ν` degrees of
//! freedom, `ν = n_e − 1`, where `n_e = (Σw)²/Σw²` is Kish's effective size
//! of the standardiser's weights (the one less is its mean's; exact for
//! equal weights). Its fourth moment, and so the variance of what the row
//! adds to `Ā` and `V̄`, exists only for `ν > 4`; below it one row's square
//! can outweigh the window. So the level learns only from rows whose
//! standardiser has `n_e > 5`; before that a row ages the level's weights
//! and teaches it nothing, and while no value has a level the row's outputs
//! say why (`below_warm_rows` in a bank). The condition reads the weights,
//! not a count of rows: a row of no weight leaves it where it was, and a
//! decay that leaves fewer than five effective rows -- a half-life under
//! 1.71 rows in steady state, or a gap that takes the history -- holds the
//! level until the standardiser has them again. `u` is reported from the
//! first row the standardiser has a variance.
//!
//! # A state from before the ratio
//!
//! A state saved by a build of schema 71 or earlier kept `ρ` as the
//! exponentially weighted mean of `u` (`"ew"`), or the linear recursion on
//! `u` targeted at that mean (`"linear"`), learning from every row. Neither
//! the numerators nor the denominators the ratio needs are in it, so it
//! loads with its level restarted (the user's "Switch, restarting the
//! level", 2026-11-22; CLAUDE.md rule 5's twenty-sixth exception): the
//! standardiser, and with it `u`, keeps its history to the bit; the level's
//! means, weights and `"linear"`'s `N` and `D` start empty, `ρ` is NaN, and
//! the level relearns from the next rows under the warm-up above. The
//! standardiser's `Σw²/(Σw)²` is not in such a state either, and is taken
//! as 1, one effective row, the cold side: its recursion then reaches a
//! fifth in about 1.2 half-lives of rows at a steady rate, where a state of
//! this build carries on at once.
//!
//! # A column with no spread
//!
//! A column whose variance is exactly zero -- one constant from its first
//! row, the only way an EW variance is exactly zero -- has no standardised
//! value, and is left out of its block's sums, so `n_A` above counts the
//! columns that have one (docs/PLAN.md task 115 (h)). Its block reads the
//! correlation among its other columns, and so does a pair it is in; a
//! block left with fewer than two has no `u_A` on the row, and a pair with
//! an empty side no `u_AB`. Each correlation value keeps its own weight
//! `W`: a value with no estimate on a row learns nothing and does not
//! decay, while the others learn. So while a column is flat, its block reads
//! what the model without that column reads, to the bit. `loglik` needs
//! every column, and is NaN on such a row. Until the decision, a row with
//! any such column taught no value anything.
//!
//! A feature that is not usable -- not a number, infinite, or past the
//! input bound -- is not a flat column. The row takes the rule every model
//! keeps (`OnlineModel`): it reports nothing, `u`, `rho` and `loglik` all
//! NaN, and is learned as a row of no weight, which teaches no value and not
//! the standardiser, whose moments a NaN would never leave, and ages the
//! weights as any row of no weight does (task 183). Task 182 read it as a
//! row with that column missing, `u` and `rho` from the other columns.
//!
//! # The log-likelihood
//!
//! `loglik` is the row's Gaussian log-density in standardised coordinates
//! under the **pre-row** `ρ`, `−½[n·ln 2π + ln det R + r'R⁻¹r]`. With one
//! block that is the closed form
//!
//! ```text
//! det R   = (1 − ρ)^{n−1}·(1 + (n−1)ρ)
//! r'R⁻¹r  = (S₂ − ρ·S₁²/(1 + (n−1)ρ)) / (1 − ρ)
//! ```
//!
//! and with `K` blocks it is the same thing through Woodbury and the matrix
//! determinant lemma on `R = D + U P U'` — `D = diag(1 − ρ_{A(i)A(i)})`, `U`
//! the `n × K` block indicator, `P` the `K × K` matrix of block correlations
//! — which is a `K × K` factorization rather than an `n × n` one:
//!
//! ```text
//! d_A     = 1 − ρ_AA        N_A = n_A / d_A       Q = N^{1/2} P N^{1/2}
//! S       = I + Q                                 y_A = S₁ₐ / √(n_A·d_A)
//! ln det R = Σ_A n_A·ln d_A + ln det S
//! r'R⁻¹r   = Σ_A S₂ₐ/d_A − y'y + y'S⁻¹y
//! ```
//!
//! (The one-block case of that *is* the closed form above; a unit test says
//! so.) `ρ` is clamped into `(−1/(n−1) + 1e-9, 1 − 1e-9)` **for the density
//! only** — the emitted `ρ` is never clamped. Near that edge `R⁻¹` is large,
//! and a row far past the standardiser's spread can put the density below
//! the double's range: `loglik` is then NaN, no reading, as `hmm`'s is.
//!
//! The clamp keeps each `d_A` and each block's own `1 + (n_A − 1)ρ_AA`
//! positive, but not `S`: between-block values each inside `(−1, 1)` can
//! still be values no correlation matrix holds, or hold one only to
//! rounding. So `loglik` is NaN too where `S` does not factorize as given,
//! or does but is past the condition at which its solve keeps no digit
//! (`3k·γ_{3k+1}·‖H⁻¹‖₁ ≥ 1`, `H` the equilibrated `S`; `crate::solve`'s
//! condition module derives it): there the factor's matrix can be as far
//! from `S` as `S`'s smallest eigenvalue, and both `y'S⁻¹y` and `ln det S`
//! say nothing. One block is never refused there: a `1 × 1` `S` is its
//! own equilibration, of condition 1.

use serde::{Deserialize, Serialize};

mod level;

use crate::solve::{FactorWork, QuadWork};
use crate::{Decay, EwDiag};

/// What a within-block level is read from (PLAN 584 M14-6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecoLevel {
    /// `Ā/V̄`, the ratio of the means of the row's numerator and
    /// denominator: the Gaussian maximum-likelihood level, unbiased for
    /// Gaussian rows, but quadratic in the row, so a row three times too
    /// large counts nine times.
    #[default]
    Ratio,
    /// `g_n⁻¹(ū)`, the equicorrelation whose expected row estimate is the
    /// mean of `u`: `u` is bounded and does not see the row's scale, so one
    /// row moves the level by at most its share of the weight, and `g_n` is
    /// the same under every elliptical law (`deco/level.rs`).
    Bounded,
}

impl DecoLevel {
    fn is_ratio(&self) -> bool {
        *self == Self::Ratio
    }
}

/// How the equicorrelation level moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecoDynamics {
    /// `ρ = Ā/V̄`, the ratio of the exponentially weighted means of the
    /// row's numerator and denominator, on the model's own clock.
    Ew,
    /// `ρ = N/D`, the DCC recursion of `Q` (Engle–Kelly eq. 5 with
    /// correlation targeting) averaged over its off-diagonal and diagonal.
    Linear,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecoCfg {
    pub n_features: usize,
    pub decay: Decay,
    pub dynamics: DecoDynamics,
    /// Weight on the row estimate under [`DecoDynamics::Linear`].
    pub alpha: Option<f64>,
    /// Weight on the previous level under [`DecoDynamics::Linear`].
    pub beta: Option<f64>,
    /// Feature indices per block, in emission order. Empty means one block
    /// holding every feature, which is the unblocked model.
    pub blocks: Vec<Vec<usize>>,
    pub min_weight: f64,
    /// What a within-block level is read from; a pair of blocks always
    /// reads the ratio. Written only where it is not the default.
    #[serde(default, skip_serializing_if = "DecoLevel::is_ratio")]
    pub level: DecoLevel,
}

impl DecoCfg {
    /// The blocks as the model uses them: the configured ones, or one block
    /// of every feature.
    fn resolved_blocks(&self) -> Vec<Vec<usize>> {
        if self.blocks.is_empty() {
            vec![(0..self.n_features).collect()]
        } else {
            self.blocks.clone()
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        // The decay first: every model checks it in its own `new`, where only
        // the bank's spec did (review 2026-10-05, CF5).
        no.take(self.decay.check().map_err(|e| format!("deco: {e}")));
        if self.n_features < 2 {
            no.refuse(format!(
                "deco: the model needs at least two features, since it fits one correlation \
                 shared by every pair of them, but it has {}. Name at least two columns in \
                 features.",
                self.n_features
            ));
        }
        // The blocks are read against the features.
        no.stop_here()?;
        let n = self.n_features;
        let blocks = self.resolved_blocks();
        let mut seen = vec![false; n];
        let mut twice = vec![false; n];
        for (bi, b) in blocks.iter().enumerate() {
            if b.len() < 2 {
                no.refuse(format!(
                    "deco: block {bi} (counting from 0) must hold at least two features, since \
                     its correlation is between them, but it holds {}. Add a feature to it, or \
                     merge it with another block.",
                    b.len()
                ));
            }
            let mut in_block = std::collections::HashSet::new();
            for &i in b {
                if i < n && !in_block.insert(i) {
                    // Twice in one block is not "in more than one block".
                    no.refuse(format!(
                        "deco: block {bi} lists feature {i} (both counting from 0) more than \
                         once. List each feature once."
                    ));
                    continue;
                }
                if i >= n {
                    no.refuse(format!(
                        "deco: block {bi} names feature {i} (both counting from 0), but there are \
                         only {n} features. Name features from 0 to {}.",
                        n - 1
                    ));
                } else if std::mem::replace(&mut seen[i], true)
                    && !std::mem::replace(&mut twice[i], true)
                {
                    no.refuse(format!(
                        "deco: every feature must be in exactly one block, but feature {i} \
                         (counting from 0) is in more than one. Remove it from all but one block."
                    ));
                }
            }
        }
        let missing: Vec<String> = (0..n)
            .filter(|&i| !seen[i])
            .map(|i| i.to_string())
            .collect();
        if !missing.is_empty() {
            no.refuse(format!(
                "deco: every feature must be in exactly one block, but {} (counting from 0) {} in \
                 none. Add {} to a block.",
                if missing.len() == 1 {
                    format!("feature {}", missing[0])
                } else {
                    let (last, rest) = missing.split_last().expect("two or more");
                    format!("features {} and {last}", rest.join(", "))
                },
                if missing.len() == 1 { "is" } else { "are" },
                if missing.len() == 1 { "it" } else { "each" },
            ));
        }
        match self.dynamics {
            DecoDynamics::Ew => {
                if self.alpha.is_some() || self.beta.is_some() {
                    no.refuse(
                        "deco: alpha and beta apply only under dynamics=\"linear\", but dynamics \
                         is \"ew\", which takes its weights from the decay. Leave out alpha and \
                         beta, or set dynamics=\"linear\".",
                    );
                }
            }
            DecoDynamics::Linear => match (self.alpha, self.beta) {
                (Some(a), Some(b)) => {
                    if !(a >= 0.0 && b >= 0.0) {
                        no.refuse(format!(
                            "deco: alpha and beta must each be at least 0, but alpha is {a} and \
                             beta is {b}. Set each to 0 or more."
                        ));
                    } else if a + b >= 1.0 {
                        // NaN fails the `>= 0` check above, so this is a
                        // plain comparison by the time it runs.
                        no.refuse(format!(
                            "deco: alpha and beta must sum to less than 1, but alpha is {a} and \
                             beta is {b}. Lower alpha or beta."
                        ));
                    }
                }
                (a, b) => no.refuse(format!(
                    "deco: dynamics=\"linear\" needs both alpha and beta, but {} not set. Set both \
                     alpha and beta.",
                    match (a, b) {
                        (None, None) => "alpha and beta are",
                        (None, _) => "alpha is",
                        _ => "beta is",
                    }
                )),
            },
        }
        if self.min_weight < 0.0 || self.min_weight.is_nan() {
            no.refuse(format!(
                "deco: min_weight must be at least 0, but it is {}. Set min_weight to 0, or to a \
                 positive weight.",
                self.min_weight
            ));
        }
        no.finish()
    }
}

/// Engle–Kelly dynamic equicorrelation; see the module docs.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "DecoWire")]
pub struct Deco {
    cfg: DecoCfg,
    /// The standardiser: pre-row means and variances of the features.
    diag: EwDiag,
    /// Blocks as used, with the unblocked case resolved to one block.
    blocks: Vec<Vec<usize>>,
    /// The level per value, in emission order (within-block, then pairs);
    /// NaN before the first update.
    rho: Vec<f64>,
    /// Accumulated weight behind each value's means, one per value. Not
    /// the diag's: a row whose `u` for a value is not finite teaches that
    /// value nothing, and must not decay it.
    rho_w: Vec<f64>,
    /// The level's sums (the module docs, "The level").
    ratio: RatioSums,
    /// The row's working space ([`RowWork`]). Not state.
    #[serde(skip)]
    work: RowWork,
    /// The bounded level's quadrature nodes at the column counts read
    /// ([`level::Cache`]). Not state.
    #[serde(skip)]
    nodes: level::Cache,
    /// Per value, `Σw²` of the rows behind `rho_w`, aged as `rho_w` by the
    /// square of the decay: kept while the default `min_weight` floor
    /// reads Kish's size `rho_w² / Σw²` ([`crate::OnlineModel::min_weight_kish`];
    /// the standardiser's is `1 / w2_share`, kept whatever the floor), and
    /// empty, and not written, while the floor reads the weight (schema 75).
    #[serde(default, skip_serializing_if = "crate::sqsum::squares_off")]
    kish: crate::sqsum::Squares,
}

/// A state as it is read: a state of schema 71 or earlier holds `rho_bar`
/// and `rho_bar_lo`, the EW mean of `u` and what it leaves out, and no
/// `ratio`; it is read with its level restarted (the module docs, "A state
/// from before the ratio"). The rest is read as written.
#[derive(Deserialize)]
struct DecoWire {
    cfg: DecoCfg,
    diag: EwDiag,
    blocks: Vec<Vec<usize>>,
    rho: Vec<f64>,
    rho_w: Vec<f64>,
    #[serde(default)]
    ratio: Option<RatioSums>,
    // The older level, read only to be let go: its `u` mean cannot give
    // the ratio's sums. Present in such a state, and checked as numbers.
    #[serde(default, rename = "rho_bar")]
    _rho_bar: Option<Vec<f64>>,
    #[serde(default, rename = "rho_bar_lo")]
    _rho_bar_lo: Option<Vec<f64>>,
    #[serde(default)]
    kish: crate::sqsum::Squares,
}

impl From<DecoWire> for Deco {
    fn from(w: DecoWire) -> Self {
        let DecoWire {
            cfg,
            diag,
            blocks,
            rho,
            rho_w,
            ratio,
            kish,
            ..
        } = w;
        let (rho, rho_w, ratio, kish) = match ratio {
            Some(r) => (rho, rho_w, r, kish),
            None => {
                // The level restarted: as many values as it had, each with
                // no level, no weight and empty sums; `restore` holds the
                // shape against the cfg.
                let values = rho.len();
                let pairs = values.saturating_sub(blocks.len());
                (
                    vec![f64::NAN; values],
                    vec![0.0; values],
                    RatioSums::new(values, pairs, cfg.dynamics == DecoDynamics::Linear),
                    crate::sqsum::Squares::default(),
                )
            }
        };
        Self {
            cfg,
            diag,
            blocks,
            rho,
            rho_w,
            ratio,
            work: RowWork::default(),
            nodes: level::Cache::default(),
            kish,
        }
    }
}

/// The ratio level's state (the module docs, "The level"). Each mean is a
/// pair no step is rounded off ([`crate::comp`]), its high part the one
/// read, as an `ew_cov`'s mean's is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct RatioSums {
    /// The standardiser's `Σw²/(Σw)²`, the inverse of Kish's effective size
    /// of its weights, which its warm-up reads: `a²·q + b²` a row, with the
    /// standardiser's own `a = λW/W'` and `b = w/W'`, so it needs no sum
    /// that a weight's square could carry past the double's range.
    w2_share: f64,
    /// Per value, the mean numerator: `Ā` within a block, `C̄` between two.
    num: Vec<f64>,
    num_lo: Vec<f64>,
    /// Per value, the mean denominator `V̄`: the block's own within it, the
    /// first block's between two.
    den: Vec<f64>,
    den_lo: Vec<f64>,
    /// Per pair of blocks, the second block's `V̄`.
    den_b: Vec<f64>,
    den_b_lo: Vec<f64>,
    /// `"linear"`'s `N` and `D` per value and `D_B` per pair; empty under
    /// `"ew"`. NaN before a value's first learned row.
    lin_num: Vec<f64>,
    lin_den: Vec<f64>,
    lin_den_b: Vec<f64>,
    /// Under [`DecoLevel::Bounded`], per block, the mean of the row
    /// estimate `u` (and under `"linear"` its recursion `L`, NaN before the
    /// block's first learned row); empty otherwise, and then not written.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    u_bar: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    u_bar_lo: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    lin_u: Vec<f64>,
}

impl RatioSums {
    fn bounded(mut self, blocks: usize, linear: bool) -> Self {
        self.u_bar = vec![f64::NAN; blocks];
        self.u_bar_lo = vec![0.0; blocks];
        if linear {
            self.lin_u = vec![f64::NAN; blocks];
        }
        self
    }

    fn new(values: usize, pairs: usize, linear: bool) -> Self {
        let lin = |n: usize| {
            if linear {
                vec![f64::NAN; n]
            } else {
                Vec::new()
            }
        };
        Self {
            w2_share: 1.0,
            num: vec![f64::NAN; values],
            num_lo: vec![0.0; values],
            den: vec![f64::NAN; values],
            den_lo: vec![0.0; values],
            den_b: vec![f64::NAN; pairs],
            den_b_lo: vec![0.0; pairs],
            lin_num: lin(values),
            lin_den: lin(values),
            lin_den_b: lin(pairs),
            u_bar: Vec::new(),
            u_bar_lo: Vec::new(),
            lin_u: Vec::new(),
        }
    }

    /// Whether the bounded level's sums are the shape `blocks` and the cfg
    /// give: empty under the ratio.
    fn has_bounded_shape(&self, blocks: usize, linear: bool, bounded: bool) -> bool {
        let b = if bounded { blocks } else { 0 };
        self.u_bar.len() == b
            && self.u_bar_lo.len() == b
            && self.lin_u.len() == if bounded && linear { blocks } else { 0 }
    }

    /// Whether every vector is the length `values` and `pairs` give, under
    /// `linear` or not, and the share is a share.
    fn has_shape(&self, values: usize, pairs: usize, linear: bool) -> bool {
        let lin = |n: usize| if linear { n } else { 0 };
        self.w2_share.is_finite()
            && self.w2_share >= 0.0
            && [&self.num, &self.num_lo, &self.den, &self.den_lo]
                .iter()
                .all(|v| v.len() == values)
            && self.den_b.len() == pairs
            && self.den_b_lo.len() == pairs
            && self.lin_num.len() == lin(values)
            && self.lin_den.len() == lin(values)
            && self.lin_den_b.len() == lin(pairs)
    }
}

/// A value's level from its numerator and denominators: `num/den` within a
/// block, `num/(√den·√den_b)` between two, the roots taken apart so a
/// product past the double's range is not formed. NaN, no reading, where
/// the denominator is not a positive number (a mean of squares below the
/// double's range) or the ratio leaves the double's range.
fn ratio_of(num: f64, den: f64, den_b: Option<f64>) -> f64 {
    let d = match den_b {
        None => den,
        Some(db) => den.sqrt() * db.sqrt(),
    };
    let r = num / d;
    if d > 0.0 && r.is_finite() {
        r
    } else {
        f64::NAN
    }
}

/// Every field as `derive(Debug)` writes it, but the row's working space
/// and the level's nodes, which are no part of the model ([`RowWork`],
/// `level::Cache`): a model's `Debug`,
/// and a state's, which holds the model, read the same whatever it holds.
/// The destructuring names every field, so a new one is written here or
/// left out on purpose.
impl std::fmt::Debug for Deco {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            cfg,
            diag,
            blocks,
            rho,
            rho_w,
            ratio,
            work: _,
            nodes: _,
            kish,
        } = self;
        f.debug_struct("Deco")
            .field("cfg", cfg)
            .field("diag", diag)
            .field("blocks", blocks)
            .field("rho", rho)
            .field("rho_w", rho_w)
            .field("ratio", ratio)
            .field("kish", kish)
            .finish()
    }
}

/// The working space of a learned row's density, kept between rows (task
/// 298): the `K x K` matrix `S` and its factor, with faer's scratch
/// ([`FactorWork`]), which every row made afresh and dropped, and since task
/// 304 the block vectors the density reads and the column its quadratic form
/// is solved in. Each is written in full before it is read, and the factor
/// is [`crate::SpdFactor::of`]'s, to the bit.
#[derive(Default)]
struct DecoWork {
    s: Vec<f64>,
    y: Vec<f64>,
    sqrt_n: Vec<f64>,
    factor: FactorWork,
    quad: QuadWork,
}

/// A learned row's working space: its sums ([`Row`]) and its density's
/// ([`DecoWork`]), the nine allocations a row made afresh (task 304). Boxed
/// so that taking it for a row moves a pointer, not eight vectors. Not state:
/// neither serialized, compared nor shown, and a copy holds none.
#[derive(Default)]
struct RowWork(Option<Box<(Row, DecoWork)>>);

impl Clone for RowWork {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for RowWork {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Deco {
    pub fn new(cfg: DecoCfg) -> Result<Self, String> {
        cfg.validate()?;
        let blocks = cfg.resolved_blocks();
        let k = blocks.len();
        let m = n_values(k);
        let diag = EwDiag::new(cfg.n_features);
        let linear = cfg.dynamics == DecoDynamics::Linear;
        let mut ratio = RatioSums::new(m, m - k, linear);
        if cfg.level == DecoLevel::Bounded {
            ratio = ratio.bounded(k, linear);
        }
        Ok(Self {
            cfg,
            diag,
            blocks,
            rho: vec![f64::NAN; m],
            rho_w: vec![0.0; m],
            ratio,
            work: RowWork::default(),
            nodes: level::Cache::default(),
            kish: Default::default(),
        })
    }

    /// Whether the standardiser is warm enough for a row it standardises
    /// to teach the level: Kish's effective size of its weights above 5,
    /// so the row's fourth moment exists (the module docs, "The
    /// standardiser's warm-up"). Read before the row's update.
    pub fn standardiser_warm(&self) -> bool {
        // `n_e = 1/q > 5`, with the share's own rounding kept on the cold
        // side: equal weights reach `n_e = 5` exactly, where the fourth
        // moment does not exist, and the recursion's last bits must not
        // count it warm. A fresh model's share is 1. A decay that took the
        // whole weight leaves the share as it was, as a decay one half-life
        // short of it does: the moments are the history's either way.
        5.0 * self.ratio.w2_share < 1.0 - 4.0 * f64::EPSILON
    }

    /// Whether the level has no value yet, the standardiser not having
    /// been warm on a row that had an estimate (or the level restarted from
    /// a state of schema 71 or earlier): the row's `rho` and `loglik` are
    /// null for that reason, which a bank names (`below_warm_rows`).
    pub fn warming(&self) -> bool {
        self.rho.iter().all(|v| v.is_nan())
    }

    /// Whether a level's own weight is short of `min_weight` while the
    /// standardiser's is not: the row reports that level's `rho` (and the
    /// `loglik` read from it) as null, the level's own warm-up, which a
    /// bank names (`below_warm_rows`).
    pub fn level_short(&self) -> bool {
        self.standardiser_met() && (0..self.rho_w.len()).any(|m| !self.level_met(m))
    }

    /// Whether the standardiser's rows meet `min_weight`: by Kish's size,
    /// `1 / w2_share`, where the default floor reads it (with weight left
    /// to read), else by the weight (hard rule 8).
    fn standardiser_met(&self) -> bool {
        let n_eff = self.diag.n_eff();
        if self.kish.is_on() {
            n_eff > 0.0 && crate::sqsum::kish_meets(self.standardiser_kish(), self.cfg.min_weight)
        } else {
            n_eff >= self.cfg.min_weight
        }
    }

    /// Kish's size of the standardiser's rows, `(Σw)²/Σw² = 1 / w2_share`;
    /// 0 with no weight.
    fn standardiser_kish(&self) -> f64 {
        if self.diag.n_eff() > 0.0 && self.ratio.w2_share > 0.0 {
            1.0 / self.ratio.w2_share
        } else {
            0.0
        }
    }

    /// Whether value `m`'s own rows meet `min_weight`, as
    /// [`Self::standardiser_met`] reads the standardiser's.
    fn level_met(&self, m: usize) -> bool {
        self.kish.meets(m, self.rho_w[m], self.cfg.min_weight)
    }

    pub fn cfg(&self) -> &DecoCfg {
        &self.cfg
    }

    pub fn n_eff(&self) -> f64 {
        self.diag.n_eff()
    }

    /// The correlation values in emission order: one per block, then one per
    /// ordered pair of blocks. NaN before the first update.
    pub fn rho(&self) -> &[f64] {
        &self.rho
    }

    /// Output slot labels, in emission order. With no named blocks it is
    /// `u`, `rho`, `loglik`; with `K` named blocks -- one included, which is
    /// the unblocked model under a name -- it is `u_<A>` per block then
    /// `u_<A>_<B>` per pair, the same again for `rho`, then one `loglik`.
    pub fn labels(block_names: &[String]) -> Vec<String> {
        if block_names.is_empty() {
            return vec!["u".into(), "rho".into(), "loglik".into()];
        }
        let mut out = Vec::new();
        for prefix in ["u", "rho"] {
            for a in block_names {
                out.push(format!("{prefix}_{a}"));
            }
            for i in 0..block_names.len() {
                for j in (i + 1)..block_names.len() {
                    out.push(format!("{prefix}_{}_{}", block_names[i], block_names[j]));
                }
            }
        }
        out.push("loglik".into());
        out
    }

    /// Slots for `K` blocks: `u` and `rho` per correlation value plus one
    /// `loglik`. One block gives the three scalars, named or not.
    pub fn n_outputs_for(n_blocks: usize) -> usize {
        2 * n_values(n_blocks) + 1
    }

    /// `(S₁, S₂, n)` per block from the standardised row, over the entries
    /// that are finite, and whether every entry was: a column with no spread
    /// is left out of its block (see the module docs).
    #[cfg(test)]
    fn block_sums(&self, r: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>, bool) {
        let (mut s1, mut s2, mut n) = (Vec::new(), Vec::new(), Vec::new());
        let ok = self.block_sums_into(r, &mut s1, &mut s2, &mut n);
        (s1, s2, n, ok)
    }

    /// [`Self::block_sums`], written over `s1`, `s2` and `n`: whether every
    /// entry had a value.
    fn block_sums_into(
        &self,
        r: &[f64],
        s1: &mut Vec<f64>,
        s2: &mut Vec<f64>,
        n: &mut Vec<f64>,
    ) -> bool {
        let k = self.blocks.len();
        for v in [&mut *s1, &mut *s2, &mut *n] {
            v.clear();
            v.resize(k, 0.0);
        }
        let mut ok = true;
        for (bi, b) in self.blocks.iter().enumerate() {
            for &i in b {
                let ri = r[i];
                if ri.is_finite() {
                    s1[bi] += ri;
                    s2[bi] += ri * ri;
                    n[bi] += 1.0;
                } else {
                    ok = false;
                }
            }
        }
        ok
    }

    /// The row's equicorrelation estimates, in emission order, from each
    /// block's sums over the `n` columns that have a standardised value. NaN
    /// where the row says nothing: a block with fewer than two such columns,
    /// a pair with an empty side, an all-zero block.
    #[cfg(test)]
    fn row_u(&self, s1: &[f64], s2: &[f64], n: &[f64]) -> Vec<f64> {
        let mut out = Vec::new();
        self.row_u_into(s1, s2, n, &mut out);
        out
    }

    /// [`Self::row_u`], written over `out`.
    fn row_u_into(&self, s1: &[f64], s2: &[f64], n: &[f64], out: &mut Vec<f64>) {
        let k = self.blocks.len();
        out.clear();
        out.reserve(n_values(k));
        for bi in 0..k {
            out.push(if n[bi] >= 2.0 && s2[bi] > 0.0 {
                (s1[bi] * s1[bi] - s2[bi]) / ((n[bi] - 1.0) * s2[bi])
            } else {
                f64::NAN
            });
        }
        for i in 0..k {
            for j in (i + 1)..k {
                let d = (n[i] * n[j] * s2[i] * s2[j]).sqrt();
                out.push(if d > 0.0 { s1[i] * s1[j] / d } else { f64::NAN });
            }
        }
    }

    /// `−½[n·ln 2π + ln det R + r'R⁻¹r]` for the row, under `rho`. See the
    /// module docs for the block algebra; `NaN` when `rho` is, when the
    /// `K × K` matrix `S` does not factorize as given or is past the
    /// condition at which its solve keeps no digit, or when the density is
    /// past the double's range. `S` and its factor are formed in `work`.
    fn loglik_in(&self, rho: &[f64], s1: &[f64], s2: &[f64], work: &mut DecoWork) -> f64 {
        let k = self.blocks.len();
        if rho.iter().any(|v| !v.is_finite()) {
            return f64::NAN;
        }
        // Clamped for the density only: outside these bounds `R` is not a
        // correlation matrix and the density has no value to report.
        let clamp = |value: f64, n: f64| {
            let lo = -1.0 / (n - 1.0) + 1e-9;
            value.clamp(lo, 1.0 - 1e-9)
        };
        let n_total: f64 = self.blocks.iter().map(|b| b.len() as f64).sum();
        let mut log_det = 0.0;
        let mut quad = 0.0;
        let DecoWork {
            s,
            y,
            sqrt_n,
            factor,
            quad: column,
        } = work;
        y.clear();
        y.resize(k, 0.0);
        sqrt_n.clear();
        sqrt_n.resize(k, 0.0);
        for (bi, b) in self.blocks.iter().enumerate() {
            let n = b.len() as f64;
            let d = 1.0 - clamp(rho[bi], n);
            log_det += n * d.ln();
            quad += s2[bi] / d;
            y[bi] = s1[bi] / (n * d).sqrt();
            sqrt_n[bi] = (n / d).sqrt();
        }
        // `S = I + N^{1/2} P N^{1/2}`, symmetric and positive definite when
        // `R` is; one `K x K` Cholesky where a dense form would need `n x n`.
        s.clear();
        s.resize(k * k, 0.0);
        for i in 0..k {
            s[i * k + i] = 1.0 + sqrt_n[i] * clamp(rho[i], self.blocks[i].len() as f64) * sqrt_n[i];
        }
        let mut p = k;
        for i in 0..k {
            for j in (i + 1)..k {
                // Between-block values follow the within-block ones.
                let v = clamp(rho[p], 2.0);
                p += 1;
                s[i * k + j] = sqrt_n[i] * v * sqrt_n[j];
                s[j * k + i] = s[i * k + j];
            }
        }
        let Some(f) = factor.factor(s, k) else {
            return f64::NAN;
        };
        // Past the edge, no density (task 278): a factor that needed jitter
        // holds `S + δI`, another matrix, because `S` itself is not positive
        // definite to rounding; and one that factorized as given may still
        // be past the condition at which the solve `S⁻¹y` keeps no digit
        // (`SpdFactor::carries_no_digit`), where the factor's matrix can be
        // as far from `S` as `S`'s smallest eigenvalue -- an `S` whose exact
        // determinant is negative factorized, and read -2.3e8 in one block
        // order and -2.6e12 in the other. `y'S⁻¹y` is that solve read
        // against `y`, and `ln det S` moves with the same eigenvalues, so
        // neither keeps a digit there either. One block is not judged: a
        // `1 x 1` `S` is positive (the clamp keeps `1 + (n - 1)ρ` so) and its
        // own equilibration, of condition 1, and the unblocked model's rows
        // pay nothing for a test it always passes.
        if k != 1 && (f.attempts() != 0 || f.carries_no_digit(s)) {
            factor.give(f);
            return f64::NAN;
        }
        let yy: f64 = y.iter().map(|v| v * v).sum();
        // `quad_forms(y, k, 1)[0]` to the bit, in a kept column.
        let sinv = f.quad_form(y, column);
        log_det += f.log_det();
        factor.give(f);
        quad += sinv - yy;
        // TAU is 2 pi, so `TAU.ln()` is the `ln 2 pi` of the density.
        let ll = -0.5 * (n_total * std::f64::consts::TAU.ln() + log_det + quad);
        // A density below the double's range is no reading, as `hmm`'s is: a
        // row far past the spread under a `ρ` clamped to the edge of
        // singular overflowed the quadratic form and said `-inf` (review
        // 2026-09-27, G4).
        if ll.is_finite() { ll } else { f64::NAN }
    }

    /// The row standardised against the pre-row moments.
    fn standardise(&self, x: &[f64], out: &mut Vec<f64>) {
        out.clear();
        for (i, xi) in x.iter().enumerate() {
            let v = self.diag.var(i);
            out.push(if v > 0.0 {
                self.diag.deviation(i, *xi) / v.sqrt()
            } else {
                f64::NAN
            });
        }
    }

    /// The row's block sums and estimates, from the state as it stands,
    /// written over `row`: what the row reports and what it learns from,
    /// taken once for both (task 270, D-6).
    fn row_into(&self, x: &[f64], row: &mut Row) {
        self.standardise(x, &mut row.r);
        row.ok = self.block_sums_into(&row.r, &mut row.s1, &mut row.s2, &mut row.n);
        self.row_u_into(&row.s1, &row.s2, &row.n, &mut row.u);
        // A sum of squares past the doubles (a standardised value past
        // `1e154`, a feature far beyond the spread its history had) left
        // `u` NaN, though each estimate is a ratio of sums of one degree in
        // each block's squares: each block's sums are taken again at a power
        // of two of their own, which no estimate reads (review 2026-11-23,
        // COV-5). The level does not learn from such a row: its sums are
        // past the doubles ([`Self::advance_ratio`]).
        if row.s2.iter().any(|v| !v.is_finite()) {
            let (mut s1, mut s2) = (row.s1.clone(), row.s2.clone());
            for (bi, b) in self.blocks.iter().enumerate() {
                // A block whose sums are doubles keeps them, to the bit; one
                // with a variance below the normal doubles is not taken
                // again: a history the decay all but forgot leaves one
                // there, its digits gone, and its estimate stays NaN.
                if s2[bi].is_finite() || b.iter().any(|&i| self.diag.var(i) < f64::MIN_POSITIVE) {
                    continue;
                }
                let top = b
                    .iter()
                    .map(|&i| row.r[i].abs())
                    .filter(|v| v.is_finite())
                    .fold(0.0, f64::max);
                if top > 0.0 {
                    let (_, e) = crate::held_median::frexp(top);
                    let c = crate::sqsum::ldexp(1.0, -e);
                    (s1[bi], s2[bi]) = (0.0, 0.0);
                    for &i in b {
                        let ri = row.r[i];
                        if ri.is_finite() {
                            s1[bi] += ri * c;
                            s2[bi] += (ri * c) * (ri * c);
                        }
                    }
                }
            }
            self.row_u_into(&s1, &s2, &row.n, &mut row.u);
        }
    }

    /// What the row whose sums are `row` reports: its outputs, once the
    /// weight reaches `min_weight`, written over `out`, its density formed
    /// in `work`.
    fn step_of_into(&self, row: &Row, out: &mut crate::Step, work: &mut DecoWork) {
        let n_eff = self.diag.n_eff();
        if self.standardiser_met() {
            self.read_row(row, &mut out.pred, work);
        } else {
            out.pred.clear();
            out.pred
                .resize(Self::n_outputs_for(self.blocks.len()), f64::NAN);
        }
        out.n_eff = n_eff;
        out.extra = None;
    }

    /// The row's outputs, from its sums ([`Self::row`]), written over `out`.
    fn read_row(&self, row: &Row, out: &mut Vec<f64>, work: &mut DecoWork) {
        let Row { s1, s2, ok, u, .. } = row;
        // The density is over every column, so a row with one that has no
        // standardised value has none (task 115 (h)).
        let loglik = if *ok {
            self.loglik_in(&self.rho, s1, s2, work)
        } else {
            f64::NAN
        };
        out.clear();
        out.extend_from_slice(u);
        // Each level gated on its own weight, the rows it has learned from
        // (rule 8's per-value form): since the warm-up and the restart a
        // level's weight is no longer the standardiser's, and a level whose
        // first rows came after it reported one row's `A/V` beside a
        // `weight_sum` in the hundreds. Each level's gate is read once: under
        // the default floor it is a Kish size, a division a value, which a
        // second pass for the density's gate read again.
        let mut gated = false;
        out.extend(self.rho.iter().enumerate().map(|(m, &r)| {
            if self.level_met(m) {
                r
            } else {
                gated = true;
                f64::NAN
            }
        }));
        // A density read from a level that is withheld is withheld with it.
        out.push(if gated { f64::NAN } else { loglik });
    }
}

/// A row's standardised values, its block sums `(S₁, S₂)` over the `n`
/// columns with a value, whether every entry had one, and its
/// equicorrelation estimates ([`Deco::row_into`]).
#[derive(Default)]
struct Row {
    r: Vec<f64>,
    s1: Vec<f64>,
    s2: Vec<f64>,
    n: Vec<f64>,
    ok: bool,
    u: Vec<f64>,
}

/// Correlation values for `k` blocks: one per block, one per pair.
fn n_values(k: usize) -> usize {
    k + k * (k - 1) / 2
}

impl crate::OnlineModel for Deco {
    fn min_weight_kish(&self) -> bool {
        self.kish.is_on()
    }

    /// The standardiser's share is kept whatever the floor; each value's
    /// sums start from its weight, read as a count of rows.
    fn set_min_weight_kish(&mut self, on: bool) {
        self.kish.set_on(on, &self.rho_w);
    }

    /// The row's gate, the standardiser's Kish size: the one entry the
    /// stream reads for the row (each value's own is the model's to apply).
    fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        if !self.kish.is_on() {
            return false;
        }
        out.push(self.standardiser_kish());
        true
    }

    /// The model's own wait ([`crate::OnlineModel::own_reason`]): the rows before its standardiser is warm enough for its level to learn.
    #[inline]
    fn own_reason(&self) -> crate::Reason {
        // A level still short of the floor on its own weight, the rows it
        // learned since the standardiser was warm: its warm-up, as before it
        // had a value (`weight_sum`, every row's, is past it).
        if self.warming() || self.level_short() {
            crate::Reason::WarmRows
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
        out: &mut crate::Step,
    ) {
        // A value that is not usable, by the rule every model keeps
        // (`OnlineModel`): nothing reported, and learned as a row of weight
        // 0, so the standardiser reads no moment from it (the module docs).
        if let Some(refused) = crate::model::refused_step(self, x, y, d_clock, weight) {
            *out = refused;
            return;
        }
        // Read before the update: `u`, `rho` and `loglik` are all as of the
        // state before this row, which is what makes them usable as features
        // for the same row. The row's estimates are the ones it then learns
        // from, standardised once (task 270, D-6).
        let mut kept = self.work.0.take().unwrap_or_default();
        let (row, work) = &mut *kept;
        self.row_into(x, row);
        self.step_of_into(row, out, work);
        let lam = self.cfg.decay.factor(d_clock);
        if weight >= 0.0 {
            // Each value learns from its own estimate, where the row has one
            // (task 115 (h)); the ratio from a row its standardiser was warm
            // for, read before the standardiser takes the row (PLAN 551).
            let warm = self.standardiser_warm();
            self.advance_ratio(row, lam, if warm { weight } else { 0.0 });
            self.age_w2_share(lam, weight);
        }
        self.diag.update(x, lam, weight);
        self.work.0 = Some(kept);
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> crate::Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut row = Row::default();
        self.row_into(x, &mut row);
        let mut out = crate::Step::default();
        self.step_of_into(&row, &mut out, &mut DecoWork::default());
        out
    }

    fn state(&self) -> crate::State {
        crate::State::new(crate::ModelState::Deco(Box::new(self.clone())))
    }

    fn restore(s: &crate::State) -> Result<Self, crate::StateError> {
        crate::check_schema(s)?;
        match &s.model {
            crate::ModelState::Deco(m) => {
                let m = (**m).clone();
                // The width before the cfg's own check, which sizes a vector
                // by it: the accumulator's is the data's, so a damaged width
                // is refused here rather than allocated.
                if m.diag.k() != m.cfg.n_features {
                    return Err(crate::model::damaged(
                        "deco",
                        "its saved values have the wrong shape",
                    ));
                }
                crate::model::check_cfg("deco", m.cfg.validate())?;
                // `blocks` is read from the state and indexes the features
                // in `block_sums`, so it must be the cfg's own; the two
                // correlation vectors are one per block pair (review
                // 2026-09-18, B3).
                let k = m.blocks.len();
                let values = n_values(k);
                let linear = m.cfg.dynamics == DecoDynamics::Linear;
                if m.diag.k() != m.cfg.n_features
                    || m.blocks != m.cfg.resolved_blocks()
                    || !m.ratio.has_shape(values, values - k, linear)
                    || !m
                        .ratio
                        .has_bounded_shape(k, linear, m.cfg.level == DecoLevel::Bounded)
                    || m.rho.len() != values
                    || m.rho_w.len() != values
                    || !m.kish.fits(values)
                {
                    return Err(crate::model::damaged(
                        "deco",
                        "its saved values have the wrong shape",
                    ));
                }
                Ok(m)
            }
            other => Err(crate::StateError::WrongModel {
                expected: "deco",
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        0
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }

    fn n_outputs(&self) -> usize {
        Self::n_outputs_for(self.blocks.len())
    }
}

impl Deco {
    /// The standardiser's `Σw²/(Σw)²` after the row: `a²·q + b²`, with the
    /// `a` and `b` its update takes ([`EwDiag::update`]). A row that leaves
    /// the weight at 0 moves nothing, and a row of no weight leaves it
    /// where it was (`a` is 1, `b` is 0), as decay alone does.
    fn age_w2_share(&mut self, lam: f64, w: f64) {
        let w_old = self.diag.n_eff();
        let w_new = lam * w_old + w;
        if w_new > 0.0 {
            let (a, b) = (lam * w_old / w_new, w / w_new);
            let r = &mut self.ratio;
            r.w2_share = a * a * r.w2_share + b * b;
        }
    }

    /// Move each ratio level by the row's numerator and denominators for
    /// it (the module docs, "The level"), each value where the row has an
    /// estimate for it, at weight `w`: the row's, or 0 for a row the
    /// standardiser was not warm for, which ages the level's weight and
    /// teaches it nothing. A value without an estimate learns nothing and
    /// keeps its weight undecayed (task 115 (h)).
    fn advance_ratio(&mut self, row: &Row, lam: f64, w: f64) {
        let Row { s1, s2, n, u, .. } = row;
        if w <= 0.0 {
            // A row of no weight learns nothing, whatever its values (hard
            // rule 9): each level's weight decays, as a value with an
            // estimate's would at weight 0, and a value without one (a row
            // at the standardiser's mean, where `u` is 0/0) is no exception.
            // Skipping those kept their weight undecayed, so the row's
            // values moved the levels after it (review 2026-11-23, DECO-1).
            for rw in &mut self.rho_w {
                *rw *= lam;
            }
            if self.kish.is_on() {
                for m in 0..self.rho_w.len() {
                    self.kish.decay(m, lam);
                }
            }
            return;
        }
        let k = self.blocks.len();
        // A value learns where the row has an estimate for it and its sums
        // are doubles: a row whose estimate came from sums taken at a power
        // of two of their own ([`Self::row_into`]) has nothing the level can
        // take, and is passed over as a row with no estimate is.
        for bi in 0..k {
            let nb = n[bi];
            let a = (s1[bi] * s1[bi] - s2[bi]) / (nb * (nb - 1.0));
            if u[bi].is_finite() && a.is_finite() && s2[bi].is_finite() {
                self.learn_ratio(bi, None, [a, s2[bi] / nb, f64::NAN], lam, w);
                if self.cfg.level == DecoLevel::Bounded {
                    self.learn_bounded(bi, u[bi], nb, lam, w);
                }
            }
        }
        let mut m = k;
        for i in 0..k {
            for j in (i + 1)..k {
                let c = s1[i] * s1[j] / (n[i] * n[j]);
                let v = [c, s2[i] / n[i], s2[j] / n[j]];
                if u[m].is_finite() && v.iter().all(|x| x.is_finite()) {
                    self.learn_ratio(m, Some(m - k), v, lam, w);
                }
                m += 1;
            }
        }
    }

    /// A block's bounded level after its ratio step ([`Self::learn_ratio`],
    /// which this follows and whose weight it reads): the mean of `u` (or
    /// under `"linear"` the recursion `L' = (1 − α − β)ū' + αu + βL`), and
    /// the level `g_n⁻¹` of it at the row's `n` columns with a spread.
    fn learn_bounded(&mut self, m: usize, u: f64, n: f64, lam: f64, w: f64) {
        // `learn_ratio` set the value's weight after the row: `b = w/W'`,
        // and the old mean's share `λW/W'` is the rest.
        let b = w / self.rho_w[m];
        let _ = lam;
        let r = &mut self.ratio;
        let (hi, lo) = (&mut r.u_bar[m], &mut r.u_bar_lo[m]);
        if hi.is_finite() {
            let step = b * crate::comp::dev(u, *hi, *lo);
            if step.abs() <= 0.5 * hi.abs() {
                crate::comp::add(hi, lo, step);
            } else {
                (*hi, *lo) = ((1.0 - b) * (*hi + *lo) + b * u, 0.0);
            }
        } else {
            (*hi, *lo) = (u, 0.0);
        }
        let read = match self.cfg.dynamics {
            DecoDynamics::Ew => r.u_bar[m],
            DecoDynamics::Linear => {
                let (alpha, beta) = (
                    self.cfg.alpha.expect("validated"),
                    self.cfg.beta.expect("validated"),
                );
                r.lin_u[m] = if r.lin_u[m].is_finite() {
                    (1.0 - alpha - beta) * r.u_bar[m] + alpha * u + beta * r.lin_u[m]
                } else {
                    u
                };
                r.lin_u[m]
            }
        };
        // From the last row's level, which is state, so a restored model
        // takes the same steps (the module docs of `level`).
        self.rho[m] = level::level_of(read, n, self.rho[m], &mut self.nodes);
    }

    /// One value's step: `x` its numerator and denominator, and the second
    /// block's denominator for the pair `pair`. Reached with `w > 0` alone
    /// ([`Self::advance_ratio`] takes a row of no weight), so `W' > 0` and
    /// no division here is 0/0.
    fn learn_ratio(&mut self, m: usize, pair: Option<usize>, x: [f64; 3], lam: f64, w: f64) {
        debug_assert!(w > 0.0);
        let w_old = self.rho_w[m];
        let w_new = lam * w_old + w;
        let b = w / w_new;
        let r = &mut self.ratio;
        // A pair no step is rounded off, as an `ew_cov`'s mean is; a row of weight
        // 0 takes no step (`crate::comp::add` says why). A step of more
        // than half the mean is taken as the weighted sum `a·m + b·x`
        // instead: the row's numbers can lie many orders of magnitude from
        // the mean's (a row standardised against a spread its value is far
        // past), and `m + b·(x − m)` then cancels to nothing where `b`
        // rounds near 1, leaving a mean of squares at 0 or below it. The
        // weighted sum of two terms keeps a mean of positive values
        // positive, to a rounding of itself, and the pair exists for the
        // small steps.
        let mean = |hi: &mut f64, lo: &mut f64, v: f64| {
            if hi.is_finite() {
                let step = b * crate::comp::dev(v, *hi, *lo);
                if step.abs() <= 0.5 * hi.abs() {
                    crate::comp::add(hi, lo, step);
                } else {
                    let a = lam * w_old / w_new;
                    (*hi, *lo) = (a * (*hi + *lo) + b * v, 0.0);
                }
            } else {
                (*hi, *lo) = (v, 0.0);
            }
        };
        mean(&mut r.num[m], &mut r.num_lo[m], x[0]);
        mean(&mut r.den[m], &mut r.den_lo[m], x[1]);
        if let Some(p) = pair {
            mean(&mut r.den_b[p], &mut r.den_b_lo[p], x[2]);
        }
        let den_b = pair.map(|p| r.den_b[p]);
        self.rho[m] = match self.cfg.dynamics {
            DecoDynamics::Ew => ratio_of(r.num[m], r.den[m], den_b),
            DecoDynamics::Linear => {
                let (alpha, beta) = (
                    self.cfg.alpha.expect("validated"),
                    self.cfg.beta.expect("validated"),
                );
                if r.lin_num[m].is_finite() {
                    let c = 1.0 - alpha - beta;
                    let step =
                        |target: f64, row: f64, was: f64| c * target + alpha * row + beta * was;
                    r.lin_num[m] = step(r.num[m], x[0], r.lin_num[m]);
                    r.lin_den[m] = step(r.den[m], x[1], r.lin_den[m]);
                    let lin_b = pair.map(|p| {
                        r.lin_den_b[p] = step(r.den_b[p], x[2], r.lin_den_b[p]);
                        r.lin_den_b[p]
                    });
                    ratio_of(r.lin_num[m], r.lin_den[m], lin_b)
                } else {
                    r.lin_num[m] = x[0];
                    r.lin_den[m] = x[1];
                    if let Some(p) = pair {
                        r.lin_den_b[p] = x[2];
                    }
                    ratio_of(x[0], x[1], pair.map(|_| x[2]))
                }
            }
        };
        self.rho_w[m] = w_new;
        if self.kish.is_on() {
            self.kish.add_to(m, lam, w);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SpdFactor;

    impl Deco {
        /// [`Deco::loglik_in`] in a working space of its own.
        fn loglik(&self, rho: &[f64], s1: &[f64], s2: &[f64]) -> f64 {
            self.loglik_in(rho, s1, s2, &mut DecoWork::default())
        }
    }

    /// The row read in the model's kept working space -- its sums, `S`, its
    /// factor and faer's scratch -- is the one read afresh, to the bit:
    /// every output of every row, unblocked and over three blocks, and the
    /// state's `Debug`, which shows none of it (task 298). The kept model
    /// writes over the last row's factor once the density is read.
    #[test]
    fn the_density_formed_in_the_kept_working_space_is_the_fresh_one() {
        for blocked in [false, true] {
            let mut c = cfg(6);
            if blocked {
                c.blocks = vec![vec![0, 1], vec![2, 3], vec![4, 5]];
            }
            let mut kept = Deco::new(c).unwrap();
            let mut fresh = kept.clone();
            let (mut written_over, mut finite) = (0, 0);
            for (i, x) in stream(300, 6, 0.4, 11).iter().enumerate() {
                let w = if i % 37 == 5 { 0.0 } else { 1.0 };
                fresh.work = RowWork::default();
                written_over += kept.work.0.as_ref().map_or(0, |w| w.1.factor.kept());
                let a = kept.step(x, &[], 1.0, w);
                let b = fresh.step(x, &[], 1.0, w);
                let bits = |v: &[f64]| v.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&a.pred), bits(&b.pred), "blocked {blocked}, row {i}");
                finite += usize::from(a.pred.last().is_some_and(|v| v.is_finite()));
            }
            assert!(
                written_over > 250 && finite > 250,
                "{written_over}, {finite}"
            );
            assert_eq!(
                format!("{:?}", kept.state()),
                format!("{:?}", fresh.state())
            );
            let shown = format!("{kept:?}");
            assert!(shown.starts_with("Deco { cfg: ") && shown.contains(", ratio: "));
            assert!(!shown.contains("work"), "{shown}");
        }
    }

    /// A state whose vectors are not the cfg's is refused, where it loaded
    /// and panicked on the first `step` (review 2026-09-18, B3).
    #[test]
    fn a_state_of_the_wrong_shape_is_refused() {
        use crate::{ModelState, OnlineModel, StateError};
        let m = Deco::new(cfg(3)).unwrap();
        let mut s = m.state();
        let ModelState::Deco(inner) = &mut s.model else {
            unreachable!()
        };
        inner.rho.pop();
        match Deco::restore(&s) {
            Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{e}"),
            other => panic!("{other:?}"),
        }
    }

    /// A damaged width is refused before the cfg's own check runs, since
    /// that check sizes a vector by it: a `restore` that ran it first asked
    /// for a terabyte of flags (review 2026-10-06, CF4). A half-life of 0
    /// is the check's to refuse.
    #[test]
    fn a_restored_state_with_a_damaged_cfg_is_refused_without_reading_it() {
        use crate::{ModelState, StateError};
        let m = Deco::new(cfg(3)).unwrap();
        let damaged = |f: &dyn Fn(&mut DecoCfg)| {
            let mut s = m.state();
            let ModelState::Deco(inner) = &mut s.model else {
                unreachable!()
            };
            f(&mut inner.cfg);
            Deco::restore(&s)
        };
        match damaged(&|c| c.n_features = 1 << 40) {
            Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{e}"),
            other => panic!("{other:?}"),
        }
        match damaged(&|c| c.decay = Decay::Halflife(0.0)) {
            Err(StateError::Invalid(e)) => {
                assert!(e.contains("deco refuses:"), "{e}")
            }
            other => panic!("{other:?}"),
        }
    }
    use crate::OnlineModel;

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// A feature without variance yet -- the first row, or one constant so
    /// far -- has no standardized value: NaN, not a division by a zero
    /// variance (which would be infinite for any row off the mean).
    #[test]
    fn a_feature_without_variance_has_no_standardized_value() {
        let m = Deco::new(cfg(2)).unwrap();
        let mut out = Vec::new();
        m.standardise(&[3.0, -2.0], &mut out);
        assert!(out.iter().all(|v| v.is_nan()), "{out:?}");
    }

    fn cfg(n: usize) -> DecoCfg {
        DecoCfg {
            n_features: n,
            decay: Decay::Halflife(20.0),
            dynamics: DecoDynamics::Ew,
            alpha: None,
            beta: None,
            blocks: Vec::new(),
            min_weight: 0.0,
            level: Default::default(),
        }
    }

    /// A feature past the last, named twice in one block, is refused each
    /// time as past the last, not as listed twice: only a feature the
    /// model has is counted against its block (task 358).
    #[test]
    fn a_feature_past_the_last_is_never_counted_as_listed_twice() {
        let e = DecoCfg {
            blocks: vec![vec![0, 1, 3, 3], vec![2, 2]],
            ..cfg(3)
        }
        .validate()
        .unwrap_err();
        let past = "deco: block 0 names feature 3 (both counting from 0), but there are only 3 \
                    features. Name features from 0 to 2.";
        assert_eq!(e.lines().filter(|l| *l == past).count(), 2, "{e}");
        assert_eq!(
            e.lines()
                .filter(|l| l.contains("more than once"))
                .collect::<Vec<_>>(),
            vec![
                "deco: block 1 lists feature 2 (both counting from 0) more than once. List each \
                 feature once."
            ],
            "{e}"
        );
    }

    /// A row with a feature that is not usable is a row of no weight, and
    /// reports nothing, by the rule every model keeps (`OnlineModel`, task
    /// 183): `u`, `rho` and `loglik` all NaN, and the state it leaves is the
    /// one the same row leaves at weight 0, each weight aged by the row's
    /// `lam`, the standardiser's included. The standardiser learned the NaN,
    /// that column had no standardised value again, and `loglik` was NaN on
    /// every row after it: rows 30 to 59 of 60. Task 182 then read the row
    /// as one with that column missing, reporting `u` and `rho` from the
    /// others. Under both dynamics, and for an infinity and a value past the
    /// input bound as for a NaN.
    #[test]
    fn a_row_that_is_not_a_number_teaches_nothing() {
        for (dynamics, alpha, beta) in [
            (DecoDynamics::Ew, None, None),
            (DecoDynamics::Linear, Some(0.05), Some(0.9)),
        ] {
            for bad in [
                [f64::NAN, 0.1, 0.2],
                [0.1, f64::INFINITY, 0.2],
                [0.1, 0.2, -2.0 * crate::INPUT_BOUND],
            ] {
                let case = format!("{dynamics:?}, {bad:?}");
                let mut m = Deco::new(DecoCfg {
                    dynamics,
                    alpha,
                    beta,
                    ..cfg(3)
                })
                .unwrap();
                let mut s = 5u64;
                for i in 0..60 {
                    let z = lcg(&mut s);
                    let x = [
                        z + 0.5 * lcg(&mut s),
                        z + 0.5 * lcg(&mut s),
                        z + 0.5 * lcg(&mut s),
                    ];
                    if i == 30 {
                        let mut no_weight = m.clone();
                        no_weight.step(&x, &[], 1.0, 0.0);
                        let n_eff = m.n_eff();
                        let out = m.step(&bad, &[], 1.0, 1.0);
                        assert!(out.pred.iter().all(|v| v.is_nan()), "{case}: {out:?}");
                        assert_eq!(out.n_eff, n_eff, "{case}");
                        assert_eq!(m, no_weight, "{case}");
                        continue;
                    }
                    let out = m.step(&x, &[], 1.0, 1.0);
                    if i > 30 {
                        assert!(
                            out.pred.iter().all(|v| v.is_finite()),
                            "{case}, row {i}: {out:?}"
                        );
                    }
                }
            }
        }
    }

    /// A correlated stream: one common factor plus idiosyncratic noise, so
    /// the true equicorrelation is `rho`.
    fn stream(n: usize, k: usize, rho: f64, seed: u64) -> Vec<Vec<f64>> {
        let mut s = seed;
        let a = rho.sqrt();
        let b = (1.0 - rho).sqrt();
        (0..n)
            .map(|_| {
                let f = lcg(&mut s);
                (0..k).map(|_| a * f + b * lcg(&mut s)).collect()
            })
            .collect()
    }

    /// NaN is not equal to itself, and these slots are NaN whenever the row
    /// says nothing; two outputs are "the same" when every slot is equal or
    /// both NaN.
    fn same(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| x == y || (x.is_nan() && y.is_nan()))
    }

    /// The longhand pair sum: `u` is the mean off-diagonal product over the
    /// mean squared entry, which is what Lemma 2.3's closed form is.
    fn u_longhand(r: &[f64]) -> f64 {
        let n = r.len();
        let mut off = 0.0;
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    off += r[i] * r[j];
                }
            }
        }
        let s2: f64 = r.iter().map(|v| v * v).sum();
        off / ((n as f64 - 1.0) * s2)
    }

    #[test]
    fn u_is_the_longhand_pair_sum() {
        let mut m = Deco::new(cfg(5)).unwrap();
        let rows = stream(200, 5, 0.4, 7);
        for x in &rows {
            let before = m.clone();
            let step = m.step(x, &[], 1.0, 1.0);
            // The standardisation is the pre-row diag's, so redo it here.
            let r: Vec<f64> = x
                .iter()
                .enumerate()
                .map(|(i, xi)| (xi - before.diag.mean(i)) / before.diag.var(i).sqrt())
                .collect();
            if r.iter().all(|v| v.is_finite()) {
                assert!(
                    (step.pred[0] - u_longhand(&r)).abs() < 1e-12,
                    "{} vs {}",
                    step.pred[0],
                    u_longhand(&r)
                );
            }
        }
    }

    /// `u` stays inside `(−1/(n−1), 1)` and orders with the truth, and the
    /// ratio level settles at the truth. `u` does **not**: on this uniform
    /// stream at `k = 6` its mean is 0.20 for a true 0.30 and 0.60 for a
    /// true 0.80 (a Gaussian stream gives 0.20 and 0.541), because `u` is
    /// a ratio of two averages over one row and `E[A/B] != E[A]/E[B]`. The
    /// paper says as much (`uₜ` is downward biased). So `u` is held to its
    /// own expectation, measured by Monte Carlo and reproduced here to
    /// 0.02, and the level, the ratio of the averages, to the truth within
    /// 0.03 at a half-life of 400.
    #[test]
    fn u_is_inside_its_bounds_and_orders_with_the_truth() {
        let k = 6;
        let mut levels = Vec::new();
        for (rho, want) in [(0.0, 0.0), (0.3, 0.20), (0.8, 0.60)] {
            let mut m = Deco::new(DecoCfg {
                decay: Decay::Halflife(400.0),
                ..cfg(k)
            })
            .unwrap();
            let (mut last, mut sum_u, mut count) = (f64::NAN, 0.0, 0.0);
            for (i, x) in stream(6000, k, rho, 11).iter().enumerate() {
                let step = m.step(x, &[], 1.0, 1.0);
                let u = step.pred[0];
                if u.is_finite() {
                    assert!(u > -1.0 / (k as f64 - 1.0) - 1e-12 && u < 1.0, "{u}");
                    if i >= 1000 {
                        sum_u += u;
                        count += 1.0;
                    }
                }
                last = step.pred[1];
            }
            let mean_u = sum_u / count;
            assert!(
                (mean_u - want).abs() < 0.02,
                "mean u {mean_u} for a true {rho} (E[u] is about {want})"
            );
            assert!((last - rho).abs() < 0.03, "rho {last} for a true {rho}");
            levels.push((mean_u, last));
        }
        assert!(
            levels
                .windows(2)
                .all(|p| p[0].0 < p[1].0 && p[0].1 < p[1].1),
            "{levels:?}"
        );
    }

    /// One block of everything is the unblocked model, and the block
    /// log-likelihood path must reproduce the closed form exactly.
    #[test]
    fn the_block_loglik_reduces_to_the_closed_form() {
        let k = 5;
        let m = Deco::new(cfg(k)).unwrap();
        let s1 = 1.7;
        let s2 = 4.25;
        for rho in [-0.1, 0.0, 0.25, 0.9] {
            let got = m.loglik(&[rho], &[s1], &[s2]);
            let n = k as f64;
            let det = (n - 1.0) * (1.0 - rho).ln() + (1.0 + (n - 1.0) * rho).ln();
            let quad = (s2 - rho * s1 * s1 / (1.0 + (n - 1.0) * rho)) / (1.0 - rho);
            let want = -0.5 * (n * std::f64::consts::TAU.ln() + det + quad);
            assert!((got - want).abs() < 1e-10, "rho {rho}: {got} vs {want}");
        }
    }

    /// The most [`Deco::loglik`] may be off the density of `R(ρ)` at `r`, by
    /// its own Woodbury path (docs/PLAN.md task 274), each quantity it forms
    /// counted with the roundings that form it, to first order in `u`:
    ///
    /// - per block, `S₁ = Σrᵢ` and `S₂ = Σrᵢ²` within `γ_{n_b+1}` of
    ///   `Σ|rᵢ|` and `S₂` (Higham (3.5)); `d = 1 − ρ` within `u·d`;
    /// - `y = S₁/√(n d)` within `ΔS₁/√(nd) + 3u|y|` (the product, the root
    ///   and the quotient, the root halving `d`'s); `√(n/d)` within `2u`;
    /// - `S = I + N^½PN^½`, each entry from two such roots and two products,
    ///   within `7u|S|`, plus its Cholesky solve's backward error
    ///   ([`oracle::cholesky_backward`]), all held as one `E`;
    /// - `yᵀS⁻¹y` through its solve ([`oracle::quad_error`] with `E`) and
    ///   through `y`, `2|S⁻¹y|ᵀΔy`; `yᵀy` within `2|y|ᵀΔy + γ_k yᵀy`;
    ///   `Σ S₂/d` term by term within `(γ_{n_b+1} + 2u)S₂/d`;
    /// - `ln det S` by [`oracle::cholesky_log_det_error`] and through `S`'s
    ///   entries, `Σ|S⁻¹|∘7u|S|`; `n ln d` within `n(u + LIBM·u|ln d|)`;
    /// - the sums that gather them, `γ_{k+2}` of the terms' magnitudes, and
    ///   `−½(n ln 2π + ln det + quad)`, `γ_2` of its three.
    fn woodbury_error(blocks: &[Vec<usize>], rho: &[f64], r: &[f64]) -> f64 {
        use crate::oracle::{self, U, gamma};
        let k = blocks.len();
        let (mut ld_err, mut ld_abs, mut q_err, mut q_abs) = (0.0, 0.0, 0.0, 0.0);
        let mut y = vec![0.0; k];
        let mut dy = vec![0.0; k];
        let mut sn = vec![0.0; k];
        for (bi, b) in blocks.iter().enumerate() {
            let n = b.len() as f64;
            let s1: f64 = b.iter().map(|&i| r[i]).sum();
            let s1_abs: f64 = b.iter().map(|&i| r[i].abs()).sum();
            let s2: f64 = b.iter().map(|&i| r[i] * r[i]).sum();
            let g = gamma(b.len() + 1);
            let d = 1.0 - rho[bi];
            ld_err += n * (U + oracle::LIBM * U * d.ln().abs()) + U * (n * d.ln()).abs();
            ld_abs += (n * d.ln()).abs();
            q_err += (g + 2.0 * U) * s2 / d;
            q_abs += s2 / d;
            y[bi] = s1 / (n * d).sqrt();
            dy[bi] = g * s1_abs / (n * d).sqrt() + 3.0 * U * y[bi].abs();
            sn[bi] = (n / d).sqrt();
        }
        let mut s = vec![0.0; k * k];
        let mut p = k;
        for i in 0..k {
            s[i * k + i] = 1.0 + sn[i] * rho[i] * sn[i];
            for j in (i + 1)..k {
                s[i * k + j] = sn[i] * rho[p] * sn[j];
                s[j * k + i] = s[i * k + j];
                p += 1;
            }
        }
        let chol = oracle::cholesky_backward(&s);
        let e: Vec<f64> = (0..k * k)
            .map(|ij| 7.0 * U * s[ij].abs() + chol[ij])
            .collect();
        let entries: Vec<f64> = s.iter().map(|v| 7.0 * U * v.abs()).collect();
        let z = oracle::solve(&s, &y);
        let t2: f64 = y.iter().zip(&z).map(|(a, b)| a * b).sum();
        let t3: f64 = y.iter().map(|v| v * v).sum();
        q_err += oracle::quad_error(&s, &y, &e)
            + 2.0 * z.iter().zip(&dy).map(|(a, b)| a.abs() * b).sum::<f64>()
            + 2.0 * y.iter().zip(&dy).map(|(a, b)| a.abs() * b).sum::<f64>()
            + gamma(k) * t3;
        q_abs += t2 + t3;
        let s_inv = oracle::inverse(&s);
        let ld_s = oracle::log_det(&s);
        ld_err += oracle::cholesky_log_det_error(&s)
            + s_inv
                .iter()
                .zip(&entries)
                .map(|(a, b)| a.abs() * b)
                .sum::<f64>();
        ld_abs += ld_s.abs();
        let gather = gamma(k + 2) * (ld_abs + q_abs);
        let n_total = r.len() as f64;
        let c = n_total * std::f64::consts::TAU.ln();
        let ll = ld_abs + q_abs + c;
        0.5 * (ld_err + q_err + gather + gamma(2) * ll + (oracle::LIBM * U + U) * c)
    }

    /// The Woodbury path against a dense `n x n` density, built from the
    /// block correlations by hand and read off faer's eigendecomposition
    /// `R = Σ λᵢ vᵢvᵢᵀ` (`crate::oracle`): `ln det R = Σ ln λᵢ` and
    /// `rᵀR⁻¹r = Σ (vᵢᵀr)²/λᵢ`. It was read off `SpdFactor`, the Cholesky the
    /// model's own `loglik` runs, so an error in `solve.rs` that reached both
    /// sides alike -- a constant in `log_det`, or in `quad_forms` -- passed
    /// (docs/PLAN.md task 169).
    #[test]
    fn the_block_loglik_is_the_dense_gaussian_density() {
        let blocks = vec![vec![0usize, 1, 2], vec![3, 4]];
        let m = Deco::new(DecoCfg {
            blocks: blocks.clone(),
            ..cfg(5)
        })
        .unwrap();
        let rho = [0.5, 0.2, 0.35];
        let r = [0.4, -1.1, 0.7, 0.25, -0.6];
        let (s1, s2, _, ok) = m.block_sums(&r);
        assert!(ok);
        let got = m.loglik(&rho, &s1, &s2);

        let n = 5;
        let of = |i: usize| if blocks[0].contains(&i) { 0 } else { 1 };
        let mut dense = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                dense[i * n + j] = if i == j {
                    1.0
                } else if of(i) == of(j) {
                    rho[of(i)]
                } else {
                    rho[2]
                };
            }
        }
        let want = crate::oracle::gaussian_log_density(&dense, &r);
        // The model's Woodbury path, counted roundings, beside the
        // oracle's eigendecomposition, a posteriori (task 274). Measured
        // on aarch64 (macOS): 0.052 of the bound; it was `1e-9`.
        let bound = woodbury_error(&blocks, &rho, &r)
            + crate::oracle::gaussian_log_density_error(&dense, &r);
        crate::oracle::assert_within(got, want, bound, "two blocks' density");
    }

    /// One block holding every feature reproduces the unblocked `u`.
    #[test]
    fn one_block_of_everything_is_the_unblocked_model() {
        let rows = stream(300, 4, 0.5, 3);
        let mut plain = Deco::new(cfg(4)).unwrap();
        let mut blocked = Deco::new(DecoCfg {
            blocks: vec![vec![0, 1, 2, 3]],
            ..cfg(4)
        })
        .unwrap();
        for x in &rows {
            let a = plain.step(x, &[], 1.0, 1.0);
            let b = blocked.step(x, &[], 1.0, 1.0);
            assert!(same(&a.pred, &b.pred), "{:?} vs {:?}", a.pred, b.pred);
            assert_eq!(a.n_eff, b.n_eff);
        }
    }

    /// Hard rule 9: a zero-weight first row advances the clock and learns
    /// nothing, and nothing divides 0/0.
    #[test]
    fn a_zero_weight_first_row_is_legal() {
        let mut m = Deco::new(cfg(3)).unwrap();
        let step = m.step(&[1.0, 2.0, 3.0], &[], 1.0, 0.0);
        assert_eq!(step.n_eff, 0.0);
        assert!(step.pred.iter().all(|v| v.is_nan()));
        assert_eq!(m.n_eff(), 0.0);
        assert!(m.rho.iter().all(|v| v.is_nan()));
        // And it keeps learning afterwards.
        for x in stream(100, 3, 0.3, 5) {
            m.step(&x, &[], 1.0, 1.0);
        }
        assert!(m.rho[0].is_finite());
    }

    /// Under either dynamics: the linear one took the row's `u` at full
    /// strength in its `α·u` term whatever the row's weight, so a zero-weight
    /// row moved `rho` (review 2026-09-28; the user: "Hold rho still on a
    /// zero-weight row"). This test ran `"ew"` alone.
    #[test]
    fn a_zero_weight_row_mid_stream_moves_nothing_but_the_clock() {
        let linear = DecoCfg {
            dynamics: DecoDynamics::Linear,
            alpha: Some(0.05),
            beta: Some(0.9),
            ..cfg(3)
        };
        for c in [cfg(3), linear] {
            let mut m = Deco::new(c.clone()).unwrap();
            for x in stream(50, 3, 0.3, 5) {
                m.step(&x, &[], 1.0, 1.0);
            }
            let before = m.rho.clone();
            m.step(&[9.0, -9.0, 9.0], &[], 1.0, 0.0);
            assert_eq!(m.rho, before, "{:?}", c.dynamics);
        }
    }

    /// The pre-row standardised row, by hand: `(x − m)/√v` against the
    /// model's standardiser before it takes the row.
    fn standardised(m: &Deco, x: &[f64]) -> Vec<f64> {
        x.iter()
            .enumerate()
            .map(|(i, xi)| (xi - m.diag.mean(i)) / m.diag.var(i).sqrt())
            .collect()
    }

    /// Kish's effective size of the standardiser's weights, by hand from
    /// the row weights and the decay it has seen: `(Σw)²/Σw²`.
    struct Kish {
        w: f64,
        w2: f64,
    }

    impl Kish {
        fn warm(&self) -> bool {
            self.w > 0.0 && self.w * self.w > 5.0 * self.w2
        }

        fn take(&mut self, lam: f64, w: f64) {
            self.w = lam * self.w + w;
            self.w2 = lam * lam * self.w2 + w * w;
        }
    }

    /// The ratio level under both dynamics against its definition, written
    /// longhand from the row's pair sums: the EW sums of `A` and `V`, in sum
    /// form, and the averaged DCC recursion, learning only from rows whose
    /// standardiser has Kish's effective size above 5. Rows of weight 0, of
    /// weight 0.5 and of weight 2 among them, on the row clock and on
    /// uneven clock steps, so the weights and the decay both reach it.
    #[test]
    fn the_ratio_level_is_its_definition() {
        let (alpha, beta) = (0.05, 0.9);
        for linear in [false, true] {
            let mut m = Deco::new(DecoCfg {
                dynamics: if linear {
                    DecoDynamics::Linear
                } else {
                    DecoDynamics::Ew
                },
                alpha: linear.then_some(alpha),
                beta: linear.then_some(beta),
                ..cfg(5)
            })
            .unwrap();
            let (mut sa, mut sv, mut sw) = (0.0, 0.0, 0.0);
            let (mut nn, mut dd) = (f64::NAN, f64::NAN);
            let mut want = f64::NAN;
            let mut kish = Kish { w: 0.0, w2: 0.0 };
            let (mut learned, mut cold) = (0, 0);
            let mut s = 99u64;
            for (i, x) in stream(400, 5, 0.5, 21).iter().enumerate() {
                let w = [1.0, 0.0, 0.5, 1.0, 2.0][i % 5];
                let d = 1.0 + 0.5 * lcg(&mut s);
                let lam = Decay::Halflife(20.0).factor(d);
                let r = standardised(&m, x);
                let step = m.step(x, &[], d, w);
                assert_eq!(step.pred[1].is_nan(), want.is_nan(), "{linear} row {i}");
                if want.is_finite() {
                    assert!(
                        (step.pred[1] - want).abs() < 1e-12,
                        "{linear} row {i}: {} against {want}",
                        step.pred[1]
                    );
                }
                let warm = kish.warm();
                if r.iter().all(|v| v.is_finite()) {
                    let n = r.len() as f64;
                    let s1: f64 = r.iter().sum();
                    let s2: f64 = r.iter().map(|v| v * v).sum();
                    let (a, v) = ((s1 * s1 - s2) / (n * (n - 1.0)), s2 / n);
                    let wl = if warm { w } else { 0.0 };
                    if sw > 0.0 || wl > 0.0 {
                        (sa, sv, sw) = (lam * sa + wl * a, lam * sv + wl * v, lam * sw + wl);
                    }
                    if wl > 0.0 {
                        learned += 1;
                        if nn.is_finite() {
                            let c = 1.0 - alpha - beta;
                            nn = c * sa / sw + alpha * a + beta * nn;
                            dd = c * sv / sw + alpha * v + beta * dd;
                        } else {
                            (nn, dd) = (a, v);
                        }
                        want = if linear { nn / dd } else { sa / sv };
                    } else if w > 0.0 {
                        cold += 1;
                    }
                }
                kish.take(lam, w);
            }
            assert!(learned > 250 && cold >= 3, "{learned} learned, {cold} cold");
            assert!(want.is_finite());
        }
    }

    /// A row far past the standardiser's spread, under a `ρ` at the edge of
    /// what a correlation matrix allows, has a log-density below the
    /// double's range (review 2026-09-27, G4, from the contract's proptest):
    /// two columns of opposite sign put the level at `-1`; a row of weight
    /// `1e100` at the means leaves each column a spread near `1e-53` and
    /// teaches the level nothing (its squares are 0); the next row at `1e100`
    /// standardises to about `1e153`, the
    /// density clamps `ρ` to `1e-9` of singular, and the quadratic form
    /// passes the double's range. `loglik` was `-inf`; it is NaN, no
    /// reading, as `hmm`'s is when its densities leave the range.
    #[test]
    fn a_log_density_past_the_range_is_no_reading() {
        use crate::OnlineModel;
        let mut m = Deco::new(cfg(2)).unwrap();
        for i in 0..20 {
            let s = if i % 2 == 0 { 1e-3 } else { -1e-3 };
            m.step(&[s, -s], &[], 1.0, 1.0);
        }
        assert_eq!(m.rho[0], -1.0, "the fixture");
        let at_the_means = [m.diag.mean(0), m.diag.mean(1)];
        m.step(&at_the_means, &[], 1.0, 1e100);
        let out = m.step(&[1e100, 0.0], &[], 1.0, 1.0);
        assert!(out.pred.iter().all(|v| !v.is_infinite()), "{:?}", out.pred);
        assert!(out.pred[2].is_nan(), "{:?}", out.pred);
        assert_eq!(out.pred[1], -1.0, "the emitted rho is never clamped");
        // An ordinary row still has its density.
        let near = m.predict(&at_the_means, 1.0);
        assert!(near.pred[2].is_finite(), "{:?}", near.pred);
    }

    #[test]
    fn predict_is_the_step_without_the_step() {
        let mut m = Deco::new(cfg(4)).unwrap();
        for x in stream(120, 4, 0.4, 17) {
            let want = m.predict(&x, 1.0);
            let before = m.clone();
            let got = m.step(&x, &[], 1.0, 1.0);
            assert_eq!(want.n_eff, got.n_eff);
            assert!(same(&want.pred, &got.pred));
            assert_ne!(before, m);
        }
    }

    #[test]
    fn a_bad_configuration_is_refused_by_name() {
        let bad = |c: DecoCfg, msg: &str| {
            let e = Deco::new(c).unwrap_err();
            assert!(e.contains(msg), "{e}");
        };
        bad(cfg(1), "needs at least two features");
        bad(
            DecoCfg {
                blocks: vec![vec![0], vec![1, 2]],
                ..cfg(3)
            },
            "must hold at least two features",
        );
        bad(
            DecoCfg {
                blocks: vec![vec![0, 1]],
                ..cfg(3)
            },
            "feature 2 (counting from 0) is in none",
        );
        bad(
            DecoCfg {
                blocks: vec![vec![0, 1], vec![1, 2]],
                ..cfg(3)
            },
            "is in more than one",
        );
        // Twice in one block is said as that, not as two blocks.
        bad(
            DecoCfg {
                blocks: vec![vec![0, 0, 1], vec![2, 1]],
                ..cfg(3)
            },
            "deco: block 0 lists feature 0 (both counting from 0) more than once",
        );
        bad(
            DecoCfg {
                dynamics: DecoDynamics::Linear,
                ..cfg(3)
            },
            "needs both alpha and beta",
        );
        bad(
            DecoCfg {
                dynamics: DecoDynamics::Linear,
                alpha: Some(0.5),
                beta: Some(0.6),
                ..cfg(3)
            },
            "alpha and beta must sum to less than 1",
        );
        bad(
            DecoCfg {
                alpha: Some(0.5),
                ..cfg(3)
            },
            "alpha and beta apply only under dynamics=\"linear\"",
        );
    }

    #[test]
    fn the_labels_follow_the_blocks() {
        assert_eq!(Deco::labels(&[]), ["u", "rho", "loglik"]);
        // One named block is the unblocked model under a name: the same
        // three slots, carrying the name the caller gave.
        assert_eq!(
            Deco::labels(&["all".to_string()]),
            ["u_all", "rho_all", "loglik"]
        );
        let named = ["a".to_string(), "b".to_string(), "c".to_string()];
        assert_eq!(
            Deco::labels(&named),
            [
                "u_a", "u_b", "u_c", "u_a_b", "u_a_c", "u_b_c", "rho_a", "rho_b", "rho_c",
                "rho_a_b", "rho_a_c", "rho_b_c", "loglik",
            ]
        );
        assert_eq!(Deco::n_outputs_for(1), 3);
        assert_eq!(Deco::n_outputs_for(3), 13);
    }

    /// A column with no spread is left out of its block's sums (docs/PLAN.md
    /// task 115 (h)): while it is constant, the model reads what the model
    /// without it reads, `u` and `rho` to the bit, and `loglik`, which needs
    /// every column, is NaN. No value learned on such a row before.
    #[test]
    fn a_column_without_spread_is_left_out_of_its_block() {
        let mut four = Deco::new(cfg(4)).unwrap();
        let mut three = Deco::new(cfg(3)).unwrap();
        for (i, x) in stream(300, 3, 0.4, 7).iter().enumerate() {
            let flat = [x[0], x[1], x[2], 2.0];
            let got = four.step(&flat, &[], 1.0, 1.0).pred;
            let want = three.step(x, &[], 1.0, 1.0).pred;
            assert!(same(&got[..2], &want[..2]), "row {i}: {got:?} vs {want:?}");
            assert!(got[2].is_nan(), "row {i}: no density without every column");
        }
        assert!(four.rho[0].is_finite(), "and it learned");
    }

    /// Each correlation value keeps its own weight (task 115 (h)). With a
    /// flat column in block B, B's value has no estimate and stays NaN, while
    /// A's learns -- as the one-block model over A's columns, to the bit, on
    /// every row -- and the pair's learns from B's other column. Once the
    /// column moves, every value learns.
    #[test]
    fn each_value_keeps_its_own_weight() {
        let mut m = Deco::new(DecoCfg {
            blocks: vec![vec![0, 1], vec![2, 3]],
            ..cfg(4)
        })
        .unwrap();
        let mut a = Deco::new(cfg(2)).unwrap();
        for (i, row) in stream(600, 4, 0.4, 11).iter().enumerate() {
            let mut x = row.clone();
            if i < 300 {
                x[3] = 2.0;
            }
            m.step(&x, &[], 1.0, 1.0);
            a.step(&x[..2], &[], 1.0, 1.0);
            assert!(
                same(&m.rho[..1], &a.rho),
                "row {i}: block A is its own model"
            );
            if i < 300 {
                assert!(m.rho[1].is_nan(), "row {i}: B has one column with a spread");
                // From the first row the standardiser was warm for.
                assert!(
                    a.rho[0].is_nan() || m.rho[2].is_finite(),
                    "row {i}: the pair learns from x2"
                );
            }
        }
        assert!(m.rho.iter().all(|v| v.is_finite()), "{:?}", m.rho);
    }

    /// A state written before task 115 (h) had one weight for every value,
    /// `rho_w` a number. It loaded widened to every value until the minimum
    /// schema passed it (docs/PLAN.md tasks 198 and 194-202): it is refused.
    #[test]
    fn a_state_with_one_weight_for_every_value_is_refused() {
        let mut m = Deco::new(DecoCfg {
            blocks: vec![vec![0, 1], vec![2, 3]],
            ..cfg(4)
        })
        .unwrap();
        for x in stream(50, 4, 0.3, 3) {
            m.step(&x, &[], 1.0, 1.0);
        }
        let mut v = serde_json::to_value(crate::OnlineModel::state(&m)).unwrap();
        crate::window::json_edit(&mut v, "rho_w", &mut |x| *x = serde_json::json!(0.75));
        assert!(serde_json::from_value::<crate::State>(v).is_err());
    }

    /// A negative weight in the linear recursion is refused whichever of
    /// the two it is, and so is a negative or NaN `min_weight`.
    #[test]
    fn a_negative_weight_or_floor_is_refused_by_name() {
        let bad = |c: DecoCfg, msg: &str| {
            let e = Deco::new(c).unwrap_err();
            assert!(e.contains(msg), "{e}");
        };
        let linear = |alpha, beta| DecoCfg {
            dynamics: DecoDynamics::Linear,
            alpha: Some(alpha),
            beta: Some(beta),
            ..cfg(3)
        };
        bad(linear(-0.1, 0.5), "alpha and beta must each be at least 0");
        bad(linear(0.5, -0.1), "alpha and beta must each be at least 0");
        for floor in [-1.0, f64::NAN] {
            bad(
                DecoCfg {
                    min_weight: floor,
                    ..cfg(3)
                },
                "min_weight must be at least 0",
            );
        }
    }

    /// `rho()` is the level the outputs carry, one value per block and per
    /// pair of blocks.
    #[test]
    fn rho_is_the_level_the_outputs_carry() {
        let mut m = Deco::new(DecoCfg {
            blocks: vec![vec![0, 1], vec![2, 3]],
            ..cfg(4)
        })
        .unwrap();
        for x in stream(100, 4, 0.4, 5) {
            m.step(&x, &[], 1.0, 1.0);
        }
        let out = m.predict(&[0.1, 0.2, -0.3, 0.4], 1.0).pred;
        assert_eq!(m.rho().len(), 3);
        assert!(m.rho().iter().all(|v| v.is_finite()), "{:?}", m.rho());
        assert_eq!(m.rho(), &out[3..6]);
    }

    /// `(S₁, S₂, n)` per block are the sum, the sum of squares and the
    /// count of the block's columns that have a standardized value, and a
    /// column without one says so.
    #[test]
    fn block_sums_are_over_each_blocks_columns_with_a_value() {
        let m = Deco::new(DecoCfg {
            blocks: vec![vec![0, 2], vec![1, 3, 4]],
            ..cfg(5)
        })
        .unwrap();
        let (s1, s2, n, ok) = m.block_sums(&[0.5, -1.0, 2.0, f64::NAN, 0.25]);
        assert_eq!(s1, [2.5, -0.75]);
        assert_eq!(s2, [4.25, 1.0625]);
        assert_eq!(n, [2.0, 2.0]);
        assert!(!ok);
    }

    /// `u_AB` from its definition: the mean product of a column of `A` and
    /// a column of `B`, over the root of the product of the two blocks'
    /// mean squares (Engle & Kelly's ratio, restricted to the pair).
    fn u_between_longhand(ra: &[f64], rb: &[f64]) -> f64 {
        let mut cross = 0.0;
        for a in ra {
            for b in rb {
                cross += a * b;
            }
        }
        let (na, nb) = (ra.len() as f64, rb.len() as f64);
        let ma = ra.iter().map(|v| v * v).sum::<f64>() / na;
        let mb = rb.iter().map(|v| v * v).sum::<f64>() / nb;
        cross / (na * nb) / (ma * mb).sqrt()
    }

    /// Every value of a two-block row against its definition: each block's
    /// `u` the longhand pair sum over its own columns, and the pair's the
    /// longhand cross product, on blocks of three and two columns.
    #[test]
    fn u_between_blocks_is_the_longhand_cross_product() {
        let m = Deco::new(DecoCfg {
            blocks: vec![vec![0, 1, 2], vec![3, 4]],
            ..cfg(5)
        })
        .unwrap();
        for r in [
            [0.4, -1.1, 0.7, 0.25, -0.6],
            [1.3, 0.2, 0.9, 1.7, 0.4],
            [-0.3, 2.2, -1.4, 0.05, 3.1],
        ] {
            let (s1, s2, n, _) = m.block_sums(&r);
            let u = m.row_u(&s1, &s2, &n);
            let want = [
                u_longhand(&r[..3]),
                u_longhand(&r[3..]),
                u_between_longhand(&r[..3], &r[3..]),
            ];
            for (got, want) in u.iter().zip(want) {
                assert!((got - want).abs() < 1e-12, "{r:?}: {u:?}, want {want}");
            }
        }
    }

    /// A row whose standardized values square below the double's range has
    /// no `u` where the squares are lost, rather than one outside the bounds
    /// a correlation keeps: block A's squares underflow to 0 while its sum's
    /// square does not, and the pair's denominator underflows to 0 while its
    /// numerator does not.
    #[test]
    fn a_row_whose_squares_underflow_says_nothing_outside_the_bounds() {
        let m = Deco::new(DecoCfg {
            blocks: vec![vec![0, 1], vec![2, 3]],
            ..cfg(4)
        })
        .unwrap();
        let r = [1.5e-162, 1.5e-162, 1e-100, 1e-100];
        let (s1, s2, n, ok) = m.block_sums(&r);
        assert!(ok);
        assert!(
            s2[0] == 0.0 && s1[0] * s1[0] > 0.0,
            "the fixture: {s1:?} {s2:?}"
        );
        assert!(
            (n[0] * n[1] * s2[0] * s2[1]).sqrt() == 0.0 && s1[0] * s1[1] > 0.0,
            "the fixture: {s1:?} {s2:?}"
        );
        let u = m.row_u(&s1, &s2, &n);
        for (i, v) in u.iter().enumerate() {
            assert!(
                v.is_nan() || (-1.0..=1.0).contains(v),
                "value {i} is {v}: {u:?}"
            );
        }
        assert_eq!(u[1], 1.0, "block B's equal columns are one");
    }

    /// The density reads `ρ` clamped into `(−1/(n−1) + 1e-9, 1 − 1e-9)`:
    /// a level past the lower edge (a block whose flat column let `u` reach
    /// below `−1/(n−1)`), at the upper edge (every standardized value equal,
    /// so `u` is 1) and past it, is read at the clamp, where the density is
    /// the closed form's.
    #[test]
    fn the_density_reads_a_level_past_its_bounds_at_the_clamp() {
        let k = 5;
        let m = Deco::new(cfg(k)).unwrap();
        let (s1, s2) = (1.7, 4.25);
        let n = k as f64;
        let closed = |rho: f64| {
            let det = (n - 1.0) * (1.0 - rho).ln() + (1.0 + (n - 1.0) * rho).ln();
            let quad = (s2 - rho * s1 * s1 / (1.0 + (n - 1.0) * rho)) / (1.0 - rho);
            -0.5 * (n * std::f64::consts::TAU.ln() + det + quad)
        };
        let lo = -1.0 / (n - 1.0) + 1e-9;
        for (rho, at) in [(-0.6, lo), (1.0, 1.0 - 1e-9), (1.5, 1.0 - 1e-9)] {
            let got = m.loglik(&[rho], &[s1], &[s2]);
            let want = closed(at);
            assert!(
                got.is_finite() && (got - want).abs() <= 1e-5 * want.abs(),
                "rho {rho}: {got} against {want} at {at}"
            );
        }
    }

    /// The Woodbury path over three blocks against the dense `n x n`
    /// Gaussian density, the determinant from `faer`'s eigenvalues and the
    /// quadratic form from its LU (`crate::oracle`), sharing nothing with
    /// the model's own factorization. Three blocks have three pairs, so each
    /// pair's value must reach its own entries.
    #[test]
    fn the_block_loglik_of_three_blocks_is_the_dense_gaussian_density() {
        use crate::oracle;
        let blocks = vec![vec![0usize, 1], vec![2, 3, 4], vec![5, 6]];
        let m = Deco::new(DecoCfg {
            blocks: blocks.clone(),
            ..cfg(7)
        })
        .unwrap();
        // Within A, B, C; then A-B, A-C, B-C.
        let rho = [0.5, 0.3, 0.6, 0.2, 0.1, 0.15];
        let r = [0.4, -1.1, 0.7, 0.25, -0.6, 1.3, 0.2];
        let (s1, s2, _, ok) = m.block_sums(&r);
        assert!(ok);
        let got = m.loglik(&rho, &s1, &s2);

        let n = r.len();
        let of = |i: usize| blocks.iter().position(|b| b.contains(&i)).unwrap();
        let pair = |a: usize, b: usize| match (a.min(b), a.max(b)) {
            (0, 1) => 3,
            (0, 2) => 4,
            _ => 5,
        };
        let dense: Vec<f64> = (0..n * n)
            .map(|ij| {
                let (i, j) = (ij / n, ij % n);
                if i == j {
                    1.0
                } else if of(i) == of(j) {
                    rho[of(i)]
                } else {
                    rho[pair(of(i), of(j))]
                }
            })
            .collect();
        let (eig, _) = oracle::sym_eigen(&dense);
        assert!(
            eig.iter().all(|&v| v > 0.0),
            "a correlation matrix: {eig:?}"
        );
        let log_det = oracle::log_det(&dense);
        let quad = oracle::quad_form(&dense, &r);
        let c = n as f64 * std::f64::consts::TAU.ln();
        let want = -0.5 * (c + log_det + quad);
        // The model's Woodbury path, counted roundings, beside the
        // oracle's eigenvalues and LU, a posteriori, and its own sum
        // (task 274). Measured on aarch64 (macOS): 0.064 of the bound; it was
        // `1e-9`.
        let own = 0.5
            * (oracle::log_det_error(&dense)
                + oracle::quad_form_error(&dense, &r)
                + (oracle::LIBM * oracle::U + oracle::U) * c
                + oracle::gamma(2) * (c + log_det.abs() + quad));
        let bound = woodbury_error(&blocks, &rho, &r) + own;
        oracle::assert_within(got, want, bound, "three blocks' density");
    }

    /// Two blocks with a flat column in one for a while give each value its
    /// own weight; the state carries them, and restores to the same model.
    #[test]
    fn a_state_with_a_weight_per_value_round_trips() {
        let mut m = Deco::new(DecoCfg {
            blocks: vec![vec![0, 1], vec![2, 3]],
            ..cfg(4)
        })
        .unwrap();
        for (i, row) in stream(80, 4, 0.4, 11).iter().enumerate() {
            let mut x = row.clone();
            if i < 40 {
                x[3] = 2.0;
            }
            m.step(&x, &[], 1.0, 1.0);
        }
        assert!(
            m.rho_w[0] != m.rho_w[1] && m.rho.iter().all(|v| v.is_finite()),
            "the fixture: {:?} {:?}",
            m.rho_w,
            m.rho
        );
        let back = Deco::restore(&m.state()).unwrap();
        assert_eq!(back, m);
    }

    /// Each part of a state's shape is checked on its own: blocks that are
    /// not the cfg's, a standardizer of the wrong width, a weight list of
    /// the wrong length, each with everything else right.
    #[test]
    fn each_part_of_a_states_shape_is_checked_on_its_own() {
        use crate::{ModelState, StateError};
        let m = Deco::new(DecoCfg {
            blocks: vec![vec![0, 1], vec![2, 3]],
            ..cfg(4)
        })
        .unwrap();
        type Edit = fn(&mut Deco);
        let edits: [(&str, Edit); 3] = [
            ("blocks", |d| d.blocks = vec![vec![0, 2], vec![1, 3]]),
            ("diag", |d| d.diag = EwDiag::new(5)),
            ("rho_w", |d| d.rho_w = vec![0.0; 2]),
        ];
        for (what, edit) in edits {
            let mut s = m.state();
            let ModelState::Deco(inner) = &mut s.model else {
                unreachable!()
            };
            edit(inner);
            match Deco::restore(&s) {
                Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{what}: {e}"),
                other => panic!("{what}: {other:?}"),
            }
        }
    }

    /// Every problem at once: two bad settings are both named, one to a
    /// line.
    #[test]
    fn a_configuration_with_two_problems_reports_both() {
        let e = Deco::new(DecoCfg {
            blocks: vec![vec![0], vec![1, 2]],
            min_weight: -1.0,
            ..cfg(3)
        })
        .unwrap_err();
        let lines: Vec<&str> = e.lines().collect();
        assert_eq!(lines.len(), 2, "{e}");
        assert!(
            lines[0].starts_with("deco: block 0 (counting from 0) must hold"),
            "{e}"
        );
        assert!(
            lines[1].starts_with("deco: min_weight must be at least 0"),
            "{e}"
        );
    }

    /// Task 252: a block naming a column past the last is refused by name,
    /// before the column is read.
    #[test]
    fn a_block_naming_a_column_past_the_last_is_refused_by_name() {
        let e = Deco::new(DecoCfg {
            blocks: vec![vec![0, 3], vec![1, 2]],
            ..cfg(3)
        })
        .unwrap_err();
        assert_eq!(
            e,
            "deco: block 0 names feature 3 (both counting from 0), but there are only 3 \
             features. Name features from 0 to 2."
        );
    }

    /// Task 252: between-block values no correlation matrix can hold --
    /// blocks 0 and 1, and 0 and 2, at 0.99, and 1 and 2 at −0.99 -- leave
    /// `S` indefinite past what the jitter repairs, so the row has no
    /// density: NaN, where the same blocks at consistent values have one.
    /// (Since task 278 a jitter that does repair `S` gives none either:
    /// [`a_level_matrix_only_the_jitter_factorizes_has_no_density`].)
    #[test]
    fn values_no_correlation_matrix_holds_have_no_density() {
        let m = Deco::new(DecoCfg {
            blocks: vec![vec![0, 1], vec![2, 3], vec![4, 5]],
            ..cfg(6)
        })
        .unwrap();
        let (s1, s2) = ([0.5, -0.5, 0.2], [1.0, 1.0, 1.0]);
        let fine = m.loglik(&[0.0, 0.0, 0.0, 0.3, 0.3, 0.3], &s1, &s2);
        assert!(fine.is_finite(), "{fine}");
        let none = m.loglik(&[0.0, 0.0, 0.0, 0.99, 0.99, -0.99], &s1, &s2);
        assert!(none.is_nan(), "{none}");
    }

    /// Two blocks of two in both orders, at the levels row 3 of a seeded
    /// stream reached during warm-up (task 278, batch 29): the exact determinant of the dense `R` on these doubles
    /// is −6.7e-17 (exact rational arithmetic) -- no correlation matrix holds
    /// them -- and the density read −2.3e8 in one block order and −2.6e12 in
    /// the other. It is past the edge in both: NaN.
    #[test]
    fn a_level_matrix_singular_to_rounding_has_no_density_in_either_order() {
        let (rp, rq, rpq) = (0.02460733687561527, 0.7838406688986141, -0.6759689780549522);
        let m = Deco::new(DecoCfg {
            blocks: vec![vec![0, 1], vec![2, 3]],
            ..cfg(4)
        })
        .unwrap();
        let (s1, s2) = ([0.7, -1.3], [1.1, 2.4]);
        let a = m.loglik(&[rp, rq, rpq], &s1, &s2);
        let b = m.loglik(&[rq, rp, rpq], &[s1[1], s1[0]], &[s2[1], s2[0]]);
        assert!(a.is_nan() && b.is_nan(), "{a} and {b}");
        let f = SpdFactor::of(&level_matrix(&m.blocks, &[rp, rq, rpq]), 2).unwrap();
        let sb = level_matrix(&m.blocks, &[rq, rp, rpq]);
        let g = SpdFactor::of(&sb, 2).unwrap();
        // Each order is refused by one of the two rules: in this one only
        // the jitter factorizes `S`; in the other it factorizes as given,
        // with `‖H⁻¹‖₁` estimated at 4.5e15, past the limit of 2.1e14.
        assert!(f.attempts() > 0);
        assert_eq!(g.attempts(), 0);
        assert!(g.carries_no_digit(&sb));
    }

    /// Between-block values just past what a correlation matrix holds --
    /// blocks of two at 0.5 within, so `R` is singular at 0.75 between, and
    /// 0.75 + 1e-11 -- leave `S` indefinite by more than rounding, and only
    /// the jitter ladder's `1e-9` rung factorizes it. That factor holds
    /// `S + δI`, another matrix, and its density was reported; there is none.
    #[test]
    fn a_level_matrix_only_the_jitter_factorizes_has_no_density() {
        let m = Deco::new(DecoCfg {
            blocks: vec![vec![0, 1], vec![2, 3]],
            ..cfg(4)
        })
        .unwrap();
        let rho = [0.5, 0.5, 0.75 + 1e-11];
        let f = SpdFactor::of(&level_matrix(&m.blocks, &rho), 2).unwrap();
        assert!(f.attempts() > 0, "the jitter is what factorizes it");
        let got = m.loglik(&rho, &[0.4, -0.2], &[1.0, 1.5]);
        assert!(got.is_nan(), "{got}");
        // Inside the edge by as much, the density is there.
        let inside = m.loglik(&[0.5, 0.5, 0.75 - 1e-6], &[0.4, -0.2], &[1.0, 1.5]);
        assert!(inside.is_finite(), "{inside}");
    }

    /// `S = I + N^{1/2} P N^{1/2}` as [`Deco::loglik`] forms it, unclamped.
    fn level_matrix(blocks: &[Vec<usize>], rho: &[f64]) -> Vec<f64> {
        let k = blocks.len();
        let sn: Vec<f64> = blocks
            .iter()
            .enumerate()
            .map(|(bi, b)| (b.len() as f64 / (1.0 - rho[bi])).sqrt())
            .collect();
        let mut s = vec![0.0; k * k];
        let mut p = k;
        for i in 0..k {
            s[i * k + i] = 1.0 + sn[i] * rho[i] * sn[i];
            for j in (i + 1)..k {
                s[i * k + j] = sn[i] * rho[p] * sn[j];
                s[j * k + i] = s[i * k + j];
                p += 1;
            }
        }
        s
    }

    /// The dense `n x n` matrix `R` the block levels stand for.
    fn dense_level(blocks: &[Vec<usize>], rho: &[f64]) -> Vec<f64> {
        let k = blocks.len();
        let n: usize = blocks.iter().map(Vec::len).sum();
        let of = |i: usize| blocks.iter().position(|b| b.contains(&i)).unwrap();
        let pair = |a: usize, b: usize| {
            let (a, b) = (a.min(b), a.max(b));
            k + (0..a).map(|i| k - 1 - i).sum::<usize>() + (b - a - 1)
        };
        (0..n * n)
            .map(|ij| {
                let (i, j) = (ij / n, ij % n);
                if i == j {
                    1.0
                } else if of(i) == of(j) {
                    rho[of(i)]
                } else {
                    rho[pair(of(i), of(j))]
                }
            })
            .collect()
    }

    /// Levels on both sides of the edge, by `1e-17` to `1e-3` relative, for
    /// two and three blocks in two orders: (1) where `loglik` is finite, the
    /// dense `R` is positive definite by faer's eigensolver (`crate::oracle`)
    /// and the density is within [`woodbury_error`] of the oracle's; (2)
    /// where the equilibrated `S`'s exact `‖H⁻¹‖₁`, bounded above from the
    /// oracle's least eigenvalue by `√k / λ_min(H)`, is inside half the limit
    /// `1 / (3k γ_{3k+1})`, it is finite; (3) the two orders agree on which
    /// rows have one, except where an order's estimate is within a factor of
    /// 3 (the estimate's own slack) of the limit.
    #[test]
    fn the_density_is_there_exactly_inside_the_edge_in_any_block_order() {
        use crate::oracle::{self, U};
        let shapes: [(Vec<Vec<usize>>, Vec<usize>); 2] = [
            (vec![vec![0, 1], vec![2, 3]], vec![1, 0]),
            (vec![vec![0, 1], vec![2, 3, 4], vec![5, 6]], vec![2, 1, 0]),
        ];
        let mut seed = 0x278u64;
        let (mut finite, mut none, mut differ, mut near) = (0, 0, 0, 0);
        for (blocks, order) in &shapes {
            let k = blocks.len();
            let n: usize = blocks.iter().map(Vec::len).sum();
            let m = Deco::new(DecoCfg {
                blocks: blocks.clone(),
                ..cfg(n)
            })
            .unwrap();
            let moved: Vec<Vec<usize>> = order.iter().map(|&b| blocks[b].clone()).collect();
            let m2 = Deco::new(DecoCfg {
                blocks: moved.clone(),
                ..cfg(n)
            })
            .unwrap();
            let m_ = (3 * k + 1) as f64 * U;
            let limit = (1.0 - m_) / (3.0 * k as f64 * m_);
            for _ in 0..4000 {
                let within: Vec<f64> = (0..k).map(|_| 0.4 * lcg(&mut seed) + 0.4).collect();
                let t: Vec<f64> = blocks
                    .iter()
                    .zip(&within)
                    .map(|(b, r)| 1.0 + (b.len() as f64 - 1.0) * r)
                    .collect();
                // Between-block values: the first pair at its edge moved by
                // `1e-17..1e-3` either way, the others well inside.
                let mut rho = within.clone();
                for i in 0..k {
                    for j in (i + 1)..k {
                        let nn = (blocks[i].len() * blocks[j].len()) as f64;
                        let edge = (t[i] * t[j] / nn).sqrt();
                        rho.push(if rho.len() == k {
                            let e = 10f64.powf(-17.0 + 7.0 * (lcg(&mut seed) + 1.0));
                            edge * (1.0 + e * lcg(&mut seed).signum())
                        } else {
                            0.2 * edge * lcg(&mut seed)
                        });
                    }
                }
                let r: Vec<f64> = (0..n).map(|_| 1.5 * lcg(&mut seed)).collect();
                let (s1, s2, _, _) = m.block_sums(&r);
                let got = m.loglik(&rho, &s1, &s2);
                // The same levels and row under the other order.
                let mut rho2: Vec<f64> = order.iter().map(|&b| rho[b]).collect();
                for i in 0..k {
                    for j in (i + 1)..k {
                        let (a, b) = (order[i].min(order[j]), order[i].max(order[j]));
                        let p = k + (0..a).map(|x| k - 1 - x).sum::<usize>() + (b - a - 1);
                        rho2.push(rho[p]);
                    }
                }
                let (t1, t2, _, _) = m2.block_sums(&r);
                let got2 = m2.loglik(&rho2, &t1, &t2);

                let s = level_matrix(blocks, &rho);
                let h: Vec<f64> = (0..k * k)
                    .map(|ij| s[ij] / (s[(ij / k) * (k + 1)] * s[(ij % k) * (k + 1)]).sqrt())
                    .collect();
                let least_h = oracle::sym_eigen(&h).0[0];
                let dense = dense_level(blocks, &rho);
                if got.is_finite() {
                    finite += 1;
                    let least = oracle::sym_eigen(&dense).0[0];
                    assert!(
                        least > 0.0,
                        "{rho:?}: a density for an R of eigenvalue {least:e}"
                    );
                    let want = oracle::gaussian_log_density(&dense, &r);
                    let bound = woodbury_error(blocks, &rho, &r)
                        + oracle::gaussian_log_density_error(&dense, &r);
                    oracle::assert_within(got, want, bound, format!("{rho:?}"));
                } else {
                    none += 1;
                    assert!(
                        !(least_h > 0.0 && (k as f64).sqrt() / least_h < 0.5 * limit),
                        "{rho:?}: no density at λ_min(H) {least_h:e}"
                    );
                }
                if got.is_finite() != got2.is_finite() {
                    differ += 1;
                    let f = SpdFactor::of(&s, k).unwrap();
                    let est = f.equilibrated_inverse_norm(&s);
                    if est >= limit / 3.0 {
                        near += 1;
                    }
                    eprintln!("orders differ at {rho:?}: estimate {est:e}, limit {limit:e}");
                }
            }
        }
        eprintln!("finite {finite}, none {none}, orders differ {differ} ({near} near the limit)");
        assert!(finite > 1000 && none > 1000, "{finite} {none}");
        assert_eq!(differ, near, "the orders part only near the limit");
    }

    /// A Gaussian equicorrelated stream: one common factor and `k`
    /// idiosyncratic draws, each by Box and Muller from the test's
    /// generator, with unequal scales and means the standardiser must learn.
    fn gaussian(n: usize, k: usize, rho: f64, seed: u64) -> Vec<Vec<f64>> {
        let mut s = seed;
        let mut normal = move || {
            let (u1, u2) = (0.5 * (lcg(&mut s) + 1.0), 0.5 * (lcg(&mut s) + 1.0));
            (-2.0 * (1.0 - u1).ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };
        (0..n)
            .map(|_| {
                let f = normal();
                (0..k)
                    .map(|i| {
                        let (loc, scale) = (i as f64 - 1.0, 0.5 + 0.4 * i as f64);
                        loc + scale * (rho.sqrt() * f + (1.0 - rho).sqrt() * normal())
                    })
                    .collect()
            })
            .collect()
    }

    /// The realistic case: Gaussian equicorrelated streams of 2, 5 and 20
    /// series at 0.3, 0.6 and 0.9, with scales and means the standardiser
    /// learns, half-life 400, read over the settled rows. The ratio level
    /// reads the truth, under both dynamics, where the mean of `u` reads
    /// the exact `E[u]` (1/3 at 0.6 for two series, 0.40 for twenty): the
    /// bias the level was built to remove.
    #[test]
    fn the_ratio_level_reads_the_equicorrelation_of_a_gaussian_stream() {
        for (k, rho, eu) in [
            (2, 0.3, 0.1535),
            (2, 0.6, 0.3333),
            (5, 0.6, 0.3765),
            (5, 0.9, 0.6548),
            (20, 0.3, 0.2131),
            (20, 0.6, 0.4003),
        ] {
            for linear in [false, true] {
                let mut m = Deco::new(DecoCfg {
                    decay: Decay::Halflife(400.0),
                    dynamics: if linear {
                        DecoDynamics::Linear
                    } else {
                        DecoDynamics::Ew
                    },
                    alpha: linear.then_some(0.01),
                    beta: linear.then_some(0.98),
                    ..cfg(k)
                })
                .unwrap();
                let (mut level, mut u, mut rows) = (0.0, 0.0, 0.0);
                for (i, x) in gaussian(30_000, k, rho, 7 + k as u64).iter().enumerate() {
                    let out = m.step(x, &[], 1.0, 1.0).pred;
                    if i >= 3000 {
                        level += out[1];
                        u += out[0];
                        rows += 1.0;
                    }
                }
                let (level, u) = (level / rows, u / rows);
                assert!(
                    (level - rho).abs() < 0.02,
                    "k {k}, linear {linear}: level {level} for a true {rho}"
                );
                assert!(
                    (u - eu).abs() < 0.02,
                    "k {k}: mean u {u} for E[u] {eu} at a true {rho}"
                );
            }
        }
    }

    /// Both sides of the warm-up's threshold, Kish's effective size 5. With
    /// equal weights and no decay it is the row count: the level learns
    /// from the seventh row, whose standardiser holds six, and not from the
    /// sixth, whose holds five, at weights of 1 and of 0.25, with rows of
    /// no weight among them, which move it nowhere. Under decay it is the
    /// half-life: at 1.70 rows the steady state holds 4.97 effective rows
    /// and the level never learns; at 1.72, 5.03, and it does.
    #[test]
    fn the_level_learns_once_the_standardisers_effective_size_passes_five() {
        for w in [1.0, 0.25] {
            let mut m = Deco::new(DecoCfg {
                decay: Decay::Halflife(f64::INFINITY),
                ..cfg(3)
            })
            .unwrap();
            let mut learned_at = None;
            let mut rows = 0;
            for (i, x) in gaussian(40, 3, 0.5, 3).iter().enumerate() {
                let weight = if i % 4 == 1 { 0.0 } else { w };
                let before = m.standardiser_warm();
                assert_eq!(before, rows > 5, "w {w}, row {i}: {rows} rows before it");
                m.step(x, &[], 1.0, weight);
                if weight > 0.0 {
                    rows += 1;
                }
                if learned_at.is_none() && m.rho[0].is_finite() {
                    learned_at = Some(rows);
                }
                assert_eq!(m.warming(), m.rho[0].is_nan());
            }
            assert_eq!(learned_at, Some(7), "w {w}");
        }
        for (h, learns) in [(1.70, false), (1.72, true)] {
            let mut m = Deco::new(DecoCfg {
                decay: Decay::Halflife(h),
                ..cfg(3)
            })
            .unwrap();
            for x in gaussian(400, 3, 0.5, 5) {
                m.step(&x, &[], 1.0, 1.0);
            }
            assert_eq!(m.rho[0].is_finite(), learns, "half-life {h}");
            assert_eq!(m.warming(), !learns, "half-life {h}");
        }
    }

    /// A gap that takes the history leaves the level the gap's own row,
    /// which its standardiser, warm from before the gap, read; and leaves
    /// the standardiser one effective row. That level is kept, reported,
    /// and taught nothing until the standardiser holds more than five
    /// again, so a row standardised against one row's variance does not
    /// reach it. The mean of `u` learned from those rows.
    #[test]
    fn after_a_gap_that_takes_the_history_the_level_waits_and_keeps_its_value() {
        let rows = gaussian(300, 4, 0.6, 9);
        let mut m = Deco::new(cfg(4)).unwrap();
        for x in &rows[..200] {
            m.step(x, &[], 1.0, 1.0);
        }
        let kept = m.rho[0];
        assert!(kept.is_finite());
        // 2000 half-lives: the decay takes every weight to below 1e-600.
        let after = m.step(&rows[200], &[], 40_000.0, 1.0);
        assert_eq!(after.pred[1], kept, "the level before the gap's row");
        let kept = m.rho[0];
        assert!(
            kept.is_finite() && kept != after.pred[1],
            "the gap's row is the level"
        );
        let mut held = 0;
        for x in &rows[201..] {
            let warm = m.standardiser_warm();
            let out = m.step(x, &[], 1.0, 1.0);
            if !warm {
                held += 1;
                assert_eq!(m.rho[0], kept, "a cold row teaches nothing");
            }
            assert!(!m.warming(), "a level is reported");
            assert!(out.pred[1].is_finite());
        }
        assert_eq!(
            held, 5,
            "the rows whose standardiser holds one to five rows"
        );
        assert_ne!(m.rho[0], kept, "and it learns again");
    }

    /// The bounds, reached: identical columns read 1, and two columns of
    /// opposite sign -1, the edge `−1/(n − 1)` for two, under both dynamics.
    /// A degenerate case: no row carries anything but the bound.
    #[test]
    fn identical_and_opposite_columns_read_the_bounds() {
        for linear in [false, true] {
            for (sign, want) in [(1.0, 1.0), (-1.0, -1.0)] {
                let mut m = Deco::new(DecoCfg {
                    dynamics: if linear {
                        DecoDynamics::Linear
                    } else {
                        DecoDynamics::Ew
                    },
                    alpha: linear.then_some(0.05),
                    beta: linear.then_some(0.9),
                    ..cfg(2)
                })
                .unwrap();
                for x in gaussian(200, 1, 0.0, 4) {
                    m.step(&[x[0], sign * x[0]], &[], 1.0, 1.0);
                }
                assert!(
                    (m.rho[0] - want).abs() < 1e-12,
                    "linear {linear}: {} for {want}",
                    m.rho[0]
                );
            }
        }
    }

    /// Between blocks the level is `C̄/√(V̄_A·V̄_B)`, each pair keeping its
    /// own denominators: on a two-block Gaussian stream, within 0.6 and
    /// between 0.3, the three values read their truths where the row
    /// estimates read low; and the pair's value is its definition, by hand,
    /// over the same rows.
    #[test]
    fn between_blocks_the_level_is_the_ratio_of_the_cross_product() {
        let (within, between): (f64, f64) = (0.6, 0.3);
        let mut s = 31u64;
        let mut normal = move || {
            let (u1, u2) = (0.5 * (lcg(&mut s) + 1.0), 0.5 * (lcg(&mut s) + 1.0));
            (-2.0 * (1.0 - u1).ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };
        let mut m = Deco::new(DecoCfg {
            decay: Decay::Halflife(500.0),
            blocks: vec![vec![0, 1, 2], vec![3, 4]],
            ..cfg(5)
        })
        .unwrap();
        let lam = Decay::Halflife(500.0).factor(1.0);
        let (mut c, mut va, mut vb) = (0.0, 0.0, 0.0);
        let mut kish = Kish { w: 0.0, w2: 0.0 };
        let mut sums = [0.0; 3];
        let mut rows = 0.0;
        for i in 0..20_000 {
            let g = normal();
            let (fa, fb) = (normal(), normal());
            let x: Vec<f64> = (0..5)
                .map(|j| {
                    let f = if j < 3 { fa } else { fb };
                    between.sqrt() * g
                        + (within - between).sqrt() * f
                        + (1.0 - within).sqrt() * normal()
                })
                .collect();
            let r = standardised(&m, &x);
            let out = m.step(&x, &[], 1.0, 1.0).pred;
            if kish.warm() && r.iter().all(|v| v.is_finite()) {
                let (s1a, s1b) = (r[..3].iter().sum::<f64>(), r[3..].iter().sum::<f64>());
                let s2a: f64 = r[..3].iter().map(|v| v * v).sum();
                let s2b: f64 = r[3..].iter().map(|v| v * v).sum();
                c = lam * c + s1a * s1b / 6.0;
                va = lam * va + s2a / 3.0;
                vb = lam * vb + s2b / 2.0;
                let want = c / (va.sqrt() * vb.sqrt());
                assert!(
                    (m.rho[2] - want).abs() < 1e-12,
                    "row {i}: {} vs {want}",
                    m.rho[2]
                );
            }
            kish.take(lam, 1.0);
            if i >= 3000 {
                for (acc, v) in sums.iter_mut().zip(&out[3..6]) {
                    *acc += v;
                }
                rows += 1.0;
            }
        }
        let got: Vec<f64> = sums.iter().map(|v| v / rows).collect();
        for (g, want) in got.iter().zip([within, within, between]) {
            assert!((g - want).abs() < 0.03, "{got:?}");
        }
    }

    /// Saved at every row -- inside the warm-up, at its edge, and after --
    /// and restored, the model goes on to the bit, under both dynamics and
    /// with blocks; the ratio's sums are in the state.
    #[test]
    fn a_saved_ratio_level_goes_on_to_the_bit() {
        for (linear, blocks) in [
            (false, Vec::new()),
            (true, Vec::new()),
            (true, vec![vec![0, 1], vec![2, 3]]),
        ] {
            let mut m = Deco::new(DecoCfg {
                dynamics: if linear {
                    DecoDynamics::Linear
                } else {
                    DecoDynamics::Ew
                },
                alpha: linear.then_some(0.05),
                beta: linear.then_some(0.9),
                blocks,
                ..cfg(4)
            })
            .unwrap();
            let rows = gaussian(60, 4, 0.4, 17);
            for (i, x) in rows.iter().enumerate() {
                let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
                let back: crate::State = rmp_serde::from_slice(&bytes).unwrap();
                let mut back = Deco::restore(&back).unwrap();
                assert_eq!(format!("{back:?}"), format!("{m:?}"), "row {i}");
                let w = if i % 9 == 4 { 0.0 } else { 1.0 };
                let a = m.step(x, &[], 1.0, w);
                let b = back.step(x, &[], 1.0, w);
                let bits = |v: &[f64]| v.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&a.pred), bits(&b.pred), "row {i}");
            }
            assert!(m.rho.iter().all(|v| v.is_finite()));
        }
    }

    /// A state of schema 71 or earlier -- `rho_bar` and `rho_bar_lo`, the
    /// EW mean of `u`, and no `ratio` -- loads with its level restarted
    /// (CLAUDE.md rule 5's twenty-sixth exception): its standardiser, and so
    /// every `u`, to the bit; its level's sums empty, `rho` NaN, the weights
    /// 0 and the share 1; and from there it goes on, to the bit, as this
    /// build's model with the same standardiser and the level emptied by
    /// hand, under both dynamics and with blocks. A state whose sums do not
    /// fit its cfg is refused.
    #[test]
    fn a_state_from_before_the_ratio_restarts_its_level() {
        use crate::{ModelState, StateError};
        for (linear, blocks) in [(false, Vec::new()), (true, vec![vec![0, 1], vec![2, 3]])] {
            let mut m = Deco::new(DecoCfg {
                dynamics: if linear {
                    DecoDynamics::Linear
                } else {
                    DecoDynamics::Ew
                },
                alpha: linear.then_some(0.05),
                beta: linear.then_some(0.9),
                blocks,
                ..cfg(4)
            })
            .unwrap();
            let rows = gaussian(200, 4, 0.4, 2);
            for x in &rows[..100] {
                m.step(x, &[], 1.0, 1.0);
            }
            // The layout of schema 71: the level as `rho_bar` and its low
            // part, no `ratio`.
            let mut v = serde_json::to_value(m.state()).unwrap();
            let inner = v["model"]["Deco"].as_object_mut().unwrap();
            let values = inner["rho"].as_array().unwrap().len();
            inner.remove("ratio");
            inner.insert("rho_bar".into(), serde_json::json!(vec![0.3; values]));
            inner.insert("rho_bar_lo".into(), serde_json::json!(vec![0.0; values]));
            let old: crate::State = serde_json::from_value(v).unwrap();
            let mut back = Deco::restore(&old).unwrap();
            assert_eq!(back.diag, m.diag, "the standardiser keeps its history");
            assert!(back.rho.iter().all(|v| v.is_nan()) && back.warming());
            assert!(back.rho_w.iter().all(|&w| w == 0.0));
            let empty = RatioSums::new(values, values - back.blocks.len(), linear);
            assert_eq!(format!("{:?}", back.ratio), format!("{empty:?}"));
            assert_eq!(back.ratio.w2_share, 1.0, "one effective row: the cold side");
            let mut want = m.clone();
            want.rho = vec![f64::NAN; values];
            want.rho_w = vec![0.0; values];
            want.ratio = RatioSums::new(values, values - want.blocks.len(), linear);
            let (mut relearned, mut held) = (None, 0);
            for (i, x) in rows[100..].iter().enumerate() {
                let a = m.step(x, &[], 1.0, 1.0);
                let b = back.step(x, &[], 1.0, 1.0);
                let c = want.step(x, &[], 1.0, 1.0);
                let bits = |v: &[f64]| v.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&b.pred), bits(&c.pred), "row {i}");
                // The first `values` slots are the `u`s.
                assert_eq!(
                    bits(&a.pred[..values]),
                    bits(&b.pred[..values]),
                    "row {i}: u"
                );
                assert_eq!(a.n_eff, b.n_eff, "row {i}");
                if b.pred[values].is_nan() {
                    held += 1;
                } else if relearned.is_none() {
                    relearned = Some(i);
                }
            }
            // Half-life 20: the share falls below a fifth in about 1.2
            // half-lives of rows.
            assert!(held > 10 && relearned.is_some(), "{held} {relearned:?}");
            assert!(back.rho.iter().all(|v| v.is_finite()));
        }
        // Sums that do not fit the cfg are refused.
        let m = Deco::new(DecoCfg {
            blocks: vec![vec![0, 1], vec![2, 3]],
            ..cfg(4)
        })
        .unwrap();
        type Edit = fn(&mut Deco);
        let edits: [(&str, Edit); 3] = [
            ("a short pair list", |d| d.ratio.den_b.clear()),
            ("linear's sums under ew", |d| {
                d.ratio = RatioSums::new(3, 1, true)
            }),
            ("too few values", |d| d.ratio = RatioSums::new(2, 1, false)),
        ];
        for (what, edit) in edits {
            let mut s = m.state();
            let ModelState::Deco(inner) = &mut s.model else {
                unreachable!()
            };
            edit(inner);
            match Deco::restore(&s) {
                Err(StateError::Invalid(e)) => assert!(e.contains("wrong shape"), "{what}: {e}"),
                other => panic!("{what}: {other:?}"),
            }
        }
    }

    /// A row of weight 0 learns nothing whatever its values (hard rule 9):
    /// one at the standardiser's mean, where `u` is 0/0, and one away from
    /// it, leave the same model to the bit. Every level's weight decays
    /// across the row either way; on the build before PLAN 578h (DECO-1) a
    /// value without an estimate skipped its level's decay, so the two
    /// streams' `rho` parted by 0.17.
    #[test]
    fn a_row_of_no_weight_at_the_mean_learns_what_one_away_from_it_does() {
        let k = 2;
        let rows = stream(60, k, 0.5, 5);
        for dynamics in [DecoDynamics::Ew, DecoDynamics::Linear] {
            let (alpha, beta) = match dynamics {
                DecoDynamics::Ew => (None, None),
                DecoDynamics::Linear => (Some(0.05), Some(0.9)),
            };
            let new = || {
                Deco::new(DecoCfg {
                    dynamics,
                    alpha,
                    beta,
                    decay: Decay::Lam(0.75),
                    ..cfg(k)
                })
                .unwrap()
            };
            // A history every step of which is exact: a first row of weight
            // 4 at `centre`, then rows of weight 1 a clock apart, so the
            // weight stays at 4 and each row takes a quarter, in pairs
            // `centre + e`, `centre - 3e/4` on a grid of sixteenths, each
            // pair leaving the mean at `centre` exactly. A row there has no
            // deviation, and its `u` is 0/0.
            let centre = [1.0, 2.0];
            let grid =
                |x: &[f64]| -> Vec<f64> { x.iter().map(|v| (v * 16.0).round() / 16.0).collect() };
            let (mut at_mean, mut away) = (new(), new());
            for m in [&mut at_mean, &mut away] {
                m.step(&centre, &[], 0.0, 4.0);
            }
            for x in &rows[..30] {
                let e = grid(x);
                let up: Vec<f64> = e.iter().zip(&centre).map(|(e, c)| c + e).collect();
                let down: Vec<f64> = e.iter().zip(&centre).map(|(e, c)| c - 0.75 * e).collect();
                for m in [&mut at_mean, &mut away] {
                    m.step(&up, &[], 1.0, 1.0);
                    m.step(&down, &[], 1.0, 1.0);
                }
            }
            assert!(
                (0..k).all(|i| at_mean.diag.deviation(i, centre[i]) == 0.0),
                "{:?}",
                (0..k)
                    .map(|i| at_mean.diag.mean_pair(i))
                    .collect::<Vec<_>>()
            );
            assert!(
                at_mean.rho_w.iter().all(|&w| w > 0.0),
                "{:?}",
                at_mean.rho_w
            );
            let u = at_mean.step(&centre, &[], 3.0, 0.0).pred[0];
            assert!(u.is_nan(), "the row at the mean has no estimate: {u}");
            away.step(&[1.5, 3.0], &[], 3.0, 0.0);
            let bits = |v: &[f64]| v.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&at_mean.rho_w), bits(&away.rho_w), "{dynamics:?}");
            for x in &rows[30..] {
                let x: Vec<f64> = x.iter().zip(&centre).map(|(e, c)| c + e).collect();
                let a = at_mean.step(&x, &[], 1.0, 1.0).pred;
                let b = away.step(&x, &[], 1.0, 1.0).pred;
                assert_eq!(bits(&a), bits(&b), "{dynamics:?}");
            }
        }
    }

    /// A row far past the spread its history had: standardised values near
    /// `1e180`, whose squares are past the doubles. Its estimate `u` is a
    /// ratio of the squares' degree and is read at a power of two of each
    /// block's own; it was NaN (review 2026-11-23, COV-5). The level does
    /// not learn from it, and stays a number.
    #[test]
    fn a_row_far_past_its_spread_has_an_estimate() {
        let k = 3;
        let mut m = Deco::new(cfg(k)).unwrap();
        for x in stream(60, k, 0.5, 7) {
            let x: Vec<f64> = x.iter().map(|v| 1e-100 * v).collect();
            m.step(&x, &[], 1.0, 1.0);
        }
        let jump = [1e80, 2e80, -0.5e80];
        let r: Vec<f64> = (0..k)
            .map(|i| m.diag.deviation(i, jump[i]) / m.diag.var(i).sqrt() * 1e-180)
            .collect();
        assert!(r.iter().all(|v| v.abs() > 1e-10 && v.is_finite()), "{r:?}");
        let (s1, s2) = (r.iter().sum::<f64>(), r.iter().map(|v| v * v).sum::<f64>());
        let want = (s1 * s1 - s2) / ((k as f64 - 1.0) * s2);
        let out = m.step(&jump, &[], 1.0, 1.0);
        let u = out.pred[0];
        assert!((u - want).abs() <= 1e-12, "{u} against {want}");
        assert!(m.rho.iter().all(|v| v.is_finite()), "{:?}", m.rho);
        let after = m.step(&[0.0, 1e-100, 0.0], &[], 1.0, 1.0);
        assert!(after.pred[1].is_finite(), "{:?}", after.pred);
    }

    /// Gaussian draws by Box–Muller over the uniform `lcg`.
    fn gauss(s: &mut u64) -> f64 {
        let u = 0.5 * (lcg(s) + 1.0);
        let v = 0.5 * (lcg(s) + 1.0);
        (-2.0 * (u.max(1e-300)).ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    /// `k` equicorrelated columns at `rho`, Gaussian or, with `df`, a
    /// multivariate t of `df` degrees of freedom (the whole row over one
    /// `√(χ²_df/df)`): the rows `deco` is for, returns, with heavy tails.
    fn elliptical(n: usize, k: usize, rho: f64, df: Option<u32>, seed: u64) -> Vec<Vec<f64>> {
        let mut s = seed;
        let (a, b) = (rho.sqrt(), (1.0 - rho).sqrt());
        (0..n)
            .map(|_| {
                let f = gauss(&mut s);
                let mut row: Vec<f64> = (0..k).map(|_| a * f + b * gauss(&mut s)).collect();
                if let Some(df) = df {
                    let chi: f64 = (0..df).map(|_| gauss(&mut s).powi(2)).sum();
                    let scale = (chi / f64::from(df)).sqrt();
                    row.iter_mut().for_each(|v| *v /= scale);
                }
                row
            })
            .collect()
    }

    /// The root mean square error of `rho` against the truth from row 1,000.
    fn level_rmse(level: DecoLevel, rows: &[Vec<f64>], truth: f64) -> f64 {
        let mut m = Deco::new(DecoCfg {
            decay: Decay::Halflife(100.0),
            level,
            ..cfg(rows[0].len())
        })
        .unwrap();
        let (mut ss, mut n) = (0.0, 0.0);
        for (i, x) in rows.iter().enumerate() {
            m.step(x, &[], 1.0, 1.0);
            if i >= 1000 {
                ss += (m.rho()[0] - truth).powi(2);
                n += 1.0;
            }
        }
        (ss / n).sqrt()
    }

    /// PLAN 584 M14-6 and M14-15: the two levels on Gaussian rows and on
    /// multivariate t rows of 4 and 3 degrees of freedom (10 series at a
    /// true 0.5, half-life 100, five streams of 6,000 rows each). Both hold
    /// the Gaussian truth; on the heavy tails the ratio, quadratic in the
    /// row, errs more than the bounded level, which reads a statistic that
    /// does not see the row's scale (the review's replica: 0.043 against
    /// 0.030 at 4 degrees, 0.073 against 0.031 at 3).
    #[test]
    fn the_bounded_level_holds_on_heavy_tails_where_the_ratio_does_not() {
        let rmse = |df: Option<u32>, level: DecoLevel| {
            (0..5)
                .map(|seed| level_rmse(level, &elliptical(6000, 10, 0.5, df, 700 + seed), 0.5))
                .sum::<f64>()
                / 5.0
        };
        let (g_ratio, g_bounded) = (rmse(None, DecoLevel::Ratio), rmse(None, DecoLevel::Bounded));
        assert!(
            g_ratio < 0.04 && g_bounded < 0.05,
            "Gaussian: {g_ratio} {g_bounded}"
        );
        for df in [4, 3] {
            let (r, b) = (
                rmse(Some(df), DecoLevel::Ratio),
                rmse(Some(df), DecoLevel::Bounded),
            );
            assert!(b < r && b < 0.05, "t{df}: ratio {r}, bounded {b}");
        }
    }

    /// The bounded level is `g_n⁻¹` of its weighted mean of `u`, written out:
    /// the mean of the `u` the rows report (each learned where the
    /// standardiser is warm), inverted by `level::level_of`; and a pair of
    /// blocks still reads the ratio, the same as under the ratio level.
    #[test]
    fn the_bounded_level_is_its_definition() {
        let rows = elliptical(600, 6, 0.4, None, 5);
        let blocks = vec![vec![0, 1, 2], vec![3, 4, 5]];
        let mk = |level| {
            Deco::new(DecoCfg {
                blocks: blocks.clone(),
                level,
                ..cfg(6)
            })
            .unwrap()
        };
        let (mut b, mut r) = (mk(DecoLevel::Bounded), mk(DecoLevel::Ratio));
        let lam = 0.5f64.powf(1.0 / 20.0);
        let (mut mean, mut w) = (f64::NAN, 0.0);
        for x in &rows {
            let warm = b.standardiser_warm();
            let out = b.step(x, &[], 1.0, 1.0);
            r.step(x, &[], 1.0, 1.0);
            let u = out.pred[0];
            if warm && u.is_finite() {
                let w_new = lam * w + 1.0;
                mean = if mean.is_nan() {
                    u
                } else {
                    mean + (u - mean) / w_new
                };
                w = w_new;
                let want = level::level_of(mean, 3.0, f64::NAN, &mut level::Cache::default());
                assert!(
                    (b.rho()[0] - want).abs() < 1e-12,
                    "{} vs {want}",
                    b.rho()[0]
                );
            } else if warm || w > 0.0 {
                w *= lam;
            }
            assert_eq!(b.rho()[2].to_bits(), r.rho()[2].to_bits(), "the pair");
        }
        assert!(w > 0.0);
    }
}

#[cfg(test)]
#[path = "deco_survivor_tests.rs"]
mod survivor_tests;
