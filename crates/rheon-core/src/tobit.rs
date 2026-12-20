//! Tobit (censored) regression (Tobin 1958; Amemiya 1973), fitted one row
//! at a time by Newton's method in Olsen's (1978) parametrization.
//!
//! **The model.** A latent `y* = x̃'β + o + σ ε`, `ε ~ N(0, 1)`, `x̃ = [1,
//! x]` and `o` a row's offset (0 without one), is seen through limits: below
//! a left limit `L` only that it is at most `L`, above a right limit `U`
//! only that it is at least `U`. A row's target at or below `L` is censored
//! there, at or above `U` censored there, and between them exact. Either
//! limit may be a number or a column, read on each row; with both, the
//! model is the two-limit Tobit.
//!
//! **Olsen's parametrization.** With `γ = β/σ`, `θ = 1/σ`, `ψ = (γ, θ)`,
//! `z = x̃` and `t` the row's target (exact) or limit (censored), the offset
//! taken off, and `e = θ t − z'γ`, a row's log-likelihood is
//!
//! ```text
//! exact       ℓ = ln θ − e²/2 − ½ ln 2π
//! left        ℓ = ln Φ(e)          (y* ≤ L)
//! right       ℓ = ln Φ(−e)         (y* ≥ U)
//! ```
//!
//! each concave in `ψ` (`e` is linear in it, `ln Φ` concave, `ln θ`
//! concave), so the likelihood of any rows is too and has at most one
//! maximum. With `w̃ = (z, −t)` and `λ(a) = φ(a)/Φ(a)`:
//!
//! ```text
//! exact    score  e w̃ + (0, 1/θ)        information  w̃w̃' + diag(0, 1/θ²)
//! left     score −λ(e) w̃                 information  λ(e)(e + λ(e)) w̃w̃'
//! right    score  λ(−e) w̃                information  λ(−e)(−e + λ(−e)) w̃w̃'
//! ```
//!
//! (Olsen 1978; the information is minus the Hessian, positive
//! semi-definite on every row).
//!
//! **The recursion.** An exact row's log-likelihood is `ln θ − ½(w̃'ψ)²`
//! exactly, so it needs no expansion; a censored row's is expanded to
//! second order at the fit that read it. Each target keeps the sums
//!
//! ```text
//! G̃ = Σ v c w̃w̃'                    every row (c = 1 on an exact row)
//! h = Σ v (s + c w̃ w̃'ψ_i)           censored rows, s and c read at ψ_i
//! nₑ = Σ v                           exact rows
//! ```
//!
//! at the rows' weights `v = w λ^age` (`λ = 2^(−Δ/half_life)` a row of clock
//! step `Δ`), and its fit is their maximum: of `h'ψ − ½ ψ'G̃ψ + nₑ ln θ`, by
//! `a = G̃⁻¹h`, `b = G̃⁻¹e_θ`,
//!
//! ```text
//! θ = (a_θ + √(a_θ² + 4 nₑ b_θ)) / 2,     ψ = a + (nₑ/θ) b
//! ```
//!
//! the positive root of `θ² − a_θθ − nₑb_θ = 0`, so `θ > 0` by construction.
//! A row is predicted from `ψ` before it is learned (out of sample), then
//! read at `ψ` into the sums. With no censored row this is the decayed
//! least-squares fit and its maximum-likelihood spread exactly; with them,
//! one Newton step a row that keeps all of every row's score, however far
//! out the row is, and a stretch of censored rows only fades the exact
//! rows' `nₑ ln θ`, which it holds exactly at every `θ`. A `G̃` with no
//! factor (`solve_failures`, as after a censored stretch of many
//! half-lives at a limit of 0, whose rows carry nothing on `θ`) leaves `ψ`
//! where it was; the sums keep the row.
//!
//! **The start.** Before a target has a fit it predicts nothing. Its
//! learned rows are buffered, and fitted to convergence by Newton's method
//! with step halving at their decayed weights (from `θ = 1/s` and the
//! intercept `m/s`, `m` and `s` the rows' weighted mean and spread). A fit is
//! taken only where it converged -- its Newton decrement `S'H⁻¹S` at most
//! `1e-16` of the rows' weight -- and where the rows identify it: the
//! information has a Cholesky factor with every pivot at least `1e-12` of
//! its own diagonal, the share of each coefficient's information that the
//! ones before it do not explain. Where the start's information has no
//! factor the target withholds named `not_identified` (fewer rows than
//! `k + 2`, a feature constant over them, or every row censored at one
//! fixed limit, where `θL` is not told from the intercept); where the
//! passes run to where it has none, or to their cap, `not_converged` (exact
//! rows on a line: `σ → 0`, no maximum). No row count
//! gates it: the fit is tried at every learned row from `k + 2` until the
//! first is taken or `max(2(k + 2), 16)` rows are held, then at each
//! doubling of the rows, the places that bound the tries' cost.
//!
//! **The refit** is `glm`'s adaptive refit ([`crate::refit_rule`]), with the
//! information's leverages `h_i = v_i tr(I_i I⁻¹)`: a try that is taken and
//! not committed installs its fit and the sums of its rows at it, whose
//! maximum it is, so the rows until the next try are the recursion's from
//! it. A try commits where every row's leverage is at most 1/16 and the
//! rows are 16 a degree of freedom (or the bulk's rule), and the one-pass
//! recursion run since the last try is within a quarter of a standard
//! error of the try's batch fit `b`,
//!
//! ```text
//! L² = (ψ_rec − b)' I(b) (ψ_rec − b) / u ≤ 1/16       u the weights' own size
//! ```
//!
//! or, under decay, wherever the last try's rows have kept at most 7.5% of
//! their weight ([`crate::refit_rule::plateaued`]): under a half-life the
//! rows' Kish count stops near 2.9 half-lives, so a short one would never
//! meet the leverage rule. The first try does not commit. A commit sets `ψ
//! = b`, the sums to its rows' at `b`, and frees the buffer. A buffer that
//! fills the room `max_state_bytes` leaves it first slides: its oldest
//! quarter is frozen at the try's fit into sums of the same form, `G̃_f`,
//! `h_f` and `n_f`, that stand for those rows' log-likelihood as
//!
//! ```text
//! ℓ_f(ψ) = h_f'ψ − ½ ψ'G̃_f ψ + n_f ln θ
//! ```
//!
//! (exactly for the exact rows), decayed as the rows' weights are, and
//! every later try fits the rows held beside it, committing where its
//! replay passes or the plateau holds. A room reached with no fit taken
//! drops its oldest quarter, named `above_max_state_bytes`.
//!
//! **The gate.** A fit is served where its estimation error inflates the
//! row's error over the noise by at most `max_error_inflation` (√2 by
//! default), read as
//!
//! ```text
//! √(1 + max(q / (n_e − q − 1),  u a'I⁻¹a))
//! ```
//!
//! with `q = k + 2` the fit's numbers, `n_e` the Kish count `(Σw)²/Σw²` of
//! the exact rows (under fixed limits they alone carry `σ`; infinite at
//! `n_e ≤ q + 1`), `a =
//! (z, −z'γ/θ)`, so that `a'I⁻¹a/θ²` is the estimation variance of the
//! row's latent mean, `I = G̃ + (nₑ/θ²) e_θe_θ'` the information of the sums
//! at `ψ`, and `u = Σw²/Σw` of the rows learned. The first is the bound a
//! linear fit of `q` numbers reads on its rows, the second the row's own:
//! neither alone keeps a fit of a few rows from being served, after the
//! start, after a gap or after a stretch of censored rows. It reads the
//! rows in hand, so it opens again by itself; under a half-life short
//! enough that the exact rows never number `2q + 1`, it never opens. A
//! target with no fit reads not a number and is withheld for the start's
//! own reason. `row_error_inflation_into` is the row form alone.
//!
//! It reads the latent mean's error, where `pred` is the recorded target's
//! mean, and the two part where a target sits at its limit. Rows there say
//! only that the latent mean is far past it, so as the exact rows before
//! them fade its error grows: a group all at its limit under a half-life is
//! served for its first four half-lives or so and withheld from five or six
//! on until exact rows return, though `pred` (the limit) is then right.
//! Under limit columns the limits' own spread carries `σ` as well, but the
//! bound still counts exact rows, so a stream with few opens late and one
//! with none never does.
//!
//! **What a row reports.** Per target, before the row: `pred`, the
//! censored mean `E[y | x]`, the mean of the target as it is seen, clamped
//! to the limits, so that `resid` is centered as any regression's is; the
//! latent mean `μ = x̃'β + o`; `P(censored)`, the chance the target is at or
//! past a limit; and `σ`:
//!
//! ```text
//! E[y | x] = μ + σ G((L − μ)/σ) − σ G((μ − U)/σ),   G(a) = a Φ(a) + φ(a)
//! P(censored) = Φ((L − μ)/σ) + Φ((μ − U)/σ)
//! ```
//!
//! (a side without a limit adds nothing), and on a row whose target is
//! exact its standardized residual `(y − μ)/σ`, under the model a standard
//! normal cut at the limits' own `(L − μ)/σ` and `(U − μ)/σ`; a censored
//! target has none. `coef` is `β = γ/θ` then `σ = 1/θ`. A
//! row whose limits are not ordered (left at or above right) teaches
//! nothing and has no censored mean: its prediction is withheld, named
//! `outside_link_range`.
//!
//! **Class: approximate.** The one-pass fit follows the decayed maximum of
//! the likelihood, not to the bit: each censored row's expansion is taken
//! at the fit before it.
//!
//! **Weights.** `n_eff` is the decayed weight before the row (hard rule 8);
//! each target's own weight, of the rows that carried it, gates its
//! prediction. A factor on every weight moves no fit: the likelihood is
//! scaled, its maximum is not, and the decrement, the replay and the
//! leverages are read in the weights' own size.
//!
//! **State.** Per target `ψ`, `G̃`, `h` and `nₑ`, `8 ((k + 2)(k + 3)/2 + 2(k +
//! 2) + 1)` bytes, the frozen sums' as many again while the buffer slides,
//! the gate's three sums, and the buffer until the start commits: `8 (k +
//! 3)` bytes a row, within the room `max_state_bytes` leaves.

use serde::{Deserialize, Serialize};

use crate::Decay;
use crate::huber_refit::RefitStatus;
use crate::model::{ModelState, OnlineModel, Reason, State, StateError, Step, check_schema};

mod fit;
mod refit;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod refit_tests;

#[cfg(test)]
mod sums_tests;

use fit::{Design, EXACT, LEFT, RIGHT, at};

/// The settings of a [`Tobit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TobitCfg {
    pub n_features: usize,
    pub n_targets: usize,
    pub fit_intercept: bool,
    pub decay: Decay,
    /// A left limit for every row; `None` where there is none, or where a
    /// column gives it (`left_column`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left: Option<f64>,
    /// A right limit for every row, as `left`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right: Option<f64>,
    /// Each row's left limit is a value it carries after its features (and
    /// its offset).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub left_column: bool,
    /// Each row's right limit likewise, after its left one.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub right_column: bool,
    /// Each row carries an offset after its features, added to its latent
    /// mean.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub offset: bool,
    pub min_weight: f64,
    /// The bytes a group's state may hold, the start's buffer included;
    /// `None` is [`crate::DEFAULT_STATE_BYTES`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
}

impl Default for TobitCfg {
    fn default() -> Self {
        Self {
            n_features: 1,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(f64::INFINITY),
            left: Some(0.0),
            right: None,
            left_column: false,
            right_column: false,
            offset: false,
            min_weight: 0.0,
            max_state_bytes: None,
        }
    }
}

impl TobitCfg {
    fn design(&self) -> Design {
        Design {
            nf: self.n_features,
            icpt: self.fit_intercept,
        }
    }

    /// The fit's numbers, `ψ = (γ, θ)`: the intercept, a slope a feature,
    /// and `θ`.
    pub fn n_params(&self) -> usize {
        self.design().np()
    }

    /// The values a row carries after its features: its offset, then its
    /// left limit and its right one, each where the settings take it.
    pub fn row_extras(&self) -> usize {
        usize::from(self.offset) + usize::from(self.left_column) + usize::from(self.right_column)
    }

    /// A row's features, its offset (0 without one) and its limits.
    #[inline]
    fn split<'a>(&self, x: &'a [f64]) -> (&'a [f64], f64, Option<f64>, Option<f64>) {
        let nf = self.n_features.min(x.len());
        let (f, e) = x.split_at(nf);
        let mut i = 0;
        let mut next = |on: bool| {
            if on {
                let v = e.get(i).copied();
                i += 1;
                v
            } else {
                None
            }
        };
        let o = next(self.offset).unwrap_or(0.0);
        let lo = next(self.left_column).or(self.left);
        let hi = next(self.right_column).or(self.right);
        (f, o, lo, hi)
    }

    /// The bytes a group's state takes besides the start's buffers.
    pub fn fixed_bytes(&self) -> Option<u64> {
        let np = self.n_params() as u64;
        let packed = np.checked_mul(np + 1)? / 2;
        // `ψ`, `G̃` and `h`, the frozen `G̃_f` and `h_f`, and 21 numbers of
        // counts, weights and shares a target; 4 shared.
        let per = packed
            .checked_mul(2)?
            .checked_add(np.checked_mul(3)?)?
            .checked_add(21)?;
        (self.n_targets as u64)
            .checked_mul(per)?
            .checked_add(4)?
            .checked_mul(8)
    }

    /// The cap on the state's bytes.
    pub fn cap(&self) -> u64 {
        self.max_state_bytes
            .unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES)
    }

    /// The rows a target's start may hold: what the cap leaves past the
    /// fixed part, shared by the targets.
    pub fn room_rows(&self) -> u32 {
        let fixed = self.fixed_bytes().unwrap_or(u64::MAX);
        let per = (self.design().width() as u64)
            .saturating_mul(8)
            .saturating_mul(self.n_targets.max(1) as u64);
        u32::try_from(self.cap().saturating_sub(fixed) / per.max(1)).unwrap_or(u32::MAX)
    }

    /// The rows the first try at doubling needs held: `max(2(k + 2), 16)`.
    fn first_check(&self) -> u32 {
        crate::refit_rule::first_check(self.n_params(), u32::MAX)
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        no.take(self.decay.check().map_err(|e| format!("tobit: {e}")));
        if self.n_targets == 0 {
            no.refuse(
                "tobit: the model needs at least one target, but it has none. Name a column in \
                 targets.",
            );
        }
        if self.left.is_some() && self.left_column {
            no.refuse(
                "tobit: left and left_column both give the left limit. Give a number in left, \
                 or a column in left_column.",
            );
        }
        if self.right.is_some() && self.right_column {
            no.refuse(
                "tobit: right and right_column both give the right limit. Give a number in \
                 right, or a column in right_column.",
            );
        }
        let has_left = self.left.is_some() || self.left_column;
        let has_right = self.right.is_some() || self.right_column;
        if !has_left && !has_right {
            no.refuse(
                "tobit: it needs a limit, but has neither a left nor a right one: with none no \
                 row is censored, and the fit is a linear regression's. Give left or right (or \
                 a column in left_column or right_column), or use ewridge.",
            );
        }
        for (name, v) in [("left", self.left), ("right", self.right)] {
            if let Some(v) = v
                && !crate::model::usable(v)
            {
                no.refuse(format!(
                    "tobit: {name} must be a finite number, but it is {v}. Give the limit, or \
                     leave {name} out for none on that side."
                ));
            }
        }
        if let (Some(l), Some(u)) = (self.left, self.right)
            && l >= u
        {
            no.refuse(format!(
                "tobit: left must be below right, but left is {l} and right is {u}: no target \
                 could lie between them. Give a left limit below the right one."
            ));
        }
        no.take(crate::model::check_min_weight("tobit", self.min_weight));
        no.take(crate::clock_span::check_max_state_bytes(
            "tobit",
            self.max_state_bytes,
        ));
        no.stop_here()?;
        if self.room_rows() < self.first_check() {
            let width = 8 * self.design().width() as u64 * self.n_targets as u64;
            let need = self
                .fixed_bytes()
                .unwrap_or(u64::MAX)
                .saturating_add(width.saturating_mul(u64::from(self.first_check())));
            no.refuse(format!(
                "tobit: the start's buffer needs room for {} rows a target ({} bytes a group with \
                 {} targets and {} features), above {}. Use fewer features or targets, or {}.",
                self.first_check(),
                need,
                self.n_targets,
                self.n_features,
                crate::cap_words::cap_of(self.cap()),
                crate::cap_words::raise_at_least_clause(need)
            ));
        }
        no.finish()
    }
}

/// Why a target with no fit has none (the module docs, *The start*).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Wait {
    /// Fewer learned rows than the fit has numbers, or no try yet.
    #[default]
    Warm,
    /// The last try's information had no factor.
    NotIdentified,
    /// The last try's likelihood still rose when its passes ran out.
    NotConverged,
    /// The buffer reached its room with no fit taken, and dropped rows.
    AboveRoom,
}

fn is_warm(w: &Wait) -> bool {
    *w == Wait::Warm
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

fn is_one(v: &f64) -> bool {
    *v == 1.0
}

fn one() -> f64 {
    1.0
}

/// One target's start (the module docs, *The start* and *The refit*).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Start {
    /// The rows held, [`Design::width`] numbers each: features, `t`, the
    /// censoring, the weight decayed to now. Empty once committed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    rows: Vec<f64>,
    /// Learned rows since the stream began, until the commit.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    learned: u32,
    /// `learned` at the last try; 0 before one.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    tried: u32,
    /// The share of their weight the rows of the last try keep, and of the
    /// rows from midway to the next try ([`crate::refit_rule::plateaued`]).
    #[serde(default = "one", skip_serializing_if = "is_one")]
    kept: f64,
    #[serde(default = "one", skip_serializing_if = "is_one")]
    kept_mid: f64,
    /// Rows frozen into `frozen_gram`, `frozen_score` and `frozen_exact`
    /// (`G̃_f`, `h_f` and `n_f`, [`fit::sums`] at the fit that froze them),
    /// and their weight.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    frozen: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    frozen_gram: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    frozen_score: Vec<f64>,
    #[serde(default, skip_serializing_if = "is_zero")]
    frozen_exact: f64,
    #[serde(default, skip_serializing_if = "is_zero")]
    frozen_w: f64,
    /// Rows the room dropped with no fit to freeze them at.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    dropped: u32,
    /// Committed: the buffer is freed and the recursion runs alone.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    done: bool,
    /// The committing fit's Newton passes.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    passes: u32,
    /// The buffer reached its room before a commit (latched).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    at_room: bool,
    /// Why there is no fit, while there is none.
    #[serde(default, skip_serializing_if = "is_warm")]
    wait: Wait,
}

impl Start {
    fn new() -> Self {
        Self {
            rows: Vec::new(),
            learned: 0,
            tried: 0,
            kept: 1.0,
            kept_mid: 1.0,
            frozen: 0,
            frozen_gram: Vec::new(),
            frozen_score: Vec::new(),
            frozen_exact: 0.0,
            frozen_w: 0.0,
            dropped: 0,
            done: false,
            passes: 0,
            at_room: false,
            wait: Wait::Warm,
        }
    }

    fn held(&self, width: usize) -> u32 {
        u32::try_from(self.rows.len() / width.max(1)).unwrap_or(u32::MAX)
    }
}

/// A Tobit regression, one fit per target (the module docs).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tobit {
    cfg: TobitCfg,
    /// Per target `ψ = (γ, θ)`; empty until the start takes a fit.
    psi: Vec<Vec<f64>>,
    /// Per target the sums `G̃`, packed lower, and `h`, and `nₑ` (the module
    /// docs, *The recursion*); empty, and 0, with `psi`.
    gram: Vec<Vec<f64>>,
    score: Vec<Vec<f64>>,
    exact: Vec<f64>,
    start: Vec<Start>,
    /// The weight before the row, decayed: `n_eff`.
    w_sum: f64,
    /// Per target, the weight of the rows that carried it.
    w_target: Vec<f64>,
    /// Per target, `Σw²` of those rows while the default floor reads
    /// Kish's size; empty, and not written, otherwise.
    #[serde(default, skip_serializing_if = "crate::sqsum::squares_off")]
    kish: crate::sqsum::Squares,
    /// Per target, the weights' own size ([`crate::own_size`]); empty while
    /// every one is 1.
    #[serde(default, skip_serializing_if = "crate::own_size::unit")]
    own_size: Vec<f64>,
    /// Per target, of every row learned, decayed: the exact rows' `Σw` and
    /// `Σw²`, and all the rows' `Σw²`, for the noise gate (the module docs,
    /// *The gate*).
    exact_w: Vec<f64>,
    exact_w2: Vec<f64>,
    w2: Vec<f64>,
    /// Rows whose step found no factor of `G̃`.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    solve_failures: u64,
    /// The first target whose buffer reached its room, not yet said.
    #[serde(skip)]
    room_notice: Option<usize>,
    #[serde(skip)]
    work: Work,
    /// Every try's outcome, for the tests.
    #[cfg(test)]
    #[serde(skip)]
    tried: Vec<refit::Tried>,
}

/// The scratch a row works in, and per target the factor of `G̃` as the
/// state holds it, where the last step made one (`fac_ok`): the gate reads
/// it, else factors `G̃` itself, to the same bits.
#[derive(Debug, Clone, Default)]
struct Work {
    w: Vec<f64>,
    a: Vec<f64>,
    extra: Vec<f64>,
    fac: Vec<Vec<f64>>,
    fac_ok: Vec<bool>,
    fit: fit::Work,
}

thread_local! {
    /// Scratch for the gate's `&self` read: a factor where the step left
    /// none, and the row's `a`.
    static GATE_BUFS: std::cell::Cell<Option<Box<GateBufs>>> =
        const { std::cell::Cell::new(None) };
}

#[derive(Default)]
struct GateBufs {
    l: Vec<f64>,
    a: Vec<f64>,
}

/// Equal states: the scratch and an unsaid notice are no part of one.
impl PartialEq for Tobit {
    fn eq(&self, o: &Self) -> bool {
        self.cfg == o.cfg
            && self.psi == o.psi
            && self.gram == o.gram
            && self.score == o.score
            && self.exact == o.exact
            && self.start == o.start
            && self.exact_w == o.exact_w
            && self.exact_w2 == o.exact_w2
            && self.w2 == o.w2
            && self.w_sum == o.w_sum
            && self.w_target == o.w_target
            && self.kish == o.kish
            && self.own_size == o.own_size
            && self.solve_failures == o.solve_failures
    }
}

/// A row's censoring for a target `y`, with its `t` (the offset `o` taken
/// off): `None` where both limits are given and not ordered.
#[inline]
fn classify(y: f64, o: f64, lo: Option<f64>, hi: Option<f64>) -> Option<(f64, f64)> {
    if let (Some(l), Some(u)) = (lo, hi)
        && l.partial_cmp(&u) != Some(std::cmp::Ordering::Less)
    {
        return None;
    }
    if let Some(l) = lo
        && y <= l
    {
        return Some((l - o, LEFT));
    }
    if let Some(u) = hi
        && y >= u
    {
        return Some((u - o, RIGHT));
    }
    Some((y - o, EXACT))
}

/// Whether a row's limits are ordered, so it can be read and learned.
#[inline]
fn ordered(lo: Option<f64>, hi: Option<f64>) -> bool {
    match (lo, hi) {
        (Some(l), Some(u)) => l < u,
        _ => true,
    }
}

impl Tobit {
    pub fn new(cfg: TobitCfg) -> Result<Self, String> {
        cfg.validate()?;
        let m = cfg.n_targets;
        let mut t = Self {
            psi: vec![Vec::new(); m],
            gram: vec![Vec::new(); m],
            score: vec![Vec::new(); m],
            exact: vec![0.0; m],
            start: vec![Start::new(); m],
            exact_w: vec![0.0; m],
            exact_w2: vec![0.0; m],
            w2: vec![0.0; m],
            w_sum: 0.0,
            w_target: vec![0.0; m],
            kish: Default::default(),
            own_size: Vec::new(),
            solve_failures: 0,
            room_notice: None,
            work: Work::default(),
            #[cfg(test)]
            tried: Vec::new(),
            cfg,
        };
        t.ensure_work();
        Ok(t)
    }

    fn ensure_work(&mut self) {
        let np = self.cfg.n_params();
        let m = self.cfg.n_targets;
        self.work.w.resize(np, 0.0);
        self.work.a.resize(np, 0.0);
        self.work.fac.resize(m, Vec::new());
        self.work.fac_ok.resize(m, false);
        self.work.fit.ensure(np);
    }

    pub fn cfg(&self) -> &TobitCfg {
        &self.cfg
    }

    /// Whether target `j` has a fit.
    pub fn started(&self, j: usize) -> bool {
        self.psi.get(j).is_some_and(|p| !p.is_empty())
    }

    /// Per target `[β, σ]`: the intercept and slopes `γ/θ`, then `σ = 1/θ`;
    /// NaN until the start takes a fit.
    pub fn coefficients(&self) -> Vec<Vec<f64>> {
        let np = self.cfg.n_params();
        (0..self.cfg.n_targets)
            .map(|j| {
                let mut row = vec![f64::NAN; np];
                self.coefficient_row_into(j, &mut row);
                row
            })
            .collect()
    }

    /// Row `j` of [`Self::coefficients`] into `dst`: `false`, and `dst`
    /// untouched, where there is no row `j`, it is not `dst`'s length, or
    /// the target has no fit yet (the bank writes a null `coef`).
    pub fn coefficient_row_into(&self, j: usize, dst: &mut [f64]) -> bool {
        let np = self.cfg.n_params();
        if j >= self.cfg.n_targets || dst.len() != np || self.psi[j].is_empty() {
            return false;
        }
        let psi = &self.psi[j];
        let sigma = 1.0 / psi[np - 1];
        for (d, g) in dst.iter_mut().zip(&psi[..np - 1]) {
            *d = g * sigma;
        }
        dst[np - 1] = sigma;
        true
    }

    /// Whether any target has a fit: before one, there are no coefficients
    /// to report.
    pub fn has_fit(&self) -> bool {
        self.psi.iter().any(|p| !p.is_empty())
    }

    /// Per target `ψ = (γ, θ)` as the state holds it (empty without a fit).
    pub fn olsen(&self) -> &[Vec<f64>] {
        &self.psi
    }

    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    pub fn target_weights(&self) -> &[f64] {
        &self.w_target
    }

    pub fn solve_failures(&self) -> u64 {
        self.solve_failures
    }

    /// How each target's start stands, in the words every refit reports.
    pub fn refit_status(&self) -> Vec<RefitStatus> {
        let width = self.cfg.design().width();
        self.start
            .iter()
            .map(|s| RefitStatus {
                learned: if s.done { s.learned } else { s.held(width) },
                done: s.done,
                passes: s.passes,
                abandoned: false,
                failed: false,
                over_budget: false,
                at_room: s.at_room,
            })
            .collect()
    }

    /// The most bytes the start's buffers can hold: the room, a target's
    /// rows of `k + 3` numbers.
    pub fn refit_reservation(&self) -> usize {
        let rows = self.cfg.room_rows() as usize;
        self.cfg
            .n_targets
            .saturating_mul(8)
            .saturating_mul(rows)
            .saturating_mul(self.cfg.design().width())
    }

    /// The first target whose buffer reached its room since the last call,
    /// said once.
    pub fn take_room_notice(&mut self) -> Option<usize> {
        self.room_notice.take()
    }

    /// The state's bytes as it stands: the fixed part and the buffers.
    pub fn state_bytes(&self) -> u64 {
        let held: u64 = self.start.iter().map(|s| s.rows.len() as u64 * 8).sum();
        self.cfg
            .fixed_bytes()
            .unwrap_or(u64::MAX)
            .saturating_add(held)
    }

    /// Target `j`'s weights' own size `u`.
    fn unit(&self, j: usize) -> f64 {
        crate::own_size::of(&self.own_size, j)
    }

    /// The latent mean and spread of target `j` at features `f`, offset `o`.
    #[inline]
    fn latent(&self, j: usize, f: &[f64], o: f64) -> (f64, f64) {
        let d = self.cfg.design();
        let psi = &self.psi[j];
        let sigma = 1.0 / psi[d.p()];
        (sigma * d.zg(f, psi) + o, sigma)
    }

    /// The row's read before it is learned, into `pred` and `extra` (the
    /// module docs, *What a row reports*): per target with a fit that meets
    /// its floor, the censored mean in `pred`, and in `extra` (`4m`, NaN where
    /// not read) the latent means, the chances of censoring, the spreads `σ`
    /// and, where `y` carries the target exactly, its standardized residual
    /// `(y − μ)/σ`. `true` where a target with a fit is withheld because the
    /// row's limits are not ordered, so it has no censored mean.
    fn read_into(
        &self,
        x: &[f64],
        y: &[Option<f64>],
        floor: f64,
        pred: &mut Vec<f64>,
        extra: &mut Vec<f64>,
    ) -> bool {
        let m = self.cfg.n_targets;
        pred.clear();
        pred.resize(m, f64::NAN);
        extra.clear();
        extra.resize(4 * m, f64::NAN);
        let (f, o, lo, hi) = self.cfg.split(x);
        let mut crossed = false;
        for j in 0..m {
            if !self.started(j) || !self.kish.meets(j, self.w_target[j], floor) {
                continue;
            }
            let (mu, sigma) = self.latent(j, f, o);
            if !(mu.is_finite() && sigma.is_finite()) {
                continue;
            }
            if !ordered(lo, hi) {
                crossed = true;
                continue;
            }
            let (mean, prob) = fit::censored(mu, sigma, lo, hi);
            pred[j] = mean;
            extra[j] = mu;
            extra[m + j] = prob;
            extra[2 * m + j] = sigma;
            if let Some(yj) = y
                .get(j)
                .copied()
                .flatten()
                .filter(|v| crate::model::usable(*v))
                && classify(yj, o, lo, hi).is_some_and(|(_, kind)| kind == EXACT)
            {
                extra[3 * m + j] = (yj - mu) / sigma;
            }
        }
        crossed
    }

    /// Age target `j`'s state by the row's decay `lam`: `G`, the buffer's
    /// weights, the frozen sums and the plateau's shares.
    fn age(&mut self, j: usize, lam: f64) {
        if lam == 1.0 {
            return;
        }
        for g in self.gram[j].iter_mut().chain(self.score[j].iter_mut()) {
            *g *= lam;
        }
        self.exact[j] *= lam;
        self.work.fac_ok[j] = false;
        let lam2 = lam * lam;
        self.exact_w[j] *= lam;
        self.exact_w2[j] *= lam2;
        self.w2[j] *= lam2;
        let width = self.cfg.design().width();
        let s = &mut self.start[j];
        if s.done {
            return;
        }
        for row in s.rows.chunks_exact_mut(width) {
            row[width - 1] *= lam;
        }
        for v in s.frozen_gram.iter_mut().chain(s.frozen_score.iter_mut()) {
            *v *= lam;
        }
        s.frozen_exact *= lam;
        s.frozen_w *= lam;
        if s.tried > 0 {
            s.kept *= lam;
            if s.learned > crate::refit_rule::midway(s.tried) {
                s.kept_mid *= lam;
            }
        }
    }

    /// One recursion step of target `j` on a row (the module docs, *The
    /// recursion*): the row's terms read at `ψ` added to the sums, and `ψ`
    /// their maximum.
    fn recurse(&mut self, j: usize, f: &[f64], t: f64, kind: f64, w: f64) {
        let d = self.cfg.design();
        let np = d.np();
        let psi = &self.psi[j];
        let Some(r) = fit::read_row(d.zg(f, psi), psi[d.p()], t, kind) else {
            return;
        };
        let wk = &mut self.work;
        d.tilde(f, t, &mut wk.w);
        fit::add_row(np, &r, w, psi, &wk.w, &mut self.gram[j], &mut self.score[j]);
        if r.exact {
            self.exact[j] += w;
        }
        self.solve(j);
    }

    /// `ψ` of target `j` from its sums ([`fit::root`]), the factor of `G̃`
    /// kept for the gate. A `G̃` with no factor counts a solve failure and
    /// leaves `ψ` where it was; the sums keep every row.
    fn solve(&mut self, j: usize) {
        let np = self.cfg.n_params();
        let wk = &mut self.work;
        let l = &mut wk.fac[j];
        if !fit::factor(&self.gram[j], np, l) {
            wk.fac_ok[j] = false;
            self.solve_failures += 1;
            return;
        }
        wk.fac_ok[j] = true;
        // No root (no exact weight and a score that does not push `θ` up,
        // or a non-finite step): the fit stands, counted as the failed
        // factor is.
        if !fit::root(
            l,
            np,
            &self.score[j],
            self.exact[j],
            &mut wk.a,
            &mut self.psi[j],
        ) {
            self.solve_failures += 1;
        }
    }

    /// The gate's bound for target `j`: `q / (n_e − q − 1)`, `n_e` the Kish
    /// count of the exact rows, infinite at `n_e ≤ q + 1` (the module docs,
    /// *The gate*).
    fn gate_bound(&self, j: usize) -> f64 {
        let q = self.cfg.n_params() as f64;
        let (s, s2) = (self.exact_w[j], self.exact_w2[j]);
        let n = if s > 0.0 && s2 > 0.0 { s * s / s2 } else { 0.0 };
        if n > q + 1.0 {
            q / (n - q - 1.0)
        } else {
            f64::INFINITY
        }
    }

    /// The gate's row form for target `j` at features `f`: `u a'I⁻¹a`, the
    /// estimation variance of the row's latent mean over `σ²`, with `a =
    /// (z, −z'γ/θ)`, `I = G̃ + (nₑ/θ²) e_θe_θ'` the information of the sums
    /// at `ψ` and `u = Σw²/Σw` of the rows learned. Infinite where `G̃` has
    /// no factor or the rows no weight.
    fn gate_row(&self, j: usize, f: &[f64]) -> f64 {
        let d = self.cfg.design();
        let (np, p) = (d.np(), d.p());
        let psi = &self.psi[j];
        let theta = psi[p];
        let u = self.w2[j] / self.w_target[j];
        if !(u.is_finite() && u >= 0.0) {
            return f64::INFINITY;
        }
        crate::scratch::lend(&GATE_BUFS, |b| {
            let (own, a) = (&mut b.l, &mut b.a);
            let l: &[f64] = if self.work.fac_ok.get(j).copied().unwrap_or(false) {
                &self.work.fac[j]
            } else if fit::factor(&self.gram[j], np, own) {
                own
            } else {
                return f64::INFINITY;
            };
            a.resize(np, 0.0);
            d.tilde(f, d.zg(f, psi) / theta, a);
            // `θ` is the last number, so `I`'s factor is `G̃`'s with its
            // last pivot grown by `nₑ/θ²`.
            let mut quad = 0.0;
            for i in 0..np {
                let mut acc = a[i];
                for m in 0..i {
                    acc -= l[at(i, m)] * a[m];
                }
                let piv = if i == p {
                    let lpp = l[at(p, p)];
                    (lpp * lpp + self.exact[j] / (theta * theta)).sqrt()
                } else {
                    l[at(i, i)]
                };
                a[i] = acc / piv;
                quad += a[i] * a[i];
            }
            let h = u * quad;
            if h.is_finite() { h } else { f64::INFINITY }
        })
    }

    fn check_restored(&self) -> Result<(), StateError> {
        let cfg = &self.cfg;
        let (m, d) = (cfg.n_targets, cfg.design());
        let (np, width) = (d.np(), d.width());
        let packed = np * (np + 1) / 2;
        let shaped = self.psi.len() == m
            && self.gram.len() == m
            && self.score.len() == m
            && self.exact.len() == m
            && self.start.len() == m
            && self.w_target.len() == m
            && self.exact_w.len() == m
            && self.exact_w2.len() == m
            && self.w2.len() == m
            && self.kish.fits(m)
            && crate::own_size::fits(&self.own_size, m)
            && (0..m).all(|j| {
                let (p, g, h) = (&self.psi[j], &self.gram[j], &self.score[j]);
                (p.is_empty() && g.is_empty() && h.is_empty() && self.exact[j] == 0.0)
                    || (p.len() == np && g.len() == packed && h.len() == np)
            })
            && self.start.iter().all(|s| {
                s.rows.len() % width == 0
                    && (!s.done || s.rows.is_empty())
                    && ((s.frozen == 0 && s.frozen_gram.is_empty() && s.frozen_score.is_empty())
                        || (s.frozen > 0
                            && s.frozen_gram.len() == packed
                            && s.frozen_score.len() == np))
            });
        if !shaped {
            return Err(crate::model::damaged(
                "tobit",
                "its running sums have the wrong shape",
            ));
        }
        let non_negative = |v: &f64| v.is_finite() && *v >= 0.0;
        let finite = |v: &f64| v.is_finite();
        let p = d.p();
        let kinds = |s: &Start| {
            s.rows.chunks_exact(width).all(|r| {
                r.iter().all(finite)
                    && [EXACT, LEFT, RIGHT].contains(&r[width - 2])
                    && r[width - 1] >= 0.0
            })
        };
        if !self.psi.iter().flatten().all(finite)
            || !self.psi.iter().all(|v| v.is_empty() || v[p] > 0.0)
            || !self.gram.iter().chain(&self.score).flatten().all(finite)
            || !non_negative(&self.w_sum)
            || !self
                .w_target
                .iter()
                .chain(&self.exact)
                .chain(&self.exact_w)
                .chain(&self.exact_w2)
                .chain(&self.w2)
                .all(non_negative)
            || !self.start.iter().all(|s| {
                kinds(s)
                    && s.frozen_gram.iter().chain(&s.frozen_score).all(finite)
                    && non_negative(&s.frozen_exact)
                    && non_negative(&s.frozen_w)
                    && (0.0..=1.0).contains(&s.kept)
                    && (0.0..=1.0).contains(&s.kept_mid)
            })
        {
            return Err(crate::model::damaged(
                "tobit",
                "its running sums hold a value no stream writes",
            ));
        }
        Ok(())
    }
}

impl OnlineModel for Tobit {
    /// The state as it stands, each target's start buffer included.
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.state_bytes())
    }

    fn own_reason(&self) -> Reason {
        for (j, s) in self.start.iter().enumerate() {
            if !self.started(j) {
                return match s.wait {
                    Wait::Warm => Reason::WarmRows,
                    Wait::NotIdentified => Reason::NotIdentified,
                    Wait::NotConverged => Reason::NotConverged,
                    Wait::AboveRoom => Reason::AboveMaxStateBytes,
                };
            }
        }
        Reason::None
    }

    /// Per target `√(1 + q/(n_e − q − 1))`, the gate's bound on the exact
    /// rows (the module docs, *The gate*); infinite with no fit.
    fn error_inflation_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.extend((0..self.cfg.n_targets).map(|j| {
            if self.started(j) {
                (1.0 + self.gate_bound(j)).sqrt()
            } else {
                f64::INFINITY
            }
        }));
        true
    }

    /// Per target `√(1 + max(q/(n_e − q − 1), u a'I⁻¹a))` for the row's
    /// features (the module docs, *The gate*); NaN with no fit, which the
    /// model withholds under its own reason.
    fn error_inflation_gate_into(
        &self,
        x: &[f64],
        _d_clock: f64,
        out: &mut Vec<f64>,
        _limit: f64,
    ) -> bool {
        let (f, ..) = self.cfg.split(x);
        out.clear();
        out.extend((0..self.cfg.n_targets).map(|j| {
            if self.started(j) {
                (1.0 + self.gate_bound(j).max(self.gate_row(j, f))).sqrt()
            } else {
                f64::NAN
            }
        }));
        true
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.extend_from_slice(&self.w_target);
        true
    }

    /// Per target `√(1 + u a'I⁻¹a)`, the gate's row form alone (the module
    /// docs, *The gate*): the estimation variance of the row's latent mean
    /// over `σ²`. NaN with no fit.
    fn row_error_inflation_into(&self, x: &[f64], _d_clock: f64, out: &mut Vec<f64>) -> bool {
        let (f, ..) = self.cfg.split(x);
        out.clear();
        out.extend((0..self.cfg.n_targets).map(|j| {
            if self.started(j) {
                (1.0 + self.gate_row(j, f)).sqrt()
            } else {
                f64::NAN
            }
        }));
        true
    }

    fn min_weight_kish(&self) -> bool {
        self.kish.is_on()
    }

    fn set_min_weight_kish(&mut self, on: bool) {
        self.kish.set_on(on, &self.w_target);
    }

    fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        self.kish.counts_into(&self.w_target, out)
    }

    fn step_row_into(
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
        self.ensure_work();
        let m = self.cfg.n_targets;
        let lam = self.cfg.decay.factor(d_clock);
        let n_eff = self.w_sum;
        let mut extra = std::mem::take(&mut self.work.extra);
        if self.read_into(x, y, self.cfg.min_weight, &mut out.pred, &mut extra)
            && out.withheld == Reason::None
        {
            out.withheld = Reason::OutsideLinkRange;
        }
        let (f, o, lo, hi) = self.cfg.split(x);
        let row_ordered = ordered(lo, hi);
        for (j, yj) in y.iter().enumerate().take(m) {
            self.age(j, lam);
            let Some(yj) = yj.filter(|v| v.is_finite()) else {
                continue;
            };
            if weight <= 0.0 {
                continue;
            }
            let Some((t, kind)) = classify(yj, o, lo, hi) else {
                continue;
            };
            crate::own_size::learn(&mut self.own_size, m, j, lam * self.w_target[j], weight);
            let w2 = weight * weight;
            if kind == EXACT {
                self.exact_w[j] += weight;
                self.exact_w2[j] += w2;
            }
            self.w2[j] += w2;
            self.learn(j, f, t, kind, weight);
        }
        self.w_sum = lam * self.w_sum + weight;
        let carried = |j: usize| row_ordered && y[j].is_some_and(f64::is_finite);
        crate::model::age_target_weights(&mut self.w_target, carried, lam, weight);
        if self.kish.is_on() {
            self.kish.age(carried, lam, weight);
        }
        out.n_eff = n_eff;
        match &mut out.extra {
            Some(crate::model::Extra::Tobit { values }) => {
                values.clear();
                values.extend_from_slice(&extra);
            }
            slot => {
                *slot = Some(crate::model::Extra::Tobit {
                    values: extra.clone(),
                });
            }
        }
        self.work.extra = extra;
    }

    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
    }

    fn predict_with_floor(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        let floor = std::mem::replace(&mut self.cfg.min_weight, floor);
        let out = OnlineModel::predict_with(self, x, y, d_clock);
        self.cfg.min_weight = floor;
        out
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        self.predict_with(x, &[], d_clock)
    }

    /// [`Self::predict`] with the row's targets, which the standardized
    /// residual of an exact row reads; nothing is learned from them.
    fn predict_with(&self, x: &[f64], y: &[Option<f64>], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let (mut pred, mut extra) = (Vec::new(), Vec::new());
        let crossed = self.read_into(x, y, self.cfg.min_weight, &mut pred, &mut extra);
        Step {
            withheld: if crossed {
                Reason::OutsideLinkRange
            } else {
                Reason::None
            },
            target_n_eff: Vec::new(),
            target_kish: Vec::new(),
            pred,
            n_eff: self.w_sum,
            extra: Some(crate::model::Extra::Tobit { values: extra }),
        }
    }

    fn state(&self) -> State {
        State::new(ModelState::Tobit(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Tobit(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("tobit", m.cfg.validate())?;
                m.check_restored()?;
                m.ensure_work();
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "tobit",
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
