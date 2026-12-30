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
//! **Far from 0.** A pivot of `G̃` is what is left of its diagonal once the
//! columns before it are taken out, `1/(1 + r²)` of it for a column whose mean
//! is `r` of its spreads from 0, so the roundings of `G̃` would count `1 + r²`
//! times over in `θ`. Each target therefore keeps its sums about references
//! near its own rows ([`crate::reference`]), levels `ρ_x`, `ρ_t` and a line
//! `b`:
//!
//! ```text
//! x_c = x − ρ_x        t_c = (t − ρ_t) − b'x_c        w̃ = (1, x_c, −t_c)
//! G̃_c = S G̃ S'         h_c = S h         ψ_c = S⁻ᵀψ         w̃_c'ψ_c = w̃'ψ
//! β = b + γ_c/θ        β₀ = ρ_t + γ₀_c/θ − β'ρ_x
//! ```
//!
//! `S` unit lower triangular with its last column `e_θ`, so `nₑ ln θ`, the
//! solve, every score and information, and the likelihood are the same in
//! either coordinates, and a move of the references carries the fit across
//! exactly but for its roundings. All are 0, and none is stored, until a row
//! learned leaves one of two tests passed:
//!
//! - a **level**, with an intercept: a column's mean `m` in `G̃` more than 16
//!   of its spreads, `m² > 256 (G̃_ii/G̃_00 − m²)`, moves its reference by `m`;
//! - the **line**, where `θ`'s pivot in the factor of `G̃` is under `1/(1 +
//!   16²)` of its diagonal: the target runs along its features by more than
//!   16 of what they leave of it. `b` moves by the least-squares slopes that
//!   pivot is measured about, `−L_zz'⁻¹L_θz'`, and `ρ_t` by their intercept,
//!   which leaves the diagonal its pivot. Without an intercept the line is
//!   the only reference, since a level is then no change of coordinates.
//!
//! The slopes are the ones of the fit where every row is exact, and near them
//! otherwise. A bracket keeps the width of its ends as given. The start reads
//! the rows it buffers about their own weighted means where those pass the
//! first test, taken afresh at each try, and tests the line once rows have left the buffer for sums,
//! since until then each try forms the sums again from the rows.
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
//! rows on a line, or brackets a line threads, every row then deep inside
//! its bracket: `σ → 0`, no maximum). The rows carry none where a pivot
//! falls below `√ε` of the information they would carry were each seen
//! exactly, `Σ v w̃w̃' + (Σ v/θ²) e_θe_θ'` at each row's target or a
//! bracket's midpoint: against its own diagonal alone the information is
//! scale-free, and threaded rows, whose score fades with it, read as
//! converged at an information `1e-15` of their own. No row count gates
//! it: the fit is tried at every learned row from `k + 2` until the first
//! is taken or `max(2(k + 2), 16)` rows are held, then at each doubling of
//! the rows, the places that bound the tries' cost.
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
//! fills the room `max_state_bytes` leaves it first slides: a quarter of
//! its room — exact rows before censored ones — is frozen at the try's fit
//! into sums of the same form, `G̃_f`, `h_f` and `n_f`, that stand for those
//! rows' log-likelihood as
//!
//! ```text
//! ℓ_f(ψ) = h_f'ψ − ½ ψ'G̃_f ψ + n_f ln θ
//! ```
//!
//! (exactly for the exact rows), decayed as the rows' weights are, and
//! every later try fits the rows held beside it, committing where its
//! replay passes or the plateau holds. A room reached with no fit taken
//! drops its oldest quarter, keeping `not_identified` or `not_converged`
//! while the rows held do not identify or converge a fit. Under decay,
//! buffered rows whose weight falls below `ε` of the buffer's total are
//! freed so a group stuck at its limit holds only live rows.
//!
//! **The gate.** A fit is served where its estimation error inflates the
//! row's error over the noise by at most `max_error_inflation` (√2 by
//! default), read as
//!
//! ```text
//! √(1 + max(q / (n_eff,gate − q − 1),  2 R_Tobit))
//! ```
//!
//! with `q = k + 2` the fit's numbers, and zero extra state bytes:
//!
//! - `n_eff,gate = min(W²/Q, θ² piv_p² / (2 u))` is the Fisher-equivalent
//!   effective sample size for `σ`, where `W = Σ v_i`, `Q = Σ v_i²`,
//!   `u = Q / W`, and `piv_p² = L_pp² + nₑ / θ²` is the Schur complement of
//!   `θ` in `I = G̃ + (nₑ/θ²) e_θe_θ'`. On an all-exact stream `θ² piv_p² = 2 W`,
//!   reducing identically to the Kish count `W²/Q`; on varying-limit and
//!   bracket-only streams where `nₑ = 0`, it measures the scale information
//!   the limits and brackets carry directly, requiring `(L⁻¹ h)_p > 0` when
//!   `nₑ = 0` so sums with no positive-`θ` maximum never pass. Infinite at
//!   `n_eff,gate ≤ q + 1`.
//! - `2 R_Tobit = 2 E[KL(p_ψ ‖ p_{ψ̂})]` is twice the expected predictive
//!   Tobit KL divergence under the exact `2 × 2` covariance of `(z'γ, ln θ)`
//!   read from one size-`p` forward solve (`θ = θ̂ e^δ > 0`, ensuring
//!   `e_U > e_L` on two-limit rows). When uncensored it reduces identically
//!   to `u a' I⁻¹ a` as `s_{ln θ} → 0` (matching the default `√2` cut); on
//!   confident rows deep past a limit where the recorded target is pinned at
//!   the limit, `2 R_Tobit` falls toward zero while still withholding
//!   high-uncertainty or high-`σ`-error rows at or across the limits. By the
//!   data-processing inequality, `2 R_Tobit ≤ 2 R_uncensored`, so
//!   `error_inflation_gate_into` certifies steady-state rows without
//!   quadrature whenever the closed-form uncensored bound lies below `limit`.
//!
//! A target with no fit reads not a number and is withheld for the start's
//! own reason (groups all at one fixed limit remain `not_identified`, as
//! their scale is not identifiable); a row whose limits are unordered also
//! reads not a number so `outside_link_range` is preserved.
//! `row_error_inflation_into` is `√(1 + 2 R_Tobit)` alone.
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
//! **Brackets** (`TobitCfg::brackets`). A target may be a bracket `[a, b]`,
//! its two ends handed after the targets: a value known only to lie
//! between them (interval regression: Stata's `intreg`, R's `survreg` on
//! `Surv(type = "interval2")`). An end that is not finite is open; equal
//! ends are the value, read as a plain target is ([`bracket`]); otherwise
//! each end is clamped into `[L, U]` and an end on a limit is open, since a
//! value recorded at `L` says only `y* ≤ L`. One end open is a row at a
//! limit at the row's own end; both open teaches nothing, as does a crossed
//! bracket (`a > b`, counted in [`Tobit::row_kinds`]). A finite bracket's
//! row has
//!
//! ```text
//! ℓ = ln(Φ(e_b) − Φ(e_a)),   e_a = θa − z'γ,  e_b = θb − z'γ
//! score = r_a w̃_a − r_b w̃_b,   r = φ(e)/P,  w̃_a = (z, −a), w̃_b = (z, −b)
//! information = c_a w̃_a w̃_a' + c_b w̃_b w̃_b' − r_a r_b (w̃_a w̃_b' + w̃_b w̃_a')
//! c_a = r_a² − e_a r_a,   c_b = r_b² + e_b r_b
//! ```
//!
//! concave (`ln P` of a log-concave density over an interval whose ends are
//! linear in `ψ`), so it joins `G̃` its information and `h` its `s + I ψᵢ`,
//! as a censored row's does. With `b → ∞` it is the row at `L`, and with
//! `a → −∞` the row at `U`. A bracket narrow beside the noise is expanded at
//! its midpoint to second order in its width `d` (`P = φ(m) d (1 + (m² − 1)
//! d²/24 + O(d⁴))`, `m` its midpoint in standard deviations), so `ℓ` and its
//! derivatives stay continuous across the cut, since by its ends its score
//! cancels. The information's three terms, each of order `1/d²`, are summed
//! as the same matrix written `α w̃_a w̃_a' + β w̃_b w̃_b' + r_a r_b (b − a)²
//! e_θ e_θ'`, with `α = c_a − r_a r_b` and `β = c_b − r_a r_b`: none is below
//! 0, and each is formed without a cancellation ([`fit::read_bracket`]). The
//! buffer then keeps `t₂` beside `t` in every row. `pred` and `P(censored)` are of the limits alone, which are known
//! before the target; the bracket is not.
//!
//! **Class: approximate.** The one-pass fit follows the decayed maximum of
//! the likelihood, not to the bit: exact rows are held exactly in `(G̃, h,
//! nₑ)`, while each censored row's quadratic expansion is taken at the fit
//! before it. Because a censored row's curvature `λ(e)(e + λ(e))` varies
//! sigmoidally across rows rather than factoring as an exponential under a
//! shift (by the Cauchy functional equation, only power-variance log-link
//! curvatures rescale globally across shifts), past censored rows cannot be
//! re-linearized in `O(k²)` state under sustained drift.
//!
//! **Weights.** `n_eff` is the decayed weight before the row (hard rule 8);
//! each target's own weight, of the rows that carried it, gates its
//! prediction. A factor on every weight moves no fit: the likelihood is
//! scaled, its maximum is not, and the decrement, the replay and the
//! leverages are read in the weights' own size.
//!
//! **State.** Per target `ψ`, `G̃`, `h` and `nₑ`, `8 ((k + 2)(k + 3)/2 + 2(k +
//! 2) + 1)` bytes, the frozen sums' as many again while the buffer slides,
//! the gate's three sums, the rows by kind, and the buffer until the start
//! commits: `8 (k + 3)` bytes a row (`8 (k + 4)` where a target is a
//! bracket), within the room `max_state_bytes` leaves. A target that holds
//! references adds 8 bytes a number: `k` where a feature's level has moved, 1
//! where its own has, `k` where its line has, so at most `8 (2k + 1)`,
//! taken off its own rows' room while its start buffers.

use serde::{Deserialize, Serialize};

use crate::Decay;
use crate::huber_refit::RefitStatus;
use crate::model::{ModelState, OnlineModel, Reason, State, StateError, Step, check_schema};
use crate::reference::{FAR, Move, Reference, far};

mod fit;
mod gate;
mod refit;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod refit_tests;

#[cfg(test)]
mod sums_tests;

#[cfg(test)]
mod bracket_tests;
#[cfg(test)]
mod cost_tests;
#[cfg(test)]
mod tail_tests;

use fit::{Design, EXACT, INTERVAL, LEFT, RIGHT};

/// The double below `2^970`, half the last place of `f64::MAX`: a finite
/// double plus a number under it rounds to a finite double.
const HALF_LAST_PLACE: f64 = f64::MAX * f64::EPSILON / 4.0;

/// The first schema whose states may hold references ([`Tobit::about`]).
const REFERENCES: u32 = 78;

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
    /// Per target, whether its rows are brackets `[lower, upper]` (the
    /// module docs, *Brackets*), each such target's two ends handed after
    /// the `n_targets` values, in target order; empty where none is.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub brackets: Vec<bool>,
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
            brackets: Vec::new(),
        }
    }
}

impl TobitCfg {
    fn design(&self) -> Design<'static> {
        Design {
            nf: self.n_features,
            icpt: self.fit_intercept,
            two: self.brackets.iter().any(|&b| b),
            about: None,
        }
    }

    /// Where target `j`'s bracket's lower end is among a row's values (its
    /// upper end the next): `None` for a target read as one value.
    pub fn bracket_slot(&self, j: usize) -> Option<usize> {
        if !self.brackets.get(j).copied().unwrap_or(false) {
            return None;
        }
        let before = self.brackets[..j].iter().filter(|&&b| b).count();
        Some(self.n_targets + 2 * before)
    }

    /// Target `j`'s row as the model learns it, at offset `o` and the row's
    /// limits: `(t, t₂, censoring)`, `t₂ = t` on a row that is not a
    /// bracket's; `None` where the row teaches it nothing (a null target, a
    /// crossed bracket, limits that cross).
    fn target_row(
        &self,
        j: usize,
        y: &[Option<f64>],
        o: f64,
        lo: Option<f64>,
        hi: Option<f64>,
    ) -> Option<(f64, f64, f64)> {
        let Some(at) = self.bracket_slot(j) else {
            let yj = y.get(j).copied().flatten().filter(|v| v.is_finite())?;
            return classify(yj, o, lo, hi).map(|(t, kind)| (t, t, kind));
        };
        if !ordered(lo, hi) {
            return None;
        }
        let end = |i: usize| y.get(i).copied().flatten().filter(|v| v.is_finite());
        match bracket(end(at), end(at + 1), lo, hi) {
            Bracket::Point(v) => classify(v, o, lo, hi).map(|(t, kind)| (t, t, kind)),
            Bracket::Below(b) => Some((b - o, b - o, LEFT)),
            Bracket::Above(a) => Some((a - o, a - o, RIGHT)),
            // Ends the offset rounds to one double are the exact row there,
            // as a bracket narrowing to its value is.
            Bracket::Between(a, b) => {
                let (t, t2) = (a - o, b - o);
                Some((t, t2, if t < t2 { INTERVAL } else { EXACT }))
            }
            Bracket::Null | Bracket::Crossed => None,
        }
    }

    /// Whether target `j`'s bracket on a row is crossed: its lower end above
    /// its upper one.
    fn crossed(&self, j: usize, y: &[Option<f64>]) -> bool {
        self.bracket_slot(j).is_some_and(|at| {
            let end = |i: usize| y.get(i).copied().flatten().filter(|v| v.is_finite());
            matches!((end(at), end(at + 1)), (Some(a), Some(b)) if a > b)
        })
    }

    /// Target `j`'s recorded value on a row, for its standardized residual:
    /// the target, or a bracket's value where its ends meet once held to
    /// the limits ([`bracket_point`]).
    fn recorded(
        &self,
        j: usize,
        y: &[Option<f64>],
        lo: Option<f64>,
        hi: Option<f64>,
    ) -> Option<f64> {
        let end = |i: usize| {
            y.get(i)
                .copied()
                .flatten()
                .filter(|v| crate::model::usable(*v))
        };
        match self.bracket_slot(j) {
            None => end(j),
            Some(at) => bracket_point(end(at), end(at + 1), lo, hi),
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

    /// The bytes a group's state takes besides the start's buffers and the
    /// references, which only a target that needs them holds, out of its own
    /// buffer's room (`Tobit::room_of`).
    pub fn fixed_bytes(&self) -> Option<u64> {
        let np = self.n_params() as u64;
        let packed = np.checked_mul(np + 1)? / 2;
        // `ψ`, `G̃` and `h`, the frozen `G̃_f` and `h_f`, and 27 numbers of
        // counts, weights and shares a target; 4 shared.
        let per = packed
            .checked_mul(2)?
            .checked_add(np.checked_mul(3)?)?
            .checked_add(27)?;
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

    /// The rows a target's start may hold beside no reference: what the cap
    /// leaves past the fixed part, shared by the targets.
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
                "tobit: left and left_column are both given, and each sets the lower limit. Drop \
                 one: left (one number for every row) or left_column (a column of limits).",
            );
        }
        if self.right.is_some() && self.right_column {
            no.refuse(
                "tobit: right and right_column are both given, and each sets the upper limit. \
                 Drop one: right (one number for every row) or right_column (a column of limits).",
            );
        }
        let has_left = self.left.is_some() || self.left_column;
        let has_right = self.right.is_some() || self.right_column;
        if !self.brackets.is_empty() && self.brackets.len() != self.n_targets {
            no.refuse(format!(
                "tobit: brackets has {} entries but the model has {} targets. Give one a target.",
                self.brackets.len(),
                self.n_targets
            ));
        }
        // A bracket carries its own censoring; a plain target with no limit
        // has none.
        let all_brackets = !self.brackets.is_empty() && self.brackets.iter().all(|&b| b);
        if !has_left && !has_right && !all_brackets {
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
}

fn is_warm(w: &Wait) -> bool {
    *w == Wait::Warm
}

fn is_zero_u8(v: &u8) -> bool {
    *v == 0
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
    /// censoring, and the stored weight (current decayed weight is
    /// `stored_weight * decay`). Empty once committed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    rows: Vec<f64>,
    /// Running decay factor applied to every row weight stored in `rows`:
    /// aged in O(1) by `decay *= lam` and rescaled back to `1.0` when it
    /// drops below `1e-150` or a new arrival's `w / decay` would exceed
    /// `1e300`.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    decay: f64,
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
    /// Bitmask of censoring kinds present in `rows` (`1` exact, `2` left,
    /// `4` right, `8` interval), so a stream leaving a one-sided limit
    /// retries promptly without waiting for a doubling or the room.
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    held_kinds: u8,
    /// `learned` at which an unidentified one-sided buffer first saw another
    /// row kind; retries run on every row for `first_check` rows after it,
    /// then double from there.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    retry_from: u32,
}

impl Start {
    fn new() -> Self {
        Self {
            rows: Vec::new(),
            decay: 1.0,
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
            held_kinds: 0,
            retry_from: 0,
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
    /// Per target the references `ψ`, `G̃` and `h`, and the frozen sums, are
    /// about (the module docs, *Far from 0*); empty, and not written, while
    /// no target holds one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    about: Vec<Reference>,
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
    /// A late row's age, held for the next step
    /// ([`OnlineModel::hold_row_age`]).
    #[serde(skip)]
    row_age: crate::own_size::RowAge,
    /// Per target, of every row learned, decayed: the exact rows' `Σw` and
    /// `Σw²`, and all the rows' `Σw²`, for the noise gate (the module docs,
    /// *The gate*).
    exact_w: Vec<f64>,
    exact_w2: Vec<f64>,
    w2: Vec<f64>,
    /// Rows whose step found no factor of `G̃`.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    solve_failures: u64,
    /// Per target, the rows of weight above 0 it was read from, by kind
    /// ([`Kinds`]), for `check()`.
    kinds: Vec<[u64; 5]>,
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
    x: Vec<f64>,
    extra: Vec<f64>,
    fac: Vec<Vec<f64>>,
    fac_ok: Vec<bool>,
    /// Lazy per-target Cholesky factor cache for `&self` gate reads when
    /// `fac_ok[j]` is false (e.g. after `restore()`). Cleared on `&mut self`
    /// mutations.
    predict_fac: crate::OnceCache<Vec<crate::OnceCache<Option<Vec<f64>>>>>,
    fit: fit::Work,
}

thread_local! {
    /// Scratch for the gate's `&self` read: the row's `a`.
    static GATE_BUFS: std::cell::Cell<Option<Box<GateBufs>>> =
        const { std::cell::Cell::new(None) };
}

#[derive(Default)]
struct GateBufs {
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
            && self.about == o.about
            && self.exact_w == o.exact_w
            && self.exact_w2 == o.exact_w2
            && self.w2 == o.w2
            && self.w_sum == o.w_sum
            && self.w_target == o.w_target
            && self.kish == o.kish
            && self.own_size == o.own_size
            && self.solve_failures == o.solve_failures
            && self.kinds == o.kinds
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

/// What a row's bracket `[lower, upper]` says of the latent value, held to
/// the row's limits `[L, U]` (the module docs, *Brackets*).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Bracket {
    /// Both ends open (or open once held to the limits): nothing is known.
    Null,
    /// `lower > upper`: the row teaches nothing.
    Crossed,
    /// The ends meet once held to the limits: a value as a plain target's.
    Point(f64),
    /// At most this (the lower end open, or at `L`).
    Below(f64),
    /// At least this (the upper end open, or at `U`).
    Above(f64),
    /// Between two finite ends.
    Between(f64, f64),
}

/// A row's bracket `[lower, upper]`, `None` an open end, held to the row's
/// limits: equal ends are the value itself, read as a plain target is
/// (past a limit, censored there), so `[y, y]` is the plain target `y` to
/// the bit; otherwise each end is clamped into `[L, U]`, and an end that
/// lands on a limit is open there (a value recorded at `L` says only that
/// the latent one is at most `L`).
pub fn bracket(
    lower: Option<f64>,
    upper: Option<f64>,
    left: Option<f64>,
    right: Option<f64>,
) -> Bracket {
    if lower.is_none() && upper.is_none() {
        return Bracket::Null;
    }
    if let (Some(a), Some(b)) = (lower, upper) {
        if a > b {
            return Bracket::Crossed;
        }
        if a == b {
            return Bracket::Point(a);
        }
    }
    let clamp = |v: f64| {
        let v = left.map_or(v, |l| v.max(l));
        right.map_or(v, |u| v.min(u))
    };
    // The ends held to the limits: an open end is the limit on its side,
    // where there is one.
    let a = lower.map(clamp).or(left);
    let b = upper.map(clamp).or(right);
    if let (Some(a), Some(b)) = (a, b)
        && a == b
    {
        return Bracket::Point(a);
    }
    let a_open = a.is_none_or(|a| left.is_some_and(|l| a <= l));
    let b_open = b.is_none_or(|b| right.is_some_and(|u| b >= u));
    match (a, b, a_open, b_open) {
        (_, _, true, true) => Bracket::Null,
        (_, Some(b), true, false) => Bracket::Below(b),
        (Some(a), _, false, true) => Bracket::Above(a),
        (Some(a), Some(b), false, false) => Bracket::Between(a, b),
        _ => Bracket::Null,
    }
}

/// The value a bracket records once held to the limits, where its ends
/// meet ([`bracket`]): what `resid` reads; `None` for a bracket that is a
/// set.
pub fn bracket_point(
    lower: Option<f64>,
    upper: Option<f64>,
    left: Option<f64>,
    right: Option<f64>,
) -> Option<f64> {
    match bracket(lower, upper, left, right) {
        Bracket::Point(v) => Some(v),
        _ => None,
    }
}

/// Whether a row's limits are ordered, so it can be read and learned.
#[inline]
fn ordered(lo: Option<f64>, hi: Option<f64>) -> bool {
    match (lo, hi) {
        (Some(l), Some(u)) => l < u,
        _ => true,
    }
}

/// Target `j`'s references, where it holds any.
#[inline]
fn held(about: &[Reference], j: usize) -> Option<&Reference> {
    about.get(j).filter(|r| !r.is_empty())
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
            about: Vec::new(),
            exact_w: vec![0.0; m],
            exact_w2: vec![0.0; m],
            w2: vec![0.0; m],
            w_sum: 0.0,
            w_target: vec![0.0; m],
            kish: Default::default(),
            own_size: Vec::new(),
            row_age: Default::default(),
            solve_failures: 0,
            kinds: vec![[0; 5]; m],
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
        self.work.w.resize(2 * np, 0.0);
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
        if let Some(r) = held(&self.about, j) {
            // `β = b + γ/θ` and `β₀ = ρ_t + γ₀/θ − β'ρ_x`.
            let (first, slopes) = dst.split_at_mut(usize::from(self.cfg.fit_intercept));
            let mut level = r.t;
            for (i, b) in slopes[..self.cfg.n_features].iter_mut().enumerate() {
                *b += r.slope(i);
                level -= *b * r.level(i);
            }
            if let [b0] = first {
                *b0 += level;
            }
        }
        dst[np - 1] = sigma;
        true
    }

    /// Whether any target has a fit: before one, there are no coefficients
    /// to report.
    pub fn has_fit(&self) -> bool {
        self.psi.iter().any(|p| !p.is_empty())
    }

    /// Per target `ψ = (γ, θ)` as the state holds it, about the target's
    /// references where it has any (empty without a fit).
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

    /// Per target, the rows of weight above 0 read for it, by kind: exact,
    /// at or below its lower limit, at or above its upper one, between a
    /// bracket's two ends, and a bracket whose lower end is above its upper
    /// one, which teaches nothing. A null target, or a bracket open at both
    /// ends, is none of them.
    pub fn row_kinds(&self) -> &[[u64; 5]] {
        &self.kinds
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

    /// The state's bytes as it stands: the fixed part, the buffers and the
    /// references.
    pub fn state_bytes(&self) -> u64 {
        let held: u64 = self.start.iter().map(|s| s.rows.len() as u64 * 8).sum();
        let about: u64 = self.about.iter().map(|r| r.numbers() as u64 * 8).sum();
        self.cfg
            .fixed_bytes()
            .unwrap_or(u64::MAX)
            .saturating_add(held)
            .saturating_add(about)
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
        let Some(r) = held(&self.about, j) else {
            return (sigma * d.zg(f, psi) + o, sigma);
        };
        let off = usize::from(d.icpt);
        let mut mu = if d.icpt { sigma * psi[0] } else { 0.0 };
        for (i, v) in f.iter().enumerate() {
            mu += (r.slope(i) + sigma * psi[off + i]) * (v - r.level(i));
        }
        ((mu + r.t) + o, sigma)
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
            if let Some(yj) = self.cfg.recorded(j, y, lo, hi)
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
        // O(1) running decay factor on buffered row weights: only scan the
        // buffer when `decay * lam` drops below `1e-150` (renormalizing back
        // to `1.0` without premature underflow).
        if !s.rows.is_empty() {
            let next = s.decay * lam;
            if next >= 1e-150 && next.is_finite() {
                s.decay = next;
            } else {
                let dropped = self.renormalize_buffer(j, lam);
                if dropped && !self.started(j) {
                    self.recompute_exact_weights(j);
                }
            }
        }
        // Amortized O(1) probe: once an eighth of the buffer has faded below
        // `ε` of the buffer's total weight, compact out all negligible rows.
        let s = &self.start[j];
        let held = s.held(width) as usize;
        if held > 0 {
            let probe = (held / 8).min(held - 1);
            let total = self.w_target[j].max(s.frozen_w);
            let probe_w = s.rows[probe * width + width - 1] * s.decay;
            if probe_w == 0.0 || probe_w < f64::EPSILON * total {
                self.prune_negligible(j);
            }
        }
    }

    /// One recursion step of target `j` on a row (the module docs, *The
    /// recursion*): the row's terms read at `ψ` added to the sums, and `ψ`
    /// their maximum.
    fn recurse(&mut self, j: usize, f: &[f64], ends: (f64, f64), kind: f64, w: f64) {
        let d = Design {
            about: held(&self.about, j),
            ..self.cfg.design()
        };
        let np = d.np();
        let (f, t, t2, kind) = d.centred(f, ends, kind, &mut self.work.x);
        let psi = &self.psi[j];
        let Some(r) = fit::read_any(d.zg(f, psi), psi[d.p()], t, t2, kind) else {
            return;
        };
        let (w1, w2) = self.work.w.split_at_mut(np);
        d.tilde(f, r.at(t, t2), w1);
        if r.two {
            d.tilde(f, t2, &mut w2[..np]);
        }
        let w2 = if r.two { &w2[..np] } else { &[] };
        // Guard `gram`, `score`, and `exact` against `f64` overflow on extreme
        // `w · x²` inputs so saved sums stay finite. Fold `max_w` from `1.0`
        // so `r.mid`'s unmultiplied `w * r.c2` and `w * r.ht` terms stay
        // guarded when `fit_intercept == false` and `max(|w1|) == 0`.
        let max_w = fit::max_abs(w2, fit::max_abs(w1, 1.0));
        let max_psi = fit::max_abs(psi, 0.0);
        // `r.two`'s `c₁₂ (t₂ − t)²` is at most `4 c₁₂ max_w²`, `r.mid`'s `2 c₁₂
        // max_w`.
        let c_sum = r.c.abs() + r.c2.abs() + 4.0 * r.c12.abs();
        let g_bound = w * c_sum * max_w * max_w;
        let s_bound = w
            * (r.g.abs()
                + r.g2.abs()
                + r.hm.abs()
                + r.ht.abs()
                + c_sum * (np as f64) * max_w * max_psi)
            * max_w;
        let finite_update = g_bound.is_finite()
            && s_bound.is_finite()
            && (self.exact[j] + w * r.alpha).is_finite()
            // The sums held are finite, so only a bound that could take one
            // past the largest double needs them read.
            && (g_bound.max(s_bound) < HALF_LAST_PLACE
                || (0..np).all(|i| {
                    #[cfg(test)]
                    SUMS_READ.with(|c| c.set(c.get() + 1));
                    (self.gram[j][fit::at(i, i)].abs() + g_bound).is_finite()
                        && (self.score[j][i].abs() + s_bound).is_finite()
                }));
        if !finite_update {
            self.solve_failures += 1;
            return;
        }
        fit::add_row(
            np,
            &r,
            w,
            psi,
            w1,
            w2,
            &mut self.gram[j],
            &mut self.score[j],
        );
        if r.alpha > 0.0 {
            self.exact[j] += w * r.alpha;
        }
        self.settle_levels(j);
        self.solve(j);
        // While the start holds every row, its tries form the sums again.
        let rows_gone = self.start[j].done || self.start[j].frozen > 0;
        if rows_gone && self.off_its_line(j) && self.move_line(j) {
            self.solve(j);
        }
    }

    /// Move target `j`'s levels where a column's mean about its own is more
    /// than 16 of its spreads from it (the module docs, *Far from 0*).
    #[inline]
    fn settle_levels(&mut self, j: usize) {
        let g = &self.gram[j];
        let inv = 1.0 / g[0];
        if self.cfg.fit_intercept
            && inv.is_finite()
            && (1..self.cfg.n_params()).any(|i| far(g[fit::at(i, 0)], g[fit::at(i, i)], inv))
        {
            self.move_levels(j, inv);
        }
    }

    #[cold]
    fn move_levels(&mut self, j: usize, inv: f64) {
        let p = self.cfg.design().p();
        let g = &self.gram[j];
        let by = |i: usize| {
            let first = g[fit::at(i, 0)];
            if far(first, g[fit::at(i, i)], inv) {
                first * inv
            } else {
                0.0
            }
        };
        let by = Move {
            x: (1..p).map(by).collect(),
            // The last column is `−t`.
            t: -by(p),
            line: vec![0.0; p - 1],
        };
        self.carry(j, by);
    }

    /// Whether `θ`'s pivot in the factor of target `j`'s sums is under `1/(1 +
    /// 16²)` of its diagonal: the target runs along a line in its features
    /// that its reference line does not take off.
    #[inline]
    fn off_its_line(&self, j: usize) -> bool {
        let p = self.cfg.design().p();
        let pp = fit::at(p, p);
        self.cfg.n_features > 0 && self.work.fac_ok[j] && {
            let piv = self.work.fac[j][pp];
            (1.0 + FAR) * piv * piv < self.gram[j][pp]
        }
    }

    /// Move target `j`'s line to the one `θ`'s pivot is measured about, the
    /// least-squares line of `t` on the features under the sums' own weights:
    /// with `L` the factor of `G̃`, `L_zz'q = L_θz'` gives it as `−q`, and `θ`'s
    /// row is left its pivot alone. `false` where nothing moved.
    #[cold]
    fn move_line(&mut self, j: usize) -> bool {
        let d = self.cfg.design();
        let p = d.p();
        let l = &self.work.fac[j];
        let mut q: Vec<f64> = (0..p).map(|i| -l[fit::at(p, i)]).collect();
        fit::chol_back_in(l, p, &mut q);
        let (first, slopes) = q.split_at(usize::from(d.icpt));
        let by = Move {
            x: vec![0.0; d.nf],
            t: first.first().copied().unwrap_or(0.0),
            line: slopes.to_vec(),
        };
        self.carry(j, by)
    }

    /// The line of target `j` read on the sums a try has just installed, or
    /// on those of a fit that stands: as [`Tobit::recurse`] reads it once rows
    /// have left the buffer. `true` where it moved.
    fn settle_line(&mut self, j: usize) -> bool {
        let np = self.cfg.n_params();
        self.work.fac_ok[j] = fit::factor(&self.gram[j], np, &mut self.work.fac[j]);
        self.off_its_line(j) && self.move_line(j)
    }

    /// Move target `j`'s references by `by`, and carry `ψ`, its sums and the
    /// frozen ones across: the same fit in other coordinates. `false`, and
    /// nothing moved, where no double moved or a number would pass the
    /// largest.
    fn carry(&mut self, j: usize, mut by: Move) -> bool {
        let icpt = self.cfg.fit_intercept;
        let mut to = held(&self.about, j).cloned().unwrap_or_default();
        if !to.go(&mut by) {
            return false;
        }
        let s = &self.start[j];
        let (mut gram, mut score) = (self.gram[j].clone(), self.score[j].clone());
        let (mut frozen_gram, mut frozen_score) = (s.frozen_gram.clone(), s.frozen_score.clone());
        let mut psi = self.psi[j].clone();
        by.sums(icpt, &mut gram, &mut score);
        if s.frozen > 0 {
            by.sums(icpt, &mut frozen_gram, &mut frozen_score);
        }
        by.coefficients(icpt, &mut psi);
        let sound = to.sound(self.cfg.n_features, icpt)
            && [&gram, &score, &frozen_gram, &frozen_score, &psi]
                .into_iter()
                .flatten()
                .all(|v| v.is_finite());
        if !sound {
            return false;
        }
        self.hold(j, to);
        self.gram[j] = gram;
        self.score[j] = score;
        self.psi[j] = psi;
        self.start[j].frozen_gram = frozen_gram;
        self.start[j].frozen_score = frozen_score;
        self.work.fac_ok[j] = false;
        true
    }

    /// Target `j`'s references set to `r`.
    fn hold(&mut self, j: usize, r: Reference) {
        if self.about.is_empty() {
            if r.is_empty() {
                return;
            }
            self.about.resize(self.cfg.n_targets, Reference::default());
        }
        self.about[j] = r;
        if self.about.iter().all(Reference::is_empty) {
            self.about.clear();
        }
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

    /// Borrow target `j`'s Cholesky factor of `gram[j]` for `&self` gate
    /// reads, reusing `work.fac[j]` when warm and populating
    /// `work.predict_fac[j]` at most once after `restore()` or non-solving
    /// decay steps.
    pub(super) fn factor_ref(&self, j: usize) -> Option<&[f64]> {
        if self.work.fac_ok.get(j).copied().unwrap_or(false) {
            return Some(&self.work.fac[j]);
        }
        let np = self.cfg.design().np();
        let slots = self.work.predict_fac.get_or_init(|| {
            (0..self.cfg.n_targets)
                .map(|_| crate::OnceCache::new())
                .collect()
        });
        slots[j]
            .get_or_init(|| {
                let mut l = Vec::new();
                fit::factor(&self.gram[j], np, &mut l).then_some(l)
            })
            .as_deref()
    }

    /// The gate's bound for target `j`: `q / (n_eff,gate − q − 1)`, infinite
    /// at `n_eff,gate ≤ q + 1` (the module docs, *The gate*).
    fn gate_bound(&self, j: usize) -> f64 {
        gate::gate_bound(self, j)
    }

    /// The gate's exact row statistic `2 R_Tobit` for target `j` at the row's
    /// features, offset and limits (the module docs, *The gate*).
    fn gate_row(&self, j: usize, f: &[f64], o: f64, lo: Option<f64>, hi: Option<f64>) -> f64 {
        gate::gate_row(self, j, f, o, lo, hi)
    }

    /// What becomes of a state saved before its sums were kept about
    /// references ([`REFERENCES`]): the one place that is decided.
    ///
    /// **They are carried over.** The sums, `ψ`, the weights and the start go
    /// on as they are, about 0, which is what holding no reference says. A
    /// target near 0 continues to the bit. One whose levels, or whose line,
    /// pass their tests moves its references at its next learned row, by the
    /// exact change of coordinates; until then it reports what it reported.
    /// The error such a target's sums had already gathered goes with them: it
    /// fades with a half-life, and without one it stays.
    ///
    /// The other choice is to start such targets again: for each target whose
    /// sums pass a test (`far` on a column, `off_its_line` on their factor),
    /// empty `psi`, `gram` and `score`, zero `exact`, `exact_w`, `exact_w2`,
    /// `w2`, `w_target` and its Kish sum, and set its `start` to
    /// [`Start::new`]. It would then withhold (`below_warm_rows`) until its
    /// start takes a fit of new rows. No number in the state tells a target
    /// whose sums lost digits from one whose did not, so that discards sound
    /// fits too.
    fn take_up_sums_about_0(&mut self) {
        self.about.clear();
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
            && self.kinds.len() == m
            && self.kish.fits(m)
            && (self.about.is_empty() || self.about.len() == m)
            // Only a target with a fit holds references.
            && (0..m).all(|j| {
                held(&self.about, j)
                    .is_none_or(|r| !self.psi[j].is_empty() && r.sound(d.nf, d.icpt))
            })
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
                    && ([EXACT, LEFT, RIGHT].contains(&r[width - 2])
                        || (d.two && r[width - 2] == INTERVAL && r[d.nf] < r[d.nf + 1]))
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
                    && s.decay.is_finite()
                    && s.decay > 0.0
                    && s.decay <= 1.0
                    && (0.0..=1.0).contains(&s.kept)
                    && (0.0..=1.0).contains(&s.kept_mid)
                    && s.held_kinds <= 0x0f
                    && s.retry_from <= s.learned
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

    /// Per target `√(1 + max(q/(n_eff,gate − q − 1), 2 R_Tobit))` for the row
    /// (the module docs, *The gate*), certified below `limit` via the exact
    /// uncensored data-processing bound; NaN with no fit or unordered limits.
    fn error_inflation_gate_into(
        &self,
        x: &[f64],
        _d_clock: f64,
        out: &mut Vec<f64>,
        limit: f64,
    ) -> bool {
        let (f, o, lo, hi) = self.cfg.split(x);
        out.clear();
        out.extend((0..self.cfg.n_targets).map(|j| {
            if self.started(j) {
                gate::gate_combined(self, j, f, o, lo, hi, limit)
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

    /// Per target `√(1 + 2 R_Tobit)`, the gate's exact row predictive-KL
    /// inflation alone (the module docs, *The gate*); NaN with no fit or
    /// unordered limits.
    fn row_error_inflation_into(&self, x: &[f64], _d_clock: f64, out: &mut Vec<f64>) -> bool {
        let (f, o, lo, hi) = self.cfg.split(x);
        out.clear();
        out.extend((0..self.cfg.n_targets).map(|j| {
            if self.started(j) {
                let r = self.gate_row(j, f, o, lo, hi);
                if r.is_nan() {
                    f64::NAN
                } else {
                    (1.0 + r).sqrt()
                }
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

    fn hold_row_age(&mut self, age: f64, clock: f64) {
        self.row_age.hold(age, clock);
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
            self.row_age.take();
            *out = refused;
            return;
        }
        let late = self.row_age.take();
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
        self.work.predict_fac.clear();
        let (f, o, lo, hi) = self.cfg.split(x);
        let row_ordered = ordered(lo, hi);
        for j in 0..m {
            let row_info = if weight > 0.0 {
                if let Some(info) = self.cfg.target_row(j, y, o, lo, hi) {
                    Some(info)
                } else {
                    if self.cfg.crossed(j, y) {
                        self.kinds[j][4] = self.kinds[j][4].saturating_add(1);
                    }
                    None
                }
            } else {
                None
            };
            let carried = row_ordered && row_info.is_some();
            let w_j = if carried { weight } else { 0.0 };
            if carried {
                crate::own_size::learn(
                    &mut self.own_size,
                    m,
                    j,
                    lam * self.w_target[j],
                    weight,
                    late,
                );
            }
            self.w_target[j] = lam * self.w_target[j] + w_j;
            if self.kish.is_on() {
                self.kish.add_to(j, lam, w_j);
            }
            self.age(j, lam);
            if let Some((t, t2, kind)) = row_info {
                let k = if kind == EXACT {
                    0
                } else if kind == LEFT {
                    1
                } else if kind == RIGHT {
                    2
                } else {
                    3
                };
                self.kinds[j][k] = self.kinds[j][k].saturating_add(1);
                let w2 = weight * weight;
                if kind == EXACT {
                    self.exact_w[j] += weight;
                    self.exact_w2[j] += w2;
                }
                self.w2[j] += w2;
                self.learn(j, f, t, t2, kind, weight);
            }
        }
        self.w_sum = lam * self.w_sum + weight;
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
                if s.schema_version < REFERENCES {
                    m.take_up_sums_about_0();
                }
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

#[cfg(test)]
thread_local! {
    /// The sums the recursion's overflow guard has read on this thread, for
    /// the cost test: read on every row, they give the same numbers.
    static SUMS_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn sums_read() -> usize {
    SUMS_READ.with(std::cell::Cell::get)
}

#[cfg(test)]
mod row_tests;

#[cfg(test)]
mod restore_tests;

#[cfg(test)]
mod far_tests;

#[cfg(test)]
mod config_tests;

#[cfg(test)]
mod accessor_tests;

#[cfg(test)]
mod room_tests;
