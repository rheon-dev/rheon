//! Multinomial (softmax) logistic regression fitted online: the class of a
//! row among `C` unordered classes from its features, statsmodels' `MNLogit`
//! and scikit-learn's `LogisticRegression` one row at a time.
//!
//! **The model.** Each class `c` has coefficients `β_c` on `x̃ = [1, x]`
//! (`x̃ = x` without an intercept), and
//!
//! ```text
//! z_c = β_c'x̃,     p_c = e^{z_c} / Σ_d e^{z_d}
//! ```
//!
//! The softmax reads only the classes' differences, so the coefficients are
//! kept on the plane `Σ_c β_c = 0` (scikit-learn's symmetric form; the
//! ridge's own optimum lies there): statsmodels' `MNLogit` reports `β_c −
//! β_0`, the same fit against the first class.
//!
//! **The prediction** is each class's probability `p_c` and the most
//! probable class (the first on a tie), read before the row is learned (out
//! of sample by construction).
//!
//! **The information.** A row's Fisher information is `(diag p − pp') ⊗
//! x̃x̃'`, singular along the classes' common shift. The recursion keeps it
//! in the first class's frame, the coordinates `θ_c = β_c − β_0` of the
//! classes after the first (statsmodels' `MNLogit`'s), where it is `(diag
//! p₋ − p₋p₋') ⊗ x̃x̃'` over `(C − 1) k̃` coordinates (`p₋` those classes'
//! probabilities), positive definite: block `(a, b)` holds `w p_a(1[a = b]
//! − p_b) x̃x̃'`. A step there moves `β_c` by `Δθ_c` (`Δθ_0 = 0`), centred.
//!
//! *Not a cheaper information.* The recursion's step is `H_t⁻¹ s_t`, a
//! stochastic approximation with gain `H_t⁻¹`; with any other gain `Γ_t ≈
//! A/t` it is still consistent, but its error's covariance is `A`-weighted,
//! so it sits a fixed share of a standard error from the batch fit of the
//! same rows however many rows come, and only `A = H⁻¹` (Newton's gain)
//! closes that gap. Two cheaper informations were measured against the
//! batch fit of the same rows (3 features, 5 or 6 seeds, the start a batch
//! fit at `4C(k + 1)` rows):
//!
//! - Böhning's (1992) bound `diag p − pp' ≤ ½(I − 11'/C)`, one `k̃ × k̃` Gram
//!   for every class: at equal probabilities its gain is `2/C` of Newton's,
//!   under the `1/2` below which the error falls slower than the root of the
//!   rows; it ended 7.8 to 25 of statsmodels' standard errors from the batch
//!   fit at two classes, 39 to 65 at three and 13 to 18 at ten.
//! - Each class's diagonal block alone, `C` Grams of `p_c(1 − p_c) x̃x̃'`
//!   scaled by `C/(C − 1)` (exact at two classes and at equal
//!   probabilities): the mean gap a coefficient held at 0.12 to 0.15 of a
//!   standard error at three classes and 0.14 to 0.18 at five from 5,000 to
//!   40,000 rows, the worst 0.4 and 0.9, where the full information's fell
//!   from 0.075 to 0.055 and from 0.074 to 0.046.
//!
//! On the full information the recursion ended at most 0.19 of a standard
//! error from the batch fit over 6 seeds at two, three and five classes and
//! 20,000 rows (`the_stream_finds_the_batch_fit_and_the_truth` holds a
//! quarter).
//!
//! **The recursion.** Each learned row's information enters `G` at the fit
//! that scored it, and the fit takes one Newton step a row. Row `t`, class
//! `y`, weight `w`, decay `λ`, in the first class's frame:
//!
//! ```text
//! G ← λ G + w (diag p₋ − p₋p₋') ⊗ x̃x̃'                p at the fit before the row
//! g_c = w (1[c = y] − p_c) x̃ + ∇_c π_t − (1 − ρ) ∇_c π_{t'}
//! Δθ = (G + P_t)⁻¹ g₋,    β_c ← β_c + Δθ_c (Δθ_0 = 0),    β ← β − mean_c β_c
//! ```
//!
//! `g₋` the classes' after the first (each coordinate of `g` sums to 0 over
//! the classes, so they are its gradient in the frame), `π_t` the prior
//! (below) as the row leaves it and `P_t` its information in the frame,
//! `π_{t'}` the prior at the last step and `ρ = 1 − Π λ` the decay since it:
//! the past rows' score, zero at the last step's fit, decays by `1 − ρ` while
//! the prior does not, so the step's gradient is the decayed objective's
//! own. The step factors `G + P_t`, `((C − 1) k̃)³/6` a row.
//! Without decay the fit tends to the penalized maximum likelihood fit of
//! the rows; under a half-life, to that of the rows at their decayed weights
//! `w λ^age`.
//!
//! **The prior** keeps every fit's likelihood bounded and its maximum
//! unique, whatever the rows: `R` pseudo-rows (`ridge`, of the weights' own
//! size `m`, [`crate::own_size`]) at the learned rows' mean features, each
//! spread evenly over the classes, and a ridge `R m s_i β_ci²/2` on each
//! class's slope `i`, `s_i` its feature's spread about its mean (decayed as
//! the rows are; `10⁻⁶` of its mean square at least, and 1 for a feature 0 on
//! every row):
//!
//! ```text
//! π(β) = R m (1/C) Σ_c ln p_c(x̄) − Σ_c Σ_i R m s_i β_ci²/2
//! ```
//!
//! In the first class's frame its information is the pseudo-rows' `R m
//! (diag q₋ − q₋q₋') ⊗ x̄̃x̄̃'` (`q = p(x̄)`) and the ridge's `(I − 11'/C) ⊗
//! diag(R m s)` on the slopes, the ridge on the centred coefficients read
//! in that frame.
//!
//! A class no row has taken keeps the pseudo-rows' share of the probability
//! rather than an intercept at minus infinity, and a slope that separates
//! the classes is held by its ridge. It does not decay. It sits at the rows'
//! mean, so its pull is free of the features' level.
//!
//! **The start** (a batch fit of the first rows, then the recursion from
//! it), `glm`'s adaptive refit's form, committing at the room: the first
//! learned rows are kept and fitted to convergence (below), tried at
//! `max(2m, 16)` learned rows (`m = C k̃`), then at each doubling, and last
//! at the room `max_state_bytes` leaves (`refit_rule`'s module docs). A try
//! commits -- its fit and the rows' information at it handed to the recursion,
//! the rows freed -- only where the data determine the fit:
//!
//! - every row's leverage `h_i = v_i tr((M_i ⊗ x̃_i x̃_i') H⁻¹)` at most 1/16
//!   and the rows 16 a degree of freedom (or the bulk's rule),
//!   `refit_rule`'s `Leverage::settled`, read in the first class's frame
//!   (`M_i = diag p₋ − p₋p₋'`, `H = G + P` there), and the prior holding at
//!   most 1/16 of any coordinate the rows touch, `max_e [H⁻¹P]_ee ≤ 1/16`;
//!   or, in place
//!   of both, under decay, the rows of the last try faded to 7.5% of their
//!   weight (`refit_rule::plateaued`);
//! - every class's level identified by the rows alone, as `glm`'s level is:
//!   its weighted share `F̂_c` known on the log-odds scale to a quarter,
//!   `n F̂_c (1 − F̂_c) ≥ 16`, `n = (Σv)²/Σv²` the rows' Kish count. A class
//!   the rows rarely take leaves every leverage small while one more row of
//!   it would move its intercept by a standard error;
//! - and the recursion run since the last try within a quarter of a standard
//!   error of the try's batch fit `b`: `L² = (b_rec − b)'H(b)(b_rec − b)/u ≤
//!   1/16` on the exact information `H` (a product with the rows, no
//!   matrix), `u = Σv²/Σv` the weights' own size, so the first try never
//!   commits.
//!
//! A try that does not commit installs its fit and its information, so the rows
//! to the next try are the recursion's from it. At the room the try commits
//! whatever the rules read (`refit_status`'s `at_room`). Until a try
//! installs a fit whose rows identify every class's level, or a try
//! commits, every prediction is withheld as `not_identified`. No count of
//! rows enters any rule.
//!
//! **The batch fit**: Newton's method on the penalized log-likelihood `Σ_i
//! v_i ln p_{y_i} + π`, each direction `H⁻¹g` solved on the plane by
//! conjugate gradients on the exact information (a product with the rows a
//! pass, `C k̃` numbers a row) preconditioned by each class's diagonal
//! block, `Ĥ_c = (C/(C − 1)) Σ v p_c(1 − p_c) x̃x̃'` with the prior's part.
//! For one row `diag p − pp'` is the Laplacian of the complete graph on the
//! classes with edge weights `p_c p_d`, and its diagonal its degrees, so on
//! the directions the blocks hold apart from the null one the full
//! information lies within `[(C − 1)/C, 2(C − 1)/C]` of `Ĥ` (each nonzero
//! eigenvalue of `I + diag(r) − qq'`, `r_c = p_c/(1 − p_c)`, `q_c² = r_c`,
//! is at least 1 by interlacing, and they sum to `C`). Each step is halved until the
//! objective does not fall, from the last try's fit, or at the first try
//! from no slopes and the intercepts at the classes' shares with the
//! prior's pseudo-rows in them. It stops at a Newton decrement `g'H⁻¹g`
//! below `10⁻²⁰` of the rows' weight, or where its step no longer moves it
//! at a decrement below `10⁻¹⁰` of it (converged), or after 100 passes (not
//! converged, counted in `solve_failures`, and tried again at the next
//! doubling).
//!
//! **Decay** is `glm`'s: the information, the weights and the buffered
//! rows' weights age by `λ` on every row; the prior does not.
//!
//! **Rows that teach nothing.** A row of weight 0, a null label or a class
//! outside the declared ones is predicted and learns nothing; it ages the
//! state by its clock step, which at the bank a row of weight 0 does not
//! take (hard rule 9).
//!
//! **The state**: the information, `f(f + 1)/2` numbers for `f = (C − 1)
//! k̃`, the coefficients `C k̃`, the features' means and spreads `2k`, and
//! a few weights: `8(f(f + 1)/2 + C k̃ + 2k) + ~100` bytes (20 features:
//! 2.5 KB at two classes, 8.0 KB at three, 146 KB at ten).
//! Until the start commits, its buffer: `k + 3` numbers a row, up to the
//! room `max_state_bytes` gives it, 256 KiB a group by default, as `glm`'s
//! refit buffer. Bounded by the model's shape and the cap, never by the
//! stream's length. There is no window: its sums would be each row's
//! information at the fit that scored it, so a window needs its rows refit
//! on every row.
//!
//! **Math library.** The platform's `exp` and `ln`: the probabilities are a
//! continuous function of them, and no comparison at their rounding decides
//! an outcome but the start's rules, which a last bit moves only at a tie.

use serde::{Deserialize, Serialize};

use crate::model::{ModelState, OnlineModel, Reason, State, StateError, Step, check_schema};
use crate::refit_rule;
use crate::{Decay, RefitStatus};

mod fit;
#[cfg(test)]
mod tests;

use fit::{Prior, Problem, Scratch, at, augment, packed};

const KIND: &str = "multinomial";

/// The default `ridge`: one pseudo-row.
pub const DEFAULT_MULTINOMIAL_RIDGE: f64 = 1.0;

/// A feature's spread is read as at least this share of its mean square
/// (the module docs, *The prior*).
const SPREAD_FLOOR: f64 = 1e-6;

/// The standard error of a class's level on the log-odds scale at or under
/// which the rows identify it: `glm`'s level rule, a quarter.
const LEVEL_SE_CUT: f64 = 0.25;

fn yes() -> bool {
    true
}

fn is_true(v: &bool) -> bool {
    *v
}

/// The settings of a [`Multinomial`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultinomialCfg {
    pub n_features: usize,
    /// The classes the label takes, as indices `0..n_classes` (`>= 2`).
    pub n_classes: usize,
    /// Each class has an intercept.
    #[serde(default = "yes", skip_serializing_if = "is_true")]
    pub fit_intercept: bool,
    pub decay: Decay,
    /// `R`, the prior's pseudo-rows (the module docs): above 0.
    pub ridge: f64,
    pub min_weight: f64,
    /// The bytes the start's buffer may hold, 8 a number: `None` is 256
    /// KiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_state_bytes: Option<u64>,
}

impl Default for MultinomialCfg {
    fn default() -> Self {
        Self {
            n_features: 1,
            n_classes: 3,
            fit_intercept: true,
            decay: Decay::Halflife(f64::INFINITY),
            ridge: DEFAULT_MULTINOMIAL_RIDGE,
            min_weight: 0.0,
            max_state_bytes: None,
        }
    }
}

impl MultinomialCfg {
    /// A class's coefficients, `k̃ = k + 1` with an intercept.
    pub fn kt(&self) -> usize {
        self.n_features + usize::from(self.fit_intercept)
    }

    /// The fit's coordinates, `m = C k̃`.
    pub fn n_params(&self) -> usize {
        self.n_classes * self.kt()
    }

    /// The information's coordinates in the first class's frame, `(C −
    /// 1) k̃`.
    pub fn n_frame(&self) -> usize {
        (self.n_classes - 1) * self.kt()
    }

    /// The batch fit's block preconditioner's scale `s = (C − 1)/C` (the
    /// module docs).
    pub fn s_cut(&self) -> f64 {
        (self.n_classes as f64 - 1.0) / self.n_classes as f64
    }

    /// The numbers a buffered row keeps: its features, its class, its
    /// weight and the decay product at its arrival.
    pub fn buffer_width(&self) -> usize {
        self.n_features + 3
    }

    /// The cap the state is held to.
    pub fn cap(&self) -> u64 {
        self.max_state_bytes
            .unwrap_or(crate::clock_span::DEFAULT_STATE_BYTES)
    }

    /// The rows the start's buffer has room for: the cap over a row's
    /// bytes, 8 a number, as `glm`'s refit counts its buffer.
    pub fn room_rows(&self) -> u32 {
        u32::try_from(self.cap() / (8 * self.buffer_width() as u64)).unwrap_or(u32::MAX)
    }

    /// The bytes of the fixed state: the information, the coefficients,
    /// the features' moments.
    pub fn fixed_bytes(&self) -> u64 {
        let (f, kt, nc, k) = (
            self.n_frame() as u64,
            self.kt() as u64,
            self.n_classes as u64,
            self.n_features as u64,
        );
        let info = f.saturating_mul(f.saturating_add(1)) / 2;
        info.saturating_add(nc.saturating_mul(kt))
            .saturating_add(2 * k)
            .saturating_mul(8)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_classes < 2 {
            return Err(format!(
                "{KIND}: it needs at least 2 classes, but it has {}. List every class the \
                 label column holds.",
                self.n_classes
            ));
        }
        if self.n_features == 0 && !self.fit_intercept {
            return Err(format!(
                "{KIND}: it needs a feature or an intercept, since with neither every class \
                 has the same probability. Name a feature column, or fit the intercept."
            ));
        }
        if !(self.ridge > 0.0 && self.ridge.is_finite()) {
            return Err(format!(
                "{KIND}: ridge must be a finite number above 0, but it is {}. It is the \
                 prior's pseudo-rows, which keep every fit's likelihood bounded. Give one \
                 above 0, or leave ridge out for its default of {DEFAULT_MULTINOMIAL_RIDGE}.",
                self.ridge
            ));
        }
        crate::model::check_min_weight(KIND, self.min_weight)?;
        self.decay.check().map_err(|e| format!("{KIND}: {e}"))?;
        let fixed = self.fixed_bytes();
        if fixed > self.cap() {
            return Err(format!(
                "{KIND}: its information takes {fixed} bytes a group ({} classes, {} \
                 coefficients a class), above {}. Use fewer features or classes, or {}.",
                self.n_classes,
                self.kt(),
                crate::cap_words::cap_of(self.cap()),
                crate::cap_words::raise_at_least_clause(fixed)
            ));
        }
        let first = refit_rule::first_check(self.n_params(), u32::MAX);
        if self.room_rows() < first {
            let need = 8 * self.buffer_width() as u64 * u64::from(first);
            return Err(format!(
                "{KIND}: its start needs room for {first} rows of {} numbers, {need} bytes, past \
                 {}. Use fewer features or classes, or {}.",
                self.buffer_width(),
                crate::cap_words::cap_of(self.cap()),
                crate::cap_words::raise_at_least_clause(need)
            ));
        }
        Ok(())
    }
}

/// The start's buffer and where it stands (the module docs, *The start*).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Start {
    /// The buffered rows, each [`MultinomialCfg::buffer_width`] numbers.
    rows: Vec<f64>,
    /// The product of every row's decay since the buffer began: a row's
    /// weight now is its weight times this over the product at its arrival.
    decay: f64,
    /// The learned rows at which the next try comes.
    next: u32,
    /// The rows of the last try, 0 before any.
    tried: u32,
    /// [`Self::decay`] at the last try.
    decay_tried: f64,
    /// A try installed its fit: the recursion runs from it.
    installed: bool,
    /// The installed try's rows placed every class's level
    /// ([`levels_identified`]): the fit is reported while the start runs on.
    identified: bool,
    /// The start committed; the buffer is freed.
    done: bool,
    /// The passes of the last batch fit.
    passes: u32,
    /// It committed at the room, its rules unmet.
    at_room: bool,
}

/// Scratch a row reuses, no part of a state.
#[derive(Debug, Clone, Default)]
struct Work {
    s: Scratch,
    xt: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    g: Vec<f64>,
    old: Vec<f64>,
    h: Vec<f64>,
    l: Vec<f64>,
    ridge: Vec<f64>,
    ridge_old: Vec<f64>,
}

/// Multinomial (softmax) logistic regression fitted online (the module
/// docs).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Multinomial {
    cfg: MultinomialCfg,
    /// `[β_0 … β_{C−1}]`, each `k̃` numbers, summing to 0 over the classes.
    params: Vec<f64>,
    /// The information `G` in the first class's frame, packed lower over
    /// its `(C − 1) k̃` coordinates; all 0 until the start installs a fit.
    info: Vec<f64>,
    /// The weight before the row, decayed: `n_eff`.
    w_sum: f64,
    /// The weight of the rows that carried a class.
    w_label: f64,
    /// `Σw²` of those rows, while the default floor reads Kish's size.
    #[serde(default, skip_serializing_if = "crate::sqsum::squares_off")]
    kish: crate::sqsum::Squares,
    /// The weights' own size ([`crate::own_size`]); empty while it is 1.
    #[serde(default, skip_serializing_if = "crate::own_size::unit")]
    own_size: Vec<f64>,
    /// The learned rows' mean features.
    mean: Vec<f64>,
    /// The learned rows' feature spreads about their means.
    spread: Vec<f64>,
    /// `1 − Π λ` since the last step: the prior's share the step re-adds.
    pull: f64,
    start: Start,
    solve_failures: u64,
    /// The start committed at its room, its rules unmet, and the bank has
    /// not yet said so ([`Multinomial::take_room_notice`]). Never state: the
    /// latch is [`RefitStatus::at_room`].
    #[serde(skip)]
    room_notice: bool,
    #[serde(skip)]
    work: Work,
}

impl PartialEq for Multinomial {
    fn eq(&self, o: &Self) -> bool {
        self.cfg == o.cfg
            && self.params == o.params
            && self.info == o.info
            && self.w_sum == o.w_sum
            && self.w_label == o.w_label
            && self.kish == o.kish
            && self.own_size == o.own_size
            && self.mean == o.mean
            && self.spread == o.spread
            && self.pull == o.pull
            && self.start == o.start
            && self.solve_failures == o.solve_failures
    }
}

impl Multinomial {
    pub fn new(cfg: MultinomialCfg) -> Result<Self, String> {
        cfg.validate()?;
        let (k, m, f) = (cfg.n_features, cfg.n_params(), cfg.n_frame());
        let next = refit_rule::first_check(m, cfg.room_rows());
        Ok(Self {
            params: vec![0.0; m],
            info: vec![0.0; packed(f)],
            w_sum: 0.0,
            w_label: 0.0,
            kish: Default::default(),
            own_size: Vec::new(),
            mean: vec![0.0; k],
            spread: vec![0.0; k],
            pull: 0.0,
            start: Start {
                rows: Vec::new(),
                decay: 1.0,
                next,
                tried: 0,
                decay_tried: 1.0,
                installed: false,
                identified: false,
                done: false,
                passes: 0,
                at_room: false,
            },
            solve_failures: 0,
            room_notice: false,
            work: Work::default(),
            cfg,
        })
    }

    pub fn cfg(&self) -> &MultinomialCfg {
        &self.cfg
    }

    pub fn n_eff(&self) -> f64 {
        self.w_sum
    }

    /// The weight of the rows that carried a class.
    pub fn labeled_weight(&self) -> f64 {
        self.w_label
    }

    /// The stored coefficients, `[β_0 … β_{C−1}]`, each `[intercept,
    /// slopes]` (no intercept without one), summing to 0 over the classes.
    pub fn params(&self) -> &[f64] {
        &self.params
    }

    /// The one label's coefficients: each class's `[intercept, slopes]` in
    /// turn, scikit-learn's symmetric form.
    pub fn coefficients(&self) -> Vec<Vec<f64>> {
        vec![self.params.clone()]
    }

    /// [`Self::coefficients`]' row written into `dst`: `false` where `j`
    /// is not 0 or `dst` is not its length.
    pub fn coefficient_row_into(&self, j: usize, dst: &mut [f64]) -> bool {
        if j != 0 || dst.len() != self.params.len() {
            return false;
        }
        dst.copy_from_slice(&self.params);
        true
    }

    /// Whether the start has committed: the rows determine the fit.
    pub fn started(&self) -> bool {
        self.start.done
    }

    /// Whether the fit is reported: the start has committed, or a try has
    /// installed a fit whose rows place every class's level.
    pub fn reports(&self) -> bool {
        self.start.done || (self.start.installed && self.start.identified)
    }

    /// The rows the start's buffer holds.
    pub fn buffered(&self) -> u32 {
        (self.start.rows.len() / self.cfg.buffer_width()) as u32
    }

    /// Batch fits that did not converge, and steps that were not finite.
    pub fn solve_failures(&self) -> u64 {
        self.solve_failures
    }

    /// How the start stands, as `glm`'s refit reports it.
    pub fn refit_status(&self) -> Vec<RefitStatus> {
        vec![RefitStatus {
            learned: self.buffered(),
            done: self.start.done,
            passes: self.start.passes,
            abandoned: false,
            failed: false,
            over_budget: false,
            at_room: self.start.at_room,
        }]
    }

    /// `Some(0)`, the one label, where the start committed at its room
    /// before the rows determined the fit, once: said by the bank as a
    /// notice. The latch is [`RefitStatus::at_room`].
    pub fn take_room_notice(&mut self) -> Option<usize> {
        std::mem::take(&mut self.room_notice).then_some(0)
    }

    /// The bytes the start's buffer holds now, 8 a number.
    pub fn buffer_bytes(&self) -> u64 {
        8 * self.start.rows.len() as u64
    }

    /// The weights' own size.
    fn unit(&self) -> f64 {
        crate::own_size::of(&self.own_size, 0)
    }

    /// The ridge's diagonal `R m s_i` from the spreads, into `out`.
    fn ridge_into(
        cfg: &MultinomialCfg,
        unit: f64,
        mean: &[f64],
        spread: &[f64],
        out: &mut Vec<f64>,
    ) {
        out.clear();
        for (&s, &mu) in spread.iter().zip(mean) {
            let floor = SPREAD_FLOOR * (s + mu * mu);
            let s = if s > floor {
                s
            } else if floor > 0.0 {
                floor
            } else {
                1.0
            };
            out.push(cfg.ridge * unit * s);
        }
    }

    /// The class probabilities and the most probable class at `x` into
    /// `pred` from the fit as it stands, or NaN where it is withheld.
    fn read(&self, x: &[f64], floor: f64, pred: &mut Vec<f64>, w: &mut Work) {
        let nc = self.cfg.n_classes;
        pred.clear();
        pred.resize(1 + nc, f64::NAN);
        if !self.reports() || !self.kish.meets(0, self.w_label, floor) {
            return;
        }
        augment(self.cfg.fit_intercept, &x[..self.cfg.n_features], &mut w.xt);
        fit::softmax(&self.params, self.cfg.kt(), &w.xt, &mut w.z, &mut w.p);
        let mut best = 0;
        for c in 0..nc {
            pred[1 + c] = w.p[c];
            if w.p[c] > w.p[best] {
                best = c;
            }
        }
        pred[0] = best as f64;
    }

    /// The row's class index, `None` where absent or no class.
    fn label(&self, y: &[Option<f64>]) -> Option<usize> {
        let v = y.first().copied().flatten()?;
        if v.is_nan() || v < 0.0 || v.fract() != 0.0 || v >= self.cfg.n_classes as f64 {
            return None;
        }
        Some(v as usize)
    }

    /// The prior's gradient at the parameters as they stand, from the
    /// moments and size `unit`, into `work.old` (`old`) or `work.g`.
    fn prior_grad(&mut self, unit: f64, old: bool) {
        let m = self.cfg.n_params();
        let w = &mut self.work;
        let (ridge, out) = if old {
            (&mut w.ridge_old, &mut w.old)
        } else {
            (&mut w.ridge, &mut w.g)
        };
        Self::ridge_into(&self.cfg, unit, &self.mean, &self.spread, ridge);
        out.clear();
        out.resize(m, 0.0);
        let prior = Prior {
            weight: self.cfg.ridge * unit,
            mean: &self.mean,
            ridge,
        };
        prior.grad_into(
            self.cfg.fit_intercept,
            &self.params,
            self.cfg.kt(),
            1.0,
            &mut w.s,
            out,
        );
    }

    /// The moments after a learned row of weight `weight` over the labeled
    /// weight `held` it decays: `f = w/(held + w)`, `μ += f d`, `s = (1 −
    /// f)(s + f d²)`.
    fn learn_moments(&mut self, x: &[f64], held: f64, weight: f64) {
        let f = weight / (held + weight);
        for (i, &xi) in x.iter().enumerate().take(self.cfg.n_features) {
            let d = xi - self.mean[i];
            self.mean[i] += f * d;
            self.spread[i] = (1.0 - f) * (self.spread[i] + f * d * d);
        }
    }

    /// One step of the recursion on a learned row (the module docs),
    /// `work.old` holding the prior's gradient at the last step's prior.
    fn step_fit(&mut self, x: &[f64], y: usize, weight: f64, unit: f64) {
        let (kt, nc, f) = (self.cfg.kt(), self.cfg.n_classes, self.cfg.n_frame());
        let icpt = self.cfg.fit_intercept;
        // The prior's gradient as the row leaves it, into `work.g`.
        self.prior_grad(unit, false);
        let w = &mut self.work;
        augment(icpt, x, &mut w.xt);
        fit::softmax(&self.params, kt, &w.xt, &mut w.z, &mut w.p);
        fit::add_full_info(&w.p, &w.xt, weight, &mut self.info);
        let keep = 1.0 - self.pull;
        for (g, o) in w.g.iter_mut().zip(&w.old) {
            *g -= keep * o;
        }
        for c in 0..nc {
            let r = weight * (f64::from(u8::from(c == y)) - w.p[c]);
            for (g, &xi) in w.g[c * kt..(c + 1) * kt].iter_mut().zip(&w.xt) {
                *g += r * xi;
            }
        }
        // `H = G + P` in the first class's frame; the gradient there is
        // the classes' after the first, as the scores sum to 0.
        w.h.clone_from(&self.info);
        let prior = Prior {
            weight: self.cfg.ridge * unit,
            mean: &self.mean,
            ridge: &w.ridge,
        };
        prior.full_info_into(icpt, &self.params, kt, &mut w.s, &mut w.h);
        self.pull = 0.0;
        if !fit::factor(&w.h, f, &mut w.l) {
            self.solve_failures += 1;
            return;
        }
        fit::solve(&w.l, &mut w.g[kt..]);
        w.g[..kt].fill(0.0);
        fit::center(&mut w.g, kt, nc);
        if w.g.iter().all(|v| v.is_finite()) {
            for (b, d) in self.params.iter_mut().zip(&w.g) {
                *b += d;
            }
            fit::center(&mut self.params, kt, nc);
        } else {
            self.solve_failures += 1;
        }
    }

    /// The buffered rows' weights now, `w · D_now / D_i`.
    fn buffer_weights(&self) -> Vec<f64> {
        let wd = self.cfg.buffer_width();
        let now = self.start.decay;
        self.start
            .rows
            .chunks_exact(wd)
            .map(|r| r[wd - 2] * (now / r[wd - 1]))
            .collect()
    }

    /// The first try's start: no slopes, and the intercepts at the
    /// classes' log shares with the prior's pseudo-rows in them (the module
    /// docs, *The batch fit*).
    fn cold_start(&self, v: &[f64], unit: f64) -> Vec<f64> {
        let (kt, nc, k) = (self.cfg.kt(), self.cfg.n_classes, self.cfg.n_features);
        let mut params = vec![0.0; nc * kt];
        if !self.cfg.fit_intercept {
            return params;
        }
        let wd = self.cfg.buffer_width();
        let mut by_class = vec![0.0; nc];
        for (r, &vi) in self.start.rows.chunks_exact(wd).zip(v) {
            by_class[r[k] as usize] += vi;
        }
        let pseudo = self.cfg.ridge * unit / nc as f64;
        for (c, n) in by_class.iter().enumerate() {
            params[c * kt] = (n + pseudo).ln();
        }
        fit::center(&mut params, kt, nc);
        params
    }

    /// The prior at the moments as they stand and the size `unit`, its
    /// ridge in `ridge`.
    fn problem<'a>(&'a self, v: &'a [f64], unit: f64, ridge: &'a [f64]) -> Problem<'a> {
        Problem {
            icpt: self.cfg.fit_intercept,
            k: self.cfg.n_features,
            nc: self.cfg.n_classes,
            rows: &self.start.rows,
            width: self.cfg.buffer_width(),
            v,
            prior: Prior {
                weight: self.cfg.ridge * unit,
                mean: &self.mean,
                ridge,
            },
            s_cut: self.cfg.s_cut(),
        }
    }

    /// A try of the start at the buffer's rows (the module docs).
    fn try_start(&mut self) {
        let n = self.buffered();
        let room = self.cfg.room_rows();
        let at_room = n >= room;
        let v = self.buffer_weights();
        let unit = self.unit();
        let mut ridge = Vec::new();
        Self::ridge_into(&self.cfg, unit, &self.mean, &self.spread, &mut ridge);
        let cold = self.cold_start(&v, unit);
        let prob = self.problem(&v, unit, &ridge);
        // From the recursion's fit where it is the better start on these
        // rows, else from the cold start, and from the other where the
        // first does not converge.
        let mut s = Scratch::default();
        let warm = self
            .start
            .installed
            .then(|| self.params.clone())
            .filter(|p| prob.objective(p, &mut s) > prob.objective(&cold, &mut s));
        let mut fitted = prob.fit(warm.as_deref().unwrap_or(&cold));
        if !fitted.converged && warm.is_some() {
            let again = prob.fit(&cold);
            if again.converged {
                fitted = again;
            }
        }
        let passes = fitted.passes;
        let converged = fitted.converged;
        let finite = fitted.params.iter().all(|p| p.is_finite())
            && fitted.grams.iter().all(|g| g.is_finite())
            && fitted.info.iter().all(|g| g.is_finite());
        let usable = finite && (converged || at_room);
        let identified = usable && levels_identified(&prob);
        let settled = usable && self.start.installed && identified && self.settled(&prob, &fitted);
        self.start.passes = passes;
        if !converged {
            self.solve_failures += 1;
        }
        if !usable {
            self.start.next = refit_rule::next_check(n, room).max(n + 1);
            return;
        }
        let commit = at_room || settled;
        // Install the fit: the recursion runs from it.
        self.params.clone_from(&fitted.params);
        self.info.clone_from(&fitted.info);
        self.pull = 0.0;
        self.start.installed = true;
        self.start.identified = identified;
        if commit {
            self.start.at_room = at_room && !settled;
            self.room_notice = self.start.at_room;
            self.start.done = true;
            self.start.rows = Vec::new();
            self.start.decay = 1.0;
            self.start.decay_tried = 1.0;
        } else {
            self.start.tried = n;
            self.start.decay_tried = self.start.decay;
            self.start.next = refit_rule::next_check(n, room).max(n + 1);
        }
    }

    /// Whether a try's converged fit commits, short of the room: the replay
    /// passes and the rules read the fit determined ([`Self::settled_rules`]).
    fn settled(&self, prob: &Problem<'_>, fitted: &fit::Fitted) -> bool {
        replay(prob, &self.params, fitted) <= refit_rule::REPLAY_CUT
            && self.settled_rules(prob, fitted)
    }

    /// The leverage rules and the prior's share (the module docs), or the
    /// decay's plateau.
    fn settled_rules(&self, prob: &Problem<'_>, fitted: &fit::Fitted) -> bool {
        if self.plateaued() {
            return true;
        }
        let (kt, f) = (prob.kt(), (prob.nc - 1) * prob.kt());
        let mut s = Scratch::default();
        // `H = G + P` in the first class's frame, and `P` the prior's part.
        let mut p = vec![0.0; packed(f)];
        prob.prior
            .full_info_into(prob.icpt, &fitted.params, kt, &mut s, &mut p);
        let h: Vec<f64> = fitted.info.iter().zip(&p).map(|(g, q)| g + q).collect();
        let mut l = Vec::new();
        if !fit::factor(&h, f, &mut l) {
            return false;
        }
        let Some(lev) = leverage(prob, &fitted.params, &l) else {
            return false;
        };
        if !lev.settled(prob.n()) {
            return false;
        }
        // The prior's share of each coordinate the rows touch, `[H⁻¹P]_ee`.
        let mut col = vec![0.0; f];
        for e in (0..f).filter(|&e| fitted.info[at(e, e)] > 0.0) {
            for (i, v) in col.iter_mut().enumerate() {
                *v = if i >= e { p[at(i, e)] } else { p[at(e, i)] };
            }
            fit::solve(&l, &mut col);
            if col[e].is_nan() || col[e] > refit_rule::H_CUT {
                return false;
            }
        }
        true
    }

    /// The decay's plateau since the last try (`refit_rule::plateaued`).
    fn plateaued(&self) -> bool {
        let tried = self.start.tried;
        if tried == 0 {
            return false;
        }
        let wd = self.cfg.buffer_width();
        let mid = refit_rule::midway(tried) as usize;
        let Some(row) = self.start.rows.chunks_exact(wd).nth(mid) else {
            return false;
        };
        let now = self.start.decay;
        refit_rule::plateaued(now / self.start.decay_tried, now / row[wd - 1])
    }

    /// Hold the buffer's decay product clear of the underflow: rescaled,
    /// with every row's product at arrival, once it falls below `1e-150`.
    /// A row whose weight has fallen below `1e-300` of a new row's, which
    /// the rescaled product cannot hold, is forgotten, as the decay forgets
    /// it; the oldest go first. A buffer the decay empties (a gap past the
    /// underflow) starts again from no fit.
    fn renormalize(&mut self) {
        let now = self.start.decay;
        if now >= 1e-150 {
            return;
        }
        let wd = self.cfg.buffer_width();
        let gone = self
            .start
            .rows
            .chunks_exact(wd)
            .take_while(|r| {
                let v = r[wd - 1] / now;
                v.is_nan() || v > 1e300
            })
            .count();
        self.start.rows.drain(..gone * wd);
        for r in self.start.rows.chunks_exact_mut(wd) {
            r[wd - 1] /= now;
        }
        self.start.tried = self.start.tried.saturating_sub(gone as u32);
        self.start.decay_tried = (self.start.decay_tried / now).min(f64::MAX);
        self.start.decay = 1.0;
        if self.start.rows.is_empty() {
            self.start.tried = 0;
            self.start.decay_tried = 1.0;
            self.start.installed = false;
            self.start.identified = false;
            self.start.next = refit_rule::first_check(self.cfg.n_params(), self.cfg.room_rows());
        }
    }

    fn check_restored(&self) -> Result<(), StateError> {
        let cfg = &self.cfg;
        let (k, m, nc, f) = (cfg.n_features, cfg.n_params(), cfg.n_classes, cfg.n_frame());
        let wd = cfg.buffer_width();
        let s = &self.start;
        if self.params.len() != m
            || self.info.len() != packed(f)
            || self.mean.len() != k
            || self.spread.len() != k
            || !self.kish.fits(1)
            || !crate::own_size::fits(&self.own_size, 1)
            || !s.rows.len().is_multiple_of(wd)
            || (s.done && !s.rows.is_empty())
            || s.rows.len() / wd > cfg.room_rows() as usize
        {
            return Err(crate::model::damaged(
                KIND,
                "its running sums have the wrong shape",
            ));
        }
        let finite = |v: &f64| v.is_finite();
        let non_negative = |v: &f64| v.is_finite() && *v >= 0.0;
        let row_ok = |r: &[f64]| {
            let y = r[k];
            r[..k].iter().all(finite)
                && y >= 0.0
                && y.fract() == 0.0
                && y < nc as f64
                && r[wd - 2] > 0.0
                && r[wd - 2].is_finite()
                && r[wd - 1] > 0.0
        };
        if !self.params.iter().all(finite)
            || !self.info.iter().all(finite)
            || !self.mean.iter().all(finite)
            || !self.spread.iter().all(non_negative)
            || !non_negative(&self.w_sum)
            || !non_negative(&self.w_label)
            || !(0.0..=1.0).contains(&self.pull)
            || !(s.decay > 0.0 && s.decay.is_finite())
            || s.decay_tried.is_nan()
            || s.decay_tried <= 0.0
            || !s.rows.chunks_exact(wd).all(row_ok)
        {
            return Err(crate::model::damaged(
                KIND,
                "its running sums hold a value no stream writes",
            ));
        }
        Ok(())
    }
}

/// Whether the rows alone identify every class's level (the module docs):
/// `n F̂_c (1 − F̂_c) ≥ 1/LEVEL_SE_CUT²` for each class `c`, `F̂_c` the rows'
/// weighted share of it and `n` their Kish count.
fn levels_identified(prob: &Problem<'_>) -> bool {
    let mut by_class = vec![0.0; prob.nc];
    let (mut s1, mut s2) = (0.0, 0.0);
    for i in 0..prob.n() {
        let v = prob.v[i];
        let (_, y) = prob.row(i);
        by_class[y] += v;
        s1 += v;
        s2 += v * v;
    }
    if !(s1 > 0.0 && s2 > 0.0) {
        return false;
    }
    let n = s1 * s1 / s2;
    let need = 1.0 / (LEVEL_SE_CUT * LEVEL_SE_CUT);
    by_class.iter().all(|&w| {
        let f = w / s1;
        n * f * (1.0 - f) >= need
    })
}

/// The replay statistic (the module docs): the recursion's fit `b_rec`
/// against the try's batch fit, `√(Δ'HΔ/u)` on the exact information at the
/// batch fit, `u = Σv²/Σv` the weights' own size. Infinite where it cannot
/// be read.
fn replay(prob: &Problem<'_>, rec: &[f64], fitted: &fit::Fitted) -> f64 {
    let (s1, s2) = prob
        .v
        .iter()
        .fold((0.0, 0.0), |(a, b), &v| (a + v, b + v * v));
    let phi = s2 / s1;
    if !(phi > 0.0 && phi.is_finite()) || rec.len() != fitted.params.len() {
        return f64::INFINITY;
    }
    let mut d: Vec<f64> = rec.iter().zip(&fitted.params).map(|(r, b)| r - b).collect();
    fit::center(&mut d, prob.kt(), prob.nc);
    let q = prob.quad(&fitted.params, &d, &mut Scratch::default());
    let l = (q.max(0.0) / phi).sqrt();
    if l.is_finite() { l } else { f64::INFINITY }
}

/// Each buffered row's leverage `v_i tr((M_i ⊗ x̃x̃') H⁻¹)` at the fit, in
/// the first class's frame (`M_i = diag p₋ − p₋p₋'`), `l` the factor of
/// `H` (the module docs), read as `refit_rule`'s rules read a fit's.
fn leverage(prob: &Problem<'_>, params: &[f64], l: &[f64]) -> Option<refit_rule::Leverage> {
    let (kt, nc) = (prob.kt(), prob.nc);
    let f = (nc - 1) * kt;
    let mut s = Scratch::default();
    let mut u = vec![vec![0.0; f]; nc - 1];
    let (mut h_max, mut edf, mut hi, mut s1, mut s2) = (0.0_f64, 0.0, 0usize, 0.0, 0.0);
    for i in 0..prob.n() {
        let v = prob.v[i];
        s1 += v;
        s2 += v * v;
        if v <= 0.0 {
            continue;
        }
        let (x, _) = prob.row(i);
        augment(prob.icpt, x, &mut s.xt);
        fit::softmax(params, kt, &s.xt, &mut s.z, &mut s.p);
        // `u_a = L⁻¹(e_a ⊗ x̃)`, and `h = Σ_ab M_ab u_a'u_b`.
        for (a, ua) in u.iter_mut().enumerate() {
            ua.fill(0.0);
            ua[a * kt..(a + 1) * kt].copy_from_slice(&s.xt);
            fit::forward(l, ua);
        }
        let mut h = 0.0;
        for a in 1..nc {
            for b in 1..nc {
                let m = s.p[a] * (f64::from(u8::from(a == b)) - s.p[b]);
                if m != 0.0 {
                    h += m * u[a - 1]
                        .iter()
                        .zip(&u[b - 1])
                        .map(|(x, y)| x * y)
                        .sum::<f64>();
                }
            }
        }
        let h = (v * h).min(1.0);
        h_max = h_max.max(h);
        edf += h;
        if h > 0.5 * refit_rule::H_CUT {
            hi += 1;
        }
    }
    (s1 > 0.0 && s1.is_finite() && h_max.is_finite()).then_some(refit_rule::Leverage {
        h_max,
        edf,
        hi_count: hi,
        n_kish: s1 * s1 / s2,
    })
}

impl OnlineModel for Multinomial {
    /// The start's wait: the rows do not yet determine the fit.
    #[inline]
    fn own_reason(&self) -> Reason {
        if self.reports() {
            Reason::None
        } else {
            Reason::NotIdentified
        }
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        out.push(self.w_label);
        true
    }

    fn min_weight_kish(&self) -> bool {
        self.kish.is_on()
    }

    fn set_min_weight_kish(&mut self, on: bool) {
        self.kish.set_on(on, &[self.w_label]);
    }

    fn target_kish_into(&self, out: &mut Vec<f64>) -> bool {
        self.kish.counts_into(&[self.w_label], out)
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
        let lam = self.cfg.decay.factor(d_clock);
        let n_eff = self.w_sum;
        let mut work = std::mem::take(&mut self.work);
        self.read(x, self.cfg.min_weight, &mut out.pred, &mut work);
        self.work = work;
        // Age the state by the row's clock step.
        if lam != 1.0 {
            for g in &mut self.info {
                *g *= lam;
            }
            self.pull = lam * self.pull + (1.0 - lam);
            if !self.start.done {
                self.start.decay *= lam;
                self.renormalize();
            }
        }
        let label = self.label(y);
        if let Some(c) = label.filter(|_| weight > 0.0) {
            let xf = &x[..self.cfg.n_features];
            let held = lam * self.w_label;
            let steps = self.start.installed;
            if steps {
                // The prior at the last step, before the row moves it.
                let unit_old = self.unit();
                self.prior_grad(unit_old, true);
            }
            let unit = crate::own_size::learn(&mut self.own_size, 1, 0, held, weight);
            self.learn_moments(xf, held, weight);
            if steps {
                self.step_fit(xf, c, weight, unit);
            }
            if !self.start.done {
                let s = &mut self.start;
                s.rows.extend_from_slice(xf);
                s.rows.extend_from_slice(&[c as f64, weight, s.decay]);
                if self.buffered() >= self.start.next {
                    self.try_start();
                }
            }
        }
        self.w_sum = lam * self.w_sum + weight;
        let carried = label.is_some();
        self.w_label = lam * self.w_label + if carried { weight } else { 0.0 };
        if self.kish.is_on() {
            self.kish.age(|_| carried, lam, weight);
        }
        out.n_eff = n_eff;
        out.extra = None;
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
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut pred = Vec::new();
        self.read(x, self.cfg.min_weight, &mut pred, &mut Work::default());
        Step {
            pred,
            n_eff: self.w_sum,
            ..Step::default()
        }
    }

    fn grown_bytes(&self) -> Option<u64> {
        Some(self.buffer_bytes())
    }

    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
    }

    fn state(&self) -> State {
        State::new(ModelState::Multinomial(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Multinomial(m) => {
                let m = (**m).clone();
                crate::model::check_cfg(KIND, m.cfg.validate())?;
                m.check_restored()?;
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: KIND,
                found: other.kind(),
            }),
        }
    }

    fn n_targets(&self) -> usize {
        1
    }

    fn n_features(&self) -> usize {
        self.cfg.n_features
    }

    fn n_outputs(&self) -> usize {
        1 + self.cfg.n_classes
    }
}
