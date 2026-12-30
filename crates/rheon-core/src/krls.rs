//! Online kernel recursive least squares (`krls`).
//!
//! Fits nonlinear functions of the features in a reproducing kernel Hilbert
//! space (RKHS) in one pass, with bounded per-group state, in two exact modes:
//!
//! 1. **Approximate linear dependence (ALD-KRLS)** (Engel, Mannor & Meir 2004,
//!    with ridge regularization `r > 0` and optional exponential decay):
//!    keeps a bounded dictionary `D = {d_1, ..., d_m}` (`m <= max_atoms`) and
//!    the exact lower-triangular Cholesky factor `L_D` of its kernel matrix
//!    `K_D = L_D L_D^T`. For each row `x`, `z = L_D^{-1} k(D, x)` gives both
//!    the ALD residual `delta = k(x, x) - ||z||^2` and the whitened feature
//!    vector `psi(x)`:
//!
//!    ```text
//!    kv = k(D, x),   L_D z = kv,   delta = k(x, x) - ||z||^2
//!    pred = b + z^T theta                                    (out-of-sample)
//!    admit when m < max_atoms and k(x, x) > 0 and delta > max(nu, 1e-12) * k(x, x):
//!        L_D <- [[L_D, 0], [z^T, sqrt(delta)]],   psi = [z; sqrt(delta)]
//!    otherwise:
//!        psi = z
//!    S_t = lam S_{t-1} + w psi psi^T,   c_t = lam c_{t-1} + w psi y^T
//!    (S_t + r I) theta_t = c_t                               (centered when fit_intercept)
//!    ```
//!
//!    Without decay (`lam = 1`), the factor `L_s` of `S + r I` and rotated RHS
//!    `u = L_s^{-1} c` are updated in `O(m^2)` per row via orthogonal Givens
//!    rotations (for both `fit_intercept = false` and `fit_intercept = true`,
//!    using the exact weighted Welford positive rank-1 update). With decay
//!    (`lam < 1`), `S` and `c` decay multiplicatively and `(S + r I) theta = c`
//!    is solved by packed Cholesky (`O(m^3 / 3)`). Whenever no row is learned
//!    by projection before the last admission, this equals scikit-learn's
//!    `Nystroem(landmarks=D)` followed by `Ridge(alpha=ridge, sample_weight=u)`
//!    to rounding.
//!
//! 2. **Sliding-window KRLS** (Van Vaerenbergh, Via & Santamaria 2006, in
//!    Cholesky form): under `window_rows` (last `W` positive-weight rows) or
//!    `window_size` (last span of the clock under `closed`), every row in the
//!    window is an atom and `L_W L_W^T = K_W + r diag(1 / w)` is maintained in
//!    `O(W^2)` per row by orthogonal Givens rank-1 Cholesky updates on drop and
//!    exact Cholesky extension on add. Without an intercept, this is
//!    `sklearn.kernel_ridge.KernelRidge(alpha=ridge, sample_weight=w)` on the
//!    window's rows to rounding; with `fit_intercept = true`, it eliminates the
//!    unpenalized intercept via `b = (1^T v_y) / (1^T v_1)` and `alpha = v_y -
//!    v_1 b^T`, matching `Nystroem + Ridge(alpha=ridge, fit_intercept=True)`.
//!
//! **The digit limit.** Each solve is read only where it keeps a digit: the
//! window's system `K_W + r diag(1/w)`, and under a decay the dictionary's
//! `S + r I`, scaled to a unit diagonal, must be inside `3 m γ_{3m+1}
//! ‖H⁻¹‖₁ < 1`, the limit `ewridge` reads too ([`digits`] derives it and how
//! it is judged). Past it the prediction is withheld and named
//! `ill_conditioned`: the equalities with scikit-learn above hold inside the
//! limit. The window reaches it where kernel values dwarf the ridge and the
//! rows are nearly dependent -- a linear or polynomial kernel on unscaled
//! features (a linear kernel at the default ridge from features of a few
//! times `1e5` over 100 rows) -- and the remedy is to standardize the
//! features, raise the ridge above `2 √m / limit(m)` of the largest `k(x, x)
//! w`, fit a linear kernel with `rls` or `ewridge`, or leave out the window.
//!
//! **Multi-target null policy:** like [`crate::Rls`], the dictionary and factor
//! are shared across targets, so a row with any null target is predict-only for
//! all targets.
//!
//! **Weight scale:** `ridge` is on the sum scale, `r` pseudo-rows of the
//! learned rows' mean weight `m` (`S + r m I`, `K_W + r m W^{-1}`), so that a
//! factor on every weight moves no fit; at weights of 0 and 1 `m` is 1 and
//! the systems are scikit-learn's `KernelRidge(alpha=ridge,
//! sample_weight=w)`, and at other weights they are its systems at
//! `alpha = ridge·m`. Under decay `m = Σ λ^a w / Σ λ^a` ([`crate::own_size`])
//! and `r m` is added at the solve. Without decay `L_s` holds the ridge at
//! the mean it was last sized at and is re-sized by `m` rank-1 changes, and
//! a window, whose mean is `Σ w / len` over the rows it holds, is factored
//! again at the new ridge, each only when the ridge held is off the one
//! due by `0.001` of the prediction's standard error
//! ([`crate::own_size::resize_due`]; `rls`'s rule, with `δ = r`). Neither
//! form decays, so the rule reads sums of the weights and a square root,
//! correctly rounded on every platform: no platform re-sizes a row another
//! does not.
//!
//! **Bounded state:** ALD mode and `window_rows` fix their maximum bytes at
//! creation and refuse configurations past `max_state_bytes` (default 256 KB,
//! at most the run's max_total_bytes). `window_size` checks post-trim bytes atomically via
//! [`HeldCap`] before mutating state.

use serde::{Deserialize, Serialize};

use crate::clock_span::{DEFAULT_STATE_BYTES, HeldCap, Place, check_max_state_bytes};
use crate::model::{Extra, ModelState, OnlineModel, State, StateError, Step, check_schema};
use crate::{Decay, Stamp, WindowClosed};

// Reads at a later stamp that trimmed a copy of the window: what a test
// counts.
#[cfg(test)]
thread_local! {
    static COPIED_READS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    // Rows before which the window dropped the rows past its span and solved
    // again.
    static TRIMMED_STEPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

mod ald;
pub(crate) mod digits;
mod kernel;
mod scale;
mod window;

pub use ald::ALD_PIVOT_FLOOR;
pub use kernel::{DEFAULT_POLY_COEF0, DEFAULT_POLY_DEGREE, KernelKind};
pub use scale::{DEFAULT_SCALE_DRIFT_FACTOR, DEFAULT_SCALE_PRECISION, ScaleDriftNotice};

use ald::{AldScratch, AldState, Learned, tri_len};
use kernel::KernelEval;
use scale::ScaleState;
use window::{WinScratch, WindowState};

/// Default dictionary budget in ALD mode: fits comfortably under the 256 KB
/// per-group state cap (~88 KB at 5 features, 1 target, with intercept).
pub const DEFAULT_MAX_ATOMS: usize = 100;

/// Default relative ALD threshold `nu`: admits a row when
/// `delta > nu * k(x, x)`.
pub const DEFAULT_ALD_THRESHOLD: f64 = 1e-3;

/// Default ridge penalty `r` on the sum scale, matching scikit-learn's
/// `KernelRidge(alpha=1.0)`.
pub const DEFAULT_RIDGE: f64 = 1.0;

/// Configuration for [`Krls`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KrlsCfg {
    pub n_features: usize,
    pub n_targets: usize,
    /// Fit an unpenalized intercept `b` beside the RKHS expansion.
    pub fit_intercept: bool,
    /// Kernel family: `"rbf"` (default), `"laplacian"`, `"poly"`, or `"linear"`.
    pub kernel: KernelKind,
    /// Kernel scale `gamma`; `None` resolves to `1 / n_features` (absolute
    /// when `scale_precision` is `None`, or on per-feature standardized
    /// coordinates when `scale_precision` is `Some`). Refused when
    /// `kernel == KernelKind::Linear`.
    pub gamma: Option<f64>,
    /// Polynomial degree (default `3`); refused unless `kernel == KernelKind::Poly`.
    pub degree: Option<u32>,
    /// Polynomial offset `coef0` (default `1.0`, `>= 0`); refused unless
    /// `kernel == KernelKind::Poly`.
    pub coef0: Option<f64>,
    /// Sum-scale ridge penalty `r > 0`, matching `KernelRidge(alpha=ridge)`.
    pub ridge: f64,
    /// Maximum dictionary atoms in ALD mode (`None` -> `100`); refused beside
    /// `window_rows` or `window_size`.
    pub max_atoms: Option<usize>,
    /// Relative ALD admission threshold in `[0, 1)` (`None` -> `1e-3`);
    /// refused beside `window_rows` or `window_size`.
    pub ald_threshold: Option<f64>,
    /// Sliding window of the last this many positive-weight rows; refused
    /// beside `window_clock` or a finite decay.
    pub window_rows: Option<usize>,
    /// Sliding window of the last this many clock units; refused beside
    /// `window_rows` or a finite decay.
    pub window_clock: Option<f64>,
    /// Which edge of `window_clock` holds a row exactly that old.
    pub closed: WindowClosed,
    /// Exponential decay on the clock (`Halflife(inf)` by default).
    pub decay: Decay,
    /// Prediction warm-up weight floor (default `0.0`).
    pub min_weight: f64,
    /// Emit `n_atoms` (`Int64`, pre-row dictionary or window size) in
    /// [`Extra::Krls`].
    pub emit_n_atoms: bool,
    /// Per-group state cap in bytes (`None` -> 256 KB, at most the run's max_total_bytes).
    pub max_state_bytes: Option<u64>,
    /// Target standard error of `ln s_j` at which per-feature scales freeze
    /// when `gamma` is unset (`None` uses absolute `gamma`; `Some(0.25)` is the
    /// default automatic standardized distance). Refused beside explicit
    /// `gamma` or `kernel == KernelKind::Linear`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_precision: Option<f64>,
    /// Post-freeze feature variance-ratio threshold above which a one-time
    /// scale drift notice is emitted (`None` -> `4.0`, `inf` disables the
    /// notice). Refused unless `scale_precision` is active (`gamma` unset and
    /// non-linear kernel) or when `<= 1.0`. Must stay after `scale_precision`
    /// so positional msgpack encodings skip it cleanly when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_drift_factor: Option<f64>,
}

impl KrlsCfg {
    /// Per-group state byte cap.
    pub fn cap(&self) -> u64 {
        self.max_state_bytes.unwrap_or(DEFAULT_STATE_BYTES)
    }

    /// True if configured in sliding-window mode (`window_rows` or `window_clock`).
    pub fn windowed(&self) -> bool {
        self.window_rows.is_some() || self.window_clock.is_some()
    }

    /// True if `decay` forgets past rows (finite half-life or `lam < 1`).
    pub fn decays(&self) -> bool {
        match self.decay {
            Decay::Halflife(h) => h.is_finite(),
            Decay::Lam(l) => l < 1.0,
        }
    }

    /// Resolved dictionary cap in ALD mode.
    pub fn max_atoms_or_default(&self) -> usize {
        self.max_atoms.unwrap_or(DEFAULT_MAX_ATOMS)
    }

    /// Resolved relative ALD threshold in ALD mode.
    pub fn ald_threshold_or_default(&self) -> f64 {
        self.ald_threshold.unwrap_or(DEFAULT_ALD_THRESHOLD)
    }

    /// Resolved post-freeze variance-ratio threshold (`DEFAULT_SCALE_DRIFT_FACTOR`
    /// when unset; `inf` disables post-freeze drift warnings).
    pub fn scale_drift_factor_or_default(&self) -> f64 {
        self.scale_drift_factor
            .unwrap_or(DEFAULT_SCALE_DRIFT_FACTOR)
    }

    /// Resolved kernel evaluator with optional frozen per-feature inverse scales
    /// and robust centers.
    fn kernel_eval_with<'a>(
        &self,
        inv_sd: Option<&'a [f64]>,
        center: Option<&'a [f64]>,
    ) -> KernelEval<'a> {
        KernelEval {
            kind: self.kernel,
            gamma: self.gamma.unwrap_or(1.0 / self.n_features.max(1) as f64),
            degree: self.degree.unwrap_or(DEFAULT_POLY_DEGREE),
            coef0: self.coef0.unwrap_or(DEFAULT_POLY_COEF0),
            inv_sd,
            center,
        }
    }

    /// Resolved kernel evaluator without per-feature scaling (tests & helpers).
    #[cfg(test)]
    fn kernel_eval(&self) -> KernelEval<'static> {
        self.kernel_eval_with(None, None)
    }

    /// Upper-bound state bytes reserved for the automatic per-feature scale
    /// tracker while warming (`0` when `scale_precision` is `None`).
    pub fn scale_warming_bytes(&self) -> u64 {
        if self.scale_precision.is_some() {
            ScaleState::warming_max_bytes(self.n_features)
        } else {
            0
        }
    }

    /// State bytes held by the frozen per-feature scale & post-freeze drift
    /// tracker (`0` when `scale_precision` is `None`).
    pub fn scale_bytes(&self) -> u64 {
        if self.scale_precision.is_some() {
            ScaleState::frozen_bytes(self.n_features)
        } else {
            0
        }
    }

    /// Fixed struct overhead in bytes: a constant, so whether a setting
    /// passes the cap is a function of the settings alone, not of the
    /// compiler's layout or a field added in a later release (review 584
    /// M19-7: `size_of::<Krls>()` moved the verdict, and a state saved at
    /// the cap could fail its own load). A test holds the struct within it.
    pub fn header_bytes(&self) -> u64 {
        KRLS_HEADER_BYTES
    }

    /// State bytes in ALD mode holding `m` atoms (including live solution cache
    /// `theta`, `intercept`, and compensated means when `fit_intercept`).
    pub fn ald_bytes(&self, m: usize) -> u64 {
        let m = m as u64;
        let k = self.n_features as u64;
        let t = self.n_targets as u64;
        let int = u64::from(self.fit_intercept);
        // atoms (m*k) + l_d (m(m+1)/2) + mat (m(m+1)/2) + rhs (m*t) + theta (m*t)
        // + psi_bar & psi_bar_lo (2*m*int) + w_target (t) + y_bar/lo/intercept (3*t*int)
        let floats = m
            .saturating_mul(m.saturating_add(1))
            .saturating_add(m.saturating_mul(k))
            .saturating_add(2u64.saturating_mul(m).saturating_mul(t))
            .saturating_add(2u64.saturating_mul(m).saturating_mul(int))
            .saturating_add(t.saturating_mul(1 + 3 * int));
        self.header_bytes()
            .saturating_add(self.scale_bytes())
            .saturating_add(floats.saturating_mul(8))
    }

    /// State bytes in sliding-window mode holding `w` rows (including packed
    /// Cholesky `L_W`, cached dual `alpha` & `intercept`, and 32-byte `Stamp`
    /// per row under `window_clock`).
    pub fn window_bytes(&self, w: usize) -> u64 {
        let w = w as u64;
        let k = self.n_features as u64;
        let t = self.n_targets as u64;
        let stamp = if self.window_clock.is_some() {
            std::mem::size_of::<Stamp>() as u64
        } else {
            0
        };
        // L_W: 8 * w*(w+1)/2 = 4*w*(w+1)
        // per row: x (8*k) + y (8*t) + alpha (8*t) + weight (8) + stamp
        // per target: w_target (8) + intercept (8)
        let tri_bytes = 4u64.saturating_mul(w).saturating_mul(w.saturating_add(1));
        let per_row = 8u64
            .saturating_mul(k)
            .saturating_add(16u64.saturating_mul(t))
            .saturating_add(8)
            .saturating_add(stamp);
        self.header_bytes()
            .saturating_add(self.scale_bytes())
            .saturating_add(tri_bytes)
            .saturating_add(w.saturating_mul(per_row))
            .saturating_add(16u64.saturating_mul(t))
    }

    /// Maximum state bytes fixed by the settings (peak across warming scale
    /// sketches, where `m == 0`, and post-freeze ALD / `window_rows` state).
    pub fn fixed_bytes(&self) -> u64 {
        let warming = self
            .header_bytes()
            .saturating_add(self.scale_warming_bytes());
        let active = if let Some(w) = self.window_rows {
            self.window_bytes(w)
        } else if self.window_clock.is_some() {
            self.header_bytes().saturating_add(self.scale_bytes())
        } else {
            self.ald_bytes(self.max_atoms_or_default())
        };
        warming.max(active)
    }

    /// Largest `max_atoms` (ALD) or `window_rows` (window) that fits within
    /// `cap`, for actionable refusal messages.
    fn largest_fitting(&self, cap: u64) -> usize {
        if self
            .header_bytes()
            .saturating_add(self.scale_warming_bytes())
            > cap
        {
            return 0;
        }
        let eval = |n: usize| -> u64 {
            if self.window_rows.is_some() {
                self.window_bytes(n)
            } else {
                self.ald_bytes(n)
            }
        };
        if eval(1) > cap {
            return 0;
        }
        let mut lo = 1usize;
        let mut hi = 1usize;
        while hi < 65_536 && eval(hi) <= cap {
            lo = hi;
            hi *= 2;
        }
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if eval(mid) <= cap {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut no = crate::Refusals::new();
        no.take(self.decay.check().map_err(|e| format!("krls: {e}")));
        no.take(crate::model::check_dims(
            "krls",
            self.n_features,
            self.n_targets,
        ));
        no.take(crate::model::check_min_weight("krls", self.min_weight));

        if !(self.ridge.is_finite() && self.ridge > 0.0) {
            no.refuse(format!(
                "krls: ridge must be finite and above 0, but it is {}. Set ridge to a positive \
                 value such as the default 1.0: kernel RLS requires a positive penalty to keep \
                 its system invertible.",
                self.ridge
            ));
        }

        // Kernel-specific parameters.
        match self.kernel {
            KernelKind::Linear => {
                if self.gamma.is_some() {
                    no.refuse(
                        "krls: gamma does not apply to kernel = \"linear\", which takes the plain \
                         inner product x'y. Leave gamma out, or choose \"rbf\", \"laplacian\" or \
                         \"poly\".",
                    );
                }
                if self.scale_precision.is_some() {
                    no.refuse(
                        "krls: scale_precision does not apply to kernel = \"linear\", which takes \
                         the plain inner product x'y. Leave scale_precision out, or choose \
                         \"rbf\", \"laplacian\" or \"poly\".",
                    );
                }
                if self.scale_drift_factor.is_some() {
                    no.refuse(
                        "krls: scale_drift_factor does not apply to kernel = \"linear\", which \
                         takes the plain inner product x'y. Leave scale_drift_factor out, or \
                         choose \"rbf\", \"laplacian\" or \"poly\".",
                    );
                }
                if self.degree.is_some() {
                    no.refuse(
                        "krls: degree only applies to kernel = \"poly\", not \"linear\". Leave \
                         degree out.",
                    );
                }
                if self.coef0.is_some() {
                    no.refuse(
                        "krls: coef0 only applies to kernel = \"poly\", not \"linear\". Leave \
                         coef0 out.",
                    );
                }
            }
            KernelKind::Rbf | KernelKind::Laplacian => {
                if let Some(g) = self.gamma
                    && !(g.is_finite() && g > 0.0)
                {
                    no.refuse(format!(
                        "krls: gamma must be finite and above 0, but it is {g}. Set gamma to a \
                         positive inverse length scale, or leave it out for automatic \
                         per-feature standardization."
                    ));
                }
                if let Some(p) = self.scale_precision {
                    if self.gamma.is_some() {
                        no.refuse(
                            "krls: scale_precision cannot be combined with gamma, because an \
                             explicit gamma fixes an absolute kernel scale. Leave scale_precision \
                             out, or leave gamma out to standardize features automatically.",
                        );
                    }
                    if !(p.is_finite() && p > 0.0) {
                        no.refuse(format!(
                            "krls: scale_precision must be finite and above 0, but it is {p}. Set \
                             scale_precision to a positive target standard error such as the \
                             default 0.25."
                        ));
                    }
                }
                if let Some(f) = self.scale_drift_factor {
                    if self.gamma.is_some() {
                        no.refuse(
                            "krls: scale_drift_factor cannot be combined with gamma, because an \
                             explicit gamma fixes an absolute kernel scale with no frozen feature \
                             scales to monitor. Leave scale_drift_factor out, or leave gamma out.",
                        );
                    } else if self.scale_precision.is_none() {
                        no.refuse(
                            "krls: scale_drift_factor applies only when automatic per-feature \
                             standardization is active. Leave scale_drift_factor out.",
                        );
                    }
                    if f.is_nan() || f <= 1.0 {
                        no.refuse(format!(
                            "krls: scale_drift_factor must be above 1 (or inf to disable), but it \
                             is {f}. Set scale_drift_factor to a variance ratio above 1 such as \
                             the default 4, or inf to disable drift warnings."
                        ));
                    }
                }
                if self.degree.is_some() {
                    no.refuse(format!(
                        "krls: degree only applies to kernel = \"poly\", not {:?}. Leave degree \
                         out.",
                        self.kernel.as_str()
                    ));
                }
                if self.coef0.is_some() {
                    no.refuse(format!(
                        "krls: coef0 only applies to kernel = \"poly\", not {:?}. Leave coef0 out.",
                        self.kernel.as_str()
                    ));
                }
            }
            KernelKind::Poly => {
                if let Some(g) = self.gamma
                    && !(g.is_finite() && g > 0.0)
                {
                    no.refuse(format!(
                        "krls: gamma must be finite and above 0, but it is {g}. Set gamma to a \
                         positive scale, or leave it out for automatic per-feature \
                         standardization."
                    ));
                }
                if let Some(p) = self.scale_precision {
                    if self.gamma.is_some() {
                        no.refuse(
                            "krls: scale_precision cannot be combined with gamma, because an \
                             explicit gamma fixes an absolute kernel scale. Leave scale_precision \
                             out, or leave gamma out to standardize features automatically.",
                        );
                    }
                    if !(p.is_finite() && p > 0.0) {
                        no.refuse(format!(
                            "krls: scale_precision must be finite and above 0, but it is {p}. Set \
                             scale_precision to a positive target standard error such as the \
                             default 0.25."
                        ));
                    }
                }
                if let Some(f) = self.scale_drift_factor {
                    if self.gamma.is_some() {
                        no.refuse(
                            "krls: scale_drift_factor cannot be combined with gamma, because an \
                             explicit gamma fixes an absolute kernel scale with no frozen feature \
                             scales to monitor. Leave scale_drift_factor out, or leave gamma out.",
                        );
                    } else if self.scale_precision.is_none() {
                        no.refuse(
                            "krls: scale_drift_factor applies only when automatic per-feature \
                             standardization is active. Leave scale_drift_factor out.",
                        );
                    }
                    if f.is_nan() || f <= 1.0 {
                        no.refuse(format!(
                            "krls: scale_drift_factor must be above 1 (or inf to disable), but it \
                             is {f}. Set scale_drift_factor to a variance ratio above 1 such as \
                             the default 4, or inf to disable drift warnings."
                        ));
                    }
                }
                if let Some(d) = self.degree
                    && d == 0
                {
                    no.refuse(
                        "krls: degree must be at least 1, but it is 0. Set degree to a positive \
                         integer such as the default 3.",
                    );
                }
                if let Some(c0) = self.coef0
                    && !(c0.is_finite() && c0 >= 0.0)
                {
                    no.refuse(format!(
                        "krls: coef0 must be finite and at least 0, but it is {c0}: a negative \
                         offset breaks positive definiteness of the polynomial kernel. Set coef0 \
                         to 0 or above, such as the default 1.0."
                    ));
                }
            }
        }

        // Window and ALD checks.
        if self.window_rows.is_some() && self.window_clock.is_some() {
            no.refuse(
                "krls: window_rows and window_size are each a window, and only one can decide \
                 which rows are fitted. Give window_rows or window_size, not both.",
            );
        }
        if self.closed != WindowClosed::Right && self.window_clock.is_none() {
            no.refuse(
                "krls: closed = \"both\" names the edge of window_size, which is not given. Give \
                 window_size, or leave closed out.",
            );
        }
        if self.window_rows == Some(0) {
            no.refuse(
                "krls: window_rows must be at least 1, but it is 0. Give the number of rows the \
                 window keeps, or leave it out for ALD mode.",
            );
        }
        if let Some(d) = self.window_clock
            && !(d.is_finite() && d > 0.0)
        {
            no.refuse(format!(
                "krls: window_size must be finite and above 0, but it is {d}. Give the span of \
                 the clock the window keeps, or leave it out for ALD mode."
            ));
        }

        if self.windowed() {
            if self.decay.check().is_ok() && self.decays() {
                no.refuse(
                    "krls: a window forgets by dropping its oldest rows, so it takes no decay, \
                     but half_life (or lam) decays too. Set half_life to inf (or leave it out), \
                     or leave out the window.",
                );
            }
            if self.max_atoms.is_some() {
                no.refuse(
                    "krls: max_atoms does not apply beside a window, which keeps every learned \
                     row inside it as an atom. Leave max_atoms out, or leave out the window.",
                );
            }
            if self.ald_threshold.is_some() {
                no.refuse(
                    "krls: ald_threshold does not apply beside a window, which keeps every \
                     learned row inside it as an atom. Leave ald_threshold out, or leave out the \
                     window.",
                );
            }
        } else {
            if self.max_atoms == Some(0) {
                no.refuse(
                    "krls: max_atoms must be at least 1, but it is 0. Give the maximum number of \
                     dictionary atoms, such as the default 100.",
                );
            }
            if let Some(nu) = self.ald_threshold
                && !(nu.is_finite() && (0.0..1.0).contains(&nu))
            {
                no.refuse(format!(
                    "krls: ald_threshold must be finite, at least 0 and below 1, but it is {nu}. \
                     Set ald_threshold to a small relative tolerance such as the default 1e-3."
                ));
            }
        }

        no.take(check_max_state_bytes("krls", self.max_state_bytes));
        if self.n_features > 0
            && self.n_targets > 0
            && check_max_state_bytes("krls", self.max_state_bytes).is_ok()
        {
            let cap = self.cap();
            let most = self.fixed_bytes();
            if most > cap {
                if self.window_clock.is_some() {
                    no.refuse(format!(
                        "krls: its fixed state holds {most} bytes a group, past {cap_w0}. Raise max_state_bytes.", cap_w0 = crate::cap_words::cap_bare(cap)));
                } else {
                    let param = if self.window_rows.is_some() {
                        "window_rows"
                    } else {
                        "max_atoms"
                    };
                    let fits = self.largest_fitting(cap);
                    if fits > 0 {
                        no.refuse(format!(
                            "krls: a group's state may hold {most} bytes, past {cap_w1}. Lower {param} to at most {fits} (fits in {cap} bytes), or \
                             raise max_state_bytes.", cap_w1 = crate::cap_words::cap_bare(cap)));
                    } else {
                        no.refuse(format!(
                            "krls: a group's state may hold {most} bytes, past {cap_w2}. Raise max_state_bytes, or fit fewer features or targets in \
                             this spec.", cap_w2 = crate::cap_words::cap_bare(cap)));
                    }
                }
            }
        }

        no.finish()
    }
}

/// Internal mode state: ALD dictionary or sliding window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum Mode {
    Ald(AldState),
    Window(WindowState),
}

/// Reusable scratch buffers (never serialized).
#[derive(Debug, Clone, Default)]
struct Scratch {
    ald: AldScratch,
    win: WinScratch,
}

impl PartialEq for Scratch {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Online kernel recursive least squares (module docs state the equations).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Krls {
    cfg: KrlsCfg,
    mode: Mode,
    /// Accumulated weight before the current row's update and decay (`n_eff`).
    w_sum: f64,
    /// Per-target weight of rows the fit learned from (all targets move
    /// together because the kernel design is shared, as in [`crate::Rls`]).
    w_target: Vec<f64>,
    /// Where a clock window keys its rows: the one span clock ([`Place`]),
    /// the row's own stamp on every clock.
    clock: Place,
    /// Bytes past `max_state_bytes` that triggered refusal in `window_clock`.
    over: Option<u64>,
    /// Whether the half-cap warning has already been emitted for this group.
    warned: bool,
    /// Per-feature scale tracker when `cfg.scale_precision` is set (`None` and
    /// omitted from state when `gamma` is explicit, `kernel == Linear`, or in
    /// pre-74 states).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scale: Option<Box<ScaleState>>,
    /// Pending half-cap warning waiting for the caller to drain. Never state.
    #[serde(skip)]
    warning: Option<u64>,
    /// Pending one-time post-freeze scale drift notice waiting for the caller
    /// to drain. Never state (`drift_warned` inside `ScaleState::Frozen` is).
    #[serde(skip)]
    drift_notice: Option<ScaleDriftNotice>,
    #[serde(skip)]
    scratch: Scratch,
    /// A late row's age, held for the next step
    /// ([`OnlineModel::hold_row_age`]).
    #[serde(skip)]
    row_age: crate::own_size::RowAge,
    /// The last row learned started the fit again ([`ald::Learned`]), until
    /// the caller has read it ([`Krls::take_started_again`]). Not part of
    /// the state: a caller reads it on the row's own step.
    #[serde(skip)]
    started_again: bool,
}

impl Krls {
    pub fn new(cfg: KrlsCfg) -> Result<Self, String> {
        cfg.validate()?;
        let n_targets = cfg.n_targets;
        let mode = if cfg.windowed() {
            Mode::Window(WindowState::new(n_targets))
        } else {
            Mode::Ald(AldState::new(&cfg))
        };
        let scale = cfg
            .scale_precision
            .map(|_| Box::new(ScaleState::new(cfg.n_features)));
        Ok(Self {
            cfg,
            mode,
            w_sum: 0.0,
            w_target: vec![0.0; n_targets],
            clock: Place::default(),
            over: None,
            warned: false,
            scale,
            warning: None,
            drift_notice: None,
            scratch: Scratch::default(),
            row_age: Default::default(),
            started_again: false,
        })
    }

    pub fn cfg(&self) -> &KrlsCfg {
        &self.cfg
    }

    /// True when automatic per-feature scales are frozen, or when explicit /
    /// absolute scaling is in use.
    #[inline]
    pub fn scale_frozen(&self) -> bool {
        self.scale.as_deref().is_none_or(ScaleState::is_frozen)
    }

    /// Frozen per-feature inverse standard deviations `1 / s_j` when automatic
    /// standardization is active and frozen (`0.0` for constant features);
    /// `None` while warming or under explicit `gamma`.
    pub fn frozen_inv_scales(&self) -> Option<&[f64]> {
        self.scale.as_deref().and_then(ScaleState::inv_sd)
    }

    /// Frozen per-feature robust centers `q50_j` when automatic standardization
    /// is active and frozen (used to center `kernel = "poly"`); `None` while
    /// warming or under explicit `gamma`.
    pub fn frozen_centers(&self) -> Option<&[f64]> {
        self.scale.as_deref().and_then(ScaleState::center)
    }

    /// Drain the one-time post-freeze scale drift notice raised when an active
    /// feature's post-freeze variance ratio exceeded `scale_drift_factor`.
    pub fn take_scale_drift_notice(&mut self) -> Option<ScaleDriftNotice> {
        self.drift_notice.take()
    }

    #[inline]
    fn kernel_eval(&self) -> KernelEval<'_> {
        self.cfg.kernel_eval_with(
            self.scale.as_deref().and_then(ScaleState::inv_sd),
            self.scale.as_deref().and_then(ScaleState::center),
        )
    }

    /// Accumulated weight before the next row's update (`n_eff`), or window
    /// weight sum under a window.
    pub fn n_eff(&self) -> f64 {
        self.weight_at_handed().unwrap_or(self.w_sum)
    }

    /// The weight a clock window holds at the stamp handed for the next
    /// row, where rows have left it by then: what an accessor read between
    /// the hand and the step reads (hard rule 8). `None` where none has.
    fn weight_at_handed(&self) -> Option<f64> {
        let key = self.clock.handed()?;
        let Mode::Window(w) = &self.mode else {
            return None;
        };
        let expired = w.expired_count(&self.cfg, key);
        if expired == 0 {
            return None;
        }
        let mut aw = w.clone();
        let mut drop_v = Vec::new();
        aw.drop_expired(
            &self.cfg,
            key,
            self.cfg.n_features,
            self.cfg.n_targets,
            &mut drop_v,
        );
        Some(aw.weight_sum())
    }

    /// Per-target weight of rows learned (all equal because the dictionary is
    /// shared across targets).
    pub fn target_weights(&self) -> &[f64] {
        &self.w_target
    }

    /// The mean weight the ridge is sized at, the solve's ridge being
    /// `ridge` times it: under decay the rows' mean weight itself, otherwise
    /// the one the factor was last sized at (module docs, "Weight scale").
    #[cfg(test)]
    pub(crate) fn ridge_unit(&self) -> f64 {
        match &self.mode {
            Mode::Ald(a) if self.cfg.decays() => a.unit,
            Mode::Ald(a) => a.sized,
            Mode::Window(w) => w.sized,
        }
    }

    /// Current number of dictionary atoms (ALD) or rows held (window).
    pub fn n_atoms(&self) -> usize {
        match &self.mode {
            Mode::Ald(a) => a.n_atoms(self.cfg.n_features),
            Mode::Window(w) => w.len(),
        }
    }

    /// True when the dictionary / window is empty so no prediction is defined.
    pub fn not_identified(&self) -> bool {
        self.n_atoms() == 0
    }

    /// Current state size in bytes.
    pub fn bytes(&self) -> u64 {
        if let Some(sc) = self.scale.as_deref()
            && !sc.is_frozen()
        {
            return self.cfg.header_bytes().saturating_add(sc.current_bytes());
        }
        match &self.mode {
            Mode::Ald(a) => self.cfg.ald_bytes(a.n_atoms(self.cfg.n_features)),
            Mode::Window(w) => self.cfg.window_bytes(w.len()),
        }
    }

    fn held_cap(&mut self) -> HeldCap<'_> {
        HeldCap {
            over: &mut self.over,
            warned: &mut self.warned,
            warning: &mut self.warning,
        }
    }

    #[inline]
    fn write_extra(&self, out: &mut Step) {
        out.extra = if self.cfg.emit_n_atoms {
            Some(Extra::Krls {
                n_atoms: self.n_atoms() as f64,
            })
        } else {
            None
        };
    }

    /// Read prediction from current state into `out` (allocates nothing when
    /// scratch is supplied).
    fn read_current_into(&self, x: &[f64], kv: &mut Vec<f64>, z: &mut Vec<f64>, out: &mut Step) {
        let kern = self.kernel_eval();
        let k = self.cfg.n_features;
        let t = self.cfg.n_targets;
        match &self.mode {
            Mode::Ald(a) => {
                let m = a.n_atoms(k);
                kern.eval_slice(&a.atoms, m, k, x, kv);
                if kv.iter().all(|v| v.is_finite()) {
                    ald::forward_solve_lower(&a.l_d, m, kv, z);
                } else {
                    z.clear();
                    z.resize(m, f64::NAN);
                }
                a.predict_from_z(z, &self.w_target, self.cfg.min_weight, t, &mut out.pred);
                if m > 0 && a.unsolved && a.ill {
                    out.withhold(crate::Reason::IllConditioned);
                }
            }
            Mode::Window(w) => {
                w.predict_into(
                    kern,
                    x,
                    &self.w_target,
                    self.cfg.min_weight,
                    k,
                    t,
                    kv,
                    &mut out.pred,
                );
                if w.past {
                    out.withhold(crate::Reason::IllConditioned);
                }
            }
        }
        out.n_eff = self.w_sum;
        // The weights the read gated on: a clock window's at the row's
        // stamp, the rows that have left by then out (hard rule 8).
        out.target_n_eff.clear();
        out.target_n_eff.extend_from_slice(&self.w_target);
        self.write_extra(out);
    }

    /// Read prediction at stamp `key` without mutating `self` (trims expired
    /// clock-window rows on a clone only when at least one row has left).
    fn read_at_key_into(&self, key: Stamp, x: &[f64], out: &mut Step) {
        if let Mode::Window(w) = &self.mode {
            let expired = w.expired_count(&self.cfg, key);
            if expired > 0 {
                #[cfg(test)]
                COPIED_READS.with(|c| c.set(c.get() + 1));
                let mut at = self.clone();
                let kern = at.cfg.kernel_eval_with(
                    at.scale.as_deref().and_then(ScaleState::inv_sd),
                    at.scale.as_deref().and_then(ScaleState::center),
                );
                if let Mode::Window(aw) = &mut at.mode {
                    let mut sc = WinScratch::default();
                    aw.drop_expired(
                        &at.cfg,
                        key,
                        at.cfg.n_features,
                        at.cfg.n_targets,
                        &mut sc.drop_v,
                    );
                    aw.solve(&at.cfg, kern, &mut sc);
                    at.w_sum = aw.weight_sum();
                    at.w_target.fill(at.w_sum);
                    at.read_current_into(x, &mut sc.kv, &mut sc.z, out);
                }
                return;
            }
        }
        let mut kv = Vec::new();
        let mut z = Vec::new();
        self.read_current_into(x, &mut kv, &mut z, out);
    }

    /// [`OnlineModel::predict`] for a row whose exact clock `stamp` is known
    /// (zero-weight rows and `predict` on a bank under `window_size`).
    /// The stamp is the row's own on every clock (the row clock's is the
    /// stream's row number).
    pub fn predict_at(&self, x: &[f64], d_clock: f64, stamp: Stamp) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        if self.cfg.window_clock.is_some() {
            self.read_at_key_into(stamp, x, &mut out);
        } else {
            let mut kv = Vec::new();
            let mut z = Vec::new();
            self.read_current_into(x, &mut kv, &mut z, &mut out);
        }
        out
    }

    /// [`OnlineModel::predict_with_floor`] at an exact `stamp` (for diagnostics
    /// reading predictions below `min_weight` under a `window_size` window).
    pub fn predict_with_floor_at(
        &mut self,
        x: &[f64],
        _y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
        stamp: Stamp,
    ) -> Step {
        let prev = std::mem::replace(&mut self.cfg.min_weight, floor);
        let out = self.predict_at(x, d_clock, stamp);
        self.cfg.min_weight = prev;
        out
    }

    /// Whether the fit started again on a row learned since this was last
    /// read, as [`crate::Rls::take_started_again`].
    pub fn take_started_again(&mut self) -> bool {
        std::mem::take(&mut self.started_again)
    }

    fn has_shape(&self) -> bool {
        let t = self.cfg.n_targets;
        let weights_ok = self.w_sum.is_finite()
            && self.w_sum >= 0.0
            && self.w_target.len() == t
            && self.w_target.iter().all(|w| w.is_finite() && *w >= 0.0);
        if !weights_ok || !self.clock.own().is_finite() {
            return false;
        }
        let scale_ok = match (&self.scale, self.cfg.scale_precision.is_some()) {
            (None, false) => true,
            (Some(sc), true) => {
                sc.has_shape(self.cfg.n_features) && (sc.is_frozen() || self.n_atoms() == 0)
            }
            _ => false,
        };
        if !scale_ok {
            return false;
        }
        let mode_ok = match (&self.mode, self.cfg.windowed()) {
            (Mode::Ald(a), false) => a.has_shape(&self.cfg),
            (Mode::Window(w), true) => w.has_shape(&self.cfg),
            _ => false,
        };
        mode_ok && self.bytes() <= self.cfg.cap()
    }
}

/// The bytes [`KrlsCfg::header_bytes`] counts for the model's own fields
/// and scratch headers: at least `size_of::<Krls>()` on every platform the
/// library builds for, held by a test.
pub const KRLS_HEADER_BYTES: u64 = 1024;

impl OnlineModel for Krls {
    /// The cap a run sets where the settings name none: a number where a
    /// `None` was written.
    fn unsolved_fit_bytes(&self) -> u64 {
        if self.cfg.max_state_bytes.is_none() {
            8
        } else {
            0
        }
    }

    /// The dictionary or the window as it stands.
    fn grown_bytes(&self) -> Option<u64> {
        Some(self.bytes())
    }

    /// The nulls the read names ([`crate::OnlineModel::name_nulls`]): a fit its rows do not identify at the row, where the read named no condition of its own (`ill_conditioned`, a system past the limit at which a solve keeps a digit).
    #[inline]
    fn name_nulls(&self, out: &mut crate::Step) {
        out.withhold_nan(crate::Reason::NotIdentified);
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
        let k = self.cfg.n_features;
        let t_cnt = self.cfg.n_targets;

        // Zero-weight row (or subnormal weight below normal resolution):
        // counts in no clock and learns nothing. Directly handed to ALD with
        // decay, decays weights and accumulators without 0/0 or NaN.
        if weight < f64::MIN_POSITIVE {
            if self.cfg.window_clock.is_some() {
                // Read at the row's place, and the place moves to it; the
                // window keeps nothing of the row.
                let key = self.clock.peek(d_clock);
                self.read_at_key_into(key, x, out);
                self.clock.step(d_clock);
                return;
            }
            let mut scratch = std::mem::take(&mut self.scratch);
            self.read_current_into(x, &mut scratch.ald.kv, &mut scratch.ald.z, out);
            if let Mode::Ald(a) = &mut self.mode
                && self.cfg.decays()
            {
                let lam = self.cfg.decay.factor(d_clock);
                self.w_sum *= lam;
                for wt in &mut self.w_target {
                    *wt *= lam;
                }
                a.decay_only(&self.cfg, lam);
            }
            self.scratch = scratch;
            return;
        }

        let learns = y.iter().take(t_cnt).all(Option::is_some);

        match &self.mode {
            Mode::Ald(_) => {
                let mut lam = self.cfg.decay.factor(d_clock);
                let mut scratch = std::mem::take(&mut self.scratch);

                // Predict before update (populates `scratch.ald.z = L_D^{-1} kv`
                // so `learn` reuses it with zero duplicate work!).
                self.read_current_into(x, &mut scratch.ald.kv, &mut scratch.ald.z, out);

                let mut w_old_learned = match &self.mode {
                    Mode::Ald(a) => a
                        .w_learned
                        .unwrap_or_else(|| self.w_target.first().copied().unwrap_or(0.0)),
                    _ => 0.0,
                };
                // A history the decay took to 0, or under the rounding of
                // the row it meets, is forgotten (`gaps::decay_into`'s
                // rule), the dictionary with the sums: the atoms are part of
                // what the rows taught, so a model past such a gap is the
                // model a fresh one is on the same rows (review 584 M19-5).
                // A row of no weight learns nothing and keeps the decay, as
                // there: the next row with weight forgets the history, the
                // same row whether the gap's decay underflowed or not. A
                // history the decay took to exactly 0 still has its atoms.
                if learns
                    && weight > 0.0
                    && self.cfg.decays()
                    && self.n_atoms() > 0
                    && lam * w_old_learned <= weight * f64::MIN_POSITIVE
                {
                    self.mode = Mode::Ald(AldState::new(&self.cfg));
                    self.w_target.iter_mut().for_each(|w| *w = 0.0);
                    self.w_sum = 0.0;
                    w_old_learned = 0.0;
                    // The row is the first of a fresh history: no decay, and
                    // no coordinates on the dictionary the read found.
                    lam = 1.0;
                    scratch.ald.kv.clear();
                    scratch.ald.z.clear();
                }
                self.w_sum = lam * self.w_sum + weight;
                if let Some(sc) = self.scale.as_deref_mut() {
                    if !sc.is_frozen() {
                        let precision = self.cfg.scale_precision.unwrap_or(DEFAULT_SCALE_PRECISION);
                        if !sc.observe_and_maybe_freeze(x, weight, precision) {
                            // Hard rule 8: `w_target` counts every positive-weight
                            // row carrying all targets even while automatic scale
                            // calibration withholds atom admission (`not_identified`,
                            // never `below_min_weight` past the floor).
                            crate::model::age_target_weights(
                                &mut self.w_target,
                                |_| learns,
                                lam,
                                if learns { weight } else { 0.0 },
                            );
                            self.scratch = scratch;
                            return;
                        }
                        // Decouple ALD's post-freeze compensated mean weight from
                        // pre-freeze `self.w_target` so the first admitted atom
                        // starts cleanly at weight 0.
                        if let Mode::Ald(a) = &mut self.mode {
                            a.w_learned = Some(0.0);
                        }
                        w_old_learned = 0.0;
                    } else if let Some(notice) =
                        sc.observe_post_freeze(x, weight, self.cfg.scale_drift_factor_or_default())
                    {
                        self.drift_notice = Some(notice);
                    }
                }
                let kern = self.cfg.kernel_eval_with(
                    self.scale.as_deref().and_then(ScaleState::inv_sd),
                    self.scale.as_deref().and_then(ScaleState::center),
                );
                if learns {
                    let mut learned = if let Mode::Ald(a) = &mut self.mode {
                        a.learn(
                            &self.cfg,
                            kern,
                            x,
                            y,
                            weight,
                            late,
                            lam,
                            w_old_learned,
                            &mut scratch.ald,
                        )
                    } else {
                        unreachable!()
                    };
                    if learned == Learned::StartAgain {
                        // A new model with this row its first, but for the
                        // scale the kernel reads the features by: that is
                        // measured on the features alone, and holds no digit
                        // of the factor.
                        let mut fresh = AldState::new(&self.cfg);
                        scratch.ald.kv.clear();
                        scratch.ald.z.clear();
                        lam = 1.0;
                        learned = fresh.learn(
                            &self.cfg,
                            kern,
                            x,
                            y,
                            weight,
                            late,
                            lam,
                            0.0,
                            &mut scratch.ald,
                        );
                        self.mode = Mode::Ald(fresh);
                        self.w_target.fill(0.0);
                        self.w_sum = weight;
                        self.started_again = true;
                    }
                    if learned == Learned::Yes {
                        if let Mode::Ald(a) = &mut self.mode
                            && let Some(wl) = a.w_learned.as_mut()
                        {
                            *wl = lam * *wl + weight;
                        }
                        crate::model::age_target_weights(&mut self.w_target, |_| true, lam, weight);
                    } else {
                        // Overflow guard tripped: decay cleanly without poisoning state.
                        if let Mode::Ald(a) = &mut self.mode
                            && let Some(wl) = a.w_learned.as_mut()
                        {
                            *wl *= lam;
                        }
                        crate::model::age_target_weights(&mut self.w_target, |_| false, lam, 0.0);
                        if let Mode::Ald(a) = &mut self.mode {
                            a.decay_only(&self.cfg, lam);
                        }
                    }
                } else {
                    if let Mode::Ald(a) = &mut self.mode
                        && let Some(wl) = a.w_learned.as_mut()
                    {
                        *wl *= lam;
                    }
                    crate::model::age_target_weights(&mut self.w_target, |_| false, lam, 0.0);
                    if let Mode::Ald(a) = &mut self.mode {
                        a.decay_only(&self.cfg, lam);
                    }
                }
                self.scratch = scratch;
            }
            Mode::Window(w_ro) => {
                let key = self.clock.peek(d_clock);
                let cap = self.cfg.cap();
                if !self.scale_frozen() {
                    let precision = self.cfg.scale_precision.unwrap_or(DEFAULT_SCALE_PRECISION);
                    let bytes_one = self.cfg.window_bytes(1);
                    let over_on_freeze = learns
                        && self.cfg.window_clock.is_some()
                        && bytes_one > cap
                        && matches!(
                            self.scale.as_deref(),
                            Some(ScaleState::Warming(m)) if m.would_freeze_after(x, weight, precision)
                        );
                    if self.over.is_some() || over_on_freeze {
                        self.clock.discard_next();
                        self.read_at_key_into(key, x, out);
                        if self.over.is_none() {
                            let _ = self.held_cap().admit(bytes_one, cap);
                        }
                        return;
                    }
                    if self.cfg.window_clock.is_some() {
                        self.clock.step(d_clock);
                    }
                    let mut scratch = std::mem::take(&mut self.scratch);
                    self.read_current_into(x, &mut scratch.win.kv, &mut scratch.win.z, out);
                    let froze = self
                        .scale
                        .as_deref_mut()
                        .is_some_and(|sc| sc.observe_and_maybe_freeze(x, weight, precision));
                    if froze && learns {
                        let kern = self.cfg.kernel_eval_with(
                            self.scale.as_deref().and_then(ScaleState::inv_sd),
                            self.scale.as_deref().and_then(ScaleState::center),
                        );
                        if kern.eval_self(x).is_finite() && (self.cfg.ridge / weight).is_finite() {
                            let mut pushed = false;
                            if let Mode::Window(w) = &mut self.mode {
                                let st = self.cfg.window_clock.map(|_| key);
                                pushed =
                                    w.push_row(&self.cfg, kern, x, y, weight, st, &mut scratch.win);
                                w.solve(&self.cfg, kern, &mut scratch.win);
                                self.w_sum = w.weight_sum();
                                self.w_target.fill(self.w_sum);
                            }
                            if pushed && self.cfg.window_clock.is_some() {
                                let now_bytes = self.bytes();
                                self.held_cap().note(now_bytes, cap);
                            }
                        }
                    }
                    self.scratch = scratch;
                    return;
                }

                let expired = w_ro.expired_count(&self.cfg, key);
                let post_len = w_ro.len() - expired + usize::from(learns);
                let bytes_after = self.cfg.window_bytes(post_len);

                // Atomic HeldCap check BEFORE any mutation of clock, ring, or Cholesky.
                if self.over.is_some()
                    || (learns && self.cfg.window_clock.is_some() && bytes_after > cap)
                {
                    self.clock.discard_next();
                    self.read_at_key_into(key, x, out);
                    if self.over.is_none() {
                        let _ = self.held_cap().admit(bytes_after, cap);
                    }
                    return;
                }

                // Happy path: mutate in place without cloning.
                if self.cfg.window_clock.is_some() {
                    self.clock.step(d_clock);
                }
                let mut scratch = std::mem::take(&mut self.scratch);
                let kern = self.cfg.kernel_eval_with(
                    self.scale.as_deref().and_then(ScaleState::inv_sd),
                    self.scale.as_deref().and_then(ScaleState::center),
                );
                if expired > 0
                    && let Mode::Window(w) = &mut self.mode
                {
                    #[cfg(test)]
                    TRIMMED_STEPS.with(|c| c.set(c.get() + 1));
                    w.drop_expired(&self.cfg, key, k, t_cnt, &mut scratch.win.drop_v);
                    w.solve(&self.cfg, kern, &mut scratch.win);
                    self.w_sum = w.weight_sum();
                    self.w_target.fill(self.w_sum);
                }

                // Out-of-sample prediction before learning this row.
                self.read_current_into(x, &mut scratch.win.kv, &mut scratch.win.z, out);

                if let Some(sc) = self.scale.as_deref_mut()
                    && let Some(notice) =
                        sc.observe_post_freeze(x, weight, self.cfg.scale_drift_factor_or_default())
                {
                    self.drift_notice = Some(notice);
                }
                let kern = self.cfg.kernel_eval_with(
                    self.scale.as_deref().and_then(ScaleState::inv_sd),
                    self.scale.as_deref().and_then(ScaleState::center),
                );

                if learns && kern.eval_self(x).is_finite() && (self.cfg.ridge / weight).is_finite()
                {
                    let mut pushed = false;
                    if let Mode::Window(w) = &mut self.mode {
                        if self
                            .cfg
                            .window_rows
                            .is_some_and(|cap_rows| w.len() >= cap_rows)
                        {
                            w.drop_oldest(k, t_cnt, &mut scratch.win.drop_v);
                        }
                        let st = self.cfg.window_clock.map(|_| key);
                        pushed = w.push_row(&self.cfg, kern, x, y, weight, st, &mut scratch.win);
                        w.solve(&self.cfg, kern, &mut scratch.win);
                        self.w_sum = w.weight_sum();
                        self.w_target.fill(self.w_sum);
                    }
                    if pushed && self.cfg.window_clock.is_some() {
                        let now_bytes = self.bytes();
                        self.held_cap().note(now_bytes, cap);
                    }
                }
                self.scratch = scratch;
            }
        }
    }

    fn predict(&self, x: &[f64], d_clock: f64) -> Step {
        if let Some(refused) = crate::model::refused_predict(self, x, d_clock) {
            return refused;
        }
        let mut out = Step::default();
        if self.cfg.window_clock.is_some() {
            let key = self.clock.peek(d_clock);
            self.read_at_key_into(key, x, &mut out);
        } else {
            let mut kv = Vec::new();
            let mut z = Vec::new();
            self.read_current_into(x, &mut kv, &mut z, &mut out);
        }
        out
    }

    fn predict_with_floor(
        &mut self,
        x: &[f64],
        y: &[Option<f64>],
        d_clock: f64,
        floor: f64,
    ) -> Step {
        let prev = std::mem::replace(&mut self.cfg.min_weight, floor);
        let out = OnlineModel::predict_with(self, x, y, d_clock);
        self.cfg.min_weight = prev;
        out
    }

    /// A clock window keys its rows by the stamp handed, on every clock.
    fn stamp_next(&mut self, stamp: Stamp) {
        if self.cfg.window_clock.is_some() {
            self.clock.hand(stamp);
        }
    }

    fn take_state_warning(&mut self) -> Option<(u64, u64)> {
        self.warning.take().map(|bytes| (bytes, self.cfg.cap()))
    }

    fn state_over_cap(&self) -> Option<(u64, u64)> {
        self.over.map(|bytes| (bytes, self.cfg.cap()))
    }

    fn state_warned(&self) -> bool {
        self.warned
    }

    fn mark_state_warned(&mut self) {
        self.warned = true;
    }

    fn set_state_cap(&mut self, cap: Option<u64>) {
        self.cfg.max_state_bytes = cap;
    }

    fn held_state(&self) -> Option<(u64, u64)> {
        self.cfg
            .window_clock
            .is_some()
            .then(|| (self.bytes(), self.cfg.cap()))
    }

    fn state_row_bytes(&self) -> Option<u64> {
        match &self.mode {
            Mode::Window(w) if self.cfg.window_clock.is_some() => Some(
                self.cfg
                    .window_bytes(w.len() + 1)
                    .saturating_sub(self.cfg.window_bytes(w.len())),
            ),
            _ => None,
        }
    }

    fn state_clock_span(&self) -> Option<crate::ClockSpanBound> {
        matches!(self.mode, Mode::Window(_))
            .then_some(self.cfg.window_clock)
            .flatten()
            .map(|span| crate::ClockSpanBound {
                span,
                span_ns: None,
                inclusive: self.cfg.closed == WindowClosed::Both,
                clears_on_gap: false,
            })
    }

    fn target_n_eff_into(&self, out: &mut Vec<f64>) -> bool {
        out.clear();
        match self.weight_at_handed() {
            Some(w) => out.resize(self.cfg.n_targets, w),
            None => out.extend_from_slice(&self.w_target),
        }
        true
    }

    fn state(&self) -> State {
        State::new(ModelState::Krls(Box::new(self.clone())))
    }

    fn restore(s: &State) -> Result<Self, StateError> {
        check_schema(s)?;
        match &s.model {
            ModelState::Krls(m) => {
                let mut m = (**m).clone();
                crate::model::check_cfg("krls", m.cfg.validate())?;
                if let Some(sc) = m.scale.as_deref_mut() {
                    sc.cut_loaded();
                }
                if !m.has_shape() {
                    return Err(crate::model::damaged(
                        "krls",
                        "its running sums have the wrong shape",
                    ));
                }
                let kern = m.cfg.kernel_eval_with(
                    m.scale.as_deref().and_then(ScaleState::inv_sd),
                    m.scale.as_deref().and_then(ScaleState::center),
                );
                match &mut m.mode {
                    Mode::Ald(a) => {
                        let n = a.n_atoms(m.cfg.n_features);
                        let mut buf = Vec::with_capacity(tri_len(n));
                        let mut tmp = Vec::with_capacity(n);
                        a.solve(&m.cfg, &mut buf, &mut tmp);
                    }
                    Mode::Window(w) => {
                        if s.schema_version < 76 {
                            for &st in &w.stamp {
                                m.clock.lift_last(st);
                            }
                        }
                        let mut sc = WinScratch::default();
                        w.solve(&m.cfg, kern, &mut sc);
                    }
                }
                Ok(m)
            }
            other => Err(StateError::WrongModel {
                expected: "krls",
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
#[path = "krls/late_row_tests.rs"]
mod late_row_tests;
#[cfg(test)]
#[path = "krls/mutant_tests.rs"]
mod mutant_tests;

#[cfg(test)]
#[path = "krls/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "krls/ridge_tests.rs"]
mod ridge_tests;

#[cfg(test)]
#[path = "krls/limit_tests.rs"]
mod limit_tests;

#[cfg(test)]
#[path = "krls/ab_tests.rs"]
mod ab_tests;

#[cfg(test)]
#[path = "krls/resize_tests.rs"]
mod resize_tests;
