//! The test a start of [`super::DynamicFactor`] passes: whether a fit
//! predicts the rows after it, which it has not seen, better than each
//! series' own mean and variance do.
//!
//! A likelihood-ratio test on the rows of the fit has a chi-square law only
//! as the rows grow, and a start is first tried on about as many rows as it
//! has parameters: at 8 series and 2 factors such a test accepted 11% of
//! streams of independent series at a promised 0.1%. So each fit is put on
//! trial: it runs on the rows after it as a started model does, unreported,
//! and every row is scored before it is learned.
//!
//! # The evidence
//!
//! With `q_t` the fit's one-step density of row `t` (the filter's), `p_t`
//! the null's below, `w_t` the row's weight and `ω_s` the weights of the
//! rows before it, decayed to it:
//!
//! ```text
//! R ← R (q_t / p_t)^min(1, w_t Σω / Σω²)      a row scored
//! R ← R + 1 / (j (j + 1))                     the j-th fit put on trial, from R = 0
//! the model starts where R ≥ 1 / 0.001
//! ```
//!
//! `R` is `Σ_j π_j E_j`, `π_j = 1 / (j (j + 1))`, `E_j` the product of the
//! ratios since the `j`-th fit: a later fit goes on with what the earlier
//! ones showed, and an early one that predicted badly costs later ones
//! nothing. Where each ratio's conditional mean is at most 1 under the null,
//! `R` with the shares not yet given out is a non-negative supermartingale
//! from `Σ π_j = 1`, and by Ville's inequality it ever reaches `1 / α` with
//! chance at most `α`: over every row and every fit, however long the start
//! waits. The power is at most 1, so it keeps the mean at most 1 (Jensen).
//! `Σω² / Σω` is the earlier rows' mean weight, each counted at its weight,
//! so the power does not see the weights' scale, a row that counts for little
//! shows little, and a heavy row holds the ones after it down only until the
//! decay has taken it. It is known before the row's values are, and equal
//! weights score every row whole under any decay.
//!
//! # The null
//!
//! ```text
//! p_t = max(Π_i t(y_i; c_i, m_i, S_i),  Π_i t(y_i; K_i, ȳ_i, K_i M_i / V_i))
//! t(y; k, m, S): (y − m) / √(S (1 + 1/k) / (k − 1)) is Student's t on k − 1
//! ```
//!
//! (without an intercept `m = 0`, and `k` replaces `k − 1` and `1` replaces
//! `1 + 1/k`) over the series the row observes.
//!
//! The first is what a normal series of unknown mean and variance predicts
//! from its own `c_i` rows, their mean `m_i` and their sum of squares `S_i`,
//! each row counted once. For independent rows of independent normal series
//! it is exact at every row count: the t-statistics are independent of each
//! other and of every earlier one, whatever the means and variances, and the
//! ratio is a function of them, since a series' level and unit move the two
//! densities alike. So the ratio's mean given the
//! statistics before it is 1, for any weights, decay and pattern of missing
//! values that do not themselves depend on the series' values.
//!
//! The second is the same prediction from the decayed weighted sums the fit
//! itself keeps (`V_i`, `ȳ_i`, `M_i` of [`super::em`]), at Kish's count
//! `K_i`: the fit's own model with no factors. On equal weights without a
//! decay it is the first. The larger denominator only lowers the ratio, so
//! the level stands, and it keeps the test from taking for a factor what the
//! weights or the decay say of each series alone. On independent series
//! whose variance is one over the weight, or a twentieth of whose rows are
//! wild and weigh a thousandth, the first alone accepted 400 streams of 400
//! and the two together none; on independent levels that wander under a
//! half-life of 100 rows, 200 of 200 and 5.
//!
//! # Where the level is not held
//!
//! The level is a theorem for normal rows. For other independent rows of
//! finite variance the ratio's logarithm has a mean under 0 at any fixed
//! parameters once the null's means and variances have settled, but no bound
//! covers its early rise, and series of rare large outliers do start more
//! often: between two outliers the null's variances are too wide, and `R`
//! rises. With 2% of the values at 20 standard deviations 2.8% of streams
//! (11 of 400) started within 1,000 rows, with 1% at 10 it was 0.5%, and of
//! values of 1 or -1 alone 0.67% within 160 rows. Student's t on 3 degrees
//! of freedom kept to the level.
//!
//! Rows that depend on each other are outside the null, and what a start
//! shows is no more than its first sentence: series that are each an
//! autoregression of their own, or that share one volatility, are evidence
//! against it with no factor among them, and the model starts. Eight
//! independent autoregressions of coefficient 0.9 started it on 150 streams
//! of 150, the median at row 41.
//!
//! The logarithms and gammas are the pure-Rust `libm` crate's: whether a
//! start is accepted is a discrete outcome of a comparison at the rounding.

use serde::{Deserialize, Serialize};

use super::em::Stats;
use super::filter::Shape;
use super::lin;

/// The chance that a stream of independent normal series is ever accepted.
pub const START_LEVEL: f64 = 0.001;

/// The evidence and the sums of the exact null.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Trial {
    /// The fits put on trial, `j`. Past 0 one is on trial, and the model's
    /// parameters, filter and statistics are its own.
    pub fits: u32,
    /// `R`.
    pub evidence: f64,
    /// `c_i`: the learned rows that observed each series.
    pub count: Vec<f64>,
    /// `m_i`: their mean, 0 without an intercept.
    pub mean: Vec<f64>,
    /// `S_i`: their sum of squares about it.
    pub ss: Vec<f64>,
}

/// The numbers a [`Trial`] holds for `n` series.
pub fn numbers(n: u64) -> u64 {
    3 * n + 1
}

/// The log-density at `d` from the mean of a normal series' next value given
/// `k` rows of sum of squares `ss` about their mean, `own` 1, or about 0,
/// `own` 0.
pub fn ln_student(d: f64, k: f64, ss: f64, own: f64) -> f64 {
    let (nu, scale) = (k - own, ss * (1.0 + own / k));
    libm::lgamma(0.5 * (nu + 1.0))
        - libm::lgamma(0.5 * nu)
        - 0.5 * libm::log(std::f64::consts::PI * scale)
        - 0.5 * (nu + 1.0) * libm::log1p(d * d / scale)
}

impl Trial {
    pub fn new(s: &Shape) -> Self {
        Self {
            fits: 0,
            evidence: 0.0,
            count: vec![0.0; s.n],
            mean: vec![0.0; s.n],
            ss: vec![0.0; s.n],
        }
    }

    pub fn shaped(&self, s: &Shape) -> bool {
        [&self.count, &self.mean, &self.ss]
            .iter()
            .all(|v| v.len() == s.n)
    }

    /// Put the next fit on trial.
    pub fn begin(&mut self) {
        self.fits += 1;
        self.evidence += crate::special::spent_level(1.0, self.fits);
    }

    /// Whether a fit is on trial.
    pub fn running(&self) -> bool {
        self.fits > 0
    }

    /// Whether the rows scored have shown the fits' predictions to beat the
    /// series' own means and variances.
    pub fn shown(&self) -> bool {
        self.evidence >= 1.0 / START_LEVEL
    }

    /// `ln p_t` of the row `y` (NaN where not observed), before it is
    /// learned, over the series of a variance in `s2`: those the fit's
    /// density is of.
    pub fn ln_null(&self, s: &Shape, fit: &Stats, s2: &[f64], y: &[f64]) -> f64 {
        let own = if s.intercept { 1.0 } else { 0.0 };
        let (mut exact, mut alike) = (0.0, 0.0);
        for (i, &yi) in y.iter().enumerate() {
            if yi.is_nan() || !lin::gt(s2[i], 0.0) {
                continue;
            }
            exact += ln_student(yi - self.mean[i], self.count[i], self.ss[i], own);
            let v = fit.vi[i];
            let kish = v * v / fit.sqi[i];
            alike += ln_student(yi - fit.ybar[i], kish, kish * fit.myy[i] / v, own);
        }
        // Sums a decay has taken to nothing give no number, and `max` passes
        // it over.
        exact.max(alike)
    }

    /// Score a row at `power` ([`super::start::Start::power`]) whose
    /// log-density is `ln_q` under the fit and `ln_p` under the null.
    pub fn score(&mut self, power: f64, ln_q: f64, ln_p: f64) {
        let ratio = libm::exp(power * (ln_q - ln_p));
        // A value so wild that neither density is a number is no evidence.
        self.evidence = (self.evidence * ratio).max(0.0);
    }

    /// Learn the row: each series' sums (West's update).
    pub fn learn(&mut self, s: &Shape, y: &[f64]) {
        for (i, &yi) in y.iter().enumerate() {
            if yi.is_nan() {
                continue;
            }
            let (before, d) = (self.count[i], yi - self.mean[i]);
            self.count[i] = before + 1.0;
            if s.intercept {
                self.mean[i] += d / self.count[i];
                self.ss[i] += d * d * (before / self.count[i]);
            } else {
                self.ss[i] += d * d;
            }
        }
    }
}
