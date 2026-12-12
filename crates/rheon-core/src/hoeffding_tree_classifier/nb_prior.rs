//! Two-part (spike-and-slab) Bernoulli prior for the hurdle naive Bayes leaf of
//! [`super::HoeffdingTreeClassifier`].
//!
//! On a feature where a leaf has seen both exact zeros and nonzero values, the
//! default hurdle leaf estimates class `c`'s nonzero firing rate with Laplace's
//! Beta(1, 1) rule (`(n_+ + d) / (n + 2 d)`). On unbalanced streams carrying
//! many sparse noise columns, Laplace smoothing pulls a rare class's rate
//! toward `1/2` faster than the majority class's, inflating the rare class's
//! negative log-likelihood linearly in the number of noise columns.
//!
//! [`NbPrior::TwoPart`] instead places a two-part (spike-and-slab) prior on
//! class `c`'s firing rate `theta_c`:
//!
//! - `H_0` (spike): `theta_c = q_hat`, the leaf's pooled nonzero firing rate
//!   `q_hat = (N_+ + d_leaf) / (W + 2 d_leaf)` where `W = sum_c n_c`,
//!   `N_+ = sum_c n_{+,c}`, and `d_leaf = W_2 / W` is the leaf's mean row
//!   weight.
//! - `H_1` (slab): `theta_c ~ Beta(1, 1)` independently of the pool.
//!
//! With prior odds `omega = P(H_0) / P(H_1) > 0` (`nb_prior_odds`, default
//! `1.0`) and class `c`'s effective counts in rows of its mean weight
//! `d_c = W_{2,c} / n_c` (`k_+ = n_{+,c} / d_c`, `k_0 = (n_c - n_{+,c}) / d_c`,
//! equal to raw counts at unit weights and invariant under constant weight
//! rescaling), the marginal likelihoods and posterior predictive rate are:
//!
//! ```text
//! ln m_0 = k_+ ln q_hat + k_0 ln(1 - q_hat)
//! ln m_1 = ln B(k_+ + 1, k_0 + 1)
//! eta    = ln(omega) + ln m_0 - ln m_1
//! w_0    = P(H_0 | data) = 1 / (1 + exp(-eta)),    w_1 = 1 - w_0
//! p      = w_0 * q_hat + w_1 * (n_+ + d_c) / (n_c + 2 d_c)
//! 1 - p  = w_0 * (1 - q_hat) + w_1 * (n_0 + d_c) / (n_c + 2 d_c)
//! ```
//!
//! **Math library.** All transcendentals (`exp`, `log`, `log1p`, plus
//! [`crate::special::ln_beta`]) route through pure-Rust `libm` so discrete
//! class predictions, adaptive Brier mixtures, and saved states remain
//! bit-identical across macOS, Linux, and Windows.

use serde::{Deserialize, Serialize};

/// Default prior odds `P(H_0) / P(H_1)` for [`NbPrior::TwoPart`].
pub const DEFAULT_NB_PRIOR_ODDS: f64 = 1.0;

/// Bernoulli prior on a mixed (zero-inflated) feature's nonzero firing rate in
/// the hurdle naive Bayes leaf of [`super::HoeffdingTreeClassifier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NbPrior {
    /// Laplace smoothing (`m = 2`, centered at `1/2`, matching
    /// `BernoulliNB(alpha=1)` at unit weights). Default.
    #[default]
    Laplace,
    /// Two-part (spike-and-slab) prior mixing the leaf's pooled nonzero rate
    /// (`H_0`) against a class-specific `Beta(1, 1)` rate (`H_1`) by their
    /// marginal likelihood ratio and `nb_prior_odds`.
    TwoPart,
}

impl NbPrior {
    pub fn name(self) -> &'static str {
        match self {
            NbPrior::Laplace => "laplace",
            NbPrior::TwoPart => "two_part",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "laplace" => Ok(NbPrior::Laplace),
            "two_part" => Ok(NbPrior::TwoPart),
            other => Err(format!(
                "nb_prior must be \"laplace\" or \"two_part\", but it is {other:?}. Use one of \
                 those words."
            )),
        }
    }
}

/// Exact `ln B(k_pos + 1, k_zero + 1)` for `k_pos >= 0, k_zero >= 0`.
///
/// Uses the exact identity `ln B(1, b) = -ln(b) = -log1p(b - 1)` whenever
/// either count is zero (avoiding both special-function overhead and large-count
/// cancellation on sparse features), and delegates to the cancellation-free
/// `libm`-backed [`crate::special::ln_beta`] otherwise.
#[inline]
pub(crate) fn log_beta_unit_slab(k_pos: f64, k_zero: f64) -> f64 {
    if k_pos == 0.0 && k_zero == 0.0 {
        0.0
    } else if k_pos == 0.0 {
        -libm::log1p(k_zero)
    } else if k_zero == 0.0 {
        -libm::log1p(k_pos)
    } else {
        crate::special::ln_beta(k_pos + 1.0, k_zero + 1.0)
    }
}

/// Overflow-safe logistic weights `(P(H_0 | data), P(H_1 | data))` from
/// `eta = ln(prior_odds) + ln m_0 - ln m_1`.
#[inline]
pub(crate) fn posterior_weights(eta: f64) -> (f64, f64) {
    if eta.is_nan() {
        return (0.0, 1.0);
    }
    if eta >= 0.0 {
        let t = libm::exp(-eta);
        let denom = 1.0 + t;
        (1.0 / denom, t / denom)
    } else {
        let t = libm::exp(eta);
        let denom = 1.0 + t;
        (t / denom, 1.0 / denom)
    }
}

/// Leaf-level pooled quantities shared across all classes on one mixed feature
/// under [`NbPrior::TwoPart`], computed once per mixed feature per row.
#[derive(Debug, Clone, Copy)]
pub(super) struct TwoPartPool {
    qhat: f64,
    one_minus_qhat: f64,
    ln_qhat: f64,
    ln_one_minus_qhat: f64,
    ln_prior_odds: f64,
}

impl TwoPartPool {
    /// Build pooled quantities from the leaf's total weight `w_total`, total
    /// nonzero weight `w_nz`, leaf mean row weight `d_leaf`, and positive
    /// finite `prior_odds`.
    #[inline]
    pub(super) fn new(w_total: f64, w_nz: f64, d_leaf: f64, prior_odds: f64) -> Self {
        let (qhat, one_minus_qhat) = if w_total > 0.0 && d_leaf > 0.0 && d_leaf.is_finite() {
            let w_zero = (w_total - w_nz).max(0.0);
            let den = w_total + 2.0 * d_leaf;
            if den.is_finite() && den > 0.0 {
                let q = (w_nz + d_leaf) / den;
                let omq = (w_zero + d_leaf) / den;
                if q > 0.0 && omq > 0.0 && q.is_finite() && omq.is_finite() {
                    (q, omq)
                } else {
                    (0.5, 0.5)
                }
            } else {
                (0.5, 0.5)
            }
        } else {
            (0.5, 0.5)
        };
        Self {
            qhat,
            one_minus_qhat,
            ln_qhat: libm::log(qhat),
            ln_one_minus_qhat: libm::log(one_minus_qhat),
            ln_prior_odds: if prior_odds == 1.0 {
                0.0
            } else {
                libm::log(prior_odds)
            },
        }
    }

    /// Posterior predictive `(P(x != 0 | c), P(x == 0 | c))` for class `c` with
    /// observed weight `n`, nonzero weight `n_nz`, and mean row weight `d`.
    #[inline]
    pub(super) fn predictive(&self, n: f64, n_nz: f64, d: f64) -> (f64, f64) {
        let n_zero = (n - n_nz).max(0.0);
        // Slab (H_1) predictive probabilities: identical to Laplace(m = 2).
        let (p1, q1) = if d > 0.0 && d.is_finite() {
            let den = n + 2.0 * d;
            if den.is_finite() && den > 0.0 {
                ((n_nz + d) / den, (n_zero + d) / den)
            } else {
                (0.5, 0.5)
            }
        } else if n > 0.0 {
            let p = n_nz / n;
            (p, (1.0 - p).max(0.0))
        } else {
            (0.5, 0.5)
        };
        let (k_pos, k_zero) = if n > 0.0 {
            if !(d > 0.0 && d.is_finite()) {
                return (p1, q1);
            }
            let kp = n_nz / d;
            let kz = n_zero / d;
            if !(kp.is_finite() && kz.is_finite() && (kp + kz + 2.0).is_finite()) {
                return (p1, q1);
            }
            (kp, kz)
        } else {
            (0.0, 0.0)
        };
        let mut ln_m0 = 0.0;
        if k_pos > 0.0 {
            ln_m0 += k_pos * self.ln_qhat;
        }
        if k_zero > 0.0 {
            ln_m0 += k_zero * self.ln_one_minus_qhat;
        }
        let ln_m1 = log_beta_unit_slab(k_pos, k_zero);
        let diff = ln_m0 - ln_m1;
        if !diff.is_finite() {
            // If ln_m0 and ln_m1 both underflowed past f64 range, defer to slab.
            return (p1, q1);
        }
        let eta = self.ln_prior_odds + diff;
        let (w0, w1) = posterior_weights(eta);
        let p = w0 * self.qhat + w1 * p1;
        let one_minus_p = w0 * self.one_minus_qhat + w1 * q1;
        (p, one_minus_p)
    }
}
