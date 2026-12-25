//! A decay of the evidence (`half_life` or `lam`): the weight a series
//! divides by decayed, its start's rows held at forward weights, the running
//! identification gate, and the return to the start where the weight held
//! no longer determines the fit.
//!
//! With `d_t` the factor of row `t`'s step on the model's clock
//! ([`crate::Decay::portable_factor`]), every row the model steps, after its
//! report:
//!
//! ```text
//! W_t = d_t W_{t−1} + w_t        V_t = d_t² V_{t−1} + w_t²        n_t = W_t² / V_t
//! ```
//!
//! and the learned row's gain `a_t = w_t / W_t` drives every running mean
//! and the step as without a decay. EGARCH's bins decay with `W`. A row of
//! weight 0, or with no residual for the target, decays and learns nothing.
//! While starting, a row is buffered at its forward weight `w g`, `g ← g /
//! d_t` (forward decay: Cormode, Shkapenyuk, Srivastava and Xu, ICDE 2009),
//! so the buffered rows' weights stand in the ratios of their decayed
//! weights, and the start's fit, its likelihood-ratio statistic, Kish's
//! count and the Newton decrement, all scale-free, read them as they are.
//! Where `g` reaches `2^64` the buffered weights and `g` are scaled by the
//! same power of two, exact but where a weight leaves the normal range; one
//! that reaches 0 stays as a lag of the filter, no evidence. The replay
//! builds `H` and the means from the forward weights, and `W`, `V` and the
//! bins are taken back to the decayed weights' scale after it.
//!
//! The factor is the `libm` crate's (`crate::Decay::portable_factor`): the
//! buffered weights decide the start's fit, whose optimizer's comparisons at
//! the rounding decide a discrete outcome (this module's case of the four).

use super::fit::{
    FEEDBACK_REL_SE_CUT, MARGIN, OMEGA_FLOOR_FRAC, OMEGA_REL_SE_CUT, PARAM_SE_CUT,
    qml_kurtosis_scale,
};
use super::linalg::tri;
use super::series::Series;
use super::{GarchCfg, GarchDist, GarchVol, MAX_K};

/// The forward scale at which the buffered weights are scaled back down by a
/// power of two: `2^64`, so a row's forward weight, at most `1e100` times
/// it, stays far within a double's range, as do the squares the replay
/// sums.
pub(super) const FORWARD_CEILING: f64 = 18_446_744_073_709_551_616.0;

#[cfg(test)]
thread_local! {
    /// A test's ceiling in place of [`FORWARD_CEILING`], to run a stream
    /// with no rescaling beside the same stream rescaled.
    pub(super) static TEST_CEILING: std::cell::Cell<f64> =
        const { std::cell::Cell::new(FORWARD_CEILING) };
}

/// The forward scale's ceiling: [`FORWARD_CEILING`], or a test's own.
fn ceiling() -> f64 {
    #[cfg(test)]
    {
        TEST_CEILING.with(|c| c.get())
    }
    #[cfg(not(test))]
    {
        FORWARD_CEILING
    }
}

/// The most coordinates a step moves: [`MAX_K`] and a skewed t's two.
pub(super) const MAX_N: usize = MAX_K + 2;

/// `x = m 2^e` with `m` in [1, 2), for a positive finite `x` (a subnormal
/// one too).
pub(super) fn split(x: f64) -> (f64, i32) {
    let (x, shift) = if x < f64::MIN_POSITIVE {
        (x * FORWARD_CEILING, 64)
    } else {
        (x, 0)
    };
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let m = f64::from_bits((bits & !(0x7ff_u64 << 52)) | (1023_u64 << 52));
    (m, e - shift)
}

/// `2^-k` for `0 ≤ k ≤ 1022`, exact.
fn pow2_neg(k: i32) -> f64 {
    f64::from_bits(((1023 - k) as u64) << 52)
}

/// Kish's count `W² / V`; not a number where `V` is 0.
pub(super) fn kish(w: f64, v: f64) -> f64 {
    w / v * w
}

impl Series {
    /// Whether the decay's fields have the shape `cfg` gives them: without a
    /// decay, none held (`V` and the mean of `z⁴` at 0, `g` at 1); with one,
    /// `V` and the mean only once started, and `g` only while the buffer
    /// holds rows, at least the `1/2` a scaling leaves and under the ceiling.
    pub(super) fn decay_shape(&self, cfg: &GarchCfg) -> bool {
        let idle = self.w2_sum == 0.0 && self.mean_z4 == 0.0;
        if !cfg.decays() {
            return idle && self.forward == 1.0;
        }
        if self.started || self.buffer.is_empty() {
            return self.forward == 1.0 && (self.started || idle);
        }
        idle && self.forward >= 0.5 && self.forward < ceiling()
    }

    /// The row's decay by `d`, after its report and before it is learned:
    /// `W` (and once started `V` and EGARCH's bins) by `d`, `V` by `d²`;
    /// while starting the forward scale by `1 / d`. A factor of 0 leaves no
    /// weight of any row: the series goes back to its start.
    #[inline(always)]
    pub(super) fn decay_by(&mut self, cfg: &GarchCfg, d: f64) {
        if d != 1.0 {
            self.decay_step(cfg, d);
        }
    }

    /// [`Self::decay_by`] for a factor other than 1, out of line: every
    /// undecayed row's call is the compare alone.
    #[inline(never)]
    fn decay_step(&mut self, cfg: &GarchCfg, d: f64) {
        if d == 0.0 {
            *self = Series::new(cfg);
            return;
        }
        self.w_sum *= d;
        if self.started {
            self.w2_sum *= d * d;
            for c in &mut self.zbins {
                *c *= d;
                // a bin no row has met for a thousand half-lives is empty,
                // not a subnormal count every row multiplies
                if *c < f64::MIN_POSITIVE {
                    *c = 0.0;
                }
            }
            return;
        }
        if self.buffer.is_empty() {
            self.forward = 1.0;
            return;
        }
        let g = self.forward / d;
        if g < ceiling() {
            self.forward = g;
            return;
        }
        // `g = (m_g / m_f) 2^(e_g − e_f)` with each mantissa in [1, 2): the
        // weights times `2^−(e_g − e_f)`, the scale its mantissa's ratio,
        // the bits `g`'s own would be had the exponent no ceiling.
        let (m_g, e_g) = split(self.forward);
        let (m_f, e_f) = split(d);
        let mut k = e_g - e_f;
        while k > 0 {
            let f = pow2_neg(k.min(1000));
            for r in &mut self.buffer {
                r[1] *= f;
            }
            k -= 1000;
        }
        self.forward = m_g / m_f;
    }

    /// After the replay of a start under a decay, `W`, `V` and EGARCH's
    /// bins from the forward weights' scale to the decayed weights'.
    pub(super) fn unscale_forward(&mut self) {
        let g = self.forward;
        self.w_sum /= g;
        self.w2_sum /= g * g;
        for c in &mut self.zbins {
            *c /= g;
        }
        self.forward = 1.0;
    }

    /// Whether a started series, its step's factor `d` given, learns a row
    /// of weight `w` only by going back to its start: the weight it would
    /// hold after the row, `d W + w`, is worth fewer rows like this one than
    /// the fit has free parameters, `d W + w < n_free w` (the gain `w / W`
    /// past `1 / n_free`), so the fit it holds is underdetermined by the
    /// evidence left. Never without a decay.
    pub(super) fn restarts(&self, cfg: &GarchCfg, d: f64, w: f64) -> bool {
        cfg.decays() && self.started && self.w_sum * d + w < cfg.n_free() as f64 * w
    }

    /// The running identification gate under a decay, read before each
    /// report of a started series: the start's localization cuts, an
    /// explicit start's, at the information `H` the steps hold, Kish's count
    /// `n` of the decayed weights and, under normal innovations, the
    /// kurtosis factor `c_z = max(1, (E[z⁴] − 1)/2)` of the running mean of
    /// `z⁴` (the standardized residuals' mean square 1 at the fit): each
    /// parameter's standard error `√(c_z (H⁻¹)_ii / n)`. Under variance
    /// targeting the target's own long-run error, which the start reads
    /// from a pass over its rows, is not read.
    ///
    /// Out of line, as the report it is read from is the hot function of a
    /// row: inlined there, its Cholesky factor's frame and registers were
    /// paid by every row of an undecayed series.
    #[inline(never)]
    pub(super) fn localized(&self, cfg: &GarchCfg) -> bool {
        let n = kish(self.w_sum, self.w2_sum);
        if !(n > 0.0 && n.is_finite()) {
            return false;
        }
        let nf = cfg.n_free();
        // the information's lower Cholesky factor, row-major on the stack
        let mut l = [0.0; MAX_N * MAX_N];
        for i in 0..nf {
            for j in 0..=i {
                let mut s = self.h[tri(i, j)];
                for k in 0..j {
                    s -= l[i * MAX_N + k] * l[j * MAX_N + k];
                }
                if i == j {
                    if !(s > 0.0 && s.is_finite()) {
                        return false;
                    }
                    l[i * MAX_N + i] = s.sqrt();
                } else {
                    l[i * MAX_N + j] = s / l[j * MAX_N + j];
                }
            }
        }
        let c_z = if cfg.dist == GarchDist::Normal {
            qml_kurtosis_scale(1.0, 1.0, self.mean_z4)
        } else {
            1.0
        };
        let scale = n / c_z;
        // `SE(cᵀθ) = √(cᵀ H⁻¹ c / scale) = ‖L⁻¹ c‖ / √scale`
        let se = |c: &[f64]| -> f64 {
            let mut z = [0.0; MAX_N];
            let mut q = 0.0;
            for i in 0..nf {
                let mut v = c[i];
                for k in 0..i {
                    v -= l[i * MAX_N + k] * z[k];
                }
                z[i] = v / l[i * MAX_N + i];
                q += z[i] * z[i];
            }
            let var = q / scale;
            if var > 0.0 && var.is_finite() {
                var.sqrt()
            } else {
                f64::INFINITY
            }
        };
        let unit = |i: usize| {
            let mut c = [0.0; MAX_N];
            c[i] = 1.0;
            c
        };
        let th = &self.theta;
        let on_margin = |mean_rev: f64| mean_rev <= MARGIN * (1.0 + 1e-9);
        if cfg.variance_targeting {
            let (a, b) = (th[1], th[2]);
            let mean_rev = 1.0 - a - b;
            let mut cp = [0.0; MAX_N];
            cp[..2].fill(1.0);
            let se_a = se(&unit(0));
            return a > 0.0
                && mean_rev > 0.0
                && se_a <= PARAM_SE_CUT
                && se(&unit(1)) <= PARAM_SE_CUT
                && se_a <= FEEDBACK_REL_SE_CUT * a
                && (on_margin(mean_rev) || se(&cp) <= OMEGA_REL_SE_CUT * mean_rev);
        }
        let (vol, k, q) = (cfg.vol, cfg.k(), cfg.q());
        if q == 0 {
            let feedback = match vol {
                GarchVol::Garch | GarchVol::Egarch => th[1] > 0.0,
                GarchVol::Gjr => th[1] + 0.5 * th[2] > 0.0,
                GarchVol::Figarch => true,
            };
            if !feedback {
                return false;
            }
        }
        let dynamics = match vol {
            GarchVol::Garch => se(&unit(1)) <= PARAM_SE_CUT && se(&unit(2)) <= PARAM_SE_CUT,
            GarchVol::Gjr => (1..4).all(|i| se(&unit(i)) <= PARAM_SE_CUT),
            GarchVol::Egarch => {
                se(&unit(1)) <= PARAM_SE_CUT
                    && 0.5 * se(&unit(2)) <= PARAM_SE_CUT
                    && se(&unit(3)) <= PARAM_SE_CUT
            }
            GarchVol::Figarch => se(&unit(2)) <= PARAM_SE_CUT,
        };
        if !dynamics {
            return false;
        }
        if q == 0 && matches!(vol, GarchVol::Garch | GarchVol::Gjr) {
            let om = th[0];
            let floor = OMEGA_FLOOR_FRAC * self.mean_e2;
            if !(om > 0.0 && (om <= floor * (1.0 + 1e-9) || se(&unit(0)) <= OMEGA_REL_SE_CUT * om))
            {
                return false;
            }
            let (mut cf, mut cp) = ([0.0; MAX_N], [0.0; MAX_N]);
            let (fb, pers) = if vol == GarchVol::Garch {
                cf[1] = 1.0;
                cp[1] = 1.0;
                cp[2] = 1.0;
                (th[1], th[1] + th[2])
            } else {
                cf[1] = 1.0;
                cf[2] = 0.5;
                cp[1] = 1.0;
                cp[2] = 0.5;
                cp[3] = 1.0;
                (th[1] + 0.5 * th[2], th[1] + 0.5 * th[2] + th[3])
            };
            if !(fb > 0.0 && se(&cf) <= FEEDBACK_REL_SE_CUT * fb) {
                return false;
            }
            let mean_rev = 1.0 - pers;
            if !(mean_rev > 0.0
                && (on_margin(mean_rev) || se(&cp) <= super::fit::MEAN_REV_REL_SE_CUT * mean_rev))
            {
                return false;
            }
        }
        match cfg.dist {
            GarchDist::Normal => true,
            GarchDist::T | GarchDist::Skewt => {
                // the step's shape coordinate is `ln(ν − 2)`: `SE(ν) = (ν −
                // 2) SE(ln(ν − 2))`, and the tail index `2/ν`'s `2/ν²` times it
                let nu = th[k];
                let se_u = (2.0 / (nu * nu)) * (nu - 2.0) * se(&unit(k));
                se_u <= PARAM_SE_CUT
                    && (cfg.dist == GarchDist::T || 0.5 * se(&unit(k + 1)) <= PARAM_SE_CUT)
            }
        }
    }
}

#[cfg(test)]
#[path = "decay_tests_o.rs"]
mod tests_o;
