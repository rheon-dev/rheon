//! The window a long-run variance weighs its pairs with under a declared
//! horizon ([`HacKernel`]), and the two rules that keep a window that is
//! not positive semi-definite safe to read: Bartlett's value as its floor,
//! and Bartlett's ratio inverted for the breaks' factor ([`invert_ratio`]).
//!
//! **Why a declared horizon changes the window.** A target that looks `h`
//! rows ahead makes the scores a moving average of order `h − 1`: their
//! autocovariance is positive at lags below `h` and zero from `h` on, by
//! construction. Newey and West's window at `L = 2h` lags,
//!
//! ```text
//! M = Γ_0 + Σ_{l=1..L} k(l) (Γ_l + Γ_l'),    k(l) = 1 − l / (L + 1)
//! ```
//!
//! shrinks every lag the overlap fills and spends half its reach on lags
//! known to be empty, so under a positive overlap it reads the lag part
//! short by a fixed share no amount of data removes: 5/6 of it at an
//! equal-weight overlap, a standard error at 0.91 of the truth and a 5%
//! test at 7.4% in the limit. Hansen and Hodrick's (1980) truncated
//! window weighs each lag inside the horizon at 1 and every lag past it at
//! 0, `k(l) = 1{l < h}`, which is unbiased under the declaration. Measured
//! on 1,000 to 4,000 simulated streams a cell (a target summing the next
//! `h` shocks, an AR feature, equal weights), the slope's standard error
//! over its true spread read 0.91 (Bartlett) and 0.99 (truncated) at 4,000
//! rows, `h = 10` and a feature autocorrelation of 0.98, and a 5% test
//! 8.0% and 4.9%. A trapezoid, weight 1 to `L / 2` falling to 0 at `L + 1`,
//! `k(l) = min(1, 2 (1 − l / (L + 1)))`, is unbiased under the declaration
//! too and also covers a horizon declared up to half again too short, but
//! its weight on the empty lags is noise: in the same cells its standard
//! error was the noisiest of the three and it failed to be positive
//! definite most often.
//!
//! On the clock the same windows are read in time at `B = 2H`, `r = dt /
//! B`: Bartlett's `max(0, 1 − r)`, the truncated `1{r < 1/2}` (`dt < H`)
//! and the trapezoid's `min(1, 2 (1 − r))`.
//!
//! **The floor.** Only Bartlett's window is positive semi-definite by
//! construction, so a truncated or trapezoid meat can fail to be: on 3
//! persistent features at 5 to 10 horizon-lengths of data, on 25 to 88% of
//! reads. Each reader keeps Bartlett's lags beside the window's and reads
//! what it needs: a coefficient's variance is the larger of the two (under
//! a non-negative overlap Bartlett reads short in expectation, so a window
//! below it is noise, and the larger is continuous where a switch would
//! jump), and a Wald form reads Bartlett's meat on a row where the
//! window's is not positive definite. A variance of one series is a
//! coefficient's.
//!
//! **The breaks' factor** is a ratio of long-run to short-run variance, and
//! a window that can reach 0 gives it a pole. It keeps Bartlett's ratio,
//! which cannot cross 0, and inverts Bartlett's taper in closed form
//! ([`invert_ratio`]): the overlap's width at which Bartlett's expected
//! ratio is the one observed, which is the ratio the truncated window
//! reads in expectation.

use serde::{Deserialize, Serialize};

/// The window a long-run variance under a declared horizon weighs its
/// pairs with (module docs).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HacKernel {
    /// Newey and West's triangle at twice the horizon: positive
    /// semi-definite, short by a known share under a declared overlap.
    #[default]
    Bartlett,
    /// Hansen and Hodrick's: every lag inside the horizon at 1, none past
    /// it.
    Truncated,
    /// Flat to half the reach, falling to 0 at its end.
    Trapezoid,
}

impl HacKernel {
    /// Every name, as a spec writes it.
    pub const NAMES: [&'static str; 3] = ["truncated", "bartlett", "trapezoid"];

    /// The kernel a spec names, `None` for a name it does not know.
    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "bartlett" => Some(Self::Bartlett),
            "truncated" => Some(Self::Truncated),
            "trapezoid" => Some(Self::Trapezoid),
            _ => None,
        }
    }

    /// The name a spec writes.
    pub fn name(self) -> &'static str {
        match self {
            Self::Bartlett => "bartlett",
            Self::Truncated => "truncated",
            Self::Trapezoid => "trapezoid",
        }
    }

    /// Lag `l` (from 1)'s weight in the rows form: `lags` kept, `h` the
    /// horizon in rows the truncated window stops below.
    #[inline]
    pub fn row_weight(self, l: usize, lags: usize, h: usize) -> f64 {
        let l1 = lags as f64 + 1.0;
        match self {
            Self::Bartlett => 1.0 - l as f64 / l1,
            Self::Truncated => f64::from(u8::from(l < h)),
            Self::Trapezoid => (2.0 * (1.0 - l as f64 / l1)).min(1.0),
        }
    }

    /// A pair's weight in time at `r = dt / B`, `B = 2H`, `r` at or above
    /// 0.
    #[inline]
    pub fn clock_weight(self, r: f64) -> f64 {
        match self {
            Self::Bartlett => (1.0 - r).max(0.0),
            Self::Truncated => f64::from(u8::from(r < 0.5)),
            Self::Trapezoid => (2.0 * (1.0 - r)).clamp(0.0, 1.0),
        }
    }
}

/// A rows form's window: its kernel and the horizon in rows the
/// truncated one stops below. Kept beside the lags it weighs, which stay
/// Bartlett's `2h` for the floor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LagKernel {
    pub kernel: HacKernel,
    pub horizon: usize,
}

impl LagKernel {
    /// Lag `l` (from 1)'s weight of `lags` kept.
    #[inline]
    pub fn weight(&self, l: usize, lags: usize) -> f64 {
        self.kernel.row_weight(l, lags, self.horizon)
    }
}

/// Whether the symmetric `p × p` matrix `m` (row-major) is positive
/// definite beyond its rounding: Cholesky's factor exists with every pivot
/// `d_j` above `√ε` of its own diagonal entry, read in `work` (written
/// over). A test, not a solve: no jitter.
///
/// `d_j / m_jj` is the share of the `j`th score's variance the ones before
/// it leave unexplained. A meat whose share is at its rounding is definite
/// or not by the last bits of its sums: read through it, a Wald form
/// inverts that rounding, and moved from 2.3 to 2,138 when only the
/// weights' scale changed. At `√ε` such a meat is not taken, and the
/// caller reads its floor.
pub fn positive_definite(m: &[f64], p: usize, work: &mut Vec<f64>) -> bool {
    let tol = f64::EPSILON.sqrt();
    if p <= 8 {
        let mut l = [0.0f64; 64];
        for j in 0..p {
            let row_j = j * p;
            let own = m[row_j + j];
            let mut d = own;
            for k in 0..j {
                let ljk = l[row_j + k];
                d -= ljk * ljk;
            }
            if !(d > tol * own && d.is_finite()) {
                return false;
            }
            let d = d.sqrt();
            l[row_j + j] = d;
            for i in j + 1..p {
                let row_i = i * p;
                let mut s = m[row_i + j];
                for k in 0..j {
                    s -= l[row_i + k] * l[row_j + k];
                }
                l[row_i + j] = s / d;
            }
        }
        return true;
    }
    work.clear();
    work.extend_from_slice(&m[..p * p]);
    for j in 0..p {
        let mut d = work[j * p + j];
        let own = d;
        for k in 0..j {
            d -= work[j * p + k] * work[j * p + k];
        }
        if !(d > tol * own && d.is_finite()) {
            return false;
        }
        let d = d.sqrt();
        work[j * p + j] = d;
        for i in j + 1..p {
            let mut s = work[i * p + j];
            for k in 0..j {
                s -= work[i * p + k] * work[j * p + k];
            }
            work[i * p + j] = s / d;
        }
    }
    true
}

/// Bartlett's ratio `f̂` inverted for the overlap's width (module docs):
/// the `q` at which Bartlett's expected ratio over an equal-weight overlap
/// of width `q` is `f̂`, which is that overlap's whole ratio.
///
/// With Bartlett's weight `1 − l / M` (`M = L + 1` on rows; on the clock
/// `M` the rows in one bandwidth) and the overlap's autocorrelation `1 −
/// l / q`,
///
/// ```text
/// f̂ = q − (q − 1)(q − 1 + 2κ) / (3M)
/// q − 1 = ((3M − 2κ) − sqrt((3M − 2κ)² − 12 M (f̂ − 1))) / 2
/// ```
///
/// `κ = 1` for rows evenly spaced (the discrete sums, `(q² − 1) / 3M`) and
/// `κ = 0` for rows that come as a Poisson stream (the integrals, `(q −
/// 1)² / 3M`); between the two the caller reads it off the rows' spacing.
/// The root taken is the one at `q = 1` for `f̂ = 1`. A ratio at or below
/// 1 (an overlap that is not positive) is read as it is: there is no taper
/// to undo. Above the largest ratio Bartlett can read, `(3M − 2κ)² / 12M +
/// 1`, where the discriminant is negative, the width at its top is read,
/// `1 + (3M − 2κ) / 2`.
pub fn invert_ratio(f_hat: f64, m: f64, kappa: f64) -> f64 {
    if f_hat.partial_cmp(&1.0) != Some(std::cmp::Ordering::Greater) || !(m.is_finite() && m > 0.0) {
        return f_hat;
    }
    let a = 3.0 * m - 2.0 * kappa;
    let disc = a * a - 12.0 * m * (f_hat - 1.0);
    if disc <= 0.0 {
        return 1.0 + a / 2.0;
    }
    // `(a − sqrt(a² − c)) / 2 = c / (2 (a + sqrt(a² − c)))`: no
    // cancellation where `f̂` is near 1.
    let c = 12.0 * m * (f_hat - 1.0);
    1.0 + c / (2.0 * (a + disc.sqrt()))
}

/// The rows a bandwidth holds and how evenly they come, `(M, κ)` for
/// [`invert_ratio`], from the decayed means of each folded row's kernel
/// mass over the rows before it, `m̄ = mean Σ_s K(dt_s / B)`, and of its
/// spacing from the row before it as a share of the bandwidth, capped at
/// 1, `s̄`. Evenly spaced at `B / M` the mass is `(M − 1) / 2`; a Poisson
/// stream of `M` rows a bandwidth has `M / 2`. So `M = 2 m̄ + κ` with `κ`
/// the gap between `1 / s̄` and `2 m̄`, held to `[0, 1]`. `None` before a
/// row.
pub fn clock_rows(mass: f64, spacing: f64, rows: f64) -> Option<(f64, f64)> {
    if !(rows > 0.0 && spacing > 0.0 && mass >= 0.0) {
        return None;
    }
    let two_m = 2.0 * mass / rows;
    let by_spacing = rows / spacing;
    let kappa = (by_spacing - two_m).clamp(0.0, 1.0);
    let m = two_m + kappa;
    (m > 0.0 && m.is_finite()).then_some((m, kappa))
}

#[cfg(test)]
mod mutant_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// Bartlett's expected ratio over an equal-weight overlap of width `q`
    /// rows, summed: `1 + 2 Σ_{l<q} (1 − l/q)(1 − l/M)` (`M = L + 1`).
    fn bartlett_on_rows(q: usize, m: usize) -> f64 {
        1.0 + 2.0
            * (1..q.min(m))
                .map(|l| (1.0 - l as f64 / q as f64) * (1.0 - l as f64 / m as f64))
                .sum::<f64>()
    }

    #[test]
    fn the_inverse_returns_each_rows_overlap_it_was_read_from() {
        for m in [3usize, 5, 9, 21, 41, 81] {
            for q in 1..=m {
                let f_hat = bartlett_on_rows(q, m);
                let got = invert_ratio(f_hat, m as f64, 1.0);
                assert!(
                    (got - q as f64).abs() < 1e-10 * q as f64,
                    "M {m}, q {q}: {got}"
                );
            }
        }
    }

    #[test]
    fn the_inverse_returns_a_poisson_overlap() {
        // In time: `1 + 2ρ ∫_0^H (1 − t/H)(1 − t/B) dt = 1 + ρH − ρH²/(3B)`,
        // `q − 1 = ρH`, `M = ρB`.
        for (rho, h, b) in [(1.0, 5.0, 10.0), (2.0, 5.0, 10.0), (0.5, 20.0, 40.0)] {
            let f_hat = 1.0 + rho * h - rho * h * h / (3.0 * b);
            let got = invert_ratio(f_hat, rho * b, 0.0);
            assert!(
                (got - (1.0 + rho * h)).abs() < 1e-10,
                "{rho} {h} {b}: {got}"
            );
        }
    }

    #[test]
    fn the_inverse_is_the_identity_at_and_below_one_and_reads_its_top_past_it() {
        for f in [0.2, 0.9, 1.0] {
            assert_eq!(invert_ratio(f, 21.0, 1.0), f);
        }
        let m = 21.0;
        let top = (9.0 * m * m + 4.0) / (12.0 * m);
        assert!((invert_ratio(top, m, 1.0) - 1.5 * m).abs() < 1e-6);
        assert_eq!(invert_ratio(top + 1.0, m, 1.0), 1.5 * m);
        // Continuous up to the clamp.
        assert!((invert_ratio(top - 1e-9, m, 1.0) - 1.5 * m).abs() < 1e-3);
    }

    #[test]
    fn the_rows_a_bandwidth_holds_are_read_from_both_spacings() {
        // Evenly spaced, `M = B / s`: mass `(M − 1) / 2`, spacing `1 / M`.
        let m = 20.0;
        let (got, kappa) = clock_rows((m - 1.0) / 2.0, 1.0 / m, 1.0).unwrap();
        assert!((got - m).abs() < 1e-12 && kappa == 1.0);
        // Poisson: mass `M / 2`, spacing `1 / M`.
        let (got, kappa) = clock_rows(m / 2.0, 1.0 / m, 1.0).unwrap();
        assert!((got - m).abs() < 1e-12 && kappa == 0.0);
        assert!(clock_rows(0.0, 0.0, 0.0).is_none());
    }

    #[test]
    fn each_window_weighs_its_lags() {
        // h = 5, L = 10.
        let t = LagKernel {
            kernel: HacKernel::Truncated,
            horizon: 5,
        };
        let w: Vec<f64> = (1..=10).map(|l| t.weight(l, 10)).collect();
        assert_eq!(w, [1., 1., 1., 1., 0., 0., 0., 0., 0., 0.]);
        let b = HacKernel::Bartlett;
        assert_eq!(b.row_weight(1, 10, 5), 1.0 - 1.0 / 11.0);
        let z = HacKernel::Trapezoid;
        assert_eq!(z.row_weight(5, 10, 5), 1.0);
        assert!((z.row_weight(8, 10, 5) - 2.0 * (1.0 - 8.0 / 11.0)).abs() < 1e-15);
        // On a unit clock at B = 2H the truncated window weighs the lags
        // below H, as the rows form does.
        for l in 1..=10usize {
            let r = l as f64 / 10.0;
            assert_eq!(HacKernel::Truncated.clock_weight(r), t.weight(l, 10));
        }
        assert_eq!(HacKernel::Bartlett.clock_weight(1.5), 0.0);
        assert_eq!(HacKernel::Trapezoid.clock_weight(1.5), 0.0);
        for n in HacKernel::NAMES {
            assert_eq!(HacKernel::from_name(n).unwrap().name(), n);
        }
        assert!(HacKernel::from_name("parzen").is_none());
    }

    #[test]
    fn positive_definiteness_is_tested_without_jitter() {
        let mut w = Vec::new();
        assert!(positive_definite(&[2.0, 1.0, 1.0, 2.0], 2, &mut w));
        assert!(!positive_definite(&[1.0, 2.0, 2.0, 1.0], 2, &mut w));
        assert!(!positive_definite(&[1.0, 1.0, 1.0, 1.0], 2, &mut w));
        // Definite only in its last bits: not taken.
        assert!(!positive_definite(
            &[1.0, 1.0 - 1e-12, 1.0 - 1e-12, 1.0],
            2,
            &mut w
        ));
        assert!(positive_definite(
            &[1.0, 1.0 - 1e-6, 1.0 - 1e-6, 1.0],
            2,
            &mut w
        ));
        assert!(!positive_definite(&[f64::NAN], 1, &mut w));
    }
}

#[cfg(test)]
mod behaviour_tests;
