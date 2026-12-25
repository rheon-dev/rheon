//! One target's fit of a four-parameter family for `dist_fit` (Johnson's SU,
//! the normal inverse Gaussian): the weighted maximum likelihood of `θ =
//! (c, ln σ, θ₂, θ₃)`, the mean (or the fixed location), the log standard
//! deviation, the skew and the tail, stepped one row at a time, with the
//! trusted-share convergence guard. The family supplies its log density and
//! scores, its expected information, the first guess of its start and the
//! bounds of its tail coordinate `θ₃` ([`Family4`]); the scheme is the
//! generalized error distribution's (`ged::fit`), in four coordinates.
//!
//! **The start** (`start` has the scheme) waits, its rows buffered, until
//! the score test below rejects the normal: before that the family's
//! likelihood has no interior maximum on the rows in hand (its supremum is
//! the normal limit), so there is nothing a start could be within noise of.
//! It is then the maximum of the weighted likelihood of the buffered rows,
//! from the family's start shape at their weighted median and median
//! absolute deviation, taken once that maximum is off the tail's normal
//! edge, its own information pins `ln σ` to a standard error of at most 1/4
//! with the shape free, and its 95% region lies inside the trust radius:
//! precisions, not counts. A start at the normal's moments and a fixed shape was
//! replaced: from a shape that far from a heavy sample's, the row
//! recursion below did not arrive.
//!
//! **Each learned row** of weight `w > 0` moves the fit to the maximum of the
//! quadratic the rows before it make, at their decayed weight `λW` and the
//! expected information at the fit before the row, plus the row's own log
//! density:
//!
//! ```text
//! θ_n = argmax_θ  w log f(y_n; θ) − ½ λW (θ − θ_{n−1})ᵀ I(θ_{n−1}) (θ − θ_{n−1}),   θ₃ ∈ [lo, hi]
//! ```
//!
//! Each step is Fisher scoring on that objective, in the metric `(λW + w)
//! I(θ_{n−1})`, halved until the objective rises; the row stops on its
//! decrement, on a gain below `10⁻¹⁵ w`, or where halving finds no gain.
//! The expected information has no closed form in either family; it is a
//! quadrature (each family's module), taken once a learned row at the fit
//! the row leaves and kept with it.
//!
//! **Convergence: the trusted-share decrement.** The state keeps an anchor
//! `θ_a` and three sums over the rows learned since it: `G_T` (the score,
//! transported to the current fit by the curvature), `C_T` (the curvature,
//! each row's expected information) and `W_T` (the weight). After a row
//! moves the fit from `θ'` by `d` to `θ`:
//!
//! ```text
//! C'_T = C_T + W_T [I(θ) − I(θ')]
//! G_T ← G_T − ½ (C_T + C'_T) d + w g(y; θ),   C'_T ← C'_T + w I(θ),   W_T ← W_T + w
//! ```
//!
//! The trusted rows' curvature moves with the fit: both families'
//! information changes most along their paths (it vanishes toward the
//! normal), and a curvature held where the rows left it divided a stale
//! `G_T` by an information that had moved, so the verdict called fits
//! converged at beyond three times its bound on normal data. The
//! information at both ends is the one each learned row computes anyway.
//!
//! When `(θ − θ_a)ᵀ I(θ) (θ − θ_a) > 0.2` (twice the per-row Kullback–Leibler
//! divergence between the two fits) the anchor moves to `θ` and the sums
//! restart. The fit is converged iff `W_T ≥ W/2` and `(W/W_T²) G_Tᵀ I(θ)⁻¹ G_T
//! ≤ χ²_p(0.95) Σω²/W`, over the `p` coordinates not held at a bound, the
//! step to the maximum held in the tail's box `[LO, HI]`. At a
//! converged fit the statistic is `χ²_p (1 − s)/s` times the Kish factor with
//! `s = W_T/W`, which at `s = ½` is the bound's 5%.
//!
//! **One row can hold the shape.** Both families' tails are exponential
//! in `y` (the NIG's log density falls as `−α|y − μ|/δ`), so a row's score
//! grows with its distance, where the t's is bounded. One value far out
//! early in a stream then holds the maximum itself: a value of 1,000 at row
//! 5 of a t(4) stream moves the NIG's maximum by 15 to 17 times its own 95%
//! noise (`gᵀ (W I)⁻¹ g` over `χ²₄(0.95)`) through row 20,000, and the
//! maximum walks as that row's share of the weight falls. The rows learned
//! since the anchor then score against it, where they score as noise at a
//! maximum the data identify, so the check withholds the fit
//! (`not_converged`) until that row's pull is within about twice the noise,
//! row 450,000 there; a value of 100 is within half the noise by row 16,000.
//! The fit itself tracks the moving maximum within its bound throughout.
//!
//! **The shape, read first.** The normal is each family's limit, not a
//! point of its parameter set (Johnson's SU at `δ → ∞`, the normal inverse
//! Gaussian at `ζ → ∞`), so no Wald test on `θ` has the normal for its
//! null. The test is the score (Lagrange multiplier) test of the normal
//! against skewness and excess kurtosis, Jarque and Bera's (1980), on the
//! target's weighted moments at their Kish size `n = W²/Σω²`, and one-sided
//! in the kurtosis, which neither family takes below the normal's:
//!
//! ```text
//! LM = n (S²/6 + max(K, 0)²/24),   identified iff LM > 5.1384
//! ```
//!
//! with `S` the skewness and `K` the excess kurtosis (under a fixed location
//! the efficient forms about it, `(m₃ − 3 m₁ m₂)/m₂^{3/2}` and `m₄/m₂² − 3`
//! of the raw moments `mₖ` about `floc`). Under the normal `S√(n/6)` and
//! `K√(n/24)` are independent standard normals, so `LM` is `½χ²₁ + ½χ²₂`, whose
//! 95% quantile is 5.1384 (Self and Liang 1987). The test reads no fit, and
//! it is asked first: while it does not reject, the row is
//! `shape_unidentified` whatever the four-parameter fit's standing, since on
//! data the normal fits that fit has no interior maximum to converge to.
//! Only once the normal is rejected is the fit judged converged or not.
//!
//! **The moments**, the test's, are kept standardized, `S = c₃/c₂^{3/2}` and
//! `R = c₄/c₂²`, by Pébay's weighted update written in the ratios `q = c₂/c₂'`
//! and `r = d²/c₂'` to the new variance, with `a = λW/W'`, `b = w/W'` and
//! `σ = sign(d)`:
//!
//! ```text
//! S' = a S q^{3/2} − 3ab σ√r q + ab σ r^{3/2} (a² − b²)
//! R' = a R q² − 4ab σ√r S q^{3/2} + 6ab² r q + ab r² (a³ + b³)
//! ```
//!
//! Each term is bounded (`r ≤ 1/(ab)`), where `d⁴` itself overflows for a
//! value past about `10⁷⁷` and an infinite fourth moment never decays.
//!
//! **Math library.** Calls `libm` alongside [`super`] because the start
//! optimizer stops on rounding comparisons and the recursive Fisher steps
//! accumulate across rows.

use serde::{Deserialize, Serialize};

use super::lattice;
use super::start::{Likelihood, Start, kappa_after};
use super::t_fit::TStatus;
#[cfg(test)]
use super::trusted::CHI2_95;
use super::trusted::{self, Row, Trusted, dot, mat_vec};
use crate::EwDiag;

/// `½χ²₁ + ½χ²₂`'s 0.95 quantile, the one-sided score test of the normal.
const LM_95: f64 = 5.138_380_785_321_448_5;
/// A safety bound on one row's iterations: the decrement or a failed
/// halving stops it first.
const MAX_NEWTON: usize = 64;
/// The smallest step a halving tries, `2⁻³⁰`.
const MIN_STEP: f64 = 1.0 / 1_073_741_824.0;

pub(super) type Theta = [f64; 4];
/// A symmetric 4×4 matrix's upper triangle, `[00, 01, 02, 03, 11, 12, 13, 22,
/// 23, 33]`.
pub(super) type Packed = [f64; 10];
type Mat = [[f64; 4]; 4];

/// What a four-parameter family supplies to [`Fit4`].
pub(super) trait Family4 {
    /// The tail coordinate `θ₃`'s bounds; `HI` is the normal's edge.
    const LO: f64;
    const HI: f64;
    /// Whether `LO` is a limit of the family no sample bears rather than a
    /// member of it: a start's maximum held there is no fit to start from.
    const LO_IS_LIMIT: bool;
    /// The skew coordinate `θ₂`'s bound, `|θ₂| ≤ SKEW`: past it the family
    /// is all but its one-sided limit, the NIG's inverse Gaussian (`|b|/a =
    /// tanh 10 = 1 − 4·10⁻⁹`), Johnson's SU's log-normal (`sinh` of `u/δ −
    /// Ω` its exponential to `e^{−2(10 − |u|/δ)}`, `10⁻⁵` over `|u|/δ ≤ 4`),
    /// and both edges are that limit, no member of the family.
    const SKEW: f64 = 10.0;
    /// The family's own parameters at the stepped `θ`, as its density,
    /// quantile and shortfall read them: `θ` itself unless the family steps
    /// in other coordinates.
    fn natural(theta: &Theta) -> Theta {
        *theta
    }
    /// The log density of `y` at `θ` and its scores, per unit weight; `None`
    /// where a term is not finite.
    fn eval(y: f64, theta: &Theta) -> Option<(f64, [f64; 4])>;
    /// The log density of `y` and its scores in the family's own
    /// coordinates `natural(θ)`, and `∂ natural/∂θ` at `θ`: [`Family4::eval`]
    /// in two parts, so a sum over many rows maps the coordinates once.
    fn eval_natural(y: f64, natural: &Theta) -> (f64, [f64; 4]);
    /// `(F(x), S(x))` in natural coordinates, exact in both tails.
    fn cdf_sf_natural(x: f64, natural: &Theta) -> (f64, f64);
    fn jacobian_at(theta: &Theta) -> [[f64; 4]; 4];
    /// The expected information per unit weight at `θ`, packed; `None` where
    /// it is not finite.
    fn info(theta: &Theta) -> Option<Packed>;
    /// The start's first guess: the family at its start shape with the
    /// location `loc` and the variance `var`.
    fn start(loc: f64, var: f64) -> Option<Theta>;
}

/// Why a started four-parameter fit reports less than all it has: the t's
/// reasons ([`TStatus`]).
pub(super) type Status = TStatus;

/// One target's four-parameter fit. See the module docs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Fit4 {
    /// The Kish ratio `Σω²/W²` of every learned row (`start` has its
    /// recursion).
    kappa: f64,
    /// The weighted skewness `c₃/c₂^{3/2}` and kurtosis `c₄/c₂²` (of `y −
    /// floc` under a fixed location): the shape's test.
    s3: f64,
    s4: f64,
    /// The fit, from the start on.
    fit: Option<State4>,
    /// The start's buffered rows, until it is taken.
    start: Start,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct State4 {
    /// `(loc, ln scale, θ₂, θ₃)`.
    theta: Theta,
    /// The expected information per unit weight at `theta`.
    info: Packed,
    /// The anchor, the fit the trusted sums are taken at.
    anchor: Theta,
    /// The trusted score sum `G_T`.
    g_t: [f64; 4],
    /// The trusted curvature sum `C_T`, packed.
    c_t: Packed,
    /// The trusted weight `W_T`.
    w_t: f64,
}

impl State4 {
    fn trusted(&mut self) -> Trusted<'_, 4, 10> {
        Trusted {
            anchor: &mut self.anchor,
            g_t: &mut self.g_t,
            c_t: &mut self.c_t,
            w_t: &mut self.w_t,
        }
    }
}

pub(super) fn full(p: &Packed) -> Mat {
    trusted::full(p)
}

/// The packed outer product `v vᵀ`.
pub(super) fn outer(v: &[f64; 4]) -> Packed {
    [
        v[0] * v[0],
        v[0] * v[1],
        v[0] * v[2],
        v[0] * v[3],
        v[1] * v[1],
        v[1] * v[2],
        v[1] * v[3],
        v[2] * v[2],
        v[2] * v[3],
        v[3] * v[3],
    ]
}

fn scaled(m: &Mat, s: f64) -> Mat {
    m.map(|r| r.map(|v| v * s))
}

/// `M x = b` on the free coordinates (the others held at 0): the shared
/// partial-pivot elimination.
pub(super) fn solve(m: &Mat, b: &[f64; 4], free: [bool; 4]) -> Option<[f64; 4]> {
    trusted::solve(m, b, free)
}

/// The coordinates a step or a test moves: the location unless fixed, and
/// the tail unless it sits at a bound with `g` pointing out of the box.
fn free_at<F: Family4>(theta: &Theta, g: &[f64; 4], fixed_loc: bool) -> [bool; 4] {
    let t = theta[3];
    let held = (t <= F::LO && g[3] <= 0.0) || (t >= F::HI && g[3] >= 0.0);
    let k = theta[2];
    let skew_held = (k <= -F::SKEW && g[2] <= 0.0) || (k >= F::SKEW && g[2] >= 0.0);
    [!fixed_loc, true, !skew_held, !held]
}

/// The one-sided score test of the normal (the module docs) on the moments
/// `m` and the standardized third and fourth `s3`, `s4`, at the Kish ratio
/// `kappa`. Under a fixed location the raw moments about it are read as
/// ratios to the raw second, `ρ = c₂/m₂` and `ν = m₁/√m₂` (`ρ + ν² = 1`), so
/// a constant stream off `floc` reads `S = −2 sign(m₁)`, `K = −2`, finite.
fn lm_statistic(m: &EwDiag, s3: f64, s4: f64, kappa: f64, fixed_loc: bool) -> f64 {
    let (skew, kurt) = if fixed_loc {
        let (hi, lo) = m.mean_pair(0);
        let mean = hi + lo;
        let r2 = m.var(0) + mean * mean;
        let rho = m.var(0) / r2;
        let nu = mean / libm::sqrt(r2);
        let rho32 = rho * libm::sqrt(rho);
        (
            s3 * rho32 - 2.0 * nu * nu * nu,
            s4 * rho * rho + 4.0 * nu * s3 * rho32 + 6.0 * nu * nu * rho + (nu * nu) * (nu * nu)
                - 3.0,
        )
    } else {
        (s3, s4 - 3.0)
    };
    let kurt = kurt.max(0.0);
    (skew * skew / 6.0 + kurt * kurt / 24.0) / kappa
}

/// The standardized third and fourth moments `(S, R)` after the row `x` of
/// weight `w > 0` and a decay of `lam`, read against the shared accumulator
/// `m` *before* it takes the row (the module docs' update). Both are 0 while
/// the variance is 0, which leaves no trace once it is not (`q = 0`), and
/// where a double cannot hold them: a spread left by rows whose share is
/// near the least doubles.
fn standardized_after(s3: f64, s4: f64, m: &EwDiag, x: f64, lam: f64, w: f64) -> (f64, f64) {
    let lw = lam * m.n_eff();
    let total = lw + w;
    let (a, b) = (lw / total, w / total);
    let d = m.deviation(0, x);
    let c2 = m.var(0);
    let c2n = a * c2 + a * b * d * d;
    if !(c2n > 0.0 && c2n.is_finite()) {
        return (0.0, 0.0);
    }
    let q = c2 / c2n;
    let r = d / c2n * d;
    let sr = libm::sqrt(r).copysign(d);
    let q32 = q * libm::sqrt(q);
    let ab = a * b;
    let s4n = a * s4 * q * q - 4.0 * ab * sr * s3 * q32
        + 6.0 * ab * b * r * q
        + ab * r * r * (a * a * a + b * b * b);
    let s3n = a * s3 * q32 - 3.0 * ab * sr * q + ab * sr * r * (a * a - b * b);
    if s3n.is_finite() && s4n.is_finite() {
        return (s3n, s4n);
    }
    // `q` is at most `1/a`, so `q^1.5` passes the largest double after a
    // decay of about `2^-683`, where the moments themselves need not: the
    // same sums with `a q`, at most 1, taken first.
    let (aq, rq) = (a * q, libm::sqrt(q));
    let s4n = s4 * aq * q - 4.0 * b * aq * (s3 * rq) * sr
        + 6.0 * ab * b * r * q
        + ab * r * r * (a * a * a + b * b * b);
    let s3n = s3 * aq * rq - 3.0 * ab * sr * q + ab * sr * r * (a * a - b * b);
    if s3n.is_finite() && s4n.is_finite() {
        (s3n, s4n)
    } else {
        (0.0, 0.0)
    }
}

/// A four-parameter family's likelihood as its start fits it (`start`).
struct Likelihood4<F>(std::marker::PhantomData<F>);

impl<F: Family4> Likelihood<4, 10> for Likelihood4<F> {
    fn ll_score(&self, y: f64, theta: &Theta) -> Option<(f64, [f64; 4])> {
        F::eval(y, theta)
    }

    fn info(&self, theta: &Theta) -> Option<Packed> {
        F::info(theta)
    }

    fn shape_box(&self) -> (Theta, Theta) {
        ([0.0, 0.0, -F::SKEW, F::LO], [0.0, 0.0, F::SKEW, F::HI])
    }

    fn guess(&self, loc: f64, sd: f64) -> Option<Theta> {
        F::start(loc, sd * sd)
    }

    fn pinned(&self, _theta: &Theta) -> Vec<[f64; 4]> {
        vec![[0.0, 1.0, 0.0, 0.0]]
    }

    /// The map to the family's coordinates and its Jacobian read once, the
    /// scores summed there and taken back by `Jᵀ`: [`Family4::eval`]'s
    /// arithmetic, a row's map not recomputed.
    fn total(&self, rows: &[[f64; 2]], theta: &Theta) -> Option<(f64, [f64; 4])> {
        let nat = F::natural(theta);
        if !nat.iter().all(|v| v.is_finite()) {
            return None;
        }
        let j = F::jacobian_at(theta);
        let mut ll = 0.0;
        let mut g = [0.0; 4];
        for r in rows {
            let (l, s) = F::eval_natural(r[0], &nat);
            ll += r[1] * l;
            for (gk, sk) in g.iter_mut().zip(&s) {
                *gk += r[1] * sk;
            }
        }
        let g: [f64; 4] = std::array::from_fn(|c| (0..4).map(|r| j[r][c] * g[r]).sum());
        (ll.is_finite() && g.iter().all(|v| v.is_finite())).then_some((ll, g))
    }

    fn limit_edges(&self) -> Vec<(usize, bool, bool)> {
        vec![(2, true, true), (3, F::LO_IS_LIMIT, true)]
    }
}

/// Interval log-probability and score in `φ` for a four-parameter family at
/// lattice step `h`, mapping to natural coordinates once.
fn eval_lattice_4<F: Family4>(y: f64, phi: &Theta, h: f64) -> Option<(f64, [f64; 4])> {
    let nat = F::natural(phi);
    if !nat.iter().all(|v| v.is_finite()) {
        return None;
    }
    let scale_hint = libm::exp(phi[1]);
    if !(scale_hint > 0.0 && scale_hint.is_finite()) {
        return None;
    }
    let half = 0.5 * h;
    let (ll, g_nat) = lattice::interval_eval(
        y - half,
        y + half,
        &[],
        scale_hint,
        |x| F::cdf_sf_natural(x, &nat),
        |x| Some(F::eval_natural(x, &nat)),
    )?;
    let j = F::jacobian_at(phi);
    let g: [f64; 4] = std::array::from_fn(|c| (0..4).map(|r| j[r][c] * g_nat[r]).sum());
    (ll.is_finite() && g.iter().all(|v| v.is_finite())).then_some((ll, g))
}

/// Phase-averaged lattice expected Fisher information in `φ` for a
/// four-parameter family at lattice step `h`.
fn info_lattice_4<F: Family4>(phi: &Theta, h: f64) -> Option<Packed> {
    let nat = F::natural(phi);
    if !nat.iter().all(|v| v.is_finite()) {
        return None;
    }
    let scale_hint = libm::exp(phi[1]);
    if !(scale_hint > 0.0 && scale_hint.is_finite()) {
        return None;
    }
    if h < lattice::FINE_RATIO * scale_hint {
        return F::info(phi);
    }
    let j = F::jacobian_at(phi);
    lattice::phase_avg_info(
        phi[0],
        scale_hint,
        h,
        [0.0; 10],
        |y| {
            let half = 0.5 * h;
            let (ll, g_nat) = lattice::interval_eval(
                y - half,
                y + half,
                &[],
                scale_hint,
                |x| F::cdf_sf_natural(x, &nat),
                |x| Some(F::eval_natural(x, &nat)),
            )?;
            let g: [f64; 4] = std::array::from_fn(|c| (0..4).map(|r| j[r][c] * g_nat[r]).sum());
            (ll.is_finite() && g.iter().all(|v| v.is_finite())).then_some((ll, g))
        },
        |x| F::cdf_sf_natural(x, &nat),
        |x| {
            let (_, g_nat) = F::eval_natural(x, &nat);
            let g: [f64; 4] = std::array::from_fn(|c| (0..4).map(|r| j[r][c] * g_nat[r]).sum());
            g.iter().all(|v| v.is_finite()).then_some(g)
        },
    )
}

struct Likelihood4Lattice<F> {
    h: f64,
    _marker: std::marker::PhantomData<F>,
}

impl<F: Family4> Likelihood<4, 10> for Likelihood4Lattice<F> {
    fn ll_score(&self, y: f64, theta: &Theta) -> Option<(f64, [f64; 4])> {
        eval_lattice_4::<F>(y, theta, self.h)
    }

    fn info(&self, theta: &Theta) -> Option<Packed> {
        info_lattice_4::<F>(theta, self.h)
    }

    fn shape_box(&self) -> (Theta, Theta) {
        ([0.0, 0.0, -F::SKEW, F::LO], [0.0, 0.0, F::SKEW, F::HI])
    }

    fn guess(&self, loc: f64, sd: f64) -> Option<Theta> {
        if !(sd > 0.0 && sd.is_finite()) {
            return None;
        }
        let s = sd.max(0.25 * self.h);
        F::start(loc, s * s)
    }

    fn pinned(&self, _theta: &Theta) -> Vec<[f64; 4]> {
        vec![[0.0, 1.0, 0.0, 0.0]]
    }

    fn total(&self, rows: &[[f64; 2]], theta: &Theta) -> Option<(f64, [f64; 4])> {
        let nat = F::natural(theta);
        if !nat.iter().all(|v| v.is_finite()) {
            return None;
        }
        let scale_hint = libm::exp(theta[1]);
        if !(scale_hint > 0.0 && scale_hint.is_finite()) {
            return None;
        }
        let j = F::jacobian_at(theta);
        let half = 0.5 * self.h;
        let mut ll = 0.0;
        let mut g_nat = [0.0; 4];
        for r in rows {
            let (l, s) = lattice::interval_eval(
                r[0] - half,
                r[0] + half,
                &[],
                scale_hint,
                |x| F::cdf_sf_natural(x, &nat),
                |x| Some(F::eval_natural(x, &nat)),
            )?;
            ll += r[1] * l;
            for (gk, sk) in g_nat.iter_mut().zip(&s) {
                *gk += r[1] * sk;
            }
        }
        let g: [f64; 4] = std::array::from_fn(|c| (0..4).map(|r| j[r][c] * g_nat[r]).sum());
        (ll.is_finite() && g.iter().all(|v| v.is_finite())).then_some((ll, g))
    }

    fn limit_edges(&self) -> Vec<(usize, bool, bool)> {
        vec![(2, true, true), (3, F::LO_IS_LIMIT, true)]
    }
}

impl Fit4 {
    /// The start's buffer, whose rows the group's cap bounds
    /// ([`super::DistFitCfg::start_rows`]).
    pub(crate) fn start_mut(&mut self) -> &mut Start {
        &mut self.start
    }

    /// The rows the start's buffer holds.
    pub(crate) fn start_len(&self) -> usize {
        self.start.rows.len()
    }

    pub(super) fn new() -> Self {
        Self {
            kappa: 0.0,
            s3: 0.0,
            s4: 0.0,
            fit: None,
            start: Start::default(),
        }
    }

    #[cfg(test)]
    pub(super) fn set_standardized(&mut self, s3: f64, s4: f64) {
        (self.s3, self.s4) = (s3, s4);
    }

    pub(super) fn started(&self) -> bool {
        self.fit.is_some()
    }

    /// `θ`, once started.
    #[cfg(test)]
    pub(super) fn theta(&self) -> Option<Theta> {
        self.fit.as_ref().map(|f| f.theta)
    }

    /// The exact decrement of the whole weighted log likelihood at the fit
    /// over `rows` (value, decayed weight), its step held in the box, and
    /// the noise bound `χ²_p(0.95) Σω²/W` it is read against, as the t's
    /// (`TFit::exact_decrement`).
    #[cfg(test)]
    pub(super) fn exact_decrement<F: Family4>(
        &self,
        rows: &[(f64, f64)],
        fixed_loc: bool,
    ) -> Option<(f64, f64)> {
        let th = self.theta()?;
        let mut g = [0.0; 4];
        let (mut w, mut w2) = (0.0, 0.0);
        for &(y, om) in rows {
            let (_, sc) = F::eval(y, &th)?;
            for (gk, sk) in g.iter_mut().zip(&sc) {
                *gk += om * sk;
            }
            w += om;
            w2 += om * om;
        }
        let info = F::info(&th)?.map(|v| v * w);
        let (l0, h0) = if fixed_loc {
            (th[0], th[0])
        } else {
            (f64::NEG_INFINITY, f64::INFINITY)
        };
        let lo = [l0, f64::NEG_INFINITY, -F::SKEW, F::LO];
        let hi = [h0, f64::INFINITY, F::SKEW, F::HI];
        let (dec, p) = trusted::exact_box_decrement(&g, &info, &th, &lo, &hi)?;
        Some((dec, CHI2_95[p - 1] * w2 / w))
    }

    /// The family's own parameters ([`Family4::natural`]), once started.
    pub(super) fn natural<F: Family4>(&self) -> Option<Theta> {
        self.fit.as_ref().map(|f| F::natural(&f.theta))
    }

    /// Every sum and every buffered weight ages by the row's decay `lam`;
    /// the fit does not move.
    pub(super) fn decay(&mut self, lam: f64) {
        if let Some(f) = &mut self.fit {
            f.trusted().decay(lam);
        }
        self.start.decay(lam);
    }

    /// A learned row's weight and its moments, read against the shared
    /// accumulator `m` before it takes the row `x` (of `y − floc` under a
    /// fixed location).
    pub(super) fn learn_moments(&mut self, m: &EwDiag, x: f64, lam: f64, w: f64) {
        self.kappa = kappa_after(self.kappa, lam * m.n_eff(), w);
        (self.s3, self.s4) = standardized_after(self.s3, self.s4, m, x, lam, w);
    }

    /// The start (`start`), tried on a learned row `y` of weight `w > 0`
    /// once it is buffered, at most `bound` rows held, and the shared
    /// accumulator `m` has taken it: whether it was taken. It is tried only
    /// once the score test rejects the normal.
    #[allow(clippy::neg_cmp_op_on_partial_ord)] // a statistic that is not a number does not reject
    pub(super) fn try_start<F: Family4>(
        &mut self,
        y: f64,
        w: f64,
        bound: usize,
        m: &EwDiag,
        floc: Option<f64>,
    ) -> bool {
        self.start.push(y, w, bound);
        if !(lm_statistic(m, self.s3, self.s4, self.kappa, floc.is_some()) > LM_95) {
            return false;
        }
        let lik = Likelihood4::<F>(std::marker::PhantomData);
        let Some((theta, info)) = self.start.fit(&lik, floc) else {
            return false;
        };
        self.fit = Some(State4 {
            theta,
            info,
            anchor: theta,
            g_t: [0.0; 4],
            c_t: [0.0; 10],
            w_t: 0.0,
        });
        self.start = Start::default();
        true
    }

    /// Learn the row `y` of weight `w > 0`, the sums already decayed and
    /// `w_before` the weight of the rows before it at the row's decay. A row
    /// whose terms are not finite at the fit is not learned.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub(super) fn learn<F: Family4>(&mut self, y: f64, w: f64, w_before: f64, fixed_loc: bool) {
        let Some(st) = &mut self.fit else { return };
        let Some((ll0, sc0)) = F::eval(y, &st.theta) else {
            return;
        };
        let theta = st.theta;
        let i_prev = full(&st.info);
        let prior = scaled(&i_prev, w_before);
        let metric = scaled(&i_prev, w_before + w);
        let delta = |c: &Theta| [0, 1, 2, 3].map(|k| c[k] - theta[k]);
        let value = |ll: f64, c: &Theta| {
            let d = delta(c);
            w * ll - 0.5 * dot(&d, &mat_vec(&prior, &d))
        };
        let mut cur = theta;
        let mut e = (ll0, sc0);
        let mut val = value(e.0, &cur);
        for _ in 0..MAX_NEWTON {
            let hd = mat_vec(&prior, &delta(&cur));
            let gr = [0, 1, 2, 3].map(|k| w * e.1[k] - hd[k]);
            let free = free_at::<F>(&cur, &gr, fixed_loc);
            let (lo, hi) = (
                [f64::NEG_INFINITY, f64::NEG_INFINITY, -F::SKEW, F::LO],
                [f64::INFINITY, f64::INFINITY, F::SKEW, F::HI],
            );
            let Some((step, _)) =
                trusted::step_in_box(&cur, &lo, &hi, free, |f| solve(&metric, &gr, f))
            else {
                break;
            };
            let dec = dot(&step, &gr);
            if dec.is_nan() || 0.5 * dec <= 1e-15 * w {
                break;
            }
            let mut t = 1.0;
            let mut moved = false;
            while t >= MIN_STEP {
                let mut c = [0, 1, 2, 3].map(|k| cur[k] + t * step[k]);
                c[2] = c[2].clamp(-F::SKEW, F::SKEW);
                c[3] = c[3].clamp(F::LO, F::HI);
                if let Some(ec) = F::eval(y, &c) {
                    let v = value(ec.0, &c);
                    if v > val {
                        cur = c;
                        val = v;
                        e = ec;
                        moved = true;
                        break;
                    }
                }
                t *= 0.5;
            }
            if !moved {
                break;
            }
        }
        // The information at the fit the row leaves; a fit where it is not
        // finite is not taken, and the row is learned at the fit before it.
        let (cur, info) = match F::info(&cur) {
            Some(i) => (cur, i),
            None => match F::eval(y, &theta) {
                Some(e0) => {
                    e = e0;
                    (theta, st.info)
                }
                None => return,
            },
        };
        // The trusted sums take the row at the fit it was learned to: the
        // score, transported from the fit before the row by the curvature,
        // which moves with the fit by the information at the step's two ends
        // (`trusted` has the scheme). The row's own curvature is the
        // expected information: in the stepped coordinates the observed
        // would take the map's second derivatives as well.
        let moved = (info.map(|v| v * st.w_t), st.info.map(|v| v * st.w_t));
        let row = Row {
            step: delta(&cur),
            w,
            score: e.1,
            curvature: info,
            moved: Some(moved),
        };
        st.theta = cur;
        st.info = info;
        st.trusted().take(&row, &cur, &info);
    }

    /// The start under lattice `resolution = h`.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub(super) fn try_start_lattice<F: Family4>(
        &mut self,
        y: f64,
        w: f64,
        bound: usize,
        m: &EwDiag,
        floc: Option<f64>,
        h: f64,
    ) -> bool {
        self.start.push(y, w, bound);
        if !(lm_statistic(m, self.s3, self.s4, self.kappa, floc.is_some()) > LM_95) {
            return false;
        }
        let lik = Likelihood4Lattice::<F> {
            h,
            _marker: std::marker::PhantomData,
        };
        let Some((theta, info)) = self.start.fit(&lik, floc) else {
            return false;
        };
        self.fit = Some(State4 {
            theta,
            info,
            anchor: theta,
            g_t: [0.0; 4],
            c_t: [0.0; 10],
            w_t: 0.0,
        });
        self.start = Start::default();
        true
    }

    /// Learn `y` under lattice `resolution = h` by Fisher scoring.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub(super) fn learn_lattice<F: Family4>(
        &mut self,
        y: f64,
        w: f64,
        w_before: f64,
        fixed_loc: bool,
        h: f64,
    ) {
        let Some(st) = &mut self.fit else { return };
        let Some((ll0, sc0)) = eval_lattice_4::<F>(y, &st.theta, h) else {
            return;
        };
        let theta = st.theta;
        let i_prev = full(&st.info);
        let prior = scaled(&i_prev, w_before);
        let metric = scaled(&i_prev, w_before + w);
        let delta = |c: &Theta| [0, 1, 2, 3].map(|k| c[k] - theta[k]);
        let value = |ll: f64, c: &Theta| {
            let d = delta(c);
            w * ll - 0.5 * dot(&d, &mat_vec(&prior, &d))
        };
        let mut cur = theta;
        let mut e = (ll0, sc0);
        let mut val = value(e.0, &cur);
        for _ in 0..MAX_NEWTON {
            let hd = mat_vec(&prior, &delta(&cur));
            let gr = [0, 1, 2, 3].map(|k| w * e.1[k] - hd[k]);
            let free = free_at::<F>(&cur, &gr, fixed_loc);
            let (lo, hi) = (
                [f64::NEG_INFINITY, f64::NEG_INFINITY, -F::SKEW, F::LO],
                [f64::INFINITY, f64::INFINITY, F::SKEW, F::HI],
            );
            let Some((step, _)) =
                trusted::step_in_box(&cur, &lo, &hi, free, |f| solve(&metric, &gr, f))
            else {
                break;
            };
            let dec = dot(&step, &gr);
            if dec.is_nan() || 0.5 * dec <= 1e-15 * w {
                break;
            }
            let mut t = 1.0;
            let mut moved = false;
            while t >= MIN_STEP {
                let mut c = [0, 1, 2, 3].map(|k| cur[k] + t * step[k]);
                c[2] = c[2].clamp(-F::SKEW, F::SKEW);
                c[3] = c[3].clamp(F::LO, F::HI);
                if let Some(ec) = eval_lattice_4::<F>(y, &c, h) {
                    let v = value(ec.0, &c);
                    if v > val {
                        cur = c;
                        val = v;
                        e = ec;
                        moved = true;
                        break;
                    }
                }
                t *= 0.5;
            }
            if !moved {
                break;
            }
        }
        let (cur, info) = match info_lattice_4::<F>(&cur, h) {
            Some(i) => (cur, i),
            None => match eval_lattice_4::<F>(y, &theta, h) {
                Some(e0) => {
                    e = e0;
                    (theta, st.info)
                }
                None => return,
            },
        };
        let moved = (info.map(|v| v * st.w_t), st.info.map(|v| v * st.w_t));
        let row = Row {
            step: delta(&cur),
            w,
            score: e.1,
            curvature: info,
            moved: Some(moved),
        };
        st.theta = cur;
        st.info = info;
        st.trusted().take(&row, &cur, &info);
    }

    /// The fit's standing, read against the target's weight `w_sum` and its
    /// moments `m`: the shape's score test first, then the trusted-share
    /// decrement (the module docs).
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub(super) fn status<F: Family4>(&self, w_sum: f64, m: &EwDiag, fixed_loc: bool) -> Status {
        if !(lm_statistic(m, self.s3, self.s4, self.kappa, fixed_loc) > LM_95) {
            return Status::ShapeUnidentified;
        }
        let Some(st) = &self.fit else {
            return Status::NotConverged;
        };
        let (l0, h0) = if fixed_loc {
            (st.theta[0], st.theta[0])
        } else {
            (f64::NEG_INFINITY, f64::INFINITY)
        };
        let bounds = (
            [l0, f64::NEG_INFINITY, -F::SKEW, F::LO],
            [h0, f64::INFINITY, F::SKEW, F::HI],
        );
        if trusted::converged_in(
            &st.g_t, st.w_t, &st.info, w_sum, self.kappa, &st.theta, &bounds,
        ) {
            Status::Identified
        } else {
            Status::NotConverged
        }
    }

    /// The standardized moments of a restored file, begun again where they
    /// are not finite: 2.2.0 and earlier left them so for good after a gap
    /// of hundreds of half-lives, and refused the state they saved.
    pub(super) fn begin_overflowed_again(&mut self) {
        if !(self.s3.is_finite() && self.s4.is_finite()) {
            (self.s3, self.s4) = (0.0, 0.0);
        }
    }

    /// Whether the state's numbers are of a shape and kind a fit can hold:
    /// a restored file's check.
    pub(super) fn sound<F: Family4>(&self) -> bool {
        (0.0..=1.0 + 1e-12).contains(&self.kappa)
            && self.s3.is_finite()
            && self.s4.is_finite()
            && self.start.sound(4)
            && self.fit.as_ref().is_none_or(|f| {
                (F::LO..=F::HI).contains(&f.theta[3])
                    && (-F::SKEW..=F::SKEW).contains(&f.theta[2])
                    && f.w_t >= 0.0
                    && f.theta
                        .iter()
                        .chain(&f.info)
                        .chain(&f.anchor)
                        .chain(&f.g_t)
                        .chain(&f.c_t)
                        .chain([&f.w_t])
                        .all(|v| v.is_finite())
            })
    }
}

#[cfg(test)]
mod sweep_b_fit4_tests;

#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod standardized_tests;
#[cfg(test)]
mod tests;
