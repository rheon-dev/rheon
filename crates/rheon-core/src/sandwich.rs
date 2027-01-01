//! `Sandwich`: heteroskedasticity- and autocorrelation-robust covariances of
//! an exponentially weighted least-squares fit, from its out-of-sample
//! residuals (docs/PLAN.md task 221 (c)).
//!
//! The fit is `β = B⁻¹ Σ ω z y`, with `z = (1, x − c)` -- the features about
//! an origin `c`, the first row's, which keeps the sums well conditioned
//! far from zero -- and `ω` each row's weight times the decay since it.
//! Its error is `B⁻¹ Σ ω z ε`, so its covariance is the sandwich
//!
//! ```text
//! B   = Σ ω z z'                                       the bread
//! M   = Σ_t Σ_s ω_t ω_s E[e_t e_s] z_t z_s'            the meat
//! Cov = B⁻¹ M B⁻¹
//! ```
//!
//! White's (1980) HC0 keeps the meat's diagonal, `Σ ω² e² z z'`; Newey and
//! West (1987) add each lag `l` up to `L` at Bartlett's weight `1 − l/(L+1)`:
//!
//! ```text
//! Γ_l = Σ_t ω_t ω_{t−l} e_t e_{t−l} z_t z_{t−l}'
//! M   = Γ_0 + Σ_{l=1..L} (1 − l/(L+1)) (Γ_l + Γ_l')
//! ```
//!
//! `t − l` is the `l`-th folded row before `t`. Each sum is kept as it
//! stands at the current row: on each step `B` decays by `λ`, `Γ_l` by
//! `λ²`, and each of the last `L` scores `u = ω e z` by `λ`, so the lag
//! products are those of the two rows' present weights. `e` is the row's
//! out-of-sample residual, the one the model had not learned, where the
//! classical sandwich has the in-sample residual of the final fit: larger
//! in expectation by its estimation error, `sqrt(1 + h)` on a row of
//! leverage `h`, which errs large while the fit is young and fades as it
//! settles. So the standard errors tend to read above the classical ones,
//! though not on every stream: run once on 1,500 rows over 50 seeds, the
//! ratio to statsmodels' ran 0.990-1.034 (HC0) and 0.985-1.059 (HAC).
//!
//! A fit's robust sandwich ([`Sandwich::with_cover`]) folds every row the
//! fit learns into `B`, and into `M` only a row with a residual from
//! readiness, each meat read over the share of the squared weight it
//! folded ([`Cover`]): the fit's error runs over every row it learned,
//! while a residual from before readiness carries the fit's warm-up.
//!
//! The covariance is mapped to the features' own units: the slopes are the
//! fit's, and the intercept `β_0 − c'β_x`, whose variance is
//! `v_00 − 2 c'v_0x + c'V_xx c`. With no decay and unit weights it is
//! `statsmodels`' `OLS.fit(cov_type="HC0")` and `cov_type="HAC"` with
//! `maxlags = L` on the same rows and residuals.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::solve::{KEPT_ORDER, Solves, factorize_kept, kept_work, solve_in, solve_kept};

thread_local! {
    /// A row's `z` and its score `u`, as [`Sandwich::update`] forms them:
    /// kept by the thread and written over, no part of any state.
    static ROW: std::cell::RefCell<(Vec<f64>, Vec<f64>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// The buffers a covariance is formed in ([`Sandwich::covariance`] and what
/// reads it), one set a thread, kept between calls and written over:
/// nothing in it is read between calls, so it is no part of any state.
#[derive(Default)]
struct CovScratch {
    solves: Solves,
    pos: Vec<usize>,
    bread: Vec<f64>,
    /// `B + 2P`, a refined fit's ([`Penalty::refined`]).
    twice: Vec<f64>,
    meat: Vec<f64>,
    col: Vec<f64>,
    left: Vec<f64>,
    left_t: Vec<f64>,
    v: Vec<f64>,
    out: Vec<f64>,
    c: Vec<f64>,
    row0: Vec<f64>,
    sub: Vec<f64>,
    x: Vec<f64>,
    /// The meat's factor where a window's meat is tested for positive
    /// definiteness ([`crate::positive_definite`]).
    pd: Vec<f64>,
    /// Meats read against one factor of the bread, end to end
    /// ([`Sandwich::sandwiches`]), and their covariances.
    meats: Vec<f64>,
    outs: Vec<f64>,
}

/// What a fit adds to the matrix it inverts, and how it solves against it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Penalty<'a> {
    /// The diagonal of `P`, in the layout `coef` reads and the bread's units
    /// ([`crate::OnlineModel::bread_penalty_into`]).
    pub diag: &'a [f64],
    /// Whether the fit takes a step of refinement against `P`. With `A = B +
    /// P` the fit of scores `b` is then `R b` with `R = A⁻¹ + A⁻¹PA⁻¹`, and its
    /// covariance `R M R'`. `R⁻¹ = A (B + 2P)⁻¹ A = B + P (B + 2P)⁻¹ P`, so it
    /// is the covariance of a fit whose penalty is `P (B + 2P)⁻¹ P`: about
    /// `P²/B` where the rows hold the coefficient, and `P/2` where they do not.
    pub refined: bool,
}

impl<'a, T: AsRef<[f64]> + ?Sized> From<&'a T> for Penalty<'a> {
    fn from(diag: &'a T) -> Self {
        Self {
            diag: diag.as_ref(),
            refined: false,
        }
    }
}

/// The largest order whose meats [`Sandwich::sandwiches`] solves together,
/// as right-hand sides of one solve: up to it, faer's triangular solve on
/// `3p` columns takes the same products to each column as on `p`, every
/// one of them under its small-product threshold.
const BATCH_MAX: usize = 16;

/// The `p × p` entries of the `d × d` row-major `m` at the positions `pos`
/// into `into`, row-major.
fn pick(m: &[f64], pos: &[usize], d: usize, into: &mut Vec<f64>) {
    into.clear();
    pick_append(m, pos, d, into);
}

/// [`pick`], appended to `into`.
fn pick_append(m: &[f64], pos: &[usize], d: usize, into: &mut Vec<f64>) {
    for &i in pos {
        let row = &m[i * d..(i + 1) * d];
        into.extend(pos.iter().map(|&j| row[j]));
    }
}

/// The `p × p` matrix `m` transposed, appended to `into`.
fn transpose_append(m: &[f64], p: usize, into: &mut Vec<f64>) {
    for j in 0..p {
        into.extend((0..p).map(|i| m[i * p + j]));
    }
}

thread_local! {
    /// Lent to a read and left here after it ([`with_cov`]), never borrowed:
    /// a read of 256 coefficients or more solves on the pool's threads, and
    /// a thread waiting there takes other work, another read among it.
    static COV: std::cell::Cell<Option<Box<CovScratch>>> = const { std::cell::Cell::new(None) };
}

/// `f` in this thread's [`CovScratch`], which a covariance of `order`
/// coefficients or more leaves empty: a thread keeps buffers for the orders
/// a bank usually reads, not for a thousand features'.
///
/// The scratch is taken out of the thread's cell for the call and set back
/// after it, so nothing is borrowed while `f` runs: a read that starts on
/// this thread meanwhile (a pool thread waiting in a parallel solve takes
/// other work) finds the cell empty and forms its own, which the first then
/// replaces.
fn with_cov<T>(order: usize, f: impl FnOnce(&mut CovScratch) -> T) -> T {
    let mut sc = COV.take().unwrap_or_default();
    let out = f(&mut sc);
    if order >= KEPT_ORDER {
        *sc = CovScratch::default();
    }
    COV.set(Some(sc));
    out
}

/// Which heteroskedasticity-consistent (HC) covariance estimator a [`Sandwich`]
/// reads (review 584, M10-4, M10-5). Each spelling names one quantity on
/// every spec:
///
/// - [`Self::Hc0`]: the meat `Σ ω² e² z z'` of the raw out-of-sample
///   residual `e`, 2.0.0's `se_coef_hc0`. For a least-squares fit `e` is the
///   in-sample residual over `1 − h`, so in MacKinnon and White's taxonomy
///   these are HC3's numbers: the conservative member, kept under the name
///   2.0.0 wrote it by.
/// - [`Self::Hc2`]: `Σ ω² (e / ε)² z z'`, `ε` the model's own error
///   inflation for the row, `ε² = 1 + h` the out-of-sample residual's
///   variance over the noise's under the fit as it is -- its weights, ridge,
///   window and solve cadence -- so `e² / ε²` is unbiased for the row's
///   noise variance wherever the inflation is (HC2's role). A divisor read
///   from the sandwich's own bread instead, `1 + g`, `g` the leverage under
///   the every-row unpenalized fit at the sandwich's half-life, holds only
///   where a row's weight is the inverse of its noise variance, which decay
///   weights are not: at a half-life of 20 rows the in-sample members read
///   0.77 (HC0), 0.83 (HC1) and 0.92 (HC2) of the coefficients' true
///   variance, and HC1's and HC3's spellings are not offered (HC3 is `hc0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RobustSeType {
    Hc0,
    Hc2,
    /// The cluster-robust member, `se_coef_cluster`: each session a
    /// cluster, the meat `Σ_g s_g s_g'` of the clusters' score sums
    /// ([`Sandwich::close_cluster`]).
    Cluster,
}

impl RobustSeType {
    /// Every HC variant in canonical order (the cluster member, which needs
    /// a session, is [`Self::Cluster`] beside them).
    pub const ALL: [Self; 2] = [Self::Hc0, Self::Hc2];

    /// The word a spec spells for this variant.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Hc0 => "hc0",
            Self::Hc2 => "hc2",
            Self::Cluster => "cluster",
        }
    }

    /// Parse a spec word into a variant.
    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "hc0" => Some(Self::Hc0),
            "hc2" => Some(Self::Hc2),
            "cluster" => Some(Self::Cluster),
            _ => None,
        }
    }
}

/// The `hc2` meat kept beside [`Sandwich`]'s out-of-sample one (`hc0`),
/// only where a spec asks for it, so a state without it keeps its bytes;
/// and, where a spec asks for them, the cluster member's sums and a
/// quantile fit's density ([`SandwichMore`]). `meat_hc2` is empty where
/// `hc2` is not asked for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct SandwichVariants {
    /// `Σ ω² (e / ε)² z z'`, row-major `d × d`.
    meat_hc2: Vec<f64>,
    /// Positive-weight rows folded into it: those whose inflation was read.
    meat_folded: u64,
    /// Skipped when absent, so a state of `hc2` alone keeps its bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    more: Option<Box<SandwichMore>>,
}

impl SandwichVariants {
    fn new(d: usize, hc2: bool) -> Self {
        Self {
            meat_hc2: if hc2 { vec![0.0; d * d] } else { Vec::new() },
            meat_folded: 0,
            more: None,
        }
    }

    fn has_shape(&self, d: usize, hc2: bool) -> bool {
        self.meat_hc2.len() == if hc2 { d * d } else { 0 }
            && self.meat_hc2.iter().all(|v| v.is_finite())
    }
}

/// The members beyond `hc2` ([`SandwichVariants::more`]), each present only
/// where the spec asks for it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct SandwichMore {
    cluster: Option<ClusterMeat>,
    density: Option<QuantileDensity>,
}

/// The cluster-robust meat (Liang and Zeger 1986; Arellano 1987): with
/// `s_g = Σ_{t∈g} ω_t e_t z_t` the score sum of cluster `g`,
///
/// ```text
/// M = Σ_g s_g s_g'
/// ```
///
/// Clusters arrive one after another (each session a cluster), so only the
/// open cluster's `s` is kept beside the closed clusters' sum, both at
/// their present weights: a row ages the closed sum by `λ²` and `s` by `λ`
/// and adds its score to `s`; closing the cluster adds `s s'` to the
/// closed sum. The meat a read takes is `closed + s s'`. Bounded by `d² +
/// d` numbers whatever the number of clusters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ClusterMeat {
    /// `Σ_{closed g} s_g s_g'`, row-major `d × d`.
    closed: Vec<f64>,
    /// The open cluster's `s`.
    open: Vec<f64>,
    /// Rows folded into the open cluster (0: none open).
    open_rows: u64,
    /// Clusters closed with a row in them.
    clusters: u64,
}

impl ClusterMeat {
    fn new(d: usize) -> Self {
        Self {
            closed: vec![0.0; d * d],
            open: vec![0.0; d],
            open_rows: 0,
            clusters: 0,
        }
    }

    fn has_shape(&self, d: usize) -> bool {
        self.closed.len() == d * d
            && self.open.len() == d
            && self.closed.iter().chain(&self.open).all(|v| v.is_finite())
    }

    fn age(&mut self, lam: f64) {
        let lam2 = lam * lam;
        self.closed.iter_mut().for_each(|v| *v *= lam2);
        self.open.iter_mut().for_each(|v| *v *= lam);
    }

    /// The meat a read takes: `closed + s s'`; `None` before a row.
    fn meat(&self) -> Option<Vec<f64>> {
        if self.open_rows == 0 && self.clusters == 0 {
            return None;
        }
        let d = self.open.len();
        let mut m = self.closed.clone();
        for i in 0..d {
            for j in 0..d {
                m[i * d + j] += self.open[i] * self.open[j];
            }
        }
        Some(m)
    }

    fn close(&mut self) {
        if self.open_rows == 0 {
            return;
        }
        let d = self.open.len();
        let fits =
            (0..d).all(|i| (self.closed[i * d + i] + self.open[i] * self.open[i]).is_finite());
        if fits {
            for i in 0..d {
                for j in 0..d {
                    self.closed[i * d + j] += self.open[i] * self.open[j];
                }
            }
            self.clusters = self.clusters.saturating_add(1);
        }
        self.open.iter_mut().for_each(|v| *v = 0.0);
        self.open_rows = 0;
    }
}

/// The octaves each residual sketch of a quantile fit's density keeps
/// either side of its quartiles ([`EwQuantile::bounded`]): residuals 16
/// times a quartile or a sixteenth of it fold into the end buckets, which
/// the quartiles do not read.
const QUARTILE_BAND_OCTAVES: u32 = 4;

/// The bytes [`QuantileDensity`] holds at most: two bounded sketches, each
/// at most `2 · 64 · band` buckets beside the two octaves its levels span,
/// and its few sums.
const QUANTILE_DENSITY_BYTES: u64 = 2 * (2 * 64 * QUARTILE_BAND_OCTAVES as u64 + 128) * 8 + 128;

/// A quantile fit's density of its errors at the quantile, `f(0)`, for its
/// sandwich (Powell 1991; Koenker 2005, §3.4): statsmodels' `QuantReg`
/// `vcov="robust"` with the Epanechnikov kernel and Hall and Sheather's
/// (1988) bandwidth,
///
/// ```text
/// h_n = n^(−1/3) Φ⁻¹(1 − α/2)^(2/3) (1.5 φ(Φ⁻¹(τ))² / (2 Φ⁻¹(τ)² + 1))^(1/3),   α = 0.05
/// h   = min(sd(y), IQR(e)/1.34) (Φ⁻¹(τ + h_n) − Φ⁻¹(τ − h_n))
/// f̂   = Σ ω K(e/h)/h / Σ ω,    K(u) = ¾ (1 − u²) on |u| ≤ 1
/// ```
///
/// read online: each row's term at the bandwidth of the rows up to it
/// (a recursive kernel estimate, Wolverton and Wagner 1969), `n` the rows'
/// Kish count, `sd(y)` their weighted standard deviation and `IQR(e)` the
/// out-of-sample residuals' quartiles, read from two sketches of `|e|`
/// (one each side of 0) at the levels the quantile's own share `τ` below 0
/// puts them: `Q(ℓ) = Q₊((ℓ − τ)/(1 − τ))` for `ℓ > τ`, `−Q₋((τ − ℓ)/τ)`
/// for `ℓ < τ`, 0 at `ℓ = τ`. A row while `τ ± h_n` is not inside `(0, 1)`
/// or the scale is not above 0 adds no term. The covariance is the
/// M-estimator's sandwich of the scores `ψ = τ − 1{e ≤ 0}` over `f̂`:
/// `B⁻¹ M B⁻¹ / f̂²`, `B = Σ ω z z'`, `M = Σ ω² ψ² z z'`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct QuantileDensity {
    tau: f64,
    /// `Σ ω K(e/h)/h` and `Σ ω` over the rows with a bandwidth.
    kde: f64,
    kde_w: f64,
    /// `Σ ω` and `Σ ω²` over every folded row, for the Kish count.
    w: f64,
    w2: f64,
    /// `y`'s weighted mean and `Σ ω (y − ȳ)²` (West's update).
    y_mean: f64,
    y_ss: f64,
    /// `e` above 0, and `|e|` at or below 0.
    pos: crate::EwQuantile,
    neg: crate::EwQuantile,
}

/// Hall and Sheather's bandwidth on the probability scale (statsmodels'
/// `hall_sheather`, `α = 0.05`), from the `libm` crate's functions.
fn hall_sheather(n: f64, tau: f64) -> f64 {
    use crate::special::ndtri;
    // Φ⁻¹(0.975)^(2/3).
    let z = ndtri(tau);
    let phi = libm::exp(-0.5 * z * z) / (2.0 * std::f64::consts::PI).sqrt();
    let num = 1.5 * phi * phi;
    let den = 2.0 * z * z + 1.0;
    let z975 = ndtri(0.975);
    libm::cbrt(z975 * z975) * libm::cbrt(num / den) / libm::cbrt(n)
}

/// The levels a quantile fit's residual sketches read, `(above 0, below
/// 0)`: each quartile on the side of 0 the share `τ` puts it.
fn quartile_levels(tau: f64) -> (Vec<f64>, Vec<f64>) {
    let (mut pos, mut neg) = (Vec::new(), Vec::new());
    for l in [0.25, 0.75] {
        if l > tau {
            pos.push((l - tau) / (1.0 - tau));
        } else if l < tau {
            neg.push((tau - l) / tau);
        }
    }
    (pos, neg)
}

impl QuantileDensity {
    fn new(tau: f64) -> Self {
        let (pos, neg) = quartile_levels(tau);
        let sketch = |levels: &[f64]| {
            // A side holding no quartile still keeps a sketch, at the median.
            let levels = if levels.is_empty() {
                &[0.5][..]
            } else {
                levels
            };
            crate::EwQuantile::bounded(levels, QUARTILE_BAND_OCTAVES)
                .expect("the levels are in (0, 1) and the band in range")
        };
        Self {
            tau,
            kde: 0.0,
            kde_w: 0.0,
            w: 0.0,
            w2: 0.0,
            y_mean: 0.0,
            y_ss: 0.0,
            pos: sketch(&pos),
            neg: sketch(&neg),
        }
    }

    fn has_shape(&self, tau: f64) -> bool {
        self.tau == tau
            && [
                self.kde,
                self.kde_w,
                self.w,
                self.w2,
                self.y_mean,
                self.y_ss,
            ]
            .iter()
            .all(|v| v.is_finite())
            && self.pos.has_shape()
            && self.neg.has_shape()
    }

    fn age(&mut self, lam: f64) {
        self.kde *= lam;
        self.kde_w *= lam;
        self.w *= lam;
        self.w2 *= lam * lam;
        self.y_ss *= lam;
        self.pos.age(lam);
        self.neg.age(lam);
    }

    /// The residuals' quartile at `l`, from the sketches.
    fn quartile(&self, l: f64) -> Option<f64> {
        let (pos, neg) = quartile_levels(self.tau);
        if l > self.tau {
            let i = pos
                .iter()
                .position(|&v| v == (l - self.tau) / (1.0 - self.tau))?;
            self.pos.get(i)
        } else if l < self.tau {
            let i = neg.iter().position(|&v| v == (self.tau - l) / self.tau)?;
            self.neg.get(i).map(|v| -v)
        } else {
            Some(0.0)
        }
    }

    /// The kernel's bandwidth at the rows folded so far, `None` where it
    /// has none (the type docs).
    fn bandwidth(&self) -> Option<f64> {
        let n = self.w * self.w / self.w2;
        let hn = hall_sheather(n, self.tau);
        let (lo, hi) = (self.tau - hn, self.tau + hn);
        if !(n.is_finite() && lo > 0.0 && hi < 1.0) {
            return None;
        }
        let sd = (self.y_ss / self.w).sqrt();
        let iqr = self.quartile(0.75)? - self.quartile(0.25)?;
        let scale = sd.min(iqr / 1.34);
        use crate::special::ndtri;
        let h = scale * (ndtri(hi) - ndtri(lo));
        (h > 0.0 && h.is_finite()).then_some(h)
    }

    /// One folded row: its out-of-sample residual `e`, its target `y`, the
    /// step's decay and its weight (positive; `e` and `y` finite).
    fn fold(&mut self, e: f64, y: f64, lam: f64, w: f64) {
        self.age(lam);
        self.w += w;
        self.w2 += w * w;
        // West's weighted mean and sum of squares.
        let d = y - self.y_mean;
        self.y_mean += d * (w / self.w);
        self.y_ss += w * d * (y - self.y_mean);
        if e > 0.0 {
            self.pos.add(e, w);
        } else {
            self.neg.add(-e, w);
        }
        if let Some(h) = self.bandwidth() {
            let u = e / h;
            let k = if u.abs() <= 1.0 {
                0.75 * (1.0 - u) * (1.0 + u)
            } else {
                0.0
            };
            let t = w * k / h;
            if (self.kde + t).is_finite() {
                self.kde += t;
                self.kde_w += w;
            }
        }
    }

    /// `f̂(0)`, `None` before a row with a bandwidth or while every term is
    /// 0.
    fn density(&self) -> Option<f64> {
        let f = self.kde / self.kde_w;
        (f > 0.0 && f.is_finite()).then_some(f)
    }
}

/// The sandwich of one slot's fit. See the module docs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sandwich {
    /// Features, and whether `z` leads with the intercept's 1.
    k: usize,
    intercept: bool,
    /// Newey and West's lags, `0` for HC0 alone.
    lags: usize,
    /// The origin the features are taken about: the first folded row's,
    /// empty before it (and always without an intercept, which cannot
    /// absorb a shift).
    origin: Vec<f64>,
    /// `B`, `Γ_0` and each `Γ_l`, row-major over `z`.
    bread: Vec<f64>,
    meat: Vec<f64>,
    gammas: Vec<Vec<f64>>,
    /// The last `lags` scores `u = ω e z`, newest first, at their present
    /// weights.
    ring: VecDeque<Vec<f64>>,
    /// Optional row-time HC0–HC2 state; skipped when absent, so pre-existing
    /// states keep identical bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    variants: Option<SandwichVariants>,
    /// A fit's robust sandwich's coverage sums ([`Cover`]), where its
    /// bread folds rows its meat does not; absent elsewhere (the
    /// calibration's and the specification tests' sandwiches), whose bytes
    /// it leaves as they were.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cover: Option<Cover>,
    /// Under a horizon on the clock, the lag part of the meat as the
    /// Bartlett kernel in time ([`crate::ClockLags`]), in place of the
    /// lags of rows: `M = Γ_0 + L`, `L = Σ_{s≠t} K((p_t − p_s)/B) u_t u_s'`.
    /// Absent otherwise, which writes nothing of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    clock: Option<Box<crate::ClockLags>>,
    /// Under a declared horizon of rows, the window the lags are read at
    /// ([`crate::HacKernel`]) beside Bartlett's, which the lags kept at
    /// twice the horizon still give as its floor. Absent for Bartlett's
    /// alone, which writes nothing of it. On the clock the lag part keeps
    /// the window's sum itself ([`crate::ClockLags::lagged_window`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    kernel: Option<crate::LagKernel>,
}

/// Which lag part a covariance reads: none (HC0), Bartlett's, or the
/// declared horizon's window where the sandwich keeps one (Bartlett's
/// where it does not).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lag {
    None,
    Bartlett,
    /// The window's meat as it stands: a coefficient's variance, floored
    /// by Bartlett's after ([`Sandwich::standard_errors`]).
    Window,
    /// The window's meat where it is positive definite, else Bartlett's: a
    /// Wald form's.
    WindowDefinite,
}

impl Lag {
    fn of(hac: bool) -> Self {
        if hac { Self::Bartlett } else { Self::None }
    }
}

/// The squared weights `Σ ω²` a fit's robust sandwich keeps beside its sums
/// (PLAN 622, schema 73), each decaying by `λ²`: over every row its bread
/// folds (`all`), over the rows its meat folds (`ready`) and over those
/// its `hc2` meat folds (`hc2`).
///
/// The fit's error is `B⁻¹ Σ ω z ε` over every row it learned, so the
/// bread is the fit's only if it folds each of them. A residual is the
/// noise only once the fit has settled: before it, it carries the fit's
/// warm-up (a prior's pull, a young fit's error), so the meat folds a row
/// only from readiness, and only a row with a residual. The meat of the
/// rows it did not fold is taken as the folded rows' per unit of squared
/// weight, so each meat is read times `all / ready` (`all / hc2`): the
/// ratio estimator of `Σ ω² σ² z z'` over every learned row. Where the meat
/// has no row and the bread has, there is no covariance; where neither
/// has, the scale is 1. A state of schema 72 or earlier has none and loads
/// with the three at 0, a scale of 1, its covariance at the load 2.1.0's
/// (rule 5's forty-seventh exception).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Cover {
    all: f64,
    ready: f64,
    hc2: f64,
    /// `Σ ω` over the rows the bread folds, at their present weights: the
    /// weight a fit's penalty on the means is read at in the bread's units
    /// ([`Sandwich::weight_sum`]), where the bread's first entry is not that
    /// sum. Absent otherwise, and in a state saved before it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    w: Option<f64>,
}

impl Cover {
    /// The scale a meat folded over squared weight `meat` is read at: `None`
    /// where it has no row and the bread has.
    fn scale(&self, meat: f64) -> Option<f64> {
        if meat > 0.0 {
            Some(self.all / meat)
        } else if self.all > 0.0 {
            None
        } else {
            Some(1.0)
        }
    }
}

/// What [`Sandwich::fold`] did with a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Folded {
    /// The bread and the meat took it.
    Meat,
    /// The bread alone took it; every sum but the density aged.
    Bread,
    /// Nothing took it; every sum aged.
    Aged,
}

impl Sandwich {
    /// An empty sandwich over `k` features, with or without an intercept,
    /// keeping `lags` lags (legacy out-of-sample HC0 / HAC only).
    pub fn new(k: usize, intercept: bool, lags: usize) -> Self {
        let d = k + usize::from(intercept);
        Self {
            k,
            intercept,
            lags,
            origin: Vec::new(),
            bread: vec![0.0; d * d],
            meat: vec![0.0; d * d],
            gammas: vec![vec![0.0; d * d]; lags],
            ring: VecDeque::with_capacity(lags),
            variants: None,
            cover: None,
            clock: None,
            kernel: None,
        }
    }

    /// This sandwich with its lags read at a declared horizon's window
    /// `kernel` beside Bartlett's (a [`crate::HacKernel::Bartlett`] window
    /// is Bartlett's alone, and keeps nothing): of rows, kept here; on the
    /// clock (after [`Self::with_clock`]), by the lag part
    /// ([`crate::ClockLags::with_window`]). Nothing without lags.
    #[must_use]
    pub fn with_kernel(mut self, kernel: crate::LagKernel) -> Self {
        if kernel.kernel == crate::HacKernel::Bartlett {
            return self;
        }
        if let Some(c) = self.clock.take() {
            self.clock = Some(Box::new(c.with_window(kernel.kernel)));
        } else if self.lags > 0 {
            self.kernel = Some(kernel);
        }
        self
    }

    /// The window of the lags of rows, where one is kept beside Bartlett's.
    pub fn kernel(&self) -> Option<crate::LagKernel> {
        self.kernel
    }

    /// The window the lag part on the clock is read at beside Bartlett's,
    /// where one is.
    pub fn clock_window(&self) -> Option<crate::HacKernel> {
        self.clock.as_deref()?.window()
    }

    /// Whether a window other than Bartlett's is read, of rows or on the
    /// clock: the reads then take Bartlett's as the floor.
    fn windowed(&self) -> bool {
        self.kernel.is_some()
            || self
                .clock
                .as_deref()
                .is_some_and(|c| c.lagged_window().is_some())
    }

    /// This sandwich with its lag part on the clock, `lags` (no lags of
    /// rows beside it).
    #[must_use]
    pub fn with_clock(mut self, lags: crate::ClockLags) -> Self {
        debug_assert_eq!(self.lags, 0);
        self.clock = Some(Box::new(lags));
        self
    }

    /// The lag part on the clock, where it is one.
    pub fn clock(&self) -> Option<&crate::ClockLags> {
        self.clock.as_deref()
    }

    /// The lag part on the clock, mutably.
    pub fn clock_mut(&mut self) -> Option<&mut crate::ClockLags> {
        self.clock.as_deref_mut()
    }

    /// The next row's place on the clock, for a row of weight above 0.
    pub fn hand_clock(&mut self, d_clock: f64, stamp: Option<crate::Stamp>) {
        if let Some(c) = self.clock.as_deref_mut() {
            c.hand(d_clock, stamp);
        }
    }

    /// Whether a restored sandwich's lag part on the clock is `fresh`'s
    /// form and settings, shaped to be read and folded: or both have none.
    pub fn clock_fits(&self, fresh: &Self) -> bool {
        if self.kernel != fresh.kernel {
            return false;
        }
        match (&self.clock, &fresh.clock) {
            (None, None) => true,
            (Some(a), Some(b)) => a.fits(b, self.dim()),
            _ => false,
        }
    }

    /// Take `fresh`'s lag part on the clock, empty, where this sandwich,
    /// saved before its horizon on the clock was read, has none: its sums
    /// go on, and the lags on the clock are folded from the next row.
    pub fn adopt_clock(&mut self, fresh: &Self) {
        self.clock = fresh.clock.as_ref().map(|c| Box::new(c.emptied()));
    }

    /// An empty sandwich of this one's settings: its members, its lags of
    /// rows or of the clock.
    pub fn emptied(&self) -> Self {
        let mut s = Self::new(self.k, self.intercept, self.lags);
        s.clock = self.clock.as_ref().map(|c| Box::new(c.emptied()));
        s.kernel = self.kernel;
        s
    }

    /// This sandwich as a fit's robust one, whose bread folds every row the
    /// fit learns and whose meat folds the rows from readiness
    /// ([`Self::update_scored_ready`], [`Cover`]).
    #[must_use]
    pub fn with_cover(mut self) -> Self {
        self.cover = Some(Cover::default());
        self
    }

    /// This fit's sandwich keeping `Σ ω` over the rows its bread folds
    /// ([`Self::weight_sum`]), where the bread's first entry is not that
    /// sum: through the origin, or a bread that weighs a row by its score's
    /// slope (Huber's). With an intercept and a bread of the weights alone
    /// it is that entry, to the bit, and nothing is kept. Only beside
    /// [`Self::with_cover`].
    #[must_use]
    pub fn with_weight_sum(mut self) -> Self {
        if let Some(c) = &mut self.cover {
            c.w = Some(0.0);
        }
        self
    }

    /// `Σ ω` over the rows the bread folds, at the sandwich's own weights:
    /// the sum a fit's penalty on the means is read at in the bread's
    /// units. Kept where [`Self::with_weight_sum`] keeps it; else the
    /// bread's first entry where that is the sum (a `least_squares` bread
    /// with an intercept), else `None`: a state saved before the sum was
    /// kept, whose bread is then read without the penalty.
    pub fn weight_sum(&self, least_squares: bool) -> Option<f64> {
        match self.cover.as_ref().and_then(|c| c.w) {
            Some(w) => Some(w),
            None => (least_squares && self.intercept)
                .then(|| self.bread.first().copied())
                .flatten(),
        }
    }

    /// A robust sandwich restored from a state of schema 72 or earlier,
    /// which kept no [`Cover`]: seeded at 0, a scale of 1, so its
    /// covariance at the load is the one it was saved with (rule 5's
    /// forty-seventh exception). Nothing where it has one.
    pub fn seed_cover(&mut self) {
        self.cover.get_or_insert_with(Cover::default);
    }

    /// Whether this sandwich keeps its coverage sums ([`Self::with_cover`]).
    pub fn has_cover(&self) -> bool {
        self.cover.is_some()
    }

    /// The lags kept.
    pub fn lags(&self) -> usize {
        self.lags
    }

    /// An empty sandwich keeping the members `types` names: the `hc2`
    /// meat beside the out-of-sample one where `types` holds
    /// [`RobustSeType::Hc2`], and nothing more otherwise (a sandwich of
    /// `hc0` alone is 2.0.0's, to the byte).
    pub fn with_types(k: usize, intercept: bool, lags: usize, types: &[RobustSeType]) -> Self {
        let mut s = Self::new(k, intercept, lags);
        let d = s.dim();
        let hc2 = types.contains(&RobustSeType::Hc2);
        if hc2 {
            s.variants = Some(SandwichVariants::new(d, true));
        }
        if types.contains(&RobustSeType::Cluster) {
            s.more_mut().cluster = Some(ClusterMeat::new(d));
        }
        s
    }

    /// This sandwich as a quantile fit's at level `tau` (in `(0, 1)`): its
    /// scores `ψ = τ − 1{e ≤ 0}` ([`Self::update_quantile`]) and every
    /// member's covariance over the density of its errors at the quantile
    /// squared ([`QuantileDensity`]).
    #[must_use]
    pub fn with_quantile(mut self, tau: f64) -> Self {
        self.more_mut().density = Some(QuantileDensity::new(tau));
        self
    }

    /// The members beyond `hc2`, made where there are none yet.
    fn more_mut(&mut self) -> &mut SandwichMore {
        let d = self.dim();
        let v = self
            .variants
            .get_or_insert_with(|| SandwichVariants::new(d, false));
        v.more.get_or_insert_with(|| {
            Box::new(SandwichMore {
                cluster: None,
                density: None,
            })
        })
    }

    /// Whether this is a quantile fit's sandwich ([`Self::with_quantile`]).
    pub fn is_quantile(&self) -> bool {
        self.more().is_some_and(|m| m.density.is_some())
    }

    fn more(&self) -> Option<&SandwichMore> {
        self.variants.as_ref()?.more.as_deref()
    }

    /// Heap bytes one `Sandwich` reserves for `(k, intercept, lags, types)`.
    pub fn state_bytes(
        k: usize,
        intercept: bool,
        lags: usize,
        types: Option<&[RobustSeType]>,
    ) -> u64 {
        let d = (k + usize::from(intercept)) as u64;
        let d2 = d.saturating_mul(d);
        let l = lags as u64;
        // Base: bread + meat + L * (gamma_l + ring score).
        let base_f64 = 2u64
            .saturating_mul(d2)
            .saturating_add(l.saturating_mul(d2.saturating_add(d)));
        let has = |t| types.is_some_and(|ts: &[RobustSeType]| ts.contains(&t));
        let mut extra_f64 = 0u64;
        if has(RobustSeType::Hc2) {
            extra_f64 = extra_f64.saturating_add(d2);
        }
        if has(RobustSeType::Cluster) {
            extra_f64 = extra_f64.saturating_add(d2).saturating_add(d);
        }
        base_f64.saturating_add(extra_f64).saturating_mul(8)
    }

    /// The bytes a quantile fit's density adds to [`Self::state_bytes`], at
    /// most.
    pub fn quantile_density_bytes() -> u64 {
        QUANTILE_DENSITY_BYTES
    }

    fn dim(&self) -> usize {
        self.k + usize::from(self.intercept)
    }

    /// Whether a restored sandwich is shaped as this configuration's: its
    /// sums sized for `z`, its lags and ring within them, every number
    /// finite.
    pub fn has_shape(&self, k: usize, intercept: bool, lags: usize) -> bool {
        self.has_shape_with_types(k, intercept, lags, None)
    }

    /// [`Self::has_shape`] checking the members `types` names too.
    pub fn has_shape_with_types(
        &self,
        k: usize,
        intercept: bool,
        lags: usize,
        types: Option<&[RobustSeType]>,
    ) -> bool {
        self.has_shape_full(k, intercept, lags, types, None)
    }

    /// [`Self::has_shape_with_types`] for a quantile fit's sandwich at
    /// level `tau` too (`None`: no quantile fit's).
    pub fn has_shape_full(
        &self,
        k: usize,
        intercept: bool,
        lags: usize,
        types: Option<&[RobustSeType]>,
        tau: Option<f64>,
    ) -> bool {
        let d = k + usize::from(intercept);
        let has = |t| types.is_some_and(|ts: &[RobustSeType]| ts.contains(&t));
        let (hc2, cluster) = (has(RobustSeType::Hc2), has(RobustSeType::Cluster));
        let more_ok = match self.more() {
            None => !cluster && tau.is_none(),
            Some(m) => {
                (m.cluster.is_some() || m.density.is_some())
                    && match &m.cluster {
                        None => !cluster,
                        Some(c) => cluster && c.has_shape(d),
                    }
                    && match (&m.density, tau) {
                        (None, None) => true,
                        (Some(q), Some(t)) => q.has_shape(t),
                        _ => false,
                    }
            }
        };
        let variants_ok = match &self.variants {
            None => !hc2 && !cluster && tau.is_none(),
            Some(v) => {
                v.has_shape(d, hc2) && (hc2 || v.more.is_some()) && (hc2 || v.meat_folded == 0)
            }
        };
        let cover_ok = self.cover.as_ref().is_none_or(|c| {
            [c.all, c.ready, c.hc2, c.w.unwrap_or(0.0)]
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0)
        });
        variants_ok
            && more_ok
            && cover_ok
            && self.k == k
            && self.intercept == intercept
            && self.lags == lags
            && (self.origin.is_empty() || self.origin.len() == k)
            && self.bread.len() == d * d
            && self.meat.len() == d * d
            && self.gammas.len() == lags
            && self.gammas.iter().all(|g| g.len() == d * d)
            && self.ring.len() <= lags
            && self.ring.iter().all(|u| u.len() == d)
            && self
                .bread
                .iter()
                .chain(&self.meat)
                .chain(self.gammas.iter().flatten())
                .chain(self.ring.iter().flatten())
                .chain(&self.origin)
                .all(|v| v.is_finite())
    }

    /// The clock moves on by a step whose decay is `lam`, with nothing
    /// folded: the sums keep their rows at their present weights.
    pub fn age(&mut self, lam: f64) {
        self.bread.iter_mut().for_each(|v| *v *= lam);
        if let Some(c) = &mut self.cover {
            c.all *= lam * lam;
            if let Some(w) = &mut c.w {
                *w *= lam;
            }
        }
        self.age_meat(lam);
        self.age_density(lam);
    }

    /// A quantile fit's density ages by `lam`; nothing without one.
    fn age_density(&mut self, lam: f64) {
        if let Some(q) = self
            .variants
            .as_mut()
            .and_then(|v| v.more.as_deref_mut())
            .and_then(|m| m.density.as_mut())
        {
            q.age(lam);
        }
    }

    /// Every sum but the bread's and the density's ages by `lam`: a row the
    /// bread folds and the meat does not ([`Cover`]).
    fn age_meat(&mut self, lam: f64) {
        let lam2 = lam * lam;
        if let Some(c) = &mut self.cover {
            c.ready *= lam2;
            c.hc2 *= lam2;
        }
        self.meat.iter_mut().for_each(|v| *v *= lam2);
        self.gammas.iter_mut().flatten().for_each(|v| *v *= lam2);
        self.ring.iter_mut().flatten().for_each(|v| *v *= lam);
        if let Some(c) = self.clock.as_deref_mut() {
            c.age(lam);
        }
        if let Some(v) = &mut self.variants {
            v.meat_hc2.iter_mut().for_each(|m| *m *= lam2);
            if let Some(c) = v.more.as_deref_mut().and_then(|m| m.cluster.as_mut()) {
                c.age(lam);
            }
        }
    }

    /// The open cluster is closed: the next row starts another (a session
    /// change). Nothing where the cluster member is not kept.
    pub fn close_cluster(&mut self) {
        if let Some(c) = self
            .variants
            .as_mut()
            .and_then(|v| v.more.as_deref_mut())
            .and_then(|m| m.cluster.as_mut())
        {
            c.close();
        }
    }

    /// A quantile fit's row ([`Self::with_quantile`]): its out-of-sample
    /// residual `e = y − pred` and its target `y`, folded at the score `ψ
    /// = τ − 1{e ≤ 0}` (statsmodels' `QuantReg` counts a residual of 0
    /// below), and the density's sums. A sandwich that is not a quantile
    /// fit's takes the row as [`Self::update`] does.
    pub fn update_quantile(&mut self, x: &[f64], e: f64, y: f64, lam: f64, w: f64) {
        self.update_quantile_ready(x, e, y, lam, w, true);
    }

    /// [`Self::update_quantile`] for a fit's robust sandwich ([`Cover`]):
    /// the row's bread folded whatever its residual, its score and density
    /// only where `ready` and it has a residual.
    pub fn update_quantile_ready(
        &mut self,
        x: &[f64],
        e: f64,
        y: f64,
        lam: f64,
        w: f64,
        ready: bool,
    ) {
        let Some(tau) = self.more().and_then(|m| m.density.as_ref()).map(|q| q.tau) else {
            return self.update_scored_ready(x, e, 1.0, lam, w, f64::NAN, ready);
        };
        let psi = if e > 0.0 { tau } else { tau - 1.0 };
        let psi = if e.is_finite() { psi } else { f64::NAN };
        // A row the bread alone takes folds its residual into the density
        // where it has one: the density is the errors' at the quantile, which
        // a residual from before readiness estimates too (PLAN 622). A row
        // nothing takes has aged every sum, the density's among them.
        if self.fold(x, psi, 1.0, lam, w, f64::NAN, ready) == Folded::Aged {
            return;
        }
        if let Some(q) = self
            .variants
            .as_mut()
            .and_then(|v| v.more.as_deref_mut())
            .and_then(|m| m.density.as_mut())
        {
            if e.is_finite() && y.is_finite() {
                q.fold(e, y, lam, w);
            } else {
                q.age(lam);
            }
        }
    }

    /// The rows behind this one are no longer adjacent to it -- a capped gap
    /// or a session change -- so none of them is a lag of the next.
    pub fn clear_lags(&mut self) {
        self.ring.clear();
        if let Some(c) = self.clock.as_deref_mut() {
            c.clear_lags();
        }
    }

    /// One row: its features, its out-of-sample residual, the step's decay
    /// and its weight. A residual or a feature that is not finite, or a
    /// weight of 0, only ages (CLAUDE.md hard rule 9), and so does a row
    /// whose score `u = w e z` or bread term `w z z'` would put a sum past
    /// `f64`: kept, its `inf` would stay in the sums for good.
    ///
    /// Each sum's decay and its row's term are one pass over it, `S ← λS +
    /// term`: the two roundings [`Self::age`] and an addition would make, in
    /// the same order, and the same bits, with the sums read once rather than
    /// twice. The row's `z` and `u` are written into buffers the thread
    /// keeps, and `u` goes on to the ring in the buffer of the score it
    /// pushes out, so a row allocates nothing for the ring once it is full.
    pub fn update(&mut self, x: &[f64], e: f64, lam: f64, w: f64) {
        self.update_inflated(x, e, lam, w, f64::NAN);
    }

    /// [`Self::update`] with the model's error inflation `ε` for the row,
    /// which the `hc2` meat divides the residual by (`e / ε`): a row whose
    /// inflation is not a number of at least 1 only ages that meat
    /// ([`RobustSeType::Hc2`]; review 584, M10-5).
    pub fn update_inflated(&mut self, x: &[f64], e: f64, lam: f64, w: f64, inflation: f64) {
        self.update_scored(x, e, 1.0, lam, w, inflation);
    }

    /// [`Self::update_inflated`] for an M-estimator (review 584, M10-3):
    /// the row's score `ψ` in place of its residual, and the bread's weight
    /// `ψ'` for it, so the sums are `B = Σ ω ψ' z z'` and `M = Σ ω² ψ² z z'`,
    /// the M-estimator's sandwich `B⁻¹ M B⁻¹`. Least squares is `ψ = e`,
    /// `ψ' = 1`; Huber's at cut `c` is `ψ = clamp(e, ±c)`, `ψ' = 1{|e| ≤ c}`.
    pub fn update_scored(
        &mut self,
        x: &[f64],
        e: f64,
        bread_w: f64,
        lam: f64,
        w: f64,
        inflation: f64,
    ) {
        self.fold(x, e, bread_w, lam, w, inflation, true);
    }

    /// [`Self::update_scored`] for a fit's robust sandwich ([`Cover`]): a
    /// row the fit learned is folded into the bread whether or not it has
    /// a residual, and into the meat only where `ready` and its residual
    /// `e` is finite. A sandwich that keeps no [`Cover`] is given one.
    #[allow(clippy::too_many_arguments)]
    pub fn update_scored_ready(
        &mut self,
        x: &[f64],
        e: f64,
        bread_w: f64,
        lam: f64,
        w: f64,
        inflation: f64,
        ready: bool,
    ) {
        self.seed_cover();
        if self.fold(x, e, bread_w, lam, w, inflation, ready) == Folded::Bread {
            self.age_density(lam);
        }
    }

    /// [`Self::update_scored`], `true` where the row's meat was folded and
    /// `false` where it only aged the meat's sums (and the bread's too,
    /// where the row folds nothing). Without a [`Cover`] a row the meat
    /// does not take folds nothing: the bread and the meat take the same
    /// rows, as every sandwich did before schema 73.
    #[allow(clippy::too_many_arguments)]
    fn fold(
        &mut self,
        x: &[f64],
        e: f64,
        bread_w: f64,
        lam: f64,
        w: f64,
        inflation: f64,
        ready: bool,
    ) -> Folded {
        let meat = ready && e.is_finite();
        if !((meat || self.cover.is_some())
            && bread_w.is_finite()
            && bread_w >= 0.0
            && w > 0.0
            && x.len() == self.k
            && x.iter().all(|v| v.is_finite()))
        {
            self.age(lam);
            return Folded::Aged;
        }
        if !meat {
            return self.fold_bread(x, bread_w, lam, w);
        }
        // The origin is the first folded row's, and again the first row's
        // after a decay that leaves every sum kept about it at 0 (a step of
        // `λ = 0`, or one the sums underflow across): the sums are then a
        // fresh sandwich's, so the row starts them about itself, as a fresh
        // one would, rather than about a row the fit has forgotten. Read on
        // the intercept's bread first, one product, so an ordinary row
        // tests no more.
        if self.intercept && (self.origin.is_empty() || self.forgotten(lam)) {
            self.origin.clear();
            self.origin.extend_from_slice(x);
        }
        let d = self.dim();
        crate::scratch::with_borrow_mut(&ROW, |(z, u)| {
            z.clear();
            if self.intercept {
                z.push(1.0);
                z.extend(x.iter().zip(&self.origin).map(|(v, c)| v - c));
            } else {
                z.extend_from_slice(x);
            }
            let we = w * e;
            u.clear();
            u.extend(z.iter().map(|v| we * v));
            // The bread and the meat are sums of positive semidefinite
            // terms, so each entry is bounded by its diagonal ones
            // (Cauchy-Schwarz), and each lag sum by the meat's diagonal at
            // the two rows' present weights: a finite diagonal after the row
            // keeps every sum finite (docs/PLAN.md task 270, review round 9
            // B-2). The diagonals are read as the decay leaves them.
            let lam2 = lam * lam;
            let wb = w * bread_w;
            let base_fits = (0..d).all(|i| {
                (self.bread[i * d + i] * lam + wb * z[i] * z[i]).is_finite()
                    && (self.meat[i * d + i] * lam2 + u[i] * u[i]).is_finite()
            });
            // The `hc2` meat's score is the row's over its inflation.
            let read = inflation.is_finite() && inflation >= 1.0;
            let hc2_read = read;
            let c = if read { 1.0 / inflation } else { 0.0 };
            let extra_fits = self.variants.as_ref().is_none_or(|v| {
                (!read
                    || v.meat_hc2.is_empty()
                    || (0..d).all(|i| {
                        let ui = c * u[i];
                        (v.meat_hc2[i * d + i] * lam2 + ui * ui).is_finite()
                    }))
                    && v.more
                        .as_ref()
                        .and_then(|m| m.cluster.as_ref())
                        .is_none_or(|cl| {
                            (0..d).all(|i| {
                                let si = cl.open[i] * lam + u[i];
                                (cl.closed[i * d + i] * lam2 + si * si).is_finite()
                            })
                        })
            });
            if !(base_fits && extra_fits) {
                self.age(lam);
                return Folded::Aged;
            }
            // A ring on the clock that would pass its cap refuses the row
            // before anything moves.
            if let Some(c) = self.clock.as_deref_mut()
                && !c.admits()
            {
                return Folded::Aged;
            }
            if let Some(v) = &mut self.variants {
                if let Some(cl) = v.more.as_deref_mut().and_then(|m| m.cluster.as_mut()) {
                    cl.closed.iter_mut().for_each(|m| *m *= lam2);
                    for (s, &ui) in cl.open.iter_mut().zip(u.iter()) {
                        *s = *s * lam + ui;
                    }
                    cl.open_rows = cl.open_rows.saturating_add(1);
                }
                // A quantile fit's density takes the row from its caller
                // ([`Self::update_quantile`]), its decay with it.
                if v.meat_hc2.is_empty() {
                    // No `hc2` member.
                } else if read {
                    for i in 0..d {
                        let ui = c * u[i];
                        let at = i * d..(i + 1) * d;
                        for (m, &uj) in v.meat_hc2[at].iter_mut().zip(u.iter()) {
                            *m = *m * lam2 + ui * (c * uj);
                        }
                    }
                    v.meat_folded = v.meat_folded.saturating_add(1);
                } else {
                    v.meat_hc2.iter_mut().for_each(|m| *m *= lam2);
                }
            }
            for i in 0..d {
                let (wz, ui) = (wb * z[i], u[i]);
                let at = i * d..(i + 1) * d;
                for (b, &zj) in self.bread[at.clone()].iter_mut().zip(z.iter()) {
                    *b = *b * lam + wz * zj;
                }
                for (m, &uj) in self.meat[at].iter_mut().zip(u.iter()) {
                    *m = *m * lam2 + ui * uj;
                }
            }
            for (l, g) in self.gammas.iter_mut().enumerate() {
                match self.ring.get_mut(l) {
                    Some(back) => {
                        // The score as the step's decay leaves it.
                        back.iter_mut().for_each(|v| *v *= lam);
                        for (i, &ui) in u.iter().enumerate() {
                            for (g, &bj) in g[i * d..(i + 1) * d].iter_mut().zip(back.iter()) {
                                *g = *g * lam2 + ui * bj;
                            }
                        }
                    }
                    None => g.iter_mut().for_each(|v| *v *= lam2),
                }
            }
            if let Some(c) = self.clock.as_deref_mut() {
                c.age(lam);
                c.fold(u);
            }
            if self.lags > 0 {
                let mut kept = if self.ring.len() >= self.lags {
                    self.ring.pop_back().unwrap_or_default()
                } else {
                    Vec::with_capacity(d)
                };
                kept.clear();
                kept.extend_from_slice(u);
                self.ring.push_front(kept);
            }
            if let Some(c) = &mut self.cover {
                let w2 = w * w;
                c.all = c.all * lam2 + w2;
                c.ready = c.ready * lam2 + w2;
                if let Some(s) = &mut c.w {
                    *s = *s * lam + w;
                }
                c.hc2 = if hc2_read {
                    c.hc2 * lam2 + w2
                } else {
                    c.hc2 * lam2
                };
            }
            Folded::Meat
        })
    }

    /// A row the bread folds and the meat does not ([`Cover`]): the bread
    /// takes `w b z z'` and `w²`, and every other sum but a quantile fit's
    /// density ages, which its caller folds or ages. A bread past `f64`
    /// only ages, every sum, as [`Self::fold`]'s rows do.
    fn fold_bread(&mut self, x: &[f64], bread_w: f64, lam: f64, w: f64) -> Folded {
        if self.intercept && self.origin.is_empty() {
            self.origin = x.to_vec();
        }
        let d = self.dim();
        let wb = w * bread_w;
        crate::scratch::with_borrow_mut(&ROW, |(z, _)| {
            z.clear();
            if self.intercept {
                z.push(1.0);
                z.extend(x.iter().zip(&self.origin).map(|(v, c)| v - c));
            } else {
                z.extend_from_slice(x);
            }
            if !(0..d).all(|i| (self.bread[i * d + i] * lam + wb * z[i] * z[i]).is_finite()) {
                self.age(lam);
                return Folded::Aged;
            }
            for i in 0..d {
                let wz = wb * z[i];
                for (b, &zj) in self.bread[i * d..(i + 1) * d].iter_mut().zip(z.iter()) {
                    *b = *b * lam + wz * zj;
                }
            }
            if let Some(c) = &mut self.cover {
                c.all = c.all * (lam * lam) + w * w;
                if let Some(s) = &mut c.w {
                    *s = *s * lam + w;
                }
            }
            self.age_meat(lam);
            Folded::Bread
        })
    }

    /// Whether a decay by `lam` leaves every sum kept about the origin at 0:
    /// the bread, the meat, each lag sum and score, the `hc2` meat and the
    /// cluster sums. The intercept's bread, `Σ ω ψ'`, is read first.
    fn forgotten(&self, lam: f64) -> bool {
        if self.bread.first().is_none_or(|b| b * lam != 0.0) {
            return false;
        }
        let lam2 = lam * lam;
        let none = |v: &[f64], f: f64| v.iter().all(|x| x * f == 0.0);
        none(&self.bread, lam)
            && none(&self.meat, lam2)
            && self.gammas.iter().all(|g| none(g, lam2))
            && self.ring.iter().all(|u| none(u, lam))
            && self.variants.as_ref().is_none_or(|v| {
                none(&v.meat_hc2, lam2)
                    && v.more
                        .as_ref()
                        .and_then(|m| m.cluster.as_ref())
                        .is_none_or(|c| none(&c.closed, lam2) && none(&c.open, lam))
            })
    }

    /// The covariance of the coefficients over the features `idx`
    /// (positions in `x`), in the features' own units -- the intercept
    /// first where there is one, then each of `idx` -- with Newey and
    /// West's lags (`hac`) or HC0's diagonal alone, `p × p` row-major.
    /// `None` until a row is folded, and while the bread over `idx` does not
    /// factorize: fewer rows than coefficients, or a feature with no spread.
    pub fn covariance(&self, idx: &[usize], hac: bool) -> Option<Vec<f64>> {
        let scale = self.ready_scale()?;
        let lag = if hac { Lag::WindowDefinite } else { Lag::None };
        with_cov(idx.len() + usize::from(self.intercept), |sc| {
            self.covariance_with_meat(sc, idx, &self.meat, lag, false, None)?;
            if scale != 1.0 {
                sc.out.iter_mut().for_each(|v| *v *= scale);
            }
            Some(sc.out.clone())
        })
    }

    /// Covariance of the coefficients over `idx` for a specific row-time HC
    /// variant (`HC0*`–`HC3*`), in the features' own units (`p × p` row-major).
    pub fn covariance_of(&self, idx: &[usize], kind: RobustSeType) -> Option<Vec<f64>> {
        let p = idx.len() + usize::from(self.intercept);
        let (meat, scale) = self.variant_meat_and_scale(kind, p)?;
        with_cov(p, |sc| {
            self.covariance_with_meat(sc, idx, &meat, Lag::None, false, None)?;
            if scale != 1.0 {
                for v in &mut sc.out {
                    *v *= scale;
                }
            }
            Some(sc.out.clone())
        })
    }

    /// Resolve the meat slice and scalar multiplier for a row-time HC variant.
    fn variant_meat_and_scale(
        &self,
        kind: RobustSeType,
        _p: usize,
    ) -> Option<(std::borrow::Cow<'_, [f64]>, f64)> {
        use std::borrow::Cow;
        match kind {
            RobustSeType::Hc0 => Some((Cow::Borrowed(&self.meat), self.ready_scale()?)),
            RobustSeType::Hc2 => {
                let v = self.variants.as_ref()?;
                let scale = match &self.cover {
                    None => 1.0,
                    Some(c) => c.scale(c.hc2)?,
                };
                (v.meat_folded > 0 && !v.meat_hc2.is_empty())
                    .then_some((Cow::Borrowed(v.meat_hc2.as_slice()), scale))
            }
            RobustSeType::Cluster => Some((
                Cow::Owned(self.more()?.cluster.as_ref()?.meat()?),
                self.ready_scale()?,
            )),
        }
    }

    /// The scale the out-of-sample meat, its lag sums and the cluster meat
    /// are read at ([`Cover::scale`]): 1 without a [`Cover`].
    fn ready_scale(&self) -> Option<f64> {
        match &self.cover {
            None => Some(1.0),
            Some(c) => c.scale(c.ready),
        }
    }

    /// [`Self::covariance`] into `sc.out`, in `sc`'s buffers: each matrix
    /// is written over one the thread kept, the lag sums are read where
    /// they lie rather than picked out into a matrix each, and the bread's
    /// factor serves both solves. The arithmetic is that of the allocating
    /// form, operation for operation. `centred` leaves the intercept about
    /// the features' origin, the frame the sums are kept in, rather than
    /// moving it to the features' own units.
    fn covariance_in(
        &self,
        sc: &mut CovScratch,
        idx: &[usize],
        hac: bool,
        centred: bool,
    ) -> Option<()> {
        let lag = if hac { Lag::WindowDefinite } else { Lag::None };
        self.covariance_with_meat(sc, idx, &self.meat, lag, centred, None)
    }

    /// The lag part `lag` reads, added to `meat` over the positions `pos`
    /// (`p` of them): each lag sum at its weight, Bartlett's `1 − l/(L+1)`
    /// or the window's, or on the clock its one symmetric sum.
    fn add_lags(&self, pos: &[usize], meat: &mut [f64], p: usize, lag: Lag) {
        let d = self.dim();
        let window = match lag {
            Lag::None => return,
            Lag::Bartlett => None,
            Lag::Window | Lag::WindowDefinite => self.kernel,
        };
        let lags = self.lags as f64;
        for (l, g) in self.gammas.iter().enumerate() {
            let b = match window {
                None => 1.0 - (l + 1) as f64 / (lags + 1.0),
                Some(k) => k.weight(l + 1, self.lags),
            };
            if b == 0.0 {
                continue;
            }
            // Entries `(i, j)` and `(j, i)` add the one number `b (g_ij +
            // g_ji)`: a sum of the same two terms either way round.
            for i in 0..p {
                for j in 0..=i {
                    let t = b * (g[pos[i] * d + pos[j]] + g[pos[j] * d + pos[i]]);
                    meat[i * p + j] += t;
                    if j != i {
                        meat[j * p + i] += t;
                    }
                }
            }
        }
        // On the clock the lag part is one symmetric sum, kept whole.
        if let Some(c) = self.clock.as_deref() {
            let l = match lag {
                Lag::Window | Lag::WindowDefinite => c.lagged_window().unwrap_or(c.lagged()),
                _ => c.lagged(),
            };
            for i in 0..p {
                for j in 0..p {
                    meat[i * p + j] += l[pos[i] * d + pos[j]];
                }
            }
        }
    }

    /// The features of `idx` the fit is free to move: all but those `pen`
    /// holds, by an infinite penalty. A held coefficient has no error, and its
    /// column may be another's copy or never move, in which case the bread
    /// over it is singular but for its rounding, whose inverse is no variance.
    fn free<'a>(
        &self,
        idx: &'a [usize],
        pen: Option<Penalty<'_>>,
    ) -> std::borrow::Cow<'a, [usize]> {
        let off = usize::from(self.intercept);
        let held = |i: usize| pen.is_some_and(|p| p.diag.get(i + off) == Some(&f64::INFINITY));
        if idx.iter().any(|&i| held(i)) {
            idx.iter().copied().filter(|&i| !held(i)).collect()
        } else {
            std::borrow::Cow::Borrowed(idx)
        }
    }

    /// The penalty `pen` (the layout `coef` reads, the bread's units) added
    /// to `bread`, the `p × p` bread over `pos`, in the frame the sums are
    /// kept in. For a quantile fit, the fit's Hessian is `f (B + P)`, and
    /// [`Self::sandwiches`] multiplies the covariance by `1 / f²`, so `pen`
    /// enters `B + P` directly in Gram units without dividing by `f`.
    /// `None` where `pen` is not one entry a coefficient.
    fn add_penalty(&self, bread: &mut [f64], pos: &[usize], pen: &[f64]) -> Option<()> {
        if pen.len() != self.dim() {
            return None;
        }
        let p = pos.len();
        let p0 = if self.intercept { pen[0] } else { 0.0 };
        // The origin of each position's feature, 0 for the intercept's.
        let c = |i: usize| {
            if self.intercept && i > 0 {
                self.origin.get(i - 1).copied().unwrap_or(0.0)
            } else {
                0.0
            }
        };
        for (a, &i) in pos.iter().enumerate() {
            bread[a * p + a] += pen[i];
            if p0 == 0.0 {
                continue;
            }
            // `p₀ (θ₀ − c'θ)²`: `−p₀ c` against the intercept and `p₀ c c'`
            // among the slopes, the diagonal's `p₀` added above.
            for (b, &j) in pos.iter().enumerate() {
                let t = match (i, j) {
                    (0, 0) => 0.0,
                    (0, j) => -p0 * c(j),
                    (i, 0) => -p0 * c(i),
                    (i, j) => p0 * c(i) * c(j),
                };
                bread[a * p + b] += t;
            }
        }
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn covariance_with_meat(
        &self,
        sc: &mut CovScratch,
        idx: &[usize],
        meat_src: &[f64],
        lag: Lag,
        centred: bool,
        pen: Option<Penalty<'_>>,
    ) -> Option<()> {
        let p = self.bread_over(sc, idx, pen)?;
        let CovScratch {
            pos, meat, col, pd, ..
        } = sc;
        pick(meat_src, pos, self.dim(), meat);
        let lag = match lag {
            Lag::Window | Lag::WindowDefinite if !self.windowed() => Lag::Bartlett,
            l => l,
        };
        if lag == Lag::WindowDefinite {
            #[cfg(test)]
            DEFINITE_TESTS.set(DEFINITE_TESTS.get() + 1);
            // The window's meat where it is positive definite; Bartlett's
            // where not, which is by construction (module docs of
            // `hac_kernel`).
            col.clear();
            col.extend_from_slice(meat);
            self.add_lags(pos, meat, p, Lag::Window);
            if !crate::positive_definite(meat, p, pd) {
                meat.clear();
                meat.extend_from_slice(col);
                self.add_lags(pos, meat, p, Lag::Bartlett);
            }
        } else {
            self.add_lags(pos, meat, p, lag);
        }
        self.sandwich_of_meat(sc, idx, p, centred)
    }

    /// The bread over `idx` (with the fit's penalty `pen`) picked into
    /// `sc.bread`, its positions into `sc.pos`, and factorized into the
    /// solve kept for order `p`, which it returns: `None` where it does not
    /// factorize. The factor serves every meat read after it
    /// ([`Self::sandwich_of_meat`]).
    fn bread_over(
        &self,
        sc: &mut CovScratch,
        idx: &[usize],
        pen: Option<Penalty<'_>>,
    ) -> Option<usize> {
        let off = usize::from(self.intercept);
        let CovScratch {
            solves,
            pos,
            bread,
            twice,
            col,
            left,
            ..
        } = sc;
        pos.clear();
        pos.extend((0..off).chain(idx.iter().map(|&i| i + off)));
        let p = pos.len();
        if p == 0 {
            return None;
        }
        pick(&self.bread, pos, self.dim(), bread);
        match pen {
            Some(Penalty { diag, refined }) if refined => {
                // `P (B + 2P)⁻¹ P` ([`Penalty::refined`]).
                let p0 = if self.intercept { *diag.first()? } else { 0.0 };
                debug_assert!(p0 == 0.0, "a refined fit's intercept is free");
                twice.clear();
                twice.extend_from_slice(bread);
                self.add_penalty(twice, pos, diag)?;
                self.add_penalty(twice, pos, diag)?;
                let work = kept_work(solves, p, p);
                if factorize_kept(twice, p, work)? != 0 {
                    return None;
                }
                let at = |a: usize| diag[pos[a]];
                col.clear();
                col.resize(p * p, 0.0);
                (0..p).for_each(|a| col[a * p + a] = at(a));
                solve_kept(col, p, p, work, left);
                for a in 0..p {
                    for b in 0..=a {
                        let t = 0.5 * (at(a) * left[b * p + a] + at(b) * left[a * p + b]);
                        bread[a * p + b] += t;
                        if b != a {
                            bread[b * p + a] += t;
                        }
                    }
                }
            }
            Some(pen) => self.add_penalty(bread, pos, pen.diag)?,
            None => {}
        }
        let work = kept_work(solves, p, p);
        if factorize_kept(bread, p, work)? != 0 {
            return None;
        }
        Some(p)
    }

    /// `B⁻¹ M B⁻¹` into `sc.out`, `M` the `p × p` meat in `sc.meat` and
    /// `B` the bread [`Self::bread_over`] factorized, symmetrized; with the
    /// intercept moved to the features' own units unless `centred`.
    fn sandwich_of_meat(
        &self,
        sc: &mut CovScratch,
        idx: &[usize],
        p: usize,
        centred: bool,
    ) -> Option<()> {
        sc.meats.clear();
        sc.meats.extend_from_slice(&sc.meat);
        self.sandwiches(sc, idx, p, 1, centred)?;
        std::mem::swap(&mut sc.out, &mut sc.outs);
        Some(())
    }

    /// [`Self::sandwich_of_meat`] of each of the `n` meats laid end to end
    /// in `sc.meats` (`p × p` row-major each), into `sc.outs` in the same
    /// layout, against the one factor of the bread. Each meat's columns are
    /// solved beside the others', as many right-hand sides of one solve:
    /// each right-hand side is its own column in faer's triangular solve,
    /// and its products reach each entry of one column by the same sum
    /// whatever the columns beside it, up to an order of [`BATCH_MAX`]
    /// (`solve::tests`' `many_right_hand_sides_solve_as_each_alone`); past
    /// it each meat is solved alone.
    fn sandwiches(
        &self,
        sc: &mut CovScratch,
        idx: &[usize],
        p: usize,
        n: usize,
        centred: bool,
    ) -> Option<()> {
        let CovScratch {
            solves,
            meats,
            col,
            left,
            left_t,
            v,
            outs,
            c,
            row0,
            ..
        } = sc;
        let pp = p * p;
        let work = kept_work(solves, p, p);
        // `B⁻¹ M B⁻¹`: the meat's columns solved, transposed (`M B⁻¹`, `M`
        // symmetric), and solved again. Column-major in and out.
        col.clear();
        for m in meats.chunks_exact(pp).take(n) {
            transpose_append(m, p, col);
        }
        if n == 1 || p <= BATCH_MAX {
            solve_kept(col, p, n * p, work, left);
        } else {
            left.clear();
            for m in 0..n {
                #[cfg(test)]
                SOLVED_ALONE.with(|c| c.set(c.get() + 1));
                solve_kept(&col[m * pp..(m + 1) * pp], p, p, work, v);
                left.extend_from_slice(v);
            }
        }
        left_t.clear();
        for m in left.chunks_exact(pp) {
            transpose_append(m, p, left_t);
        }
        if n == 1 || p <= BATCH_MAX {
            solve_kept(left_t, p, n * p, work, v);
        } else {
            v.clear();
            for m in 0..n {
                #[cfg(test)]
                SOLVED_ALONE.with(|c| c.set(c.get() + 1));
                solve_kept(&left_t[m * pp..(m + 1) * pp], p, p, work, left);
                v.extend_from_slice(left);
            }
        }
        // A quantile fit's covariance is over its errors' density at the
        // quantile squared ([`QuantileDensity`]); none before it has one.
        let over = match self.more().and_then(|m| m.density.as_ref()) {
            Some(q) => {
                let f = q.density()?;
                1.0 / (f * f)
            }
            None => 1.0,
        };
        if self.intercept && !centred {
            c.clear();
            c.push(0.0);
            c.extend(
                idx.iter()
                    .map(|&i| self.origin.get(i).copied().unwrap_or(0.0)),
            );
        }
        outs.clear();
        for v in v.chunks_exact(pp) {
            let at = outs.len();
            // Column-major `v`: entry (i, j) at `j·p + i`; symmetric.
            for i in 0..p {
                for j in 0..p {
                    outs.push(0.5 * (v[j * p + i] + v[i * p + j]) * over);
                }
            }
            if self.intercept && !centred {
                // The intercept in the features' own units is `β₀ − c'β_x`:
                // `T V T'` with `T = [[1, −c'], [0, I]]`.
                let out = &mut outs[at..at + pp];
                // Row 0 of `T V`: `v_0j − Σ_a c_a v_aj`.
                row0.clear();
                row0.extend(
                    (0..p).map(|j| out[j] - (1..p).map(|a| c[a] * out[a * p + j]).sum::<f64>()),
                );
                let v00 = row0[0] - (1..p).map(|b| c[b] * row0[b]).sum::<f64>();
                for j in 1..p {
                    out[j] = row0[j];
                    out[j * p] = row0[j];
                }
                out[0] = v00;
            }
        }
        Some(())
    }

    /// Each coefficient's variance under the window, floored by Bartlett's
    /// (module docs of `hac_kernel`), into `sc.out` (its diagonal; the rest
    /// is the window's). One bread, factorized once, and one pass over the
    /// lag sums, which build both meats; each is then read as
    /// [`Self::covariance_with_meat`] reads it alone, to the bit.
    fn floored_covariance(
        &self,
        sc: &mut CovScratch,
        idx: &[usize],
        pen: Option<Penalty<'_>>,
    ) -> Option<()> {
        let p = self.bread_over(sc, idx, pen)?;
        self.floored_after_bread(sc, idx, p)
    }

    /// [`Self::floored_covariance`] against the bread [`Self::bread_over`]
    /// left factorized for order `p`.
    fn floored_after_bread(&self, sc: &mut CovScratch, idx: &[usize], p: usize) -> Option<()> {
        sc.meats.clear();
        self.push_floored_meats(sc, p);
        self.sandwiches(sc, idx, p, 2, false)?;
        Self::floor_of(sc, p, 0);
        Some(())
    }

    /// Bartlett's meat and then the window's, from one pass over the lag
    /// sums, appended to `sc.meats`.
    fn push_floored_meats(&self, sc: &mut CovScratch, p: usize) {
        #[cfg(test)]
        FLOORED_PAIRS.set(FLOORED_PAIRS.get() + 1);
        let pp = p * p;
        let CovScratch { pos, meats, .. } = sc;
        let at = meats.len();
        pick_append(&self.meat, pos, self.dim(), meats);
        meats.extend_from_within(at..at + pp);
        let (bartlett, window) = meats[at..].split_at_mut(pp);
        self.add_lags_both(pos, bartlett, window, p);
    }

    /// The window's covariance (`sc.outs`' block `at + 1`), each diagonal
    /// entry floored by Bartlett's (block `at`), into `sc.out`.
    fn floor_of(sc: &mut CovScratch, p: usize, at: usize) {
        let pp = p * p;
        sc.out.clear();
        sc.out
            .extend_from_slice(&sc.outs[(at + 1) * pp..(at + 2) * pp]);
        for a in 0..p {
            let b = sc.outs[at * pp + a * p + a];
            let v = &mut sc.out[a * p + a];
            if !(v.is_nan() || b.is_nan()) {
                *v = v.max(b);
            }
        }
    }

    /// [`Self::add_lags`] under Bartlett's weights into `bartlett` and the
    /// window's into `window`, in one pass over the lag sums: each entry
    /// takes the same terms in the same order as `add_lags` adds them.
    fn add_lags_both(&self, pos: &[usize], bartlett: &mut [f64], window: &mut [f64], p: usize) {
        let d = self.dim();
        let lags = self.lags as f64;
        let kernel = self.kernel;
        for (l, g) in self.gammas.iter().enumerate() {
            let b = 1.0 - (l + 1) as f64 / (lags + 1.0);
            let w = match kernel {
                Some(k) => k.weight(l + 1, self.lags),
                None => b,
            };
            if b == 0.0 && w == 0.0 {
                continue;
            }
            for i in 0..p {
                for j in 0..=i {
                    let s = g[pos[i] * d + pos[j]] + g[pos[j] * d + pos[i]];
                    if b != 0.0 {
                        let t = b * s;
                        bartlett[i * p + j] += t;
                        if j != i {
                            bartlett[j * p + i] += t;
                        }
                    }
                    if w != 0.0 {
                        let t = w * s;
                        window[i * p + j] += t;
                        if j != i {
                            window[j * p + i] += t;
                        }
                    }
                }
            }
        }
        if let Some(c) = self.clock.as_deref() {
            let lb = c.lagged();
            let lw = c.lagged_window().unwrap_or(lb);
            for i in 0..p {
                for j in 0..p {
                    bartlett[i * p + j] += lb[pos[i] * d + pos[j]];
                    window[i * p + j] += lw[pos[i] * d + pos[j]];
                }
            }
        }
    }

    /// The standard errors of the coefficients over the features `idx`
    /// (positions in `x`), in the layout `coef` reads -- the intercept
    /// first where there is one, then each of the `k` features, NaN for one
    /// outside `idx` -- with Newey and West's lags (`hac`) or HC0's
    /// diagonal alone. `None` as [`Self::covariance`] is.
    pub fn standard_errors(&self, idx: &[usize], hac: bool) -> Option<Vec<f64>> {
        self.standard_errors_penalized(idx, hac, None)
    }

    /// [`Self::standard_errors`] with the fit's penalty `pen` added to the
    /// bread: `(B + P)⁻¹ M (B + P)⁻¹`, or a refined fit's ([`Penalty`]), `pen`
    /// the diagonal of `P` in the
    /// layout `coef` reads and the bread's units, a sum over rows at the
    /// sandwich's own weights ([`Self::weight_sum`]). In the frame the sums
    /// are kept in, about the features' origin `c`, a penalty `p₀` on the
    /// intercept is `p₀ (θ₀ − c'θ)²`, so it adds off the diagonal too. An
    /// infinite one holds the coefficient, whose error is NaN and which the
    /// others' are read without.
    pub fn standard_errors_penalized(
        &self,
        idx: &[usize],
        hac: bool,
        pen: Option<Penalty<'_>>,
    ) -> Option<Vec<f64>> {
        let idx = &*self.free(idx, pen);
        let off = usize::from(self.intercept);
        let p = idx.len() + off;
        let scale = self.ready_scale()?;
        with_cov(p, |sc| {
            if hac && self.windowed() {
                // Each coefficient's variance is the larger of the window's
                // and Bartlett's (module docs of `hac_kernel`).
                self.floored_covariance(sc, idx, pen)?;
            } else {
                self.covariance_with_meat(sc, idx, &self.meat, Lag::of(hac), false, pen)?;
            }
            self.diag_se(&sc.out, idx, scale)
        })
    }

    /// [`Self::standard_errors_penalized`] without lags and, where `hac`,
    /// with them: the two reads of one row against one factor of the bread,
    /// each to the bit what its own call returns.
    pub fn standard_errors_both(
        &self,
        idx: &[usize],
        hac: bool,
        pen: Option<Penalty<'_>>,
    ) -> (Option<Vec<f64>>, Option<Vec<f64>>) {
        let idx = &*self.free(idx, pen);
        let off = usize::from(self.intercept);
        let Some(scale) = self.ready_scale() else {
            return (None, None);
        };
        with_cov(idx.len() + off, |sc| {
            let Some(p) = self.bread_over(sc, idx, pen) else {
                return (None, None);
            };
            let (d, pp) = (self.dim(), p * p);
            sc.meats.clear();
            pick_append(&self.meat, &sc.pos, d, &mut sc.meats);
            let windowed = hac && self.windowed();
            if windowed {
                self.push_floored_meats(sc, p);
            } else if hac {
                let CovScratch { pos, meats, .. } = &mut *sc;
                meats.extend_from_within(0..pp);
                self.add_lags(pos, &mut meats[pp..], p, Lag::Bartlett);
            }
            let n = 1 + usize::from(hac) + usize::from(windowed);
            if self.sandwiches(sc, idx, p, n, false).is_none() {
                return (None, None);
            }
            let plain = self.diag_se(&sc.outs[..pp], idx, scale);
            if !hac {
                return (plain, None);
            }
            if windowed {
                Self::floor_of(sc, p, 1);
            } else {
                sc.out.clear();
                sc.out.extend_from_slice(&sc.outs[pp..2 * pp]);
            }
            (plain, self.diag_se(&sc.out, idx, scale))
        })
    }

    /// Standard errors over `idx` for a specific row-time HC variant
    /// (`HC0*`–`HC3*`), laid out like `coef`.
    pub fn standard_errors_of(&self, idx: &[usize], kind: RobustSeType) -> Option<Vec<f64>> {
        self.standard_errors_of_penalized(idx, kind, None)
    }

    /// [`Self::standard_errors_of`] with the fit's penalty `pen`, as
    /// [`Self::standard_errors_penalized`] reads it.
    pub fn standard_errors_of_penalized(
        &self,
        idx: &[usize],
        kind: RobustSeType,
        pen: Option<Penalty<'_>>,
    ) -> Option<Vec<f64>> {
        let idx = &*self.free(idx, pen);
        let off = usize::from(self.intercept);
        let p = idx.len() + off;
        let (meat, scale) = self.variant_meat_and_scale(kind, p)?;
        with_cov(p, |sc| {
            self.covariance_with_meat(sc, idx, &meat, Lag::None, false, pen)?;
            self.diag_se(&sc.out, idx, scale)
        })
    }

    fn diag_se(&self, v: &[f64], idx: &[usize], scale: f64) -> Option<Vec<f64>> {
        let off = usize::from(self.intercept);
        let p = idx.len() + off;
        let mut out = vec![f64::NAN; self.k + off];
        // A rounding below 0 is 0, but a NaN variance stays NaN:
        // `f64::max` read it as 0.0, a standard error that says the
        // coefficient is exact (review round 9, B-2).
        for (a, &i) in idx.iter().enumerate() {
            out[off + i] = crate::solve::clamp_rounding(v[(a + off) * p + a + off] * scale).sqrt();
        }
        if self.intercept {
            out[0] = crate::solve::clamp_rounding(v[0] * scale).sqrt();
        }
        out.iter().any(|v| v.is_finite()).then_some(out)
    }

    /// Wald's statistic `d' V⁻¹ d` for the coefficients at `pick` --
    /// positions in [`Self::covariance`]'s layout over `idx` -- against the
    /// distance `d` of their estimates from the null, `V` the covariance
    /// with Newey and West's lags (`hac`). `None` where the covariance is
    /// not there, or its part over `pick` does not factorize.
    ///
    /// A test of every coefficient, the intercept among them, is read in
    /// the frame the sums are kept in, about the features' origin `c`:
    /// with `T = [[1, −c'], [0, I]]` taking it to the features' own units,
    /// `d' (T V_c T')⁻¹ d = (T⁻¹ d)' V_c⁻¹ (T⁻¹ d)`, `T⁻¹ d = [d₀ + c'd_x,
    /// d_x]`. `T V_c T'` grows the covariance's condition by the square of
    /// the features' level over their spread: a calibration of predictions
    /// at `1e8` with a spread of 1 did not factorize, and read `None` where
    /// the test is 37.5.
    /// Zero-allocation stack-resident windowed [`Self::wald`] for orders
    /// `p <= 8, q <= 8`: factorizes `B` in place, solves `U = B⁻¹ E_pick`,
    /// forms symmetrized `V_{pick,pick} = (over * scale) * 0.5 * (U' M U +
    /// (M U)' U)` for Bartlett's and the window's meats, and evaluates
    /// `d' V⁻¹ d = ||L_V⁻¹ d||²` without thread-local scratch or `faer`
    /// overhead.
    fn wald_windowed_small(
        &self,
        idx: &[usize],
        pick: &[usize],
        d: &[f64],
        every: bool,
        scale: f64,
    ) -> Option<f64> {
        let p = idx.len() + usize::from(self.intercept);
        let q = pick.len();
        let over = match self.more().and_then(|m| m.density.as_ref()) {
            Some(qd) => {
                let f = qd.density()?;
                1.0 / (f * f)
            }
            None => 1.0,
        };
        let fac = over * scale;
        let mut short = [0.0f64; 8];
        let d = if every {
            let shifted = d[0]
                + idx
                    .iter()
                    .zip(&d[1..])
                    .map(|(&i, &di)| self.origin.get(i).copied().unwrap_or(0.0) * di)
                    .sum::<f64>();
            short[0] = shifted;
            short[1..q].copy_from_slice(&d[1..]);
            &short[..q]
        } else {
            d
        };
        let dim = self.dim();
        let off = usize::from(self.intercept);
        let pp = p * p;
        let identity = idx.len() == self.k && idx.iter().enumerate().all(|(a, &i)| a == i);
        let mut pos = [0usize; 8];
        let mut bread_buf = [0.0f64; 64];
        let bread: &[f64] = if identity {
            &self.bread[..pp]
        } else {
            if off == 1 {
                pos[0] = 0;
            }
            for (a, &i) in idx.iter().enumerate() {
                pos[a + off] = i + off;
            }
            for i in 0..p {
                let pi = pos[i] * dim;
                for j in 0..p {
                    bread_buf[i * p + j] = self.bread[pi + pos[j]];
                }
            }
            &bread_buf[..pp]
        };
        let mut l = [0.0f64; 64];
        let mut inv_diag = [0.0f64; 8];
        for j in 0..p {
            let row_j = j * p;
            let mut diag = bread[row_j + j];
            for k in 0..j {
                let ljk = l[row_j + k];
                diag -= ljk * ljk;
            }
            if !(diag > 0.0 && diag.is_finite()) {
                return None;
            }
            let ld = diag.sqrt();
            let inv = 1.0 / ld;
            l[row_j + j] = ld;
            inv_diag[j] = inv;
            for i in j + 1..p {
                let row_i = i * p;
                let mut s = bread[row_i + j];
                for k in 0..j {
                    s -= l[row_i + k] * l[row_j + k];
                }
                l[row_i + j] = s * inv;
            }
        }
        // Solve `U = B⁻¹ E_pick` (`p × q`, column-major) via `L Y = E_pick`
        // and `L' U = Y`.
        let mut u = [0.0f64; 64];
        let shift_zero = self.intercept && !every;
        for (a, &pi) in pick.iter().enumerate() {
            let col = &mut u[a * p..(a + 1) * p];
            if shift_zero && pi == 0 {
                col[0] = inv_diag[0];
                for i in 1..p {
                    let mut s = -self.origin.get(idx[i - 1]).copied().unwrap_or(0.0);
                    let row_i = i * p;
                    for k in 0..i {
                        s -= l[row_i + k] * col[k];
                    }
                    col[i] = s * inv_diag[i];
                }
            } else {
                for v in col.iter_mut().take(pi) {
                    *v = 0.0;
                }
                col[pi] = inv_diag[pi];
                for i in pi + 1..p {
                    let row_i = i * p;
                    let mut s = 0.0;
                    for k in pi..i {
                        s -= l[row_i + k] * col[k];
                    }
                    col[i] = s * inv_diag[i];
                }
            }
            for i in (0..p).rev() {
                let mut s = col[i];
                for k in i + 1..p {
                    s -= l[k * p + i] * col[k];
                }
                col[i] = s * inv_diag[i];
            }
        }
        let mut bart = [0.0f64; 64];
        let mut win = [0.0f64; 64];
        if identity && self.gammas.is_empty() {
            if let Some(c) = self.clock.as_deref() {
                let lb = c.lagged();
                let lw = c.lagged_window().unwrap_or(lb);
                for t in 0..pp {
                    let m = self.meat[t];
                    bart[t] = m + lb[t];
                    win[t] = m + lw[t];
                }
            } else {
                bart[..pp].copy_from_slice(&self.meat[..pp]);
                win[..pp].copy_from_slice(&self.meat[..pp]);
            }
        } else {
            if identity {
                for (i, slot) in pos.iter_mut().enumerate().take(p) {
                    *slot = i;
                }
                bart[..pp].copy_from_slice(&self.meat[..pp]);
                win[..pp].copy_from_slice(&self.meat[..pp]);
            } else {
                for i in 0..p {
                    let pi = pos[i] * dim;
                    for j in 0..p {
                        let m = self.meat[pi + pos[j]];
                        bart[i * p + j] = m;
                        win[i * p + j] = m;
                    }
                }
            }
            self.add_lags_both(&pos[..p], &mut bart[..pp], &mut win[..pp], p);
        }
        let mut empty_work = Vec::new();
        let win_pd = crate::positive_definite(&win[..pp], p, &mut empty_work);
        let solve_quad = |meat: &[f64]| -> Option<f64> {
            let mut mu = [0.0f64; 64];
            for a in 0..q {
                let ua = &u[a * p..(a + 1) * p];
                let mua = &mut mu[a * p..(a + 1) * p];
                for r in 0..p {
                    let row = &meat[r * p..(r + 1) * p];
                    let mut acc = 0.0;
                    for c in 0..p {
                        acc += row[c] * ua[c];
                    }
                    mua[r] = acc;
                }
            }
            let mut sub = [0.0f64; 64];
            for a in 0..q {
                let ua = &u[a * p..(a + 1) * p];
                let mua = &mu[a * p..(a + 1) * p];
                let mut diag = 0.0;
                for r in 0..p {
                    diag += ua[r] * mua[r];
                }
                sub[a * q + a] = diag * fac;
                for b in 0..a {
                    let ub = &u[b * p..(b + 1) * p];
                    let mub = &mu[b * p..(b + 1) * p];
                    let mut ab = 0.0;
                    let mut ba = 0.0;
                    for r in 0..p {
                        ab += ua[r] * mub[r];
                        ba += ub[r] * mua[r];
                    }
                    let val = 0.5 * (ab + ba) * fac;
                    sub[a * q + b] = val;
                    sub[b * q + a] = val;
                }
            }
            if q == 1 {
                let a00 = sub[0];
                if !(a00 > 0.0 && a00.is_finite()) {
                    return None;
                }
                let w = (d[0] * d[0]) / a00;
                return w.is_finite().then_some(w);
            }
            if q == 2 {
                let a00 = sub[0];
                if !(a00 > 0.0 && a00.is_finite()) {
                    return None;
                }
                let l00 = a00.sqrt();
                let inv0 = 1.0 / l00;
                let l10 = sub[2] * inv0;
                let d1 = sub[3] - l10 * l10;
                if !(d1 > 0.0 && d1.is_finite()) {
                    return None;
                }
                let l11 = d1.sqrt();
                let y0 = d[0] * inv0;
                let y1 = (d[1] - l10 * y0) / l11;
                let w = y0 * y0 + y1 * y1;
                return w.is_finite().then_some(w);
            }
            let mut ls = [0.0f64; 64];
            let mut y = [0.0f64; 8];
            let mut w = 0.0;
            for j in 0..q {
                let row_j = j * q;
                let mut diag = sub[row_j + j];
                for k in 0..j {
                    let ljk = ls[row_j + k];
                    diag -= ljk * ljk;
                }
                if !(diag > 0.0 && diag.is_finite()) {
                    return None;
                }
                let ld = diag.sqrt();
                let inv = 1.0 / ld;
                ls[row_j + j] = ld;
                let mut ys = d[j];
                for k in 0..j {
                    ys -= ls[row_j + k] * y[k];
                }
                let yj = ys * inv;
                y[j] = yj;
                w += yj * yj;
                for i in j + 1..q {
                    let row_i = i * q;
                    let mut s = sub[row_i + j];
                    for k in 0..j {
                        s -= ls[row_i + k] * ls[row_j + k];
                    }
                    ls[row_i + j] = s * inv;
                }
            }
            w.is_finite().then_some(w)
        };
        let w_bart = solve_quad(&bart[..pp])?;
        if win_pd && let Some(w_win) = solve_quad(&win[..pp]) {
            return Some(w_win.min(w_bart));
        }
        Some(w_bart)
    }

    pub fn wald(&self, idx: &[usize], hac: bool, pick: &[usize], d: &[f64]) -> Option<f64> {
        let p = idx.len() + usize::from(self.intercept);
        let q = pick.len();
        if q == 0 || d.len() != q || pick.iter().any(|&i| i >= p) {
            return None;
        }
        let every = self.intercept && q == p && pick.iter().enumerate().all(|(i, &j)| i == j);
        let scale = self.ready_scale()?;
        if hac && self.windowed() && p <= 8 && q <= 8 {
            return self.wald_windowed_small(idx, pick, d, every, scale);
        }
        with_cov(p, |sc| {
            // `T⁻¹ d`, on the stack for the calibration's two coefficients
            // and the few a test of every one has.
            let (mut short, mut long) = ([0.0f64; 8], Vec::new());
            let d = if every {
                let shifted = d[0]
                    + idx
                        .iter()
                        .zip(&d[1..])
                        .map(|(&i, &di)| self.origin.get(i).copied().unwrap_or(0.0) * di)
                        .sum::<f64>();
                let into: &mut [f64] = if q <= short.len() {
                    &mut short[..q]
                } else {
                    long.resize(q, 0.0);
                    &mut long
                };
                into[0] = shifted;
                into[1..].copy_from_slice(&d[1..]);
                &*into
            } else {
                d
            };
            let solve_wald = |solves: &mut Solves,
                              cov: &[f64],
                              sub: &mut Vec<f64>,
                              x: &mut Vec<f64>|
             -> Option<f64> {
                sub.clear();
                sub.extend(
                    pick.iter()
                        .flat_map(|&i| pick.iter().map(move |&j| cov[i * p + j] * scale)),
                );
                let attempts = solve_in(solves, sub, d, q, 1, x)?;
                let w: f64 = x.iter().zip(d).map(|(a, b)| a * b).sum();
                (attempts == 0 && w.is_finite()).then_some(w.max(0.0))
            };
            // Under a horizon window, take the smaller of the window's and
            // Bartlett's Wald statistics (falling back to Bartlett alone when
            // the window meat is not positive definite or fails to factor):
            // the matrix counterpart of flooring a scalar variance by Bartlett's,
            // preventing poles when an estimated window meat has a small noisy
            // positive eigenvalue.
            //
            // Solve `U = B⁻¹ E_pick` once (`q` columns) against the factorized
            // bread, then form `V_{pick,pick} = (over * scale) * U' M U` for
            // Bartlett's and the window's meats directly instead of two full
            // `p × p` sandwiches (`4p` triangular solves + origin transforms).
            if hac && self.windowed() {
                let p = self.bread_over(sc, idx, None)?;
                let pp = p * p;
                let over = match self.more().and_then(|m| m.density.as_ref()) {
                    Some(qd) => {
                        let f = qd.density()?;
                        1.0 / (f * f)
                    }
                    None => 1.0,
                };
                let fac = over * scale;
                sc.meats.clear();
                self.push_floored_meats(sc, p);
                let win_pd = crate::positive_definite(&sc.meats[pp..2 * pp], p, &mut sc.pd);
                let CovScratch {
                    solves,
                    meats,
                    col,
                    left,
                    v,
                    sub,
                    x,
                    ..
                } = sc;
                // Column-major `E_pick` (`p × q`): column `a` is `e_{pick[a]}`,
                // or `[1, -c_1, ..., -c_{p-1}]'` when `pick[a] == 0` under a
                // non-centred intercept (so `U' M U = (T B⁻¹ M B⁻¹ T')_{pick}`).
                col.clear();
                col.resize(p * q, 0.0);
                let shift_zero = self.intercept && !every;
                for (a, &pi) in pick.iter().enumerate() {
                    let base = a * p;
                    if shift_zero && pi == 0 {
                        col[base] = 1.0;
                        for (j, &feat) in idx.iter().enumerate() {
                            col[base + 1 + j] = -self.origin.get(feat).copied().unwrap_or(0.0);
                        }
                    } else {
                        col[base + pi] = 1.0;
                    }
                }
                let work = kept_work(solves, p, p);
                solve_kept(col, p, q, work, left);
                let solve_quad = |solves: &mut Solves,
                                  meat: &[f64],
                                  u: &[f64],
                                  mu: &mut Vec<f64>,
                                  sub: &mut Vec<f64>,
                                  x: &mut Vec<f64>|
                 -> Option<f64> {
                    // `mu = M U` (`p × q`, column-major).
                    mu.clear();
                    mu.reserve(p * q);
                    for a in 0..q {
                        let ua = &u[a * p..(a + 1) * p];
                        for r in 0..p {
                            let row = &meat[r * p..(r + 1) * p];
                            let mut acc = 0.0;
                            for c in 0..p {
                                acc += row[c] * ua[c];
                            }
                            mu.push(acc);
                        }
                    }
                    // Symmetric `sub = fac * 0.5 * (U' (M U) + (M U)' U)`
                    // (`q × q`, row-major): averaging both triangles cancels
                    // first-order asymmetric rounding when the meat is
                    // ill-conditioned, matching `sandwiches`.
                    sub.clear();
                    sub.resize(q * q, 0.0);
                    for a in 0..q {
                        let ua = &u[a * p..(a + 1) * p];
                        let mua = &mu[a * p..(a + 1) * p];
                        let mut diag = 0.0;
                        for r in 0..p {
                            diag += ua[r] * mua[r];
                        }
                        sub[a * q + a] = diag * fac;
                        for b in 0..a {
                            let ub = &u[b * p..(b + 1) * p];
                            let mub = &mu[b * p..(b + 1) * p];
                            let mut ab = 0.0;
                            let mut ba = 0.0;
                            for r in 0..p {
                                ab += ua[r] * mub[r];
                                ba += ub[r] * mua[r];
                            }
                            let val = 0.5 * (ab + ba) * fac;
                            sub[a * q + b] = val;
                            sub[b * q + a] = val;
                        }
                    }
                    let attempts = solve_in(solves, sub, d, q, 1, x)?;
                    let w: f64 = x.iter().zip(d).map(|(a, b)| a * b).sum();
                    (attempts == 0 && w.is_finite()).then_some(w.max(0.0))
                };
                let w_bart = solve_quad(solves, &meats[..pp], left, v, sub, x)?;
                if win_pd
                    && let Some(w_win) = solve_quad(solves, &meats[pp..2 * pp], left, v, sub, x)
                {
                    return Some(w_win.min(w_bart));
                }
                return Some(w_bart);
            }
            self.covariance_in(sc, idx, hac, every)?;
            let CovScratch {
                solves,
                out,
                sub,
                x,
                ..
            } = sc;
            solve_wald(solves, out, sub, x)
        })
    }
}

// What a read does that its result cannot show (`cost_tests`): the
// definiteness tests of a window's meat, and the pairs of floored meats built.
#[cfg(test)]
thread_local! {
    static DEFINITE_TESTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static FLOORED_PAIRS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) mod rounding;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oracle::CanonBits;

    /// Whether this thread's covariance scratch holds anything.
    fn cov_kept() -> bool {
        let sc = COV.take();
        let kept = sc
            .as_ref()
            .is_some_and(|sc| !sc.solves.is_empty() || sc.bread.capacity() > 0);
        COV.set(sc);
        kept
    }

    /// A covariance of fewer than `KEPT_ORDER` coefficients leaves its
    /// buffers with the thread, one of that many or more leaves none --
    /// counting the intercept, and without one, the features alone.
    #[test]
    fn the_covariance_scratch_is_kept_below_the_order_and_released_at_it() {
        let mut st = 5u64;
        let mut fold = |k: usize, intercept: bool| {
            let mut s = Sandwich::new(k, intercept, 1);
            for _ in 0..k + 10 {
                let x: Vec<f64> = (0..k).map(|_| lcg(&mut st)).collect();
                s.update(&x, lcg(&mut st), 1.0, 1.0);
            }
            s
        };
        let small = fold(3, true);
        assert!(small.covariance(&[0, 1, 2], false).is_some());
        assert!(cov_kept());
        let big = fold(KEPT_ORDER - 1, true);
        let idx: Vec<usize> = (0..KEPT_ORDER - 1).collect();
        big.covariance(&idx, false);
        assert!(!cov_kept(), "{KEPT_ORDER} coefficients with the intercept");
        assert!(small.covariance(&[0, 1, 2], false).is_some());
        assert!(cov_kept());
        let bare = fold(KEPT_ORDER, false);
        let idx: Vec<usize> = (0..KEPT_ORDER).collect();
        bare.covariance(&idx, false);
        assert!(!cov_kept(), "{KEPT_ORDER} features without one");
        // One coefficient short of it, kept.
        let short = fold(KEPT_ORDER - 2, true);
        let idx: Vec<usize> = (0..KEPT_ORDER - 2).collect();
        short.covariance(&idx, false);
        assert!(cov_kept(), "{} coefficients", KEPT_ORDER - 1);
    }

    /// Task 458: a covariance of 256 coefficients or more solves on the
    /// pool's threads, and a thread waiting there takes other work -- a
    /// read of its own, which must not find this thread's scratch borrowed
    /// across the solve ("RefCell already borrowed", a panic in a bank on
    /// several threads) or write over it.
    #[test]
    fn a_covariance_read_on_a_pool_is_not_met_by_one_waiting_in_its_solve() {
        let k = 260;
        let mut st = 458u64;
        let mut s = Sandwich::new(k, false, 0);
        for _ in 0..2 * k {
            let x: Vec<f64> = (0..k).map(|_| lcg(&mut st)).collect();
            s.update(&x, lcg(&mut st), 1.0, 1.0);
        }
        let idx: Vec<usize> = (0..k).collect();
        let want = s.standard_errors(&idx, false).expect("a covariance");
        let (a, b) = crate::test_pool::read_met_by_a_read(|| {
            s.standard_errors(&idx, false).expect("a covariance")
        });
        for got in [a, b] {
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.to_bits(), w.to_bits());
            }
        }
        // Each read leaves nothing behind at this order.
        assert!(!cov_kept());
    }

    /// A sum that the decay brings back under `f64`'s range takes the
    /// row: the check reads each diagonal as the decay leaves it, `λS + t`,
    /// not as `S` and `λ` and `t` in some other combination (a sum of
    /// the three, a quotient by the decay).
    #[test]
    fn a_row_is_judged_by_the_sums_as_the_decay_leaves_them() {
        let mut s = Sandwich::new(1, false, 0);
        s.update(&[1e154], 1.0, 1.0, 1.0);
        assert_eq!((s.bread[0], s.meat[0]), (1e154 * 1e154, 1e154 * 1e154));
        // The bread: 0.5e308 + 1.21e308 and the meat 0.25e308 + 1.46e308,
        // each under f64::MAX, each over it unless decayed first.
        let (x, e) = (1.1e154, 1.1);
        s.update(&[x], e, 0.5, 1.0);
        assert_eq!(s.bread[0], 1e308 * 0.5 + x * x);
        assert_eq!(s.meat[0], 1e308 * 0.25 + (e * x) * (e * x));
    }

    /// `B⁻¹ M B⁻¹ · scale`'s diagonal standard errors, by faer's LU
    /// (`crate::oracle`), from sums formed in the plain order: the
    /// definition a robust sandwich is held to.
    fn definition_se(b: &[f64], m: &[f64], d: usize, scale: f64) -> Vec<f64> {
        let x = crate::oracle::solve_columns(b, m, d);
        // `X = B⁻¹ M`; `V = X B⁻¹ = (B⁻¹ Xᵀ)ᵀ`.
        let xt: Vec<f64> = (0..d * d).map(|n| x[(n % d) * d + n / d]).collect();
        let v = crate::oracle::solve_columns(b, &xt, d);
        (0..d).map(|a| (v[a * d + a] * scale).sqrt()).collect()
    }

    /// A fit's robust sandwich across readiness (PLAN 622): its bread folds
    /// every row of positive weight, a row with no residual among them; its
    /// meats fold a row with a residual from readiness (`hc2`'s, one with an
    /// inflation too); each meat is read times the squared weight of the
    /// bread's rows over its own. Before readiness no member reads; from the
    /// first ready row each is its definition, to 1e-9.
    #[test]
    fn a_robust_sandwich_is_its_definition_across_readiness() {
        let (lam, from) = (0.97, 120usize);
        let mut s =
            Sandwich::with_types(1, true, 0, &[RobustSeType::Hc0, RobustSeType::Hc2]).with_cover();
        let d = 2;
        let (mut b, mut m0, mut m2) = (vec![0.0; 4], vec![0.0; 4], vec![0.0; 4]);
        let (mut s_all, mut s0, mut s2) = (0.0, 0.0, 0.0);
        let mut st = 7u64;
        let mut c: Option<f64> = None;
        for i in 0..300usize {
            let x = 3.0 + 2.0 * lcg(&mut st);
            let e = if i % 17 == 3 {
                f64::NAN
            } else {
                lcg(&mut st) * (1.0 + x)
            };
            let w = if i % 13 == 6 {
                0.0
            } else {
                0.75 + lcg(&mut st)
            };
            let infl = if i % 7 == 2 {
                f64::NAN
            } else {
                1.0 + 0.1 * lcg(&mut st).abs()
            };
            let ready = i >= from;
            s.update_scored_ready(&[x], e, 1.0, lam, w, infl, ready);
            // Every step decays the sums; its caller keeps a row of weight 0
            // out of the clock (hard rule 9) by the decay it passes.
            for v in b.iter_mut() {
                *v *= lam;
            }
            for v in m0.iter_mut().chain(m2.iter_mut()) {
                *v *= lam * lam;
            }
            s_all *= lam * lam;
            s0 *= lam * lam;
            s2 *= lam * lam;
            if w == 0.0 {
                continue;
            }
            let c0 = *c.get_or_insert(x);
            let z = [1.0, x - c0];
            for r in 0..d {
                for q in 0..d {
                    b[r * d + q] += w * z[r] * z[q];
                }
            }
            s_all += w * w;
            if ready && e.is_finite() {
                for r in 0..d {
                    for q in 0..d {
                        m0[r * d + q] += (w * e * z[r]) * (w * e * z[q]);
                    }
                }
                s0 += w * w;
                if infl.is_finite() {
                    let f = w * e / infl;
                    for r in 0..d {
                        for q in 0..d {
                            m2[r * d + q] += (f * z[r]) * (f * z[q]);
                        }
                    }
                    s2 += w * w;
                }
            }
            if s0 == 0.0 {
                assert!(s.standard_errors(&[0], false).is_none(), "row {i}");
                assert!(
                    s.standard_errors_of(&[0], RobustSeType::Hc0).is_none(),
                    "row {i}"
                );
                continue;
            }
            if i % 9 != 0 && i != from {
                continue;
            }
            // The slope's standard error: about the origin, as the sums are
            // kept, its variance is the frame's own.
            for (got, (meat, share)) in [
                (
                    s.standard_errors_of(&[0], RobustSeType::Hc0),
                    (&m0, s_all / s0),
                ),
                (s.standard_errors(&[0], false), (&m0, s_all / s0)),
                (
                    s.standard_errors_of(&[0], RobustSeType::Hc2),
                    (&m2, s_all / s2),
                ),
            ] {
                let want = definition_se(&b, meat, d, share)[1];
                let got = got.expect("read from readiness")[1];
                assert!(
                    (got - want).abs() <= 1e-9 * want,
                    "row {i} share {share}: {got} vs {want}"
                );
            }
        }
        let cover = s.cover.as_ref().unwrap();
        assert!(cover.all > cover.ready && cover.ready > cover.hc2 && cover.hc2 > 0.0);
    }

    /// A sandwich saved before schema 73 has no coverage sums: seeded at 0,
    /// a scale of 1, it reads what it read, and while every row folds into
    /// both bread and meat the two sums stay equal and it goes on to the bit
    /// as one that keeps none (rule 5's forty-seventh exception).
    #[test]
    fn a_seeded_sandwich_goes_on_as_one_without_cover() {
        let mut plain = Sandwich::with_types(2, true, 2, &[RobustSeType::Hc0, RobustSeType::Hc2]);
        let mut st = 3u64;
        let row = |st: &mut u64| {
            let x = [lcg(st), 1.0 + lcg(st)];
            (x, lcg(st) * (1.0 + x[0].abs()), 0.5 + lcg(st) + 0.5)
        };
        for _ in 0..80 {
            let (x, e, w) = row(&mut st);
            plain.update_inflated(&x, e, 0.98, w, 1.05);
        }
        let mut seeded = plain.clone();
        seeded.seed_cover();
        let bits = |v: Option<Vec<f64>>| v.unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for _ in 0..80 {
            let (x, e, w) = row(&mut st);
            plain.update_inflated(&x, e, 0.98, w, 1.05);
            seeded.update_scored_ready(&x, e, 1.0, 0.98, w, 1.05, true);
            for kind in [RobustSeType::Hc0, RobustSeType::Hc2] {
                assert_eq!(
                    bits(plain.standard_errors_of(&[0, 1], kind)),
                    bits(seeded.standard_errors_of(&[0, 1], kind))
                );
            }
            assert_eq!(
                bits(plain.standard_errors(&[0, 1], true)),
                bits(seeded.standard_errors(&[0, 1], true))
            );
        }
        let c = seeded.cover.as_ref().unwrap();
        assert!(c.all > 0.0 && c.all == c.ready && c.ready == c.hc2);
        // A row the bread alone takes moves the scale: the meat is read over
        // its share.
        let (x, _, w) = row(&mut st);
        plain.update_inflated(&x, f64::NAN, 0.98, w, 1.05);
        seeded.update_scored_ready(&x, f64::NAN, 1.0, 0.98, w, 1.05, true);
        assert_ne!(
            bits(plain.standard_errors(&[0, 1], false)),
            bits(seeded.standard_errors(&[0, 1], false))
        );
    }

    /// The coverage scale from each side: a meat with no row beside a bread
    /// with one reads nothing; neither with a row reads 1; a meat with a row
    /// reads `all / meat`.
    #[test]
    fn the_coverage_scale_is_read_from_each_side() {
        let c = |all, ready| Cover {
            all,
            ready,
            hc2: 0.0,
            w: None,
        };
        assert_eq!(c(2.0, 0.0).scale(0.0), None);
        assert_eq!(c(0.0, 0.0).scale(0.0), Some(1.0));
        assert_eq!(c(3.0, 1.5).scale(1.5), Some(2.0));
        assert_eq!(c(f64::MIN_POSITIVE, 0.0).scale(0.0), None);
        // A restored cover that is not a number, or below 0, is refused.
        let mut s = Sandwich::new(1, true, 0).with_cover();
        assert!(s.has_shape(1, true, 0));
        s.cover.as_mut().unwrap().ready = -1.0;
        assert!(!s.has_shape(1, true, 0));
        s.cover.as_mut().unwrap().ready = f64::NAN;
        assert!(!s.has_shape(1, true, 0));
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }

    /// The sandwich by its definition, from every folded row at its present
    /// weight: `X'ΩX`, the meat's double sum over pairs at most `L` folded
    /// rows apart at Bartlett's weights, inverted by faer's LU
    /// (`crate::oracle`), about the level `(50, −7)` and mapped to the
    /// features' own units -- not the model's origin, its first row -- under
    /// a decay, uneven weights, zeros and residuals that carry a lag.
    ///
    /// Task 274: each standard error within a bound on both sides'
    /// rounding ([`rounding::covariance_bound`]), the root halving its
    /// variance's relative error, where it was `1e-8` relative. Summed about
    /// 0, the definition's bread held the level's square, and its own
    /// rounding, `u` of entries 2,500 times the spread, was all it could
    /// see: 3e-11 of the model's numbers, against the model's 1e-15.
    /// Measured on aarch64 (macOS): at most 0.012 of the bound.
    #[test]
    fn the_sandwich_is_its_definition() {
        use rounding::{DefRow, Track, covariance_bound};
        let lags = 3usize;
        let lam = 0.99;
        let mut s = Sandwich::new(2, true, lags);
        let mut track = Track::new(2, lags);
        let mut st = 13u64;
        // Folded rows only, in order.
        let mut rows: Vec<DefRow> = Vec::new();
        let mut prev = 0.0;
        for i in 0..300 {
            let x = [lcg(&mut st) + 50.0, 2.0 * lcg(&mut st) - 7.0];
            let shock = lcg(&mut st) * (1.0 + (x[0] - 50.0).abs());
            let e = 0.6 * prev + shock;
            prev = e;
            let w = if i % 11 == 5 {
                0.0
            } else {
                0.5 + lcg(&mut st) + 0.5
            };
            s.update(&x, e, lam, w);
            track.update(&x, e, lam, w);
            rows.iter_mut().for_each(|r| r.w *= lam);
            if w > 0.0 {
                rows.push(DefRow {
                    x: x.to_vec(),
                    e,
                    w,
                    born: i,
                });
            }
            if i < 20 || i % 41 != 0 {
                continue;
            }
            for hac in [false, true] {
                let reach = if hac { lags } else { 0 };
                let b = covariance_bound(&track, &rows, i, &[0.0, 50.0, -7.0], (reach, lags));
                let (v, dv) = (b.v, b.dv);
                let got = s.standard_errors(&[0, 1], hac).unwrap();
                for a in 0..3 {
                    let want = v[a * 3 + a].sqrt();
                    let bound =
                        want * (0.5 * dv[a * 3 + a] / v[a * 3 + a] + 2.0 * crate::oracle::U);
                    crate::oracle::assert_within(
                        got[a],
                        want,
                        bound,
                        format_args!("row {i}, hac {hac}, coefficient {a}"),
                    );
                }
            }
        }
        assert!(s.has_shape(2, true, lags));
    }

    /// A feature set reads its own sub-block, NaN outside it; no intercept
    /// reads the raw features; a zero weight, the first included, only
    /// ages; a cleared ring adds no lag product across the break.
    #[test]
    fn sets_origins_zero_weights_and_breaks() {
        let mut s = Sandwich::new(2, false, 1);
        s.update(&[1.0, 2.0], 0.5, 0.9, 0.0);
        assert!(s.standard_errors(&[0, 1], true).is_none());
        assert_eq!(s, Sandwich::new(2, false, 1));
        let mut st = 3u64;
        for _ in 0..50 {
            let x = [lcg(&mut st), lcg(&mut st)];
            s.update(&x, lcg(&mut st), 1.0, 1.0);
        }
        let one = s.standard_errors(&[1], false).unwrap();
        assert!(one[0].is_nan() && one[1].is_finite());
        let before = s.gammas[0].clone();
        s.clear_lags();
        s.update(&[0.3, -0.2], 0.4, 1.0, 1.0);
        assert_eq!(s.gammas[0], before, "no lag product across a break");
        assert!(s.has_shape(2, false, 1));
    }

    /// A row whose score `u = w e z` would put a sum past `f64` -- one
    /// wild row whose square overflows, or a row the meat's running sum
    /// cannot take -- only ages, as a residual that is not finite does: the
    /// sandwich after it is the one that aged past it, and its errors stay
    /// numbers. Folded, its `inf` stayed in the meat for good and every
    /// later standard error read `NaN.max(0.0) = 0.0`, an exact coefficient
    /// (review round 9, B-2; docs/PLAN.md task 270).
    #[test]
    fn a_score_past_f64_is_refused() {
        let mut st = 29u64;
        let rows: Vec<(f64, f64)> = (0..80).map(|_| (lcg(&mut st), lcg(&mut st))).collect();
        let (mut s, mut aged) = (Sandwich::new(1, true, 2), Sandwich::new(1, true, 2));
        for (i, &(x, e)) in rows.iter().enumerate() {
            if i == 40 {
                s.update(&[1e60], 1e100, 1.0, 1.0);
                aged.update(&[1e60], f64::NAN, 1.0, 1.0);
            }
            s.update(&[x], e, 1.0, 1.0);
            aged.update(&[x], e, 1.0, 1.0);
        }
        assert_eq!(s, aged, "the wild row only aged");
        for hac in [false, true] {
            let se = s.standard_errors(&[0], hac).unwrap();
            assert!(se.iter().all(|v| v.is_finite() && *v > 0.0), "{se:?}");
        }
        // Each square finite, their sum not: the second is refused.
        let mut s = Sandwich::new(1, true, 0);
        s.update(&[0.0], 1e154, 1.0, 1.0);
        let one = s.clone();
        s.update(&[0.0], 1e154, 1.0, 1.0);
        assert_eq!(s, one);
        assert!(s.has_shape(1, true, 0));
    }

    /// The guard reads each sum's own diagonal after the row, `B_ii + w
    /// z_i²` and `M_ii + u_i²`, and refuses the row only when one would be
    /// past `f64`. With no intercept, `z = x` on two features, the second
    /// at `1e154`: its square `1e308` fits, a second row's does not, and
    /// the row only ages, while the off-diagonal `Σ w z_1 z_2`, at `1e154`,
    /// would take it; the same of the meat, with `u_2 = 1e154` from a
    /// feature of `1e100` and a residual of `1e54`. Two diagonals of
    /// `1e200` sum to `2e200`, a number, and the second row is folded,
    /// though their product is not one. A weight of `1e-10` on a feature of
    /// `1e155` gives a term `(w z) z = 1e300`, folded, though `z²` alone is
    /// past `f64`.
    #[test]
    fn a_row_is_refused_by_its_own_diagonals_after_it() {
        let refused = |x: [f64; 2], e: f64, w: f64| {
            let mut s = Sandwich::new(2, false, 0);
            s.update(&x, e, 1.0, w);
            let one = s.clone();
            assert!(s.has_shape(2, false, 0), "the first row is folded");
            s.update(&x, e, 1.0, w);
            assert!(s.has_shape(2, false, 0), "{x:?}, e {e}: every sum a number");
            s == one
        };
        assert!(refused([1.0, 1e154], 1e-200, 1.0), "the bread's diagonal");
        assert!(refused([1.0, 1e100], 1e54, 1.0), "the meat's diagonal");
        assert!(!refused([1.0, 1e100], 1e-200, 1.0), "two terms of 1e200");
        let mut s = Sandwich::new(2, false, 0);
        s.update(&[1.0, 1e100], 1e-200, 1.0, 1.0);
        s.update(&[1.0, 1e100], 1e-200, 1.0, 1.0);
        assert_eq!(s.bread[3], 2e200);
        let mut s = Sandwich::new(2, false, 0);
        s.update(&[1.0, 1e155], 1e-200, 1.0, 1e-10);
        assert_eq!(s.bread[3], 1e-10 * 1e155 * 1e155);
        assert!(s.bread[3] > 1e299 && s.bread[3].is_finite());
    }

    /// A variance that is not a number -- here `B⁻¹ M B⁻¹` past `f64`, its
    /// intercept mapped by `inf − inf` -- is no standard error, not one of
    /// 0.0, which reads as an exact coefficient (review round 9, B-2).
    #[test]
    fn a_variance_that_is_not_a_number_is_no_standard_error() {
        let mut s = Sandwich::new(1, true, 0);
        let mut st = 31u64;
        for _ in 0..20 {
            s.update(&[5.0 + 1e-9 * lcg(&mut st)], 1e150 * lcg(&mut st), 1.0, 1.0);
        }
        let v = s.covariance(&[0], false).unwrap();
        assert!(
            v.iter().any(|v| v.is_nan()),
            "the case: a NaN variance, {v:?}"
        );
        let se = s.standard_errors(&[0], false);
        let se = se.as_deref().unwrap_or(&[]);
        assert!(se.iter().all(|v| *v != 0.0), "{se:?}");
    }

    /// [`Sandwich::update`] as it was before its decay and its row's term
    /// shared a pass: the decay ([`Sandwich::age`]), then each sum's term
    /// added, the row's `z` and `u` each a vector of their own, the ring's
    /// new score pushed and the oldest truncated.
    fn update_by_parts(s: &mut Sandwich, x: &[f64], e: f64, lam: f64, w: f64) {
        s.age(lam);
        if !(e.is_finite() && w > 0.0 && x.len() == s.k && x.iter().all(|v| v.is_finite())) {
            return;
        }
        if s.intercept && s.origin.is_empty() {
            s.origin = x.to_vec();
        }
        let d = s.dim();
        let mut z = Vec::with_capacity(d);
        if s.intercept {
            z.push(1.0);
            z.extend(x.iter().zip(&s.origin).map(|(v, c)| v - c));
        } else {
            z.extend_from_slice(x);
        }
        let u: Vec<f64> = z.iter().map(|v| w * e * v).collect();
        let fits = (0..d).all(|i| {
            (s.bread[i * d + i] + w * z[i] * z[i]).is_finite()
                && (s.meat[i * d + i] + u[i] * u[i]).is_finite()
        });
        if !fits {
            return;
        }
        for i in 0..d {
            for j in 0..d {
                s.bread[i * d + j] += w * z[i] * z[j];
                s.meat[i * d + j] += u[i] * u[j];
            }
        }
        for (g, back) in s.gammas.iter_mut().zip(&s.ring) {
            for i in 0..d {
                for j in 0..d {
                    g[i * d + j] += u[i] * back[j];
                }
            }
        }
        if s.lags > 0 {
            s.ring.push_front(u);
            s.ring.truncate(s.lags);
        }
    }

    /// Every number a sandwich holds, as bits.
    fn bits(s: &Sandwich) -> Vec<u64> {
        s.origin
            .iter()
            .chain(&s.bread)
            .chain(&s.meat)
            .chain(s.gammas.iter().flatten())
            .chain(s.ring.iter().flatten())
            .map(|v| v.canon_bits())
            .collect()
    }

    /// A row's decay and its term in one pass give the sums the two passes
    /// gave, to the bit, whatever the row: with and without an intercept,
    /// at no lags and several, under a decay of 1 or below, through zero
    /// weights, a residual or a feature that is not finite, a row whose
    /// score overflows a sum, and a cleared ring.
    #[test]
    fn a_row_in_one_pass_is_the_row_aged_then_added_to_the_bit() {
        for (k, intercept, lags) in [(3, true, 0), (3, true, 4), (2, false, 2), (1, true, 1)] {
            let (mut fused, mut parts) = (
                Sandwich::new(k, intercept, lags),
                Sandwich::new(k, intercept, lags),
            );
            let mut st = 41u64;
            for i in 0..300 {
                let mut x: Vec<f64> = (0..k).map(|_| lcg(&mut st) + 30.0).collect();
                let mut e = lcg(&mut st);
                let mut w = 0.5 + lcg(&mut st);
                let lam = [0.97, 1.0, 0.5, 0.999][i % 4];
                match i % 29 {
                    3 => w = 0.0,
                    5 => e = f64::NAN,
                    7 => x[0] = f64::INFINITY,
                    11 => {
                        x[0] = 1e160;
                        e = 1e160;
                    }
                    13 => w = -1.0,
                    _ => {}
                }
                if i == 150 {
                    fused.clear_lags();
                    parts.clear_lags();
                }
                fused.update(&x, e, lam, w);
                update_by_parts(&mut parts, &x, e, lam, w);
                assert_eq!(
                    bits(&fused),
                    bits(&parts),
                    "row {i}, {k} {intercept} {lags}"
                );
            }
            assert!(fused.has_shape(k, intercept, lags));
        }
    }

    /// [`Sandwich::covariance`] and [`Sandwich::wald`] as they were written
    /// before their buffers were kept: each matrix a vector of its own, the
    /// bread factorized by [`crate::SpdFactor::of`] and solved against
    /// twice, each lag sum picked out.
    impl Sandwich {
        fn covariance_alloc(&self, idx: &[usize], hac: bool) -> Option<Vec<f64>> {
            self.covariance_alloc_in(idx, hac, false)
        }

        fn covariance_alloc_in(&self, idx: &[usize], hac: bool, centred: bool) -> Option<Vec<f64>> {
            let d = self.dim();
            let off = usize::from(self.intercept);
            let pos: Vec<usize> = (0..off).chain(idx.iter().map(|&i| i + off)).collect();
            let p = pos.len();
            if p == 0 {
                return None;
            }
            let pick = |m: &[f64]| -> Vec<f64> {
                pos.iter()
                    .flat_map(|&i| pos.iter().map(move |&j| m[i * d + j]))
                    .collect()
            };
            let bread = pick(&self.bread);
            let mut meat = pick(&self.meat);
            if hac {
                let lags = self.lags as f64;
                for (l, g) in self.gammas.iter().enumerate() {
                    let b = 1.0 - (l + 1) as f64 / (lags + 1.0);
                    let g = pick(g);
                    for i in 0..p {
                        for j in 0..p {
                            meat[i * p + j] += b * (g[i * p + j] + g[j * p + i]);
                        }
                    }
                }
            }
            let factor = crate::SpdFactor::of(&bread, p).filter(|f| f.attempts() == 0)?;
            // `B⁻¹ M B⁻¹`: the meat's columns solved, transposed (`M B⁻¹`, `M`
            // symmetric), and solved again. Column-major in and out.
            let col =
                |m: &[f64]| -> Vec<f64> { (0..p * p).map(|n| m[(n % p) * p + n / p]).collect() };
            let left = factor.solve(&col(&meat), p, p);
            let left_t: Vec<f64> = (0..p * p).map(|n| left[(n % p) * p + n / p]).collect();
            let v = factor.solve(&left_t, p, p);
            // Column-major `v`: entry (i, j) at `j·p + i`; symmetric.
            let mut out: Vec<f64> = (0..p * p)
                .map(|n| {
                    let (i, j) = (n / p, n % p);
                    0.5 * (v[j * p + i] + v[i * p + j])
                })
                .collect();
            if self.intercept && !centred {
                // The intercept in the features' own units is `β₀ − c'β_x`:
                // `T V T'` with `T = [[1, −c'], [0, I]]`.
                let c: Vec<f64> = std::iter::once(0.0)
                    .chain(
                        idx.iter()
                            .map(|&i| self.origin.get(i).copied().unwrap_or(0.0)),
                    )
                    .collect();
                // Row 0 of `T V`: `v_0j − Σ_a c_a v_aj`.
                let row0: Vec<f64> = (0..p)
                    .map(|j| out[j] - (1..p).map(|a| c[a] * out[a * p + j]).sum::<f64>())
                    .collect();
                let v00 = row0[0] - (1..p).map(|b| c[b] * row0[b]).sum::<f64>();
                for j in 1..p {
                    out[j] = row0[j];
                    out[j * p] = row0[j];
                }
                out[0] = v00;
            }
            Some(out)
        }

        fn wald_alloc(&self, idx: &[usize], hac: bool, pick: &[usize], d: &[f64]) -> Option<f64> {
            let p = idx.len() + usize::from(self.intercept);
            // A test of every coefficient reads the frame the sums are kept
            // in, `d` moved there by `T⁻¹`.
            let every = self.intercept && pick.iter().copied().eq(0..p);
            let v = self.covariance_alloc_in(idx, hac, every)?;
            let q = pick.len();
            if q == 0 || d.len() != q || pick.iter().any(|&i| i >= p) {
                return None;
            }
            let moved: Vec<f64>;
            let d = if every {
                let c0: f64 = idx
                    .iter()
                    .zip(&d[1..])
                    .map(|(&i, &di)| self.origin.get(i).copied().unwrap_or(0.0) * di)
                    .sum();
                moved = std::iter::once(d[0] + c0)
                    .chain(d[1..].iter().copied())
                    .collect();
                &moved[..]
            } else {
                d
            };
            let v = &v;
            let sub: Vec<f64> = pick
                .iter()
                .flat_map(|&i| pick.iter().map(move |&j| v[i * p + j]))
                .collect();
            let (x, attempts) = crate::solve_spd(&sub, d, q, 1)?;
            let w: f64 = x.iter().zip(d).map(|(a, b)| a * b).sum();
            (attempts == 0 && w.is_finite()).then_some(w.max(0.0))
        }
    }

    /// The covariance, the standard errors and Wald's statistic read in the
    /// thread's kept buffers are the allocating forms', to the bit, over
    /// every subset of features, HC0 and Newey and West, with and without an
    /// intercept, on a sandwich young and old, one that does not factorize
    /// (a constant feature, an exact copy) and one folded through rows that
    /// only age.
    #[test]
    fn the_covariance_in_kept_buffers_is_the_allocating_one_to_the_bit() {
        let same = |a: Option<&[f64]>, b: Option<&[f64]>| {
            a.map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
                == b.map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
        };
        let mut seen = 0;
        for (intercept, lags, copy, constant) in [
            (true, 0, false, false),
            (true, 3, false, false),
            (false, 2, false, false),
            (true, 2, true, false),
            (true, 2, false, true),
        ] {
            let mut s = Sandwich::new(4, intercept, lags);
            let mut st = 53u64;
            for i in 0..200 {
                let a = lcg(&mut st);
                let x = [
                    a,
                    lcg(&mut st) + 5.0,
                    if copy { a } else { lcg(&mut st) },
                    if constant { 2.0 } else { lcg(&mut st) },
                ];
                let w = if i % 13 == 4 { 0.0 } else { 0.5 + lcg(&mut st) };
                s.update(&x, lcg(&mut st) * (1.0 + a.abs()), 0.98, w);
                if i % 9 != 0 && i > 5 {
                    continue;
                }
                for idx in [&[0, 1, 2, 3][..], &[2, 0], &[1], &[3, 1, 0], &[]] {
                    for hac in [false, true] {
                        let (got, want) = (s.covariance(idx, hac), s.covariance_alloc(idx, hac));
                        assert!(same(got.as_deref(), want.as_deref()), "row {i} {idx:?}");
                        seen += usize::from(got.is_some());
                        let off = usize::from(intercept);
                        let p = idx.len() + off;
                        // Picks at the last coefficient, every one, and a
                        // position past them (refused).
                        for pick in [vec![p.saturating_sub(1)], (0..p).collect(), vec![p]] {
                            if p == 0 {
                                continue;
                            }
                            let d: Vec<f64> = pick.iter().map(|&j| 0.1 * (j + 1) as f64).collect();
                            let (g, w) = (
                                s.wald(idx, hac, &pick, &d),
                                s.wald_alloc(idx, hac, &pick, &d),
                            );
                            assert_eq!(
                                g.map(f64::to_bits),
                                w.map(f64::to_bits),
                                "wald {i} {idx:?}"
                            );
                        }
                    }
                }
            }
        }
        assert!(seen > 400, "the covariances reached numbers: {seen}");
    }

    /// A sandwich over `k` rows of `(1, x)` at `lags` lags, its ring full.
    fn folded(k: usize, lags: usize, rows: usize, seed: u64) -> Sandwich {
        let mut s = Sandwich::new(k, true, lags);
        let mut st = seed;
        for _ in 0..rows {
            let x: Vec<f64> = (0..k).map(|_| lcg(&mut st) + 3.0).collect();
            s.update(&x, lcg(&mut st), 0.95, 1.0);
        }
        s
    }

    /// The shape a restored sandwich must hold, one part broken at a time:
    /// the configuration it was made for, each sum's size, the ring's depth
    /// and width, and every number finite. A fresh one and one with its
    /// ring full both hold it.
    #[test]
    fn each_part_of_the_shape_is_checked_alone() {
        assert!(Sandwich::new(2, true, 2).has_shape(2, true, 2));
        let s = folded(2, 2, 6, 17);
        assert_eq!((s.origin.len(), s.ring.len()), (2, 2));
        assert!(s.has_shape(2, true, 2));
        type Edit<'a> = (&'a str, &'a dyn Fn(&mut Sandwich));
        let broken: [Edit; 15] = [
            ("k", &|s| s.k = 3),
            ("intercept", &|s| s.intercept = false),
            ("lags", &|s| s.lags = 3),
            ("origin", &|s| {
                s.origin.pop();
            }),
            ("bread", &|s| {
                s.bread.pop();
            }),
            ("meat", &|s| {
                s.meat.pop();
            }),
            ("gammas", &|s| {
                s.gammas.pop();
            }),
            ("a gamma", &|s| {
                s.gammas[1].pop();
            }),
            ("ring depth", &|s| s.ring.push_back(vec![0.0; 3])),
            ("ring width", &|s| s.ring[1].push(0.0)),
            ("bread NaN", &|s| s.bread[4] = f64::NAN),
            ("meat inf", &|s| s.meat[8] = f64::INFINITY),
            ("gamma NaN", &|s| s.gammas[1][3] = f64::NAN),
            ("ring NaN", &|s| s.ring[1][2] = f64::NAN),
            ("origin NaN", &|s| s.origin[1] = f64::NAN),
        ];
        for (what, edit) in broken {
            let mut t = s.clone();
            edit(&mut t);
            assert!(!t.has_shape(2, true, 2), "{what}");
        }
        assert!(!s.has_shape(2, true, 3) && !s.has_shape(2, false, 2));
    }

    /// Wald's statistic is `d' V⁻¹ d` over the picked block of the
    /// covariance, solved by faer's LU (`crate::oracle`); it refuses an
    /// empty pick, a distance of another length, a position outside the
    /// covariance, and a block that does not factorize -- a fit whose
    /// residuals were all 0, so the meat is.
    #[test]
    fn wald_is_its_definition_and_refuses_what_it_cannot_test() {
        let s = folded(2, 2, 40, 23);
        let idx = [0, 1];
        let v = s.covariance(&idx, true).unwrap();
        let pick = [1, 2];
        let d = [0.3, -0.2];
        let v = &v;
        let sub: Vec<f64> = pick
            .iter()
            .flat_map(|&i| pick.iter().map(move |&j| v[i * 3 + j]))
            .collect();
        let x = crate::oracle::solve(&sub, &d);
        let want: f64 = x.iter().zip(&d).map(|(a, b)| a * b).sum();
        let got = s.wald(&idx, true, &pick, &d).unwrap();
        // Task 274: the model's Cholesky form of the same block against the
        // oracle's LU form, each side's rounding bounded (`crate::oracle`);
        // it was `1e-10` relative.
        // Measured on aarch64 (macOS): equal to the bit; the result moved by 100u of itself
        // fails it (6.5 times the bound).
        let bound = crate::oracle::quad_error(&sub, &d, &crate::oracle::cholesky_backward(&sub))
            + crate::oracle::quad_form_error(&sub, &d);
        crate::oracle::assert_within(got, want, bound, "wald");
        assert!(s.wald(&idx, true, &[], &[]).is_none(), "nothing picked");
        assert!(s.wald(&idx, true, &pick, &d[..1]).is_none(), "d too short");
        assert!(s.wald(&idx, true, &[0, 3], &d).is_none(), "outside");
        let mut quiet = Sandwich::new(2, true, 2);
        let mut st = 29u64;
        for _ in 0..40 {
            let x = [lcg(&mut st), lcg(&mut st)];
            quiet.update(&x, 0.0, 0.95, 1.0);
        }
        let v = quiet.covariance(&idx, true).unwrap();
        assert!(v.iter().all(|&a| a == 0.0), "no residual, no meat");
        assert!(quiet.wald(&idx, true, &pick, &d).is_none());
    }

    /// Task 252: with no intercept and no feature asked for there is no
    /// coefficient, so no covariance, no standard error and no Wald test,
    /// however many rows were folded; the same sandwich over its feature
    /// has all three.
    #[test]
    fn no_coefficient_has_no_covariance() {
        let mut s = Sandwich::new(1, false, 2);
        for i in 0..20 {
            let x = f64::from(i % 5) - 2.0;
            s.update(&[x], 0.1 * x + 0.05 * f64::from(i % 3), 1.0, 1.0);
        }
        assert!(s.covariance(&[], false).is_none());
        assert!(s.covariance(&[], true).is_none());
        assert!(s.standard_errors(&[], true).is_none());
        assert!(s.wald(&[], true, &[0], &[1.0]).is_none());
        assert!(s.covariance(&[0], true).is_some(), "the control");
    }

    /// Review 584 (M10-4, M10-5): **each member is its definition, row by
    /// row, and `hc0` is 2.0.0's to the bit.** Over a decayed stream of
    /// unequal weights, a sandwich of `hc0` alone is the plain one's bytes;
    /// one with `hc2` beside it reads the same `hc0`, and its `hc2` is the
    /// sandwich at the meat `Σ ω² (e/ε)² z z'` replayed longhand with the
    /// oracle's LU; a row whose inflation is not read (NaN, or below 1) only
    /// ages that meat; and with every inflation 1 the two members agree.
    #[test]
    fn each_member_is_its_definition_and_hc0_is_2_0_0s() {
        let k = 2;
        let d = 3;
        let mut st = 42u64;
        let mut rows = Vec::new();
        for i in 0..80 {
            let x = [lcg(&mut st) * 2.0 - 1.0, lcg(&mut st) * 3.0];
            let e = (0.3 + x[0].abs()) * (lcg(&mut st) - 0.5);
            let w = 0.5 + lcg(&mut st);
            let infl = match i % 7 {
                3 => f64::NAN,
                5 => 0.5,
                _ => 1.0 + 0.4 * lcg(&mut st),
            };
            rows.push((x, e, w, infl));
        }
        let lam = 0.97;
        let mut plain = Sandwich::new(k, true, 1);
        let mut hc0 = Sandwich::with_types(k, true, 1, &[RobustSeType::Hc0]);
        let mut both = Sandwich::with_types(k, true, 1, &RobustSeType::ALL);
        let mut ones = Sandwich::with_types(k, true, 1, &RobustSeType::ALL);
        let (mut bread, mut meat) = (vec![0.0; d * d], vec![0.0; d * d]);
        let origin = rows[0].0;
        for (x, e, w, infl) in &rows {
            plain.update(x, *e, lam, *w);
            hc0.update_inflated(x, *e, lam, *w, *infl);
            both.update_inflated(x, *e, lam, *w, *infl);
            ones.update_inflated(x, *e, lam, *w, 1.0);
            let z = [1.0, x[0] - origin[0], x[1] - origin[1]];
            let read = infl.is_finite() && *infl >= 1.0;
            for i in 0..d {
                for j in 0..d {
                    bread[i * d + j] = lam * bread[i * d + j] + w * z[i] * z[j];
                    meat[i * d + j] *= lam * lam;
                    if read {
                        meat[i * d + j] += w * w * e * e / (infl * infl) * z[i] * z[j];
                    }
                }
            }
        }
        assert_eq!(bits(&plain), bits(&hc0), "hc0 alone is 2.0.0's sandwich");
        assert_eq!(
            rmp_serde::to_vec(&plain).unwrap(),
            rmp_serde::to_vec(&hc0).unwrap()
        );
        let idx = [0, 1];
        let want0 = plain.covariance(&idx, false).unwrap();
        assert_eq!(both.covariance_of(&idx, RobustSeType::Hc0).unwrap(), want0);
        // The sandwich at the `hc2` meat, longhand, in the origin's frame:
        // `B⁻¹ M B⁻¹`, moved to the features' own units for the intercept
        // as the read does.
        // `X = B⁻¹ M` column by column, then `X B⁻¹` row by row.
        let mut x_mat = vec![0.0; d * d];
        for j in 0..d {
            let col: Vec<f64> = (0..d).map(|i| meat[i * d + j]).collect();
            for (i, v) in crate::oracle::solve(&bread, &col).into_iter().enumerate() {
                x_mat[i * d + j] = v;
            }
        }
        let mut cov = vec![0.0; d * d];
        for j in 0..d {
            let row = &x_mat[j * d..(j + 1) * d];
            for (i, v) in crate::oracle::solve(&bread, row).into_iter().enumerate() {
                cov[j * d + i] = v;
            }
        }
        let got = both.covariance_of(&idx, RobustSeType::Hc2).unwrap();
        // The slopes' block is frame-free.
        for i in 1..d {
            for j in 1..d {
                let w = cov[i * d + j];
                assert!(
                    (got[i * d + j] - w).abs() <= 1e-10 * w.abs().max(1e-12),
                    "({i},{j}): {} vs {w}",
                    got[i * d + j]
                );
            }
        }
        let a = ones.covariance_of(&idx, RobustSeType::Hc0).unwrap();
        let b = ones.covariance_of(&idx, RobustSeType::Hc2).unwrap();
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() <= 1e-12 * x.abs().max(1e-12), "{x} vs {y}");
        }
        assert!(
            both.covariance_of(&idx, RobustSeType::Hc2).unwrap()[4] < want0[4],
            "an inflation above 1 lowers the member"
        );
        assert!(
            Sandwich::new(k, true, 1)
                .covariance_of(&idx, RobustSeType::Hc2)
                .is_none()
        );
    }

    /// Review 584 (M10-3): **the M-estimator's sandwich is its definition.**
    /// Huber's scores at a cut `c`, `ψ = clamp(e, ±c)` with the bread's
    /// weight `ψ' = 1{|e| ≤ c}`, folded under decay at unequal weights: the
    /// covariance's slope block is `B⁻¹ M B⁻¹` with `B = Σ λ^age ω ψ' z z'`
    /// and `M = Σ λ^(2 age) ω² ψ² z z'` replayed longhand with the oracle's
    /// LU; least squares (`ψ' = 1`) reads the plain sandwich to the bit; and
    /// at a cut past every residual the two agree.
    #[test]
    fn the_m_estimators_sandwich_is_its_definition() {
        let d = 3;
        let mut st = 7u64;
        let rows: Vec<([f64; 2], f64, f64)> = (0..120)
            .map(|_| {
                let x = [lcg(&mut st) * 2.0 - 1.0, lcg(&mut st)];
                let e = (lcg(&mut st) - 0.5) * if lcg(&mut st) < 0.1 { 20.0 } else { 1.0 };
                (x, e, 0.5 + lcg(&mut st))
            })
            .collect();
        let (lam, c) = (0.98, 0.3);
        let mut m = Sandwich::new(2, true, 0);
        let mut ls = Sandwich::new(2, true, 0);
        let mut plain = Sandwich::new(2, true, 0);
        let mut wide = Sandwich::new(2, true, 0);
        let (mut bread, mut meat) = (vec![0.0; d * d], vec![0.0; d * d]);
        let origin = rows[0].0;
        for (x, e, w) in &rows {
            let (psi, dpsi) = (e.clamp(-c, c), f64::from(u8::from(e.abs() <= c)));
            m.update_scored(x, psi, dpsi, lam, *w, f64::NAN);
            ls.update_scored(x, *e, 1.0, lam, *w, f64::NAN);
            plain.update(x, *e, lam, *w);
            wide.update_scored(x, *e, 1.0, lam, *w, f64::NAN);
            let z = [1.0, x[0] - origin[0], x[1] - origin[1]];
            for i in 0..d {
                for j in 0..d {
                    bread[i * d + j] = lam * bread[i * d + j] + w * dpsi * z[i] * z[j];
                    meat[i * d + j] = lam * lam * meat[i * d + j] + w * w * psi * psi * z[i] * z[j];
                }
            }
        }
        assert_eq!(bits(&ls), bits(&plain));
        let mut x_mat = vec![0.0; d * d];
        for j in 0..d {
            let col: Vec<f64> = (0..d).map(|i| meat[i * d + j]).collect();
            for (i, v) in crate::oracle::solve(&bread, &col).into_iter().enumerate() {
                x_mat[i * d + j] = v;
            }
        }
        let got = m.covariance(&[0, 1], false).unwrap();
        for j in 1..d {
            let row = &x_mat[j * d..(j + 1) * d];
            let want = crate::oracle::solve(&bread, row);
            for i in 1..d {
                assert!(
                    (got[j * d + i] - want[i]).abs() <= 1e-9 * want[i].abs().max(1e-12),
                    "({j},{i}): {} vs {}",
                    got[j * d + i],
                    want[i]
                );
            }
        }
        assert_eq!(
            wide.covariance(&[0, 1], false),
            plain.covariance(&[0, 1], false)
        );
    }

    /// A draw uniform on `(0, 1)`.
    fn unif(st: &mut u64) -> f64 {
        (lcg(st) + 0.5).max(1e-300)
    }

    /// `B⁻¹ M B⁻¹` longhand by the oracle's LU, row-major `d × d`.
    fn sandwich_of(bread: &[f64], meat: &[f64], d: usize) -> Vec<f64> {
        let mut x_mat = vec![0.0; d * d];
        for j in 0..d {
            let col: Vec<f64> = (0..d).map(|i| meat[i * d + j]).collect();
            for (i, v) in crate::oracle::solve(bread, &col).into_iter().enumerate() {
                x_mat[i * d + j] = v;
            }
        }
        let mut cov = vec![0.0; d * d];
        for j in 0..d {
            let row = &x_mat[j * d..(j + 1) * d];
            for (i, v) in crate::oracle::solve(bread, row).into_iter().enumerate() {
                cov[j * d + i] = v;
            }
        }
        cov
    }

    /// Review 584 (M10-3): **the cluster member is its definition.** Rows
    /// in 300 sessions of 1 to 9 rows sharing a shock, decayed at unequal weights: the slopes'
    /// block is `B⁻¹ M B⁻¹` with `M = Σ_g s_g s_g'`, `s_g` each session's
    /// score sum at its rows' present weights, replayed longhand with the
    /// oracle's LU; with every row a session of its own it is `hc0` to
    /// rounding; a sandwich without the member keeps its bytes, and reads
    /// none.
    #[test]
    fn the_cluster_member_is_its_definition() {
        let (k, d, lam) = (2, 3, 0.999);
        let mut st = 11u64;
        let mut m = Sandwich::with_types(k, true, 0, &[RobustSeType::Hc0, RobustSeType::Cluster]);
        let mut each = m.clone();
        let mut plain = Sandwich::new(k, true, 0);
        let mut bread = vec![0.0; d * d];
        let mut closed = vec![0.0; d * d];
        let mut open = vec![0.0; d];
        let mut origin = None;
        for _ in 0..300 {
            let len = 1 + (unif(&mut st) * 9.0) as usize;
            let shock = unif(&mut st) - 0.5;
            for _ in 0..len {
                let x = [unif(&mut st) * 2.0 - 1.0, unif(&mut st)];
                let e = shock + 0.3 * (unif(&mut st) - 0.5);
                let w = 0.5 + unif(&mut st);
                m.update(&x, e, lam, w);
                each.update(&x, e, lam, w);
                each.close_cluster();
                plain.update(&x, e, lam, w);
                let o: [f64; 2] = *origin.get_or_insert(x);
                let z = [1.0, x[0] - o[0], x[1] - o[1]];
                for i in 0..d {
                    for j in 0..d {
                        bread[i * d + j] = lam * bread[i * d + j] + w * z[i] * z[j];
                        closed[i * d + j] *= lam * lam;
                    }
                    open[i] = lam * open[i] + w * e * z[i];
                }
            }
            m.close_cluster();
            for i in 0..d {
                for j in 0..d {
                    closed[i * d + j] += open[i] * open[j];
                }
            }
            open.iter_mut().for_each(|v| *v = 0.0);
        }
        let idx = [0, 1];
        let want = sandwich_of(&bread, &closed, d);
        let got = m.covariance_of(&idx, RobustSeType::Cluster).unwrap();
        for i in 1..d {
            for j in 1..d {
                let w = want[i * d + j];
                assert!(
                    (got[i * d + j] - w).abs() <= 1e-9 * w.abs().max(1e-12),
                    "({i},{j}): {} vs {w}",
                    got[i * d + j]
                );
            }
        }
        assert!(
            got[0] > 1.5 * m.covariance_of(&idx, RobustSeType::Hc0).unwrap()[0],
            "a shock shared by a session's rows widens the cluster member: {} vs {}",
            got[0],
            m.covariance_of(&idx, RobustSeType::Hc0).unwrap()[0]
        );
        let a = each.covariance_of(&idx, RobustSeType::Cluster).unwrap();
        let b = each.covariance_of(&idx, RobustSeType::Hc0).unwrap();
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() <= 1e-10 * x.abs().max(1e-12), "{x} vs {y}");
        }
        assert_eq!(
            plain.covariance_of(&idx, RobustSeType::Hc0),
            m.covariance_of(&idx, RobustSeType::Hc0)
        );
        assert!(plain.covariance_of(&idx, RobustSeType::Cluster).is_none());
        let fresh = Sandwich::with_types(k, true, 0, &[RobustSeType::Cluster]);
        assert!(fresh.covariance_of(&idx, RobustSeType::Cluster).is_none());
        assert!(fresh.has_shape_with_types(k, true, 0, Some(&[RobustSeType::Cluster])));
        assert!(!fresh.has_shape_with_types(k, true, 0, Some(&[RobustSeType::Hc0])));
        assert!(!plain.has_shape_with_types(k, true, 0, Some(&[RobustSeType::Cluster])));
        let back: Sandwich = rmp_serde::from_slice(&rmp_serde::to_vec(&m).unwrap()).unwrap();
        assert_eq!(back, m);
    }

    /// Review 584 (M10-3): **Hall and Sheather's bandwidth is statsmodels'**
    /// (`hall_sheather(n, q)`, read 2026-12-02), to its last digits.
    #[test]
    fn hall_sheathers_bandwidth_is_statsmodels() {
        for (n, q, want) in [
            (1000.0, 0.5, 0.097_155_902_620_517_86),
            (250.0, 0.1, 0.054_923_223_245_267_1),
            (5000.0, 0.9, 0.020_233_888_444_242_19),
        ] {
            let got = hall_sheather(n, q);
            assert!(
                (got - want).abs() <= 1e-14 * want,
                "{n} {q}: {got} vs {want}"
            );
        }
    }

    /// Review 584 (M10-3): **a quantile fit's sandwich is the M-estimator's
    /// over the density.** Its covariance is `B⁻¹ M B⁻¹ / f̂²`, `M` of the
    /// scores `τ − 1{e ≤ 0}`, replayed longhand at the density it reads;
    /// the density of standard normal residuals at their median reads
    /// `φ(0)` and of uniform ones on `[−1, 1]` at their 0.3 quantile `½`,
    /// within the kernel's sampling error at 40,000 rows; the residuals'
    /// quartiles are read on their own sides of 0; a row whose target is
    /// not finite folds nothing into the density; and it saves and loads.
    #[test]
    fn a_quantile_fits_sandwich_is_the_m_estimators_over_the_density() {
        let (k, d) = (1, 2);
        let mut st = 5u64;
        for (tau, dist) in [(0.5, 0), (0.3, 1)] {
            let mut s = Sandwich::new(k, true, 0).with_quantile(tau);
            assert!(s.is_quantile());
            let mut bread = vec![0.0; d * d];
            let mut meat = vec![0.0; d * d];
            let mut origin = None;
            for _ in 0..40_000 {
                let x = [unif(&mut st) * 4.0];
                let u = unif(&mut st);
                let noise = if dist == 0 {
                    crate::special::ndtri(u)
                } else {
                    2.0 * u - 1.0
                };
                // Residuals about the noise's own `tau` quantile.
                let q = if dist == 0 {
                    crate::special::ndtri(tau)
                } else {
                    2.0 * tau - 1.0
                };
                let e = noise - q;
                s.update_quantile(&x, e, 3.0 + 2.0 * x[0] + e, 1.0, 1.0);
                let o: [f64; 1] = *origin.get_or_insert(x);
                let z = [1.0, x[0] - o[0]];
                let psi = if e > 0.0 { tau } else { tau - 1.0 };
                for i in 0..d {
                    for j in 0..d {
                        bread[i * d + j] += z[i] * z[j];
                        meat[i * d + j] += psi * psi * z[i] * z[j];
                    }
                }
            }
            let dens = s.more().unwrap().density.as_ref().unwrap();
            let f = dens.density().unwrap();
            let truth = if dist == 0 {
                (-0.5 * crate::special::ndtri(tau).powi(2)).exp()
                    / (2.0 * std::f64::consts::PI).sqrt()
            } else {
                0.5
            };
            assert!((f / truth - 1.0).abs() < 0.06, "tau {tau}: {f} vs {truth}");
            // Each quartile on its own side of 0.
            let (q1, q3) = (dens.quartile(0.25).unwrap(), dens.quartile(0.75).unwrap());
            let (w1, w3) = if dist == 0 {
                let c = crate::special::ndtri(tau);
                (
                    crate::special::ndtri(0.25) - c,
                    crate::special::ndtri(0.75) - c,
                )
            } else {
                (-0.5 - (2.0 * tau - 1.0), 0.5 - (2.0 * tau - 1.0))
            };
            assert!(
                (q1 - w1).abs() < 0.03 && (q3 - w3).abs() < 0.03,
                "{q1} {q3} vs {w1} {w3}"
            );
            let mut want = sandwich_of(&bread, &meat, d);
            want.iter_mut().for_each(|v| *v /= f * f);
            let got = s.covariance(&[0], false).unwrap();
            let w = want[3];
            assert!((got[3] - w).abs() <= 1e-9 * w, "{} vs {w}", got[3]);
            let before = dens.clone();
            s.update_quantile(&[0.5], 0.1, f64::NAN, 1.0, 1.0);
            let after = s.more().unwrap().density.as_ref().unwrap();
            assert_eq!((after.kde, after.w), (before.kde, before.w));
            let back: Sandwich = rmp_serde::from_slice(&rmp_serde::to_vec(&s).unwrap()).unwrap();
            assert_eq!(back, s);
            assert!(back.has_shape_full(k, true, 0, None, Some(tau)));
            assert!(!back.has_shape_full(k, true, 0, None, None));
            assert!(!Sandwich::new(k, true, 0).has_shape_full(k, true, 0, None, Some(tau)));
        }
        // No density yet, no covariance: a quantile fit's errors are over it.
        let mut s = Sandwich::new(k, true, 0).with_quantile(0.5);
        s.update_quantile(&[1.0], 0.2, 1.0, 1.0, 1.0);
        s.update_quantile(&[2.0], -0.2, 1.0, 1.0, 1.0);
        assert!(s.covariance(&[0], false).is_none());
    }

    /// PLAN 656 (THY-13 (4)): the origin is the first folded row's, and
    /// again the first row's after a decay that leaves every sum kept about
    /// it at 0 (`λ = 0`): the sandwich is then a fresh one's, to the bit,
    /// with the `hc2` meat and the lags, where it was kept about a row at
    /// `1e9` the fit had forgotten. A decay that leaves any sum (`λ =
    /// 1e-150`) keeps the origin.
    #[test]
    fn a_decay_that_forgets_every_sum_re_anchors_the_origin() {
        let types = [RobustSeType::Hc0, RobustSeType::Hc2];
        let mut st = 7u64;
        let rows: Vec<([f64; 2], f64)> = (0..40)
            .map(|_| ([lcg(&mut st), 3.0 + lcg(&mut st)], lcg(&mut st)))
            .collect();
        let mut s = Sandwich::with_types(2, true, 2, &types);
        for _ in 0..5 {
            s.update_inflated(&[1e9, -1e9], 0.3, 0.9, 1.0, 1.5);
        }
        let mut fresh = Sandwich::with_types(2, true, 2, &types);
        for (i, (x, e)) in rows.iter().enumerate() {
            let lam = if i == 0 { 0.0 } else { 0.95 };
            s.update_inflated(x, *e, lam, 1.0, 1.25);
            fresh.update_inflated(x, *e, lam, 1.0, 1.25);
        }
        assert_eq!(s.origin, rows[0].0.to_vec());
        assert_eq!(bits(&s), bits(&fresh));
        assert_eq!(
            s.covariance_of(&[0, 1], RobustSeType::Hc2)
                .map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()),
            fresh
                .covariance_of(&[0, 1], RobustSeType::Hc2)
                .map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
        );
        // A decay that keeps a sum keeps the origin.
        let mut kept = Sandwich::new(2, true, 1);
        kept.update(&[1e9, -1e9], 0.3, 1.0, 1.0);
        kept.update(&[1.0, 2.0], 0.3, 1e-150, 1.0);
        assert_eq!(kept.origin, vec![1e9, -1e9]);
    }
}

#[cfg(test)]
mod cost_tests;

#[cfg(test)]
mod cover_tests;

#[cfg(test)]
mod kernel_tests;

#[cfg(test)]
mod penalty_tests;

#[cfg(test)]
thread_local! {
    /// The meats this thread solved one at a time ([`Sandwich::sandwiches`]):
    /// past [`BATCH_MAX`] they must be, up to it they need not be, and no
    /// output shows which.
    static SOLVED_ALONE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[path = "sandwich/mutant_tests.rs"]
mod mutant_tests;

#[cfg(test)]
mod reads_tests;

#[cfg(test)]
mod state_tests;

#[cfg(test)]
mod sums_tests;

#[cfg(test)]
mod guard_tests;
