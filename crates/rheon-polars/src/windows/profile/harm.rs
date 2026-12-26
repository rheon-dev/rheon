//! The harmonic form of a profile: a Fourier series in the phase, fitted
//! by exponentially weighted least squares on the group's rows.
//!
//! With the phase `φ ∈ [0, 1)` and `K` harmonics, a row's basis is
//! `z(φ) = (1, cos 2πφ, sin 2πφ, …, cos 2πKφ, sin 2πKφ)`, `p = 2K + 1`
//! terms, and `ωᵢ = wᵢ dᵢ` is row `i`'s weight times its decay to the row
//! read. The mean profile at `φ` is `μ̂(φ) = z(φ)ᵀ β`, `β = G⁻¹ r₁`, with
//! `G = Σ ω z zᵀ` and `r₁ = Σ ω z x`. A decay scales `G` and `r₁` alike, so
//! it drops out of the coefficients.
//!
//! **The variance is the fit of the squared residuals about the curve**, on
//! the same basis: `v(φ) = z(φ)ᵀ G⁻¹ q`, `q = Σ ω z (x − zᵀβ)²`. Its
//! expectation under rows of equal noise `σ²` about a curve the basis holds
//! is `c_B(φ) σ²`, whatever the curve's shape, with
//! `c_B(φ) = Σ aᵢ (1 − 2 hᵢ + zᵢᵀ M zᵢ)`, `aᵢ = ωᵢ zᵢᵀ G⁻¹ z(φ)` the fit's
//! weights at `φ` (they sum to 1), `hᵢ = ωᵢ zᵢᵀ G⁻¹ zᵢ` row `i`'s leverage
//! and `M = G⁻¹ G₂ G⁻¹`, `G₂ = Σ ω² z zᵀ`. The default (`bias=False`) reads
//! `v / c_B`, unbiased; `bias=True` reads `v`. On the indicator basis of a
//! bucket `v` is the bucket's `M2 / V1` and `c_B` its `(V1² − V2) / V1²`, so
//! both readings are the bucket form's. A fit of `x²` less the square of the
//! fit of `x` is not this: where the mean is not flat, `x²`'s harmonics run
//! to `2K` and the `K`-harmonic fit of it is biased by the curve's shape
//! (`−(A²/2) cos 4πφ` for a curve `A cos 2πφ` at `K = 1`, at any number of
//! rows), and its error grows with the curve's amplitude times the noise.
//!
//! **One pass.** The residuals need the final `β`, but products of Fourier
//! terms are Fourier terms (`cos a cos b = (cos(a − b) + cos(a + b)) / 2`,
//! and so on), so every sum the read needs is a linear function of the
//! weights' Fourier sums: `S = Σ ω y` and `S₂ = Σ ω² y` on the basis `y` of
//! `3K` harmonics, `T = Σ ω (x − c) y` on `2K` and `U = Σ ω (x − c)² y` on
//! `K` (`c` a shift, below). `G` and `G₂` are `S` and `S₂` on pairs of
//! terms, `r₁` is `T`'s first `p` entries, and with `γ` the coefficients of
//! `μ̂(φ)²` (a series of `2K` harmonics), `q = U − 2 Hβ + C γ`, `H` and `C`
//! being `T` and `S` on pairs of terms. A mean keeps `S` and `S₂` to `2K`
//! and `T` to `K`. A row's update is `O(K)` numbers: `18K + 7` for a
//! variance, `10K + 6` for a mean.
//!
//! **A read with no freedom, or reaching past its rows, is withheld.**
//! `c(φ) = 1 − Σ aᵢ² = 1 − z(φ)ᵀ G⁻¹ G₂ G⁻¹ z(φ)` is, under equal noise, one
//! less the fitted mean's variance at `φ` over one row's: below 0 (past
//! `−PIVOT`, since a fit through as many rows as terms read at a row's
//! phase is 0 to rounding, one row's read, as a bucket of one row gives) the
//! fit there is noisier than a single row read alone, which is a phase no
//! row has reached (the weights `aᵢ` swing either side of 0, far from the
//! rows). The mean and the variance are withheld there, as a bucket no row
//! has reached is. The variance is also withheld where `c_B(φ)` is not
//! above `PIVOT` (no residual freedom: as many rows as terms, or a phase
//! held by one row while the others' weight has decayed away, where `v` is
//! 0 whatever the noise and rounding alone decides its sign), and where `v`
//! is negative, which takes weights `aᵢ` below 0 that outweigh the rest.
//!
//! **Withheld** too where the rows read are fewer than `min_samples`, or
//! where `G` is not positive definite as it stands (fewer than `p` distinct
//! phases, or as good as): its Cholesky factor meets a pivot at or below
//! `PIVOT` times `G`'s largest diagonal entry, where rounding alone would
//! pass a rank-deficient `G` as definite. No jitter is added: a fit on a
//! jitter is no fit of the rows. The fit's
//! weight at `φ`, `n_eff(φ) = 1 / (z(φ)ᵀ G⁻¹ z(φ))`, the reciprocal of its
//! variance factor there, must be finite and above 0 too: for the
//! indicator basis of a bucket it is the bucket's weight exactly.
//!
//! **Under a window** the rows are kept in two stacks, as a bucket's are:
//! each front row keeps the sums of itself and every front row newer than
//! it, so a row leaves by dropping its own, never by a subtraction, whose
//! roundings would build up over a long stream. Every read is a ratio in
//! which a common decay cancels, so the two stacks are read at the newer
//! one's time, not decayed to the row read: a phase whose rows are more
//! than 1,074 half-lives old reads as it did, as a bucket does.

use std::collections::VecDeque;

use rheon_core::ClockValue;
use serde::{Deserialize, Serialize};

use super::super::KernelDef;

/// A Cholesky pivot at or below this share of the Gram's largest diagonal
/// entry is a Gram that is not positive definite as it stands: a
/// rank-deficient Gram's pivots are rounding, about `1e-16` of it. Also the
/// floor of the variance's residual share `c_B(φ)`.
const PIVOT: f64 = 1e-12;

/// The Cholesky factor `L` of the `p × p` symmetric `a` (row-major) into
/// `l`, with no jitter; `false` where `A` is not positive definite as
/// [`PIVOT`] reads it.
fn factor(a: &[f64], p: usize, l: &mut Vec<f64>) -> bool {
    let scale = (0..p).map(|i| a[i * p + i]).fold(0.0, f64::max);
    if !(scale > 0.0 && scale.is_finite()) {
        return false;
    }
    l.clear();
    l.resize(p * p, 0.0);
    for j in 0..p {
        let mut d = a[j * p + j];
        for k in 0..j {
            d -= l[j * p + k] * l[j * p + k];
        }
        if d.is_nan() || d <= PIVOT * scale {
            return false;
        }
        let d = d.sqrt();
        l[j * p + j] = d;
        for i in j + 1..p {
            let mut v = a[i * p + j];
            for k in 0..j {
                v -= l[i * p + k] * l[j * p + k];
            }
            l[i * p + j] = v / d;
        }
    }
    true
}

/// `col ← A⁻¹ col` from `A`'s factor `l`: the forward and the backward
/// substitution.
fn solve_col(l: &[f64], col: &mut [f64], p: usize) {
    for i in 0..p {
        let mut v = col[i];
        for k in 0..i {
            v -= l[i * p + k] * col[k];
        }
        col[i] = v / l[i * p + i];
    }
    for i in (0..p).rev() {
        let mut v = col[i];
        for k in i + 1..p {
            v -= l[k * p + i] * col[k];
        }
        col[i] = v / l[i * p + i];
    }
}

/// `A⁻¹` from `A`'s factor `l` into `inv`, column `c` at `inv[c p ..]`: the
/// bits [`solve_col`] gives each column of the identity. The columns are
/// solved together, row by row (`x`, row-major, holds them), so each step
/// is one scaled row taken from another, which runs as a vector; each entry
/// sees the same operations in the same order as its column's solve. The
/// forward pass skips the entries above the diagonal of each column, which
/// are 0 there and leave every entry they meet as it was.
fn inverse(l: &[f64], p: usize, x: &mut Vec<f64>, inv: &mut Vec<f64>) {
    x.clear();
    x.resize(p * p, 0.0);
    for i in 0..p {
        let (done, rest) = x.split_at_mut(i * p);
        let row = &mut rest[..p];
        row[i] = 1.0;
        for k in 0..i {
            let lik = l[i * p + k];
            let from = &done[k * p..k * p + k + 1];
            for (r, f) in row[..=k].iter_mut().zip(from) {
                *r -= lik * f;
            }
        }
        let d = l[i * p + i];
        for r in &mut row[..=i] {
            *r /= d;
        }
    }
    for i in (0..p).rev() {
        let (head, later) = x.split_at_mut((i + 1) * p);
        let row = &mut head[i * p..];
        for k in i + 1..p {
            let lki = l[k * p + i];
            let from = &later[(k - i - 1) * p..(k - i) * p];
            for (r, f) in row.iter_mut().zip(from) {
                *r -= lki * f;
            }
        }
        let d = l[i * p + i];
        for r in row.iter_mut() {
            *r /= d;
        }
    }
    inv.clear();
    inv.resize(p * p, 0.0);
    for i in 0..p {
        for c in 0..p {
            inv[c * p + i] = x[i * p + c];
        }
    }
}

/// Solve `A X = B` for the columns of `b` (column-major, `p` a column);
/// `None` where `A` is not positive definite.
#[cfg(test)]
fn solve(a: &[f64], b: &[f64], p: usize) -> Option<Vec<f64>> {
    let mut l = Vec::new();
    if !factor(a, p, &mut l) {
        return None;
    }
    let mut x = b.to_vec();
    for col in x.chunks_mut(p) {
        solve_col(&l, col, p);
    }
    Some(x)
}
use super::{ProfileDef, ProfileStat, outside};

/// The basis at phase `phi`, `p = 2K + 1` terms, into `z`.
pub(super) fn basis(k: u32, phi: f64, z: &mut Vec<f64>) {
    z.clear();
    z.push(1.0);
    for h in 1..=k {
        // The `libm` crate's, not the platform's: the basis is the same
        // bits on every platform (the sums' decay factors are the
        // platform's `exp2`, so the state is not).
        let a = std::f64::consts::TAU * f64::from(h) * phi;
        z.push(libm::cos(a));
        z.push(libm::sin(a));
    }
}

/// The basis of `m ≥ k` harmonics at `phi` into `y`: the first `k` as
/// [`basis`] gives them, the rest by the angle-addition formulas from them,
/// `cos (h − k + k)θ` and `sin (h − k + k)θ`, which are plain arithmetic.
fn basis_to(k: u32, m: u32, phi: f64, y: &mut Vec<f64>) {
    basis(k, phi, y);
    let (ck, sk) = (y[2 * k as usize - 1], y[2 * k as usize]);
    for h in k + 1..=m {
        let at = 2 * (h - k) as usize;
        let (c, s) = (y[at - 1], y[at]);
        y.push(c * ck - s * sk);
        y.push(s * ck + c * sk);
    }
}

/// Where `cos mθ` sits in a Fourier vector `(1, cos, sin, cos 2, sin 2, …)`.
#[inline]
fn cos_at(m: usize) -> usize {
    if m == 0 { 0 } else { 2 * m - 1 }
}

/// The product of entries `i` and `j` of two Fourier vectors as two
/// entries of one, `(index, coefficient)`: with `a` and `b` their
/// harmonics, `cos a cos b = (cos(a − b) + cos(a + b)) / 2`, `sin a sin b =
/// (cos(a − b) − cos(a + b)) / 2`, `sin a cos b = (sin(a + b) + sin(a − b))
/// / 2`, and `sin(−m) = −sin m`, `sin 0 = 0` (a coefficient of 0).
#[inline]
fn pair(i: usize, j: usize) -> [(usize, f64); 2] {
    let (a, b) = (i.div_ceil(2), j.div_ceil(2));
    let (sa, sb) = (i > 0 && i.is_multiple_of(2), j > 0 && j.is_multiple_of(2));
    let (d, flip) = if a >= b {
        (a - b, false)
    } else {
        (b - a, true)
    };
    let s = a + b;
    // `sin(a − b)` at `d`, its sign by the order of `a` and `b`.
    let sin_d = |c: f64| {
        if d == 0 {
            (0, 0.0)
        } else {
            (2 * d, if flip { -c } else { c })
        }
    };
    match (sa, sb) {
        (false, false) => [(cos_at(d), 0.5), (cos_at(s), 0.5)],
        (true, true) => [(cos_at(d), 0.5), (cos_at(s), -0.5)],
        (true, false) => [(2 * s, 0.5), sin_d(0.5)],
        (false, true) => [(2 * s, 0.5), sin_d(-0.5)],
    }
}

/// The sum `Σ ω f g` of a product of entries `i`, `j`, read from the
/// Fourier sums `sums = Σ ω y`.
fn on_pair(sums: &[f64], i: usize, j: usize) -> f64 {
    pair(i, j).iter().map(|&(k, c)| c * sums[k]).sum()
}

/// The product of two Fourier series, of `(a.len() − 1) / 2` and
/// `(b.len() − 1) / 2` harmonics, as one of their sum.
fn product(a: &[f64], b: &[f64], out: &mut Vec<f64>) {
    out.clear();
    out.resize(a.len() + b.len() - 1, 0.0);
    for (i, &x) in a.iter().enumerate() {
        if x == 0.0 {
            continue;
        }
        for (j, &y) in b.iter().enumerate() {
            for (k, c) in pair(i, j) {
                out[k] += c * x * y;
            }
        }
    }
}

/// `Σ ω (Σᵢ aᵢ zᵢ)(Σⱼ bⱼ yⱼ)` for two series `a` and `b`, read from the
/// Fourier sums `sums = Σ ω y`, which reach their harmonics' sum.
fn on_product(sums: &[f64], a: &[f64], b: &[f64]) -> f64 {
    let mut total = 0.0;
    for (i, &x) in a.iter().enumerate() {
        if x == 0.0 {
            continue;
        }
        for (j, &y) in b.iter().enumerate() {
            total += x * y * on_pair(sums, i, j);
        }
    }
    total
}

/// The quadratic form `zᵀ Q z` of a symmetric `p × p` `q` (row-major) as a
/// Fourier series of `2K` harmonics.
fn quadratic(q: &[f64], p: usize, out: &mut Vec<f64>) {
    out.clear();
    out.resize(2 * p - 1, 0.0);
    for i in 0..p {
        for j in 0..p {
            for (k, c) in pair(i, j) {
                out[k] += c * q[i * p + j];
            }
        }
    }
}

/// The working arrays of a read, kept between rows so that a row's read
/// allocates nothing; none of them is state. A thread's reads use them one
/// at a time.
#[derive(Debug, Default)]
struct Scratch {
    /// `G` and `G₂`, row-major, and `G`'s Cholesky factor.
    a: Vec<f64>,
    g2: Vec<f64>,
    l: Vec<f64>,
    /// `β` and `g = G⁻¹ z(φ)`.
    beta: Vec<f64>,
    g: Vec<f64>,
    /// `G⁻¹` (by columns) and the rows the inverse is solved in.
    inv: Vec<f64>,
    x: Vec<f64>,
    /// `G⁻¹ G₂` and `M = G⁻¹ G₂ G⁻¹`.
    t: Vec<f64>,
    m: Vec<f64>,
    /// The fitted curve's square and a quadratic form, as series.
    sq: Vec<f64>,
    quad: Vec<f64>,
    /// The basis at the phase read, and at a row's phase.
    z: Vec<f64>,
    y: Vec<f64>,
    /// The two stacks of a window, merged.
    all: Option<Gram>,
}

thread_local! {
    static SCRATCH: std::cell::Cell<Option<Box<Scratch>>> = const { std::cell::Cell::new(None) };
}

/// `f` on this thread's [`Scratch`], lent out for the call and put back
/// after it (`rheon_core::scratch` says why a thread's buffer is lent, not
/// borrowed); a call that finds it out, such as a nested one, gets a fresh one.
fn with_scratch<T>(f: impl FnOnce(&mut Scratch) -> T) -> T {
    let mut sc = SCRATCH.take().unwrap_or_default();
    let out = f(&mut sc);
    SCRATCH.set(Some(sc));
    out
}

impl Scratch {
    /// `c_B(φ) = Σ aᵢ (1 − 2 hᵢ + zᵢᵀ M zᵢ)` (module docs), from `g = G⁻¹
    /// z(φ)`, `G⁻¹` and `G₂` as [`Gram::read`] left them: `Σ aᵢ = 1`,
    /// `Σ aᵢ hᵢ = Σ ω² (zᵀg)(zᵀ G⁻¹ z)` and `Σ aᵢ zᵢᵀ M zᵢ = Σ ω (zᵀg)(zᵀ M
    /// z)`, each a product of series read from `s2` or `s`. Each product of
    /// matrices adds a scaled row of the right factor at a time, which runs
    /// as a vector, each entry's terms in the order of its dot product.
    fn share_b(&mut self, s: &[f64], s2: &[f64], p: usize) -> f64 {
        // What `Iterator::sum` starts from, so each entry is its sum's bits.
        let zero = std::iter::empty::<f64>().sum::<f64>();
        let (inv, g2) = (&self.inv[..], &self.g2[..]);
        // `t = G⁻¹ G₂`; `inv[i p + k]` is entry `k` of column `i` of the
        // inverse, read as its row `i` as the dot product read it.
        self.t.clear();
        self.t.resize(p * p, zero);
        for i in 0..p {
            let row = &mut self.t[i * p..(i + 1) * p];
            for k in 0..p {
                let f = inv[i * p + k];
                for (r, b) in row.iter_mut().zip(&g2[k * p..(k + 1) * p]) {
                    *r += f * b;
                }
            }
        }
        // `M = t G⁻¹`.
        self.m.clear();
        self.m.resize(p * p, zero);
        for i in 0..p {
            let row = &mut self.m[i * p..(i + 1) * p];
            for k in 0..p {
                let f = self.t[i * p + k];
                for (r, b) in row.iter_mut().zip(&inv[k * p..(k + 1) * p]) {
                    *r += f * b;
                }
            }
        }
        quadratic(inv, p, &mut self.quad);
        let lev = on_product(s2, &self.g, &self.quad);
        quadratic(&self.m, p, &mut self.quad);
        let spread = on_product(s, &self.g, &self.quad);
        1.0 - 2.0 * lev + spread
    }
}

/// The weighted Fourier sums of `n` rows, seen from `tau` (module
/// docs): `s = Σ ω y` and `s2 = Σ ω² y` on `3K` harmonics (`2K` for a mean),
/// `t = Σ ω (x − c) y` on `2K` (`K`), and `u = Σ ω (x − c)² y` on `K` (none
/// for a mean), `c` a shift near the rows' weighted mean.
///
/// The sums are taken about `c` because the variance is a difference of
/// terms of the level's size: of a level near 100 that moves by `1e-3`
/// about its curve, `x²` is `1e4` and agrees with the curve's square to ten
/// digits, so sums of `x` itself kept six of the variance's digits. Of
/// `x − c` they are of the spread's size. The fit is the same: the basis
/// holds the constant, so the fit of `x − c` is the fit of `x` less `c`,
/// and the residuals do not move. Each row moves `c` to the rows' weighted
/// mean, a step of Welford's, and the sums with it ([`Gram::shift`]); a
/// merge takes the other's sums to this one's `c`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Gram {
    n: f64,
    s: Vec<f64>,
    s2: Vec<f64>,
    t: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    u: Vec<f64>,
    tau: f64,
    /// The shift the sums are taken about; 0 takes them of `x` itself.
    #[serde(default)]
    c: f64,
}

/// The lengths of a Gram's `s` (and `s2`), `t` and `u` at `k` harmonics.
fn lengths(k: u32, var: bool) -> (usize, usize, usize) {
    let k = k as usize;
    if var {
        (6 * k + 1, 4 * k + 1, 2 * k + 1)
    } else {
        (4 * k + 1, 2 * k + 1, 0)
    }
}

impl Gram {
    /// No rows, of `k` harmonics; `var` keeps what a variance reads.
    pub(super) fn empty(k: u32, var: bool) -> Self {
        let (ns, nt, nu) = lengths(k, var);
        Self {
            n: 0.0,
            s: vec![0.0; ns],
            s2: vec![0.0; ns],
            t: vec![0.0; nt],
            u: vec![0.0; nu],
            tau: f64::NAN,
            c: 0.0,
        }
    }

    /// The harmonics `K`.
    fn k(&self) -> u32 {
        let v = if self.u.is_empty() { &self.t } else { &self.u };
        u32::try_from((v.len() - 1) / 2).unwrap_or(u32::MAX)
    }

    fn p(&self) -> usize {
        2 * self.k() as usize + 1
    }

    /// No rows, shaped as this one.
    #[cfg(test)]
    fn cleared(&self, tau: f64) -> Gram {
        Gram {
            tau,
            ..Gram::empty(self.k(), !self.u.is_empty())
        }
    }

    /// Seen from `tau`, at or after its own.
    #[cfg(test)]
    fn at(&self, k: &KernelDef, tau: f64) -> Gram {
        if self.n == 0.0 {
            return self.cleared(tau);
        }
        let d = k.discount(tau - self.tau);
        // `s2` holds squared weights: a decay of `d` scales it by `d²`.
        let dd = d * d;
        Gram {
            n: self.n,
            s: self.s.iter().map(|v| v * d).collect(),
            s2: self.s2.iter().map(|v| v * dd).collect(),
            t: self.t.iter().map(|v| v * d).collect(),
            u: self.u.iter().map(|v| v * d).collect(),
            tau,
            c: self.c,
        }
    }

    /// [`Self::at`] in place: the same products, so the same bits.
    fn decay_to(&mut self, k: &KernelDef, tau: f64) {
        if self.n == 0.0 {
            for v in [&mut self.s, &mut self.s2, &mut self.t, &mut self.u] {
                v.fill(0.0);
            }
            self.c = 0.0;
        } else {
            let d = k.discount(tau - self.tau);
            let dd = d * d;
            for v in [&mut self.s, &mut self.t, &mut self.u] {
                for v in v.iter_mut() {
                    *v *= d;
                }
            }
            for v in &mut self.s2 {
                *v *= dd;
            }
        }
        self.tau = tau;
    }

    /// `self.at(k, back.tau).merge(&back)` into `out`, both holding rows:
    /// [`Self::merge`]'s arithmetic, with `back` read at its own time
    /// (a discount of 1 exactly) and no array allocated.
    fn merged_into(&self, k: &KernelDef, back: &Gram, out: &mut Gram) {
        let at = back.tau;
        let d = k.discount(at - self.tau);
        let dd = d * d;
        let delta = back.c - self.c;
        let scaled = |out: &mut Vec<f64>, a: &[f64], f: f64| {
            out.clear();
            out.extend(a.iter().map(|v| v * f));
        };
        scaled(&mut out.s, &self.s, d);
        scaled(&mut out.s2, &self.s2, dd);
        scaled(&mut out.t, &self.t, d);
        scaled(&mut out.u, &self.u, d);
        out.n = self.n + back.n;
        out.tau = at;
        out.c = self.c;
        for i in 0..out.u.len() {
            out.u[i] += back.u[i] + delta * (2.0 * back.t[i] + delta * back.s[i]);
        }
        for i in 0..out.t.len() {
            out.t[i] += back.t[i] + delta * back.s[i];
        }
        for (a, b) in [(&mut out.s, &back.s), (&mut out.s2, &back.s2)] {
            for (a, b) in a.iter_mut().zip(b) {
                *a += b;
            }
        }
    }

    /// The sums taken about `m` where they were about `c`: with `δ = c −
    /// m`, `Σ ω y (x − m) = t + δ s` and `Σ ω y (x − m)² = u + 2δ t + δ² s`.
    fn shift(&mut self, m: f64) {
        let delta = self.c - m;
        for i in 0..self.u.len() {
            self.u[i] += delta * (2.0 * self.t[i] + delta * self.s[i]);
        }
        for i in 0..self.t.len() {
            self.t[i] += delta * self.s[i];
        }
        self.c = m;
    }

    /// Add a row of basis `y` (to `s`'s harmonics), value `x` and weight
    /// `w`, seen from `self.tau`.
    fn add(&mut self, y: &[f64], x: f64, w: f64) {
        self.n += 1.0;
        // The shift moves to the weighted mean with the row in it, `c +
        // (t₀ + w (x − c)) / W'`, `t₀ = Σ ω (x − c)` and `W' = Σ ω + w`,
        // above 0: a row is added only at a weight above 0. On the first row
        // it is `x`, to the rounding of `w x / w`.
        self.shift(self.c + (self.t[0] + w * (x - self.c)) / (self.s[0] + w));
        let e = x - self.c;
        let (we, ww) = (w * e, w * w);
        let wee = we * e;
        for (i, yi) in y.iter().enumerate().take(self.s.len()) {
            self.s[i] += w * yi;
            self.s2[i] += ww * yi;
        }
        for (i, yi) in y.iter().enumerate().take(self.t.len()) {
            self.t[i] += we * yi;
        }
        for (i, yi) in y.iter().enumerate().take(self.u.len()) {
            self.u[i] += wee * yi;
        }
    }

    /// The basis a row is added with: [`basis_to`] to `s`'s harmonics.
    fn row_basis(&self, phi: f64, y: &mut Vec<f64>) {
        let m = u32::try_from((self.s.len() - 1) / 2).unwrap_or(u32::MAX);
        basis_to(self.k(), m, phi, y);
    }

    /// The sum of two seen from one time, the other's sums taken to this
    /// one's shift.
    #[cfg(test)]
    fn merge(mut self, o: &Gram) -> Gram {
        if o.n == 0.0 {
            return self;
        }
        if self.n == 0.0 {
            return Gram {
                tau: self.tau,
                ..o.clone()
            };
        }
        let mut o = o.clone();
        o.shift(self.c);
        self.n += o.n;
        for (a, b) in [
            (&mut self.s, &o.s),
            (&mut self.s2, &o.s2),
            (&mut self.t, &o.t),
            (&mut self.u, &o.u),
        ] {
            for (a, b) in a.iter_mut().zip(b) {
                *a += b;
            }
        }
        self
    }

    /// `G` (from `s`) or `G₂` (from `s2`), `p × p` row-major.
    fn gram_of(sums: &[f64], p: usize, a: &mut Vec<f64>) {
        a.clear();
        a.resize(p * p, 0.0);
        for i in 0..p {
            for j in i..p {
                let v = on_pair(sums, i, j);
                a[i * p + j] = v;
                a[j * p + i] = v;
            }
        }
    }

    /// The fit at basis `z`: the mean, or the variance, per `def`; NaN where
    /// it is withheld. `sc` holds the read's working arrays, so that a row's
    /// read allocates nothing.
    fn read(&self, def: &ProfileDef, z: &[f64], sc: &mut Scratch) -> f64 {
        if self.n < f64::from(def.min_samples.max(1)) {
            return f64::NAN;
        }
        let p = self.p();
        Self::gram_of(&self.s, p, &mut sc.a);
        if !factor(&sc.a, p, &mut sc.l) {
            return f64::NAN;
        }
        // `β = G⁻¹ (moments of x − c)` and `g = G⁻¹ z`, from the one factor.
        sc.beta.clear();
        sc.beta.extend_from_slice(&self.t[..p]);
        solve_col(&sc.l, &mut sc.beta, p);
        sc.g.clear();
        sc.g.extend_from_slice(z);
        solve_col(&sc.l, &mut sc.g, p);
        let (beta, g) = (&sc.beta[..], &sc.g[..]);
        let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(u, v)| u * v).sum::<f64>();
        let n_eff = 1.0 / dot(g, z);
        if !(n_eff.is_finite() && n_eff > 0.0) {
            return f64::NAN;
        }
        // `c(φ) = 1 − gᵀ G₂ g`: below 0 the fit at `φ` is noisier than one
        // row, a phase no row has reached. At 0 it is as noisy as one row (a
        // fit through as many rows as terms, read at a row's phase), which a
        // bucket of one row reads too, and rounding puts it either side of
        // 0, so the floor is `−PIVOT`.
        Self::gram_of(&self.s2, p, &mut sc.g2);
        let g2 = &sc.g2[..];
        let quad = |m: &[f64], v: &[f64]| {
            (0..p)
                .map(|i| v[i] * dot(&m[i * p..(i + 1) * p], v))
                .sum::<f64>()
        };
        let share = 1.0 - quad(g2, g);
        if share.is_nan() || share < -PIVOT {
            return f64::NAN;
        }
        // The fit of `x − c` at `φ`: the mean less `c`.
        let dev = dot(beta, z);
        if def.stat == ProfileStat::Mean {
            return self.c + dev;
        }
        // `q = Σ ω z (x − zᵀβ)²` from the sums: `u − 2 H β + C γ`, `γ` the
        // square of the fitted curve as a series.
        product(beta, beta, &mut sc.sq);
        let sq = &sc.sq[..];
        let mut v = std::iter::empty::<f64>().sum::<f64>();
        for (i, gi) in g.iter().enumerate() {
            let hb: f64 = (0..p).map(|j| beta[j] * on_pair(&self.t, i, j)).sum();
            let cg: f64 = sq
                .iter()
                .enumerate()
                .map(|(m, gm)| gm * on_pair(&self.s, i, m))
                .sum();
            v += gi * (self.u[i] - 2.0 * hb + cg);
        }
        inverse(&sc.l, p, &mut sc.x, &mut sc.inv);
        let c_b = sc.share_b(&self.s, &self.s2, p);
        if c_b.is_nan() || c_b <= PIVOT {
            return f64::NAN;
        }
        let v = if def.bias { v } else { v / c_b };
        if v.is_nan() || v < 0.0 {
            return f64::NAN;
        }
        if def.stat == ProfileStat::Std {
            v.sqrt()
        } else {
            v
        }
    }

    /// The fit's weight at basis `z`, `1 / (zᵀ G⁻¹ z)`; NaN where `G` is
    /// not positive definite.
    #[cfg(test)]
    fn n_eff(&self, z: &[f64]) -> f64 {
        let p = self.p();
        let mut a = Vec::new();
        Self::gram_of(&self.s, p, &mut a);
        match solve(&a, z, p) {
            Some(x) => 1.0 / x.iter().zip(z).map(|(x, z)| x * z).sum::<f64>(),
            None => f64::NAN,
        }
    }

    fn fits(&self, k: u32, var: bool) -> bool {
        let (ns, nt, nu) = lengths(k, var);
        self.s.len() == ns
            && self.s2.len() == ns
            && self.t.len() == nt
            && self.u.len() == nu
            && self.n >= 0.0
    }
}

/// A row of the harmonic window: its clock, time, phase, value and weight.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct HRow {
    at: ClockValue,
    tau: f64,
    phi: f64,
    x: f64,
    w: f64,
}

/// One group's harmonic fit, in two stacks under a window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Harm {
    rows: VecDeque<HRow>,
    front: usize,
    suffix: VecDeque<Gram>,
    back: Gram,
}

impl Harm {
    pub(super) fn new(def: &ProfileDef) -> Self {
        Self {
            rows: VecDeque::new(),
            front: 0,
            suffix: VecDeque::new(),
            back: Gram::empty(def.harmonics, def.keeps_g2()),
        }
    }

    /// The bytes it is counted at beyond the fit's own.
    pub(super) fn bytes(&self, def: &ProfileDef) -> u64 {
        self.rows.len() as u64 * def.row_bytes()
    }

    pub(super) fn fits(&self, def: &ProfileDef) -> bool {
        let k = def.harmonics;
        self.front <= self.rows.len()
            && self.suffix.len() == self.front
            && (def.window.is_some() || self.rows.is_empty())
            && self.back.fits(k, def.keeps_g2())
            && self.suffix.iter().all(|g| g.fits(k, def.keeps_g2()))
            && self
                .rows
                .iter()
                .all(|r| r.w > 0.0 && r.x.is_finite() && (0.0..1.0).contains(&r.phi))
    }

    /// The rows the window would drop at `now`.
    pub(super) fn leaving(&self, def: &ProfileDef, now: ClockValue) -> u64 {
        def.window.map_or(0, |w| {
            self.rows
                .iter()
                .take_while(|r| outside(w, def.closed, r.at, now))
                .count() as u64
        })
    }

    pub(super) fn evict(&mut self, def: &ProfileDef, k: &KernelDef, now: ClockValue) {
        let Some(w) = def.window else {
            return;
        };
        while self
            .rows
            .front()
            .is_some_and(|r| outside(w, def.closed, r.at, now))
        {
            if self.front == 0 {
                self.turn_over(def, k);
            }
            self.rows.pop_front();
            self.suffix.pop_front();
            self.front -= 1;
        }
    }

    fn turn_over(&mut self, def: &ProfileDef, k: &KernelDef) {
        let n = self.rows.len();
        self.front = n;
        self.suffix.clear();
        if let Some(newest) = self.rows.back() {
            let mut acc = Gram {
                tau: newest.tau,
                ..Gram::empty(def.harmonics, def.keeps_g2())
            };
            let mut z = Vec::new();
            let mut out = Vec::with_capacity(n);
            for i in (0..n).rev() {
                let r = self.rows[i];
                acc.row_basis(r.phi, &mut z);
                acc.add(&z, r.x, r.w * k.discount(newest.tau - r.tau));
                out.push(acc.clone());
            }
            out.reverse();
            self.suffix = out.into();
        }
        self.back = Gram::empty(def.harmonics, def.keeps_g2());
    }

    /// A row joins the back stack: its clock, time and phase in `at`,
    /// `tau` and `phi`, its value `x` and weight `w`.
    pub(super) fn push(
        &mut self,
        def: &ProfileDef,
        k: &KernelDef,
        row: (ClockValue, f64, f64),
        x: f64,
        w: f64,
    ) {
        let (at, tau, phi) = row;
        with_scratch(|sc| {
            self.back.row_basis(phi, &mut sc.y);
            self.back.decay_to(k, tau);
            self.back.add(&sc.y, x, w);
        });
        if def.window.is_some() {
            self.rows.push_back(HRow { at, tau, phi, x, w });
        }
    }

    /// The fit read at phase `phi`. Every read is a ratio in which a
    /// common decay cancels, so the stacks are merged at the newer one's
    /// time, not decayed to the row read, where a phase whose rows are all
    /// more than 1,074 half-lives old would read nothing.
    pub(super) fn read(&self, def: &ProfileDef, k: &KernelDef, phi: f64) -> f64 {
        with_scratch(|sc| {
            let mut z = std::mem::take(&mut sc.z);
            basis(def.harmonics, phi, &mut z);
            // A stack with no rows adds nothing, and the other is read at
            // its own time, where its discount is 1 exactly: it is read as
            // it stands.
            let v = match (self.suffix.front().filter(|g| g.n > 0.0), self.back.n > 0.0) {
                (None, false) => f64::NAN,
                (None, true) => self.back.read(def, &z, sc),
                (Some(f), false) => f.read(def, &z, sc),
                (Some(f), true) => {
                    let mut all = sc.all.take().unwrap_or_else(|| f.clone());
                    f.merged_into(k, &self.back, &mut all);
                    let v = all.read(def, &z, sc);
                    sc.all = Some(all);
                    v
                }
            };
            sc.z = z;
            v
        })
    }

    /// Read-only query at phase `phi` and clock `now` without evicting or
    /// mutating either stack: identical to evicting to `now` then calling
    /// [`Self::read`].
    pub(super) fn read_at(
        &self,
        def: &ProfileDef,
        k: &KernelDef,
        phi: f64,
        now: ClockValue,
    ) -> f64 {
        let leave = self.leaving(def, now) as usize;
        if leave == 0 {
            return self.read(def, k, phi);
        }
        if leave >= self.rows.len() {
            return f64::NAN;
        }
        with_scratch(|sc| {
            let mut z = std::mem::take(&mut sc.z);
            basis(def.harmonics, phi, &mut z);
            let v = if leave < self.front {
                let f = &self.suffix[leave];
                match (f.n > 0.0, self.back.n > 0.0) {
                    (false, false) => f64::NAN,
                    (false, true) => self.back.read(def, &z, sc),
                    (true, false) => f.read(def, &z, sc),
                    (true, true) => {
                        let mut all = sc.all.take().unwrap_or_else(|| f.clone());
                        f.merged_into(k, &self.back, &mut all);
                        let v = all.read(def, &z, sc);
                        sc.all = Some(all);
                        v
                    }
                }
            } else {
                let mut g = Gram::empty(def.harmonics, def.keeps_g2());
                let mut y = std::mem::take(&mut sc.y);
                for r in self.rows.iter().skip(leave) {
                    g.row_basis(r.phi, &mut y);
                    g.decay_to(k, r.tau);
                    g.add(&y, r.x, r.w);
                }
                sc.y = y;
                g.read(def, &z, sc)
            };
            sc.z = z;
            v
        })
    }
}

/// The bytes of one Gram at `k` harmonics: its sums (`s` and `s2` twice
/// `3K` or, for a mean, `2K` harmonics; `t` on `2K` or `K`; `u` on `K` for a
/// variance) and the row count, time and shift: `18K + 7` numbers for a
/// variance, `10K + 6` for a mean.
pub(super) fn gram_bytes(k: u32, var: bool) -> u64 {
    let (ns, nt, nu) = lengths(k, var);
    8 * (2 * ns + nt + nu + 3) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::windows::profile::{PROFILE_STATE_BYTES, PhaseSpan};
    use crate::windows::{Closed, Direction};

    fn var_def() -> ProfileDef {
        ProfileDef {
            ties: crate::windows::Ties::Instant,
            stat: ProfileStat::Var,
            bins: 0,
            period: PhaseSpan::Units(6.0),
            offset: PhaseSpan::Units(0.0),
            zone: None,
            half_life: 12.0,
            closed: Closed::Right,
            input: 0,
            weight: None,
            min_samples: 1,
            bias: false,
            cap: PROFILE_STATE_BYTES,
            window: None,
            quantile: None,
            harmonics: 1,
            center: Default::default(),
        }
    }

    fn kernel() -> KernelDef {
        KernelDef {
            ties: crate::windows::Ties::Instant,
            direction: Direction::Backward,
            half_life: 12.0,
            window_size: None,
            window_ns: None,
            closed: Closed::Right,
            since: None,
        }
    }

    /// A seeded uniform draw in `(0, 1)`.
    fn uniform(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
    }

    /// A Gram of the rows `(phi, x, w)` at `k` harmonics, seen from where
    /// they were added (no decay between them).
    fn gram_of(k: u32, var: bool, rows: &[(f64, f64, f64)]) -> Gram {
        let mut g = Gram {
            tau: 0.0,
            ..Gram::empty(k, var)
        };
        let mut y = Vec::new();
        for &(phi, x, w) in rows {
            g.row_basis(phi, &mut y);
            g.add(&y, x, w);
        }
        g
    }

    /// The definition, row by row, of the rows `(phi, x, ω)`: the fitted
    /// mean at `phi`, `v_B = Σ aᵢ rᵢ²` of the residuals about the fitted
    /// curve, `c_B = Σ aᵢ (1 − 2 Hᵢᵢ + Σⱼ Hᵢⱼ²)` from the hat matrix
    /// `Hᵢⱼ = ωⱼ zᵢᵀ G⁻¹ zⱼ`, and `c = 1 − Σ aᵢ²`. `G` is summed over the
    /// rows, so this shares none of the Fourier sums' algebra.
    fn by_definition(k: u32, rows: &[(f64, f64, f64)], phi: f64) -> (f64, f64, f64, f64) {
        let p = 2 * k as usize + 1;
        let zs: Vec<Vec<f64>> = rows
            .iter()
            .map(|r| {
                let mut z = Vec::new();
                basis(k, r.0, &mut z);
                z
            })
            .collect();
        let mut g = vec![0.0; p * p];
        let mut r1 = vec![0.0; p];
        for (z, r) in zs.iter().zip(rows) {
            for i in 0..p {
                r1[i] += r.2 * z[i] * r.1;
                for j in 0..p {
                    g[i * p + j] += r.2 * z[i] * z[j];
                }
            }
        }
        let mut z0 = Vec::new();
        basis(k, phi, &mut z0);
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let beta = solve(&g, &r1, p).expect("a definite Gram");
        let gz = solve(&g, &z0, p).expect("a definite Gram");
        let ginv_z: Vec<Vec<f64>> = zs
            .iter()
            .map(|z| solve(&g, z, p).expect("a definite Gram"))
            .collect();
        let a: Vec<f64> = zs
            .iter()
            .zip(rows)
            .map(|(z, r)| r.2 * dot(z, &gz))
            .collect();
        let n = rows.len();
        let (mut v, mut cb) = (0.0, 0.0);
        for i in 0..n {
            let res = rows[i].1 - dot(&zs[i], &beta);
            v += a[i] * res * res;
            let h = |j: usize| rows[j].2 * dot(&zs[i], &ginv_z[j]);
            let row_sq: f64 = (0..n).map(|j| h(j) * h(j)).sum();
            cb += a[i] * (1.0 - 2.0 * h(i) + row_sq);
        }
        let c = 1.0 - a.iter().map(|a| a * a).sum::<f64>();
        (dot(&z0, &beta), v, cb, c)
    }

    /// The read of `g` at `phi` under `def` with `stat` and `bias`.
    fn read_at(g: &Gram, stat: ProfileStat, bias: bool, phi: f64) -> f64 {
        let mut z = Vec::new();
        basis(g.k(), phi, &mut z);
        let def = ProfileDef {
            stat,
            bias,
            harmonics: g.k(),
            ..var_def()
        };
        g.read(&def, &z, &mut Scratch::default())
    }

    /// The one-pass sums give the definition's fit, variance and shares:
    /// rows of unequal weights at random phases about a curve, at one, two
    /// and three harmonics, read at phases on and off the rows.
    #[test]
    fn the_sums_read_the_definition() {
        let mut u = uniform(41);
        let (mut read, mut withheld) = (0, 0);
        for k in [1u32, 2, 3] {
            for n in [12usize, 40] {
                let rows: Vec<(f64, f64, f64)> = (0..n)
                    .map(|_| {
                        let phi = u();
                        let x = 50.0
                            + 7.0 * (std::f64::consts::TAU * phi).cos()
                            + 2.0 * (2.0 * std::f64::consts::TAU * phi).sin()
                            + (u() - 0.5) * 3.0;
                        (phi, x, 0.3 + u())
                    })
                    .collect();
                let g = gram_of(k, true, &rows);
                for phi in [0.0, 0.125, 0.25, 0.61, rows[3].0] {
                    let (mean, v, cb, c) = by_definition(k, &rows, phi);
                    if c < -PIVOT {
                        // A phase the rows do not reach: withheld (P1b-3).
                        assert!(read_at(&g, ProfileStat::Mean, false, phi).is_nan());
                        assert!(read_at(&g, ProfileStat::Var, false, phi).is_nan());
                        withheld += 1;
                        continue;
                    }
                    read += 1;
                    assert!(cb > PIVOT && v > 0.0, "K={k} n={n} φ={phi}: c_B {cb} v {v}");
                    let close = |got: f64, want: f64, what: &str| {
                        assert!(
                            (got - want).abs() <= 1e-9 * want.abs().max(1.0),
                            "K={k} n={n} φ={phi} {what}: {got} against {want}"
                        );
                    };
                    close(read_at(&g, ProfileStat::Mean, false, phi), mean, "mean");
                    close(read_at(&g, ProfileStat::Var, true, phi), v, "v_B");
                    close(
                        read_at(&g, ProfileStat::Var, false, phi),
                        v / cb,
                        "v_B / c_B",
                    );
                    close(
                        read_at(&g, ProfileStat::Std, false, phi),
                        (v / cb).sqrt(),
                        "std",
                    );
                    let gm = gram_of(k, false, &rows);
                    close(
                        read_at(&gm, ProfileStat::Mean, false, phi),
                        mean,
                        "mean alone",
                    );
                }
            }
        }
        assert!(
            read > 20 && withheld > 0,
            "{read} read, {withheld} withheld"
        );
    }

    /// P1b-1: the variance is that of the noise about the curve, whatever
    /// the curve's amplitude. Rows of unit noise about `A cos 2πφ` (and a
    /// level of 100), one harmonic, 300 rows at uniform phases under a
    /// decay; the mean of the reads over 400 draws at phases 0, 1/8 and 1/4
    /// is 1 within five standard errors. A fit of `x²` less the square of
    /// the fit of `x` read `1 − (A²/2) cos 4πφ` here: −3.5 at phase 0 for
    /// `A = 3`, withheld, and 5.5 at a quarter.
    #[test]
    fn the_variance_is_the_noises_under_a_curve() {
        let mut u = uniform(5);
        let k = kernel();
        for amp in [0.0, 3.0, 10.0] {
            let phases = [0.0, 0.125, 0.25];
            let (mut sum, mut sq, mut withheld) = ([0.0; 3], [0.0; 3], 0);
            let draws = 400;
            for _ in 0..draws {
                let mut g = Gram {
                    tau: 0.0,
                    ..Gram::empty(1, true)
                };
                let mut y = Vec::new();
                for i in 0..300 {
                    let phi = u();
                    let e = (-2.0 * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos();
                    let x = 100.0 + amp * (std::f64::consts::TAU * phi).cos() + e;
                    g = g.at(&k, f64::from(i) * 0.25);
                    g.row_basis(phi, &mut y);
                    g.add(&y, x, 1.0);
                }
                for (j, &phi) in phases.iter().enumerate() {
                    let v = read_at(&g, ProfileStat::Var, false, phi);
                    if v.is_nan() {
                        withheld += 1;
                    } else {
                        sum[j] += v;
                        sq[j] += v * v;
                    }
                }
            }
            assert_eq!(withheld, 0, "A={amp}");
            for (j, &phi) in phases.iter().enumerate() {
                let n = f64::from(draws);
                let mean = sum[j] / n;
                let se = ((sq[j] / n - mean * mean) / n).sqrt();
                assert!(
                    (mean - 1.0).abs() < 5.0 * se,
                    "A={amp} φ={phi}: mean {mean} ± {se}"
                );
            }
        }
    }

    /// `c_B(φ)` is the share of the noise the uncorrected variance keeps:
    /// `E v_B(φ) = c_B(φ) σ²` on few rows about a curve. Eight rows at fixed
    /// random phases and weights, read at 0.3, over 20,000 draws of unit
    /// noise about `3 cos 2πφ`: the mean of `v_B` is `c_B` and the mean of
    /// the default read 1, each within five standard errors.
    #[test]
    fn the_mean_variance_is_the_residual_share_of_the_noise() {
        let mut u = uniform(7);
        let phases: Vec<f64> = (0..8).map(|_| u()).collect();
        let weights: Vec<f64> = (0..8).map(|_| u() + 0.2).collect();
        let draws = 20_000;
        let (mut raw, mut raw2, mut fixed, mut fixed2) = (0.0, 0.0, 0.0, 0.0);
        let mut cb = f64::NAN;
        for _ in 0..draws {
            let rows: Vec<_> = (0..8)
                .map(|i| {
                    let e = (-2.0 * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos();
                    let curve = 3.0 * (std::f64::consts::TAU * phases[i]).cos();
                    (phases[i], 10.0 + curve + e, weights[i])
                })
                .collect();
            // The definition's `v_B`, negative draws included (the read
            // withholds those; `the_sums_read_the_definition` holds the
            // read to the definition).
            let (_, v, c_b, _) = by_definition(1, &rows, 0.3);
            let f = v / c_b;
            raw += v;
            raw2 += v * v;
            fixed += f;
            fixed2 += f * f;
            cb = c_b;
        }
        let n = f64::from(draws);
        let (m, mf) = (raw / n, fixed / n);
        let (se, sef) = (
            ((raw2 / n - m * m) / n).sqrt(),
            ((fixed2 / n - mf * mf) / n).sqrt(),
        );
        assert!(
            (m - cb).abs() < 5.0 * se,
            "mean v_B {m} ± {se} against c_B {cb}"
        );
        assert!((mf - 1.0).abs() < 5.0 * sef, "mean v_B / c_B {mf} ± {sef}");
    }

    /// A level of 100 with a cycle and noise of `1e-3` about it, as a
    /// price's. The variance does not move under a shift of `x` by a
    /// constant, and each `y = x − 100` is exact here (`y` on a grid of
    /// `2⁻³⁰`, `|y| < 2⁻⁸`), so the fit of `y` is the reference. The gap is
    /// read against the larger of the variance and the rows' mean square
    /// about their mean. Rows join under a decay and are read through
    /// merges, as a window's two stacks are, so sums of different shifts
    /// are merged. The bound, `1e-12`, is what the state fixtures hold a
    /// continuation to across platforms.
    #[test]
    fn the_variance_keeps_its_digits_at_a_large_level() {
        let def = var_def();
        let k = kernel();
        let mut u = uniform(198);
        let mut r = || u() * 2.0 - 1.0;
        let grid = 2f64.powi(30);
        let mut tau = 0.0f64;
        let (mut front, mut back) = (Gram::empty(1, true), Gram::empty(1, true));
        let (mut front0, mut back0) = (Gram::empty(1, true), Gram::empty(1, true));
        let (mut z, mut y) = (Vec::new(), Vec::new());
        let (mut worst, mut compared) = (0.0f64, 0);
        for i in 0..400 {
            tau += 0.25 * (1.0 + (4.0 * (r() + 1.0)).floor());
            let w = 1.0 + 0.5 * r();
            let phi = (tau / 6.0).fract();
            basis(1, phi, &mut z);
            let yv = ((1e-3 * z[1] + 1e-3 * r()) * grid).round() / grid;
            let x = 100.0 + yv;
            assert_eq!(x - 100.0, yv);
            if i % 50 == 49 {
                front = back.at(&k, tau).merge(&front.at(&k, tau));
                front0 = back0.at(&k, tau).merge(&front0.at(&k, tau));
                (back, back0) = (Gram::empty(1, true), Gram::empty(1, true));
            }
            let all = |f: &Gram, b: &Gram| f.at(&k, tau).merge(&b.at(&k, tau));
            let (mine, reference) = (all(&front, &back), all(&front0, &back0));
            let (got, want) = (
                mine.read(&def, &z, &mut Scratch::default()),
                reference.read(&def, &z, &mut Scratch::default()),
            );
            assert_eq!(got.is_nan(), want.is_nan(), "row {i}: {got} {want}");
            if !want.is_nan() {
                let scale = want.max(reference.u[0] / reference.s[0]);
                worst = worst.max((got - want).abs() / scale);
                compared += 1;
            }
            back = back.at(&k, tau);
            back.row_basis(phi, &mut y);
            back.add(&y, x, w);
            back0 = back0.at(&k, tau);
            back0.add(&y, yv, w);
        }
        eprintln!("worst relative gap {worst:e} over {compared} reads");
        assert!(compared > 350, "{compared}");
        assert!(worst < 1e-12, "{worst:e}");
    }

    /// On `N` evenly spaced phases at equal weights `w`, `ZᵀWZ` is
    /// `w · diag(N, N/2, …, N/2)` (the discrete orthogonality of the
    /// Fourier basis, `N > 2K`), so `zᵀ (ZᵀWZ)⁻¹ z = (1 + 2K) / (N w)` at
    /// every phase and `n_eff = N w / (2K + 1)`: the closed form the fit's
    /// weight is held to, at phases on and off the grid.
    #[test]
    fn n_eff_is_the_reciprocal_of_the_variance_factor() {
        for (k, n, w) in [(1u32, 7usize, 1.0), (2, 12, 0.5), (3, 29, 2.0)] {
            let p = 2 * k as usize + 1;
            let rows: Vec<_> = (0..n).map(|i| (i as f64 / n as f64, 1.0, w)).collect();
            let g = gram_of(k, false, &rows);
            let mut z = Vec::new();
            for phi in [0.0, 0.13, 0.5, 0.91] {
                basis(k, phi, &mut z);
                let want = n as f64 * w / p as f64;
                let got = g.n_eff(&z);
                assert!(
                    (got - want).abs() < 1e-9 * want,
                    "K={k} φ={phi}: {got} {want}"
                );
            }
        }
        // Fewer distinct phases than terms: no fit, and no weight.
        let g = gram_of(
            2,
            false,
            &[(0.1, 1.0, 1.0), (0.4, 1.0, 1.0), (0.7, 1.0, 1.0)],
        );
        let mut z = Vec::new();
        basis(2, 0.2, &mut z);
        assert!(g.n_eff(&z).is_nan());
    }

    /// On `N` evenly spaced phases at equal weights each row's leverage is
    /// `p / N` and `Σⱼ Hᵢⱼ² = p / N`, so `c_B(φ) = 1 − p / N` at every
    /// phase: 0 with as many rows as terms, where the fit passes through
    /// every row and the variance is withheld, and read with one row more.
    #[test]
    fn the_residual_share_is_one_less_terms_over_rows_on_an_even_grid() {
        for n in [3usize, 4, 6, 12] {
            let rows: Vec<_> = (0..n)
                .map(|i| (i as f64 / n as f64, 1.0 + (i % 3) as f64, 0.5))
                .collect();
            let g = gram_of(1, true, &rows);
            for phi in [0.0, 1.0 / n as f64, 0.37] {
                let (_, raw, cb, _) = by_definition(1, &rows, phi);
                let want = 1.0 - 3.0 / n as f64;
                assert!((cb - want).abs() < 1e-12, "N={n} φ={phi}: c_B {cb}");
                let v = read_at(&g, ProfileStat::Var, false, phi);
                assert_eq!(v.is_nan(), n == 3, "N={n} φ={phi}: v {v}");
                if n > 3 {
                    assert!((v - raw / cb).abs() < 1e-9 * v.max(1.0), "N={n}: {v}");
                }
            }
        }
    }

    /// The review's four cases (one harmonic, three terms). A row count
    /// misses two of them: with four rows a phase held by one row, or a
    /// fourth row whose weight has decayed away, leaves the fit through
    /// that phase's row, and `c_B(φ)` is 0.
    #[test]
    fn a_variance_with_no_residual_freedom_is_withheld() {
        let third = 1.0 / 3.0;
        // Three rows, three phases: no freedom anywhere.
        let g = gram_of(
            1,
            true,
            &[
                (0.0, 100.3, 1.0),
                (third, 99.1, 1.0),
                (2.0 * third, 100.8, 1.0),
            ],
        );
        for phi in [0.0, third, 0.5] {
            let v = read_at(&g, ProfileStat::Var, false, phi);
            assert!(v.is_nan(), "φ={phi}: v {v}");
        }
        // A fourth row at phase 0: phase 0 has two rows, a third none spare.
        let four = [
            (0.0, 100.3, 1.0),
            (third, 99.1, 1.0),
            (2.0 * third, 100.8, 1.0),
            (0.0, 98.6, 1.0),
        ];
        let g = gram_of(1, true, &four);
        assert!(read_at(&g, ProfileStat::Var, false, third).is_nan());
        // At phase 0 the fit is the two rows' mean, `c_B` is a bucket's
        // `(V1² − V2) / V1² = 1/2`, and the variance their mean square
        // about it (`bias`) or that over `c_B`.
        let (_, raw, cb, _) = by_definition(1, &four, 0.0);
        assert!((cb - 0.5).abs() < 1e-12, "two rows' phase: c_B {cb}");
        assert!((raw - 0.85f64.powi(2)).abs() < 1e-9, "{raw}");
        let biased = read_at(&g, ProfileStat::Var, true, 0.0);
        assert!((biased - 0.85f64.powi(2)).abs() < 1e-9, "{biased}");
        let v = read_at(&g, ProfileStat::Var, false, 0.0);
        assert!((v - 2.0 * 0.85f64.powi(2)).abs() < 1e-9, "{v}");
        // A fourth row at another phase, its weight decayed from 1 to 1e-30:
        // the variance is read while the row has weight that counts, and
        // withheld once `c_B(φ)` is rounding.
        for (w4, read) in [(1.0, true), (1e-2, true), (1e-5, true), (1e-30, false)] {
            let mut rows = four;
            rows[3] = (0.1, 103.0, w4);
            let v = read_at(&gram_of(1, true, &rows), ProfileStat::Var, false, third);
            assert_eq!(v.is_nan(), !read, "fourth weight {w4}: v {v}");
        }
    }

    /// P1b-3: a phase no row has reached reads nothing. Rows on the first
    /// fifth of a period: at a phase where `c(φ) = 1 − Σ aᵢ²` is above 0
    /// the mean and the variance are read; where it is at or below 0 (the
    /// fit there noisier than one row) both are withheld. Both sides, at
    /// one harmonic and at three.
    #[test]
    fn a_phase_no_row_has_reached_is_withheld() {
        let mut u = uniform(3);
        for (k, near, far) in [(1u32, 0.25, 0.35), (3, 0.10, 0.21)] {
            let rows: Vec<(f64, f64, f64)> = (0..200)
                .map(|_| {
                    let e = (-2.0 * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos();
                    (0.2 * u(), 100.0 + e, 1.0)
                })
                .collect();
            let g = gram_of(k, true, &rows);
            let gm = gram_of(k, false, &rows);
            for (phi, read) in [(near, true), (far, false)] {
                let c = by_definition(k, &rows, phi).3;
                assert_eq!(c >= -PIVOT, read, "K={k} φ={phi}: c {c}");
                for (gr, stat) in [(&gm, ProfileStat::Mean), (&g, ProfileStat::Var)] {
                    let v = read_at(gr, stat, false, phi);
                    assert_eq!(!v.is_nan(), read, "K={k} φ={phi} {stat:?}: {v} (c {c})");
                }
            }
        }
    }

    /// P1b-6: the stacks are read at the newer one's time, so a phase whose
    /// rows are far more half-lives old than a double's exponent reaches
    /// reads what it read: the read takes no time at all.
    #[test]
    fn a_fit_far_from_its_rows_reads_as_it_did() {
        let def = ProfileDef {
            stat: ProfileStat::Mean,
            window: Some(PhaseSpan::Units(1e9)),
            ..var_def()
        };
        let k = KernelDef {
            half_life: 1e-3,
            window_size: Some(1e9),
            ..kernel()
        };
        let mut h = Harm::new(&def);
        for i in 0..9 {
            let tau = f64::from(i) * 1e-3;
            h.push(
                &def,
                &k,
                (ClockValue::F64(tau), tau, f64::from(i) / 9.0),
                5.0,
                1.0,
            );
        }
        let v = h.read(&def, &k, 0.5);
        assert!((v - 5.0).abs() < 1e-9, "{v}");
        // A turn-over puts the rows in the front stack; the back is empty.
        h.evict(&def, &k, ClockValue::F64(1e8));
        assert!((h.read(&def, &k, 0.5) - 5.0).abs() < 1e-9);
    }

    /// The read as 2a9 of PLAN 584 B4 wrote it (f775e934b), each array
    /// allocated and `G⁻¹` solved column by column: the reference the
    /// allocation-free read is held to, to the bit.
    fn read_before(g: &Gram, def: &ProfileDef, z: &[f64]) -> f64 {
        if g.n < f64::from(def.min_samples.max(1)) {
            return f64::NAN;
        }
        let p = g.p();
        let gram = |sums: &[f64]| {
            let mut a = Vec::new();
            Gram::gram_of(sums, p, &mut a);
            a
        };
        let a = gram(&g.s);
        let var = def.stat != ProfileStat::Mean;
        let mut b = g.t[..p].to_vec();
        b.extend_from_slice(z);
        if var {
            for i in 0..p {
                b.extend((0..p).map(|j| if i == j { 1.0 } else { 0.0 }));
            }
        }
        let Some(x) = solve(&a, &b, p) else {
            return f64::NAN;
        };
        let (beta, rest) = x.split_at(p);
        let (gz, inv) = rest.split_at(p);
        let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(u, v)| u * v).sum::<f64>();
        let n_eff = 1.0 / dot(gz, z);
        if !(n_eff.is_finite() && n_eff > 0.0) {
            return f64::NAN;
        }
        let g2 = gram(&g.s2);
        let quad = |m: &[f64], v: &[f64]| {
            (0..p)
                .map(|i| v[i] * dot(&m[i * p..(i + 1) * p], v))
                .sum::<f64>()
        };
        let share = 1.0 - quad(&g2, gz);
        if share.is_nan() || share < -PIVOT {
            return f64::NAN;
        }
        let dev = dot(beta, z);
        if def.stat == ProfileStat::Mean {
            return g.c + dev;
        }
        let mut sq = Vec::new();
        product(beta, beta, &mut sq);
        let q: Vec<f64> = (0..p)
            .map(|i| {
                let hb: f64 = (0..p).map(|j| beta[j] * on_pair(&g.t, i, j)).sum();
                let cg: f64 = sq
                    .iter()
                    .enumerate()
                    .map(|(m, gm)| gm * on_pair(&g.s, i, m))
                    .sum();
                g.u[i] - 2.0 * hb + cg
            })
            .collect();
        let v = dot(gz, &q);
        let mut t = vec![0.0; p * p];
        for i in 0..p {
            for j in 0..p {
                t[i * p + j] = (0..p).map(|k| inv[i * p + k] * g2[k * p + j]).sum();
            }
        }
        let mut m = vec![0.0; p * p];
        for i in 0..p {
            for j in 0..p {
                m[i * p + j] = (0..p).map(|k| t[i * p + k] * inv[k * p + j]).sum();
            }
        }
        let mut qi = Vec::new();
        quadratic(inv, p, &mut qi);
        let lev = on_product(&g.s2, gz, &qi);
        quadratic(&m, p, &mut qi);
        let spread = on_product(&g.s, gz, &qi);
        let c_b = 1.0 - 2.0 * lev + spread;
        if c_b.is_nan() || c_b <= PIVOT {
            return f64::NAN;
        }
        let v = if def.bias { v } else { v / c_b };
        if v.is_nan() || v < 0.0 {
            return f64::NAN;
        }
        if def.stat == ProfileStat::Std {
            v.sqrt()
        } else {
            v
        }
    }

    /// [`Harm::read`] as it was: both stacks seen from the newer one's time
    /// by [`Gram::at`] and summed by [`Gram::merge`].
    fn harm_read_before(h: &Harm, def: &ProfileDef, k: &KernelDef, phi: f64) -> f64 {
        let front = h.suffix.front();
        let at = match (front.filter(|g| g.n > 0.0), h.back.n > 0.0) {
            (_, true) => h.back.tau,
            (Some(f), false) => f.tau,
            (None, false) => return f64::NAN,
        };
        let front = front.map_or_else(
            || Gram {
                tau: at,
                ..Gram::empty(def.harmonics, def.keeps_g2())
            },
            |g| g.at(k, at),
        );
        let all = front.merge(&h.back.at(k, at));
        let mut z = Vec::new();
        basis(def.harmonics, phi, &mut z);
        read_before(&all, def, &z)
    }

    /// The read that allocates nothing gives the bits the read before it
    /// gave (PLAN 584 B4b: the same operations in the same order, the
    /// matrix products run a row at a time), and a row's push in place
    /// leaves the bits a decayed copy left: every stat, `bias` either way,
    /// with and without a window, at 1 to 8 harmonics, on a curve ten noise
    /// deviations high read where no row has reached and where many have.
    #[test]
    fn the_read_in_place_is_the_read_before_it_to_the_bit() {
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        let mut compared = 0;
        let mut read = 0;
        for k_h in [1u32, 2, 3, 8] {
            for window in [None, Some(PhaseSpan::Units(40.0))] {
                for (stat, bias) in [
                    (ProfileStat::Mean, false),
                    (ProfileStat::Var, false),
                    (ProfileStat::Var, true),
                    (ProfileStat::Std, false),
                ] {
                    let def = ProfileDef {
                        stat,
                        bias,
                        window,
                        harmonics: k_h,
                        ..var_def()
                    };
                    let k = KernelDef {
                        half_life: 30.0,
                        window_size: window.map(|_| 40.0),
                        ..kernel()
                    };
                    let mut h = Harm::new(&def);
                    let mut before = Harm::new(&def);
                    let mut u = uniform(u64::from(k_h) * 31 + u64::from(bias));
                    let mut tau = 0.0;
                    for _ in 0..400 {
                        tau += 0.1 + u();
                        let phi = (tau / 6.0).fract();
                        let x =
                            100.0 + 10.0 * (std::f64::consts::TAU * phi).cos() + (u() - 0.5) * 3.0;
                        let w = 0.5 + u();
                        let now = ClockValue::F64(tau);
                        h.evict(&def, &k, now);
                        before.evict(&def, &k, now);
                        for at in [phi, (phi + 0.37).fract()] {
                            let (a, b) = (
                                h.read(&def, &k, at),
                                harm_read_before(&before, &def, &k, at),
                            );
                            assert!(
                                same(a, b),
                                "K={k_h} {stat:?} bias={bias} {window:?}: {a:e} against {b:e}"
                            );
                            compared += 1;
                            read += usize::from(a.is_finite());
                        }
                        h.push(&def, &k, (now, tau, phi), x, w);
                        // The push as it was: a decayed copy, the row added.
                        let mut y = Vec::new();
                        before.back.row_basis(phi, &mut y);
                        let mut b = before.back.at(&k, tau);
                        b.add(&y, x, w);
                        before.back = b;
                        if window.is_some() {
                            before.rows.push_back(HRow {
                                at: now,
                                tau,
                                phi,
                                x,
                                w,
                            });
                        }
                        assert_eq!(format!("{:?}", h.back), format!("{:?}", before.back));
                    }
                }
            }
        }
        assert!(read > compared / 2, "{read} of {compared} read");
    }
}
