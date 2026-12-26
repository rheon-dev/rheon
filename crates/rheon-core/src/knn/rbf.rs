//! The neighbor-only RBF: scipy's `RBFInterpolator(neighbors=k)` on the
//! `k` neighbors ([`super`]'s equations), its system solved by Gaussian
//! elimination with partial pivoting.

use serde::{Deserialize, Serialize};

/// The radial function `φ(r)`, scipy's names and forms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RbfKernel {
    /// `-r`.
    Linear,
    /// `r² ln r` (0 at 0).
    #[default]
    ThinPlateSpline,
    /// `r³`.
    Cubic,
    /// `-r⁵`.
    Quintic,
    /// `-sqrt(r² + 1)`.
    Multiquadric,
    /// `1 / sqrt(r² + 1)`.
    InverseMultiquadric,
    /// `1 / (r² + 1)`.
    InverseQuadratic,
    /// `exp(-r²)`.
    Gaussian,
}

impl RbfKernel {
    pub const ALL: [RbfKernel; 8] = [
        Self::Linear,
        Self::ThinPlateSpline,
        Self::Cubic,
        Self::Quintic,
        Self::Multiquadric,
        Self::InverseMultiquadric,
        Self::InverseQuadratic,
        Self::Gaussian,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::ThinPlateSpline => "thin_plate_spline",
            Self::Cubic => "cubic",
            Self::Quintic => "quintic",
            Self::Multiquadric => "multiquadric",
            Self::InverseMultiquadric => "inverse_multiquadric",
            Self::InverseQuadratic => "inverse_quadratic",
            Self::Gaussian => "gaussian",
        }
    }

    pub fn parse(s: Option<&str>) -> Result<Self, String> {
        let Some(s) = s else {
            return Ok(Self::default());
        };
        Self::ALL
            .into_iter()
            .find(|k| k.name() == s)
            .ok_or_else(|| {
                let words = Self::ALL.map(|k| format!("\"{}\"", k.name()));
                let (last, rest) = words.split_last().expect("eight kernels");
                format!(
                    "knn_regressor: kernel must be {} or {last}, but it is {s:?}. Use one of \
                     those words.",
                    rest.join(", ")
                )
            })
    }

    /// Whether the kernel's form does not change with `ε`, so `ε` may be
    /// left at 1.
    pub fn scale_invariant(self) -> bool {
        matches!(
            self,
            Self::Linear | Self::ThinPlateSpline | Self::Cubic | Self::Quintic
        )
    }

    /// The least polynomial degree under which the kernel is conditionally
    /// positive definite; -1 where it is positive definite.
    pub fn min_degree(self) -> i64 {
        match self {
            Self::Multiquadric | Self::Linear => 0,
            Self::ThinPlateSpline | Self::Cubic => 1,
            Self::Quintic => 2,
            _ => -1,
        }
    }

    /// `φ(r)`.
    #[inline]
    pub fn phi(self, r: f64) -> f64 {
        match self {
            Self::Linear => -r,
            Self::ThinPlateSpline => {
                if r == 0.0 {
                    0.0
                } else {
                    r * r * r.ln()
                }
            }
            Self::Cubic => r * r * r,
            Self::Quintic => -(r * r * r * r * r),
            Self::Multiquadric => -(r * r + 1.0).sqrt(),
            Self::InverseMultiquadric => 1.0 / (r * r + 1.0).sqrt(),
            Self::InverseQuadratic => 1.0 / (r * r + 1.0),
            Self::Gaussian => (-(r * r)).exp(),
        }
    }
}

/// The RBF's settings: scipy's `kernel`, `epsilon`, `degree` and
/// `smoothing`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RbfCfg {
    pub kernel: RbfKernel,
    /// The shape parameter `ε`; `None` is 1, for a scale-invariant kernel
    /// alone.
    pub epsilon: Option<f64>,
    /// The polynomial's degree, -1 for none; `None` is the kernel's least,
    /// at least 0.
    pub degree: Option<i64>,
    /// The ridge on the interpolant, `λ` (0: through every neighbor).
    pub smoothing: f64,
}

impl Default for RbfCfg {
    fn default() -> Self {
        Self {
            kernel: RbfKernel::ThinPlateSpline,
            epsilon: None,
            degree: None,
            smoothing: 0.0,
        }
    }
}

impl RbfCfg {
    pub fn epsilon(&self) -> f64 {
        self.epsilon.unwrap_or(1.0)
    }

    pub fn degree(&self) -> i64 {
        self.degree.unwrap_or(self.kernel.min_degree().max(0))
    }

    /// The count of monomials of degree at most `degree` in `p` variables,
    /// `C(degree + p, p)`, saturating.
    pub fn n_monomials(&self, p: usize) -> usize {
        let d = self.degree();
        if d < 0 {
            return 0;
        }
        let d = d as u128;
        let mut c: u128 = 1;
        for i in 1..=(p as u128) {
            c = c.saturating_mul(d + i) / i;
            if c > usize::MAX as u128 {
                return usize::MAX;
            }
        }
        c as usize
    }

    pub(crate) fn validate(&self, p: usize, k: usize, cap: u64) -> Result<(), String> {
        let kind = "knn_regressor";
        match self.epsilon {
            None if !self.kernel.scale_invariant() => {
                return Err(format!(
                    "{kind}: kernel \"{}\" changes its form with epsilon, which is not given. \
                     Give epsilon, the inverse of the radius the kernel reaches over in scaled \
                     features.",
                    self.kernel.name()
                ));
            }
            Some(e) if !(e.is_finite() && e > 0.0) => {
                return Err(format!(
                    "{kind}: epsilon must be above 0 and finite, but it is {e}. Give the \
                     kernel's shape parameter."
                ));
            }
            _ => {}
        }
        let (d, least) = (self.degree(), self.kernel.min_degree());
        if d < least.max(-1) {
            let none = if least < 0 {
                ", or -1 for no polynomial"
            } else {
                ""
            };
            return Err(format!(
                "{kind}: degree {d} is below {least}, the least under which kernel \"{}\" gives \
                 a system with one solution. Give degree at least {least}{none}.",
                self.kernel.name(),
                least = least.max(-1)
            ));
        }
        if !(self.smoothing.is_finite() && self.smoothing >= 0.0) {
            return Err(format!(
                "{kind}: smoothing must be at least 0 and finite, but it is {}. Give 0 for an \
                 interpolant through every neighbor.",
                self.smoothing
            ));
        }
        let m = self.n_monomials(p);
        if m > k {
            return Err(format!(
                "{kind}: a polynomial of degree {d} in {p} features has {m} terms, more than \
                 n_neighbors ({k}), so the neighbors cannot identify it. Give n_neighbors at \
                 least {m}, or a lower degree."
            ));
        }
        let n = (k as u64).saturating_add(m as u64);
        let bytes = n.saturating_mul(n).saturating_mul(8);
        if bytes > cap {
            return Err(format!(
                "{kind}: the RBF's system over {k} neighbors and {m} terms takes {bytes} bytes, \
                 past {}. Give fewer n_neighbors, or a higher max_state_bytes.",
                crate::cap_words::cap_bare(cap)
            ));
        }
        Ok(())
    }

    /// Each monomial's powers, `m × p`, in scipy's order: by degree, then
    /// the variables' combinations with repetition in lexicographic order.
    pub(crate) fn powers(&self, p: usize, out: &mut Vec<u32>) {
        out.clear();
        let d = self.degree();
        let mut combo: Vec<usize> = Vec::new();
        for deg in 0..=d.max(-1) {
            let deg = deg as usize;
            combo.clear();
            combo.resize(deg, 0);
            loop {
                let start = out.len();
                out.resize(start + p, 0);
                for &v in &combo {
                    out[start + v] += 1;
                }
                // The next nondecreasing sequence of `deg` variables.
                let Some(i) = (0..deg).rev().find(|&i| combo[i] + 1 < p) else {
                    break;
                };
                combo[i] += 1;
                let v = combo[i];
                for c in &mut combo[i + 1..] {
                    *c = v;
                }
            }
        }
    }
}

/// The RBF's working arrays, kept per thread.
pub(crate) struct Work {
    /// The neighbors' scaled coordinates, `k × p`.
    pub z: Vec<f64>,
    /// The query's.
    pub zq: Vec<f64>,
    /// The neighbors' values of the target.
    pub y: Vec<f64>,
    /// Each neighbor's smoothing.
    pub lambda: Vec<f64>,
    pub powers: Vec<u32>,
    shift: Vec<f64>,
    half: Vec<f64>,
    lhs: Vec<f64>,
    rhs: Vec<f64>,
}

impl Work {
    pub const fn new() -> Self {
        Self {
            z: Vec::new(),
            zq: Vec::new(),
            y: Vec::new(),
            lambda: Vec::new(),
            powers: Vec::new(),
            shift: Vec::new(),
            half: Vec::new(),
            lhs: Vec::new(),
            rhs: Vec::new(),
        }
    }

    /// The monomial `l` at `z`, on the neighbors' shifted and scaled
    /// domain.
    fn mono(&self, l: usize, p: usize, z: &[f64]) -> f64 {
        let mut v = 1.0;
        let powers = &self.powers[l * p..(l + 1) * p];
        for (d, (&zd, &e)) in z[..p].iter().zip(powers).enumerate() {
            if e > 0 {
                v *= ((zd - self.shift[d]) / self.half[d]).powi(e as i32);
            }
        }
        v
    }

    /// The interpolant through the `k` rows of `self.z` at values
    /// `self.y`, each smoothed by `self.lambda[i]`, read at `self.zq`:
    /// `None` where its system is singular at the rounding.
    pub fn interpolate(&mut self, cfg: &RbfCfg, p: usize) -> Option<f64> {
        let k = self.y.len();
        let m = self.powers.len() / p.max(1);
        let n = k + m;
        let eps = cfg.epsilon();
        self.shift.clear();
        self.half.clear();
        for d in 0..p {
            let (lo, hi) = (0..k).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), i| {
                let v = self.z[i * p + d];
                (lo.min(v), hi.max(v))
            });
            let half = (hi - lo) / 2.0;
            self.shift.push((hi + lo) / 2.0);
            self.half.push(if half == 0.0 { 1.0 } else { half });
        }
        let dist = |a: &[f64], b: &[f64]| -> f64 {
            a.iter()
                .zip(b)
                .map(|(u, v)| {
                    let d = u * eps - v * eps;
                    d * d
                })
                .sum::<f64>()
                .sqrt()
        };
        self.lhs.clear();
        self.lhs.resize(n * n, 0.0);
        let mut k_max = 0.0f64;
        for i in 0..k {
            let row = &mut self.lhs[i * n..i * n + k];
            for (j, entry) in row.iter_mut().enumerate() {
                let r = dist(&self.z[i * p..(i + 1) * p], &self.z[j * p..(j + 1) * p]);
                *entry = cfg.kernel.phi(r);
            }
            row[i] += self.lambda[i];
            for &v in row.iter() {
                k_max = k_max.max(v.abs());
            }
            for l in 0..m {
                let v = self.mono(l, p, &self.z[i * p..(i + 1) * p]);
                self.lhs[i * n + k + l] = v;
                self.lhs[(k + l) * n + i] = v;
            }
        }
        // Scale the kernel block `K` by a power of two near `max |K|` (or by
        // `max |K|` itself when subnormal) so `K / scale` and the `[-1, 1]`
        // polynomial block `P` sit at the same magnitude before pivoting
        // (`(K / scale) a_tilde + P b = y`, `P^T a_tilde = 0`, evaluated as
        // `a_tilde · (phi / scale) + b · mono`; PLAN 1056). A power of two
        // rounds nothing on normal scales and equals 1.0 on `[1, 2)`.
        let scale = if k_max.is_normal() {
            f64::from_bits(k_max.to_bits() & 0x7ff0_0000_0000_0000)
        } else if k_max.is_subnormal() {
            k_max
        } else {
            1.0
        };
        for row in self.lhs.chunks_mut(n).take(k) {
            for v in &mut row[..k] {
                *v /= scale;
            }
        }
        self.rhs.clear();
        self.rhs.extend_from_slice(&self.y);
        self.rhs.resize(n, 0.0);
        if !solve(&mut self.lhs, &mut self.rhs, n) {
            return None;
        }
        let mut f = 0.0;
        for i in 0..k {
            let r = dist(&self.zq, &self.z[i * p..(i + 1) * p]);
            f += self.rhs[i] * (cfg.kernel.phi(r) / scale);
        }
        for l in 0..m {
            f += self.rhs[k + l] * self.mono(l, p, &self.zq);
        }
        f.is_finite().then_some(f)
    }
}

/// Solve `a x = b` in place (`a` row-major `n × n`, `x` into `b`) by
/// Gaussian elimination with partial pivoting: `false` where a pivot is at
/// the rounding of the matrix's largest entry, `n ε max|a|`, below which
/// the system is singular to the precision it is held in.
pub(crate) fn solve(a: &mut [f64], b: &mut [f64], n: usize) -> bool {
    let top = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if !top.is_finite() || top == 0.0 {
        return false;
    }
    let tol = n as f64 * f64::EPSILON * top;
    for c in 0..n {
        let (mut r, mut best) = (c, a[c * n + c].abs());
        for i in c + 1..n {
            let v = a[i * n + c].abs();
            if v > best {
                (r, best) = (i, v);
            }
        }
        // A NaN pivot is no pivot either.
        if best.is_nan() || best <= tol {
            return false;
        }
        if r != c {
            for j in 0..n {
                a.swap(c * n + j, r * n + j);
            }
            b.swap(c, r);
        }
        let piv = a[c * n + c];
        for i in c + 1..n {
            let f = a[i * n + c] / piv;
            if f == 0.0 {
                continue;
            }
            a[i * n + c] = 0.0;
            for j in c + 1..n {
                a[i * n + j] -= f * a[c * n + j];
            }
            b[i] -= f * b[c];
        }
    }
    for c in (0..n).rev() {
        let mut v = b[c];
        for j in c + 1..n {
            v -= a[c * n + j] * b[j];
        }
        b[c] = v / a[c * n + c];
    }
    b.iter().all(|v| v.is_finite())
}

#[cfg(test)]
#[path = "rbf_mutant_tests.rs"]
mod mutant_tests;
