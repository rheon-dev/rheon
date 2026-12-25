//! Positive-definite Mercer kernels for [`super::Krls`].
//!
//! Every exponential calls [`libm::exp`] rather than the platform math library
//! so kernel evaluations are identical to the bit across macOS, Linux and
//! Windows. Polynomial powers use integer exponentiation by squaring (pure
//! multiplications, no libm call).

use serde::{Deserialize, Serialize};

/// The default degree of [`KernelKind::Poly`], matching scikit-learn's
/// `KernelRidge(kernel="poly", degree=3)`.
pub const DEFAULT_POLY_DEGREE: u32 = 3;

/// The default offset of [`KernelKind::Poly`], matching scikit-learn's
/// `KernelRidge(kernel="poly", coef0=1.0)`.
pub const DEFAULT_POLY_COEF0: f64 = 1.0;

// Atoms read one evaluation at a time, past the loops written for a kind:
// what a test counts.
#[cfg(test)]
thread_local! {
    pub(super) static ATOMS_ONE_BY_ONE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Positive-definite kernel family for [`super::Krls`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelKind {
    /// Radial basis function: `exp(-gamma * ||x - y||_2^2)`.
    #[default]
    Rbf,
    /// Laplacian kernel: `exp(-gamma * ||x - y||_1)`.
    Laplacian,
    /// Polynomial kernel: `(gamma * x^T y + coef0)^degree`.
    Poly,
    /// Linear kernel: `x^T y`.
    Linear,
}

impl KernelKind {
    /// The canonical spec word for this kernel.
    pub fn as_str(self) -> &'static str {
        match self {
            KernelKind::Rbf => "rbf",
            KernelKind::Laplacian => "laplacian",
            KernelKind::Poly => "poly",
            KernelKind::Linear => "linear",
        }
    }
}

/// Resolved kernel parameters ready for per-row evaluation.
#[derive(Debug, Clone, Copy)]
pub(super) struct KernelEval<'a> {
    pub kind: KernelKind,
    pub gamma: f64,
    pub degree: u32,
    pub coef0: f64,
    /// Per-feature inverse standard deviations `1 / s_j` when evaluating
    /// on automatically standardized coordinates (`None` for explicit `gamma`,
    /// `Linear`, and pre-74 states).
    pub inv_sd: Option<&'a [f64]>,
    /// Per-feature frozen robust centers `center_j` (`q50_j`) when evaluating
    /// `KernelKind::Poly` on automatically standardized coordinates (`(x_j -
    /// center_j) * inv_sd[j]`). Shift-invariant kernels (`Rbf`, `Laplacian`)
    /// depend only on differences `(x_j - y_j) * inv_sd[j]`.
    pub center: Option<&'a [f64]>,
}

impl KernelEval<'_> {
    /// Evaluate `k(x, y)`.
    #[inline]
    pub fn eval(self, x: &[f64], y: &[f64]) -> f64 {
        if let Some(s) = self.inv_sd {
            return self.eval_scaled(x, y, s);
        }
        match self.kind {
            KernelKind::Rbf => {
                let mut d2 = 0.0;
                for (&xi, &yi) in x.iter().zip(y) {
                    let d = xi - yi;
                    d2 += d * d;
                }
                libm::exp(-self.gamma * d2)
            }
            KernelKind::Laplacian => {
                let mut d1 = 0.0;
                for (&xi, &yi) in x.iter().zip(y) {
                    d1 += (xi - yi).abs();
                }
                libm::exp(-self.gamma * d1)
            }
            KernelKind::Poly => {
                let mut dot = 0.0;
                for (&xi, &yi) in x.iter().zip(y) {
                    dot += xi * yi;
                }
                pow_u32(self.gamma * dot + self.coef0, self.degree)
            }
            KernelKind::Linear => {
                let mut dot = 0.0;
                for (&xi, &yi) in x.iter().zip(y) {
                    dot += xi * yi;
                }
                dot
            }
        }
    }

    /// Evaluate `k(x * s, y * s)` on per-feature standardized coordinates.
    #[inline]
    fn eval_scaled(self, x: &[f64], y: &[f64], s: &[f64]) -> f64 {
        match self.kind {
            KernelKind::Rbf => {
                let mut d2 = 0.0;
                for ((&xi, &yi), &si) in x.iter().zip(y).zip(s) {
                    let d = (xi - yi) * si;
                    d2 += d * d;
                }
                libm::exp(-self.gamma * d2)
            }
            KernelKind::Laplacian => {
                let mut d1 = 0.0;
                for ((&xi, &yi), &si) in x.iter().zip(y).zip(s) {
                    d1 += ((xi - yi) * si).abs();
                }
                libm::exp(-self.gamma * d1)
            }
            KernelKind::Poly => {
                let mut dot = 0.0;
                if let Some(c) = self.center {
                    for (((&xi, &yi), &si), &ci) in x.iter().zip(y).zip(s).zip(c) {
                        dot += ((xi - ci) * si) * ((yi - ci) * si);
                    }
                } else {
                    for ((&xi, &yi), &si) in x.iter().zip(y).zip(s) {
                        dot += (xi * si) * (yi * si);
                    }
                }
                pow_u32(self.gamma * dot + self.coef0, self.degree)
            }
            KernelKind::Linear => {
                let mut dot = 0.0;
                for (&xi, &yi) in x.iter().zip(y) {
                    dot += xi * yi;
                }
                dot
            }
        }
    }

    /// Evaluate `k(x, x)`. Exact `1.0` for shift-invariant kernels (`Rbf`,
    /// `Laplacian`).
    #[inline]
    pub fn eval_self(self, x: &[f64]) -> f64 {
        self.eval_self_iter(x.iter().copied())
    }

    /// [`Self::eval_self`] over the features in order, the same arithmetic
    /// to the bit: what a window reads its ring's rows by.
    #[inline]
    pub fn eval_self_iter(self, x: impl Iterator<Item = f64>) -> f64 {
        match self.kind {
            KernelKind::Rbf | KernelKind::Laplacian => 1.0,
            KernelKind::Poly => {
                let mut n2 = 0.0;
                if let Some(s) = self.inv_sd {
                    if let Some(c) = self.center {
                        for ((xi, &si), &ci) in x.zip(s).zip(c) {
                            let xs = (xi - ci) * si;
                            n2 += xs * xs;
                        }
                    } else {
                        for (xi, &si) in x.zip(s) {
                            let xs = xi * si;
                            n2 += xs * xs;
                        }
                    }
                } else {
                    for xi in x {
                        n2 += xi * xi;
                    }
                }
                pow_u32(self.gamma * n2 + self.coef0, self.degree)
            }
            KernelKind::Linear => {
                let mut n2 = 0.0;
                for xi in x {
                    n2 += xi * xi;
                }
                n2
            }
        }
    }

    /// Fill `out` with `k(d_i, x)` for each atom `i` in a contiguous row-major
    /// matrix `atoms` of shape `m x k`.
    pub fn eval_slice(self, atoms: &[f64], m: usize, k: usize, x: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.reserve(m);
        let rows = atoms[..m * k].chunks_exact(k);
        if let Some(s) = self.inv_sd {
            match self.kind {
                KernelKind::Rbf => {
                    let g = -self.gamma;
                    for row in rows {
                        let mut d2 = 0.0;
                        for ((&ri, &xi), &si) in row.iter().zip(x).zip(s) {
                            let d = (ri - xi) * si;
                            d2 += d * d;
                        }
                        out.push(libm::exp(g * d2));
                    }
                }
                KernelKind::Laplacian => {
                    let g = -self.gamma;
                    for row in rows {
                        let mut d1 = 0.0;
                        for ((&ri, &xi), &si) in row.iter().zip(x).zip(s) {
                            d1 += ((ri - xi) * si).abs();
                        }
                        out.push(libm::exp(g * d1));
                    }
                }
                _ => {
                    for row in rows {
                        #[cfg(test)]
                        ATOMS_ONE_BY_ONE.with(|c| c.set(c.get() + 1));
                        out.push(self.eval_scaled(row, x, s));
                    }
                }
            }
        } else {
            match self.kind {
                KernelKind::Rbf => {
                    let g = -self.gamma;
                    for row in rows {
                        let mut d2 = 0.0;
                        for (&ri, &xi) in row.iter().zip(x) {
                            let d = ri - xi;
                            d2 += d * d;
                        }
                        out.push(libm::exp(g * d2));
                    }
                }
                _ => {
                    for row in rows {
                        #[cfg(test)]
                        ATOMS_ONE_BY_ONE.with(|c| c.set(c.get() + 1));
                        out.push(self.eval(row, x));
                    }
                }
            }
        }
    }

    /// Fill `out` with `k(d_i, x)` for each row `i` in a `VecDeque` storing `m`
    /// rows of width `k` (window mode).
    pub fn eval_deque(
        self,
        atoms: &std::collections::VecDeque<f64>,
        m: usize,
        k: usize,
        x: &[f64],
        out: &mut Vec<f64>,
    ) {
        out.clear();
        out.reserve(m);
        let (front, back) = atoms.as_slices();
        let front_len = front.len();
        for i in 0..m {
            let start = i * k;
            let end = start + k;
            let val = if end <= front_len {
                self.eval(&front[start..end], x)
            } else if start >= front_len {
                self.eval(&back[start - front_len..end - front_len], x)
            } else {
                self.eval_split(&front[start..front_len], &back[..end - front_len], x)
            };
            out.push(val);
        }
    }

    /// Evaluate `k(row, x)` when `row` wraps across the ring buffer's split.
    #[cold]
    fn eval_split(self, a: &[f64], b: &[f64], x: &[f64]) -> f64 {
        let (xa, xb) = x.split_at(a.len());
        if let Some(s) = self.inv_sd {
            let (sa, sb) = s.split_at(a.len());
            return match self.kind {
                KernelKind::Rbf => {
                    let mut d2 = 0.0;
                    for ((&ri, &xi), &si) in
                        a.iter().zip(xa).zip(sa).chain(b.iter().zip(xb).zip(sb))
                    {
                        let d = (ri - xi) * si;
                        d2 += d * d;
                    }
                    libm::exp(-self.gamma * d2)
                }
                KernelKind::Laplacian => {
                    let mut d1 = 0.0;
                    for ((&ri, &xi), &si) in
                        a.iter().zip(xa).zip(sa).chain(b.iter().zip(xb).zip(sb))
                    {
                        d1 += ((ri - xi) * si).abs();
                    }
                    libm::exp(-self.gamma * d1)
                }
                KernelKind::Poly => {
                    let mut dot = 0.0;
                    if let Some(c) = self.center {
                        let (ca, cb) = c.split_at(a.len());
                        for (((&ri, &xi), &si), &ci) in a
                            .iter()
                            .zip(xa)
                            .zip(sa)
                            .zip(ca)
                            .chain(b.iter().zip(xb).zip(sb).zip(cb))
                        {
                            dot += ((ri - ci) * si) * ((xi - ci) * si);
                        }
                    } else {
                        for ((&ri, &xi), &si) in
                            a.iter().zip(xa).zip(sa).chain(b.iter().zip(xb).zip(sb))
                        {
                            dot += (ri * si) * (xi * si);
                        }
                    }
                    pow_u32(self.gamma * dot + self.coef0, self.degree)
                }
                KernelKind::Linear => {
                    let mut dot = 0.0;
                    for (&ri, &xi) in a.iter().zip(xa).chain(b.iter().zip(xb)) {
                        dot += ri * xi;
                    }
                    dot
                }
            };
        }
        match self.kind {
            KernelKind::Rbf => {
                let mut d2 = 0.0;
                for (&ri, &xi) in a.iter().zip(xa).chain(b.iter().zip(xb)) {
                    let d = ri - xi;
                    d2 += d * d;
                }
                libm::exp(-self.gamma * d2)
            }
            KernelKind::Laplacian => {
                let mut d1 = 0.0;
                for (&ri, &xi) in a.iter().zip(xa).chain(b.iter().zip(xb)) {
                    d1 += (ri - xi).abs();
                }
                libm::exp(-self.gamma * d1)
            }
            KernelKind::Poly => {
                let mut dot = 0.0;
                for (&ri, &xi) in a.iter().zip(xa).chain(b.iter().zip(xb)) {
                    dot += ri * xi;
                }
                pow_u32(self.gamma * dot + self.coef0, self.degree)
            }
            KernelKind::Linear => {
                let mut dot = 0.0;
                for (&ri, &xi) in a.iter().zip(xa).chain(b.iter().zip(xb)) {
                    dot += ri * xi;
                }
                dot
            }
        }
    }
}

/// Deterministic integer power by binary exponentiation (no libm call,
/// bit-identical across OSes).
#[inline]
pub(super) fn pow_u32(mut base: f64, mut exp: u32) -> f64 {
    let mut acc = 1.0;
    while exp > 0 {
        if exp & 1 == 1 {
            acc *= base;
        }
        exp >>= 1;
        if exp > 0 {
            base *= base;
        }
    }
    acc
}
