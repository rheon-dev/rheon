//! The small dense algebra `garch` needs, on at most fourteen coordinates
//! (EGARCH's or GJR's four parameters, eight inputs' and a skewed t's two
//! shape parameters): a packed symmetric matrix, Cholesky and LU solves,
//! the relative pivot rule, the constraints active at a point and a basis
//! of their face, and the projections onto a set of half-spaces `A x ≥ b`,
//! Euclidean and in a metric (Dykstra's algorithm, and the exact solve of
//! its optimality conditions). A model's step allocates here: the unpacked
//! information matrix ([`unpack`]), the solve's vector ([`chol_solve`]) and
//! the set it projects onto, each `O(n²)` at most; the projections only on
//! a step that leaves the admissible set.

// Index loops over a matrix's rows and columns read plainest as indices.
#![allow(clippy::needless_range_loop)]

/// The index of `(i, j)` in a packed lower triangle.
pub(crate) fn tri(i: usize, j: usize) -> usize {
    let (i, j) = if i >= j { (i, j) } else { (j, i) };
    i * (i + 1) / 2 + j
}

/// A packed symmetric `n × n` matrix unpacked row-major.
pub(crate) fn unpack(h: &[f64], n: usize) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = h[tri(i, j)];
        }
    }
    a
}

/// The lower Cholesky factor of a row-major `n × n` matrix, `None` where a
/// pivot is not a positive finite number (the matrix is not positive
/// definite, or holds a value that is not a number).
pub(crate) fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = Vec::new();
    cholesky_into(a, n, &mut l).then_some(l)
}

/// [`cholesky`] written over `l`, so a row reuses its vector: `false`
/// where a pivot is not a positive finite number.
pub(crate) fn cholesky_into(a: &[f64], n: usize, l: &mut Vec<f64>) -> bool {
    l.clear();
    l.resize(n * n, 0.0);
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !(s > 0.0 && s.is_finite()) {
                    return false;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    true
}

/// `L z = b` by forward substitution.
pub(crate) fn forward(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut z = b.to_vec();
    forward_in_place(l, n, &mut z);
    z
}

/// [`forward`] in place: `b` in, `z` out.
pub(crate) fn forward_in_place(l: &[f64], n: usize, z: &mut [f64]) {
    for i in 0..n {
        for k in 0..i {
            z[i] -= l[i * n + k] * z[k];
        }
        z[i] /= l[i * n + i];
    }
}

/// `Lᵀ x = z` by back substitution.
pub(crate) fn backward(l: &[f64], n: usize, z: &[f64]) -> Vec<f64> {
    let mut x = z.to_vec();
    backward_in_place(l, n, &mut x);
    x
}

/// [`backward`] in place: `z` in, `x` out.
pub(crate) fn backward_in_place(l: &[f64], n: usize, x: &mut [f64]) {
    for i in (0..n).rev() {
        for k in i + 1..n {
            x[i] -= l[k * n + i] * x[k];
        }
        x[i] /= l[i * n + i];
    }
}

/// `A x = b` for a row-major `A` that is positive definite, by Cholesky;
/// `None` where it is not.
pub(crate) fn chol_solve(a: &[f64], n: usize, b: &[f64]) -> Option<Vec<f64>> {
    let mut x = b.to_vec();
    chol_solve_in(a, n, &mut x, &mut Vec::new()).then_some(x)
}

/// [`chol_solve`] in place, `b` in and `x` out, its factor written over
/// `l`, so a row reuses both vectors: `false`, `bx` as it was, where `A`
/// is not positive definite.
pub(crate) fn chol_solve_in(a: &[f64], n: usize, bx: &mut [f64], l: &mut Vec<f64>) -> bool {
    if !cholesky_into(a, n, l) {
        return false;
    }
    forward_in_place(l, n, bx);
    backward_in_place(l, n, bx);
    true
}

/// `A x = b` by Gaussian elimination with partial pivoting, `None` for a
/// singular `A` or an answer that is not finite.
pub(crate) fn lu_solve(a: &[f64], n: usize, b: &[f64]) -> Option<Vec<f64>> {
    Lu::of(a, n)?.solve(b)
}

#[cfg(test)]
thread_local! {
    /// The matrices eliminated.
    static FACTORED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The factors of a square matrix's elimination, `P A = L U` with `L`'s
/// diagonal of ones left out, and the row each one of `P A` was.
#[derive(Debug)]
struct Lu {
    lu: Vec<f64>,
    from: Vec<usize>,
}

impl Lu {
    /// `None` where a column has no pivot, or one that is not finite.
    fn of(a: &[f64], n: usize) -> Option<Self> {
        #[cfg(test)]
        FACTORED.set(FACTORED.get() + 1);
        let mut m = a.to_vec();
        let mut from: Vec<usize> = (0..n).collect();
        for c in 0..n {
            let p = (c..n).max_by(|&i, &j| m[i * n + c].abs().total_cmp(&m[j * n + c].abs()))?;
            if m[p * n + c] == 0.0 || !m[p * n + c].is_finite() {
                return None;
            }
            if p != c {
                for k in 0..n {
                    m.swap(c * n + k, p * n + k);
                }
                from.swap(c, p);
            }
            for i in c + 1..n {
                let f = m[i * n + c] / m[c * n + c];
                m[i * n + c] = f;
                for k in c + 1..n {
                    m[i * n + k] -= f * m[c * n + k];
                }
            }
        }
        Some(Self { lu: m, from })
    }

    /// `x` of `A x = b`, `None` where it is not finite.
    fn solve(&self, b: &[f64]) -> Option<Vec<f64>> {
        let n = self.from.len();
        let mut x: Vec<f64> = self.from.iter().map(|&i| b[i]).collect();
        for i in 1..n {
            for k in 0..i {
                x[i] -= self.lu[i * n + k] * x[k];
            }
        }
        for i in (0..n).rev() {
            for k in i + 1..n {
                x[i] -= self.lu[i * n + k] * x[k];
            }
            x[i] /= self.lu[i * n + i];
        }
        x.iter().all(|v| v.is_finite()).then_some(x)
    }
}

/// [`lu_solve`], refined while each step at least halves the largest
/// residual, `|b − A x|_i` over `(|A| |x| + |b|)_i`: each equation is then
/// met to the rounding of its own terms, where the elimination alone meets
/// it to that of the largest. The matrix is eliminated once.
fn lu_solve_refined(a: &[f64], n: usize, b: &[f64]) -> Option<Vec<f64>> {
    let residual = |x: &[f64]| {
        let mut worst = 0.0f64;
        let r: Vec<f64> = (0..n)
            .map(|i| {
                let (mut r, mut size) = (b[i], b[i].abs());
                for (a, x) in a[i * n..(i + 1) * n].iter().zip(x) {
                    r -= a * x;
                    size += (a * x).abs();
                }
                if r != 0.0 {
                    worst = worst.max(r.abs() / size);
                }
                r
            })
            .collect();
        (r, worst)
    };
    let factors = Lu::of(a, n)?;
    let mut x = factors.solve(b)?;
    let (mut r, mut worst) = residual(&x);
    while worst > 0.0 {
        // A residual past the doubles has no correction: `x` stands.
        let Some(d) = factors.solve(&r) else {
            break;
        };
        let next: Vec<f64> = x.iter().zip(&d).map(|(x, d)| x + d).collect();
        let (nr, nw) = residual(&next);
        if nw > 0.5 * worst {
            break;
        }
        (x, r, worst) = (next, nr, nw);
    }
    Some(x)
}

/// A matrix with each diagonal entry raised by `rel` of its own size: a
/// ridge that scales with each parameter's units, so scaling a series
/// leaves the step it gives unchanged.
pub(crate) fn ridged(a: &[f64], n: usize, rel: f64) -> Vec<f64> {
    let mut r = a.to_vec();
    for i in 0..n {
        r[i * n + i] += rel * r[i * n + i].abs();
    }
    r
}

/// The relative pivot rule: whether every pivot of the Cholesky
/// factorization of the symmetric `n × n` matrix `a` (row-major), `L_ii²`,
/// is a finite number above `floor` times `a`'s largest diagonal entry, as
/// the library's other definite solves read a system (`expectile`'s `G`,
/// and `hawkes`'s through `solve::solve_definite_in`, whose own diagonal is
/// the largest on a unit diagonal). A pivot is at least the matrix's least
/// eigenvalue, so a pivot under the floor means a condition number over
/// `1 / floor`: a term the others nearly reproduce. In plain scalar
/// arithmetic in a fixed order, so the answer is the same on every
/// platform. False where the largest diagonal entry is not a positive
/// finite number.
pub(super) fn pivots_clear(a: &[f64], n: usize, floor: f64) -> bool {
    let top = (0..n).map(|i| a[i * n + i]).fold(0.0, f64::max);
    if !(top > 0.0 && top.is_finite()) {
        return false;
    }
    let cut = floor * top;
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for m in 0..j {
                s -= l[i * n + m] * l[j * n + m];
            }
            if i == j {
                if !(s > cut && s.is_finite()) {
                    return false;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    true
}

/// The constraints of `set` active at `x`: those whose slack is at most
/// `10⁻⁹` of their size in the coordinates' own units, `Σ |a_j| u_j + |b|`.
/// The projections meet a face to `10⁻¹²` of it, and an optimum `10⁻⁹` off a
/// face is inside the set. Read in the units, a bound at 0 (`α ≥ 0`) is
/// judged on the scale 1, and `garch`'s `ω` floor on the series' variance.
pub(crate) fn active(set: &HalfSpaces, x: &[f64], units: &[f64]) -> Vec<usize> {
    (0..set.rows())
        .filter(|&i| {
            let size = set
                .row(i)
                .iter()
                .zip(units)
                .map(|(a, u)| a.abs() * u)
                .sum::<f64>()
                + set.b[i].abs();
            set.slack(i, x) <= 1e-9 * size
        })
        .collect()
}

/// A basis of the directions the constraints of `set` active at `x` leave
/// free, its face's tangent space, each in `x`'s coordinates: the active
/// rows, in the coordinates scaled to their units (`units`, a value that is
/// not a positive number read as 1), made orthonormal, and each unit vector
/// less its part in them and in the directions before it, scaled back.
/// Rows the others reproduce are dropped, so a degenerate face (three
/// bounds meeting where two fix the point) is read as the space it is. With
/// none active, the unit vectors scaled to their units.
pub(crate) fn face_basis(set: &HalfSpaces, x: &[f64], units: &[f64]) -> Vec<Vec<f64>> {
    let p = set.n;
    let unit = |j: usize| {
        let u = units.get(j).copied().unwrap_or(1.0);
        if u > 0.0 && u.is_finite() { u } else { 1.0 }
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut q: Vec<Vec<f64>> = Vec::new();
    for i in active(set, x, units) {
        let mut r: Vec<f64> = (0..p).map(|j| set.row(i)[j] * unit(j)).collect();
        let size = dot(&r, &r).sqrt();
        for b in &q {
            let c = dot(&r, b);
            r.iter_mut().zip(b).for_each(|(x, y)| *x -= c * y);
        }
        let n = dot(&r, &r).sqrt();
        if n > 1e-9 * size {
            r.iter_mut().for_each(|x| *x /= n);
            q.push(r);
        }
    }
    let mut z: Vec<Vec<f64>> = Vec::new();
    for j in 0..p {
        if q.len() + z.len() == p {
            break;
        }
        let mut r = vec![0.0; p];
        r[j] = 1.0;
        for b in q.iter().chain(&z) {
            let c = dot(&r, b);
            r.iter_mut().zip(b).for_each(|(x, y)| *x -= c * y);
        }
        let n = dot(&r, &r).sqrt();
        if n > 1e-6 {
            r.iter_mut().for_each(|x| *x /= n);
            z.push(r);
        }
    }
    for r in &mut z {
        for (j, v) in r.iter_mut().enumerate() {
            *v *= unit(j);
        }
    }
    z
}

#[cfg(test)]
thread_local! {
    /// The active sets this thread has solved.
    pub(super) static KKT_SOLVES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Half-spaces `A x ≥ b`, `A` row-major with `n` columns.
#[derive(Debug, Clone)]
pub(crate) struct HalfSpaces {
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub n: usize,
}

#[cfg(test)]
thread_local! {
    /// The projections solved by sweeps, and those whose sweeps did not end
    /// at the nearest point.
    pub(super) static PROJECTED: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

impl HalfSpaces {
    fn rows(&self) -> usize {
        self.b.len()
    }

    fn row(&self, i: usize) -> &[f64] {
        &self.a[i * self.n..(i + 1) * self.n]
    }

    fn slack(&self, i: usize, x: &[f64]) -> f64 {
        self.row(i).iter().zip(x).map(|(a, x)| a * x).sum::<f64>() - self.b[i]
    }

    /// Whether `x` is in the set, to `tol` of each constraint's own size
    /// at `x` (`Σ |a_j x_j| + |b|`), so a scaled point is held alike.
    pub fn holds(&self, x: &[f64], tol: f64) -> bool {
        (0..self.rows()).all(|i| {
            let size: f64 = self
                .row(i)
                .iter()
                .zip(x)
                .map(|(a, x)| (a * x).abs())
                .sum::<f64>()
                + self.b[i].abs();
            self.slack(i, x) >= -tol * size
        })
    }

    /// The Euclidean projection of `x` onto the set by Dykstra's algorithm:
    /// at most 2,000 sweeps, stopped when a sweep moves each coordinate by
    /// less than `10⁻¹⁴` of its own size (or of 1, whichever is larger),
    /// then each constraint still broken by rounding pushed back across its
    /// plane. `x` itself where it is in the set, to `1e-15`.
    ///
    /// Each coordinate is held to its own size because the coordinates
    /// carry different units: garch's `ω` is a variance, its other
    /// parameters pure numbers. A variance level of `10⁸` moves by its own
    /// rounding, `10⁻⁸`, at every sweep, so an unscaled stop never came
    /// (review 2026-11-23, GARCH-10); a stop at `10⁻¹⁴` of the *largest*
    /// coordinate then let the pure numbers stop `10⁻¹⁴ ω` short, `10⁻²`
    /// at `ω = 10¹²`, the size of a standard error of `α`, so their
    /// accuracy depended on the target's units, which the model is
    /// equivariant to (review 2026-11-29, §6). Every set here bounds `ω`
    /// alone, so the stop was the only place the units met.
    ///
    /// A sweep can move nothing while the increments still do, short of the
    /// nearest point: sweeps that do not end at the optimality conditions
    /// ([`Self::dykstra`]) are solved exactly, by a walk from the constraints
    /// they stopped at ([`Self::walk_from`]) and, where that ends at none, by
    /// [`Self::project_exact`].
    pub fn project(&self, x: &[f64]) -> Vec<f64> {
        if self.holds(x, 1e-15) {
            return x.to_vec();
        }
        let (y, nearest) = self.dykstra(x, true);
        if nearest {
            return y;
        }
        let n = self.n;
        let eye: Vec<f64> = (0..n * n)
            .map(|e| f64::from(u8::from(e / n == e % n)))
            .collect();
        self.walk_from(self.met(&y), x, &eye)
            .or_else(|| self.project_exact(x, &eye))
            .unwrap_or(y)
    }

    /// Dykstra's sweeps from `x` and the cleanup [`Self::project`]
    /// describes, and whether they ended at the nearest point: a sweep
    /// reached the stop before the 2,000th, and the point it left meets the
    /// optimality conditions. At a stop the point plus the
    /// increments is `x`, and each increment is its constraint's normal
    /// times a multiplier of the right sign, so of the optimality conditions
    /// one is left to hold: no constraint with an increment has slack, past
    /// `10⁻¹²` of its size. That none is broken is the cleanup's part.
    /// `scaled`: the stop is `10⁻¹⁴` of each coordinate's own size (at
    /// least 1), as [`Self::project`] reads it; otherwise `10⁻¹⁴` itself, as
    /// [`Self::project_metric`] reads its coordinates, in the metric's units.
    fn dykstra(&self, x: &[f64], scaled: bool) -> (Vec<f64>, bool) {
        let (r, n) = (self.rows(), self.n);
        let nrm: Vec<f64> = (0..r)
            .map(|i| self.row(i).iter().map(|a| a * a).sum())
            .collect();
        let mut y = x.to_vec();
        let mut inc = vec![0.0; r * n];
        let mut w = vec![0.0; n];
        let mut nearest = false;
        for _ in 0..2000 {
            let prev = y.clone();
            for i in 0..r {
                for k in 0..n {
                    w[k] = y[k] + inc[i * n + k];
                }
                let v = self.slack(i, &w);
                for k in 0..n {
                    let z = if v < 0.0 {
                        w[k] - (v / nrm[i]) * self.a[i * n + k]
                    } else {
                        w[k]
                    };
                    inc[i * n + k] = w[k] - z;
                    y[k] = z;
                }
            }
            let still = y.iter().zip(&prev).all(|(a, b)| {
                let size = if scaled { a.abs().max(1.0) } else { 1.0 };
                (a - b).abs() < 1e-14 * size
            });
            if still {
                nearest = self.complementary(&y, &inc, scaled);
                break;
            }
        }
        for i in 0..r {
            let v = self.slack(i, &y);
            if v < 0.0 {
                for k in 0..n {
                    y[k] -= (v / nrm[i]) * self.a[i * n + k] * (1.0 + 1e-12);
                }
            }
        }
        #[cfg(test)]
        PROJECTED.with(|c| {
            let (all, off) = c.get();
            c.set((all + 1, off + usize::from(!nearest)));
        });
        (y, nearest)
    }

    /// Whether each constraint with an increment in `inc` past the others'
    /// rounding (`10⁻¹²` of the largest) has no slack at `y`:
    /// [`Self::dykstra`]'s stop. Slack is judged past `10⁻¹²` of the
    /// constraint's size there and, where the stop reads each coordinate on
    /// its own size (`scaled`), of a hundred of the moves the stop allows: a
    /// bound at 0 has no size of its own. One broken by rounding passes, and
    /// the cleanup moves it back.
    fn complementary(&self, y: &[f64], inc: &[f64], scaled: bool) -> bool {
        let n = self.n;
        let size = |v: &[f64]| v.iter().fold(0.0f64, |t, a| t.max(a.abs()));
        let top = size(inc);
        (0..self.rows()).all(|i| {
            if size(&inc[i * n..(i + 1) * n]) <= 1e-12 * top {
                return true;
            }
            let reach: f64 = self
                .row(i)
                .iter()
                .zip(y)
                .map(|(a, y)| (a * if scaled { y.abs().max(1.0) } else { *y }).abs())
                .sum::<f64>()
                + self.b[i].abs();
            self.slack(i, y) <= 1e-12 * reach.max(top)
        })
    }

    /// `argmin (y − x)ᵀ M (y − x)` over the set, `M` row-major positive
    /// definite: with `M = L Lᵀ` and `u = Lᵀ y`, the Euclidean projection of
    /// `Lᵀ x` onto `{A L⁻ᵀ u ≥ b}` by Dykstra's sweeps, stopped when a sweep
    /// moves no coordinate of `u` by `10⁻¹⁴`. A Newton step projected in the
    /// Euclidean metric is no ascent direction of the likelihood when the
    /// constraints bind on parameters it barely tells apart; in the step's
    /// own metric it is. Where `M` is ill-conditioned the planes in `u` meet
    /// at narrow angles the sweeps crawl along: where they do not reach
    /// their stop in 2,000 sweeps, the projection is solved exactly instead,
    /// by a walk from the constraints the sweeps' point is on
    /// ([`Self::walk_from`]) and, where that ends at none, by trying every set
    /// ([`Self::project_exact`]). At a condition of `10⁸` the unfinished
    /// sweeps' point was up to 1 off the minimizer in the parameters' units
    /// and outside the set, and the caller took its Euclidean projection
    /// (review 2026-11-23, GARCH-10); in the tests' runs, against the
    /// minimizer in exact rational arithmetic, such a point was up to 1.5
    /// off in the metric where the exact solve was within `5·10⁻¹²`. A
    /// point whose sweeps stopped at the optimality conditions is kept (one
    /// they rested at short of them is solved exactly too): it was within `10⁻¹⁰` of the
    /// minimizer there, as close as the exact solve's rounding, and a
    /// caller pushes its rounding's slack back into the set. `None` where
    /// `M` is not positive definite.
    pub fn project_metric(&self, x: &[f64], m: &[f64]) -> Option<Vec<f64>> {
        if self.holds(x, 1e-15) {
            return Some(x.to_vec());
        }
        let n = self.n;
        let l = cholesky(m, n)?;
        let mut u = vec![0.0; n];
        for i in 0..n {
            for k in i..n {
                u[i] += l[k * n + i] * x[k];
            }
        }
        let mut a = Vec::with_capacity(self.a.len());
        for i in 0..self.rows() {
            a.extend(forward(&l, n, self.row(i)));
        }
        let moved = HalfSpaces {
            a,
            b: self.b.clone(),
            n,
        };
        let (z, nearest) = if moved.holds(&u, 1e-15) {
            (u, true)
        } else {
            moved.dykstra(&u, false)
        };
        let y = backward(&l, n, &z);
        let finite = y.iter().all(|v| v.is_finite());
        if nearest && finite {
            return Some(y);
        }
        self.walk_from(moved.met(&z), x, m)
            .or_else(|| self.project_exact(x, m))
            .or_else(|| finite.then_some(y))
    }

    /// The constraints whose planes the unfinished sweeps' point `z` is past,
    /// or within `10⁻⁹` of, in the coordinates of the metric: standard
    /// errors. They are a guess at those active at the minimizer, which
    /// decides only the order the sets are tried in.
    fn met(&self, z: &[f64]) -> Vec<usize> {
        let on = |&i: &usize| {
            let length = self.row(i).iter().map(|a| a * a).sum::<f64>().sqrt();
            self.slack(i, z) <= 1e-9 * length
        };
        (0..self.rows()).filter(on).collect()
    }

    /// The projection in the metric `M`, positive definite, by its optimality
    /// conditions: each set `S` of at most `n` constraints, fewest first,
    /// taken as the active one,
    /// `[M −A_Sᵀ; A_S 0] [y − x; λ] = [0; b_S − A_S x]` solved by LU, until one
    /// gives a point in the set that is stationary with no multiplier below 0
    /// ([`Self::kkt`]). The objective is strictly convex, so such a point,
    /// one that meets the optimality conditions, is the minimizer, and the
    /// first found is returned. A set holding two constraints that bound one
    /// combination from both sides (`ν ≥ 2.05` and `ν ≤ 300`), which cannot
    /// both be active, is skipped. So the solves, each of order `n + s`, are
    /// at most `Σ_{s ≤ a} C(r, s)` for `r` constraints and `a` active at the
    /// minimizer, and `Σ_{s ≤ n} C(r, s)` only where no set gives one: at
    /// the largest form, GARCH with a skewed t and eight inputs (`r = 16`
    /// with the shape's two ranges, `n = 13`), 36,860 sets once the ranges'
    /// pairs are skipped, where 65,399 were all solved before (review 584,
    /// M3-14); a minimizer with three active constraints is found within the
    /// first 697. It runs only where Dykstra's sweeps fall short in
    /// [`Self::project_metric`].
    ///
    /// Where the minimizer is on a constraint whose multiplier is 0, rounding
    /// can refuse every set: the point without that constraint is off it by
    /// the solve's own error, about `ε` times the condition of `M`, and its
    /// multiplier with it is read on either side of 0. The points in the set
    /// that the solves gave are then compared, and the one of the least
    /// objective returned: the minimizer is one of them. `None` where no set
    /// gives a point in the set.
    pub fn project_exact(&self, x: &[f64], m: &[f64]) -> Option<Vec<f64>> {
        let (n, r) = (self.n, self.rows());
        // pairs of rows that bound one combination from both sides
        let opposed = |i: usize, j: usize| {
            self.row(i).iter().zip(self.row(j)).all(|(a, b)| a == &-b) && self.b[i] != -self.b[j]
        };
        let mut least: Option<(f64, Vec<f64>)> = None;
        for size in 0..=n.min(r) {
            let mut s: Vec<usize> = (0..size).collect();
            loop {
                let skip = s
                    .iter()
                    .enumerate()
                    .any(|(a, &i)| s[a + 1..].iter().any(|&j| opposed(i, j)));
                if !skip && let Some((y, f, stationary)) = self.kkt(&s, x, m) {
                    if stationary {
                        return Some(y);
                    }
                    if least.as_ref().is_none_or(|(least, _)| f < *least) {
                        least = Some((f, y));
                    }
                }
                // the next set of this size, in lexicographic order
                let Some(at) = (0..size).rev().find(|&a| s[a] < r - size + a) else {
                    break;
                };
                s[at] += 1;
                for b in at + 1..size {
                    s[b] = s[b - 1] + 1;
                }
            }
        }
        least.map(|(_, y)| y)
    }

    /// [`Self::project_exact`] by a walk from the set `s`: where a set's point
    /// is not the minimizer, the next is the constraints it breaks and those
    /// of its own with a multiplier above 0, until one passes or one comes
    /// again. `None` where none does, or where another set may pass as
    /// well: with a multiplier of 0 or a constraint met beside the set's own.
    /// So its answer is the enumeration's, to the rounding of the solve, for a
    /// few solves in place of hundreds.
    fn walk_from(&self, mut s: Vec<usize>, x: &[f64], m: &[f64]) -> Option<Vec<f64>> {
        let mut seen: Vec<Vec<usize>> = Vec::new();
        while !seen.contains(&s) {
            let at = self.on_planes(&s, x, m)?;
            let holds = |i: usize| match s.iter().position(|&k| k == i) {
                Some(c) => at.sides[i] == Side::On && at.multipliers[c] > 0.0,
                None => at.sides[i] == Side::Inside,
            };
            if (0..self.rows()).all(holds) {
                return Some(at.y);
            }
            let next = |&i: &usize| match s.iter().position(|&k| k == i) {
                Some(c) => at.multipliers[c] > 0.0,
                None => at.sides[i] == Side::Outside,
            };
            let next = (0..self.rows()).filter(next).collect();
            seen.push(std::mem::replace(&mut s, next));
        }
        None
    }

    /// The point nearest `x` on the planes of the constraints `s`, where it
    /// is in the set ([`Self::project_exact`]): the point, its objective
    /// `(y − x)ᵀ M (y − x)`, and whether it is the minimizer. Each constraint
    /// of `s` is met with equality and no other one is broken. Constraints
    /// that cannot all be active (`α ≥ 0`, `β ≥ 0` and `α + β ≤ 1 − 10⁻⁴`)
    /// make a singular system whose last pivot rounding leaves near `10⁻¹⁷`,
    /// so it has a solution, one off its own planes.
    ///
    /// It is the minimizer where no multiplier is below 0. One read against
    /// the largest multiplier, which is of another unit, was excused whatever
    /// it moved, so there is no allowance: where rounding leaves one that is
    /// 0 below it, the points' objectives decide.
    fn kkt(&self, s: &[usize], x: &[f64], m: &[f64]) -> Option<(Vec<f64>, f64, bool)> {
        #[cfg(test)]
        KKT_SOLVES.set(KKT_SOLVES.get() + 1);
        let at = self.on_planes(s, x, m)?;
        let met = |i: usize| match at.sides[i] {
            Side::On => true,
            Side::Inside => !s.contains(&i),
            Side::Outside => false,
        };
        if !(0..self.rows()).all(met) {
            return None;
        }
        let d: Vec<f64> = at.y.iter().zip(x).map(|(y, x)| y - x).collect();
        let along = |row: &[f64]| row.iter().zip(&d).map(|(m, d)| m * d).sum::<f64>();
        let objective = m
            .chunks_exact(self.n)
            .zip(&d)
            .map(|(row, d)| d * along(row));
        let stationary = at.multipliers.iter().all(|l| *l >= 0.0);
        Some((at.y, objective.sum(), stationary))
    }

    /// The point nearest `x` on the planes of the constraints `s`, solved for
    /// as the move `y − x`; `None` where the system is singular. Each
    /// constraint is read against the terms it is summed from, since the
    /// coordinates and the multipliers carry units: `ω` is a variance and its
    /// multiplier one over a variance, an input's `π` a variance over the
    /// input. It is on its plane to `10⁻¹²` of its size. The solve is refined
    /// ([`lu_solve_refined`]), since the elimination alone left the right set
    /// off its own plane where `ω`'s floor is far below the other coordinates.
    fn on_planes(&self, s: &[usize], x: &[f64], m: &[f64]) -> Option<OnPlanes> {
        let (n, r) = (self.n, self.rows());
        let q = n + s.len();
        let mut k = vec![0.0; q * q];
        let mut rhs = vec![0.0; q];
        for i in 0..n {
            k[i * q..i * q + n].copy_from_slice(&m[i * n..(i + 1) * n]);
            for (c, &row) in s.iter().enumerate() {
                k[i * q + n + c] = -self.a[row * n + i];
                k[(n + c) * q + i] = self.a[row * n + i];
            }
        }
        for (c, &row) in s.iter().enumerate() {
            rhs[n + c] = -self.slack(row, x);
        }
        let mut sol = lu_solve_refined(&k, q, &rhs)?;
        let multipliers = sol.split_off(n);
        let y: Vec<f64> = x.iter().zip(&sol).map(|(x, d)| x + d).collect();
        let side = |i: usize| {
            let size: f64 = self
                .row(i)
                .iter()
                .zip(y.iter().zip(x))
                .map(|(a, (y, x))| a.abs() * (y.abs() + x.abs()))
                .sum::<f64>()
                + self.b[i].abs();
            let v = self.slack(i, &y);
            if v > 1e-12 * size {
                Side::Inside
            } else if v >= -1e-12 * size {
                Side::On
            } else {
                Side::Outside
            }
        };
        let sides = (0..r).map(side).collect();
        Some(OnPlanes {
            y,
            multipliers,
            sides,
        })
    }
}

/// Where a point is of a constraint's plane, to the rounding of the terms.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Side {
    Inside,
    On,
    Outside,
}

/// The nearest point on some constraints' planes ([`HalfSpaces::on_planes`]):
/// each of theirs' multiplier, and its side of every constraint.
struct OnPlanes {
    y: Vec<f64>,
    multipliers: Vec<f64>,
    sides: Vec<Side>,
}

#[cfg(test)]
#[path = "exact_tests.rs"]
mod exact_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_solves_are_faers() {
        let a = [4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0];
        let b = [1.0, -2.0, 0.5];
        let want = crate::oracle::solve(&a, &b);
        for got in [chol_solve(&a, 3, &b).unwrap(), lu_solve(&a, 3, &b).unwrap()] {
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-14, "{got:?} {want:?}");
            }
        }
        // a matrix that is not positive definite has no Cholesky factor,
        // and a singular one no LU solve
        assert!(cholesky(&[1.0, 2.0, 2.0, 1.0], 2).is_none());
        assert!(lu_solve(&[1.0, 2.0, 2.0, 4.0], 2, &[1.0, 1.0]).is_none());
    }

    #[test]
    fn a_pivot_is_read_against_the_largest_diagonal_entry() {
        // [[1, r], [r, 1]]: the second pivot is 1 − r², at any scale
        for scale in [1.0, 1e-8, 1e8] {
            let a = |r: f64| [scale, scale * r, scale * r, scale];
            let r = |p: f64| (1.0f64 - p).sqrt();
            assert!(pivots_clear(&a(r(2e-10)), 2, 1e-10), "{scale}");
            assert!(!pivots_clear(&a(r(0.5e-10)), 2, 1e-10), "{scale}");
            // exactly collinear: the pivot is 0
            assert!(!pivots_clear(&a(1.0), 2, 1e-10), "{scale}");
        }
        // the floor is a share of the largest diagonal entry, not of the
        // pivot's own: a well-conditioned small entry beside a large one
        let a = [1e6, 0.0, 0.0, 1e-5];
        assert!(!pivots_clear(&a, 2, 1e-10));
        assert!(pivots_clear(&a, 2, 1e-12));
        // the last pivot is 1 / (A⁻¹)_nn, read from faer's LU
        let a = [
            4.0, 1.0, 0.5, 0.2, //
            1.0, 3.0, 0.2, 0.1, //
            0.5, 0.2, 2.0, 1.4, //
            0.2, 0.1, 1.4, 1.0,
        ];
        let last = 1.0 / crate::oracle::solve(&a, &[0.0, 0.0, 0.0, 1.0])[3];
        assert!(last < 0.1, "{last}");
        assert!(pivots_clear(&a, 4, last / 4.0 * (1.0 - 1e-9)));
        assert!(!pivots_clear(&a, 4, last / 4.0 * (1.0 + 1e-9)));
        // not a number, or no positive diagonal: no fit
        assert!(!pivots_clear(&[f64::NAN, 0.0, 0.0, 1.0], 2, 1e-10));
        assert!(!pivots_clear(&[0.0, 0.0, 0.0, 0.0], 2, 1e-10));
    }

    #[test]
    fn the_pure_numbers_stop_on_their_own_scale_whatever_omegas() {
        // GJR's set, θ = (ω, α, γ, β): ω's constraint touches ω alone, so the
        // projection's (α, γ, β) is the projection of the point's (α, γ, β)
        // onto the unit-free block, whatever ω. That block's projection by
        // its optimality conditions (LU solves, no sweeps) is the reference.
        // A stop read against the largest coordinate left them 10⁻¹⁴ ω
        // short: 1.5·10⁻⁶ at ω = 10⁸ and 1.5·10⁻² at 10¹².
        let block = HalfSpaces {
            a: vec![
                1.0, 0.0, 0.0, //
                1.0, 1.0, 0.0, //
                0.0, 0.0, 1.0, //
                -1.0, -0.5, -1.0,
            ],
            b: vec![0.0, 0.0, 0.0, -(1.0 - 1e-4)],
            n: 3,
        };
        let eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        for omega in [1e-6, 1.0, 1e4, 1e8, 1e12] {
            let set = super::super::fit::gjr_set(omega * 1e-3);
            let mut worst = 0.0f64;
            for alpha in [-0.2, 0.1, 0.45] {
                for gamma in [-0.6, 0.05, 0.4] {
                    for beta in [0.5, 0.97, 1.3] {
                        for scale in [0.9, 1.1] {
                            let x = [omega * scale, alpha, gamma, beta];
                            if set.holds(&x, 1e-15) {
                                continue;
                            }
                            let y = set.project(&x);
                            assert_eq!(y[0], x[0], "ω is in its bound: {omega:e}");
                            let want = block.project_exact(&x[1..], &eye).unwrap();
                            for (g, w) in y[1..].iter().zip(&want) {
                                worst = worst.max((g - w).abs());
                            }
                        }
                    }
                }
            }
            assert!(worst < 1e-12, "ω = {omega:e}: worst {worst:e}");
        }
    }

    #[test]
    fn a_point_inside_is_its_own_projection_and_one_outside_lands_on_the_nearest_face() {
        // alpha, beta >= 0, alpha + beta <= 0.9999
        let hs = HalfSpaces {
            a: vec![1.0, 0.0, 0.0, 1.0, -1.0, -1.0],
            b: vec![0.0, 0.0, -0.9999],
            n: 2,
        };
        assert_eq!(hs.project(&[0.1, 0.8]), vec![0.1, 0.8]);
        let y = hs.project(&[0.3, 0.9]);
        // the nearest point of the face alpha + beta = 0.9999
        assert!(
            (y[0] - 0.19995).abs() < 1e-12 && (y[1] - 0.79995).abs() < 1e-12,
            "{y:?}"
        );
        let y = hs.project(&[-0.5, 2.0]);
        assert!(y[0].abs() < 1e-12 && (y[1] - 0.9999).abs() < 1e-12, "{y:?}");
        // in the metric of the identity the projection is the Euclidean one
        let m = hs
            .project_metric(&[0.3, 0.9], &[1.0, 0.0, 0.0, 1.0])
            .unwrap();
        assert!((m[0] - 0.19995).abs() < 1e-12 && (m[1] - 0.79995).abs() < 1e-12);
        // a metric that makes beta dear moves alpha instead
        let m = hs
            .project_metric(&[0.3, 0.9], &[1.0, 0.0, 0.0, 1e6])
            .unwrap();
        assert!(m[1] > 0.8999 && hs.holds(&m, 1e-12), "{m:?}");
    }
}

#[cfg(test)]
#[path = "linalg_tests_o.rs"]
mod tests_o;

#[cfg(test)]
#[path = "nearest_tests.rs"]
mod nearest_tests;

#[cfg(test)]
#[path = "linalg_lu_tests.rs"]
mod lu_tests;

#[cfg(test)]
#[path = "project_tests.rs"]
mod project_tests;
