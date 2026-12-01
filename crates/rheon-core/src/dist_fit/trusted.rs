//! The trusted-share convergence guard every iterated `dist_fit` family
//! shares (Student's t, the skewed t, the generalized error distribution,
//! Johnson's SU and the normal inverse Gaussian), and the small dense linear
//! algebra its families step with.
//!
//! **The question.** A fit stepped one row at a time is *converged* when
//! twice the log likelihood between it and the maximum of the whole decayed
//! sample is under what sampling noise alone puts there. The exact answer
//! is the Newton decrement of every row's score at the fit, which needs
//! every row. A bounded state carries instead the rows whose linearization
//! about the fit can still be trusted, and accounts for the rest by their
//! weight.
//!
//! **The state** is an anchor `θ_a` and three sums over the rows learned
//! since it: `G_T`, their score transported to the current fit by their
//! curvature, `C_T`, that curvature, and `W_T`, their weight. Each decays
//! with the row's decay. After a row of weight `w` moves the fit from `θ'`
//! by `d` to `θ`:
//!
//! ```text
//! C'_T = C_T + W_T [I(θ) − I(θ')]
//! G_T ← G_T − ½ (C_T + C'_T) d + w g(y; θ),   C_T ← C'_T + w J(y; θ),   W_T ← W_T + w
//! ```
//!
//! with `I` the expected information of one row, `g` the row's score and
//! `J` its curvature (the family's observed information, or its expectation
//! where the observed is unbounded). The trusted rows' curvature moves with
//! the fit by its expectation, and the score is carried by the mean of the
//! curvature at the step's two ends: a curvature left at the fits the rows
//! were learned at goes stale as the shape moves from the start's, and its
//! error in `G_T` only grows. A family may hold its curvature where the rows
//! left it instead (then `G_T ← G_T − C_T d + w g`); Johnson's SU and the
//! normal inverse Gaussian do.
//!
//! **A stalled row.** Where a row's update stopped short of its first-order
//! condition (the step's halving found no ascent, or the solve failed), its
//! location score is the one that condition picks, the prior's pull
//! `[λW I(θ') d]_loc / w` ([`first_order_location`]): at a stationary update
//! the two are equal, and at a density's cusp (the generalized error
//! distribution's for a shape at most 1, where the location's score takes
//! every value) it is that score's extension.
//!
//! **The trust radius.** When `(θ − θ_a)ᵀ I(θ) (θ − θ_a) > 0.2`, twice the
//! per-row Kullback–Leibler divergence between the two fits, the anchor
//! moves to `θ` and the three sums restart from zero. The start sets the
//! anchor at the start's fit with zero sums: no pseudo-row, which would
//! assert the convergence under test.
//!
//! **The verdict.** Converged iff `W_T ≥ W/2` and
//!
//! ```text
//! (W / W_T²) G_Tᵀ I(θ)⁻¹ G_T ≤ χ²_p(0.95) Σω²/W
//! ```
//!
//! over the `p` coordinates not held at a bound. `G_T / W_T` is the mean
//! score, so the statistic is the whole sample's decrement; at a converged
//! fit it is `χ²_p (1 − s)/s` times the Kish factor `Σω²/W`, `s = W_T/W`,
//! which at `s = ½` is exactly the bound's 5%: the half. After a move, the
//! verdict returns once the weight learned since exceeds the weight before
//! it: one half-life under decay, a doubling without.

/// `χ²_p`'s 0.95 quantile, `p = 1, …, 4` (`scipy.stats.chi2.ppf(0.95, p)`).
pub(super) const CHI2_95: [f64; 4] = [
    3.841_458_820_694_124,
    5.991_464_547_107_979,
    7.814_727_903_251_178,
    9.487_729_036_781_154,
];
/// The trust radius: `(θ − θ_a)ᵀ I (θ − θ_a)` above which the anchor moves.
pub(super) const TRUST_RADIUS2: f64 = 0.2;

/// The index of `(i, j)`, `i ≤ j`, in an `n × n` symmetric matrix's packed
/// upper triangle, row by row: `[00, 01, …, 0n, 11, …, nn]`.
const fn packed_at(n: usize, i: usize, j: usize) -> usize {
    i * (2 * n + 1 - i) / 2 + (j - i)
}

/// A packed upper triangle as the symmetric matrix it is.
pub(super) fn full<const N: usize, const P: usize>(p: &[f64; P]) -> [[f64; N]; N] {
    let mut m = [[0.0; N]; N];
    for i in 0..N {
        for j in i..N {
            let v = p[packed_at(N, i, j)];
            m[i][j] = v;
            m[j][i] = v;
        }
    }
    m
}

/// `aᵀ b`, summed left to right.
pub(super) fn dot<const N: usize>(a: &[f64; N], b: &[f64; N]) -> f64 {
    let mut s = a[0] * b[0];
    for k in 1..N {
        s += a[k] * b[k];
    }
    s
}

/// `m v`.
pub(super) fn mat_vec<const N: usize>(m: &[[f64; N]; N], v: &[f64; N]) -> [f64; N] {
    std::array::from_fn(|i| dot(&m[i], v))
}

/// `acc += w p`, elementwise.
pub(super) fn axpy<const P: usize>(acc: &mut [f64; P], w: f64, p: &[f64; P]) {
    for (a, b) in acc.iter_mut().zip(p) {
        *a += w * b;
    }
}

/// `M x = b` on the free coordinates (the others held at 0), by Gaussian
/// elimination with partial pivoting; `None` if a pivot vanishes or the
/// answer is not finite.
#[allow(clippy::neg_cmp_op_on_partial_ord, clippy::needless_range_loop)] // a NaN pivot is refused; row and column indices into a tableau
pub(super) fn solve<const N: usize>(
    m: &[[f64; N]; N],
    b: &[f64; N],
    free: [bool; N],
) -> Option<[f64; N]> {
    let mut idx = [0usize; N];
    let mut k = 0;
    for (i, f) in free.iter().enumerate() {
        if *f {
            idx[k] = i;
            k += 1;
        }
    }
    let mut a = [[0.0f64; N]; N];
    let mut r = [0.0f64; N];
    for i in 0..k {
        for j in 0..k {
            a[i][j] = m[idx[i]][idx[j]];
        }
        r[i] = b[idx[i]];
    }
    for col in 0..k {
        let piv = (col..k).max_by(|&p, &q| a[p][col].abs().total_cmp(&a[q][col].abs()))?;
        if !(a[piv][col].abs() > 0.0) {
            return None;
        }
        a.swap(col, piv);
        r.swap(col, piv);
        for i in col + 1..k {
            let f = a[i][col] / a[col][col];
            for c in col..k {
                let v = a[col][c];
                a[i][c] -= f * v;
            }
            let v = r[col];
            r[i] -= f * v;
        }
    }
    let mut x = [0.0; N];
    for col in (0..k).rev() {
        let mut s = r[col];
        for c in col + 1..k {
            s -= a[col][c] * x[idx[c]];
        }
        x[idx[col]] = s / a[col][col];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// The location score the first-order condition of a row's update picks,
/// `[λW I(θ') d]_loc / w`, from the prior `λW I(θ')` and the step `d`: a
/// stalled row's (see the module docs).
pub(super) fn first_order_location<const N: usize>(
    prior: &[[f64; N]; N],
    d: &[f64; N],
    w: f64,
) -> f64 {
    dot(&prior[0], d) / w
}

/// The trusted sums of one target's fit, borrowed from the family's state,
/// which keeps them as its own fields (their names are the state file's).
pub(super) struct Trusted<'a, const N: usize, const P: usize> {
    /// The anchor `θ_a`.
    pub anchor: &'a mut [f64; N],
    /// `G_T`.
    pub g_t: &'a mut [f64; N],
    /// `C_T`, packed.
    pub c_t: &'a mut [f64; P],
    /// `W_T`.
    pub w_t: &'a mut f64,
}

/// One learned row, as the trusted sums take it.
pub(super) struct Row<const N: usize, const P: usize> {
    /// The fit's move `d = θ − θ'`.
    pub step: [f64; N],
    /// The row's weight.
    pub w: f64,
    /// The row's score at `θ` (a stalled row's location already its
    /// first-order condition's).
    pub score: [f64; N],
    /// The row's curvature `J` at `θ`, packed.
    pub curvature: [f64; P],
    /// The curvature's move with the fit, `(W_T I(θ), W_T I(θ'))` at the
    /// trusted weight before the row; `None` holds it where the rows left it.
    pub moved: Option<([f64; P], [f64; P])>,
}

impl<const N: usize, const P: usize> Trusted<'_, N, P> {
    /// Every sum ages by the row's decay `lam`.
    pub(super) fn decay(&mut self, lam: f64) {
        for v in self.c_t.iter_mut() {
            *v *= lam;
        }
        for v in self.g_t.iter_mut() {
            *v *= lam;
        }
        *self.w_t *= lam;
    }

    /// The sums restarted at the fit `theta`: the anchor moves there.
    pub(super) fn restart(&mut self, theta: &[f64; N]) {
        *self.anchor = *theta;
        *self.g_t = [0.0; N];
        *self.c_t = [0.0; P];
        *self.w_t = 0.0;
    }

    /// Take the row learned to the fit `theta`, then re-anchor there if the
    /// fit has left the trust radius by the information `info` per unit
    /// weight at `theta`: whether it did.
    #[allow(clippy::neg_cmp_op_on_partial_ord)] // a radius that is not a number re-anchors
    pub(super) fn take(&mut self, row: &Row<N, P>, theta: &[f64; N], info: &[f64; P]) -> bool {
        let d = &row.step;
        let cd = match &row.moved {
            None => mat_vec(&full::<N, P>(self.c_t), d),
            Some((i_new, i_old)) => {
                // The change is taken as a difference first, so a fit that
                // does not move leaves the curvature exactly as it was.
                let c_before = *self.c_t;
                for ((c, a), b) in self.c_t.iter_mut().zip(i_new).zip(i_old) {
                    *c += a - b;
                }
                let mut c_mid = c_before;
                axpy(&mut c_mid, 1.0, self.c_t);
                mat_vec(&full::<N, P>(&c_mid), d).map(|v| 0.5 * v)
            }
        };
        for ((gk, ek), ck) in self.g_t.iter_mut().zip(&row.score).zip(&cd) {
            *gk += row.w * ek - ck;
        }
        axpy(self.c_t, row.w, &row.curvature);
        *self.w_t += row.w;
        let da: [f64; N] = std::array::from_fn(|k| theta[k] - self.anchor[k]);
        let radius2 = dot(&da, &mat_vec(&full::<N, P>(info), &da));
        if !(radius2 <= TRUST_RADIUS2) {
            self.restart(theta);
            return true;
        }
        false
    }
}

/// The trusted-share verdict: whether the fit is converged, from `G_T` and
/// `W_T`, the information `info` per unit weight at the fit, the target's
/// weight `w_sum` and its `Σω²`, over the coordinates `free` names.
#[allow(clippy::neg_cmp_op_on_partial_ord)] // a weight that is not a number is not converged
pub(super) fn converged<const N: usize, const P: usize>(
    g_t: &[f64; N],
    w_t: f64,
    info: &[f64; P],
    w_sum: f64,
    w2: f64,
    free: [bool; N],
) -> bool {
    if !(w_sum > 0.0) || w_t < 0.5 * w_sum {
        return false;
    }
    let kish = w2 / w_sum;
    let Some(x) = solve(&full::<N, P>(info), g_t, free) else {
        return false;
    };
    let p = free.iter().filter(|f| **f).count();
    let stat = w_sum / (w_t * w_t) * dot(g_t, &x);
    !(stat.is_nan() || stat > kish * CHI2_95[p - 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_packed_index_runs_row_by_row() {
        let three: Vec<usize> = (0..3)
            .flat_map(|i| (i..3).map(move |j| packed_at(3, i, j)))
            .collect();
        assert_eq!(three, (0..6).collect::<Vec<_>>());
        let four: Vec<usize> = (0..4)
            .flat_map(|i| (i..4).map(move |j| packed_at(4, i, j)))
            .collect();
        assert_eq!(four, (0..10).collect::<Vec<_>>());
    }
}
