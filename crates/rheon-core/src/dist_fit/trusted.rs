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
//! error in `G_T` only grows. Every family moves it. Held where the rows
//! left it instead (`G_T ← G_T − C_T d + w g`, which [`Row::moved`]'s
//! `None` still gives), Johnson's SU and the normal inverse Gaussian, whose
//! information changes most along their paths, had the verdict call fits
//! converged beyond three times the bound on normal data.
//!
//! **A stalled row at a cusp.** A row's score at the fit it was learned to
//! is the true term of `G_T`, a row whose update stopped short of its
//! first-order condition included: that is the non-convergence the sum is
//! to carry. The one exception is a density with a cusp, the generalized
//! error distribution's at `z = 0` for a shape at most 1, where the
//! location's score takes every value: a row whose update stopped on the
//! cusp itself takes the location score its first-order condition picks,
//! the prior's pull `[λW I(θ') d]_loc / w` ([`first_order_location`]), the
//! score's extension there.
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
//! read with both sides divided by `W`, so that only the scale-free ratio
//! `Σω²/W²` is kept and no weight is ever squared (a weight under `10⁻¹⁵⁴`
//! squares to nothing);
//! over the `p` coordinates not held at a bound. `G_T / W_T` is the mean
//! score, so the statistic is the whole sample's decrement. The maximum is
//! sought in the fit's parameter box ([`converged_in`]): where the full
//! step would cross a bound, the statistic is twice the gain of the step to
//! the maximum with that coordinate held at the bound, so a fit a hair
//! inside a bound, its score pushing out, is judged by the hair, not by the
//! unbounded step far past the bound. At a converged
//! fit it is `χ²_p (1 − s)/s` times the Kish factor `Σω²/W`, `s = W_T/W`,
//! which at `s = ½` is exactly the bound's 5%: the half. After a move, the
//! verdict returns once the weight learned since exceeds the weight before
//! it: one half-life under decay, a doubling without.
//!
//! **After a change of law, longer.** The `(1 − s)/s` reading takes the
//! untrusted rows' mean score to be the trusted rows', which holds where the
//! rows are alike. After the stream's law changes, the trusted rows are all
//! of the new law, and at the whole sample's maximum their mean score is not
//! 0 but the opposite of the older rows'. Read as the whole sample's, it
//! passes only once the older rows have decayed out of the pull. On t(4)
//! rows whose scale doubled under a half-life of 1,000, the verdict withheld
//! 3.5 half-lives, every check of it at an exact whole-sample decrement under
//! 4% of the bound (`a_change_of_spread_is_withheld_while_the_new_rows_pull_against_the_old`;
//! PLAN 623). About half a half-life of it came before the re-anchor, where
//! the drift's transport error held `G_T`'s tail coordinate three noise
//! units from the exact trusted sum; the rest is the pull. The guard takes
//! nothing on trust about the rows it cannot transport, so it pays this in
//! withholding rather than assume them.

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

/// A Newton step from `cur` in the box `[lo, hi]` by `solve` over the free
/// coordinates: a coordinate at a bound that the step would carry out of
/// the box is held there and the rest solved again (the active set of a
/// projected Newton step). Holding a bound coordinate only where its
/// gradient points out is not enough: where it is coupled to another, the
/// joint step can carry it out while its own gradient points in, and the
/// clamp then leaves a step in the other coordinate that no halving finds an
/// ascent along. `None` where a solve fails or nothing is left free.
pub(super) fn step_in_box<const N: usize>(
    cur: &[f64; N],
    lo: &[f64; N],
    hi: &[f64; N],
    mut free: [bool; N],
    solve: impl Fn([bool; N]) -> Option<[f64; N]>,
) -> Option<([f64; N], [bool; N])> {
    for _ in 0..=N {
        let s = solve(free)?;
        let mut held = false;
        for k in 0..N {
            if free[k] && ((cur[k] <= lo[k] && s[k] < 0.0) || (cur[k] >= hi[k] && s[k] > 0.0)) {
                free[k] = false;
                held = true;
            }
        }
        if !held {
            return Some((s, free));
        }
        if !free.iter().any(|f| *f) {
            return None;
        }
    }
    None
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
        // A row whose score or curvature passes the float range (a value
        // near the input's bound, at a weight near it) leaves sums no
        // linearization can carry: they restart at the fit, as a far move's
        // do, and the state stays finite.
        let finite = self
            .g_t
            .iter()
            .chain(self.c_t.iter())
            .chain([&*self.w_t])
            .all(|v| v.is_finite());
        let da: [f64; N] = std::array::from_fn(|k| theta[k] - self.anchor[k]);
        let radius2 = dot(&da, &mat_vec(&full::<N, P>(info), &da));
        if !finite || !(radius2 <= TRUST_RADIUS2) {
            self.restart(theta);
            return true;
        }
        false
    }
}

/// The trusted-share verdict: whether the fit is converged, from `G_T` and
/// `W_T`, the information `info` per unit weight at the fit, the target's
/// weight `w_sum` and its Kish ratio `kappa = Σω²/W²`, over the coordinates
/// `free` names. The statistic and its bound are both read per unit of the
/// target's weight, `(1/W_T²) G_Tᵀ I⁻¹ G_T ≤ χ²_p(0.95) Σω²/W²`, so no
/// square of a weight is formed: at weights near the smallest double a
/// weight's square is 0, and the verdict would read nothing as noise.
#[allow(clippy::neg_cmp_op_on_partial_ord)] // a weight that is not a number is not converged
pub(super) fn converged<const N: usize, const P: usize>(
    g_t: &[f64; N],
    w_t: f64,
    info: &[f64; P],
    w_sum: f64,
    kappa: f64,
    free: [bool; N],
) -> bool {
    if !(w_sum > 0.0) || w_t < 0.5 * w_sum {
        return false;
    }
    let mean = g_t.map(|v| v / w_t);
    let Some(x) = solve(&full::<N, P>(info), &mean, free) else {
        return false;
    };
    let p = free.iter().filter(|f| **f).count();
    let stat = dot(&mean, &x);
    !(stat.is_nan() || stat > kappa * CHI2_95[p - 1])
}

/// The verdict of [`converged`] with the sample's maximum sought inside the
/// fit's parameter box `bounds = (lo, hi)` (a fixed coordinate has `lo = hi`
/// at the fit, an unbounded one infinite ends): the statistic is twice the gain of
/// the step to the maximum of the whole sample's quadratic model *in the
/// box*, per unit of its weight `W`,
///
/// ```text
/// max over lo ≤ θ + d ≤ hi of  2 ḡᵀd − dᵀ I d,   ḡ = G_T/W_T,
/// ```
///
/// read against `χ²_p(0.95) Σω²/W²` over the `p` coordinates the maximum
/// leaves inside the box. Where the full step stays in the box it is the
/// decrement [`converged`] reads, to the bit. Where it crosses a bound,
/// that coordinate is held at the bound and the rest re-solved: a fit a hair
/// inside a bound, whose score pushes it out (the t's tail at Cauchy's), is
/// a hair from the maximum, not as far as the unbounded step would go past
/// the bound. The maximum is found by its active set: every pattern of
/// coordinates held at a bound is tried and the best step in the box kept,
/// which for a concave quadratic is the maximum.
#[allow(clippy::neg_cmp_op_on_partial_ord)] // a weight or a step that is not a number is not converged
pub(super) fn converged_in<const N: usize, const P: usize>(
    g_t: &[f64; N],
    w_t: f64,
    info: &[f64; P],
    w_sum: f64,
    kappa: f64,
    theta: &[f64; N],
    bounds: &([f64; N], [f64; N]),
) -> bool {
    if !(w_sum > 0.0) || w_t < 0.5 * w_sum {
        return false;
    }
    let Some((free, shift, stat)) = box_step(g_t, w_t, info, theta, bounds) else {
        return false;
    };
    if shift.iter().all(|s| *s == 0.0) {
        // Every held coordinate is held where it stands: the decrement on
        // the rest, as [`converged`] reads it.
        return converged(g_t, w_t, info, w_sum, kappa, free);
    }
    let p = free.iter().filter(|f| **f).count();
    !(stat.is_nan() || stat > kappa * CHI2_95[p - 1])
}

/// The step of [`converged_in`]: the coordinates it leaves free, the
/// displacement of each held one to its bound, and twice its gain per unit
/// of the sample's weight; `None` where no pattern gives a step in the box.
#[allow(clippy::needless_range_loop)] // coordinate indices into the box's three arrays
pub(super) fn box_step<const N: usize, const P: usize>(
    g_t: &[f64; N],
    w_t: f64,
    info: &[f64; P],
    theta: &[f64; N],
    (lo, hi): &([f64; N], [f64; N]),
) -> Option<([bool; N], [f64; N], f64)> {
    let m = full::<N, P>(info);
    let g = g_t.map(|v| v / w_t);
    let inside = |k: usize, v: f64| lo[k] <= v && v <= hi[k];
    // States of a coordinate: 0 free, 1 held at `lo`, 2 held at `hi`.
    let allowed = |k: usize, s: usize| match s {
        0 => lo[k] < hi[k],
        1 => lo[k].is_finite(),
        _ => hi[k].is_finite() && lo[k] < hi[k],
    };
    let step = |states: &[usize; N]| -> Option<([bool; N], [f64; N], [f64; N])> {
        let free: [bool; N] = std::array::from_fn(|k| states[k] == 0);
        if !free.iter().any(|f| *f) {
            return None;
        }
        let shift: [f64; N] = std::array::from_fn(|k| match states[k] {
            0 => 0.0,
            1 => lo[k] - theta[k],
            _ => hi[k] - theta[k],
        });
        let ms = mat_vec(&m, &shift);
        let rhs: [f64; N] = std::array::from_fn(|k| g[k] - ms[k]);
        let x = solve(&m, &rhs, free)?;
        let d: [f64; N] = std::array::from_fn(|k| x[k] + shift[k]);
        (0..N)
            .all(|k| !free[k] || inside(k, theta[k] + d[k]))
            .then_some((free, shift, d))
    };
    let gain = |d: &[f64; N]| 2.0 * dot(&g, d) - dot(d, &mat_vec(&m, d));
    // The full step, every coordinate that can move free: in the box, it
    // is the maximum.
    let open: [usize; N] = std::array::from_fn(|k| if allowed(k, 0) { 0 } else { 1 });
    if let Some((free, shift, d)) = step(&open) {
        return Some((free, shift, gain(&d)));
    }
    let mut best: Option<([bool; N], [f64; N], f64)> = None;
    for code in 0..3usize.pow(N as u32) {
        let mut c = code;
        let states: [usize; N] = std::array::from_fn(|_| {
            let s = c % 3;
            c /= 3;
            s
        });
        if (0..N).any(|k| !allowed(k, states[k])) {
            continue;
        }
        if let Some((free, shift, d)) = step(&states) {
            let v = gain(&d);
            if best.as_ref().is_none_or(|b| v > b.2) {
                best = Some((free, shift, v));
            }
        }
    }
    best
}

/// The exact decrement's oracle, for the tests: twice the gain of the step
/// to the maximum of the quadratic model `2 gᵀd − dᵀ H d` in the box
/// `lo ≤ θ + d ≤ hi`, and the number `p` of coordinates the maximum leaves
/// off a bound, from the whole sample's gradient `g` and information `H`
/// (packed). A coordinate with `lo = hi` is dropped. It shares no arithmetic
/// with [`converged_in`]: the unbounded step `x = H⁻¹g` by faer's LU, the
/// maximum in the box as `x`'s projection there in `H`'s norm by
/// `crate::oracle::project_qp`'s optimality conditions, and the gain as
/// `xᵀHx − (y − x)ᵀH(y − x)`.
#[cfg(test)]
pub(super) fn exact_box_decrement<const N: usize, const P: usize>(
    g: &[f64; N],
    h: &[f64; P],
    theta: &[f64; N],
    lo: &[f64; N],
    hi: &[f64; N],
) -> Option<(f64, usize)> {
    use crate::oracle;
    let keep: Vec<usize> = (0..N).filter(|&k| lo[k] < hi[k]).collect();
    let n = keep.len();
    let hf = full::<N, P>(h);
    let m: Vec<f64> = keep
        .iter()
        .flat_map(|&i| keep.iter().map(move |&j| hf[i][j]))
        .collect();
    let gk: Vec<f64> = keep.iter().map(|&k| g[k]).collect();
    let x = oracle::solve(&m, &gk);
    // `A d ≥ b`: `d_k ≥ lo − θ` and `−d_k ≥ θ − hi` where finite.
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for (c, &k) in keep.iter().enumerate() {
        for (sign, end) in [(1.0, lo[k]), (-1.0, hi[k])] {
            if end.is_finite() {
                let mut row = vec![0.0; n];
                row[c] = sign;
                a.extend(row);
                b.push(sign * (end - theta[k]));
            }
        }
    }
    let y = oracle::project_qp(&m, &x, &a, &b, 1e-9)?;
    let e: Vec<f64> = y.iter().zip(&x).map(|(y, x)| y - x).collect();
    let quad = |v: &[f64]| -> f64 {
        (0..n)
            .map(|i| v[i] * (0..n).map(|j| m[i * n + j] * v[j]).sum::<f64>())
            .sum()
    };
    let at_bound = |c: usize| {
        let k = keep[c];
        let v = theta[k] + y[c];
        [lo[k], hi[k]]
            .iter()
            .any(|e| e.is_finite() && (v - e).abs() <= 1e-9 * e.abs().max(1.0))
    };
    let p = (0..n).filter(|&c| !at_bound(c)).count();
    Some((quad(&x) - quad(&e), p))
}

#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod mutant_ao_tests;
