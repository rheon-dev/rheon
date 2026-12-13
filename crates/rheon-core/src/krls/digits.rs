//! Whether a `krls` solve keeps a digit: the library's limit
//! ([`crate::solve::digit_limit`], the one `ewridge`, `deco` and `lincon`
//! read) applied to `krls`'s packed factors, the floor a window's pivot is
//! stored at when it carries no digit, and the ridge's certificate that
//! settles an ordinary window without the long way (docs/PLAN.md task 677).
//!
//! **The condition.** A solve with the Cholesky factor `L` of a symmetric
//! positive definite `A` is accurate in the coordinates `D x`, `D =
//! diag(√a_jj)`, to within what the equilibrated `H = D⁻¹ A D⁻¹` allows
//! (van der Sluis; Higham, *Accuracy and Stability of Numerical Algorithms*,
//! 2nd ed., §7.3 and §10.1). The factorization and its two substitutions
//! are backward stable, `|ΔA| ≤ γ_{3m+1} |L||Lᵀ|`, so in `H`'s coordinates
//! the backward error is at most `m γ_{3m+1}` in norm, and the forward
//! error of the solution reaches 1 -- no digit kept -- where
//!
//! ```text
//! 3 m γ_{3m+1} ‖H⁻¹‖₁ ≥ 1,      γ_n = n u / (1 − n u),  u = 2⁻⁵³,
//! ```
//!
//! `m` the system's order. That limit is `5.8e13` at 4 rows, `3.8e12` at 16,
//! `1.0e11` at 100 and `1.6e10` at 250. A window's system is `A = K_W + r
//! diag(1/w)`, the kernel matrix of the rows held plus the ridge over each
//! row's weight; the decayed dictionary's is `S + r I`. A small ridge is not
//! by itself the condition: five features near `1e10` on four rows at
//! ridge 1 keep `‖H⁻¹‖₁` near 16, and the solve is exact to `6e-14`. A large
//! kernel value against the ridge with the rows nearly dependent is: a
//! linear kernel on one feature near `1e10` at ridge 1 puts `‖H⁻¹‖₁` near
//! `2e20`, and the prediction is off by `1e4` standard deviations of the
//! target. The dual coefficients are `(y − fit)/r`, and their product with
//! kernel values of `k(x, x)`'s size cancels to the fit, so `u ‖H⁻¹‖₁` of a
//! residual is lost even with exactly rounded coefficients: past the limit
//! the number is noise, and no solve of the same doubles recovers it (a
//! rank-revealing solve of `K_W` reads the right number on some such streams
//! and one a standard deviation off on others the doubles cannot tell
//! apart). Past the limit the prediction is withheld, `ill_conditioned`.
//!
//! **The long way** ([`carries_no_digit`]), on a packed row-major factor `L`
//! of the system and its diagonal `a` as formed:
//!
//! 1. *A pivot.* `l_jj² / a_jj` is the `j`-th pivot of `H`'s own factor,
//!    the Schur complement of a leading block, at least `λ_min(H)`, and
//!    `‖H⁻¹‖₁ ≥ ‖H⁻¹‖₂ = 1/λ_min(H)`. So a pivot with `l_jj ≤ √(t a_jj)`,
//!    `t` the limit's reciprocal, is past the limit, in `m` reads. The test
//!    is in that form, not `l_jj² ≤ t a_jj`, so that a pivot stored at the
//!    floor below is found to the bit (the square would round).
//! 2. *The comparison bound*, `max(M(R)⁻¹ 1) · max(M(R)⁻ᵀ 1)` for `R =
//!    D⁻¹ L` and `M` the comparison matrix, an upper bound on `‖H⁻¹‖₁`
//!    in two substitutions of nonnegative terms: where it is under the
//!    limit, the system is inside it.
//! 3. *Hager's estimate* of `‖H⁻¹‖₁` (Higham, Algorithm 15.4), the one
//!    [`crate::solve::norm1_estimate`] runs for every other model, from
//!    products with `H⁻¹ = D L⁻ᵀ L⁻¹ D`: a lower bound, usually exact.
//!
//! A pivot only bounds the condition from below (three vectors in a plane
//! with a second pivot of `1e-13` leave a third of noise near `1e-3` of its
//! diagonal, above any rounding threshold), so 1 refuses and never passes;
//! 2 and 3 decide the rest, as `SpdFactor::carries_no_digit` decides.
//!
//! **The floor.** A window's new row is appended to `L_W` with the pivot `s
//! = (k(x, x) − ‖z‖²) + r/w`, `L_W z = k(X_W, x)`. In exact arithmetic `s ≥
//! r/w > 0`, a Schur complement of a kernel matrix being nonnegative; in
//! floating point it carries the push's rounding, `γ_{m+4}` of
//! `a = k(x, x) + r/w`, and where the ridge is below that it is noise that can be 0 or
//! negative, and the row was lost. Where `s ≤ 4ε a` (`ε = 2u`), the pivot
//! is stored as `max(r/w, 4ε a)` ([`floored_pivot`]): `r/w` is its exact
//! lower bound, so the floor never understates what a later drop lifts;
//! `4ε = 8u` is under the limit's reciprocal at every order (`12u` at one
//! row, `3 m γ_{3m+1}` in general), so a pivot at `4ε a` is refused by item
//! 1 whatever the window's length until a drop's rotation lifts it; and it
//! bounds what a noise pivot does to the rows after it (`1/√(4ε)`, about
//! `3e7`, where a pivot of `1e-30` of its diagonal overflows them). A pivot
//! that is noise comes with coordinates `z` that are noise too, and their
//! `‖z‖²` can exceed `k(x, x)` by far: three features near `1e10` on 16 rows
//! at ridge 1 gave a row `‖z‖²` above its own diagonal by `6.7e18`, and the
//! rows after it, read through that row, grew by a power of ten each until
//! they overflowed and were lost. So a floored row is also held to its own
//! diagonal: where `‖z‖² + f > a`, `f` the floored pivot, `z` is scaled by
//! `√((a − f)/‖z‖²)`, so the stored row's squared norm, the diagonal it
//! stands for, is `a`, as an exact factor's is. Where the push's rounding
//! alone made the pivot (`‖z‖²` within `γ_{m+4} a` of `a − r/w`), that moves
//! `z` by about `r/w + 4ε a` of `a`, the size of the push's own backward
//! error; where `z` is noise, it is bounded noise. Above `4ε a` the pivot and
//! its row are stored as they always were, to the bit.
//!
//! **The certificate** ([`ridge_certifies`]). Most windows are far inside
//! the limit, and the ridge says so in `m` reads of the rows' diagonals,
//! with `ρ = min_j (r/w_j) / a_jj`. With `K*` the exact kernel matrix of the
//! held doubles (semidefinite) and `R = diag(r/w_j)`, `H* = D⁻¹ (K* + R)
//! D⁻¹ ⪰ D⁻¹ R D⁻¹ ⪰ ρ I`. What the long way reads is `L̂ L̂ᵀ = K* + R +
//! G`, every entry of `G` at most `β √(a_ii a_jj)`, plus each product's own
//! backward error, at most `γ_{3m+1} √(â_ii â_jj)`:
//!
//! - the kernel's rounding, `|k̂_ij − k*_ij| ≤ c_k u √(k*_ii k*_jj)`: a dot
//!   product of `n` features is within `γ_n |x|ᵀ|y| ≤ γ_n ‖x‖‖y‖`
//!   (Cauchy–Schwarz), `c_k = n + 5`; the polynomial's base `γ xᵀy + c₀` is
//!   within `γ_{n+2} √(b_ii b_jj)` (Cauchy–Schwarz on `(√γ x, √c₀)`), and its
//!   `d`-th power by squaring within `d` times that and `2 ⌈log₂(d + 1)⌉`
//!   roundings more, `c_k = d (n + 3) + 2 ⌈log₂(d + 1)⌉ + 4`; the radial
//!   kernels' exponent `γ ‖x − y‖` is within `γ_{n+2}` of itself, which
//!   `e^{−t}` turns into at most `γ_{n+2}/e` absolute, plus the
//!   exponential's own ulp, `c_k = n + 5` against `k(x, x) = 1`;
//! - a push, `γ_m` off the diagonal (the forward substitution's backward
//!   error, relative to the rows' norms) and `2 γ_{m+4}` on it, relative to
//!   the entries of the factor it was made from, with no compounding: what
//!   a push reads from the factor's earlier errors is those errors, counted
//!   on their own;
//! - a drop, a rank-one update by plane rotations, each row through at most
//!   `m` of them, at most `16 m u` of `√(â_ii â_jj)` (Higham, Lemma 19.8); a
//!   row sees a drop only of a row older than it, at most `M − 1` drops, `M`
//!   the most rows the window can hold (`window_rows`, or the rows that fit
//!   the state ceiling under `window_size`);
//! - the floor, at most `4ε a` on a diagonal it raised, and the roundings
//!   of `D`, of `ρ` and of the solves' scaling, together under `24 u`.
//!
//! So `β = u (c_k + 2(m + 4) + 2(3m + 1) + 16 M² + 24)` and `‖D⁻¹ G D⁻¹‖₂ ≤ m
//! β` (an entrywise bound times the order bounds the 2-norm), within a
//! factor 1.1 that takes in `â_jj`'s distance from `a_jj`. The certificate
//! asks `2.5 · 1.1 m β ≤ ρ`: then every product with `H⁻¹` the long way
//! forms solves a matrix whose least singular value is above `0.6 ρ`, each
//! candidate of the estimate (and the comparison bound's `λ_min`) is below
//! `(1 + γ_{m+8}) √m / (0.6 ρ) < 2 √m / ρ`, and it asks `2 √m / ρ` under the
//! limit. Then the long way would not refuse, and the certificate does not
//! either: it decides as the long way does, and only its cost differs. With
//! the default ridge of 1, an `rbf` or `laplacian` kernel and weights of
//! order 1, `ρ` is 1/2 and the certificate covers every window the default
//! cap allows.
//!
//! Two things the argument assumes. Every number lies within `2^±400` and
//! `c_k u`, `(3m + 1) u` are at most `1/100` (checked, else the long way
//! runs). And a push that was floored is not covered: its row's `‖z‖²` can
//! be anything its window's rounding made it, which is why it was floored.
//! Such a push is made only where the window at that row was within its
//! rounding of singular, and it is the long way's to judge while that row
//! is held: the certificate's `ρ` reads the row's own ridge, which a window
//! whose rows' diagonals dwarf the ridge fails, so a window whose rows were
//! floored is in practice refused by the certificate and judged.

use std::cmp::Ordering;

use crate::solve::{digit_limit, norm1_estimate};

use super::ald::{back_solve_lower_t_in_place, tri_row};
use super::kernel::{KernelEval, KernelKind};

/// The unit roundoff of a double, `2⁻⁵³`.
const U: f64 = f64::EPSILON / 2.0;

/// A window pivot `s` at or below `PIVOT_FLOOR · a` carries no digit and is
/// stored as `max(r/w, PIVOT_FLOOR · a)` (the module docs, *The floor*):
/// `4ε`, a power of two, so the product is exact.
pub(super) const PIVOT_FLOOR: f64 = 4.0 * f64::EPSILON;

/// The largest diagonal the certificate reads, `2⁴⁰⁰`, and the smallest,
/// `2⁻⁴⁰⁰`: inside them nothing the long way forms overflows, and an
/// underflow's error is far under a rounding.
const TOP_MAX: f64 = f64::from_bits((1023 + 400) << 52);
const TOP_MIN: f64 = f64::from_bits((1023 - 400) << 52);

/// The pivot a window stores for a new row whose coordinates on the rows
/// before are `z`, `zz = ‖z‖²`: `s` itself above `PIVOT_FLOOR · a`, else `f =
/// max(reg, PIVOT_FLOOR · a)`, with `z` scaled down where `zz + f` would
/// exceed `a`, so that the stored row's squared norm, the diagonal it
/// stands for, is `a` (the module docs, *The floor*). `a = k(x, x) + reg`, as
/// the certificate and the long way form it.
#[inline]
pub(super) fn floored_pivot(s: f64, reg: f64, a: f64, zz: f64, z: &mut [f64]) -> f64 {
    let floor = PIVOT_FLOOR * a;
    if s > floor {
        return s;
    }
    count(Counter::Floored);
    let f = reg.max(floor);
    let room = a - f;
    if zz > room {
        let c = (room / zz).sqrt();
        for v in z {
            *v *= c;
        }
    }
    f
}

/// A row's share of the certificate's `ρ`: `reg / a`, `a = k(x, x) + reg`,
/// or 0 where `a` is outside the range the argument covers (so the
/// certificate fails and the long way decides).
#[inline]
pub(super) fn row_ratio(reg: f64, a: f64) -> f64 {
    if (TOP_MIN..=TOP_MAX).contains(&a) {
        reg / a
    } else {
        0.0
    }
}

/// `c_k`, the kernel's entrywise rounding over `u √(k_ii k_jj)` (the module
/// docs), for `n` features.
pub(super) fn kernel_rounding(kern: KernelEval<'_>, n: usize) -> f64 {
    let n = n as f64;
    let extra = if kern.inv_sd.is_some() { 2.0 } else { 0.0 };
    match kern.kind {
        KernelKind::Rbf | KernelKind::Laplacian | KernelKind::Linear => n + 5.0 + extra,
        KernelKind::Poly => {
            let d = f64::from(kern.degree);
            let squarings = f64::from(u32::BITS - kern.degree.leading_zeros());
            d * (n + 3.0 + extra) + 2.0 * squarings + 4.0
        }
    }
}

/// Whether the ridge alone holds a window of `m` rows inside the limit: `ρ`
/// the least row ratio ([`row_ratio`]), `rows_max` the most rows the window
/// can hold, `c_k` the kernel's rounding ([`kernel_rounding`]). `true` only
/// where the long way would not refuse (the module docs); `false` says only
/// that the long way decides.
pub(super) fn ridge_certifies(rho: f64, m: usize, rows_max: usize, c_k: f64) -> bool {
    #[cfg(test)]
    if CERTIFICATE_OFF.with(std::cell::Cell::get) {
        return false;
    }
    let order = m as f64;
    let most = rows_max.max(m) as f64;
    if m == 0 || (3.0 * order + 1.0) * U > 0.01 || c_k * U > 0.01 || c_k.is_nan() {
        return false;
    }
    let beta =
        U * (c_k + 2.0 * (order + 4.0) + 2.0 * (3.0 * order + 1.0) + 16.0 * most * most + 24.0);
    let slack = 1.1 * order * beta;
    // A NaN ratio fails both comparisons.
    2.5 * slack <= rho && 2.0 * order.sqrt() < rho * digit_limit(m)
}

/// Whether the system whose packed row-major lower Cholesky factor is `l`
/// and whose diagonal, as formed, is `a` (`m` entries) is past the limit,
/// the long way (the module docs: a pivot, the comparison bound, Hager's
/// estimate). `work` holds at least `3m`. `false` for an empty system.
pub(super) fn carries_no_digit(l: &[f64], a: &[f64], work: &mut [f64]) -> bool {
    let m = a.len();
    if m == 0 {
        return false;
    }
    count(Counter::LongWay);
    let limit = digit_limit(m);
    if pivot_past(l, a) {
        return true;
    }
    let (d, rest) = work[..3 * m].split_at_mut(m);
    for (dj, &aj) in d.iter_mut().zip(a) {
        *dj = aj.sqrt();
    }
    // 2. The comparison bound decides where it is under the limit.
    {
        let (z, w) = rest.split_at_mut(m);
        let bound = comparison_bound(l, d, z, w);
        if bound < limit {
            return false;
        }
    }
    // 3. Hager's estimate decides the rest.
    let norm = norm1_estimate(m, rest, |x| equilibrated_solve(l, d, x));
    norm.is_nan() || norm >= limit
}

/// The long way's first test (the module docs, item 1): a pivot `l_jj` at
/// or under `√(t a_jj)`, `t` the limit's reciprocal at the system's order,
/// is past the limit. A NaN anywhere is refused, as past the limit, and a
/// limit of 0 (an order whose `γ` is no bound) refuses every system.
pub(super) fn pivot_past(l: &[f64], a: &[f64]) -> bool {
    let recip = 1.0 / digit_limit(a.len());
    a.iter().enumerate().any(|(j, &aj)| {
        l[tri_row(j) + j].partial_cmp(&(recip * aj).sqrt()) != Some(Ordering::Greater)
    })
}

/// `max(M(L)⁻¹ d) · max(D M(L)⁻ᵀ 1)`, the comparison bound on `‖H⁻¹‖₁` for
/// a packed row-major `L` (`condition.rs`'s *The screen*): every term
/// nonnegative, so nothing cancels; NaN or infinite where a term overflows,
/// which the caller reads as no bound.
fn comparison_bound(l: &[f64], d: &[f64], z: &mut [f64], w: &mut [f64]) -> f64 {
    let m = d.len();
    for i in 0..m {
        let row = &l[tri_row(i)..tri_row(i) + i + 1];
        let mut s = d[i];
        for (lij, zj) in row[..i].iter().zip(&z[..i]) {
            s += lij.abs() * zj;
        }
        z[i] = s / row[i];
    }
    w.fill(1.0);
    for i in (0..m).rev() {
        let row = &l[tri_row(i)..tri_row(i) + i + 1];
        let wi = w[i] / row[i];
        w[i] = wi;
        for (wj, lij) in w[..i].iter_mut().zip(&row[..i]) {
            *wj += lij.abs() * wi;
        }
    }
    // The largest entry, a NaN kept: `f64::max` would drop it.
    let largest = |m: f64, v: f64| if v > m || v.is_nan() { v } else { m };
    let rows = z.iter().fold(0.0f64, |m, &v| largest(m, v));
    let cols = w
        .iter()
        .zip(d)
        .fold(0.0f64, |m, (&v, &di)| largest(m, v * di));
    rows * cols
}

/// `x ← H⁻¹ x = D L⁻ᵀ L⁻¹ D x` for a packed row-major `L`.
fn equilibrated_solve(l: &[f64], d: &[f64], x: &mut [f64]) {
    let m = x.len();
    for (v, di) in x.iter_mut().zip(d) {
        *v *= di;
    }
    for i in 0..m {
        let row = &l[tri_row(i)..tri_row(i) + i + 1];
        let mut s = x[i];
        for (lij, xj) in row[..i].iter().zip(&x[..i]) {
            s -= lij * xj;
        }
        x[i] = s / row[i];
    }
    back_solve_lower_t_in_place(l, m, x);
    for (v, di) in x.iter_mut().zip(d) {
        *v *= di;
    }
}

#[cfg(test)]
#[path = "digits_tests.rs"]
mod tests;

#[cfg(test)]
pub(super) use switches::{CERTIFICATE_OFF, CERTIFIED, FLOORED, LONG_WAY};

#[cfg(test)]
mod switches {
    thread_local! {
        /// The window solves on this thread the certificate decided.
        pub(crate) static CERTIFIED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// The solves on this thread the long way judged.
        pub(crate) static LONG_WAY: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// The window pushes on this thread whose pivot was floored.
        pub(crate) static FLOORED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// Set, the certificate never decides on this thread: what a test
        /// sets to run the long way on the same stream and compare.
        pub(crate) static CERTIFICATE_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
}

/// What a test counts ([`count`]).
#[derive(Clone, Copy)]
pub(super) enum Counter {
    /// A window solve the certificate decided.
    Certified,
    /// A solve the long way judged.
    LongWay,
    /// A window push whose pivot was floored.
    Floored,
}

/// Count `_which` on this thread's counters; nothing outside tests.
#[inline]
pub(super) fn count(_which: Counter) {
    #[cfg(test)]
    {
        let key = match _which {
            Counter::Certified => &CERTIFIED,
            Counter::LongWay => &LONG_WAY,
            Counter::Floored => &FLOORED,
        };
        key.with(|c| c.set(c.get() + 1));
    }
}
