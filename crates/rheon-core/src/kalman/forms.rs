//! The covariance's update in two forms (task 281 (3), the user's decision
//! of 2026-11-20: the square root opt-in, the covariance form the
//! default), and the square root's side of every place the filter writes or
//! reads `P`. A file of its own because `kalman.rs` stands near the
//! source-size cap (`tests/test_repo_hygiene.py`).
//!
//! Each form takes the same row, `pz = P z`, `s = z' P z + r` with `r = R /
//! w`, the gain `g = pz / s`:
//!
//! ```text
//! covariance   P <- P - g pzᵀ                                (O(k²), the default)
//! square root  P = C Cᵀ, C upper triangular, held in place of P:
//!              f = Cᵀ z, α_0 = r, α_j = α_{j-1} + f_j²,
//!              C_·j <- sqrt(α_{j-1} / α_j) C_·j − f_j / sqrt(α_{j-1} α_j) Σ_{i<j} C_·i f_i
//!                                                          (Carlson 1973, O(k²))
//! ```
//!
//! The covariance form subtracts two numbers of `P`'s size to leave one of
//! the posterior's, so at a prior `p0` a row's update rounds at `u p0` where
//! the posterior is of order 1: at `p0 = 1e12`, digits lost to the fourth
//! place. The square root holds `C`, whose entries are of size `sqrt(p0)`,
//! so it rounds at `u sqrt(p0)`. A Joseph form, `P <- (I − g zᵀ) P (I − g
//! zᵀ)ᵀ + r g gᵀ`, was built and measured beside it and dropped: it still
//! holds `P`, so it rounds as the covariance form does, and measured 7 to
//! 10 times further off the posterior at a huge prior, 1.2 to 2.0 times as
//! slow.
//!
//! The factor is stored as `L = Cᵀ`, lower triangular and row-major, so
//! that `C`'s columns, which every update walks, are `L`'s rows, contiguous.
//! The factor's other writes: the transition `C <- Phi_a C` (`Phi_a` is
//! upper triangular, so `C` stays so), a re-map `C <- A C` (`A` too), and
//! each slot's process noise or prior `x xᵀ`, `x` on the slot and the
//! intercept, by a rank-one update of the factor (Givens rotations from the
//! last column to the first, O(k²) for each slot, so O(k³) a row that takes
//! process noise on every slot). The diffuse intercept's first row writes
//! `C`'s row 0, `[sqrt(r), −f_1, …]`, with nothing subtracted.

use serde::{Deserialize, Serialize};

use super::Kalman;

/// Which form `kalman`'s covariance is held and updated in (the module
/// doc of `kalman/forms.rs`): a spec's `covariance_form`, written in a
/// state only where it is not the default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CovarianceForm {
    /// `P` itself, `P <- P − g (P z)ᵀ`: the default.
    #[default]
    Covariance,
    /// An upper-triangular `C` with `P = C Cᵀ`, by Carlson's update.
    SquareRoot,
}

impl CovarianceForm {
    /// The default, which a state or a spec does not write.
    pub fn is_covariance(&self) -> bool {
        *self == CovarianceForm::Covariance
    }
}

/// `f = Cᵀ z = L z`, `L = Cᵀ` lower triangular (row-major, as every
/// factor here is held).
pub(super) fn factor_f(l: &[f64], z: &[f64], f: &mut [f64]) {
    let k = z.len();
    for (j, fj) in f.iter_mut().enumerate() {
        *fj = l[j * k..j * k + j + 1]
            .iter()
            .zip(z)
            .map(|(a, b)| a * b)
            .sum();
    }
}

/// `pz = C f = Lᵀ f`.
pub(super) fn factor_cf(l: &[f64], f: &[f64], out: &mut [f64]) {
    let k = f.len();
    out.fill(0.0);
    for (j, fj) in f.iter().enumerate() {
        for (o, lji) in out.iter_mut().zip(&l[j * k..j * k + j + 1]) {
            *o += lji * fj;
        }
    }
}

/// Carlson's measurement update of the factor (the module doc), `f = Cᵀ z`
/// read before it, `r > 0`: `C`'s column `j` is `L`'s row `j`; `e` a
/// scratch of `k`.
///
/// Each `α` is of the noise's order, `r` and up, so `α_{j−1} α_j` is of its
/// square: it overflowed from a noise near 1e154 -- the cross term 0, the
/// factor finite and wrong -- and underflowed from one near 1e-154, the
/// factor NaN, half the exponent range of the covariance form, which holds
/// `P` of the noise's order (review fable2, C5). Where the product is not a
/// normal double, `f_j / sqrt(α_{j−1} α_j)` is taken as `f_j / sqrt(α_j) /
/// sqrt(α_{j−1})`, each root of a number of the noise's order; elsewhere as
/// it was, to the bit.
pub(super) fn carlson(l: &mut [f64], f: &[f64], r: f64, e: &mut [f64]) {
    let k = f.len();
    e.fill(0.0);
    let mut alpha = r;
    for j in 0..k {
        let fj = f[j];
        let next = alpha + fj * fj;
        // An exact observation, `r = 0` (a noise of `1e-250` at a weight of
        // `1e100`; review 2026-11-23, KAL-3): while `α` is 0 every `f` so far
        // is 0 and so is `e`, and the update's limit as `r → 0` leaves a
        // column with `f_j = 0` as it is and zeroes the first with `f_j ≠ 0`,
        // where the formula reads `0/0`.
        let (a, b) = if alpha == 0.0 {
            (if fj == 0.0 { 1.0 } else { 0.0 }, 0.0)
        } else {
            let both = alpha * next;
            let b = if both.is_normal() {
                fj / both.sqrt()
            } else {
                fj / next.sqrt() / alpha.sqrt()
            };
            ((alpha / next).sqrt(), b)
        };
        for (lji, ei) in l[j * k..j * k + j + 1].iter_mut().zip(e.iter_mut()) {
            let c = *lji;
            *lji = a * c - b * *ei;
            *ei += c * fj;
        }
        alpha = next;
    }
}

/// `C Cᵀ <- C Cᵀ + x xᵀ`, by Givens rotations of `C`'s columns (`L`'s
/// rows) against `x` from the last to the first; `x` is consumed. Columns
/// past `x`'s last entry that is not 0 are left alone.
pub(super) fn factor_add(l: &mut [f64], x: &mut [f64]) {
    let k = x.len();
    let Some(top) = x.iter().rposition(|v| *v != 0.0) else {
        return;
    };
    for j in (0..=top).rev() {
        let (ljj, xj) = (l[j * k + j], x[j]);
        if xj == 0.0 {
            continue;
        }
        let (cs, sn) = rotation(ljj, xj);
        for (lji, xi) in l[j * k..j * k + j + 1].iter_mut().zip(x.iter_mut()) {
            let (c, v) = (*lji, *xi);
            *lji = cs * c + sn * v;
            *xi = cs * v - sn * c;
        }
    }
}

/// The Givens rotation taking `(a, b)` to `(h, 0)`, `h = sqrt(a² + b²)`:
/// `(a / h, b / h)`. The squares leave the doubles below `1.5e-154` (the
/// rotation `0/0`, NaN) and above `1.3e154` (`(0, 0)`, which wrote zeros
/// over the factor's row, a finite factor no check refuses; review
/// 2026-11-23, KAL-2), so where their sum is not a normal number the pair
/// is first scaled by its larger; elsewhere it is formed as it was, to the
/// bit.
fn rotation(a: f64, b: f64) -> (f64, f64) {
    let h2 = a * a + b * b;
    if h2.is_normal() {
        let h = h2.sqrt();
        return (a / h, b / h);
    }
    let big = a.abs().max(b.abs());
    let (a, b) = (a / big, b / big);
    let h = (a * a + b * b).sqrt();
    (a / h, b / h)
}

/// `P = C Cᵀ = Lᵀ L`.
pub(super) fn factor_product(l: &[f64], k: usize) -> Vec<f64> {
    let mut p = vec![0.0; k * k];
    for i in 0..k {
        for j in i..k {
            let v: f64 = (j..k).map(|r| l[r * k + i] * l[r * k + j]).sum();
            p[i * k + j] = v;
            p[j * k + i] = v;
        }
    }
    p
}

impl Kalman {
    /// The form the covariance is held in.
    pub fn covariance_form(&self) -> CovarianceForm {
        self.form
    }

    /// This filter, its covariance held and updated in `form` (the module
    /// doc of `kalman/forms.rs`). Only before its first row: a covariance
    /// that has taken a row is not converted.
    pub fn with_covariance_form(mut self, form: CovarianceForm) -> Result<Self, String> {
        let k = self.cfg.k_total();
        if self.p.iter().any(|p| {
            (0..k * k).any(|ij| ij / k != ij % k && p[ij] != 0.0)
                || (0..k).any(|i| p[i * k + i] < 0.0)
        }) {
            return Err(
                "kalman: its covariance has taken a row, and only a covariance that has \
                        not is given another form. Set covariance_form on a new filter."
                    .into(),
            );
        }
        if form == CovarianceForm::SquareRoot && !self.cfg.obs.is_linear() {
            return Err(
                "kalman: covariance_form=\"square_root\" applies only to filter=\"linear\": \
                 nonlinear EKF and UKF updates operate on the full covariance matrix. Leave \
                 covariance_form at its default."
                    .into(),
            );
        }
        if form == CovarianceForm::SquareRoot && self.smoother.is_some() {
            return Err(
                "kalman: covariance_form=\"square_root\" cannot carry smooth_lag: the smoother \
                 reads the covariance itself, which the square root's form does not hold. Leave \
                 covariance_form at its default to smooth."
                    .into(),
            );
        }
        // A diagonal `P`'s factor is its roots, and back again its squares
        // (review 2026-11-23, KAL-4: the way back kept the roots).
        let root = |v: f64| match form {
            CovarianceForm::SquareRoot => v.sqrt(),
            CovarianceForm::Covariance => v * v,
        };
        if form != self.form {
            for p in &mut self.p {
                for i in 0..k {
                    p[i * k + i] = root(p[i * k + i]);
                }
            }
        }
        self.form = form;
        Ok(self)
    }

    pub(super) fn factor(&self) -> bool {
        self.form == CovarianceForm::SquareRoot
    }

    /// Whether `P_ii` of covariance `pi` is not 0: the entry, or on the
    /// factor `C`'s row `i` (`L`'s column), read until an entry is not 0.
    ///
    /// `FACTOR` is the form ([`Kalman::factor`]), read by the caller once
    /// for its loop over the slots, and once a row by
    /// [`OnlineModel::step_into`], which steps the row in that form: a
    /// branch on the form inside each loop over the slots cost the
    /// covariance form 7% of its row in instructions (task 281 (3)'s
    /// budget), so the covariance form's path is the one it had before the
    /// factor was added.
    #[inline(always)]
    pub(super) fn sized<const FACTOR: bool>(&self, pi: usize, i: usize) -> bool {
        let k = self.cfg.k_total();
        let p = &self.p[pi];
        if FACTOR {
            (i..k).any(|r| p[r * k + i] != 0.0)
        } else {
            p[i * k + i] != 0.0
        }
    }

    /// Covariance `pi`'s `P`: held, or formed from the factor.
    pub(super) fn cov(&self, pi: usize) -> std::borrow::Cow<'_, [f64]> {
        if self.factor() {
            std::borrow::Cow::Owned(factor_product(&self.p[pi], self.cfg.k_total()))
        } else {
            std::borrow::Cow::Borrowed(&self.p[pi])
        }
    }

    /// `pz = P z` for covariance `pi` against `zs`, and `z' P z`: the
    /// factor's `f = Cᵀ z` kept for its update.
    pub(super) fn read_pz<const FACTOR: bool>(&mut self, pi: usize) -> f64 {
        if FACTOR {
            factor_f(&self.p[pi], &self.zs, &mut self.fbuf);
            factor_cf(&self.p[pi], &self.fbuf, &mut self.pz);
            return self.fbuf.iter().map(|v| v * v).sum();
        }
        super::matvec_sym(&self.p[pi], &self.zs, &mut self.pz);
        self.zs.iter().zip(&self.pz).map(|(z, p)| z * p).sum()
    }

    /// Covariance `pi` takes the row whose `pz`, gain and `s` the step
    /// holds, `r = R / w`: the diffuse intercept's exact step where it is
    /// `open`, else the form's update.
    #[inline(always)]
    pub(super) fn take<const FACTOR: bool>(&mut self, pi: usize, open: bool, s: f64, r: f64) {
        let k = self.cfg.k_total();
        match (FACTOR, open) {
            (true, true) => {
                // `C`'s row 0, `L`'s column 0.
                let l = &mut self.p[pi];
                l[0] = r.sqrt();
                for j in 1..k {
                    l[j * k] = -self.fbuf[j];
                }
            }
            (_, true) => super::diffuse_step(&mut self.p[pi], &self.pz, s),
            (false, false) => super::take_the_row(&mut self.p[pi], &self.gain, &self.pz),
            (true, false) => carlson(&mut self.p[pi], &self.fbuf, r, &mut self.vbuf),
        }
    }

    /// `P += v x xᵀ`-style writes of one slot `i`: `P_ii += d`, and with the
    /// intercept's coupling `cc`, `P_00 += cc² v` and `P_0i += −cc v / a`
    /// (`d = v / a²`), entry by entry; on the factor, the rank-one update
    /// by `x = sqrt(v) (e_i / a − cc e_0)`. In the form `FACTOR` names,
    /// which its caller has read once (`Kalman::sized`).
    pub(super) fn add_slot_as<const FACTOR: bool>(
        &mut self,
        pi: usize,
        i: usize,
        v: f64,
        a: f64,
        cc: Option<f64>,
    ) {
        let k = self.cfg.k_total();
        if FACTOR {
            let mut x = std::mem::take(&mut self.xbuf);
            x.clear();
            x.resize(k, 0.0);
            let sv = v.sqrt();
            x[i] = sv / a;
            if let Some(cc) = cc {
                x[0] = -cc * sv;
            }
            factor_add(&mut self.p[pi], &mut x);
            self.xbuf = x;
            return;
        }
        let p = &mut self.p[pi];
        if let Some(cc) = cc {
            p[0] += cc * cc * v;
            let o = -cc * v / a;
            p[i] += o;
            p[i * k] += o;
        }
        p[i * k + i] += v / (a * a);
    }

    /// The process noise on the factor: [`Kalman::add_process_noise`]'s
    /// terms, a rank-one update for each slot.
    pub(super) fn factor_noise(
        &mut self,
        pi: usize,
        sigma2: f64,
        d: f64,
        open: bool,
        sized_before: Option<&[bool]>,
    ) {
        let off = usize::from(self.cfg.fit_intercept);
        let mut q = std::mem::take(&mut self.qbuf);
        self.q_scaled_into(sigma2, pi, &mut q);
        for (qi, g) in q.iter_mut().zip(self.gap_factors.of(&self.cfg, d)) {
            *qi *= g;
        }
        for (i, &qd) in q.iter().enumerate() {
            if qd == 0.0 {
                continue;
            }
            let slot_sized = sized_before.map_or_else(|| self.sized::<true>(pi, i), |s| s[i]);
            if !self.cfg.standardize {
                if !slot_sized {
                    continue;
                }
                if !(open && i < off) {
                    self.add_slot_as::<true>(pi, i, qd, 1.0, None);
                }
                continue;
            }
            if !slot_sized {
                continue;
            }
            if i < off {
                self.add_slot_as::<true>(pi, i, qd, 1.0, None);
                continue;
            }
            let a = self.map_a[i];
            let cc = (off == 1 && !open).then(|| self.map_c[i] / a);
            self.add_slot_as::<true>(pi, i, qd, a, cc);
        }
        self.qbuf = q;
    }
}

/// Whether slot `i` of a covariance or factor `p` of order `k` is sized.
#[inline(always)]
pub(super) fn sized_in<const FACTOR: bool>(p: &[f64], k: usize, i: usize) -> bool {
    if FACTOR {
        (i..k).any(|r| p[r * k + i] != 0.0)
    } else {
        p[i * k + i] != 0.0
    }
}

struct ScaleSliceLanes<'a> {
    p: &'a mut [f64],
    mult: f64,
}

impl pulp::WithSimd for ScaleSliceLanes<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        #[cfg(test)]
        SIMD_SCALES.with(|c| c.set(c.get() + 1));
        let (pv, pt) = S::as_mut_simd_f64s(self.p);
        let vm = simd.splat_f64s(self.mult);
        let (p4, p_rem) = pv.as_chunks_mut::<4>();
        for ch in p4 {
            ch[0] = simd.mul_f64s(ch[0], vm);
            ch[1] = simd.mul_f64s(ch[1], vm);
            ch[2] = simd.mul_f64s(ch[2], vm);
            ch[3] = simd.mul_f64s(ch[3], vm);
        }
        for v in p_rem {
            *v = simd.mul_f64s(*v, vm);
        }
        for v in pt {
            *v *= self.mult;
        }
    }
}

/// Scale an entire covariance `P <- s² P` or factor `L <- s L` uniformly,
/// bit-identical to elementwise multiplication.
#[inline(always)]
pub(super) fn scale_cov_uniform<const FACTOR: bool>(p: &mut [f64], s: f64) {
    let mult = if FACTOR { s } else { s * s };
    if p.len() >= 16 {
        crate::shrink::dispatch_simd(ScaleSliceLanes { p, mult });
    } else {
        for v in p.iter_mut() {
            *v *= mult;
        }
    }
}

/// Scale-safe Euclidean norm of `vals` (never overflows above 1e154 or
/// underflows below 1e-154).
fn safe_norm(vals: impl Iterator<Item = f64> + Clone) -> f64 {
    let mut big = 0.0f64;
    for v in vals.clone() {
        let a = v.abs();
        if !a.is_finite() {
            return a;
        }
        if a > big {
            big = a;
        }
    }
    if big == 0.0 {
        return 0.0;
    }
    let mut sum = 0.0;
    for v in vals {
        let r = v / big;
        sum += r * r;
    }
    big * sum.sqrt()
}

/// Diagonal of `P` in current coordinates (`Mᵀ P M`) when `FACTOR = false`, or
/// its entrywise square root (Euclidean norm of each row of `Mᵀ C`, scale-safe
/// across the full `f64` exponent range `1e-308..1e308`) when `FACTOR = true`,
/// written into `out` (length `k`).
pub(super) fn current_diag_of<const FACTOR: bool>(
    p: &[f64],
    a: &[f64],
    c: &[f64],
    off: usize,
    standardize: bool,
    out: &mut [f64],
) {
    let k = out.len();
    if FACTOR {
        for (i, dst) in out.iter_mut().enumerate() {
            let norm = safe_norm((i..k).map(|r| p[r * k + i]));
            let sc = if standardize { a[i] } else { 1.0 };
            *dst = sc * norm;
        }
        if standardize && off == 1 && c[1..k].iter().any(|&v| v != 0.0) {
            out[0] = safe_norm((0..k).map(|r| {
                let row = &p[r * k..r * k + r + 1];
                let mut acc = row[0];
                for j in 1..=r {
                    acc += row[j] * c[j];
                }
                acc
            }));
        }
        return;
    }
    if !standardize {
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = p[i * k + i];
        }
        return;
    }
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = a[i] * a[i] * p[i * k + i];
    }
    if off == 1 && c[1..k].iter().any(|&v| v != 0.0) {
        // eᵀ P e with e = (1, c_1, ..., c_{k-1}); symmetric, O(k²).
        let mut quad = p[0];
        for i in 1..k {
            let ci = c[i];
            if ci == 0.0 {
                continue;
            }
            let row = &p[i * k..];
            let mut cross = 0.0;
            for j in (i + 1)..k {
                cross += c[j] * row[j];
            }
            quad += ci * (2.0 * (p[i] + cross) + ci * row[i]);
        }
        out[0] = crate::solve::clamp_rounding(quad);
    }
}

/// `C <- Phi_a C` (`Phi_a` the transition, upper triangular): `C`'s row
/// 0 `phi_0 C_0· + Σ_i g_i C_i·` from the rows before the row, its row `i`
/// `phi_i C_i·`; on `L`, row by row.
pub(super) fn factor_transit(l: &mut [f64], phi: &[f64], g: Option<&[f64]>) {
    let k = phi.len();
    for j in 0..k {
        let row = &mut l[j * k..j * k + j + 1];
        if let Some(g) = g {
            let mut v = phi[0] * row[0];
            for i in 1..=j {
                v += g[i] * row[i];
            }
            row[0] = v;
        } else {
            row[0] *= phi[0];
        }
        for (v, ph) in row[1..].iter_mut().zip(&phi[1..]) {
            *v *= ph;
        }
    }
}

/// `tr(P)` of a covariance of order `k`: its diagonal's sum, or on the
/// factor `L = Cᵀ` the sum of its entries' squares (`tr(C Cᵀ)`).
pub(super) fn trace_of<const FACTOR: bool>(p: &[f64], k: usize) -> f64 {
    if FACTOR {
        p.iter().map(|v| v * v).sum()
    } else {
        (0..k).map(|i| p[i * k + i]).sum()
    }
}

/// Whether a covariance of order `k` is unsized: every variance 0, or on
/// the factor every entry ([`Kalman::is_unsized`]).
pub(super) fn unsized_of<const FACTOR: bool>(p: &[f64], k: usize) -> bool {
    if FACTOR {
        // `Kalman::sized` of every slot: `L`'s column `i` from row `i`.
        (0..k).all(|i| (i..k).all(|r| p[r * k + i] == 0.0))
    } else {
        (0..k).all(|i| p[i * k + i] == 0.0)
    }
}

/// `P <- Phi_a P Phi_aᵀ` for one covariance, `Phi_a` the transition in the
/// anchor's coordinates with its coupling `g` (the module doc); on the
/// factor `C <- Phi_a C` (`Phi_a` is upper triangular, and so is `C`).
/// [`Kalman::transition`] runs it on every covariance, and `predict` on a
/// copy, to read whether the step will find the covariance sized: one
/// arithmetic, so the two agree to the bit. `v` a scratch of `k`.
pub(super) fn transit_cov<const FACTOR: bool>(
    p: &mut [f64],
    phi: &[f64],
    g: Option<&[f64]>,
    v: &mut [f64],
) {
    if FACTOR {
        factor_transit(p, phi, g);
        return;
    }
    let k = phi.len();
    if let Some(g) = g {
        // v = P g, before P moves; then P' = Phi P Phi + the coupling's
        // terms in the intercept's row and column (the module doc).
        for (i, vi) in v.iter_mut().enumerate() {
            *vi = p[i * k..(i + 1) * k]
                .iter()
                .zip(g)
                .map(|(pij, gj)| pij * gj)
                .sum();
        }
    }
    for i in 0..k {
        let pi = phi[i];
        for (pij, pj) in p[i * k..(i + 1) * k].iter_mut().zip(phi) {
            *pij *= pi * pj;
        }
    }
    if let Some(g) = g {
        let gv: f64 = g.iter().zip(&*v).map(|(gi, vi)| gi * vi).sum();
        p[0] += 2.0 * phi[0] * v[0] + gv;
        for j in 1..k {
            let add = phi[j] * v[j];
            p[j] += add;
            p[j * k] += add;
        }
    }
}

/// The re-map `C <- A C` (`A_00 = 1`, `A_0i = c_i`, `A_ii = a_i`, upper
/// triangular): `C`'s row 0 `C_0· + Σ_l c_l C_l·` into `u` (`L`'s column
/// 0), and whether it and every `a_i C_i·` are numbers; with `apply`,
/// written into the factor.
pub(super) fn factor_remap(
    l: &mut [f64],
    u: &mut [f64],
    a: &[f64],
    cs: &[f64],
    off: usize,
    apply: bool,
) -> bool {
    let k = a.len();
    let mut finite = true;
    for j in 0..k {
        let row = &mut l[j * k..j * k + j + 1];
        if off == 1 {
            let mut v = row[0];
            for i in 1..=j {
                v += cs[i] * row[i];
            }
            u[j] = v;
            finite &= v.is_finite();
            if apply {
                row[0] = v;
            }
        }
        for (v, ai) in row[off..].iter_mut().zip(&a[off..]) {
            finite &= (*v * ai).is_finite();
            if apply {
                *v *= ai;
            }
        }
    }
    finite
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `unsized_of` reads the entries that hold the covariance's size: the
    /// diagonal, or on the factor `C` every entry of the lower triangle. A
    /// lone nonzero entry at any of those makes it sized; one anywhere else,
    /// which the factor never reads, does not.
    #[test]
    fn a_covariance_is_unsized_by_the_entries_the_form_reads() {
        for k in 1..=4usize {
            let at = |r: usize, c: usize| {
                let mut p = vec![0.0; k * k];
                p[r * k + c] = 1.5;
                p
            };
            assert!(unsized_of::<true>(&vec![0.0; k * k], k));
            assert!(unsized_of::<false>(&vec![0.0; k * k], k));
            for r in 0..k {
                for c in 0..k {
                    let p = at(r, c);
                    assert_eq!(
                        unsized_of::<true>(&p, k),
                        c > r,
                        "factor, entry ({r}, {c}) of {k}"
                    );
                    assert_eq!(
                        unsized_of::<false>(&p, k),
                        r != c,
                        "covariance, entry ({r}, {c}) of {k}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    /// The uniform scales this thread gave the vector kernel.
    static SIMD_SCALES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod mutant_tests;
